/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Coordinates host prefix-cache Copy Engine transfers against in-graph peer copies.
//!
//! Tensor-parallel graphs that drive peer-to-peer transfers through CUDA Copy Engine
//! nodes (`Node::Copy` targeting `Memory::Peer`, such as `b12x`'s PCIe DMA ring
//! collectives) or kernel P2P accesses on single-host PCIe topologies can deadlock on
//! discrete PCIe GPUs when another stream issues concurrent device-to-host or
//! host-to-device Copy Engine batches on the same devices.
//!
//! This gate lets offload workers issue batches concurrently across ranks while no
//! peer-copy graph is in flight, pauses new offload batches between bounded transfer
//! windows while peer-copy graphs execute, and separates latency-critical inbound H2D
//! restores ([`OffloadPriority::Urgent`]) from opportunistic outbound D2H checkpoint
//! captures ([`OffloadPriority::Background`]). Urgent and background waiters track
//! independent peer-copy admission streaks (`MAX_PEER_STREAK_URGENT` vs
//! `MAX_PEER_STREAK_BACKGROUND`), so urgent restores never reset a waiting background
//! batch's countdown. Once a background batch reaches its streak budget (or in a
//! peer-free gap), at most [`MAX_URGENT_WAVES_BEFORE_BACKGROUND`] urgent waves or
//! unqueued urgent admissions may preempt it before it earns a bounded wave (tightened
//! to strict 1:1 alternation under GPU cache unpin pressure via
//! [`CopyEngineGate::set_background_urgent`]).
//!
//! When an executor fails after committing peer-copy graphs or closes without
//! confirming GPU drain, [`CopyEngineGate::poison`] transitions the gate to a terminal
//! poisoned state so releasing Rust [`PeerGraphGuard`] leases never unblocks waiting
//! offload Copy Engine batches while peer-copy CUDA graphs may remain live on GPU.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::{Error, ExecutionError, Result, Shutdown, cache::Fence};

/// Maximum time a model worker waits for in-flight offload Copy Engine batches
/// to drain before failing the submission rather than hanging silently.
/// Aligned with `ThreadedExecutor`'s 120 s stall deadline.
pub const PEER_GRAPH_GATE_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum consecutive peer-copy graph admissions while at least one urgent
/// offload batch (inbound H2D restore or pressure-promoted background unpin) is
/// waiting before the gate yields one concurrent wave to waiting offload workers.
pub const MAX_PEER_STREAK_URGENT: usize = 4;

/// Maximum consecutive peer-copy graph admissions while only opportunistic
/// background offload batches (outbound D2H checkpoint capture without GPU cache
/// unpin pressure) are waiting before yielding one bounded background wave.
pub const MAX_PEER_STREAK_BACKGROUND: usize = 64;

/// Maximum urgent offload waves or unqueued urgent admissions that may preempt a
/// waiting background D2H capture once its streak budget is ready (or in a
/// peer-free gap) before background earns a bounded wave. Under GPU cache unpin
/// pressure (`set_background_urgent(true)`), this limit tightens to `1` so urgent
/// and background waves alternate strictly.
pub const MAX_URGENT_WAVES_BEFORE_BACKGROUND: usize = 2;

/// Nominal peer-copy step duration used to translate longer peer-copy intervals
/// (prefill chunks, high-concurrency decode batches) into background streak
/// credits.
///
/// Grounded in single-request SM120 Blackwell PCIe TP decode step latency
/// (measured 4.12-4.33 ms on `Qwen3.8-Flash-Next` TP2 C1 and 2.83-3.14 ms on
/// `DeepSeek-V4.1-Flash-1017` TP4 C1 on RTX PRO 6000 Blackwell). Fast decode
/// steps (`<= 4 ms`) accrue 1 credit per admission (preserving the existing
/// 64-step / 4-step peer-time cadence and low-concurrency decode isolation),
/// while longer prefill and batched graphs accrue proportional peer-time
/// credits instead of stretching the yield interval 10-20x.
pub const BACKGROUND_PEER_STEP_CREDIT: Duration = Duration::from_millis(4);

/// Target urgent background D2H duty-cycle ratio (`1/5 = 20%` of peer-active
/// time, i.e. `<= 16.7%` wall-clock share) granted to a single urgent
/// background wave when host store queues/slabs, pool exports, or VRAM pins
/// are under backpressure. Never active during uncontended low-concurrency
/// decode; at a 4-step urgent window of 4 ms decode (`16 ms`), the wave budget
/// stays sub-step (`<= 3.2 ms`).
pub const URGENT_BACKGROUND_WAVE_DUTY_NUM: u32 = 1;
pub const URGENT_BACKGROUND_WAVE_DUTY_DEN: u32 = 5;

/// Hard upper bound on a single urgent background D2H wave duration (8 ms),
/// bounding per-step tail latency even after long prefill chunks (`>= 40 ms`)
/// while letting PCIe Gen4 x16 drain consecutive configured `4 MiB` quanta
/// during saturated bursts without raising the default batch quantum.
pub const MAX_URGENT_BACKGROUND_WAVE_DURATION: Duration = Duration::from_millis(8);

/// Maximum accumulated peer-active duration credited toward the next urgent
/// background wave (derived directly from the duty ratio and wave cap).
const MAX_BG_PEER_BUSY_CREDIT: Duration = Duration::from_millis(
    (MAX_URGENT_BACKGROUND_WAVE_DURATION.as_millis() as u64)
        * (URGENT_BACKGROUND_WAVE_DUTY_DEN as u64)
        / (URGENT_BACKGROUND_WAVE_DUTY_NUM as u64),
);

/// Default bytes transferred per gated background D2H Copy Engine batch quantum
/// when [`CopyEngineGate`] is active, bounding per-wave PCIe drain stalls.
pub const GATED_BACKGROUND_BATCH_BYTES: usize = 4 << 20;

/// Minimum configurable gated background D2H Copy Engine batch quantum (1 MiB).
pub const GATED_BACKGROUND_BATCH_MIN_BYTES: usize = 1 << 20;

/// Maximum configurable gated background D2H Copy Engine batch quantum, aligned
/// with inbound `BATCH_BYTES` (16 MiB).
pub const GATED_BACKGROUND_BATCH_MAX_BYTES: usize = crate::cuda::BATCH_BYTES;

/// Validate an explicit gated background D2H batch quantum in bytes (`1M..=16M`).
pub fn validate_background_batch_bytes(bytes: u64) -> Result<usize> {
    let min = GATED_BACKGROUND_BATCH_MIN_BYTES as u64;
    let max = GATED_BACKGROUND_BATCH_MAX_BYTES as u64;
    if bytes < min || bytes > max {
        return Err(format!(
            "background batch bytes must be between {min} and {max} bytes (1M..=16M), got {bytes}"
        )
        .into());
    }
    Ok(bytes as usize)
}

/// Lock-free snapshot of background D2H gating counters and configured quantum size.
///
/// `background_wait_ns` accumulates condvar wait time across completed contended
/// background D2H gate waits (including earned, withdrawn, and poisoned waits,
/// excluding uncontended mutex lock time, still-blocked waits, and donated turns).
/// `background_quanta` counts executed gated background D2H batch quanta (initial
/// lease acquisitions plus continued urgent-wave quanta).
/// `background_payload_bytes` counts synchronized D2H payload bytes completed on
/// background capture leases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CopyGateStats {
    pub background_wait_ns: u64,
    pub background_quanta: u64,
    pub background_payload_bytes: u64,
    pub background_batch_bytes: u64,
}

/// Scheduling priority of an offload Copy Engine batch at [`CopyEngineGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OffloadPriority {
    /// Latency-critical inbound H2D restore.
    #[default]
    Urgent,
    /// Opportunistic outbound D2H checkpoint capture.
    Background,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum Turn {
    #[default]
    Peer,
    UrgentOffload,
    BackgroundOffload,
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Hash)]
struct State {
    peer_graphs_active: usize,
    peer_graphs_waiting: usize,
    urgent_active: usize,
    background_active: usize,
    urgent_waiting: usize,
    background_waiting: usize,
    background_urgent: bool,
    urgent_peer_streak: usize,
    background_peer_streak: usize,
    bg_deferrals: usize,
    turn: Turn,
    offload_wave_remaining: usize,
    poisoned: bool,
    /// Ghost variable mirroring `CopyEngineGate.tla`'s `unconfirmedPeerLive` for
    /// observed-edge conformance checking; production paths gate on `poisoned`.
    #[cfg(test)]
    unconfirmed_peer_live: bool,
}

impl State {
    fn offload_active(&self) -> usize {
        self.urgent_active + self.background_active
    }

    fn background_streak_limit(&self, urgent_limit: usize, background_limit: usize) -> usize {
        if self.background_urgent {
            urgent_limit
        } else {
            background_limit
        }
    }

    fn bg_deferral_limit(&self, max_bg_deferrals: usize) -> usize {
        if self.background_urgent {
            1
        } else {
            max_bg_deferrals
        }
    }

    fn urgent_ready_for_wave(&self, urgent_limit: usize) -> bool {
        self.urgent_waiting > 0 && self.urgent_peer_streak >= urgent_limit
    }

    fn background_ready_for_wave(&self, urgent_limit: usize, background_limit: usize) -> bool {
        self.background_waiting > 0
            && self.background_peer_streak
                >= self.background_streak_limit(urgent_limit, background_limit)
    }

    fn background_aged_out(&self, max_bg_deferrals: usize) -> bool {
        self.background_waiting > 0
            && self.bg_deferrals >= self.bg_deferral_limit(max_bg_deferrals)
    }

    fn arm_urgent_wave(&mut self, bg_ready: bool, max_bg_deferrals: usize) {
        self.turn = Turn::UrgentOffload;
        self.offload_wave_remaining = self.urgent_waiting;
        self.urgent_peer_streak = 0;
        if bg_ready {
            self.bg_deferrals = (self.bg_deferrals + 1).min(max_bg_deferrals);
        }
    }

    fn arm_background_wave(&mut self) {
        self.turn = Turn::BackgroundOffload;
        self.offload_wave_remaining = self.background_waiting;
        self.urgent_peer_streak = 0;
        self.background_peer_streak = 0;
        self.bg_deferrals = 0;
    }

    fn maybe_arm_offload_wave(
        &mut self,
        urgent_limit: usize,
        background_limit: usize,
        max_bg_deferrals: usize,
    ) -> bool {
        if self.poisoned
            || self.peer_graphs_active > 0
            || self.offload_active() > 0
            || self.turn != Turn::Peer
        {
            return false;
        }
        let urgent_ready = self.urgent_ready_for_wave(urgent_limit);
        let bg_ready = self.background_ready_for_wave(urgent_limit, background_limit);
        let bg_aged_out = self.background_aged_out(max_bg_deferrals);
        if urgent_ready {
            if bg_ready && bg_aged_out {
                self.arm_background_wave();
            } else {
                self.arm_urgent_wave(bg_ready, max_bg_deferrals);
            }
            true
        } else if (bg_ready && self.urgent_waiting == 0)
            || (bg_aged_out && self.peer_graphs_waiting == 0)
        {
            self.arm_background_wave();
            true
        } else {
            false
        }
    }

    fn should_yield_to_offload_with_extra(
        &self,
        urgent_limit: usize,
        background_limit: usize,
        extra_bg_credits: usize,
    ) -> bool {
        let effective_bg_ready = self.background_waiting > 0
            && self
                .background_peer_streak
                .saturating_add(extra_bg_credits)
                >= self.background_streak_limit(urgent_limit, background_limit);
        !self.poisoned
            && (self.turn != Turn::Peer
                || self.urgent_ready_for_wave(urgent_limit)
                || (self.urgent_waiting == 0 && effective_bg_ready))
    }

    fn peer_needs_wait(&self) -> bool {
        self.offload_active() > 0
            || (self.peer_graphs_active == 0
                && self.turn != Turn::Peer
                && self.offload_wave_remaining > 0)
    }

    fn enter_peer(&mut self, urgent_limit: usize, background_limit: usize) {
        self.turn = Turn::Peer;
        if self.urgent_waiting > 0 {
            self.urgent_peer_streak = (self.urgent_peer_streak + 1).min(urgent_limit);
        } else {
            self.urgent_peer_streak = 0;
        }
        if self.background_waiting > 0 {
            self.background_peer_streak = (self.background_peer_streak + 1).min(background_limit);
        } else {
            self.background_peer_streak = 0;
            self.bg_deferrals = 0;
        }
        self.peer_graphs_active += 1;
    }

    fn exit_peer(
        &mut self,
        urgent_limit: usize,
        background_limit: usize,
        max_bg_deferrals: usize,
        extra_bg_credits: usize,
    ) -> bool {
        self.peer_graphs_active = self.peer_graphs_active.saturating_sub(1);
        if self.peer_graphs_active == 0 {
            if !self.poisoned {
                if self.background_waiting > 0 && extra_bg_credits > 0 {
                    self.background_peer_streak = self
                        .background_peer_streak
                        .saturating_add(extra_bg_credits)
                        .min(background_limit);
                }
                if !self.maybe_arm_offload_wave(urgent_limit, background_limit, max_bg_deferrals)
                    && self.urgent_waiting == 0
                    && self.background_waiting == 0
                    && self.offload_wave_remaining == 0
                {
                    self.turn = Turn::Peer;
                }
            }
            true
        } else {
            false
        }
    }

    fn offload_must_wait(&self, priority: OffloadPriority) -> bool {
        if self.peer_graphs_active > 0 {
            return true;
        }
        match priority {
            OffloadPriority::Urgent => {
                (self.turn == Turn::BackgroundOffload && self.offload_wave_remaining > 0)
                    || (self.peer_graphs_waiting > 0
                        && !(self.turn == Turn::UrgentOffload && self.offload_wave_remaining > 0))
            }
            OffloadPriority::Background => {
                if self.urgent_active > 0 {
                    return true;
                }
                if self.turn == Turn::BackgroundOffload && self.offload_wave_remaining > 0 {
                    false
                } else {
                    self.turn == Turn::UrgentOffload
                        || self.peer_graphs_waiting > 0
                        || self.urgent_waiting > 0
                }
            }
        }
    }

    fn inc_waiting(&mut self, priority: OffloadPriority) {
        match priority {
            OffloadPriority::Urgent => self.urgent_waiting += 1,
            OffloadPriority::Background => self.background_waiting += 1,
        }
    }

    fn dec_waiting(&mut self, priority: OffloadPriority) {
        match priority {
            OffloadPriority::Urgent => {
                self.urgent_waiting = self.urgent_waiting.saturating_sub(1);
                if self.urgent_waiting == 0 {
                    self.urgent_peer_streak = 0;
                }
            }
            OffloadPriority::Background => {
                self.background_waiting = self.background_waiting.saturating_sub(1);
                if self.background_waiting == 0 {
                    self.background_peer_streak = 0;
                    self.bg_deferrals = 0;
                }
            }
        }
    }

    fn cancel_background_wait(&mut self) {
        self.dec_waiting(OffloadPriority::Background);
        if self.turn == Turn::BackgroundOffload {
            self.offload_wave_remaining = self.offload_wave_remaining.min(self.background_waiting);
            if self.offload_wave_remaining == 0 {
                self.turn = Turn::Peer;
            }
        }
    }

    fn take_sibling_wave(&mut self) -> bool {
        if self.turn != Turn::BackgroundOffload || self.offload_must_wait(OffloadPriority::Background) {
            return false;
        }
        self.dec_waiting(OffloadPriority::Urgent);
        self.background_active += 1;
        true
    }

    fn take_offload_lease(&mut self, priority: OffloadPriority, max_bg_deferrals: usize) {
        let consumes_wave = match priority {
            OffloadPriority::Urgent => {
                self.turn == Turn::UrgentOffload && self.offload_wave_remaining > 0
            }
            OffloadPriority::Background => {
                self.turn == Turn::BackgroundOffload && self.offload_wave_remaining > 0
            }
        };
        if consumes_wave {
            self.offload_wave_remaining -= 1;
            if self.offload_wave_remaining == 0 {
                self.turn = Turn::Peer;
            }
        } else {
            match priority {
                OffloadPriority::Urgent => {
                    self.urgent_peer_streak = 0;
                    if self.background_waiting > 0 {
                        self.bg_deferrals = (self.bg_deferrals + 1).min(max_bg_deferrals);
                    }
                }
                OffloadPriority::Background => {
                    self.background_peer_streak = 0;
                    self.bg_deferrals = 0;
                }
            }
        }
        match priority {
            OffloadPriority::Urgent => self.urgent_active += 1,
            OffloadPriority::Background => self.background_active += 1,
        }
    }

    fn exit_offload(&mut self, priority: OffloadPriority, max_bg_deferrals: usize) -> bool {
        match priority {
            OffloadPriority::Urgent => {
                self.urgent_active = self.urgent_active.saturating_sub(1);
                if self.urgent_active == 0 {
                    if !self.poisoned
                        && self.peer_graphs_active == 0
                        && self.peer_graphs_waiting == 0
                        && self.turn == Turn::Peer
                        && self.background_aged_out(max_bg_deferrals)
                    {
                        self.arm_background_wave();
                    }
                    true
                } else {
                    false
                }
            }
            OffloadPriority::Background => {
                self.background_active = self.background_active.saturating_sub(1);
                self.offload_active() == 0
            }
        }
    }

    fn set_background_urgent(
        &mut self,
        urgent: bool,
        urgent_limit: usize,
        background_limit: usize,
        max_bg_deferrals: usize,
    ) -> bool {
        if self.poisoned || self.background_urgent == urgent {
            return false;
        }
        self.background_urgent = urgent;
        urgent && self.maybe_arm_offload_wave(urgent_limit, background_limit, max_bg_deferrals)
    }

    fn poison(&mut self) -> bool {
        let newly_poisoned = !self.poisoned;
        self.poisoned = true;
        #[cfg(test)]
        if self.peer_graphs_active > 0 || self.offload_active() == 0 {
            self.unconfirmed_peer_live = true;
        }
        self.turn = Turn::Peer;
        self.offload_wave_remaining = 0;
        newly_poisoned
    }
}

#[derive(Default, Debug)]
struct GateInner {
    state: State,
    poison_reason: Option<String>,
    /// Start of the current contiguous peer-active interval during which at
    /// least one background D2H worker has been waiting.
    bg_wait_peer_started: Option<Instant>,
    /// Number of `enter_peer` admissions already credited to
    /// `background_peer_streak` during `bg_wait_peer_started`.
    bg_wait_peer_entries: usize,
    /// Accumulated peer-active duration while background D2H waited since the
    /// last background wave (capped at [`MAX_BG_PEER_BUSY_CREDIT`]).
    bg_peer_busy: Duration,
    /// Wall-clock deadline for continuing multi-quantum urgent background waves.
    bg_wave_deadline: Option<Instant>,
}

impl GateInner {
    fn is_background_wave(&self) -> bool {
        self.state.turn == Turn::BackgroundOffload && self.state.offload_wave_remaining > 0
    }

    fn clear_bg_timing(&mut self) {
        self.bg_wait_peer_started = None;
        self.bg_wait_peer_entries = 0;
        self.bg_peer_busy = Duration::ZERO;
        self.bg_wave_deadline = None;
    }

    fn extra_bg_credits_for(elapsed: Duration, entries: usize) -> usize {
        let step_ns = BACKGROUND_PEER_STEP_CREDIT.as_nanos();
        let time_credits = (elapsed.as_nanos() / step_ns).min(usize::MAX as u128) as usize;
        time_credits.saturating_sub(entries)
    }

    fn live_extra_bg_credits(&self) -> usize {
        if self.state.peer_graphs_active == 0 || self.state.background_waiting == 0 {
            return 0;
        }
        let Some(started) = self.bg_wait_peer_started else {
            return 0;
        };
        Self::extra_bg_credits_for(started.elapsed(), self.bg_wait_peer_entries)
    }

    fn sync_wave_deadline_after_arm(&mut self, was_bg_wave: bool) {
        if !was_bg_wave && self.is_background_wave() {
            let peer_busy = std::mem::take(&mut self.bg_peer_busy);
            if self.state.background_urgent && !peer_busy.is_zero() {
                let budget = (peer_busy
                    .saturating_mul(URGENT_BACKGROUND_WAVE_DUTY_NUM)
                    / URGENT_BACKGROUND_WAVE_DUTY_DEN)
                    .min(MAX_URGENT_BACKGROUND_WAVE_DURATION);
                self.bg_wave_deadline = (!budget.is_zero()).then(|| Instant::now() + budget);
            } else {
                self.bg_wave_deadline = None;
            }
        }
    }
}

/// Per-runtime gate serializing offload Copy Engine batches against peer-copy graphs.
///
/// Offload workers on different ranks may hold [`OffloadBatchGuard`] concurrently.
/// Multiple pipelined peer-copy graphs may hold [`PeerGraphGuard`] concurrently.
/// Peer-copy graphs take priority by default, yield a bounded concurrent wave to
/// waiting urgent offload batches after [`MAX_PEER_STREAK_URGENT`] consecutive
/// admissions and to background offload batches after [`MAX_PEER_STREAK_BACKGROUND`]
/// consecutive admissions (or [`MAX_PEER_STREAK_URGENT`] when GPU unpin pressure is
/// active), and fail with a timeout error if an offload batch fails to drain within
/// [`PEER_GRAPH_GATE_TIMEOUT`]. Calling [`Self::poison`] permanently blocks all new
/// admissions and wakes waiting callers with a poisoned error so stranded peer-copy
/// CUDA graphs never overlap host Copy Engine batches.
#[derive(Debug)]
pub struct CopyEngineGate {
    inner: Mutex<GateInner>,
    changed: Condvar,
    epoch: Instant,
    urgent_streak_limit: usize,
    background_streak_limit: usize,
    max_bg_deferrals: usize,
    background_batch_bytes: usize,
    /// Monotonic nanoseconds since `epoch` until which an urgent background
    /// wave may continue across consecutive quanta (`0` disables continuation).
    bg_wave_deadline_ns: AtomicU64,
    background_wait_ns: AtomicU64,
    background_quanta: AtomicU64,
    background_payload_bytes: AtomicU64,
}

impl Default for CopyEngineGate {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyEngineGate {
    pub fn new() -> Self {
        Self::with_limits_and_batch(
            MAX_PEER_STREAK_URGENT,
            MAX_PEER_STREAK_BACKGROUND,
            MAX_URGENT_WAVES_BEFORE_BACKGROUND,
            GATED_BACKGROUND_BATCH_BYTES,
        )
    }

    /// Construct a gate with an optional validated background D2H batch quantum (`1M..=16M`).
    /// When `None`, defaults to [`GATED_BACKGROUND_BATCH_BYTES`] (4 MiB).
    pub fn with_background_batch_bytes(background_batch_bytes: Option<usize>) -> Result<Self> {
        let batch_bytes = match background_batch_bytes {
            Some(bytes) => validate_background_batch_bytes(bytes as u64)?,
            None => GATED_BACKGROUND_BATCH_BYTES,
        };
        Ok(Self::with_limits_and_batch(
            MAX_PEER_STREAK_URGENT,
            MAX_PEER_STREAK_BACKGROUND,
            MAX_URGENT_WAVES_BEFORE_BACKGROUND,
            batch_bytes,
        ))
    }

    #[cfg(test)]
    fn with_limits(
        urgent_streak_limit: usize,
        background_streak_limit: usize,
        max_bg_deferrals: usize,
    ) -> Self {
        Self::with_limits_and_batch(
            urgent_streak_limit,
            background_streak_limit,
            max_bg_deferrals,
            GATED_BACKGROUND_BATCH_BYTES,
        )
    }

    fn with_limits_and_batch(
        urgent_streak_limit: usize,
        background_streak_limit: usize,
        max_bg_deferrals: usize,
        background_batch_bytes: usize,
    ) -> Self {
        debug_assert!(urgent_streak_limit > 0);
        debug_assert!(background_streak_limit >= urgent_streak_limit);
        debug_assert!(max_bg_deferrals > 0);
        debug_assert!(
            (GATED_BACKGROUND_BATCH_MIN_BYTES..=GATED_BACKGROUND_BATCH_MAX_BYTES)
                .contains(&background_batch_bytes)
        );
        Self {
            inner: Mutex::new(GateInner::default()),
            changed: Condvar::new(),
            epoch: Instant::now(),
            urgent_streak_limit,
            background_streak_limit,
            max_bg_deferrals,
            background_batch_bytes,
            bg_wave_deadline_ns: AtomicU64::new(0),
            background_wait_ns: AtomicU64::new(0),
            background_quanta: AtomicU64::new(0),
            background_payload_bytes: AtomicU64::new(0),
        }
    }

    fn publish_bg_wave_deadline(&self, inner: &GateInner) {
        let deadline_ns = if !inner.state.poisoned
            && inner.state.background_urgent
            && inner.state.urgent_waiting == 0
            && inner.state.urgent_active == 0
        {
            inner.bg_wave_deadline.map_or(0, |deadline| {
                deadline
                    .saturating_duration_since(self.epoch)
                    .as_nanos()
                    .min(u64::MAX as u128) as u64
            })
        } else {
            0
        };
        self.bg_wave_deadline_ns.store(deadline_ns, Ordering::Release);
    }

    fn sync_and_publish_bg_wave_deadline(&self, inner: &mut GateInner, was_bg_wave: bool) {
        inner.sync_wave_deadline_after_arm(was_bg_wave);
        self.publish_bg_wave_deadline(inner);
    }

    /// Configured gated background D2H batch quantum in bytes.
    pub fn background_batch_bytes(&self) -> usize {
        self.background_batch_bytes
    }

    /// Lock-free snapshot of background gate condvar wait time, executed quanta,
    /// synchronized payload bytes, and batch limit.
    pub fn stats(&self) -> CopyGateStats {
        CopyGateStats {
            background_wait_ns: self.background_wait_ns.load(Ordering::Relaxed),
            background_quanta: self.background_quanta.load(Ordering::Relaxed),
            background_payload_bytes: self.background_payload_bytes.load(Ordering::Relaxed),
            background_batch_bytes: self.background_batch_bytes as u64,
        }
    }

    fn poisoned_error(inner: &GateInner) -> Error {
        let detail = inner
            .poison_reason
            .as_deref()
            .unwrap_or("peer-copy graph execution failed or did not confirm drain");
        Error::execution(
            ExecutionError::Poisoned,
            format!("CopyEngineGate poisoned: {detail}"),
        )
    }

    /// Permanently poison the gate after a post-commit submission failure or
    /// unconfirmed GPU drain. Wakes all waiting peer and offload callers with an
    /// error and blocks every subsequent admission so dropping Rust leases cannot
    /// launch Copy Engine transfers against live peer-copy CUDA graphs.
    pub fn poison(&self, reason: impl Into<String>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let newly_poisoned = inner.state.poison();
        inner.clear_bg_timing();
        self.publish_bg_wave_deadline(&inner);
        if inner.poison_reason.is_none() {
            inner.poison_reason = Some(reason.into());
        }
        if newly_poisoned {
            self.changed.notify_all();
        }
    }

    /// True once [`Self::poison`] has permanently closed the gate.
    pub fn is_poisoned(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
            .poisoned
    }

    /// Promote or demote waiting background D2H captures between the background
    /// streak budget and the urgent streak budget (for GPU cache unpin pressure,
    /// store capture queue/slab backpressure, or remote pool exports).
    pub fn set_background_urgent(&self, urgent: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let was_bg_wave = inner.is_background_wave();
        if !urgent {
            inner.bg_wave_deadline = None;
        }
        let armed = inner.state.set_background_urgent(
            urgent,
            self.urgent_streak_limit,
            self.background_streak_limit,
            self.max_bg_deferrals,
        );
        self.sync_and_publish_bg_wave_deadline(&mut inner, was_bg_wave);
        if armed {
            self.changed.notify_all();
        }
    }

    /// True when waiting offload batches have earned the next Copy Engine turn so
    /// a pipelined executor should pause submitting additional frames until active
    /// peer-copy frames drain to zero.
    pub fn should_yield_to_offload(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let extra_bg_credits = inner.live_extra_bg_credits();
        inner.state.should_yield_to_offload_with_extra(
            self.urgent_streak_limit,
            self.background_streak_limit,
            extra_bg_credits,
        )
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
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        let was_bg_wave = inner.is_background_wave();
        if inner.state.maybe_arm_offload_wave(
            self.urgent_streak_limit,
            self.background_streak_limit,
            self.max_bg_deferrals,
        ) {
            self.sync_and_publish_bg_wave_deadline(&mut inner, was_bg_wave);
            self.changed.notify_all();
        }
        // Only wait for an offload turn when no peer graph is currently active so
        // a single-threaded pipelined caller can never self-deadlock on its own frame.
        if inner.state.peer_needs_wait() {
            inner.state.peer_graphs_waiting += 1;
            let deadline = Instant::now() + timeout;
            while !inner.state.poisoned && inner.state.peer_needs_wait() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    inner.state.peer_graphs_waiting =
                        inner.state.peer_graphs_waiting.saturating_sub(1);
                    if inner.state.peer_graphs_waiting == 0 {
                        self.changed.notify_all();
                    }
                    return Err(Error::execution(
                        ExecutionError::Drain,
                        format!(
                            "timed out after {timeout:?} waiting for offload Copy Engine batches to drain \
                             (offload_active={}, urgent_waiting={}, background_waiting={}, turn={:?}, wave_remaining={})",
                            inner.state.offload_active(),
                            inner.state.urgent_waiting,
                            inner.state.background_waiting,
                            inner.state.turn,
                            inner.state.offload_wave_remaining,
                        ),
                    ));
                }
                let (guard, wait_res) = self
                    .changed
                    .wait_timeout(inner, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                inner = guard;
                if wait_res.timed_out() && !inner.state.poisoned && inner.state.peer_needs_wait() {
                    continue;
                }
            }
            inner.state.peer_graphs_waiting = inner.state.peer_graphs_waiting.saturating_sub(1);
            if inner.state.poisoned {
                return Err(Self::poisoned_error(&inner));
            }
        }
        inner
            .state
            .enter_peer(self.urgent_streak_limit, self.background_streak_limit);
        if inner.state.background_waiting > 0 {
            inner.bg_wait_peer_started.get_or_insert_with(Instant::now);
            inner.bg_wait_peer_entries = inner.bg_wait_peer_entries.saturating_add(1);
        } else {
            inner.bg_wait_peer_started = None;
            inner.bg_wait_peer_entries = 0;
        }
        Ok(PeerGraphGuard {
            gate: Arc::clone(self),
        })
    }

    fn charge_background_wait(&self, started: Option<Instant>) {
        if let Some(started) = started {
            let waited = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.background_wait_ns.fetch_add(waited, Ordering::Relaxed);
        }
    }

    fn take_offload_lease(&self, inner: &mut GateInner, priority: OffloadPriority) -> OffloadBatchGuard<'_> {
        inner.state.take_offload_lease(priority, self.max_bg_deferrals);
        if priority == OffloadPriority::Urgent {
            self.publish_bg_wave_deadline(inner);
        } else {
            self.background_quanta.fetch_add(1, Ordering::Relaxed);
        }
        OffloadBatchGuard {
            gate: self,
            priority,
            payload_bytes: 0,
        }
    }

    /// Wait until no peer-copy graph is active and this batch is permitted to run
    /// at `priority`, returning the active offload batch lease or a poisoned error.
    pub fn enter_offload_batch(&self, priority: OffloadPriority) -> Result<OffloadBatchGuard<'_>> {
        Ok(self.enter_unless(priority, || false)?.expect("uninterruptible admission"))
    }

    // Pair the queue notification with the predicate check under the gate mutex.
    // The submitter must release the rank queue mutex before taking this one.
    pub(super) fn notify_rank_queue_change(&self) {
        let _inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.changed.notify_all();
    }

    pub(super) fn enter_unless(
        &self,
        priority: OffloadPriority,
        interrupted: impl Fn() -> bool,
    ) -> Result<Option<OffloadBatchGuard<'_>>> {
        self.enter_batch(priority, interrupted, false)
    }

    fn enter_batch(
        &self, priority: OffloadPriority, interrupted: impl Fn() -> bool, sibling: bool,
    ) -> Result<Option<OffloadBatchGuard<'_>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        if inner.state.offload_must_wait(priority) {
            let started = (priority == OffloadPriority::Background).then(Instant::now);
            let was_bg_idle = inner.state.background_waiting == 0;
            inner.state.inc_waiting(priority);
            if priority == OffloadPriority::Urgent {
                self.publish_bg_wave_deadline(&inner);
            }
            if priority == OffloadPriority::Background
                && was_bg_idle
                && inner.state.peer_graphs_active > 0
            {
                inner.bg_wait_peer_started = Some(Instant::now());
                inner.bg_wait_peer_entries = 0;
            }
            #[cfg(test)]
            self.changed.notify_all();
            while !inner.state.poisoned && inner.state.offload_must_wait(priority) {
                if sibling && inner.state.take_sibling_wave() {
                    self.publish_bg_wave_deadline(&inner);
                    return Ok(Some(OffloadBatchGuard {
                        gate: self,
                        priority: OffloadPriority::Background,
                        payload_bytes: 0,
                    }));
                }
                // Withdraw only while ineligible. An armed wave that this waiter
                // can consume must be drained, never left waiting on this rank.
                if interrupted() {
                    inner.state.dec_waiting(priority);
                    if priority == OffloadPriority::Background
                        && inner.state.background_waiting == 0
                    {
                        inner.bg_wait_peer_started = None;
                        inner.bg_wait_peer_entries = 0;
                    }
                    if priority == OffloadPriority::Urgent {
                        self.publish_bg_wave_deadline(&inner);
                    }
                    self.charge_background_wait(started);
                    self.changed.notify_all();
                    return Ok(None);
                }
                inner = self.changed.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
            inner.state.dec_waiting(priority);
            if priority == OffloadPriority::Background && inner.state.background_waiting == 0 {
                inner.bg_wait_peer_started = None;
                inner.bg_wait_peer_entries = 0;
            }
            self.charge_background_wait(started);
            if inner.state.poisoned {
                return Err(Self::poisoned_error(&inner));
            }
        }
        Ok(Some(self.take_offload_lease(&mut inner, priority)))
    }

    // An earned rank turn remains a background waiter even while the rank runs
    // a sibling's CPU decode. It owns neither a copy lease nor GPU resources.
    pub(super) fn enter_earned_capture(
        self: &Arc<Self>,
        ticket: &mut Option<Arc<BackgroundWait>>,
        interrupted: impl Fn() -> bool,
    ) -> Result<Option<OffloadBatchGuard<'_>>> {
        let priority = OffloadPriority::Background;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // Charge only intervals this call spends blocked at the gate: a capture
        // donating its earned turn to a sibling is registered but not blocked.
        let mut started: Option<Instant> = None;
        loop {
            if inner.state.poisoned {
                self.charge_background_wait(started);
                return Err(Self::poisoned_error(&inner));
            }
            if !inner.state.offload_must_wait(priority) {
                if let Some(wait) = ticket.take()
                    && wait.registered.swap(false, Ordering::AcqRel)
                {
                    inner.state.dec_waiting(priority);
                    if inner.state.background_waiting == 0 {
                        inner.bg_wait_peer_started = None;
                        inner.bg_wait_peer_entries = 0;
                    }
                }
                self.charge_background_wait(started);
                return Ok(Some(self.take_offload_lease(&mut inner, priority)));
            }
            if ticket.is_none() {
                let was_bg_idle = inner.state.background_waiting == 0;
                inner.state.inc_waiting(priority);
                if was_bg_idle && inner.state.peer_graphs_active > 0 {
                    inner.bg_wait_peer_started = Some(Instant::now());
                    inner.bg_wait_peer_entries = 0;
                }
                *ticket = Some(Arc::new(BackgroundWait {
                    gate: self.clone(),
                    registered: AtomicBool::new(true),
                }));
                #[cfg(test)]
                self.changed.notify_all();
            }
            if started.is_none() {
                started = Some(Instant::now());
            }
            if interrupted() {
                self.charge_background_wait(started);
                return Ok(None);
            }
            inner = self.changed.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Acquire an active offload batch lease immediately when no peer-copy graph blocks
    /// entry at `priority`; returns `Ok(None)` without waiting or mutating wait/wave
    /// counters otherwise, or `Err` when the gate is terminally poisoned.
    pub fn try_enter_offload_batch(
        &self,
        priority: OffloadPriority,
    ) -> Result<Option<OffloadBatchGuard<'_>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        if inner.state.offload_must_wait(priority) {
            return Ok(None);
        }
        Ok(Some(self.take_offload_lease(&mut inner, priority)))
    }

    /// Non-mutating check of whether an offload batch at `priority` would currently block
    /// behind peer-copy graphs; returns `Err` when the gate is terminally poisoned.
    pub fn would_wait_offload(&self, priority: OffloadPriority) -> Result<bool> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        Ok(inner.state.offload_must_wait(priority))
    }

    /// Wait until at least `count` offload batches (urgent + background) are blocked
    /// inside [`Self::enter_offload_batch`], panicking if `timeout` elapses first.
    #[cfg(test)]
    pub(crate) fn wait_offload_waiting(&self, count: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while inner.state.urgent_waiting + inner.state.background_waiting < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out after {timeout:?} waiting for {count} offload batch(es) at CopyEngineGate \
                 (saw urgent={}, background={})",
                inner.state.urgent_waiting,
                inner.state.background_waiting,
            );
            let (guard, _) = self
                .changed
                .wait_timeout(inner, remaining)
                .unwrap_or_else(|e| e.into_inner());
            inner = guard;
        }
    }

    /// Set a deterministic urgent background wave deadline for barrier-synchronized
    /// CPU tests so thread handoffs cannot race with the 8 ms production wall cap.
    #[cfg(test)]
    pub(crate) fn set_urgent_wave_deadline_for_test(&self, duration: Option<Duration>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.bg_wave_deadline = duration.map(|d| Instant::now() + d);
        self.publish_bg_wave_deadline(&inner);
    }
}

pub(super) struct BackgroundWait {
    gate: Arc<CopyEngineGate>,
    registered: AtomicBool,
}

impl BackgroundWait {
    // The capture cannot consume a reserved wave until its sibling finishes.
    // Charge the sibling's bounded copies to active offload, but do not spend
    // the capture's wave token. Outside that wave the restore has normal urgency.
    pub(super) fn enter_sibling_batch_on<'g>(
        &self,
        gate: &'g Arc<CopyEngineGate>,
    ) -> Result<OffloadBatchGuard<'g>> {
        debug_assert!(Arc::ptr_eq(&self.gate, gate));
        Ok(gate
            .enter_batch(OffloadPriority::Urgent, || false, true)?
            .expect("sibling admission"))
    }

    #[cfg(test)]
    pub(super) fn enter_sibling_batch(&self) -> Result<OffloadBatchGuard<'_>> {
        self.enter_sibling_batch_on(&self.gate)
    }
}

impl Drop for BackgroundWait {
    fn drop(&mut self) {
        if self.registered.swap(false, Ordering::AcqRel) {
            let mut inner = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
            let was_bg_wave = inner.is_background_wave();
            inner.state.cancel_background_wait();
            if inner.state.background_waiting == 0 {
                inner.bg_wait_peer_started = None;
                inner.bg_wait_peer_entries = 0;
            }
            self.gate
                .sync_and_publish_bg_wave_deadline(&mut inner, was_bg_wave);
            self.gate.changed.notify_all();
        }
    }
}

/// Active peer-copy graph lease; dropping resumes paused offload batches once the
/// last active peer-copy graph completes unless the gate has been poisoned.
#[derive(Debug)]
pub struct PeerGraphGuard {
    gate: Arc<CopyEngineGate>,
}

impl PeerGraphGuard {
    /// Poison the underlying [`CopyEngineGate`] terminally before releasing this lease.
    pub fn poison(self, reason: impl Into<String>) {
        self.gate.poison(reason);
        drop(self);
    }
}

impl Drop for PeerGraphGuard {
    fn drop(&mut self) {
        let mut inner = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        let was_bg_wave = inner.is_background_wave();
        let extra_bg_credits = if inner.state.peer_graphs_active <= 1 {
            let elapsed = inner
                .bg_wait_peer_started
                .take()
                .map_or(Duration::ZERO, |started| started.elapsed());
            let entries = std::mem::take(&mut inner.bg_wait_peer_entries);
            if !inner.state.poisoned && inner.state.background_waiting > 0 {
                inner.bg_peer_busy = inner
                    .bg_peer_busy
                    .saturating_add(elapsed)
                    .min(MAX_BG_PEER_BUSY_CREDIT);
                GateInner::extra_bg_credits_for(elapsed, entries)
            } else {
                0
            }
        } else {
            0
        };
        let became_idle = inner.state.exit_peer(
            self.gate.urgent_streak_limit,
            self.gate.background_streak_limit,
            self.gate.max_bg_deferrals,
            extra_bg_credits,
        );
        self.gate
            .sync_and_publish_bg_wave_deadline(&mut inner, was_bg_wave);
        if became_idle {
            self.gate.changed.notify_all();
        }
    }
}

/// Active offload Copy Engine batch lease; dropping unblocks waiting peer-copy
/// graphs once all active offload batches finish.
#[derive(Debug)]
pub struct OffloadBatchGuard<'a> {
    gate: &'a CopyEngineGate,
    priority: OffloadPriority,
    payload_bytes: u64,
}

impl OffloadBatchGuard<'_> {
    /// Accumulate synchronized background D2H payload bytes onto this lease.
    pub(crate) fn record_capture_payload(&mut self, bytes: usize) {
        debug_assert_eq!(self.priority, OffloadPriority::Background);
        self.payload_bytes = self.payload_bytes.saturating_add(bytes as u64);
    }

    /// Release a background lease after its payload DMA has synchronized.
    pub(crate) fn complete_capture(mut self, bytes: usize) {
        self.record_capture_payload(bytes);
    }

    /// Lock-free check of whether this background offload lease may execute
    /// another bounded transfer quantum inside the current urgent wave window
    /// without releasing the gate back to waiting peer-copy graphs.
    ///
    /// Always returns `false` for non-urgent background transfers (preserving
    /// single-quantum low-concurrency decode isolation), whenever an inbound
    /// urgent restore is waiting or active, when the gate is poisoned, or once
    /// the wave's duty-cycle deadline has elapsed.
    pub fn should_continue_wave(&self) -> bool {
        if self.priority != OffloadPriority::Background {
            return false;
        }
        let deadline_ns = self.gate.bg_wave_deadline_ns.load(Ordering::Acquire);
        if deadline_ns == 0 {
            return false;
        }
        let now_ns = self
            .gate
            .epoch
            .elapsed()
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        now_ns < deadline_ns
    }

    /// Release `lease` unless `has_more` is true and [`Self::should_continue_wave`]
    /// permits continuing the active urgent background wave.
    pub(super) fn release_unless_continuing(lease: &mut Option<Self>, has_more: bool) {
        if !has_more || lease.as_ref().is_some_and(|l| !l.should_continue_wave()) {
            *lease = None;
        }
    }

    /// Account for an additional background D2H quantum executed while holding
    /// this lease across an urgent multi-quantum wave.
    pub fn record_continued_quantum(&self) {
        if self.priority == OffloadPriority::Background {
            self.gate.background_quanta.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for OffloadBatchGuard<'_> {
    fn drop(&mut self) {
        if self.priority == OffloadPriority::Background && self.payload_bytes != 0 {
            self.gate
                .background_payload_bytes
                .fetch_add(self.payload_bytes, Ordering::Relaxed);
        }
        let mut inner = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        let was_bg_wave = inner.is_background_wave();
        let notify = inner
            .state
            .exit_offload(self.priority, self.gate.max_bg_deferrals);
        if self.priority == OffloadPriority::Background
            && inner.state.background_active == 0
            && !inner.is_background_wave()
        {
            inner.bg_wave_deadline = None;
        }
        self.gate
            .sync_and_publish_bg_wave_deadline(&mut inner, was_bg_wave);
        if notify {
            self.gate.changed.notify_all();
        }
    }
}

struct UnwindPoison {
    gate: Option<Arc<CopyEngineGate>>,
}

impl UnwindPoison {
    fn new(gate: Option<Arc<CopyEngineGate>>) -> Self {
        Self { gate }
    }

    fn disarm(&mut self) {
        self.gate = None;
    }
}

impl Drop for UnwindPoison {
    fn drop(&mut self) {
        if let Some(gate) = self.gate.take() {
            gate.poison("peer-copy submission panicked while holding CopyEngineGate lease");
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

    pub fn has_gate(&self) -> bool {
        self.copy_gate.is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.guards.is_empty()
    }

    /// Promote or demote waiting background offload captures on the attached gate.
    pub fn set_background_urgent(&self, urgent: bool) {
        if let Some(gate) = &self.copy_gate {
            gate.set_background_urgent(urgent);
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

    /// Execute `submit` while holding a peer-copy lease for `graph` when required.
    ///
    /// Records the lease on `Ok(Some(fence))`, releases it cleanly on `Ok(None)`,
    /// and terminally poisons the attached [`CopyEngineGate`] before releasing the
    /// lease when `submit` returns `Err` with `poison_on_error()` true or panics.
    pub fn with_submit_lease<T, F, P>(
        &mut self,
        graph: usize,
        target: &mut T,
        submit: F,
        poison_on_error: P,
    ) -> Result<Option<Fence>>
    where
        F: FnOnce(&mut T) -> Result<Option<Fence>>,
        P: FnOnce(&T) -> bool,
    {
        let guard = self.enter(graph)?;
        let mut unwind_poison = UnwindPoison::new(
            guard
                .as_ref()
                .map(|g| Arc::clone(&g.gate))
                .or_else(|| (!self.guards.is_empty()).then(|| self.copy_gate.clone()).flatten()),
        );
        let result = submit(target);
        unwind_poison.disarm();
        match result {
            Ok(Some(fence)) => {
                self.track(Some(fence), guard);
                Ok(Some(fence))
            }
            Ok(None) => {
                drop(guard);
                Ok(None)
            }
            Err(error) => {
                if poison_on_error(target) && (guard.is_some() || !self.guards.is_empty()) {
                    self.poison(error.to_string());
                }
                drop(guard);
                Err(error)
            }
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

    /// Terminally poison the attached gate and drop tracked leases without unblocking
    /// waiting offload Copy Engine batches.
    pub fn poison(&mut self, reason: impl Into<String>) {
        if let Some(gate) = &self.copy_gate {
            gate.poison(reason);
        }
        self.guards.clear();
    }

    /// Finalize tracked leases after executor shutdown: release cleanly when GPU drain
    /// is confirmed, or poison [`CopyEngineGate`] terminally before clearing when drain
    /// was not confirmed.
    pub fn finish_shutdown(&mut self, shutdown: &Shutdown) {
        if shutdown.drained {
            self.clear();
        } else {
            let reason = shutdown
                .error
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "executor closed without confirming drain".to_string());
            self.poison(reason);
        }
    }

    /// Release all remaining leases after confirmed executor drain so host-store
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
    fn queued_sibling_finishes_or_sees_poison_without_spending_capture_slot() {
        for poison in [false, true] {
            let gate = Arc::new(CopyEngineGate::new());
            let peer = gate.enter_peer_graph().unwrap();
            let mut ticket = None;
            assert!(gate.enter_earned_capture(&mut ticket, || true).unwrap().is_none());
            drop(peer);
            drop(gate.enter_offload_batch(OffloadPriority::Urgent).unwrap());
            let peer = gate.enter_peer_graph().unwrap();
            gate.set_background_urgent(true);
            let sibling = ticket.as_ref().unwrap().clone();
            let (done, completed) = std::sync::mpsc::channel();
            let worker = thread::spawn(move || {
                done.send(sibling.enter_sibling_batch().map(drop)).unwrap();
            });
            let timeout = Duration::from_secs(3);
            gate.wait_offload_waiting(2, timeout);
            if poison { gate.poison("unconfirmed peer"); }
            drop(peer);
            let result = completed.recv_timeout(timeout).unwrap_or_else(|_| {
                gate.poison("test cleanup");
                panic!("sibling H2D waited behind its capture slot");
            });
            worker.join().unwrap();
            if poison {
                assert!(result.unwrap_err().to_string().contains("unconfirmed peer"));
            } else {
                result.unwrap();
                assert!(gate.would_wait_offload(OffloadPriority::Urgent).unwrap());
            }
            drop(ticket);
            assert_eq!(gate.enter_peer_graph_timeout(Duration::ZERO).is_err(), poison);
            assert_eq!(gate.inner.lock().unwrap().state.background_waiting, 0);
        }
    }

    #[test]
    fn interrupted_capture_withdraws_only_its_own_background_wait() {
        let gate = Arc::new(CopyEngineGate::new());
        let timeout = Duration::from_secs(3);
        let peer = gate.enter_peer_graph().unwrap();
        let inbound = Arc::new(AtomicBool::new(false));
        let (done, result) = std::sync::mpsc::channel();
        let (released, completion) = std::sync::mpsc::channel();
        let other = Arc::clone(&gate);
        let waiting = thread::spawn(move || {
            drop(other.enter_offload_batch(OffloadPriority::Background).unwrap());
            released.send(()).unwrap();
        });
        let shared = Arc::clone(&gate);
        let wake = Arc::clone(&inbound);
        let interrupted = thread::spawn(move || {
            let lease = shared.enter_unless(OffloadPriority::Background, || wake.load(Ordering::Acquire)).unwrap();
            done.send(lease.is_none()).unwrap();
        });
        gate.wait_offload_waiting(2, timeout);
        let pipelined = gate.enter_peer_graph().unwrap();
        drop(pipelined);
        inbound.store(true, Ordering::Release);
        gate.notify_rank_queue_change();
        assert!(result.recv_timeout(timeout).unwrap());
        {
            let inner = gate.inner.lock().unwrap();
            assert_eq!(inner.state.background_waiting, 1);
            assert_eq!(inner.state.background_peer_streak, 1);
            assert_eq!(inner.state.offload_active(), 0);
        }
        drop(peer);
        completion.recv_timeout(timeout).unwrap();
        interrupted.join().unwrap();
        waiting.join().unwrap();
        let inner = gate.inner.lock().unwrap();
        assert_eq!(inner.state.background_waiting, 0);
        assert_eq!(inner.state.offload_wave_remaining, 0);
    }

    #[test]
    fn gated_capture_window_excludes_restores_and_incomplete_leases() {
        use OffloadPriority::{Background, Urgent};
        let gate = Arc::new(CopyEngineGate::new());
        let peer = gate.enter_peer_graph().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| gate.enter_offload_batch(Background).unwrap().complete_capture(4096));
            gate.wait_offload_waiting(1, Duration::from_secs(5));
            let before = gate.stats();
            assert_eq!(
                (before.background_wait_ns, before.background_quanta, before.background_payload_bytes),
                (0, 0, 0)
            );
            drop(peer);
        });
        let first = gate.stats();
        assert!(first.background_wait_ns > 0);
        assert_eq!((first.background_quanta, first.background_payload_bytes), (1, 4096));
        drop(gate.enter_offload_batch(Urgent).unwrap());
        drop(gate.enter_offload_batch(Background).unwrap());
        gate.enter_offload_batch(Background).unwrap().complete_capture(0);
        gate.enter_offload_batch(Background).unwrap().complete_capture(37);
        let after = gate.stats();
        assert_eq!(
            (after.background_wait_ns, after.background_quanta, after.background_payload_bytes),
            (first.background_wait_ns, 4, 4133)
        );
    }

    #[test]
    fn earned_capture_wait_excludes_donated_turns_and_counts_completed_quanta() {
        let gate = Arc::new(CopyEngineGate::new());
        let timeout = Duration::from_secs(5);
        let peer = gate.enter_peer_graph().unwrap();
        // Withdraw immediately: the earned registration persists and the charged
        // interval is monotone (a withdrawn wait completes, it does not vanish).
        let mut ticket = None;
        assert!(gate.enter_earned_capture(&mut ticket, || true).unwrap().is_none());
        assert!(ticket.is_some());
        let donated = gate.stats().background_wait_ns;
        // Registered while the rank lends its turn: not blocked, nothing accrues.
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(gate.stats().background_wait_ns, donated);
        // Re-entry blocks on the held peer; its interval charges background_wait_ns when it ends.
        let blocked = Arc::clone(&gate);
        let mut moved = ticket;
        let worker = thread::spawn(move || {
            let lease = blocked
                .enter_earned_capture(&mut moved, || false)
                .unwrap()
                .expect("lease after peer release");
            lease.complete_capture(97);
        });
        gate.wait_offload_waiting(1, timeout);
        std::thread::sleep(Duration::from_millis(30));
        drop(peer);
        worker.join().unwrap();
        let done = gate.stats();
        assert!(done.background_wait_ns > donated);
        assert_eq!((done.background_quanta, done.background_payload_bytes), (1, 97));
        // A second earned turn cancelled before lease consumption withdraws its
        // registration cleanly and charges only its own blocked interval.
        let peer = gate.enter_peer_graph().unwrap();
        let mut second = None;
        assert!(gate.enter_earned_capture(&mut second, || true).unwrap().is_none());
        assert!(gate.stats().background_wait_ns >= done.background_wait_ns);
        drop(second);
        assert_eq!(gate.inner.lock().unwrap().state.background_waiting, 0);
        drop(peer);
        assert_eq!(
            (gate.stats().background_quanta, gate.stats().background_payload_bytes),
            (1, 97)
        );
    }

    #[test]
    fn offload_batches_run_concurrently_across_ranks() {
        let gate = Arc::new(CopyEngineGate::new());
        let barrier = Arc::new(Barrier::new(2));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    let _guard = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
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

        let g1 = Arc::clone(&gate);
        let started = Arc::clone(&offload_started);
        let release = Arc::clone(&release_offload);
        let first_offload = thread::spawn(move || {
            let _guard = g1.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            started.wait();
            release.wait();
        });
        offload_started.wait();

        let g2 = Arc::clone(&gate);
        let entered = Arc::clone(&peer_entered);
        let peer_ready = Arc::new(Barrier::new(2));
        let peer_release = Arc::new(Barrier::new(2));
        let pr = Arc::clone(&peer_ready);
        let pl = Arc::clone(&peer_release);
        let peer_thread = thread::spawn(move || {
            let guard1 = g2.enter_peer_graph().unwrap();
            let guard2 = g2.enter_peer_graph().unwrap();
            entered.store(true, Ordering::Release);
            pr.wait();
            drop(guard1);
            thread::sleep(Duration::from_millis(20));
            pl.wait();
            drop(guard2);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !peer_entered.load(Ordering::Acquire),
            "peer-copy graph entered while offload batch was active"
        );

        release_offload.wait();
        first_offload.join().unwrap();
        peer_ready.wait();
        assert!(peer_entered.load(Ordering::Acquire));

        let g3 = Arc::clone(&gate);
        let second_entered = Arc::clone(&second_offload_entered);
        let second_offload = thread::spawn(move || {
            let _guard = g3.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            second_entered.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !second_offload_entered.load(Ordering::Acquire),
            "offload batch entered while pipelined peer-copy graph was still active"
        );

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
                        let _guard = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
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
    fn urgent_offload_makes_forward_progress_under_pipelined_peer_graphs() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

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

        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let completed = Arc::clone(&offload_completed);
                thread::spawn(move || {
                    for _ in 0..4 {
                        let _guard = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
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
            "urgent offload starved under 2-frame pipelined peer graphs"
        );
        stop.store(true, Ordering::Release);
        pipeline.join().unwrap();
    }

    #[test]
    fn background_offload_does_not_drain_decode_every_four_steps_and_promotes_under_pressure() {
        let gate = Arc::new(CopyEngineGate::new());
        let peer1 = gate.enter_peer_graph().unwrap();

        let g_bg = Arc::clone(&gate);
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_flag = Arc::clone(&bg_entered);
        let bg_worker = thread::spawn(move || {
            let _guard = g_bg.enter_offload_batch(OffloadPriority::Background).unwrap();
            bg_flag.store(true, Ordering::Release);
        });
        gate.wait_offload_waiting(1, Duration::from_secs(2));

        // 16 consecutive pipelined peer admissions must not trigger should_yield_to_offload
        // for background D2H capture when unpin pressure is absent.
        let mut active = peer1;
        for _ in 0..16 {
            assert!(
                !gate.should_yield_to_offload(),
                "background D2H capture must not drain pipelined decode every 4 steps"
            );
            let next = gate.enter_peer_graph().unwrap();
            drop(active);
            active = next;
        }
        assert!(!bg_entered.load(Ordering::Acquire));

        // Emergency unpin pressure promotes background D2H to the urgent streak immediately
        // because peer_streak (16) already exceeds MAX_PEER_STREAK_URGENT (4).
        gate.set_background_urgent(true);
        assert!(
            gate.should_yield_to_offload(),
            "emergency unpin pressure must promote waiting background D2H to yield immediately"
        );
        drop(active);
        bg_worker.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));
    }

    #[test]
    fn urgent_restore_wave_excludes_background_piggybacking() {
        let gate = Arc::new(CopyEngineGate::new());
        let peer1 = gate.enter_peer_graph().unwrap();

        let g_bg = Arc::clone(&gate);
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_flag = Arc::clone(&bg_entered);
        let bg_worker = thread::spawn(move || {
            let _guard = g_bg.enter_offload_batch(OffloadPriority::Background).unwrap();
            bg_flag.store(true, Ordering::Release);
        });

        let g_urg = Arc::clone(&gate);
        let urg_entered = Arc::new(Barrier::new(2));
        let urg_release = Arc::new(Barrier::new(2));
        let ue = Arc::clone(&urg_entered);
        let ur = Arc::clone(&urg_release);
        let urg_worker = thread::spawn(move || {
            let _guard = g_urg.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            ue.wait();
            ur.wait();
        });

        gate.wait_offload_waiting(2, Duration::from_secs(2));
        // Reach MAX_PEER_STREAK_URGENT while keeping a peer active, then drain.
        let mut active = peer1;
        for _ in 0..MAX_PEER_STREAK_URGENT {
            let next = gate.enter_peer_graph().unwrap();
            drop(active);
            active = next;
        }
        assert!(gate.should_yield_to_offload());
        // Queue a waiting peer so Background does not enter via idle gap after Urgent finishes.
        drop(active);
        urg_entered.wait();

        let g_peer = Arc::clone(&gate);
        let peer_resumed = Arc::new(AtomicBool::new(false));
        let pr = Arc::clone(&peer_resumed);
        let peer_waiter = thread::spawn(move || {
            let _guard = g_peer.enter_peer_graph().unwrap();
            pr.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !bg_entered.load(Ordering::Acquire),
            "background D2H must not piggyback onto an UrgentOffload wave"
        );

        urg_release.wait();
        urg_worker.join().unwrap();
        peer_waiter.join().unwrap();
        assert!(peer_resumed.load(Ordering::Acquire));

        // Once no peer is active or waiting, background runs in the idle gap.
        bg_worker.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));
    }

    #[test]
    fn poison_blocks_waiting_offload_even_after_peer_guard_drops() {
        let gate = Arc::new(CopyEngineGate::new());
        let peer = gate.enter_peer_graph().unwrap();

        let entered = Arc::new(AtomicBool::new(false));
        let workers: Vec<_> = [OffloadPriority::Urgent, OffloadPriority::Background]
            .into_iter()
            .map(|priority| {
                let gate = Arc::clone(&gate);
                let entered = Arc::clone(&entered);
                thread::spawn(move || {
                    let res = gate.enter_offload_batch(priority);
                    if res.is_ok() {
                        entered.store(true, Ordering::Release);
                    }
                    res.err()
                })
            })
            .collect();

        gate.wait_offload_waiting(2, Duration::from_secs(2));
        // Poison the gate before releasing the peer lease (simulating post-commit error).
        peer.poison("post-commit local_submit failed");

        for worker in workers {
            let err = worker
                .join()
                .unwrap()
                .expect("waiting offload must fail with poisoned error");
            assert!(
                err.to_string().contains("CopyEngineGate poisoned"),
                "unexpected error: {err}"
            );
        }
        assert!(
            !entered.load(Ordering::Acquire),
            "offload batch entered after gate poison"
        );
        assert!(gate.is_poisoned());
        assert!(gate.enter_peer_graph().is_err());
        assert!(gate.enter_offload_batch(OffloadPriority::Urgent).is_err());
        assert!(gate.try_enter_offload_batch(OffloadPriority::Urgent).is_err());
        assert!(gate.would_wait_offload(OffloadPriority::Background).is_err());
    }

    #[test]
    fn finish_shutdown_poisons_gate_when_drain_unconfirmed() {
        let gate = Arc::new(CopyEngineGate::new());
        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![true]);
        let g = leases.enter(0).unwrap();
        leases.track(Some(Fence(1)), g);

        let g_off = Arc::clone(&gate);
        let worker = thread::spawn(move || g_off.enter_offload_batch(OffloadPriority::Urgent).err());
        gate.wait_offload_waiting(1, Duration::from_secs(2));

        let unconfirmed = Shutdown {
            drained: false,
            error: Some(Error::execution(
                ExecutionError::Drain,
                "peer rank timed out during drain",
            )),
        };
        leases.finish_shutdown(&unconfirmed);

        let err = worker
            .join()
            .unwrap()
            .expect("waiting offload must abort with poisoned error on unconfirmed drain");
        assert!(err.to_string().contains("peer rank timed out during drain"));
        assert!(gate.is_poisoned());
    }

    #[test]
    fn enter_peer_graph_times_out_without_stranding_gate() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        let err = gate
            .enter_peer_graph_timeout(Duration::from_millis(20))
            .expect_err("peer graph must time out while offload holds the gate");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected timeout error: {err}"
        );
        drop(offload);
        let peer = gate
            .enter_peer_graph_timeout(Duration::from_millis(100))
            .unwrap();
        drop(peer);
        let _offload2 = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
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
        let offload = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        drop(offload);

        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            panic!("simulated panic holding offload batch guard");
        })
        .join();
        let _peer = gate.enter_peer_graph().unwrap();
    }

    #[test]
    fn peer_graph_leases_release_in_fence_order_and_clear_on_confirmed_close() {
        let gate = Arc::new(CopyEngineGate::new());
        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![false, true]);

        assert!(leases.enter(0).unwrap().is_none());

        let g1 = leases.enter(1).unwrap();
        assert!(g1.is_some());
        leases.track(Some(Fence(10)), g1);
        let g2 = leases.enter(1).unwrap();
        assert!(g2.is_some());
        leases.track(Some(Fence(11)), g2);

        leases.release_through(Fence(10));
        let entered = Arc::new(AtomicBool::new(false));
        let g_off = Arc::clone(&gate);
        let ent = Arc::clone(&entered);
        let worker = thread::spawn(move || {
            let _guard = g_off.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            ent.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !entered.load(Ordering::Acquire),
            "offload entered while fence 11 lease was still active"
        );

        leases.finish_shutdown(&Shutdown {
            drained: true,
            error: None,
        });
        worker.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_deferred_ready_drains_active_frames_for_waiting_offload() {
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
                if prepared.is_none() && in_flight.len() < 2 {
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    prepared = Some(fence);
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                    } else {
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
                let _guard = g_off.enter_offload_batch(OffloadPriority::Urgent).unwrap();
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

        let peer = gate.enter_peer_graph().unwrap();
        assert!(
            gate.try_enter_offload_batch(OffloadPriority::Urgent)
                .unwrap()
                .is_none(),
            "try_enter_offload_batch must return None while peer-copy graphs block entry"
        );
        {
            let inner = gate.inner.lock().unwrap();
            assert_eq!(inner.state.offload_active(), 0);
            assert_eq!(inner.state.urgent_waiting, 0);
            assert_eq!(inner.state.background_waiting, 0);
        }
        drop(peer);

        let lease = gate
            .try_enter_offload_batch(OffloadPriority::Urgent)
            .unwrap()
            .expect("uncontended try_enter_offload_batch must succeed");
        assert_eq!(gate.inner.lock().unwrap().state.offload_active(), 1);
        drop(lease);
        assert_eq!(gate.inner.lock().unwrap().state.offload_active(), 0);

        {
            let mut inner = gate.inner.lock().unwrap();
            inner.state.peer_graphs_waiting = 1;
            inner.state.turn = Turn::Peer;
            inner.state.offload_wave_remaining = 0;
        }
        assert!(
            gate.try_enter_offload_batch(OffloadPriority::Urgent)
                .unwrap()
                .is_none()
        );
        {
            let mut inner = gate.inner.lock().unwrap();
            assert_eq!(inner.state.offload_active(), 0);
            assert_eq!(inner.state.urgent_waiting, 0);
            inner.state.peer_graphs_waiting = 0;
        }
    }

    #[test]
    fn sparse_urgent_restores_do_not_reset_background_peer_streak() {
        let gate = CopyEngineGate::with_limits(2, 6, 2);
        let mut state = State::default();
        state.background_waiting = 1;
        state.peer_graphs_waiting = 1;

        // Interleave sparse urgent restores (1 every 2 peer admissions, well below the
        // background streak limit of 6) and verify urgent waves and unqueued urgent
        // leases never zero background_peer_streak.
        for cycle in 0..3 {
            state.urgent_waiting = 1;
            for _ in 0..2 {
                state.enter_peer(gate.urgent_streak_limit, gate.background_streak_limit);
                assert!(state.exit_peer(
                    gate.urgent_streak_limit,
                    gate.background_streak_limit,
                    gate.max_bg_deferrals,
                    0,
                ));
            }
            assert_eq!(
                state.turn,
                Turn::UrgentOffload,
                "cycle {cycle}: urgent wave should arm after urgent_streak_limit peer steps"
            );
            assert_eq!(
                state.background_peer_streak,
                (cycle + 1) * 2,
                "cycle {cycle}: arming UrgentOffload must not reset background_peer_streak"
            );
            state.dec_waiting(OffloadPriority::Urgent);
            state.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
            assert!(state.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals));
            assert_eq!(state.turn, Turn::Peer);

            // An unqueued Urgent lease in a peer-free gap must also preserve background_peer_streak.
            if cycle == 0 {
                state.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                assert!(state.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals));
                assert_eq!(
                    state.background_peer_streak, 2,
                    "unqueued Urgent lease must not reset background_peer_streak"
                );
            }
        }

        // After 6 total peer admissions with no urgent waiter present, Background arms
        // immediately on the next wave check instead of restarting from 0.
        assert_eq!(state.background_peer_streak, 6);
        assert!(state.maybe_arm_offload_wave(
            gate.urgent_streak_limit,
            gate.background_streak_limit,
            gate.max_bg_deferrals,
        ));
        assert_eq!(state.turn, Turn::BackgroundOffload);
        assert_eq!(state.background_peer_streak, 0);
        assert_eq!(state.bg_deferrals, 0);
    }

    #[test]
    fn sustained_urgent_restores_do_not_starve_background_or_emergency_unpin() {
        let gate = CopyEngineGate::with_limits(2, 4, 2);

        // Part A: normal background under continuous urgent_waiting > 0 and active peers
        // wins after at most max_bg_deferrals (2) urgent waves once background_peer_streak
        // reaches 4, without spacing regressions between waves.
        let mut state = State::default();
        state.urgent_waiting = 1;
        state.background_waiting = 1;
        state.peer_graphs_waiting = 1;
        let mut waves = Vec::new();
        for _ in 0..8 {
            state.enter_peer(gate.urgent_streak_limit, gate.background_streak_limit);
            state.exit_peer(
                gate.urgent_streak_limit,
                gate.background_streak_limit,
                gate.max_bg_deferrals,
                0,
            );
            match state.turn {
                Turn::UrgentOffload => {
                    waves.push(Turn::UrgentOffload);
                    state.dec_waiting(OffloadPriority::Urgent);
                    state.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    state.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    state.inc_waiting(OffloadPriority::Urgent);
                }
                Turn::BackgroundOffload => {
                    waves.push(Turn::BackgroundOffload);
                    state.dec_waiting(OffloadPriority::Background);
                    state.take_offload_lease(OffloadPriority::Background, gate.max_bg_deferrals);
                    state.exit_offload(OffloadPriority::Background, gate.max_bg_deferrals);
                    state.inc_waiting(OffloadPriority::Background);
                    break;
                }
                Turn::Peer => {}
            }
        }
        assert_eq!(
            waves,
            vec![
                Turn::UrgentOffload,
                Turn::UrgentOffload,
                Turn::UrgentOffload,
                Turn::BackgroundOffload,
            ],
            "background must earn a bounded wave under sustained urgent waiters"
        );

        // Part B: emergency unpin promotion (background_urgent = true) strictly alternates
        // UrgentOffload and BackgroundOffload waves every urgent_streak_limit peer steps.
        let mut promoted = State::default();
        promoted.urgent_waiting = 1;
        promoted.background_waiting = 1;
        promoted.peer_graphs_waiting = 1;
        promoted.set_background_urgent(
            true,
            gate.urgent_streak_limit,
            gate.background_streak_limit,
            gate.max_bg_deferrals,
        );
        let mut promoted_waves = Vec::new();
        for _ in 0..8 {
            promoted.enter_peer(gate.urgent_streak_limit, gate.background_streak_limit);
            promoted.exit_peer(
                gate.urgent_streak_limit,
                gate.background_streak_limit,
                gate.max_bg_deferrals,
                0,
            );
            match promoted.turn {
                Turn::UrgentOffload => {
                    promoted_waves.push(Turn::UrgentOffload);
                    promoted.dec_waiting(OffloadPriority::Urgent);
                    promoted.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    promoted.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    promoted.inc_waiting(OffloadPriority::Urgent);
                }
                Turn::BackgroundOffload => {
                    promoted_waves.push(Turn::BackgroundOffload);
                    promoted.dec_waiting(OffloadPriority::Background);
                    promoted.take_offload_lease(OffloadPriority::Background, gate.max_bg_deferrals);
                    promoted.exit_offload(OffloadPriority::Background, gate.max_bg_deferrals);
                    promoted.inc_waiting(OffloadPriority::Background);
                }
                Turn::Peer => {}
            }
        }
        assert_eq!(
            promoted_waves,
            vec![
                Turn::UrgentOffload,
                Turn::BackgroundOffload,
                Turn::UrgentOffload,
                Turn::BackgroundOffload,
            ],
            "emergency unpin promotion must strictly alternate waves with sustained urgent restores"
        );

        // Part C: peer-free idle gap with continuous unqueued urgent leases arms a
        // BackgroundOffload wave once bg_deferrals reaches bg_deferral_limit.
        let mut idle = State::default();
        idle.background_waiting = 1;
        idle.urgent_waiting = 1;
        idle.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
        idle.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
        assert_eq!(idle.turn, Turn::Peer);
        idle.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
        idle.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
        assert_eq!(
            idle.turn,
            Turn::BackgroundOffload,
            "peer-free urgent storm must yield to waiting background after max_bg_deferrals"
        );
    }

    #[test]
    fn background_batch_bytes_validates_and_defaults_to_4_mib() {
        let default_gate = CopyEngineGate::new();
        assert_eq!(default_gate.background_batch_bytes(), GATED_BACKGROUND_BATCH_BYTES);
        assert_eq!(
            CopyEngineGate::with_background_batch_bytes(None)
                .unwrap()
                .background_batch_bytes(),
            GATED_BACKGROUND_BATCH_BYTES
        );
        assert_eq!(
            CopyEngineGate::with_background_batch_bytes(Some(1 << 20))
                .unwrap()
                .background_batch_bytes(),
            1 << 20
        );
        assert_eq!(
            CopyEngineGate::with_background_batch_bytes(Some(12 << 20))
                .unwrap()
                .background_batch_bytes(),
            12 << 20
        );
        assert_eq!(
            CopyEngineGate::with_background_batch_bytes(Some(16 << 20))
                .unwrap()
                .background_batch_bytes(),
            16 << 20
        );
        assert!(CopyEngineGate::with_background_batch_bytes(Some(0)).is_err());
        assert!(CopyEngineGate::with_background_batch_bytes(Some((1 << 20) - 1)).is_err());
        assert!(CopyEngineGate::with_background_batch_bytes(Some((16 << 20) + 1)).is_err());
        assert!(validate_background_batch_bytes((1 << 20) - 1).is_err());
        assert!(validate_background_batch_bytes(1 << 20).is_ok());
        assert!(validate_background_batch_bytes(16 << 20).is_ok());
        assert!(validate_background_batch_bytes((16 << 20) + 1).is_err());
    }

    #[test]
    fn copy_gate_stats_track_background_wait_and_quanta() {
        let gate = Arc::new(CopyEngineGate::with_background_batch_bytes(Some(8 << 20)).unwrap());
        assert_eq!(
            gate.stats(),
            CopyGateStats {
                background_wait_ns: 0,
                background_quanta: 0,
                background_payload_bytes: 0,
                background_batch_bytes: 8 << 20,
            }
        );

        let peer = gate.enter_peer_graph().unwrap();
        let bg_gate = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let _lease = bg_gate
                .enter_offload_batch(OffloadPriority::Background)
                .unwrap();
        });
        gate.wait_offload_waiting(1, Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(2));
        drop(peer);
        worker.join().unwrap();

        // Urgent leases must not increment background quanta.
        let _urgent = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        drop(_urgent);

        let stats = gate.stats();
        assert_eq!(stats.background_quanta, 1);
        assert!(stats.background_wait_ns > 0);
        assert_eq!(stats.background_batch_bytes, 8 << 20);
    }

    #[test]
    fn long_peer_graph_credits_background_streak_and_yields_without_changing_fast_steps() {
        // Fast decode steps (0 extra credits) still require background_streak_limit steps.
        assert_eq!(GateInner::extra_bg_credits_for(Duration::from_millis(3), 1), 0);
        assert_eq!(GateInner::extra_bg_credits_for(Duration::from_millis(7), 2), 0);
        // A 24 ms mixed prefill+decode graph (1 admission) earns 6 - 1 = 5 extra credits.
        assert_eq!(GateInner::extra_bg_credits_for(Duration::from_millis(24), 1), 5);

        let gate = Arc::new(CopyEngineGate::with_limits(4, 16, 2));
        gate.set_background_urgent(true);
        let peer = gate.enter_peer_graph().unwrap();
        let bg_gate = Arc::clone(&gate);
        let worker = std::thread::spawn(move || {
            let lease = bg_gate
                .enter_offload_batch(OffloadPriority::Background)
                .unwrap();
            let continued = lease.should_continue_wave();
            if continued {
                lease.record_continued_quantum();
            }
            continued
        });
        gate.wait_offload_waiting(1, Duration::from_secs(2));
        // Hold the single peer graph for >= 20 ms (>= 4 nominal 4 ms credits),
        // enough to trigger urgent yield after a single long peer graph and arm
        // a bounded urgent wave deadline (~4 ms).
        std::thread::sleep(Duration::from_millis(22));
        assert!(
            gate.should_yield_to_offload(),
            "a long peer graph exceeding urgent credit time must signal yield"
        );
        drop(peer);
        let continued = worker.join().unwrap();
        assert!(
            continued,
            "urgent background wave armed after a long peer burst must allow multi-quantum continuation"
        );
        assert_eq!(gate.stats().background_quanta, 2);

        // Two overlapping pipelined peer graphs (`peer_graphs_active == 2`):
        // intermediate drop does not credit early, `bg_wait_peer_entries` subtracts
        // both admissions, and final drop applies elapsed peer-time credits cleanly.
        let gate2 = Arc::new(CopyEngineGate::with_limits(4, 16, 2));
        gate2.set_background_urgent(true);
        let peer_a = gate2.enter_peer_graph().unwrap();
        let bg_gate2 = Arc::clone(&gate2);
        let worker2 = std::thread::spawn(move || {
            bg_gate2
                .enter_offload_batch(OffloadPriority::Background)
                .unwrap()
                .should_continue_wave()
        });
        gate2.wait_offload_waiting(1, Duration::from_secs(2));
        // Second overlapping peer enters while background is already waiting.
        let peer_b = gate2.enter_peer_graph().unwrap();
        assert_eq!(gate2.inner.lock().unwrap().bg_wait_peer_entries, 1);
        std::thread::sleep(Duration::from_millis(12));
        // First peer exits while second stays active: peer_graphs_active drops 2 -> 1
        // without consuming `bg_wait_peer_started` or arming a background wave yet.
        drop(peer_a);
        assert!(gate2.inner.lock().unwrap().bg_wait_peer_started.is_some());
        std::thread::sleep(Duration::from_millis(12));
        assert!(
            gate2.should_yield_to_offload(),
            "24 ms across 2 pipelined peers must exceed urgent 4-credit threshold"
        );
        drop(peer_b);
        assert!(
            worker2.join().unwrap(),
            "final overlapping peer drop must arm urgent wave deadline from accumulated busy time"
        );
    }

    #[test]
    fn urgent_wave_continuation_respects_non_urgent_mode_urgent_waiters_and_deadline() {
        let gate = Arc::new(CopyEngineGate::with_limits(2, 4, 2));

        // Non-urgent background leases never extend across multiple quanta, preserving
        // single-quantum low-concurrency decode isolation.
        let lease = gate.enter_offload_batch(OffloadPriority::Background).unwrap();
        assert!(!lease.should_continue_wave());
        drop(lease);

        // Urgent leases (inbound H2D) never report background wave continuation.
        let urgent_lease = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        assert!(!urgent_lease.should_continue_wave());
        drop(urgent_lease);

        // Armed urgent wave with a waiting peer continues only until an urgent restore
        // arrives (waiting OR admitted immediately), urgency demotes, the gate poisons,
        // or the deadline expires.
        gate.set_background_urgent(true);
        let lease = gate.enter_offload_batch(OffloadPriority::Background).unwrap();
        gate.set_urgent_wave_deadline_for_test(Some(Duration::from_secs(5)));
        assert!(lease.should_continue_wave());

        // Immediate urgent H2D restore admission via `enter_offload_batch(Urgent)` and
        // `try_enter_offload_batch(Urgent)` (peer_graphs_waiting == 0, urgent_waiting == 0)
        // must immediately stop background wave continuation while `urgent_active > 0`.
        let active_urgent = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        assert!(
            !lease.should_continue_wave(),
            "immediate enter_offload_batch(Urgent) must halt background wave continuation"
        );
        drop(active_urgent);
        assert!(
            lease.should_continue_wave(),
            "releasing urgent restore while urgent wave remains unexpired restores continuation"
        );

        let try_urgent = gate
            .try_enter_offload_batch(OffloadPriority::Urgent)
            .unwrap()
            .expect("peer-free try_enter_offload_batch(Urgent) must succeed");
        assert!(
            !lease.should_continue_wave(),
            "immediate try_enter_offload_batch(Urgent) must halt background wave continuation"
        );
        drop(try_urgent);
        assert!(lease.should_continue_wave());

        // A queued inbound H2D restore (urgent_waiting > 0) also stops continuation.
        {
            let mut inner = gate.inner.lock().unwrap();
            inner.state.peer_graphs_waiting = 1;
            inner.state.urgent_waiting = 1;
            gate.publish_bg_wave_deadline(&inner);
        }
        assert!(!lease.should_continue_wave());
        {
            let mut inner = gate.inner.lock().unwrap();
            inner.state.urgent_waiting = 0;
            gate.publish_bg_wave_deadline(&inner);
        }
        assert!(lease.should_continue_wave());

        // Demoting background urgency clears the wave deadline immediately.
        gate.set_background_urgent(false);
        assert!(!lease.should_continue_wave());

        // Re-promoting with an already-expired deadline must never continue,
        // even when no peer graph is currently waiting (uncontended gaps re-enter
        // through enter_offload_batch without bypassing the wave bound).
        gate.set_background_urgent(true);
        gate.set_urgent_wave_deadline_for_test(Some(Duration::ZERO));
        assert!(!lease.should_continue_wave());
        gate.inner.lock().unwrap().state.peer_graphs_waiting = 0;
        assert!(!lease.should_continue_wave());

        // An active unexpired deadline still stops immediately when poisoned.
        gate.set_urgent_wave_deadline_for_test(Some(Duration::from_secs(5)));
        assert!(lease.should_continue_wave());
        gate.poison("test poison");
        assert!(!lease.should_continue_wave());
        drop(lease);
    }

    #[test]
    fn copy_engine_gate_matches_model() {
        use std::collections::{BTreeSet, HashSet};

        const MAX_PEERS: usize = 2;
        const MAX_OFFLOAD: usize = 2;
        const MODEL_URGENT_STREAK: usize = 2;
        const MODEL_BG_STREAK: usize = 4;
        const MODEL_MAX_BG_DEFERRALS: usize = 2;

        type GateProjection = [u64; 14];
        type GateAction = [u64; 3];

        fn project(s: &State) -> GateProjection {
            [
                s.peer_graphs_active as u64,
                s.peer_graphs_waiting as u64,
                s.urgent_active as u64,
                s.background_active as u64,
                s.urgent_waiting as u64,
                s.background_waiting as u64,
                u64::from(s.background_urgent),
                s.urgent_peer_streak.min(MODEL_URGENT_STREAK) as u64,
                s.background_peer_streak.min(MODEL_BG_STREAK) as u64,
                s.bg_deferrals.min(MODEL_MAX_BG_DEFERRALS) as u64,
                match s.turn {
                    Turn::Peer => 0,
                    Turn::UrgentOffload => 1,
                    Turn::BackgroundOffload => 2,
                },
                s.offload_wave_remaining as u64,
                u64::from(s.poisoned),
                u64::from(s.unconfirmed_peer_live),
            ]
        }

        fn canonical(mut s: State) -> State {
            s.urgent_peer_streak = s.urgent_peer_streak.min(MODEL_URGENT_STREAK);
            s.background_peer_streak = s.background_peer_streak.min(MODEL_BG_STREAK);
            s.bg_deferrals = s.bg_deferrals.min(MODEL_MAX_BG_DEFERRALS);
            s
        }

        // Park one real capture, then wake its registered waiter in the reached
        // gate state. The rank predicate and the state become visible together
        // under the gate mutex; a spurious wake cannot change their ordering.
        fn interrupt_waiter(gate: &CopyEngineGate, current: &State) -> (u64, State) {
            let background = OffloadPriority::Background;
            gate.inner.lock().unwrap().state = State {
                peer_graphs_active: 1,
                ..State::default()
            };
            let interrupted = AtomicBool::new(false);
            thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    gate.enter_unless(background, || interrupted.load(Ordering::Relaxed))
                });
                gate.wait_offload_waiting(1, Duration::from_secs(3));
                {
                    let mut inner = gate.inner.lock().unwrap();
                    inner.state = current.clone();
                    interrupted.store(true, Ordering::Relaxed);
                    gate.changed.notify_all();
                }
                let result = worker.join().unwrap();
                let after = gate.inner.lock().unwrap().state.clone();
                let action = if current.poisoned {
                    assert!(result.is_err(), "poison must win over a queue interruption");
                    14
                } else if current.offload_must_wait(background) {
                    assert!(result.unwrap().is_none(), "blocked capture must withdraw without a lease");
                    16
                } else {
                    assert!(result.unwrap().is_some(), "eligible capture must consume its lease");
                    8
                };
                (action, after)
            })
        }

        let gate = Arc::new(CopyEngineGate::with_limits(
            MODEL_URGENT_STREAK,
            MODEL_BG_STREAK,
            MODEL_MAX_BG_DEFERRALS,
        ));
        let initial = State::default();
        let mut visited: HashSet<GateProjection> = HashSet::new();
        let mut queue: VecDeque<State> = VecDeque::from([initial]);
        let mut edges: BTreeSet<(GateProjection, GateAction, GateProjection)> = BTreeSet::new();
        let mut seen_actions = [false; 20];

        while let Some(current) = queue.pop_front() {
            let before = project(&current);
            if !visited.insert(before) {
                continue;
            }
            assert!(
                !(current.peer_graphs_active > 0 && current.offload_active() > 0),
                "mutual exclusion violated in state {current:?}"
            );
            assert!(
                !(current.unconfirmed_peer_live && current.offload_active() > 0),
                "unconfirmed peer live excluded offload violated in state {current:?}"
            );
            {
                let mut inner = gate.inner.lock().unwrap();
                inner.clear_bg_timing();
                inner.state = current.clone();
                gate.publish_bg_wave_deadline(&inner);
            }
            let expected_yield = current.should_yield_to_offload_with_extra(
                MODEL_URGENT_STREAK,
                MODEL_BG_STREAK,
                0,
            );
            assert_eq!(gate.should_yield_to_offload(), expected_yield);

            let mut record = |action_code: u64, arg: u64, next_state: State| {
                let next_state = canonical(next_state);
                let after = project(&next_state);
                seen_actions[action_code as usize] = true;
                edges.insert((before, [action_code, arg, 0], after));
                if !visited.contains(&after) {
                    queue.push_back(next_state);
                }
            };

            if current.background_waiting > 0 {
                let (action, after) = interrupt_waiter(&gate, &current);
                record(action, 1, after);
                let ticket = || Arc::new(BackgroundWait { gate: gate.clone(), registered: AtomicBool::new(true) });
                gate.inner.lock().unwrap().state = current.clone();
                drop(ticket());
                record(17, 0, gate.inner.lock().unwrap().state.clone());

                if !current.poisoned && current.offload_must_wait(OffloadPriority::Background) {
                    gate.inner.lock().unwrap().state = current.clone();
                    let mut wait = Some(ticket());
                    assert!(gate.enter_earned_capture(&mut wait, || true).unwrap().is_none());
                    record(19, 0, gate.inner.lock().unwrap().state.clone());
                }
                if !current.poisoned && current.turn == Turn::BackgroundOffload {
                    if current.offload_active() + current.urgent_waiting + current.background_waiting < MAX_OFFLOAD {
                        gate.inner.lock().unwrap().state = current.clone();
                        let wait = ticket();
                        let guard = wait.enter_sibling_batch().unwrap();
                        record(18, 0, gate.inner.lock().unwrap().state.clone());
                        drop(guard);
                    }
                    if current.urgent_waiting > 0 {
                        let mut state = current.clone();
                        assert!(state.take_sibling_wave());
                        record(18, 1, state);
                    }
                }
            }

            if !current.poisoned {
                // Action 1 / 2: peer immediate enter vs wait.
                if current.peer_graphs_active + current.peer_graphs_waiting < MAX_PEERS {
                    let mut s = current.clone();
                    s.maybe_arm_offload_wave(
                        MODEL_URGENT_STREAK,
                        MODEL_BG_STREAK,
                        MODEL_MAX_BG_DEFERRALS,
                    );
                    if !s.peer_needs_wait() {
                        s.enter_peer(MODEL_URGENT_STREAK, MODEL_BG_STREAK);
                        record(1, 0, s);
                    } else {
                        s.peer_graphs_waiting += 1;
                        record(2, 0, s);
                    }
                }

                // Action 3: waiting peer wakes and acquires lease.
                if current.peer_graphs_waiting > 0 && !current.peer_needs_wait() {
                    let mut s = current.clone();
                    s.peer_graphs_waiting -= 1;
                    s.enter_peer(MODEL_URGENT_STREAK, MODEL_BG_STREAK);
                    record(3, 0, s);
                }

                // Action 4: waiting peer times out.
                if current.peer_graphs_waiting > 0 && current.peer_needs_wait() {
                    let mut s = current.clone();
                    s.peer_graphs_waiting -= 1;
                    record(4, 0, s);
                }

                // Actions 6 / 7 / 8 / 9: offload enter / wait / wake / try_reject for both priorities.
                for (prio_code, priority) in [
                    (0u64, OffloadPriority::Urgent),
                    (1u64, OffloadPriority::Background),
                ] {
                    let total_offload = current.offload_active()
                        + current.urgent_waiting
                        + current.background_waiting;
                    if total_offload < MAX_OFFLOAD {
                        if !current.offload_must_wait(priority) {
                            gate.inner.lock().unwrap().state = current.clone();
                            let guard = gate
                                .try_enter_offload_batch(priority)
                                .unwrap()
                                .expect("try_enter_offload_batch must succeed when !offload_must_wait");
                            let after_state = gate.inner.lock().unwrap().state.clone();
                            std::mem::forget(guard);
                            record(6, prio_code, after_state);
                        } else {
                            let mut s = current.clone();
                            s.inc_waiting(priority);
                            record(7, prio_code, s);
                        }
                    }

                    let waiting_for_prio = match priority {
                        OffloadPriority::Urgent => current.urgent_waiting,
                        OffloadPriority::Background => current.background_waiting,
                    };
                    if waiting_for_prio > 0 && !current.offload_must_wait(priority) {
                        let mut inner = GateInner {
                            state: current.clone(),
                            ..Default::default()
                        };
                        inner.state.dec_waiting(priority);
                        let guard = gate.take_offload_lease(&mut inner, priority);
                        std::mem::forget(guard);
                        record(8, prio_code, inner.state);
                    }

                    if current.offload_must_wait(priority) {
                        gate.inner.lock().unwrap().state = current.clone();
                        assert!(
                            gate.try_enter_offload_batch(priority).unwrap().is_none(),
                            "try_enter_offload_batch must return None when offload_must_wait"
                        );
                        let after_state = gate.inner.lock().unwrap().state.clone();
                        assert_eq!(after_state, current);
                        record(9, prio_code, after_state);
                    }
                }

                // Action 11: toggle background_urgent.
                {
                    let next_urgent = !current.background_urgent;
                    gate.inner.lock().unwrap().state = current.clone();
                    gate.set_background_urgent(next_urgent);
                    let after_state = gate.inner.lock().unwrap().state.clone();
                    record(11, u64::from(next_urgent), after_state);
                }

                // Action 12: terminal poison (post-commit submit error or unconfirmed drain).
                {
                    gate.inner.lock().unwrap().state = current.clone();
                    gate.inner.lock().unwrap().poison_reason = None;
                    gate.poison("model transition");
                    let after_state = gate.inner.lock().unwrap().state.clone();
                    record(12, 0, after_state);
                }
            } else {
                // Action 13: waiting peer aborts on poisoned gate.
                if current.peer_graphs_waiting > 0 {
                    let mut s = current.clone();
                    s.peer_graphs_waiting -= 1;
                    record(13, 0, s);
                }

                // Action 14: waiting offload aborts on poisoned gate.
                if current.urgent_waiting > 0 {
                    let mut s = current.clone();
                    s.dec_waiting(OffloadPriority::Urgent);
                    record(14, 0, s);
                }

                // Action 15: immediate rejection on poisoned gate leaves state unchanged.
                gate.inner.lock().unwrap().state = current.clone();
                assert!(gate.try_enter_offload_batch(OffloadPriority::Urgent).is_err());
                assert!(gate.try_enter_offload_batch(OffloadPriority::Background).is_err());
                assert!(gate.would_wait_offload(OffloadPriority::Urgent).is_err());
                let after_state = gate.inner.lock().unwrap().state.clone();
                assert_eq!(after_state, current);
                record(15, 0, after_state);
            }

            // Action 5: active peer guard drops (valid both before and after poison),
            // including elapsed-time background streak credits when the last peer exits
            // while unpoisoned with waiting background work.
            if current.peer_graphs_active > 0 {
                let max_extra = if current.peer_graphs_active == 1
                    && !current.poisoned
                    && current.background_waiting > 0
                {
                    MODEL_BG_STREAK
                } else {
                    0
                };
                for extra in 0..=max_extra {
                    let mut s = current.clone();
                    s.exit_peer(
                        MODEL_URGENT_STREAK,
                        MODEL_BG_STREAK,
                        MODEL_MAX_BG_DEFERRALS,
                        extra,
                    );
                    record(5, extra as u64, s);
                }
            }

            // Action 10: active offload batch guard drops (by priority).
            if current.urgent_active > 0 {
                let mut s = current.clone();
                s.exit_offload(OffloadPriority::Urgent, MODEL_MAX_BG_DEFERRALS);
                record(10, 0, s);
            }
            if current.background_active > 0 {
                let mut s = current.clone();
                s.exit_offload(OffloadPriority::Background, MODEL_MAX_BG_DEFERRALS);
                record(10, 1, s);
            }
        }

        for code in 1..=19 {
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
}
