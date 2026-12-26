/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-rank threads that move checkpoint bytes between GPU ids and host slabs.
//!
//! Each GPU rank shares one worker thread, one lowest-priority CUDA stream,
//! and one blocking event across all prefix-cache tiers (memory, disk, and
//! pool) through [`RankHub`]. This prevents concurrent host-to-device or
//! device-to-host Copy Engine streams on the same GPU when composite or pooled
//! stores operate concurrently, while prioritizing foreground restores ahead of
//! background captures with bounded anti-starvation.
//!
//! Each thread makes its rank's context current and receives jobs naming page
//! ids, a state slot, and slab addresses. The thread expands ids into device and host
//! addresses from its rank's geometry and the cross-rank [`Layout`], or from
//! its [`RankPart`] for the pool's device addresses, issues
//! batched copies of at most [`BATCH_BYTES`] and [`BATCH_ENTRIES`] per call,
//! records its event, sleeps until the event completes, and replies. A failure
//! is reported only after the stream has drained, so destination ids are
//! quiescent when the scheduler frees them. The model stream never waits on
//! these streams: host-observed completion orders later model work after the
//! copies. When a loaded model contains CUDA graphs with in-graph peer-to-peer
//! Copy Engine nodes, offload batches coordinate with those graphs through
//! [`super::CopyEngineGate`] so host copies never overlap peer-copy graphs on
//! the same devices while leaving single-GPU and non-peer-copy models ungated.
//!
//! Copies within one batch execute in no defined order, so a job may not name
//! a page id or a slab address twice: either would be two writes to one range
//! in one direction.
//!
//! Descriptor arrays are sized at startup for one window and one batch and
//! reused for every job; steady-state jobs allocate nothing on the GPU side
//! and only clone the job message per rank on the submitting thread.

use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, VecDeque},
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use flare_selene::{
    CLOSE_TIMEOUT, CacheGeometry, Direction, Error, Job, JobId, Layout, PageCopier, QUEUE_DEPTH,
    Reply, Result,
    geometry::{RankLayout, invalid},
    slab::{RankPart, SlabPool, WINDOW_PAGES},
};

mod codec;
mod gpu_codec;
pub(crate) use codec::SharedGpuCodecs;
#[cfg(test)]
mod test_backing;
#[cfg(any(feature = "runtime-core", test))]
pub(crate) use gpu_codec::GpuRankCodec;
use crate::cuda::{Event, Stream};

pub use crate::cuda::{BATCH_BYTES, BATCH_ENTRIES};

pub const NICE: i32 = 10;

/// Maximum consecutive inbound (restore) jobs dequeued ahead of queued
/// outbound (capture) jobs on a shared rank worker before yielding one
/// outbound turn so background captures never starve under sustained restores.
const MAX_INBOUND_STREAK: usize = 4;

type RankKey = (usize, i32, usize);

static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

fn next_client_id() -> u64 {
    NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed)
}

struct StartGate {
    done: Mutex<bool>,
    wake: Condvar,
}

impl StartGate {
    fn new() -> Self {
        Self {
            done: Mutex::new(false),
            wake: Condvar::new(),
        }
    }

    fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.wake.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.wake.notify_all();
    }
}

enum HubSlot {
    Starting(Arc<StartGate>),
    Live(Weak<SharedRankWorker>),
}

/// Shares one offload worker thread and one lowest-priority CUDA stream per
/// `(context, device, rank)` across all prefix-cache tiers (memory, disk, and
/// pool) attached to a model.
///
/// Storing only weak worker references ensures dropping the hub or [`Copiers`]
/// factory never keeps worker threads or CUDA codec resources alive once every
/// [`Transfers`] client detaches.
#[derive(Default)]
pub struct RankHub {
    workers: Mutex<HashMap<RankKey, HubSlot>>,
}

impl std::fmt::Debug for RankHub {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = 0usize;
        let mut starting = 0usize;
        for slot in workers.values() {
            match slot {
                HubSlot::Starting(_) => starting += 1,
                HubSlot::Live(worker) if worker.strong_count() > 0 => live += 1,
                HubSlot::Live(_) => {}
            }
        }
        drop(workers);
        f.debug_struct("RankHub")
            .field("live_ranks", &live)
            .field("starting_ranks", &starting)
            .finish()
    }
}

#[derive(Clone)]
struct RankSpec {
    geometry: CacheGeometry,
    layout: RankLayout,
    has_codec: bool,
    /// Selected GPU codec cubin when `has_codec` and `KvCompression::Gpu`.
    gpu_cubin: Option<Arc<Vec<u8>>>,
    /// Weak identity of the attached `CopyEngineGate` (prevents raw-address ABA reuse).
    copy_gate: Option<Weak<super::CopyEngineGate>>,
}

impl RankSpec {
    fn new(
        geometry: CacheGeometry,
        layout: RankLayout,
        has_codec: bool,
        gpu_cubin: Option<Arc<Vec<u8>>>,
        copy_gate: Option<&Arc<super::CopyEngineGate>>,
    ) -> Self {
        let gpu_cubin =
            if has_codec && geometry.placement == flare_selene::offload::KvCompression::Gpu {
                gpu_cubin
            } else {
                None
            };
        Self {
            geometry,
            layout,
            has_codec,
            gpu_cubin,
            copy_gate: copy_gate.map(Arc::downgrade),
        }
    }

    fn matches(&self, other: &Self) -> bool {
        let gate_matches = match (&self.copy_gate, &other.copy_gate) {
            (None, None) => true,
            (Some(a), Some(b)) => a.upgrade().is_some() && Weak::ptr_eq(a, b),
            _ => false,
        };
        let cubin_matches = match (&self.gpu_cubin, &other.gpu_cubin) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || *a == *b,
            _ => false,
        };
        self.geometry == other.geometry
            && self.layout == other.layout
            && self.has_codec == other.has_codec
            && cubin_matches
            && gate_matches
    }
}

/// Position of a gated capture at a synchronized batch boundary. Only the
/// front capture can be suspended; later captures cannot use its codec scratch.
#[derive(Default)]
struct CaptureCursor {
    waiter: RefCell<Option<Arc<super::copy_gate::BackgroundWait>>>,
    pages: Cell<usize>,
    batch: Cell<usize>,
    bytes: Cell<u64>,
    stored: Cell<u64>,
    transform_ns: Cell<u64>,
}

struct RankRequest {
    client_id: u64,
    job: Job,
    part: Option<Arc<RankPart>>,
    decode: Option<flare_selene::codec_copy::DecodeCounters>,
    reply_to: Sender<RankReply>,
    cursor: CaptureCursor,
    active_elapsed: Duration,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OfferError {
    Disconnected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttachOutcome {
    Attached,
    Closing,
    Exited,
}

struct RankQueueState {
    /// Queued restores (`Direction::In`) and captures (`Direction::Out`).
    /// Selene pins immutable published pages for `Out` and freshly allocated free
    /// GPU pages / completed slabs for `In`, so in-flight `In` and `Out` jobs
    /// operate on disjoint pages and slabs, allowing bounded restore priority.
    inbound: VecDeque<RankRequest>,
    outbound: VecDeque<RankRequest>,
    inbound_streak: usize,
    active_clients: usize,
    executing_client: Option<u64>,
    executing_detached: bool,
    closed: bool,
    worker_stopped: bool,
    worker_exited: bool,
    drain_failure: Option<Error>,
}

struct SharedRankWorker {
    rank: usize,
    spec: RankSpec,
    state: Mutex<RankQueueState>,
    wake: Condvar,
    done_wake: Condvar,
    thread: Mutex<Option<JoinHandle<()>>>,
    alive: AtomicBool,
    panicked: AtomicBool,
}

impl SharedRankWorker {
    fn new(rank: usize, spec: RankSpec) -> Self {
        Self {
            rank,
            spec,
            state: Mutex::new(RankQueueState {
                inbound: VecDeque::new(),
                outbound: VecDeque::new(),
                inbound_streak: 0,
                active_clients: 1,
                executing_client: None,
                executing_detached: false,
                closed: false,
                worker_stopped: false,
                worker_exited: false,
                drain_failure: None,
            }),
            wake: Condvar::new(),
            done_wake: Condvar::new(),
            thread: Mutex::new(None),
            alive: AtomicBool::new(true),
            panicked: AtomicBool::new(false),
        }
    }

    fn set_thread(&self, thread: JoinHandle<()>) {
        *self.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(thread);
    }

    fn try_attach(&self, expected: &RankSpec, rank: usize) -> Result<AttachOutcome> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(error) = &state.drain_failure {
            return Err(error.clone());
        }
        if state.worker_exited {
            return Ok(AttachOutcome::Exited);
        }
        if state.closed || state.worker_stopped || self.panicked.load(Ordering::Acquire) {
            return Ok(AttachOutcome::Closing);
        }
        if !self.spec.matches(expected) {
            return Err(invalid(format!(
                "cannot share offload stream on rank {rank} across incompatible cache geometries, codec modules, or copy gates"
            )));
        }
        state.active_clients += 1;
        Ok(AttachOutcome::Attached)
    }

    /// Block until the worker thread has finished draining and dropped all CUDA
    /// resources, ensuring a concurrent reopen never overlaps two streams on one rank.
    fn wait_for_exit(&self, timeout: Duration) -> Result<()> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (state, _) = self.done_wake.wait_timeout_while(state, timeout, |s| !s.worker_exited && s.drain_failure.is_none())
            .unwrap_or_else(|e| e.into_inner());
        if let Some(error) = &state.drain_failure {
            return Err(error.clone());
        }
        if !state.worker_exited {
            return Err(invalid(format!("offload worker for rank {} has not finished teardown", self.rank)));
        }
        Ok(())
    }

    fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    fn offer(&self, request: RankRequest) -> std::result::Result<(), OfferError> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || state.worker_stopped || state.worker_exited {
            return Err(OfferError::Disconnected);
        }
        let notify_gate = request.job.direction == Direction::In && state.inbound.is_empty()
            && state.executing_client.is_some();
        match request.job.direction {
            Direction::In => state.inbound.push_back(request),
            Direction::Out => state.outbound.push_back(request),
        }
        self.wake.notify_one();
        drop(state);
        if notify_gate && let Some(gate) = self.spec.copy_gate.as_ref().and_then(Weak::upgrade) {
            gate.notify_rank_queue_change();
        }
        Ok(())
    }

    fn pop_next(&self) -> Option<RankRequest> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let next = if !state.inbound.is_empty() && !state.outbound.is_empty() {
                if state.inbound_streak < MAX_INBOUND_STREAK {
                    state.inbound_streak += 1;
                    state.inbound.pop_front()
                } else {
                    state.inbound_streak = 0;
                    state.outbound.pop_front()
                }
            } else if !state.inbound.is_empty() {
                state.inbound_streak = 0;
                state.inbound.pop_front()
            } else if !state.outbound.is_empty() {
                state.inbound_streak = 0;
                state.outbound.pop_front()
            } else if state.closed {
                return None;
            } else {
                state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if let Some(mut request) = next {
                if request.job.direction == Direction::In && let Some(front) = state.outbound.front() {
                    request.cursor.waiter.get_mut().clone_from(&front.cursor.waiter.borrow());
                }
                state.executing_client = Some(request.client_id);
                state.executing_detached = false;
                return Some(request);
            }
        }
    }

    /// Non-blocking dequeue of an immediately queued outbound request only when
    /// no inbound restore is waiting and the front capture does not carry a
    /// pre-registered `BackgroundWait` ticket. Keeps an active urgent wave lease
    /// across back-to-back outbound windows without delaying restores or holding
    /// the gate across `wake.wait()`.
    fn try_pop_next_outbound(&self) -> Option<RankRequest> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.inbound.is_empty() {
            return None;
        }
        if state
            .outbound
            .front()
            .is_none_or(|r| r.cursor.waiter.borrow().is_some())
        {
            return None;
        }
        let request = state.outbound.pop_front()?;
        state.inbound_streak = 0;
        state.executing_client = Some(request.client_id);
        state.executing_detached = false;
        Some(request)
    }

    fn interrupt_capture(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.executing_detached || !state.inbound.is_empty()
    }

    fn suspend_capture(&self, request: RankRequest) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.executing_detached {
            if request.cursor.waiter.borrow().is_some() {
                // Service one queued restore, then retry this same batch with
                // its waiter still registered, even if the FIFO was replenished.
                state.inbound_streak = MAX_INBOUND_STREAK - 1;
            }
            state.outbound.push_front(request);
        }
        state.executing_client = None;
        self.done_wake.notify_all();
    }

    fn clear_executing(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.executing_client = None;
        self.done_wake.notify_all();
    }

    /// No fence covers the executing window. Retain its descriptors, codec workspace,
    /// stream and hub identity, but let close observe disconnection without a reply.
    fn retain_undrained<W>(self: &Arc<Self>, worker: W, request: RankRequest, error: Error) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        state.drain_failure = Some(error);
        self.alive.store(false, Ordering::Release);
        self.done_wake.notify_all();
        drop(state);
        std::mem::forget((Arc::clone(self), worker, request.job, request.part));
    }

    /// Phase 1 of client detach: cancel all not-yet-started queued requests for
    /// `client_id` and decrement `active_clients`. Returns `true` when this was
    /// the final client and the caller must join the worker thread.
    fn begin_detach_client(&self, client_id: u64) -> bool {
        let (is_last, executing, dropped_in, dropped_out) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut dropped_in = Vec::new();
            let mut kept_in = VecDeque::with_capacity(state.inbound.len());
            for req in state.inbound.drain(..) {
                if req.client_id == client_id {
                    dropped_in.push(req);
                } else {
                    kept_in.push_back(req);
                }
            }
            state.inbound = kept_in;
            let mut dropped_out = Vec::new();
            let mut kept_out = VecDeque::with_capacity(state.outbound.len());
            for req in state.outbound.drain(..) {
                if req.client_id == client_id {
                    dropped_out.push(req);
                } else {
                    kept_out.push_back(req);
                }
            }
            state.outbound = kept_out;
            let executing = state.executing_client == Some(client_id);
            if executing {
                state.executing_detached = true;
            }
            state.active_clients = state.active_clients.saturating_sub(1);
            let is_last = if state.active_clients == 0 && !state.closed {
                state.closed = true;
                self.alive.store(false, Ordering::Release);
                self.wake.notify_all();
                true
            } else {
                false
            };
            (is_last, executing, dropped_in, dropped_out)
        };
        if executing && let Some(gate) = self.spec.copy_gate.as_ref().and_then(Weak::upgrade) {
            gate.notify_rank_queue_change();
        }
        drop(dropped_in);
        drop(dropped_out);
        is_last
    }

    /// Phase 2 of client detach: wait until any in-flight request for `client_id`
    /// is quiescent (and join the worker thread when `is_last` is true).
    fn finish_detach_client(&self, client_id: u64, is_last: bool, deadline: Instant) -> Result<()> {
        let thread = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        if thread.as_ref().is_some_and(|t| t.thread().id() == std::thread::current().id()) {
            return Err(invalid("offload worker cannot wait for its own exit"));
        }
        let join = is_last && thread.is_some();
        drop(thread);
        let busy = |s: &RankQueueState| !s.worker_exited && (join || s.executing_client == Some(client_id));
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (state, _) = self.done_wake.wait_timeout_while(state,
            deadline.saturating_duration_since(Instant::now()), |s| s.drain_failure.is_none() && busy(s))
            .unwrap_or_else(|e| e.into_inner());
        if let Some(error) = &state.drain_failure {
            return Err(error.clone());
        }
        if busy(&state) {
            return Err(invalid(format!("offload worker for rank {} did not finish detach", self.rank)));
        }
        drop(state);
        let handle = if join { self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() } else { None };
        if handle.is_some_and(|thread| thread.join().is_err()) || self.panicked.load(Ordering::Acquire) {
            return Err(invalid(format!("offload thread for rank {} panicked", self.rank)));
        }
        Ok(())
    }

    /// Mark the worker exited after all CUDA resources have dropped, and publish
    /// terminal error replies for any remaining queued requests so waiting
    /// `poll()` and `close()` calls never strand or block until `CLOSE_TIMEOUT`.
    fn mark_exited(&self, panicked: bool) {
        self.alive.store(false, Ordering::Release);
        if panicked {
            self.panicked.store(true, Ordering::Release);
        }
        let (drained_in, drained_out) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.worker_stopped = true;
            state.worker_exited = true;
            state.executing_client = None;
            let drained_in = std::mem::take(&mut state.inbound);
            let drained_out = std::mem::take(&mut state.outbound);
            self.wake.notify_all();
            self.done_wake.notify_all();
            (drained_in, drained_out)
        };
        let reason = if panicked {
            format!("offload thread for rank {} panicked", self.rank)
        } else {
            format!("offload thread for rank {} stopped", self.rank)
        };
        for request in drained_in.into_iter().chain(drained_out) {
            let _ = request.reply_to.send(RankReply {
                id: request.job.id,
                window: request.job.window,
                rank: self.rank,
                result: Err(invalid(reason.clone())),
                bytes: 0,
                active_elapsed: Duration::ZERO,
            });
        }
    }
}

/// Guard declared at the top of each rank worker thread so `RankWorker` (and
/// all CUDA streams, events, and GPU codec workspaces) drops before
/// `worker_exited` wakes waiting reopens or detaching clients.
struct WorkerExitGuard {
    worker: Arc<SharedRankWorker>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        self.worker.mark_exited(std::thread::panicking());
    }
}

pub struct Transfers {
    client_id: u64,
    decode: Option<flare_selene::codec_copy::DecodeCounters>,
    profile: Option<[u8; 32]>,
    receive_profiles: Vec<[u8; 32]>,
    async_host_codec: Option<flare_selene::codec_copy::HostEncoder>,
    layout: Layout,
    ranks: Vec<RankHandle>,
    reply_sender: Option<Sender<RankReply>>,
    receiver: Receiver<RankReply>,
    pending: HashMap<(JobId, u32), Pending>,
    detach_error: Option<Error>,
}

struct RankHandle {
    client_id: u64,
    worker: Option<Arc<SharedRankWorker>>,
    part: Option<Arc<RankPart>>,
    /// Jobs sent by this client to this rank whose replies have not been received.
    outstanding: usize,
}

impl Drop for RankHandle {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let is_last = worker.begin_detach_client(self.client_id);
            let _ = worker.finish_detach_client(self.client_id, is_last, Instant::now() + CLOSE_TIMEOUT);
        }
    }
}

struct RankReply {
    id: JobId,
    window: u32,
    rank: usize,
    result: Result<()>,
    bytes: u64,
    active_elapsed: Duration,
}

struct Pending {
    direction: Direction,
    remaining: usize,
    bytes: u64,
    error: Option<Error>,
    started: Instant,
    active_elapsed: Duration,
}

/// One contiguous copy of at most [`BATCH_BYTES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Descriptor {
    pub destination: u64,
    pub source: u64,
    pub bytes: usize,
}

/// Expand a job's ids into copy descriptors for one rank: pages in job order
/// with planes in geometry order, then the row. A unit larger than
/// [`BATCH_BYTES`] becomes several descriptors. Ids outside the rank's
/// capacities, a null slab address, a page id or slab address named twice, or
/// more than [`WINDOW_PAGES`] pages are rejected without touching the driver.
///
/// `part` resolves a slab identity to this rank's GPU address, with the planes
/// at their offsets relative to the rank's first plane. Without a part, the
/// addresses describe an already GPU-addressable cross-rank record.
#[cfg(test)]
pub(crate) fn expand(
    geometry: &CacheGeometry,
    rank: &RankLayout,
    part: Option<&RankPart>,
    job: &Job,
    descriptors: &mut Vec<Descriptor>,
) -> Result<()> {
    expand_with_limit(geometry, rank, part, job, BATCH_BYTES, descriptors)
}

pub(crate) fn expand_with_limit(
    geometry: &CacheGeometry,
    rank: &RankLayout,
    part: Option<&RankPart>,
    job: &Job,
    max_batch_bytes: usize,
    descriptors: &mut Vec<Descriptor>,
) -> Result<()> {
    descriptors.clear();
    if job.pages.len() > WINDOW_PAGES {
        return Err(invalid(format!(
            "transfer job {} window {} names {} pages; a window holds at most {WINDOW_PAGES}",
            job.id.0,
            job.window,
            job.pages.len()
        )));
    }
    if rank.plane_offsets.len() != geometry.planes.len() {
        return Err(invalid(
            "record layout and cache geometry disagree on the plane count",
        ));
    }
    if (job.replication.pages || job.replication.row)
        && (job.direction != Direction::In || part.is_none())
    {
        return Err(invalid(
            "replicated shares require a registered pool and an inbound job",
        ));
    }
    reject_repeats(job)?;
    for (page, slab) in &job.pages {
        let id = u64::from(page.0);
        if id >= geometry.page_capacity {
            return Err(invalid(format!(
                "page id {id} is outside the cache's {} pages",
                geometry.page_capacity
            )));
        }
        let record = match part {
            Some(part) if job.replication.pages => part.replicated_page(*slab, rank.page_offset)?,
            Some(part) => part
                .page(*slab)?
                .ok_or_else(|| invalid("page slab is outside the transfer pool"))?,
            None => slab_address(*slab)? + rank.page_offset,
        };
        for (plane, offset) in geometry.planes.iter().zip(&rank.plane_offsets) {
            push_unit(
                job.direction,
                plane.unit_address(id),
                record + offset,
                plane.unit_bytes,
                max_batch_bytes,
                descriptors,
            );
        }
    }
    if let Some((slot, slots)) = &job.row {
        let index = u64::from(slot.0);
        if index == 0 || index >= geometry.row_capacity {
            return Err(invalid(format!(
                "state slot {index} is outside the cache's live rows 1..{}",
                geometry.row_capacity
            )));
        }
        if let Some(part) = part {
            let share = if job.replication.row {
                part.record_bytes()
            } else {
                geometry.page_record_bytes()
            };
            let pieces = geometry.row.unit_bytes.div_ceil(share) as usize;
            if slots.len() < pieces {
                return Err(invalid("row slots do not cover the row"));
            }
            for (piece, &slot) in slots.iter().take(pieces).enumerate() {
                let row = if job.replication.row {
                    part.replicated_page(slot, rank.page_offset)?
                } else {
                    part.page(slot)?
                        .ok_or_else(|| invalid("row slot is outside the transfer pool"))?
                };
                let offset = piece as u64 * share;
                push_unit(
                    job.direction,
                    geometry.row.unit_address(index) + offset,
                    row,
                    (geometry.row.unit_bytes - offset).min(share),
                    max_batch_bytes,
                    descriptors,
                );
            }
        } else {
            if slots.len() != 1 {
                return Err(invalid("an unmapped row needs one contiguous address"));
            }
            push_unit(
                job.direction,
                geometry.row.unit_address(index),
                slab_address(slots[0])? + rank.row_offset,
                geometry.row.unit_bytes,
                max_batch_bytes,
                descriptors,
            );
        }
    }
    Ok(())
}

/// A page id or a slab address named twice would place two copies of one
/// range in a batch whose entries execute in no defined order.
fn reject_repeats(job: &Job) -> Result<()> {
    for (index, (page, _)) in job.pages.iter().enumerate() {
        if job.pages[..index]
            .iter()
            .any(|(earlier, _)| earlier == page)
        {
            return Err(invalid(format!(
                "transfer job {} window {} names page id {} twice",
                job.id.0, job.window, page.0
            )));
        }
    }
    let slots = job
        .pages
        .iter()
        .map(|(_, slot)| slot)
        .chain(job.row.iter().flat_map(|(_, slots)| slots));
    for (index, slot) in slots.clone().enumerate() {
        if slots.clone().take(index).any(|earlier| earlier == slot) {
            return Err(invalid(format!(
                "transfer job {} window {} names slot {slot:#x} twice",
                job.id.0, job.window
            )));
        }
    }
    Ok(())
}

fn slab_address(slab: usize) -> Result<u64> {
    if slab == 0 {
        return Err(invalid("transfer job names a null slab address"));
    }
    Ok(slab as u64)
}

fn push_unit(
    direction: Direction,
    device: u64,
    host: u64,
    bytes: u64,
    max_batch_bytes: usize,
    descriptors: &mut Vec<Descriptor>,
) {
    let limit = max_batch_bytes.max(1) as u64;
    let mut offset = 0;
    while offset < bytes {
        let chunk = (bytes - offset).min(limit);
        let (destination, source) = match direction {
            Direction::Out => (host + offset, device + offset),
            Direction::In => (device + offset, host + offset),
        };
        descriptors.push(Descriptor {
            destination,
            source,
            bytes: chunk as usize,
        });
        offset += chunk;
    }
}

/// Merge adjacent contiguous copy descriptors (matching both `source + bytes` and
/// `destination + bytes`, capped at `max_batch_bytes`) to reduce `cuMemcpyBatchAsync_v2`
/// descriptor counts and CPU driver submission overhead.
pub(crate) fn coalesce_descriptors(descriptors: &mut Vec<Descriptor>, max_batch_bytes: usize) {
    if descriptors.len() <= 1 {
        return;
    }
    descriptors.sort_unstable_by_key(|d| (d.source, d.destination));
    let mut write = 0usize;
    for read in 1..descriptors.len() {
        let next = descriptors[read];
        let prev = &mut descriptors[write];
        if prev.source.checked_add(prev.bytes as u64) == Some(next.source)
            && prev.destination.checked_add(prev.bytes as u64) == Some(next.destination)
            && prev.bytes.saturating_add(next.bytes) <= max_batch_bytes
        {
            prev.bytes += next.bytes;
        } else {
            write += 1;
            descriptors[write] = next;
        }
    }
    descriptors.truncate(write + 1);
}

/// End of the longest run of descriptors from `start` that one batched copy may carry.
#[cfg(test)]
pub(crate) fn batch_end(descriptors: &[Descriptor], start: usize) -> usize {
    batch_end_with_limit(descriptors, start, BATCH_BYTES)
}

pub(crate) fn batch_end_with_limit(
    descriptors: &[Descriptor],
    start: usize,
    max_batch_bytes: usize,
) -> usize {
    let mut end = start;
    let mut bytes = 0;
    while end < descriptors.len()
        && end - start < BATCH_ENTRIES
        && bytes + descriptors[end].bytes <= max_batch_bytes
    {
        bytes += descriptors[end].bytes;
        end += 1;
    }
    end
}

pub(super) fn offload_priority(direction: Direction) -> super::OffloadPriority {
    match direction {
        Direction::In => super::OffloadPriority::Urgent,
        Direction::Out => super::OffloadPriority::Background,
    }
}

pub(crate) fn copy_batch_limit_for_gate(
    direction: Direction,
    copy_gate: Option<&super::CopyEngineGate>,
) -> usize {
    if direction == Direction::Out {
        if let Some(gate) = copy_gate {
            return gate.background_batch_bytes().min(BATCH_BYTES);
        }
    }
    BATCH_BYTES
}

/// Lower scheduling priority where the host permits it.
fn lower_priority() {
    crate::os::lower_priority(NICE);
}

/// Wait for every copy issued on `stream` so far, sleeping on `event` where it
/// can be recorded and spinning on the stream otherwise.
pub(super) fn drain_stream(stream: &Stream, event: &Event) -> Result<()> {
    stream.record(event).and_then(|()| event.synchronize())
        .or_else(|_| stream.synchronize()).map_err(Into::into)
}

// Descriptors can be rebuilt from the immutable request after a sibling uses
// the worker scratch. Resume after the last synchronized batch.
fn copy_descriptor_batches(
    descriptors: &[Descriptor],
    limit: usize,
    cursor: Option<&CaptureCursor>,
    mut issue: impl FnMut(&[Descriptor]) -> Result<u64>,
) -> Result<u64> {
    let mut start = cursor.map_or(0, |c| c.batch.get());
    let mut bytes = cursor.map_or(0, |c| c.bytes.get());
    while start < descriptors.len() {
        let end = batch_end_with_limit(descriptors, start, limit);
        if end == start {
            return Err(invalid("copy descriptor exceeds the batch byte limit"));
        }
        bytes += issue(&descriptors[start..end])?;
        start = end;
        if let Some(c) = cursor {
            c.batch.set(end);
            c.bytes.set(bytes);
        }
    }
    Ok(bytes)
}

/// Per-worker view of [`super::CopyEngineGate`] that accumulates time spent
/// blocked waiting for peer-copy graphs to yield so active transfer timing
/// excludes gate wait without changing call-site arity.
pub(super) struct TimedGate<'g, 'r> {
    gate: &'g Arc<super::CopyEngineGate>,
    sibling: Option<&'r super::copy_gate::BackgroundWait>,
    wait: Cell<Duration>,
    capture: Option<(&'r SharedRankWorker, &'r CaptureCursor)>,
    admitted: Cell<bool>,
    paused: Cell<bool>,
}

impl<'g, 'r> TimedGate<'g, 'r> {
    pub(super) fn new(gate: &'g Arc<super::CopyEngineGate>) -> Self {
        Self {
            gate,
            sibling: None,
            wait: Cell::new(Duration::ZERO),
            capture: None,
            admitted: Cell::new(false),
            paused: Cell::new(false),
        }
    }

    fn for_request(
        gate: &'g Arc<super::CopyEngineGate>,
        shared: &'r SharedRankWorker,
        direction: Direction,
        cursor: &'r mut CaptureCursor,
    ) -> Self {
        let mut timed = Self::new(gate);
        match direction {
            Direction::In => timed.sibling = cursor.waiter.get_mut().as_deref(),
            Direction::Out => timed.capture = Some((shared, cursor)),
        }
        timed
    }

    fn cursor(&self) -> Option<&CaptureCursor> {
        self.capture.map(|(_, cursor)| cursor)
    }

    pub(super) fn should_yield_capture(&self) -> bool {
        self.capture
            .is_some_and(|(shared, _)| shared.interrupt_capture())
    }

    fn mark_admitted(&self) {
        self.admitted.set(true);
    }

    pub(super) fn enter_offload_batch(
        &self,
        priority: super::OffloadPriority,
    ) -> Result<super::copy_gate::OffloadBatchGuard<'g>> {
        let wait_started = Instant::now();
        let lease = if let Some((shared, cursor)) = self.capture {
            debug_assert_eq!(priority, super::OffloadPriority::Background);
            if self.admitted.get() && shared.interrupt_capture() && !self.gate.is_poisoned() {
                None
            } else if !self.admitted.get() {
                self.gate.enter_earned_capture(&mut cursor.waiter.borrow_mut(), || shared.interrupt_capture())
                    .map_err(|e| invalid(e.to_string()))?
            } else {
                self.gate.enter_unless(priority, || shared.interrupt_capture())
                    .map_err(|e| invalid(e.to_string()))?
            }
        } else if let Some(waiter) = self.sibling {
            debug_assert_eq!(priority, super::OffloadPriority::Urgent);
            Some(
                waiter
                    .enter_sibling_batch_on(self.gate)
                    .map_err(|e| invalid(e.to_string()))?,
            )
        } else {
            Some(self.gate.enter_offload_batch(priority).map_err(|e| invalid(e.to_string()))?)
        };
        self.wait
            .set(self.wait.get().saturating_add(wait_started.elapsed()));
        if let Some(guard) = lease {
            self.admitted.set(true);
            Ok(guard)
        } else {
            // Unwind the batch builders without a completion reply or a codec failure.
            self.paused.set(true);
            Err(invalid("capture yielded before copy engine admission"))
        }
    }

    pub(super) fn try_enter_offload_batch(
        &self,
        priority: super::OffloadPriority,
    ) -> Result<Option<super::copy_gate::OffloadBatchGuard<'g>>> {
        self.gate
            .try_enter_offload_batch(priority)
            .map_err(|e| invalid(e.to_string()))
    }

    pub(super) fn would_wait_offload(&self, priority: super::OffloadPriority) -> Result<bool> {
        self.gate
            .would_wait_offload(priority)
            .map_err(|e| invalid(e.to_string()))
    }

    pub(super) fn gate(&self) -> &super::CopyEngineGate {
        self.gate
    }

    pub(super) fn wait(&self) -> Duration {
        self.wait.get()
    }
}

/// Sequences one or more batched Copy Engine transfers with optional [`TimedGate`]
/// coordination and automatic stream drain on error.
///
/// When `copy_gate` is `Some`, each [`Self::batch`] call synchronizes the batch
/// (draining the stream and poisoning the gate before releasing the lease on drain
/// failure). Non-urgent batches acquire and release an offload lease per call; urgent
/// background waves may retain and carry a single lease across consecutive batches and
/// immediately queued outbound windows via [`Self::with_lease`] and
/// [`Self::finish_returning_lease`] while `should_continue_wave()` holds and no inbound
/// restore or detach interrupts the capture. When `None`, batches enqueue without
/// intermediate syncs and [`Self::finish`] performs one sync at window end; the rank
/// worker drains on error or unwind before completing the request.
pub(super) struct GatedCopies<'a, 'g, 'r> {
    stream: &'a Stream,
    event: &'a Event,
    copy_gate: Option<&'a TimedGate<'g, 'r>>,
    priority: super::OffloadPriority,
    lease: Option<super::copy_gate::OffloadBatchGuard<'g>>,
}

impl<'a, 'g, 'r> GatedCopies<'a, 'g, 'r> {
    pub(super) fn new(
        stream: &'a Stream,
        event: &'a Event,
        copy_gate: Option<&'a TimedGate<'g, 'r>>,
        direction: Direction,
    ) -> Self {
        Self::with_lease(stream, event, copy_gate, direction, None)
    }

    pub(super) fn with_lease(
        stream: &'a Stream,
        event: &'a Event,
        copy_gate: Option<&'a TimedGate<'g, 'r>>,
        direction: Direction,
        lease: Option<super::copy_gate::OffloadBatchGuard<'g>>,
    ) -> Self {
        Self {
            stream,
            event,
            copy_gate,
            priority: offload_priority(direction),
            lease,
        }
    }

    /// # Safety
    /// Every `(destination, source, bytes)` entry must point to live, mapped,
    /// non-overlapping ranges valid for the duration of the copy.
    pub(super) unsafe fn batch(
        &mut self,
        destinations: &[u64],
        sources: &[u64],
        sizes: &[usize],
    ) -> Result<()> {
        if let Some(gate) = self.copy_gate {
            let can_continue = self.priority == super::OffloadPriority::Background
                && !gate.should_yield_capture();
            super::copy_gate::OffloadBatchGuard::release_unless_continuing(
                &mut self.lease,
                can_continue,
            );
            if let Some(lease) = &self.lease {
                gate.mark_admitted();
                lease.record_continued_quantum();
            } else {
                self.lease = Some(gate.enter_offload_batch(self.priority)?);
            }
            let result = (|| -> Result<()> {
                unsafe {
                    self.stream.copy_batch(destinations, sources, sizes)?;
                }
                self.stream.record(self.event)?;
                self.event.synchronize()?;
                Ok(())
            })();
            if result.is_err() && let Err(error) = drain_stream(self.stream, self.event) {
                gate.gate.poison(format!("offload batch did not drain: {error}"));
                return Err(error);
            }
            // Count only fully synchronized D2H payload: failed DMA drains above,
            // a suspended resume skips re-counting via the capture cursor, and an
            // urgent sibling lease never reaches this branch.
            if result.is_ok()
                && self.priority == super::OffloadPriority::Background
                && let Some(lease) = self.lease.as_mut()
            {
                lease.record_capture_payload(sizes.iter().sum());
            }
            super::copy_gate::OffloadBatchGuard::release_unless_continuing(
                &mut self.lease,
                result.is_ok()
                    && self.priority == super::OffloadPriority::Background
                    && !gate.should_yield_capture(),
            );
            result
        } else {
            unsafe {
                self.stream.copy_batch(destinations, sources, sizes)?;
            }
            Ok(())
        }
    }

    pub(super) fn finish(self) -> Result<()> {
        let _ = self.finish_returning_lease()?;
        Ok(())
    }

    pub(super) fn finish_returning_lease(
        mut self,
    ) -> Result<Option<super::copy_gate::OffloadBatchGuard<'g>>> {
        if self.copy_gate.is_none() {
            self.stream.record(self.event)?;
            self.event.synchronize()?;
        }
        Ok(self.lease.take())
    }
}

struct RankWorker {
    codec: Option<codec::RankCodec>,
    rank: usize,
    geometry: CacheGeometry,
    layout: RankLayout,
    copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    stream: Stream,
    event: Event,
    descriptors: Vec<Descriptor>,
    destinations: Vec<u64>,
    sources: Vec<u64>,
    sizes: Vec<usize>,
}

impl RankWorker {
    /// Bind the rank's context to the calling thread and size the descriptor
    /// arrays for one window and one batch.
    #[allow(clippy::too_many_arguments)]
    fn open(
        rank: usize,
        context: usize,
        device: i32,
        geometry: CacheGeometry,
        layout: RankLayout,
        has_codec: bool,
        gpu_cubin: Option<std::sync::Arc<Vec<u8>>>,
        shared_gpu: Option<&codec::SharedGpuCodecs>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    ) -> Result<Self> {
        let stream = Stream::open_lowest_priority(context, device)?;
        let event = stream.blocking_event()?;
        let codec = has_codec
            .then(|| {
                codec::RankCodec::new(
                    rank,
                    context,
                    &stream,
                    &event,
                    &geometry,
                    gpu_cubin.as_deref().map(Vec::as_slice),
                    shared_gpu,
                )
            })
            .transpose()?;
        let min_batch_limit = copy_batch_limit_for_gate(Direction::Out, copy_gate.as_deref()) as u64;
        let chunks = |bytes: u64| bytes.div_ceil(min_batch_limit) as usize;
        let window = geometry
            .planes
            .iter()
            .map(|plane| chunks(plane.unit_bytes))
            .sum::<usize>()
            * WINDOW_PAGES
            + chunks(geometry.row.unit_bytes);
        Ok(Self {
            codec,
            rank,
            geometry,
            layout,
            copy_gate,
            stream,
            event,
            descriptors: Vec::with_capacity(window),
            destinations: Vec::with_capacity(BATCH_ENTRIES),
            sources: Vec::with_capacity(BATCH_ENTRIES),
            sizes: Vec::with_capacity(BATCH_ENTRIES),
        })
    }

    /// Issue every batch of the job, then wait for the last one; returns the bytes copied.
    fn run<'g>(
        &mut self,
        job: &Job,
        part: Option<&RankPart>,
        decode: Option<&flare_selene::codec_copy::DecodeCounters>,
        copy_gate: Option<&TimedGate<'g, '_>>,
        carried_lease: &mut Option<super::copy_gate::OffloadBatchGuard<'g>>,
    ) -> Result<u64> {
        if let Some(window) = &job.codec {
            *carried_lease = None;
            return self
                .codec
                .as_mut()
                .ok_or_else(|| invalid("unqualified codec layout"))?
                .run(
                    self.rank,
                    &self.geometry,
                    &self.layout,
                    &self.stream,
                    &self.event,
                    copy_gate,
                    decode,
                    job,
                    window,
                );
        }
        let batch_limit = copy_batch_limit_for_gate(job.direction, copy_gate.map(TimedGate::gate));
        expand_with_limit(
            &self.geometry,
            &self.layout,
            part,
            job,
            batch_limit,
            &mut self.descriptors,
        )?;
        coalesce_descriptors(&mut self.descriptors, batch_limit);
        let initial_lease = if job.direction == Direction::Out {
            carried_lease.take()
        } else {
            *carried_lease = None;
            None
        };
        let mut copies = GatedCopies::with_lease(
            &self.stream,
            &self.event,
            copy_gate,
            job.direction,
            initial_lease,
        );
        let cursor = copy_gate.and_then(TimedGate::cursor);
        let bytes = copy_descriptor_batches(&self.descriptors, batch_limit, cursor, |batch| {
            let mut bytes = 0u64;
            self.destinations.clear();
            self.sources.clear();
            self.sizes.clear();
            for descriptor in batch {
                self.destinations.push(descriptor.destination);
                self.sources.push(descriptor.source);
                self.sizes.push(descriptor.bytes);
                bytes += descriptor.bytes as u64;
            }
            // SAFETY: Device ranges lie inside the rank's cache allocations by
            // the id checks in `expand`, and the submitting store keeps every
            // slab mapped, registered, and unchanged until this job's reply.
            unsafe {
                copies.batch(&self.destinations, &self.sources, &self.sizes)?;
            }
            Ok(bytes)
        })?;
        *carried_lease = copies.finish_returning_lease()?;
        Ok(bytes)
    }

    /// Wait for every copy issued so far, sleeping on the blocking event where
    /// it can be recorded and spinning on the stream otherwise.
    fn drain(&self) -> Result<()> {
        drain_stream(&self.stream, &self.event)
    }

    fn serve(mut self, shared: &Arc<SharedRankWorker>) {
        let rank = self.rank;
        let copy_gate = self.copy_gate.take();
        serve_rank_requests_with_lease(
            rank,
            shared,
            copy_gate,
            self,
            |worker, job, part, decode, gate, carried| {
                match worker.run(job, part, decode, gate, carried) {
                    Ok(bytes) => (Ok(()), bytes),
                    Err(error) => (Err(error), 0),
                }
            },
            |worker| worker.drain(),
        );
    }
}

/// Worker loop shared by production [`RankWorker::serve`] and CPU tests.
///
/// Measures active per-rank execution time starting after `request` is dequeued
/// from `shared` and ending before sending [`RankReply`], subtracting any time
/// spent blocked in [`TimedGate::enter_offload_batch`] and excluding sibling-tier
/// queue wait. The outer [`WorkerExitGuard`] publishes exit after worker-owned
/// resources have either dropped or been retained for an unconfirmed drain.
#[cfg(test)]
fn serve_rank_requests<W, F, D>(
    rank: usize,
    shared: &Arc<SharedRankWorker>,
    copy_gate: Option<Arc<super::CopyEngineGate>>,
    worker_state: W,
    mut execute: F,
    drain: D,
) where
    F: FnMut(
        &mut W,
        &Job,
        Option<&RankPart>,
        Option<&flare_selene::codec_copy::DecodeCounters>,
        Option<&TimedGate<'_, '_>>,
    ) -> (Result<()>, u64),
    W: 'static,
    D: FnMut(&mut W) -> Result<()>,
{
    serve_rank_requests_with_lease(
        rank,
        shared,
        copy_gate,
        worker_state,
        |worker, job, part, decode, gate, _carried| execute(worker, job, part, decode, gate),
        drain,
    );
}

/// Worker loop shared by production [`RankWorker::serve`] and lease-carry tests.
///
/// Carries an active urgent background wave lease across immediately queued
/// outbound windows via [`SharedRankWorker::try_pop_next_outbound`], always
/// dropping it before blocking on [`SharedRankWorker::pop_next`], on inbound
/// restores, on capture suspension, or on error/unwind (poisoning the gate
/// before releasing any lease if stream drain fails).
fn serve_rank_requests_with_lease<W, F, D>(
    rank: usize,
    shared: &Arc<SharedRankWorker>,
    copy_gate: Option<Arc<super::CopyEngineGate>>,
    mut worker_state: W,
    mut execute: F,
    mut drain: D,
) where
    F: for<'g, 'r> FnMut(
        &mut W,
        &Job,
        Option<&RankPart>,
        Option<&flare_selene::codec_copy::DecodeCounters>,
        Option<&TimedGate<'g, 'r>>,
        &mut Option<super::copy_gate::OffloadBatchGuard<'g>>,
    ) -> (Result<()>, u64),
    W: 'static,
    D: FnMut(&mut W) -> Result<()>,
{
    let gate_ref = copy_gate.as_ref();
    let mut carried: Option<super::copy_gate::OffloadBatchGuard<'_>> = None;
    let mut next_request = shared.pop_next();
    while let Some(mut request) = next_request {
        if request.job.direction != Direction::Out {
            carried = None;
        }
        let started = Instant::now();
        let (outcome, paused, gate_wait) = {
            let timed_gate = gate_ref.map(|gate| {
                TimedGate::for_request(gate, shared, request.job.direction, &mut request.cursor)
            });
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                execute(
                    &mut worker_state,
                    &request.job,
                    request.part.as_deref(),
                    request.decode.as_ref(),
                    timed_gate.as_ref(),
                    &mut carried,
                )
            }));
            let paused = timed_gate.as_ref().is_some_and(|g| g.paused.get());
            let gate_wait = timed_gate.as_ref().map_or(Duration::ZERO, TimedGate::wait);
            (outcome, paused, gate_wait)
        };
        if (outcome.is_err() || (!paused && matches!(&outcome, Ok((Err(_), _)))))
            && let Err(error) = catch_unwind(AssertUnwindSafe(|| drain(&mut worker_state)))
                .unwrap_or_else(|_| Err(invalid("offload drain panicked")))
        {
            let reason = format!("offload stream for rank {rank} did not drain: {error}");
            if let Some(gate) = gate_ref {
                gate.poison(reason.clone());
            }
            drop(carried);
            shared.retain_undrained(worker_state, request, invalid(reason));
            return;
        }
        match outcome {
            Ok((result, bytes)) => {
                request.active_elapsed += started.elapsed().saturating_sub(gate_wait);
                if paused {
                    carried = None;
                    shared.suspend_capture(request);
                    next_request = shared.pop_next();
                    continue;
                }
                let can_carry = result.is_ok()
                    && request.job.direction == Direction::Out
                    && !shared.interrupt_capture();
                super::copy_gate::OffloadBatchGuard::release_unless_continuing(
                    &mut carried,
                    can_carry,
                );
                let active_elapsed = request.active_elapsed;
                let reply = RankReply {
                    id: request.job.id,
                    window: request.job.window,
                    rank,
                    result,
                    bytes,
                    active_elapsed,
                };
                // A dropped client does not terminate the shared rank worker for
                // surviving sibling tiers; exit only when all clients have detached.
                let _ = request.reply_to.send(reply);
                shared.clear_executing();
            }
            Err(payload) => {
                drop(carried);
                // Publish panic only after confirmed drain; reopens wait for teardown.
                shared.alive.store(false, Ordering::Release);
                shared.panicked.store(true, Ordering::Release);
                let _ = request.reply_to.send(RankReply {
                    id: request.job.id,
                    window: request.job.window,
                    rank,
                    result: Err(invalid(format!("offload thread for rank {rank} panicked"))),
                    bytes: 0,
                    active_elapsed: Duration::ZERO,
                });
                shared.clear_executing();
                resume_unwind(payload);
            }
        }
        // Only carry an urgent background wave lease into an immediately queued
        // outbound job when no restore is waiting; always drop before blocking
        // on `shared.pop_next()`.
        next_request = if carried.is_some() {
            if let Some(queued) = shared.try_pop_next_outbound() {
                Some(queued)
            } else {
                carried = None;
                shared.pop_next()
            }
        } else {
            shared.pop_next()
        };
    }
    drop(carried);
}

struct StartSlotGuard<'a> {
    workers: &'a Mutex<HashMap<RankKey, HubSlot>>,
    key: RankKey,
    gate: Arc<StartGate>,
    published: bool,
}

impl StartSlotGuard<'_> {
    fn publish(mut self, worker: &Arc<SharedRankWorker>) {
        let mut map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(self.key, HubSlot::Live(Arc::downgrade(worker)));
        self.published = true;
        drop(map);
        self.gate.finish();
    }
}

impl Drop for StartSlotGuard<'_> {
    fn drop(&mut self) {
        if !self.published {
            let mut map = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(HubSlot::Starting(existing)) = map.get(&self.key)
                && Arc::ptr_eq(existing, &self.gate)
            {
                map.remove(&self.key);
            }
            drop(map);
            self.gate.finish();
        }
    }
}

impl RankHub {
    #[allow(clippy::too_many_arguments)]
    fn attach_or_spawn<F>(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        layout: Layout,
        parts: Vec<Option<RankPart>>,
        gpu_cubins: &[Arc<Vec<u8>>],
        copy_gate: Option<Arc<super::CopyEngineGate>>,
        mut spawn_worker: F,
    ) -> Result<Transfers>
    where
        F: FnMut(
            usize,
            usize,
            i32,
            CacheGeometry,
            RankLayout,
            bool,
            Option<Arc<Vec<u8>>>,
            Arc<SharedRankWorker>,
            Option<Arc<super::CopyEngineGate>>,
        ) -> Result<JoinHandle<()>>,
    {
        if contexts.is_empty() || contexts.len() != geometry.len() {
            return Err(invalid(format!(
                "transfer threads need one context per rank: {} contexts for {} ranks",
                contexts.len(),
                geometry.len()
            )));
        }
        debug_assert_eq!(parts.len(), geometry.len());
        let client_id = next_client_id();
        let (reply_sender, receiver) = mpsc::channel();
        let profile = flare_selene::codec_copy::profile(&geometry);
        let is_gpu = geometry
            .first()
            .is_some_and(|g| g.placement == flare_selene::offload::KvCompression::Gpu);
        let receive_profiles = flare_selene::codec_copy::receive_profiles(&geometry);
        let decode: Option<flare_selene::codec_copy::DecodeCounters> =
            profile.map(|_| Default::default());
        let async_host_codec = if !is_gpu && profile.is_some() {
            geometry.first().and_then(|g| {
                let ([page, row], cpu_profile) =
                    flare_selene::shared::codec_layout::plans_and_profile(
                        g,
                        flare_selene::shared::codec_layout::REVISION_CPU,
                    )
                    .ok()?;
                Some(flare_selene::codec_copy::HostEncoder {
                    profile: cpu_profile,
                    page: std::sync::Arc::new(page),
                    row: std::sync::Arc::new(row),
                    counters: decode.clone(),
                })
            })
        } else {
            None
        };
        let has_codec = decode.is_some();
        let mut transfers = Transfers {
            client_id,
            decode,
            profile,
            receive_profiles,
            async_host_codec,
            layout,
            ranks: Vec::with_capacity(contexts.len()),
            reply_sender: Some(reply_sender),
            receiver,
            pending: HashMap::new(),
            detach_error: None,
        };
        for (rank, ((&(context, device), mut rank_geometry), part)) in
            contexts.iter().zip(geometry).zip(parts).enumerate()
        {
            let rank_layout = transfers.layout.ranks[rank].clone();
            if !has_codec {
                rank_geometry.codec_fields.clear();
            }
            let gpu_cubin = gpu_cubins.get(rank).or_else(|| gpu_cubins.first()).cloned();
            let spec = RankSpec::new(
                rank_geometry.clone(),
                rank_layout.clone(),
                has_codec,
                gpu_cubin.clone(),
                copy_gate.as_ref(),
            );
            let key = (context, device, rank);
            let shared = loop {
                enum Action {
                    Attached(Arc<SharedRankWorker>),
                    WaitStart(Arc<StartGate>),
                    WaitExit(Arc<SharedRankWorker>),
                    Spawn(Arc<StartGate>),
                }
                let action = {
                    let mut workers = self.workers.lock().unwrap_or_else(|e| e.into_inner());
                    match workers.get(&key) {
                        Some(HubSlot::Starting(gate)) => Action::WaitStart(Arc::clone(gate)),
                        Some(HubSlot::Live(weak)) => match weak.upgrade() {
                            Some(existing) => match existing.try_attach(&spec, rank)? {
                                AttachOutcome::Attached => Action::Attached(existing),
                                AttachOutcome::Closing => Action::WaitExit(existing),
                                AttachOutcome::Exited => {
                                    // Old worker already dropped all CUDA resources; replace
                                    // its slot atomically even if old clients still retain an Arc.
                                    let gate = Arc::new(StartGate::new());
                                    workers.insert(key, HubSlot::Starting(Arc::clone(&gate)));
                                    Action::Spawn(gate)
                                }
                            },
                            None => {
                                let gate = Arc::new(StartGate::new());
                                workers.insert(key, HubSlot::Starting(Arc::clone(&gate)));
                                Action::Spawn(gate)
                            }
                        },
                        None => {
                            let gate = Arc::new(StartGate::new());
                            workers.insert(key, HubSlot::Starting(Arc::clone(&gate)));
                            Action::Spawn(gate)
                        }
                    }
                };
                match action {
                    Action::Attached(existing) => break existing,
                    Action::WaitStart(gate) => gate.wait(),
                    Action::WaitExit(existing) => existing.wait_for_exit(CLOSE_TIMEOUT)?,
                    Action::Spawn(gate) => {
                        let slot_guard = StartSlotGuard {
                            workers: &self.workers,
                            key,
                            gate,
                            published: false,
                        };
                        let created = Arc::new(SharedRankWorker::new(rank, spec.clone()));
                        let thread = spawn_worker(
                            rank,
                            context,
                            device,
                            rank_geometry.clone(),
                            rank_layout.clone(),
                            has_codec,
                            gpu_cubin.clone(),
                            Arc::clone(&created),
                            copy_gate.clone(),
                        )?;
                        created.set_thread(thread);
                        slot_guard.publish(&created);
                        break created;
                    }
                }
            };
            transfers.ranks.push(RankHandle {
                client_id,
                worker: Some(shared),
                part: part.map(Arc::new),
                outstanding: 0,
            });
        }
        Ok(transfers)
    }
}

impl Transfers {
    #[allow(clippy::too_many_arguments)]
    fn start_parts(
        hub: &RankHub,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        layout: Layout,
        parts: Vec<Option<RankPart>>,
        gpu_cubins: &[std::sync::Arc<Vec<u8>>],
        shared_gpu: Option<codec::SharedGpuCodecs>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    ) -> Result<Self> {
        hub.attach_or_spawn(
            contexts,
            geometry,
            layout,
            parts,
            gpu_cubins,
            copy_gate,
            |rank,
             context,
             device,
             rank_geometry,
             rank_layout,
             has_codec,
             gpu_cubin,
             shared,
             gate| {
                let shared_gpu_rank = shared_gpu.clone();
                let (ready_sender, ready) = mpsc::channel();
                let thread = std::thread::Builder::new()
                    .name(format!("flare-offload-{rank}"))
                    .spawn(move || {
                        // Declared first so RankWorker and all CUDA stream/event/codec
                        // resources drop before `worker_exited` wakes waiting reopens.
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        let _ = crate::numa::pin_current_thread_for_device(
                            device,
                            &format!("offload-rank-{rank}"),
                        );
                        let worker = match RankWorker::open(
                            rank,
                            context,
                            device,
                            rank_geometry,
                            rank_layout,
                            has_codec,
                            gpu_cubin,
                            shared_gpu_rank.as_ref(),
                            gate,
                        ) {
                            Ok(worker) => worker,
                            Err(error) => {
                                let _ = ready_sender.send(Err(error));
                                return;
                            }
                        };
                        lower_priority();
                        if ready_sender.send(Ok(())).is_err() {
                            return;
                        }
                        worker.serve(&shared);
                    })
                    .map_err(|error| {
                        Error::caused_by(
                            format!("cannot spawn the offload thread for rank {rank}"),
                            error,
                        )
                    })?;
                match ready.recv() {
                    Ok(Ok(())) => Ok(thread),
                    Ok(Err(error)) => {
                        let _ = thread.join();
                        Err(invalid(format!("rank {rank} restore workspace: {error}")))
                    }
                    Err(_) => {
                        let _ = thread.join();
                        Err(invalid(format!(
                            "offload thread for rank {rank} stopped during startup"
                        )))
                    }
                }
            },
        )
    }
}

impl PageCopier for Transfers {
    fn decode_counters(&self) -> Option<flare_selene::codec_copy::DecodeCounters> {
        self.decode.clone()
    }

    fn codec_profile(&self) -> Option<[u8; 32]> {
        self.profile
    }

    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        self.receive_profiles.clone()
    }
    fn async_host_codec(&self) -> Option<flare_selene::codec_copy::HostEncoder> {
        self.async_host_codec.clone()
    }
    fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Queue the job on every rank without waiting.
    ///
    /// `Err` means no rank accepted the job and no reply follows: a rank's
    /// queue already holds [`QUEUE_DEPTH`] jobs, a thread has stopped, `close`
    /// ran, or the (id, window) pair is already in flight. After `Ok`, `poll`
    /// reports one reply once all accepting ranks confirm completion. A refusal
    /// after partial submission contributes an error, not a completion fence
    /// for an accepting rank. An undrained job remains pending through close.
    fn submit(&mut self, job: Job) -> Result<()> {
        let key = (job.id, job.window);
        if self.pending.contains_key(&key) {
            return Err(invalid(format!(
                "transfer job {} window {} is already in flight",
                job.id.0, job.window
            )));
        }
        let Some(reply_sender) = self.reply_sender.as_ref() else {
            return Err(invalid("offload client has closed"));
        };
        for (rank, handle) in self.ranks.iter().enumerate() {
            if !handle.is_alive() {
                return Err(invalid(format!(
                    "offload thread for rank {rank} has stopped"
                )));
            }
            if handle.outstanding >= QUEUE_DEPTH {
                return Err(invalid(format!(
                    "offload queue for rank {rank} holds {QUEUE_DEPTH} jobs"
                )));
            }
        }
        let mut pending = Pending {
            direction: job.direction,
            remaining: self.ranks.len(),
            bytes: 0,
            error: None,
            started: Instant::now(),
            active_elapsed: Duration::ZERO,
        };
        let mut accepted = 0;
        if let Some((last, rest)) = self.ranks.split_last_mut() {
            for (rank, handle) in rest.iter_mut().enumerate() {
                accepted += usize::from(handle.offer(
                    rank,
                    job.clone(),
                    self.decode.clone(),
                    reply_sender.clone(),
                    &mut pending,
                ));
            }
            accepted += usize::from(last.offer(
                rest.len(),
                job,
                self.decode.clone(),
                reply_sender.clone(),
                &mut pending,
            ));
        }
        if accepted == 0 {
            return Err(pending
                .error
                .unwrap_or_else(|| invalid("no offload threads are running")));
        }
        self.pending.insert(key, pending);
        Ok(())
    }

    /// Collect replies whose every rank has completed.
    fn poll(&mut self, replies: &mut Vec<Reply>) {
        while let Ok(reply) = self.receiver.try_recv() {
            self.absorb(reply, replies);
        }
    }

    fn in_flight(&self) -> usize {
        self.pending.len()
    }

    /// Wait up to [`CLOSE_TIMEOUT`] for this client's outstanding jobs,
    /// discarding their replies, then detach from every shared rank worker
    /// (joining the worker thread when this is the final client). Jobs still
    /// outstanding at the timeout leave the client attached and are reported as
    /// an error; dropping `Transfers` cancels queued requests for this client,
    /// waits for any executing request to finish, and joins on final detach.
    fn close(&mut self) -> Result<()> {
        // Drop this client's reply sender so only in-flight requests hold a
        // sender; if all workers stop/panic, recv_timeout wakes immediately.
        self.reply_sender.take();
        let deadline = Instant::now() + CLOSE_TIMEOUT;
        let mut discarded = Vec::new();
        while !self.pending.is_empty() {
            let wait = deadline.saturating_duration_since(Instant::now());
            match self.receiver.recv_timeout(wait) {
                Ok(reply) => self.absorb(reply, &mut discarded),
                Err(RecvTimeoutError::Timeout) => {
                    return Err(invalid(format!(
                        "{} transfer jobs did not complete within {:?}",
                        self.pending.len(),
                        CLOSE_TIMEOUT
                    )));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(invalid(format!(
                        "offload reply channel closed with {} transfer jobs outstanding; their windows remain undrained",
                        self.pending.len()
                    )));
                }
            }
        }
        self.detach_ranks(deadline)
    }
}

impl Transfers {
    /// Detach this client from every rank in two phases: first cancel queued
    /// requests and signal any final-client shutdowns in parallel, then wait
    /// for in-flight quiescence under a shared deadline. Detach every rank even if one fails.
    fn detach_ranks(&mut self, deadline: Instant) -> Result<()> {
        if let Some(error) = &self.detach_error {
            return Err(error.clone());
        }
        let client_id = self.client_id;
        let detached: Vec<_> = self
            .ranks
            .iter_mut()
            .filter_map(|handle| {
                let worker = handle.worker.take()?;
                let is_last = worker.begin_detach_client(client_id);
                Some((worker, is_last))
            })
            .collect();
        let mut result = Ok(());
        for (worker, is_last) in detached {
            result = result.and(worker.finish_detach_client(client_id, is_last, deadline));
        }
        // The handles were consumed; a later close cannot independently prove quiescence.
        self.detach_error = result.as_ref().err().cloned();
        result
    }

    fn absorb(&mut self, reply: RankReply, replies: &mut Vec<Reply>) {
        if let Some(thread) = self.ranks.get_mut(reply.rank) {
            thread.outstanding = thread.outstanding.saturating_sub(1);
        }
        let key = (reply.id, reply.window);
        let Some(pending) = self.pending.get_mut(&key) else {
            return;
        };
        pending.bytes += reply.bytes;
        match reply.result {
            Ok(()) => {
                // Ranks run on independent worker threads and CopyEngineGate may
                // release a late-arriving rank in a subsequent wave, so taking the
                // slowest rank is an allocation-free concurrent-wave approximation
                // of parallel multi-rank active copy duration.
                pending.active_elapsed = pending.active_elapsed.max(reply.active_elapsed);
            }
            Err(error) => {
                pending.error.get_or_insert(error);
            }
        }
        pending.remaining = pending.remaining.saturating_sub(1);
        if pending.remaining > 0 {
            return;
        }
        if let Some(pending) = self.pending.remove(&key) {
            let active_elapsed = pending.error.is_none().then_some(pending.active_elapsed);
            replies.push(Reply {
                id: reply.id,
                window: reply.window,
                direction: pending.direction,
                result: pending.error.map_or(Ok(()), Err),
                bytes: pending.bytes,
                elapsed: pending.started.elapsed(),
                active_elapsed,
            });
        }
    }
}

impl RankHandle {
    fn is_alive(&self) -> bool {
        self.worker
            .as_deref()
            .is_some_and(SharedRankWorker::is_alive)
    }

    /// Send without blocking; a refusal is recorded on `pending` as this rank's reply.
    fn offer(
        &mut self,
        rank: usize,
        job: Job,
        decode: Option<flare_selene::codec_copy::DecodeCounters>,
        reply_to: Sender<RankReply>,
        pending: &mut Pending,
    ) -> bool {
        let request = RankRequest {
            client_id: self.client_id,
            job,
            part: self.part.clone(),
            decode,
            reply_to,
            cursor: CaptureCursor::default(),
            active_elapsed: Duration::ZERO,
        };
        let refusal = match self.worker.as_deref().map(|worker| worker.offer(request)) {
            Some(Ok(())) => {
                self.outstanding += 1;
                return true;
            }
            Some(Err(OfferError::Disconnected)) | None => "its thread has stopped",
        };
        pending.remaining = pending.remaining.saturating_sub(1);
        pending.error.get_or_insert_with(|| {
            invalid(format!(
                "rank {rank} did not accept the transfer job: {refusal}"
            ))
        });
        false
    }
}

impl Drop for Transfers {
    fn drop(&mut self) {
        self.reply_sender.take();
        let _ = self.detach_ranks(Instant::now() + CLOSE_TIMEOUT);
    }
}

#[cfg(test)]
mod lifecycle_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "runtime-core")]
    use flare_selene::testing::pattern as fill;
    use flare_selene::{
        PageId, StateSlotId,
        testing::{geometry, rank_part},
    };

    fn job(direction: Direction) -> Job {
        Job {
            codec: None,
            replication: Default::default(),
            id: JobId(9),
            window: 2,
            direction,
            pages: vec![(PageId(5), 0x10000), (PageId(7), 0x20000)],
            row: Some((StateSlotId(3), vec![0x30000])),
        }
    }

    #[test]
    fn replicated_restores_fan_out_packed_pages_and_rows_through_device_aliases() {
        let geometry = vec![geometry(64, &[("kv", 4096)], 24576); 2];
        let layout = Layout::new(&geometry).unwrap();
        let device = 0x200000;
        let pool = flare_selene::slab::SlabPool::new(layout.page_record_bytes, 8, 0).unwrap();
        let host = pool.slot_address(flare_selene::slab::Slot(0));
        let parts = pool.registered_parts(&layout, device);
        let mut job = Job {
            codec: None,
            id: JobId(1),
            window: 0,
            direction: Direction::In,
            replication: Default::default(),
            pages: vec![(PageId(5), host), (PageId(6), host + 8192)],
            row: Some((StateSlotId(3), (2..8).map(|i| host + i * 8192).collect())),
        };
        for pages in [false, true] {
            job.pages[1].1 = host + if pages { 4096 } else { 8192 };
            for row in [false, true] {
                job.replication = flare_selene::record::Replication { pages, row };
                for rank in 0..2 {
                    let mut descriptors = Vec::new();
                    expand(
                        &geometry[rank],
                        &layout.ranks[rank],
                        Some(&parts[rank]),
                        &job,
                        &mut descriptors,
                    )
                    .unwrap();
                    let offset = layout.ranks[rank].page_offset;
                    for (i, descriptor) in descriptors[..2].iter().enumerate() {
                        let source = if pages {
                            4096 * i as u64
                        } else {
                            8192 * i as u64 + offset
                        };
                        assert_eq!(descriptor.source, device + source);
                        assert_eq!(
                            descriptor.destination,
                            geometry[rank].planes[0].unit_address(5 + i as u64)
                        );
                        assert_eq!(descriptor.bytes, 4096);
                    }
                    let stride = if row { 8192 } else { 4096 };
                    assert_eq!(descriptors.len() as u64, 2 + 24576 / stride);
                    for (piece, descriptor) in descriptors[2..].iter().enumerate() {
                        assert_eq!(
                            descriptor.source,
                            device + 8192 * (piece as u64 + 2) + if row { 0 } else { offset }
                        );
                        assert_eq!(
                            descriptor.destination,
                            geometry[rank].row.unit_address(3) + stride * piece as u64
                        );
                        assert_eq!(descriptor.bytes, stride as usize);
                    }
                    coalesce_descriptors(&mut descriptors, BATCH_BYTES);
                    let first_row = if pages { 1 } else { 2 };
                    assert_eq!(descriptors.len(), first_row + if row { 1 } else { 6 });
                    assert_eq!(descriptors[0].bytes, if pages { 8192 } else { 4096 });
                    assert_eq!(descriptors[first_row].bytes, if row { 24576 } else { 4096 });
                }
            }
        }
        assert!(expand(&geometry[0], &layout.ranks[0], None, &job, &mut Vec::new()).is_err());
        job.direction = Direction::Out;
        assert!(
            expand(
                &geometry[0],
                &layout.ranks[0],
                Some(&parts[0]),
                &job,
                &mut Vec::new()
            )
            .is_err()
        );
    }

    #[test]
    fn dcp3_non_replicated_host_offload_disjoint_rank_offsets() {
        // DCP=3 has 3 ranks with distinct per-rank KV page shards: replication.pages MUST be false
        // so host offload/restore transfers each rank's own disjoint slab slice (never rank 0's).
        let world_size = 3usize;
        let geometry = vec![geometry(384, &[("latent_l20", 36_864), ("index_l20", 8_704)], 24_576); world_size];
        let layout = Layout::new(&geometry).unwrap();
        let pool = flare_selene::slab::SlabPool::new(layout.page_record_bytes, 8, 0).unwrap();
        let host0 = pool.slot_address(flare_selene::slab::Slot(0));
        let host1 = pool.slot_address(flare_selene::slab::Slot(1));

        // Verify all 3 ranks occupy exact BLOCK_BYTES-padded disjoint shares inside each slab record:
        // 36_864 (aligned) + 12_288 (8_704 padded to 4096) = 49_152 bytes per rank.
        let offsets: Vec<u64> = layout.ranks.iter().map(|r| r.page_offset).collect();
        let rank_shares: Vec<u64> = (0..world_size).map(|rank| layout.page_share(rank)).collect();
        assert_eq!(offsets, vec![0, 49_152, 98_304]);
        assert_eq!(rank_shares, vec![49_152, 49_152, 49_152]);
        assert_eq!(layout.page_record_bytes, 147_456);

        for direction in [Direction::Out, Direction::In] {
            let job = Job {
                codec: None,
                replication: flare_selene::record::Replication {
                    pages: false,
                    row: false,
                },
                id: JobId(7),
                window: 0,
                direction,
                pages: vec![(PageId(3), host0), (PageId(9), host1)],
                row: None,
            };

            let mut host_ranges_p0: Vec<(u64, u64)> = Vec::new();
            let mut host_ranges_p1: Vec<(u64, u64)> = Vec::new();
            for rank in 0..world_size {
                let mut descriptors = Vec::new();
                expand(&geometry[rank], &layout.ranks[rank], None, &job, &mut descriptors).unwrap();
                // 2 planes * 2 pages = 4 DMA descriptors per rank.
                assert_eq!(descriptors.len(), 4);
                let host_addr = |d: &Descriptor| match direction {
                    Direction::Out => d.destination,
                    Direction::In => d.source,
                };
                let expected_base0 = (host0 as u64) + layout.ranks[rank].page_offset;
                let expected_base1 = (host1 as u64) + layout.ranks[rank].page_offset;
                // Plane 0 and plane 1 for PageId(3), then plane 0 and plane 1 for PageId(9).
                assert_eq!(host_addr(&descriptors[0]), expected_base0);
                assert_eq!(host_addr(&descriptors[1]), expected_base0 + 36_864);
                assert_eq!(host_addr(&descriptors[2]), expected_base1);
                assert_eq!(host_addr(&descriptors[3]), expected_base1 + 36_864);
                host_ranges_p0.push((expected_base0, expected_base0 + rank_shares[rank]));
                host_ranges_p1.push((expected_base1, expected_base1 + rank_shares[rank]));
            }
            // Confirm zero overlap among the 3 ranks' host slab regions for both pages.
            assert_eq!(host_ranges_p0[0].1, host_ranges_p0[1].0);
            assert_eq!(host_ranges_p0[1].1, host_ranges_p0[2].0);
            assert_eq!(host_ranges_p1[0].1, host_ranges_p1[1].0);
            assert_eq!(host_ranges_p1[1].1, host_ranges_p1[2].0);
        }
    }

    #[test]
    fn registered_parts_use_device_aliases_with_cross_rank_record_strides() {
        let ranks = [
            geometry(64, &[("kv", 8192), ("selector", 100)], 10_000),
            geometry(64, &[("kv", 4096), ("selector", 200)], 5000),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let pool =
            SlabPool::new(layout.page_record_bytes, layout.record_slots(3, true) + layout.row_slots(), 0).unwrap();
        assert!(pool.device_parts(&layout).is_err());
        let device = 0x2_0420_0000;
        let parts = pool.registered_parts(&layout, device);
        let pages: Vec<_> = (0..3).map(|_| pool.allocate_page().unwrap()).collect();
        let rows: Vec<_> = (0..2).map(|_| pool.allocate_page().unwrap()).collect();
        for (rank, part) in parts.iter().enumerate() {
            let mut job = Job {
                codec: None,
                replication: Default::default(),
                id: JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: vec![(PageId(5), pool.slot_address(pages[2]))],
                row: Some((StateSlotId(3), vec![pool.slot_address(rows[1])])),
            };
            let mut outbound = Vec::new();
            expand(
                &ranks[rank],
                &layout.ranks[rank],
                Some(part),
                &job,
                &mut outbound,
            )
            .unwrap();
            let page = device + 2 * layout.page_record_bytes + layout.ranks[rank].page_offset;
            let row = device + 4 * layout.page_record_bytes + layout.ranks[rank].page_offset;
            assert_eq!(
                outbound.iter().map(|d| d.destination).collect::<Vec<_>>(),
                vec![page, page + ranks[rank].planes[0].padded_bytes(), row]
            );
            job.direction = Direction::In;
            let mut inbound = Vec::new();
            expand(
                &ranks[rank],
                &layout.ranks[rank],
                Some(part),
                &job,
                &mut inbound,
            )
            .unwrap();
            for (out, incoming) in outbound.iter().zip(&inbound) {
                assert_eq!(
                    (incoming.source, incoming.destination, incoming.bytes),
                    (out.destination, out.source, out.bytes)
                );
            }
        }
    }

    #[test]
    fn expansion_addresses_every_plane_and_the_row() {
        let ranks = [
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        expand(
            &ranks[1],
            &layout.ranks[1],
            None,
            &job(Direction::Out),
            &mut descriptors,
        )
        .unwrap();
        assert_eq!(descriptors.len(), 7);
        let rank = &layout.ranks[1];
        for (page, (id, slab)) in [(5u64, 0x10000u64), (7, 0x20000)].into_iter().enumerate() {
            for (plane, geometry) in ranks[1].planes.iter().enumerate() {
                assert_eq!(
                    descriptors[page * 3 + plane],
                    Descriptor {
                        destination: slab + rank.page_offset + rank.plane_offsets[plane],
                        source: geometry.unit_address(id),
                        bytes: geometry.unit_bytes as usize,
                    }
                );
            }
        }
        assert_eq!(
            descriptors[6],
            Descriptor {
                destination: 0x30000 + rank.row_offset,
                source: ranks[1].row.unit_address(3),
                bytes: 10_000,
            }
        );
        let outbound = descriptors.clone();
        expand(
            &ranks[1],
            &layout.ranks[1],
            None,
            &job(Direction::In),
            &mut descriptors,
        )
        .unwrap();
        for (inbound, outbound) in descriptors.iter().zip(&outbound) {
            assert_eq!(inbound.destination, outbound.source);
            assert_eq!(inbound.source, outbound.destination);
            assert_eq!(inbound.bytes, outbound.bytes);
        }
        let total: usize = descriptors.iter().map(|d| d.bytes).sum();
        assert_eq!(total as u64, 2 * ranks[1].page_bytes() + 10_000);
    }

    #[test]
    fn expansion_places_split_slabs_in_the_rank_part_and_rejects_other_pools() {
        let ranks = [
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
            geometry(64, &[("k", 8192), ("v", 8192), ("sel", 100)], 10_000),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let rank = &layout.ranks[1];
        let page_part = 20480usize;
        let page_record = layout.page_record_bytes as usize;
        let start = 0x7e00_0000_0000usize;
        let page_base = 0x7e00_0100_0000usize;
        let part = rank_part(
            start..start + (8 << 20),
            (page_record, 10, page_base, page_part),
        );
        let rows = start + 8 * page_record;
        let job = Job {
            codec: None,
            replication: Default::default(),
            id: JobId(4),
            window: 0,
            direction: Direction::Out,
            pages: vec![
                (PageId(5), start + 3 * page_record),
                (PageId(7), start + 4 * page_record),
            ],
            row: Some((StateSlotId(3), vec![rows + page_record])),
        };
        let mut descriptors = Vec::new();
        expand(&ranks[1], rank, Some(&part), &job, &mut descriptors).unwrap();
        assert_eq!(descriptors.len(), 7);
        let records = [
            (5u64, (page_base + 3 * page_part) as u64),
            (7, (page_base + 4 * page_part) as u64),
        ];
        for (page, (id, record)) in records.into_iter().enumerate() {
            for (plane, geometry) in ranks[1].planes.iter().enumerate() {
                assert_eq!(
                    descriptors[page * 3 + plane],
                    Descriptor {
                        destination: record + rank.plane_offsets[plane],
                        source: geometry.unit_address(id),
                        bytes: geometry.unit_bytes as usize,
                    }
                );
            }
        }
        assert_eq!(
            descriptors[6],
            Descriptor {
                destination: (page_base + 9 * page_part) as u64,
                source: ranks[1].row.unit_address(3),
                bytes: 10_000,
            }
        );
        let mut inside = job.clone();
        inside.pages[1].1 = start + 4096;
        let error = expand(&ranks[1], rank, Some(&part), &inside, &mut descriptors)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not a slot"), "{error}");
        let mut crossed = job.clone();
        crossed.row = Some((StateSlotId(3), vec![start + 3 * page_record]));
        let error = expand(&ranks[1], rank, Some(&part), &crossed, &mut descriptors)
            .unwrap_err()
            .to_string();
        assert!(error.contains("twice"), "{error}");
        let mut outside = job.clone();
        outside.pages[1].1 = 0x10000;
        assert!(expand(&ranks[1], rank, Some(&part), &outside, &mut descriptors).is_err());
        outside = job;
        outside.row = Some((StateSlotId(3), vec![0x10000]));
        assert!(expand(&ranks[1], rank, Some(&part), &outside, &mut descriptors).is_err());
    }

    #[test]
    fn expansion_rejects_bad_ids_null_slabs_and_oversize_windows() {
        let ranks = [geometry(64, &[("k", 8192)], 4096)];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        let mut bad_page = job(Direction::Out);
        bad_page.pages[1].0 = PageId(ranks[0].page_capacity as u32);
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &bad_page,
                &mut descriptors
            )
            .is_err()
        );
        let mut bad_slot = job(Direction::Out);
        bad_slot.row = Some((StateSlotId(ranks[0].row_capacity as u32), vec![0x30000]));
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &bad_slot,
                &mut descriptors
            )
            .is_err()
        );
        let mut null_slot = job(Direction::Out);
        null_slot.row = Some((StateSlotId(0), vec![0x30000]));
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &null_slot,
                &mut descriptors
            )
            .is_err()
        );
        null_slot.direction = Direction::In;
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &null_slot,
                &mut descriptors
            )
            .is_err()
        );
        let mut null_slab = job(Direction::In);
        null_slab.pages[0].1 = 0;
        assert!(
            expand(
                &ranks[0],
                &layout.ranks[0],
                None,
                &null_slab,
                &mut descriptors
            )
            .is_err()
        );
        let mut wide = job(Direction::Out);
        wide.pages = (0..=WINDOW_PAGES as u32)
            .map(|id| (PageId(id), 0x100000 + id as usize * 0x10000))
            .collect();
        assert!(expand(&ranks[0], &layout.ranks[0], None, &wide, &mut descriptors).is_err());
        wide.pages.pop();
        expand(&ranks[0], &layout.ranks[0], None, &wide, &mut descriptors).unwrap();
        assert_eq!(descriptors.len(), WINDOW_PAGES + 1);
        let mut empty = job(Direction::Out);
        empty.pages.clear();
        empty.row = None;
        expand(&ranks[0], &layout.ranks[0], None, &empty, &mut descriptors).unwrap();
        assert!(descriptors.is_empty());
    }

    #[test]
    fn expansion_rejects_repeated_page_ids_and_slabs() {
        let ranks = [geometry(64, &[("k", 8192)], 4096)];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        let mut check = |job: &Job| {
            expand(&ranks[0], &layout.ranks[0], None, job, &mut descriptors)
                .map_err(|error| error.to_string())
        };
        for direction in [Direction::Out, Direction::In] {
            let mut repeated_id = job(direction);
            repeated_id.pages[1].0 = repeated_id.pages[0].0;
            let error = check(&repeated_id).unwrap_err();
            assert!(error.contains("page id 5 twice"), "{error}");
            let mut repeated_slab = job(direction);
            repeated_slab.pages[1].1 = repeated_slab.pages[0].1;
            let error = check(&repeated_slab).unwrap_err();
            assert!(error.contains("transfer job 9 window 2 names slot 0x10000 twice"), "{error}");
            let mut row_on_page_slab = job(direction);
            row_on_page_slab.row = Some((StateSlotId(3), vec![0x20000]));
            let error = check(&row_on_page_slab).unwrap_err();
            assert!(error.contains("transfer job 9 window 2 names slot 0x20000 twice"), "{error}");
            check(&job(direction)).unwrap();
        }
    }

    #[test]
    fn units_larger_than_a_batch_split_and_batches_respect_both_bounds() {
        let row = 2 * BATCH_BYTES as u64 + 4096;
        let ranks = [geometry(64, &[("k", 8192)], row)];
        let layout = Layout::new(&ranks).unwrap();
        let mut descriptors = Vec::new();
        let mut only_row = job(Direction::Out);
        only_row.pages.clear();
        expand(
            &ranks[0],
            &layout.ranks[0],
            None,
            &only_row,
            &mut descriptors,
        )
        .unwrap();
        let base = ranks[0].row.unit_address(3);
        assert_eq!(
            descriptors
                .iter()
                .map(|d| (d.source - base, d.destination - 0x30000, d.bytes))
                .collect::<Vec<_>>(),
            [
                (0, 0, BATCH_BYTES),
                (BATCH_BYTES as u64, BATCH_BYTES as u64, BATCH_BYTES),
                (2 * BATCH_BYTES as u64, 2 * BATCH_BYTES as u64, 4096),
            ]
        );
        assert_eq!(batch_end(&descriptors, 0), 1);
        assert_eq!(batch_end(&descriptors, 1), 2);
        assert_eq!(batch_end(&descriptors, 2), 3);
        assert_eq!(batch_end(&descriptors, 3), 3);
        let unit = |bytes| Descriptor {
            destination: 0,
            source: 0,
            bytes,
        };
        let halves = [
            unit(BATCH_BYTES / 2),
            unit(BATCH_BYTES / 2),
            unit(1),
            unit(BATCH_BYTES),
        ];
        assert_eq!(batch_end(&halves, 0), 2);
        assert_eq!(batch_end(&halves, 2), 3);
        assert_eq!(batch_end(&halves, 3), 4);
        let many = vec![unit(1); BATCH_ENTRIES + 5];
        assert_eq!(batch_end(&many, 0), BATCH_ENTRIES);
        assert_eq!(batch_end(&many, BATCH_ENTRIES), BATCH_ENTRIES + 5);
    }

    fn detached(ranks: usize) -> (Transfers, Sender<RankReply>) {
        let client_id = next_client_id();
        let (sender, receiver) = mpsc::channel();
        let layout = Layout::new(&[geometry(64, &[("k", 8192)], 4096)]).unwrap();
        let transfers = Transfers {
            client_id,
            decode: None,
            profile: None,
            receive_profiles: Vec::new(),
            async_host_codec: None,
            layout,
            ranks: (0..ranks)
                .map(|_| RankHandle {
                    client_id,
                    worker: None,
                    part: None,
                    outstanding: 1,
                })
                .collect(),
            reply_sender: Some(sender.clone()),
            receiver,
            pending: HashMap::new(),
            detach_error: None,
        };
        (transfers, sender)
    }

    #[test]
    fn poll_merges_rank_replies_and_keeps_the_first_error() {
        let (mut transfers, sender) = detached(2);
        for (id, window) in [(JobId(1), 0), (JobId(1), 1)] {
            transfers.pending.insert(
                (id, window),
                Pending {
                    direction: Direction::Out,
                    remaining: 2,
                    bytes: 0,
                    error: None,
                    started: Instant::now(),
                    active_elapsed: Duration::ZERO,
                },
            );
        }
        let reply = |id, window, rank, result, bytes, active_elapsed| RankReply {
            id,
            window,
            rank,
            result,
            bytes,
            active_elapsed,
        };
        let mut replies = Vec::new();
        sender
            .send(reply(JobId(1), 0, 1, Ok(()), 100, Duration::from_millis(2)))
            .unwrap();
        sender
            .send(reply(JobId(1), 1, 0, Ok(()), 7, Duration::from_millis(5)))
            .unwrap();
        transfers.poll(&mut replies);
        assert!(replies.is_empty());
        assert_eq!(transfers.in_flight(), 2);
        assert_eq!(transfers.ranks[1].outstanding, 0);
        assert_eq!(transfers.ranks[0].outstanding, 0);
        sender
            .send(reply(
                JobId(1),
                0,
                0,
                Err(invalid("first")),
                0,
                Duration::from_millis(50),
            ))
            .unwrap();
        sender
            .send(reply(JobId(1), 1, 1, Ok(()), 8, Duration::from_millis(3)))
            .unwrap();
        transfers.poll(&mut replies);
        assert_eq!(replies.len(), 2);
        let failed = replies.iter().find(|reply| reply.window == 0).unwrap();
        assert_eq!(failed.id, JobId(1));
        assert_eq!(failed.direction, Direction::Out);
        assert_eq!(failed.bytes, 100);
        assert_eq!(failed.active_elapsed, None);
        assert_eq!(failed.result.as_ref().unwrap_err().to_string(), "first");
        let finished = replies.iter().find(|reply| reply.window == 1).unwrap();
        assert!(finished.result.is_ok());
        assert_eq!(finished.bytes, 15);
        assert_eq!(finished.active_elapsed, Some(Duration::from_millis(5)));
        assert_eq!(transfers.in_flight(), 0);
        sender
            .send(reply(JobId(42), 0, 0, Ok(()), 1, Duration::from_millis(1)))
            .unwrap();
        transfers.poll(&mut replies);
        assert_eq!(replies.len(), 2);
    }

    #[test]
    fn submit_refuses_stopped_threads_full_queues_and_duplicates() {
        let (mut transfers, sender) = detached(1);
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("stopped"), "{error}");
        assert_eq!(transfers.in_flight(), 0);
        transfers.pending.insert(
            (JobId(9), 2),
            Pending {
                direction: Direction::In,
                remaining: 1,
                bytes: 0,
                error: None,
                started: Instant::now(),
                active_elapsed: Duration::ZERO,
            },
        );
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("already in flight"), "{error}");
        // With every reply sender gone, close reports the outstanding job
        // instead of waiting for CLOSE_TIMEOUT.
        drop(sender);
        let error = transfers.close().unwrap_err();
        assert!(
            error.to_string().contains("1 transfer jobs outstanding"),
            "{error}"
        );
        assert_eq!(transfers.in_flight(), 1);
    }

    /// A rank whose send fails after the pre-check counts as a failed rank
    /// reply: the ranks that accepted the job run it and the merged reply
    /// carries the refusal.
    #[test]
    fn submit_keeps_accepted_ranks_when_a_later_send_fails() {
        let (reply_sender, receiver) = mpsc::channel();
        let geometry = geometry(64, &[("k", 8192)], 4096);
        let layout = Layout::new(&[geometry.clone(), geometry.clone(), geometry.clone()]).unwrap();
        let client_id = next_client_id();
        let make_worker = |rank_idx: usize, stopped: bool| {
            let spec = RankSpec::new(
                geometry.clone(),
                layout.ranks[rank_idx].clone(),
                false,
                None,
                None,
            );
            let worker = Arc::new(SharedRankWorker::new(rank_idx, spec));
            worker.state.lock().unwrap().worker_stopped = stopped;
            worker
        };
        let accepting = make_worker(0, false);
        let disconnected_1 = make_worker(1, true);
        let disconnected_2 = make_worker(2, true);
        let mut transfers = Transfers {
            client_id,
            decode: None,
            profile: None,
            receive_profiles: Vec::new(),
            async_host_codec: None,
            layout,
            ranks: vec![
                RankHandle {
                    client_id,
                    worker: Some(Arc::clone(&accepting)),
                    part: None,
                    outstanding: 0,
                },
                RankHandle {
                    client_id,
                    worker: Some(Arc::clone(&disconnected_1)),
                    part: None,
                    outstanding: 0,
                },
                RankHandle {
                    client_id,
                    worker: Some(Arc::clone(&disconnected_2)),
                    part: None,
                    outstanding: 0,
                },
            ],
            reply_sender: Some(reply_sender.clone()),
            receiver,
            pending: HashMap::new(),
            detach_error: None,
        };
        // Rank 0 accepts while ranks 1 and 2 fail OfferError::Disconnected
        // after passing the lock-free liveness pre-check.
        transfers.submit(job(Direction::Out)).unwrap();
        assert_eq!(transfers.in_flight(), 1);
        let accepted_req = accepting
            .state
            .lock()
            .unwrap()
            .outbound
            .pop_front()
            .unwrap();
        assert_eq!(accepted_req.job, job(Direction::Out));
        assert!(disconnected_1.state.lock().unwrap().outbound.is_empty());
        assert!(disconnected_2.state.lock().unwrap().outbound.is_empty());
        assert_eq!(transfers.ranks[0].outstanding, 1);
        assert_eq!(transfers.ranks[1].outstanding, 0);
        assert_eq!(transfers.ranks[2].outstanding, 0);
        let pending = &transfers.pending[&(JobId(9), 2)];
        assert_eq!(pending.remaining, 1);
        assert!(
            pending
                .error
                .as_ref()
                .is_some_and(|error| error.to_string().contains("rank 1")
                    && error.to_string().contains("thread has stopped")),
            "{:?}",
            pending.error
        );
        let mut replies = Vec::new();
        transfers.poll(&mut replies);
        assert!(replies.is_empty());
        reply_sender
            .send(RankReply {
                id: JobId(9),
                window: 2,
                rank: 0,
                result: Ok(()),
                bytes: 40,
                active_elapsed: Duration::from_millis(2),
            })
            .unwrap();
        transfers.poll(&mut replies);
        assert_eq!(replies.len(), 1);
        let reply = &replies[0];
        assert_eq!((reply.id, reply.window), (JobId(9), 2));
        assert_eq!(reply.bytes, 40);
        let error = reply.result.as_ref().unwrap_err().to_string();
        assert!(
            error.contains("rank 1") && error.contains("thread has stopped"),
            "{error}"
        );
        assert_eq!(transfers.in_flight(), 0);
        assert_eq!(transfers.ranks[0].outstanding, 0);
        // Every rank refusing with Disconnected leaves nothing in flight and reports it.
        accepting.state.lock().unwrap().worker_stopped = true;
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("thread has stopped"), "{error}");
        assert_eq!(transfers.in_flight(), 0);
        // Stopped worker is rejected immediately at pre-check.
        accepting.mark_exited(false);
        let error = transfers.submit(job(Direction::Out)).unwrap_err();
        assert!(error.to_string().contains("has stopped"), "{error}");
        assert_eq!(transfers.in_flight(), 0);
        drop(transfers);
    }

    pub(super) fn spawn_hub_client<F>(
        hub: &RankHub,
        contexts: &[(usize, i32)],
        geom: &[CacheGeometry],
        parts: Vec<Option<RankPart>>,
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
        work: F,
    ) -> Result<Transfers>
    where
        F: Fn(
                usize,
                &Job,
                Option<&RankPart>,
                Option<&flare_selene::codec_copy::DecodeCounters>,
                Option<&TimedGate<'_, '_>>,
                u64,
                u64,
            ) -> (Result<()>, u64)
            + Send
            + Sync
            + 'static,
    {
        spawn_hub_client_with_cubins(hub, contexts, geom, parts, &[], copy_gate, work)
    }

    fn spawn_hub_client_with_cubins<F>(
        hub: &RankHub,
        contexts: &[(usize, i32)],
        geom: &[CacheGeometry],
        parts: Vec<Option<RankPart>>,
        gpu_cubins: &[Arc<Vec<u8>>],
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
        work: F,
    ) -> Result<Transfers>
    where
        F: Fn(
                usize,
                &Job,
                Option<&RankPart>,
                Option<&flare_selene::codec_copy::DecodeCounters>,
                Option<&TimedGate<'_, '_>>,
                u64,
                u64,
            ) -> (Result<()>, u64)
            + Send
            + Sync
            + 'static,
    {
        let layout = Layout::new(geom)?;
        let work = Arc::new(work);
        hub.attach_or_spawn(
            contexts,
            geom.to_vec(),
            layout,
            parts,
            gpu_cubins,
            copy_gate,
            |rank, _ctx, _dev, rank_geometry, _rank_layout, _has_codec, _cubin, shared, gate| {
                let work_rank = Arc::clone(&work);
                let page_bytes = rank_geometry.page_record_bytes();
                let row_bytes = rank_geometry.row.unit_bytes;
                Ok(std::thread::spawn(move || {
                    let _exit = WorkerExitGuard {
                        worker: Arc::clone(&shared),
                    };
                    serve_rank_requests(
                        rank,
                        &shared,
                        gate,
                        (),
                        |_, job, part, decode, timed_gate| {
                            work_rank(rank, job, part, decode, timed_gate, page_bytes, row_bytes)
                        },
                        |_| Ok(()),
                    );
                }))
            },
        )
    }

    fn spawn_test_transfers<F>(
        geom: &[CacheGeometry],
        copy_gate: Option<Arc<crate::offload::CopyEngineGate>>,
        work: F,
    ) -> Arc<std::sync::Mutex<Transfers>>
    where
        F: Fn(usize, &Job, Option<&TimedGate<'_, '_>>, u64, u64) -> (Result<()>, u64)
            + Send
            + Sync
            + 'static,
    {
        let hub = RankHub::default();
        let contexts: Vec<(usize, i32)> = (0..geom.len()).map(|r| (0x1000 + r, r as i32)).collect();
        let parts = vec![None; geom.len()];
        let transfers = spawn_hub_client(
            &hub,
            &contexts,
            geom,
            parts,
            copy_gate,
            move |rank, job, _part, _decode, gate, pb, rb| work(rank, job, gate, pb, rb),
        )
        .unwrap();
        Arc::new(std::sync::Mutex::new(transfers))
    }

    fn job_bytes(job: &Job, page_bytes: u64, row_bytes: u64) -> u64 {
        job.pages.len() as u64 * page_bytes + if job.row.is_some() { row_bytes } else { 0 }
    }

    fn poll_until_stats(
        store: &mut impl flare_selene::HostStore,
        events: &mut Vec<flare_selene::StoreEvent>,
        deadline: Instant,
        mut done: impl FnMut(&flare_selene::StoreStats) -> bool,
    ) {
        while !done(&store.stats()) {
            assert!(
                Instant::now() < deadline,
                "timed out polling store: stats={:?}",
                store.stats()
            );
            let before = store.stats().progress;
            store.poll(events).unwrap();
            if store.stats().progress == before {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn queued_and_poll_delayed_inbound_decouples_active_elapsed_from_wall_clock() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let rank_geom = geometry(64, &[("kv", 1 << 20)], 1 << 20);
        let geom = vec![rank_geom.clone(), rank_geom];

        // Track blocker arrival atomically with bounded waits, and release via Drop guard
        // declared after `transfers` so unwinding never deadlocks in `Transfers::drop`.
        let work_sleep = Duration::from_millis(5);
        let blocker_arrived = Arc::new(AtomicUsize::new(0));
        let blocker_release = Arc::new(AtomicBool::new(false));
        let probe_started = Arc::new(AtomicUsize::new(0));
        let ba = Arc::clone(&blocker_arrived);
        let br = Arc::clone(&blocker_release);
        let ps = Arc::clone(&probe_started);
        let transfers = spawn_test_transfers(&geom, None, move |_rank, job, _gate, pb, rb| {
            if job.direction == Direction::Out && job.id == JobId(999) {
                ba.fetch_add(1, Ordering::AcqRel);
                let worker_deadline = Instant::now() + Duration::from_secs(10);
                while !br.load(Ordering::Acquire) && Instant::now() < worker_deadline {
                    std::thread::sleep(Duration::from_millis(1));
                }
                return (Ok(()), 0);
            }
            if job.direction == Direction::Out && job.id == JobId(998) {
                // FIFO worker guarantee: reaching this probe happens-after serve_jobs
                // sampled started.elapsed() and sent RankReply for JobId(1).
                ps.fetch_add(1, Ordering::AcqRel);
                return (Ok(()), 0);
            }
            std::thread::sleep(work_sleep);
            (Ok(()), job_bytes(job, pb, rb))
        });
        let release_guard = ReleaseOnDrop(Arc::clone(&blocker_release));

        let mut blocker = job(Direction::Out);
        blocker.id = JobId(999);
        blocker.window = 0;
        blocker.pages.clear();
        blocker.row = None;
        transfers.lock().unwrap().submit(blocker).unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        while blocker_arrived.load(Ordering::Acquire) < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for rank blockers");
            std::thread::yield_now();
        }

        let mut work = job(Direction::In);
        work.id = JobId(1);
        work.window = 0;
        work.pages = vec![(PageId(0), 0x1000), (PageId(1), 0x2000)];
        work.row = Some((StateSlotId(1), vec![0x3000]));
        transfers.lock().unwrap().submit(work).unwrap();

        let mut probe = job(Direction::Out);
        probe.id = JobId(998);
        probe.window = 0;
        probe.pages.clear();
        probe.row = None;
        transfers.lock().unwrap().submit(probe).unwrap();

        // Hold the blocker while the inbound job sits in sync_channel, wait until the
        // follow-up probe enters both rank workers (proving serve_jobs already timed
        // and sent RankReply for JobId(1)), then inject host poll lag.
        let queue_hold = Duration::from_millis(200);
        let poll_lag = Duration::from_millis(100);
        std::thread::sleep(queue_hold);
        drop(release_guard);
        while probe_started.load(Ordering::Acquire) < 2 {
            assert!(Instant::now() < deadline, "timed out waiting for probe after inbound work");
            std::thread::yield_now();
        }
        std::thread::sleep(poll_lag);

        let mut replies = Vec::new();
        while !replies.iter().any(|r: &Reply| r.id == JobId(1)) {
            assert!(Instant::now() < deadline);
            transfers.lock().unwrap().poll(&mut replies);
            std::thread::sleep(Duration::from_millis(1));
        }
        let reply = replies.into_iter().find(|r| r.id == JobId(1)).unwrap();
        assert!(reply.result.is_ok());
        assert_eq!(reply.bytes, 6 * (1 << 20));
        // Wall-clock Reply::elapsed keeps queue + poll latency (preserving #628 admission pricing).
        assert!(
            reply.elapsed >= queue_hold + poll_lag - Duration::from_millis(20),
            "expected wall elapsed >= queue+poll wait, got {:?}",
            reply.elapsed
        );
        // Reply::active_elapsed includes worker execution while excluding queue and poll wait.
        let active = reply.active_elapsed.expect("Transfers must report active_elapsed");
        assert!(
            active >= work_sleep,
            "expected active_elapsed >= work time ({work_sleep:?}), got {active:?}"
        );
        let excluded = reply.elapsed.saturating_sub(active);
        assert!(
            excluded >= queue_hold + poll_lag - Duration::from_millis(20),
            "expected elapsed - active_elapsed >= queue+poll wait ({:?}), got {excluded:?} (elapsed={:?}, active={active:?})",
            queue_hold + poll_lag,
            reply.elapsed
        );
        transfers.lock().unwrap().close().unwrap();
    }

    #[test]
    fn gated_outbound_quanta_cap_background_d2h_at_4_mib_while_inbound_keeps_16_mib() {
        let g = geometry(8, &[("kv", 10 << 20)], 10 << 20);
        let layout = Layout::new(std::slice::from_ref(&g)).unwrap();
        let mut out_job = job(Direction::Out);
        out_job.pages = vec![(PageId(0), 0x1000)];
        out_job.row = None;

        let default_gate = crate::offload::CopyEngineGate::new();
        let limit_out_gated = copy_batch_limit_for_gate(Direction::Out, Some(&default_gate));
        assert_eq!(
            limit_out_gated,
            crate::offload::copy_gate::GATED_BACKGROUND_BATCH_BYTES
        );
        assert_eq!(copy_batch_limit_for_gate(Direction::Out, None), BATCH_BYTES);
        assert_eq!(
            copy_batch_limit_for_gate(Direction::In, Some(&default_gate)),
            BATCH_BYTES
        );

        let mut descs = Vec::new();
        expand_with_limit(
            &g,
            &layout.ranks[0],
            None,
            &out_job,
            limit_out_gated,
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 3);
        assert_eq!(descs[0].bytes, 4 << 20);
        assert_eq!(descs[1].bytes, 4 << 20);
        assert_eq!(descs[2].bytes, 2 << 20);
        assert_eq!(batch_end_with_limit(&descs, 0, limit_out_gated), 1);

        let mut in_job = out_job.clone();
        in_job.direction = Direction::In;
        expand_with_limit(
            &g,
            &layout.ranks[0],
            None,
            &in_job,
            copy_batch_limit_for_gate(Direction::In, Some(&default_gate)),
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 1);
        assert_eq!(descs[0].bytes, 10 << 20);

        // Explicit 16 MiB override coalesces full 16 MiB outbound descriptors, while a
        // non-power-of-two override (3 MiB) splits and packs descriptors cleanly.
        let wide_gate =
            crate::offload::CopyEngineGate::with_background_batch_bytes(Some(16 << 20)).unwrap();
        assert_eq!(copy_batch_limit_for_gate(Direction::Out, Some(&wide_gate)), 16 << 20);
        assert_eq!(copy_batch_limit_for_gate(Direction::In, Some(&wide_gate)), BATCH_BYTES);
        expand_with_limit(
            &g,
            &layout.ranks[0],
            None,
            &out_job,
            copy_batch_limit_for_gate(Direction::Out, Some(&wide_gate)),
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 1);
        assert_eq!(descs[0].bytes, 10 << 20);

        let custom_gate =
            crate::offload::CopyEngineGate::with_background_batch_bytes(Some(3 << 20)).unwrap();
        let custom_limit = copy_batch_limit_for_gate(Direction::Out, Some(&custom_gate));
        assert_eq!(custom_limit, 3 << 20);
        expand_with_limit(
            &g,
            &layout.ranks[0],
            None,
            &out_job,
            custom_limit,
            &mut descs,
        )
        .unwrap();
        assert_eq!(descs.len(), 4);
        assert_eq!(
            descs.iter().map(|d| d.bytes).collect::<Vec<_>>(),
            vec![3 << 20, 3 << 20, 3 << 20, 1 << 20]
        );
    }

    #[test]
    fn coalesce_descriptors_merges_contiguous_runs_within_batch_limit() {
        let limit = crate::offload::copy_gate::GATED_BACKGROUND_BATCH_BYTES;
        let mut descs = vec![
            Descriptor { source: 0x2000, destination: 0x12000, bytes: 0x1000 },
            Descriptor { source: 0x1000, destination: 0x11000, bytes: 0x1000 },
            Descriptor { source: 0x3000, destination: 0x20000, bytes: 0x1000 },
            Descriptor { source: 0x4000, destination: 0x21000, bytes: 0x2000 },
            Descriptor { source: 0x100_0000, destination: 0x200_0000, bytes: limit - 4096 },
            Descriptor {
                source: 0x100_0000 + (limit - 4096) as u64,
                destination: 0x200_0000 + (limit - 4096) as u64,
                bytes: 4096,
            },
            Descriptor {
                source: 0x100_0000 + limit as u64,
                destination: 0x200_0000 + limit as u64,
                bytes: 4096,
            },
        ];
        coalesce_descriptors(&mut descs, limit);
        assert_eq!(
            descs,
            vec![
                Descriptor { source: 0x1000, destination: 0x11000, bytes: 0x2000 },
                Descriptor { source: 0x3000, destination: 0x20000, bytes: 0x3000 },
                Descriptor { source: 0x100_0000, destination: 0x200_0000, bytes: limit },
                Descriptor {
                    source: 0x100_0000 + limit as u64,
                    destination: 0x200_0000 + limit as u64,
                    bytes: 4096,
                },
            ]
        );
    }

    #[test]
    fn copy_engine_gate_wait_excluded_from_active_elapsed_but_kept_in_wall_elapsed() {
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let rank_geom = geometry(64, &[("kv", 1 << 20)], 1 << 20);
        let geom = vec![rank_geom];
        let work_sleep = Duration::from_millis(5);
        let transfers =
            spawn_test_transfers(&geom, Some(Arc::clone(&gate)), move |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                std::thread::sleep(work_sleep);
                (Ok(()), job_bytes(job, pb, rb))
            });
        // Declared after `transfers` so unwinding releases the gate before `Transfers::drop` joins.
        let peer_guard = gate.enter_peer_graph().unwrap();

        let mut work = job(Direction::In);
        work.id = JobId(7);
        work.window = 0;
        work.pages = vec![(PageId(0), 0x1000)];
        work.row = None;
        transfers.lock().unwrap().submit(work).unwrap();

        // Wait deterministically until the worker is actually blocked inside CopyEngineGate.
        gate.wait_offload_waiting(1, Duration::from_secs(10));
        let deadline = Instant::now() + Duration::from_secs(10);
        let hold = Duration::from_millis(200);
        let hold_started = Instant::now();
        std::thread::sleep(hold);
        let actual_hold = hold_started.elapsed();
        drop(peer_guard);

        let mut replies = Vec::new();
        while replies.is_empty() {
            assert!(Instant::now() < deadline);
            transfers.lock().unwrap().poll(&mut replies);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(replies.len(), 1);
        assert!(replies[0].result.is_ok());
        assert_eq!(replies[0].bytes, 1 << 20);
        assert!(
            replies[0].elapsed >= actual_hold.saturating_sub(Duration::from_millis(10)),
            "expected wall elapsed to retain gate hold ({actual_hold:?}), got {:?}",
            replies[0].elapsed
        );
        let active = replies[0]
            .active_elapsed
            .expect("Transfers must report active_elapsed");
        assert!(
            active >= work_sleep,
            "expected active_elapsed >= post-gate work ({work_sleep:?}), got {active:?}"
        );
        let excluded = replies[0].elapsed.saturating_sub(active);
        assert!(
            excluded >= actual_hold.saturating_sub(Duration::from_millis(20)),
            "expected elapsed - active_elapsed >= gate hold ({actual_hold:?}), got {excluded:?} (elapsed={:?}, active={active:?})",
            replies[0].elapsed
        );
        transfers.lock().unwrap().close().unwrap();
    }

    #[test]
    fn composite_admission_and_nvme_spill_survive_gate_contention_while_stats_keep_wall_rate() {
        use flare_selene::{
            HostStore, InboundTicket, StoreEvent, StoreOutcome,
            composite::CompositeStore,
            disk::DiskThread,
            disk_store::{DiskStore, Staged},
            geometry::fingerprint,
            memory::MemoryStore,
            slab::SlabPool,
            testing::{Ids, TestHistory, checkpoint, directory_lock, test_directory},
        };

        let Some(directory) = test_directory("composite", "issue741-gate-wait") else {
            return;
        };
        let rank_geom = geometry(64, &[("kv", 1 << 20)], 1 << 20);
        let geom = vec![rank_geom.clone(), rank_geom];
        let layout = Layout::new(&geom).unwrap();
        let fp = fingerprint(&geom);
        let gate = Arc::new(crate::offload::CopyEngineGate::new());

        let make_transfers = |gate: Arc<crate::offload::CopyEngineGate>| {
            spawn_test_transfers(&geom, Some(gate), |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
                (Ok(()), job_bytes(job, pb, rb))
            })
        };

        // Tight pool (9 total, 4 intake -> reserve threshold 8) forces immediate NVMe spills.
        let pool = SlabPool::new(layout.page_record_bytes, 9, 4).unwrap();
        let mem_transfers = make_transfers(Arc::clone(&gate));
        let disk_transfers = make_transfers(Arc::clone(&gate));
        let memory = MemoryStore::new_flat([0x7b; 32], pool.clone(), mem_transfers).unwrap();
        let disk = DiskStore::new(
            directory_lock(&directory).unwrap(),
            [0x7b; 32],
            fp,
            1 << 30,
            geom.clone(),
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_transfers,
                DiskThread::start("issue741-disk").unwrap(),
            )),
        )
        .unwrap();
        let mut store = CompositeStore::new(memory, disk).unwrap();

        let mut hist_a = TestHistory::new([0x7b; 32]);
        hist_a.append(&(1..=128u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut ids = Ids::new();
        let mut cp_a = checkpoint(
            &mut ids,
            &hist_a,
            128,
            None,
            (0..2).map(PageId).collect(),
            2,
            StateSlotId(1),
        );
        cp_a.prefill_saved_ns = 100_000_000;
        assert_eq!(store.store(&cp_a).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 1,
        );

        // Hold CopyEngineGate until both rank workers are demonstrably blocked inside
        // enter_offload_batch, then sustain the peer-graph hold for 160 ms.
        let hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        assert_eq!(
            hit.tier,
            flare_selene::Tier::Dram,
            "expected cp_a to restore from DRAM tier so MemoryStore rate estimators are trained"
        );
        let peer_guard = gate.enter_peer_graph().unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: cp_a.key,
                    pages: (10..12).map(PageId).collect(),
                    slot: StateSlotId(2),
                },
            )
            .unwrap();
        let gate_waiter = Arc::clone(&gate);
        let releaser = std::thread::spawn(move || {
            gate_waiter.wait_offload_waiting(2, Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(500));
            drop(peer_guard);
        });
        events.clear();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.fetched >= 1,
        );
        releaser.join().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
        );

        // Wall-clock observability (`stats().inbound_rate`) preserves CopyEngineGate contention:
        // 6 MiB over >= 500 ms yields <= 12 MiB/s (wall transfer >= 0.50 s > 0.5 * 0.40 s).
        // Online restore admission pricing (`HostHit::estimated_seconds`) uses `active_inbound_rate`
        // so gate wait does not cause false `cost_rejected` refusals against idle prefill estimates.
        let contended_hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        let wall_stats = store.stats();
        let wall_transfer_seconds = contended_hit.bytes as f64 / wall_stats.inbound_rate.max(1.0);
        assert!(
            !flare_selene::worth_restore(wall_transfer_seconds, 0.400),
            "StoreStats::inbound_rate lost wall-clock gate wait: wall_transfer={wall_transfer_seconds:.4}s (inbound_rate={} B/s)",
            wall_stats.inbound_rate
        );
        assert!(
            flare_selene::worth_restore(contended_hit.estimated_seconds, 0.400),
            "online admission pricing must use active_inbound_rate under gate wait: estimated_seconds={:.4}s (active_rate={} B/s, wall_rate={} B/s)",
            contended_hit.estimated_seconds,
            wall_stats.active_inbound_rate,
            wall_stats.inbound_rate
        );

        // Write-side NVMe spill profitability (#694) uses active transfer rate so a
        // second profitable checkpoint still spills to NVMe instead of collapsing to 0 (#741).
        let mut hist_b = TestHistory::new([0x7b; 32]);
        hist_b
            .append(&(1001..=1128u32).collect::<Vec<_>>(), &[])
            .unwrap();
        let mut cp_b = checkpoint(
            &mut ids,
            &hist_b,
            128,
            None,
            (20..22).map(PageId).collect(),
            2,
            StateSlotId(3),
        );
        cp_b.prefill_saved_ns = 400_000_000;
        assert_eq!(store.store(&cp_b).unwrap(), StoreOutcome::Queued);
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 2 || s.spill_skipped_unprofitable[0] > 0,
        );
        let stats = store.stats();
        assert_eq!(
            stats.spill_skipped_unprofitable[0], 0,
            "NVMe spill was skipped despite fast active copy (wall inbound_rate={} B/s)",
            stats.inbound_rate
        );
        assert!(
            stats.disk_records >= 2,
            "expected 2 NVMe disk records, got {}",
            stats.disk_records
        );

        store.close().unwrap();
        drop(store);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn standalone_disk_admission_and_nvme_spill_survive_gate_contention_while_stats_keep_wall_rate() {
        use flare_selene::{
            HostStore, InboundTicket, StoreEvent, StoreOutcome,
            disk::DiskThread,
            disk_store::{DiskStore, Staged},
            geometry::fingerprint,
            slab::SlabPool,
            testing::{Ids, TestHistory, checkpoint, directory_lock, test_directory},
        };

        let Some(directory) = test_directory("disk-store", "issue741-standalone-gate-wait") else {
            return;
        };
        let rank_geom = geometry(64, &[("kv", 16 << 10)], 16 << 10);
        let geom = vec![rank_geom.clone(), rank_geom];
        let layout = Layout::new(&geom).unwrap();
        let fp = fingerprint(&geom);
        let gate = Arc::new(crate::offload::CopyEngineGate::new());

        let disk_transfers =
            spawn_test_transfers(&geom, Some(Arc::clone(&gate)), |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                std::thread::sleep(Duration::from_millis(1));
                (Ok(()), job_bytes(job, pb, rb))
            });
        let pool = SlabPool::new(layout.page_record_bytes, 8, 8).unwrap();
        let mut store = DiskStore::new(
            directory_lock(&directory).unwrap(),
            [0x7c; 32],
            fp,
            1 << 30,
            geom,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_transfers,
                DiskThread::start("issue741-standalone-disk").unwrap(),
            )),
        )
        .unwrap();

        let mut hist_a = TestHistory::new([0x7c; 32]);
        hist_a.append(&(1..=128u32).collect::<Vec<_>>(), &[]).unwrap();
        let mut ids = Ids::new();
        let mut cp_a = checkpoint(
            &mut ids,
            &hist_a,
            128,
            None,
            (0..2).map(PageId).collect(),
            2,
            StateSlotId(1),
        );
        cp_a.prefill_saved_ns = 100_000_000;
        assert_eq!(store.store(&cp_a).unwrap(), StoreOutcome::Queued);
        let mut events = Vec::new();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 1,
        );

        let hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        assert_eq!(hit.tier, flare_selene::Tier::Nvme);
        let peer_guard = gate.enter_peer_graph().unwrap();
        store
            .fetch(
                hit,
                InboundTicket {
                    key: cp_a.key,
                    pages: (10..12).map(PageId).collect(),
                    slot: StateSlotId(2),
                },
            )
            .unwrap();
        let (gate_hold_ms, prefill_saved_ms) = if cfg!(windows) {
            (1500, 1200)
        } else {
            (500, 400)
        };
        let gate_waiter = Arc::clone(&gate);
        let releaser = std::thread::spawn(move || {
            gate_waiter.wait_offload_waiting(2, Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(gate_hold_ms));
            drop(peer_guard);
        });
        events.clear();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.fetched >= 1,
        );
        releaser.join().unwrap();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
        );

        let contended_hit = store.lookup(&hist_a, 0, u64::MAX).unwrap();
        let wall_stats = store.stats();
        let wall_transfer_seconds = contended_hit.bytes as f64 / wall_stats.inbound_rate.max(1.0);
        assert!(
            !flare_selene::worth_restore(
                wall_transfer_seconds,
                prefill_saved_ms as f64 / 1000.0,
            ),
            "standalone DiskStore stats().inbound_rate lost wall-clock wait: wall_transfer={wall_transfer_seconds:.4}s (inbound_rate={} B/s)",
            wall_stats.inbound_rate
        );
        assert!(
            flare_selene::worth_restore(
                contended_hit.estimated_seconds,
                prefill_saved_ms as f64 / 1000.0,
            ),
            "standalone DiskStore online admission must use active_inbound_rate under gate wait: estimated_seconds={:.4}s (active_rate={} B/s, wall_rate={} B/s)",
            contended_hit.estimated_seconds,
            wall_stats.active_inbound_rate,
            wall_stats.inbound_rate
        );

        let mut hist_b = TestHistory::new([0x7c; 32]);
        hist_b
            .append(&(2001..=2128u32).collect::<Vec<_>>(), &[])
            .unwrap();
        let mut cp_b = checkpoint(
            &mut ids,
            &hist_b,
            128,
            None,
            (20..22).map(PageId).collect(),
            2,
            StateSlotId(3),
        );
        cp_b.prefill_saved_ns = prefill_saved_ms * 1_000_000;
        assert_eq!(store.store(&cp_b).unwrap(), StoreOutcome::Queued);
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= 2 || s.spill_skipped_unprofitable[0] > 0,
        );
        let stats = store.stats();
        assert_eq!(
            stats.spill_skipped_unprofitable[0], 0,
            "standalone DiskStore NVMe spill was skipped despite fast active copy (wall inbound_rate={} B/s)",
            stats.inbound_rate
        );
        assert!(
            stats.disk_records >= 2,
            "expected 2 standalone DiskStore records, got {}",
            stats.disk_records
        );

        store.close().unwrap();
        drop(store);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[test]
    fn disk_store_concurrent_burst_under_copy_engine_gate_avoids_cost_rejection() {
        use flare_selene::{
            HostStore, InboundTicket, StoreEvent, StoreOutcome,
            disk::DiskThread,
            disk_store::{DiskStore, RECORDS_IN_FLIGHT, Staged},
            geometry::fingerprint,
            slab::SlabPool,
            testing::{Ids, TestHistory, checkpoint, directory_lock, test_directory},
        };
        use std::sync::atomic::{AtomicBool, Ordering};

        let Some(directory) = test_directory("disk-store", "issue741-concurrent-burst") else {
            return;
        };
        let rank_geom = geometry(64, &[("kv", 16 << 10)], 16 << 10);
        let geom = vec![rank_geom.clone(), rank_geom];
        let layout = Layout::new(&geom).unwrap();
        let fp = fingerprint(&geom);
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let slow_active = Arc::new(AtomicBool::new(false));
        let slow_flag = Arc::clone(&slow_active);

        let disk_transfers =
            spawn_test_transfers(&geom, Some(Arc::clone(&gate)), move |_rank, job, gate, pb, rb| {
                let _lease = gate
                    .unwrap()
                    .enter_offload_batch(offload_priority(job.direction))
                    .unwrap();
                let work_ms = if slow_flag.load(Ordering::Relaxed) {
                    260
                } else {
                    1
                };
                std::thread::sleep(Duration::from_millis(work_ms));
                (Ok(()), job_bytes(job, pb, rb))
            });
        let burst = RECORDS_IN_FLIGHT;
        let pool = SlabPool::new(layout.page_record_bytes, burst * 4, burst * 4).unwrap();
        let mut store = DiskStore::new(
            directory_lock(&directory).unwrap(),
            [0x7d; 32],
            fp,
            1 << 30,
            geom,
            Vec::new(),
            Box::new(Staged::new(
                Some(pool),
                disk_transfers,
                DiskThread::start("issue741-burst-disk").unwrap(),
            )),
        )
        .unwrap();

        let mut ids = Ids::new();
        let mut histories = Vec::with_capacity(burst);
        let mut events = Vec::new();
        for idx in 0..burst {
            let mut h = TestHistory::new([0x7d; 32]);
            let base = (idx as u32 + 1) * 10_000;
            h.append(&(base..base + 128).collect::<Vec<_>>(), &[])
                .unwrap();
            let cp = checkpoint(
                &mut ids,
                &h,
                128,
                None,
                vec![PageId(idx as u32 * 2), PageId(idx as u32 * 2 + 1)],
                2,
                StateSlotId(idx as u32 + 1),
            );
            assert_eq!(store.store(&cp).unwrap(), StoreOutcome::Queued);
            histories.push((h, cp.key));
        }
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(15),
            |s| s.disk_records >= burst,
        );

        // Hold CopyEngineGate across all RECORDS_IN_FLIGHT concurrent restores so wall-clock
        // throughput collapses under peer-graph contention while active copy work stays fast.
        let peer_guard = gate.enter_peer_graph().unwrap();
        for (idx, (h, key)) in histories.iter().enumerate() {
            let hit = store.lookup(h, 0, u64::MAX).unwrap();
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: *key,
                        pages: vec![
                            PageId(100 + idx as u32 * 2),
                            PageId(100 + idx as u32 * 2 + 1),
                        ],
                        slot: StateSlotId(10 + idx as u32),
                    },
                )
                .unwrap();
        }
        let gate_hold_ms = if cfg!(windows) { 2500 } else { 400 };
        let prefill_saved_s = if cfg!(windows) { 2.400 } else { 0.350 };
        let gate_waiter = Arc::clone(&gate);
        let releaser = std::thread::spawn(move || {
            gate_waiter.wait_offload_waiting(2, Duration::from_secs(10));
            std::thread::sleep(Duration::from_millis(gate_hold_ms));
            drop(peer_guard);
        });
        events.clear();
        poll_until_stats(
            &mut store,
            &mut events,
            Instant::now() + Duration::from_secs(20),
            |s| s.fetched >= burst as u64,
        );
        releaser.join().unwrap();

        let burst_stats = store.stats();
        let probe_hit = store.lookup(&histories[0].0, 0, u64::MAX).unwrap();
        let wall_seconds = probe_hit.bytes as f64 / burst_stats.inbound_rate.max(1.0);
        assert!(
            !flare_selene::worth_restore(wall_seconds, prefill_saved_s),
            "wall-clock inbound_rate must reflect concurrent gate contention: wall={wall_seconds:.4}s (inbound_rate={})",
            burst_stats.inbound_rate
        );
        // Zero false cost rejections across every record immediately after the burst.
        let rejected = histories
            .iter()
            .filter(|(h, _)| {
                let hit = store.lookup(h, 0, u64::MAX).unwrap();
                !flare_selene::worth_restore(hit.estimated_seconds, prefill_saved_s)
            })
            .count();
        assert_eq!(
            rejected, 0,
            "concurrent burst under CopyEngineGate contention must not cost-reject active-fast restores (active_rate={}, wall_rate={})",
            burst_stats.active_inbound_rate, burst_stats.inbound_rate
        );

        // Genuine slow active transfers (no gate hold) still depress active_inbound_rate and reject.
        slow_active.store(true, Ordering::Relaxed);
        for seq in 0..3usize {
            let (h, key) = &histories[seq];
            let hit = store.lookup(h, 0, u64::MAX).unwrap();
            let before = store.stats().fetched;
            store
                .fetch(
                    hit,
                    InboundTicket {
                        key: *key,
                        pages: vec![
                            PageId(200 + seq as u32 * 2),
                            PageId(200 + seq as u32 * 2 + 1),
                        ],
                        slot: StateSlotId(20 + seq as u32),
                    },
                )
                .unwrap();
            events.clear();
            poll_until_stats(
                &mut store,
                &mut events,
                Instant::now() + Duration::from_secs(15),
                |s| s.fetched > before,
            );
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, StoreEvent::Fetched { result: Ok(_), .. }))
            );
        }
        let slow_hit = store.lookup(&histories[0].0, 0, u64::MAX).unwrap();
        assert!(
            !flare_selene::worth_restore(slow_hit.estimated_seconds, 0.350),
            "genuine slow active copy must still fail worth_restore: estimated={:.4}s (active_rate={})",
            slow_hit.estimated_seconds,
            store.stats().active_inbound_rate
        );

        store.close().unwrap();
        drop(store);
        let _ = std::fs::remove_dir_all(directory);
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    #[ignore = "requires FLARE_OFFLOAD_TEST_CORE naming an exported core and a free GPU 0"]
    fn transfers_round_trip_pages_and_a_row_through_a_loaded_core() {
        use crate::{
            cuda::Stream,
            runtime_core::{LoadOptions, NativeModel},
            startup::StartupProgress,
        };
        let Some(core) = std::env::var_os("FLARE_OFFLOAD_TEST_CORE") else {
            eprintln!("skipping: FLARE_OFFLOAD_TEST_CORE is unset");
            return;
        };
        let model = unsafe {
            NativeModel::load(
                crate::runtime_core::test_support::authorize(std::path::Path::new(&core)),
                &[0],
                &LoadOptions::default(),
                &StartupProgress::silent(),
            )
        }
        .unwrap();
        let manifest = model.manifests().unwrap().remove(0);
        let geometry = vec![manifest.cache.clone().unwrap()];
        let rank = &geometry[0];
        let (context, device) = (manifest.context, manifest.device);
        let layout = Layout::new(&geometry).unwrap();
        assert!(rank.page_capacity >= 8 && rank.row_capacity >= 4);
        let capacity = rank.page_capacity as u32;
        let sources = [1, 7, capacity / 2, capacity - 1];
        let targets = [2, 9, capacity / 2 + 1, capacity - 2];
        let (source_slot, target_slot) = (1u32, 2u32);

        let seed = |plane: usize, unit: u32| (plane as u64 + 1) * 1_000_003 + u64::from(unit);
        let row_plane = rank.planes.len();

        let stream = Stream::open(context, device).unwrap();
        let largest = rank
            .planes
            .iter()
            .chain([&rank.row])
            .map(|plane| plane.unit_bytes as usize)
            .max()
            .unwrap();
        let mut staging = stream.host_buffer(largest).unwrap();
        let mut write_unit = |address: u64, bytes: usize, seed: u64| {
            fill(&mut staging.bytes_mut()[..bytes], seed);
            unsafe { stream.upload(address as usize, &staging, 0, bytes) }.unwrap();
            stream.synchronize().unwrap();
        };
        for (plane, geometry) in rank.planes.iter().enumerate() {
            for id in sources {
                write_unit(
                    geometry.unit_address(u64::from(id)),
                    geometry.unit_bytes as usize,
                    seed(plane, id),
                );
            }
            for id in targets {
                write_unit(
                    geometry.unit_address(u64::from(id)),
                    geometry.unit_bytes as usize,
                    0xDD,
                );
            }
        }
        write_unit(
            rank.row.unit_address(u64::from(source_slot)),
            rank.row.unit_bytes as usize,
            seed(row_plane, source_slot),
        );
        write_unit(
            rank.row.unit_address(u64::from(target_slot)),
            rank.row.unit_bytes as usize,
            0xDD,
        );

        let pages = sources.len() as u64;
        let bytes = (pages * layout.page_record_bytes + layout.row_record_bytes) as usize;
        let mut pool = SlabPool::new(
            layout.page_record_bytes,
            layout.record_slots(pages as usize, true),
            0,
        )
        .unwrap();
        pool.register(&crate::offload::registrar::CudaRegistrar, context)
            .unwrap();
        let page_slabs: Vec<usize> = (0..pages)
            .map(|_| {
                let slab = pool.allocate_page().unwrap();
                pool.slot_address(slab)
            })
            .collect();
        let row = pool.allocate_page().unwrap();
        let row_slab = pool.slot_address(row);
        let host = page_slabs[0];

        let mut transfers = Copiers::new(Vec::new())
            .start(&[(context, device)], geometry.clone(), Some(&pool))
            .unwrap();
        let wait = |transfers: &mut Transfers| -> Reply {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut replies = Vec::new();
            while replies.is_empty() {
                assert!(Instant::now() < deadline, "no transfer reply within 60 s");
                transfers.poll(&mut replies);
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(replies.len(), 1);
            replies.pop().unwrap()
        };
        transfers
            .submit(Job {
                codec: None,
                replication: Default::default(),
                id: JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: sources
                    .iter()
                    .zip(&page_slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(source_slot), vec![row_slab])),
            })
            .unwrap();
        assert_eq!(transfers.in_flight(), 1);
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.id, JobId(1));
        assert_eq!(reply.direction, Direction::Out);
        assert_eq!(reply.bytes, pages * rank.page_bytes() + rank.row.unit_bytes);
        assert_eq!(transfers.in_flight(), 0);

        // SAFETY: No copy is in flight and the mapping stays valid.
        let image = unsafe { std::slice::from_raw_parts(host as *const u8, bytes) };
        let mut expected = vec![0u8; bytes];
        for (index, id) in sources.iter().enumerate() {
            let record = page_slabs[index] - host;
            for (plane, geometry) in rank.planes.iter().enumerate() {
                let start = record + layout.ranks[0].plane_offsets[plane] as usize;
                fill(
                    &mut expected[start..start + geometry.unit_bytes as usize],
                    seed(plane, *id),
                );
            }
        }
        let row_start = row_slab - host + layout.ranks[0].row_offset as usize;
        fill(
            &mut expected[row_start..row_start + rank.row.unit_bytes as usize],
            seed(row_plane, source_slot),
        );
        assert!(
            image == &expected[..],
            "host records differ from the device units"
        );

        for (plane, geometry) in rank.planes.iter().enumerate() {
            for id in sources {
                write_unit(
                    geometry.unit_address(u64::from(id)),
                    geometry.unit_bytes as usize,
                    0xEE + plane as u64,
                );
            }
        }
        write_unit(
            rank.row.unit_address(u64::from(source_slot)),
            rank.row.unit_bytes as usize,
            0xEE,
        );

        transfers
            .submit(Job {
                codec: None,
                replication: Default::default(),
                id: JobId(2),
                window: 0,
                direction: Direction::In,
                pages: targets
                    .iter()
                    .zip(&page_slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(target_slot), vec![row_slab])),
            })
            .unwrap();
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.direction, Direction::In);
        assert_eq!(reply.bytes, pages * rank.page_bytes() + rank.row.unit_bytes);

        let read_unit = |address: u64, bytes: usize| -> Vec<u8> {
            unsafe { stream.download(&staging, address as usize, bytes) }.unwrap();
            stream.synchronize().unwrap();
            staging.bytes()[..bytes].to_vec()
        };
        for (plane, geometry) in rank.planes.iter().enumerate() {
            for (source, target) in sources.iter().zip(targets) {
                let mut wanted = vec![0u8; geometry.unit_bytes as usize];
                fill(&mut wanted, seed(plane, *source));
                let actual = read_unit(
                    geometry.unit_address(u64::from(target)),
                    geometry.unit_bytes as usize,
                );
                assert!(
                    actual == wanted,
                    "plane {} ({plane}) page {target} differs from page {source}",
                    geometry.name
                );
            }
        }
        let mut wanted = vec![0u8; rank.row.unit_bytes as usize];
        fill(&mut wanted, seed(row_plane, source_slot));
        let actual = read_unit(
            rank.row.unit_address(u64::from(target_slot)),
            rank.row.unit_bytes as usize,
        );
        assert!(
            actual == wanted,
            "row {target_slot} differs from row {source_slot}"
        );

        for (index, (id, slot)) in [
            (capacity, 1),
            (0, 0),
            (0, rank.row_capacity as u32),
        ]
        .into_iter()
        .enumerate()
        {
            transfers
                .submit(Job {
                    codec: None,
                    replication: Default::default(),
                    id: JobId(3 + index as u64),
                    window: 0,
                    direction: Direction::Out,
                    pages: vec![(PageId(id), page_slabs[0])],
                    row: Some((StateSlotId(slot), vec![row_slab])),
                })
                .unwrap();
            let reply = wait(&mut transfers);
            assert!(reply.result.is_err());
            assert_eq!(reply.bytes, 0);
        }
        assert_eq!(transfers.in_flight(), 0);
        transfers.close().unwrap();
        assert!(transfers.submit(job(Direction::Out)).is_err());
        drop(transfers);
        drop(pool);
        drop(staging);
        drop(stream);
        drop(model);
    }

    /// Two contexts on the first two devices, each with `k` and `v` page planes
    /// and a row plane; a split pool must cost each device only its part and
    /// carry each rank's units in that rank's part.
    #[cfg(feature = "runtime-core")]
    #[test]
    #[ignore = "requires two CUDA devices"]
    fn split_pools_cost_each_device_its_part_and_round_trip_units() {
        use crate::runtime_core::driver::Driver as Loader;
        use flare_selene::{Plane, slab::SlabPool};
        const PAGES: u64 = 80;
        const ROWS: u64 = 4;
        const ROW_BYTES: u64 = 10_000;
        const POOL_BYTES: u64 = 8 << 30;
        let loader = Loader::load().unwrap();
        let mut contexts = Vec::new();
        let mut geometry = Vec::new();
        let mut allocations = Vec::new();
        // SAFETY: Driver signatures match cuda.h and every output pointer is valid.
        unsafe {
            loader.check("cuInit", (loader.init)(0)).unwrap();
            for ordinal in 0..2 {
                let mut device = 0;
                loader
                    .check("cuDeviceGet", (loader.device)(&mut device, ordinal))
                    .unwrap();
                let mut context = std::ptr::null_mut();
                loader
                    .check(
                        "cuCtxCreate_v2",
                        (loader.context_create)(&mut context, 0, device),
                    )
                    .unwrap();
                let mut allocate = |bytes: u64| {
                    let mut address = 0;
                    loader
                        .check(
                            "cuMemAlloc_v2",
                            (loader.allocate)(&mut address, bytes as usize),
                        )
                        .unwrap();
                    allocations.push((context, address));
                    address
                };
                let planes = [("k", 8192u64), ("v", 4196)]
                    .into_iter()
                    .map(|(name, unit_bytes)| Plane {
                        name: name.into(),
                        address: allocate(unit_bytes * PAGES),
                        unit_bytes,
                    })
                    .collect();
                geometry.push(CacheGeometry {
                    placement: Default::default(),
                    codec_fields: Vec::new(),
                    snapshot_pages: Vec::new(),
                    page_tokens: 64,
                    page_capacity: PAGES,
                    row_capacity: ROWS,
                    row: Plane {
                        name: "state".into(),
                        address: allocate(ROW_BYTES * ROWS),
                        unit_bytes: ROW_BYTES,
                    },
                    planes,
                });
                contexts.push((context as usize, device));
            }
        }
        let free = || -> Vec<i64> {
            contexts
                .iter()
                .map(|&(context, _)| {
                    let (mut free, mut total) = (0, 0);
                    // SAFETY: The context outlives the call and both outputs are valid.
                    unsafe {
                        loader
                            .check("cuCtxSetCurrent", (loader.context_set)(context as _))
                            .unwrap();
                        loader
                            .check(
                                "cuMemGetInfo_v2",
                                (loader.memory_info)(&mut free, &mut total),
                            )
                            .unwrap();
                    }
                    free as i64
                })
                .collect()
        };
        let layout = Layout::new(&geometry).unwrap();
        let before = free();
        let mut registered = SlabPool::sized(&layout, POOL_BYTES, 0).unwrap();
        registered
            .register(&crate::offload::registrar::CudaRegistrar, contexts[0].0)
            .unwrap();
        let with_registered = free();
        drop(registered);
        let between = free();
        let pool = SlabPool::sized_by_rank(
            &layout,
            POOL_BYTES,
            0,
            &contexts,
            &crate::offload::registrar::CudaRegistrar,
        )
        .unwrap();
        let with_split = free();
        let mib = |bytes: i64| bytes as f64 / (1 << 20) as f64;
        for rank in 0..2 {
            let registered = before[rank] - with_registered[rank];
            let split = between[rank] - with_split[rank];
            eprintln!(
                "rank {rank}: registering {:.1} GiB costs {:.1} MiB, its split part {:.1} MiB",
                POOL_BYTES as f64 / (1u64 << 30) as f64,
                mib(registered),
                mib(split)
            );
            assert!(registered > 0, "registration cost rank {rank} nothing");
            assert!(
                split * 4 <= registered * 3,
                "rank {rank}'s split part costs {split} bytes against {registered} registered"
            );
        }
        assert!(pool.registered());
        assert_eq!(pool.page_bytes() as u64, layout.page_record_bytes);
        let parts = pool.rank_parts().unwrap();
        assert_eq!(parts.len(), 2);

        fn fill(bytes: &mut [u8], seed: u64) {
            for (index, byte) in bytes.iter_mut().enumerate() {
                let index = index as u64;
                *byte = (index.wrapping_mul(29) ^ seed.wrapping_mul(7907) ^ (index >> 7)) as u8;
            }
        }
        let seed = |rank: usize, plane: usize, unit: u32| {
            (rank as u64 + 1) * 1_000_000_007 + (plane as u64 + 1) * 1_000_003 + u64::from(unit)
        };
        let write = |context: usize, address: u64, bytes: &[u8]| unsafe {
            loader
                .check("cuCtxSetCurrent", (loader.context_set)(context as _))
                .unwrap();
            loader
                .check(
                    "cuMemcpyHtoD_v2",
                    (loader.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                )
                .unwrap();
        };
        let read = |context: usize, address: u64, length: usize| -> Vec<u8> {
            let mut bytes = vec![0u8; length];
            unsafe {
                loader
                    .check("cuCtxSetCurrent", (loader.context_set)(context as _))
                    .unwrap();
                loader
                    .check(
                        "cuMemcpyDtoH_v2",
                        (loader.download)(bytes.as_mut_ptr().cast(), address, length),
                    )
                    .unwrap();
            }
            bytes
        };
        let sources: Vec<u32> = (1..=WINDOW_PAGES as u32 / 2).collect();
        let targets: Vec<u32> = sources
            .iter()
            .map(|id| id + WINDOW_PAGES as u32 / 2)
            .collect();
        let row_plane = 2;
        for (rank, (rank_geometry, &(context, _))) in geometry.iter().zip(&contexts).enumerate() {
            for (plane, unit) in rank_geometry.planes.iter().enumerate() {
                for &id in &sources {
                    let mut bytes = vec![0u8; unit.unit_bytes as usize];
                    fill(&mut bytes, seed(rank, plane, id));
                    write(context, unit.unit_address(u64::from(id)), &bytes);
                }
            }
            let mut bytes = vec![0u8; ROW_BYTES as usize];
            fill(&mut bytes, seed(rank, row_plane, 1));
            write(context, rank_geometry.row.unit_address(1), &bytes);
        }
        let pool = pool;
        let slabs: Vec<usize> = sources
            .iter()
            .map(|_| {
                let slab = pool.allocate_page().unwrap();
                pool.slot_address(slab)
            })
            .collect();
        let row = pool.allocate_page().unwrap();
        let row_slab = pool.slot_address(row);
        let mut transfers = Copiers::new(Vec::new())
            .start(&contexts, geometry.clone(), Some(&pool))
            .unwrap();
        let wait = |transfers: &mut Transfers| -> Reply {
            let deadline = Instant::now() + Duration::from_secs(60);
            let mut replies = Vec::new();
            while replies.is_empty() {
                assert!(Instant::now() < deadline, "no transfer reply within 60 s");
                transfers.poll(&mut replies);
                std::thread::sleep(Duration::from_millis(1));
            }
            replies.pop().unwrap()
        };
        let unit_bytes: u64 = geometry
            .iter()
            .map(|rank| sources.len() as u64 * rank.page_bytes() + ROW_BYTES)
            .sum();
        transfers
            .submit(Job {
                codec: None,
                replication: Default::default(),
                id: JobId(1),
                window: 0,
                direction: Direction::Out,
                pages: sources
                    .iter()
                    .zip(&slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(1), vec![row_slab])),
            })
            .unwrap();
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.bytes, unit_bytes);

        // Each rank's units must sit in its own part, which the host can read.
        for (rank, part) in parts.iter().enumerate() {
            let offsets = &layout.ranks[rank].plane_offsets;
            for (index, &id) in sources.iter().enumerate() {
                let record = part.page(slabs[index]).unwrap().unwrap() as usize;
                for (plane, unit) in geometry[rank].planes.iter().enumerate() {
                    let mut wanted = vec![0u8; unit.unit_bytes as usize];
                    fill(&mut wanted, seed(rank, plane, id));
                    // SAFETY: The part is mapped for the host and no copy is in flight.
                    let actual = unsafe {
                        std::slice::from_raw_parts(
                            (record + offsets[plane] as usize) as *const u8,
                            unit.unit_bytes as usize,
                        )
                    };
                    assert!(
                        actual == &wanted[..],
                        "rank {rank} plane {plane} page {id} differs in its host part"
                    );
                }
            }
            let row = part.page(row_slab).unwrap().unwrap() as usize;
            let mut wanted = vec![0u8; ROW_BYTES as usize];
            fill(&mut wanted, seed(rank, row_plane, 1));
            // SAFETY: As above.
            let actual =
                unsafe { std::slice::from_raw_parts(row as *const u8, ROW_BYTES as usize) };
            assert!(
                actual == &wanted[..],
                "rank {rank} row differs in its host part"
            );
        }

        transfers
            .submit(Job {
                codec: None,
                replication: Default::default(),
                id: JobId(2),
                window: 0,
                direction: Direction::In,
                pages: targets
                    .iter()
                    .zip(&slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(2), vec![row_slab])),
            })
            .unwrap();
        let reply = wait(&mut transfers);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.bytes, unit_bytes);
        for (rank, (rank_geometry, &(context, _))) in geometry.iter().zip(&contexts).enumerate() {
            for (plane, unit) in rank_geometry.planes.iter().enumerate() {
                for (source, target) in sources.iter().zip(&targets) {
                    let mut wanted = vec![0u8; unit.unit_bytes as usize];
                    fill(&mut wanted, seed(rank, plane, *source));
                    let actual = read(
                        context,
                        unit.unit_address(u64::from(*target)),
                        unit.unit_bytes as usize,
                    );
                    assert!(
                        actual == wanted,
                        "rank {rank} plane {plane} page {target} differs from page {source}"
                    );
                }
            }
            let mut wanted = vec![0u8; ROW_BYTES as usize];
            fill(&mut wanted, seed(rank, row_plane, 1));
            let actual = read(
                context,
                rank_geometry.row.unit_address(2),
                ROW_BYTES as usize,
            );
            assert!(actual == wanted, "rank {rank} row 2 differs from row 1");
        }
        transfers.close().unwrap();
        drop(transfers);

        // Also exercise the gated transfer path: holding a PeerGraphGuard must defer
        // offload batches until dropped, and the transfer must complete cleanly once released.
        let gate = std::sync::Arc::new(crate::offload::CopyEngineGate::new());
        let mut gated = Copiers::with_gate(Vec::new(), Some(std::sync::Arc::clone(&gate)))
            .start(&contexts, geometry.clone(), Some(&pool))
            .unwrap();
        let peer_guard = gate.enter_peer_graph().unwrap();
        gated
            .submit(Job {
                codec: None,
                replication: Default::default(),
                id: JobId(3),
                window: 0,
                direction: Direction::Out,
                pages: sources
                    .iter()
                    .zip(&slabs)
                    .map(|(id, slab)| (PageId(*id), *slab))
                    .collect(),
                row: Some((StateSlotId(1), vec![row_slab])),
            })
            .unwrap();
        std::thread::sleep(Duration::from_millis(30));
        let mut early = Vec::new();
        gated.poll(&mut early);
        assert!(
            early.is_empty(),
            "gated offload transfer completed while PeerGraphGuard was held"
        );
        drop(peer_guard);
        let reply = wait(&mut gated);
        assert!(reply.result.is_ok(), "{:?}", reply.result);
        assert_eq!(reply.bytes, unit_bytes);
        gated.close().unwrap();
        drop(gated);

        drop(pool);
        let released = free();
        for rank in 0..2 {
            assert!(
                released[rank] + (4 << 20) >= between[rank],
                "rank {rank} kept {} MiB after the split pool was dropped",
                mib(between[rank] - released[rank])
            );
        }
        // SAFETY: Every allocation belongs to its context and nothing uses it.
        unsafe {
            for (context, address) in allocations {
                loader
                    .check("cuCtxSetCurrent", (loader.context_set)(context))
                    .unwrap();
                loader
                    .check("cuMemFree_v2", (loader.free)(address))
                    .unwrap();
            }
            for (context, _) in contexts {
                loader
                    .check("cuCtxDestroy_v2", (loader.context_destroy)(context as _))
                    .unwrap();
            }
        }
    }
    #[test]
    fn multi_piece_rows_expand_for_unequal_registered_and_split_ranks() {
        let ranks = [
            geometry(64, &[("kv", 4096)], 5 * 4096 - 17),
            geometry(64, &[("kv", 8192)], 3 * 4096 - 3),
        ];
        let layout = Layout::new(&ranks).unwrap();
        let pool = SlabPool::new(layout.page_record_bytes, 7, 0).unwrap();
        let slots: Vec<_> = (0..layout.row_slots())
            .map(|_| {
                let slot = pool.allocate_page().unwrap();
                pool.slot_address(slot)
            })
            .collect();
        let registered = pool.registered_parts(&layout, 0x2000_0000);
        let split: Vec<_> = (0..ranks.len())
            .map(|rank| {
                rank_part(
                    slots[0]..slots[0] + 7 * layout.page_record_bytes as usize,
                    (
                        layout.page_record_bytes as usize,
                        7,
                        0x3000_0000 + rank * 0x1000_0000,
                        layout.page_share(rank) as usize,
                    ),
                )
            })
            .collect();
        for parts in [&registered, &split] {
            for (rank, geometry) in ranks.iter().enumerate() {
                let mut job = Job {
                    codec: None,
                    replication: Default::default(),
                    id: JobId(1),
                    window: 0,
                    direction: Direction::Out,
                    pages: vec![],
                    row: Some((StateSlotId(1), slots.clone())),
                };
                let mut copies = Vec::new();
                expand(
                    geometry,
                    &layout.ranks[rank],
                    Some(&parts[rank]),
                    &job,
                    &mut copies,
                )
                .unwrap();
                let share = layout.page_share(rank);
                assert_eq!(
                    copies.len(),
                    geometry.row.unit_bytes.div_ceil(share) as usize
                );
                for (piece, copy) in copies.iter().enumerate() {
                    let offset = piece as u64 * share;
                    assert_eq!(
                        *copy,
                        Descriptor {
                            destination: parts[rank].page(slots[piece]).unwrap().unwrap(),
                            source: geometry.row.unit_address(1) + offset,
                            bytes: (geometry.row.unit_bytes - offset).min(share) as usize,
                        }
                    );
                }
                job.row.as_mut().unwrap().1[1] = slots[0];
                assert!(
                    expand(
                        geometry,
                        &layout.ranks[rank],
                        Some(&parts[rank]),
                        &job,
                        &mut copies
                    )
                    .is_err()
                );
            }
        }
    }

    #[test]
    fn serve_rank_requests_carries_urgent_outbound_and_drops_on_empty_inbound_or_error() {
        use std::sync::{Barrier, Mutex};

        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        gate.set_background_urgent(true);
        gate.set_urgent_wave_deadline_for_test(Some(Duration::from_secs(5)));

        let geom = vec![geometry(4, &[("k", 16)], 4)];
        let layout = Layout::new(&geom).unwrap();
        let shared = Arc::new(SharedRankWorker::new(
            0,
            RankSpec::new(geom[0].clone(), layout.ranks[0].clone(), false, None, Some(&gate)),
        ));
        let (reply_tx, reply_rx) = mpsc::channel::<RankReply>();
        // Records (window, had_carried_lease_on_entry) for each executed job.
        let observed = Arc::new(Mutex::new(Vec::<(u32, bool)>::new()));
        let obs = Arc::clone(&observed);
        let gate_worker = Arc::clone(&gate);
        let shared_worker = Arc::clone(&shared);
        let win2_started = Arc::new(Barrier::new(2));
        let win2_release = Arc::new(Barrier::new(2));
        let win2_started_w = Arc::clone(&win2_started);
        let win2_release_w = Arc::clone(&win2_release);

        let worker = std::thread::spawn(move || {
            serve_rank_requests_with_lease(
                0,
                &shared_worker,
                Some(gate_worker),
                (),
                |_, job, _, _, gate, carried| {
                    let had_carried = carried.is_some();
                    obs.lock().unwrap().push((job.window, had_carried));
                    let gate = gate.expect("test attaches CopyEngineGate");
                    if job.window == 4 {
                        // Simulate error while holding a carried lease: serve_rank_requests_with_lease
                        // must drop the lease on Err so waiting peer graphs unblock.
                        return (Err(invalid("simulated outbound copy failure")), 0);
                    }
                    if job.direction == Direction::Out {
                        if let Some(lease) = carried.as_ref() {
                            lease.record_continued_quantum();
                        } else {
                            *carried = Some(
                                gate.enter_offload_batch(crate::offload::OffloadPriority::Background)
                                    .unwrap(),
                            );
                            gate.gate()
                                .set_urgent_wave_deadline_for_test(Some(Duration::from_secs(5)));
                        }
                        if job.window == 2 {
                            win2_started_w.wait();
                            win2_release_w.wait();
                        }
                    } else {
                        assert!(
                            !had_carried,
                            "inbound job must drop any carried outbound lease before execute"
                        );
                        let _urgent = gate
                            .enter_offload_batch(crate::offload::OffloadPriority::Urgent)
                            .unwrap();
                    }
                    (Ok(()), 64)
                },
                |_| Ok(()),
            );
        });

        let offer_job = |window: u32, direction: Direction| {
            let mut j = job(direction);
            j.window = window;
            shared
                .offer(RankRequest {
                    client_id: 1,
                    job: j,
                    part: None,
                    decode: None,
                    reply_to: reply_tx.clone(),
                    cursor: Default::default(),
                    active_elapsed: Duration::ZERO,
                })
                .unwrap();
        };

        // Case 1: Hold a peer graph while queueing two outbound jobs so job 1 is
        // guaranteed to be queued before job 0 completes. Job 0 acquires the lease,
        // job 1 receives it via `try_pop_next_outbound()`, then job 1 sees empty
        // and drops the lease before blocking on `shared.pop_next()`.
        let hold = gate.enter_peer_graph().unwrap();
        offer_job(0, Direction::Out);
        offer_job(1, Direction::Out);
        gate.wait_offload_waiting(1, Duration::from_secs(5));
        drop(hold);
        let r0 = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let r1 = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(r0.result.is_ok() && r1.result.is_ok());
        assert_eq!((r0.window, r1.window), (0, 1));
        // Lease MUST have been dropped when `try_pop_next_outbound()` saw None, so a
        // peer graph enters immediately without blocking.
        let peer_after_empty = gate.enter_peer_graph().unwrap();
        drop(peer_after_empty);
        // 1 initial lease acquisition (job 0) + 1 continued quantum (job 1) = 2 quanta.
        assert_eq!(gate.stats().background_quanta, 2);

        // Case 2: While outbound job 2 holds an urgent wave lease, queue an inbound
        // restore (job 3); job 2 must drop its carried lease on completion so job 3
        // runs immediately with `had_carried == false`.
        offer_job(2, Direction::Out);
        win2_started.wait();
        offer_job(3, Direction::In);
        win2_release.wait();
        let r2 = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let r3 = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(r2.result.is_ok() && r3.result.is_ok());
        assert_eq!((r2.window, r3.window), (2, 3));
        assert_eq!(gate.stats().background_quanta, 3);

        // Case 3: Queue Out (window 5) -> Out error (window 4) while holding a peer
        // graph; job 5 carries its lease into job 4, and job 4's Err drops the lease
        // cleanly so a subsequent peer graph enters immediately.
        let hold = gate.enter_peer_graph().unwrap();
        offer_job(5, Direction::Out);
        offer_job(4, Direction::Out);
        gate.wait_offload_waiting(1, Duration::from_secs(5));
        drop(hold);
        let r5 = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let r4 = reply_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(r5.result.is_ok());
        assert!(r4.result.is_err());
        let peer_after_err = gate.enter_peer_graph().unwrap();
        drop(peer_after_err);
        assert_eq!(gate.stats().background_quanta, 4);

        assert!(shared.begin_detach_client(1));
        worker.join().unwrap();

        assert_eq!(
            *observed.lock().unwrap(),
            vec![
                (0, false),
                (1, true),
                (2, false),
                (3, false),
                (5, false),
                (4, true),
            ]
        );
    }

    pub(super) fn poll_replies(transfers: &mut Transfers, expected: usize, deadline: Instant) -> Vec<Reply> {
        let mut replies = Vec::new();
        while replies.len() < expected {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {expected} replies (received {})",
                replies.len()
            );
            transfers.poll(&mut replies);
            if replies.len() < expected {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        replies
    }

    pub(super) fn job_with(id: u64, window: u32, direction: Direction) -> Job {
        Job {
            codec: None,
            replication: Default::default(),
            id: JobId(id),
            window,
            direction,
            pages: vec![(PageId(1), 0x10000)],
            row: None,
        }
    }

    #[test]
    fn earned_capture_copies_a_batch_under_replenished_restores() {
        for promote in [false, true] {
            let geom = geometry(64, &[("kv", 4096)], 4096);
            let layout = Layout::new(std::slice::from_ref(&geom)).unwrap();
            let gate = Arc::new(crate::offload::CopyEngineGate::new());
            let worker = SharedRankWorker::new(0, RankSpec::new(
                geom, layout.ranks[0].clone(), false, None, Some(&gate),
            ));
            let offer = |id, direction| worker.offer(RankRequest {
                client_id: if direction == Direction::In { 1 } else { 2 },
                job: job_with(id, 0, direction), part: None, decode: None,
                reply_to: mpsc::channel().0, cursor: CaptureCursor::default(), active_elapsed: Duration::ZERO,
            }).unwrap();
            let urgent = offload_priority(Direction::In);
            let background = offload_priority(Direction::Out);
            std::thread::scope(|scope| {
                let (finish, watch) = mpsc::channel::<()>();
                let watched = gate.clone();
                scope.spawn(move || {
                    if watch.recv_timeout(Duration::from_secs(3)) == Err(RecvTimeoutError::Timeout) {
                        watched.poison("sibling and capture must drain the reserved wave");
                    }
                });
                offer(0, Direction::Out);
                offer(1, Direction::In);
                let mut id = 1;
                for _ in 0..MAX_INBOUND_STREAK {
                    let r = worker.pop_next().unwrap();
                    assert_eq!(r.job.id, JobId(id));
                    drop(gate.enter_offload_batch(urgent).unwrap());
                    worker.clear_executing();
                    id += 1;
                    offer(id, Direction::In);
                }
                let mut captured = [0u8; 3];
                for round in 0..2 {
                    let peer = gate.enter_peer_graph().unwrap();
                    let mut capture = worker.pop_next().unwrap();
                    assert_eq!(capture.job.direction, Direction::Out, "suspension erased the capture waiter");
                    let timed = TimedGate::for_request(&gate, &worker, Direction::Out, &mut capture.cursor);
                    assert!(timed.enter_offload_batch(background).is_err() && timed.paused.get());
                    worker.suspend_capture(capture);

                    let mut restore = worker.pop_next().unwrap();
                    assert_eq!(restore.job.id, JobId(id));
                    let timed = TimedGate::for_request(&gate, &worker, Direction::In, &mut restore.cursor);
                    assert!(timed.try_enter_offload_batch(urgent).unwrap().is_none());
                    // CPU staging remains runnable before the H2D gate opens.
                    let decoded = [0x5au8, 0x39, 0x6c].map(|byte| byte ^ 0xff);
                    id += 1;
                    offer(id, Direction::In);
                    if promote && round == 1 {
                        gate.set_background_urgent(true);
                        for _ in 0..super::super::copy_gate::MAX_PEER_STREAK_URGENT {
                            drop(gate.enter_peer_graph().unwrap());
                        }
                        assert!(gate.should_yield_to_offload(), "suspension erased the capture waiter");
                    }
                    drop(peer);
                    if promote && round == 1 {
                        assert!(gate.would_wait_offload(urgent).unwrap(), "expected a reserved capture wave");
                    }
                    let _lease = timed.enter_offload_batch(urgent).unwrap();
                    captured.copy_from_slice(&decoded);
                    worker.clear_executing();
                }
                assert!(gate.should_yield_to_offload(), "suspension erased the capture waiter");
                let mut capture = worker.pop_next().unwrap();
                assert_eq!(capture.job.direction, Direction::Out);
                let timed = TimedGate::for_request(&gate, &worker, Direction::Out, &mut capture.cursor);
                let batch = [Descriptor { source: 0, destination: 0, bytes: captured.len() }];
                let mut host = [0; 3];
                let copied = copy_descriptor_batches(&batch, 3, timed.cursor(), |descs| {
                    let _lease = timed.enter_offload_batch(background)?;
                    host.copy_from_slice(&captured[..descs[0].bytes]);
                    Ok(descs[0].bytes as u64)
                }).unwrap();
                assert_eq!((copied, host), (3, [0xa5, 0xc6, 0x93]));
                assert!(!gate.should_yield_to_offload());
                worker.clear_executing();
                assert_eq!(worker.pop_next().unwrap().job.id, JobId(id));
                drop(finish);
            });
        }
    }

    #[test]
    fn poisoned_capture_reports_failure_instead_of_yielding_to_a_restore() {
        let geom = geometry(64, &[("kv", 4096)], 4096);
        let layout = Layout::new(std::slice::from_ref(&geom)).unwrap();
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let worker = SharedRankWorker::new(0, RankSpec::new(
            geom, layout.ranks[0].clone(), false, None, Some(&gate),
        ));
        let request = |id, direction| RankRequest {
            client_id: id, job: job_with(id, 0, direction), part: None, decode: None,
            reply_to: mpsc::channel().0, cursor: CaptureCursor::default(),
            active_elapsed: Duration::ZERO,
        };
        worker.offer(request(1, Direction::Out)).unwrap();
        let capture = worker.pop_next().unwrap();
        let mut timed = TimedGate::new(&gate);
        timed.capture = Some((&worker, &capture.cursor));
        let priority = offload_priority(Direction::Out);
        drop(timed.enter_offload_batch(priority).unwrap());
        worker.offer(request(2, Direction::In)).unwrap();
        gate.poison("unconfirmed peer drain");
        let err = timed.enter_offload_batch(priority).err().expect("no further DMA");
        assert!(err.to_string().contains("unconfirmed peer drain"), "{err}");
        assert!(!timed.paused.get(), "the worker must reply, not requeue");
    }

    #[test]
    fn rank_hub_final_detach_withdraws_capture_without_reopening_before_exit() {
        let hub = RankHub::default();
        let contexts = [(1, 0)];
        let geom = [geometry(64, &[("kv", 4096)], 4096)];
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let mut capture = spawn_hub_client(&hub, &contexts, &geom, vec![None], Some(gate.clone()),
            |_, _, _, _, timed, _, _| {
                let result = timed.unwrap().enter_offload_batch(super::super::OffloadPriority::Background);
                match result { Ok(_) => panic!("detached capture issued DMA"), Err(e) => (Err(e), 0) }
            }).unwrap();
        let worker = capture.ranks[0].worker.as_ref().unwrap().clone();
        let peer = gate.enter_peer_graph().unwrap();
        capture.submit(job_with(1, 0, Direction::Out)).unwrap();
        gate.wait_offload_waiting(1, Duration::from_secs(3));
        assert!(worker.wait_for_exit(Duration::ZERO).is_err());
        let (joined, complete) = mpsc::channel();
        let detach = std::thread::spawn(move || { drop(capture); joined.send(()).unwrap(); });
        complete.recv_timeout(Duration::from_secs(3)).unwrap();
        detach.join().unwrap();
        assert!(!worker.panicked.load(Ordering::Acquire));
        worker.wait_for_exit(Duration::ZERO).unwrap();
        drop(peer);
        let replacement = spawn_hub_client(&hub, &contexts, &geom, vec![None], Some(gate),
            |_, _, _, _, _, _, _| (Ok(()), 1)).unwrap();
        assert!(!Arc::ptr_eq(&worker, replacement.ranks[0].worker.as_ref().unwrap()));
    }

    #[test]
    fn rank_hub_resumes_capture_after_sibling_restore_without_replaying_a_batch() {
        let hub = RankHub::default();
        let contexts = [(1, 0)];
        let geom = [geometry(64, &[("kv", 4096)], 4096)];
        let gate = Arc::new(crate::offload::CopyEngineGate::new());
        let (progress, events) = mpsc::channel();
        let (release, ready) = mpsc::channel();
        let ready = Mutex::new(ready);
        let timeout = Duration::from_secs(5);
        let mut capture = spawn_hub_client(&hub, &contexts, &geom, vec![None], Some(gate.clone()),
            move |_, job, _, _, timed, _, _| {
                let timed = timed.unwrap();
                let result = if job.direction == Direction::Out {
                    // Rebuild unsorted raw spans on every entry, including resume.
                    let mut spans = [8, 2, 6, 0, 10, 4].map(|source| Descriptor {
                        source, destination: 64 + source, bytes: 2,
                    }).to_vec();
                    coalesce_descriptors(&mut spans, 4);
                    copy_descriptor_batches(&spans, 4, timed.cursor(), |batch| {
                        let _lease = timed.enter_offload_batch(offload_priority(job.direction))?;
                        assert_eq!(batch.len(), 1);
                        assert_eq!(batch[0].bytes, 4);
                        let chunk = batch[0].source / 4;
                        progress.send(chunk).unwrap();
                        if chunk == 0 { ready.lock().unwrap().recv_timeout(timeout).unwrap(); }
                        Ok(4)
                    })
                } else {
                    timed.enter_offload_batch(offload_priority(job.direction)).map(|_lease| {
                        progress.send(3).unwrap();
                        8
                    })
                };
                match result { Ok(n) => (Ok(()), n), Err(e) => (Err(e), 0) }
            }).unwrap();
        let mut restore = spawn_hub_client(&hub, &contexts, &geom, vec![None], Some(gate),
            |_, _, _, _, _, _, _| unreachable!("sibling must share the rank")).unwrap();
        capture.submit(job_with(1, 0, Direction::Out)).unwrap();
        assert_eq!(events.recv_timeout(timeout).unwrap(), 0);
        restore.submit(job_with(1, 0, Direction::In)).unwrap();
        release.send(()).unwrap();
        for expected in [3, 1, 2] { assert_eq!(events.recv_timeout(timeout).unwrap(), expected); }
        let deadline = Instant::now() + timeout;
        for (client, expected) in [(&mut capture, 12), (&mut restore, 8)] {
            let reply = poll_replies(client, 1, deadline).pop().unwrap();
            reply.result.unwrap();
            assert_eq!(reply.bytes, expected);
            assert_eq!(client.in_flight(), 0);
            client.close().unwrap();
            assert!(client.submit(job_with(2, 0, Direction::In)).unwrap_err().to_string().contains("client has closed"));
        }
    }

    /// Bounded two-party rendezvous so a failing test never deadlocks inside Drop/join.
    struct BoundedRendezvous {
        arrived: Mutex<usize>,
        wake: Condvar,
    }

    impl BoundedRendezvous {
        fn new() -> Self {
            Self {
                arrived: Mutex::new(0),
                wake: Condvar::new(),
            }
        }

        fn wait(&self, timeout: Duration) -> bool {
            let deadline = Instant::now() + timeout;
            let mut count = self.arrived.lock().unwrap();
            *count += 1;
            if *count >= 2 {
                self.wake.notify_all();
                return true;
            }
            while *count < 2 {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return false;
                }
                let (guard, _) = self.wake.wait_timeout(count, remaining).unwrap();
                count = guard;
            }
            true
        }
    }

    #[test]
    fn rank_hub_serializes_concurrent_tiers_per_rank_and_keeps_ranks_parallel() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let rank_geom = geometry(64, &[("kv", 8192)], 4096);
        let geom = vec![rank_geom.clone(), rank_geom];
        let contexts = [(0x1000usize, 0i32), (0x2000usize, 1i32)];
        let hub = RankHub::default();

        let spawned = Arc::new(AtomicUsize::new(0));
        let active_per_rank = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
        let max_per_rank = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
        let active_total = Arc::new(AtomicUsize::new(0));
        let max_total = Arc::new(AtomicUsize::new(0));
        let parallel_rendezvous = Arc::new(BoundedRendezvous::new());
        let parallel_met = Arc::new(AtomicBool::new(true));

        let attach_tier = |parts: Vec<Option<RankPart>>| {
            let layout = Layout::new(&geom).unwrap();
            let sp = Arc::clone(&spawned);
            let apr = Arc::clone(&active_per_rank);
            let mpr = Arc::clone(&max_per_rank);
            let at = Arc::clone(&active_total);
            let mt = Arc::clone(&max_total);
            let rdv = Arc::clone(&parallel_rendezvous);
            let met = Arc::clone(&parallel_met);
            hub.attach_or_spawn(
                &contexts,
                geom.clone(),
                layout,
                parts,
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, shared, gate| {
                    sp.fetch_add(1, Ordering::AcqRel);
                    let apr = Arc::clone(&apr);
                    let mpr = Arc::clone(&mpr);
                    let at = Arc::clone(&at);
                    let mt = Arc::clone(&mt);
                    let rdv = Arc::clone(&rdv);
                    let met = Arc::clone(&met);
                    Ok(std::thread::spawn(move || {
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        serve_rank_requests(
                            rank,
                            &shared,
                            gate,
                            (),
                            |_, job, _part, _dec, _gate| {
                                let prev_rank = apr[rank].fetch_add(1, Ordering::AcqRel);
                                mpr[rank].fetch_max(prev_rank + 1, Ordering::AcqRel);
                                let prev_all = at.fetch_add(1, Ordering::AcqRel);
                                mt.fetch_max(prev_all + 1, Ordering::AcqRel);
                                // Bounded rendezvous on JobId(1) proves distinct ranks
                                // still run in parallel while each rank stays serialized.
                                if job.id == JobId(1) && job.window == 0 {
                                    if !rdv.wait(Duration::from_secs(5)) {
                                        met.store(false, Ordering::Release);
                                    }
                                } else {
                                    std::thread::sleep(Duration::from_millis(2));
                                }
                                at.fetch_sub(1, Ordering::AcqRel);
                                apr[rank].fetch_sub(1, Ordering::AcqRel);
                                (Ok(()), 8192)
                            },
                            |_| Ok(()),
                        );
                    }))
                },
            )
            .unwrap()
        };

        let mut memory = attach_tier(vec![None, None]);
        let mut disk = attach_tier(vec![None, None]);
        let mut pool = attach_tier(vec![None, None]);
        // Only 2 rank workers were spawned across all 3 tiers (not 6).
        assert_eq!(spawned.load(Ordering::Acquire), 2);

        memory.submit(job_with(1, 0, Direction::Out)).unwrap();
        for w in 1..4 {
            memory.submit(job_with(10, w, Direction::Out)).unwrap();
            disk.submit(job_with(20, w, Direction::In)).unwrap();
            pool.submit(job_with(30, w, Direction::In)).unwrap();
        }

        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(poll_replies(&mut memory, 4, deadline).len(), 4);
        assert_eq!(poll_replies(&mut disk, 3, deadline).len(), 3);
        assert_eq!(poll_replies(&mut pool, 3, deadline).len(), 3);

        assert!(parallel_met.load(Ordering::Acquire));
        assert_eq!(max_per_rank[0].load(Ordering::Acquire), 1);
        assert_eq!(max_per_rank[1].load(Ordering::Acquire), 1);
        assert_eq!(max_total.load(Ordering::Acquire), 2);

        pool.close().unwrap();
        disk.close().unwrap();
        memory.close().unwrap();
    }

    #[test]
    fn rank_hub_isolates_duplicate_job_ids_parts_and_decode_counters_across_clients() {
        use flare_selene::{geometry::CodecField, offload::KvCompression};

        let mut rank_geom = geometry(64, &[("kv", 8192)], 4096);
        rank_geom.placement = KvCompression::Cpu;
        rank_geom.codec_fields = vec![
            CodecField {
                buffer: "kv".to_owned(),
                offset: 0,
                length: 8192,
                encoding: 2,
            },
            CodecField {
                buffer: "state".to_owned(),
                offset: 0,
                length: 4096,
                encoding: 2,
            },
        ];
        let geom = vec![rank_geom];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();

        let part_memory = rank_part(0x1000_0000..0x1001_0000, (8192, 8, 0x2000_0000, 8192));
        let part_disk = rank_part(0x3000_0000..0x3001_0000, (8192, 8, 0x4000_0000, 8192));
        let part_memory_cmp = part_memory.clone();
        let part_disk_cmp = part_disk.clone();

        let work = move |_rank: usize,
                         _job: &Job,
                         part: Option<&RankPart>,
                         decode: Option<&flare_selene::codec_copy::DecodeCounters>,
                         _gate: Option<&TimedGate<'_, '_>>,
                         _pb: u64,
                         _rb: u64| {
            let tag_bytes = match part {
                Some(p) if p == &part_memory_cmp => 111u64,
                Some(p) if p == &part_disk_cmp => 222u64,
                None => 333u64,
                Some(_) => 999u64,
            };
            if let Some(counters) = decode {
                let mut totals = counters.lock().unwrap();
                totals.stored_bytes += tag_bytes;
            }
            (Ok(()), tag_bytes)
        };

        let mut memory =
            spawn_hub_client(&hub, &contexts, &geom, vec![Some(part_memory)], None, work).unwrap();
        let mut disk = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![Some(part_disk)],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let mut pool = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();

        // All 3 clients submit the exact same (JobId(1), window=0) concurrently.
        memory.submit(job_with(1, 0, Direction::Out)).unwrap();
        disk.submit(job_with(1, 0, Direction::In)).unwrap();
        pool.submit(job_with(1, 0, Direction::In)).unwrap();

        let deadline = Instant::now() + Duration::from_secs(5);
        let m_rep = poll_replies(&mut memory, 1, deadline);
        let d_rep = poll_replies(&mut disk, 1, deadline);
        let p_rep = poll_replies(&mut pool, 1, deadline);

        assert_eq!(m_rep[0].bytes, 111);
        assert_eq!(d_rep[0].bytes, 222);
        assert_eq!(p_rep[0].bytes, 333);

        // Per-client DecodeCounters stay strictly isolated (zero cross-tier double-counting).
        assert_eq!(
            memory
                .decode_counters()
                .unwrap()
                .lock()
                .unwrap()
                .stored_bytes,
            111
        );
        assert_eq!(
            disk.decode_counters().unwrap().lock().unwrap().stored_bytes,
            222
        );
        assert_eq!(
            pool.decode_counters().unwrap().lock().unwrap().stored_bytes,
            333
        );

        memory.close().unwrap();
        disk.close().unwrap();
        pool.close().unwrap();
    }

    #[test]
    fn rank_hub_prioritizes_inbound_restores_with_bounded_outbound_anti_starvation() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();

        let blocker_entered = Arc::new(AtomicBool::new(false));
        let blocker_release = Arc::new(AtomicBool::new(false));
        let order = Arc::new(Mutex::new(Vec::<(Direction, u64)>::new()));

        let be = Arc::clone(&blocker_entered);
        let br = Arc::clone(&blocker_release);
        let ord = Arc::clone(&order);
        let mut memory = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            move |_rank, job, _part, _dec, _gate, _pb, _rb| {
                if job.id == JobId(999) {
                    be.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !br.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    return (Ok(()), 0);
                }
                ord.lock().unwrap().push((job.direction, job.id.0));
                (Ok(()), 8192)
            },
        )
        .unwrap();
        let mut disk_a = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let mut disk_b = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let _guard = ReleaseOnDrop(Arc::clone(&blocker_release));

        // Park the shared rank worker on a blocker job so all queued requests accumulate.
        memory.submit(job_with(999, 0, Direction::Out)).unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while !blocker_entered.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }

        // Queue 2 outbound captures BEFORE 6 inbound restores.
        memory.submit(job_with(1, 0, Direction::Out)).unwrap();
        memory.submit(job_with(2, 0, Direction::Out)).unwrap();
        for id in 101..=104 {
            disk_a.submit(job_with(id, 0, Direction::In)).unwrap();
        }
        for id in 105..=106 {
            disk_b.submit(job_with(id, 0, Direction::In)).unwrap();
        }

        blocker_release.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(poll_replies(&mut memory, 3, deadline).len(), 3);
        assert_eq!(poll_replies(&mut disk_a, 4, deadline).len(), 4);
        assert_eq!(poll_replies(&mut disk_b, 2, deadline).len(), 2);

        let recorded = order.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                (Direction::In, 101),
                (Direction::In, 102),
                (Direction::In, 103),
                (Direction::In, 104),
                (Direction::Out, 1),
                (Direction::In, 105),
                (Direction::In, 106),
                (Direction::Out, 2),
            ]
        );

        disk_b.close().unwrap();
        disk_a.close().unwrap();
        memory.close().unwrap();
    }

    #[test]
    fn rank_hub_enforces_independent_per_client_queue_depth_without_cross_tier_blocking() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();

        let started = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let st = Arc::clone(&started);
        let rel = Arc::clone(&release);
        let mut memory = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            move |_rank, job, _part, _dec, _gate, _pb, _rb| {
                if job.id == JobId(1) {
                    st.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !rel.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                }
                (Ok(()), 8192)
            },
        )
        .unwrap();
        let mut disk = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let _guard = ReleaseOnDrop(Arc::clone(&release));

        for id in 1..=(QUEUE_DEPTH as u64) {
            memory.submit(job_with(id, 0, Direction::Out)).unwrap();
        }
        let err = memory
            .submit(job_with(99, 0, Direction::Out))
            .unwrap_err()
            .to_string();
        assert!(err.contains(&format!("holds {QUEUE_DEPTH} jobs")), "{err}");

        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while !started.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        for id in 1..=(QUEUE_DEPTH as u64) {
            disk.submit(job_with(id, 0, Direction::In)).unwrap();
        }
        let err = disk
            .submit(job_with(99, 0, Direction::In))
            .unwrap_err()
            .to_string();
        assert!(err.contains(&format!("holds {QUEUE_DEPTH} jobs")), "{err}");

        release.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(
            poll_replies(&mut memory, QUEUE_DEPTH, deadline).len(),
            QUEUE_DEPTH
        );
        assert_eq!(
            poll_replies(&mut disk, QUEUE_DEPTH, deadline).len(),
            QUEUE_DEPTH
        );

        disk.close().unwrap();
        memory.close().unwrap();
    }

    #[test]
    fn rank_hub_staggered_close_keeps_sibling_alive_and_last_close_joins_and_reopens() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();

        let spawns = Arc::new(AtomicUsize::new(0));
        let exits = Arc::new(AtomicUsize::new(0));
        let worker_exited = Arc::new(AtomicBool::new(false));

        let attach = |sp: &Arc<AtomicUsize>, ex: &Arc<AtomicUsize>, we: &Arc<AtomicBool>| {
            let layout = Layout::new(&geom).unwrap();
            let sp = Arc::clone(sp);
            let ex = Arc::clone(ex);
            let we = Arc::clone(we);
            hub.attach_or_spawn(
                &contexts,
                geom.clone(),
                layout,
                vec![None],
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, shared, gate| {
                    sp.fetch_add(1, Ordering::AcqRel);
                    let ex = Arc::clone(&ex);
                    let we = Arc::clone(&we);
                    Ok(std::thread::spawn(move || {
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        serve_rank_requests(
                            rank,
                            &shared,
                            gate,
                            (),
                            |_, _, _, _, _| (Ok(()), 8192),
                            |_| Ok(()),
                        );
                        ex.fetch_add(1, Ordering::AcqRel);
                        we.store(true, Ordering::Release);
                    }))
                },
            )
            .unwrap()
        };

        let mut memory = attach(&spawns, &exits, &worker_exited);
        let mut disk = attach(&spawns, &exits, &worker_exited);
        assert_eq!(spawns.load(Ordering::Acquire), 1);

        disk.submit(job_with(1, 0, Direction::In)).unwrap();
        disk.close().unwrap();
        assert!(!worker_exited.load(Ordering::Acquire));

        memory.submit(job_with(2, 0, Direction::Out)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(poll_replies(&mut memory, 1, deadline).len(), 1);

        memory.close().unwrap();
        assert!(worker_exited.load(Ordering::Acquire));
        assert_eq!(exits.load(Ordering::Acquire), 1);

        worker_exited.store(false, Ordering::Release);
        let mut reopened = attach(&spawns, &exits, &worker_exited);
        assert_eq!(spawns.load(Ordering::Acquire), 2);
        reopened.submit(job_with(3, 0, Direction::In)).unwrap();
        assert_eq!(poll_replies(&mut reopened, 1, deadline).len(), 1);
        reopened.close().unwrap();
        assert_eq!(exits.load(Ordering::Acquire), 2);
    }

    #[test]
    fn rank_hub_non_final_drop_waits_for_executing_job_and_cancels_queued_jobs() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();

        let disk_exec_started = Arc::new(AtomicBool::new(false));
        let disk_exec_release = Arc::new(AtomicBool::new(false));
        let disk_exec_finished = Arc::new(AtomicBool::new(false));
        let disk_queued_ran = Arc::new(AtomicUsize::new(0));

        let des = Arc::clone(&disk_exec_started);
        let der = Arc::clone(&disk_exec_release);
        let def = Arc::clone(&disk_exec_finished);
        let dqr = Arc::clone(&disk_queued_ran);
        let mut memory = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            move |_rank, job, _part, _dec, _gate, _pb, _rb| {
                if job.id == JobId(10) {
                    des.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !der.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    def.store(true, Ordering::Release);
                } else if job.id == JobId(11) || job.id == JobId(12) {
                    dqr.fetch_add(1, Ordering::AcqRel);
                }
                (Ok(()), 8192)
            },
        )
        .unwrap();
        let mut disk = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let _guard = ReleaseOnDrop(Arc::clone(&disk_exec_release));

        // Start JobId(10) on disk, then queue JobId(11) and JobId(12) behind it.
        disk.submit(job_with(10, 0, Direction::In)).unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while !disk_exec_started.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        disk.submit(job_with(11, 0, Direction::In)).unwrap();
        disk.submit(job_with(12, 0, Direction::Out)).unwrap();

        // Drop disk on a helper thread while memory remains open: drop MUST wait
        // for executing JobId(10) to finish and MUST cancel queued JobId(11)/(12).
        let shared_worker = Arc::clone(memory.ranks[0].worker.as_ref().unwrap());
        let drop_done = Arc::new(AtomicBool::new(false));
        let dd = Arc::clone(&drop_done);
        let dropper = std::thread::spawn(move || {
            drop(disk);
            dd.store(true, Ordering::Release);
        });
        // Synchronize on begin_detach_client having canceled disk's queued requests
        // and decremented active_clients before checking the executing drain barrier.
        let detach_deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let detached = {
                let st = shared_worker.state.lock().unwrap();
                st.active_clients == 1 && st.inbound.is_empty() && st.outbound.is_empty()
            };
            if detached {
                break;
            }
            assert!(
                Instant::now() < detach_deadline,
                "timed out waiting for non-final drop to cancel queued requests"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !drop_done.load(Ordering::Acquire),
            "non-final drop returned while executing job was still active"
        );

        disk_exec_release.store(true, Ordering::Release);
        dropper.join().unwrap();
        assert!(disk_exec_finished.load(Ordering::Acquire));

        // Memory remains healthy on the shared worker, and canceled disk jobs never ran.
        memory.submit(job_with(20, 0, Direction::Out)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(poll_replies(&mut memory, 1, deadline).len(), 1);
        assert_eq!(disk_queued_ran.load(Ordering::Acquire), 0);

        memory.close().unwrap();
    }

    #[test]
    fn rank_hub_concurrent_reopen_waits_for_draining_worker_exit() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = Arc::new(RankHub::default());

        let live_workers = Arc::new(AtomicUsize::new(0));
        let max_live_workers = Arc::new(AtomicUsize::new(0));
        let first_started = Arc::new(AtomicBool::new(false));
        let first_release = Arc::new(AtomicBool::new(false));

        let spawn_for = move |hub: &Arc<RankHub>,
                              lw: &Arc<AtomicUsize>,
                              mlw: &Arc<AtomicUsize>,
                              fs: &Arc<AtomicBool>,
                              fr: &Arc<AtomicBool>| {
            let layout = Layout::new(&geom).unwrap();
            let lw = Arc::clone(lw);
            let mlw = Arc::clone(mlw);
            let fs = Arc::clone(fs);
            let fr = Arc::clone(fr);
            hub.attach_or_spawn(
                &contexts,
                geom.clone(),
                layout,
                vec![None],
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, shared, gate| {
                    let lw = Arc::clone(&lw);
                    let mlw = Arc::clone(&mlw);
                    let fs = Arc::clone(&fs);
                    let fr = Arc::clone(&fr);
                    let (ready_tx, ready_rx) = mpsc::channel();
                    let thread = std::thread::spawn(move || {
                        struct LiveCounter(Arc<AtomicUsize>);
                        impl Drop for LiveCounter {
                            fn drop(&mut self) {
                                self.0.fetch_sub(1, Ordering::AcqRel);
                            }
                        }
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        let prev = lw.fetch_add(1, Ordering::AcqRel);
                        mlw.fetch_max(prev + 1, Ordering::AcqRel);
                        let _live = LiveCounter(Arc::clone(&lw));
                        let _ = ready_tx.send(());
                        serve_rank_requests(
                            rank,
                            &shared,
                            gate,
                            (),
                            |_, job, _part, _dec, _gate| {
                                if job.id == JobId(1) {
                                    fs.store(true, Ordering::Release);
                                    let deadline = Instant::now() + Duration::from_secs(5);
                                    while !fr.load(Ordering::Acquire) && Instant::now() < deadline {
                                        std::thread::sleep(Duration::from_millis(1));
                                    }
                                }
                                (Ok(()), 8192)
                            },
                            |_| Ok(()),
                        );
                    });
                    ready_rx.recv().unwrap();
                    Ok(thread)
                },
            )
            .unwrap()
        };

        let mut first = spawn_for(
            &hub,
            &live_workers,
            &max_live_workers,
            &first_started,
            &first_release,
        );
        let _guard = ReleaseOnDrop(Arc::clone(&first_release));
        first.submit(job_with(1, 0, Direction::Out)).unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while !first_started.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }

        // Start dropping `first` (sets closed=true while JobId(1) is still draining)
        // and synchronize on closed=true before starting the concurrent reopen.
        let first_worker = Arc::clone(first.ranks[0].worker.as_ref().unwrap());
        let dropper = std::thread::spawn(move || drop(first));
        let close_deadline = Instant::now() + Duration::from_secs(5);
        while !first_worker.state.lock().unwrap().closed {
            assert!(
                Instant::now() < close_deadline,
                "timed out waiting for final drop to mark worker closed"
            );
            std::thread::sleep(Duration::from_millis(1));
        }

        let reopened_done = Arc::new(AtomicBool::new(false));
        let hub2 = Arc::clone(&hub);
        let lw2 = Arc::clone(&live_workers);
        let mlw2 = Arc::clone(&max_live_workers);
        let fs2 = Arc::clone(&first_started);
        let fr2 = Arc::clone(&first_release);
        let rd = Arc::clone(&reopened_done);
        let reopener = std::thread::spawn(move || {
            let client = spawn_for(&hub2, &lw2, &mlw2, &fs2, &fr2);
            rd.store(true, Ordering::Release);
            client
        });

        std::thread::sleep(Duration::from_millis(30));
        assert!(
            !reopened_done.load(Ordering::Acquire),
            "reopen spawned a second worker while the closing worker was still draining"
        );

        first_release.store(true, Ordering::Release);
        dropper.join().unwrap();
        let mut second = reopener.join().unwrap();
        assert_eq!(max_live_workers.load(Ordering::Acquire), 1);

        second.submit(job_with(2, 0, Direction::In)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(poll_replies(&mut second, 1, deadline).len(), 1);
        second.close().unwrap();
        assert_eq!(live_workers.load(Ordering::Acquire), 0);
    }

    #[test]
    fn rank_detach_deadline_and_self_join_do_not_certify_exit() {
        let geom = geometry(64, &[("kv", 4096)], 4096);
        let layout = Layout::new(std::slice::from_ref(&geom)).unwrap();
        let worker = Arc::new(SharedRankWorker::new(0, RankSpec::new(
            geom, layout.ranks[0].clone(), false, None, None,
        )));
        let (release, start) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let native = worker.clone();
        worker.set_thread(std::thread::spawn(move || {
            let _exit = WorkerExitGuard { worker: native.clone() };
            start.recv_timeout(Duration::from_secs(3)).unwrap();
            let error = native.finish_detach_client(1, true, Instant::now()).unwrap_err();
            done.send(error.to_string()).unwrap();
        }));
        let last = worker.begin_detach_client(1);
        assert!(last);
        assert!(worker.finish_detach_client(1, last, Instant::now()).is_err());
        assert_eq!(worker.try_attach(&worker.spec, 0).unwrap(), AttachOutcome::Closing);
        release.send(()).unwrap();
        assert!(result.recv_timeout(Duration::from_secs(3)).unwrap().contains("own exit"));
        worker.finish_detach_client(1, last, Instant::now() + Duration::from_secs(3)).unwrap();
        assert_eq!(worker.try_attach(&worker.spec, 0).unwrap(), AttachOutcome::Exited);
    }

    #[test]
    fn repeated_close_cannot_release_fixture_backing_after_detach_timeout() {
        struct PacketOwner(Arc<AtomicBool>);
        impl Drop for PacketOwner {
            fn drop(&mut self) { self.0.store(true, Ordering::Release); }
        }
        for expired in [false, true] {
            let (mut client, _) = detached(1);
            let geom = geometry(64, &[("kv", 4096)], 4096);
            let worker = Arc::new(SharedRankWorker::new(0, RankSpec::new(
                geom, client.layout.ranks[0].clone(), false, None, None,
            )));
            let (release, wait) = mpsc::channel();
            let (exited, done) = mpsc::channel();
            let guard = WorkerExitGuard { worker: worker.clone() };
            worker.set_thread(std::thread::spawn(move || {
                wait.recv_timeout(Duration::from_secs(3)).unwrap();
                drop(guard);
                exited.send(()).unwrap();
            }));
            client.ranks[0].worker = Some(worker);
            client.ranks[0].outstanding = 0;
            let proof = test_backing::DrainProof::default();
            let dropped = Arc::new(AtomicBool::new(false));
            let packet = proof.hold(PacketOwner(dropped.clone()));
            if expired {
                let first = client.detach_ranks(Instant::now()).unwrap_err();
                assert_eq!(client.close().unwrap_err().to_string(), first.to_string());
                assert_eq!(proof.finish(&mut [&mut client]).unwrap_err().to_string(), first.to_string());
                drop(packet);
                assert!(!dropped.load(Ordering::Acquire));
                release.send(()).unwrap();
            } else {
                release.send(()).unwrap();
                proof.finish(&mut [&mut client]).unwrap();
                drop(packet);
                assert!(dropped.load(Ordering::Acquire));
            }
            done.recv_timeout(Duration::from_secs(3)).unwrap();
        }
    }

    #[test]
    fn terminal_rank_drain_retains_owners_and_blocks_reopen_without_a_fence() {
        struct Workspace(Arc<AtomicBool>);
        impl Drop for Workspace {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        for execution_panics in [false, true] {
            for drain in [Ok(()), Err(false), Err(true)] {
                let hub = RankHub::default();
                let contexts = [(1, 0)];
                let geom = vec![geometry(64, &[("kv", 4096)], 4096)];
                let dropped = Arc::new(AtomicBool::new(false));
                let (finished, exit) = mpsc::channel();
                let mut client = hub.attach_or_spawn(
                    &contexts, geom.clone(), Layout::new(&geom).unwrap(), vec![None], &[], None,
                    |rank, _, _, _, _, _, _, shared, gate| {
                        let workspace = Workspace(dropped.clone());
                        let finished = finished.clone();
                        Ok(std::thread::spawn(move || {
                            let _exit = WorkerExitGuard { worker: shared.clone() };
                            let outcome = catch_unwind(AssertUnwindSafe(|| serve_rank_requests(
                                rank, &shared, gate, workspace,
                                |_, _, _, _, _| {
                                    assert!(!execution_panics, "copy panic");
                                    (Err(invalid("copy error")), 0)
                                },
                                |_| match drain {
                                    Ok(()) => Ok(()),
                                    Err(false) => Err(invalid("stream error")),
                                    Err(true) => panic!("drain panic"),
                                },
                            )));
                            drop(_exit);
                            finished.send(outcome.is_err()).unwrap();
                        }))
                    },
                ).unwrap();
                let mut job = job_with(1, 0, Direction::In);
                let window = flare_selene::codec_copy::Window::restore_pinned(0, Vec::new());
                let request_owner = Arc::downgrade(&window);
                job.codec = Some(window);
                client.submit(job).unwrap();
                let mut replies = Vec::new();
                if drain.is_ok() {
                    replies = poll_replies(&mut client, 1, Instant::now() + Duration::from_secs(3));
                    assert!(replies[0].result.is_err());
                    assert_eq!(client.in_flight(), 0);
                    assert_eq!(client.ranks[0].outstanding, 0);
                    assert_eq!(client.close().is_err(), execution_panics);
                }
                assert_eq!(exit.recv_timeout(Duration::from_secs(3)).unwrap(),
                    execution_panics && drain.is_ok());
                if drain.is_err() {
                    client.poll(&mut replies);
                    assert!(replies.is_empty());
                    assert_eq!(client.in_flight(), 1);
                    assert_eq!(client.ranks[0].outstanding, 1);
                    for _ in 0..2 {
                        assert!(client.close().unwrap_err().to_string().contains("undrained"));
                    }
                }
                drop(client);
                assert_eq!(dropped.load(Ordering::Acquire), drain.is_ok());
                assert_eq!(request_owner.upgrade().is_some(), drain.is_err());
                let mut spawned = false;
                let reopen = hub.attach_or_spawn(
                    &contexts, geom.clone(), Layout::new(&geom).unwrap(), vec![None], &[], None,
                    |_, _, _, _, _, _, _, _, _| { spawned = true; Err(invalid("spawn control")) },
                );
                assert!(reopen.is_err());
                assert_eq!(spawned, drain.is_ok());
            }
        }
    }

    #[test]
    fn rank_hub_panic_delivers_terminal_errors_to_poll_and_non_final_close() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();

        let blocker_entered = Arc::new(AtomicBool::new(false));
        let blocker_release = Arc::new(AtomicBool::new(false));
        let be = Arc::clone(&blocker_entered);
        let br = Arc::clone(&blocker_release);

        let mut memory = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            move |_rank, job, _part, _dec, _gate, _pb, _rb| {
                if job.id == JobId(500) {
                    return (Err(invalid("simulated copy failure")), 0);
                }
                if job.id == JobId(600) {
                    be.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !br.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    return (Ok(()), 8192);
                }
                if job.id == JobId(666) {
                    panic!("simulated worker panic");
                }
                (Ok(()), 8192)
            },
        )
        .unwrap();
        let mut disk = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            None,
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let _guard = ReleaseOnDrop(Arc::clone(&blocker_release));

        // Part A: normal job error in disk does not poison memory.
        disk.submit(job_with(500, 0, Direction::In)).unwrap();
        memory.submit(job_with(1, 0, Direction::Out)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let d_rep = poll_replies(&mut disk, 1, deadline);
        let m_rep = poll_replies(&mut memory, 1, deadline);
        assert!(
            d_rep[0]
                .result
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("simulated copy failure")
        );
        assert!(m_rep[0].result.is_ok());

        // Part B: park worker on JobId(600), assert BOTH disk's poison job and
        // memory's queued job are accepted before releasing the blocker.
        memory.submit(job_with(600, 0, Direction::Out)).unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while !blocker_entered.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        disk.submit(job_with(666, 0, Direction::In)).unwrap();
        memory.submit(job_with(2, 0, Direction::Out)).unwrap();
        blocker_release.store(true, Ordering::Release);

        // Both clients observe terminal panic replies directly through poll()
        // (zero stranded pending jobs).
        let deadline = Instant::now() + Duration::from_secs(5);
        let mem_replies = poll_replies(&mut memory, 2, deadline);
        assert!(
            mem_replies
                .iter()
                .any(|r| r.id == JobId(600) && r.result.is_ok())
        );
        let mem_panic = mem_replies
            .iter()
            .find(|r| r.id == JobId(2))
            .expect("queued sibling job must receive terminal error reply");
        assert!(
            mem_panic
                .result
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("panicked")
        );

        // Non-final close() wakes immediately and reports panic even while memory stays open.
        let started = Instant::now();
        let disk_err = disk.close().unwrap_err().to_string();
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "non-final close must not wait for CLOSE_TIMEOUT"
        );
        assert!(disk_err.contains("panicked"), "{disk_err}");

        // Final close() also reports the panicked rank cleanly.
        let mem_err = memory.close().unwrap_err().to_string();
        assert!(mem_err.contains("panicked"), "{mem_err}");
    }

    #[test]
    fn rank_hub_active_elapsed_excludes_sibling_queue_wait_and_copy_gate_wait() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();
        let gate = Arc::new(crate::offload::CopyEngineGate::new());

        let mem_started = Arc::new(AtomicBool::new(false));
        let mem_release = Arc::new(AtomicBool::new(false));
        let disk_before_gate = Arc::new(AtomicBool::new(false));
        let ms = Arc::clone(&mem_started);
        let mr = Arc::clone(&mem_release);
        let dbg = Arc::clone(&disk_before_gate);
        let mut memory = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            Some(Arc::clone(&gate)),
            move |_rank, job, _part, _dec, timed_gate, _pb, _rb| {
                if job.id == JobId(1) {
                    ms.store(true, Ordering::Release);
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while !mr.load(Ordering::Acquire) && Instant::now() < deadline {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    return (Ok(()), 8192);
                }
                dbg.store(true, Ordering::Release);
                let _lease = timed_gate.unwrap().enter_offload_batch(offload_priority(job.direction)).unwrap();
                std::thread::sleep(Duration::from_millis(5));
                (Ok(()), 8192)
            },
        )
        .unwrap();
        let mut disk = spawn_hub_client(
            &hub,
            &contexts,
            &geom,
            vec![None],
            Some(Arc::clone(&gate)),
            |_, _, _, _, _, _, _| unreachable!("attaches to shared worker"),
        )
        .unwrap();
        let _guard = ReleaseOnDrop(Arc::clone(&mem_release));

        // 1. Park memory on the shared worker, queue disk behind it, and hold for 80 ms
        //    to force genuine sibling queue wait.
        memory.submit(job_with(1, 0, Direction::Out)).unwrap();
        let wait_deadline = Instant::now() + Duration::from_secs(5);
        while !mem_started.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        let peer_guard = gate.enter_peer_graph().unwrap();
        disk.submit(job_with(2, 0, Direction::In)).unwrap();
        std::thread::sleep(Duration::from_millis(80));
        mem_release.store(true, Ordering::Release);

        // 2. Wait until disk actually dequeues and enters the CopyEngineGate wait,
        //    then hold the peer lease another 80 ms before releasing.
        while !disk_before_gate.load(Ordering::Acquire) {
            assert!(Instant::now() < wait_deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(80));
        drop(peer_guard);

        let deadline = Instant::now() + Duration::from_secs(5);
        let _ = poll_replies(&mut memory, 1, deadline);
        let disk_reply = &poll_replies(&mut disk, 1, deadline)[0];
        assert!(disk_reply.result.is_ok());
        assert!(
            disk_reply.elapsed >= Duration::from_millis(140),
            "expected >= 140 ms combined wait wall elapsed, got {:?}",
            disk_reply.elapsed
        );
        let active = disk_reply.active_elapsed.expect("active_elapsed present");
        assert!(
            active < disk_reply.elapsed / 2,
            "active_elapsed {:?} must exclude sibling queue wait and CopyEngineGate wait (wall {:?})",
            active,
            disk_reply.elapsed
        );

        disk.close().unwrap();
        memory.close().unwrap();
    }

    #[test]
    fn rank_hub_rejects_incompatible_geometry_codec_cubin_or_copy_gate_on_same_rank() {
        use flare_selene::{geometry::CodecField, offload::KvCompression};

        let geom_a = vec![geometry(64, &[("kv", 8192)], 4096)];
        let geom_diff_size = vec![geometry(64, &[("kv", 16384)], 4096)];
        let make_codec_geom = |placement| {
            let mut g = geometry(64, &[("kv", 8192)], 4096);
            g.placement = placement;
            g.codec_fields = vec![
                CodecField {
                    buffer: "kv".to_owned(),
                    offset: 0,
                    length: 8192,
                    encoding: 2,
                },
                CodecField {
                    buffer: "state".to_owned(),
                    offset: 0,
                    length: 4096,
                    encoding: 2,
                },
            ];
            vec![g]
        };
        let geom_cpu_codec = make_codec_geom(KvCompression::Cpu);
        let geom_gpu_codec = make_codec_geom(KvCompression::Gpu);

        let contexts = [(0x1000usize, 0i32)];
        let hub = RankHub::default();
        let gate_a = Arc::new(crate::offload::CopyEngineGate::new());
        let gate_b = Arc::new(crate::offload::CopyEngineGate::new());

        let mut client_a = spawn_hub_client(
            &hub,
            &contexts,
            &geom_a,
            vec![None],
            Some(Arc::clone(&gate_a)),
            |_, _, _, _, _, _, _| (Ok(()), 8192),
        )
        .unwrap();

        let err = spawn_hub_client(
            &hub,
            &contexts,
            &geom_diff_size,
            vec![None],
            Some(Arc::clone(&gate_a)),
            |_, _, _, _, _, _, _| (Ok(()), 0),
        )
        .err()
        .expect("incompatible geometry must fail")
        .to_string();
        assert!(err.contains("incompatible cache geometries"), "{err}");

        let err = spawn_hub_client(
            &hub,
            &contexts,
            &geom_a,
            vec![None],
            None,
            |_, _, _, _, _, _, _| (Ok(()), 0),
        )
        .err()
        .expect("ungated vs gated mismatch must fail")
        .to_string();
        assert!(err.contains("incompatible cache geometries"), "{err}");

        let err = spawn_hub_client(
            &hub,
            &contexts,
            &geom_a,
            vec![None],
            Some(gate_b),
            |_, _, _, _, _, _, _| (Ok(()), 0),
        )
        .err()
        .expect("distinct CopyEngineGate mismatch must fail")
        .to_string();
        assert!(err.contains("incompatible cache geometries"), "{err}");

        let err = spawn_hub_client(
            &hub,
            &contexts,
            &geom_cpu_codec,
            vec![None],
            Some(Arc::clone(&gate_a)),
            |_, _, _, _, _, _, _| (Ok(()), 0),
        )
        .err()
        .expect("codec mismatch must fail")
        .to_string();
        assert!(err.contains("incompatible cache geometries"), "{err}");

        client_a.submit(job_with(1, 0, Direction::In)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        assert_eq!(poll_replies(&mut client_a, 1, deadline).len(), 1);
        client_a.close().unwrap();

        // GPU codec cubin validation: identical cubin bytes share; differing or missing cubin fails closed.
        let cubin_a = vec![Arc::new(vec![1u8, 2, 3, 4])];
        let cubin_a_copy = vec![Arc::new(vec![1u8, 2, 3, 4])];
        let cubin_b = vec![Arc::new(vec![9u8, 8, 7, 6])];
        let mut gpu_a = spawn_hub_client_with_cubins(
            &hub,
            &contexts,
            &geom_gpu_codec,
            vec![None],
            &cubin_a,
            None,
            |_, _, _, _, _, _, _| (Ok(()), 8192),
        )
        .unwrap();
        let mut gpu_same = spawn_hub_client_with_cubins(
            &hub,
            &contexts,
            &geom_gpu_codec,
            vec![None],
            &cubin_a_copy,
            None,
            |_, _, _, _, _, _, _| unreachable!("identical cubin attaches to shared worker"),
        )
        .unwrap();
        let err = spawn_hub_client_with_cubins(
            &hub,
            &contexts,
            &geom_gpu_codec,
            vec![None],
            &cubin_b,
            None,
            |_, _, _, _, _, _, _| (Ok(()), 0),
        )
        .err()
        .expect("different cubin must fail")
        .to_string();
        assert!(err.contains("codec modules"), "{err}");
        let err = spawn_hub_client_with_cubins(
            &hub,
            &contexts,
            &geom_gpu_codec,
            vec![None],
            &[],
            None,
            |_, _, _, _, _, _, _| (Ok(()), 0),
        )
        .err()
        .expect("missing cubin must fail")
        .to_string();
        assert!(err.contains("codec modules"), "{err}");
        gpu_same.close().unwrap();
        gpu_a.close().unwrap();
    }

    #[test]
    fn rank_hub_partial_startup_failure_rolls_back_earlier_ranks_cleanly() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let rank_geom = geometry(64, &[("kv", 8192)], 4096);
        let geom = vec![rank_geom.clone(), rank_geom];
        let contexts = [(0x1000usize, 0i32), (0x2000usize, 1i32)];
        let hub = RankHub::default();
        let exits = Arc::new(AtomicUsize::new(0));

        // Case 1: rank 0 spawns fresh and rank 1 fails -> rank 0 worker shuts down & joins.
        let layout = Layout::new(&geom).unwrap();
        let ex1 = Arc::clone(&exits);
        let err = hub
            .attach_or_spawn(
                &contexts,
                geom.clone(),
                layout,
                vec![None, None],
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, shared, gate| {
                    if rank == 1 {
                        return Err(invalid("rank 1 init failed"));
                    }
                    let ex = Arc::clone(&ex1);
                    Ok(std::thread::spawn(move || {
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        serve_rank_requests(
                            rank,
                            &shared,
                            gate,
                            (),
                            |_, _, _, _, _| (Ok(()), 8192),
                            |_| Ok(()),
                        );
                        ex.fetch_add(1, Ordering::AcqRel);
                    }))
                },
            )
            .err()
            .expect("rank 1 failure must bubble up")
            .to_string();
        assert!(err.contains("rank 1 init failed"), "{err}");
        assert_eq!(exits.load(Ordering::Acquire), 1);

        // Case 2: rank 0 already has a live client, second client attaches rank 0 and
        // fails on rank 1 -> existing client's active_clients count rolls back cleanly.
        let ex2 = Arc::clone(&exits);
        let layout_one = Layout::new(&geom[..1]).unwrap();
        let mut live_rank0 = hub
            .attach_or_spawn(
                &contexts[..1],
                geom[..1].to_vec(),
                layout_one,
                vec![None],
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, shared, gate| {
                    let ex = Arc::clone(&ex2);
                    Ok(std::thread::spawn(move || {
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        serve_rank_requests(
                            rank,
                            &shared,
                            gate,
                            (),
                            |_, _, _, _, _| (Ok(()), 8192),
                            |_| Ok(()),
                        );
                        ex.fetch_add(1, Ordering::AcqRel);
                    }))
                },
            )
            .unwrap();

        let layout_two = Layout::new(&geom).unwrap();
        let err = hub
            .attach_or_spawn(
                &contexts,
                geom.clone(),
                layout_two,
                vec![None, None],
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, _shared, _gate| {
                    if rank == 1 {
                        return Err(invalid("rank 1 second init failed"));
                    }
                    unreachable!("rank 0 attaches to existing live worker")
                },
            )
            .err()
            .expect("rank 1 failure must bubble up")
            .to_string();
        assert!(err.contains("rank 1 second init failed"), "{err}");
        assert_eq!(exits.load(Ordering::Acquire), 1);
        live_rank0.close().unwrap();
        assert_eq!(exits.load(Ordering::Acquire), 2);
    }

    #[test]
    fn rank_hub_reopen_after_panic_replaces_exited_worker_while_old_client_retained() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct ReleaseOnDrop(Arc<AtomicBool>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        let geom = vec![geometry(64, &[("kv", 8192)], 4096)];
        let contexts = [(0x1000usize, 0i32)];
        let hub = Arc::new(RankHub::default());
        let spawns = Arc::new(AtomicUsize::new(0));

        // Park panic unwind inside a resource Drop guard (after `panicked=true`
        // and before `WorkerExitGuard` sets `worker_exited=true`) to verify a
        // concurrent reopen waits for teardown instead of attaching to the doomed worker.
        let unwind_entered = Arc::new(AtomicBool::new(false));
        let unwind_release = Arc::new(AtomicBool::new(false));
        let _release_guard = ReleaseOnDrop(Arc::clone(&unwind_release));

        fn spawn_client(
            hub: &RankHub,
            contexts: &[(usize, i32)],
            geom: &[CacheGeometry],
            sp: &Arc<AtomicUsize>,
            panic_on_666: bool,
            park_unwind: Option<(Arc<AtomicBool>, Arc<AtomicBool>)>,
        ) -> Transfers {
            let layout = Layout::new(geom).unwrap();
            let sp = Arc::clone(sp);
            hub.attach_or_spawn(
                contexts,
                geom.to_vec(),
                layout,
                vec![None],
                &[],
                None,
                |rank, _ctx, _dev, _g, _l, _hc, _cubin, shared, gate| {
                    sp.fetch_add(1, Ordering::AcqRel);
                    let park_unwind = park_unwind.clone();
                    Ok(std::thread::spawn(move || {
                        struct UnwindPark(Option<(Arc<AtomicBool>, Arc<AtomicBool>)>);
                        impl Drop for UnwindPark {
                            fn drop(&mut self) {
                                if let Some((entered, release)) = &self.0 {
                                    entered.store(true, Ordering::Release);
                                    let deadline = Instant::now() + Duration::from_secs(5);
                                    while !release.load(Ordering::Acquire)
                                        && Instant::now() < deadline
                                    {
                                        std::thread::sleep(Duration::from_millis(1));
                                    }
                                }
                            }
                        }
                        let _exit = WorkerExitGuard {
                            worker: Arc::clone(&shared),
                        };
                        let _resource = UnwindPark(park_unwind);
                        serve_rank_requests(
                            rank,
                            &shared,
                            gate,
                            (),
                            |_, job, _part, _dec, _gate| {
                                if panic_on_666 && job.id == JobId(666) {
                                    panic!("forced worker panic");
                                }
                                (Ok(()), 8192)
                            },
                            |_| Ok(()),
                        );
                    }))
                },
            )
            .unwrap()
        }

        // Case 1: Reopen during the mid-unwind panic window (panicked=true, worker_exited=false)
        // must wait for resource teardown, then replace the exited slot with a healthy worker.
        let mut old_client = spawn_client(
            &hub,
            &contexts,
            &geom,
            &spawns,
            true,
            Some((Arc::clone(&unwind_entered), Arc::clone(&unwind_release))),
        );
        let old_worker = Arc::clone(old_client.ranks[0].worker.as_ref().unwrap());
        old_client.submit(job_with(666, 0, Direction::In)).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let rep = poll_replies(&mut old_client, 1, deadline);
        assert!(
            rep[0]
                .result
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains("panicked")
        );
        while !unwind_entered.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(old_worker.panicked.load(Ordering::Acquire));
        assert!(!old_worker.state.lock().unwrap().worker_exited);

        let reopened_done = Arc::new(AtomicBool::new(false));
        let rd = Arc::clone(&reopened_done);
        let hub2 = Arc::clone(&hub);
        let sp2 = Arc::clone(&spawns);
        let geom2 = geom.clone();
        let reopener = std::thread::spawn(move || {
            let client = spawn_client(&hub2, &contexts, &geom2, &sp2, false, None);
            rd.store(true, Ordering::Release);
            client
        });
        std::thread::sleep(Duration::from_millis(20));
        assert!(
            !reopened_done.load(Ordering::Acquire),
            "reopen must wait for unwinding panicked worker to drop resources"
        );

        // Release unwind teardown while `old_client` remains retained: reopener must
        // replace the exited slot atomically without spinning and get a fresh worker.
        unwind_release.store(true, Ordering::Release);
        let mut replacement = reopener.join().unwrap();
        assert_eq!(spawns.load(Ordering::Acquire), 2);
        replacement.submit(job_with(1, 0, Direction::In)).unwrap();
        let rep = poll_replies(&mut replacement, 1, deadline);
        assert!(rep[0].result.is_ok());

        // Case 2: Reopen after `worker_exited=true` (while `old_client` is still retained)
        // attaches to the healthy replacement worker without touching the exited one.
        let mut sibling = spawn_client(&hub, &contexts, &geom, &spawns, false, None);
        assert_eq!(spawns.load(Ordering::Acquire), 2);
        sibling.submit(job_with(2, 0, Direction::In)).unwrap();
        assert!(poll_replies(&mut sibling, 1, deadline)[0].result.is_ok());

        // Old client still fails closed on submit and reports the panic on close.
        let err = old_client
            .submit(job_with(3, 0, Direction::Out))
            .unwrap_err()
            .to_string();
        assert!(err.contains("has stopped"), "{err}");
        let old_close = old_client.close().unwrap_err().to_string();
        assert!(old_close.contains("panicked"), "{old_close}");

        sibling.close().unwrap();
        replacement.close().unwrap();
    }
}

pub(crate) struct Copiers {
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    shared_gpu: codec::SharedGpuCodecs,
    copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    hub: std::sync::Arc<RankHub>,
}

impl Copiers {
    #[cfg(test)]
    pub(crate) fn new(gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>) -> Self {
        Self::with_gate(gpu_cubins, None)
    }

    #[cfg(test)]
    pub(crate) fn with_gate(
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    ) -> Self {
        Self::with_gate_and_hub(gpu_cubins, copy_gate, Default::default())
    }

    pub(crate) fn with_gate_and_hub(
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
        hub: std::sync::Arc<RankHub>,
    ) -> Self {
        Self::with_shared_gpu_codecs_and_hub(gpu_cubins, Default::default(), copy_gate, hub)
    }

    pub(crate) fn with_shared_gpu_codecs_and_hub(
        gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
        shared_gpu: codec::SharedGpuCodecs,
        copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
        hub: std::sync::Arc<RankHub>,
    ) -> Self {
        Self {
            gpu_cubins,
            shared_gpu,
            copy_gate,
            hub,
        }
    }

    pub(crate) fn start(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        pool: Option<&SlabPool>,
    ) -> Result<Transfers> {
        let layout = Layout::new(&geometry)?;
        let parts = match pool {
            Some(pool) => pool.device_parts(&layout)?.into_iter().map(Some).collect(),
            None => vec![None; contexts.len()],
        };
        Transfers::start_parts(
            &self.hub,
            contexts,
            geometry,
            layout,
            parts,
            &self.gpu_cubins,
            Some(self.shared_gpu.clone()),
            self.copy_gate.clone(),
        )
    }
}

impl flare_selene::offload::CopierFactory for Copiers {
    fn mapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        slabs: &SlabPool,
    ) -> Result<flare_selene::SharedCopier> {
        Ok(std::sync::Arc::new(std::sync::Mutex::new(self.start(
            contexts,
            geometry,
            Some(slabs),
        )?)))
    }
    fn unmapped(
        &self,
        contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
    ) -> Result<Box<dyn PageCopier>> {
        Ok(Box::new(self.start(contexts, geometry, None)?))
    }
}
