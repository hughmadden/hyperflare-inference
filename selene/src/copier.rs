/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The seam through which the GPU tier copies pages and rows to and from host slots.

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use crate::{JobId, Layout, PageId, Result, StateSlotId};

/// Jobs a store may have outstanding per rank; `submit` fails when full.
pub const QUEUE_DEPTH: usize = 16;
/// Longest `close` waits for outstanding jobs before reporting them.
pub const CLOSE_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// GPU ids to host slots.
    Out,
    /// Host slots to GPU ids.
    In,
}

/// One window of a record: up to [`crate::slab::WINDOW_PAGES`] pages and
/// optionally the row. `pages` pairs a GPU page id with the host address of
/// the page slot holding that page's record across ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Job {
    pub id: JobId,
    pub window: u32,
    pub codec: Option<Arc<crate::codec_copy::Window>>,
    pub direction: Direction,
    /// Inbound pages and row contain one verified share, reused by every local rank.
    pub replication: crate::record::Replication,
    pub pages: Vec<(PageId, usize)>,
    pub row: Option<(StateSlotId, Vec<usize>)>,
}

#[derive(Debug)]
pub struct Reply {
    pub id: JobId,
    pub window: u32,
    pub direction: Direction,
    pub result: Result<()>,
    /// Bytes copied across every rank.
    pub bytes: u64,
    /// Wall time from submission to the last rank's completion.
    pub elapsed: Duration,
    /// Active transfer time on the slowest participating rank for a successful
    /// transfer, excluding worker queue wait, execution-gate wait, and host poll
    /// delay. Includes per-rank codec work and stream synchronization. `None`
    /// (for copiers that do not report it or on failed replies) falls back to
    /// [`Self::elapsed`].
    pub active_elapsed: Option<Duration>,
}

impl Reply {
    /// Active transfer duration for hardware capability pricing, falling back
    /// to wall-clock [`Self::elapsed`] when the copier does not report one.
    pub fn active_elapsed(&self) -> Duration {
        self.active_elapsed.unwrap_or(self.elapsed)
    }
}

/// Accumulates non-overlapping wall time spent with at least one copier job in
/// flight alongside the sum of per-job active durations so multi-window stores
/// (`DiskStore`, `PooledStore`) exclude copier queue wait, execution-gate wait,
/// and host poll lag without double-counting concurrent windows.
#[derive(Default, Debug)]
pub(crate) struct CopierWaitTracker {
    in_flight: usize,
    busy_since: Option<Instant>,
    wall: Duration,
    active: Duration,
    reported_active: bool,
    missing_active: bool,
}

impl CopierWaitTracker {
    pub(crate) fn on_submit(&mut self) {
        if self.in_flight == 0 {
            self.busy_since = Some(Instant::now());
        }
        self.in_flight += 1;
    }

    pub(crate) fn on_reply(&mut self, ok: bool, active_elapsed: Option<Duration>) {
        self.in_flight = self.in_flight.saturating_sub(1);
        if self.in_flight == 0
            && let Some(since) = self.busy_since.take()
        {
            self.wall = self.wall.saturating_add(since.elapsed());
        }
        if ok {
            match active_elapsed {
                Some(active) => {
                    self.active = self.active.saturating_add(active);
                    self.reported_active = true;
                }
                None => {
                    self.missing_active = true;
                }
            }
        }
    }

    /// Wall wait attributable to copier queuing, execution-gate blocking, or
    /// host poll lag. Returns zero unless every successful copier job reported
    /// `active_elapsed`.
    pub(crate) fn excluded_wait(&self) -> Duration {
        if self.reported_active && !self.missing_active {
            self.wall.saturating_sub(self.active)
        } else {
            Duration::ZERO
        }
    }
}

/// Copies the pages and row a job names between GPU ids and host slots.
///
/// A job may not name a page id or a slot address twice. Memory and disk keep
/// independent copier handles and admission credits while implementations may
/// multiplex their underlying device copies onto one stream per rank.
pub trait PageCopier: Send {
    /// The cross-rank record layout the copier moves.
    fn layout(&self) -> &Layout;

    fn decode_counters(&self) -> Option<crate::codec_copy::DecodeCounters> {
        None
    }

    fn codec_profile(&self) -> Option<[u8; 32]> {
        None
    }
    /// Every codec profile this copier can decode on restore (write profile plus any
    /// read-through compatibility profile for mixed CPU/GPU caches).
    fn codec_receive_profiles(&self) -> Vec<[u8; 32]> {
        self.codec_profile().into_iter().collect()
    }
    /// When `Some`, `MemoryStore` captures raw bytes directly into its pinned
    /// DRAM slabs on the CUDA transfer thread and encodes them asynchronously
    /// on a bounded host worker pool before publishing the record.
    #[cfg(feature = "codec")]
    fn async_host_codec(&self) -> Option<crate::codec_copy::HostEncoder> {
        None
    }
    /// Queue the job on every rank without waiting.
    ///
    /// `Err` means the job was rejected and no reply follows. After `Ok`,
    /// exactly one [`Reply`] follows once every accepting rank has drained,
    /// including when another rank refused submission. An unconfirmed drain
    /// leaves the job in flight without a reply; `close` cannot certify it.
    fn submit(&mut self, job: Job) -> Result<()>;

    /// Collect replies whose every rank has completed.
    fn poll(&mut self, replies: &mut Vec<Reply>);

    /// Accepted jobs whose replies `poll` has not yet returned.
    fn in_flight(&self) -> usize;

    /// Wait up to [`CLOSE_TIMEOUT`] for outstanding jobs, discarding their
    /// replies, then stop the copier. `Err` means copies may still be running:
    /// the caller must keep every slot and GPU id they reference alive. Dropping
    /// the copier or losing its reply channel does not confirm a drain.
    fn close(&mut self) -> Result<()>;
}

/// A copier shared between the stores of one tier.
pub type SharedCopier = Arc<Mutex<dyn PageCopier>>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copier_wait_tracker_measures_non_overlapping_wall_union_and_requires_active_reports() {
        // Two overlapping windows: wall union is measured once while active sums both windows.
        let mut tracker = CopierWaitTracker::default();
        tracker.on_submit();
        std::thread::sleep(Duration::from_millis(25));
        tracker.on_submit();
        std::thread::sleep(Duration::from_millis(25));
        tracker.on_reply(true, Some(Duration::from_millis(2)));
        std::thread::sleep(Duration::from_millis(25));
        tracker.on_reply(true, Some(Duration::from_millis(3)));

        let excluded = tracker.excluded_wait();
        assert!(
            excluded >= Duration::from_millis(55) && excluded <= Duration::from_millis(300),
            "expected excluded wait to cover union wall (~75 ms) minus active (5 ms), got {excluded:?}"
        );

        // If any successful reply omits active_elapsed, excluded_wait conservatively returns zero.
        let mut partial = CopierWaitTracker::default();
        partial.on_submit();
        std::thread::sleep(Duration::from_millis(20));
        partial.on_reply(true, Some(Duration::from_millis(1)));
        partial.on_submit();
        std::thread::sleep(Duration::from_millis(20));
        partial.on_reply(true, None);
        assert_eq!(partial.excluded_wait(), Duration::ZERO);

        // Active exceeding wall saturates cleanly at zero without underflow.
        let mut fast = CopierWaitTracker::default();
        fast.on_submit();
        fast.on_reply(true, Some(Duration::from_secs(10)));
        assert_eq!(fast.excluded_wait(), Duration::ZERO);
    }
}
