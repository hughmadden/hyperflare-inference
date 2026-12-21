/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-acquisition byte and elapsed-time accounting and its presentation.

use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, mpsc, atomic::{AtomicBool, Ordering}},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use crate::startup::{Phase, StartupProgress};

/// Redraw interval for one acquisition row on a terminal.
const TTY_INTERVAL: Duration = Duration::from_millis(125);
/// Counter resampling interval for redirected output. `StartupProgress` prints a
/// redirected row every ten seconds, so the detail is rewritten more often than
/// it is printed but far less often than a redraw.
const LOG_INTERVAL: Duration = Duration::from_secs(1);
/// Display cap for an estimated remaining time. Longer estimates are noise from
/// an early sample and would be truncated to a meaningless number anyway.
const ETA_CAP: Duration = Duration::from_secs(359_999);
/// Sliding window used for live CLI acquisition throughput and ETA estimates.
const RATE_WINDOW: Duration = Duration::from_secs(5);

/// One shared handle for an acquisition. Clones observe the same counters.
#[derive(Clone, Debug)]
pub struct AcquisitionProgress {
    start: Instant,
    counters: Arc<Mutex<Counters>>,
    cancelled: Arc<AtomicBool>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counters {
    phase: AcquisitionPhase,
    planning_completed: u64,
    planning_total: Option<u64>,
    network_bytes: u64,
    network_total: Option<u64>,
    local_source_bytes: u64,
    local_cache_reused_bytes: u64,
    verification_bytes: u64,
    /// Most recent transition into `AcquisitionPhase::Downloading` and the
    /// cumulative `network_bytes` recorded at that boundary.
    download_started: Option<(Instant, u64)>,
}

/// Immutable acquisition counters for phase and final reporting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcquisitionSnapshot {
    pub phase: AcquisitionPhase,
    /// Companion file identities resolved or attempted while preparing a download.
    pub planning_completed: u64,
    pub planning_total: Option<u64>,
    pub network_bytes: u64,
    /// Declared cumulative value `network_bytes` should reach, when the acquired
    /// byte count is known. `None` means unknown; it never describes verification
    /// work.
    pub network_total: Option<u64>,
    /// Bytes successfully read from local source payloads.
    pub local_source_bytes: u64,
    /// Bytes reused from local caches (user Hugging Face cache adoption or
    /// existing core payload blobs) without network transfer.
    pub local_cache_reused_bytes: u64,
    /// Bytes successfully read for byte comparison or fed to the final target hash.
    pub verification_bytes: u64,
    pub elapsed: Duration,
}

/// Actual acquisition work, independent of how a client presents progress.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AcquisitionPhase {
    #[default]
    Resolving,
    Downloading,
    PreparingDownload,
    Checking,
    Installing,
    Complete,
}

impl AcquisitionPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Resolving => "Resolving source",
            Self::Downloading => "Downloading",
            Self::PreparingDownload => "Preparing download",
            Self::Checking => "Checking core",
            Self::Installing => "Installing core",
            Self::Complete => "Installed",
        }
    }
}

impl AcquisitionSnapshot {
    /// Returns zero; retained for `flare-winui` bridge ABI compatibility.
    pub fn materialized_bytes(&self) -> u64 {
        0
    }

    /// Read one counter selected by name.
    pub fn counter(&self, counter: Counter) -> u64 {
        match counter {
            Counter::Network => self.network_bytes,
            Counter::LocalSource => self.local_source_bytes,
            Counter::Verification => self.verification_bytes,
        }
    }
}

/// An acquisition counter that a progress row can meter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    Network,
    LocalSource,
    Verification,
}

impl Default for AcquisitionProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl AcquisitionProgress {
    pub fn begin_download_planning(&self, files: u64) {
        self.update(|counters| {
            counters.phase = AcquisitionPhase::PreparingDownload;
            counters.planning_completed = 0;
            counters.planning_total = Some(files);
            counters.network_total = None;
        });
    }

    pub fn record_planned_file(&self) {
        self.update(|counters| {
            counters.planning_completed = counters.planning_completed.saturating_add(1);
        });
    }

    pub fn set_phase(&self, phase: AcquisitionPhase) {
        self.update(|counters| {
            if phase == AcquisitionPhase::Downloading
                && counters.phase != AcquisitionPhase::Downloading
            {
                counters.download_started = Some((Instant::now(), counters.network_bytes));
            }
            counters.phase = phase;
        });
    }
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            counters: Arc::new(Mutex::new(Counters::default())),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Requests cooperative cancellation at the acquisition's next safe boundary.
    pub fn request_cancel(&self) { self.cancelled.store(true, Ordering::Release); }

    pub fn is_cancelled(&self) -> bool { self.cancelled.load(Ordering::Acquire) }

    pub fn record_network_bytes(&self, bytes: u64) {
        self.update(|counters| {
            counters.network_bytes = counters.network_bytes.saturating_add(bytes)
        });
    }

    /// Declare the cumulative network byte count this acquisition expects to
    /// reach, including bytes already counted, or `None` when it is unknown.
    pub fn record_network_total(&self, total: Option<u64>) {
        self.update(|counters| counters.network_total = total);
    }

    pub fn record_local_source_bytes(&self, bytes: u64) {
        self.update(|counters| {
            counters.local_source_bytes = counters.local_source_bytes.saturating_add(bytes)
        });
    }

    pub fn record_local_cache_reused_bytes(&self, bytes: u64) {
        self.update(|counters| {
            counters.local_cache_reused_bytes =
                counters.local_cache_reused_bytes.saturating_add(bytes)
        });
    }

    pub fn record_verification_bytes(&self, bytes: u64) {
        self.update(|counters| {
            counters.verification_bytes = counters.verification_bytes.saturating_add(bytes)
        });
    }

    /// Copy every counter and the elapsed time under one lock. Safe to call from
    /// any thread at any rate while workers record.
    pub fn snapshot(&self) -> AcquisitionSnapshot {
        let counters = *self
            .counters
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        AcquisitionSnapshot {
            phase: counters.phase,
            planning_completed: counters.planning_completed,
            planning_total: counters.planning_total,
            network_bytes: counters.network_bytes,
            network_total: counters.network_total,
            local_source_bytes: counters.local_source_bytes,
            local_cache_reused_bytes: counters.local_cache_reused_bytes,
            verification_bytes: counters.verification_bytes,
            elapsed: self.start.elapsed(),
        }
    }

    fn download_started(&self) -> Option<(Instant, u64)> {
        self.counters
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .download_started
    }

    fn update(&self, update: impl FnOnce(&mut Counters)) {
        let mut counters = self
            .counters
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        update(&mut counters);
    }
}

/// One counter's transfer rate over a baseline interval.
#[derive(Clone, Debug)]
pub struct Rate {
    started: Instant,
    baseline: u64,
}

impl Rate {
    /// Begin sampling a counter whose current value is `done`.
    pub fn start(done: u64) -> Self {
        Self {
            started: Instant::now(),
            baseline: done,
        }
    }

    /// Restart sampling at the counter's current value.
    pub fn reset(&mut self, done: u64) {
        *self = Self::start(done);
    }

    /// Bytes per second since the baseline. Zero until time passes.
    pub fn bytes_per_second(&self, done: u64) -> f64 {
        let elapsed = self.started.elapsed().as_secs_f64();
        if elapsed <= 0.0 {
            return 0.0;
        }
        done.saturating_sub(self.baseline) as f64 / elapsed
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }
}

/// Formats a byte count in binary units with one decimal for scaled values.
pub fn format_bytes(bytes: u64) -> String {
    let (value, unit, divisor) = scale(bytes);
    if divisor == 1 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {unit}")
    }
}

fn scale(bytes: u64) -> (f64, &'static str, u64) {
    const UNITS: [(u64, &str); 4] = [
        (1 << 40, "TiB"),
        (1 << 30, "GiB"),
        (1 << 20, "MiB"),
        (1 << 10, "KiB"),
    ];
    for (divisor, unit) in UNITS {
        if bytes >= divisor {
            return (bytes as f64 / divisor as f64, unit, divisor);
        }
    }
    (bytes as f64, "B", 1)
}

/// Formats a transfer rate. A non-finite or non-positive rate renders as idle.
pub fn format_rate(bytes_per_second: f64) -> String {
    if !bytes_per_second.is_finite() || bytes_per_second < 1.0 {
        return "0 B/s".to_owned();
    }
    format!("{}/s", format_bytes(bytes_per_second as u64))
}

/// Formats a remaining duration at the precision its magnitude needs.
pub fn format_eta(remaining: Duration) -> String {
    let seconds = remaining.as_secs().min(ETA_CAP.as_secs());
    if seconds >= 3600 {
        format!("{}h{:02}m", seconds / 3600, seconds % 3600 / 60)
    } else if seconds >= 60 {
        format!("{}m{:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

/// Formats one transfer row body: transferred bytes, optional total, rate, and
/// the ETA that the rate implies for the remaining bytes. `done` and `total`
/// must share a base: both cumulative (`AcquisitionSnapshot::network_total`
/// with `network_bytes`) or both measured from the same stage start. A count
/// above the total is reported as-is; the total and ETA are dropped rather than
/// clamping the reading.
///
/// The result carries no label, no newline, and no terminal escape sequence, so
/// a caller that owns its own layout (Orbit frames, tests) can place it anywhere.
pub fn format_progress(done: u64, total: Option<u64>, rate: Option<f64>) -> String {
    let total = total.filter(|total| *total > 0 && *total >= done);
    let mut text = match total {
        Some(total) => {
            let (_, unit, divisor) = scale(total);
            if divisor == 1 {
                format!("{done} / {total} B")
            } else {
                format!(
                    "{:.1} / {:.1} {unit}",
                    done as f64 / divisor as f64,
                    total as f64 / divisor as f64
                )
            }
        }
        None => format_bytes(done),
    };
    let rate = rate.filter(|rate| rate.is_finite() && *rate >= 1.0);
    if let Some(rate) = rate {
        text.push_str("  ");
        text.push_str(&format_rate(rate));
        if let Some(remaining) = total
            .filter(|total| *total > done)
            .map(|total| (total - done) as f64 / rate)
            .filter(|remaining| remaining.is_finite() && *remaining <= ETA_CAP.as_secs_f64())
            .map(Duration::from_secs_f64)
        {
            text.push_str("  ETA ");
            text.push_str(&format_eta(remaining));
        }
    }
    text
}

/// Presents one acquisition on `StartupProgress`, one stage row at a time.
///
/// A worker resamples the counters and rewrites the active row's detail, so the
/// row shows transferred bytes, rate, and ETA while the work is running rather
/// than only when it finishes. Callers announce stages as the acquisition moves
/// between network transfer, materialization, verification, and installation.
pub struct AcquisitionDisplay<'a> {
    progress: &'a StartupProgress,
    counters: AcquisitionProgress,
    stage: Arc<Mutex<Option<Stage>>>,
    worker: Option<Worker>,
}

/// Rolling throughput tracker over a bounded recent window.
///
/// Resets cleanly when a network stage transitions into `Downloading` so
/// metadata planning and checking time do not drag down transfer rate or ETA.
struct RollingRate {
    samples: VecDeque<(Instant, u64)>,
    last_download_started: Option<Instant>,
}

impl RollingRate {
    fn start(baseline: u64) -> Self {
        let mut samples = VecDeque::with_capacity(64);
        samples.push_back((Instant::now(), baseline));
        Self {
            samples,
            last_download_started: None,
        }
    }

    fn sample(&mut self, done: u64, download_started: Option<(Instant, u64)>) -> f64 {
        let now = Instant::now();
        if let Some((started_at, started_bytes)) = download_started
            && self.last_download_started != Some(started_at)
        {
            self.last_download_started = Some(started_at);
            self.samples.clear();
            self.samples.push_back((started_at, started_bytes));
        }
        if let Some(&(_, last_bytes)) = self.samples.back()
            && done < last_bytes
        {
            self.samples.clear();
            self.samples.push_back((now, done));
            return 0.0;
        }
        let should_push = match self.samples.back() {
            None => true,
            Some(&(last_at, last_bytes)) => {
                now.saturating_duration_since(last_at) >= Duration::from_millis(100)
                    || (self.samples.len() == 1 && done > last_bytes)
            }
        };
        if should_push {
            self.samples.push_back((now, done));
        }
        while self.samples.len() > 2
            && self
                .samples
                .get(1)
                .is_some_and(|(at, _)| now.saturating_duration_since(*at) >= RATE_WINDOW)
        {
            self.samples.pop_front();
        }
        let Some(&(oldest_at, oldest_bytes)) = self.samples.front() else {
            return 0.0;
        };
        let elapsed = now.saturating_duration_since(oldest_at).as_secs_f64();
        if elapsed <= 0.0 {
            return 0.0;
        }
        done.saturating_sub(oldest_bytes) as f64 / elapsed
    }
}

struct Stage {
    phase: Phase,
    counter: Counter,
    total: Option<u64>,
    baseline: u64,
    local_source_baseline: u64,
    local_cache_reused_baseline: u64,
    verification_baseline: u64,
    rate: RollingRate,
    advanced: u64,
    detail: String,
}

struct Worker {
    stop: mpsc::Sender<()>,
    handle: JoinHandle<()>,
}

impl<'a> AcquisitionDisplay<'a> {
    /// Begin presenting `counters`. The display holds no stage until `stage`.
    pub fn new(progress: &'a StartupProgress, counters: &AcquisitionProgress) -> Self {
        let stage: Arc<Mutex<Option<Stage>>> = Arc::new(Mutex::new(None));
        let worker = progress.is_enabled().then(|| {
            let interval = if progress.is_terminal() {
                TTY_INTERVAL
            } else {
                LOG_INTERVAL
            };
            let counters = counters.clone();
            let shared = stage.clone();
            let (stop, receiver) = mpsc::channel();
            let handle = thread::spawn(move || {
                while matches!(
                    receiver.recv_timeout(interval),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    if let Some(stage) = shared
                        .lock()
                        .unwrap_or_else(|error| error.into_inner())
                        .as_mut()
                    {
                        stage.refresh(&counters);
                    }
                }
            });
            Worker { stop, handle }
        });
        Self {
            progress,
            counters: counters.clone(),
            stage,
            worker,
        }
    }

    /// Finish the active row and open one for `label`, metered by `counter`.
    ///
    /// `total` is how many units this stage expects to add to the counter, not
    /// the counter's absolute value: a stage that begins with the counter at
    /// 3 GiB and expects to transfer 4 GiB passes 4 GiB, not 7 GiB. A total
    /// enables a filled bar and an ETA; a `Counter::Network` stage opened with
    /// `None` adopts `AcquisitionProgress::record_network_total` when it
    /// becomes known and otherwise shows an indeterminate bar, transferred
    /// bytes, and rate.
    pub fn stage(&self, label: &str, counter: Counter, total: Option<u64>) {
        let snapshot = self.counters.snapshot();
        let baseline = snapshot.counter(counter);
        let mut slot = self.stage.lock().unwrap_or_else(|error| error.into_inner());
        if let Some(previous) = slot.take() {
            previous.complete(&self.counters);
        }
        let mut stage = Stage {
            phase: self.progress.phase(label, total),
            counter,
            total,
            baseline,
            local_source_baseline: snapshot.local_source_bytes,
            local_cache_reused_baseline: snapshot.local_cache_reused_bytes,
            verification_baseline: snapshot.verification_bytes,
            rate: RollingRate::start(baseline),
            advanced: 0,
            detail: String::new(),
        };
        stage.refresh(&self.counters);
        *slot = Some(stage);
    }

    /// Settle the active row as completed and stop the worker.
    pub fn finish(mut self) {
        self.settle();
    }

    fn settle(&mut self) {
        let stage = self
            .stage
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        if let Some(stage) = stage {
            stage.complete(&self.counters);
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.stop.send(());
            let _ = worker.handle.join();
        }
    }
}

impl Drop for AcquisitionDisplay<'_> {
    fn drop(&mut self) {
        // An unfinished stage reports itself as failed when the caller drops the
        // display before settling it.
        if let Some(worker) = self.worker.take() {
            let _ = worker.stop.send(());
            let _ = worker.handle.join();
        }
        let stage = self
            .stage
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        if let Some(mut stage) = stage {
            // A stage that failed before its next tick still reports the bytes it
            // reached.
            stage.refresh(&self.counters);
        }
    }
}

impl Stage {
    fn refresh(&mut self, counters: &AcquisitionProgress) {
        let snapshot = counters.snapshot();
        let done = snapshot.counter(self.counter);
        let done_in_stage = done.saturating_sub(self.baseline);
        let total = self.total.or_else(|| {
            (self.counter == Counter::Network)
                .then(|| snapshot.network_total?.checked_sub(self.baseline))
                .flatten()
        });
        let bar_total = total.filter(|&total| total > 0 && total >= done_in_stage);
        self.phase.set_total(bar_total);
        let advanced = done_in_stage.saturating_sub(self.advanced);
        if advanced > 0 {
            self.phase.advance_bytes(advanced);
            self.advanced = self.advanced.saturating_add(advanced);
        }
        let rate_download_started = (self.counter == Counter::Network)
            .then(|| counters.download_started())
            .flatten();
        let reused_in_stage = snapshot
            .local_cache_reused_bytes
            .saturating_sub(self.local_cache_reused_baseline);
        self.detail = if self.total.is_none()
            && self.counter == Counter::Network
            && snapshot.phase == AcquisitionPhase::PreparingDownload
            && let Some(files) = snapshot.planning_total.filter(|&files| files > 0)
        {
            format!(
                "planning {}/{} files",
                snapshot.planning_completed.min(files),
                files
            )
        } else if self.total.is_none()
            && self.counter == Counter::Network
            && snapshot.phase == AcquisitionPhase::Installing
        {
            if done_in_stage > 0 {
                format!(
                    "{}  installing",
                    format_progress(done_in_stage, total, None)
                )
            } else {
                "installing".to_owned()
            }
        } else if self.total.is_none()
            && self.counter == Counter::Network
            && done_in_stage == 0
            && bar_total.is_none()
            && reused_in_stage > 0
            && snapshot.phase == AcquisitionPhase::Downloading
        {
            format!(
                "reusing {} from local cache",
                format_bytes(reused_in_stage)
            )
        } else if self.total.is_none()
            && self.counter == Counter::Network
            && done_in_stage == 0
            && matches!(
                snapshot.phase,
                AcquisitionPhase::Resolving | AcquisitionPhase::Checking
            )
        {
            "checking for updates".to_owned()
        } else {
            format_progress(
                done_in_stage,
                total,
                Some(self.rate.sample(done, rate_download_started)),
            )
        };
        self.phase.detail(self.detail.clone());
    }

    fn complete(mut self, counters: &AcquisitionProgress) {
        // A stage can finish between two ticks, so settle from the counters
        // rather than from the last sampled detail. The phase row renders its
        // own elapsed time; the detail carries only the counters.
        self.refresh(counters);
        let snapshot = counters.snapshot();
        let reused_in_stage = snapshot
            .local_cache_reused_bytes
            .saturating_sub(self.local_cache_reused_baseline);
        let local_source_in_stage = snapshot
            .local_source_bytes
            .saturating_sub(self.local_source_baseline);
        let verification_in_stage = snapshot
            .verification_bytes
            .saturating_sub(self.verification_baseline);
        if self.total.is_none()
            && self.counter == Counter::Network
            && snapshot.network_bytes == self.baseline
        {
            if reused_in_stage > 0 {
                self.detail = format!(
                    "reused {} from local cache",
                    format_bytes(reused_in_stage)
                );
            } else if local_source_in_stage == 0 && verification_in_stage == 0 {
                self.detail = "already up-to-date".to_owned();
            }
        }
        self.phase.finish(self.detail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn download_planning_reports_shared_counts_without_a_transfer_total() {
        let progress = AcquisitionProgress::new();
        progress.record_network_bytes(18 << 20);
        progress.record_network_total(Some(18 << 20));
        progress.begin_download_planning(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let observer = progress.clone();
                scope.spawn(move || observer.record_planned_file());
            }
        });
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.phase, AcquisitionPhase::PreparingDownload);
        assert_eq!(snapshot.phase.label(), "Preparing download");
        assert_eq!(snapshot.planning_completed, 8);
        assert_eq!(snapshot.planning_total, Some(8));
        assert_eq!(snapshot.network_total, None);
        assert_eq!(snapshot.network_bytes, 18 << 20);
        progress.begin_download_planning(0);
        assert_eq!(progress.snapshot().planning_completed, 0);
        assert_eq!(progress.snapshot().planning_total, Some(0));
    }

    #[test]
    fn cancellation_is_shared_across_clones_without_discarding_progress() {
        let progress = AcquisitionProgress::new();
        let worker = progress.clone();
        worker.record_network_bytes(1024);
        assert!(!worker.is_cancelled());
        progress.request_cancel();
        std::thread::spawn(move || assert!(worker.is_cancelled())).join().unwrap();
        assert!(progress.is_cancelled());
        assert_eq!(progress.snapshot().network_bytes, 1024);
        assert!(!AcquisitionProgress::new().is_cancelled());
    }

    #[test]
    fn byte_rate_and_eta_text_is_unit_scaled_and_label_free() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1536), "1.5 KiB");
        assert_eq!(format_bytes(3 << 20), "3.0 MiB");
        assert_eq!(format_bytes(3 << 30), "3.0 GiB");
        assert_eq!(format_rate(0.0), "0 B/s");
        assert_eq!(format_rate(f64::NAN), "0 B/s");
        assert_eq!(format_rate(1.5 * (1u64 << 20) as f64), "1.5 MiB/s");
        assert_eq!(format_eta(Duration::from_secs(9)), "9s");
        assert_eq!(format_eta(Duration::from_secs(615)), "10m15s");
        assert_eq!(format_eta(Duration::from_secs(3725)), "1h02m");
        assert!(!format_progress(1, None, None).contains('\x1b'));
        assert!(!format_progress(1, None, None).contains('\n'));
    }

    #[test]
    fn progress_body_adds_eta_only_when_a_total_and_rate_remain() {
        let rate = 2.0 * (1u64 << 20) as f64;
        assert_eq!(format_progress(0, None, None), "0 B");
        assert_eq!(
            format_progress(4 << 20, Some(8 << 20), Some(rate)),
            "4.0 / 8.0 MiB  2.0 MiB/s  ETA 2s"
        );
        assert_eq!(
            format_progress(4 << 20, None, Some(rate)),
            "4.0 MiB  2.0 MiB/s"
        );
        assert_eq!(
            format_progress(8 << 20, Some(8 << 20), Some(rate)),
            "8.0 / 8.0 MiB  2.0 MiB/s"
        );
        assert_eq!(
            format_progress(9 << 20, Some(8 << 20), Some(rate)),
            "9.0 MiB  2.0 MiB/s"
        );
    }

    #[test]
    fn counters_select_the_metered_bytes() {
        let progress = AcquisitionProgress::new();
        progress.record_network_bytes(3);
        progress.record_local_source_bytes(5);
        progress.record_verification_bytes(13);
        progress.record_network_total(Some(21));
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.network_total, Some(21));
        assert_eq!(snapshot.counter(Counter::Network), 3);
        assert_eq!(snapshot.counter(Counter::LocalSource), 5);
        assert_eq!(snapshot.counter(Counter::Verification), 13);
        assert_eq!(snapshot.materialized_bytes(), 0);
    }

    #[test]
    fn declared_network_total_is_replaced_or_cleared() {
        let progress = AcquisitionProgress::new();
        assert_eq!(progress.snapshot().network_total, None);
        progress.record_network_bytes(4);
        progress.record_network_total(Some(9));
        assert_eq!(progress.snapshot().network_total, Some(9));
        progress.record_network_total(Some(12));
        assert_eq!(progress.snapshot().network_total, Some(12));
        progress.record_network_total(None);
        assert_eq!(progress.snapshot().network_total, None);
        assert_eq!(progress.snapshot().network_bytes, 4);
    }

    #[test]
    fn rate_reports_bytes_since_its_baseline() {
        let mut rate = Rate::start(1000);
        thread::sleep(Duration::from_millis(20));
        assert!(rate.bytes_per_second(500) == 0.0);
        rate.reset(2000);
        thread::sleep(Duration::from_millis(20));
        assert!(rate.bytes_per_second(2000) == 0.0);
    }

    #[test]
    fn a_stage_that_ends_between_ticks_settles_from_the_counters() {
        let startup = StartupProgress::silent();
        let counters = AcquisitionProgress::new();
        let display = AcquisitionDisplay::new(&startup, &counters);
        display.stage("Download core", Counter::Network, Some(1 << 20));
        counters.record_network_bytes(3 << 20);
        let detail = display.settle_detail().expect("a settled row");
        assert!(detail.starts_with("3.0 MiB  "), "{detail}");
        assert!(!detail.contains("ETA"), "{detail}");
    }

    #[test]
    fn concurrent_records_are_visible_and_monotonic() {
        let progress = AcquisitionProgress::new();
        let stop = Arc::new(AtomicBool::new(false));
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let progress = progress.clone();
                let stop = stop.clone();
                thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        progress.record_verification_bytes(1);
                    }
                })
            })
            .collect();
        let mut previous = 0;
        for _ in 0..100 {
            let observed = progress.snapshot().verification_bytes;
            assert!(observed >= previous);
            previous = observed;
        }
        stop.store(true, Ordering::Relaxed);
        for worker in workers {
            worker.join().unwrap();
        }
        assert!(progress.snapshot().verification_bytes >= previous);
    }

    #[test]
    fn stages_follow_counters_and_settle_on_finish() {
        let startup = StartupProgress::silent();
        let counters = AcquisitionProgress::new();
        let display = AcquisitionDisplay::new(&startup, &counters);
        assert!(display.worker.is_none());
        counters.record_network_bytes(1 << 20);
        display.stage("Download core", Counter::Network, Some(4 << 20));
        {
            let stage = display.selected();
            assert_eq!(stage.0, "0.0 / 4.0 MiB");
            assert_eq!(stage.1, 0);
        }
        counters.record_network_bytes(3 << 20);
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
            let stage = slot.as_ref().unwrap();
            assert_eq!(stage.advanced, 3 << 20);
            assert!(
                stage.detail.starts_with("3.0 / 4.0 MiB  "),
                "{}",
                stage.detail
            );
        }
        display.stage("Verify core", Counter::Verification, None);
        counters.record_verification_bytes(1 << 19);
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
            let stage = slot.as_ref().unwrap();
            assert_eq!(stage.advanced, 1 << 19);
            assert!(stage.detail.starts_with("512.0 KiB  "), "{}", stage.detail);
        }
        display.finish();
    }

    #[test]
    fn network_stage_without_initial_total_adopts_declared_network_total_and_phases() {
        let (startup, observation) = StartupProgress::observed();
        let counters = AcquisitionProgress::new();
        let display = AcquisitionDisplay::new(&startup, &counters);
        counters.record_network_bytes(1 << 20);
        display.stage("Acquire core", Counter::Network, None);

        counters.begin_download_planning(4);
        counters.record_planned_file();
        counters.record_planned_file();
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let planning = observation.snapshot().expect("planning snapshot");
        assert_eq!(planning.total, None);
        assert_eq!(planning.detail, "planning 2/4 files");

        counters.record_network_total(Some(9 << 20));
        counters.set_phase(AcquisitionPhase::Downloading);
        counters.record_network_bytes(2 << 20);
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let downloading = observation.snapshot().expect("downloading snapshot");
        assert_eq!(downloading.total, Some(8 << 20));
        assert_eq!(downloading.completed, 2 << 20);
        assert!(
            downloading.detail.starts_with("2.0 / 8.0 MiB"),
            "{}",
            downloading.detail
        );

        counters.record_network_bytes(6 << 20);
        counters.set_phase(AcquisitionPhase::Installing);
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let installing = observation.snapshot().expect("installing snapshot");
        assert_eq!(installing.total, Some(8 << 20));
        assert_eq!(installing.detail, "8.0 / 8.0 MiB  installing");

        counters.set_phase(AcquisitionPhase::Complete);
        display.finish();
        let finished = observation.snapshot().expect("finished snapshot");
        assert!(
            finished.detail.starts_with("8.0 / 8.0 MiB"),
            "{}",
            finished.detail
        );
        assert!(!finished.detail.contains("installing"), "{}", finished.detail);
    }

    #[test]
    fn zero_work_network_stage_checks_for_updates_then_finishes_already_up_to_date() {
        let (startup, observation) = StartupProgress::observed();
        let counters = AcquisitionProgress::new();
        let display = AcquisitionDisplay::new(&startup, &counters);
        display.stage("Acquire core", Counter::Network, None);
        let initial = observation.snapshot().expect("initial snapshot");
        assert_eq!(initial.detail, "checking for updates");
        counters.set_phase(AcquisitionPhase::Checking);
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let checking = observation.snapshot().expect("checking snapshot");
        assert_eq!(checking.detail, "checking for updates");
        counters.set_phase(AcquisitionPhase::Complete);
        display.finish();
        let finished = observation.snapshot().expect("finished snapshot");
        assert_eq!(finished.detail, "already up-to-date");
    }

    #[test]
    fn local_cache_reuse_displays_reused_bytes_during_download_and_completion() {
        let (startup, observation) = StartupProgress::observed();
        let counters = AcquisitionProgress::new();
        let display = AcquisitionDisplay::new(&startup, &counters);
        display.stage("Acquire core", Counter::Network, None);
        counters.set_phase(AcquisitionPhase::Downloading);
        counters.record_local_cache_reused_bytes(4 << 20);
        counters.record_local_source_bytes(4 << 20);
        {
            let mut slot = display.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let reusing = observation.snapshot().expect("reusing snapshot");
        assert_eq!(reusing.detail, "reusing 4.0 MiB from local cache");
        // Subsequent installation reads into the core store must not inflate
        // the reported local-cache reuse total.
        counters.set_phase(AcquisitionPhase::Installing);
        counters.record_local_source_bytes(4 << 20);
        counters.set_phase(AcquisitionPhase::Complete);
        display.finish();
        let finished = observation.snapshot().expect("finished snapshot");
        assert_eq!(finished.detail, "reused 4.0 MiB from local cache");
    }

    #[test]
    fn local_cache_reuse_is_stage_baselined_and_suppressed_with_known_network_total() {
        let counters = AcquisitionProgress::new();

        // Stage 1: adopts from local cache (e.g., primary before PublisherKeyRequired).
        let (startup1, observation1) = StartupProgress::observed();
        let display1 = AcquisitionDisplay::new(&startup1, &counters);
        display1.stage("Acquire core", Counter::Network, None);
        counters.set_phase(AcquisitionPhase::Downloading);
        counters.record_local_cache_reused_bytes(4 << 20);
        counters.record_local_source_bytes(4 << 20);
        counters.record_verification_bytes(4 << 20);
        counters.set_phase(AcquisitionPhase::Complete);
        display1.finish();
        let stage1 = observation1.snapshot().expect("stage1 snapshot");
        assert_eq!(stage1.detail, "reused 4.0 MiB from local cache");

        // Stage 2: zero work on the same progress handle must finish as up-to-date
        // rather than inheriting Stage 1's local-cache reuse counts.
        let (startup2, observation2) = StartupProgress::observed();
        let display2 = AcquisitionDisplay::new(&startup2, &counters);
        counters.set_phase(AcquisitionPhase::Resolving);
        display2.stage("Acquire core", Counter::Network, None);
        counters.set_phase(AcquisitionPhase::Complete);
        display2.finish();
        let stage2 = observation2.snapshot().expect("stage2 snapshot");
        assert_eq!(stage2.detail, "already up-to-date");

        // Stage 3: cached core payloads counted during Checking must not mislabel
        // a definite pending network download before the first packet arrives.
        let (startup3, observation3) = StartupProgress::observed();
        let display3 = AcquisitionDisplay::new(&startup3, &counters);
        display3.stage("Acquire core", Counter::Network, None);
        counters.set_phase(AcquisitionPhase::Checking);
        counters.record_local_cache_reused_bytes(2 << 20);
        counters.record_local_source_bytes(2 << 20);
        counters.record_network_total(Some(8 << 20));
        counters.set_phase(AcquisitionPhase::Downloading);
        {
            let mut slot = display3.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let pending = observation3.snapshot().expect("pending network snapshot");
        assert_eq!(pending.total, Some(8 << 20));
        assert!(
            pending.detail.starts_with("0.0 / 8.0 MiB"),
            "expected definite network progress, got {:?}",
            pending.detail
        );
        display3.finish();

        // Stage 4: subsequent local-cache reuse reports only this stage's delta.
        let (startup4, observation4) = StartupProgress::observed();
        let display4 = AcquisitionDisplay::new(&startup4, &counters);
        counters.record_network_total(None);
        display4.stage("Acquire core", Counter::Network, None);
        counters.set_phase(AcquisitionPhase::Downloading);
        counters.record_local_cache_reused_bytes(6 << 20);
        counters.record_local_source_bytes(6 << 20);
        {
            let mut slot = display4.stage.lock().unwrap();
            slot.as_mut().unwrap().refresh(&counters);
        }
        let reusing = observation4.snapshot().expect("stage4 reusing snapshot");
        assert_eq!(reusing.detail, "reusing 6.0 MiB from local cache");
        counters.set_phase(AcquisitionPhase::Installing);
        counters.record_local_source_bytes(6 << 20);
        counters.set_phase(AcquisitionPhase::Complete);
        display4.finish();
        let finished = observation4.snapshot().expect("stage4 finished snapshot");
        assert_eq!(finished.detail, "reused 6.0 MiB from local cache");
    }

    #[test]
    fn rolling_rate_resets_when_entering_downloading_after_planning() {
        let mut rate = RollingRate::start(0);
        let planning_start = Instant::now() - Duration::from_secs(60);
        rate.samples.clear();
        rate.samples.push_back((planning_start, 10 << 20));
        // Entering Downloading with a fresh baseline ignores the 60s planning wait.
        let download_start = Instant::now() - Duration::from_millis(500);
        let speed = rate.sample(60 << 20, Some((download_start, 10 << 20)));
        assert!(
            speed > (50u64 << 20) as f64,
            "expected recent transfer rate (~100 MiB/s), got {speed}"
        );
    }

    impl<'a> AcquisitionDisplay<'a> {
        fn settle_detail(&self) -> Option<String> {
            let mut stage = self.stage.lock().unwrap().take()?;
            stage.refresh(&self.counters);
            let detail = stage.detail.clone();
            stage.phase.finish(stage.detail);
            Some(detail)
        }

        fn selected(&self) -> (String, u64) {
            let slot = self.stage.lock().unwrap();
            let stage = slot.as_ref().expect("a selected stage");
            (stage.detail.clone(), stage.advanced)
        }
    }
}
