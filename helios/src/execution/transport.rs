/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{collections::HashMap, marker::PhantomData, rc::Rc, time::{Duration, Instant}};

/// Per-graph completion timeout for one-shot startup tuning graphs (shared by
/// early pre-cache startup tuning in `runtime_core` and deferred post-transport
/// tuning here).
pub(crate) const STARTUP_TUNING_TIMEOUT: Duration = Duration::from_secs(120);
/// Aggregate maximum time post-wake startup tuning graphs on one rank may run (covers large NVMe
/// pool pre-warm while staying within the 600 s `/v1/wake_up` budget).
pub(super) const WAKE_TUNING_TIMEOUT: Duration = Duration::from_secs(540);
/// Bounded drain grace period after a failed or timed-out wake tuning graph before retaining
/// pinned status buffers and marking the executor undrained.
pub(super) const WAKE_TUNING_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const WAKE_TUNING_POLL_INTERVAL: Duration = Duration::from_micros(50);

#[derive(Clone, Copy, PartialEq, Eq)]
enum TuningPhase {
    Startup,
    Wake,
}

/// Maximum pinned host staging chunk allocated for between-frame persistent buffer transfers.
const RUNTIME_BUFFER_TRANSFER_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// True when any persistent worker declared in `manifest` is active (or lacks a
/// readable lifecycle snapshot, failing closed).
fn has_active_persistent_worker(manifest: &ExecutionManifest) -> bool {
    manifest.persistent_workers.iter().any(|worker| {
        worker.snapshot().is_none_or(|snap| {
            !matches!(
                snap.state,
                super::WorkerState::Idle | super::WorkerState::Stopped
            )
        })
    })
}

fn persistent_worker_sideband_staging_bytes(manifest: &ExecutionManifest) -> usize {
    if manifest.persistent_workers.is_empty() {
        return 0;
    }
    manifest
        .buffers
        .iter()
        .filter(|b| {
            matches!(
                b.name.as_str(),
                "obs_untrusted_active"
                    | "obs_untrusted_span_counts"
                    | "obs_untrusted_spans"
                    | "lora_global_active"
            )
        })
        .fold(0usize, |acc, b| acc.saturating_add(b.nbytes))
}

/// Reusable grow-only pinned host staging slot owned by a [`Frame`] for stream-ordered
/// persistent sideband uploads (`obs_untrusted_*`, `lora_global_active`).
///
/// Allocates or grows only when `cap < needed` (retained across smaller and empty steps,
/// freed only when the owning [`Frame`] drops) and fails closed with
/// [`crate::AdmissionError::Conflict`] if a persistent worker is active and reallocation
/// would otherwise call `cuMemAllocHost`/`cuMemFreeHost`.
struct GrowOnlyStaging<B> {
    buffer: Option<B>,
}

impl<B> Default for GrowOnlyStaging<B> {
    fn default() -> Self {
        Self { buffer: None }
    }
}

impl<B> GrowOnlyStaging<B> {
    fn capacity(&self, len_of: impl FnOnce(&B) -> usize) -> usize {
        self.buffer.as_ref().map_or(0, len_of)
    }

    fn ensure_capacity(
        &mut self,
        needed: usize,
        persistent_worker_active: bool,
        len_of: impl Fn(&B) -> usize,
        alloc: impl FnOnce(usize) -> Result<B>,
    ) -> Result<Option<&mut B>> {
        if needed == 0 {
            return Ok(None);
        }
        let current_cap = self.buffer.as_ref().map_or(0, &len_of);
        if current_cap < needed {
            if persistent_worker_active {
                return Err(Error::admission(
                    crate::AdmissionError::Conflict,
                    "cannot allocate or grow sideband pinned staging buffer while persistent worker is active",
                ));
            }
            let grown = alloc(needed)?;
            debug_assert!(len_of(&grown) >= needed);
            self.buffer = Some(grown);
        }
        Ok(self.buffer.as_mut())
    }

    fn as_ref(&self) -> Option<&B> {
        self.buffer.as_ref()
    }
}

pub(crate) struct ValidatedRuntimeBufferUpload<'a> {
    pub(crate) device_address: usize,
    pub(crate) bytes: &'a [u8],
}

/// Validate persistent runtime buffer uploads against `manifest.buffers` before any device copy.
pub(crate) fn validate_runtime_buffer_uploads<'a>(
    manifest: &ExecutionManifest,
    uploads: &[Upload<'a>],
) -> Result<Vec<ValidatedRuntimeBufferUpload<'a>>> {
    let mut validated = Vec::with_capacity(uploads.len());
    for upload in uploads {
        let descriptor = manifest.buffer(upload.buffer).map_err(|_| {
            Error::admission(
                crate::AdmissionError::Invalid,
                format!("runtime buffer upload references unknown buffer {:?}", upload.buffer),
            )
        })?;
        let align = descriptor.dtype.size();
        if !upload.offset.is_multiple_of(align) || !upload.bytes.len().is_multiple_of(align) {
            return Err(Error::admission(
                crate::AdmissionError::Invalid,
                format!(
                    "runtime buffer upload to {:?} (offset={}, nbytes={}) is not aligned to dtype size {align}",
                    upload.buffer,
                    upload.offset,
                    upload.bytes.len(),
                ),
            ));
        }
        let end = upload.offset.checked_add(upload.bytes.len()).ok_or_else(|| {
            Error::admission(
                crate::AdmissionError::Invalid,
                format!("runtime buffer upload offset overflow for {:?}", upload.buffer),
            )
        })?;
        if end > descriptor.nbytes {
            return Err(Error::admission(
                crate::AdmissionError::Invalid,
                format!(
                    "runtime buffer upload to {:?} range {}..{} exceeds buffer size {}",
                    upload.buffer, upload.offset, end, descriptor.nbytes,
                ),
            ));
        }
        if !upload.bytes.is_empty() && descriptor.address == 0 {
            return Err(Error::execution(
                ExecutionError::Manifest,
                format!("runtime buffer {:?} has null device address", upload.buffer),
            ));
        }
        let device_address = descriptor.address.checked_add(upload.offset).ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                format!("runtime buffer {:?} device address overflow", upload.buffer),
            )
        })?;
        validated.push(ValidatedRuntimeBufferUpload {
            device_address,
            bytes: upload.bytes,
        });
    }
    Ok(validated)
}

/// Validate a persistent runtime buffer read against `manifest.buffers` before any device copy.
pub(crate) fn validate_runtime_buffer_read(
    manifest: &ExecutionManifest,
    buffer: &str,
    offset: usize,
    nbytes: usize,
) -> Result<usize> {
    let descriptor = manifest.buffer(buffer).map_err(|_| {
        Error::admission(
            crate::AdmissionError::Invalid,
            format!("runtime buffer read references unknown buffer {buffer:?}"),
        )
    })?;
    let align = descriptor.dtype.size();
    if !offset.is_multiple_of(align) || !nbytes.is_multiple_of(align) {
        return Err(Error::admission(
            crate::AdmissionError::Invalid,
            format!(
                "runtime buffer read of {buffer:?} (offset={offset}, nbytes={nbytes}) is not aligned to dtype size {align}"
            ),
        ));
    }
    let end = offset.checked_add(nbytes).ok_or_else(|| {
        Error::admission(
            crate::AdmissionError::Invalid,
            format!("runtime buffer read offset overflow for {buffer:?}"),
        )
    })?;
    if end > descriptor.nbytes {
        return Err(Error::admission(
            crate::AdmissionError::Invalid,
            format!(
                "runtime buffer read of {buffer:?} range {offset}..{end} exceeds buffer size {}",
                descriptor.nbytes
            ),
        ));
    }
    if nbytes > 0 && descriptor.address == 0 {
        return Err(Error::execution(
            ExecutionError::Manifest,
            format!("runtime buffer {buffer:?} has null device address"),
        ));
    }
    descriptor.address.checked_add(offset).ok_or_else(|| {
        Error::execution(
            ExecutionError::Manifest,
            format!("runtime buffer {buffer:?} device address overflow"),
        )
    })
}

use crate::{
    Error, ExecutionError, Failure, Result, Shutdown,
    cache::Fence,
    cuda::{BATCH_BYTES, BATCH_ENTRIES, Event, PinnedHost, Stream},
};

use super::{
    COMPLETION_METADATA_FIELDS, CollectiveHandle, DEFAULT_COMPLETION_TOKEN_CAPACITY, Dtype,
    ExecutionManifest, GraphDescriptor, GraphKind, REQUEST_LANES, ReadinessIntervals,
};

/// Frame-completion wake for integrated GPUs whose CPU and GPU share a SoC power budget.
/// Discrete GPUs keep the lowest-latency spin-yield loop without parking. On Linux integrated
/// aarch64 SoCs with FEAT_WFxT (HWCAP2_WFXT, e.g. GB10), the copy stream writes each frame's
/// fence to a mapped host word right after the frame's `transferred` event, and
/// [`GraphExecutor::park`] waits in WFET with the exclusive monitor armed on that word. On Linux
/// integrated SoCs without FEAT_WFxT (e.g. Jetson Orin), [`GraphExecutor::park`] uses per-graph
/// GPU execution duration to sleep in bounded OS `nanosleep` intervals during the body of a frame
/// (so Linux `schedutil` can lower CPU frequency instead of starving the GPU on shared power),
/// switching to a low-latency landing wait right before predicted completion (hardware WFE on
/// aarch64 `EVTSTRM` SoCs, or spin-yield otherwise). The event query in [`GraphExecutor::poll`]
/// stays the only completion signal; the wake word can only end a wait early, best effort.
#[cfg_attr(not(all(target_arch = "aarch64", target_os = "linux")), allow(dead_code))]
struct CompletionWake {
    word: PinnedHost,
    device: usize,
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
use super::host_wait;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
pub(crate) mod host_wait {
    use std::{
        sync::{
            OnceLock,
            atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
        },
        time::{Duration, Instant},
    };

    /// CPUID leaf 1 ECX bit 31: hypervisor present.
    const HYPERVISOR_PRESENT_ECX_BIT: u32 = 1 << 31;
    const WAITPKG_ECX_BIT: u32 = 1 << 5;
    /// CPUID leaf 7 sub-leaf 2 EDX bit 7 (`MONITOR_MITG_NO`): processor and loaded microcode are
    /// not affected by `MONITOR`/`UMONITOR` tracking-table overflow or `IGN_UMONITOR` mitigation.
    const MONITOR_MITG_NO_EDX_BIT: u32 = 1 << 7;
    /// AMD CPUID extended leaf `0x80000001` ECX bit 29: `MONITORX`/`MWAITX` support.
    const MWAITX_EXT_ECX_BIT: u32 = 1 << 29;
    /// C0.1 state for UMWAIT: shallow power-saving state with sub-microsecond store wakeup.
    const UMWAIT_C01: u32 = 1;
    /// C0 hint for AMD MWAITX (`EAX[7:4] = 0xF`): disables deeper C-states for sub-microsecond
    /// wakeup on a coherent cacheline write while eliminating memory-bus/IF spin traffic.
    const MWAITX_HINT_C0: u32 = 0xf0;
    /// AMD MWAITX ECX extension bit 1: enable bounded timer using `EBX` TSC cycles (bit 0 MUST
    /// remain 0 in ring 3 to avoid `#GP`).
    const MWAITX_TIMER_ENABLE: u32 = 1 << 1;
    /// Minimum wait limit (microseconds) sampled by the Intel `UMWAIT` runtime circuit breaker so
    /// sub-5 us deadline tails do not trigger false positives.
    const MIN_CIRCUIT_BREAKER_LIMIT_US: u64 = 5;
    /// Tumbling window and trip count for missed store wakes (`UMWAIT` reached either the OS
    /// `IA32_UMWAIT_CONTROL` limit with `CF == 1` or the caller's `EDX:EAX` deadline while the
    /// post-wait reload observed `word != old`). Using 12/16 tolerates boundary exit overhead on
    /// 5 us multi-lane slices (`P(false trip) < 1e-12` at 5% jitter, `< 2e-9` at 10%) while still
    /// tripping within one window when store wakes genuinely fail.
    const MISSED_WAKE_WINDOW: u32 = 16;
    const MISSED_WAKE_THRESHOLD: u32 = 12;
    /// Tumbling window and trip count for degenerate immediate exits (`UMWAIT` `CF == 0`,
    /// unchanged word, elapsed < 500 ns while `limit_us >= 5`).
    const IMMEDIATE_EXIT_WINDOW: u32 = 64;
    const IMMEDIATE_EXIT_THRESHOLD: u32 = 32;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) enum WaitMode {
        Waitpkg,
        Mwaitx,
        Pause,
    }

    #[inline]
    fn cpuid(leaf: u32) -> core::arch::x86_64::CpuidResult {
        // SAFETY: CPUID is always available on x86_64; callers verify leaf bounds for leaves > 0.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::__cpuid(leaf)
        }
    }

    #[inline]
    fn cpuid_count(leaf: u32, sub_leaf: u32) -> core::arch::x86_64::CpuidResult {
        // SAFETY: CPUID is always available on x86_64; callers verify leaf bounds before querying.
        #[allow(unused_unsafe)]
        unsafe {
            core::arch::x86_64::__cpuid_count(leaf, sub_leaf)
        }
    }

    /// Returns `true` when running inside a hypervisor guest (`CPUID.1:ECX[31]`).
    /// Virtualized CPUs can trap `UMONITOR`/`UMWAIT` or `MONITORX`/`MWAITX` with `#UD`/`#GP`
    /// or trigger costly `#VMEXIT` storms, so guests fall back safely to `WaitMode::Pause`.
    fn hypervisor_present() -> bool {
        static PRESENT: OnceLock<bool> = OnceLock::new();
        *PRESENT.get_or_init(|| {
            if cpuid(0).eax < 1 {
                return false;
            }
            (cpuid(1).ecx & HYPERVISOR_PRESENT_ECX_BIT) != 0
        })
    }

    pub(super) fn waitpkg_supported(
        hypervisor: bool,
        max_leaf: u32,
        leaf7_0_eax: u32,
        leaf7_0_ecx: u32,
        leaf7_2_edx: u32,
    ) -> bool {
        if hypervisor || max_leaf < 7 {
            return false;
        }
        if (leaf7_0_ecx & WAITPKG_ECX_BIT) == 0 {
            return false;
        }
        leaf7_0_eax >= 2 && (leaf7_2_edx & MONITOR_MITG_NO_EDX_BIT) != 0
    }

    pub(super) fn waitpkg_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            let hypervisor = hypervisor_present();
            let max_leaf = cpuid(0).eax;
            if hypervisor || max_leaf < 7 {
                return false;
            }
            let leaf7_0 = cpuid_count(7, 0);
            let leaf7_2_edx = if leaf7_0.eax >= 2 {
                cpuid_count(7, 2).edx
            } else {
                0
            };
            waitpkg_supported(hypervisor, max_leaf, leaf7_0.eax, leaf7_0.ecx, leaf7_2_edx)
        })
    }

    pub(super) fn is_amd_or_hygon_vendor(vendor: &[u8; 12]) -> bool {
        vendor == b"AuthenticAMD" || vendor == b"HygonGenuine"
    }

    fn cpuid_vendor() -> [u8; 12] {
        let leaf0 = cpuid(0);
        let mut vendor = [0u8; 12];
        vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
        vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
        vendor
    }

    pub(super) fn mwaitx_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            if hypervisor_present() || !is_amd_or_hygon_vendor(&cpuid_vendor()) {
                return false;
            }
            if cpuid(0x8000_0000).eax < 0x8000_0001 {
                return false;
            }
            (cpuid(0x8000_0001).ecx & MWAITX_EXT_ECX_BIT) != 0
        })
    }

    pub(super) fn select_wait_mode(
        hypervisor: bool,
        has_waitpkg: bool,
        has_mwaitx: bool,
    ) -> WaitMode {
        if hypervisor {
            WaitMode::Pause
        } else if has_waitpkg {
            WaitMode::Waitpkg
        } else if has_mwaitx {
            WaitMode::Mwaitx
        } else {
            WaitMode::Pause
        }
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) enum UmwaitOutcome {
        /// Post-`UMONITOR` re-check observed a changed word before `UMWAIT` executed.
        ChangedBeforeWait,
        /// `UMWAIT` executed and returned with `CF == 0` (store/interrupt wake or caller's
        /// `EDX:EAX` TSC deadline reached).
        Exited,
        /// `UMWAIT` executed and returned with `CF == 1` (`IA32_UMWAIT_CONTROL` OS limit
        /// reached).
        OsLimitReached,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) struct UmwaitResult {
        pub(super) outcome: UmwaitOutcome,
        /// Elapsed TSC ticks between serialized `RDTSC` reads immediately before and after
        /// `UMWAIT` (before the caller's post-wait reload). Zero when `ChangedBeforeWait`.
        pub(super) elapsed_tsc: u64,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) enum UmwaitTripReason {
        MissedStoreWake { missed: u32, samples: u32 },
        ImmediateSpuriousExit { immediate: u32, samples: u32 },
    }

    /// Per-thread tumbling-window ratio tracker (zero atomics and no cross-thread contention).
    #[derive(Clone, Copy, Debug)]
    struct WindowCounter {
        total: u32,
        anomalies: u32,
    }

    impl WindowCounter {
        const fn new() -> Self {
            Self {
                total: 0,
                anomalies: 0,
            }
        }

        fn record(&mut self, anomaly: bool, window: u32, threshold: u32) -> Option<(u32, u32)> {
            let next_total = self.total.saturating_add(1);
            let next_anomalies = self.anomalies.saturating_add(u32::from(anomaly));
            let tripped = next_anomalies >= threshold;
            if tripped || next_total >= window {
                *self = Self::new();
                return tripped.then_some((next_anomalies, next_total));
            }
            self.total = next_total;
            self.anomalies = next_anomalies;
            None
        }
    }

    /// Per-thread anomaly windows for [`WaitpkgCircuitBreaker`]. Keeping windows thread-local
    /// avoids `LOCK CMPXCHG` contention across waking TP ranks and prevents healthy CPU-store
    /// rank handoffs on one thread from diluting GPU PCIe-DMA mailbox misses on another.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct ThreadBreakerWindows {
        missed_wakes: WindowCounter,
        immediate_exits: WindowCounter,
    }

    impl ThreadBreakerWindows {
        pub(super) const fn new() -> Self {
            Self {
                missed_wakes: WindowCounter::new(),
                immediate_exits: WindowCounter::new(),
            }
        }
    }

    /// Runtime circuit breaker for Intel `UMONITOR`/`UMWAIT`.
    /// Disables `WaitMode::Waitpkg` if `UMWAIT` repeatedly runs to its OS time limit (`CF == 1`)
    /// or the caller's `EDX:EAX` deadline while the post-wait reload observes a changed word
    /// (treated as a heuristic because a store can race the reload), or returns immediately without
    /// parking (`CF == 0`, unchanged word, `< 500 ns` measured strictly across `UMWAIT`).
    /// `tripped` lives on its own 64-byte cache line and stays read-only until a trip occurs.
    /// AMD `MWAITX` never touches this breaker.
    pub(super) struct WaitpkgCircuitBreaker {
        tripped: super::super::watchdog::CacheAligned<AtomicBool>,
    }

    impl WaitpkgCircuitBreaker {
        pub(super) const fn new() -> Self {
            Self {
                tripped: super::super::watchdog::CacheAligned(AtomicBool::new(false)),
            }
        }

        #[inline]
        pub(super) fn is_tripped(&self) -> bool {
            self.tripped.0.load(Ordering::Relaxed)
        }

        pub(super) fn observe(
            &self,
            windows: &mut ThreadBreakerWindows,
            outcome: UmwaitOutcome,
            changed: bool,
            limit_us: u64,
            elapsed_tsc: u64,
            ticks_per_us: u64,
        ) -> Option<UmwaitTripReason> {
            let delta_tsc = ticks_per_us.saturating_mul(limit_us);
            if outcome == UmwaitOutcome::ChangedBeforeWait
                || limit_us < MIN_CIRCUIT_BREAKER_LIMIT_US
                || delta_tsc == 0
                || self.is_tripped()
            {
                return None;
            }
            let reason = if changed {
                let missed = outcome == UmwaitOutcome::OsLimitReached || elapsed_tsc >= delta_tsc;
                windows
                    .missed_wakes
                    .record(missed, MISSED_WAKE_WINDOW, MISSED_WAKE_THRESHOLD)
                    .map(|(missed, samples)| UmwaitTripReason::MissedStoreWake { missed, samples })
            } else {
                let immediate_threshold_tsc = (ticks_per_us / 2).max(1);
                let immediate =
                    outcome == UmwaitOutcome::Exited && elapsed_tsc < immediate_threshold_tsc;
                windows
                    .immediate_exits
                    .record(immediate, IMMEDIATE_EXIT_WINDOW, IMMEDIATE_EXIT_THRESHOLD)
                    .map(|(immediate, samples)| UmwaitTripReason::ImmediateSpuriousExit {
                        immediate,
                        samples,
                    })
            };
            if let Some(reason) = reason
                && !self.tripped.0.swap(true, Ordering::Relaxed)
            {
                return Some(reason);
            }
            None
        }
    }

    static WAITPKG_BREAKER: WaitpkgCircuitBreaker = WaitpkgCircuitBreaker::new();

    thread_local! {
        static WAITPKG_WINDOWS: std::cell::Cell<ThreadBreakerWindows> =
            const { std::cell::Cell::new(ThreadBreakerWindows::new()) };
    }

    pub(super) fn effective_mode(base: WaitMode, waitpkg_tripped: bool) -> WaitMode {
        match base {
            WaitMode::Waitpkg if waitpkg_tripped => WaitMode::Pause,
            mode => mode,
        }
    }

    fn base_mode() -> WaitMode {
        static MODE: OnceLock<WaitMode> = OnceLock::new();
        *MODE.get_or_init(|| {
            select_wait_mode(hypervisor_present(), waitpkg_available(), mwaitx_available())
        })
    }

    fn active_mode() -> WaitMode {
        match base_mode() {
            WaitMode::Waitpkg => effective_mode(WaitMode::Waitpkg, WAITPKG_BREAKER.is_tripped()),
            mode => mode,
        }
    }

    #[cfg(test)]
    pub(super) fn mode_label() -> &'static str {
        match active_mode() {
            WaitMode::Waitpkg => "UMONITOR/UMWAIT",
            WaitMode::Mwaitx => "MWAITX",
            WaitMode::Pause => "PAUSE spin",
        }
    }

    const MIN_TSC_TICKS_PER_US: u64 = 100;
    const MAX_TSC_TICKS_PER_US: u64 = 10_000;
    const MAX_SAMPLE_OVERHEAD_NS: u64 = 50_000;
    const MAX_SAMPLE_ELAPSED_NS: u64 = 2_000_000;

    #[inline]
    fn rdtsc_serialized() -> u64 {
        // SAFETY: LFENCE and RDTSC are baseline x86_64 instructions.
        unsafe {
            core::arch::x86_64::_mm_lfence();
            let tsc = core::arch::x86_64::_rdtsc();
            core::arch::x86_64::_mm_lfence();
            tsc
        }
    }

    fn cpuid_tsc_ticks_per_us() -> Option<u64> {
        let max_leaf = cpuid(0).eax;
        if max_leaf >= 0x15 {
            let leaf15 = cpuid(0x15);
            if leaf15.eax != 0 && leaf15.ebx != 0 && leaf15.ecx != 0 {
                let hz = (leaf15.ecx as u128 * leaf15.ebx as u128) / leaf15.eax as u128;
                let ticks_per_us = (hz / 1_000_000) as u64;
                if (MIN_TSC_TICKS_PER_US..=MAX_TSC_TICKS_PER_US).contains(&ticks_per_us) {
                    return Some(ticks_per_us);
                }
            }
        }
        None
    }

    /// Compute calibrated TSC ticks/us from `(delta_tsc, elapsed_ns, bracket_overhead_ns)` samples,
    /// keeping clean (non-preempted, low-overhead) samples and clamping the median to a sane range.
    pub(super) fn calibrate_tsc_samples(samples: &[(u64, u64, u64)]) -> u64 {
        let rate = |&(delta, elapsed_ns, _): &(u64, u64, u64)| -> u64 {
            ((delta as u128 * 1_000) / elapsed_ns.max(1) as u128) as u64
        };
        let mut clean: Vec<u64> = samples
            .iter()
            .filter(|&&(delta, elapsed_ns, overhead_ns)| {
                delta > 0
                    && elapsed_ns > 0
                    && elapsed_ns <= MAX_SAMPLE_ELAPSED_NS
                    && overhead_ns <= MAX_SAMPLE_OVERHEAD_NS
            })
            .map(rate)
            .collect();
        if clean.is_empty() {
            clean = samples
                .iter()
                .filter(|&&(delta, elapsed_ns, _)| delta > 0 && elapsed_ns > 0)
                .map(rate)
                .collect();
        }
        if clean.is_empty() {
            return 2_000;
        }
        clean.sort_unstable();
        clean[clean.len() / 2].clamp(MIN_TSC_TICKS_PER_US, MAX_TSC_TICKS_PER_US)
    }

    pub(super) fn tsc_ticks_per_us() -> u64 {
        static TICKS_PER_US: OnceLock<u64> = OnceLock::new();
        *TICKS_PER_US.get_or_init(|| {
            if let Some(cpuid_rate) = cpuid_tsc_ticks_per_us() {
                return cpuid_rate;
            }
            let target = Duration::from_micros(200);
            let mut samples = Vec::with_capacity(5);
            for _ in 0..5 {
                let t0 = Instant::now();
                let start_tsc = rdtsc_serialized();
                let t1 = Instant::now();
                while t1.elapsed() < target {
                    core::hint::spin_loop();
                }
                let t2 = Instant::now();
                let end_tsc = rdtsc_serialized();
                let t3 = Instant::now();
                let overhead_ns = (t1.duration_since(t0) + t3.duration_since(t2))
                    .as_nanos()
                    .min(u64::MAX as u128) as u64;
                let elapsed_ns = ((t2.duration_since(t0).as_nanos()
                    + t3.duration_since(t1).as_nanos())
                    / 2)
                .clamp(1, u64::MAX as u128) as u64;
                let delta = end_tsc.saturating_sub(start_tsc);
                samples.push((delta, elapsed_ns, overhead_ns));
            }
            calibrate_tsc_samples(&samples)
        })
    }

    fn mwaitx_cycles(limit_us: u64) -> u32 {
        tsc_ticks_per_us()
            .saturating_mul(limit_us)
            .clamp(1, u32::MAX as u64) as u32
    }

    macro_rules! define_umwait {
        ($name:ident, $ty:ty, $mov:literal, $cmp:literal) => {
            /// Arm UMONITOR on `word`, re-check its value against `old`, and execute UMWAIT
            /// in C0.1 until a store touches the cache line or TSC advances by `delta_tsc`.
            ///
            /// Computes the `EDX:EAX` deadline from a serialized `RDTSC` captured immediately
            /// before `UMWAIT` and captures a serialized exit `RDTSC` immediately after `UMWAIT`
            /// (before the caller's post-wait reload). Returns whether `word` changed before
            /// `UMWAIT`, or whether `UMWAIT` returned with `CF == 0` versus `CF == 1`
            /// (`IA32_UMWAIT_CONTROL` limit reached), plus the instruction-bracketed elapsed TSC.
            ///
            /// # Safety
            /// `word` must point to a live, naturally aligned value and WAITPKG must be available.
            unsafe fn $name(word: *const $ty, old: $ty, delta_tsc: u64) -> UmwaitResult {
                let wait_start: u64;
                let wait_end: u64;
                let status: u8;
                unsafe {
                    std::arch::asm!(
                        "mov {status}, 0",
                        "mov {wait_start}, 0",
                        "mov {wait_end}, 0",
                        ".byte 0xf3, 0x0f, 0xae, 0xf0", // umonitor rax
                        $mov,
                        $cmp,
                        "jne 2f",
                        "lfence",
                        "rdtsc",
                        "lfence",
                        "shl rdx, 32",
                        "or rax, rdx",
                        "mov {wait_start}, rax",
                        "add rax, {delta}",
                        "mov rdx, rax",
                        "shr rdx, 32",
                        ".byte 0xf2, 0x0f, 0xae, 0xf1", // umwait ecx
                        "setc {status}",
                        "add {status}, 1",
                        "lfence",
                        "rdtsc",
                        "lfence",
                        "shl rdx, 32",
                        "or rax, rdx",
                        "mov {wait_end}, rax",
                        "2:",
                        inout("rax") word => _,
                        in("ecx") UMWAIT_C01,
                        out("rdx") _,
                        delta = in(reg) delta_tsc,
                        old = in(reg) old,
                        tmp = out(reg) _,
                        wait_start = out(reg) wait_start,
                        wait_end = out(reg) wait_end,
                        status = out(reg_byte) status,
                        options(nostack),
                    );
                }
                let outcome = match status {
                    0 => UmwaitOutcome::ChangedBeforeWait,
                    1 => UmwaitOutcome::Exited,
                    _ => UmwaitOutcome::OsLimitReached,
                };
                UmwaitResult {
                    outcome,
                    elapsed_tsc: wait_end.wrapping_sub(wait_start),
                }
            }
        };
    }

    macro_rules! define_mwaitx {
        ($name:ident, $ty:ty, $mov:literal, $cmp:literal) => {
            /// Arm AMD MONITORX on `word`, re-check its value against `old`, and execute ring-3
            /// MWAITX in C0 with its hardware timer (`ebx` cycles, `ecx = 2`) until a store
            /// invalidates the cache line or the timer expires.
            ///
            /// # Safety
            /// `word` must point to a live, naturally aligned value and `mwaitx_available()` must
            /// be true.
            pub(super) unsafe fn $name(word: *const $ty, old: $ty, cycles: u32) {
                let cycles = cycles.max(1);
                // SAFETY: `rustc` reserves `rbx` for LLVM (forbidding `out("rbx")`) and never
                // allocates `reg` operands to `rbx`, mirroring `core::arch::x86_64::__cpuid`.
                unsafe {
                    std::arch::asm!(
                        "xor ecx, ecx",
                        "xor edx, edx",
                        ".byte 0x0f, 0x01, 0xfa", // monitorx (rax=addr, ecx=0, edx=0)
                        $mov,
                        $cmp,
                        "jne 2f",
                        "mov {saved}, rbx",
                        "mov ebx, {cycles:e}",
                        "mov eax, {hint}",
                        "mov ecx, {ext}",
                        ".byte 0x0f, 0x01, 0xfb", // mwaitx (eax=hint, ebx=cycles, ecx=timer)
                        "mov rbx, {saved}",
                        "2:",
                        inout("rax") word => _,
                        out("rcx") _,
                        out("rdx") _,
                        old = in(reg) old,
                        cycles = in(reg) cycles,
                        hint = const MWAITX_HINT_C0,
                        ext = const MWAITX_TIMER_ENABLE,
                        tmp = out(reg) _,
                        saved = out(reg) _,
                        options(nostack),
                    );
                }
            }
        };
    }

    define_umwait!(umwait_u32, u32, "mov {tmp:e}, dword ptr [rax]", "cmp {tmp:e}, {old:e}");
    define_umwait!(umwait_u64, u64, "mov {tmp}, qword ptr [rax]", "cmp {tmp}, {old}");
    define_mwaitx!(mwaitx_u32, u32, "mov {tmp:e}, dword ptr [rax]", "cmp {tmp:e}, {old:e}");
    define_mwaitx!(mwaitx_u64, u64, "mov {tmp}, qword ptr [rax]", "cmp {tmp}, {old}");

    fn wait_change<T: Copy + Eq>(
        load: impl Fn() -> T,
        old: T,
        limit_us: u64,
        umwait: impl FnOnce(u64) -> UmwaitResult,
        mwaitx: impl FnOnce(u32),
    ) -> bool {
        if load() != old {
            return true;
        }
        match active_mode() {
            WaitMode::Waitpkg => {
                use std::io::Write;
                // Read/calibrate TSC rate before entering UMWAIT so the first cold call on CPUs
                // lacking CPUID leaf 0x15 does not expire immediately against a stale TSC.
                let ticks_per_us = tsc_ticks_per_us();
                let delta_tsc = ticks_per_us.saturating_mul(limit_us);
                let result = umwait(delta_tsc);
                let changed = load() != old;
                let reason = WAITPKG_WINDOWS.with(|cell| {
                    let mut windows = cell.get();
                    let reason = WAITPKG_BREAKER.observe(
                        &mut windows,
                        result.outcome,
                        changed,
                        limit_us,
                        result.elapsed_tsc,
                        ticks_per_us,
                    );
                    cell.set(windows);
                    reason
                });
                if let Some(reason) = reason {
                    match reason {
                        UmwaitTripReason::MissedStoreWake { missed, samples } => {
                            let _ = writeln!(
                                std::io::stderr(),
                                "Disabling x86_64 UMONITOR/UMWAIT host wait after \
                                 {missed}/{samples} timed-out store wakes; falling back to \
                                 spin/yield."
                            );
                        }
                        UmwaitTripReason::ImmediateSpuriousExit { immediate, samples } => {
                            let _ = writeln!(
                                std::io::stderr(),
                                "Disabling x86_64 UMONITOR/UMWAIT host wait after \
                                 {immediate}/{samples} immediate no-change exits; falling back \
                                 to spin/yield."
                            );
                        }
                    }
                }
                changed
            }
            WaitMode::Mwaitx => {
                mwaitx(mwaitx_cycles(limit_us));
                load() != old
            }
            WaitMode::Pause => {
                // Callers gate on `has_hw_wait()`, so steady-state waits avoid this arm, but a
                // caller that read `has_hw_wait() == true` before `WAITPKG_BREAKER` tripped can
                // enter `Pause` transiently before observing `false` on its next check. Yield
                // cooperatively rather than busy-spinning so transient post-trip, un-gated, or test
                // calls on a hypervisor/legacy CPU cannot starve other threads.
                std::thread::yield_now();
                load() != old
            }
        }
    }

    /// Whether `mode` uses hardware user-space cache-line monitoring (`MWAITX` or `WAITPKG`).
    pub(super) fn mode_has_hw_wait(mode: WaitMode) -> bool {
        matches!(mode, WaitMode::Waitpkg | WaitMode::Mwaitx)
    }

    /// Whether hardware user-space cache-line monitoring (`MWAITX` or `WAITPKG`) is active.
    /// Returns `false` on hypervisor guests (`CPUID.1:ECX[31] == 1`), Intel `WAITPKG` CPUs
    /// lacking `MONITOR_MITG_NO` (`CPUID.(7,2).EDX[7]`) or whose runtime `UMWAIT` circuit breaker
    /// tripped, and CPUs lacking those extensions so callers remain on cooperative spin/yield
    /// backoff.
    pub(crate) fn has_hw_wait() -> bool {
        mode_has_hw_wait(active_mode())
    }

    /// Wait up to `limit_us` microseconds for `word` to differ from `old`.
    /// Uses `UMONITOR`/`UMWAIT` (Intel WAITPKG) or `MONITORX`/`MWAITX` (AMD) when
    /// `has_hw_wait()` is true; otherwise yields cooperatively once.
    /// Returns `true` if `word` changed, `false` on timeout.
    pub(crate) fn wait_u32_change(word: &AtomicU32, old: u32, limit_us: u64) -> bool {
        wait_change(
            || word.load(Ordering::Acquire),
            old,
            limit_us,
            |delta_tsc| unsafe { umwait_u32(word.as_ptr() as *const u32, old, delta_tsc) },
            |cycles| unsafe { mwaitx_u32(word.as_ptr() as *const u32, old, cycles) },
        )
    }

    /// Wait up to `limit_us` microseconds for `word` to differ from `old`.
    /// Returns `true` if `word` changed, `false` on timeout.
    pub(crate) fn wait_u64_change(word: &AtomicU64, old: u64, limit_us: u64) -> bool {
        wait_change(
            || word.load(Ordering::Acquire),
            old,
            limit_us,
            |delta_tsc| unsafe { umwait_u64(word.as_ptr() as *const u64, old, delta_tsc) },
            |cycles| unsafe { mwaitx_u64(word.as_ptr() as *const u64, old, cycles) },
        )
    }

    /// Direct AMD `MONITORX`/`MWAITX` wait on an `AtomicU64` with a bounded timer (`limit_us`).
    /// Returns `true` if `word` changed.
    #[cfg(test)]
    pub(super) fn wait_u64_mwaitx(word: &AtomicU64, old: u64, limit_us: u64) -> bool {
        if word.load(Ordering::Acquire) != old {
            return true;
        }
        if !mwaitx_available() {
            return false;
        }
        // SAFETY: `word` is a live, 8-byte aligned AtomicU64 and `mwaitx_available()` was checked.
        unsafe { mwaitx_u64(word.as_ptr() as *const u64, old, mwaitx_cycles(limit_us)) };
        word.load(Ordering::Acquire) != old
    }

    /// Direct AMD `MONITORX`/`MWAITX` wait on an `AtomicU32` with a bounded timer (`limit_us`).
    /// Returns `true` if `word` changed.
    #[cfg(test)]
    pub(super) fn wait_u32_mwaitx(word: &AtomicU32, old: u32, limit_us: u64) -> bool {
        if word.load(Ordering::Acquire) != old {
            return true;
        }
        if !mwaitx_available() {
            return false;
        }
        // SAFETY: `word` is a live, 4-byte aligned AtomicU32 and `mwaitx_available()` was checked.
        unsafe { mwaitx_u32(word.as_ptr() as *const u32, old, mwaitx_cycles(limit_us)) };
        word.load(Ordering::Acquire) != old
    }
}

/// Longest intentional wait per park in WFET on FEAT_WFxT cores (DGX Spark / GB10).
/// Anything that cannot touch the wake word (a peer's socket message, a new request, a deadline
/// check) waits for this deadline, GB10's ~100-130 us WFE event stream, or a spurious wake.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
const WFET_PARK_LIMIT_US: u64 = 100;

/// Minimum sleep duration worth issuing a Linux `nanosleep` syscall given 50 us default timer slack.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_MIN_SLEEP_US: u64 = 100;
/// Wake this many microseconds before predicted GPU completion to enter the landing wait.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_LANDING_US: u64 = 600;
/// Upper bound per OS sleep so incoming requests, cancellations, and peer messages stay responsive
/// and sudden frame-time drops are observed promptly in [`GraphExecutor::poll`].
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_MAX_SLEEP_US: u64 = 500;
/// Return to bounded OS sleep if a frame runs this many microseconds past its predicted duration.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_OVERSHOOT_CAP_US: u64 = 1_000;
/// Bounded OS sleep step for unmeasured graphs and frames that run past the landing window.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_FALLBACK_SLEEP_US: u64 = 250;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParkAction {
    /// Put the thread to sleep in `TASK_INTERRUPTIBLE` so Linux `schedutil` can lower CPU clocks.
    Sleep(std::time::Duration),
    /// Enter the low-latency completion landing wait (WFE on aarch64 EVTSTRM, spin-yield otherwise).
    Land,
}

/// Update a graph's conservative GPU duration estimate in nanoseconds.
/// Adapts faster downward (1/2) than upward (1/4) so predictive sleeps wake before GPU completion
/// even when frame time drops on shorter chunks or smaller contexts.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn update_duration_estimate(estimate_ns: u64, observed_ns: u64) -> u64 {
    if observed_ns == 0 {
        return estimate_ns;
    }
    if estimate_ns == 0 {
        return observed_ns;
    }
    if observed_ns < estimate_ns {
        estimate_ns - (estimate_ns - observed_ns) / 2
    } else {
        estimate_ns + (observed_ns - estimate_ns) / 4
    }
}

/// Choose between a bounded OS sleep and the low-latency landing wait on an integrated SoC.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn decide_park(elapsed_us: u64, expected_us: u64) -> ParkAction {
    if expected_us == 0 {
        return ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US));
    }
    if let Some(until_landing) = expected_us
        .saturating_sub(PARK_LANDING_US)
        .checked_sub(elapsed_us)
    {
        if until_landing >= PARK_MIN_SLEEP_US {
            return ParkAction::Sleep(std::time::Duration::from_micros(
                until_landing.min(PARK_MAX_SLEEP_US),
            ));
        }
    }
    if elapsed_us > expected_us.saturating_add(PARK_OVERSHOOT_CAP_US) {
        return ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US));
    }
    ParkAction::Land
}

enum ParkMode {
    /// Discrete GPUs and non-Linux hosts keep zero-overhead spin-yield polling.
    Spin,
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    Wfet(CompletionWake),
    #[cfg(target_os = "linux")]
    Predictive {
        #[cfg(target_arch = "aarch64")]
        wfe_wake: Option<CompletionWake>,
    },
}

impl ParkMode {
    #[cfg(target_os = "linux")]
    fn predicted_wait(
        &self,
        durations_ns: &[u64],
        frame: &Pending,
        last_completion: Option<Instant>,
    ) -> ParkAction {
        if !matches!(self, Self::Predictive { .. }) {
            return ParkAction::Land;
        }
        // A pipelined frame cannot start before the preceding frame completes.
        let start = frame.dispatched.max(last_completion.unwrap_or(frame.dispatched));
        let elapsed_us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
        decide_park(elapsed_us, durations_ns[frame.graph_index] / 1_000)
    }

    fn wake(&self) -> Option<&CompletionWake> {
        match self {
            Self::Spin => None,
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            Self::Wfet(wake) => Some(wake),
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            Self::Predictive { wfe_wake } => wfe_wake.as_ref(),
            #[cfg(all(not(target_arch = "aarch64"), target_os = "linux"))]
            Self::Predictive {} => None,
        }
    }
}

pub struct Upload<'a> {
    pub buffer: &'a str,
    pub offset: usize,
    pub bytes: &'a [u8],
}

#[cfg(kani)]
mod kani_proofs;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenVector {
    pub emitted_count: i64,
    pub offered_drafts: i64,
    pub accepted_drafts: i64,
    pub copy_offered_mask: i64,
    pub model_reserved: i64,
    pub draft_cache_consumed: i64,
    pub verification_width: i64,
    pub tokens: Vec<i64>,
}
impl Default for TokenVector {
    fn default() -> Self {
        Self {
            emitted_count: 0,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: 0,
            verification_width: 1,
            tokens: vec![-1; DEFAULT_COMPLETION_TOKEN_CAPACITY],
        }
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompletionRecord {
    pub generation: i64,
    pub submission_sequence: i64,
    pub consumed_tokens: i64,
    pub generated_tokens: i64,
    pub token_id: i64,
    pub status: i64,
    pub error_code: i64,
    pub reserved: i64,
    pub vector: Option<TokenVector>,
}

impl CompletionRecord {
    pub(crate) fn validate_vector(&self) -> Result<()> {
        if self.status != 0 {
            if let Some(v) = &self.vector {
                if !(1..=v.tokens.len() as i64).contains(&v.verification_width)
                    || !(0..=v.verification_width).contains(&v.emitted_count)
                    || !(0..v.verification_width).contains(&v.offered_drafts)
                    || v.accepted_drafts < v.emitted_count.saturating_sub(1).max(0)
                    || v.accepted_drafts > v.emitted_count
                    || v.accepted_drafts > v.offered_drafts
                    || v.copy_offered_mask < 0
                    || (v.offered_drafts < 63 && (v.copy_offered_mask as u64) >= (1u64 << v.offered_drafts))
                    || v.draft_cache_consumed < -1
                    || v.tokens[..v.emitted_count as usize]
                        .iter()
                        .any(|id| u32::try_from(*id).is_err())
                    || v.tokens[v.emitted_count as usize..]
                        .iter()
                        .any(|id| *id != -1)
                    || self.token_id
                        != if v.emitted_count == 0 {
                            -1
                        } else {
                            v.tokens[v.emitted_count as usize - 1]
                        }
                    || (self.status == 3 && v.emitted_count != 0)
                {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "invalid bounded token-vector completion",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validate word 7 (`reserved`) as the per-step emitted audio sample count
    /// for a graph declaring `OutputKind::AudioPcmF32` with buffer capacity `max_samples`.
    pub fn validate_audio_output_samples(&self, max_samples: usize) -> Result<usize> {
        let count = usize::try_from(self.reserved).map_err(|_| {
            Error::execution(
                ExecutionError::Completion,
                "negative audio output_samples",
            )
        })?;
        if count > max_samples {
            return Err(Error::execution(
                ExecutionError::Completion,
                "audio output_samples exceeds declared AUDIO_PCM_F32 capacity",
            ));
        }
        Ok(count)
    }

    pub fn fields(&self) -> Vec<i64> {
        let mut values = vec![
            self.generation,
            self.submission_sequence,
            self.consumed_tokens,
            self.generated_tokens,
            self.token_id,
            self.status,
            self.error_code,
            self.reserved,
        ];
        let v = self.vector.as_ref().expect("completion serialization requires a token vector");
        values.extend([
            v.emitted_count,
            v.offered_drafts,
            v.accepted_drafts,
            v.copy_offered_mask,
            v.model_reserved,
            v.draft_cache_consumed,
            0,
            v.verification_width,
        ]);
        values.extend_from_slice(&v.tokens);
        values
    }
}
/// Completion storage sized to the prepared request and token capacities.
#[derive(Debug, Clone)]
pub struct CompletionRecords {
    records: Vec<CompletionRecord>,
}

impl std::ops::Deref for CompletionRecords {
    type Target = [CompletionRecord];
    fn deref(&self) -> &Self::Target {
        &self.records
    }
}
impl std::ops::DerefMut for CompletionRecords {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.records
    }
}
impl<const N: usize> From<[CompletionRecord; N]> for CompletionRecords {
    fn from(values: [CompletionRecord; N]) -> Self {
        assert!(N <= REQUEST_LANES);
        Self { records: Vec::from(values) }
    }
}

impl From<Vec<CompletionRecord>> for CompletionRecords {
    fn from(records: Vec<CompletionRecord>) -> Self {
        assert!(records.len() <= REQUEST_LANES);
        Self { records }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobs {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PromptLogprobs {
    pub value: TokenLogprobs,
    pub rank: u32,
}

/// Host-copied payload for one declared graph output buffer readback.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BufferReadback {
    pub buffer_name: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// Encoded H.264 clip produced by rank-0 NVENC from a device-resident `VIDEO_NV12_U8` output.
#[derive(Clone, Debug)]
pub struct EncodedVideoOutput {
    pub buffer_name: String,
    pub result: std::result::Result<tinymp4::EncodedH264Clip, String>,
}

#[derive(Debug)]
pub struct FrameCompletion {
    pub fence: Fence,
    pub graph_index: usize,
    pub timing: ExecutionTiming,
    pub records: CompletionRecords,
    pub logprobs: Option<Vec<Vec<Option<TokenLogprobs>>>>,
    pub prompt_logprobs: Option<Vec<Option<PromptLogprobs>>>,
    /// Confidence by proposal batch row; rows and columns outside the graph shape are zero.
    pub proposal_confidence: Option<Vec<Vec<f32>>>,
    /// Verification prefix survival by physical slot; -1 marks an unobserved prefix.
    pub speculative_survival: Option<Vec<Vec<f32>>>,
    /// Host copies of declared `output_bindings` produced by this graph on participating ranks.
    pub outputs: Vec<BufferReadback>,
    /// Rank-0 NVENC-encoded clips produced from `VIDEO_NV12_U8` outputs on this graph.
    pub video_outputs: Vec<EncodedVideoOutput>,
}

pub(crate) fn validate_speculative_survival(rows: &[Vec<f32>], records: &[CompletionRecord]) -> Result<()> {
    if rows.len() != records.len() || rows.len() > REQUEST_LANES {
        return Err("speculative survival does not cover completion slots".into());
    }
    for (slot, row) in rows.iter().enumerate() {
        if records.get(slot).and_then(|record| record.vector.as_ref())
            .is_some_and(|vector| row.len() + 1 != vector.tokens.len()) {
            return Err("speculative survival width differs from completion capacity".into());
        }
        let offered = records.get(slot).filter(|record| matches!(record.status, 1 | 2))
            .and_then(|record| record.vector.as_ref()).map_or(0, |vector| {
                if vector.emitted_count > vector.accepted_drafts { vector.offered_drafts }
                else { vector.accepted_drafts.min(vector.offered_drafts) }
            }).clamp(0, row.len() as i64) as usize;
        let mut bound = 1.0;
        let mut missing = false;
        for (depth, &value) in row.iter().enumerate() {
            missing |= value == -1.0;
            if value != -1.0 && (missing || depth >= offered || !value.is_finite() || !(0.0..=bound).contains(&value)) {
                return Err(format!("invalid speculative survival at slot {slot}, depth {depth}: value {value}, preceding bound {bound}, observed extent {offered}, row {row:?}").into());
            }
            bound = value;
        }
    }
    Ok(())
}

fn reads_speculative_survival(graph: &GraphDescriptor) -> bool {
    graph.token_capacity > 1 && matches!(graph.kind, GraphKind::Speculative | GraphKind::Mixed)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionTiming {
    /// Local CUDA event intervals for up to sixteen ranks; absent ranks have no interval.
    pub gpu_ns: [Option<u64>; 16],
    /// Per-table minima of the readiness-through-barrier and barrier-only intervals.
    pub readiness: Option<ReadinessIntervals>,
    /// Maximum grammar readiness wait interval observed across participating ranks.
    pub grammar_wait_ns: Option<u64>,
    /// Host interval from dispatch through observation of every rank's completion.
    /// Includes input staging, coordination, device queueing and completion delivery.
    pub wall_ns: u64,
    /// Another frame was outstanding when this frame was dispatched.
    pub queued: bool,
}

impl ExecutionTiming {
    pub fn readiness_wait_ns(&self) -> u64 {
        self.readiness
            .map_or(0, |intervals| intervals.wait_ns())
            .saturating_add(self.grammar_wait_ns.unwrap_or(0))
    }

    pub(crate) fn merge_rank(&mut self, rank: usize, peer: Self) -> Result<()> {
        self.gpu_ns[rank] = peer.gpu_ns[0];
        match (&mut self.readiness, peer.readiness) {
            (Some(local), Some(remote)) => local.merge(remote)?,
            (None, None) => {}
            _ => {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "rank readiness timestamp bindings differ",
                ));
            }
        }
        self.grammar_wait_ns = match (self.grammar_wait_ns, peer.grammar_wait_ns) {
            (Some(local), Some(remote)) => Some(local.max(remote)),
            (Some(wait), None) | (None, Some(wait)) => Some(wait),
            (None, None) => None,
        };
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadinessReadbackPlan {
    engram_tables: usize,
    legacy_engram: bool,
    grammar_interval: Option<usize>,
}

impl ReadinessReadbackPlan {
    fn for_graph(
        graph_kind: GraphKind,
        graph_grammar_delivery: bool,
        engram_tables: usize,
        has_manifest_grammar_delivery: bool,
        manifest_grammar_interval: Option<usize>,
    ) -> Self {
        let consumes_engram = crate::engram::consumes(graph_kind);
        let active_engram_tables = if consumes_engram { engram_tables } else { 0 };
        let legacy_engram =
            consumes_engram && engram_tables == 0 && !has_manifest_grammar_delivery;
        let grammar_interval = graph_grammar_delivery
            .then_some(manifest_grammar_interval)
            .flatten();
        Self {
            engram_tables: active_engram_tables,
            legacy_engram,
            grammar_interval,
        }
    }

    fn downloads_readiness(&self) -> bool {
        self.engram_tables > 0 || self.legacy_engram || self.grammar_interval.is_some()
    }

    fn decode(
        &self,
        bytes: Option<&[u8]>,
        elapsed_ns: u64,
    ) -> Result<(Option<ReadinessIntervals>, Option<u64>)> {
        if !self.downloads_readiness() {
            return Ok((None, None));
        }
        let Some(bytes) = bytes else {
            return Ok((None, None));
        };
        let readiness = if self.engram_tables > 0 {
            let engram_bytes = self.engram_tables * 24;
            if engram_bytes > bytes.len() {
                return Err(Error::execution(
                    ExecutionError::Completion,
                    "embedding readiness intervals exceed readiness_timestamps extent",
                ));
            }
            Some(ReadinessIntervals::decode(&bytes[..engram_bytes])?)
        } else if self.legacy_engram {
            Some(ReadinessIntervals::decode(bytes)?)
        } else {
            None
        };
        let grammar_wait_ns = match self.grammar_interval {
            Some(idx) => {
                let start = idx * 24;
                let end = start + 24;
                if end > bytes.len() {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "grammar readiness interval exceeds readiness_timestamps extent",
                    ));
                }
                Some(ReadinessIntervals::decode_single_wait_ns(&bytes[start..end])?)
            }
            None => None,
        };
        let total_wait = readiness
            .map_or(0, |sample| sample.wait_ns())
            .saturating_add(grammar_wait_ns.unwrap_or(0));
        if total_wait > elapsed_ns {
            return Err(Error::execution(
                ExecutionError::Completion,
                "readiness delay exceeds its enclosing CUDA interval",
            ));
        }
        Ok((readiness, grammar_wait_ns))
    }
}

struct ResolvedOutputReadback {
    buffer_name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    device_address: u64,
    host_offset: usize,
    nbytes: usize,
}

struct ResolvedVideoEncode {
    buffer_name: String,
    device_address: u64,
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadbackState {
    WaitingProduced,
    WaitingTransferred,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WddmOffloadPolicy {
    use_queued_sm_uploads: bool,
    defer_readback: bool,
    serialize_offload_frames: bool,
}

fn wddm_offload_policy(
    single_engine_wddm: bool,
    async_transfer_channels: usize,
    has_queued_upload_module: bool,
) -> WddmOffloadPolicy {
    if !single_engine_wddm || async_transfer_channels == 0 {
        return WddmOffloadPolicy {
            use_queued_sm_uploads: false,
            defer_readback: false,
            serialize_offload_frames: false,
        };
    }
    WddmOffloadPolicy {
        use_queued_sm_uploads: has_queued_upload_module,
        defer_readback: true,
        serialize_offload_frames: !has_queued_upload_module,
    }
}

struct Pending {
    logprobs: u64,
    logprob_width: usize,
    logprob_token_ids: Vec<Vec<u32>>,
    prompt_rows: usize,
    fence: Fence,
    graph_index: usize,
    blocks_following: bool,
    dispatched: Instant,
    queued: bool,
    readback_state: ReadbackState,
}

struct Frame {
    input: PinnedHost,
    mapped_input: usize,
    /// Reusable grow-only pinned staging buffer for stream-ordered persistent sideband uploads
    /// (`obs_untrusted_*`), kept alive across steps and freed only when the `Frame` drops.
    sideband_staging: GrowOnlyStaging<PinnedHost>,
    output: Readback,
    confidence: Option<Readback>,
    survival: Option<Readback>,
    readiness: Option<Readback>,
    logprobs: Option<Readback>,
    prompt_logprobs: Option<Readback>,
    produced: Event,
    started: Event,
    transferred: Event,
    pending: Option<Pending>,
}

enum Readback {
    MappedHost { address: usize, nbytes: usize },
    DeviceCopy(PinnedHost),
}

impl Readback {
    fn new(stream: &Stream, address: usize, nbytes: usize) -> Result<Self> {
        Ok(match stream.mapped_host_address(address, nbytes)? {
            Some(address) => Self::MappedHost { address, nbytes },
            None => Self::DeviceCopy(stream.host_buffer(nbytes)?),
        })
    }

    fn device_copy_destination(&self) -> Option<u64> {
        match self {
            Self::MappedHost { .. } => None,
            Self::DeviceCopy(host) => Some(host.address() as u64),
        }
    }

    unsafe fn enqueue_pitched_copy(
        &self,
        stream: &Stream,
        source: usize,
        source_pitch: usize,
        width: usize,
        rows: usize,
    ) -> Result<()> {
        match self {
            Self::MappedHost { .. } => Ok(()),
            // SAFETY: The caller retains both allocations through the transfer event.
            Self::DeviceCopy(host) => unsafe {
                stream.download_2d(host, source, source_pitch, width, rows)
            },
        }
    }

    /// The caller has observed the frame's transfer event and retains the source
    /// allocation. The caller must prevent writes to this range while the slice is live.
    unsafe fn bytes(&self) -> &[u8] {
        match self {
            Self::MappedHost { address, nbytes } => {
                // SAFETY: The mapped allocation and producing graph obey the
                // executor's ownership and completion requirements above.
                unsafe { std::slice::from_raw_parts(*address as *const u8, *nbytes) }
            }
            Self::DeviceCopy(host) => host.bytes(),
        }
    }
}

/// Stack-allocated batcher coalescing linear per-frame DtoH telemetry readbacks
/// (`completion_records`, `prompt_logprobs`, `proposal_confidence`,
/// `completion_speculative_survival`, `readiness_timestamps`) into one
/// `cuMemcpyBatchAsync_v2` call with automatic `BATCH_BYTES` chunking and zero
/// heap allocation.
struct ReadbackCopyBatch {
    destinations: [u64; 8],
    sources: [u64; 8],
    sizes: [usize; 8],
    len: usize,
    bytes: usize,
}

impl ReadbackCopyBatch {
    fn new() -> Self {
        Self {
            destinations: [0; 8],
            sources: [0; 8],
            sizes: [0; 8],
            len: 0,
            bytes: 0,
        }
    }

    fn push_and_flush(
        &mut self,
        destination: u64,
        source: u64,
        nbytes: usize,
        submit: &mut impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < nbytes {
            if self.len == self.sizes.len() || self.bytes == BATCH_BYTES {
                self.flush(submit)?;
            }
            let chunk = (nbytes - offset).min(BATCH_BYTES - self.bytes);
            self.destinations[self.len] = destination + offset as u64;
            self.sources[self.len] = source + offset as u64;
            self.sizes[self.len] = chunk;
            self.len += 1;
            self.bytes += chunk;
            offset += chunk;
        }
        Ok(())
    }

    fn push_readback(
        &mut self,
        readback: &Readback,
        source: usize,
        nbytes: usize,
        submit: &mut impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        if let Some(dst) = readback.device_copy_destination() {
            self.push_and_flush(dst, source as u64, nbytes, submit)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        submit: &mut impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let count = self.len;
        self.len = 0;
        self.bytes = 0;
        submit(
            &self.destinations[..count],
            &self.sources[..count],
            &self.sizes[..count],
        )
    }
}

struct InputCopyBatches {
    #[cfg_attr(not(test), allow(dead_code))]
    destinations: Vec<u64>,
    #[cfg_attr(not(test), allow(dead_code))]
    sources: Vec<u64>,
    #[cfg_attr(not(test), allow(dead_code))]
    sizes: Vec<usize>,
    #[cfg_attr(not(test), allow(dead_code))]
    bytes: usize,
    coalesced: Vec<ResolvedUpload>,
}

impl InputCopyBatches {
    fn new(capacity: usize) -> Self {
        let batch_capacity = capacity.min(BATCH_ENTRIES);
        Self {
            destinations: Vec::with_capacity(batch_capacity),
            sources: Vec::with_capacity(batch_capacity),
            sizes: Vec::with_capacity(batch_capacity),
            bytes: 0,
            coalesced: Vec::with_capacity(capacity),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn clear(&mut self) {
        self.destinations.clear();
        self.sources.clear();
        self.sizes.clear();
        self.bytes = 0;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn submit(
        &mut self,
        host: usize,
        copies: impl Iterator<Item = ResolvedUpload>,
        mut emit: impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        self.clear();
        for copy in copies {
            let mut offset = 0;
            while offset < copy.nbytes {
                if self.bytes == BATCH_BYTES || self.sizes.len() == BATCH_ENTRIES {
                    emit(&self.destinations, &self.sources, &self.sizes)?;
                    self.clear();
                }
                let nbytes = (copy.nbytes - offset).min(BATCH_BYTES - self.bytes);
                self.destinations.push((copy.device_address + offset) as u64);
                self.sources.push((host + copy.host_offset + offset) as u64);
                self.sizes.push(nbytes);
                self.bytes += nbytes;
                offset += nbytes;
            }
        }
        if !self.sizes.is_empty() {
            emit(&self.destinations, &self.sources, &self.sizes)?;
        }
        self.clear();
        Ok(())
    }

    /// Coalesce copies that are strictly contiguous on both device and host (never bridging
    /// omitted gaps) and emit each span for direct per-rank `cuMemcpyHtoDAsync_v2` submission.
    fn submit_direct(
        &mut self,
        copies: impl Iterator<Item = ResolvedUpload>,
        mut emit: impl FnMut(ResolvedUpload) -> Result<()>,
    ) -> Result<()> {
        self.coalesced.clear();
        self.coalesced.extend(copies.filter(|copy| copy.nbytes > 0));
        if self.coalesced.is_empty() {
            return Ok(());
        }
        self.coalesced.sort_unstable_by_key(|copy| copy.device_address);
        let mut write = 0usize;
        for read in 1..self.coalesced.len() {
            let next = self.coalesced[read];
            let prev = &mut self.coalesced[write];
            if prev.device_address.checked_add(prev.nbytes) == Some(next.device_address)
                && prev.host_offset.checked_add(prev.nbytes) == Some(next.host_offset)
            {
                prev.nbytes += next.nbytes;
            } else {
                write += 1;
                self.coalesced[write] = next;
            }
        }
        let count = write + 1;
        let result = (|| -> Result<()> {
            for index in 0..count {
                emit(self.coalesced[index])?;
            }
            Ok(())
        })();
        self.coalesced.clear();
        result
    }
}

#[derive(Clone, Copy)]
struct BoundUploadSpec {
    host_offset: usize,
    device_address: usize,
    binding_nbytes: usize,
    dtype_size: usize,
}

struct GraphUploadIndex {
    frame_index: ResolvedUpload,
    submission_sequence: ResolvedUpload,
    bindings: HashMap<String, BoundUploadSpec>,
}

impl GraphUploadIndex {
    fn build(manifest: &ExecutionManifest) -> Result<Vec<Self>> {
        let buffers: HashMap<&str, &super::BufferDescriptor> = manifest
            .buffers
            .iter()
            .map(|buffer| (buffer.name.as_str(), buffer))
            .collect();
        let mut graphs = Vec::with_capacity(manifest.graphs.len());
        for graph in &manifest.graphs {
            let mut bindings = HashMap::with_capacity(graph.input_bindings.len());
            let mut frame_index = None;
            let mut submission_sequence = None;
            for binding in &graph.input_bindings {
                let buffer = *buffers.get(binding.buffer_name.as_str()).ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Manifest,
                        format!("unknown buffer {:?}", binding.buffer_name),
                    )
                })?;
                if binding.buffer_name == "frame_index" {
                    frame_index = Some(ResolvedUpload {
                        host_offset: binding.host_offset,
                        device_address: buffer.address,
                        nbytes: buffer.nbytes,
                    });
                } else if binding.buffer_name == "submission_sequence" {
                    submission_sequence = Some(ResolvedUpload {
                        host_offset: binding.host_offset,
                        device_address: buffer.address,
                        nbytes: buffer.nbytes,
                    });
                } else {
                    bindings.insert(
                        binding.buffer_name.clone(),
                        BoundUploadSpec {
                            host_offset: binding.host_offset,
                            device_address: buffer.address,
                            binding_nbytes: binding.nbytes,
                            dtype_size: buffer.dtype.size(),
                        },
                    );
                }
            }
            graphs.push(Self {
                frame_index: frame_index.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Upload,
                        "graph lacks a reserved input binding",
                    )
                })?,
                submission_sequence: submission_sequence.ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Upload,
                        "graph lacks a reserved input binding",
                    )
                })?,
                bindings,
            });
        }
        Ok(graphs)
    }
}

struct Resources {
    model: Stream,
    copy: Stream,
    frames: [Frame; 2],
    output_readback: Option<PinnedHost>,
    nvenc: Option<tinymp4::NvencLibrary>,
    engram: Option<crate::engram::Transfers>,
    grammar_delivery: Option<crate::grammar_delivery::Transfers>,
    input_copies: InputCopyBatches,
    queued_copy: Option<crate::queued_copy::QueuedCopy>,
    park_mode: ParkMode,
}

/// Thread-bound executor over one borrowed prepared model and its CUDA context.
pub struct GraphExecutor {
    manifest: ExecutionManifest,
    upload_index: Vec<GraphUploadIndex>,
    output_readbacks: Vec<Vec<ResolvedOutputReadback>>,
    video_encodes: Vec<Vec<ResolvedVideoEncode>>,
    pub(super) copy_logprobs: bool,
    defer_readback: bool,
    serialize_offload_frames: bool,
    resources: Option<Resources>,
    resolved_uploads: Vec<ResolvedUpload>,
    startup_next: usize,
    startup_ready: bool,
    next_sequence: u64,
    completed: Fence,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    graph_duration_ns: Vec<u64>,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    last_completion_at: Option<Instant>,
    kv_migration: Option<super::kv_migration::KvMigrationWorker>,
    poison: Option<Error>,
    nvenc_undrained: bool,
    tuning_undrained: bool,
    shutdown: Option<Shutdown>,
    _thread_bound: PhantomData<Rc<()>>,
}

impl GraphExecutor {
    /// # Safety
    /// All manifest handles and allocations must belong to the given context,
    /// remain stable, and obey helios/manifest.md. The caller retains the owner
    /// until close confirms both streams drained. No other executor may mutate
    /// these inputs, graph executables, scratch or completion rows concurrently.
    pub unsafe fn new(manifest: ExecutionManifest) -> Result<Self> {
        let mut executor = unsafe { Self::new_unstarted(manifest)? };
        for index in executor.manifest.referenced_tuning_graphs() {
            executor.run_tuning_graph(index)?;
        }
        executor.finish_startup()?;
        Ok(executor)
    }

    /// Construct rank-local streams without launching any collective graphs.
    pub(super) unsafe fn new_unstarted(manifest: ExecutionManifest) -> Result<Self> {
        unsafe { Self::new_unstarted_for_rank(manifest, true) }
    }

    /// Construct peer rank streams without allocating rank-0-only readback storage.
    pub(super) unsafe fn new_unstarted_peer(manifest: ExecutionManifest) -> Result<Self> {
        unsafe { Self::new_unstarted_for_rank(manifest, false) }
    }

    unsafe fn new_unstarted_for_rank(
        manifest: ExecutionManifest,
        rank_zero: bool,
    ) -> Result<Self> {
        manifest.validate()?;
        let upload_index = GraphUploadIndex::build(&manifest)?;
        let mut max_output_bytes = 0usize;
        let mut output_readbacks = Vec::with_capacity(manifest.graphs.len());
        let mut video_encodes = Vec::with_capacity(manifest.graphs.len());
        let mut video_dimensions = std::collections::BTreeSet::new();
        for (graph_index, graph) in manifest.graphs.iter().enumerate() {
            let mut graph_readbacks = Vec::new();
            let mut graph_videos = Vec::new();
            let mut host_offset = 0usize;
            for binding in &graph.output_bindings {
                if !rank_zero && binding.rank_zero_only {
                    continue;
                }
                let buffer = manifest.buffer(&binding.buffer_name)?;
                if let Some(video) = manifest.video_outputs.iter().find(|v| {
                    v.graph_index == graph_index && v.buffer_name == binding.buffer_name
                }) {
                    if rank_zero {
                        video_dimensions.insert((video.width, video.height));
                        graph_videos.push(ResolvedVideoEncode {
                            buffer_name: binding.buffer_name.clone(),
                            device_address: buffer.address as u64,
                            width: video.width,
                            height: video.height,
                            frames: video.frames,
                            fps: video.fps,
                        });
                    }
                    continue;
                }
                graph_readbacks.push(ResolvedOutputReadback {
                    buffer_name: binding.buffer_name.clone(),
                    dtype: buffer.dtype,
                    shape: buffer.shape.clone(),
                    device_address: buffer.address as u64,
                    host_offset,
                    nbytes: buffer.nbytes,
                });
                host_offset = host_offset.checked_add(buffer.nbytes).ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Manifest,
                        "output readback byte size overflow",
                    )
                })?;
            }
            max_output_bytes = max_output_bytes.max(host_offset);
            output_readbacks.push(graph_readbacks);
            video_encodes.push(graph_videos);
        }
        let upload_capacity = manifest
            .graphs
            .iter()
            .map(|graph| graph.input_bindings.len())
            .max()
            .unwrap_or(0)
            .saturating_mul(manifest.request_capacity());
        let model = Stream::open(manifest.context, manifest.device)?;
        let copy = Stream::open(manifest.context, manifest.device)?;
        // Load and probe NVENC after `Stream::open` has bound and verified `manifest.context`.
        let nvenc = if rank_zero && !video_dimensions.is_empty() {
            let lib = tinymp4::NvencLibrary::load().map_err(|error| {
                Error::execution(
                    ExecutionError::State,
                    format!("NVENC initialization failed for video-capable core: {error}"),
                )
            })?;
            for (width, height) in video_dimensions {
                // SAFETY: `Stream::open` has bound and validated `manifest.context` for this rank.
                unsafe {
                    lib.probe_h264_nv12(
                        manifest.context as *mut std::ffi::c_void,
                        width,
                        height,
                    )
                }
                .map_err(|error| {
                    Error::execution(
                        ExecutionError::State,
                        format!(
                            "NVENC H.264/NV12 probe failed at startup for {width}x{height}: {error}"
                        ),
                    )
                })?;
            }
            Some(lib)
        } else {
            None
        };
        #[cfg(not(windows))]
        let single_engine_wddm = false;
        #[cfg(windows)]
        let single_engine_wddm = model.is_single_engine_wddm(manifest.device)?;
        let wddm_policy = wddm_offload_policy(
            single_engine_wddm,
            manifest.async_transfer_channels,
            manifest.queued_upload_module.is_some(),
        );
        #[cfg(not(windows))]
        let queued_copy = None;
        #[cfg(windows)]
        let queued_copy = match manifest.queued_upload_module {
            Some(module) if wddm_policy.use_queued_sm_uploads => {
                // The signed rank owns the module until the executor drains both frames.
                Some(crate::queued_copy::QueuedCopy::resolve(|name| unsafe {
                    model.module_function(module, name)
                })?)
            }
            _ => None,
        };
        let queued_sm_uploads = queued_copy.is_some();
        let defer_readback = wddm_policy.defer_readback;
        let serialize_offload_frames = wddm_policy.serialize_offload_frames;
        let records = manifest.buffer("completion_records")?;
        let record_bytes = manifest.completion_bytes();
        let sideband_prealloc_bytes = persistent_worker_sideband_staging_bytes(&manifest);
        let mut frame_index = 0;
        let mut frame = || -> Result<Frame> {
            let index = frame_index;
            frame_index += 1;
            let (input, mapped_input) = if queued_sm_uploads {
                let input = model.mapped_host_buffer(manifest.input_frame_bytes)?;
                let address = model.mapped_address(&input)?;
                (input, address)
            } else {
                (model.host_buffer(manifest.input_frame_bytes)?, 0)
            };
            let sideband_staging = if sideband_prealloc_bytes > 0 {
                GrowOnlyStaging {
                    buffer: Some(model.host_buffer(sideband_prealloc_bytes)?),
                }
            } else {
                GrowOnlyStaging::default()
            };
            Ok(Frame {
                input,
                mapped_input,
                sideband_staging,
                output: if queued_sm_uploads || defer_readback {
                    Readback::new(&model, records.address + index * record_bytes, record_bytes)?
                } else {
                    Readback::DeviceCopy(model.host_buffer(record_bytes)?)
                },
                logprobs: if manifest.max_top_logprobs()? != 0 {
                    let b = manifest.buffer("completion_logprobs")?;
                    Some(Readback::new(
                        &model, b.address + index * b.nbytes / 2, b.nbytes / 2,
                    )?)
                } else {
                    None
                },
                prompt_logprobs: if manifest.prompt_logprob_capacity()? != 0 {
                    let b = manifest.buffer("prompt_logprobs")?;
                    Some(Readback::new(
                        &model, b.address + index * b.nbytes / 2, b.nbytes / 2,
                    )?)
                } else {
                    None
                },
                confidence: manifest
                    .graphs
                    .iter()
                    .any(|graph| graph.confidence_width > 0)
                    .then(|| {
                        let buffer = manifest.buffer("proposal_confidence")?;
                        Readback::new(&model, buffer.address + index * buffer.nbytes / 2, buffer.nbytes / 2)
                    })
                    .transpose()?,
                survival: manifest.buffers.iter().find(|buffer| buffer.name == "completion_speculative_survival")
                    .map(|buffer| Readback::new(&model, buffer.address + index * buffer.nbytes / 2, buffer.nbytes / 2))
                    .transpose()?,
                readiness: manifest.buffers.iter().find(|buffer| buffer.name == "readiness_timestamps")
                    .map(|buffer| Readback::new(&model, buffer.address + index * buffer.nbytes / 2, buffer.nbytes / 2))
                    .transpose()?,
                produced: model.event_with_timing(true)?,
                started: model.event_with_timing(true)?,
                transferred: copy.event()?,
                pending: None,
            })
        };
        let frames = [frame()?, frame()?];
        let output_readback = if max_output_bytes > 0 {
            Some(copy.host_buffer(max_output_bytes)?)
        } else {
            None
        };
        let graph_count = manifest.graphs.len();
        #[cfg(target_os = "linux")]
        let park_mode = if model.is_integrated(manifest.device)? {
            #[cfg(target_arch = "aarch64")]
            {
                if host_wait::wfxt_available() {
                    let word = copy.mapped_host_buffer(64)?;
                    let device = copy.mapped_address(&word)?;
                    ParkMode::Wfet(CompletionWake { word, device })
                } else {
                    let wfe_wake = if host_wait::evtstrm_available() {
                        let word = copy.mapped_host_buffer(64)?;
                        let device = copy.mapped_address(&word)?;
                        Some(CompletionWake { word, device })
                    } else {
                        None
                    };
                    ParkMode::Predictive { wfe_wake }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                ParkMode::Predictive {}
            }
        } else {
            ParkMode::Spin
        };
        #[cfg(not(target_os = "linux"))]
        let park_mode = ParkMode::Spin;
        #[cfg(target_os = "linux")]
        let graph_duration_ns = if matches!(park_mode, ParkMode::Predictive { .. }) {
            vec![0; graph_count]
        } else {
            Vec::new()
        };
        #[cfg(not(target_os = "linux"))]
        let graph_duration_ns = {
            let _ = graph_count;
            Vec::new()
        };
        let engram = manifest
            .engram
            .clone()
            .map(|binding| crate::engram::Transfers::new(binding, &manifest, queued_sm_uploads))
            .transpose()?;
        let grammar_delivery = manifest
            .grammar_delivery
            .clone()
            .map(|binding| {
                crate::grammar_delivery::Transfers::new(binding, &manifest, queued_sm_uploads)
            })
            .transpose()?;
        Ok(Self {
            manifest,
            upload_index,
            output_readbacks,
            video_encodes,
            copy_logprobs: rank_zero,
            defer_readback,
            serialize_offload_frames,
            resources: Some(Resources {
                model,
                copy,
                frames,
                output_readback,
                nvenc,
                engram,
                grammar_delivery,
                input_copies: InputCopyBatches::new(upload_capacity.saturating_add(2)),
                queued_copy,
                park_mode,
            }),
            resolved_uploads: Vec::with_capacity(upload_capacity),
            startup_next: 0,
            startup_ready: false,
            next_sequence: 1,
            completed: Fence(0),
            graph_duration_ns,
            last_completion_at: None,
            kv_migration: None,
            poison: None,
            nvenc_undrained: false,
            tuning_undrained: false,
            shutdown: None,
            _thread_bound: PhantomData,
        })
    }

    pub(super) fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        let order = self.manifest.referenced_tuning_graphs();
        if self.startup_ready || order.get(self.startup_next) != Some(&index) {
            return Err("startup tuning graph order differs from the manifest".into());
        }
        let deadline = Instant::now() + STARTUP_TUNING_TIMEOUT;
        self.execute_tuning_graph(index, deadline, TuningPhase::Startup)?;
        self.startup_next += 1;
        Ok(())
    }

    /// Replay one referenced startup tuning graph after VMM wake on the execution stream,
    /// polling both collective transport and async-transfer health under `deadline`.
    ///
    /// On failure or timeout after commands are enqueued, waits up to `WAKE_TUNING_DRAIN_TIMEOUT`
    /// for the stream to drain. If drain is unconfirmed, retains the pinned status buffers and
    /// completion event and marks `self.tuning_undrained = true` so teardown does not synchronize
    /// a stranded stream or free GPU/host owners.
    pub(super) fn replay_wake_tuning_graph(
        &mut self,
        index: usize,
        deadline: Instant,
    ) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if !self.startup_ready {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot replay wake tuning graph before startup completes",
            ));
        }
        if self.outstanding() != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot replay wake tuning graph while frames are outstanding",
            ));
        }
        let order = self.manifest.referenced_tuning_graphs();
        if !order.contains(&index) {
            return Err(Error::execution(
                ExecutionError::Manifest,
                format!("wake tuning graph index {index} is not referenced by the manifest"),
            ));
        }
        if deadline
            .checked_duration_since(Instant::now())
            .is_none_or(|d| d.is_zero())
        {
            let error = Error::execution(
                ExecutionError::Drain,
                format!(
                    "wake tuning graph {:?} exceeded {} s aggregate completion deadline",
                    self.manifest.tuning_graphs[index].name,
                    WAKE_TUNING_TIMEOUT.as_secs()
                ),
            );
            self.poison = Some(error.clone());
            return Err(error);
        }
        self.execute_tuning_graph(index, deadline, TuningPhase::Wake)
    }

    fn execute_tuning_graph(
        &mut self,
        index: usize,
        deadline: Instant,
        phase: TuningPhase,
    ) -> Result<()> {
        let graph = &self.manifest.tuning_graphs[index];
        let status_buf = self.manifest.buffer(&graph.status_buffer)?;
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let mut reset = resources.model.host_buffer(4)?;
        reset.bytes_mut().copy_from_slice(&(-1i32).to_ne_bytes());
        let readback = resources.model.host_buffer(4)?;
        let completed = resources.model.event()?;
        let mut enqueued = false;
        let result = (|| -> Result<()> {
            if let Some(collectives) = &self.manifest.collectives {
                collectives.check_running()?;
            }
            self.manifest.check_async_transfers()?;
            enqueued = true;
            // SAFETY: `status_buf.address` is a validated 4-byte Device or MappedHost buffer
            // owned by the live core, and `reset`/`readback` stay alive until `completed` drains
            // (or are retained via `mem::forget` on wake / process abort on startup if undrained).
            // Wait for the tuning graph to finish before queuing the status download so the
            // readback copy cannot head-of-line block in-graph `AsyncTransfer` copies on a
            // single-copy-engine WDDM adapter.
            unsafe {
                resources.model.upload(status_buf.address, &reset, 0, 4)?;
            }
            resources.model.launch(graph.handle)?;
            resources.model.record(&completed)?;
            let wait_completed = || -> Result<()> {
                while !completed.completed()? {
                    if deadline
                        .checked_duration_since(Instant::now())
                        .is_none_or(|d| d.is_zero())
                    {
                        if let Some(collectives) = &self.manifest.collectives {
                            collectives.health()?;
                        }
                        return Err(match phase {
                            TuningPhase::Startup => {
                                "startup tuning graph completion deadline expired".into()
                            }
                            TuningPhase::Wake => Error::execution(
                                ExecutionError::Drain,
                                format!(
                                    "wake tuning graph {:?} exceeded {} s aggregate completion deadline",
                                    graph.name,
                                    WAKE_TUNING_TIMEOUT.as_secs()
                                ),
                            ),
                        });
                    }
                    if let Some(collectives) = &self.manifest.collectives {
                        collectives.check_running()?;
                    }
                    self.manifest.check_async_transfers()?;
                    std::thread::sleep(WAKE_TUNING_POLL_INTERVAL);
                }
                Ok(())
            };
            wait_completed()?;
            unsafe {
                resources.model.download(&readback, status_buf.address, 4)?;
            }
            resources.model.record(&completed)?;
            wait_completed()?;
            if let Some(collectives) = &self.manifest.collectives {
                collectives.health()?;
            }
            self.manifest.check_async_transfers()?;
            Ok(())
        })();
        if let Err(error) = result {
            let mut drained = !enqueued;
            if enqueued && resources.model.record(&completed).is_ok() {
                let drain_deadline = match phase {
                    TuningPhase::Startup => deadline,
                    TuningPhase::Wake => Instant::now() + WAKE_TUNING_DRAIN_TIMEOUT,
                };
                loop {
                    match completed.completed() {
                        Ok(true) => {
                            drained = true;
                            break;
                        }
                        Ok(false) => {
                            if drain_deadline
                                .checked_duration_since(Instant::now())
                                .is_none_or(|d| d.is_zero())
                            {
                                break;
                            }
                            std::thread::sleep(WAKE_TUNING_POLL_INTERVAL);
                        }
                        Err(_) => break,
                    }
                }
            }
            if !drained {
                if phase == TuningPhase::Startup {
                    // Constructor failure cannot return an undrained ownership lease.
                    eprintln!(
                        "startup tuning failed before CUDA drain: {error}; terminating the CUDA process"
                    );
                    std::process::abort();
                }
                std::mem::forget(reset);
                std::mem::forget(readback);
                std::mem::forget(completed);
                self.tuning_undrained = true;
            }
            if phase == TuningPhase::Wake {
                self.poison = Some(error.clone());
            }
            return Err(error);
        }
        let status = i32::from_ne_bytes(readback.bytes().try_into().unwrap());
        if status != 0 {
            let error = match phase {
                TuningPhase::Startup => format!(
                    "startup tuning graph {:?} failed with status {status}",
                    graph.name
                )
                .into(),
                TuningPhase::Wake => Error::execution(
                    ExecutionError::Worker,
                    format!(
                        "wake tuning graph {:?} failed with status {status}",
                        graph.name
                    ),
                ),
            };
            if phase == TuningPhase::Wake {
                self.poison = Some(error.clone());
            }
            return Err(error);
        }
        Ok(())
    }

    pub(super) fn poison_error(&self) -> Option<Error> {
        self.poison.clone()
    }

    pub(super) fn has_undrained_tuning(&self) -> bool {
        self.tuning_undrained
    }

    pub(super) fn finish_startup(&mut self) -> Result<()> {
        if self.startup_next != self.manifest.referenced_tuning_graphs().len() {
            return Err("startup tuning graphs have not completed".into());
        }
        if let Some(worker) = self.manifest.persistent_workers.first() {
            let control = worker.control.as_ref().ok_or_else(|| {
                Error::execution(
                    ExecutionError::Manifest,
                    "persistent worker requires green-context runtime control (export a core and serve with flare run)",
                )
            })?;
            control.start()?;
        }
        self.startup_ready = true;
        Ok(())
    }

    pub fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    /// Submit an asynchronous KV page migration batch on this rank's dedicated low-priority
    /// copy stream in bounded 8 MiB `CopyEngineGate` quanta without draining `resources.model`.
    ///
    /// Source checkpoints must already be quiescent (`required_fence <= self.completed`),
    /// pinned, and disjoint from all destination pages. On peer ranks sharing replicated
    /// physical host-VMM backing, D2H writes targeting shared host ranges are elided.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn start_kv_migration(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
        priority: crate::offload::OffloadPriority,
        required_fence: Fence,
    ) -> Result<super::kv_migration::KvMigrationStart> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.resources.is_none() {
            return Err(Error::execution(
                ExecutionError::Closed,
                "executor is closed",
            ));
        }
        if self.migration_in_flight() {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration is already in flight on this rank",
            ));
        }
        if required_fence > self.completed {
            return Err(Error::execution(
                ExecutionError::State,
                "KV page migration source checkpoint fence has not completed",
            ));
        }
        if pairs.is_empty() {
            return Ok(super::kv_migration::KvMigrationStart::Completed);
        }
        let cache = self.manifest.cache.as_ref().ok_or_else(|| {
            Error::execution(
                ExecutionError::Manifest,
                "KV page migration requires cache geometry",
            )
        })?;
        let quanta = super::kv_migration::expand_kv_migration_quanta(
            cache,
            self.manifest.shared_host_kv.as_ref(),
            pairs,
            super::kv_migration::KV_MIGRATION_QUANTUM_BYTES,
        )?;
        if quanta.is_empty() {
            return Ok(super::kv_migration::KvMigrationStart::Completed);
        }
        if self.kv_migration.is_none() {
            let copy_gate = self.manifest.copy_gate.clone().or_else(|| {
                self.manifest
                    .offload
                    .as_ref()
                    .and_then(|offload| offload.copy_gate())
            });
            self.kv_migration = Some(super::kv_migration::KvMigrationWorker::spawn(
                self.manifest.context,
                self.manifest.device,
                copy_gate,
            )?);
        }
        self.kv_migration.as_mut().unwrap().start(quanta, priority)
    }

    /// Non-blockingly poll completion of an in-flight asynchronous KV page migration on this rank.
    ///
    /// A copy failure whose stream did not drain is returned without poisoning, so the caller can
    /// first poll the frames it already submitted to completion. The caller must then stop
    /// submitting on this executor, through [`Self::poison`] or by abandoning it.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn poll_kv_migration(
        &mut self,
    ) -> Result<Option<super::kv_migration::KvMigrationOutcome>> {
        let Some(worker) = self.kv_migration.as_mut() else {
            return Ok(None);
        };
        worker.poll()
    }

    /// Fails every later submission and poll with `error`; shutdown must still drain.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn poison(&mut self, error: Error) {
        self.poison.get_or_insert(error);
    }

    /// True when an asynchronous KV page migration is currently executing on this rank.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn migration_in_flight(&self) -> bool {
        self.kv_migration
            .as_ref()
            .is_some_and(super::kv_migration::KvMigrationWorker::in_flight)
    }

    /// Synchronous helper executing KV page migration on this rank's gated copy worker and
    /// waiting for completion. Safe even while graph execution frames are in flight on `model`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn migrate_kv_pages(
        &mut self,
        pairs: &[(crate::cache::PageId, crate::cache::PageId)],
    ) -> Result<()> {
        match self.start_kv_migration(pairs, crate::offload::OffloadPriority::Urgent, Fence(0))? {
            super::kv_migration::KvMigrationStart::Completed => Ok(()),
            super::kv_migration::KvMigrationStart::Pending => {
                let outcome = self.kv_migration.as_mut().unwrap().wait()?;
                if let Err(error) = outcome.result {
                    self.poison.get_or_insert_with(|| error.clone());
                    return Err(error);
                }
                Ok(())
            }
        }
    }

    /// Lock-free telemetry snapshot from the manifest's persistent worker, when present.
    pub fn persistent_worker_snapshot(&self) -> Option<super::PersistentWorkerSnapshot> {
        self.manifest
            .persistent_workers
            .first()
            .and_then(super::PersistentWorkerDescriptor::snapshot)
    }
    pub fn completed_fence(&self) -> Fence {
        self.completed
    }
    /// Fence to record on resources before the next successful submission attempt.
    /// A failed CUDA enqueue poisons the executor; shutdown must drain before reuse.
    pub fn next_fence(&self) -> Result<Fence> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                "executor is closed or failed",
                error.clone(),
            ))
            .into());
        }
        if self.resources.is_none() {
            return Err(Error::execution(
                ExecutionError::Closed,
                "executor is closed or failed",
            ));
        }
        if self.next_sequence > i64::MAX as u64 {
            return Err(Error::execution(
                ExecutionError::Capacity,
                "submission sequence exhausted",
            ));
        }
        Ok(Fence(self.next_sequence))
    }
    pub fn can_submit(&self, grammar_constrained: bool) -> bool {
        let Some(resources) = &self.resources else {
            return false;
        };
        self.startup_ready && self.poison.is_none()
            && resources.frames[self.next_sequence as usize % 2].pending.is_none()
            && !resources
                .frames
                .iter()
                .filter_map(|frame| frame.pending.as_ref())
                .any(|pending| pending.blocks_following)
            && (!(grammar_constrained || self.serialize_offload_frames)
                || resources.frames.iter().all(|frame| frame.pending.is_none()))
    }
    /// On integrated Linux SoCs, wait briefly for the oldest pending frame so the CPU does not
    /// burn shared SoC power in a `sched_yield` spin loop. Discrete GPUs and non-Linux hosts
    /// return `false` immediately to preserve minimum-latency spin-yield polling.
    pub fn park(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            let Some(resources) = self.resources.as_ref() else { return false };
            if matches!(resources.park_mode, ParkMode::Spin) {
                return false;
            }
            let Some(pending) = Self::oldest_pending(resources) else {
                return false;
            };
            match &resources.park_mode {
                ParkMode::Spin => false,
                #[cfg(target_arch = "aarch64")]
                ParkMode::Wfet(wake) => {
                    let word = wake.word.address() as *const u32;
                    // SAFETY: The mapped word is live, aligned and written only by the copy stream.
                    let seen = unsafe { std::sync::atomic::AtomicU32::from_ptr(word as *mut u32) }
                        .load(std::sync::atomic::Ordering::Acquire);
                    if (seen.wrapping_sub(pending.fence.0 as u32) as i32) >= 0 {
                        return false;
                    }
                    let deadline = host_wait::ticks()
                        + host_wait::frequency() * WFET_PARK_LIMIT_US / 1_000_000;
                    // SAFETY: `Wfet` is constructed only when HWCAP2_WFXT is available.
                    unsafe { host_wait::wait_change_wfet(word, seen, deadline) };
                    true
                }
                ParkMode::Predictive {
                    #[cfg(target_arch = "aarch64")]
                    wfe_wake,
                } => {
                    match resources.park_mode.predicted_wait(
                        &self.graph_duration_ns, pending, self.last_completion_at,
                    ) {
                        ParkAction::Sleep(duration) => {
                            std::thread::sleep(duration);
                            true
                        }
                        ParkAction::Land => {
                            #[cfg(target_arch = "aarch64")]
                            if let Some(wake) = wfe_wake.as_ref() {
                                let word = wake.word.address() as *const u32;
                                // SAFETY: The mapped word is live, aligned and written only by the copy stream.
                                let seen = unsafe {
                                    std::sync::atomic::AtomicU32::from_ptr(word as *mut u32)
                                }
                                .load(std::sync::atomic::Ordering::Acquire);
                                if (seen.wrapping_sub(pending.fence.0 as u32) as i32) >= 0 {
                                    return false;
                                }
                                // SAFETY: `wfe_wake` is constructed only when HWCAP_EVTSTRM is available.
                                unsafe { host_wait::wait_change_wfe(word, seen) };
                                return true;
                            }
                            false
                        }
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = &self.resources;
            false
        }
    }

    #[cfg(target_os = "linux")]
    fn oldest_pending(resources: &Resources) -> Option<&Pending> {
        resources
            .frames
            .iter()
            .filter_map(|frame| frame.pending.as_ref())
            .min_by_key(|pending| pending.fence)
    }

    /// Only predictive parking can lend its sleep interval to a socket wait.
    #[cfg_attr(not(unix), allow(dead_code))]
    pub(super) fn park_sleep_hint(&self) -> Option<std::time::Duration> {
        #[cfg(target_os = "linux")]
        {
            let resources = self.resources.as_ref()?;
            let pending = Self::oldest_pending(resources)?;
            match resources.park_mode.predicted_wait(
                &self.graph_duration_ns, pending, self.last_completion_at,
            ) {
                ParkAction::Sleep(duration) => Some(duration),
                ParkAction::Land => None,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    pub fn outstanding(&self) -> usize {
        self.resources.as_ref().map_or(0, |resources| {
            resources
                .frames
                .iter()
                .filter(|frame| frame.pending.is_some())
                .count()
        })
    }

    fn pending_matches_predecessor(&self, kind: GraphKind) -> bool {
        let Some(resources) = &self.resources else {
            return false;
        };
        super::threaded::protocol::pending_matches_predecessor(
            kind,
            resources
                .frames
                .iter()
                .filter_map(|frame| frame.pending.as_ref())
                .map(|pending| {
                    (
                        pending.blocks_following,
                        self.manifest.graphs[pending.graph_index].kind,
                    )
                }),
        )
    }

    fn submission_step_constraints(
        &self,
        graph_index: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<(bool, bool)> {
        let graph = self.manifest.graphs.get(graph_index).ok_or_else(|| {
            Error::execution(ExecutionError::State, "graph index out of range")
        })?;
        let (requires_empty_queue, blocks_following) =
            super::threaded::protocol::effective_step_barriers(
                graph,
                requires_empty_queue,
                blocks_following,
            );
        if self.serialize_offload_frames {
            return Ok((true, true));
        }
        let must_be_empty = super::threaded::protocol::step_requires_empty_queue(
            graph.kind,
            requires_empty_queue,
            blocks_following,
            self.pending_matches_predecessor(graph.kind),
        );
        Ok((must_be_empty, blocks_following))
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poison.is_some()
    }

    pub(crate) fn can_submit_step(
        &self,
        graph_index: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        let Ok((must_be_empty, _)) =
            self.submission_step_constraints(graph_index, requires_empty_queue, blocks_following)
        else {
            return false;
        };
        self.can_submit(must_be_empty)
    }

    /// Validate a coordinated submission without touching CUDA or advancing its fence.
    pub(super) fn validate_submission(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let (requires_empty_queue, blocks_following) =
            super::threaded::protocol::single_flag_step_barriers(&self.manifest, graph, grammar);
        self.validate_submission_step(graph, uploads, requires_empty_queue, blocks_following)
    }

    pub(super) fn validate_submission_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.validate_submission_step_with_sideband(
            graph,
            uploads,
            requires_empty_queue,
            blocks_following,
            &[],
        )
    }

    pub(super) fn validate_submission_step_with_sideband(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        persistent_uploads: &[super::OwnedUpload],
    ) -> Result<Option<Fence>> {
        let fence = self.next_fence()?;
        if let Err(error) = self.manifest.check_async_transfers() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        validate_uploads_indexed(
            &self.manifest,
            self.upload_index.get(graph),
            graph,
            uploads,
            &mut self.resolved_uploads,
        )?;
        let sideband_total_bytes = if !persistent_uploads.is_empty() {
            let borrowed: Vec<Upload<'_>> = persistent_uploads
                .iter()
                .map(|u| Upload {
                    buffer: &u.buffer,
                    offset: u.offset,
                    bytes: &u.bytes,
                })
                .collect();
            let validated = validate_runtime_buffer_uploads(&self.manifest, &borrowed)?;
            validated
                .iter()
                .fold(0usize, |acc, item| acc.saturating_add(item.bytes.len()))
        } else {
            0
        };
        let (must_be_empty, _) =
            self.submission_step_constraints(graph, requires_empty_queue, blocks_following)?;
        if !self.can_submit(must_be_empty) {
            return Ok(None);
        }
        if sideband_total_bytes > 0 {
            let frame_index = fence.0 as usize % 2;
            let current_cap = self
                .resources
                .as_ref()
                .map_or(0, |r| r.frames[frame_index].sideband_staging.capacity(|b| b.bytes().len()));
            if current_cap < sideband_total_bytes && has_active_persistent_worker(&self.manifest) {
                return Err(Error::admission(
                    crate::AdmissionError::Conflict,
                    "cannot allocate or grow sideband pinned staging buffer while persistent worker is active",
                ));
            }
        }
        let kind = self.manifest.graphs[graph].kind;
        if crate::engram::consumes(kind) {
            if let Some(engram) = self.resources.as_ref().and_then(|resources| resources.engram.as_ref()) {
                engram.validate(fence.0, self.manifest.graphs[graph].packed_tokens(), uploads)?;
            }
        }
        if self.manifest.graphs[graph].grammar_delivery {
            if let Some(gd) = self
                .resources
                .as_ref()
                .and_then(|resources| resources.grammar_delivery.as_ref())
            {
                gd.validate(fence.0)?;
            }
        }
        Ok(Some(fence))
    }

    /// Retain allocations after a peer failure that may strand a GPU collective.
    pub(super) fn abandon(&mut self, error: Error) -> Shutdown {
        if let Some(worker) = self.kv_migration.take() {
            std::mem::forget(worker);
        }
        if let Some(resources) = self.resources.take() {
            std::mem::forget(resources);
        }
        let shutdown = Shutdown {
            drained: false,
            error: Some(error),
        };
        self.shutdown = Some(shutdown.clone());
        shutdown
    }

    /// Returns None on frame or grammar backpressure without changing CUDA state.
    pub fn submit(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        grammar_constrained: bool,
    ) -> Result<Option<Fence>> {
        let (requires_empty_queue, blocks_following) =
            super::threaded::protocol::single_flag_step_barriers(
                &self.manifest,
                graph_index,
                grammar_constrained,
            );
        self.submit_step(
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
        )
    }

    /// Submit a graph separating whether it requires an empty queue ahead of it from
    /// whether it blocks following submissions until completion.
    pub(crate) fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.submit_step_with_sideband(
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
            &[],
        )
    }

    /// Submit a graph with optional stream-ordered persistent buffer uploads enqueued on
    /// `resources.model` immediately before the graph launches (zero pipeline drain).
    pub(crate) fn submit_step_with_sideband(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        persistent_uploads: &[super::OwnedUpload],
    ) -> Result<Option<Fence>> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if !self.startup_ready {
            return Err(Error::execution(
                ExecutionError::State,
                "startup tuning has not completed",
            ));
        }
        if let Err(error) = self.manifest.check_async_transfers() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        let (must_be_empty, blocks_following) =
            self.submission_step_constraints(graph_index, requires_empty_queue, blocks_following)?;
        let resources = self
            .resources
            .as_mut()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let graph = &self.manifest.graphs[graph_index];
        let mut resolved = validate_uploads_indexed(
            &self.manifest,
            self.upload_index.get(graph_index),
            graph_index,
            uploads,
            &mut self.resolved_uploads,
        )?;
        let sideband_borrowed: Vec<Upload<'_>> = persistent_uploads
            .iter()
            .map(|u| Upload {
                buffer: &u.buffer,
                offset: u.offset,
                bytes: &u.bytes,
            })
            .collect();
        let validated_sideband = if sideband_borrowed.is_empty() {
            Vec::new()
        } else {
            validate_runtime_buffer_uploads(&self.manifest, &sideband_borrowed)?
        };
        if (resources.frames.iter().any(|frame| frame.pending.is_some()) && must_be_empty)
            || resources
                .frames
                .iter()
                .filter_map(|frame| frame.pending.as_ref())
                .any(|pending| pending.blocks_following)
        {
            return Ok(None);
        }
        let index = self.next_sequence as usize % 2;
        if resources.frames[index].pending.is_some() {
            return Ok(None);
        }
        if self.next_sequence > i64::MAX as u64 {
            return Err(Error::execution(
                ExecutionError::Capacity,
                "submission sequence exhausted",
            ));
        }
        if crate::engram::consumes(graph.kind) {
            if let Some(engram) = &resources.engram {
                engram.validate(self.next_sequence, graph.packed_tokens(), uploads)?;
            }
        }
        if graph.grammar_delivery {
            if let Some(gd) = &resources.grammar_delivery {
                gd.validate(self.next_sequence)?;
            }
        }
        let sideband_total_bytes: usize = validated_sideband
            .iter()
            .fold(0usize, |acc, item| acc.saturating_add(item.bytes.len()));
        let mut sideband_copies: Vec<(usize, usize, usize)> =
            Vec::with_capacity(validated_sideband.len());
        let persistent_worker_active = has_active_persistent_worker(&self.manifest);
        if let Some(staging) = resources.frames[index].sideband_staging.ensure_capacity(
            sideband_total_bytes,
            persistent_worker_active,
            |buf| buf.bytes().len(),
            |nbytes| resources.model.host_buffer(nbytes),
        )? {
            let mut cursor = 0usize;
            for item in &validated_sideband {
                if item.bytes.is_empty() {
                    continue;
                }
                staging.bytes_mut()[cursor..cursor + item.bytes.len()]
                    .copy_from_slice(item.bytes);
                sideband_copies.push((item.device_address, cursor, item.bytes.len()));
                cursor += item.bytes.len();
            }
        }
        let fence = Fence(self.next_sequence);
        let queued = resources.frames.iter().any(|frame| frame.pending.is_some());
        let frame = &mut resources.frames[index];
        let dispatched = Instant::now();
        resolved.stage(frame.input.bytes_mut(), index as i32, fence.0 as i64);
        let logprobs = if self.copy_logprobs { resolved.logprobs } else { 0 };
        let logprob_width = resolved.logprob_width;
        let logprob_token_ids = if self.copy_logprobs {
            std::mem::take(&mut resolved.logprob_token_ids)
        } else {
            Vec::new()
        };
        let prompt_rows = if self.copy_logprobs && graph.kind == GraphKind::ScoredPrefill {
            let bytes = uploads.iter().filter(|u| u.buffer == "prompt_target_tokens")
                .map(|u| u.offset + u.bytes.len()).max().unwrap_or(0);
            if bytes == 0 || bytes % 4 != 0 || bytes / 4 > graph.token_capacity {
                return Err("scored prefill requires one target per live prompt row".into());
            }
            bytes / 4
        } else { 0 };
        let readback_state = if self.defer_readback {
            ReadbackState::WaitingProduced
        } else {
            ReadbackState::WaitingTransferred
        };
        frame.pending = Some(Pending {
            logprobs,
            logprob_width,
            logprob_token_ids,
            prompt_rows,
            fence,
            graph_index,
            blocks_following,
            dispatched,
            queued,
            readback_state,
        });
        self.next_sequence += 1;
        let defer_readback = self.defer_readback;
        let mut operation = || -> Result<()> {
            // SAFETY: Upload validation bounds each range. The pinned frame stays
            // immutable until completion, including when enqueue fails partway.
            if !sideband_copies.is_empty()
                && let Some(staging) = frame.sideband_staging.as_ref()
            {
                for &(device_address, host_offset, nbytes) in &sideband_copies {
                    // SAFETY: `validate_runtime_buffer_uploads` verified every target device
                    // range against `manifest.buffers`, and `frame.sideband_staging` is owned by
                    // `frame` and remains immutable while `frame.pending` is `Some` until
                    // `frame.transferred` completes.
                    unsafe {
                        resources
                            .model
                            .upload(device_address, staging, host_offset, nbytes)?;
                    }
                }
            }
            let compute = if queued { resources.queued_copy.as_ref() } else { None };
            if let Some(copy_kernel) = compute {
                // Leave the copy engine available for expert fetches by the preceding graph.
                for copy in coalesced_uploads(resolved.copies()) {
                    unsafe {
                        copy_kernel.copy(
                            &resources.model,
                            copy.device_address,
                            frame.mapped_input + copy.host_offset,
                            copy.nbytes,
                        )?;
                    }
                }
            } else {
                // Direct coalesced `cuMemcpyHtoDAsync_v2` enqueues lock-free per context,
                // avoiding multi-context serialization inside `cuMemcpyBatchAsync_v2` on
                // single-process multi-GPU hosts.
                resources.input_copies.submit_direct(resolved.copies(), |copy| {
                    // SAFETY: Upload validation bounds each range inside the manifest and
                    // this frame's pinned host buffer (`frame.input`). Pending frames stay
                    // immutable until `frame.transferred` completes, and enqueue failures
                    // retain both streams and owners until drain.
                    unsafe {
                        resources.model.upload(
                            copy.device_address,
                            &frame.input,
                            copy.host_offset,
                            copy.nbytes,
                        )
                    }
                })?;
            }
            resources.model.record(&frame.started)?;
            if crate::engram::consumes(graph.kind) {
                if let Some(engram) = &resources.engram {
                    engram.enqueue(fence.0, graph.packed_tokens(), uploads, &frame.started, compute)?;
                }
            }
            if graph.grammar_delivery {
                if let Some(gd) = &mut resources.grammar_delivery {
                    gd.enqueue(fence.0, graph.sampling_rows(), &frame.started, compute)?;
                }
            }
            resources.model.launch(graph.handle)?;
            resources.model.record(&frame.produced)?;
            if !defer_readback {
                enqueue_frame_readback(
                    &self.manifest,
                    &self.output_readbacks[graph_index],
                    &resources.copy,
                    resources.output_readback.as_ref(),
                    &resources.park_mode,
                    frame,
                    index,
                    true,
                )?;
            }
            Ok(())
        };
        if let Err(error) = operation() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        Ok(Some(fence))
    }

    pub fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        let resources = self
            .resources
            .as_mut()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let Some(frame_idx) = resources
            .frames
            .iter()
            .enumerate()
            .filter(|(_, frame)| frame.pending.is_some())
            .min_by_key(|(_, frame)| frame.pending.as_ref().unwrap().fence)
            .map(|(idx, _)| idx)
        else {
            return Ok(None);
        };
        if resources.frames[frame_idx]
            .pending
            .as_ref()
            .unwrap()
            .readback_state
            == ReadbackState::WaitingProduced
        {
            match resources.frames[frame_idx].produced.completed() {
                Ok(false) => {
                    check_collectives_for_poll(
                        self.manifest.collectives.as_ref(),
                        &mut self.poison,
                        false,
                    )?;
                    return Ok(None);
                }
                Err(error) => {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
                Ok(true) => {}
            }
            let graph_index = resources.frames[frame_idx]
                .pending
                .as_ref()
                .unwrap()
                .graph_index;
            let copied = match enqueue_frame_readback(
                &self.manifest,
                &self.output_readbacks[graph_index],
                &resources.copy,
                resources.output_readback.as_ref(),
                &resources.park_mode,
                &resources.frames[frame_idx],
                frame_idx,
                false,
            ) {
                Ok(copied) => copied,
                Err(error) => {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            };
            resources.frames[frame_idx]
                .pending
                .as_mut()
                .unwrap()
                .readback_state = ReadbackState::WaitingTransferred;
            if copied {
                match resources.frames[frame_idx].transferred.completed() {
                    Ok(false) => {
                        check_collectives_for_poll(
                            self.manifest.collectives.as_ref(),
                            &mut self.poison,
                            false,
                        )?;
                        return Ok(None);
                    }
                    Err(error) => {
                        self.poison = Some(error.clone());
                        return Err(error);
                    }
                    Ok(true) => {}
                }
            }
        } else {
            match resources.frames[frame_idx].transferred.completed() {
                Ok(false) => {
                    check_collectives_for_poll(
                        self.manifest.collectives.as_ref(),
                        &mut self.poison,
                        false,
                    )?;
                    return Ok(None);
                }
                Err(error) => {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
                Ok(true) => {}
            }
        }
        check_collectives_for_poll(
            self.manifest.collectives.as_ref(),
            &mut self.poison,
            true,
        )?;
        if let Err(error) = self.manifest.check_async_transfers() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        // Copy declared output buffers out of the pinned readback buffer while
        // `frame.pending` still guards the slot after `frame.transferred` completes.
        let outputs = {
            let graph_readbacks =
                &self.output_readbacks[resources.frames[frame_idx].pending.as_ref().unwrap().graph_index];
            if graph_readbacks.is_empty() {
                Vec::new()
            } else {
                let host = resources
                    .output_readback
                    .as_ref()
                    .expect("validated output readback host buffer");
                let host_bytes = host.bytes();
                graph_readbacks
                    .iter()
                    .map(|item| BufferReadback {
                        buffer_name: item.buffer_name.clone(),
                        dtype: item.dtype,
                        shape: item.shape.clone(),
                        bytes: host_bytes[item.host_offset..item.host_offset + item.nbytes].to_vec(),
                    })
                    .collect()
            }
        };
        // Encode device-resident `VIDEO_NV12_U8` buffers on rank 0 while
        // `frame.pending` still guards the non-pipelined decode output storage.
        let video_outputs = {
            let graph_videos =
                &self.video_encodes[resources.frames[frame_idx].pending.as_ref().unwrap().graph_index];
            if graph_videos.is_empty() {
                Vec::new()
            } else {
                let nvenc = resources
                    .nvenc
                    .as_ref()
                    .expect("validated startup NVENC handle for video outputs");
                let mut encoded = Vec::with_capacity(graph_videos.len());
                for item in graph_videos {
                    let input = tinymp4::Nv12ClipInput {
                        device_ptr: item.device_address,
                        width: item.width,
                        height: item.height,
                        frame_count: item.frames as usize,
                        fps: item.fps,
                    };
                    // SAFETY: `frame.transferred` has completed on the non-pipelined decode
                    // graph, so `item.device_address` holds the complete NV12 sequence and
                    // `resources.copy` is idle.
                    let res = unsafe {
                        nvenc.encode_nv12_clip(
                            self.manifest.context as *mut std::ffi::c_void,
                            resources.copy.raw_handle(),
                            &input,
                            &tinymp4::H264EncodeConfig::default(),
                        )
                    };
                    encoded.push(handle_nvenc_encode_result(
                        &item.buffer_name,
                        res,
                        &mut self.poison,
                        &mut self.nvenc_undrained,
                    )?);
                }
                encoded
            }
        };
        let frame = &mut resources.frames[frame_idx];
        let pending = frame.pending.take().unwrap();
        if crate::engram::consumes(self.manifest.graphs[pending.graph_index].kind) {
            if let Some(engram) = &resources.engram {
                if let Err(error) = engram.finish(pending.fence.0) {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            }
        }
        if self.manifest.graphs[pending.graph_index].grammar_delivery {
            if let Some(gd) = &resources.grammar_delivery {
                if let Err(error) = gd.finish(pending.fence.0) {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            }
        }
        self.completed = pending.fence;
        let allow_audio_output_samples =
            self.manifest.allows_audio_output_samples(pending.graph_index);
        // SAFETY: The transfer event covers this frame's records. Its slot cannot
        // be submitted again until poll returns the decoded completion.
        let records = match decode_records_with_options(
            unsafe { frame.output.bytes() },
            pending.fence,
            self.manifest.request_capacity(),
            self.manifest.completion_fields(),
            allow_audio_output_samples,
        ) {
            Ok(records) => records,
            Err(error) => {
                self.poison = Some(error.clone());
                return Err(error);
            }
        };
        let logprobs = if pending.logprobs != 0 {
            // SAFETY: This frame's transfer event covers its sidecar; the source
            // and pinned destination remain owned until decoding completes.
            let readback = frame.logprobs.as_ref().unwrap();
            let fields = match readback {
                Readback::MappedHost { .. } => self.manifest.buffer("completion_logprobs")?.shape[3],
                Readback::DeviceCopy(_) => 2 + 2 * pending.logprob_width,
            };
            let bytes = unsafe { readback.bytes() };
            let nbytes = records.len() * self.manifest.completion_token_capacity * fields * size_of::<f32>();
            match decode_logprobs(
                &bytes[..nbytes],
                &records,
                self.manifest.max_top_logprobs()?,
                fields,
                pending.logprobs,
                &pending.logprob_token_ids,
            ) {
                Ok(values) => Some(values),
                Err(error) => {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            }
        } else {
            None
        };
        let prompt_logprobs = if pending.prompt_rows != 0 && !records.iter().any(|r| r.status == 3) {
            // SAFETY: The transfer event covers this frame; decoding precedes its release.
            let bytes = unsafe { frame.prompt_logprobs.as_ref().unwrap().bytes() };
            match decode_prompt_logprobs(bytes, pending.prompt_rows) {
                Ok(values) => Some(values),
                Err(error) => { self.poison = Some(error.clone()); return Err(error); }
            }
        } else { None };
        let elapsed_ns = match frame.produced.elapsed_ns(&frame.started) {
            Ok(value) => value,
            Err(error) => {
                self.poison = Some(error.clone());
                return Err(error);
            }
        };
        #[cfg(target_os = "linux")]
        if let Some(slot) = self.graph_duration_ns.get_mut(pending.graph_index) {
            self.last_completion_at = Some(Instant::now());
            *slot = update_duration_estimate(*slot, elapsed_ns);
        }
        let graph_desc = &self.manifest.graphs[pending.graph_index];
        let readiness_plan = Self::readiness_plan(&self.manifest, graph_desc);
        // SAFETY: The frame's transfer event completed before decoding its retained readback.
        let readiness_bytes = frame
            .readiness
            .as_ref()
            .map(|readback| unsafe { readback.bytes() });
        let (readiness, grammar_wait_ns) =
            match readiness_plan.decode(readiness_bytes, elapsed_ns) {
                Ok(values) => values,
                Err(error) => {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            };
        let speculative_survival = if !self.manifest.is_hub_spoke_compute_peer()
            && reads_speculative_survival(&self.manifest.graphs[pending.graph_index])
        {
            frame.survival.as_ref().map(|readback| {
                let mut rows = vec![vec![-1.0; self.manifest.completion_token_capacity - 1]; self.manifest.request_capacity()];
                // SAFETY: The completion transfer protects this frame's retained feedback bytes.
                for (row, bytes) in rows.iter_mut().zip(unsafe { readback.bytes() }.chunks_exact((self.manifest.completion_token_capacity - 1) * 4)) {
                    for (value, bytes) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                        *value = f32::from_ne_bytes(bytes.try_into().unwrap());
                    }
                }
                rows
            })
        } else { None };
        if let Some(rows) = &speculative_survival {
            if let Err(error) = validate_speculative_survival(rows, &records) {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        Ok(Some(FrameCompletion {
            fence: pending.fence,
            graph_index: pending.graph_index,
            timing: ExecutionTiming {
                readiness,
                grammar_wait_ns,
                gpu_ns: [
                    Some(elapsed_ns),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                wall_ns: pending
                    .dispatched
                    .elapsed()
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
                queued: pending.queued,
            },
            records,
            logprobs,
            prompt_logprobs,
            speculative_survival,
            outputs,
            video_outputs,
            proposal_confidence: if !self.manifest.is_hub_spoke_compute_peer()
                && self.manifest.graphs[pending.graph_index].confidence_width > 0
            {
                let mut confidence = vec![vec![0.0; self.manifest.completion_token_capacity - 1]; self.manifest.request_capacity()];
                let graph = &self.manifest.graphs[pending.graph_index];
                for (row, bytes) in confidence
                    .iter_mut()
                    .take(graph.batch_capacity)
                    // SAFETY: The transfer event follows the producing graph;
                    // this frame remains reserved while its sidecar is decoded.
                    .zip(unsafe { frame.confidence.as_ref().unwrap().bytes() }
                        .chunks_exact(4 * self.manifest.buffer("proposal_confidence")?.shape[2]))
                {
                    for (value, bytes) in row.iter_mut().take(graph.confidence_width).zip(bytes.chunks_exact(4)) {
                        *value = f32::from_ne_bytes(bytes.try_into().unwrap());
                    }
                }
                Some(confidence)
            } else {
                None
            },
        }))
    }

    fn readiness_plan(
        manifest: &ExecutionManifest,
        graph: &GraphDescriptor,
    ) -> ReadinessReadbackPlan {
        let engram_tables = manifest.engram.as_ref().map_or(0, |b| b.events.len());
        ReadinessReadbackPlan::for_graph(
            graph.kind,
            graph.grammar_delivery,
            engram_tables,
            manifest.grammar_delivery.is_some(),
            manifest
                .grammar_delivery
                .as_ref()
                .and_then(|b| b.controller.descriptor().readiness_interval),
        )
    }

    /// Synchronize model and copy streams (and any Engram queue) while no frames are in flight.
    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        if self.outstanding() != 0 || self.migration_in_flight() {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot synchronize streams while execution frames or KV migrations are outstanding",
            ));
        }
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        resources.model.synchronize().map_err(Error::drain)?;
        resources.copy.synchronize().map_err(Error::drain)?;
        if let Some(engram) = &resources.engram {
            engram.drain().map_err(Error::drain)?;
        }
        if let Some(gd) = &resources.grammar_delivery {
            gd.drain().map_err(Error::drain)?;
        }
        Ok(())
    }

    /// Deliver compact grammar bitmasks replicated from rank zero into this peer rank's
    /// active staging frame and release its readiness flag.
    pub(crate) fn deliver_grammar_masks(
        &self,
        fence: Fence,
        dma_rows: usize,
        used_compact_rows: usize,
        row_mask_index: &[i32],
        compact_masks: &[i32],
    ) -> Result<()> {
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let gd = resources.grammar_delivery.as_ref().ok_or_else(|| {
            Error::execution(
                ExecutionError::State,
                "received replicated grammar masks without Execution.grammar_delivery",
            )
        })?;
        gd.deliver_replicated(
            fence.0,
            dma_rows,
            used_compact_rows,
            row_mask_index,
            compact_masks,
        )
    }

    /// Upload validated byte slices into named persistent device buffers while the executor is idle.
    ///
    /// All buffer names, bounds, and dtype alignments are validated before any CUDA transfer
    /// begins. Transfers stream through a bounded pinned staging buffer on the copy stream and
    /// synchronize before returning so subsequent captured-graph launches observe updated data.
    pub fn upload_buffers(&mut self, uploads: &[Upload<'_>]) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if !self.startup_ready {
            return Err(Error::execution(
                ExecutionError::State,
                "startup tuning has not completed",
            ));
        }
        if self.outstanding() != 0 || self.migration_in_flight() {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot upload persistent buffers while execution frames or KV migrations are outstanding",
            ));
        }
        if has_active_persistent_worker(&self.manifest) {
            return Err(Error::admission(
                crate::AdmissionError::Conflict,
                "cannot upload persistent buffers while persistent worker is active",
            ));
        }
        let validated = validate_runtime_buffer_uploads(&self.manifest, uploads)?;
        if self.resources.is_none() {
            return Err(Error::execution(ExecutionError::Closed, "executor is closed"));
        }
        let total_bytes: usize = validated
            .iter()
            .fold(0usize, |acc, item| acc.saturating_add(item.bytes.len()));
        if total_bytes == 0 {
            return Ok(());
        }
        self.synchronize_idle()?;
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let staging_bytes = total_bytes.min(RUNTIME_BUFFER_TRANSFER_CHUNK_BYTES);
        let mut staging = resources.copy.host_buffer(staging_bytes)?;
        let transfer = (|| -> Result<()> {
            let mut staged_len = 0usize;
            let mut pending_copies: Vec<(usize, usize, usize)> = Vec::new();
            let flush = |staging: &PinnedHost,
                         pending_copies: &mut Vec<(usize, usize, usize)>,
                         staged_len: &mut usize|
             -> Result<()> {
                if pending_copies.is_empty() {
                    return Ok(());
                }
                for &(device_address, host_offset, nbytes) in pending_copies.iter() {
                    // SAFETY: `validate_runtime_buffer_uploads` verified every device range
                    // against `manifest.buffers`, and `staging` remains live and immutable until
                    // `resources.copy.synchronize()` finishes below.
                    unsafe {
                        resources
                            .copy
                            .upload(device_address, staging, host_offset, nbytes)?;
                    }
                }
                resources.copy.synchronize()?;
                pending_copies.clear();
                *staged_len = 0;
                Ok(())
            };
            for item in &validated {
                let mut pos = 0usize;
                while pos < item.bytes.len() {
                    if staged_len == staging_bytes {
                        flush(&staging, &mut pending_copies, &mut staged_len)?;
                    }
                    let take = (item.bytes.len() - pos).min(staging_bytes - staged_len);
                    staging.bytes_mut()[staged_len..staged_len + take]
                        .copy_from_slice(&item.bytes[pos..pos + take]);
                    pending_copies.push((item.device_address + pos, staged_len, take));
                    staged_len += take;
                    pos += take;
                }
            }
            flush(&staging, &mut pending_copies, &mut staged_len)
        })();
        if let Err(error) = transfer {
            self.poison = Some(error.clone());
            return Err(error);
        }
        Ok(())
    }

    /// Download a validated byte range from a named persistent device buffer while idle.
    pub fn read_buffer(&mut self, buffer: &str, offset: usize, nbytes: usize) -> Result<Vec<u8>> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if !self.startup_ready {
            return Err(Error::execution(
                ExecutionError::State,
                "startup tuning has not completed",
            ));
        }
        if self.outstanding() != 0 || self.migration_in_flight() {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot read persistent buffers while execution frames or KV migrations are outstanding",
            ));
        }
        if has_active_persistent_worker(&self.manifest) {
            return Err(Error::admission(
                crate::AdmissionError::Conflict,
                "cannot read persistent buffers while persistent worker is active",
            ));
        }
        let device_address = validate_runtime_buffer_read(&self.manifest, buffer, offset, nbytes)?;
        if self.resources.is_none() {
            return Err(Error::execution(ExecutionError::Closed, "executor is closed"));
        }
        if nbytes == 0 {
            return Ok(Vec::new());
        }
        self.synchronize_idle()?;
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let staging_bytes = nbytes.min(RUNTIME_BUFFER_TRANSFER_CHUNK_BYTES);
        let staging = resources.copy.host_buffer(staging_bytes)?;
        let mut out = vec![0u8; nbytes];
        let transfer = (|| -> Result<()> {
            let mut pos = 0usize;
            while pos < nbytes {
                let take = (nbytes - pos).min(staging_bytes);
                // SAFETY: `validate_runtime_buffer_read` verified `device_address..+nbytes`
                // against `manifest.buffers`, and `staging` is pinned and synchronized before read.
                unsafe {
                    resources
                        .copy
                        .download_raw(staging.address(), device_address + pos, take)?;
                }
                resources.copy.synchronize()?;
                out[pos..pos + take].copy_from_slice(&staging.bytes()[..take]);
                pos += take;
            }
            Ok(())
        })();
        if let Err(error) = transfer {
            self.poison = Some(error.clone());
            return Err(error);
        }
        Ok(out)
    }
    /// True when the rank's collective transport requests a between-frame sequence rollover.
    pub(crate) fn needs_collective_rollover(&self) -> bool {
        self.manifest
            .collectives
            .as_ref()
            .is_some_and(|collectives| collectives.needs_rollover())
    }

    /// Synchronize the local model stream while idle and stop/drain the collective proxy before
    /// any rank zeroes control or counter memory during sequence rollover.
    pub(crate) fn pause_collectives(&mut self) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if self.outstanding() != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot pause collectives while execution frames are outstanding",
            ));
        }
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        if let Err(error) = resources.model.synchronize() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        if let Some(collectives) = &self.manifest.collectives {
            if collectives.counters_region().is_none() {
                let error = Error::execution(
                    ExecutionError::State,
                    "RoCE collective rollover requires a nonzero device counters region",
                );
                self.poison = Some(error.clone());
                return Err(error);
            }
            if let Err(error) = collectives.pause_and_drain() {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        Ok(())
    }

    /// Zero device counters, synchronize the model stream, zero host control/flag memory, and
    /// restart the collective proxy worker after every rank has paused for sequence rollover.
    pub(crate) fn reset_collectives(&mut self) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if self.outstanding() != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot reset collectives while execution frames are outstanding",
            ));
        }
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        if let Some(collectives) = &self.manifest.collectives {
            let Some((addr, nbytes)) = collectives.counters_region() else {
                let error = Error::execution(
                    ExecutionError::State,
                    "RoCE collective rollover requires a nonzero device counters region",
                );
                self.poison = Some(error.clone());
                return Err(error);
            };
            // SAFETY: Every rank is globally paused with zero kernels and zero RDMA WRs in flight,
            // and `counters_region()` names the core's live device counters allocation.
            let memset_res = unsafe { resources.model.memset_d8_async(addr, 0, nbytes) }
                .and_then(|()| resources.model.synchronize());
            if let Err(error) = memset_res {
                self.poison = Some(error.clone());
                return Err(error);
            }
            if let Err(error) = collectives.reset_and_resume() {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        Ok(())
    }

    pub fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        if self.tuning_undrained {
            let error = self.poison.take().unwrap_or_else(|| {
                Error::execution(
                    ExecutionError::Drain,
                    "wake tuning graph left CUDA stream undrained",
                )
            });
            return self.abandon(error);
        }
        let resources = self.resources.take().unwrap();
        if let Some(engram) = &resources.engram {
            engram.cancel();
        }
        if let Some(gd) = &resources.grammar_delivery {
            gd.cancel();
        }
        let compute = resources.model.synchronize().map_err(Error::drain);
        let copy = resources.copy.synchronize().map_err(Error::drain);
        let engram = resources
            .engram
            .as_ref()
            .map_or(Ok(()), |e| e.drain())
            .map_err(Error::drain);
        let grammar = resources
            .grammar_delivery
            .as_ref()
            .map_or(Ok(()), |g| g.drain())
            .map_err(Error::drain);
        let migration = self
            .kv_migration
            .as_mut()
            .map_or(Ok(()), super::kv_migration::KvMigrationWorker::close)
            .map_err(Error::drain);
        let worker = self
            .manifest
            .persistent_workers
            .first()
            .and_then(|worker| worker.control.as_ref())
            .map_or(Ok(()), |control| control.stop())
            .map_err(Error::drain);
        let shutdown = finalize_shutdown(
            compute,
            copy,
            engram,
            grammar,
            worker.and(migration),
            self.nvenc_undrained,
            &mut self.poison,
            resources,
        );
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

fn enqueue_frame_readback(
    manifest: &ExecutionManifest,
    graph_readbacks: &[ResolvedOutputReadback],
    copy: &Stream,
    output_readback: Option<&PinnedHost>,
    park_mode: &ParkMode,
    frame: &Frame,
    index: usize,
    wait_produced: bool,
) -> Result<bool> {
    let pending = frame
        .pending
        .as_ref()
        .expect("enqueue_frame_readback requires a pending frame");
    let graph = &manifest.graphs[pending.graph_index];
    let address = manifest.buffer("completion_records")?.address + index * manifest.completion_bytes();
    let mut submitted_copy = false;
    if wait_produced {
        copy.wait(&frame.produced)?;
    }
    // SAFETY: The manifest bounds all completion/sidecar rows; `index` selects one
    // row in each retained allocation. When `wait_produced` is true, the copy stream waits
    // for `frame.produced`; otherwise the caller has already observed `frame.produced` complete.
    // Pinned destinations are not read or reused before `transferred` completes, and shutdown
    // drains both streams before releasing any owner.
    unsafe {
        let mut downloads = ReadbackCopyBatch::new();
        let mut submit_downloads = |dst: &[u64], src: &[u64], sizes: &[usize]| -> Result<()> {
            submitted_copy = true;
            for ((&destination, &source), &nbytes) in
                dst.iter().zip(src.iter()).zip(sizes.iter())
            {
                copy.download_raw(destination as usize, source as usize, nbytes)?;
            }
            Ok(())
        };
        downloads.push_readback(
            &frame.output,
            address,
            manifest.completion_bytes(),
            &mut submit_downloads,
        )?;
        if pending.prompt_rows != 0 {
            let b = manifest.buffer("prompt_logprobs")?;
            downloads.push_readback(
                frame.prompt_logprobs.as_ref().unwrap(),
                b.address + index * b.nbytes / 2,
                pending.prompt_rows * super::PROMPT_FIELDS * 4,
                &mut submit_downloads,
            )?;
        }
        if graph.confidence_width > 0 {
            let confidence = manifest.buffer("proposal_confidence")?;
            downloads.push_readback(
                frame.confidence.as_ref().unwrap(),
                confidence.address + index * confidence.nbytes / 2,
                confidence.nbytes / 2,
                &mut submit_downloads,
            )?;
        }
        if reads_speculative_survival(graph) {
            if let Some(readback) = &frame.survival {
                let buffer = manifest.buffer("completion_speculative_survival")?;
                downloads.push_readback(
                    readback,
                    buffer.address + index * buffer.nbytes / 2,
                    buffer.nbytes / 2,
                    &mut submit_downloads,
                )?;
            }
        }
        let readiness_plan = GraphExecutor::readiness_plan(manifest, graph);
        if readiness_plan.downloads_readiness() {
            if let Some(readback) = &frame.readiness {
                let buffer = manifest.buffer("readiness_timestamps")?;
                downloads.push_readback(
                    readback,
                    buffer.address + index * buffer.nbytes / 2,
                    buffer.nbytes / 2,
                    &mut submit_downloads,
                )?;
            }
        }
        if !graph_readbacks.is_empty() {
            let host = output_readback.ok_or_else(|| {
                Error::execution(
                    ExecutionError::State,
                    "output readback buffer is not allocated",
                )
            })?;
            let base = host.address() as u64;
            for item in graph_readbacks {
                downloads.push_and_flush(
                    base + item.host_offset as u64,
                    item.device_address,
                    item.nbytes,
                    &mut submit_downloads,
                )?;
            }
        }
        downloads.flush(&mut submit_downloads)?;
        if pending.logprobs != 0 {
            let b = manifest.buffer("completion_logprobs")?;
            let readback = frame.logprobs.as_ref().unwrap();
            if readback.device_copy_destination().is_some() {
                submitted_copy = true;
            }
            readback.enqueue_pitched_copy(
                copy,
                b.address + index * b.nbytes / 2,
                b.shape[3] * 4,
                (2 + 2 * pending.logprob_width) * 4,
                manifest.request_capacity() * manifest.completion_token_capacity,
            )?;
        }
    }
    if wait_produced || submitted_copy {
        copy.record(&frame.transferred)?;
    }
    if wait_produced {
        if let Some(wake) = park_mode.wake() {
            // SAFETY: Resources retain the mapped word until close drains both streams.
            unsafe { copy.write_value(wake.device, pending.fence.0 as u32) }?;
        }
    }
    Ok(submitted_copy)
}

fn handle_nvenc_encode_result(
    buffer_name: &str,
    result: tinymp4::Result<tinymp4::EncodedH264Clip>,
    poison: &mut Option<Error>,
    nvenc_undrained: &mut bool,
) -> Result<EncodedVideoOutput> {
    match result {
        Ok(clip) => Ok(EncodedVideoOutput {
            buffer_name: buffer_name.to_owned(),
            result: Ok(clip),
        }),
        Err(error) if !error.is_drained() => {
            let exec_err = Error::execution(
                ExecutionError::Completion,
                format!("NVENC video encode left stream undrained: {error}"),
            );
            *nvenc_undrained = true;
            *poison = Some(exec_err.clone());
            Err(exec_err)
        }
        Err(error) => Ok(EncodedVideoOutput {
            buffer_name: buffer_name.to_owned(),
            result: Err(error.to_string()),
        }),
    }
}

fn finalize_shutdown<R>(
    compute: Result<()>,
    copy: Result<()>,
    engram: Result<()>,
    grammar: Result<()>,
    worker: Result<()>,
    nvenc_undrained: bool,
    poison: &mut Option<Error>,
    resources: R,
) -> Shutdown {
    let drained = compute.is_ok()
        && copy.is_ok()
        && engram.is_ok()
        && grammar.is_ok()
        && worker.is_ok()
        && !nvenc_undrained;
    let error = compute
        .err()
        .or(copy.err())
        .or(engram.err())
        .or(grammar.err())
        .or(worker.err())
        .or_else(|| poison.take());
    if drained {
        drop(resources);
    } else {
        std::mem::forget(resources);
    }
    Shutdown { drained, error }
}

fn check_collectives_for_poll(
    collectives: Option<&CollectiveHandle>,
    poison: &mut Option<Error>,
    transferred: bool,
) -> Result<()> {
    let Some(collectives) = collectives else {
        return Ok(());
    };
    let result = if transferred {
        collectives.health()
    } else {
        collectives.check_running()
    };
    if let Err(error) = result {
        *poison = Some(error.clone());
        return Err(error);
    }
    Ok(())
}

impl Drop for GraphExecutor {
    fn drop(&mut self) {
        self.close();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ResolvedUpload {
    pub(super) host_offset: usize,
    pub(super) device_address: usize,
    pub(super) nbytes: usize,
}

fn coalesced_uploads(copies: impl Iterator<Item = ResolvedUpload>) -> impl Iterator<Item = ResolvedUpload> {
    let mut copies = copies.filter(|copy| copy.nbytes != 0).peekable();
    std::iter::from_fn(move || {
        let mut run = copies.next()?;
        while let Some(next) = copies.next_if(|next| {
            run.host_offset.checked_add(run.nbytes) == Some(next.host_offset)
                && run.device_address.checked_add(run.nbytes) == Some(next.device_address)
        }) {
            run.nbytes += next.nbytes;
        }
        Some(run)
    })
}

#[test]
fn queued_uploads_merge_only_contiguous_source_and_destination_ranges() {
    let span = |host_offset, device_address, nbytes| ResolvedUpload { host_offset, device_address, nbytes };
    let copies = [span(0, 64, 4), span(4, 68, 0), span(4, 68, 8), span(12, 100, 4),
                  span(24, 104, 4), span(28, 108, 2)];
    assert_eq!(coalesced_uploads(copies.into_iter()).collect::<Vec<_>>(),
               [span(0, 64, 12), span(12, 100, 4), span(24, 104, 6)]);
}

/// Borrowed descriptors are consumed synchronously; CUDA retains only frame bytes.
pub(super) struct ResolvedUploads<'uploads, 'bytes, 'storage> {
    uploads: &'uploads [Upload<'bytes>],
    bindings: &'storage [ResolvedUpload],
    frame_index: ResolvedUpload,
    submission_sequence: ResolvedUpload,
    pub(super) logprobs: u64,
    logprob_width: usize,
    pub(super) logprob_token_ids: Vec<Vec<u32>>,
}

impl ResolvedUploads<'_, '_, '_> {
    pub(super) fn stage(&self, frame: &mut [u8], index: i32, sequence: i64) {
        for (upload, binding) in self.uploads.iter().zip(self.bindings) {
            frame[binding.host_offset..binding.host_offset + binding.nbytes]
                .copy_from_slice(upload.bytes);
        }
        for (binding, bytes) in [
            (self.frame_index, index.to_le_bytes().as_slice()),
            (self.submission_sequence, sequence.to_le_bytes().as_slice()),
        ] {
            frame[binding.host_offset..binding.host_offset + binding.nbytes].copy_from_slice(bytes);
        }
    }

    pub(super) fn copies(&self) -> impl Iterator<Item = ResolvedUpload> + '_ {
        self.bindings
            .iter()
            .copied()
            .chain([self.frame_index, self.submission_sequence])
    }
}

/// Resolve one command against an already validated, immutable manifest.
/// Omitted inputs and disjoint partial uploads preserve resident device ranges.
/// Storage grows only to the fragment-count high-water; valid nonempty disjoint
/// fragments are bounded by input_frame_bytes. The executor reserves four uploads
/// per binding for physical request lanes before accepting any submissions.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn validate_uploads<'uploads, 'bytes, 'storage>(
    manifest: &ExecutionManifest,
    graph_index: usize,
    uploads: &'uploads [Upload<'bytes>],
    storage: &'storage mut Vec<ResolvedUpload>,
) -> Result<ResolvedUploads<'uploads, 'bytes, 'storage>> {
    validate_uploads_indexed(manifest, None, graph_index, uploads, storage)
}

fn validate_uploads_indexed<'uploads, 'bytes, 'storage>(
    manifest: &ExecutionManifest,
    index: Option<&GraphUploadIndex>,
    graph_index: usize,
    uploads: &'uploads [Upload<'bytes>],
    storage: &'storage mut Vec<ResolvedUpload>,
) -> Result<ResolvedUploads<'uploads, 'bytes, 'storage>> {
    storage.clear();
    let graph = manifest
        .graphs
        .get(graph_index)
        .ok_or_else(|| Error::execution(ExecutionError::Upload, "graph index out of range"))?;
    if graph.kind == GraphKind::ScoredPrefill && !manifest.is_hub_spoke_compute_peer() {
        let bytes = uploads.iter().filter(|upload| upload.buffer == "prompt_target_tokens")
            .map(|upload| upload.offset.saturating_add(upload.bytes.len())).max().unwrap_or(0);
        if bytes == 0 || bytes % 4 != 0 || bytes / 4 > graph.token_capacity {
            return Err("scored prefill requires one target per live prompt row".into());
        }
    }
    if uploads.len() > manifest.input_frame_bytes {
        return Err(Error::execution(
            ExecutionError::Upload,
            "upload count exceeds the nonempty input-fragment bound",
        ));
    }
    let (frame_index, submission_sequence) = if let Some(index) = index {
        (index.frame_index, index.submission_sequence)
    } else {
        let reserved = |name: &str| -> Result<ResolvedUpload> {
            let binding = graph
                .input_bindings
                .iter()
                .find(|binding| binding.buffer_name == name)
                .ok_or_else(|| {
                    Error::execution(
                        ExecutionError::Upload,
                        "graph lacks a reserved input binding",
                    )
                })?;
            let buffer = manifest.buffer(name)?;
            Ok(ResolvedUpload {
                host_offset: binding.host_offset,
                device_address: buffer.address,
                nbytes: buffer.nbytes,
            })
        };
        (reserved("frame_index")?, reserved("submission_sequence")?)
    };
    for upload in uploads {
        if ["frame_index", "submission_sequence"].contains(&upload.buffer) {
            return Err(Error::execution(
                ExecutionError::Upload,
                "reserved executor inputs cannot be overridden",
            ));
        }
        let spec = if let Some(index) = index {
            *index.bindings.get(upload.buffer).ok_or_else(|| {
                Error::execution(ExecutionError::Upload, "upload is not bound by this graph")
            })?
        } else {
            let binding = graph
                .input_bindings
                .iter()
                .find(|binding| binding.buffer_name == upload.buffer)
                .ok_or_else(|| {
                    Error::execution(ExecutionError::Upload, "upload is not bound by this graph")
                })?;
            let buffer = manifest.buffer(upload.buffer)?;
            BoundUploadSpec {
                host_offset: binding.host_offset,
                device_address: buffer.address,
                binding_nbytes: binding.nbytes,
                dtype_size: buffer.dtype.size(),
            }
        };
        if upload.bytes.is_empty()
            || upload.offset % spec.dtype_size != 0
            || upload.bytes.len() % spec.dtype_size != 0
            || upload
                .offset
                .checked_add(upload.bytes.len())
                .is_none_or(|end| end > spec.binding_nbytes)
        {
            return Err(Error::execution(
                ExecutionError::Upload,
                format!("unaligned or out-of-range upload: {}", upload.buffer),
            ));
        }
        let resolved = ResolvedUpload {
            host_offset: spec.host_offset + upload.offset,
            device_address: spec.device_address + upload.offset,
            nbytes: upload.bytes.len(),
        };
        // Manifest validation makes different buffers' host spans disjoint.
        if storage.iter().any(|prior| {
            prior.host_offset < resolved.host_offset + resolved.nbytes
                && resolved.host_offset < prior.host_offset + prior.nbytes
        }) {
            return Err(Error::execution(
                ExecutionError::Upload,
                "uploads overlap within one input buffer",
            ));
        }
        storage.push(resolved);
    }
    let mut logprobs = 0u64;
    if graph.kind.samples() {
        for upload in uploads.iter().filter(|u| u.buffer == "logprob_requested") {
            for (i, bytes) in upload.bytes.chunks_exact(size_of::<i32>()).enumerate() {
                if i32::from_ne_bytes(bytes.try_into().unwrap()) != 0 {
                    logprobs |= 1 << (upload.offset / size_of::<i32>() + i);
                }
            }
        }
    }
    let mut logprob_width = if logprobs != 0 {
        (manifest.buffer("completion_logprobs")?.shape[3] / 2 - 1).min(super::MAX_TOP_LOGPROBS)
    } else {
        0
    };
    let mut logprob_token_ids = Vec::new();
    if !manifest.is_hub_spoke_compute_peer()
        && graph.kind.samples()
        && manifest.logprob_token_id_capacity() != 0
    {
        let capacity = manifest.request_capacity();
        if !uploads.iter().any(|u| {
            u.buffer == "logprob_requested" && u.offset == 0 && u.bytes.len() == capacity * 4
        }) {
            return Err(
                "sampling requires all generation logprob gates on every submission".into(),
            );
        }
        let counts = uploads
            .iter()
            .find(|u| {
                u.buffer == "logprob_token_id_counts"
                    && u.offset == 0
                    && u.bytes.len() == capacity * 4
            })
            .ok_or("sampling requires all logprob token ID counts on every submission")?;
        for (slot, count) in counts.bytes.chunks_exact(4).enumerate() {
            let count = i32::from_ne_bytes(count.try_into().unwrap());
            if !(0..=super::MAX_LOGPROB_TOKEN_IDS as i32).contains(&count)
                || (count != 0 && logprobs & (1 << slot) == 0)
            {
                return Err("invalid logprob token ID count or request gate".into());
            }
            if count == 0 {
                continue;
            }
            if logprob_token_ids.is_empty() {
                logprob_token_ids.resize_with(capacity, Vec::new);
            }
            let start = slot * super::MAX_LOGPROB_TOKEN_IDS * 4;
            let len = count as usize * 4;
            let ids = uploads
                .iter()
                .find_map(|u| {
                    if u.buffer != "logprob_token_ids" || u.offset > start {
                        return None;
                    }
                    let rel = start - u.offset;
                    u.bytes.get(rel..rel.checked_add(len)?)
                })
                .ok_or("missing requested logprob token ID prefix")?;
            for id in ids.chunks_exact(4) {
                let id = i32::from_ne_bytes(id.try_into().unwrap());
                if id < 0 || logprob_token_ids[slot].contains(&(id as u32)) {
                    return Err("invalid or duplicate requested logprob token ID".into());
                }
                logprob_token_ids[slot].push(id as u32);
            }
            logprob_width = logprob_width.max(count as usize);
        }
    }
    Ok(ResolvedUploads {
        uploads,
        bindings: storage,
        frame_index,
        submission_sequence,
        logprobs,
        logprob_width,
        logprob_token_ids,
    })
}

#[cfg(test)]
pub(super) fn decode_records(
    bytes: &[u8],
    fence: Fence,
    capacity: usize,
    fields: usize,
) -> Result<CompletionRecords> {
    decode_records_with_options(bytes, fence, capacity, fields, false)
}

pub(super) fn decode_records_with_options(
    bytes: &[u8],
    fence: Fence,
    capacity: usize,
    fields: usize,
    allow_audio_output_samples: bool,
) -> Result<CompletionRecords> {
    if !(1..=REQUEST_LANES).contains(&capacity)
        || fields <= COMPLETION_METADATA_FIELDS
        || capacity.checked_mul(fields).and_then(|n| n.checked_mul(8)) != Some(bytes.len())
    {
        return Err(Error::execution(
            ExecutionError::Completion,
            "completion extent mismatch",
        ));
    }
    let mut records = CompletionRecords {
        records: Vec::with_capacity(capacity),
    };
    let token_count = fields - COMPLETION_METADATA_FIELDS;
    for row_bytes in bytes.chunks_exact(fields * 8) {
        let field = |index: usize| -> i64 {
            let start = index * 8;
            i64::from_le_bytes(row_bytes[start..start + 8].try_into().unwrap())
        };
        let mut tokens = Vec::with_capacity(token_count);
        for chunk in row_bytes[COMPLETION_METADATA_FIELDS * 8..].chunks_exact(8) {
            tokens.push(i64::from_le_bytes(chunk.try_into().unwrap()));
        }
        let record = CompletionRecord {
            generation: field(0),
            submission_sequence: field(1),
            consumed_tokens: field(2),
            generated_tokens: field(3),
            token_id: field(4),
            status: field(5),
            error_code: field(6),
            reserved: field(7),
            vector: Some(TokenVector {
                emitted_count: field(8),
                offered_drafts: field(9),
                accepted_drafts: field(10),
                copy_offered_mask: field(11),
                model_reserved: field(12),
                draft_cache_consumed: field(13),
                verification_width: field(15),
                tokens,
            }),
        };
        if record.status != 0 && field(14) != 0 {
            return Err(Error::execution(
                ExecutionError::Completion,
                "reserved vector completion field must be zero",
            ));
        }
        record.validate_vector()?;
        let invalid_reserved = if allow_audio_output_samples && matches!(record.status, 1 | 2) {
            record.reserved < 0
        } else {
            record.reserved != 0
        };
        if !(0..=3).contains(&record.status)
            || invalid_reserved
            || (record.status != 0
                && (record.generation <= 0
                    || record.submission_sequence != fence.0 as i64
                    || record.consumed_tokens < 0
                    || record.generated_tokens < 0
                    || record.token_id < -1
                    || (record.status != 3 && record.error_code != 0)))
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "invalid or stale device completion record",
            ));
        }
        records.records.push(record);
    }
    Ok(records)
}

pub(super) fn decode_logprobs(
    bytes: &[u8],
    records: &[CompletionRecord],
    k: usize,
    fields: usize,
    requested: u64,
    selections: &[Vec<u32>],
) -> Result<Vec<Vec<Option<TokenLogprobs>>>> {
    let token_capacity = records.first().and_then(|r| r.vector.as_ref()).map_or(DEFAULT_COMPLETION_TOKEN_CAPACITY, |v| v.tokens.len());
    if !(1..=super::MAX_TOP_LOGPROBS).contains(&k)
        || fields < 2 + 2 * k
        || fields > super::LOGPROB_FIELDS
        || fields % 2 != 0
        || bytes.len() != records.len() * token_capacity * fields * size_of::<i32>()
    {
        return Err(Error::execution(
            ExecutionError::Completion,
            "generation logprob frame extent mismatch",
        ));
    }
    let mut result: Vec<Vec<Option<TokenLogprobs>>> = (0..records.len())
        .map(|_| vec![None; token_capacity])
        .collect();
    for (slot, record) in records
        .iter()
        .enumerate()
        .filter(|(slot, r)| matches!(r.status, 1 | 2) && requested & (1 << slot) != 0)
    {
        let count = record
            .vector.as_ref()
            .map_or(usize::from(record.token_id >= 0), |v| {
                v.emitted_count as usize
            });
        if count > token_capacity {
            return Err("generation logprob emitted count exceeds the frame".into());
        }
        for position in 0..count {
            let start = (slot * token_capacity + position) * fields * size_of::<i32>();
            let int = |at: usize| {
                let offset = start + at * size_of::<i32>();
                i32::from_ne_bytes(bytes[offset..offset + size_of::<i32>()].try_into().unwrap())
            };
            let float = |at| f32::from_bits(int(at) as u32);
            let expected = record
                .vector.as_ref()
                .map_or(record.token_id, |v| v.tokens[position]);
            if int(0) < 0 || i64::from(int(0)) != expected || float(1).is_nan() {
                return Err("generated token is missing its raw logprob record".into());
            }
            let ids = selections.get(slot).map_or(&[][..], Vec::as_slice);
            let count = if ids.is_empty() { k } else { ids.len() };
            if count > super::MAX_LOGPROB_TOKEN_IDS || 2 + 2 * count > fields {
                return Err("generation logprob selection exceeds the copied width".into());
            }
            let mut value = TokenLogprobs {
                token: int(0) as u32,
                logprob: float(1),
                top: Vec::with_capacity(count + usize::from(!ids.is_empty())),
            };
            for i in 0..count {
                let id = int(super::LOGPROB_PAIR_FIELDS * (1 + i));
                if id < 0 && ids.is_empty() {
                    break;
                }
                if id < 0 || (!ids.is_empty() && id as u32 != ids[i]) {
                    return Err(
                        "generation logprob ID does not match the requested selection".into(),
                    );
                }
                let lp = float(super::LOGPROB_PAIR_FIELDS * (1 + i) + 1);
                if lp.is_nan() {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "invalid generation logprob alternative",
                    ));
                }
                if ids.is_empty() && i > 0 {
                    let (previous, p) = value.top[i - 1];
                    if lp > p || (lp == p && id as u32 <= previous) {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "generation logprob alternatives are not ordered",
                        ));
                    }
                }
                value.top.push((id as u32, lp));
            }
            if !ids.is_empty() && !ids.contains(&value.token) {
                value.top.push((value.token, value.logprob));
            }
            result[slot][position] = Some(value);
        }
    }
    Ok(result)
}

pub(super) fn decode_prompt_logprobs(bytes: &[u8], rows: usize) -> Result<Vec<Option<PromptLogprobs>>> {
    let fields = super::PROMPT_FIELDS;
    if bytes.len() < rows * fields * 4 {
        return Err("prompt logprob frame extent mismatch".into());
    }
    bytes[..rows * fields * 4].chunks_exact(fields * 4).map(|row| {
        let int = |i: usize| i32::from_ne_bytes(row[i * 4..(i + 1) * 4].try_into().unwrap());
        let float = |i: usize| f32::from_bits(int(i) as u32);
        if int(0) == -1 {
            if int(2) != 0 || !float(1).is_nan() {
                return Err("invalid prompt logprob guard".into());
            }
            return Ok(None);
        }
        if int(0) < 0 || int(2) <= 0 || float(1).is_nan() || float(1) > 0. {
            return Err("invalid prompt logprob result".into());
        }
        let mut value = TokenLogprobs {
            token: int(0) as u32, logprob: float(1),
            top: Vec::with_capacity(super::MAX_TOP_LOGPROBS),
        };
        for i in 0..super::MAX_TOP_LOGPROBS {
            let token = int(3 + 2 * i);
            if token == -1 {
                break;
            }
            let lp = float(4 + 2 * i);
            if token < 0 || lp.is_nan() || lp > 0. {
                return Err("invalid prompt alternative".into());
            }
            if i > 0 {
                let (previous, previous_lp) = value.top[i - 1];
                if lp > previous_lp || (lp == previous_lp && token as u32 <= previous) {
                    return Err("prompt alternatives are not ordered".into());
                }
            }
            value.top.push((token as u32, lp));
        }
        Ok(Some(PromptLogprobs { value, rank: int(2) as u32 }))
    }).collect()
}

#[cfg(test)]
mod input_copy_tests {
    use super::*;

    #[test]
    fn input_batches_preserve_every_partial_range_across_both_driver_limits() {
        let host = 0x10000;
        let mut copies = vec![ResolvedUpload {
            host_offset: 128, device_address: 0x20000000, nbytes: BATCH_BYTES + 16,
        }];
        copies.extend((0..BATCH_ENTRIES + 3).map(|i| ResolvedUpload {
            host_offset: BATCH_BYTES + 1024 + i * 8,
            device_address: 0x40000000 + i * 16,
            nbytes: 8,
        }));
        let mut batches = InputCopyBatches::new(4);
        let mut recorded = Vec::new();
        batches.submit(host, copies.iter().copied(), |dst, src, sizes| {
            assert!(sizes.len() <= BATCH_ENTRIES);
            assert!(sizes.iter().sum::<usize>() <= BATCH_BYTES);
            assert!(sizes.iter().all(|&size| size > 0));
            recorded.extend(dst.iter().zip(src).zip(sizes).map(|((&d, &s), &n)| (d, s, n)));
            Ok(())
        }).unwrap();
        let mut actual = recorded.into_iter();
        for copy in copies {
            let mut offset = 0;
            while offset < copy.nbytes {
                let (dst, src, nbytes) = actual.next().unwrap();
                assert_eq!(dst, (copy.device_address + offset) as u64);
                assert_eq!(src, (host + copy.host_offset + offset) as u64);
                assert!(nbytes <= copy.nbytes - offset);
                offset += nbytes;
            }
        }
        assert!(actual.next().is_none());
        assert!(batches.sizes.is_empty());
    }

    #[test]
    fn failed_batch_stops_submission_and_does_not_retain_descriptors_for_reuse() {
        let mut batches = InputCopyBatches::new(4);
        let copy = ResolvedUpload { host_offset: 16, device_address: 4096, nbytes: BATCH_BYTES + 8 };
        let mut calls = 0;
        assert!(batches.submit(8192, std::iter::once(copy), |_, _, _| {
            calls += 1;
            Err("copy failed".into())
        }).is_err());
        assert_eq!(calls, 1);
        batches.submit(8192, std::iter::once(ResolvedUpload { nbytes: 8, ..copy }), |dst, src, sizes| {
            assert_eq!(dst, &[4096]);
            assert_eq!(src, &[8208]);
            assert_eq!(sizes, &[8]);
            Ok(())
        }).unwrap();
        batches.submit(8192, std::iter::empty(), |_, _, _| panic!("empty input must not enqueue")).unwrap();
    }

    #[test]
    fn readback_copy_batch_coalesces_steady_telemetry_and_splits_oversized_copies() {
        let collect_calls = |ops: &[(u64, u64, usize)]| -> Vec<Vec<(u64, u64, usize)>> {
            let mut batch = ReadbackCopyBatch::new();
            let mut calls: Vec<Vec<(u64, u64, usize)>> = Vec::new();
            let mut record = |dst: &[u64], src: &[u64], sizes: &[usize]| -> Result<()> {
                assert!(!sizes.is_empty());
                assert!(sizes.iter().all(|&s| s > 0));
                assert!(sizes.iter().sum::<usize>() <= BATCH_BYTES);
                calls.push(
                    dst.iter()
                        .zip(src)
                        .zip(sizes)
                        .map(|((&d, &s), &n)| (d, s, n))
                        .collect(),
                );
                Ok(())
            };
            for &(d, s, n) in ops {
                batch.push_and_flush(d, s, n, &mut record).unwrap();
            }
            batch.flush(&mut record).unwrap();
            // Flushing an already-empty batch must be a no-op.
            batch.flush(&mut record).unwrap();
            calls
        };

        // Steady-state decode telemetry readbacks coalesce into one batch call.
        let steady = collect_calls(&[
            (0x1000, 0xA000, 2816),
            (0x2000, 0xB000, 0), // zero-byte skipped
            (0x3000, 0xC000, 320),
            (0x4000, 0xD000, 48),
        ]);
        assert_eq!(steady.len(), 1);
        assert_eq!(
            steady[0],
            vec![
                (0x1000, 0xA000, 2816),
                (0x3000, 0xC000, 320),
                (0x4000, 0xD000, 48),
            ]
        );

        // Oversized readback (> BATCH_BYTES) splits cleanly across driver limits preserving all ranges.
        let big = BATCH_BYTES + 1024;
        let split = collect_calls(&[
            (0x1000, 0xA000, 2816),
            (0x10_0000, 0x20_0000, big),
        ]);
        assert_eq!(split.len(), 2);
        let flattened: Vec<(u64, u64, usize)> = split.into_iter().flatten().collect();
        assert_eq!(flattened[0], (0x1000, 0xA000, 2816));
        let mut cursor = 0usize;
        for &(d, s, n) in &flattened[1..] {
            assert_eq!(d, 0x10_0000 + cursor as u64);
            assert_eq!(s, 0x20_0000 + cursor as u64);
            cursor += n;
        }
        assert_eq!(cursor, big);
    }

    #[test]
    fn direct_input_htod_coalesces_only_adjacent_host_and_device_spans() {
        let mut batches = InputCopyBatches::new(4);
        let copies = [
            // Contiguous with the 3rd item on both host and device (arriving out of order).
            ResolvedUpload { host_offset: 32, device_address: 0x2010, nbytes: 16 },
            // Zero-length entry must be dropped without affecting adjacency.
            ResolvedUpload { host_offset: 32, device_address: 0x2010, nbytes: 0 },
            // Separate buffer with a device gap (omitted range must stay untouched).
            ResolvedUpload { host_offset: 64, device_address: 0x3000, nbytes: 8 },
            // Immediately precedes item 0 on both host (16..32) and device (0x2000..0x2010).
            ResolvedUpload { host_offset: 16, device_address: 0x2000, nbytes: 16 },
            // Adjacent on device (0x3008) to item 2, but has a host gap (80 != 72): must NOT merge.
            ResolvedUpload { host_offset: 80, device_address: 0x3008, nbytes: 8 },
            // Adjacent on host (48) to merged item 0+3, but has a device gap (0x2040 != 0x2020): must NOT merge.
            ResolvedUpload { host_offset: 48, device_address: 0x2040, nbytes: 12 },
        ];
        let mut emitted = Vec::new();
        batches
            .submit_direct(copies.iter().copied(), |copy| {
                emitted.push(copy);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            emitted,
            vec![
                ResolvedUpload { host_offset: 16, device_address: 0x2000, nbytes: 32 },
                ResolvedUpload { host_offset: 48, device_address: 0x2040, nbytes: 12 },
                ResolvedUpload { host_offset: 64, device_address: 0x3000, nbytes: 8 },
                ResolvedUpload { host_offset: 80, device_address: 0x3008, nbytes: 8 },
            ]
        );
        assert!(batches.coalesced.is_empty());

        // Empty copies emit nothing.
        batches
            .submit_direct(std::iter::empty(), |_| panic!("empty input must not enqueue"))
            .unwrap();

        // Failure clears coalesced scratch so subsequent calls see no stale entries.
        let mut calls = 0;
        assert!(
            batches
                .submit_direct(copies.iter().copied(), |_| {
                    calls += 1;
                    Err("upload failed".into())
                })
                .is_err()
        );
        assert_eq!(calls, 1);
        assert!(batches.coalesced.is_empty());
    }

    #[test]
    fn graph_upload_index_matches_unindexed_validation() {
        let manifest = super::super::tests::manifest();
        let index = GraphUploadIndex::build(&manifest).unwrap();
        let data = 42i64.to_le_bytes();
        let uploads = [Upload {
            buffer: "tokens",
            offset: 8,
            bytes: &data,
        }];
        let mut unindexed_storage = Vec::new();
        let mut indexed_storage = Vec::new();
        let unindexed =
            validate_uploads(&manifest, 0, &uploads, &mut unindexed_storage).unwrap();
        let indexed = validate_uploads_indexed(
            &manifest,
            index.get(0),
            0,
            &uploads,
            &mut indexed_storage,
        )
        .unwrap();
        assert_eq!(
            unindexed.copies().collect::<Vec<_>>(),
            indexed.copies().collect::<Vec<_>>()
        );

        // Reserved, unbound, and misaligned errors must match identically.
        for bad in [
            Upload { buffer: "frame_index", offset: 0, bytes: &[0; 4] },
            Upload { buffer: "unknown", offset: 0, bytes: &[0; 8] },
            Upload { buffer: "tokens", offset: 4, bytes: &data },
        ] {
            let slice = [bad];
            let err_plain = validate_uploads(&manifest, 0, &slice, &mut unindexed_storage)
                .err()
                .unwrap();
            let err_idx = validate_uploads_indexed(
                &manifest,
                index.get(0),
                0,
                &slice,
                &mut indexed_storage,
            )
            .err()
            .unwrap();
            assert_eq!(err_plain.to_string(), err_idx.to_string());
        }
    }
}

#[cfg(all(test, feature = "runtime-core"))]
mod confidence_tests {
    use super::*;
    use crate::runtime_core::driver::{CopyEndpoint, CopyParams, Driver};

    #[test]
    #[ignore = "requires a CUDA device selected through CUDA_VISIBLE_DEVICES"]
    fn mapped_and_device_confidence_survive_repeated_graph_replay() {
        const BYTES: usize = 160;
        let driver = Driver::load().unwrap();
        let mut context = std::ptr::null_mut();
        let (mut source, mut device_output) = (0, 0);
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, 0, device),
                )
                .unwrap();
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut source, BYTES))
                .unwrap();
            driver
                .check(
                    "cuMemAlloc_v2",
                    (driver.allocate)(&mut device_output, BYTES),
                )
                .unwrap();
        }
        {
            let model = Stream::open(context as usize, 0).unwrap();
            let copy = Stream::open(context as usize, 0).unwrap();
            let mapped = model.mapped_host_buffer(BYTES).unwrap();
            let mapped_address = model.mapped_address(&mapped).unwrap();
            let mut input = model.host_buffer(BYTES).unwrap();
            for address in [mapped_address, device_output as usize] {
                let confidence = Readback::new(&model, address, BYTES).unwrap();
                assert_eq!(
                    matches!(confidence, Readback::MappedHost { .. }),
                    address == mapped_address
                );
                let mut graph = std::ptr::null_mut();
                let mut executable = std::ptr::null_mut();
                unsafe {
                    driver
                        .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                        .unwrap();
                    let endpoint = |address| CopyEndpoint {
                        memory_type: 2,
                        device: address,
                        pitch: BYTES,
                        height: 1,
                        ..CopyEndpoint::default()
                    };
                    let params = CopyParams {
                        source: endpoint(source),
                        destination: endpoint(address as u64),
                        width: BYTES,
                        height: 1,
                        depth: 1,
                    };
                    let mut node = std::ptr::null_mut();
                    driver
                        .check(
                            "cuGraphAddMemcpyNode",
                            (driver.graph_copy)(
                                &mut node,
                                graph,
                                std::ptr::null(),
                                0,
                                &params,
                                context,
                            ),
                        )
                        .unwrap();
                    driver
                        .check(
                            "cuGraphInstantiateWithFlags",
                            (driver.graph_instantiate)(&mut executable, graph, 0),
                        )
                        .unwrap();
                }
                let produced = model.event().unwrap();
                let transferred = copy.event().unwrap();
                for generation in 1..=16 {
                    let values: Vec<u8> = (0..BYTES / 4)
                        .flat_map(|i| ((generation * 100 + i) as f32).to_ne_bytes())
                        .collect();
                    input.bytes_mut().copy_from_slice(&values);
                    unsafe {
                        model.upload(source as usize, &input, 0, BYTES).unwrap();
                    }
                    model.launch(executable as usize).unwrap();
                    model.record(&produced).unwrap();
                    copy.wait(&produced).unwrap();
                    unsafe {
                        let mut downloads = ReadbackCopyBatch::new();
                        let mut submit_downloads = |dst: &[u64], src: &[u64], sizes: &[usize]| {
                            copy.copy_batch(dst, src, sizes)
                        };
                        downloads
                            .push_readback(&confidence, address, BYTES, &mut submit_downloads)
                            .unwrap();
                        downloads.flush(&mut submit_downloads).unwrap();
                    }
                    copy.record(&transferred).unwrap();
                    while !transferred.completed().unwrap() {
                        std::thread::yield_now();
                    }
                    // The transfer fence covers the mapped graph output as well
                    // as the copied device output before either is read or reused.
                    assert_eq!(unsafe { confidence.bytes() }, values);
                }
                copy.synchronize().unwrap();
                model.synchronize().unwrap();
                unsafe {
                    driver
                        .check(
                            "cuGraphExecDestroy",
                            (driver.executable_destroy)(executable),
                        )
                        .unwrap();
                    driver
                        .check("cuGraphDestroy", (driver.graph_destroy)(graph))
                        .unwrap();
                }
            }
        }
        unsafe {
            driver.check("cuMemFree_v2", (driver.free)(source)).unwrap();
            driver
                .check("cuMemFree_v2", (driver.free)(device_output))
                .unwrap();
            driver
                .check("cuCtxDestroy_v2", (driver.context_destroy)(context))
                .unwrap();
        }
    }

    #[test]
    fn duration_estimate_adapts_faster_downward_than_upward() {
        assert_eq!(update_duration_estimate(0, 0), 0);
        assert_eq!(update_duration_estimate(0, 10_000), 10_000);
        assert_eq!(update_duration_estimate(10_000, 0), 10_000);
        // Shorter observation moves halfway down immediately.
        assert_eq!(update_duration_estimate(10_000, 6_000), 8_000);
        // Longer observation moves one quarter upward.
        assert_eq!(update_duration_estimate(10_000, 14_000), 11_000);
    }

    #[test]
    fn wddm_offload_policy_defers_readbacks_and_serializes_when_queued_upload_absent() {
        assert_eq!(
            wddm_offload_policy(false, 1, false),
            WddmOffloadPolicy {
                use_queued_sm_uploads: false,
                defer_readback: false,
                serialize_offload_frames: false,
            }
        );
        assert_eq!(
            wddm_offload_policy(true, 0, true),
            WddmOffloadPolicy {
                use_queued_sm_uploads: false,
                defer_readback: false,
                serialize_offload_frames: false,
            }
        );
        assert_eq!(
            wddm_offload_policy(true, 1, false),
            WddmOffloadPolicy {
                use_queued_sm_uploads: false,
                defer_readback: true,
                serialize_offload_frames: true,
            }
        );
        assert_eq!(
            wddm_offload_policy(true, 1, true),
            WddmOffloadPolicy {
                use_queued_sm_uploads: true,
                defer_readback: true,
                serialize_offload_frames: false,
            }
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn handoff_sleep_is_predictive_only_even_with_a_warm_duration() {
        let pending = Pending {
            logprobs: 0, logprob_width: 0, logprob_token_ids: vec![], prompt_rows: 0,
            fence: Fence(2), graph_index: 0, blocks_following: false,
            dispatched: Instant::now(), queued: true,
            readback_state: ReadbackState::WaitingTransferred,
        };
        let predictive = ParkMode::Predictive {
            #[cfg(target_arch = "aarch64")]
            wfe_wake: None,
        };
        for duration in [0, 120_000_000] {
            assert_eq!(ParkMode::Spin.predicted_wait(&[duration], &pending, None), ParkAction::Land);
            assert!(matches!(predictive.predicted_wait(&[duration], &pending, None), ParkAction::Sleep(_)));
        }
    }

    #[test]
    fn predictive_park_cruises_lands_and_bounds_overshoot_on_integrated_socs() {
        // Unmeasured integrated SoC frame sleeps in bounded steps rather than burning shared power.
        assert_eq!(
            decide_park(0, 0),
            ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US))
        );
        // Sub-landing frame enters the low-latency landing wait immediately.
        assert_eq!(decide_park(0, 500), ParkAction::Land);
        // 120 ms frame sleeps in 500 us chunks until 600 us before predicted completion, then lands.
        assert_eq!(
            decide_park(0, 120_000),
            ParkAction::Sleep(std::time::Duration::from_micros(PARK_MAX_SLEEP_US))
        );
        assert_eq!(
            decide_park(119_250, 120_000),
            ParkAction::Sleep(std::time::Duration::from_micros(150))
        );
        assert_eq!(decide_park(119_350, 120_000), ParkAction::Land);
        assert_eq!(decide_park(120_500, 120_000), ParkAction::Land);
        // Overshoot past expected + PARK_OVERSHOOT_CAP_US falls back to bounded sleep.
        assert_eq!(
            decide_park(121_001, 120_000),
            ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US))
        );
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn host_wait_observes_immediate_cross_thread_and_bounded_timeout_transitions() {
        use std::sync::{
            Arc,
            atomic::{AtomicU32, AtomicU64, Ordering},
        };
        use std::time::Duration;

        let word32 = Arc::new(AtomicU32::new(7));
        assert!(host_wait::wait_u32_change(&word32, 6, 50));
        let started = Instant::now();
        assert!(!host_wait::wait_u32_change(&word32, 7, 25));
        assert!(started.elapsed() < Duration::from_millis(50));

        let word64 = Arc::new(AtomicU64::new(1));
        assert!(host_wait::wait_u64_change(&word64, 0, 50));
        assert!(!host_wait::wait_u64_change(&word64, 1, 10));
        let producer = word64.clone();
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_micros(200));
            producer.store(2, Ordering::Release);
        });
        let wait_start = Instant::now();
        while !host_wait::wait_u64_change(&word64, 1, 50) {
            assert!(wait_start.elapsed() < Duration::from_secs(1), "u64 wake timed out");
        }
        assert_eq!(word64.load(Ordering::Acquire), 2);
        writer.join().unwrap();
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn host_wait_mode_selection_prefers_waitpkg_then_mwaitx_then_pause() {
        use host_wait::{WaitMode, mode_has_hw_wait, select_wait_mode};
        assert_eq!(select_wait_mode(false, true, true), WaitMode::Waitpkg);
        assert_eq!(select_wait_mode(false, false, true), WaitMode::Mwaitx);
        assert_eq!(select_wait_mode(false, false, false), WaitMode::Pause);
        // Under a hypervisor guest (CPUID.1:ECX[31] == 1), always fall back to Pause.
        assert_eq!(select_wait_mode(true, true, true), WaitMode::Pause);
        assert_eq!(select_wait_mode(true, true, false), WaitMode::Pause);
        assert_eq!(select_wait_mode(true, false, true), WaitMode::Pause);
        // Only hardware WAITPKG / MWAITX activate hardware waits; Pause stays on spin/yield backoff.
        assert!(mode_has_hw_wait(WaitMode::Waitpkg));
        assert!(mode_has_hw_wait(WaitMode::Mwaitx));
        assert!(!mode_has_hw_wait(WaitMode::Pause));
        assert!(!mode_has_hw_wait(select_wait_mode(true, true, true)));
        assert!(!mode_has_hw_wait(select_wait_mode(false, false, false)));
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn waitpkg_requires_monitor_mitg_no_and_bare_metal() {
        use host_wait::waitpkg_supported;

        const WAITPKG: u32 = 1 << 5;
        const MONITOR_MITG_NO: u32 = 1 << 7;

        assert!(waitpkg_supported(false, 7, 2, WAITPKG, MONITOR_MITG_NO));
        assert!(waitpkg_supported(false, 0x20, 3, WAITPKG, MONITOR_MITG_NO));
        // Missing MONITOR_MITG_NO (for example Sapphire/Emerald Rapids affected by overflow/IGN_UMONITOR).
        assert!(!waitpkg_supported(false, 7, 2, WAITPKG, 0));
        // Leaf 7 sub-leaf 2 not enumerated.
        assert!(!waitpkg_supported(false, 7, 1, WAITPKG, MONITOR_MITG_NO));
        assert!(!waitpkg_supported(false, 7, 0, WAITPKG, MONITOR_MITG_NO));
        // Missing WAITPKG bit, leaf 7, or running under a hypervisor.
        assert!(!waitpkg_supported(false, 7, 2, 0, MONITOR_MITG_NO));
        assert!(!waitpkg_supported(false, 6, 2, WAITPKG, MONITOR_MITG_NO));
        assert!(!waitpkg_supported(true, 7, 2, WAITPKG, MONITOR_MITG_NO));
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn waitpkg_circuit_breaker_trips_on_missed_store_wakes_and_leaves_mwaitx_untouched() {
        use host_wait::{
            ThreadBreakerWindows, UmwaitOutcome, UmwaitTripReason, WaitMode,
            WaitpkgCircuitBreaker, effective_mode,
        };

        let breaker = WaitpkgCircuitBreaker::new();
        let mut windows = ThreadBreakerWindows::new();
        assert!(!breaker.is_tripped());

        // Healthy early store wakes, idle timeouts, pre-wait changes, and sub-5 us waits never trip.
        // Run an exact multiple of MISSED_WAKE_WINDOW (16) so the next phase starts on a fresh window.
        for _ in 0..96 {
            assert_eq!(
                breaker.observe(&mut windows, UmwaitOutcome::Exited, true, 25, 2_000, 2_000),
                None
            );
            assert_eq!(
                breaker.observe(
                    &mut windows,
                    UmwaitOutcome::OsLimitReached,
                    false,
                    25,
                    50_000,
                    2_000
                ),
                None
            );
            assert_eq!(
                breaker.observe(
                    &mut windows,
                    UmwaitOutcome::ChangedBeforeWait,
                    true,
                    25,
                    0,
                    2_000
                ),
                None
            );
            assert_eq!(
                breaker.observe(
                    &mut windows,
                    UmwaitOutcome::OsLimitReached,
                    true,
                    4,
                    8_000,
                    2_000
                ),
                None
            );
            assert_eq!(
                breaker.observe(&mut windows, UmwaitOutcome::Exited, true, 4, 8_000, 2_000),
                None
            );
        }
        assert!(!breaker.is_tripped());

        // Boundary exit jitter below threshold (11/16 across multiple windows) resets cleanly.
        for _ in 0..3 {
            for _ in 0..11 {
                assert_eq!(
                    breaker.observe(
                        &mut windows,
                        UmwaitOutcome::OsLimitReached,
                        true,
                        25,
                        50_000,
                        2_000
                    ),
                    None
                );
            }
            for _ in 0..5 {
                assert_eq!(
                    breaker.observe(&mut windows, UmwaitOutcome::Exited, true, 25, 2_000, 2_000),
                    None
                );
            }
        }
        assert!(!breaker.is_tripped());

        // Twelve OS-limit missed store wakes within one 16-sample window trip the breaker once.
        for _ in 0..11 {
            assert_eq!(
                breaker.observe(
                    &mut windows,
                    UmwaitOutcome::OsLimitReached,
                    true,
                    25,
                    50_000,
                    2_000
                ),
                None
            );
            assert!(!breaker.is_tripped());
        }
        assert_eq!(
            breaker.observe(
                &mut windows,
                UmwaitOutcome::OsLimitReached,
                true,
                25,
                50_000,
                2_000
            ),
            Some(UmwaitTripReason::MissedStoreWake {
                missed: 12,
                samples: 12,
            })
        );
        assert!(breaker.is_tripped());
        assert_eq!(
            breaker.observe(
                &mut windows,
                UmwaitOutcome::OsLimitReached,
                true,
                25,
                50_000,
                2_000
            ),
            None
        );

        // Caller EDX:EAX deadline expiry leaves CF == 0 (Exited) when the OS cap is longer than
        // limit_us. Twelve 5 us waits reaching elapsed_tsc >= 10_000 with a changed word must trip,
        // while a genuine early store wake (elapsed_tsc < 10_000) stays healthy.
        let deadline_breaker = WaitpkgCircuitBreaker::new();
        let mut deadline_windows = ThreadBreakerWindows::new();
        for _ in 0..16 {
            assert_eq!(
                deadline_breaker.observe(
                    &mut deadline_windows,
                    UmwaitOutcome::Exited,
                    true,
                    5,
                    2_000,
                    2_000
                ),
                None
            );
        }
        assert!(!deadline_breaker.is_tripped());
        for _ in 0..11 {
            assert_eq!(
                deadline_breaker.observe(
                    &mut deadline_windows,
                    UmwaitOutcome::Exited,
                    true,
                    5,
                    10_000,
                    2_000
                ),
                None
            );
            assert!(!deadline_breaker.is_tripped());
        }
        assert_eq!(
            deadline_breaker.observe(
                &mut deadline_windows,
                UmwaitOutcome::Exited,
                true,
                5,
                10_000,
                2_000
            ),
            Some(UmwaitTripReason::MissedStoreWake {
                missed: 12,
                samples: 12,
            })
        );
        assert!(deadline_breaker.is_tripped());

        // Tripping disables Waitpkg while leaving Mwaitx and Pause untouched.
        assert_eq!(effective_mode(WaitMode::Waitpkg, false), WaitMode::Waitpkg);
        assert_eq!(effective_mode(WaitMode::Waitpkg, true), WaitMode::Pause);
        assert_eq!(effective_mode(WaitMode::Mwaitx, true), WaitMode::Mwaitx);
        assert_eq!(effective_mode(WaitMode::Pause, true), WaitMode::Pause);
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn waitpkg_circuit_breaker_trips_on_immediate_spurious_exits_and_reports_once_concurrently() {
        use host_wait::{
            ThreadBreakerWindows, UmwaitOutcome, UmwaitTripReason, WaitpkgCircuitBreaker,
        };
        use std::sync::{Arc, Barrier};

        let breaker = WaitpkgCircuitBreaker::new();
        let mut windows = ThreadBreakerWindows::new();
        // Normal spurious wakes (>= 500 ns) and sub-5 us waits never trip.
        // Run an exact multiple of IMMEDIATE_EXIT_WINDOW (64) so the next phase starts on a fresh window.
        for _ in 0..128 {
            assert_eq!(
                breaker.observe(&mut windows, UmwaitOutcome::Exited, false, 25, 1_000, 2_000),
                None
            );
            assert_eq!(
                breaker.observe(&mut windows, UmwaitOutcome::Exited, false, 4, 100, 2_000),
                None
            );
        }
        // Below threshold (31/64 across two windows) resets cleanly.
        for _ in 0..2 {
            for _ in 0..31 {
                assert_eq!(
                    breaker.observe(&mut windows, UmwaitOutcome::Exited, false, 25, 100, 2_000),
                    None
                );
            }
            for _ in 0..33 {
                assert_eq!(
                    breaker.observe(
                        &mut windows,
                        UmwaitOutcome::OsLimitReached,
                        false,
                        25,
                        50_000,
                        2_000
                    ),
                    None
                );
            }
        }
        assert!(!breaker.is_tripped());

        // 32 immediate (< 500 ns) no-change exits trip the breaker.
        for _ in 0..31 {
            assert_eq!(
                breaker.observe(&mut windows, UmwaitOutcome::Exited, false, 25, 100, 2_000),
                None
            );
            assert!(!breaker.is_tripped());
        }
        assert_eq!(
            breaker.observe(&mut windows, UmwaitOutcome::Exited, false, 25, 100, 2_000),
            Some(UmwaitTripReason::ImmediateSpuriousExit {
                immediate: 32,
                samples: 32,
            })
        );
        assert!(breaker.is_tripped());

        // Independent thread-local windows keep healthy CPU-store waits from diluting another
        // thread's missed GPU-mailbox wakes, and concurrent threads observe the trip once.
        let shared = Arc::new(WaitpkgCircuitBreaker::new());
        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::new();
        for tid in 0..5 {
            let b = shared.clone();
            let start = barrier.clone();
            handles.push(std::thread::spawn(move || {
                let mut local = ThreadBreakerWindows::new();
                start.wait();
                let mut trips = 0usize;
                for _ in 0..16 {
                    let (outcome, elapsed_tsc) = if tid == 0 {
                        (UmwaitOutcome::Exited, 2_000)
                    } else {
                        (UmwaitOutcome::OsLimitReached, 50_000)
                    };
                    if b.observe(&mut local, outcome, true, 25, elapsed_tsc, 2_000)
                        .is_some()
                    {
                        trips += 1;
                    }
                }
                trips
            }));
        }
        let total_trips: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        assert_eq!(total_trips, 1);
        assert!(shared.is_tripped());
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn mwaitx_vendor_check_and_tsc_calibration_reject_outliers_and_clamp() {
        assert!(host_wait::is_amd_or_hygon_vendor(b"AuthenticAMD"));
        assert!(host_wait::is_amd_or_hygon_vendor(b"HygonGenuine"));
        assert!(!host_wait::is_amd_or_hygon_vendor(b"GenuineIntel"));
        assert!(!host_wait::is_amd_or_hygon_vendor(b"CentaurHauls"));

        let samples = [
            (700_000, 200_000, 200),
            (720_000, 200_000, 300),
            (710_000, 200_000, 250),
            (50_000, 5_000_000, 200),
            (9_000_000, 200_000, 100_000),
        ];
        assert_eq!(host_wait::calibrate_tsc_samples(&samples), 3550);
        assert_eq!(host_wait::calibrate_tsc_samples(&[(1, 200_000, 100)]), 100);
        assert_eq!(host_wait::calibrate_tsc_samples(&[(50_000_000, 200_000, 100)]), 10_000);
        // Degenerate empty or zero-delta/zero-elapsed fallback samples keep the 2,000 default,
        // while valid high-overhead samples still calibrate when no clean sample survives.
        assert_eq!(host_wait::calibrate_tsc_samples(&[]), 2_000);
        assert_eq!(host_wait::calibrate_tsc_samples(&[(0, 200_000, 100)]), 2_000);
        assert_eq!(host_wait::calibrate_tsc_samples(&[(700_000, 0, 100)]), 2_000);
        assert_eq!(host_wait::calibrate_tsc_samples(&[(700_000, 200_000, 100_000)]), 3500);
        let live = host_wait::tsc_ticks_per_us();
        assert!((100..=10_000).contains(&live), "unexpected live tsc_ticks_per_us={live}");
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn mwaitx_hardware_immediate_wake_and_bounded_timer_timeout() {
        use std::sync::{
            Arc, Barrier,
            atomic::{AtomicU32, AtomicU64, Ordering},
        };
        use std::time::Duration;

        if !host_wait::mwaitx_available() {
            return;
        }
        if !host_wait::waitpkg_available() {
            assert_eq!(host_wait::mode_label(), "MWAITX");
        }

        #[repr(align(64))]
        struct AlignedU64(AtomicU64);
        #[repr(align(64))]
        struct AlignedU32(AtomicU32);

        // Per AMD APM Vol. 3, MWAITX may architecturally exit early on any interrupt,
        // rescheduling IPI, cache eviction, or hypervisor exit; assert no spurious change
        // report and a bounded timeout without asserting a racy minimum park duration.
        let idle64 = Box::new(AlignedU64(AtomicU64::new(42)));
        for _ in 0..4 {
            let start = Instant::now();
            assert!(!host_wait::wait_u64_mwaitx(&idle64.0, 42, 400));
            let elapsed = start.elapsed();
            assert!(
                elapsed < Duration::from_millis(50),
                "MWAITX u64 timer exceeded bound: {elapsed:?}"
            );
        }
        assert_eq!(idle64.0.load(Ordering::Acquire), 42);

        let idle32 = Box::new(AlignedU32(AtomicU32::new(99)));
        let start32 = Instant::now();
        assert!(!host_wait::wait_u32_mwaitx(&idle32.0, 99, 400));
        unsafe { host_wait::mwaitx_u32(idle32.0.as_ptr() as *const u32, 99, 2_000_000) };
        let elapsed_u32 = start32.elapsed();
        assert!(elapsed_u32 < Duration::from_millis(50), "MWAITX u32 timer exceeded bound: {elapsed_u32:?}");
        assert_eq!(idle32.0.load(Ordering::Acquire), 99);

        let word64 = Arc::new(AlignedU64(AtomicU64::new(0)));
        let mut min_latency = Duration::MAX;
        for trial in 1u64..=8 {
            let prev = trial - 1;
            let barrier = Arc::new(Barrier::new(2));
            let w = word64.clone();
            let b = barrier.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let writer = std::thread::spawn(move || {
                b.wait();
                std::thread::sleep(Duration::from_micros(300));
                let written_at = Instant::now();
                w.0.store(trial, Ordering::Release);
                tx.send(written_at).unwrap();
            });
            barrier.wait();
            let mut changed = false;
            let deadline = Instant::now() + Duration::from_secs(1);
            while !changed {
                changed = host_wait::wait_u64_mwaitx(&word64.0, prev, 20_000);
                assert!(Instant::now() < deadline, "MWAITX u64 wake timed out on trial {trial}");
            }
            let woke_at = Instant::now();
            let written_at = rx.recv().unwrap();
            writer.join().unwrap();
            assert_eq!(word64.0.load(Ordering::Acquire), trial);
            let latency = woke_at.saturating_duration_since(written_at);
            min_latency = min_latency.min(latency);
            assert!(
                latency < Duration::from_millis(50),
                "MWAITX u64 wake latency too slow on trial {trial}: {latency:?}"
            );
        }
        assert!(
            min_latency < Duration::from_millis(5),
            "MWAITX u64 never woke promptly on store across 8 trials: min={min_latency:?}"
        );

        let word32 = Arc::new(AlignedU32(AtomicU32::new(10)));
        let w32 = word32.clone();
        let writer32 = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_micros(300));
            w32.0.store(11, Ordering::Release);
        });
        let start = Instant::now();
        while !host_wait::wait_u32_change(&word32.0, 10, 20_000) {
            assert!(start.elapsed() < Duration::from_secs(1), "MWAITX u32 wake timed out");
        }
        assert_eq!(word32.0.load(Ordering::Acquire), 11);
        writer32.join().unwrap();
    }

    #[test]
    fn poll_collective_health_fails_fast_while_running_without_reading_post_frame_health() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        struct FakeCollectives {
            running_fail: AtomicBool,
            health_fail: AtomicBool,
            running_calls: AtomicUsize,
            health_calls: AtomicUsize,
        }

        impl super::super::CollectiveTransport for FakeCollectives {
            fn check_running(&self) -> Result<()> {
                self.running_calls.fetch_add(1, Ordering::Relaxed);
                if self.running_fail.load(Ordering::Acquire) {
                    return Err(ExecutionError::Poisoned(Failure::new("proxy thread died")).into());
                }
                Ok(())
            }

            fn health(&self) -> Result<()> {
                self.health_calls.fetch_add(1, Ordering::Relaxed);
                if self.health_fail.load(Ordering::Acquire) {
                    return Err(
                        ExecutionError::Poisoned(Failure::new("gpu control timeout")).into(),
                    );
                }
                Ok(())
            }
        }

        let fake = Arc::new(FakeCollectives {
            running_fail: AtomicBool::new(false),
            health_fail: AtomicBool::new(true),
            running_calls: AtomicUsize::new(0),
            health_calls: AtomicUsize::new(0),
        });
        let handle = CollectiveHandle::new(fake.clone());
        let mut poison = None;

        // While the frame is still running (`transferred == false`), only `check_running()` runs,
        // avoiding racy reads of GPU-written control words.
        check_collectives_for_poll(Some(&handle), &mut poison, false).unwrap();
        assert_eq!(fake.running_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fake.health_calls.load(Ordering::Relaxed), 0);
        assert!(poison.is_none());

        // If the CPU proxy dies mid-frame, `check_running()` fails fast and poisons the executor
        // before the GPU event ever completes.
        fake.running_fail.store(true, Ordering::Release);
        let err = check_collectives_for_poll(Some(&handle), &mut poison, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("proxy thread died"), "{err}");
        assert_eq!(fake.running_calls.load(Ordering::Relaxed), 2);
        assert_eq!(fake.health_calls.load(Ordering::Relaxed), 0);
        assert!(poison.is_some());

        // After the transfer event completes (`transferred == true`), full `health()` runs and
        // latches GPU control-page errors onto `poison`.
        fake.running_fail.store(false, Ordering::Release);
        let mut poison = None;
        let err = check_collectives_for_poll(Some(&handle), &mut poison, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("gpu control timeout"), "{err}");
        assert_eq!(fake.health_calls.load(Ordering::Relaxed), 1);
        assert!(poison.is_some());
    }

    #[test]
    fn non_grammar_mixed_graph_skips_readiness_decode_when_core_has_grammar_interval_without_engram() {
        let plan = ReadinessReadbackPlan::for_graph(
            GraphKind::Mixed,
            false,
            0,
            true,
            Some(0),
        );
        assert!(!plan.downloads_readiness());

        // Undownloaded zeroed frame parity must not fail decode or poison the executor.
        let zeroed = [0u8; 24];
        assert_eq!(plan.decode(Some(&zeroed), 1_000).unwrap(), (None, None));

        // Stale grammar timestamps left on a reused frame parity must not be decoded as embedding wait.
        let stale: Vec<u8> = [100u64, 9_000, 9_100]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        assert_eq!(plan.decode(Some(&stale), 1_000).unwrap(), (None, None));

        // Participating grammar_delivery graph decodes only grammar_wait_ns (no empty ReadinessIntervals).
        let active = ReadinessReadbackPlan::for_graph(
            GraphKind::Speculative,
            true,
            0,
            true,
            Some(0),
        );
        assert!(active.downloads_readiness());
        let valid: Vec<u8> = [500u64, 535, 540]
            .into_iter()
            .flat_map(u64::to_ne_bytes)
            .collect();
        assert_eq!(active.decode(Some(&valid), 1_000).unwrap(), (None, Some(35)));
    }

    #[test]
    fn execution_timing_merge_rank_combines_grammar_wait_independently_of_embedding_readiness() {
        let mut rank0 = ExecutionTiming {
            readiness: None,
            grammar_wait_ns: Some(40),
            ..Default::default()
        };
        let rank1 = ExecutionTiming {
            readiness: None,
            grammar_wait_ns: None,
            ..Default::default()
        };
        rank0.merge_rank(1, rank1).unwrap();
        assert_eq!(rank0.readiness, None);
        assert_eq!(rank0.grammar_wait_ns, Some(40));
        assert_eq!(rank0.readiness_wait_ns(), 40);

        let rank2 = ExecutionTiming {
            readiness: None,
            grammar_wait_ns: Some(65),
            ..Default::default()
        };
        rank0.merge_rank(2, rank2).unwrap();
        assert_eq!(rank0.grammar_wait_ns, Some(65));
        assert_eq!(rank0.readiness_wait_ns(), 65);
    }

    #[test]
    #[ignore = "requires a CUDA device selected through CUDA_VISIBLE_DEVICES"]
    fn cuda_output_readback_serializes_and_copies_exact_bytes() {
        use super::super::{
            ABI_VERSION, BufferDescriptor, InputBinding, OutputReadback, SamplingMode,
        };

        const BATCH: usize = 4;
        const HEIGHT: usize = 16;
        const WIDTH: usize = 16;
        const PIXEL_BYTES: usize = BATCH * HEIGHT * WIDTH * 3;
        const RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + DEFAULT_COMPLETION_TOKEN_CAPACITY;
        const SLOT_BYTES: usize = BATCH * RECORD_FIELDS * 8;
        const RECORDS_BYTES: usize = 2 * SLOT_BYTES;

        let driver = Driver::load().unwrap();
        let mut context = std::ptr::null_mut();
        let mut device = 0;
        let mut allocations = Vec::new();
        let alloc = |allocations: &mut Vec<u64>, nbytes: usize| -> u64 {
            let mut ptr = 0u64;
            unsafe {
                driver
                    .check("cuMemAlloc_v2", (driver.allocate)(&mut ptr, nbytes))
                    .unwrap();
                driver
                    .check("cuMemsetD8_v2", (driver.zero)(ptr, 0, nbytes))
                    .unwrap();
            }
            allocations.push(ptr);
            ptr
        };
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, 0, device),
                )
                .unwrap();
            driver
                .check("cuCtxSetCurrent", (driver.context_set)(context))
                .unwrap();
        }

        let frame_index = alloc(&mut allocations, 4);
        let submission_sequence = alloc(&mut allocations, 8);
        let completion_records = alloc(&mut allocations, RECORDS_BYTES);
        let pixel_input = alloc(&mut allocations, PIXEL_BYTES);
        let pixel_output = alloc(&mut allocations, PIXEL_BYTES);

        // Capture a real CUDA graph that copies uploaded pixels into the single-buffered
        // `rgb_output` buffer (leaving completion records zeroed with status = 0).
        let mut graph = std::ptr::null_mut();
        let mut executable = std::ptr::null_mut();
        unsafe {
            driver
                .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                .unwrap();
            let endpoint = |addr| CopyEndpoint {
                memory_type: 2,
                device: addr,
                pitch: PIXEL_BYTES,
                height: 1,
                ..CopyEndpoint::default()
            };
            let params = CopyParams {
                source: endpoint(pixel_input),
                destination: endpoint(pixel_output),
                width: PIXEL_BYTES,
                height: 1,
                depth: 1,
            };
            let mut node = std::ptr::null_mut();
            driver
                .check(
                    "cuGraphAddMemcpyNode",
                    (driver.graph_copy)(
                        &mut node,
                        graph,
                        std::ptr::null(),
                        0,
                        &params,
                        context,
                    ),
                )
                .unwrap();
            driver
                .check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut executable, graph, 0),
                )
                .unwrap();
        }

        let input_frame_bytes = 64 + PIXEL_BYTES;
        let manifest = ExecutionManifest {
            #[cfg(feature = "runtime-core")]
            cluster: None,
            abi_version: ABI_VERSION,
            completion_token_capacity: DEFAULT_COMPLETION_TOKEN_CAPACITY,
            context: context as usize,
            device,
            max_active: BATCH,
            input_frame_bytes,
            async_transfer_channels: 0,
            queued_upload_module: None,
            grammar_delivery: None,
            cache: None,
            buffers: vec![
                BufferDescriptor {
                    name: "frame_index".into(),
                    address: frame_index as usize,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "submission_sequence".into(),
                    address: submission_sequence as usize,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "completion_records".into(),
                    address: completion_records as usize,
                    nbytes: RECORDS_BYTES,
                    dtype: Dtype::Int64,
                    shape: vec![2, BATCH, RECORD_FIELDS],
                    strides: vec![BATCH * RECORD_FIELDS, RECORD_FIELDS, 1],
                },
                BufferDescriptor {
                    name: "pixel_input".into(),
                    address: pixel_input as usize,
                    nbytes: PIXEL_BYTES,
                    dtype: Dtype::Uint8,
                    shape: vec![BATCH, HEIGHT, WIDTH, 3],
                    strides: vec![HEIGHT * WIDTH * 3, WIDTH * 3, 3, 1],
                },
                BufferDescriptor {
                    name: "rgb_output".into(),
                    address: pixel_output as usize,
                    nbytes: PIXEL_BYTES,
                    dtype: Dtype::Uint8,
                    shape: vec![BATCH, HEIGHT, WIDTH, 3],
                    strides: vec![HEIGHT * WIDTH * 3, WIDTH * 3, 3, 1],
                },
            ],
            graphs: vec![GraphDescriptor {
                name: "diffusion_decode_b4".into(),
                kind: GraphKind::DiffusionDecode,
                sampling_mode: SamplingMode::General,
                handle: executable as usize,
                batch_capacity: BATCH,
                token_capacity: 64,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                confidence_width: 0,
                draft_tokens: 0,
                estimated_duration_ns: 0,
                grammar_delivery: false,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "frame_index".into(),
                        host_offset: 0,
                        nbytes: 4,
                    },
                    InputBinding {
                        buffer_name: "submission_sequence".into(),
                        host_offset: 8,
                        nbytes: 8,
                    },
                    InputBinding {
                        buffer_name: "pixel_input".into(),
                        host_offset: 64,
                        nbytes: PIXEL_BYTES,
                    },
                ],
                tuned_bindings: vec![],
                output_bindings: vec![OutputReadback {
                    buffer_name: "rgb_output".into(),
                    rank_zero_only: true,
                }],
            }],
            peer_copy_graphs: vec![], video_outputs: Vec::new(), audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
            engram: None,
            shared_host_kv: None, copy_gate: None, offload: None,
            collectives: None,
            async_transfers: None,
        };

        let mut executor = unsafe { GraphExecutor::new(manifest) }.unwrap();
        let frame1: Vec<u8> = (0..PIXEL_BYTES).map(|i| ((i * 7 + 1) & 0xff) as u8).collect();
        let frame2: Vec<u8> = (0..PIXEL_BYTES).map(|i| ((i * 13 + 9) & 0xff) as u8).collect();

        let upload1 = [Upload {
            buffer: "pixel_input",
            offset: 0,
            bytes: &frame1,
        }];
        let upload2 = [Upload {
            buffer: "pixel_input",
            offset: 0,
            bytes: &frame2,
        }];

        // Submit frame 1; back-to-back submission must block until frame 1 completes.
        let fence1 = executor.submit(0, &upload1, false).unwrap().unwrap();
        assert_eq!(fence1, Fence(1));
        assert!(
            executor.submit(0, &upload2, false).unwrap().is_none(),
            "output_bindings graph must serialize until its readback completes"
        );
        let completion1 = loop {
            if let Some(done) = executor.poll().unwrap() {
                break done;
            }
            std::thread::yield_now();
        };
        assert_eq!(completion1.fence, Fence(1));
        assert_eq!(completion1.outputs.len(), 1);
        assert_eq!(completion1.outputs[0].buffer_name, "rgb_output");
        assert_eq!(completion1.outputs[0].dtype, Dtype::Uint8);
        assert_eq!(completion1.outputs[0].shape, vec![BATCH, HEIGHT, WIDTH, 3]);
        assert_eq!(completion1.outputs[0].bytes, frame1);

        // Once frame 1 finishes, frame 2 submits and returns its exact untorn payload.
        let fence2 = executor.submit(0, &upload2, false).unwrap().unwrap();
        assert_eq!(fence2, Fence(2));
        let completion2 = loop {
            if let Some(done) = executor.poll().unwrap() {
                break done;
            }
            std::thread::yield_now();
        };
        assert_eq!(completion2.fence, Fence(2));
        assert_eq!(completion2.outputs.len(), 1);
        assert_eq!(completion2.outputs[0].bytes, frame2);

        let shutdown = executor.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());

        unsafe {
            driver
                .check(
                    "cuGraphExecDestroy",
                    (driver.executable_destroy)(executable),
                )
                .unwrap();
            driver
                .check("cuGraphDestroy", (driver.graph_destroy)(graph))
                .unwrap();
            for ptr in allocations {
                driver.check("cuMemFree_v2", (driver.free)(ptr)).unwrap();
            }
            driver
                .check("cuCtxDestroy_v2", (driver.context_destroy)(context))
                .unwrap();
        }
    }

    #[test]
    fn unconfirmed_nvenc_drain_retains_resources_and_reports_undrained_shutdown() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        struct ResourceGuard(Arc<AtomicBool>);
        impl Drop for ResourceGuard {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        // An undrained NVENC error poisons the executor, prevents resource drop, and forces
        // Shutdown { drained: false } even when CUDA stream synchronizations succeed.
        let mut poison = None;
        let mut nvenc_undrained = false;
        let err = handle_nvenc_encode_result(
            "video_output",
            Err(tinymp4::Error::NvencEncode {
                drained: false,
                message: "session unregister failed".into(),
            }),
            &mut poison,
            &mut nvenc_undrained,
        )
        .unwrap_err();
        assert!(nvenc_undrained);
        assert!(poison.is_some());
        assert!(err.to_string().contains("undrained"));

        let dropped = Arc::new(AtomicBool::new(false));
        let shutdown = finalize_shutdown(
            Ok(()),
            Ok(()),
            Ok(()),
            Ok(()),
            Ok(()),
            nvenc_undrained,
            &mut poison,
            ResourceGuard(dropped.clone()),
        );
        assert!(!shutdown.drained);
        assert!(shutdown.error.is_some());
        assert!(
            !dropped.load(Ordering::Acquire),
            "resources including NvencLibrary must be retained on unconfirmed NVENC drain"
        );

        // A drained NVENC error fails only that clip without poisoning or blocking shutdown drain.
        let mut poison = None;
        let mut nvenc_undrained = false;
        let output = handle_nvenc_encode_result(
            "video_output",
            Err(tinymp4::Error::NvencEncode {
                drained: true,
                message: "invalid picture parameter".into(),
            }),
            &mut poison,
            &mut nvenc_undrained,
        )
        .unwrap();
        assert!(!nvenc_undrained);
        assert!(poison.is_none());
        assert_eq!(output.buffer_name, "video_output");
        assert!(output.result.is_err());

        let dropped = Arc::new(AtomicBool::new(false));
        let shutdown = finalize_shutdown(
            Ok(()),
            Ok(()),
            Ok(()),
            Ok(()),
            Ok(()),
            nvenc_undrained,
            &mut poison,
            ResourceGuard(dropped.clone()),
        );
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
        assert!(
            dropped.load(Ordering::Acquire),
            "resources must drop normally when NVENC drain was confirmed"
        );
    }

    #[test]
    fn video_nv12_graph_encodes_on_gpu_and_muxes_with_coemitted_audio() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        use crate::execution::{
            ABI_VERSION, BufferDescriptor, DEFAULT_COMPLETION_TOKEN_CAPACITY, Dtype,
            ExecutionManifest, GraphDescriptor, GraphKind, InputBinding, OutputReadback,
            SamplingMode, VideoOutputBinding,
        };
        use std::ffi::c_void;

        const BATCH: usize = 1;
        const WIDTH: usize = 640;
        const HEIGHT: usize = 360;
        const FRAMES: usize = 24;
        const FPS: u32 = 24;
        const NV12_HEIGHT: usize = HEIGHT * 3 / 2;
        const VIDEO_BYTES: usize = BATCH * FRAMES * NV12_HEIGHT * WIDTH;
        const AUDIO_CHANNELS: usize = 2;
        const AUDIO_SAMPLE_RATE: u32 = 24_000;
        const AUDIO_SAMPLES: usize = 24_000;
        const AUDIO_BYTES: usize = BATCH * AUDIO_CHANNELS * AUDIO_SAMPLES * 4;
        const RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + DEFAULT_COMPLETION_TOKEN_CAPACITY;
        const RECORDS_BYTES: usize = 2 * BATCH * RECORD_FIELDS * 8;

        #[repr(C)]
        #[derive(Default)]
        struct CopyEndpoint {
            x_bytes: usize,
            y: usize,
            z: usize,
            lod: usize,
            memory_type: u32,
            host: *const c_void,
            device: u64,
            array: *mut c_void,
            reserved: *mut c_void,
            pitch: usize,
            height: usize,
        }
        #[repr(C)]
        struct CopyParams {
            source: CopyEndpoint,
            destination: CopyEndpoint,
            width: usize,
            height: usize,
            depth: usize,
        }
        struct Driver {
            _lib: libloading::Library,
            init: unsafe extern "C" fn(u32) -> i32,
            device: unsafe extern "C" fn(*mut i32, i32) -> i32,
            context_create: unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32,
            context_set: unsafe extern "C" fn(*mut c_void) -> i32,
            context_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
            allocate: unsafe extern "C" fn(*mut u64, usize) -> i32,
            zero: unsafe extern "C" fn(u64, u8, usize) -> i32,
            free: unsafe extern "C" fn(u64) -> i32,
            graph_create: unsafe extern "C" fn(*mut *mut c_void, u32) -> i32,
            graph_copy: unsafe extern "C" fn(
                *mut *mut c_void,
                *mut c_void,
                *const *mut c_void,
                usize,
                *const CopyParams,
                *mut c_void,
            ) -> i32,
            graph_instantiate: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> i32,
            executable_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
            graph_destroy: unsafe extern "C" fn(*mut c_void) -> i32,
        }
        impl Driver {
            fn load() -> Self {
                unsafe {
                    let lib = libloading::Library::new("libcuda.so.1").unwrap();
                    let sym = |name: &[u8]| *lib.get::<*const c_void>(name).unwrap();
                    Self {
                        init: std::mem::transmute(sym(b"cuInit\0")),
                        device: std::mem::transmute(sym(b"cuDeviceGet\0")),
                        context_create: std::mem::transmute(sym(b"cuCtxCreate_v2\0")),
                        context_set: std::mem::transmute(sym(b"cuCtxSetCurrent\0")),
                        context_destroy: std::mem::transmute(sym(b"cuCtxDestroy_v2\0")),
                        allocate: std::mem::transmute(sym(b"cuMemAlloc_v2\0")),
                        zero: std::mem::transmute(sym(b"cuMemsetD8_v2\0")),
                        free: std::mem::transmute(sym(b"cuMemFree_v2\0")),
                        graph_create: std::mem::transmute(sym(b"cuGraphCreate\0")),
                        graph_copy: std::mem::transmute(sym(b"cuGraphAddMemcpyNode\0")),
                        graph_instantiate: std::mem::transmute(sym(
                            b"cuGraphInstantiateWithFlags\0",
                        )),
                        executable_destroy: std::mem::transmute(sym(b"cuGraphExecDestroy\0")),
                        graph_destroy: std::mem::transmute(sym(b"cuGraphDestroy\0")),
                        _lib: lib,
                    }
                }
            }
            fn check(&self, op: &str, code: i32) {
                assert_eq!(code, 0, "{op} failed with CUDA error {code}");
            }
        }

        let driver = Driver::load();
        let mut context = std::ptr::null_mut();
        let mut device = 0;
        let mut allocations = Vec::new();
        let alloc = |allocations: &mut Vec<u64>, nbytes: usize| -> u64 {
            let mut ptr = 0u64;
            unsafe {
                driver.check("cuMemAlloc_v2", (driver.allocate)(&mut ptr, nbytes));
                driver.check("cuMemsetD8_v2", (driver.zero)(ptr, 0, nbytes));
            }
            allocations.push(ptr);
            ptr
        };
        unsafe {
            driver.check("cuInit", (driver.init)(0));
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0));
            driver.check(
                "cuCtxCreate_v2",
                (driver.context_create)(&mut context, 0, device),
            );
            driver.check("cuCtxSetCurrent", (driver.context_set)(context));
        }

        let frame_index = alloc(&mut allocations, 4);
        let submission_sequence = alloc(&mut allocations, 8);
        let completion_records = alloc(&mut allocations, RECORDS_BYTES);
        let video_input = alloc(&mut allocations, VIDEO_BYTES);
        let video_output = alloc(&mut allocations, VIDEO_BYTES);
        let audio_input = alloc(&mut allocations, AUDIO_BYTES);
        let audio_output = alloc(&mut allocations, AUDIO_BYTES);

        let mut graph = std::ptr::null_mut();
        let mut executable = std::ptr::null_mut();
        unsafe {
            driver.check("cuGraphCreate", (driver.graph_create)(&mut graph, 0));
            let add_copy = |src: u64, dst: u64, nbytes: usize| {
                let endpoint = |addr| CopyEndpoint {
                    memory_type: 2,
                    device: addr,
                    pitch: nbytes,
                    height: 1,
                    ..CopyEndpoint::default()
                };
                let params = CopyParams {
                    source: endpoint(src),
                    destination: endpoint(dst),
                    width: nbytes,
                    height: 1,
                    depth: 1,
                };
                let mut node = std::ptr::null_mut();
                driver.check(
                    "cuGraphAddMemcpyNode",
                    (driver.graph_copy)(
                        &mut node,
                        graph,
                        std::ptr::null(),
                        0,
                        &params,
                        context,
                    ),
                );
            };
            add_copy(video_input, video_output, VIDEO_BYTES);
            add_copy(audio_input, audio_output, AUDIO_BYTES);
            driver.check(
                "cuGraphInstantiateWithFlags",
                (driver.graph_instantiate)(&mut executable, graph, 0),
            );
        }

        let video_host_offset = 64;
        let audio_host_offset = (video_host_offset + VIDEO_BYTES + 63) & !63;
        let input_frame_bytes = audio_host_offset + AUDIO_BYTES;

        let manifest = ExecutionManifest {
            #[cfg(feature = "runtime-core")]
            cluster: None,
            abi_version: ABI_VERSION,
            completion_token_capacity: DEFAULT_COMPLETION_TOKEN_CAPACITY,
            context: context as usize,
            device,
            max_active: BATCH,
            input_frame_bytes,
            async_transfer_channels: 0,
            queued_upload_module: None,
            cache: None,
            buffers: vec![
                BufferDescriptor {
                    name: "frame_index".into(),
                    address: frame_index as usize,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "submission_sequence".into(),
                    address: submission_sequence as usize,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "completion_records".into(),
                    address: completion_records as usize,
                    nbytes: RECORDS_BYTES,
                    dtype: Dtype::Int64,
                    shape: vec![2, BATCH, RECORD_FIELDS],
                    strides: vec![BATCH * RECORD_FIELDS, RECORD_FIELDS, 1],
                },
                BufferDescriptor {
                    name: "video_input".into(),
                    address: video_input as usize,
                    nbytes: VIDEO_BYTES,
                    dtype: Dtype::Uint8,
                    shape: vec![BATCH, FRAMES, NV12_HEIGHT, WIDTH],
                    strides: vec![VIDEO_BYTES, NV12_HEIGHT * WIDTH, WIDTH, 1],
                },
                BufferDescriptor {
                    name: "video_output".into(),
                    address: video_output as usize,
                    nbytes: VIDEO_BYTES,
                    dtype: Dtype::Uint8,
                    shape: vec![BATCH, FRAMES, NV12_HEIGHT, WIDTH],
                    strides: vec![VIDEO_BYTES, NV12_HEIGHT * WIDTH, WIDTH, 1],
                },
                BufferDescriptor {
                    name: "audio_input".into(),
                    address: audio_input as usize,
                    nbytes: AUDIO_BYTES,
                    dtype: Dtype::Float32,
                    shape: vec![BATCH, AUDIO_CHANNELS, AUDIO_SAMPLES],
                    strides: vec![AUDIO_CHANNELS * AUDIO_SAMPLES, AUDIO_SAMPLES, 1],
                },
                BufferDescriptor {
                    name: "audio_output".into(),
                    address: audio_output as usize,
                    nbytes: AUDIO_BYTES,
                    dtype: Dtype::Float32,
                    shape: vec![BATCH, AUDIO_CHANNELS, AUDIO_SAMPLES],
                    strides: vec![AUDIO_CHANNELS * AUDIO_SAMPLES, AUDIO_SAMPLES, 1],
                },
            ],
            graphs: vec![GraphDescriptor {
                name: "diffusion_decode_video_360p".into(),
                kind: GraphKind::DiffusionDecode,
                sampling_mode: SamplingMode::General,
                handle: executable as usize,
                batch_capacity: BATCH,
                token_capacity: 64,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                confidence_width: 0,
                draft_tokens: 0,
                estimated_duration_ns: 0,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "frame_index".into(),
                        host_offset: 0,
                        nbytes: 4,
                    },
                    InputBinding {
                        buffer_name: "submission_sequence".into(),
                        host_offset: 8,
                        nbytes: 8,
                    },
                    InputBinding {
                        buffer_name: "video_input".into(),
                        host_offset: video_host_offset,
                        nbytes: VIDEO_BYTES,
                    },
                    InputBinding {
                        buffer_name: "audio_input".into(),
                        host_offset: audio_host_offset,
                        nbytes: AUDIO_BYTES,
                    },
                ],
                tuned_bindings: vec![],
                output_bindings: vec![
                    OutputReadback {
                        buffer_name: "video_output".into(),
                        rank_zero_only: true,
                    },
                    OutputReadback {
                        buffer_name: "audio_output".into(),
                        rank_zero_only: true,
                    },
                ],
                grammar_delivery: false,
            }],
            peer_copy_graphs: vec![],
            video_outputs: vec![VideoOutputBinding {
                graph_index: 0,
                buffer_name: "video_output".into(),
                width: WIDTH as u32,
                height: HEIGHT as u32,
                frames: FRAMES as u32,
                fps: FPS,
            }],
            audio_output_graphs: Vec::new(),
            tuning_graphs: vec![],
            persistent_workers: vec![],
            engram: None,
            shared_host_kv: None,
            copy_gate: None,
            offload: None,
            collectives: None,
            async_transfers: None,
            grammar_delivery: None,
        };

        let mut executor = unsafe { GraphExecutor::new(manifest) }.unwrap();

        // Build 24 frames of moving BT.709 limited-range NV12 color bars.
        let mut nv12 = vec![0u8; VIDEO_BYTES];
        let y_plane = WIDTH * HEIGHT;
        let frame_bytes = NV12_HEIGHT * WIDTH;
        let bars: [(u8, u8, u8); 4] = [
            (235, 128, 128), // White
            (173, 42, 26),   // Green
            (63, 102, 240),  // Red
            (32, 240, 118),  // Blue
        ];
        for f in 0..FRAMES {
            let base = f * frame_bytes;
            let shift = (f * 16) % WIDTH;
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let bar = ((x + shift) % WIDTH) * bars.len() / WIDTH;
                    nv12[base + y * WIDTH + x] = bars[bar].0;
                }
            }
            for cy in 0..(HEIGHT / 2) {
                for cx in 0..(WIDTH / 2) {
                    let bar = ((cx * 2 + shift) % WIDTH) * bars.len() / WIDTH;
                    let off = base + y_plane + cy * WIDTH + cx * 2;
                    nv12[off] = bars[bar].1;
                    nv12[off + 1] = bars[bar].2;
                }
            }
        }

        // Build 1.0 s of 24 kHz stereo float32 planar audio (440 Hz L / 880 Hz R).
        let mut audio_f32 = vec![0f32; AUDIO_CHANNELS * AUDIO_SAMPLES];
        for i in 0..AUDIO_SAMPLES {
            let t = i as f32 / AUDIO_SAMPLE_RATE as f32;
            audio_f32[i] = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25;
            audio_f32[AUDIO_SAMPLES + i] = (2.0 * std::f32::consts::PI * 880.0 * t).sin() * 0.25;
        }
        let audio_bytes: Vec<u8> = audio_f32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let uploads = [
            Upload {
                buffer: "video_input",
                offset: 0,
                bytes: &nv12,
            },
            Upload {
                buffer: "audio_input",
                offset: 0,
                bytes: &audio_bytes,
            },
        ];
        let fence = executor.submit(0, &uploads, false).unwrap().unwrap();
        assert_eq!(fence, Fence(1));

        let completion = loop {
            if let Some(done) = executor.poll().unwrap() {
                break done;
            }
            std::thread::yield_now();
        };

        // VIDEO_NV12_U8 must bypass pinned-host readback while AUDIO_PCM_F32 uses it.
        assert_eq!(completion.outputs.len(), 1);
        assert_eq!(completion.outputs[0].buffer_name, "audio_output");
        assert_eq!(completion.outputs[0].bytes, audio_bytes);

        assert_eq!(completion.video_outputs.len(), 1);
        let encoded = &completion.video_outputs[0];
        assert_eq!(encoded.buffer_name, "video_output");
        let clip = encoded.result.as_ref().expect("NVENC encode must succeed");
        assert_eq!(clip.width, WIDTH as u32);
        assert_eq!(clip.height, HEIGHT as u32);
        assert_eq!(clip.fps, FPS);
        assert_eq!(clip.frames.len(), FRAMES);
        assert!(!clip.sps.is_empty());
        assert!(!clip.pps.is_empty());

        let mp4 = tinymp4::mux_mp4_pcm(
            clip,
            Some(tinymp4::AudioPcmF32 {
                sample_rate: AUDIO_SAMPLE_RATE,
                channels: AUDIO_CHANNELS as u8,
                planar: &audio_f32,
            }),
        )
        .unwrap();
        assert!(mp4.len() > 2048);
        assert_eq!(&mp4[4..8], b"ftyp");

        // Verify the muxed MP4 with ffprobe/ffmpeg when present on the host.
        if let Ok(status) = std::process::Command::new("ffprobe")
            .arg("-version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            && status.success()
        {
            let path = std::env::temp_dir().join(format!(
                "flare_gpu_video_test_{}.mp4",
                std::process::id()
            ));
            std::fs::write(&path, &mp4).unwrap();
            let probe = std::process::Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_name,width,height,sample_rate,channels",
                    "-of",
                    "json",
                ])
                .arg(&path)
                .output()
                .unwrap();
            assert!(probe.status.success(), "ffprobe failed: {:?}", probe);
            let json: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
            let streams = json["streams"].as_array().unwrap();
            assert_eq!(streams.len(), 2);
            assert_eq!(streams[0]["codec_name"], "h264");
            assert_eq!(streams[0]["width"], WIDTH);
            assert_eq!(streams[0]["height"], HEIGHT);
            assert_eq!(streams[1]["codec_name"], "flac");
            assert_eq!(streams[1]["sample_rate"], "24000");
            assert_eq!(streams[1]["channels"], 2);
            let _ = std::fs::remove_file(&path);
        }

        let shutdown = executor.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());

        unsafe {
            driver.check("cuGraphExecDestroy", (driver.executable_destroy)(executable));
            driver.check("cuGraphDestroy", (driver.graph_destroy)(graph));
            for ptr in allocations {
                driver.check("cuMemFree_v2", (driver.free)(ptr));
            }
            driver.check("cuCtxDestroy_v2", (driver.context_destroy)(context));
        }
    }

    #[test]
    fn runtime_buffer_upload_and_read_validation_enforces_bounds_and_alignment() {
        let mut manifest = super::super::tests::manifest();
        manifest.buffers.push(super::super::BufferDescriptor {
            name: "lora_active_mask".into(),
            address: 0x1000,
            nbytes: 32,
            dtype: Dtype::Int32,
            shape: vec![1, 1, 8],
            strides: vec![8, 8, 1],
        });
        manifest.buffers.push(super::super::BufferDescriptor {
            name: "lora_null".into(),
            address: 0,
            nbytes: 16,
            dtype: Dtype::Bfloat16,
            shape: vec![8],
            strides: vec![1],
        });

        let ok_bytes = [0u8; 8];
        let validated = validate_runtime_buffer_uploads(
            &manifest,
            &[Upload {
                buffer: "lora_active_mask",
                offset: 4,
                bytes: &ok_bytes,
            }],
        )
        .unwrap();
        assert_eq!(validated.len(), 1);
        assert_eq!(validated[0].device_address, 0x1004);
        assert_eq!(validated[0].bytes.len(), 8);

        // Unknown buffer rejected.
        assert!(
            validate_runtime_buffer_uploads(
                &manifest,
                &[Upload {
                    buffer: "no_such_buffer",
                    offset: 0,
                    bytes: &ok_bytes,
                }],
            )
            .is_err()
        );
        // Misaligned offset and misaligned length rejected.
        assert!(
            validate_runtime_buffer_uploads(
                &manifest,
                &[Upload {
                    buffer: "lora_active_mask",
                    offset: 2,
                    bytes: &ok_bytes,
                }],
            )
            .is_err()
        );
        assert!(
            validate_runtime_buffer_uploads(
                &manifest,
                &[Upload {
                    buffer: "lora_active_mask",
                    offset: 0,
                    bytes: &[0u8; 6],
                }],
            )
            .is_err()
        );
        // Out-of-bounds range rejected.
        assert!(
            validate_runtime_buffer_uploads(
                &manifest,
                &[Upload {
                    buffer: "lora_active_mask",
                    offset: 28,
                    bytes: &ok_bytes,
                }],
            )
            .is_err()
        );
        // Null device address rejected for non-empty upload.
        assert!(
            validate_runtime_buffer_uploads(
                &manifest,
                &[Upload {
                    buffer: "lora_null",
                    offset: 0,
                    bytes: &[0u8; 4],
                }],
            )
            .is_err()
        );

        // Read validation checks exact address, alignment, bounds, and null pointer.
        assert_eq!(
            validate_runtime_buffer_read(&manifest, "lora_active_mask", 8, 12).unwrap(),
            0x1008
        );
        assert!(validate_runtime_buffer_read(&manifest, "missing", 0, 4).is_err());
        assert!(validate_runtime_buffer_read(&manifest, "lora_active_mask", 2, 4).is_err());
        assert!(validate_runtime_buffer_read(&manifest, "lora_active_mask", 0, 6).is_err());
        assert!(validate_runtime_buffer_read(&manifest, "lora_active_mask", 28, 8).is_err());
        assert!(validate_runtime_buffer_read(&manifest, "lora_null", 0, 4).is_err());
    }

    #[test]
    fn persistent_worker_active_rejects_upload_buffers_and_read_buffer_with_conflict_without_poison() {
        let mut manifest = super::super::tests::manifest();
        manifest.buffers.push(super::super::BufferDescriptor {
            name: "lora_active_mask".into(),
            address: 0x1000,
            nbytes: 32,
            dtype: Dtype::Int32,
            shape: vec![1, 1, 8],
            strides: vec![8, 8, 1],
        });
        manifest
            .persistent_workers
            .push(super::super::PersistentWorkerDescriptor {
                worker_sm_count: 1,
                graph: "worker".into(),
                handle: 0x1234,
                stop_flag_allocation: "stop".into(),
                stop_flag_offset: 0,
                stop_flag_address: 0x2000,
                metrics_allocation: None,
                metrics_offset: 0,
                metrics_address: 0,
                metrics_count: 0,
                control: None,
            });
        let upload_index = GraphUploadIndex::build(&manifest).unwrap();
        let mut executor = GraphExecutor {
            manifest,
            upload_index,
            output_readbacks: vec![Vec::new()],
            video_encodes: vec![Vec::new()],
            copy_logprobs: false,
            defer_readback: false,
            serialize_offload_frames: false,
            resources: None,
            resolved_uploads: Vec::new(),
            startup_next: 0,
            startup_ready: true,
            next_sequence: 1,
            completed: Fence(0),
            graph_duration_ns: Vec::new(),
            last_completion_at: None,
            kv_migration: None,
            poison: None,
            nvenc_undrained: false,
            tuning_undrained: false,
            shutdown: None,
            _thread_bound: PhantomData,
        };

        let bytes = [1u8; 8];
        let upload_err = executor
            .upload_buffers(&[Upload {
                buffer: "lora_active_mask",
                offset: 0,
                bytes: &bytes,
            }])
            .unwrap_err();
        assert!(
            matches!(upload_err, Error::Admission(crate::AdmissionError::Conflict(_))),
            "expected AdmissionError::Conflict from upload_buffers, got {upload_err:?}"
        );
        assert!(
            !executor.is_poisoned(),
            "upload_buffers conflict must not poison GraphExecutor"
        );

        let read_err = executor
            .read_buffer("lora_active_mask", 0, 8)
            .unwrap_err();
        assert!(
            matches!(read_err, Error::Admission(crate::AdmissionError::Conflict(_))),
            "expected AdmissionError::Conflict from read_buffer, got {read_err:?}"
        );
        assert!(
            !executor.is_poisoned(),
            "read_buffer conflict must not poison GraphExecutor"
        );
        // Test constructed `GraphExecutor` without real CUDA resources; mark closed before drop.
        executor.shutdown = Some(Shutdown {
            drained: true,
            error: None,
        });
    }

    #[test]
    fn sideband_staging_reuses_frame_buffer_and_blocks_grow_while_persistent_worker_active() {
        let mut staging: GrowOnlyStaging<Vec<u8>> = GrowOnlyStaging::default();
        let alloc_calls = std::cell::Cell::new(0usize);
        let alloc = |nbytes: usize| -> Result<Vec<u8>> {
            alloc_calls.set(alloc_calls.get() + 1);
            Ok(vec![0u8; nbytes])
        };

        // Initial allocation while persistent worker is active fails closed with Conflict.
        let err = staging
            .ensure_capacity(64, true, Vec::len, alloc)
            .unwrap_err();
        assert!(matches!(
            err,
            Error::Admission(crate::AdmissionError::Conflict(_))
        ));
        assert_eq!(alloc_calls.get(), 0);
        assert_eq!(staging.capacity(Vec::len), 0);

        // Allocate 64 B while worker is idle.
        {
            let buf = staging
                .ensure_capacity(64, false, Vec::len, alloc)
                .unwrap()
                .unwrap();
            buf[..4].copy_from_slice(&42u32.to_le_bytes());
        }
        assert_eq!(alloc_calls.get(), 1);
        assert_eq!(staging.capacity(Vec::len), 64);

        // Reuse across multiple steps (same size, smaller size, empty step, same size again)
        // with zero additional allocations even if a persistent worker is active.
        for &(needed, active) in &[(64, true), (32, true), (0, true), (64, false), (16, true)] {
            let slot = staging
                .ensure_capacity(needed, active, Vec::len, alloc)
                .unwrap();
            if needed == 0 {
                assert!(slot.is_none());
            } else {
                assert!(slot.unwrap().len() >= needed);
            }
        }
        assert_eq!(
            alloc_calls.get(),
            1,
            "Frame sideband staging must reuse allocation across steps without realloc/free"
        );
        assert_eq!(
            staging.capacity(Vec::len),
            64,
            "empty step must keep staging buffer allocated until Frame drops"
        );

        // Growing past 64 B fails closed while persistent worker is active without losing the old buffer.
        let grow_err = staging
            .ensure_capacity(128, true, Vec::len, alloc)
            .unwrap_err();
        assert!(matches!(
            grow_err,
            Error::Admission(crate::AdmissionError::Conflict(_))
        ));
        assert_eq!(alloc_calls.get(), 1);
        assert_eq!(staging.capacity(Vec::len), 64);

        // Growing while idle allocates once to 128 B and subsequent 128 B steps reuse it.
        let grown = staging
            .ensure_capacity(128, false, Vec::len, alloc)
            .unwrap()
            .unwrap();
        assert_eq!(grown.len(), 128);
        assert_eq!(alloc_calls.get(), 2);
        assert!(
            staging
                .ensure_capacity(128, true, Vec::len, alloc)
                .unwrap()
                .is_some()
        );
        assert_eq!(alloc_calls.get(), 2);
    }

    #[test]
    fn persistent_worker_sideband_staging_prealloc_sizes_to_obs_untrusted_buffers() {
        let mut m = crate::execution::tests::manifest();
        m.buffers.push(crate::execution::BufferDescriptor {
            name: "obs_untrusted_active".into(),
            address: 0x10_0000,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
            nbytes: 4,
        });
        m.buffers.push(crate::execution::BufferDescriptor {
            name: "obs_untrusted_span_counts".into(),
            address: 0x10_1000,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![8],
            strides: vec![1],
            nbytes: 32,
        });
        m.buffers.push(crate::execution::BufferDescriptor {
            name: "obs_untrusted_spans".into(),
            address: 0x10_2000,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![8, 64, 2],
            strides: vec![128, 2, 1],
            nbytes: 4096,
        });
        m.buffers.push(crate::execution::BufferDescriptor {
            name: "lora_global_active".into(),
            address: 0x10_3000,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
            nbytes: 4,
        });
        assert_eq!(
            persistent_worker_sideband_staging_bytes(&m),
            0,
            "without persistent workers, sideband staging stays lazy (0 B prealloc)"
        );

        m.persistent_workers
            .push(crate::execution::PersistentWorkerDescriptor {
                worker_sm_count: 1,
                graph: "worker0".into(),
                handle: 1,
                stop_flag_allocation: "stop_flag".into(),
                stop_flag_offset: 0,
                stop_flag_address: 0x20_0000,
                metrics_allocation: None,
                metrics_offset: 0,
                metrics_address: 0,
                metrics_count: 0,
                control: None,
            });
        let prealloc = persistent_worker_sideband_staging_bytes(&m);
        assert_eq!(prealloc, 4 + 32 + 4096 + 4);

        let mut staging = GrowOnlyStaging {
            buffer: Some(vec![0u8; prealloc]),
        };
        let alloc_calls = std::cell::Cell::new(0usize);
        let slot = staging
            .ensure_capacity(prealloc, true, Vec::len, |n| {
                alloc_calls.set(alloc_calls.get() + 1);
                Ok(vec![0u8; n])
            })
            .expect("preallocated staging must satisfy full obs_untrusted_* + lora_global_active upload while persistent worker is active");
        assert_eq!(slot.unwrap().len(), prealloc);
        assert_eq!(alloc_calls.get(), 0);
    }
}
