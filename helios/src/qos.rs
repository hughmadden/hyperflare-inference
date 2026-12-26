/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Per-engine QoS scheduling domain state for verified gateway grants.
//!
//! Tracks per-(subject, canonical model) concurrency limits, monotonic policy
//! revisions, exact integer accepted-token pacing debt across overlapping rate
//! windows, and work-conserving queue ordering without owning billing ledgers
//! or client credentials.

// Consumed by Commit 2d.2 (scheduler/runtime QoS integration).
#![allow(dead_code)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::{AdmissionError, Error, Result};

pub(crate) mod signed;

#[cfg(test)]
mod tests;

const NANOS_PER_SEC: u128 = 1_000_000_000;
const BAND_VIP: u8 = 0;
const BAND_DEFAULT: u8 = 1;
const BAND_BATCH: u8 = 2;

const MAX_REVISION: u64 = (1u64 << 53) - 1;
const MAX_BATCH_WAIT_SECS: u64 = 86_400;
const MAX_TPS: u32 = 1_000_000;

/// Default hard bound on retained scopes in [`Table::default`], matching the
/// ingress replay-store capacity for simultaneous live grants.
pub(crate) const DEFAULT_MAX_SCOPES: usize = 65_536;

/// Minimum monotonic retention window after the last observation of a scope
/// before an idle, unpaced, debt-free entry may be evicted when the table is at
/// capacity. Strictly exceeds the 60 s signed-grant `exp - iat` window so no
/// older not-yet-verified grant can pass [`signed::Gate::verify_tracked`] and
/// roll back a previously observed revision once in-transit grants have drained.
pub(crate) const SCOPE_EVICTION_GRACE: Duration = Duration::from_secs(65);

/// Stable opaque principal and canonical logical model identifying a QoS scope.
#[derive(Clone, Eq, PartialEq, Hash)]
pub(crate) struct Scope {
    pub(crate) subject: [u8; 16],
    pub(crate) model: Arc<str>,
}

impl fmt::Debug for Scope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scope")
            .field("subject", &"<redacted>")
            .field("model", &self.model)
            .finish()
    }
}

/// Scheduling priority band carried by a verified grant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Lane {
    Vip,
    Default,
    Batch,
}

/// Exclusive monotonic throttle window with an integer generated-token rate ceiling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Window {
    pub(crate) tps: u32,
    pub(crate) until: Instant,
}

/// Verified per-attempt scheduling policy produced at rank-zero ingress.
#[derive(Clone, Eq, PartialEq)]
pub(crate) struct Grant {
    pub(crate) scope: Scope,
    pub(crate) revision: u64,
    pub(crate) lane: Lane,
    pub(crate) batch_wait: Duration,
    pub(crate) max_concurrent: Option<u16>,
    pub(crate) rolling: Option<Window>,
    pub(crate) monthly: Option<Window>,
    pub(crate) audience: Arc<str>,
    pub(crate) nonce: [u8; 16],
}

impl fmt::Debug for Grant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grant")
            .field("scope", &self.scope)
            .field("revision", &self.revision)
            .field("lane", &self.lane)
            .field("batch_wait", &self.batch_wait)
            .field("max_concurrent", &self.max_concurrent)
            .field("rolling", &self.rolling)
            .field("monthly", &self.monthly)
            .field("audience", &"<redacted>")
            .field("nonce", &"<redacted>")
            .finish()
    }
}

impl Grant {
    /// Whether this grant carries VIP scheduling priority and headroom eligibility.
    pub(crate) fn vip(&self) -> bool {
        self.lane == Lane::Vip
    }

    /// Priority-queue sort key `(band, timestamp)` for admission ordering.
    ///
    /// Lower keys precede higher keys: VIP (`0`), default or promoted/readmitted
    /// batch (`1`), and unpromoted batch (`2`). Ties preserve engine enqueue order.
    pub(crate) fn queue_key(
        &self,
        enqueued: Instant,
        readmitted: bool,
        now: Instant,
    ) -> (u8, Instant) {
        match self.lane {
            Lane::Vip => (BAND_VIP, enqueued),
            Lane::Default => (BAND_DEFAULT, enqueued),
            Lane::Batch => {
                if readmitted || self.batch_wait.is_zero() {
                    (BAND_DEFAULT, enqueued)
                } else if let Some(deadline) = enqueued.checked_add(self.batch_wait) {
                    if now >= deadline {
                        (BAND_DEFAULT, deadline)
                    } else {
                        (BAND_BATCH, enqueued)
                    }
                } else {
                    (BAND_BATCH, enqueued)
                }
            }
        }
    }

    /// Monotonic deadline (`enqueued + batch_wait`) at which a non-readmitted
    /// batch grant with a non-zero `batch_wait` enters the default band, or
    /// `None` for non-batch, readmitted, zero-delay, or overflowing waits.
    ///
    /// Because this method does not take `now`, callers scheduling a wake timer
    /// must filter past deadlines with `deadline > now`.
    pub(crate) fn promotion_deadline(
        &self,
        enqueued: Instant,
        readmitted: bool,
    ) -> Option<Instant> {
        if self.lane == Lane::Batch && !readmitted && !self.batch_wait.is_zero() {
            enqueued.checked_add(self.batch_wait)
        } else {
            None
        }
    }
}

/// Bounded per-scope policy and pacing-debt table owned by the rank-zero worker.
///
/// The worker counts physical concurrent seats and in-flight verification steps
/// directly; this table retains authoritative limits, monotonic revisions, and
/// exact nano-token debt across requests without locks or floating-point clocks.
pub(crate) struct Table {
    scopes: HashMap<Scope, ScopeState>,
    max_scopes: usize,
}

impl Default for Table {
    fn default() -> Self {
        Self::with_max_scopes(DEFAULT_MAX_SCOPES)
    }
}

impl fmt::Debug for Table {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Table")
            .field("len", &self.scopes.len())
            .field("max_scopes", &self.max_scopes)
            .finish()
    }
}

impl Table {
    /// Construct an empty table bounded to at most `max_scopes` distinct scopes.
    pub(crate) fn with_max_scopes(max_scopes: usize) -> Self {
        Self {
            scopes: HashMap::new(),
            max_scopes,
        }
    }

    /// Number of scopes currently retained in the table.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.scopes.len()
    }

    /// Whether no scopes are currently retained in the table.
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.scopes.is_empty()
    }

    /// Hard upper bound on distinct scopes retained simultaneously.
    #[cfg(test)]
    pub(crate) fn max_scopes(&self) -> usize {
        self.max_scopes
    }

    /// Record a verified grant at worker enqueue time.
    ///
    /// Rejects grants outside QoS v1 bounds, inconsistent same-revision limit
    /// snapshots, and inserts that exceed bounded capacity without partial
    /// mutation. Lower revisions never relax limits or reset debt. Existing
    /// scopes continue to update in place even at capacity.
    #[cfg(test)]
    pub(crate) fn observe(&mut self, grant: &Grant, now: Instant) -> Result<()> {
        validate_grant(grant)?;
        if let Some(state) = self.scopes.get_mut(&grant.scope) {
            return observe_existing(state, grant, now);
        }
        if self.scopes.len() >= self.max_scopes {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "QoS scope table capacity exceeded",
            ));
        }
        self.scopes
            .insert(grant.scope.clone(), ScopeState::new(grant, now));
        Ok(())
    }

    /// Record a verified grant at worker enqueue time with a worker live-scope
    /// predicate (which must also cover verified grants in transit between
    /// ingress and enqueue).
    ///
    /// When full, evicts only idle, unpaced, debt-free scopes whose
    /// [`SCOPE_EVICTION_GRACE`] window has elapsed and for which `is_live`
    /// returns `false`, failing closed with [`AdmissionError::Capacity`] if
    /// all retained scopes are still protected.
    pub(crate) fn observe_with_live(
        &mut self,
        grant: &Grant,
        now: Instant,
        mut is_live: impl FnMut(&Scope) -> bool,
    ) -> Result<()> {
        validate_grant(grant)?;
        if let Some(state) = self.scopes.get_mut(&grant.scope) {
            return observe_existing(state, grant, now);
        }
        if self.scopes.len() >= self.max_scopes {
            let _ = self.retain_live(now, &mut is_live);
            if self.scopes.len() >= self.max_scopes {
                return Err(Error::admission(
                    AdmissionError::Capacity,
                    "QoS scope table capacity exceeded",
                ));
            }
        }
        self.scopes
            .insert(grant.scope.clone(), ScopeState::new(grant, now));
        Ok(())
    }

    /// Evict idle, unpaced, debt-free scopes whose [`SCOPE_EVICTION_GRACE`]
    /// window has elapsed and for which `is_live` (covering worker active,
    /// parked, pending, retiring, and ingress-in-transit grants) returns `false`.
    /// Returns the number of evicted scopes.
    pub(crate) fn retain_live(
        &mut self,
        now: Instant,
        mut is_live: impl FnMut(&Scope) -> bool,
    ) -> usize {
        let before = self.scopes.len();
        self.scopes.retain(|scope, state| {
            state.is_paced(now)
                || state.is_debt_blocked(now)
                || now < state.evictable_after
                || is_live(scope)
        });
        before - self.scopes.len()
    }

    /// Whether a waiting request for `grant` may occupy an additional physical
    /// seat given `active_for_scope` currently seated peers in the same scope.
    ///
    /// Enforces only the scope's concurrency cap so prompt prefill, vision
    /// preparation, and cache restore are not blocked by output-token debt;
    /// output pacing and in-flight serialization are enforced in
    /// [`Table::can_sample`].
    pub(crate) fn can_admit(&self, grant: &Grant, active_for_scope: usize, _now: Instant) -> bool {
        let effective_cap = self
            .scopes
            .get(&grant.scope)
            .map_or(grant.max_concurrent, |state| state.max_concurrent);
        effective_cap.is_none_or(|cap| active_for_scope < usize::from(cap))
    }

    /// Whether a seated request for `grant` may be submitted to a sampling step
    /// given `other_flight`, which indicates any prior sample-capable step still
    /// in flight for the same scope.
    pub(crate) fn can_sample(&self, grant: &Grant, other_flight: bool, now: Instant) -> bool {
        if let Some(state) = self.scopes.get(&grant.scope) {
            if !state.is_paced(now) {
                true
            } else {
                !other_flight && !state.is_debt_blocked(now)
            }
        } else {
            let paced = [grant.rolling, grant.monthly]
                .into_iter()
                .flatten()
                .any(|window| now < window.until);
            !paced || !other_flight
        }
    }

    /// Charge `tokens` post-stop-trim accepted output tokens against `grant`'s
    /// scope at `now` when at least one throttle window is active.
    pub(crate) fn accepted(&mut self, grant: &Grant, tokens: usize, now: Instant) {
        if let Some(state) = self.scopes.get_mut(&grant.scope) {
            state.charge(tokens, now);
        }
    }

    /// Earliest instant at or after `now` when unpaid pacing debt for `grant`'s
    /// scope clears or its final active window expires.
    pub(crate) fn next_eligible(&self, grant: &Grant, now: Instant) -> Instant {
        match self.scopes.get(&grant.scope) {
            Some(state) if state.is_debt_blocked(now) => state.ready,
            _ => now,
        }
    }

    /// Whether `grant`'s scope currently has at least one unexpired throttle window.
    #[cfg(any(test, feature = "server"))]
    pub(crate) fn is_paced(&self, grant: &Grant, now: Instant) -> bool {
        if let Some(state) = self.scopes.get(&grant.scope) {
            state.is_paced(now)
        } else {
            [grant.rolling, grant.monthly]
                .into_iter()
                .flatten()
                .any(|window| now < window.until)
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct WindowSlot {
    window: Option<Window>,
    /// Earliest observation time at which this slot was seen as `None` under
    /// the current revision, rejecting delayed snapshots whose window would
    /// still have been active when absence was observed.
    absent_seen_at: Option<Instant>,
}

impl WindowSlot {
    fn from_grant(window: Option<Window>, now: Instant) -> Self {
        Self {
            window,
            absent_seen_at: window.is_none().then_some(now),
        }
    }

    fn merge_same_revision(self, incoming: Option<Window>, now: Instant) -> Result<Self> {
        match (self.window, incoming) {
            (Some(prev), Some(curr)) => {
                if prev == curr {
                    Ok(self)
                } else {
                    Err(Error::admission(
                        AdmissionError::Conflict,
                        "inconsistent QoS throttle window for revision",
                    ))
                }
            }
            (Some(prev), None) => {
                if prev.until <= now {
                    let absent_seen_at = Some(match self.absent_seen_at {
                        Some(earlier) => earlier.min(now),
                        None => now,
                    });
                    Ok(Self {
                        window: Some(prev),
                        absent_seen_at,
                    })
                } else {
                    Err(Error::admission(
                        AdmissionError::Conflict,
                        "active QoS throttle window missing for same revision",
                    ))
                }
            }
            (None, Some(curr)) => {
                let expired_before_absence = self
                    .absent_seen_at
                    .is_none_or(|absent_at| curr.until <= absent_at);
                if curr.until <= now && expired_before_absence {
                    Ok(Self {
                        window: Some(curr),
                        absent_seen_at: self.absent_seen_at,
                    })
                } else {
                    Err(Error::admission(
                        AdmissionError::Conflict,
                        "unexpected QoS throttle window for same revision",
                    ))
                }
            }
            (None, None) => {
                let absent_seen_at = Some(match self.absent_seen_at {
                    Some(earlier) => earlier.min(now),
                    None => now,
                });
                Ok(Self {
                    window: None,
                    absent_seen_at,
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Segment {
    start: Instant,
    end: Instant,
    tps: u32,
}

struct ScopeState {
    revision: u64,
    max_concurrent: Option<u16>,
    rolling: WindowSlot,
    monthly: WindowSlot,
    /// Unpaid accepted-token debt as of `charged_at`, stored in exact
    /// nano-tokens (`1 token = 1_000_000_000 nano-tokens`). Because
    /// `tps tokens/s == tps nano-tokens/ns`, settling over any nanosecond
    /// interval is exact integer multiplication with zero rounding drift.
    debt_nano_tokens: u128,
    charged_at: Instant,
    ready: Instant,
    evictable_after: Instant,
}

impl ScopeState {
    fn new(grant: &Grant, now: Instant) -> Self {
        Self {
            revision: grant.revision,
            max_concurrent: grant.max_concurrent,
            rolling: WindowSlot::from_grant(grant.rolling, now),
            monthly: WindowSlot::from_grant(grant.monthly, now),
            debt_nano_tokens: 0,
            charged_at: now,
            ready: now,
            evictable_after: now + SCOPE_EVICTION_GRACE,
        }
    }

    fn last_window_end(&self) -> Option<Instant> {
        match (self.rolling.window, self.monthly.window) {
            (Some(rolling), Some(monthly)) => Some(rolling.until.max(monthly.until)),
            (Some(window), None) | (None, Some(window)) => Some(window.until),
            (None, None) => None,
        }
    }

    fn is_paced(&self, now: Instant) -> bool {
        self.last_window_end().is_some_and(|end| now < end)
    }

    fn is_debt_blocked(&self, now: Instant) -> bool {
        self.debt_nano_tokens > 0 && self.is_paced(now) && now < self.ready
    }

    fn settle(&mut self, now: Instant) {
        if now <= self.charged_at {
            return;
        }
        if self.debt_nano_tokens == 0 || now >= self.ready || !self.is_paced(self.charged_at) {
            self.debt_nano_tokens = 0;
            self.charged_at = now;
            if self.ready < now {
                self.ready = now;
            }
            return;
        }
        let (segments, count) =
            active_segments(self.rolling.window, self.monthly.window, self.charged_at);
        let mut remaining = self.debt_nano_tokens;
        for seg in segments.into_iter().take(count).flatten() {
            if now <= seg.start {
                break;
            }
            let slice_end = now.min(seg.end);
            let elapsed_ns = slice_end.saturating_duration_since(seg.start).as_nanos();
            let paid = elapsed_ns.saturating_mul(u128::from(seg.tps));
            remaining = remaining.saturating_sub(paid);
        }
        self.debt_nano_tokens = remaining;
        self.charged_at = now;
        if self.debt_nano_tokens == 0 {
            self.ready = now;
        }
    }

    fn due(&self, start: Instant, mut debt: u128) -> Instant {
        if debt == 0 {
            return start;
        }
        let (segments, count) = active_segments(self.rolling.window, self.monthly.window, start);
        let mut cursor = start;
        for seg in segments.into_iter().take(count).flatten() {
            let span_ns = seg.end.saturating_duration_since(seg.start).as_nanos();
            let rate = u128::from(seg.tps);
            let capacity = span_ns.saturating_mul(rate);
            if debt <= capacity {
                let need_ns = debt.div_ceil(rate);
                return duration_from_nanos(need_ns)
                    .and_then(|delta| seg.start.checked_add(delta))
                    .map_or(seg.end, |due| due.min(seg.end));
            }
            debt -= capacity;
            cursor = seg.end;
        }
        cursor
    }

    fn apply_new_revision(&mut self, grant: &Grant, now: Instant) {
        let effective_now = now.max(self.charged_at);
        self.settle(effective_now);
        self.revision = grant.revision;
        self.max_concurrent = grant.max_concurrent;
        self.rolling = WindowSlot::from_grant(grant.rolling, effective_now);
        self.monthly = WindowSlot::from_grant(grant.monthly, effective_now);
        if self.is_paced(effective_now) {
            self.ready = self.due(effective_now, self.debt_nano_tokens);
        } else {
            self.debt_nano_tokens = 0;
            self.ready = effective_now;
        }
    }

    fn charge(&mut self, tokens: usize, now: Instant) {
        let effective_now = now.max(self.charged_at);
        if !self.is_paced(effective_now) {
            if effective_now >= self.ready {
                self.debt_nano_tokens = 0;
                self.charged_at = effective_now;
                self.ready = effective_now;
            }
            return;
        }
        if tokens == 0 {
            return;
        }
        self.settle(effective_now);
        let added = (tokens as u128).saturating_mul(NANOS_PER_SEC);
        self.debt_nano_tokens = self.debt_nano_tokens.saturating_add(added);
        self.ready = self.due(effective_now, self.debt_nano_tokens);
    }
}

fn is_valid_v1_name(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    if !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..].iter().all(|&byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'/' | b'-')
    })
}

fn validate_grant(grant: &Grant) -> Result<()> {
    if !is_valid_v1_name(&grant.scope.model) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "QoS grant model must be a valid v1 identifier",
        ));
    }
    if !is_valid_v1_name(&grant.audience) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "QoS grant audience must be a valid v1 identifier",
        ));
    }
    if grant.revision > MAX_REVISION {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "QoS grant revision exceeds v1 maximum",
        ));
    }
    match grant.lane {
        Lane::Batch => {
            if grant.batch_wait.subsec_nanos() != 0
                || grant.batch_wait.as_secs() > MAX_BATCH_WAIT_SECS
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "QoS batch_wait must be whole seconds in 0..=86400",
                ));
            }
        }
        Lane::Vip | Lane::Default => {
            if !grant.batch_wait.is_zero() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "QoS batch_wait must be zero outside the batch lane",
                ));
            }
        }
    }
    if grant.max_concurrent == Some(0) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "QoS max_concurrent must be at least 1",
        ));
    }
    if let Some(window) = grant.rolling
        && !(1..=MAX_TPS).contains(&window.tps)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "QoS rolling window tps must be in 1..=1000000",
        ));
    }
    if let Some(window) = grant.monthly
        && !(1..=MAX_TPS).contains(&window.tps)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "QoS monthly window tps must be in 1..=1000000",
        ));
    }
    Ok(())
}

fn observe_existing(state: &mut ScopeState, grant: &Grant, now: Instant) -> Result<()> {
    let next_evictable = now + SCOPE_EVICTION_GRACE;
    match grant.revision.cmp(&state.revision) {
        Ordering::Greater => {
            state.apply_new_revision(grant, now);
            state.evictable_after = state.evictable_after.max(next_evictable);
            Ok(())
        }
        Ordering::Equal => {
            if grant.max_concurrent != state.max_concurrent {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "inconsistent QoS max_concurrent for revision",
                ));
            }
            let rolling = state.rolling.merge_same_revision(grant.rolling, now)?;
            let monthly = state.monthly.merge_same_revision(grant.monthly, now)?;
            state.rolling = rolling;
            state.monthly = monthly;
            state.evictable_after = state.evictable_after.max(next_evictable);
            Ok(())
        }
        Ordering::Less => {
            // Lower revisions never relax limits, reset debt, or overwrite newer
            // snapshots.
            Ok(())
        }
    }
}

fn active_segments(
    rolling: Option<Window>,
    monthly: Option<Window>,
    start: Instant,
) -> ([Option<Segment>; 2], usize) {
    let rolling = rolling.filter(|window| window.until > start);
    let monthly = monthly.filter(|window| window.until > start);
    match (rolling, monthly) {
        (None, None) => ([None, None], 0),
        (Some(window), None) | (None, Some(window)) => (
            [
                Some(Segment {
                    start,
                    end: window.until,
                    tps: window.tps,
                }),
                None,
            ],
            1,
        ),
        (Some(a), Some(b)) => {
            let (first_window, second_window) = if a.until <= b.until { (a, b) } else { (b, a) };
            let first = Segment {
                start,
                end: first_window.until,
                tps: first_window.tps.min(second_window.tps),
            };
            if first_window.until < second_window.until {
                let second = Segment {
                    start: first_window.until,
                    end: second_window.until,
                    tps: second_window.tps,
                };
                ([Some(first), Some(second)], 2)
            } else {
                ([Some(first), None], 1)
            }
        }
    }
}

fn duration_from_nanos(nanos: u128) -> Option<Duration> {
    let secs = u64::try_from(nanos / NANOS_PER_SEC).ok()?;
    let subsec_nanos = (nanos % NANOS_PER_SEC) as u32;
    Some(Duration::new(secs, subsec_nanos))
}
