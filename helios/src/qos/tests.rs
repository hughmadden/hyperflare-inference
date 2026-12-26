/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

const CONFORMANCE_JSON: &str = include_str!("conformance.json");
const CONFORMANCE_SHA256: &str =
    "e5bd499ab91f736d5b7eaf1c7a477f954b58b4e669583b043ed6e3157f0b9634";
const CONFORMANCE_EPOCH_SECS: u64 = 1000;

fn subject_from_label(label: &str) -> [u8; 16] {
    let digest = Sha256::digest(label.as_bytes());
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    out
}

fn test_scope(subject_label: &str, model: &str) -> Scope {
    Scope {
        subject: subject_from_label(subject_label),
        model: Arc::from(model),
    }
}

fn test_grant(subject_label: &str, model: &str) -> Grant {
    Grant {
        scope: test_scope(subject_label, model),
        revision: 1,
        lane: Lane::Default,
        batch_wait: Duration::ZERO,
        max_concurrent: None,
        rolling: None,
        monthly: None,
        audience: Arc::from("boot-audience-test"),
        nonce: [0x11; 16],
    }
}

struct RequestEntry {
    id: String,
    grant: Grant,
    enqueued: Instant,
    seq: u64,
    readmitted: bool,
}

/// Minimal rank-zero scheduling harness exercising the production `qos` types,
/// queue ordering, physical-seat accounting, VIP headroom, and debt pacing.
struct ConformanceDriver {
    table: Table,
    slots: usize,
    vip_slots: usize,
    base: Instant,
    now: Instant,
    next_seq: u64,
    active: Vec<RequestEntry>,
    waiting: Vec<RequestEntry>,
    flights_by_scope: HashMap<Scope, usize>,
}

impl ConformanceDriver {
    fn new(slots: usize, vip_slots: usize) -> Self {
        let base = Instant::now();
        Self {
            table: Table::default(),
            slots,
            vip_slots,
            base,
            now: base,
            next_seq: 0,
            active: Vec::new(),
            waiting: Vec::new(),
            flights_by_scope: HashMap::new(),
        }
    }

    fn set_elapsed_ms(&mut self, elapsed_ms: u64) {
        self.now = self.base + Duration::from_millis(elapsed_ms);
    }

    fn instant_from_epoch_secs(&self, epoch_secs: u64) -> Instant {
        assert!(
            epoch_secs >= CONFORMANCE_EPOCH_SECS,
            "conformance fixture epoch {epoch_secs} precedes baseline {CONFORMANCE_EPOCH_SECS}"
        );
        self.base + Duration::from_secs(epoch_secs - CONFORMANCE_EPOCH_SECS)
    }

    fn add(&mut self, id: String, grant: Grant) -> Result<()> {
        self.table.observe(&grant, self.now)?;
        let seq = self.next_seq;
        self.next_seq += 1;
        self.waiting.push(RequestEntry {
            id,
            grant,
            enqueued: self.now,
            seq,
            readmitted: false,
        });
        Ok(())
    }

    fn abort(&mut self, id: &str) -> bool {
        if let Some(pos) = self.active.iter().position(|entry| entry.id == id) {
            self.active.remove(pos);
            return true;
        }
        if let Some(pos) = self.waiting.iter().position(|entry| entry.id == id) {
            self.waiting.remove(pos);
            return true;
        }
        false
    }

    fn active_for_scope(&self, scope: &Scope) -> usize {
        self.active
            .iter()
            .filter(|entry| &entry.grant.scope == scope)
            .count()
    }

    fn reserved_for_vip(&self, grant: &Grant) -> bool {
        let non_vip_limit = self.slots.saturating_sub(self.vip_slots);
        let active_non_vip = self.active.iter().filter(|entry| !entry.grant.vip()).count();
        !grant.vip() && self.active.len() >= non_vip_limit && active_non_vip >= non_vip_limit
    }

    fn has_other_flight(&self, scope: &Scope) -> bool {
        self.flights_by_scope.get(scope).copied().unwrap_or(0) > 0
    }

    fn schedule_step(&mut self) -> (Vec<String>, HashSet<Scope>) {
        let now = self.now;
        self.active
            .sort_by_key(|entry| (entry.grant.queue_key(entry.enqueued, true, now), entry.seq));

        let mut dispatched = Vec::new();
        let mut step_scopes = HashSet::new();

        for entry in &self.active {
            let other_flight = self.has_other_flight(&entry.grant.scope);
            if self.table.can_sample(&entry.grant, other_flight, now) {
                dispatched.push(entry.id.clone());
                step_scopes.insert(entry.grant.scope.clone());
            }
        }

        self.waiting.sort_by_key(|entry| {
            (
                entry.grant.queue_key(entry.enqueued, entry.readmitted, now),
                entry.seq,
            )
        });

        let mut remaining_waiting = Vec::with_capacity(self.waiting.len());
        let waiting = std::mem::take(&mut self.waiting);
        for mut entry in waiting {
            if self.active.len() < self.slots && !self.reserved_for_vip(&entry.grant) {
                let active_count = self.active_for_scope(&entry.grant.scope);
                let other_flight = self.has_other_flight(&entry.grant.scope);
                if self.table.can_admit(&entry.grant, active_count, now)
                    && self.table.can_sample(&entry.grant, other_flight, now)
                {
                    entry.readmitted = true;
                    dispatched.push(entry.id.clone());
                    step_scopes.insert(entry.grant.scope.clone());
                    self.active.push(entry);
                    continue;
                }
            }
            remaining_waiting.push(entry);
        }
        self.waiting = remaining_waiting;

        for scope in &step_scopes {
            *self.flights_by_scope.entry(scope.clone()).or_insert(0) += 1;
        }
        (dispatched, step_scopes)
    }

    fn finish_step(&mut self, step_scopes: &HashSet<Scope>, accepted: &[(&str, usize)]) {
        for scope in step_scopes {
            if let Some(count) = self.flights_by_scope.get_mut(scope) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.flights_by_scope.remove(scope);
                }
            }
        }
        for &(id, tokens) in accepted {
            let grant = self
                .active
                .iter()
                .find(|entry| entry.id == id)
                .map(|entry| entry.grant.clone())
                .expect("accepted token output must belong to a scheduled request");
            self.table.accepted(&grant, tokens, self.now);
        }
    }

    fn step(&mut self, accepted: &[(&str, usize)]) -> Vec<String> {
        let (dispatched, step_scopes) = self.schedule_step();
        self.finish_step(&step_scopes, accepted);
        dispatched
    }
}

fn parse_window(driver: &ConformanceDriver, value: Option<&Value>) -> Option<Window> {
    let obj = value.and_then(Value::as_object)?;
    let tps = u32::try_from(obj["tps"].as_u64().expect("integer tps")).expect("u32 tps");
    let until = driver.instant_from_epoch_secs(obj["until"].as_u64().expect("integer until"));
    Some(Window { tps, until })
}

fn parse_grant(driver: &ConformanceDriver, id: &str, overrides: &Value) -> Grant {
    let map = overrides.as_object().expect("overrides object");
    let subject = map.get("subject").and_then(Value::as_str).unwrap_or(id);
    let model = map.get("model").and_then(Value::as_str).unwrap_or("X");
    let revision = map.get("revision").and_then(Value::as_u64).unwrap_or(1);
    let lane = match map.get("lane").and_then(Value::as_str).unwrap_or("default") {
        "vip" => Lane::Vip,
        "default" => Lane::Default,
        "batch" => Lane::Batch,
        other => panic!("unexpected conformance lane {other}"),
    };
    let batch_wait = Duration::from_secs(map.get("batch_wait_s").and_then(Value::as_u64).unwrap_or(0));
    let max_concurrent = map
        .get("max_concurrent")
        .and_then(Value::as_u64)
        .map(|value| u16::try_from(value).expect("u16 max_concurrent"));
    let rolling = parse_window(driver, map.get("rolling_5h"));
    let monthly = parse_window(driver, map.get("monthly"));

    let mut grant = test_grant(subject, model);
    grant.revision = revision;
    grant.lane = lane;
    grant.batch_wait = batch_wait;
    grant.max_concurrent = max_concurrent;
    grant.rolling = rolling;
    grant.monthly = monthly;
    grant
}

#[test]
fn conformance_fixture_matches_normative_sha256_and_replays_all_vectors() {
    let digest = Sha256::digest(CONFORMANCE_JSON.as_bytes());
    let mut actual_hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(actual_hex, "{byte:02x}");
    }
    assert_eq!(actual_hex, CONFORMANCE_SHA256);

    let root: Value = serde_json::from_str(CONFORMANCE_JSON).expect("valid conformance json");
    assert_eq!(root["version"].as_u64(), Some(1));
    let cases = root["cases"].as_array().expect("conformance cases");
    assert_eq!(cases.len(), 4);

    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let slots = usize::try_from(case["slots"].as_u64().expect("slots")).unwrap();
        let vip_slots = usize::try_from(case["vip_slots"].as_u64().expect("vip_slots")).unwrap();
        let mut driver = ConformanceDriver::new(slots, vip_slots);

        for event in case["events"].as_array().expect("events") {
            let items = event.as_array().expect("event tuple");
            let elapsed_ms = items[0].as_u64().expect("elapsed_ms");
            driver.set_elapsed_ms(elapsed_ms);
            match items[1].as_str().expect("action") {
                "add" => {
                    let id = items[2].as_str().expect("request id").to_owned();
                    let grant = parse_grant(&driver, &id, &items[3]);
                    driver
                        .add(id, grant)
                        .unwrap_or_else(|err| panic!("case {name} add failed: {err}"));
                }
                "abort" => {
                    let id = items[2].as_str().expect("request id");
                    assert!(
                        driver.abort(id),
                        "case {name} at {elapsed_ms} ms failed to abort {id}"
                    );
                }
                "step" => {
                    let expected: Vec<String> = items[2]
                        .as_array()
                        .expect("expected dispatch list")
                        .iter()
                        .map(|v| v.as_str().expect("request id").to_owned())
                        .collect();
                    let accepted_pairs: Vec<(String, usize)> = items
                        .get(3)
                        .and_then(Value::as_object)
                        .map(|obj| {
                            obj.iter()
                                .map(|(id, count)| {
                                    (
                                        id.clone(),
                                        usize::try_from(count.as_u64().expect("token count"))
                                            .unwrap(),
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let accepted_refs: Vec<(&str, usize)> = accepted_pairs
                        .iter()
                        .map(|(id, count)| (id.as_str(), *count))
                        .collect();
                    let actual = driver.step(&accepted_refs);
                    assert_eq!(
                        actual, expected,
                        "case {name} at {elapsed_ms} ms dispatch mismatch"
                    );
                }
                other => panic!("unexpected conformance action {other}"),
            }
        }
    }
}

#[test]
fn queue_key_covers_bands_batch_promotion_readmission_and_overflow() {
    let t0 = Instant::now();
    let mut vip = test_grant("v", "flash");
    vip.lane = Lane::Vip;
    assert!(vip.vip());
    assert_eq!(vip.queue_key(t0, false, t0), (0, t0));
    assert_eq!(vip.queue_key(t0, true, t0 + Duration::from_secs(10)), (0, t0));
    assert_eq!(vip.promotion_deadline(t0, false), None);

    let default_grant = test_grant("d", "flash");
    assert!(!default_grant.vip());
    assert_eq!(default_grant.queue_key(t0, false, t0), (1, t0));
    assert_eq!(
        default_grant.queue_key(t0, true, t0 + Duration::from_secs(10)),
        (1, t0)
    );
    assert_eq!(default_grant.promotion_deadline(t0, false), None);

    // Zero-delay batch promotes immediately into the default band.
    let mut zero_batch = test_grant("bz", "flash");
    zero_batch.lane = Lane::Batch;
    zero_batch.batch_wait = Duration::ZERO;
    assert!(!zero_batch.vip());
    assert_eq!(zero_batch.queue_key(t0, false, t0), (1, t0));
    assert_eq!(zero_batch.promotion_deadline(t0, false), None);

    // Delayed batch stays in band 2 before deadline, promotes at deadline (not observation time).
    let mut batch = test_grant("b", "flash");
    batch.lane = Lane::Batch;
    batch.batch_wait = Duration::from_secs(5);
    let deadline = t0 + Duration::from_secs(5);
    assert_eq!(batch.promotion_deadline(t0, false), Some(deadline));
    assert_eq!(batch.promotion_deadline(t0, true), None);
    // Callers scheduling a wake timer filter past deadlines with `deadline > now`.
    assert!(
        batch
            .promotion_deadline(t0, false)
            .is_some_and(|d| d > t0 + Duration::from_millis(4999))
    );
    assert!(
        !batch
            .promotion_deadline(t0, false)
            .is_some_and(|d| d > deadline)
    );
    assert!(
        !batch
            .promotion_deadline(t0, false)
            .is_some_and(|d| d > t0 + Duration::from_secs(6))
    );

    assert_eq!(batch.queue_key(t0, false, t0), (2, t0));
    assert_eq!(
        batch.queue_key(t0, false, t0 + Duration::from_millis(4999)),
        (2, t0)
    );
    assert_eq!(batch.queue_key(t0, false, deadline), (1, deadline));
    assert_eq!(
        batch.queue_key(t0, false, t0 + Duration::from_secs(8)),
        (1, deadline)
    );

    // Before promotion (t = 4 s), default N queued at t = 2 s precedes batch B queued at t = 0.
    let n_key = default_grant.queue_key(t0 + Duration::from_secs(2), false, t0 + Duration::from_secs(4));
    let b_key = batch.queue_key(t0, false, t0 + Duration::from_secs(4));
    assert!(n_key < b_key);

    // Once admitted and later preempted (readmitted = true), batch stays ordinary work
    // at its preserved enqueue time without reapplying batch_wait.
    assert_eq!(
        batch.queue_key(t0, true, t0 + Duration::from_secs(1)),
        (1, t0)
    );
    assert_eq!(
        batch.queue_key(t0, true, t0 + Duration::from_secs(10)),
        (1, t0)
    );

    // Overflowing batch_wait must never panic.
    let mut huge_batch = test_grant("bh", "flash");
    huge_batch.lane = Lane::Batch;
    huge_batch.batch_wait = Duration::MAX;
    assert_eq!(huge_batch.queue_key(t0, false, t0), (2, t0));
    assert_eq!(huge_batch.promotion_deadline(t0, false), None);
}

#[test]
fn revision_monotonicity_and_same_revision_snapshot_consistency() {
    let t0 = Instant::now();
    let mut table = Table::default();

    // Revision 0 is valid.
    let mut rev0 = test_grant("keyA", "flash");
    rev0.revision = 0;
    rev0.max_concurrent = Some(2);
    table.observe(&rev0, t0).unwrap();
    assert!(table.can_admit(&rev0, 1, t0));
    assert!(!table.can_admit(&rev0, 2, t0));

    // Newer revision 5 tightens cap and activates a rolling window.
    let w5 = Window {
        tps: 2,
        until: t0 + Duration::from_secs(10),
    };
    let mut rev5 = test_grant("keyA", "flash");
    rev5.revision = 5;
    rev5.max_concurrent = Some(1);
    rev5.rolling = Some(w5);
    table.observe(&rev5, t0).unwrap();
    assert!(!table.can_admit(&rev5, 1, t0));

    // Charge 2 tokens -> ready at t0 + 1 s.
    table.accepted(&rev5, 2, t0);
    assert_eq!(table.next_eligible(&rev5, t0), t0 + Duration::from_secs(1));

    // Lower revision 4 must never relax cap, lift windows, or clear debt.
    let mut rev4 = test_grant("keyA", "flash");
    rev4.revision = 4;
    rev4.max_concurrent = Some(10);
    rev4.rolling = None;
    table.observe(&rev4, t0 + Duration::from_millis(200)).unwrap();
    assert!(!table.can_admit(&rev4, 1, t0 + Duration::from_secs(1)));
    assert!(table.can_admit(&rev4, 0, t0 + Duration::from_millis(999)));
    assert!(!table.can_sample(&rev4, false, t0 + Duration::from_millis(999)));
    assert!(table.can_sample(&rev4, false, t0 + Duration::from_secs(1)));
    assert_eq!(
        table.next_eligible(&rev4, t0 + Duration::from_millis(200)),
        t0 + Duration::from_secs(1)
    );

    // Same revision 5 allows varying lane and batch_wait.
    let mut rev5_batch = rev5.clone();
    rev5_batch.lane = Lane::Batch;
    rev5_batch.batch_wait = Duration::from_secs(30);
    table.observe(&rev5_batch, t0 + Duration::from_millis(500)).unwrap();

    let mut rev5_vip = rev5.clone();
    rev5_vip.lane = Lane::Vip;
    rev5_vip.batch_wait = Duration::ZERO;
    table.observe(&rev5_vip, t0 + Duration::from_millis(600)).unwrap();

    // Same revision rejects inconsistent max_concurrent.
    let mut bad_cap = rev5.clone();
    bad_cap.max_concurrent = Some(2);
    assert!(matches!(
        table.observe(&bad_cap, t0 + Duration::from_secs(1)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));

    // Same revision rejects missing active window while t < until.
    let mut missing_active = rev5.clone();
    missing_active.rolling = None;
    assert!(matches!(
        table.observe(&missing_active, t0 + Duration::from_secs(9)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));

    // Same revision rejects mutated window parameters without partial mutation.
    let mut bad_window = rev5.clone();
    bad_window.rolling = Some(Window {
        tps: 3,
        until: w5.until,
    });
    assert!(matches!(
        table.observe(&bad_window, t0 + Duration::from_secs(9)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));

    // Same revision rejects unexpected active monthly window.
    let mut unexpected_monthly = rev5.clone();
    unexpected_monthly.monthly = Some(Window {
        tps: 5,
        until: t0 + Duration::from_secs(20),
    });
    assert!(matches!(
        table.observe(&unexpected_monthly, t0 + Duration::from_secs(9)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));

    // Once rolling expires at t0 + 10 s, same revision may omit it.
    let mut expired_absent = rev5.clone();
    expired_absent.rolling = None;
    table.observe(&expired_absent, t0 + Duration::from_secs(10)).unwrap();

    // An in-flight grant of the same revision carrying the original expired window still matches,
    // while a conflicting expired window is still rejected.
    table.observe(&rev5, t0 + Duration::from_secs(11)).unwrap();
    assert!(matches!(
        table.observe(&bad_window, t0 + Duration::from_secs(11)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));

    // Delayed out-of-order check on a fresh scope: None observed at t0 + 5 s rejects a late
    // arrival claiming a window that was still active at t0 + 5 s, but accepts one that expired
    // at or before t0 + 5 s.
    let mut fresh_none = test_grant("keyB", "flash");
    fresh_none.revision = 3;
    table.observe(&fresh_none, t0 + Duration::from_secs(5)).unwrap();

    let mut delayed_inconsistent = fresh_none.clone();
    delayed_inconsistent.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(6),
    });
    assert!(matches!(
        table.observe(&delayed_inconsistent, t0 + Duration::from_secs(7)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));

    let mut delayed_expired = fresh_none.clone();
    delayed_expired.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(5),
    });
    table.observe(&delayed_expired, t0 + Duration::from_secs(7)).unwrap();
}

#[test]
fn fractional_nano_token_debt_repricing_and_window_extensions() {
    let t0 = Instant::now();
    let mut table = Table::default();

    // Non-divisible rate (tps = 3): settling mid-debt at sub-token intervals must preserve exact
    // fractional nano-tokens with zero drift.
    let mut g = test_grant("frac", "flash");
    g.rolling = Some(Window {
        tps: 3,
        until: t0 + Duration::from_secs(60),
    });
    table.observe(&g, t0).unwrap();

    // Charge 1 token at t0 -> ready = ceil(1e9 / 3) = 333_333_334 ns.
    table.accepted(&g, 1, t0);
    assert_eq!(
        table.next_eligible(&g, t0),
        t0 + Duration::from_nanos(333_333_334)
    );
    assert!(!table.can_sample(&g, false, t0 + Duration::from_nanos(333_333_333)));
    assert!(table.can_sample(&g, false, t0 + Duration::from_nanos(333_333_334)));

    // Charge a second token 1 ns before ready: remaining debt is exactly 1 nano-token,
    // so new total debt is 1_000_000_001 nano-tokens and ready is exactly ceil(2e9 / 3) = 666_666_667 ns.
    table.accepted(&g, 1, t0 + Duration::from_nanos(333_333_333));
    assert_eq!(
        table.next_eligible(&g, t0 + Duration::from_nanos(333_333_333)),
        t0 + Duration::from_nanos(666_666_667)
    );

    // Charge a third token at t0 + 500_000_000 ns -> exact cumulative ready = 1_000_000_000 ns.
    table.accepted(&g, 1, t0 + Duration::from_millis(500));
    assert_eq!(
        table.next_eligible(&g, t0 + Duration::from_millis(500)),
        t0 + Duration::from_secs(1)
    );

    // Extending a rolling window before the old deadline preserves unpaid burst debt that
    // exceeded the old window's duration.
    let mut ext1 = test_grant("ext", "flash");
    ext1.revision = 1;
    ext1.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(1),
    });
    table.observe(&ext1, t0).unwrap();
    table.accepted(&ext1, 5, t0);
    assert_eq!(table.next_eligible(&ext1, t0), t0 + Duration::from_secs(1));

    let mut ext2 = ext1.clone();
    ext2.revision = 2;
    ext2.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(20),
    });
    table.observe(&ext2, t0 + Duration::from_millis(500)).unwrap();
    assert_eq!(
        table.next_eligible(&ext2, t0 + Duration::from_millis(500)),
        t0 + Duration::from_secs(5)
    );
    assert!(table.can_admit(&ext2, 0, t0 + Duration::from_millis(4999)));
    assert!(!table.can_sample(&ext2, false, t0 + Duration::from_millis(4999)));
    assert!(table.can_sample(&ext2, false, t0 + Duration::from_secs(5)));

    // Lifting throttle early on a newer revision clears remaining debt immediately.
    let mut lifted = ext2.clone();
    lifted.revision = 3;
    lifted.rolling = None;
    table.observe(&lifted, t0 + Duration::from_secs(1)).unwrap();
    assert!(!table.is_paced(&lifted, t0 + Duration::from_secs(1)));
    assert_eq!(
        table.next_eligible(&lifted, t0 + Duration::from_secs(1)),
        t0 + Duration::from_secs(1)
    );
    assert!(table.can_sample(&lifted, true, t0 + Duration::from_secs(1)));

    // Repricing when a newer revision adds a slower overlapping window and then changes rate.
    let mut two_win = test_grant("two", "flash");
    two_win.revision = 1;
    two_win.rolling = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(10),
    });
    table.observe(&two_win, t0).unwrap();
    table.accepted(&two_win, 5, t0); // ready = t0 + 2.5 s
    assert_eq!(
        table.next_eligible(&two_win, t0),
        t0 + Duration::from_millis(2500)
    );

    let mut two_win_v2 = two_win.clone();
    two_win_v2.revision = 2;
    two_win_v2.monthly = Some(Window {
        tps: 1,
        until: t0 + Duration::from_millis(2500),
    });
    // At t0 + 0.5 s: 1 token paid at 2 t/s -> 4 tokens left; next 2 s at 1 t/s pays 2 tokens,
    // remaining 2 tokens at 2 t/s take 1 s -> ready = t0 + 3.5 s.
    table.observe(&two_win_v2, t0 + Duration::from_millis(500)).unwrap();
    assert_eq!(
        table.next_eligible(&two_win_v2, t0 + Duration::from_millis(500)),
        t0 + Duration::from_millis(3500)
    );

    // Faster window expiring before slower window keeps the slower rate throughout.
    let mut fast_first = test_grant("fast_first", "flash");
    fast_first.rolling = Some(Window {
        tps: 25,
        until: t0 + Duration::from_secs(1),
    });
    fast_first.monthly = Some(Window {
        tps: 8,
        until: t0 + Duration::from_secs(4),
    });
    table.observe(&fast_first, t0).unwrap();
    table.accepted(&fast_first, 16, t0);
    assert_eq!(
        table.next_eligible(&fast_first, t0),
        t0 + Duration::from_secs(2)
    );

    // Equal-expiry overlapping windows apply min(tps) across the shared interval.
    let mut equal_end = test_grant("equal_end", "flash");
    equal_end.rolling = Some(Window {
        tps: 25,
        until: t0 + Duration::from_secs(4),
    });
    equal_end.monthly = Some(Window {
        tps: 8,
        until: t0 + Duration::from_secs(4),
    });
    table.observe(&equal_end, t0).unwrap();
    table.accepted(&equal_end, 16, t0);
    assert_eq!(
        table.next_eligible(&equal_end, t0),
        t0 + Duration::from_secs(2)
    );

    // Zero-token accepted calls are no-ops, and accepted calls after window expiry add no debt.
    table.accepted(&equal_end, 0, t0 + Duration::from_secs(1));
    assert_eq!(
        table.next_eligible(&equal_end, t0 + Duration::from_secs(1)),
        t0 + Duration::from_secs(2)
    );
    table.accepted(&equal_end, 50, t0 + Duration::from_secs(4));
    assert!(!table.is_paced(&equal_end, t0 + Duration::from_secs(4)));
    assert_eq!(
        table.next_eligible(&equal_end, t0 + Duration::from_secs(4)),
        t0 + Duration::from_secs(4)
    );

    // Exact expiry boundary: a newer revision arriving at old_window.until clears leftover
    // burst debt, whereas arriving 1 ns earlier carries the remaining debt forward.
    let mut expire_exact = test_grant("expire_exact", "flash");
    expire_exact.revision = 1;
    expire_exact.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(4),
    });
    table.observe(&expire_exact, t0).unwrap();
    table.accepted(&expire_exact, 10, t0);
    assert_eq!(
        table.next_eligible(&expire_exact, t0),
        t0 + Duration::from_secs(4)
    );
    let mut expire_exact_v2 = expire_exact.clone();
    expire_exact_v2.revision = 2;
    expire_exact_v2.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(20),
    });
    table
        .observe(&expire_exact_v2, t0 + Duration::from_secs(4))
        .unwrap();
    assert_eq!(
        table.next_eligible(&expire_exact_v2, t0 + Duration::from_secs(4)),
        t0 + Duration::from_secs(4)
    );

    let mut before_exact = test_grant("before_exact", "flash");
    before_exact.revision = 1;
    before_exact.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(4),
    });
    table.observe(&before_exact, t0).unwrap();
    table.accepted(&before_exact, 10, t0);
    let mut before_exact_v2 = before_exact.clone();
    before_exact_v2.revision = 2;
    before_exact_v2.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(20),
    });
    let one_ns_before = t0 + Duration::from_secs(4) - Duration::from_nanos(1);
    table.observe(&before_exact_v2, one_ns_before).unwrap();
    assert_eq!(
        table.next_eligible(&before_exact_v2, one_ns_before),
        t0 + Duration::from_secs(10)
    );
}

#[test]
fn debt_persists_across_requests_and_inflight_gating_drains_prethrottle_steps() {
    let mut driver = ConformanceDriver::new(5, 0);

    // Unthrottled request launches two overlapping flights, then a newer grant activates pacing.
    let first = test_grant("key", "X");
    driver.add("first".into(), first.clone()).unwrap();
    driver.set_elapsed_ms(2000);
    let (batch1, scopes1) = driver.schedule_step();
    let (batch2, scopes2) = driver.schedule_step();
    assert_eq!(batch1, vec!["first"]);
    assert_eq!(batch2, vec!["first"]);

    let mut next = test_grant("key", "X");
    next.revision = 2;
    next.monthly = Some(Window {
        tps: 1,
        until: driver.instant_from_epoch_secs(1200),
    });
    driver.add("next".into(), next.clone()).unwrap();
    driver.add("other".into(), test_grant("other", "X")).unwrap();

    // While both pre-throttle flights are in progress, only unrelated scope runs.
    assert_eq!(driver.step(&[]), vec!["other"]);

    // First flight completes with 1 token and `first` aborts, leaving second flight pending.
    driver.finish_step(&scopes1, &[("first", 1)]);
    assert!(driver.abort("first"));

    // Even after debt clears at t = 3000 ms, the second prior flight still blocks sampling.
    driver.set_elapsed_ms(3000);
    assert_eq!(driver.step(&[]), vec!["other"]);

    // Draining the second flight unblocks `next`.
    driver.finish_step(&scopes2, &[]);
    assert_eq!(driver.step(&[]), vec!["other", "next"]);

    // Debt also survives when the last active request finishes before a new request arrives.
    let mut carry = ConformanceDriver::new(2, 0);
    let mut a = test_grant("user", "X");
    a.monthly = Some(Window {
        tps: 2,
        until: carry.instant_from_epoch_secs(1100),
    });
    carry.add("A".into(), a.clone()).unwrap();
    assert_eq!(carry.step(&[("A", 1)]), vec!["A"]);
    assert!(carry.abort("A"));

    carry.set_elapsed_ms(100);
    let mut b = a;
    b.revision = 2;
    carry.add("B".into(), b).unwrap();
    assert_eq!(carry.step(&[]), Vec::<String>::new());

    carry.add("C".into(), test_grant("C", "X")).unwrap();
    assert_eq!(carry.step(&[]), vec!["C"]);

    carry.set_elapsed_ms(500);
    assert_eq!(carry.step(&[]), vec!["C", "B"]);
}

#[test]
fn lowered_cap_grandfathers_running_work_and_freezes_new_admissions() {
    let mut driver = ConformanceDriver::new(4, 0);
    driver.add("A".into(), test_grant("user", "X")).unwrap();
    driver.add("B".into(), test_grant("user", "X")).unwrap();
    assert_eq!(driver.step(&[]), vec!["A", "B"]);

    let mut c = test_grant("user", "X");
    c.revision = 2;
    c.lane = Lane::Vip;
    c.max_concurrent = Some(1);
    driver.add("C".into(), c).unwrap();

    // Both A and B continue sampling while C stays queued until active < 1.
    assert_eq!(driver.step(&[]), vec!["A", "B"]);
    assert!(driver.abort("A"));
    assert_eq!(driver.step(&[]), vec!["B"]);
    assert!(driver.abort("B"));
    assert_eq!(driver.step(&[]), vec!["C"]);
}

#[test]
fn can_admit_enforces_concurrency_without_blocking_prompt_admission_on_debt() {
    let t0 = Instant::now();
    let mut table = Table::default();

    let mut g1 = test_grant("keyA", "flash");
    g1.max_concurrent = Some(2);
    g1.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(60),
    });
    table.observe(&g1, t0).unwrap();
    table.accepted(&g1, 5, t0);

    let mut g2 = g1.clone();
    g2.nonce = [0x22; 16];
    let t_debt = t0 + Duration::from_millis(100);
    // Output-token debt blocks sampling, not prompt admission below max_concurrent.
    assert!(table.can_admit(&g2, 0, t_debt));
    assert!(table.can_admit(&g2, 1, t_debt));
    assert!(!table.can_admit(&g2, 2, t_debt));
    assert!(!table.can_sample(&g2, false, t_debt));
    assert_eq!(table.next_eligible(&g2, t_debt), t0 + Duration::from_secs(5));
    assert!(table.can_sample(&g2, false, t0 + Duration::from_secs(5)));

    // A newer revision lowering max_concurrent still freezes admission at the new cap.
    let mut g3 = g1.clone();
    g3.revision = 2;
    g3.max_concurrent = Some(1);
    table.observe(&g3, t_debt).unwrap();
    assert!(!table.can_admit(&g1, 1, t_debt));
    assert!(table.can_admit(&g1, 0, t_debt));
    assert!(!table.can_sample(&g1, false, t_debt));
}

#[test]
fn bounded_capacity_fails_closed_and_prevents_revision_rollback() {
    let t0 = Instant::now();

    // Zero-capacity table fails closed without panicking.
    let mut zero = Table::with_max_scopes(0);
    assert!(matches!(
        zero.observe(&test_grant("u0", "flash"), t0),
        Err(Error::Admission(AdmissionError::Capacity(_)))
    ));
    assert!(matches!(
        zero.observe_with_live(&test_grant("u0", "flash"), t0, |_| false),
        Err(Error::Admission(AdmissionError::Capacity(_)))
    ));
    assert!(zero.is_empty());

    // Active-throttle scope rev 50 must not be evicted after 61 s or rolled back by rev 49.
    let mut table = Table::with_max_scopes(2);
    let mut rev50 = test_grant("paced-key", "flash");
    rev50.revision = 50;
    rev50.max_concurrent = Some(1);
    rev50.monthly = Some(Window {
        tps: 8,
        until: t0 + Duration::from_secs(86_400),
    });
    let filler = test_grant("filler", "flash");
    table.observe(&rev50, t0).unwrap();
    table.observe(&filler, t0).unwrap();
    assert_eq!(table.len(), 2);
    assert_eq!(table.max_scopes(), 2);

    // Existing scopes in a full table still accept observations.
    let mut filler_v2 = filler.clone();
    filler_v2.revision = 2;
    table.observe(&filler_v2, t0 + Duration::from_secs(1)).unwrap();

    // Plain observe fails closed at capacity even far past 60 s.
    let third = test_grant("third", "flash");
    assert!(matches!(
        table.observe(&third, t0 + Duration::from_secs(600)),
        Err(Error::Admission(AdmissionError::Capacity(_)))
    ));

    // Within SCOPE_EVICTION_GRACE (65 s), idle unthrottled filler is retained alongside active rev50
    // without invoking `is_live` (O(1) local retention checks short-circuit before the predicate).
    let t64 = t0 + Duration::from_secs(64);
    let mut live_checks = 0usize;
    assert_eq!(
        table.retain_live(t64, |_| {
            live_checks += 1;
            false
        }),
        0
    );
    assert_eq!(live_checks, 0, "within grace, is_live must short-circuit");
    assert!(matches!(
        table.observe_with_live(&third, t64, |_| {
            live_checks += 1;
            false
        }),
        Err(Error::Admission(AdmissionError::Capacity(_)))
    ));
    assert_eq!(live_checks, 0, "full table within grace must not call is_live");
    assert_eq!(table.len(), 2);

    // At 66 s (past filler_v2's 1 s + 65 s grace), idle unthrottled filler is evicted while
    // actively throttled rev 50 stays protected (without calling is_live on rev 50).
    let t66 = t0 + Duration::from_secs(66);
    assert_eq!(
        table.retain_live(t66, |_| {
            live_checks += 1;
            false
        }),
        1
    );
    assert_eq!(live_checks, 1, "only expired unpaced filler should reach is_live");
    assert_eq!(table.len(), 1);
    table.observe_with_live(&third, t66, |_| false).unwrap();
    assert_eq!(table.len(), 2);

    let mut rev49 = test_grant("paced-key", "flash");
    rev49.revision = 49;
    rev49.max_concurrent = Some(10);
    rev49.monthly = None;
    table.observe_with_live(&rev49, t66, |_| false).unwrap();
    assert!(!table.can_admit(&rev49, 1, t66));
    assert!(table.is_paced(&rev49, t66));

    // Unthrottled cap scope rev 50 stays protected while live/in-transit (blocking rev 49 rollback),
    // and evicts cleanly once idle past SCOPE_EVICTION_GRACE so long-running uptime never saturates.
    let mut cap_only = Table::with_max_scopes(2);
    let mut cap_rev50 = test_grant("cap-key", "flash");
    cap_rev50.revision = 50;
    cap_rev50.max_concurrent = Some(1);
    cap_only.observe(&cap_rev50, t0).unwrap();
    cap_only.observe(&filler, t0).unwrap();

    let t600 = t0 + Duration::from_secs(600);
    // While cap-key has an in-transit/live grant, retain_live must protect it (evicting only filler).
    assert_eq!(
        cap_only.retain_live(t600, |scope| *scope == cap_rev50.scope),
        1
    );
    let mut cap_rev49 = test_grant("cap-key", "flash");
    cap_rev49.revision = 49;
    cap_rev49.max_concurrent = Some(10);
    cap_only
        .observe_with_live(&cap_rev49, t600, |scope| *scope == cap_rev50.scope)
        .unwrap();
    assert!(!cap_only.can_admit(&cap_rev49, 1, t600));

    // Once cap-key is neither live nor in-transit past grace, it evicts cleanly.
    assert_eq!(cap_only.retain_live(t600, |_| false), 1);
    assert!(cap_only.is_empty());
    cap_only.observe_with_live(&third, t600, |_| false).unwrap();
    assert_eq!(cap_only.len(), 1);
}

#[test]
fn validation_rejects_malformed_grants_and_debug_redacts_sensitive_claims() {
    let t0 = Instant::now();
    let mut table = Table::default();
    let base = test_grant("u", "flash");

    // Out-of-bounds identifiers, revision, batch_wait, concurrency cap, and tps fail without mutation.
    let long_id = "a".repeat(129);
    for bad_model in ["", "-leading", "bad\nmodel", "bad model", long_id.as_str(), "fläsh"] {
        let mut g = base.clone();
        g.scope.model = Arc::from(bad_model);
        assert!(matches!(
            table.observe(&g, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
    }
    for bad_aud in ["", ".leading", "bad audience", long_id.as_str()] {
        let mut g = base.clone();
        g.audience = Arc::from(bad_aud);
        assert!(matches!(
            table.observe(&g, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
    }
    for bad_rev in [1u64 << 53, u64::MAX] {
        let mut g = base.clone();
        g.revision = bad_rev;
        assert!(matches!(
            table.observe(&g, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
    }
    for bad_batch_wait in [
        Duration::from_secs(86_401),
        Duration::from_millis(500),
        Duration::MAX,
    ] {
        let mut g = base.clone();
        g.lane = Lane::Batch;
        g.batch_wait = bad_batch_wait;
        assert!(matches!(
            table.observe(&g, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
    }
    for (lane, wait) in [
        (Lane::Vip, Duration::from_secs(5)),
        (Lane::Default, Duration::from_nanos(1)),
    ] {
        let mut g = base.clone();
        g.lane = lane;
        g.batch_wait = wait;
        assert!(matches!(
            table.observe(&g, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
    }
    let mut zero_cap = base.clone();
    zero_cap.max_concurrent = Some(0);
    assert!(matches!(
        table.observe(&zero_cap, t0),
        Err(Error::Admission(AdmissionError::Invalid(_)))
    ));
    for bad_tps in [0u32, 1_000_001, u32::MAX] {
        let mut bad_rolling = base.clone();
        bad_rolling.rolling = Some(Window {
            tps: bad_tps,
            until: t0 + Duration::from_secs(10),
        });
        assert!(matches!(
            table.observe(&bad_rolling, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
        let mut bad_monthly = base.clone();
        bad_monthly.monthly = Some(Window {
            tps: bad_tps,
            until: t0 + Duration::from_secs(10),
        });
        assert!(matches!(
            table.observe(&bad_monthly, t0),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));
    }
    assert!(table.is_empty());

    // Valid v1 boundary values succeed, including zero-delay batch and maximum bounds.
    let max_id = format!("A{}", "b0._:/-".repeat(18) + "z");
    assert_eq!(max_id.len(), 128);
    let mut batch_zero = test_grant("edge-zero", max_id.as_str());
    batch_zero.audience = Arc::from(max_id.as_str());
    batch_zero.revision = 0;
    batch_zero.lane = Lane::Batch;
    batch_zero.batch_wait = Duration::ZERO;
    batch_zero.max_concurrent = Some(1);
    batch_zero.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(10),
    });
    table.observe(&batch_zero, t0).unwrap();

    let mut batch_max = batch_zero.clone();
    batch_max.revision = (1u64 << 53) - 1;
    batch_max.batch_wait = Duration::from_secs(86_400);
    batch_max.max_concurrent = Some(u16::MAX);
    batch_max.monthly = Some(Window {
        tps: 1_000_000,
        until: t0 + Duration::from_secs(20),
    });
    table.observe(&batch_max, t0).unwrap();

    // An out-of-range revision must not lock out or mutate an existing scope.
    let mut rev_overflow = test_grant("lockout-guard", "flash");
    rev_overflow.revision = 1;
    rev_overflow.max_concurrent = Some(2);
    table.observe(&rev_overflow, t0).unwrap();
    let mut bad_rev_update = rev_overflow.clone();
    bad_rev_update.revision = 1u64 << 53;
    bad_rev_update.max_concurrent = Some(1);
    assert!(matches!(
        table.observe(&bad_rev_update, t0),
        Err(Error::Admission(AdmissionError::Invalid(_)))
    ));
    let mut valid_next = rev_overflow.clone();
    valid_next.revision = 2;
    valid_next.max_concurrent = Some(3);
    table.observe(&valid_next, t0).unwrap();
    assert!(table.can_admit(&valid_next, 2, t0));
    assert!(!table.can_admit(&valid_next, 3, t0));

    // Redaction check: subject bytes, nonce bytes, and audience must never appear in Debug or errors.
    let secret_subject: [u8; 16] = [
        0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd,
        0xef,
    ];
    let secret_nonce: [u8; 16] = [
        0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x12,
        0x34,
    ];
    let secret_audience = "listener-secret-audience-9f8e7d6c";
    let grant = Grant {
        scope: Scope {
            subject: secret_subject,
            model: Arc::from("flash"),
        },
        revision: 7,
        lane: Lane::Vip,
        batch_wait: Duration::ZERO,
        max_concurrent: Some(2),
        rolling: None,
        monthly: None,
        audience: Arc::from(secret_audience),
        nonce: secret_nonce,
    };

    let scope_dbg = format!("{:?} {:#?}", grant.scope, grant.scope);
    let grant_dbg = format!("{grant:?} {grant:#?}");
    table.observe(&grant, t0).unwrap();
    let table_dbg = format!("{table:?} {table:#?}");

    for rendered in [&scope_dbg, &grant_dbg, &table_dbg] {
        assert!(!rendered.contains("deadbeef"));
        assert!(!rendered.contains("222, 173"));
        assert!(!rendered.contains("fedcba98"));
        assert!(!rendered.contains("254, 220"));
        assert!(!rendered.contains(secret_audience));
    }
    assert!(scope_dbg.contains("<redacted>"));
    assert!(scope_dbg.contains("flash"));
    assert!(grant_dbg.contains("<redacted>"));

    // Error text must also omit subject, nonce, and audience.
    let mut conflicting = grant.clone();
    conflicting.max_concurrent = Some(9);
    let err_msg = table.observe(&conflicting, t0).unwrap_err().to_string();
    assert!(!err_msg.contains("deadbeef"));
    assert!(!err_msg.contains("fedcba98"));
    assert!(!err_msg.contains(secret_audience));

    // Default table capacity and cross-model / cross-subject isolation.
    assert_eq!(Table::default().max_scopes(), DEFAULT_MAX_SCOPES);

    let mut prod_a = test_grant("same-key", "flash");
    prod_a.max_concurrent = Some(1);
    prod_a.rolling = Some(Window {
        tps: 1,
        until: t0 + Duration::from_secs(10),
    });
    let mut prod_b = test_grant("same-key", "flash-warmind");
    prod_b.max_concurrent = Some(1);
    let mut other_key = test_grant("other-key", "flash");
    other_key.max_concurrent = Some(1);

    table.observe(&prod_a, t0).unwrap();
    table.observe(&prod_b, t0).unwrap();
    table.observe(&other_key, t0).unwrap();
    table.accepted(&prod_a, 5, t0);
    assert!(!table.can_admit(&prod_a, 1, t0 + Duration::from_secs(1)));
    assert!(table.can_admit(&prod_a, 0, t0 + Duration::from_secs(1)));
    assert!(!table.can_sample(&prod_a, false, t0 + Duration::from_secs(1)));
    assert!(table.can_sample(&prod_b, false, t0 + Duration::from_secs(1)));
    assert!(table.can_sample(&other_key, false, t0 + Duration::from_secs(1)));

    // Same-revision rejection must not partially mutate rolling when monthly conflicts.
    let mut partial_check = test_grant("atomic", "flash");
    partial_check.revision = 4;
    partial_check.monthly = Some(Window {
        tps: 2,
        until: t0 + Duration::from_secs(20),
    });
    table.observe(&partial_check, t0 + Duration::from_secs(10)).unwrap();

    let mut partial_conflict = partial_check.clone();
    partial_conflict.rolling = None;
    partial_conflict.monthly = Some(Window {
        tps: 9,
        until: t0 + Duration::from_secs(20),
    });
    assert!(matches!(
        table.observe(&partial_conflict, t0 + Duration::from_secs(2)),
        Err(Error::Admission(AdmissionError::Conflict(_)))
    ));
    // Because the failed observe at t0 + 2 s did not record an earlier absent_seen_at for rolling,
    // a valid delayed rolling window expiring at t0 + 5 s (<= t0 + 10 s) still merges cleanly.
    let mut delayed_ok = partial_check.clone();
    delayed_ok.rolling = Some(Window {
        tps: 3,
        until: t0 + Duration::from_secs(5),
    });
    table.observe(&delayed_ok, t0 + Duration::from_secs(12)).unwrap();
}
