/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The scheduler owns every checkpoint pin and inbound ticket. Each stage
//! copies its own bytes. The control channel carries only identifiers, path
//! digests and completion status. A ticket is reusable only after both local
//! transfers finish. Losing the connection makes poll fail with pins held.

use super::ExecutionManifest;
use super::protocol::{StageChannel, stage_err};
use crate::Shutdown;
use flare_selene::{
    CaptureRole, CheckpointId, Error, HASH_BLOCK_TOKENS, History, HostHit, HostStore,
    InboundTicket, MAX_PUBLISHED_ANCESTORS, PageId, PrefixKey, PublishedCheckpoint, Result,
    StateSlotId, StoreEvent, StoreOutcome, StoreReason, StoreStats, Tier,
};
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashSet, VecDeque},
    rc::Rc,
    time::{Duration, Instant},
};

type Store = Box<dyn HostStore>;

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
struct Key(u64, [u8; 16]);

impl From<PrefixKey> for Key {
    fn from(key: PrefixKey) -> Self {
        Self(key.consumed_tokens, key.digest)
    }
}

impl From<Key> for PrefixKey {
    fn from(key: Key) -> Self {
        Self {
            consumed_tokens: key.0,
            digest: key.1,
        }
    }
}

/// The remote index needs only the bucket and exact endpoint digest.
/// Unrelated ancestors cannot turn a missed endpoint into a longer restore.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
struct Query {
    root: Key,
    bucket: Key,
    key: Key,
    resident: u64,
}

impl Query {
    fn new(history: &dyn History, hit: &HostHit) -> Option<Self> {
        let n = hit.key.consumed_tokens;
        let block = HASH_BLOCK_TOKENS as u64;
        Some(Self {
            root: history.key_at(0)?.into(),
            bucket: history.key_at(n - n % block)?.into(),
            key: hit.key.into(),
            resident: hit.resident_tokens,
        })
    }

    fn find(self, store: &mut dyn HostStore) -> Option<HostHit> {
        let history = Exact {
            query: self,
            boundary: [self.bucket.into()],
        };
        let hit = store.lookup(&history, self.resident, self.key.0.checked_add(1)?)?;
        (hit.key == self.key.into() && hit.resident_tokens == self.resident && !hit.pooled)
            .then_some(hit)
    }
}

struct Exact {
    query: Query,
    boundary: [PrefixKey; 1],
}

impl History for Exact {
    fn token_count(&self) -> u64 {
        self.query.key.0
    }
    fn key_at(&self, n: u64) -> Option<PrefixKey> {
        [self.query.key, self.query.bucket, self.query.root]
            .into_iter()
            .find(|key| key.0 == n)
            .map(Into::into)
    }
    fn aligned_boundaries(&self) -> &[PrefixKey] {
        &self.boundary
    }
}

#[derive(Deserialize, Serialize)]
struct Publication {
    id: u64,
    role: i32,
    key: Key,
    ancestors: Vec<Key>,
    bucket: [u8; 16],
    pages: Vec<u32>,
    tail: usize,
    slot: u32,
    saved_ns: u64,
}

impl From<&PublishedCheckpoint> for Publication {
    fn from(c: &PublishedCheckpoint) -> Self {
        Self {
            id: c.id.value(),
            role: c.capture_role as i32,
            key: c.key.into(),
            ancestors: c.offered().map(Into::into).collect(),
            bucket: c.bucket,
            pages: c.chain_pages.iter().map(|p| p.0).collect(),
            tail: c.tail_pages,
            slot: c.slot.0,
            saved_ns: c.prefill_saved_ns,
        }
    }
}

#[derive(Deserialize, Serialize)]
enum Notice {
    Reused(Key),
    Compacted(Key, Key),
    Lost,
}

#[derive(Deserialize, Serialize)]
enum Request {
    Lookup(Query),
    Store(Publication),
    Fetch {
        query: Query,
        pages: Vec<u32>,
        slot: u32,
    },
    Poll(Vec<Notice>),
}

/// Prefix counters from stage A. A poll returns a snapshot even when no
/// ticket completed so disk write-back is visible during idle periods.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub(crate) struct PeerStoreStats {
    pub(crate) stored: u64,
    pub(crate) store_failed: u64,
    pub(crate) fetched: u64,
    pub(crate) fetch_failed: u64,
    pub(crate) bytes_out: u64,
    pub(crate) bytes_in: u64,
    pub(crate) restores_by_tier: [u64; 3],
    pub(crate) memory_records: usize,
    pub(crate) memory_bytes: u64,
    pub(crate) disk_records: usize,
    pub(crate) disk_bytes: u64,
}

impl From<StoreStats> for PeerStoreStats {
    fn from(s: StoreStats) -> Self {
        Self {
            stored: s.stored,
            store_failed: s.store_failed,
            fetched: s.fetched,
            fetch_failed: s.fetch_failed,
            bytes_out: s.bytes_out,
            bytes_in: s.bytes_in,
            restores_by_tier: s.restores_by_tier,
            memory_records: s.memory_records,
            memory_bytes: s.memory_bytes,
            disk_records: s.disk_records,
            disk_bytes: s.disk_bytes,
        }
    }
}

pub(crate) type PeerStoreSample = std::sync::Arc<std::sync::Mutex<Option<PeerStoreStats>>>;

#[derive(Deserialize, Serialize)]
enum Reply {
    Hit {
        pages: usize,
        nvme: bool,
        seconds: f64,
    },
    Miss,
    Accepted,
    Present,
    Busy,
    Skipped,
    Events(Vec<Completion>, PeerStoreStats),
}

#[derive(Deserialize, Serialize)]
enum Outcome {
    Done(u64),
    Deferred,
    Failed,
}

#[derive(Deserialize, Serialize)]
enum Completion {
    Stored {
        id: u64,
        key: Option<Key>,
        result: Outcome,
    },
    Fetched {
        key: Key,
        result: Outcome,
    },
}

fn completed(result: Result<u64>) -> Outcome {
    match result {
        Ok(bytes) => Outcome::Done(bytes),
        Err(error) => {
            eprintln!("pipeline prefix transfer failed: {error}");
            Outcome::Failed
        }
    }
}

impl TryFrom<StoreEvent> for Completion {
    type Error = Error;
    fn try_from(event: StoreEvent) -> Result<Self> {
        Ok(match event {
            StoreEvent::Stored {
                checkpoint,
                key,
                result,
            } => Self::Stored {
                id: checkpoint.value(),
                key: Some(key.into()),
                result: completed(result),
            },
            StoreEvent::Deferred { checkpoint, .. } => Self::Stored {
                id: checkpoint.value(),
                key: None,
                result: Outcome::Deferred,
            },
            StoreEvent::Fetched { key, result } => Self::Fetched {
                key: key.into(),
                result: completed(result),
            },
            _ => {
                return Err(Error::new(
                    "a paired prefix store cannot accept pool exports",
                ));
            }
        })
    }
}

pub(crate) struct Service {
    store: Store,
    pages: u64,
    slots: u64,
}

pub(super) fn open(manifest: &ExecutionManifest) -> crate::Result<Option<Service>> {
    let Some(binding) = &manifest.offload else {
        return Ok(None);
    };
    let geometry = manifest
        .cache
        .as_ref()
        .ok_or_else(|| stage_err("missing stage cache geometry"))?;
    let (prepared, cubins) = binding
        .take()
        .ok_or_else(|| stage_err("prefix store already taken"))?;
    let store = crate::offload::open(prepared, cubins, binding.copy_gate())?;
    let service = Service {
        store,
        pages: geometry.page_capacity,
        slots: geometry.row_capacity,
    };
    if service.store.pooled() {
        return Err(stage_err("a pipeline stage requires local prefix tiers"));
    }
    Ok(Some(service))
}

pub(super) fn drain(service: Option<Service>, mut shutdown: Shutdown) -> Shutdown {
    let Some(service) = service else {
        return shutdown;
    };
    let mut service = std::mem::ManuallyDrop::new(service);
    if shutdown.drained {
        shutdown.drained = false;
        match service.store.close() {
            Ok(()) => {
                shutdown.drained = true;
                drop(std::mem::ManuallyDrop::into_inner(service));
            }
            Err(error) => {
                shutdown.error.get_or_insert(error.into());
            }
        }
    }
    shutdown
}

impl Service {
    fn validate(&self, pages: &[u32], slot: u32) -> crate::Result<()> {
        if slot == 0 || u64::from(slot) >= self.slots {
            return Err(stage_err("invalid prefix state slot"));
        }
        let mut distinct = HashSet::new();
        if pages
            .iter()
            .any(|&id| u64::from(id) >= self.pages || !distinct.insert(id))
        {
            return Err(stage_err("invalid prefix page list"));
        }
        Ok(())
    }

    pub(super) fn handle(&mut self, body: &[u8]) -> crate::Result<Vec<u8>> {
        let request =
            serde_json::from_slice(body).map_err(|_| stage_err("invalid prefix request"))?;
        let reply = self.dispatch(request)?;
        serde_json::to_vec(&reply).map_err(|_| stage_err("invalid prefix reply"))
    }

    fn dispatch(&mut self, request: Request) -> crate::Result<Reply> {
        match request {
            Request::Lookup(query) => Ok(match query.find(&mut *self.store) {
                Some(hit) if self.store.can_fetch(&hit) => Reply::Hit {
                    pages: hit.pages,
                    nvme: hit.tier == Tier::Nvme,
                    seconds: hit.estimated_seconds,
                },
                _ => Reply::Miss,
            }),
            Request::Fetch { query, pages, slot } => {
                self.validate(&pages, slot)?;
                // Eviction can race admission. Revalidate the endpoint before copying.
                let Some(hit) = query.find(&mut *self.store) else {
                    return Ok(Reply::Miss);
                };
                if hit.pages != pages.len() || !self.store.can_fetch(&hit) {
                    return Ok(Reply::Miss);
                }
                let ticket = InboundTicket {
                    key: hit.key,
                    pages: pages.into_iter().map(PageId).collect(),
                    slot: StateSlotId(slot),
                };
                Ok(match self.store.fetch(hit, ticket) {
                    Ok(()) => Reply::Accepted,
                    Err(_) => Reply::Miss,
                })
            }
            Request::Store(c) => {
                self.validate(&c.pages, c.slot)?;
                if c.tail > c.pages.len()
                    || c.ancestors.len() > MAX_PUBLISHED_ANCESTORS
                    || c.ancestors.iter().enumerate().any(|(index, key)| {
                        key.0
                            >= if index == 0 {
                                c.key.0
                            } else {
                                c.ancestors[index - 1].0
                            }
                    })
                {
                    return Err(stage_err("invalid prefix ancestry"));
                }
                let checkpoint = PublishedCheckpoint {
                    id: CheckpointId::new(c.id),
                    capture_role: CaptureRole::try_from(c.role)
                        .map_err(|_| stage_err("invalid capture role"))?,
                    key: c.key.into(),
                    ancestors: c.ancestors.into_iter().map(Into::into).collect(),
                    bucket: c.bucket,
                    chain_pages: c.pages.into_iter().map(PageId).collect(),
                    tail_pages: c.tail,
                    slot: StateSlotId(c.slot),
                    prefill_saved_ns: c.saved_ns,
                };
                Ok(match self.store.store(&checkpoint)? {
                    StoreOutcome::Queued => Reply::Accepted,
                    StoreOutcome::Present => Reply::Present,
                    StoreOutcome::Retry(_) => Reply::Busy,
                    StoreOutcome::Unprofitable | StoreOutcome::Oversize => Reply::Skipped,
                })
            }
            Request::Poll(notes) => {
                for note in notes {
                    match note {
                        Notice::Reused(key) => self.store.reused(key.into()),
                        Notice::Compacted(old, new) => self.store.compacted(old.into(), new.into()),
                        Notice::Lost => self.store.evictions_lost(),
                    }
                }
                let mut events = Vec::new();
                self.store.poll(&mut events)?;
                Ok(Reply::Events(
                    events
                        .into_iter()
                        .map(Completion::try_from)
                        .collect::<Result<_>>()?,
                    self.store.stats().into(),
                ))
            }
        }
    }
}

type Rpc = Box<dyn FnMut(Request) -> Result<Reply>>;

pub(super) fn paired(local: Store, channel: Rc<RefCell<StageChannel>>, sample: PeerStoreSample) -> Store {
    Box::new(Pair::new(
        local,
        Box::new(move |request| {
            let bytes = serde_json::to_vec(&request).map_err(|e| Error::new(e.to_string()))?;
            let mut channel = channel.borrow_mut();
            let reply = channel.prefix_request(&bytes).map_err(|e| {
                channel.shutdown();
                Error::new(e.to_string())
            })?;
            serde_json::from_slice(&reply).map_err(|e| Error::new(e.to_string()))
        }),
        sample,
    ))
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Job {
    Write(u64),
    Read(PrefixKey),
}

struct Pending {
    key: PrefixKey,
    done: [Option<Outcome>; 2],
}

impl Pending {
    fn complete(self, job: Job) -> StoreEvent {
        let [Some(local), Some(peer)] = self.done else {
            unreachable!()
        };
        let result = match (local, peer) {
            // The two transfers run concurrently. Estimate restore time from
            // the larger side so charging both byte counts does not double it.
            (Outcome::Done(a), Outcome::Done(b)) => Ok(a.max(b)),
            (Outcome::Failed, _) | (_, Outcome::Failed) => {
                Err(Error::new("incomplete pipeline prefix"))
            }
            _ => match job {
                Job::Write(id) => {
                    return StoreEvent::Deferred {
                        checkpoint: CheckpointId::new(id),
                        reason: StoreReason::Queue,
                    };
                }
                Job::Read(_) => Err(Error::new("pipeline prefix restore deferred")),
            },
        };
        match job {
            Job::Write(id) => StoreEvent::Stored {
                checkpoint: CheckpointId::new(id),
                key: self.key,
                result,
            },
            Job::Read(key) => StoreEvent::Fetched { key, result },
        }
    }
}

struct Pair {
    local: Store,
    rpc: Rpc,
    fault: Option<Error>,
    jobs: BTreeMap<Job, Pending>,
    queries: VecDeque<Query>,
    notices: Vec<Notice>,
    next_poll: Instant,
    local_events: Vec<StoreEvent>,
    peer_stats: PeerStoreSample,
}

impl Pair {
    fn new(local: Store, rpc: Rpc, peer_stats: PeerStoreSample) -> Self {
        Self {
            local,
            rpc,
            fault: None,
            jobs: BTreeMap::new(),
            queries: VecDeque::new(),
            notices: Vec::new(),
            next_poll: Instant::now(),
            local_events: Vec::new(),
            peer_stats,
        }
    }

    fn call(&mut self, req: Request) -> Option<Reply> {
        if self.fault.is_some() {
            return None;
        }
        match (self.rpc)(req) {
            Ok(reply) => Some(reply),
            Err(error) => {
                self.fault = Some(error);
                None
            }
        }
    }

    fn notice(&mut self, note: Notice) {
        if self.notices.len() == 1024 {
            self.notices.clear();
            self.notices.push(Notice::Lost);
        }
        self.notices.push(note);
    }

    fn record(&mut self, side: usize, event: Completion, out: &mut Vec<StoreEvent>) -> Result<()> {
        let (job, key, result) = match event {
            Completion::Stored { id, key, result } => {
                (Job::Write(id), key.map(PrefixKey::from), result)
            }
            Completion::Fetched { key, result } => {
                (Job::Read(key.into()), Some(key.into()), result)
            }
        };
        let Some(pending) = self.jobs.get_mut(&job) else {
            return Err(Error::new("unsolicited pipeline prefix completion"));
        };
        if key.is_some_and(|key| key != pending.key) || pending.done[side].is_some() {
            return Err(Error::new(
                "duplicate or mismatched pipeline prefix completion",
            ));
        }
        pending.done[side] = Some(result);
        if pending.done.iter().all(Option::is_some) {
            out.push(self.jobs.remove(&job).unwrap().complete(job));
        }
        Ok(())
    }
}

impl HostStore for Pair {
    fn lookup(&mut self, history: &dyn History, resident: u64, mut before: u64) -> Option<HostHit> {
        // Bound work when one stage has a much smaller or newly empty tier.
        for _ in 0..8 {
            let mut hit = self.local.lookup(history, resident, before)?;
            if hit.consumed_tokens >= before || hit.consumed_tokens <= resident || hit.pooled {
                return None;
            }
            let query = Query::new(history, &hit)?;
            match self.call(Request::Lookup(query))? {
                Reply::Miss => before = hit.consumed_tokens,
                Reply::Hit {
                    pages,
                    nvme,
                    seconds,
                } if pages == hit.pages && seconds.is_finite() && seconds >= 0.0 => {
                    if nvme {
                        hit.tier = Tier::Nvme;
                    }
                    hit.estimated_seconds = hit.estimated_seconds.max(seconds);
                    if self.queries.len() == 1024 {
                        self.queries.pop_front();
                    }
                    self.queries.push_back(query);
                    return Some(hit);
                }
                _ => {
                    self.fault = Some(Error::new("inconsistent pipeline prefix lookup"));
                    return None;
                }
            }
        }
        None
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        let job = Job::Write(checkpoint.id.value());
        if self.fault.is_some() || self.jobs.contains_key(&job) {
            return Ok(StoreOutcome::Retry(StoreReason::Inflight));
        }
        let local = match self.local.store(checkpoint)? {
            StoreOutcome::Queued => None,
            StoreOutcome::Present => Some(Outcome::Done(0)),
            outcome => return Ok(outcome),
        };
        let remote = match self.call(Request::Store(checkpoint.into())) {
            Some(Reply::Accepted) => None,
            Some(Reply::Present) if local.is_some() => return Ok(StoreOutcome::Present),
            Some(Reply::Present) => Some(Outcome::Done(0)),
            Some(Reply::Busy) if local.is_some() => {
                return Ok(StoreOutcome::Retry(StoreReason::Queue));
            }
            Some(Reply::Busy) => Some(Outcome::Deferred),
            Some(Reply::Skipped) if local.is_some() => return Ok(StoreOutcome::Unprofitable),
            Some(Reply::Skipped) => Some(Outcome::Failed),
            _ => {
                // The peer may already be reading GPU pages. Keep this pin
                // until shutdown even if the local tier was a hit.
                self.fault
                    .get_or_insert_with(|| Error::new("lost prefix publication reply"));
                None
            }
        };
        self.jobs.insert(
            job,
            Pending {
                key: checkpoint.key,
                done: [local, remote],
            },
        );
        self.next_poll = Instant::now();
        Ok(StoreOutcome::Queued)
    }

    fn can_retry_slabs(&self, checkpoint: &PublishedCheckpoint) -> bool {
        self.local.can_retry_slabs(checkpoint)
    }

    fn can_fetch(&self, hit: &HostHit) -> bool {
        self.fault.is_none() && self.local.can_fetch(hit)
    }

    fn inbound_in_flight(&self) -> usize {
        self.jobs
            .keys()
            .filter(|job| matches!(job, Job::Read(_)))
            .count()
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        let key = hit.key;
        let job = Job::Read(key);
        if ticket.key != key
            || ticket.pages.len() != hit.pages
            || self.jobs.contains_key(&job)
            || self.fault.is_some()
        {
            return Err(Error::new("invalid paired prefix ticket"));
        }
        let query = self
            .queries
            .iter()
            .rev()
            .find(|q| PrefixKey::from(q.key) == key && q.resident == hit.resident_tokens)
            .copied()
            .ok_or_else(|| Error::new("expired prefix lookup"))?;
        let request = Request::Fetch {
            query,
            pages: ticket.pages.iter().map(|p| p.0).collect(),
            slot: ticket.slot.0,
        };
        self.local.fetch(hit, ticket)?;
        let remote = match self.call(request) {
            Some(Reply::Accepted) => None,
            Some(Reply::Miss) => Some(Outcome::Failed),
            _ => {
                self.fault
                    .get_or_insert_with(|| Error::new("lost prefix restore reply"));
                None
            }
        };
        self.jobs.insert(
            job,
            Pending {
                key,
                done: [None, remote],
            },
        );
        self.next_poll = Instant::now();
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        if let Some(error) = &self.fault {
            return Err(error.clone());
        }
        self.local.poll(&mut self.local_events)?;
        let mut local = std::mem::take(&mut self.local_events);
        for event in local.drain(..) {
            self.record(0, event.try_into()?, events)?;
        }
        self.local_events = local;
        let now = Instant::now();
        if now >= self.next_poll {
            let notes = std::mem::take(&mut self.notices);
            let Some(Reply::Events(batch, stats)) = self.call(Request::Poll(notes)) else {
                return Err(self
                    .fault
                    .clone()
                    .unwrap_or_else(|| Error::new("lost prefix poll reply")));
            };
            if let Ok(mut snapshot) = self.peer_stats.lock() {
                *snapshot = Some(stats);
            }
            for event in batch {
                self.record(1, event, events)?;
            }
            // Selene also advances disk write-back while no tickets are live.
            self.next_poll = Instant::now()
                + if self.jobs.is_empty() {
                    Duration::from_millis(100)
                } else {
                    Duration::from_micros(500)
                };
        }
        Ok(())
    }

    fn reused(&mut self, key: PrefixKey) {
        self.local.reused(key);
        self.notice(Notice::Reused(key.into()));
    }
    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        self.local.evicted(key, heir);
        if let Some(heir) = heir {
            self.notice(Notice::Compacted(key.into(), heir.key.into()));
        }
    }
    fn compacted(&mut self, old: PrefixKey, new: PrefixKey) {
        self.local.compacted(old, new);
        self.notice(Notice::Compacted(old.into(), new.into()));
    }
    fn evictions_lost(&mut self) {
        self.local.evictions_lost();
        self.notice(Notice::Lost);
    }
    fn stats(&self) -> StoreStats {
        self.local.stats()
    }
    fn close(&mut self) -> Result<()> {
        self.local.close()
    }
}

#[cfg(test)]
mod tests;
