/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The in-process pool client: the instance side of the pool protocol.
//!
//! Nothing in this module runs unless a pool address is configured. Without
//! one no pool type is constructed, so there is no thread, connection, mapping
//! or allocation.

use crate::shared::{frame, identity, limits, slice, transfer_timeout, wire};

mod agent;
mod announce;
pub(crate) mod cascade;
mod budget;
mod builder;
mod client;
mod codec;
mod conn;
pub(crate) mod engine;
mod exporter;
#[cfg(test)]
mod host_tests;
mod local;
mod lookup;
pub(crate) mod net;
pub(crate) mod pins;
mod peers;
pub(crate) mod options;
mod records;
pub mod rank;
pub mod rdma;
mod shared;
mod shm;
pub(crate) mod startup;
mod store;
pub(crate) mod tiers;
mod types;

pub use budget::Budget;
pub use builder::{PoolBuilder, PreparedPool};
pub use options::{PoolOptions, pad_pool_rank, parse_pool_address};
use options::{pool_address, pool_scope};
pub use records::DeferredRecords;
pub use agent::{AgentConfig, RankAgent, RankRecords};
pub use announce::{Announcer, IndexEntry, Notice, Snapshot};
pub use client::{PoolAddress, PoolClient, PoolConfig, STARTUP_WAIT};
pub use exporter::{Checksums, HostChain, HostPin, HostRecord, HostWindow, PutBytes};
pub use lookup::{Answer, LookupState, LookupTicket};
pub use net::Roots;
pub use peers::{PoolOffer, PoolPeers, pool_rank_zero, pool_peer};
pub use pins::{FilePin, MemoryPin};
pub use rank::{RankLink, RankSet};
pub use shared::{
    ExportRequest, FetchFailure, FetchPart, PoolEvent, PoolFetch, PoolStatus, PutOutcome,
    PutRefusal, PutRequest, PutSource,
};
pub use startup::{Approve, PlannedRegion, RegisteredRegion};
pub use store::PoolPort;
pub use store::PooledStore;
pub use tiers::{Releases, TierView};
pub use types::{PoolCandidate, SourceRef};
pub use crate::shared::Tier;

/// A joined pool thread cannot be asked to drain again. Preserve its verdict for
/// later close calls, including callers deciding whether to release GPU owners.
enum DrainThread {
    Running(std::thread::JoinHandle<crate::Result<()>>),
    Finished(crate::Result<()>),
}

impl DrainThread {
    fn close(&mut self, panic_message: &'static str) -> crate::Result<()> {
        if let Self::Finished(result) = self {
            return result.clone();
        }
        let Self::Running(thread) = std::mem::replace(self, Self::Finished(Ok(()))) else {
            unreachable!()
        };
        let result = thread.join().unwrap_or_else(|_| Err(crate::Error::new(panic_message)));
        *self = Self::Finished(result.clone());
        result
    }
}

#[cfg(test)]
mod drain_tests {
    use super::DrainThread;

    #[test]
    fn repeated_pool_close_preserves_the_worker_drain_result() {
        for (fail, panic) in [(false, false), (true, false), (false, true)] {
            let mut worker = DrainThread::Running(std::thread::spawn(move || {
                assert!(!panic, "pool thread panic");
                if fail { Err(crate::Error::new("incomplete drain")) } else { Ok(()) }
            }));
            for _ in 0..2 {
                let message = worker.close("worker panicked").err().map(|e| e.to_string());
                assert_eq!(message.as_deref(), if fail { Some("incomplete drain") }
                    else if panic { Some("worker panicked") } else { None });
            }
        }
    }
}
