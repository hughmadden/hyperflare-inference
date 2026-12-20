/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Rank-stream glue for Selene's record agreement and service.
mod pool;
use super::Shared;
use crate::{
    Result,
    execution::{RankStream, rendezvous},
};
pub use flare_selene::{offload::sharded::Service, shard::Sharded};
pub use pool::{PoolOffer, PoolPeers, pool_peer, pool_rank_zero};
use std::net::SocketAddr;

pub fn join_rank_zero(store: Option<&Shared>, peers: &mut [RankStream]) -> Result<Option<String>> {
    let addresses = peers
        .iter()
        .map(|peer| match peer {
            RankStream::Tcp(stream) => Ok((stream.peer_addr()?, stream.local_addr()?)),
            _ => Err(std::io::Error::other(
                "a multi-host prefix store requires TCP rank connections",
            )),
        })
        .collect::<std::io::Result<Vec<(SocketAddr, SocketAddr)>>>()
        .map_err(|error| {
            flare_selene::record::io_failure("inspect a rendezvous connection", error)
        })?;
    Ok(flare_selene::offload::sharded::join_rank_zero(
        store,
        &addresses,
        |offers| Ok(rendezvous::share_records_each(peers, offers)?),
    )?)
}

#[allow(clippy::too_many_arguments)]
pub fn join_peer(
    store: Option<&Shared>,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    hub: std::sync::Arc<super::transfer::RankHub>,
    stream: &mut RankStream,
    rank: usize,
    world: usize,
) -> Result<Option<Service>> {
    join_peer_with_codecs(store, gpu_cubins, copy_gate, None, hub, stream, rank, world)
}

#[allow(clippy::too_many_arguments)]
pub fn join_peer_with_codecs(
    store: Option<&Shared>,
    gpu_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    copy_gate: Option<std::sync::Arc<super::CopyEngineGate>>,
    gpu_codecs: Option<&super::GpuCodecSleepHandle>,
    hub: std::sync::Arc<super::transfer::RankHub>,
    stream: &mut RankStream,
    rank: usize,
    world: usize,
) -> Result<Option<Service>> {
    let copiers = match gpu_codecs {
        Some(codecs) => super::transfer::Copiers::with_shared_gpu_codecs_and_hub(
            gpu_cubins,
            codecs.shared(),
            copy_gate,
            hub,
        ),
        None => super::transfer::Copiers::with_gate_and_hub(gpu_cubins, copy_gate, hub),
    };
    Ok(flare_selene::offload::sharded::join_peer(
        store,
        rank,
        &copiers,
        |record| Ok(rendezvous::exchange_record(stream, record, world)?),
    )?)
}

#[cfg(test)]
use std::net::{TcpListener, TcpStream};
#[cfg(test)]
mod tests;
