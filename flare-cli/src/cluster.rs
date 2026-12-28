/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Ranks of one model on separate hosts: rendezvous at rank zero and connect their RoCE transport.

pub use flare_helios::execution::roce_fabric::{Links, Selection, Shape};
use std::sync::Arc;

/// How a rank's transport links to its peers: the shape, which links may carry rails, and this
/// host's device selection and queue-pair traffic class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Routing {
    pub shape: Shape,
    pub links: Links,
    pub roce: Selection,
}

use flare_helios::{
    execution::{CollectiveHandle, RankStream},
    runtime_core::{ClusterRank, NativeModel},
    startup::StartupProgress,
};

type Failure = Box<dyn std::error::Error>;

const NO_TRANSPORT: &str = "this flare build has no RoCE transport for multi-host cores; on Linux x86_64, rebuild with --features roce";

/// Reject unsupported serving before loading resources or sizing caches.
pub fn require_transport() -> Result<(), Failure> {
    if cfg!(target_os = "linux") {
        Ok(())
    } else {
        Err(NO_TRANSPORT.into())
    }
}

#[cfg(target_os = "linux")]
pub use flare_helios::execution::roce::RoceTransport;

#[cfg(not(target_os = "linux"))]
pub struct RoceTransport;

/// A rank's connection to the rest of its cluster; the transport must outlive every replay.
pub struct Joined<S> {
    pub streams: S,
    pub transport: Arc<RoceTransport>,
    /// A peer's host prefix record service, which rank zero drives until it closes its store.
    pub records: Option<flare_helios::offload::shard::Service>,
}

/// The collective transport handle bound to each rank's manifest for poll-time health checks and
/// coordinated between-frame sequence rollover.
pub fn collectives(transport: &Arc<RoceTransport>) -> CollectiveHandle {
    #[cfg(target_os = "linux")]
    {
        CollectiveHandle::new(transport.clone())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = transport;
        unreachable!("no transport without RoCE support")
    }
}

/// Open this rank's transport over the fabric every rank discovered, from their endpoint lists in
/// rank order.
#[cfg(target_os = "linux")]
fn effective_routing(owner: &NativeModel, routing: &Routing) -> Result<Routing, Failure> {
    let mut out = routing.clone();
    if let Some(cluster) = owner.cluster()
        && cluster.topology == flare_helios::runtime_core::wire::ClusterTopology::TopologyHubSpoke
    {
        let required = Shape::from_cluster_topology(cluster.topology);
        if out.shape != Shape::Mesh && out.shape != required {
            return Err(format!(
                "signed hub-and-spoke deployment requires {:?} RoCE topology; cannot override with {:?}",
                required, out.shape
            )
            .into());
        }
        out.shape = required;
    }
    Ok(out)
}

#[cfg(target_os = "linux")]
fn open(
    owner: &NativeModel,
    fabric: &flare_helios::execution::roce_fabric::Fabric,
    endpoints: &[Vec<u8>],
    routing: &Routing,
) -> Result<RoceTransport, Failure> {
    use flare_helios::execution::roce_fabric;

    let spec = owner
        .roce(0)
        .ok_or("multi-host core rank has no RoCE transport")?;
    let endpoints = endpoints
        .iter()
        .map(|bytes| roce_fabric::decode(bytes))
        .collect::<flare_helios::Result<Vec<_>>>()?;
    let topology = fabric.topology(&endpoints, spec.rank, routing.shape, routing.links)?;
    // SAFETY: The core restored the region at its recorded address; owner outlives the
    // transport, and no graph runs before every rank connected.
    Ok(unsafe { RoceTransport::open(spec, &topology)? })
}

#[cfg(target_os = "linux")]
fn connected(transport: &RoceTransport) -> String {
    let topology = transport.topology();
    format!(
        "{} rails per {}{}{}: {}",
        topology.rails,
        match topology.shape {
            Shape::Mesh => "peer",
            Shape::Ring => "neighbor (experimental CPU relay ring)",
            Shape::Chain => "neighbor (experimental CPU relay chain)",
            Shape::HairpinRing => "peer (experimental hardware-hairpin ring)",
            Shape::HairpinChain => "peer (experimental hardware-hairpin chain)",
            Shape::Star => "hub-spoke peer",
        },
        match topology.links {
            Links::All => "",
            Links::Shared => ", switch only",
        },
        match topology.traffic_class {
            0 => String::new(),
            class => format!(", traffic class {class}"),
        },
        topology.peer_routes().join("; ")
    )
}

/// The transport shape a rank was started with, the links it may route over, and the traffic class
/// its queue pairs use, as the ranks exchange them before planning routes: `mesh`, `ring`,
/// `chain`, `hairpin-ring`, or `hairpin-chain`, followed by ` switch-only` when direct cables are
/// excluded and by ` traffic-class N` when the class is not zero. A record without a nonzero class
/// is the one builds without a traffic class setting send.
#[cfg(target_os = "linux")]
fn shape_record(routing: &Routing) -> Vec<u8> {
    let links = match routing.links {
        Links::All => "",
        Links::Shared => " switch-only",
    };
    let class = match routing.roce.traffic_class {
        0 => String::new(),
        class => format!(" traffic-class {class}"),
    };
    format!("{}{links}{class}", routing.shape.name()).into_bytes()
}

/// Every rank must select the same shape, links and traffic class: a chain rank plans no route to
/// the far end that a ring rank would wait for, a switch-only rank routes a cabled partner over the
/// switch while the partner would wait on the cable, and a queue pair's traffic class sets the
/// switch priority of the packets it sends, so ranks with different classes would send one
/// direction of each link losslessly and the other best effort.
#[cfg(target_os = "linux")]
fn agree_shape(records: &[Vec<u8>], routing: &Routing) -> Result<(), Failure> {
    let local = shape_record(routing);
    if let Some(rank) = records.iter().position(|record| *record != local) {
        return Err(format!(
            "rank {rank} selected RoCE transport shape {} where this rank selected {}",
            String::from_utf8_lossy(&records[rank]),
            String::from_utf8_lossy(&local)
        )
        .into());
    }
    Ok(())
}

/// A rank's admitted connections to the rest of its cluster, made before it loads.
pub enum Membership {
    /// Rank zero's connection to each peer, ranks 1 onward.
    Zero(Vec<RankStream>),
    /// A peer's connection to rank zero.
    Peer(RankStream),
}

impl flare_helios::runtime_core::CacheAgreement for Membership {
    fn caches(&mut self, local: (u64, u64)) -> flare_helios::Result<(u64, u64)> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_capacity(peers, local),
            Membership::Peer(stream) => rendezvous::propose_capacity(stream, local),
        }
    }

    fn device_pools(&mut self, local: &[u64]) -> flare_helios::Result<Vec<u64>> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_device_pools(peers, local),
            Membership::Peer(stream) => rendezvous::propose_device_pools(stream, local),
        }
    }

    fn device_pages(&mut self, local_device: u64) -> flare_helios::Result<u64> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_device_pages(peers, local_device),
            Membership::Peer(stream) => rendezvous::propose_device_pages(stream, local_device),
        }
    }

    fn pool(
        &mut self,
        offer: flare_helios::offload::shard::PoolOffer,
    ) -> flare_helios::Result<Option<flare_helios::offload::shard::PoolPeers>> {
        use flare_helios::offload::shard;
        match self {
            Membership::Zero(peers) => Ok(shard::pool_rank_zero(offer, peers)?),
            Membership::Peer(stream) => Ok(shard::pool_peer(offer, stream)?),
        }
    }

    fn pool_approved(&mut self, approved: bool, world: usize) -> flare_helios::Result<bool> {
        self.all_ranks_accept(approved, world)
    }

    fn all_ranks_accept(&mut self, approved: bool, world: usize) -> flare_helios::Result<bool> {
        use flare_helios::execution::rendezvous;
        let records = match self {
            Membership::Zero(peers) => rendezvous::share_records(peers, vec![approved as u8])?,
            Membership::Peer(stream) => {
                rendezvous::exchange_record(stream, &[approved as u8], world)?
            }
        };
        Ok(records.iter().all(|record| record.as_slice() == [1]))
    }
}

/// Rank zero: exchange transport records with every admitted peer and wait until every rank's
/// transport is connected.
pub fn rank_zero(
    owner: &NativeModel,
    streams: Vec<RankStream>,
    progress: &StartupProgress,
    routing: Routing,
) -> Result<Joined<Vec<RankStream>>, Failure> {
    #[cfg(target_os = "linux")]
    {
        use flare_helios::execution::{rendezvous, roce_fabric};
        let mut streams = streams;

        let phase = progress.phase("Connect RoCE transport", None);
        // Every rank learns every rank's devices and the shape, then plans the same routes from them.
        let routing = effective_routing(owner, &routing)?;
        let fabric = roce_fabric::discover(&routing.roce)?;
        let shapes = rendezvous::share_records(&mut streams, shape_record(&routing))?;
        agree_shape(&shapes, &routing)?;
        let endpoints =
            rendezvous::share_records(&mut streams, roce_fabric::encode(&fabric.endpoints))?;
        let mut transport = open(owner, &fabric, &endpoints, &routing)?;
        let records = rendezvous::share_records(&mut streams, transport.local_record()?)?;
        transport.connect(&records)?;
        rendezvous::await_connected(&mut streams)?;
        phase.finish(connected(&transport));
        let is_hub_spoke = owner.cluster().is_some_and(|c| {
            c.topology == flare_helios::runtime_core::wire::ClusterTopology::TopologyHubSpoke
        });
        let phase = progress.phase("Join host prefix stores", None);
        if is_hub_spoke {
            phase.finish("hub-spoke (coordinator-local)");
        } else {
            match flare_helios::offload::shard::join_rank_zero(owner.offload(), &mut streams)? {
                Some(summary) => phase.finish(summary),
                None => phase.finish("none"),
            }
        }
        Ok(Joined {
            streams,
            transport: Arc::new(transport),
            records: None,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (owner, streams, progress, routing);
        Err(NO_TRANSPORT.into())
    }
}

/// A peer rank: exchange transport records with rank zero over its admitted stream, and connect.
pub fn peer(
    owner: &NativeModel,
    cluster: &ClusterRank,
    stream: RankStream,
    progress: &StartupProgress,
    routing: Routing,
) -> Result<Joined<RankStream>, Failure> {
    #[cfg(target_os = "linux")]
    {
        use flare_helios::execution::{rendezvous, roce_fabric};
        let mut stream = stream;

        let phase = progress.phase("Connect RoCE transport", None);
        let routing = effective_routing(owner, &routing)?;
        let fabric = roce_fabric::discover(&routing.roce)?;
        let shapes =
            rendezvous::exchange_record(&mut stream, &shape_record(&routing), cluster.world)?;
        agree_shape(&shapes, &routing)?;
        let endpoints = rendezvous::exchange_record(
            &mut stream,
            &roce_fabric::encode(&fabric.endpoints),
            cluster.world,
        )?;
        let mut transport = open(owner, &fabric, &endpoints, &routing)?;
        let records =
            rendezvous::exchange_record(&mut stream, &transport.local_record()?, cluster.world)?;
        transport.connect(&records)?;
        rendezvous::report_connected(&mut stream)?;
        phase.finish(connected(&transport));
        let is_hub_spoke = owner.cluster().is_some_and(|c| {
            c.topology == flare_helios::runtime_core::wire::ClusterTopology::TopologyHubSpoke
        });
        let phase = progress.phase("Join host prefix stores", None);
        let records = if is_hub_spoke {
            phase.finish("hub-spoke (coordinator-local)");
            None
        } else {
            let records = flare_helios::offload::shard::join_peer_with_codecs(
                owner.offload(),
                owner.gpu_codec_cubins().to_vec(),
                owner.copy_gate(),
                Some(&owner.gpu_codecs()),
                owner.offload_hub(),
                &mut stream,
                cluster.rank,
                cluster.world,
            )?;
            phase.finish(match &records {
                Some(service) => service.summary.clone(),
                None => "none".to_owned(),
            });
            records
        };
        Ok(Joined {
            streams: stream,
            transport: Arc::new(transport),
            records,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (owner, cluster, stream, progress, routing);
        Err(NO_TRANSPORT.into())
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use flare_helios::runtime_core::CacheAgreement;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn pool_approval_is_unanimous_and_waits_for_every_rank() {
        for peer_approved in [true, false] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let zero = listener.accept().unwrap().0;
            let (ready, started) = std::sync::mpsc::channel();
            let zero = std::thread::spawn(move || {
                let approved = Membership::Zero(vec![RankStream::Tcp(zero)])
                    .pool_approved(true, 2)
                    .unwrap();
                ready.send(approved).unwrap();
                approved
            });
            assert!(
                started
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .is_err()
            );
            let approved = Membership::Peer(RankStream::Tcp(peer))
                .pool_approved(peer_approved, 2)
                .unwrap();
            assert_eq!(approved, peer_approved);
            assert_eq!(started.recv().unwrap(), peer_approved);
            assert_eq!(zero.join().unwrap(), peer_approved);
        }
    }

    #[test]
    fn concurrency_selection_obeys_the_tightest_host() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let zero = listener.accept().unwrap().0;
        let select = |mut member: Membership, limit: usize| {
            (1..=8)
                .rev()
                .find(|&slots| member.all_ranks_accept(slots <= limit, 2).unwrap())
                .unwrap()
        };
        let zero =
            std::thread::spawn(move || select(Membership::Zero(vec![RankStream::Tcp(zero)]), 6));
        assert_eq!(select(Membership::Peer(RankStream::Tcp(peer)), 3), 3);
        assert_eq!(zero.join().unwrap(), 3);
    }

    #[test]
    fn device_pools_agreement_exchanges_cluster_minimum() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let zero = listener.accept().unwrap().0;
        let zero_handle = std::thread::spawn(move || {
            Membership::Zero(vec![RankStream::Tcp(zero)])
                .device_pools(&[80 << 30, 16 << 30])
                .unwrap()
        });
        let peer_agreed = Membership::Peer(RankStream::Tcp(peer))
            .device_pools(&[64 << 30, 24 << 30])
            .unwrap();
        let expected = vec![64 << 30, 16 << 30];
        assert_eq!(peer_agreed, expected);
        assert_eq!(zero_handle.join().unwrap(), expected);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod routing_tests {
    use super::*;

    #[test]
    fn ranks_agree_on_switch_only_links_and_mesh_keeps_its_record() {
        let mesh = Routing {
            shape: Shape::Mesh,
            links: Links::All,
            roce: Selection::default(),
        };
        let switched = Routing {
            links: Links::Shared,
            ..mesh.clone()
        };
        assert_eq!(shape_record(&mesh), b"mesh");
        assert_eq!(shape_record(&switched), b"mesh switch-only");
        let hairpin = Routing {
            shape: Shape::HairpinRing,
            ..mesh.clone()
        };
        assert_eq!(shape_record(&hairpin), b"hairpin-ring");
        assert!(agree_shape(&vec![shape_record(&hairpin); 4], &hairpin).is_ok());
        assert!(agree_shape(&[shape_record(&hairpin), shape_record(&mesh)], &hairpin).is_err());
        assert!(agree_shape(&vec![shape_record(&switched); 2], &switched).is_ok());
        let error = agree_shape(&[shape_record(&mesh), shape_record(&switched)], &mesh)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("rank 1 selected RoCE transport shape mesh switch-only where this rank selected mesh"),
            "{error}"
        );
    }

    #[test]
    fn ranks_agree_on_the_traffic_class_and_ignore_device_names() {
        let lossless = Routing {
            shape: Shape::Ring,
            links: Links::Shared,
            roce: Selection {
                devices: vec!["rocep1s0f1".into(), "roceP2p1s0f1".into()],
                traffic_class: 106,
            },
        };
        assert_eq!(shape_record(&lossless), b"ring switch-only traffic-class 106");
        // Hosts name their devices differently; only the class must match.
        let other_host = Routing {
            roce: Selection {
                devices: vec!["mlx5_1".into()],
                traffic_class: 106,
            },
            ..lossless.clone()
        };
        assert!(agree_shape(&[shape_record(&other_host), shape_record(&lossless)], &lossless).is_ok());
        let best_effort = Routing {
            roce: Selection::default(),
            ..lossless.clone()
        };
        assert_eq!(shape_record(&best_effort), b"ring switch-only");
        let error = agree_shape(&[shape_record(&lossless), shape_record(&best_effort)], &lossless)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("rank 1 selected RoCE transport shape ring switch-only where this rank selected ring switch-only traffic-class 106"),
            "{error}"
        );
    }
}

#[cfg(all(test, not(target_os = "linux")))]
mod transport_tests {
    use super::*;

    #[test]
    fn unsupported_build_rejects_multi_host_serving() {
        assert!(
            require_transport()
                .unwrap_err()
                .to_string()
                .contains("--features roce")
        );
    }
}
