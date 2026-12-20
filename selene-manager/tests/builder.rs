/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use flare_selene::{CacheGeometry, Result, pool::{Budget, PoolBuilder, PoolPeers, PreparedPool}};
use flare_selene::{
    pool::{PoolOptions, PoolStatus},
    testing::{TestHistory, TrackingRegistrar as Registrar},
};
use selene_manager::testing::{Manager, wait};
use std::{sync::Arc, thread, time::Duration};
fn unlimited() -> Budget {
    Budget {
        host: Ok(u64::MAX),
        devices: vec![(u64::MAX, false)],
    }
}
fn start_with_registrar(
    options: &PoolOptions,
    identity: [u8; 32],
    geometry: &[CacheGeometry],
    gpu_uuids: Vec<[u8; 16]>,
    registration_context: usize,
    budget: Budget,
    registrar: Arc<Registrar>,
    peers: Option<PoolPeers>,
    disk: bool,
) -> Result<(PreparedPool, Vec<u64>)> {
    PoolBuilder {
        options,
        identity,
        geometry,
        gpu_uuids,
        registration_context,
        budget,
        peers,
        disk,
    }
    .start(registrar)
}
struct NoCopies;
impl flare_selene::offload::CopierFactory for NoCopies {
    fn mapped(
        &self,
        _: &[(usize, i32)],
        _: Vec<CacheGeometry>,
        _: &flare_selene::slab::SlabPool,
    ) -> Result<flare_selene::SharedCopier> {
        panic!("no copy engine should be constructed")
    }
    fn unmapped(
        &self,
        _: &[(usize, i32)],
        _: Vec<CacheGeometry>,
    ) -> Result<Box<dyn flare_selene::PageCopier>> {
        panic!("no copy engine should be constructed")
    }
}
fn start(
    manager: &Manager,
    registrar: Arc<Registrar>,
    budget: Budget,
) -> Result<(PreparedPool, Vec<u64>)> {
    let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)];
    start_with_registrar(
        &PoolOptions { address: manager.address(), ca: None },
        [3; 32],
        &geometry,
        vec![[1; 16]],
        0,
        budget,
        registrar,
        None,
        false,
    )
}
#[test]
fn over_budget_startup_fails_before_registering_memory() {
    let mut manager = Manager::new();
    manager.run();
    for (budget, expected) in [
        (
            Budget {
                host: Ok(0),
                ..unlimited()
            },
            "host budget has 0 bytes left",
        ),
        (
            Budget {
                devices: vec![(1, false)],
                ..unlimited()
            },
            "budget has 1 bytes left",
        ),
    ] {
        let registrar = Arc::new(Registrar::default());
        let error = start(&manager, registrar.clone(), budget)
            .err()
            .expect("an unapproved pool must fail startup");
        assert_eq!(
            error.cause().and_then(|source| source.downcast_ref::<std::io::Error>()).map(|e| e.kind()),
            Some(std::io::ErrorKind::OutOfMemory),
        );
        let reason = error.to_string();
        for text in [
            "arena 8388608 bytes",
            "staging 8388608 bytes",
            "needs 16777216 host bytes",
            expected,
            "free host/device memory",
            "remove --prefix-cache-pool",
        ] {
            assert!(reason.contains(text), "{reason}");
        }
        assert!(registrar.calls.lock().unwrap().is_empty());
    }
}

#[test]
fn an_absent_manager_fails_startup_without_registering_memory() {
    let manager = Manager::new();
    let registrar = Arc::new(Registrar::default());
    let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)];
    let options = PoolOptions {
        address: manager.address(),
        ca: None,
    };
    let reason = PoolBuilder {
        options: &options,
        identity: [3; 32],
        geometry: &geometry,
        gpu_uuids: vec![[1; 16]],
        registration_context: 0,
        budget: unlimited(),
        peers: None,
        disk: false,
    }
    .start_with_wait(registrar.clone(), Duration::from_millis(20))
    .err()
    .expect("a configured pool must attach at startup")
    .to_string();
    for text in [
        "did not answer within 20ms",
        "No such file or directory",
        "remove --prefix-cache-pool",
    ] {
        assert!(reason.contains(text), "{reason}");
    }
    assert!(registrar.calls.lock().unwrap().is_empty());
}

#[test]
fn startup_wait_precedes_readiness_and_restart_never_registers_again() {
    let mut manager = Manager::new();
    let registrar = Arc::new(Registrar::default());
    let options = PoolOptions { address: manager.address(), ca: None };
    let registered = registrar.clone();
    let (ready, readiness) = std::sync::mpsc::channel();
    let startup = thread::spawn(move || {
        let geometry = vec![flare_selene::testing::geometry(64, &[("kv", 4096)], 4096)];
        let result = start_with_registrar(
            &options,
            [3; 32],
            &geometry,
            vec![[1; 16]],
            0,
            unlimited(),
            registered,
            None,
            false,
        )
        .unwrap();
        ready.send(()).unwrap();
        result
    });
    assert!(registrar.calls.lock().unwrap().is_empty());
    assert!(readiness.recv_timeout(Duration::from_millis(20)).is_err());
    manager.run();
    readiness.recv_timeout(Duration::from_secs(5)).unwrap();
    let (mut prepared, charges) = startup.join().unwrap();
    assert_eq!(charges, [(16 << 20) / 512]);
    assert_eq!(registrar.calls.lock().unwrap().len(), 2);
    let changed = vec![flare_selene::testing::geometry(128, &[("kv", 4096)], 4096)];
    assert!(
        prepared
            .start_copies(&[], changed, &NoCopies)
            .unwrap_err()
            .to_string()
            .contains("layouts disagree")
    );
    wait("startup", || prepared.client.as_ref().unwrap().status() == PoolStatus::Ready);
    manager.stop();
    wait("the old session to disconnect", || prepared.client.as_ref().unwrap().status() != PoolStatus::Ready);
    manager.run();
    wait("startup", || {
        prepared.client.as_ref().unwrap().status() == PoolStatus::Ready
    });
    assert_eq!(registrar.calls.lock().unwrap().len(), 2);
    manager.stop();
    manager.config.staging *= 2;
    manager.run();
    wait("startup", || {
        matches!(
            prepared.client.as_ref().unwrap().status(),
            PoolStatus::Disabled(_)
        )
    });
    assert_eq!(registrar.calls.lock().unwrap().len(), 2);
    assert_eq!(*registrar.drops.lock().unwrap(), 0);
    prepared.client.as_mut().unwrap().close().unwrap();
    assert_eq!(*registrar.drops.lock().unwrap(), 2);
    let mut store = prepared.attach(None, Duration::ZERO).unwrap();
    let mut history = TestHistory::new([3; 32]);
    history.append(&[7; 128], &[]).unwrap();
    assert!(store.lookup(&history, 0, u64::MAX).is_none());
    store.poll(&mut Vec::new()).unwrap();
    store.close().unwrap();
}

struct SimulatedCopierFactory {
    memory: flare_selene::testing::GpuMemory,
}

impl flare_selene::offload::CopierFactory for SimulatedCopierFactory {
    fn mapped(
        &self,
        _contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
        _pool: &flare_selene::slab::SlabPool,
    ) -> Result<flare_selene::SharedCopier> {
        flare_selene::testing::SimulatedGpu::shared_with(&geometry, self.memory.clone())
    }

    fn unmapped(
        &self,
        _contexts: &[(usize, i32)],
        geometry: Vec<CacheGeometry>,
    ) -> Result<Box<dyn flare_selene::PageCopier>> {
        let layout = flare_selene::Layout::new(&geometry)?;
        let shared =
            flare_selene::testing::SimulatedGpu::shared_with(&geometry, self.memory.clone())?;
        Ok(Box::new(SharedCopierAdapter(shared, layout)))
    }
}

struct SharedCopierAdapter(flare_selene::SharedCopier, flare_selene::Layout);

impl flare_selene::PageCopier for SharedCopierAdapter {
    fn layout(&self) -> &flare_selene::Layout {
        &self.1
    }

    fn submit(&mut self, job: flare_selene::copier::Job) -> Result<()> {
        self.0.lock().unwrap().submit(job)
    }

    fn poll(&mut self, replies: &mut Vec<flare_selene::copier::Reply>) {
        self.0.lock().unwrap().poll(replies);
    }

    fn in_flight(&self) -> usize {
        self.0.lock().unwrap().in_flight()
    }

    fn close(&mut self) -> Result<()> {
        self.0.lock().unwrap().close()
    }
}

fn two_rank_pool_peers(
    identity: [u8; 32],
    rank_geometry: &CacheGeometry,
) -> (PoolPeers, PoolPeers) {
    use flare_selene::pool::{PoolOffer, pool_peer, pool_rank_zero};
    let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
    let fp = flare_selene::geometry::fingerprint(std::slice::from_ref(rank_geometry));
    let offer0 = PoolOffer {
        enabled: true,
        identity,
        layout: fp,
        codec_profile: None,
        rank: 0,
        world: 2,
        gpu_uuid: [11; 16],
    };
    let offer1 = PoolOffer {
        enabled: true,
        identity,
        layout: fp,
        codec_profile: None,
        rank: 1,
        world: 2,
        gpu_uuid: [22; 16],
    };
    let records = vec![offer0.encode(), offer1.encode()];
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    let peer_records = records.clone();
    let peer_handle = thread::spawn(move || {
        pool_peer(offer1, &peer_records, || {
            Ok(vec![rx.recv().unwrap(), Vec::new()])
        })
        .unwrap()
        .unwrap()
    });
    let zero_peers = pool_rank_zero(offer0, &records, &[(addr, addr)], |mut offers| {
        tx.send(offers.remove(1)).unwrap();
        Ok(())
    })
    .unwrap()
    .unwrap();
    (zero_peers, peer_handle.join().unwrap())
}

#[test]
fn multi_host_pool_only_joins_and_restores_across_rank_processes() {
    use flare_selene::{
        InboundTicket, PageId, StateSlotId, StoreEvent, StoreOutcome,
        offload::{
            self, PrefixCacheOffload, PrepareInputs, Startup,
            sharded::{join_peer, join_rank_zero},
        },
        pool::LookupState,
        testing::{GpuMemory, IdentityRegistrar, Ids, checkpoint, geometry, pattern},
    };

    let mut manager = Manager::new();
    manager.run();
    let identity = [9; 32];
    let rank_geo = geometry(64, &[("kv", 4096)], 4096);
    let tp2_geo = vec![rank_geo.clone(), rank_geo.clone()];
    let tp2_layout = flare_selene::Layout::new(&tp2_geo).unwrap();
    let rank_layout = flare_selene::Layout::new(std::slice::from_ref(&rank_geo)).unwrap();
    let pool_opts = PoolOptions {
        address: manager.address(),
        ca: None,
    };

    // 1. Seed a real TP2 checkpoint into selene-manager via a single-process writer
    //    with distinct rank-0 and rank-1 halves for every page and the state row.
    let r_page = rank_layout.page_record_bytes as usize;
    let r_row = rank_layout.row_record_bytes as usize;
    let writer_memory = GpuMemory::default();
    let mut seed_p0 = vec![0u8; tp2_layout.page_record_bytes as usize];
    let mut seed_p1 = vec![0u8; tp2_layout.page_record_bytes as usize];
    let mut seed_row = vec![0u8; tp2_layout.row_record_bytes as usize];
    pattern(&mut seed_p0[..r_page], 101);
    pattern(&mut seed_p0[r_page..], 111);
    pattern(&mut seed_p1[..r_page], 202);
    pattern(&mut seed_p1[r_page..], 212);
    pattern(&mut seed_row[..r_row], 303);
    pattern(&mut seed_row[r_row..], 313);
    assert_ne!(seed_p0[..r_page], seed_p0[r_page..]);
    assert_ne!(seed_p1[..r_page], seed_p1[r_page..]);
    assert_ne!(seed_row[..r_row], seed_row[r_row..]);
    writer_memory
        .pages
        .lock()
        .unwrap()
        .insert(0, seed_p0.clone());
    writer_memory
        .pages
        .lock()
        .unwrap()
        .insert(1, seed_p1.clone());
    writer_memory
        .rows
        .lock()
        .unwrap()
        .insert(0, seed_row.clone());

    let mut history = TestHistory::new(identity);
    history.append(&[42; 128], &[]).unwrap();
    let mut ids = Ids::new();
    let cp = checkpoint(
        &mut ids,
        &history,
        128,
        None,
        vec![PageId(0), PageId(1)],
        2,
        StateSlotId(0),
    );
    let cp_key = cp.key;

    let writer_factory = SimulatedCopierFactory {
        memory: writer_memory,
    };
    let mut writer_startup = Startup::default();
    writer_startup
        .start_pool(
            PoolBuilder {
                options: &pool_opts,
                identity,
                geometry: &tp2_geo,
                gpu_uuids: vec![[1; 16], [2; 16]],
                registration_context: 0,
                budget: Budget {
                    host: Ok(u64::MAX),
                    devices: vec![(u64::MAX, false), (u64::MAX, false)],
                },
                peers: None,
                disk: false,
            },
            Arc::new(IdentityRegistrar),
            Ok,
        )
        .unwrap();
    let writer_offload = PrefixCacheOffload {
        memory_bytes: Some(tp2_layout.page_record_bytes * 16),
        pool: Some(pool_opts.clone()),
        drain_on_shutdown: Duration::from_secs(5),
        ..Default::default()
    };
    let writer_prep = offload::prepare_with_inputs(
        &writer_offload,
        identity,
        tp2_geo,
        vec![(0, 0), (1, 1)],
        PrepareInputs {
            max_active: 1,
            input_staging: 0,
            shard: None,
            integrated: false,
            max_sequence_pages: None,
            rank_numa_nodes: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    writer_startup.attach(writer_prep, &writer_factory).unwrap();
    wait("writer pool ready", || {
        writer_startup
            .shared()
            .unwrap()
            .lock()
            .as_ref()
            .and_then(|p| p.pool.as_ref())
            .and_then(|p| p.client.as_ref())
            .is_some_and(|c| c.status() == PoolStatus::Ready)
    });
    let writer_binding = writer_startup.binding(0).unwrap();
    let mut writer_store = offload::open(writer_binding.take().unwrap(), &writer_factory).unwrap();
    assert_eq!(writer_store.store(&cp).unwrap(), StoreOutcome::Queued);
    let mut events = Vec::new();
    wait("writer store", || {
        writer_store.poll(&mut events).unwrap();
        events.iter().any(
            |event| matches!(event, StoreEvent::Stored { checkpoint, .. } if *checkpoint == cp.id),
        )
    });
    // Closing drains the checkpoint into selene-manager.
    writer_store.close().unwrap();

    // 2. Start a multi-host pool-only TP2 instance (memory=0, disk=None, pool=Some).
    let (zero_peers, peer_peers) = two_rank_pool_peers(identity, &rank_geo);
    let reader_opts = PrefixCacheOffload {
        memory_bytes: Some(0),
        pool: Some(pool_opts.clone()),
        ..Default::default()
    };
    let zero_memory = GpuMemory::default();
    let peer_memory = GpuMemory::default();
    let zero_factory = SimulatedCopierFactory {
        memory: zero_memory.clone(),
    };
    let peer_factory = SimulatedCopierFactory {
        memory: peer_memory.clone(),
    };

    let peer_pool_opts = pool_opts.clone();
    let peer_geo = rank_geo.clone();
    let peer_reader_opts = reader_opts.clone();
    let peer_startup_thread = thread::spawn(move || {
        let mut startup = Startup::default();
        startup
            .start_pool(
                PoolBuilder {
                    options: &peer_pool_opts,
                    identity,
                    geometry: std::slice::from_ref(&peer_geo),
                    gpu_uuids: vec![[22; 16]],
                    registration_context: 1,
                    budget: unlimited(),
                    peers: Some(peer_peers),
                    disk: false,
                },
                Arc::new(IdentityRegistrar),
                Ok,
            )
            .unwrap();
        let prep = offload::prepare_with_inputs(
            &peer_reader_opts,
            identity,
            vec![peer_geo],
            vec![(1, 1)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: Some((1, 2)),
                integrated: false,
                max_sequence_pages: None,
                rank_numa_nodes: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        startup.attach(prep, &peer_factory).unwrap();
        (startup, peer_factory)
    });

    let mut zero_startup = Startup::default();
    zero_startup
        .start_pool(
            PoolBuilder {
                options: &pool_opts,
                identity,
                geometry: std::slice::from_ref(&rank_geo),
                gpu_uuids: vec![[11; 16]],
                registration_context: 0,
                budget: unlimited(),
                peers: Some(zero_peers),
                disk: false,
            },
            Arc::new(IdentityRegistrar),
            Ok,
        )
        .unwrap();
    let zero_prep = offload::prepare_with_inputs(
        &reader_opts,
        identity,
        vec![rank_geo.clone()],
        vec![(0, 0)],
        PrepareInputs {
            max_active: 1,
            input_staging: 0,
            shard: Some((0, 2)),
            integrated: false,
            max_sequence_pages: None,
            rank_numa_nodes: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    zero_startup.attach(zero_prep, &zero_factory).unwrap();
    let (peer_startup, peer_factory) = peer_startup_thread.join().unwrap();

    // Before join_rank_zero, neither rank zero nor peer bindings pass the gate.
    let zero_binding = zero_startup.binding(0).unwrap();
    let peer_binding = peer_startup.binding(1).unwrap();
    assert!(!zero_binding.sharded());
    assert!(!zero_binding.supports_rank_processes(1));
    assert!(!peer_binding.supports_rank_processes(1));

    // Join rank zero and peer rank 1 without any record directory.
    let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
    let (p2z_tx, p2z_rx) = std::sync::mpsc::channel::<Vec<u8>>();
    let (z2p_tx, z2p_rx) = std::sync::mpsc::channel::<Vec<Vec<u8>>>();
    let (join_summary, peer_service) = std::thread::scope(|scope| {
        let peer_shared = peer_startup.shared();
        let peer_factory_ref = &peer_factory;
        let peer_handle = scope.spawn(move || {
            join_peer(peer_shared, 1, peer_factory_ref, |record| {
                p2z_tx.send(record.to_vec()).unwrap();
                Ok(z2p_rx.recv().unwrap())
            })
            .unwrap()
            .expect("pool-only peer must return a pool rank agent service")
        });
        let summary = join_rank_zero(zero_startup.shared(), &[(addr, addr)], |mut offers| {
            let peer_record = p2z_rx.recv().unwrap();
            let offer_for_peer = offers.remove(1);
            z2p_tx
                .send(vec![offer_for_peer, peer_record.clone()])
                .unwrap();
            Ok(vec![Vec::new(), peer_record])
        })
        .unwrap();
        (summary, peer_handle.join().unwrap())
    });

    assert_eq!(join_summary.as_deref(), Some("pool only, restores only"));
    assert_eq!(peer_service.summary, "pool rank agent");
    assert!(!zero_binding.sharded());
    assert!(zero_binding.supports_rank_processes(1));
    assert!(!zero_binding.supports_rank_processes(0));
    assert!(!zero_binding.supports_rank_processes(2));
    assert!(!peer_binding.supports_rank_processes(1));

    wait("reader pool ready", || {
        zero_startup
            .shared()
            .unwrap()
            .lock()
            .as_ref()
            .and_then(|p| p.pool.as_ref())
            .and_then(|p| p.client.as_ref())
            .is_some_and(|c| c.status() == PoolStatus::Ready)
    });

    // 3. Open rank zero's restore-only PooledStore and restore the TP2 checkpoint.
    let mut reader_store = offload::open(zero_binding.take().unwrap(), &zero_factory).unwrap();
    assert!(!zero_binding.supports_rank_processes(1));

    // Restore-only: store() announces GPU state and returns Present without local copy-out.
    assert_eq!(reader_store.store(&cp).unwrap(), StoreOutcome::Present);

    let hit = {
        let mut found = None;
        wait("pool-only multi-host lookup", || {
            let mut poll_events = Vec::new();
            reader_store.poll(&mut poll_events).unwrap();
            let ticket = reader_store.begin_lookup(&history, 0).unwrap();
            wait("lookup reply", || {
                !matches!(ticket.state(), LookupState::Pending)
            });
            found = reader_store.lookup_for(Some(&ticket), &history, 0, u64::MAX);
            found.is_some()
        });
        found.unwrap()
    };
    assert_eq!(hit.key, cp_key);
    assert!(hit.pooled);

    reader_store
        .fetch(
            hit,
            InboundTicket {
                key: cp_key,
                pages: vec![PageId(10), PageId(11)],
                slot: StateSlotId(5),
            },
        )
        .unwrap();
    let mut fetch_events = Vec::new();
    wait("pool-only multi-host fetch", || {
        reader_store.poll(&mut fetch_events).unwrap();
        fetch_events
            .iter()
            .any(|event| matches!(event, StoreEvent::Fetched { key, .. } if *key == cp_key))
    });

    // Verify both rank 0 and rank 1 received their exact distinct halves of the TP2 checkpoint.
    assert_eq!(zero_memory.pages.lock().unwrap()[&10], seed_p0[..r_page]);
    assert_eq!(peer_memory.pages.lock().unwrap()[&10], seed_p0[r_page..]);
    assert_eq!(zero_memory.pages.lock().unwrap()[&11], seed_p1[..r_page]);
    assert_eq!(peer_memory.pages.lock().unwrap()[&11], seed_p1[r_page..]);
    assert_eq!(zero_memory.rows.lock().unwrap()[&5], seed_row[..r_row]);
    assert_eq!(peer_memory.rows.lock().unwrap()[&5], seed_row[r_row..]);

    reader_store.close().unwrap();
    peer_service.join().unwrap();
}

#[test]
fn multi_host_pool_only_join_rejects_mismatched_and_single_process_bindings() {
    use flare_selene::{
        offload::{self, PrefixCacheOffload, PrepareInputs, Startup, sharded::join_rank_zero},
        testing::{IdentityRegistrar, geometry},
    };

    let mut manager = Manager::new();
    manager.run();
    let identity = [17; 32];
    let rank_geo = geometry(64, &[("kv", 4096)], 4096);
    let pool_opts = PoolOptions {
        address: manager.address(),
        ca: None,
    };
    let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();

    // 1. Single-process pool-only (capture buffer, rank_process=false) must NEVER be accepted
    //    for separate rank processes even if passed to join_rank_zero.
    let mut single_startup = Startup::default();
    single_startup
        .start_pool(
            PoolBuilder {
                options: &pool_opts,
                identity,
                geometry: std::slice::from_ref(&rank_geo),
                gpu_uuids: vec![[1; 16]],
                registration_context: 0,
                budget: unlimited(),
                peers: None,
                disk: false,
            },
            Arc::new(IdentityRegistrar),
            Ok,
        )
        .unwrap();
    let single_opts = PrefixCacheOffload {
        memory_bytes: Some(0),
        pool: Some(pool_opts.clone()),
        ..Default::default()
    };
    let single_prep = offload::prepare_with_inputs(
        &single_opts,
        identity,
        vec![rank_geo.clone()],
        vec![(0, 0)],
        PrepareInputs {
            max_active: 1,
            input_staging: 0,
            shard: None,
            integrated: false,
            max_sequence_pages: None,
            rank_numa_nodes: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    single_startup.attach(single_prep, &NoCopies).unwrap();
    let single_binding = single_startup.binding(0).unwrap();
    let single_summary = join_rank_zero(single_startup.shared(), &[(addr, addr)], |_| {
        Ok(vec![Vec::new(), vec![0]])
    })
    .unwrap();
    assert!(single_summary.is_none());
    assert!(!single_binding.supports_rank_processes(1));

    // 2. Multi-host pool-only with mismatched peer count (2 rank peers vs 1 pool peer)
    //    must fail loudly and stay rejected by supports_rank_processes.
    let (zero_peers, peer_peers) = two_rank_pool_peers(identity, &rank_geo);
    let peer_pool_opts = pool_opts.clone();
    let peer_geo = rank_geo.clone();
    let peer_thread = thread::spawn(move || {
        let (mut peer_pool, _) = start_with_registrar(
            &peer_pool_opts,
            identity,
            std::slice::from_ref(&peer_geo),
            vec![[22; 16]],
            1,
            unlimited(),
            Arc::new(Registrar::default()),
            Some(peer_peers),
            false,
        )
        .unwrap();
        peer_pool.close().unwrap();
    });
    let mut mh_startup = Startup::default();
    mh_startup
        .start_pool(
            PoolBuilder {
                options: &pool_opts,
                identity,
                geometry: std::slice::from_ref(&rank_geo),
                gpu_uuids: vec![[11; 16]],
                registration_context: 0,
                budget: unlimited(),
                peers: Some(zero_peers),
                disk: false,
            },
            Arc::new(IdentityRegistrar),
            Ok,
        )
        .unwrap();
    let mh_prep = offload::prepare_with_inputs(
        &single_opts,
        identity,
        vec![rank_geo.clone()],
        vec![(0, 0)],
        PrepareInputs {
            max_active: 1,
            input_staging: 0,
            shard: Some((0, 2)),
            integrated: false,
            max_sequence_pages: None,
            rank_numa_nodes: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    mh_startup.attach(mh_prep, &NoCopies).unwrap();
    let mh_binding = mh_startup.binding(0).unwrap();

    // 2a. Peer reports disk enabled while rank zero is pool-only -> rejected.
    let fp = flare_selene::geometry::fingerprint(std::slice::from_ref(&rank_geo));
    let disk_mismatch = join_rank_zero(mh_startup.shared(), &[(addr, addr)], |_| {
        let mut reply = vec![1u8];
        reply.extend(fp);
        reply.extend(4096u64.to_le_bytes());
        reply.push(0u8);
        Ok(vec![Vec::new(), reply])
    })
    .unwrap_err()
    .to_string();
    assert!(
        disk_mismatch.contains("--prefix-cache-disk"),
        "{disk_mismatch}"
    );
    assert!(!mh_binding.supports_rank_processes(1));

    // 2b. Rank peer count disagrees with pool peer count -> rejected.
    let count_mismatch = join_rank_zero(mh_startup.shared(), &[(addr, addr), (addr, addr)], |_| {
        Ok(vec![Vec::new(), vec![0], vec![0]])
    })
    .unwrap_err()
    .to_string();
    assert!(
        count_mismatch.contains("pool peer count"),
        "{count_mismatch}"
    );
    assert!(!mh_binding.supports_rank_processes(1));
    assert!(!mh_binding.supports_rank_processes(2));

    // 3. Multi-host pool-only prepared store without an attached pool client must fail loudly.
    let unattached_prep = offload::prepare_with_inputs(
        &single_opts,
        identity,
        vec![rank_geo],
        vec![(0, 0)],
        PrepareInputs {
            max_active: 1,
            input_staging: 0,
            shard: Some((0, 2)),
            integrated: false,
            max_sequence_pages: None,
            rank_numa_nodes: None,
        },
        &IdentityRegistrar,
    )
    .unwrap();
    let mut unattached_startup = Startup::default();
    unattached_startup
        .attach(unattached_prep, &NoCopies)
        .unwrap();
    let unattached_binding = unattached_startup.binding(0).unwrap();
    let missing_client = join_rank_zero(unattached_startup.shared(), &[(addr, addr)], |_| {
        Ok(vec![Vec::new(), vec![0]])
    })
    .unwrap_err()
    .to_string();
    assert!(
        missing_client.contains("requires an attached pool client"),
        "{missing_client}"
    );
    assert!(!unattached_binding.supports_rank_processes(1));

    peer_thread.join().unwrap();
}
