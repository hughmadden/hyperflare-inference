/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    CacheGeometry, CheckpointId, History, HostStore, PageId, PublishedCheckpoint, StateSlotId,
    StoreEvent, StoreOutcome,
    offload::{
        self, CopierFactory, PrefixCacheOffload, Shared,
        sharded::{join_peer, join_rank_zero},
    },
    testing::{GpuMemory, IdentityRegistrar, TestHistory, geometry},
};
use std::sync::{Arc, Mutex, mpsc};

fn completed(store: &mut dyn HostStore) -> StoreEvent {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        if !events.is_empty() {
            assert_eq!(events.len(), 1);
            return events.remove(0);
        }
        assert!(Instant::now() < deadline, "record transfer stalled");
        std::thread::yield_now();
    }
}

#[cfg(feature = "codec")]
#[test]
fn t028_sharded_recovery_rejects_unreadable_agreed_v4_checkpoint_without_local_unlink() {
    struct CodecCopiers {
        profile: Option<[u8; 32]>,
        maps: Mutex<()>,
    }
    impl CopierFactory for CodecCopiers {
        fn mapped(
            &self,
            contexts: &[(usize, i32)],
            geometry: Vec<CacheGeometry>,
            _pool: &crate::slab::SlabPool,
        ) -> Result<crate::SharedCopier> {
            let _guard = self.maps.lock().unwrap();
            let ([page_plan, row_plan], default_profile) =
                crate::shared::codec_layout::plans_and_profile(
                    &geometry[0],
                    crate::shared::codec_layout::REVISION_CPU,
                )
                .unwrap();
            let layout = crate::Layout::new(&geometry)?;
            let rank = contexts[0].0;
            let gpu = GpuMemory::default();
            for page in 1..=2u32 {
                let data: Vec<u8> = if rank == 0 {
                    vec![page as u8; 4096]
                } else {
                    (0..4096usize)
                        .map(|i| ((i / 7 + page as usize * 13) % 19) as u8)
                        .collect()
                };
                gpu.pages.lock().unwrap().insert(page, data);
            }
            let row_data: Vec<u8> = if rank == 0 {
                vec![7u8; 3 * 4096]
            } else {
                (0..3 * 4096usize).map(|i| ((i / 5) % 23) as u8).collect()
            };
            gpu.rows.lock().unwrap().insert(1, row_data);
            let profile = self.profile.unwrap_or(default_profile);
            Ok(crate::testing::CodecCopier::new(
                layout,
                profile,
                Arc::new(page_plan),
                Arc::new(row_plan),
                gpu,
            )
            .shared())
        }
        fn unmapped(
            &self,
            _: &[(usize, i32)],
            _: Vec<CacheGeometry>,
        ) -> Result<Box<dyn crate::PageCopier>> {
            panic!("no manager pool")
        }
    }

    let directory = crate::testing::test_directory("sharded", "campaign-unreadable-agreed")
        .unwrap();
    let mut local = geometry(64, &[("kv", 4096)], 3 * 4096);
    local.placement = offload::KvCompression::Cpu;
    for plane in local.planes.iter().chain([&local.row]) {
        local.codec_fields.push(crate::geometry::CodecField {
            buffer: plane.name.clone(),
            offset: 0,
            length: plane.unit_bytes,
            encoding: 0,
        });
    }
    let prepare = |rank: usize| {
        let options = PrefixCacheOffload {
            compression: offload::KvCompression::Cpu,
            memory_bytes: Some(0),
            disk: Some(directory.join(format!("rank-{rank}"))),
            disk_limit: Some(1 << 20),
            ..Default::default()
        };
        let prep = offload::prepare_with_inputs(
            &options,
            [3; 32],
            vec![local.clone()],
            vec![(rank, 0)],
            offload::PrepareInputs {
                max_active: 8,
                input_staging: 0,
                shard: Some((rank, 2)),
                integrated: false,
                max_sequence_pages: None,
                rank_numa_nodes: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        (
            prep.into_shared().unwrap(),
            super::prepared_directory(&options, rank, &local),
        )
    };
    let join_pair = |zero: &Shared, peer: Arc<Shared>, factory: Arc<CodecCopiers>| {
        let (offer_tx, offer_rx) = mpsc::channel();
        let (reply_tx, reply_rx) = mpsc::channel();
        let service = std::thread::spawn(move || {
            join_peer(Some(&peer), 1, factory.as_ref(), |record| {
                reply_tx.send(record.to_vec()).unwrap();
                let offer = offer_rx.recv_timeout(Duration::from_secs(10)).unwrap();
                Ok(vec![offer, record.to_vec()])
            })
            .unwrap()
            .unwrap()
        });
        let address = "127.0.0.1:1".parse().unwrap();
        join_rank_zero(Some(zero), &[(address, address)], |mut offers| {
            offer_tx.send(offers.remove(1)).unwrap();
            Ok(vec![
                vec![],
                reply_rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            ])
        })
        .unwrap();
        service.join().unwrap()
    };

    let factory = Arc::new(CodecCopiers {
        profile: None,
        maps: Mutex::new(()),
    });
    let (zero, zero_dir) = prepare(0);
    let (peer, peer_dir) = prepare(1);
    let service = join_pair(&zero, peer, factory.clone());
    let mut store = offload::open(zero.take().unwrap(), factory.as_ref()).unwrap();

    let mut history = TestHistory::new([3; 32]);
    history.append(&[9; 129], &[]).unwrap();
    let key = history.key_at(128).unwrap();
    let checkpoint = PublishedCheckpoint {
        capture_role: crate::CaptureRole::Endpoint,
        id: CheckpointId::new(1),
        key,
        ancestors: Vec::new(),
        bucket: key.digest,
        chain_pages: vec![PageId(1), PageId(2)],
        tail_pages: 2,
        slot: StateSlotId(1),
        prefill_saved_ns: 0,
    };
    assert_eq!(store.store(&checkpoint).unwrap(), StoreOutcome::Queued);
    assert!(matches!(
        completed(store.as_mut()),
        StoreEvent::Stored { result: Ok(_), .. }
    ));
    store.close().unwrap();
    drop(store);
    service.join().unwrap();

    let zero_path = zero_dir.join(crate::record::file_name(&key));
    let peer_path = peer_dir.join(crate::record::file_name(&key));
    assert!(zero_path.is_file() && peer_path.is_file());

    // The geometry preserves the record namespace but the copier's receive
    // profile is a different codec revision.
    let mut shuffled = local.clone();
    shuffled.codec_fields[0].encoding = 1;
    let narrow_profile = crate::shared::codec_layout::profile(
        &shuffled,
        crate::shared::codec_layout::REVISION_GPU,
    )
    .unwrap();

    let (zero, _) = prepare(0);
    let (peer, _) = prepare(1);
    let service = join_pair(
        &zero,
        peer,
        Arc::new(CodecCopiers {
            profile: None,
            maps: Mutex::new(()),
        }),
    );
    let narrow = Arc::new(CodecCopiers {
        profile: Some(narrow_profile),
        maps: Mutex::new(()),
    });
    let opened = offload::open(zero.take().unwrap(), narrow.as_ref());
    match opened {
        Err(error) => {
            let message = error.to_string();
            service.join().unwrap();
            assert!(
                zero_path.is_file() && peer_path.is_file(),
                "mirrored recovery must not unlink an agreed checkpoint locally"
            );
            assert!(
                message.contains("cannot read agreed checkpoint"),
                "unexpected error: {message}"
            );
        }
        Ok(mut store) => {
            let _ = store.close();
            drop(store);
            let _ = service.join();
            drop(zero);
            let _ = std::fs::remove_dir_all(&directory);
            panic!(
                "opening a mirrored directory with a copier that cannot read the agreed v4 checkpoint succeeded; baseline unlinked rank zero's file"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&directory);
}
