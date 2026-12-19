/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    arena::Arena,
    pool::{
        core::{OpenPeer, PoolConfig},
        index::{Entry, SourceId},
    },
};
use flare_selene::{History, testing::TestHistory};
use tokio::sync::mpsc;

fn open_session(page_tokens: u64) -> (Core, u64) {
    let (mut core, _handle, _events) = Core::new(
        PoolConfig::default(),
        v2::SharedMemory::default(),
        Arena::new(1 << 20).unwrap(),
        None,
    );
    let (tx, _rx) = mpsc::channel(64);
    let sid = core
        .open(
            OpenPeer {
                unix: true,
                pid: std::process::id(),
                uid: core.euid,
                gid: core.egid,
                pidfd: None,
            },
            v2::OpenSession {
                manager_incarnation: core.incarnation,
                instance_id: vec![1; 16],
                process_nonce: vec![2; 16],
                scope: Some(v2::Scope {
                    model_identity: vec![1; 32],
                    layout_fingerprint: vec![2; 16],
                    geometry: Some(v2::Geometry {
                        page_tokens,
                        ranks: vec![v2::RankPlanes {
                            plane_bytes: vec![4096],
                            row_bytes: 4096,
                        }],
                        page_record_bytes: 4096,
                        row_record_bytes: 4096,
                    }),
                }),
                ..Default::default()
            },
            tx,
        )
        .unwrap();
    (core, sid)
}

#[test]
fn t024a_row_only_endpoints_match_non_root_hash_buckets_before_first_full_page() {
    let (mut core, sid) = open_session(128);
    let mut history = TestHistory::new([1; 32]);
    history.append(&[7; 112], &[]).unwrap();
    let scope = core.sessions[&sid].scope;
    let index = &mut core.scopes.get_mut(&scope).unwrap().index;
    for tokens in [32u64, 64, 96] {
        index.upsert(
            SourceId::Manager,
            Entry {
                packed: false,
                required_profiles: Vec::new(),
                key: history.key_at(tokens).unwrap(),
                parent: None,
                bucket: history.bucket_at(tokens).unwrap(),
                tail_pages: 0,
                row: true,
                tier: flare_selene::shared::Tier::Dram,
                bytes: 4096,
            },
        );
    }

    for (before_tokens, expected) in [(48u64, &[32u64][..]), (112, &[96, 64][..])] {
        let boundaries: Vec<v2::PrefixKey> = std::iter::once(history.key_at(0).unwrap())
            .chain(history.aligned_boundaries().iter().copied())
            .take_while(|b| b.consumed_tokens < before_tokens)
            .map(|b| v2::PrefixKey {
                consumed_tokens: b.consumed_tokens,
                digest: b.digest.to_vec(),
            })
            .collect();
        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries,
                before_tokens,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        let tokens: Vec<_> = candidates
            .iter()
            .map(|c| c.key.as_ref().unwrap().consumed_tokens)
            .collect();
        assert_eq!(
            tokens, expected,
            "row-only matches in non-root hash buckets must be returned (before_tokens={before_tokens})"
        );
        for candidate in candidates {
            assert!(candidate.row);
            assert_eq!((candidate.pages, candidate.bytes), (0, 4096));
        }
    }
}
