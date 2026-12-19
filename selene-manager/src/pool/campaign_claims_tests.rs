/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::store::GetAnswer;

#[test]
fn t024b_pin_deadline_limits_timeout_to_pending_peer_exports() {
    let key = (INSTANCE, NONCE, 1);
    let layout = rank_layout(1);
    let endpoint = Key {
        consumed_tokens: 64,
        digest: [7; 16],
    };
    for peer in [true, false] {
        let (mut core, mut out) = core();
        let request = v2::Claim {
            claim_id: key.2,
            source: peer.then(|| v2::SourceRef {
                instance_id: vec![3; 16],
                session_incarnation: 2,
            }),
            key: Some(v2::PrefixKey {
                consumed_tokens: endpoint.consumed_tokens,
                digest: endpoint.digest.to_vec(),
            }),
            tier: v2::Tier::Dram as i32,
            mode: v2::CopyMode::SharedWindows as i32,
            want_row: true,
            ..Default::default()
        };
        let mp = MpState::new(MpSide::whole(&layout), MpSide::whole(&layout));
        let mut claim = Claim::new(key, 1, &request, mp, &core.cfg.limits, 8192);
        if peer {
            claim.source_proc = Some(([3; 16], [4; 16]));
            claim.source_sid = 2;
            claim.export = ExportState::Requested;
        } else {
            claim.manager = Some(ManagerGet {
                transfer: 1,
                checks: Default::default(),
                remaining: 0,
                pending: 0,
                starts: vec![0],
            });
            claim.records.push(v2::Record {
                key: request.key,
                pages: 1,
                row: true,
                ..Default::default()
            });
            claim.total_pages = 1;
            claim.row = true;
        }
        core.bind_claim_legs(&mut claim);
        let (pin, deadline) = (claim.pin_deadline, claim.deadline);
        core.claims.insert(key, claim);

        core.claim_timers(pin);
        if peer {
            assert_eq!(
                core.claims[&key].reason,
                v2::ClaimReason::SourceTimeout,
                "an unacknowledged peer export must time out at pin_deadline"
            );
            continue;
        }
        core.get_answer(
            key,
            Ok(GetAnswer::Leased {
                transfer: 1,
                windows: 1,
                packed: vec![None],
            }),
        );
        let reply = out.try_recv().unwrap().m.unwrap();
        assert!(
            matches!(reply, M::ClaimGranted(_)),
            "a manager-store lease granted after pin_deadline must still succeed: {reply:?}"
        );
        core.claim_timers(deadline);
        assert_eq!(core.claims[&key].reason, v2::ClaimReason::Deadline);
    }
}
