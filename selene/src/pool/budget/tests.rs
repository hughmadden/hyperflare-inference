/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
fn plan(arena: u64, staging: u64) -> Vec<PlannedRegion> {
    vec![
        PlannedRegion {
            name: "arena",
            bytes: arena,
        },
        PlannedRegion {
            name: "staging",
            bytes: staging,
        },
    ]
}

#[test]
fn approval_charges_whole_regions_and_each_gpu_before_registration() {
    let plan = plan(1 << 30, 1 << 29);
    let (host, device) = Budget::costs(plan.iter().map(|region| region.bytes)).unwrap();
    assert_eq!((host, device), (3 << 29, 3 << 20));
    let budget = Budget {
        host: Ok(host),
        devices: vec![(device, false); 2],
    };
    assert!(budget.approve(&plan).is_ok());
    assert_eq!(budget.charges(host, device), vec![device; 2]);
    assert!(
        Budget {
            host: Ok(host - 1),
            ..budget
        }
        .approve(&plan)
        .unwrap_err()
        .to_string()
        .contains("host budget")
    );
    let budget = Budget {
        host: Ok(host),
        devices: vec![(device, false), (device - 1, false)],
    };
    assert!(budget.approve(&plan).unwrap_err().to_string().contains("GPU 1"));
    assert!(Budget::costs(self::plan(u64::MAX, 1).iter().map(|region| region.bytes)).is_err());
}

#[test]
fn remote_staging_and_shared_memory_use_the_same_budget() {
    let plan = vec![PlannedRegion {
        name: "data-staging",
        bytes: 4097,
    }];
    assert_eq!(
        Budget::costs(plan.iter().map(|region| region.bytes)).unwrap(),
        (4097, 9)
    );
    let budget = Budget {
        host: Ok(4097),
        devices: vec![(2058, true), (2058, true), (9, false)],
    };
    assert_eq!(budget.charges(4097, 9), [2058, 2058, 9]);
    assert!(budget.approve(&plan).is_ok());
    assert!(
        Budget {
            host: Ok(4097),
            devices: vec![(2057, true), (2058, true)]
        }
        .approve(&plan)
        .is_err()
    );
    let missing_observation = Budget {
        host: Err("no memory observation".into()),
        devices: Vec::new(),
    }.approve(&plan).unwrap_err();
    assert_eq!(missing_observation.kind(), ErrorKind::Other);
    assert!(missing_observation.to_string().contains("no memory observation"));
}

#[test]
fn default_network_staging_stays_within_the_pre_direct_put_budget() {
    use crate::pool::net::Staging;
    use crate::shared::limits::{self, DEFAULT_CLAIM_SLOTS, Limits};

    // Default 4 MiB windows with default claims/exports/open puts register 16
    // staging slots (64 MiB), not the 28 slots / 112 MiB of an 8-claim client.
    let defaults = Limits::default();
    assert_eq!(defaults.max_claims_in_flight, 2);
    assert_eq!(DEFAULT_CLAIM_SLOTS, defaults.max_claims_in_flight);
    let geometry = [crate::testing::geometry(64, &[("kv", 4096)], 8192)];
    let scope = crate::shared::Scope::new([0; 32], [1; 16], &geometry).unwrap();
    let config = crate::pool::builder::pool_config(
        &crate::pool::PoolOptions {
            address: "unix:/tmp/selene.sock".into(),
            ca: None,
        },
        scope,
        vec![[7; 16]],
        0,
        None,
    )
    .unwrap();
    assert_eq!(config.claim_slots, 2);
    assert_eq!(config.export_slots, 2);
    let limits = defaults.to_wire();
    let slots = limits::staging_slots(&limits, config.claim_slots, config.export_slots);
    assert_eq!(slots, 16);
    let bytes = Staging::planned_bytes(slots, limits.max_window_bytes);
    assert_eq!(bytes, 64 << 20);

    // A host budget exactly fitting the 64 MiB staging plan approves today and
    // would have failed the 112 MiB 8-claim configuration.
    let plan = vec![PlannedRegion {
        name: "data-staging",
        bytes,
    }];
    let budget = Budget {
        host: Ok(bytes),
        devices: vec![(bytes.div_ceil(512), false)],
    };
    assert!(budget.approve(&plan).is_ok());
    let short = Budget {
        host: Ok(bytes - 1),
        devices: vec![(bytes.div_ceil(512), false)],
    };
    assert!(short.approve(&plan).is_err());
}
