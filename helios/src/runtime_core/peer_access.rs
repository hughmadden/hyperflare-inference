/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Access permissions for owned VMM mappings, including cache backing aliases.

use super::{
    NativeResources,
    driver::{Access, Location},
    format::invalid,
    merge_sorted_intervals,
};
use crate::Result;

pub(super) fn grant_mappings(
    owner: usize,
    name: &str,
    mappings: &[(u64, usize)],
    readers: &[(usize, i32)],
    mut grant: impl FnMut(&str, u64, usize, &[Access]) -> Result<()>,
) -> Result<()> {
    let access: Vec<_> = readers
        .iter()
        .map(|&(_, device)| Access {
            location: Location { kind: 1, device },
            flags: 3,
        })
        .collect();
    // Permissions belong to the allocation. CUDA accepts one grant across
    // contiguous mappings even when each alias needs a separate unmap later.
    // Never extend a grant across an unbacked part of the reservation.
    let mut intervals = Vec::with_capacity(mappings.len());
    for &(address, nbytes) in mappings {
        let end = address
            .checked_add(nbytes as u64)
            .filter(|&end| end > address)
            .ok_or_else(|| invalid(format!("invalid VMM mapping for {name:?} at {address:#x}")))?;
        intervals.push((address, end));
    }
    for (address, end) in merge_sorted_intervals(intervals) {
        let nbytes = usize::try_from(end - address)
            .map_err(|_| invalid(format!("VMM access range too large for {name:?}")))?;
        let operation = format!(
            "cuMemSetAccess owner_rank={owner} allocation={name:?} address={address:#x} bytes={nbytes} readers(rank,device)={readers:?}"
        );
        grant(&operation, address, nbytes, &access)?;
    }
    Ok(())
}

impl NativeResources {
    pub(super) unsafe fn grant_storage_access(&self, name: &str) -> Result<()> {
        let storage = &self.allocations[name];
        let local = [(self.rank, self.device)];
        let readers = self
            .peer_readers
            .get(&storage.address)
            .map_or(local.as_slice(), Vec::as_slice);
        grant_mappings(
            self.rank,
            name,
            &storage.mappings,
            readers,
            |operation, address, nbytes, access| unsafe {
                self.driver.check(
                    operation,
                    (self.driver.access)(address, nbytes, access.as_ptr(), access.len()),
                )
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, ExecutionError, error::CudaError};

    #[test]
    fn contiguous_mappings_share_one_grant_without_crossing_holes() {
        let mappings = [
            (0x400000, 0x200000),
            (0x800000, 0x200000),
            (0x200000, 0x200000),
        ];
        let readers = [(8, 3), (9, 1)];
        let mut calls = Vec::new();
        grant_mappings(
            8,
            "latent-kv",
            &mappings,
            &readers,
            |_, address, bytes, access| {
                calls.push((address, bytes));
                assert_eq!(
                    access.iter().map(|a| a.location.device).collect::<Vec<_>>(),
                    [3, 1]
                );
                assert!(access.iter().all(|a| a.location.kind == 1 && a.flags == 3));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls, [(0x200000, 0x400000), (0x800000, 0x200000)]);
        // Unbacked runtime allocations have no mapping to grant during fixed allocation.
        grant_mappings(8, "latent-kv", &[], &readers, |_, _, _, _| {
            panic!("unbacked grant")
        })
        .unwrap();
        // A continuation alias of shared KV keeps its own owner-only permissions.
        grant_mappings(
            8,
            "state",
            &[(0x800000, 0x200000)],
            &[(8, 3)],
            |_, _, _, access| {
                assert_eq!(access.len(), 1);
                assert_eq!(access[0].location.device, 3);
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn invalid_mapping_fails_before_granting_any_access() {
        for bad in [(0x400000, 0), (u64::MAX - 1, 2)] {
            let result = grant_mappings(
                0,
                "state",
                &[(0x200000, 0x200000), bad],
                &[(0, 0)],
                |_, _, _, _| panic!("unexpected grant"),
            );
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("invalid VMM mapping")
            );
        }
    }

    #[test]
    fn failing_grant_identifies_the_range_and_preserves_driver_status() {
        let error = grant_mappings(
            8,
            "latent-kv",
            &[
                (0x200000, 0x200000),
                (0x600000, 0x200000),
                (0x800000, 0x200000),
            ],
            &[(8, 3), (9, 1)],
            |operation, address, _, _| {
                if address == 0x200000 {
                    return Ok(());
                }
                Err(ExecutionError::Driver(CudaError {
                    operation: operation.into(),
                    code: 2,
                    name: "CUDA_ERROR_OUT_OF_MEMORY".into(),
                    description: "out of memory".into(),
                })
                .into())
            },
        )
        .unwrap_err();
        let Error::Execution(ExecutionError::Driver(driver)) = &error else {
            panic!("lost driver error")
        };
        assert_eq!(driver.code, 2);
        let message = error.to_string();
        for expected in [
            "cuMemSetAccess",
            "owner_rank=8",
            "latent-kv",
            "address=0x600000",
            "bytes=4194304",
            "[(8, 3), (9, 1)]",
            "CUDA_ERROR_OUT_OF_MEMORY",
        ] {
            assert!(message.contains(expected), "{message}");
        }
    }
}
