/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

const MIB2: u64 = 2 * 1024 * 1024;

#[test]
fn t017_hugetlb_fit_requires_all_ranks_and_per_node_interleave_capacity() {
    // Non-split (disk/pool/compression) maps a full slab on every TP rank.
    let slab = 4 * MIB2;
    assert!(
        !hugetlb_fits_slab_counts(
            slab,
            8,
            false,
            Some(2 * slab),
            Some(&[slab, slab]),
        ),
        "eight non-split ranks need 8x the slab, not the aggregate two-slab free pool"
    );

    // MPOL_INTERLEAVE cannot back a two-page slab when one allowed node has no free pages.
    let two_pages = 2 * MIB2;
    assert!(
        !hugetlb_fits_slab_counts(
            two_pages,
            1,
            false,
            Some(two_pages),
            Some(&[two_pages, 0]),
        ),
        "a single rank still needs every interleave domain to back its share"
    );
}
