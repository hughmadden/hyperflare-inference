/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

const MIB2: u64 = 2 * 1024 * 1024;

#[test]
fn t017_hugetlb_fit_requires_per_node_interleave_capacity_for_shared_and_split_slabs() {
    // Non-split (disk/pool/compression) allocates ONE shared registered mapping
    // for every TP rank context; each rank's GPU maps that slab, not a separate
    // physical copy. One rounded 8 MiB slab interleaved across two nodes fits
    // when each node can back its 4 MiB share.
    let slab = 4 * MIB2;
    assert!(
        hugetlb_fits_slab_counts(slab, 8, false, Some(slab), Some(&[slab / 2, slab / 2])),
        "one shared 8 MiB non-split slab needs one physical copy, not 8x, when interleave shares fit"
    );

    // Aggregate free pages alone are insufficient: MPOL_INTERLEAVE cannot back
    // the shared slab when one allowed node has no free pages.
    assert!(
        !hugetlb_fits_slab_counts(slab, 8, false, Some(slab), Some(&[slab, 0])),
        "non-split interleaved mapping requires every allowed node to back its share"
    );

    // Split pools allocate one physical part per rank, so the same 8 MiB slab
    // with eight ranks needs eight 2 MiB-rounded parts (16 MiB), not one copy.
    assert!(
        !hugetlb_fits_slab_counts(slab, 8, true, Some(slab), Some(&[slab, slab])),
        "eight rank-split parts need 8 x round_up(slab/8), not one slab"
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
