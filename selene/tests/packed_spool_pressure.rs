// SPDX-License-Identifier: Apache-2.0

//! CPU microbenchmark of `CaptureWindow::take_direct`, not codec or serving latency.

#![cfg(feature = "codec")]

use flare_selene::{
    codec_copy::CaptureWindow,
    shared::{codec::Plan, wire::PackedUnit},
};
use std::time::Instant;

const RANKS: usize = 4;
const PAGES: usize = 64;
const SHARE: usize = 64 * 1024;
const SLAB: usize = RANKS * SHARE;

#[test]
#[ignore = "manual release benchmark; run with --ignored --nocapture --test-threads=1"]
fn direct_capture_finalization() {
    // Vary the zero tail to produce packets with different lengths and occasional literals.
    let plan = Plan::new(SHARE, &[]).unwrap();
    let mut seed = 1u64;
    let inputs: Vec<_> = (0..PAGES * RANKS)
        .map(|i| {
            let mut raw = vec![0; SHARE];
            for chunk in raw[..SHARE - (i % 8) * 4096].as_chunks_mut::<8>().0 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *chunk = seed.to_le_bytes();
            }
            let unit = PackedUnit {
                logical_index: (i / RANKS) as u64,
                stored_rank: (i % RANKS) as u32,
                ..Default::default()
            };
            let mut bytes = vec![0; plan.max_packet()];
            let (unit, used) = plan
                .encode_capture(unit, &[7; 32], &raw, &mut bytes, None)
                .unwrap();
            bytes.truncate(used);
            (unit, bytes)
        })
        .collect();
    let mut slabs = vec![0u8; PAGES * SLAB];
    for copies in [1, 2, 4] {
        let survivors = inputs.iter().step_by(copies);
        let retained: usize = survivors.clone().map(|(_, bytes)| bytes.len()).sum();
        let mut samples = [0; 11];
        for ns in &mut samples {
            let addrs = slabs
                .chunks_mut(SLAB)
                .map(|s| s.as_mut_ptr() as usize)
                .collect();
            let capture = CaptureWindow::with_slabs(addrs, vec![], SLAB);
            // Higher ranks reserve first, so the logical owner need not own the first copy.
            for page in inputs.as_chunks::<RANKS>().0 {
                for rank in (0..RANKS).rev() {
                    let (unit, bytes) = &page[rank / copies * copies];
                    let mut unit = unit.clone();
                    unit.stored_rank = rank as u32;
                    capture.push_slice(unit, bytes);
                }
            }
            let start = Instant::now();
            let (dir, keep, _, _) = capture.take_direct().unwrap().unwrap();
            *ns = start.elapsed().as_nanos();

            assert_eq!(keep, retained.div_ceil(SLAB));
            assert_eq!(dir.len(), survivors.len());
            for ((unit, offset), (source, bytes)) in dir.iter().zip(survivors.clone()) {
                let mut expected = source.clone();
                let rank = expected.stored_rank;
                expected.replicas = (rank + 1..rank + copies as u32).collect();
                assert_eq!(unit, &expected);
                let end = offset + bytes.len();
                assert!(end <= retained);
                assert!(
                    slabs[*offset..end] == bytes[..],
                    "incorrect bytes for page {}, rank {rank}",
                    unit.logical_index
                );
            }
        }
        let timed = &mut samples[2..];
        println!("copies={copies} retained_bytes={retained} samples_ns={timed:?}");
        timed.sort_unstable();
        println!("copies={copies} median_ns={}", timed[timed.len() / 2]);
    }
}
