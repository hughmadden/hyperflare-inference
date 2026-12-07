/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Fixed virtual aliases let immutable continuation rows borrow KV storage.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
};

use super::{
    NativeResources, Storage,
    driver::{AllocationProperties, Location},
    format::{Core, Memory, invalid},
};
use crate::Result;
use flare_selene::CacheGeometry;

#[derive(Clone, Debug)]
struct Chunk {
    plane: usize,
    offset: u64,
    bytes: u64,
    row_offset: u64,
    row_bytes: u64,
}

impl Chunk {
    fn record_conflicts(
        &self,
        geometry: &CacheGeometry,
        execution: u64,
        aliases: &mut [Range<u32>],
    ) {
        if self.row_bytes == 0 {
            return;
        }
        let unit = geometry.planes[self.plane].unit_bytes;
        let plane_bytes = geometry.page_capacity * unit;
        self.record_conflicts_bounded(geometry, execution, aliases, plane_bytes);
    }

    fn record_conflicts_bounded(
        &self,
        geometry: &CacheGeometry,
        execution: u64,
        aliases: &mut [Range<u32>],
        plane_bytes: u64,
    ) {
        if self.row_bytes == 0 {
            return;
        }
        let row = geometry.row.unit_bytes;
        let unit = geometry.planes[self.plane].unit_bytes;
        let end = self.row_offset + self.row_bytes;
        for id in
            (self.row_offset / row).max(execution)..end.div_ceil(row).min(geometry.row_capacity)
        {
            let first = self.offset + (id * row).saturating_sub(self.row_offset);
            let last = (self.offset + ((id + 1) * row).min(end) - self.row_offset).min(plane_bytes);
            if first < last {
                let range = &mut aliases[(id - execution) as usize];
                range.start = range.start.min((first / unit) as u32);
                range.end = range.end.max(last.div_ceil(unit) as u32);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Layout {
    alignment: u64,
    dedicated_snapshots: u64,
    fixed_bytes: u64,
    sentinel_granules: u64,
    chunks: Vec<Chunk>,
    pub aliases: Vec<Range<u32>>,
}

/// Physical bytes saved by aliasing full granules inside null continuation row zero onto one page.
pub(super) fn sentinel_saved_bytes(row_bytes: u64, alignment: u64) -> u64 {
    (row_bytes / alignment).saturating_sub(1) * alignment
}

pub(super) fn alias_plane(
    unit: u64,
    largest: u64,
    largest_count: u64,
    row: u64,
    page: u64,
    alignment: u64,
) -> bool {
    // A tiny plane can exclude hundreds of pages for one mapping granule. Borrow
    // from planes whose granules span at most a row's page cost, including the densest.
    // When a single row already spans at least two mapping-granule bands of the densest
    // planes, a half-width plane (largest == 2 * unit) aligns every granule boundary to
    // an even densest-plane granule boundary; midpoint-ordered placement pairs it with
    // the enclosing densest-plane band without widening any row's conflict span.
    unit == largest
        || alignment.div_ceil(unit) <= row.div_ceil(page)
        || (largest == unit.saturating_mul(2)
            && row.div_ceil(largest_count.saturating_mul(alignment).max(1)) >= 2)
}

pub(super) fn eligible_planes(geometry: &CacheGeometry, row_alignment: u64) -> Vec<bool> {
    let largest = geometry.planes.iter().map(|p| p.unit_bytes).max().unwrap();
    let largest_count = geometry
        .planes
        .iter()
        .filter(|p| p.unit_bytes == largest)
        .count() as u64;
    let row_bytes = geometry.row.unit_bytes;
    let page_bytes = geometry.page_bytes();
    geometry
        .planes
        .iter()
        .map(|p| alias_plane(p.unit_bytes, largest, largest_count, row_bytes, page_bytes, row_alignment))
        .collect()
}

#[cfg(test)]
pub(super) fn union_aliases(layouts: &[Layout], snapshots: usize) -> Vec<Range<u32>> {
    let mut union = vec![u32::MAX..0; snapshots];
    for layout in layouts {
        for (u, range) in union.iter_mut().zip(&layout.aliases) {
            if !range.is_empty() {
                u.start = u.start.min(range.start);
                u.end = u.end.max(range.end);
            }
        }
    }
    for u in &mut union {
        if *u == (u32::MAX..0) {
            *u = 0..0;
        }
    }
    union
}

impl Layout {
    /// Fixed continuation-row physical segments: `(mapping_count, chunk_bytes, tail_bytes)`.
    /// When `sentinel_granules > 1`, null row zero's leading granules alias one `alignment`-sized
    /// physical chunk across `mapping_count` offsets and `tail_bytes` backs the remainder;
    /// otherwise one chunk covers `fixed_bytes` with `tail_bytes == 0`.
    fn fixed_segments(&self) -> (u64, u64, u64) {
        let count = self.sentinel_granules.max(1);
        let granule = if count > 1 {
            self.alignment
        } else {
            self.fixed_bytes
        };
        (count, granule, self.fixed_bytes - granule * count)
    }

    /// Backing handles and per-device address mappings created by this layout.
    pub(super) fn handle_charge(&self, row_readers: u64, plane_readers: &[u64]) -> Result<u64> {
        let (count, granule, tail) = self.fixed_segments();
        let mut fixed_charge = if granule > 0 {
            1u64.checked_add(
                count
                    .checked_mul(row_readers)
                    .ok_or_else(|| invalid("mapping handle count overflow"))?,
            )
            .ok_or_else(|| invalid("mapping handle count overflow"))?
        } else {
            0
        };
        if tail > 0 {
            fixed_charge = fixed_charge
                .checked_add(1)
                .and_then(|n| n.checked_add(row_readers))
                .ok_or_else(|| invalid("mapping handle count overflow"))?;
        }
        self.chunks
            .iter()
            .try_fold(fixed_charge, |total, chunk| {
                total
                    .checked_add(1)
                    .and_then(|n| n.checked_add(plane_readers[chunk.plane]))
                    .and_then(|n| n.checked_add(if chunk.row_bytes == 0 { 0 } else { row_readers }))
                    .ok_or_else(|| invalid("mapping handle count overflow"))
            })
    }

    pub(super) fn plane_backed_bytes(&self, plane: usize) -> u64 {
        self.chunks
            .iter()
            .filter(|chunk| chunk.plane == plane)
            .map(|chunk| chunk.offset + chunk.bytes)
            .max()
            .unwrap_or(0)
    }

    /// Re-record snapshot conflict page ranges using each plane's actual physical backed extent
    /// (needed when alignment padding above `snapshot_pages_cap * unit` still lies below the
    /// elastic KV start offset and shares a page with a snapshot chunk).
    pub(super) fn extend_aliases_for_backing(
        &mut self,
        geometry: &CacheGeometry,
        execution: u64,
        max_page: u32,
    ) {
        let mut aliases = vec![u32::MAX..0; self.aliases.len()];
        for chunk in &self.chunks {
            let backed = self.plane_backed_bytes(chunk.plane);
            chunk.record_conflicts_bounded(geometry, execution, &mut aliases, backed);
        }
        for (dst, src) in self.aliases.iter_mut().zip(aliases) {
            if src != (u32::MAX..0) && src.start < src.end {
                let clamped_end = src.end.min(max_page);
                if src.start < clamped_end {
                    if dst.start >= dst.end {
                        *dst = src.start..clamped_end;
                    } else {
                        dst.start = dst.start.min(src.start);
                        dst.end = dst.end.max(clamped_end);
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn row_conflicts(&self, geometry: &CacheGeometry, row: u64) -> BTreeSet<u64> {
        let start = row * geometry.row.unit_bytes;
        let end = start + geometry.row.unit_bytes;
        let mut pages = BTreeSet::new();
        for chunk in &self.chunks {
            let low = start.max(chunk.row_offset);
            let high = end.min(chunk.row_offset + chunk.row_bytes);
            if low < high {
                let unit = geometry.planes[chunk.plane].unit_bytes;
                pages.extend(
                    (chunk.offset + low - chunk.row_offset) / unit
                        ..(chunk.offset + high - chunk.row_offset)
                            .div_ceil(unit)
                            .min(geometry.page_capacity),
                );
            }
        }
        pages
    }

    #[cfg(test)]
    pub(super) fn verify_physical_invariants(&self, geometry: &CacheGeometry, execution: u64) {
        let (count, granule, tail) = self.fixed_segments();
        assert_eq!(count * granule + tail, self.fixed_bytes);
        if execution > 0 && geometry.row.unit_bytes / self.alignment > 1 {
            assert_eq!(
                self.sentinel_granules,
                geometry.row.unit_bytes / self.alignment
            );
            assert_eq!(granule, self.alignment);
        } else {
            assert_eq!(self.sentinel_granules, 0);
            assert_eq!(tail, 0);
        }
        for (plane, p) in geometry.planes.iter().enumerate() {
            let mut pieces: Vec<_> = self.chunks.iter().filter(|c| c.plane == plane).collect();
            pieces.sort_by_key(|c| c.offset);
            let mut end = 0;
            for piece in pieces {
                assert_eq!(piece.offset, end, "plane {plane} gap/overlap");
                assert_eq!(piece.bytes % self.alignment, 0);
                assert_eq!(piece.row_offset % self.alignment, 0);
                assert!(piece.row_bytes == 0 || piece.row_bytes == piece.bytes);
                end += piece.bytes;
            }
            assert_eq!(
                end,
                (geometry.page_capacity * p.unit_bytes).div_ceil(self.alignment) * self.alignment,
                "plane {plane} total coverage"
            );
        }
        let mut mapped: Vec<_> = self.chunks.iter().filter(|c| c.row_bytes != 0).collect();
        mapped.sort_by_key(|c| c.row_offset);
        let mut cursor = self.fixed_bytes;
        for chunk in mapped {
            assert_eq!(chunk.row_offset, cursor);
            cursor += chunk.row_bytes;
        }
        assert_eq!(
            cursor.max(self.fixed_bytes),
            (geometry.row_capacity * geometry.row.unit_bytes).div_ceil(self.alignment)
                * self.alignment
        );
        for (snapshot, range) in self.aliases.iter().enumerate() {
            let touched = self.row_conflicts(geometry, execution + snapshot as u64);
            if touched.is_empty() {
                assert_eq!(range, &(0..0));
            } else {
                assert!((range.start as u64) <= *touched.first().unwrap());
                assert!((range.end as u64) > *touched.last().unwrap());
            }
        }
    }

    #[cfg(test)]
    pub fn new(
        geometry: &CacheGeometry,
        execution: u64,
        alignments: &[u64],
        row_alignment: u64,
    ) -> Result<Self> {
        Self::new_with_dedicated(geometry, execution, 0, alignments, row_alignment)
    }

    pub fn new_with_dedicated(
        geometry: &CacheGeometry,
        execution: u64,
        dedicated_snapshots: u64,
        alignments: &[u64],
        row_alignment: u64,
    ) -> Result<Self> {
        let mut layout = Self::unmerged_with_dedicated(
            geometry,
            execution,
            dedicated_snapshots,
            alignments,
            row_alignment,
        )?;
        layout.pack_rows(geometry)?;
        Ok(layout)
    }

    #[cfg(test)]
    fn unmerged(
        geometry: &CacheGeometry,
        execution: u64,
        alignments: &[u64],
        row_alignment: u64,
    ) -> Result<Self> {
        Self::unmerged_with_dedicated(geometry, execution, 0, alignments, row_alignment)
    }

    fn unmerged_with_dedicated(
        geometry: &CacheGeometry,
        execution: u64,
        dedicated_snapshots: u64,
        alignments: &[u64],
        row_alignment: u64,
    ) -> Result<Self> {
        if alignments.len() != geometry.planes.len()
            || alignments
                .iter()
                .any(|&alignment| alignment != row_alignment)
        {
            return Err(invalid(
                "cache aliases require matching CUDA allocation granularity",
            ));
        }
        let fixed_rows = execution
            .saturating_add(dedicated_snapshots)
            .min(geometry.row_capacity);
        // Interleave short page runs so a snapshot borrows approximately its
        // own byte cost in logical pages. Requests allocate low page IDs first.
        let group = if geometry.row_capacity <= fixed_rows {
            geometry.page_capacity.max(1)
        } else {
            (geometry.row.unit_bytes / geometry.page_bytes() / 8).clamp(1, 32)
        };
        Self::grouped_with_dedicated(
            geometry,
            execution,
            dedicated_snapshots,
            row_alignment,
            group,
        )
    }

    #[cfg(test)]
    fn grouped(
        geometry: &CacheGeometry,
        execution: u64,
        row_alignment: u64,
        group: u64,
    ) -> Result<Self> {
        Self::grouped_with_dedicated(geometry, execution, 0, row_alignment, group)
    }

    fn grouped_with_dedicated(
        geometry: &CacheGeometry,
        execution: u64,
        dedicated_snapshots: u64,
        row_alignment: u64,
        group: u64,
    ) -> Result<Self> {
        let row_bytes = geometry.row.unit_bytes;
        let fixed_rows = execution
            .saturating_add(dedicated_snapshots)
            .min(geometry.row_capacity);
        let fixed_bytes = (fixed_rows * row_bytes).div_ceil(row_alignment) * row_alignment;
        let row_end = (geometry.row_capacity * row_bytes).div_ceil(row_alignment) * row_alignment;
        let snapshots = geometry.row_capacity - execution;
        let mut aliases = vec![u32::MAX..0; snapshots as usize];
        let mut cursor = fixed_bytes;
        let mut chunks = Vec::new();
        let eligible = eligible_planes(geometry, row_alignment);
        let mut remaining_prefix: Vec<u64> = geometry
            .planes
            .iter()
            .map(|p| {
                (geometry.page_capacity * p.unit_bytes).div_ceil(row_alignment) * row_alignment
            })
            .collect();
        // Order eligible backing chunks by descending logical-page interval midpoint so
        // wider granules sit centered within the matching page band of denser planes
        // rather than extending a row's enclosing conflict range across adjacent bands.
        struct PlannedChunk {
            midpoint: u64,
            page_end: u64,
            unit_bytes: u64,
            plane: usize,
            offset: u64,
            bytes: u64,
        }
        let mut planned = Vec::new();
        for (plane, p) in geometry.planes.iter().enumerate() {
            if !eligible[plane] {
                continue;
            }
            let plane_aligned = remaining_prefix[plane];
            for group_id in 0..geometry.page_capacity.div_ceil(group) {
                let first = group_id * group;
                let last = (first + group).min(geometry.page_capacity);
                let offset = first * p.unit_bytes / row_alignment * row_alignment;
                let end = if last == geometry.page_capacity {
                    plane_aligned
                } else {
                    last * p.unit_bytes / row_alignment * row_alignment
                };
                if end == offset {
                    continue;
                }
                let page_start = offset / p.unit_bytes;
                let page_end = end.div_ceil(p.unit_bytes).min(geometry.page_capacity);
                planned.push(PlannedChunk {
                    midpoint: page_start.saturating_add(page_end),
                    page_end,
                    unit_bytes: p.unit_bytes,
                    plane,
                    offset,
                    bytes: end - offset,
                });
            }
        }
        // Within each plane, chunks partition [0, plane_aligned) contiguously and both
        // midpoint and page_end are monotone in offset, so sorting visits each eligible
        // plane in strictly descending offset order.
        planned.sort_unstable_by_key(|c| {
            (
                std::cmp::Reverse(c.midpoint),
                std::cmp::Reverse(c.page_end),
                std::cmp::Reverse(c.unit_bytes),
                c.plane,
                std::cmp::Reverse(c.offset),
            )
        });
        for item in planned {
            if cursor == row_end {
                break;
            }
            debug_assert_eq!(remaining_prefix[item.plane], item.offset + item.bytes);
            let mapped = item.bytes.min(row_end - cursor);
            let chunk = Chunk {
                plane: item.plane,
                offset: item.offset,
                bytes: mapped,
                row_offset: cursor,
                row_bytes: mapped,
            };
            chunk.record_conflicts(geometry, execution, &mut aliases);
            chunks.push(chunk);
            cursor += mapped;
            remaining_prefix[item.plane] = item.offset;
            if mapped < item.bytes {
                // NVIDIA Linux driver 615.71.10 rejects partial-handle cuMemMap aliases on
                // Blackwell VMM allocations when a trailing unaliased tail shares the handle.
                // Keep the unaliased plane tail as an independent physical handle.
                chunks.push(Chunk {
                    plane: item.plane,
                    offset: item.offset + mapped,
                    bytes: item.bytes - mapped,
                    row_offset: cursor,
                    row_bytes: 0,
                });
                break;
            }
        }
        for (plane, bytes) in remaining_prefix.into_iter().enumerate() {
            if bytes > 0 {
                chunks.push(Chunk {
                    plane,
                    offset: 0,
                    bytes,
                    row_offset: cursor,
                    row_bytes: 0,
                });
            }
        }
        if cursor < row_end {
            return Err(invalid("KV backing cannot cover continuation aliases"));
        }
        for range in &mut aliases {
            if *range == (u32::MAX..0) {
                *range = 0..0;
            } else if range.start >= range.end {
                return Err(invalid("continuation alias lacks a KV conflict range"));
            }
        }
        let sentinel_granules = if execution > 0 && row_bytes / row_alignment > 1 {
            row_bytes / row_alignment
        } else {
            0
        };
        Ok(Self {
            alignment: row_alignment,
            dedicated_snapshots: fixed_rows.saturating_sub(execution),
            fixed_bytes,
            sentinel_granules,
            chunks,
            aliases,
        })
    }

    /// Permute equal page spans, then merge adjacent backing inside one row.
    /// Neither operation changes any row's conflicting KV pages. Chunks crossing
    /// a row boundary retain their row span and are never moved or merged.
    fn pack_rows(&mut self, geometry: &CacheGeometry) -> Result<()> {
        let row_bytes = geometry.row.unit_bytes;
        let contained_row = |chunk: &Chunk| {
            if chunk.row_bytes == 0 || chunk.row_bytes != chunk.bytes {
                return None;
            }
            let row = chunk.row_offset / row_bytes;
            let end = chunk.row_offset.checked_add(chunk.bytes)?;
            ((end - 1) / row_bytes == row).then_some(row)
        };
        let mut spans: BTreeMap<(u64, u64, u64), Vec<usize>> = BTreeMap::new();
        for (index, chunk) in self.chunks.iter().enumerate() {
            spans
                .entry((
                    geometry.planes[chunk.plane].unit_bytes,
                    chunk.offset,
                    chunk.bytes,
                ))
                .or_default()
                .push(index);
        }
        let mut spans: Vec<_> = spans.into_values().collect();
        spans.retain(|indices| {
            indices
                .iter()
                .any(|&i| contained_row(&self.chunks[i]).is_some())
        });
        spans.sort_by_key(|indices| {
            indices
                .iter()
                .filter_map(|&i| {
                    (self.chunks[i].row_bytes != 0).then_some(self.chunks[i].row_offset)
                })
                .min()
                .unwrap()
        });
        let mut previous: HashMap<(u64, usize), u64> = HashMap::new();
        for indices in spans {
            let mut available: BTreeSet<_> =
                indices.iter().map(|&i| self.chunks[i].plane).collect();
            let mut assignments = vec![None; indices.len()];
            // Favor the plane already present at the adjacent page span in this
            // row. Every candidate has identical byte and logical-page geometry.
            for (assignment, &index) in assignments.iter_mut().zip(&indices) {
                let chunk = &self.chunks[index];
                let Some(row) = contained_row(chunk) else {
                    continue;
                };
                if let Some(plane) = available.iter().copied().find(|&plane| {
                    previous.get(&(row, plane)).copied() == chunk.offset.checked_add(chunk.bytes)
                }) {
                    *assignment = Some(plane);
                    available.remove(&plane);
                }
            }
            let mut remaining = available.into_iter();
            for (&index, assignment) in indices.iter().zip(assignments) {
                let chunk = &mut self.chunks[index];
                chunk.plane = assignment.unwrap_or_else(|| remaining.next().unwrap());
                if let Some(row) = contained_row(chunk) {
                    previous.insert((row, chunk.plane), chunk.offset);
                }
            }
        }

        let mut rows: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (index, chunk) in self.chunks.iter().enumerate() {
            if let Some(row) = contained_row(chunk) {
                rows.entry(row).or_default().push(index);
            }
        }
        let mut retained = vec![true; self.chunks.len()];
        let mut replacements: HashMap<usize, Vec<Chunk>> = HashMap::new();
        for mut indices in rows.into_values() {
            indices.sort_by_key(|&i| self.chunks[i].row_offset);
            // Only move chunks within an uninterrupted interval of this row.
            let mut start = 0;
            while start < indices.len() {
                let mut end = start + 1;
                while end < indices.len() {
                    let previous = &self.chunks[indices[end - 1]];
                    if previous.row_offset.checked_add(previous.row_bytes)
                        != Some(self.chunks[indices[end]].row_offset)
                    {
                        break;
                    }
                    end += 1;
                }
                let interval = &indices[start..end];
                let mut chunks: Vec<_> = interval.iter().map(|&i| self.chunks[i].clone()).collect();
                chunks.sort_by_key(|c| (c.plane, c.offset));
                let mut merged: Vec<Chunk> = Vec::new();
                for chunk in chunks {
                    if let Some(last) = merged.last_mut().filter(|last| {
                        last.plane == chunk.plane
                            && last.offset.checked_add(last.bytes) == Some(chunk.offset)
                    }) {
                        last.bytes = last.bytes.checked_add(chunk.bytes).ok_or_else(|| {
                            invalid("merged cache backing overflows address space")
                        })?;
                        last.row_bytes = last.bytes;
                    } else {
                        merged.push(chunk);
                    }
                }
                let mut cursor = self.chunks[interval[0]].row_offset;
                for chunk in &mut merged {
                    chunk.row_offset = cursor;
                    cursor = cursor.checked_add(chunk.row_bytes).ok_or_else(|| {
                        invalid("merged continuation mapping overflows address space")
                    })?;
                }
                for &index in interval {
                    retained[index] = false;
                }
                replacements.insert(interval[0], merged);
                start = end;
            }
        }
        let chunks = std::mem::take(&mut self.chunks);
        for (index, chunk) in chunks.into_iter().enumerate() {
            if let Some(merged) = replacements.remove(&index) {
                self.chunks.extend(merged);
            } else if retained[index] {
                self.chunks.push(chunk);
            }
        }
        Ok(())
    }

    /// Use only pages already eligible for a live snapshot prefix. Group the
    /// longest contiguous run available in one plane into one physical handle.
    fn pack_prefixes(&self, geometry: &CacheGeometry, execution: u64) -> Option<Self> {
        let row_bytes = geometry.row.unit_bytes;
        let mut cursor = self.fixed_bytes;
        let mut row_end = cursor;
        let mut remaining = vec![0; geometry.planes.len()];
        let mut borrowed = vec![false; remaining.len()];
        for chunk in &self.chunks {
            remaining[chunk.plane] = remaining[chunk.plane].max(chunk.offset + chunk.bytes);
            borrowed[chunk.plane] |= chunk.row_bytes > 0;
            row_end += chunk.row_bytes;
        }
        let mut chunks = Vec::new();
        let mut aliases = vec![u32::MAX..0; self.aliases.len()];
        while cursor < row_end {
            let row = cursor / row_bytes - execution;
            let floor = u64::from(self.aliases[row as usize].start);
            let (length, _, std::cmp::Reverse(plane)) = geometry
                .planes
                .iter()
                .enumerate()
                .filter(|(plane, _)| borrowed[*plane])
                .filter_map(|(plane, p)| {
                    let low = (floor * p.unit_bytes).div_ceil(self.alignment) * self.alignment;
                    let length = remaining[plane].saturating_sub(low).min(row_end - cursor);
                    (length > 0).then_some((
                        length,
                        remaining[plane].div_ceil(p.unit_bytes),
                        std::cmp::Reverse(plane),
                    ))
                })
                .max()?;
            remaining[plane] -= length;
            let offset = remaining[plane];
            let end = cursor + length;
            let chunk = Chunk {
                plane,
                offset,
                bytes: length,
                row_offset: cursor,
                row_bytes: length,
            };
            chunk.record_conflicts(geometry, execution, &mut aliases);
            chunks.push(chunk);
            cursor = end;
        }
        // A compacted row can extend toward higher page IDs, where an earlier
        // snapshot already excludes those pages. Every old row still works
        // with the same occupied low KV prefix, including after other rows are freed.
        let mut covered = u32::MAX..0;
        for (planned, compact) in self.aliases.iter().zip(&mut aliases) {
            if planned.is_empty() {
                if !Range::is_empty(compact) {
                    return None;
                }
                *compact = 0..0;
                continue;
            }
            if !covered.is_empty() && (planned.end < covered.start || planned.start > covered.end) {
                return None;
            }
            covered.start = covered.start.min(planned.start);
            covered.end = covered.end.max(planned.end);
            if Range::is_empty(compact) || compact.start < planned.start || compact.end > covered.end {
                return None;
            }
        }
        for (plane, bytes) in remaining.into_iter().enumerate() {
            if bytes > 0 {
                chunks.push(Chunk {
                    plane,
                    offset: 0,
                    bytes,
                    row_offset: row_end,
                    row_bytes: 0,
                });
            }
        }
        Some(Self {
            alignment: self.alignment,
            dedicated_snapshots: self.dedicated_snapshots,
            fixed_bytes: self.fixed_bytes,
            sentinel_granules: self.sentinel_granules,
            chunks,
            aliases,
        })
    }
}

// Linux UVM uses one NVIDIA Resource Manager (RM) client for external GPU
// mappings. Its automatic handle range (RS_UNIQUE_HANDLE_RANGE) contains
// 524,288 entries shared by VMM handles and other driver objects.
pub(super) const RM_HANDLE_RANGE: u64 = 1 << 19;

pub(super) fn local_handle_limit(os: &str, clustered: bool) -> Option<u64> {
    (os == "linux" && !clustered).then_some(RM_HANDLE_RANGE)
}

pub(super) fn compact_cache_layouts(
    ranks: &[NativeResources],
    geometry: &[CacheGeometry],
    layouts: &mut [Layout],
    execution: u64,
    limit: Option<u64>,
) -> Result<(u64, u64)> {
    let rank_readers: Vec<_> = ranks
        .iter()
        .map(|rank| {
            let fixed: Vec<_> = rank
                .allocations
                .values()
                .map(|a| (a.address, a.mappings.len() as u64))
                .collect();
            (&rank.peer_readers, fixed)
        })
        .collect();
    compact_cache_layouts_with_readers(&rank_readers, geometry, layouts, execution, limit)
}

fn compact_cache_layouts_with_readers(
    ranks: &[(&HashMap<u64, Vec<(usize, i32)>>, Vec<(u64, u64)>)],
    geometry: &[CacheGeometry],
    layouts: &mut [Layout],
    execution: u64,
    limit: Option<u64>,
) -> Result<(u64, u64)> {
    // Multi-host agreement carries page and row capacities, not per-host VMM
    // charges. Its scheduler contract requires the same snapshot conflicts.
    let Some(limit) = limit else {
        return Ok((0, 0));
    };
    let mut before = 0u64;
    let mut counts = Vec::with_capacity(ranks.len());
    for (((peer_readers, fixed_allocs), g), layout) in
        ranks.iter().zip(geometry).zip(layouts.iter())
    {
        let readers = |address| peer_readers.get(&address).map_or(1, |r| r.len() as u64);
        let row = readers(g.row.address);
        let planes: Vec<_> = g.planes.iter().map(|p| readers(p.address)).collect();
        let fixed: u64 = fixed_allocs
            .iter()
            .map(|&(address, mappings)| mappings * (1 + readers(address)))
            .sum();
        let cache = layout.handle_charge(row, &planes)?;
        before = before
            .checked_add(fixed)
            .and_then(|n| n.checked_add(cache))
            .ok_or_else(|| invalid("mapping handle count overflow"))?;
        counts.push((row, planes, cache));
    }
    let after = plan_mapping_handles(geometry, layouts, execution, before, counts, limit)?;
    Ok((before, after))
}

pub(super) fn plan_mapping_handles(
    geometry: &[CacheGeometry],
    layouts: &mut [Layout],
    execution: u64,
    mut total: u64,
    mut counts: Vec<(u64, Vec<u64>, u64)>,
    limit: u64,
) -> Result<u64> {
    // Preserve individual alias ranges when the normal plan fits, then
    // preserve all occupied low-page prefixes where longer runs suffice.
    // Only explore larger page groups if that plan still exhausts the range.
    if total < limit {
        return Ok(total);
    }
    for ((layout, g), (row, planes, charge)) in
        layouts.iter_mut().zip(geometry).zip(&mut counts)
    {
        if let Some(candidate) = layout.pack_prefixes(g, execution) {
            let cost = candidate.handle_charge(*row, planes)?;
            if cost < *charge {
                total -= *charge - cost;
                *charge = cost;
                *layout = candidate;
                if total < limit {
                    return Ok(total);
                }
            }
        }
    }

    // Prefix packing alone still exceeds the local handle limit. Search uniformly across
    // ranks for the smallest granule multiple that fits under `limit` so identical ranks
    // stay symmetric and a near-miss does not double conflict spans by jumping 2x.
    let cache_sum: u64 = counts.iter().map(|(_, _, charge)| *charge).sum();
    let fixed = total.saturating_sub(cache_sum);
    if fixed >= limit {
        let shortfall = total - limit + 1;
        return Err(invalid(format!(
            "KV and snapshot mappings require {total} handles (fixed allocations alone need {fixed}), \
             {shortfall} over the {limit}-handle driver limit; reduce the KV cache or snapshot budget"
        )));
    }
    let mut best_rank_layouts: Vec<(u64, Layout)> = counts
        .iter()
        .zip(layouts.iter())
        .map(|((_, _, charge), orig)| (*charge, orig.clone()))
        .collect();
    let mut evaluate = |granules: u64| -> Result<(u64, Vec<Layout>, bool)> {
        let mut candidate_total = fixed;
        let mut candidate_layouts = Vec::with_capacity(layouts.len());
        let mut all_whole = true;
        let mut cached: Option<(usize, u64, Layout)> = None;
        for (rank, ((orig, g), (row, planes, charge))) in
            layouts.iter().zip(geometry).zip(&counts).enumerate()
        {
            let densest = g.planes.iter().map(|p| p.unit_bytes).max().unwrap();
            let group = granules
                .saturating_mul(orig.alignment)
                .div_ceil(densest)
                .min(g.page_capacity);
            all_whole &= group == g.page_capacity;
            let candidate = if let Some((prev_rank, prev_alignment, prev_layout)) = &cached
                && geometry[*prev_rank] == *g
                && *prev_alignment == orig.alignment
            {
                prev_layout.clone()
            } else {
                let mut built = Layout::grouped_with_dedicated(
                    g,
                    execution,
                    orig.dedicated_snapshots,
                    orig.alignment,
                    group,
                )?;
                built.pack_rows(g)?;
                cached = Some((rank, orig.alignment, built.clone()));
                built
            };
            let cost = candidate.handle_charge(*row, planes)?;
            if cost < best_rank_layouts[rank].0 {
                best_rank_layouts[rank] = (cost, candidate.clone());
            }
            let (chosen_cost, chosen_layout) = if cost < *charge {
                (cost, candidate)
            } else {
                (*charge, orig.clone())
            };
            candidate_total = candidate_total
                .checked_add(chosen_cost)
                .ok_or_else(|| invalid("mapping handle count overflow"))?;
            candidate_layouts.push(chosen_layout);
        }
        Ok((candidate_total, candidate_layouts, all_whole))
    };

    let max_granules = layouts
        .iter()
        .zip(geometry)
        .map(|(orig, g)| {
            if g.page_capacity == 0 {
                1u64
            } else {
                let densest = g.planes.iter().map(|p| p.unit_bytes).max().unwrap() as u128;
                let needed = (g.page_capacity - 1) as u128 * densest + 1;
                needed
                    .div_ceil(orig.alignment as u128)
                    .clamp(1, u64::MAX as u128) as u64
            }
        })
        .max()
        .unwrap_or(1);

    let mut lo = 0u64;
    let mut hi = 1u64;
    let mut best_total = total;
    let mut winning: Option<(u64, Vec<Layout>)> = None;
    loop {
        let (candidate_total, candidate_layouts, all_whole) = evaluate(hi)?;
        best_total = best_total.min(candidate_total);
        if candidate_total < limit {
            winning = Some((candidate_total, candidate_layouts));
            break;
        }
        if all_whole {
            break;
        }
        lo = hi;
        hi = hi.saturating_mul(2);
    }

    let Some((mut winning_total, mut winning_layouts)) = winning else {
        // `Layout::grouped` followed by `pack_rows` is non-monotonic in `granules`, so a
        // non-power-of-two width (or per-rank best widths on asymmetric ranks) can fit under
        // `limit` even when every uniform power of two exceeds it.
        let mut fallback: Option<(u64, Vec<Layout>)> = None;
        for g in 3..=max_granules.min(hi) {
            if g.is_power_of_two() {
                continue;
            }
            let (candidate_total, candidate_layouts, _) = evaluate(g)?;
            best_total = best_total.min(candidate_total);
            if candidate_total < limit {
                fallback = Some((candidate_total, candidate_layouts));
                break;
            }
        }
        if let Some((fallback_total, fallback_layouts)) = fallback {
            layouts.clone_from_slice(&fallback_layouts);
            return Ok(fallback_total);
        }
        let mut per_rank_total = fixed;
        for (cost, _) in &best_rank_layouts {
            per_rank_total = per_rank_total
                .checked_add(*cost)
                .ok_or_else(|| invalid("mapping handle count overflow"))?;
        }
        best_total = best_total.min(per_rank_total);
        if per_rank_total < limit {
            for (slot, (_, layout)) in layouts.iter_mut().zip(best_rank_layouts) {
                *slot = layout;
            }
            return Ok(per_rank_total);
        }
        let shortfall = best_total - limit + 1;
        return Err(invalid(format!(
            "estimated VMM mapping handles ({best_total}) exceed local handle limit ({limit}) by {shortfall} after compaction"
        )));
    };

    // `Layout::grouped` followed by `pack_rows` is not strictly monotone in `granules`
    // because changing group width can change cross-band alignment and split counts.
    // Because `winning` is only replaced when `candidate_total < limit`, the binary search
    // safely finds a feasible `granules <= hi` without assuming strict monotonicity.
    let mut left = lo.saturating_add(1);
    let mut right = hi.saturating_sub(1);
    while left <= right {
        let mid = left + (right - left) / 2;
        let (candidate_total, candidate_layouts, _) = evaluate(mid)?;
        if candidate_total < limit {
            winning_total = candidate_total;
            winning_layouts = candidate_layouts;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }

    layouts.clone_from_slice(&winning_layouts);
    Ok(winning_total)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(row_bytes: u64, units: &[u64], pages: u64, rows: u64) -> CacheGeometry {
        CacheGeometry {
            page_tokens: 64,
            page_capacity: pages,
            row_capacity: rows,
            row: flare_selene::Plane {
                name: "rows".into(),
                address: 0,
                unit_bytes: row_bytes,
            },
            planes: units
                .iter()
                .enumerate()
                .map(|(i, &unit)| flare_selene::Plane {
                    name: format!("plane-{i}"),
                    address: 0,
                    unit_bytes: unit,
                })
                .collect(),
            placement: Default::default(),
            codec_fields: Vec::new(),
            snapshot_pages: Vec::new(),
        }
    }

    #[test]
    fn row_packing_preserves_every_byte_and_exact_conflicts() {
        let alignment = 2 << 20;
        for (row, units, pages, rows, execution) in [
            (7 * alignment / 2, vec![alignment / 8; 8], 128, 7, 3),
            (
                35_450_112,
                [vec![73728; 24], vec![16896; 24]].concat(),
                2234,
                117,
                5,
            ),
            (
                35_450_112,
                [vec![73728; 24], vec![16896; 24]].concat(),
                3072,
                158,
                5,
            ),
            (81_464_576, vec![135168, 8448].repeat(12), 3844, 41, 9),
            (
                122_932_224,
                vec![65536, 65536, 4096].repeat(13),
                9056,
                41,
                9,
            ),
        ] {
            let geometry = geometry(row, &units, pages, rows);
            let alignments = vec![alignment; units.len()];
            let before = Layout::unmerged(&geometry, execution, &alignments, alignment).unwrap();
            let packed = Layout::new(&geometry, execution, &alignments, alignment).unwrap();
            assert_eq!(before.fixed_bytes, packed.fixed_bytes);
            assert_eq!(before.aliases, packed.aliases);
            assert!(packed.chunks.len() <= before.chunks.len());
            for row in 0..rows {
                assert_eq!(
                    before.row_conflicts(&geometry, row),
                    packed.row_conflicts(&geometry, row),
                    "row {row}"
                );
            }
            for (plane, &unit) in units.iter().enumerate() {
                let mut pieces: Vec<_> =
                    packed.chunks.iter().filter(|c| c.plane == plane).collect();
                pieces.sort_by_key(|c| c.offset);
                let mut end = 0;
                for piece in pieces {
                    assert_eq!(piece.offset, end);
                    assert_eq!(piece.bytes % alignment, 0);
                    assert_eq!(piece.row_offset % alignment, 0);
                    end += piece.bytes;
                }
                assert_eq!(end, (pages * unit).div_ceil(alignment) * alignment);
            }
            let mut aliases: Vec<_> = packed.chunks.iter().filter(|c| c.row_bytes != 0).collect();
            aliases.sort_by_key(|c| c.row_offset);
            let mut end = packed.fixed_bytes;
            for alias in aliases {
                assert_eq!(alias.row_offset, end);
                assert!(alias.row_bytes <= alias.bytes);
                end += alias.row_bytes;
            }
            assert_eq!(
                end.max(packed.fixed_bytes),
                (rows * row).div_ceil(alignment) * alignment
            );
            let readers: Vec<_> = (0..units.len()).map(|i| [1, 8, 16][i % 3]).collect();
            assert!(
                packed.handle_charge(1, &readers).unwrap()
                    <= before.handle_charge(1, &readers).unwrap()
            );
        }
    }

    #[test]
    fn packing_preserves_partial_row_boundaries_across_small_layouts() {
        let alignment = 65536;
        for row_units in [1, 2, 3, 5, 7, 9, 17] {
            for execution in [1, 3] {
                for snapshots in 1..=12 {
                    let geometry = geometry(
                        row_units * alignment / 2,
                        &[8192; 8],
                        128,
                        execution + snapshots,
                    );
                    let before =
                        Layout::unmerged(&geometry, execution, &[alignment; 8], alignment).unwrap();
                    let packed =
                        Layout::new(&geometry, execution, &[alignment; 8], alignment).unwrap();
                    assert_eq!(before.aliases, packed.aliases);
                    assert!(packed.chunks.len() <= before.chunks.len());
                    for row in 0..geometry.row_capacity {
                        assert_eq!(
                            before.row_conflicts(&geometry, row),
                            packed.row_conflicts(&geometry, row)
                        );
                    }
                    for plane in 0..8 {
                        let mut pieces: Vec<_> =
                            packed.chunks.iter().filter(|c| c.plane == plane).collect();
                        pieces.sort_by_key(|c| c.offset);
                        let mut end = 0;
                        for piece in pieces {
                            assert_eq!(piece.offset, end);
                            end += piece.bytes;
                        }
                        assert_eq!(end, 128 * 8192);
                    }
                }
            }
        }
    }

    #[test]
    fn tp16_cache_fits_mapping_resources_without_losing_kv_or_snapshots() {
        let units = [vec![73728; 24], vec![16896; 24]].concat();
        let alignment = 2 << 20;
        for (readers, pages, rows) in [(16, 2234, 117), (8, 3072, 158)] {
            let geometry = geometry(35_450_112, &units, pages, rows);
            let access = [vec![readers; 24], vec![1; 24]].concat();
            let before = Layout::unmerged(&geometry, 5, &[alignment; 48], alignment).unwrap();
            let packed = Layout::new(&geometry, 5, &[alignment; 48], alignment).unwrap();
            // Fixed allocations and their imports contribute 4,694 handles in
            // this TP16 fixture. UVM's shared RM client has 524,288 handle slots.
            let before_handles = 4694 + 16 * before.handle_charge(1, &access).unwrap();
            let packed_handles = 4694 + 16 * packed.handle_charge(1, &access).unwrap();
            assert!(
                packed_handles < 524288,
                "{readers} readers: {packed_handles}"
            );
            if readers == 16 {
                assert!(before_handles > 524288);
            }
            assert!(packed.chunks.len() < before.chunks.len());
            assert_eq!(packed.aliases.len() as u64, rows - 5);
            assert_eq!(
                packed.chunks.iter().map(|c| c.bytes).sum::<u64>(),
                before.chunks.iter().map(|c| c.bytes).sum::<u64>()
            );
        }
    }

    #[test]
    fn full_size_dcp16_cache_preserves_each_admissible_kv_prefix() {
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let a = 2 << 20;
        for (pages, snapshots, fixed, expected) in
            [(2304, 116, 20320, 494848), (3103, 157, 3528, 647816)]
        {
            let g = geometry(35_122_432, &units, pages, snapshots + 2);
            let old = Layout::new(&g, 2, &[a; 48], a).unwrap();
            assert_eq!(
                fixed + 16 * old.handle_charge(1, &readers).unwrap(),
                expected
            );
            if expected < RM_HANDLE_RANGE {
                continue;
            }
            let candidate = old.pack_prefixes(&g, 2).unwrap();
            assert_eq!(
                fixed + 16 * candidate.handle_charge(1, &readers).unwrap(),
                518504
            );
            assert_eq!(candidate.aliases.len(), snapshots as usize);
            assert_eq!(candidate.fixed_bytes, old.fixed_bytes);
            let mut old_prefix = BTreeSet::new();
            let mut new_prefix = BTreeSet::new();
            for (index, (before, after)) in old.aliases.iter().zip(&candidate.aliases).enumerate() {
                let touched = candidate.row_conflicts(&g, index as u64 + 2);
                assert_eq!(touched.first().copied(), Some(after.start as u64));
                assert_eq!(touched.last().copied(), Some((after.end - 1) as u64));
                assert!(after.start >= before.start);
                old_prefix.extend(before.clone());
                new_prefix.extend(after.clone());
                assert!(new_prefix.is_subset(&old_prefix));
            }
            for (plane, unit) in units.iter().enumerate() {
                let mut pieces: Vec<_> = candidate
                    .chunks
                    .iter()
                    .filter(|c| c.plane == plane)
                    .collect();
                pieces.sort_by_key(|c| c.offset);
                let mut offset = 0;
                for chunk in pieces {
                    assert_eq!(chunk.offset, offset);
                    assert_eq!(chunk.bytes % a, 0);
                    assert!(chunk.row_bytes == 0 || chunk.row_bytes == chunk.bytes);
                    offset += chunk.bytes;
                }
                assert_eq!(offset, (pages * unit).div_ceil(a) * a);
            }
            let mut cursor = candidate.fixed_bytes;
            for chunk in candidate.chunks.iter().filter(|c| c.row_bytes != 0) {
                assert_eq!(chunk.row_offset, cursor);
                cursor += chunk.bytes;
            }
            assert_eq!(cursor, (g.row_capacity * g.row.unit_bytes).div_ceil(a) * a);
        }
    }

    #[test]
    fn a_two_granule_plane_can_lend_one_complete_granule() {
        let a = 2 << 20;
        let g = geometry(a, &[2 * a], 1, 2);
        for layout in [
            Layout::unmerged(&g, 1, &[a], a).unwrap(),
            Layout::new(&g, 1, &[a], a).unwrap(),
        ] {
            assert_eq!(layout.chunks.len(), 2);
            let mut pieces: Vec<_> = layout
                .chunks
                .iter()
                .map(|c| (c.offset, c.bytes, c.row_bytes))
                .collect();
            pieces.sort_unstable();
            assert_eq!(pieces, [(0, a, a), (a, a, 0)]);
            assert_eq!(layout.row_conflicts(&g, 1), BTreeSet::from([0]));
        }
    }

    #[test]
    fn larger_peer_dense_cache_searches_page_groups_before_allocating() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let geometries: Vec<_> = (0..16)
            .map(|_| geometry(35_122_432, &units, 4096, 208))
            .collect();
        let mut layouts: Vec<_> = geometries
            .iter()
            .map(|g| Layout::new(g, 2, &[a; 48], a).unwrap())
            .collect();
        let prior = layouts[0].handle_charge(1, &readers).unwrap();
        let prefix = layouts[0].pack_prefixes(&geometries[0], 2).unwrap();
        let prefix_handles = 3528 + 16 * prefix.handle_charge(1, &readers).unwrap();
        assert!(prefix_handles >= RM_HANDLE_RANGE);
        let original = 3528 + 16 * prior;
        let counts = vec![(1, readers.clone(), prior); 16];
        let after = plan_mapping_handles(
            &geometries,
            &mut layouts,
            2,
            original,
            counts,
            RM_HANDLE_RANGE,
        )
        .unwrap();
        assert!(after < RM_HANDLE_RANGE);
        let recomputed: u64 = 3528
            + layouts
                .iter()
                .map(|l| l.handle_charge(1, &readers).unwrap())
                .sum::<u64>();
        assert_eq!(after, recomputed);
        for (g, layout) in geometries.iter().zip(layouts) {
            assert_eq!(layout.aliases.len(), 206);
            assert!(
                layout
                    .chunks
                    .iter()
                    .all(|c| c.row_bytes == 0 || c.row_bytes == c.bytes)
            );
            for (row, range) in layout.aliases.iter().enumerate() {
                let touched = layout.row_conflicts(g, row as u64 + 2);
                assert_eq!(touched.first().copied(), Some(range.start as u64));
                assert_eq!(touched.last().copied(), Some((range.end - 1) as u64));
            }
            let total: u64 = units.iter().map(|u| (4096 * u).div_ceil(a) * a).sum();
            assert_eq!(layout.chunks.iter().map(|c| c.bytes).sum::<u64>(), total);
        }
    }

    #[test]
    fn plan_mapping_handles_selects_prefix_packing_and_stops_when_under_limit() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let geometries: Vec<_> = (0..16)
            .map(|_| geometry(35_122_432, &units, 3103, 159))
            .collect();
        let mut layouts: Vec<_> = geometries
            .iter()
            .map(|g| Layout::new(g, 2, &[a; 48], a).unwrap())
            .collect();
        let canonical_charge = layouts[0].handle_charge(1, &readers).unwrap();
        let original = 3528 + 16 * canonical_charge;
        assert!(original >= RM_HANDLE_RANGE);
        let counts = vec![(1, readers.clone(), canonical_charge); 16];
        let after = plan_mapping_handles(
            &geometries,
            &mut layouts,
            2,
            original,
            counts,
            RM_HANDLE_RANGE,
        )
        .unwrap();
        assert!(after < RM_HANDLE_RANGE);
        let recomputed: u64 = 3528
            + layouts
                .iter()
                .map(|l| l.handle_charge(1, &readers).unwrap())
                .sum::<u64>();
        assert_eq!(after, recomputed);
        // Every compacted rank uses prefix packing (strictly fewer handles than canonical).
        assert!(layouts[0].handle_charge(1, &readers).unwrap() < canonical_charge);
    }

    #[test]
    fn plan_mapping_handles_rejects_over_limit_layout_with_shortfall() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let readers = [vec![16; 24], vec![1; 24]].concat();
        let g = geometry(35_122_432, &units, 3103, 159);
        let mut layouts = vec![Layout::new(&g, 2, &[a; 48], a).unwrap()];
        let charge = layouts[0].handle_charge(1, &readers).unwrap();
        let tight_limit = 64;
        let error = plan_mapping_handles(
            std::slice::from_ref(&g),
            &mut layouts,
            2,
            charge,
            vec![(1, readers, charge)],
            tight_limit,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("exceed local handle limit (64) by "), "{error}");
    }

    #[test]
    fn compact_cache_layouts_counts_peer_readers_and_honors_cluster_gate() {
        let a = 2 << 20;
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let mut geometries: Vec<_> = (0..16)
            .map(|_| geometry(35_122_432, &units, 3103, 159))
            .collect();
        let mut peer_readers = HashMap::new();
        let sixteen: Vec<(usize, i32)> = (0..16).map(|r| (r, r as i32)).collect();
        for g in &mut geometries {
            for (idx, plane) in g.planes.iter_mut().enumerate() {
                plane.address = 0x1000 + (idx as u64) * 0x100;
                if idx < 24 {
                    peer_readers.insert(plane.address, sixteen.clone());
                }
            }
        }
        let rank_specs: Vec<_> = (0..16).map(|_| (&peer_readers, vec![(0x9000u64, 110u64)])).collect();
        let make = || {
            geometries
                .iter()
                .map(|g| Layout::new(g, 2, &[a; 48], a).unwrap())
                .collect::<Vec<_>>()
        };
        let mut clustered = make();
        assert_eq!(
            compact_cache_layouts_with_readers(
                &rank_specs,
                &geometries,
                &mut clustered,
                2,
                local_handle_limit("linux", true),
            )
            .unwrap(),
            (0, 0)
        );
        let mut local = make();
        let (before, after) = compact_cache_layouts_with_readers(
            &rank_specs,
            &geometries,
            &mut local,
            2,
            local_handle_limit("linux", false),
        )
        .unwrap();
        assert!(before >= RM_HANDLE_RANGE);
        assert!(after < RM_HANDLE_RANGE);
        assert_ne!(local[0].aliases, clustered[0].aliases);
    }

    #[test]
    fn per_host_charges_cannot_change_cluster_or_non_linux_snapshot_ranges() {
        assert_eq!(local_handle_limit("linux", false), Some(RM_HANDLE_RANGE));
        let units = [vec![73_728; 24], vec![16_896; 24]].concat();
        let g = geometry(35_122_432, &units, 3103, 159);
        let make = || Layout::new(&g, 2, &[2 << 20; 48], 2 << 20).unwrap();
        let canonical = make().aliases;
        for (os, cluster) in [("linux", true), ("windows", false), ("windows", true)] {
            let limit = local_handle_limit(os, cluster);
            assert_eq!(limit, None);
            let mut layouts = [make()];
            assert_eq!(
                compact_cache_layouts(&[], std::slice::from_ref(&g), &mut layouts, 2, limit)
                    .unwrap(),
                (0, 0)
            );
            assert_eq!(layouts[0].aliases, canonical);
        }
    }

    #[test]
    fn alignment_padding_can_back_complete_snapshots_without_kv_aliases() {
        for snapshots in [0, 1, 7, 8, 16, 32] {
            let geometry = geometry(64 << 10, &[64 << 10, 4 << 10], 1024, 9 + snapshots);
            let layout = Layout::new(&geometry, 9, &[2 << 20; 2], 2 << 20).unwrap();
            assert_eq!(layout.aliases.len(), snapshots as usize);
            for (row, range) in layout.aliases.iter().enumerate() {
                assert_eq!(range.is_empty(), row < 23);
            }
        }
    }

    #[test]
    fn plane_granule_padding_backs_snapshots_without_kv_conflicts() {
        let alignment = 2 << 20;
        let geometry = geometry(256 << 10, &[64 << 10, 4 << 10], 1000, 8 + 16);
        let layout = Layout::new(&geometry, 8, &[alignment; 2], alignment).unwrap();
        assert_eq!(layout.aliases.len(), 16);
        let mut unconflicted = 0usize;
        for (snapshot, range) in layout.aliases.iter().enumerate() {
            let pages = layout.row_conflicts(&geometry, 8 + snapshot as u64);
            if pages.is_empty() {
                assert_eq!(range, &(0..0));
                unconflicted += 1;
            } else {
                assert!(range.start <= range.end && range.end <= 1000);
                assert!((range.start as u64) <= *pages.first().unwrap());
                assert!((range.end as u64) > *pages.last().unwrap());
            }
        }
        assert!(unconflicted > 0);
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_aliases_preserve_rows_while_unowned_pages_are_rewritten() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
        };
        let driver = Driver::load().unwrap();
        for equal_planes in [false, true] {
            unsafe {
                driver.check("cuInit", (driver.init)(0)).unwrap();
                let mut device = 0;
                driver
                    .check("cuDeviceGet", (driver.device)(&mut device, 0))
                    .unwrap();
                let mut architecture = [0; 2];
                for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                    driver
                        .check(
                            "cuDeviceGetAttribute",
                            (driver.device_attribute)(value, attribute, device),
                        )
                        .unwrap();
                }
                let mut core = Core {
                    resources: Default::default(),
                    events: vec![],
                    architecture,
                    modules: vec![],
                    functions: vec![],
                    graphs: vec![],
                    reservations: vec![],
                    execution: None,
                    context: Context::default(),
                    allocations: vec![],
                    strided_initializers: vec![],
                    external_extents: vec![],
                };
                let mut owner = NativeResources::initialize(&core, 0).unwrap();
                let properties = AllocationProperties {
                    kind: 1,
                    handles: 0,
                    location: Location { kind: 1, device },
                    windows: std::ptr::null_mut(),
                    flags: [0; 8],
                };
                let mut alignment = 0;
                driver
                    .check(
                        "cuMemGetAllocationGranularity",
                        (driver.granularity)(&mut alignment, &properties, 0),
                    )
                    .unwrap();
                let alignment = alignment as u64;
                let units = if equal_planes {
                    vec![alignment / 8; 8]
                } else {
                    vec![alignment / 8, alignment / 4, alignment / 64]
                };
                let rows = 8u64;
                let mut geometry = geometry(
                    if equal_planes {
                        7 * alignment / 2
                    } else {
                        3 * alignment / 2
                    },
                    &units,
                    128,
                    rows,
                );
                for plane in std::iter::once(&mut geometry.row).chain(&mut geometry.planes) {
                    let units = if plane.name == "rows" { rows } else { 128 };
                    let bytes = (units * plane.unit_bytes).div_ceil(alignment) * alignment;
                    driver
                        .check(
                            "cuMemAddressReserve",
                            (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                        )
                        .unwrap();
                    owner.reservations.push((plane.address, bytes as usize));
                    core.allocations.push(Allocation {
                        name: plane.name.clone(),
                        nbytes: bytes as usize,
                        alignment: alignment as usize,
                        file: None,
                        data_spans: vec![],
                        sources: vec![],
                        relocations: vec![],
                        address: Some(plane.address),
                        memory: Memory::Device,
                        sizing: None,
                    });
                }
                let alignments = vec![alignment; geometry.planes.len()];
                let layout = Layout::new(&geometry, 3, &alignments, alignment).unwrap();
                if equal_planes {
                    assert!(
                        layout.chunks.len()
                            < Layout::unmerged(&geometry, 3, &alignments, alignment)
                                .unwrap()
                                .chunks
                                .len()
                    );
                }
                owner
                    .allocate_shared_cache(&core, &geometry, &layout, None)
                    .unwrap();
                // Row 0 is the null sentinel row (aliased onto one zero granule when spanning
                // multiple granules); verify rows 1..rows retain distinct backing and row 0 stays zero.
                let mut expected: Vec<Vec<u8>> = (0..rows)
                    .map(|row| {
                        (0..geometry.row.unit_bytes as usize)
                            .map(|i| {
                                ((i ^ (i >> 8) ^ (i >> 16) ^ (i >> 24)) as u8)
                                    .wrapping_add((row as u8).wrapping_mul(31))
                            })
                            .collect()
                    })
                    .collect();
                expected[0] = vec![0u8; geometry.row.unit_bytes as usize];
                for (row, bytes) in expected.iter().enumerate().skip(1) {
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                geometry.row.address + row as u64 * geometry.row.unit_bytes,
                                bytes.as_ptr().cast(),
                                bytes.len(),
                            ),
                        )
                        .unwrap();
                }
                // Release snapshots one at a time, overwriting every page outside the remaining exclusions.
                for released in 0..=(rows as usize - 3) {
                    for page in 0..geometry.page_capacity {
                        if layout.aliases[released..]
                            .iter()
                            .any(|r| r.contains(&(page as u32)))
                        {
                            continue;
                        }
                        for plane in &geometry.planes {
                            driver
                                .check(
                                    "cuMemsetD8_v2",
                                    (driver.zero)(
                                        plane.address + page * plane.unit_bytes,
                                        0xA5,
                                        plane.unit_bytes as usize,
                                    ),
                                )
                                .unwrap();
                        }
                    }
                    driver
                        .check("cuCtxSynchronize", (driver.context_sync)())
                        .unwrap();
                    for row in (0..3).chain(3 + released as u64..rows) {
                        let mut contents = vec![0; geometry.row.unit_bytes as usize];
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    contents.as_mut_ptr().cast(),
                                    geometry.row.address + row * geometry.row.unit_bytes,
                                    contents.len(),
                                ),
                            )
                            .unwrap();
                        assert!(
                            contents == expected[row as usize],
                            "released {released}, row {row}"
                        );
                    }
                }
                if equal_planes {
                    // Verify on hardware that row 0's leading granules share one physical page
                    // while row 0's partial tail [sentinel_bytes, row_bytes) is uniquely backed
                    // and isolated from both the aliased granule and row 1.
                    assert_eq!(layout.sentinel_granules, 3);
                    let sentinel_bytes = layout.sentinel_granules * alignment;
                    let tail_len = (geometry.row.unit_bytes - sentinel_bytes) as usize;
                    assert!(tail_len > 0);
                    let probe = vec![0x5Au8; 4096];
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                geometry.row.address,
                                probe.as_ptr().cast(),
                                probe.len(),
                            ),
                        )
                        .unwrap();
                    driver
                        .check("cuCtxSynchronize", (driver.context_sync)())
                        .unwrap();
                    for granule in 1..layout.sentinel_granules {
                        let mut seen = vec![0u8; probe.len()];
                        driver
                            .check(
                                "cuMemcpyDtoH_v2",
                                (driver.download)(
                                    seen.as_mut_ptr().cast(),
                                    geometry.row.address + granule * alignment,
                                    seen.len(),
                                ),
                            )
                            .unwrap();
                        assert_eq!(seen, probe, "granule {granule} did not alias granule 0");
                    }
                    let mut tail_seen = vec![0xFFu8; tail_len];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                tail_seen.as_mut_ptr().cast(),
                                geometry.row.address + sentinel_bytes,
                                tail_len,
                            ),
                        )
                        .unwrap();
                    assert!(
                        tail_seen.iter().all(|&b| b == 0),
                        "row 0 partial tail was modified by writing aliased granule 0"
                    );
                    let tail_probe = vec![0x3Cu8; tail_len.min(4096)];
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                geometry.row.address + sentinel_bytes,
                                tail_probe.as_ptr().cast(),
                                tail_probe.len(),
                            ),
                        )
                        .unwrap();
                    driver
                        .check("cuCtxSynchronize", (driver.context_sync)())
                        .unwrap();
                    let mut g0_seen = vec![0u8; probe.len()];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                g0_seen.as_mut_ptr().cast(),
                                geometry.row.address,
                                g0_seen.len(),
                            ),
                        )
                        .unwrap();
                    assert_eq!(
                        g0_seen, probe,
                        "writing row 0 partial tail corrupted aliased granule 0"
                    );
                    let mut row1_seen = vec![0u8; geometry.row.unit_bytes as usize];
                    driver
                        .check(
                            "cuMemcpyDtoH_v2",
                            (driver.download)(
                                row1_seen.as_mut_ptr().cast(),
                                geometry.row.address + geometry.row.unit_bytes,
                                row1_seen.len(),
                            ),
                        )
                        .unwrap();
                    assert_eq!(
                        row1_seen, expected[1],
                        "row 0 writes corrupted row 1 inside the shared boundary granule"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires an assigned CUDA_VISIBLE_DEVICES GPU"]
    fn cuda_sentinel_row_with_exact_granule_stride_maps_without_tail() {
        use super::super::{
            driver::Driver,
            format::{Allocation, Context},
        };
        let driver = Driver::load().unwrap();
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            let mut architecture = [0; 2];
            for (value, attribute) in architecture.iter_mut().zip([75, 76]) {
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(value, attribute, device),
                    )
                    .unwrap();
            }
            let mut core = Core {
                resources: Default::default(),
                events: vec![],
                architecture,
                modules: vec![],
                functions: vec![],
                graphs: vec![],
                reservations: vec![],
                execution: None,
                context: Context::default(),
                allocations: vec![],
                strided_initializers: vec![],
                external_extents: vec![],
            };
            let mut owner = NativeResources::initialize(&core, 0).unwrap();
            let properties = AllocationProperties {
                kind: 1,
                handles: 0,
                location: Location { kind: 1, device },
                windows: std::ptr::null_mut(),
                flags: [0; 8],
            };
            let mut alignment = 0;
            driver
                .check(
                    "cuMemGetAllocationGranularity",
                    (driver.granularity)(&mut alignment, &properties, 0),
                )
                .unwrap();
            let alignment = alignment as u64;
            // execution == 1 with row_bytes == 2 * alignment exercises the tail == 0 path:
            // fixed_bytes == sentinel_bytes == 2 * alignment, snapshots start right after row 0.
            let mut geometry = geometry(2 * alignment, &vec![alignment / 8; 4], 64, 3);
            for plane in std::iter::once(&mut geometry.row).chain(&mut geometry.planes) {
                let units = if plane.name == "rows" { 3 } else { 64 };
                let bytes = (units * plane.unit_bytes).div_ceil(alignment) * alignment;
                driver
                    .check(
                        "cuMemAddressReserve",
                        (driver.reserve)(&mut plane.address, bytes as usize, 0, 0, 0),
                    )
                    .unwrap();
                owner.reservations.push((plane.address, bytes as usize));
                core.allocations.push(Allocation {
                    name: plane.name.clone(),
                    nbytes: bytes as usize,
                    alignment: alignment as usize,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(plane.address),
                    memory: Memory::Device,
                    sizing: None,
                });
            }
            let alignments = vec![alignment; geometry.planes.len()];
            let layout = Layout::new(&geometry, 1, &alignments, alignment).unwrap();
            assert_eq!(layout.fixed_segments(), (2, alignment, 0));
            layout.verify_physical_invariants(&geometry, 1);
            owner
                .allocate_shared_cache(&core, &geometry, &layout, None)
                .unwrap();

            let mut row0 = vec![0xFFu8; geometry.row.unit_bytes as usize];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(row0.as_mut_ptr().cast(), geometry.row.address, row0.len()),
                )
                .unwrap();
            assert!(row0.iter().all(|&b| b == 0));

            let row1 = vec![0x7Bu8; geometry.row.unit_bytes as usize];
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(
                        geometry.row.address + geometry.row.unit_bytes,
                        row1.as_ptr().cast(),
                        row1.len(),
                    ),
                )
                .unwrap();
            let probe = vec![0xA3u8; 4096];
            driver
                .check(
                    "cuMemcpyHtoD_v2",
                    (driver.upload)(geometry.row.address, probe.as_ptr().cast(), probe.len()),
                )
                .unwrap();
            driver
                .check("cuCtxSynchronize", (driver.context_sync)())
                .unwrap();
            let mut g1_seen = vec![0u8; probe.len()];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(
                        g1_seen.as_mut_ptr().cast(),
                        geometry.row.address + alignment,
                        g1_seen.len(),
                    ),
                )
                .unwrap();
            assert_eq!(g1_seen, probe);
            let mut row1_seen = vec![0u8; row1.len()];
            driver
                .check(
                    "cuMemcpyDtoH_v2",
                    (driver.download)(
                        row1_seen.as_mut_ptr().cast(),
                        geometry.row.address + geometry.row.unit_bytes,
                        row1_seen.len(),
                    ),
                )
                .unwrap();
            assert_eq!(row1_seen, row1);
        }
    }

    #[test]
    fn unaligned_rows_and_multiplane_pages_have_complete_conflict_ranges() {
        for (row_bytes, units, pages, alignment) in [
            (81_464_576, vec![135_168, 8_448].repeat(12), 3844, 65536),
            (81_464_576, vec![135_168, 8_448].repeat(12), 3844, 2097152),
            (
                122_932_224,
                vec![65_536, 65_536, 4_096].repeat(13),
                9056,
                2097152,
            ),
        ] {
            let planes: Vec<_> = units
                .iter()
                .enumerate()
                .map(|(i, &unit)| flare_selene::Plane {
                    name: format!("plane-{i}"),
                    address: 0,
                    unit_bytes: unit,
                })
                .collect();
            let geometry = CacheGeometry {
                page_tokens: 64,
                page_capacity: pages,
                row_capacity: 41,
                row: flare_selene::Plane {
                    name: "rows".into(),
                    address: 0,
                    unit_bytes: row_bytes,
                },
                planes,
                placement: Default::default(),
                codec_fields: Vec::new(),
                snapshot_pages: Vec::new(),
            };
            let layout =
                Layout::new(&geometry, 9, &vec![alignment; units.len()], alignment).unwrap();
            assert_eq!(layout.aliases.len(), 32);
            let physical = layout.fixed_bytes + layout.chunks.iter().map(|c| c.bytes).sum::<u64>();
            let expected = layout.fixed_bytes
                + units
                    .iter()
                    .map(|u| (u * pages).div_ceil(alignment) * alignment)
                    .sum::<u64>();
            assert_eq!(physical, expected);
            for (plane, &unit) in units.iter().enumerate() {
                let mut pieces: Vec<_> =
                    layout.chunks.iter().filter(|c| c.plane == plane).collect();
                pieces.sort_by_key(|c| c.offset);
                let mut end = 0;
                for chunk in pieces {
                    assert_eq!(chunk.offset, end);
                    end += chunk.bytes;
                }
                assert_eq!(end, (unit * pages).div_ceil(alignment) * alignment);
            }
            for (snapshot, range) in layout.aliases.iter().enumerate() {
                let start = (snapshot as u64 + 9) * row_bytes;
                let end = start + row_bytes;
                for chunk in &layout.chunks {
                    let lo = start.max(chunk.row_offset);
                    let hi = end.min(chunk.row_offset + chunk.row_bytes);
                    if lo >= hi {
                        continue;
                    }
                    let unit = units[chunk.plane];
                    let first = (chunk.offset + lo - chunk.row_offset) / unit;
                    let last = (chunk.offset + hi - chunk.row_offset)
                        .div_ceil(unit)
                        .min(pages);
                    assert!(range.start as u64 <= first && range.end as u64 >= last);
                }
                // Interleaving prevents one row from excluding whole per-layer page pools.
                assert!(
                    (range.end - range.start) as u64
                        <= 2 * row_bytes.div_ceil(geometry.page_bytes()) + 16
                );
            }
        }
    }

    #[test]
    fn pure_attention_and_heterogeneous_rank_unions_prevent_physical_aliasing_overlap() {
        let alignment = 2 << 20;
        // Pure-attention geometry: 64 equal K/V planes of 64 KiB, small 256 KiB continuation row.
        let pure_units = vec![65_536; 64];
        let pure_geo = geometry(262_144, &pure_units, 4_096, 65 + 512);
        let pure_layout = Layout::new(&pure_geo, 65, &vec![alignment; 64], alignment).unwrap();
        pure_layout.verify_physical_invariants(&pure_geo, 65);
        assert!(
            pure_layout
                .aliases
                .iter()
                .all(|range| range.end - range.start <= 4)
        );

        // Heterogeneous TP2 rank union: rank 0 has 1x36864 + 3x18432 + 4 small planes,
        // rank 1 reverses plane ordering; union must cover every physical page conflict on both ranks.
        let r0_units = [4_352, 18_432, 4_352, 18_432, 8_704, 36_864, 4_352, 18_432];
        let r1_units = [18_432, 4_352, 36_864, 8_704, 18_432, 4_352, 18_432, 4_352];
        let pages = 20_000u64;
        let execution = 65u64;
        let snapshots = 500u64;
        let g0 = geometry(3_043_840, &r0_units, pages, execution + snapshots);
        let g1 = geometry(3_043_840, &r1_units, pages, execution + snapshots);
        let l0 = Layout::new(&g0, execution, &vec![alignment; 8], alignment).unwrap();
        let l1 = Layout::new(&g1, execution, &vec![alignment; 8], alignment).unwrap();
        l0.verify_physical_invariants(&g0, execution);
        l1.verify_physical_invariants(&g1, execution);
        let check_union = |geos: &[CacheGeometry; 2], layouts: &[Layout; 2], max_span: u32| {
            let union = union_aliases(layouts, snapshots as usize);
            for (snapshot, range) in union.iter().enumerate() {
                assert!(
                    range.end - range.start <= max_span,
                    "snapshot {snapshot}: {range:?} > {max_span}"
                );
                for (geo, layout) in geos.iter().zip(layouts) {
                    let touched = layout.row_conflicts(geo, execution + snapshot as u64);
                    for page in touched {
                        assert!(
                            range.contains(&(page as u32)),
                            "live KV page {page} outside TP union {range:?} aliases active snapshot {snapshot}"
                        );
                    }
                }
            }
        };
        let geos = [g0, g1];
        let mut layouts = [l0, l1];
        check_union(&geos, &layouts, 172);
        // Also verify physical invariants and rank-union coverage after handle compaction.
        let plane_readers = vec![2u64; 8];
        let c0 = layouts[0].handle_charge(1, &plane_readers).unwrap();
        let c1 = layouts[1].handle_charge(1, &plane_readers).unwrap();
        let before = c0 + c1;
        let tight = before / 2;
        let after = plan_mapping_handles(
            &geos,
            &mut layouts,
            execution,
            before,
            vec![(1, plane_readers.clone(), c0), (1, plane_readers, c1)],
            tight,
        )
        .unwrap();
        assert!(after < tight);
        layouts[0].verify_physical_invariants(&geos[0], execution);
        layouts[1].verify_physical_invariants(&geos[1], execution);
        check_union(&geos, &layouts, u32::MAX);
    }

    #[test]
    fn plan_mapping_handles_finds_non_power_of_two_granule_width_when_all_powers_of_two_exceed_limit() {
        let alignment = 2 << 20;
        let pages = 13u64;
        let execution = 3u64;
        let snapshots = 1u64;
        let units = [3 * alignment / 4, alignment / 2];
        let plane_readers = vec![4u64, 1];
        let row_bytes = 3 * alignment / 2;
        let row_readers = 1u64;
        let g = geometry(row_bytes, &units, pages, execution + snapshots);
        let densest = units[0];

        // Confirm the non-monotonic counterexample: every power-of-two granule width
        // (1, 2, 4, 8, 16) charges >= 15 handles/rank (>= 60 across 4 ranks), whereas
        // granules = 7 (10-page group) charges 14 handles/rank (56 < 60).
        for pow2 in [1u64, 2, 4, 8, 16] {
            let group = (pow2 * alignment).div_ceil(densest).min(pages);
            let mut built = Layout::grouped(&g, execution, alignment, group).unwrap();
            built.pack_rows(&g).unwrap();
            let charge = built.handle_charge(row_readers, &plane_readers).unwrap();
            assert!(
                charge >= 15,
                "power-of-two granules {pow2} (group {group}) unexpectedly fit: {charge} < 15"
            );
        }
        let group7 = (7 * alignment).div_ceil(densest).min(pages);
        assert_eq!(group7, 10);
        let mut expected = Layout::grouped(&g, execution, alignment, group7).unwrap();
        expected.pack_rows(&g).unwrap();
        assert_eq!(
            expected.handle_charge(row_readers, &plane_readers).unwrap(),
            14
        );

        let geos = vec![g.clone(); 4];
        let initial = Layout::new(&g, execution, &[alignment; 2], alignment).unwrap();
        let initial_charge = initial.handle_charge(row_readers, &plane_readers).unwrap();
        let mut layouts = vec![initial; 4];
        let counts = vec![(row_readers, plane_readers.clone(), initial_charge); 4];
        let before = initial_charge * 4;
        let limit = 60u64;

        let after =
            plan_mapping_handles(&geos, &mut layouts, execution, before, counts, limit).unwrap();
        assert_eq!(after, 56);
        for (geo, layout) in geos.iter().zip(&layouts) {
            assert_eq!(
                layout.handle_charge(row_readers, &plane_readers).unwrap(),
                14
            );
            assert_eq!(layout.aliases, expected.aliases);
            layout.verify_physical_invariants(geo, execution);
        }
    }

    #[test]
    fn sentinel_row_aliases_full_granules_onto_one_page() {
        let align = 2 << 20;
        let row_bytes = 82_143_488;
        assert_eq!(sentinel_saved_bytes(row_bytes, align), 38 * align);
        assert_eq!(sentinel_saved_bytes(align, align), 0);
        assert_eq!(sentinel_saved_bytes(align - 4096, align), 0);
        let g = geometry(row_bytes, &[3_276_800, 204_800], 256, 4);
        let layout = Layout::new(&g, 2, &[align, align], align).unwrap();
        assert_eq!(layout.sentinel_granules, 39);
        assert_eq!(layout.fixed_bytes, 158 << 20);
        assert_eq!(layout.fixed_segments(), (39, align, 80 << 20));
        layout.verify_physical_invariants(&g, 2);
        // Handle charge accounts for the 39 aliased sentinel mappings + 1 shared handle +
        // 1 handle and 1 mapping for the non-sentinel tail (Row 0 tail + Row 1).
        let base_chunks: u64 = layout
            .chunks
            .iter()
            .map(|c| 2 + u64::from(c.row_bytes != 0))
            .sum();
        assert_eq!(
            layout.handle_charge(1, &[1, 1]).unwrap(),
            (1 + 39) + 2 + base_chunks
        );

        // Exact-granule single execution row: fixed_bytes == sentinel_bytes, tail == 0.
        let exact_geo = geometry(2 * align, &[align / 2, align / 4], 64, 3);
        let exact_layout = Layout::new(&exact_geo, 1, &[align, align], align).unwrap();
        assert_eq!(exact_layout.fixed_segments(), (2, align, 0));
        exact_layout.verify_physical_invariants(&exact_geo, 1);
        let exact_chunks: u64 = exact_layout
            .chunks
            .iter()
            .map(|c| 2 + u64::from(c.row_bytes != 0))
            .sum();
        assert_eq!(
            exact_layout.handle_charge(1, &[1, 1]).unwrap(),
            (1 + 2) + exact_chunks
        );

        // Zero execution rows: fixed_bytes == 0 must leave sentinel_granules == 0.
        let zero_exec = Layout::new(&exact_geo, 0, &[align, align], align).unwrap();
        assert_eq!(zero_exec.fixed_segments(), (1, 0, 0));
        zero_exec.verify_physical_invariants(&exact_geo, 0);
        let zero_chunks: u64 = zero_exec
            .chunks
            .iter()
            .map(|c| 2 + u64::from(c.row_bytes != 0))
            .sum();
        assert_eq!(zero_exec.handle_charge(1, &[1, 1]).unwrap(), zero_chunks);
    }

    #[test]
    fn dedicated_staging_snapshot_rows_stay_unaliased_and_preserve_compaction() {
        let a = 2 << 20; // 2 MiB CUDA VMM granularity
        let execution = 289u64; // 1 + 32 * 9
        let dedicated = 8u64;
        let rows = execution + 120;
        let pages = 1_715u64;
        let g = geometry(7_176_192, &[851_968], pages, rows);
        let layout = Layout::new_with_dedicated(&g, execution, dedicated, &[a], a).unwrap();
        assert_eq!(layout.aliases.len(), (rows - execution) as usize);
        assert_eq!(layout.dedicated_snapshots, dedicated);
        for s in 0..dedicated as usize {
            assert_eq!(
                layout.aliases[s],
                0..0,
                "dedicated staging row {s} must have empty KV alias range"
            );
        }
        assert!(
            layout.aliases[dedicated as usize..].iter().any(|r| !r.is_empty()),
            "shared snapshot rows after dedicated rows must alias KV backing"
        );
        // Compaction (pack_prefixes) must preserve the dedicated rows' empty aliases.
        if let Some(packed) = layout.pack_prefixes(&g, execution) {
            assert_eq!(packed.dedicated_snapshots, dedicated);
            for s in 0..dedicated as usize {
                assert_eq!(packed.aliases[s], 0..0);
            }
        }
    }
}

impl NativeResources {
    pub(super) unsafe fn allocate_shared_cache(
        &mut self,
        core: &Core,
        geometry: &CacheGeometry,
        layout: &Layout,
        elastic: Option<(u64, &[crate::model::contract::ElasticExpertBandContract])>,
    ) -> Result<()> {
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            for plane in std::iter::once(&geometry.row).chain(&geometry.planes) {
                let allocation = core
                    .allocations
                    .iter()
                    .find(|a| a.name == plane.name)
                    .unwrap();
                self.allocations.insert(
                    plane.name.clone(),
                    Storage {
                        base: 0,
                        address: plane.address,
                        nbytes: allocation.nbytes,
                        memory: Memory::Device,
                        fixed: true,
                        mappings: Vec::new(),
                    },
                );
            }
            let (count, granule, tail) = layout.fixed_segments();
            if granule > 0 {
                let mappings: Vec<_> = (0..count)
                    .map(|i| {
                        (
                            geometry.row.name.as_str(),
                            geometry.row.address + i * granule,
                            granule,
                        )
                    })
                    .collect();
                self.map_cache_chunk(granule, &mappings)?;
            }
            if tail > 0 {
                let tail_offset = count * granule;
                self.map_cache_chunk(
                    tail,
                    &[(
                        geometry.row.name.as_str(),
                        geometry.row.address + tail_offset,
                        tail,
                    )],
                )?;
            }
            for chunk in &layout.chunks {
                let plane = &geometry.planes[chunk.plane];
                let mut mappings = vec![(
                    plane.name.as_str(),
                    plane.address + chunk.offset,
                    chunk.bytes,
                )];
                if chunk.row_bytes != 0 {
                    mappings.push((
                        geometry.row.name.as_str(),
                        geometry.row.address + chunk.row_offset,
                        chunk.row_bytes,
                    ));
                }
                self.map_cache_chunk(chunk.bytes, &mappings)?;
            }
            if let Some((base_bytes_aligned, bands_yield_order)) = elastic {
                let plane = &geometry.planes[0];
                let covered = layout.plane_backed_bytes(0);
                if covered > base_bytes_aligned {
                    return Err(invalid(
                        "snapshot KV layout extends past base_bytes_aligned into elastic bands",
                    ));
                }
                if covered < base_bytes_aligned {
                    let gap = base_bytes_aligned - covered;
                    self.map_cache_chunk(
                        gap,
                        &[(plane.name.as_str(), plane.address + covered, gap)],
                    )?;
                }
                self.map_elastic_handles_into_kv(
                    &plane.name,
                    plane.address,
                    base_bytes_aligned,
                    bands_yield_order,
                )?;
            }
            for plane in std::iter::once(&geometry.row).chain(&geometry.planes) {
                self.grant_storage_access(&plane.name)?;
            }
            // Zero each physical byte once, before any graph or transfer can read an alias.
            // Elastic physical handles were already zeroed once during fixed memory allocation.
            if granule > 0 {
                self.driver.check(
                    "cuMemsetD8_v2",
                    (self.driver.zero)(geometry.row.address, 0, granule as usize),
                )?;
            }
            if tail > 0 {
                self.driver.check(
                    "cuMemsetD8_v2",
                    (self.driver.zero)(
                        geometry.row.address + count * granule,
                        0,
                        tail as usize,
                    ),
                )?;
            }
            for (index, plane) in geometry.planes.iter().enumerate() {
                let bytes = match elastic {
                    Some((base_bytes_aligned, _)) if index == 0 => base_bytes_aligned as usize,
                    _ => self.allocations[&plane.name].nbytes,
                };
                if bytes > 0 {
                    self.driver
                        .check("cuMemsetD8_v2", (self.driver.zero)(plane.address, 0, bytes))?;
                }
            }
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
        }
        Ok(())
    }

    unsafe fn map_cache_chunk(&mut self, bytes: u64, mappings: &[(&str, u64, u64)]) -> Result<()> {
        let properties = AllocationProperties {
            kind: 1,
            handles: 0,
            location: Location {
                kind: 1,
                device: self.device,
            },
            windows: std::ptr::null_mut(),
            flags: [0; 8],
        };
        let mut physical = 0;
        unsafe {
            self.driver.check(
                "cuMemCreate",
                (self.driver.physical_create)(&mut physical, bytes as usize, &properties, 0),
            )?;
            let result = (|| {
                for &(name, address, length) in mappings {
                    self.driver.check(
                        "cuMemMap",
                        (self.driver.map)(address, length as usize, 0, physical, 0),
                    )?;
                    self.allocations
                        .get_mut(name)
                        .unwrap()
                        .mappings
                        .push((address, length as usize));
                }
                Ok(())
            })();
            (self.driver.physical_release)(physical);
            result
        }
    }
}
