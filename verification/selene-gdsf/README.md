# Selene GDSF Clock Formal Verification

Bounded TLA+ safety models for Selene's offload-unified GDSF clock eviction in
`selene/src/shared/index.rs` (`select_gdsf`, `remove_evicted`,
`note_compaction_eviction`, `record_reuse`).

## Models

- `SeleneGdsf.tla` / `SeleneGdsf.cfg`: 3-key prefix forest (`Keys = {1, 2, 3}`,
  `MaxTick = 3`, `ReuseMult = 4`) covering both a 2-child fork (`1 -> {2, 3}`)
  and a 3-deep chain (`1 -> 2 -> 3`), single-child row compaction, kept rowless
  ancestors (`keepAnc`), pinning, `ReparentToRoot`, late/non-monotonic pricing,
  `RecordReuse`, `AccessAt`, read-only `Probe`, `SpillAbort`, non-eviction
  `Invalidate`, and explicit capacity eviction. Checked with **no `VIEW`
  reduction**; state invariants and transition action properties verify:
  - `TypeInvariant` and `TreeConsistency` (zero orphaned children)
  - `NoPinnedRemovalStep` (checked against pre-transition `pinned[k]`)
  - `ResourceConservationStep` (exact physical unit accounting on removal)
  - `InflationMonotonicStep` (`inflL' >= inflL`, and `inflL' > inflL` only on
    priced leaf `CapacityCommit` matching `Max(inflL, ScoreLeaf(victim))`)
  - `UnpricedReducesToLruStep` (unpriced indexes stay clock-neutral and match
    LRU victim selection bit-for-bit)
- `SeleneGdsfInferredClockBug.tla` / `SeleneGdsfInferredClockBug.cfg`: negative
  counterexample spec proving why inferring capacity eviction in `remove()` from
  a saved `lastProbe` key violates `NoInvalidationClockAdvance` on a 4-state
  `Insert -> Probe -> Invalidate` trace.

## Running Verification

```sh
python3 verification/selene-gdsf/check.py --tlc-jar /path/to/tla2tools.jar --mutations
```
