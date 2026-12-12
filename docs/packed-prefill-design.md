# Packed Multi-Request Prefill

Packed multi-request prefill extends `GraphKind::Prefill` and
`GraphKind::TerminalPrefill` additively within `ModelContract` version 3 so
concurrent short or warm-prefix text prompts execute together in one CUDA graph
replay (`batch_capacity >= 2`). Single-request prefill graphs (`batch_capacity == 1`,
`packed_token_capacity == 0`) remain unchanged.

## 1. Problem

Solo prefill graphs (`batch_capacity == 1`) require one full forward replay per
request, regardless of how many uncached prompt tokens that request contributes.
`GraphKind::Mixed` overlaps one prefill request with decode lanes, but still
admits at most one prefill request per step.

On memory-bandwidth-bound hardware such as four NVIDIA GB10 GPUs running
DeepSeek V4.1 Flash at tensor-parallel degree 4 (TP4), reading MoE expert
weights dominates feed-forward layer latency up to roughly 512–1,024 tokens:

- **Conditions:** Single NVIDIA GB10 (SM121), DeepSeek V4.1 Flash layer 3 TP4
  shard, uncompressed native-scale checkpoint, CUDA-graphed serial router plus
  routed and shared experts, median of 7 interleaved timing passes.
- **Measurements:**
  - `64` rows: `3,947.3 µs/layer` (`61.7 µs/token`)
  - `128` rows: `5,000.0 µs/layer` (`39.1 µs/token`)
  - `256` rows: `5,629.1 µs/layer` (`22.0 µs/token`)
  - `512` rows: `6,619.4 µs/layer` (`12.9 µs/token`)
  - `1,024` rows: `7,625.4 µs/layer` (`7.45 µs/token`)
- **Conclusion:** Processing 16 concurrent 64-token warm-prefix turns serially
  in solo prefill graphs costs roughly `16 × 3.95 ms = 63.2 ms/layer` in
  feed-forward execution alone, whereas packing the same 1,024 tokens into one
  replay costs `7.63 ms/layer` (`8.3×` lower per-layer FFN latency). Across full
  serving bursts of 4–16 concurrent short prompts or shared-prefix tool turns,
  single-request prefill serialization inflates p95/p99 time to first token
  (TTFT) by an estimated `3–6×` with no mathematical necessity.

## 2. Architecture Summary

| Layer | Location | Packed Prefill Behavior |
|---|---|---|
| Helios manifest & catalog | `helios/src/execution/manifest.rs`, `helios/src/model/catalog.rs`, `helios/src/runtime_core/selection.rs` | Accepts `GraphKind::Prefill` and `GraphKind::TerminalPrefill` with `B >= 2`, `1 <= W_req <= P`, 64-aligned `P` (`max(64, B) <= P <= B * W_req`, `draft_tokens == 0`; `P <= prefill_chunk_size` enforced in catalog, selection, scheduler, and Ignition while `ExecutionManifest::validate` validates structural geometry with `max_chunk = None`), keeping `ScoredPrefill` and `B == 1` prefill unchanged and dropping `B >= 2` graphs when `--max-concurrency 1`. |
| Helios input packing | `helios/src/model/packing.rs` | Rejects vision bindings (`ImageFeatureSlot`, `ImageFeatureIndex`, `ImageLeftContext`, `ImageRightContext`) on `B >= 2` prefill graphs, sizes `InputIndexing::PackedToken` inputs to `P`, enforces `lane.tokens <= W_req` and `sum(lane.tokens) <= P`, and packs per-lane `QueryLength` and `SampleEnabled`. |
| Helios scheduler & cost model | `helios/src/scheduler.rs`, `helios/src/scheduler/cost.rs`, `helios/src/scheduler/policy.rs`, `helios/src/scheduler/checkpoints.rs`, `helios/src/scheduler/cache_memory.rs` | Indexes packed `(kind, B, W_req, P)` shapes with `ReplayTimes` cost tracking, pre-filters unpairable offers (`work + min_partner <= P`) before two-order greedy cohort packing (with `Init`/`Restore` continuation valuation and padding pruning), tracks non-terminal vs. terminal packed steps across checkpoints, and advances a read-only snapshot pool simulation (`SnapshotQuotePool`) across packed lanes for disjoint snapshot reservation and cumulative Anchor waiting. |
| Ignition graph signatures | `ignition/preparation/execution.py`, `ignition/direct/scheduler.py` | Validates `(B >= 2, W_req, P)` prefill and `terminal_prefill` signatures, forbids vision bindings on packed prefill signatures, and keeps direct-mode solo prefill catalogs isolated from `B >= 2` packed graphs. |
| Recipe batch & draft components (`local-inference-lab/hyperflare-recipes`) | `hyperflare_recipes/components/paged_batch.py`, `hyperflare_recipes/components/dspark.py` | `PreparedBatch` and `RotaryBatch` validate and pack `B >= 2` text-only prefill rows (`0 < lengths[i] <= W_req`, `sum(lengths) <= P`) with per-row rotary offset commits; `PreparedFeedbackCapture` and `PreparedContext` retain all `P` rows when `rows > 1`. |
| DeepSeek V4.1 recipe (`local-inference-lab/hyperflare-recipes`) | `hyperflare_recipes/recipes/deepseek41/{recipe,bootstrap,decoder}.py` | Adds `--packed-prefill` / `--no-packed-prefill` preparing compact text-only `terminal_prefill` shapes (`W_req <= 128`, `P <= 2048`), executing all 40 layers without `PreparedDecoderSuffix` truncation and sizing DMA/RoCE gather buffers accordingly. |

## 3. Shared Helios Contract

All runtime, packing, and scheduling behavior is derived strictly from declared
graph capacities and input bindings. No per-model Helios runtime flags,
capability booleans, or recipe allowlists are introduced.

### 3.1 Graph Descriptor Geometry

Reuse the three physical extent fields already defined in `helios/model-contract.md`
for packed speculative graphs:

- `batch_capacity` (`B`): maximum number of prefill requests packed into one
  replay (`B >= 2`).
- `token_capacity` (`W_req`): maximum prompt tokens contributed by any single
  active lane (`1 <= len_i <= W_req`).
- `packed_token_capacity` (`P`): aggregate packed prompt token rows across all
  `B` lanes (`B <= P <= B * W_req`, 64-aligned).

Single-request prefill graphs (`B == 1`) retain their existing geometry
(`packed_token_capacity == 0`, `token_capacity == chunk_size`) without semantic
change.

### 3.2 Input Bindings and Binding-Derived Eligibility

- Packed prefill graphs (`B >= 2`) bind `ValueSource::PromptToken` and
  `ValueSource::PromptPosition` with `InputIndexing::PackedToken` across `P`
  rows, and bind `ValueSource::QueryLength`, `ValueSource::SampleEnabled`,
  `ValueSource::RequestSlot`, `ValueSource::RequestGeneration`,
  `ValueSource::LiveStateRows`, and `ValueSource::PageTable` per request or
  submission row, matching the packing model used by `GraphKind::Mixed` and
  `GraphKind::Speculative`.
- When `graph.kind.is_prefill()` and `graph.packed_token_capacity > 0`,
  `helios/src/model/packing.rs` uses `graph.packed_token_capacity` as the
  `InputIndexing::PackedToken` extent and enforces `lane.tokens <= graph.token_capacity`
  per active lane and `sum(lane.tokens) <= graph.packed_token_capacity` across
  the batch.
- Packed prefill graphs (`B >= 2`) omit `ValueSource::ImageFeatureSlot` and
  other vision bindings. Helios derives text-only eligibility strictly from the
  absence of vision bindings on the candidate graph: requests with pending image
  features or prompt-logprob requirements continue using solo `B == 1` prefill
  graphs without model-specific checks.
- `GraphKind::TerminalPrefill` with `B >= 2` emits one sampled output record per
  lane with `SampleEnabled == 1`, matching `GraphKind::Decode` and
  `GraphKind::Speculative` completion handling. Inactive lanes carry
  `QueryLength == 0` and `SampleEnabled == 0` and do not mutate cache state.

### 3.3 Shared Scheduler Integration

- `helios/src/scheduler/cost.rs` and `helios/src/scheduler/policy.rs` index
  packed prefill shapes `(kind, B, W_req, P)` discovered directly from the
  loaded `ExecutionManifest`.
- When two or more admitted text-prefill requests are runnable (no unresolved
  vision prerequisite and no prompt-logprobs requirement), cohort selection
  (`select_packed_prefill_cohort` in `helios/src/scheduler/policy.rs`, mirrored
  for ready-lane selection by `_select_packed_prefill_lanes` in
  `scripts/scheduling_sim/scheduler.py`) runs an `O(N)` pairable-partner
  pre-filter before greedy packing. Each offer with work `w <= W_req` is
  retained only when `w + min_partner <= P`, where `min_partner` is the
  smallest work among all other offers—and, in Helios only during
  `Init`/`Restore` continuation valuation when promoted lanes are capped at
  one (`promoted_limit == Some(1)`), the smallest work among non-promoted ready
  offers for promoted candidates. Filtering out unpairable offers prevents a
  high-value offer whose work leaves no room for any partner (such as `w == P`)
  from claiming the first or seeded slot and blocking valid cohorts. If fewer
  than two pairable offers remain, the candidate shape is skipped.
- Over the pairable set, cohort selection evaluates two greedy passes—by total
  lane value and by value density (`value / work`)—respecting `batch_capacity`
  (`B`), `lane_work_i <= W_req`, and `sum(lane_work_i) <= P`, and selects the
  higher-value cohort of at least two lanes. In Helios only, `Init`/`Restore`
  continuation valuation also enforces the promoted-lane cap and seeds the
  highest-ranked pairable promoted lane first in each greedy pass;
  `_select_packed_prefill_lanes` in `scripts/scheduling_sim/scheduler.py`
  mirrors the `O(N)` pairability filter and two-order greedy passes without
  continuation promotion state.
- Packed prefill candidates compete on the same age-priced value-rate objective
  against solo `Prefill(1, C)`, `Decode`/`Speculative`, and `Mixed` candidates.
  Single long prompts continue selecting solo `B == 1` prefill chunks, while
  concurrent short or warm-prefix bursts coalesce into packed `(B, W_req, P)`
  replays. While active age-priced streams wait (`age_price > 0`), unmeasured
  packed prefill shapes follow the same cold-seed, backoff, and peer
  interpolation/upward-secant extrapolation guard as solo prefill shapes (using
  aggregate token capacity `P`), preventing an unmeasured large packed replay
  from stalling active decoders before prefill timing is known.
- A packed `Prefill` with a matching `TerminalPrefill` shape defers
  continuation state. Each lane must be able to restore it alone if every
  peer cancels. A solo terminal graph at the maximum chunk size covers all
  legal spans. For smaller catalogs, solo widths with both graph kinds can
  advance to the first atomic span wider than any paired width. From there,
  or from the packed endpoint if no widths pair, the widest solo terminal
  graph must reach the prompt's tail window without splitting a span.
  Helios checks the full prompt because optional checkpoint cuts can disappear.
  Packed `TerminalPrefill` and ordinary solo `Prefill` remain available when
  no solo terminal graph exists.
- KV page reservation, continuation state-row reservation, prefix-cache lookup,
  preemption, and partial cancellation apply identically across every
  participating lane and every supported cache scheme.
- For steps with multiple prefill lanes, checkpoint planning
  (`plan_checkpoints` in `helios/src/scheduler/checkpoints.rs`) evaluates lanes
  sequentially against a read-only snapshot pool simulation
  (`SnapshotQuotePool` in `helios/src/scheduler/cache_memory.rs`). Each lane
  quotes disjoint snapshot destinations against the post-reservation pool state
  (accounting for simulated victim evictions and aliased backing pages) left by
  preceding lanes, mirroring the Anchor cut, planned Endpoint/guard, and
  fallback Anchor-guard reservations applied by `commit_checkpoint_plans`. When
  a lane lands on an unguarded `Anchor` cut and its quote fails while earlier
  submissions remain in flight, `checkpoint_anchor_waiting` checks pending
  resources against the net free snapshots already claimed by preceding lanes in
  the step plus one (`wait_snapshots`), delaying submission until retiring
  snapshots satisfy the cumulative demand rather than dropping the Anchor
  capture.

## 4. External Recipe Integration (DeepSeek V4.1)

Model recipes and reusable b12x model components live in
`local-inference-lab/hyperflare-recipes` rather than this repository. The
DeepSeek V4.1 recipe integrates with the shared Helios contract as follows:

- **Shared batch and draft components (`hyperflare_recipes/components/`):**
  - `PreparedBatch` (`paged_batch.py`) supports `mode == "prefill"` with
    `rows >= 2` for text-only packed graphs (`validate_prefill is None`),
    validating per-lane `0 < lengths[i] <= W_req` and `sum(lengths) <= P` and
    committing per-row rotary offsets in `RotaryBatch`.
  - `PreparedFeedbackCapture` and `PreparedContext` (`dspark.py`) retain all
    `P` rows directly when `rows > 1`, preserving per-lane feedback without
    single-lane suffix truncation.
- **DeepSeek V4.1 (`hyperflare_recipes/recipes/deepseek41/`):**
  - `PreparedCompressor`, `PreparedCompressedMLA` (`mode="extend"`),
    `PreparedMXFP4Indexer` (`mode="prefill"`), `PreparedTableRequests`, and
    `_commit_window` index per-lane rows from `starts.numel()`.
  - Restricting packed `TerminalPrefill` shapes to `W_req <= 128` and
    `P <= 2,048` executes all 40 layers directly without `PreparedDecoderSuffix`
    bounded-replay approximation, preserving numerical parity with serial solo
    prefill.
  - Per-layer `window_cache` allocation scales as `(B, (128 + W_req) * 528)`
    bytes (shared across layers via `layer_buffers.fork()`), requiring `2.16 MiB`
    at `B = 16, W_req = 128`.
  - Enabling `--packed-prefill` prepares up to four text-only `TerminalPrefill`
    shapes filtered to the configured `max_concurrency` and `prefill_chunk_size`:
    `(B=4, W_req=128, P=512)`, `(8, 128, 1024)`, `(16, 128, 1024)`, and
    `(16, 128, 2048)` (or `(2, 128, 256)` when `max_concurrency` is 2 or 3).

## 5. Compatibility and Validation

- **Additive `ModelContract` version 3:** Single-request prefill descriptors
  (`B == 1`) retain `packed_token_capacity == 0`. Older runtimes reject
  `batch_capacity != 1` prefill descriptors at catalog validation, and models
  without `B >= 2` prefill graphs run single-request prefill unchanged.
- **Validation coverage:**
  - Helios unit and contract tests: manifest, catalog, selection
    (`--max-concurrency` filtering), input packing (vision binding rejection
    and multi-lane `QueryLength` / `SampleEnabled` / `PackedToken` layout),
    scheduler policy (`helios/src/scheduler/policy_tests.rs`: concurrent
    bursts, solo `B == 1` preservation, mixed finishing and continuing lanes,
    `B * W_req > P` budget packing, unpairable-offer filtering, vision and
    `prompt_logprobs` isolation, unmeasured discovery, and padding pruning),
    and multi-lane `SnapshotQuotePool` checkpoint captures, simulated victim
    eviction, aliased backing-page accounting, and cumulative `wait_snapshots`
    Anchor waiting
    (`packed_prefill_multi_lane_checkpoint_captures_and_anchor_waiting` in
    `helios/src/scheduler/policy_tests.rs`).
  - Ignition unit tests (`tests/preparation/test_execution.py`):
    `GraphSignature` packed-prefill geometry and vision-binding rejection,
    `PreparedModel` `prefill_chunk_size` enforcement, and manifest
    serialization.
  - Scheduling simulator and exact-oracle tests
    (`tests/test_scheduling_oracle.py`, `scripts/scheduling_sim/`): exact-oracle
    packed cohort enumeration and transitions, greedy cohort comparison against
    the exact oracle, unpairable high-density offer skipping, and packed-prefill
    learning scenarios.
  - Formal lifecycle conformance and mutation guards: `Lifecycle.tla`
    packed-prefill trace conformance covering non-terminal and terminal packed
    steps, mid-step cancellation, and stale packed plans
    (`packed_prefill_scheduler_matches_lifecycle_model` in
    `helios/src/scheduler/lifecycle_tests.rs`), plus seven packed-prefill
    mutation guards in `verification/helios-lifecycle/check.py` (image-lane
    rejection, aggregate packed-token cap, non-terminal packed classification,
    sequential `SnapshotQuotePool` advancement, cumulative `wait_snapshots`
    Anchor waiting, simulated victim eviction, and aliased backing-page
    accounting).
  - Companion recipe validation (`local-inference-lab/hyperflare-recipes#153`):
    recipe parameter, catalog, `PreparedBatch` / `RotaryBatch` CUDA graph
    validation, and NVIDIA GB10 multi-lane numerical parity tests against
    serial solo prefill.
