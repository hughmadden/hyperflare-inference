# Prepared-graph scheduling in Helios

Helios selects prepared physical graphs by expected useful value per execution
time. Request-level token and delivery prices provide fairness. A decode-age
continuation term prices the delay caused by a nonpreemptible graph. The
implementation is `helios/src/scheduler.rs` (commit, completion, and request
resources) and the modules in `helios/src/scheduler/`: `policy.rs` (candidates
and selection), `utility.rs` (value arithmetic and cohort selection),
`service.rs` (service prices), `cost.rs` (duration estimates), `refresh.rs`
(timing-refresh and acceptance-learning credit), `learning.rs` (acceptance
probes), `rounds.rs` (speculative round candidates and confidence forecasts),
and `speculation.rs` (acceptance estimates).
[`scheduling-utility.md`](scheduling-utility.md) defines the utility and price
flow. Python experiments are in `scripts/scheduling_sim/`; they do not run in
Helios. The diagnostic `ignition debug-serve --direct` path has its own Python
scheduler in `ignition/direct/`. It reproduces the selection specified here
only for decode rounds, and it estimates graph costs with a 7/8 moving average
that reverts to unmeasured after 30 seconds. The duration estimates, funded
refresh, and acceptance learning specified below describe Helios alone.

The native catalog contains prefill, terminal prefill, scored prefill, ordinary
decode, complete speculative generation, mixed prefill/generation, vision, and
state operations.
A complete speculative graph contains proposal generation, optional confidence
and prefix allocation, target verification, and accepted-state commit. Proposal
and verification are internal stages, not independently scheduled operations.
Ignition captures mixed graphs only when given `--mixed-prefill`, and only for
recipes that declare mixed capture; the Qwen3.8 Flash recipe
(`ignition/recipes/qwen38`, alias `qwen3.8-flash`) is the one that does.

## Speculative graph coverage

A speculative physical program is identified by request capacity B, captured
proposal depth D, per-request target capacity W including the pending token,
and aggregate target capacity P. All four extents are explicit; rectangular
programs declare P = B × W. W and P do not imply D. Width-one programs have D = 0
and maintain the draft context needed to resume wider rounds. Their execution
cost competes with wider programs at every captured request bucket.
For learned proposals D counts produced candidate positions, including greedy
proposals.

Ignition captures request buckets from its preparation catalog
(`1, 2, 4, 6, 8, 12, 16, 24, 32, 64`) through padded concurrency; Helios
enumerates and schedules whatever valid batch capacities (`1..=request_slots`)
the loaded core declares.
The `--speculative-token-capacity R` envelope bounds aggregate target rows for
wider programs. Rectangular programs require B × W <= R; ragged programs require
P <= R. Each recipe captures its concrete supported shapes. Load-time selection
can reduce capacities only where those physical programs exist. Fixed selection
supports host-allocated ragged programs; device confidence allocation requires
adaptive selection.

For each selected physical program, the prepared value source determines who
allocates target rows. An exact `QueryLength` binding supplies host-selected
lengths whose sum fits P. The host uses completed acceptance observations and
measured complete-program costs, fixing those lengths before proposal draws.
A `SpeculativePrefixLimit` binding supplies immutable lane ceilings. The GPU
program generates its actual D proposals, evaluates causal confidence, and
allocates within P. It cannot change the cohort or request identities. Each
ceiling is bounded by `min(D + 1, W, request limit)`, but ceilings may sum above
P. Reservation covers every ceiling and the declared cache draft extent.

Device allocation repeatedly admits the best immediate causal frontier using
joint prefix probability, with ties resolved by shorter prefixes and original
request slots. Frozen host service prices rank cohorts, not the GPU's causal
frontier. Host and device allocation both price the complete captured program,
including unused physical rows. Neither path schedules a separate proposal
completion or retains proposals for later verification dispatches.

## Completed confidence and acceptance

For prefix-survival estimates `s_i`, expected output at width W is
`1 + sum(s_1..s_(W-1))`, bounded by actual proposal work, output limits, and
context capacity. Speculative selection scores raise each `s_i` to the exponent
`adaptive_verification_alpha`, which defaults to one. Each request tracks
prefix acceptance. Accepted prefixes
supply positive observations; a rejection supplies zero to longer offered
prefixes. Termination censors the remaining suffix. Width-one rounds measure
cost without supplying acceptance observations.

A confidence-producing program declares `confidence_width`, equal to its actual
D. Its FP32 sidecar has shape `[2, request_slots, draft_capacity]`, covering every
produced prefix. Only completed rounds update host forecasts. Rank zero's
confidence drives host decisions; peer estimates must be valid probabilities
but need not agree bitwise. Exact request identities, consumption, emitted
prefixes, and committed state agree across ranks.

Confidence forecasts and verified acceptance are separate observations.
A request's stored forecast averages its completed joint-prefix probabilities,
starting from a population prior. That prior begins at `0.5^d` for the `d`-th
draft position with prior weight `4.0` and moves toward each observed sample
with weight `sample_weight / min(weight + sample_weight, 64.0)`, so cold
servers converge within a few rounds while steady-state updates retain a `1/64`
EWMA step. It is one mean per position across all requests, so it follows
whichever traffic ran most recently. A model whose graphs allocate prefix
lengths on the GPU takes the stored value from the completed prefix probability
of each lane in the round's confidence sidecar; a model with any such graph is
treated this way for all its rounds. Every other model updates the population
and each request's acceptance profile along the survival-weighted conditional
per-step chain rule from verification outcomes: for each determined depth `d`,
the preceding depth's realized survival `w_d` (with `w_0 = 1.0`, clamped to
`[0, 1]`) weights the conditional step observation `clamp(realized_d / w_d, 0, 1)`
when `w_d > 1e-6`, and cumulative prefix survival is the product of per-step
estimates `0..=d`. Updating conditional step probabilities preserves monotonic
prefix survival and keeps unobserved deeper prefixes proportional to observed
shallower acceptance rather than freezing them below a rising shallow prefix.
On this path only lanes whose request is live and whose status
is not an error count, which are the rounds the request's own acceptance
profile learns from. Each round updates the population once, by one of the two
sources. On a model without GPU confidence a new request's MTP acceptance
estimates seed their conditional steps from the population with weight two;
with GPU confidence, they start at conditional `0.5` (`0.5^d` cumulative).
Forecast and acceptance step estimates start with weight two, cap at 128, and
age with a half-life of 128 generated tokens. Unobserved suffixes retain their
conditional means.

When pricing candidate shapes on a GPU-confidence model, the stored per-request
confidence forecast is adjusted by two online corrections derived solely from
completed rounds:

1. **Hierarchical per-request, per-step drafter calibration (`RequestCalibration`
   + `DepthCalibration`):** Calibration models the per-step conditional ratio
   `clamp(realized / predicted, 0.0, 4.0)` (`CALIBRATION_FACTOR_MAX = 4.0`,
   defaulting to `1.0` when `predicted <= 1e-6`) from offered, determined prefix
   outcomes computed once in `complete_inner` (Rao-Blackwellized with
   `completion_speculative_survival` when reported, else binary
   acceptance/rejection). For each lane at depth `d`, let `w_d` be the preceding
   depth's realized prefix survival clamped to `[0, 1]` (with `w_0 = 1.0`). When
   `w_d > 1e-6`, the conditional realized step probability
   `clamp(realized_d / w_d, 0.0, 1.0)` and raw per-step GPU confidence
   `clamp(step_c_d, 0.0, 1.0)` supply an observation of weight `w_d`. A slow
   round-level global prior `DepthCalibration` (initialized at
   `realized == predicted == 0.5` with prior weight `4.0` and marked unobserved,
   updated **once per completed round** from the contributing lanes'
   survival-weighted conditional means with round weight
   `clamp(sum(w_d) / count, 0.0, 1.0)` and EWMA cap `64.0`) provides immediate
   model-wide protection for new requests while preventing a single correlated
   large-batch dip from overwriting the prior in one step. Each live request
   maintains its own aged per-step `RequestCalibration` (seeded
   scale-invariantly at `anchor = max(cond_pred, 0.05)` and
   `realized = clamp(anchor * prior_factor, 0.0, 1.0)` with decayed prior weight
   `2.0` on its first observation at that depth, updated with sample weight
   `w_d`, EWMA cap `32.0`, and 128-token half-life aging matching
   `PrefixEstimate`) so sequential workloads, context lengths, and heterogeneous
   concurrent lanes do not bleed calibration across requests, and unobserved
   depths decay their prior weight so a single funded acceptance probe can
   escape stale priors. When a depth has no request-local observation, its
   per-step factor (and first-observation seed `prior_factor`) uses the global
   `DepthCalibration` at that depth if observed; otherwise it inherits the
   deepest observed shallower depth (`prev` from `depth - 1` down to `0`,
   preferring the request's local factor over the global factor at each depth),
   defaulting to `1.0` when no shallower depth has been observed. Pricing
   multiplies each depth's stored cumulative prefix mean by the cumulative
   product of per-step calibration factors across `0..=depth`, adds the
   Hoeffding optimistic margin using the minimum aged weight of the confidence
   forecast and verification calibration during funded acceptance learning,
   clamps to `[0, 1]`, and enforces nonincreasing prefix survival across depths.
2. **Cross-lane order-statistic allocation surplus (`SurplusHistory`):** Inside
   a packed GPU-allocated round (`B >= 2`, `P < B * W`, `depth >= 1`), the
   device allocator observes fresh per-step confidences across all active lanes
   and allocates the `P - B` draft slots to the highest-confidence
   `(lane, depth)` pairs of that step. By Jensen's inequality, `E[sum
   Top-(P-B)(S_step)] >= sum Top-(P-B)(E[S])`, so pricing packed rounds from
   time-averaged lane curves systematically undervalues crowded packed graphs
   relative to plain `W=1` and uncrowded small batches. The scheduler maintains
   two 256-entry rolling ring buffers (8 full `C=32` / 4 full `C=64` rounds): a
   deep ring for `depth >= 2` paired `(actual_calibrated, pre_step_forecast)`
   lane curves and a dedicated depth-1 (`width = 2`) ring fed by every round
   with `depth >= 1` so sustained `W=2` traffic keeps depth-1 surplus fresh
   without evicting deeper curves. Table construction (`min 4` samples) uses the
   deepest `eff_depth` in `2..=depth` with at least `4` entries in the deep
   ring (falling back to the depth-1 ring when querying `depth == 1` or when no
   deeper history exists yet, never extrapolating beyond observed depths),
   computes the normalized Lorenz concentration ratio over linear calibrated
   survival at quota `r = (P - b) / b`, scales the excess surplus by `(1 - 1/b)
   * min(alpha, 1.0)` (so it applies in full at `alpha = 1.0` and dampens
   smoothly when `alpha < 1.0` already applies a concave boost), clamps to
   `[1.0, 2.0]`, and caps total draft value by the physical `draft_budget`
   maximum (100% survival per allocated draft row). The normalized ratio equals
   `1.0` identically for single-lane cohorts (`b = 1`), uncrowded graphs
   (`P - b >= total_ceiling_drafts` or `r >= eff_depth`), pure mean shifts, and
   pure between-request heterogeneity (preventing double-counting of
   per-request forecasts).

Ordinary selection uses the calibrated historical means (plus cross-lane
allocation surplus on crowded GPU-allocated shapes); funded acceptance learning
uses the bounded optimistic estimate
`min(1, calibrated_mean + sqrt(ln(20) / (2 * aged_weight)))`.

A prepared program may also write `completion_speculative_survival`, cumulative
products of `min(1, p(token)/q(token))` for evaluated prefixes. These replace
binary acceptance observations at those depths. They affect future selection,
never the proposals or allocation of the completed program.

Cost samples use GPU replay intervals for the full graph, including proposal
work, allocation, verification, commit, and collectives, with the embedding-readiness
correction described below. Host delays and queue wait do not enter graph estimates.
A trace attaches physical B/D/W/P, selected cost, observation
age, selection reason, and exploration credit to each committed plan.
`flare_speculative_*` counters cover complete speculative programs rather than
separate producer and target calls.

## Useful service and selection

Prompt progress counts consumed uncached prompt tokens. Output progress counts
committed target tokens, including accepted speculative tokens and a replacement
or bonus token. Padding, rejected proposals, inactive rows, restored prompt
history, and state copies contribute no committed token service. A visible
speculative burst supplies one delivery regardless of its token count.

For a request with token rate `x` and delivery rate `z`, the utility gradient
prices are

```text
prefill token: 1 + f/x
output token: beta + f/x
output delivery: g/z
```

When active decoders are under-batched relative to the measured decode or
speculative catalog and queued prefills can enter decode (`max_new_tokens > 1`,
not `prompt_logprobs`), each queued prefiller's per-token prefill price receives
an additional coalescing continuation term pricing the multi-step `K -> K + m`
decode-batch throughput surplus over a bounded cohort-mean decode horizon
(`coalescing_horizon_tokens`, default `64.0`, averaged across active decoders
after clamping each decoder's remaining output budget to the prefiller's
post-prefill output budget and the configured horizon, with speculative
per-round expected output similarly clamped per decoder and averaged across the
cohort),
amortized uniformly across the prefiller's uncached prompt tokens so total
credit sums to 1× regardless of chunking and chunk sizing stays smooth under
active decoder waiting age. The surplus is valued at intrinsic
`output_token_value`, avoiding amplification of low-rate fairness prices, and
vanishes when active decode capacity is already saturated or when a queued
prefiller cannot enter decode (`max_new_tokens == 1`).

Only decoding requests have a delivery coordinate or join the common
`-T/2 * sum c_j` output-age penalty; waiting prompts with remaining output budget
participate through the first-output waiting-age credit below. Normalized
service prices follow the entropy-dual update in `scheduling-utility.md`. When a
prefilling request's maximum feasible token rate changes between chunks (for
example from a faster intermediate `PREFILL` chunk to a slower
`TERMINAL_PREFILL` chunk or a short prompt tail), `ServicePrice::rebase`
rescales its stored token price by the rate ratio so its normalized GPU-time
share `p * m` stays continuous across prefill transitions. When the request
completes prompt consumption and enters decode, `ServicePrice::rebase_upward`
caps any upward feasible-rate jump (such as exiting a slow padded prefill tail
into speculative decode) so normalized decode priority cannot inflate above its
pre-transition share, then clears the tracked prefill rate while leaving
downward rate transitions into decode unchanged. Individually feasible prefill
service rates price each request from the prefill catalog and operation it can
execute (`PREFILL`, `TERMINAL_PREFILL`, or `SCORED_PREFILL`), excluding `MIXED`
durations for `prompt_logprobs` requests and for requests holding incomplete
deferred prefill state. Actual
service updates history; expected acceptance scores choices. Conditional
acceptance is estimated per request, started from the population mean when the
model reports no GPU confidence, and respects available proposals, grammar and stop
restrictions, output limits, and remaining context.

Let `T` be the graph duration in milliseconds and `A_i` the age of a decoding
request's last visible output. The reference interval `sigma_i` uses the fastest
batch-feasible delivery rate. For `K` delivery-bearing streams and a family of
`k` streams, choose the measured graph minimizing `T/min(batch_capacity,k)`;
then `sigma_i = K*T/min(batch_capacity,k)`. This corresponds to independent
uniform cohorts within each family and wall-time shares proportional to family
size. Prefill-only requests do not enlarge `K`. Multistage blocked streams use
an individual future-delivery reference.
For a ready inference graph, selection maximizes

```text
(sum of expected priced token and delivery service
 + sum over served decoders of c_i*sigma_i*(A_i+T)
 + sum over served waiting prompts of decode_age_price*(b_served*T_dec)*A_first*frac) / T
 - T/2 * sum over active decoders of c_i.
```

Here `b_served * T_dec` is the fastest pure incumbent `Decode` or `Speculative`
round's work-time in stream-milliseconds (excluding `Mixed` graphs, and zero when
no measured decoder is active); `A_first` is elapsed milliseconds from
`first_output_wait_ns` and `frac` is `1` on prompt completion or
`work / initial_prefill` on partial chunks, carried through prerequisite and
two-stage continuation scoring (`Init`, `Restore`, `Vision`, `Snapshot`). See
`scheduling-utility.md` for anchor-split preservation, readmission anchoring,
and inertness conditions. Under an active age-priced stream
(`decode_age_price > 0`), non-terminal `Prefill` chunks without a checkpoint
capture also preserve `first_output_wait_ns` across chunks whenever the
request's uncached prompt at admission fits in one eligible prefill graph
(`TerminalPrefill` on `TERMINAL_PREFILL` cores). When such a prompt holds
deferred prefill state and a `TerminalPrefill` chunk lands on an interior
checkpoint cut before `prompt_tokens`, `first_output_value` credits the
reconciled segment since `prefix_tokens` (`(end - prefix_tokens) / initial_prefill`)
while token-work credit stays proportional to that chunk's tokens.

All values in one decision share a positive scaling factor to keep large prices
representable. `ScheduledPlan::selection_value_rate()` exposes the scaled score;
`selection_log_scale()` exposes the logarithm of that factor. An unknown duration
has an optimistic work score instead of a division by zero.

Every loaded physical batch capacity and selected verification width competes.
For a graph whose row budget does not constrain individual prefixes, duration
and excluded-stream waiting cost do not depend on cohort membership, so the best
cohort contains its highest additive lane values. Fixed host allocation retains
complete prefixes, shortened only by request limits; a constrained ragged graph
selects the highest-value cohort fitting both B and P. Adaptive ragged selection
evaluates cohort prefixes under three bounded orderings: total lane value,
pending-token delivery value, and value per target row. Each cohort is priced
using its resulting causal prefix allocation. This search does not enumerate
every possible cohort.

Selection is bounded to 64 request slots. Before ordinary selection, candidates for
the same graph kind, request cohort, and logical per-request prefixes discard any physical
shape whose capacities are all at least as large as an alternative, with at
least one strictly larger capacity. Mixed candidates also require the same prompt
row and logical prompt work. Speculative candidates also require the same
actual proposal depth. Timing estimates cannot make redundant padding preferable.
A batch-four candidate serving three requests competes with a batch-two
candidate serving two requests. Bounded cost-refresh probes are separate
from ordinary selection. Selection does not enumerate exponentially many
request subsets.

Each prefill capacity competes using the checkpoint selection loop's predicted
work, including optional cuts and their split and copy budgets
([checkpoint retention](#prerequisites-and-completion)), without quoting snapshot
storage. Estimates and quoted selections are cached separately within each
planning scope. Both paths reuse a stored selection when it contains any
non-anchor cut or an unreached anchor cut with an active guard, spent extra
work, or a nonzero charged split. Submission quotes storage for the winning
prompt row. When no
quote fails, estimated and submitted work agree. Storage shortage can change
which cuts fit the work budget, so the estimate and quoted selection can differ
in either direction. If the quoted work differs from the winning estimate, an
ordinary mixed plan—or a pure prefill plan with `age_price == 0` or required
terminal completion—advances toward the quoted cut up to the catalog maximum,
whereas an age-priced non-terminal prefill caps growth at the winning
candidate's capacity; both paths use the smallest eligible catalog capacity
covering that work (restricting `deferred_prefill` requests to
`TERMINAL_PREFILL` capacities), with duration and value recomputed. Mixed plans
resize only the prompt capacity among shapes
with the same batch capacity and decode width; decode lanes retain their token
counts. If a required lookup is unavailable, it retains the winning candidate
and clips work to that candidate's capacity. Refresh and discovery plans
retain their capacities and clip work to fit. Atomic image spans, feature windows,
and prompt length also restrict logical work. A graph with 64 useful prompt tokens
earns 64 prompt units and at most one output token, regardless of physical capacity.
Apart from the unmeasured pure prefill discovery and interpolated exploration
rules described below, candidate scoring has no smallest-fitting-shape filter,
duration ceiling, forced oldest-request filter, or per-chunk prefill deadline
or lateness penalty in the common `-T/2 * sum c_j` waiting sum (waiting prompts
with remaining output budget participate only through the positive first-output
waiting-age credit above).

When a prepared model registers `TERMINAL_PREFILL` graphs for a subset of
aligned prefill capacities, Helios infers the tail-protection window as the
largest ordinary `PREFILL` capacity absent from the terminal catalog. For
capacities present in the terminal catalog, Helios schedules `TERMINAL_PREFILL`
at prompt completion, checkpoint cuts, conditioned-window boundaries, and any
penultimate chunk leaving at most the tail-protection window, while earlier
chunks run `PREFILL`. Committing a non-terminal `PREFILL` chunk at a capacity
present in the terminal catalog marks the request as holding deferred
continuation state until a `TERMINAL_PREFILL` chunk completes. While deferred
state is active, the scheduler excludes the request from `MIXED` graphs and from
prefill capacities absent from `TERMINAL_PREFILL`, and suppresses checkpoint and
early-retirement snapshot capture so incomplete continuation state is never
published. While active age-priced streams exist, requests whose remaining work
fits inside the largest terminal capacity still allow legal non-terminal
`PREFILL` chunks rather than requiring one monolithic `TERMINAL_PREFILL` step.
Checkpoint cut budgeting prices
non-terminal and terminal chunks using their separate measured durations with
sibling fallback when only one operation is measured.

With no active decoder, the age term vanishes. Fully occupied large prefill
graphs win when their useful value rate is highest. With decoding streams, a
smaller prefill can win near a throughput knee because it imposes less waiting.
Increasing a stream's output age raises its delivery value; it does not make
inefficient operations mandatory at a fixed deadline.

## Prerequisites and completion

Initialization, restore, vision execution, and intermediate snapshots enable
subsequent useful work. When a prerequisite immediately enables inference,
compare every pair of prepared prerequisite and following inference shapes.
Both cohorts are selected jointly. The first graph can also finish terminal
requests; the following graph can include already ready requests.

For fixed graph durations and capacities, lane values are additive. Enumerate
the number `k` of newly ready rows served by the following graph. Choose the
`k` largest such contributions, fill its remaining capacity with the largest
already ready contributions, and fill the prerequisite's remaining capacity with
the largest terminal-completion contributions. Sorted prefix sums give the best
choice over all `k` without enumerating request subsets. This solves the cohort
choice exactly for those two fixed shapes. At least one newly ready row must
participate in the following graph.

Score the sequence using total duration `T+F` and expected useful service,
with output ages resetting at the following graph's completion. Terminal
requests completed in the first graph stop accumulating age at time `T`.
Compare the productive first-stage prefix as well as the complete sequence.
Unused prerequisite capacity can advance additional rows at no extra physical
cost; equal value rates prefer advancing more requests.

The submitted plan retains the prerequisite's physical duration `T`; lookahead
time must not enter execution timing or cost learning. Only the first graph
executes before replanning. Setup never earns committed tokens.

For chains with more prerequisite stages before token production, an individual
continuation supplies value `V` in a further `F` milliseconds. Its cohort-ranking
contribution is `V*T/(T+F)`. Sum these contributions, divide by `T`, and apply
the cost of delaying active decoders. The continuation includes remaining image
operations. Unknown durations compare optimistically by useful value.

This is bounded lookahead, not an optimal schedule over all future execution
sequences. The fixed-pair cohort calculation is exact; longer multistage chains
use the individual continuation index. The stationary rate-utility result does
not establish optimality for those multistage decisions.

Image dependencies are grouped into whole-image windows bounded by prepared
feature storage. Vision prerequisites populate the active window; prefill stops
before the following window's first dependency. Atomic image spans remain within
one prefill chunk. A request spanning multiple windows reserves one private
snapshot row. At each window boundary, submitted work drains before snapshotting
the exact consumed state. Restore binds that state to a fresh request generation,
then the next window's vision graphs write compact feature offsets from zero.
The logical request retains its original prompt, seed, sampling settings, and
usage counters. Private window snapshots neither publish prefix-cache entries
nor require host caching. Snapshot and restore operations preserve
partial pages and every declared continuation history.

A terminal snapshot enables the visible response completion and frees the
request's execution resources. Terminal retirement has its own value and age
cost, independent of output-token and streaming-delivery prices. Its age starts
when validated completion identifies termination, or when preemption initiates
retirement. Queued work and final-token publication do not reset that clock.
Preemption retires a resident execution request without completing its response.

For snapshot duration `T`, terminal age `A`, and the snapshot family's
batch-feasible reference interval `sigma`, the lane contributes
`terminal_value + terminal_age_price * sigma * (A + T)`. Its age coefficient also
enters every candidate's common waiting cost. In a two-stage sequence, a terminal
row's age stops at its snapshot completion, including the saved waiting cost over
the remaining sequence. Nonterminal snapshots retain prerequisite utility.

Terminal work competes through the same value-per-time score, cohort selection,
and padding rules as inference. It has no priority override or admission-order
constraint. Unknown snapshot timings follow the discovery rules; no duration or
reference interval is invented. Snapshot execution earns no token or streaming
burst credit. Both balanced and throughput policies apply terminal value and
urgency. Successful snapshot completion and cache publication precede admission
of an immediate continuation after normal response completion. Error and
cancellation paths preserve fenced resource ownership regardless of utility.

## Duration estimates

Each prepared graph descriptor has one `estimated_duration_ns` field. Native
estimates start at zero, including descriptors supplied with a nonzero value.
Zero means indeterminate. Physical graph kind, batch capacity, token capacity,
proposal depth, mixed prefill capacity, and packed verification capacity identify
a cost entry; active row count does not change its identity.

Every selected complete speculative program enters the cost catalog with its
actual B/D/W/P. A smaller captured producer is a distinct physical program;
metadata must not relabel it as a deeper producer.

The first positive device observation sets the estimate. For graphs without
variable prefill work, further valid samples while fresh use the median of the
last nine replay observations, averaging the middle pair when fewer than nine
samples give an even count. For pure prefill graphs (`PREFILL`,
`TERMINAL_PREFILL`, and `SCORED_PREFILL`) and mixed graphs (`MIXED`), samples
are stratified across six positive-fill and KV-context depth buckets
(`u <= 0.5` vs `u > 0.5` crossed with `< 4096`, `4096..32768`, and `>= 32768`
starting tokens), plus a zero-fill bucket for decode-only `MIXED` executions
(`work == 0`), each retaining a nine-sample rolling median.
Predictions fit a three-parameter nonnegative linear model
`theta_0 + theta_1 * u + theta_2 * u * (start_position / 4096)` by exact
relative-error-weighted nonnegative least squares over populated stratum
medians; when only a narrow positive-fill regime (`pos_u_max > 0`,
`pos_u_max - pos_u_min < 0.15` across positive-fill strata) has been observed,
queries above `pos_u_max` apply a bounded constant-throughput upward floor
`pos_t_at_umax * min(u / pos_u_max, 4)` to the base term (before adding
`theta_2 * h`) so partial fills cannot discount full-chunk cost estimates or
lock out a large capacity after TTL reset, even after zero-fill `MIXED` samples
have been recorded. Decode-only `MIXED` queries (`work == 0`) use `theta_0`
only when a `zero_fill` sample anchors it and `theta_0 > 0`, falling back to
the lowest-fill observed median (`t_at_umin`) otherwise so positive-fill-only
fits never extrapolate decode-only latency toward zero. When a
smaller prefill capacity has no deep-context observations
(`start_position >= 4096`), it borrows the per-token KV-context slope
`theta_2 / peer_capacity` from the largest fresh strictly larger peer of the
same graph kind (and same `(batch, width)` for `MIXED`) so deep prompts do not
drift down onto stale shallow smaller capacities. An entry becomes stale after
30 seconds without a valid observation. Its measured cost remains available for
selection and service-rate normalization. The first valid observation of a stale
entry replaces its estimate directly (clearing all fill and context strata);
elapsed time alone never makes a measured graph unknown. When multiple packed speculative shapes
cover a `(batch, width)` lookup for service-rate normalization or continuation
pricing, Helios takes the minimum positive measured duration across matching
shapes and returns zero only when every matching shape is unmeasured.

The raw device observation is the maximum positive rank-local CUDA replay interval.
When the prepared graphs expose frame-owned readiness timestamps, the cost sample
subtracts exposed embedding-delivery delay after aggregating the ranks' intervals.
This covers RAM and disk delivery, including CPU mailbox coordination. Service
charges and reported throughput use the raw replay and wall durations.
Graph estimates use these GPU observations for both isolated and queued executions.
Host dispatch, completion delivery, and polling time do not enter a graph's cost.
Missing or zero device intervals neither change an estimate nor make it fresh.

Pure prefill exploration restricts unmeasured graphs (`PREFILL`,
`TERMINAL_PREFILL`, and `SCORED_PREFILL`) to the natural-fit capacity when no
active age-priced streams exist: the smallest registered catalog capacity that
achieves the maximum single-step token work through the next checkpoint cut,
atomic span, or prompt endpoint (respecting terminal-completion requirements).
Smaller unmeasured prefill shapes do not preempt larger fitting graphs during
cold discovery, and larger padded unmeasured shapes that consume no additional
tokens are excluded. When active age-priced streams (decoding, resume, or
terminal cleanup) exist and a measured sibling (`PREFILL` or `TERMINAL_PREFILL`)
or strictly larger measured peer plus a positive lower floor (a smaller measured
prefill peer or the fastest measured decode step) is available, unmeasured
pure-prefill capacities up to the natural fit compete by `ValueRate` using that
positive interpolated GPU estimate instead of zero-duration discovery priority.
Their first execution still drains the queue (`!is_fresh`), commits as
`TimingOrigin::Discovery` without earning refresh credit, and records the actual
GPU replay duration in `ActionCosts`. On `TERMINAL_PREFILL` catalogs, requests
whose remaining work fits inside the largest terminal capacity still allow
legal non-terminal `PREFILL` chunks leaving more than the tail-protection window
while active age-priced streams exist, while keeping non-terminal-catalog shapes
excluded whenever `deferred_prefill` is active.
Measured prefill graphs of every capacity remain eligible according to their
observed costs and funded timing refresh.

An indeterminate candidate wins over a determinate candidate, then competes by
expected useful value. Equal values prefer shorter known time, more served
requests, less recently used requests, and smaller physical padding, in that
order. Unknown graphs require an empty
submission queue and completion feedback. A lone cold request consequently tries
its largest useful prefill or speculation extent without a solo-request rule.

Stale physical dispatches also require an empty queue and completion feedback,
while retaining their measured costs for ranking. Commit rechecks freshness
because a saved plan can outlive the estimate's freshness interval.

## Funded timing refresh

Ordinary valid completions earn `0.002 / 0.998` times their measured execution
duration, capped at 5 ms. For queued executions, credited time is the maximum
positive device interval; for isolated executions it is the larger of that
interval and wall time. Initial discovery earns no credit.

Full credit permits one stale alternative to displace the ordinary measured
winner. Feasible alternatives are ordered by the later of their last valid
observation and last attempted dispatch, then by ordinary useful-value ranking.
Attempts advance only on committed execution. Invalid timing does not make
the estimate fresh, and its isolated wall time pays for the attempt.
Ordinary winners update their costs through normal service without spending
refresh credit.

A funded speculative refresh executes one complete captured program. It pays
that program's actual duration once, including proposal and verification work.
Cancellation suppresses publication without inventing a timing observation.
Another episode requires full credit after the preceding episode closes.

For credited ordinary duration `O`, refresh duration `P`, and the actual duration
`D` of the current or last refresh episode:

```text
P <= 0.002 / 0.998 * O + D.
```

The allowance bounds aggregate expense with one nonpreemptible episode overrun;
it does not cap individual decode stalls. Funding the first refresh requires
2,495 ms of cumulative credited ordinary execution, accumulated across
idle-separated requests because idle intervals add neither credit nor ordinary
duration. When full credit carries across an idle gap longer than the freshness
lifetime, the first waking request can execute one refresh episode before
negative debt suppresses further probes.

## Funded acceptance learning

Ordinary completions also earn a separate `0.01 / 0.99` share of raw execution
time, capped at 5 ms. Full credit permits an acceptance probe that offers a
request at least one depth beyond the ordinary choice, can beat the ordinary
choice under its optimistic yield estimate, and leaves future output in which
to use the observation. Candidates rank by optimistic score improvement per
physical execution time. Timing refresh takes precedence; only one probe
episode can be active. Equal gains prefer the least-informed added prefix,
then the shorter execution and smaller physical geometry.
Fixed-width execution does not probe acceptance.

An acceptance episode pays the incremental physical execution time beyond the
displaced ordinary candidate's measured duration, floored at
`min(duration, 5 ms)` so a noisy or stale baseline cannot make probes free:
`charge = max(duration - ordinary_duration, min(duration, 5 ms))`, including
readiness stalls. Forecast observations stop at each lane's frozen
`min(D + 1, W)` ceiling. Timing and acceptance ledgers never charge the same
execution. An already-started episode can incur debt; another episode waits for
full credit. For ordinary duration `O`, cumulative incremental acceptance-probe
charges `C`, and one episode's incremental charge `D_extra`, the bound is
`C <= 0.01 / 0.99 * O + D_extra`. Initial cost
discovery is accounted separately. Both timing-refresh and acceptance-learning
ledgers retain bounded earned credit (`<= 5 ms`) and negative debt across idle,
while abort discards positive credit and preserves debt. Cost-model estimates
are median replay durations corrected for measured readiness stalls; exploration
budgets use raw physical time.
`flare_scheduler_execution_nanoseconds_total` and
`flare_scheduler_executions_total` expose ordinary, discovery, timing-refresh,
and acceptance-learning execution separately.

## Service accounting and publication

`commit` records resident runnable handles and generations, with token and
delivery normalizers from the applicable measured catalog. Requests admitted
after dispatch and requests waiting for external restoration are outside that
interval's participant set. A cancelled handle cannot charge a later request
reusing its slot.

`complete` validates every lane before updating graph costs, acceptance, service
prices, or committed state. Useful service comes from differences against
committed counters, never counters saved before earlier queued work completed.
Each successful frame with a positive device interval contributes one measured
interval to service history: the maximum rank-local device interval for a
queued frame, and the larger of that interval and the host wall interval from
dispatch through observed completion for an isolated frame. Unselected
participants receive zero service over that interval.
Accounting changes do not invalidate unrelated immutable plans.

Completion initially records zero deliveries. The first successful visible
publication for the same fence replaces that interval's delivery update with one
served delivery; subsequent tokens in the burst do not change the count. Stop
buffering and output parsing can postpone visible output. A publication must be
reported before processing another completion, so the correction never rewinds
through later service observations. Output age uses the actual host publication
time independently of device service accounting.

A first published burst initializes a missing delivery history to one delivery
over its measured frame duration. Token and delivery prices are stored in
physical service units. Phase transitions, acceptance updates, and timing
normalizer changes preserve those prices until actual service changes them.

## Planning and the execution queue

```rust
fn advance_to(&mut self, now_ns: u64) -> Result<()>;
fn plan(&self) -> Option<ScheduledPlan>;
fn commit(&mut self, plan: &ScheduledPlan, fence: Fence) -> Result<()>;
fn complete(&mut self, fence: Fence, records: &[CompletionRecord],
            timing: ExecutionTiming) -> Result<Vec<GeneratedToken>>;
fn published_output(&mut self, handle: RequestHandle, fence: Fence) -> Result<()>;
```

A speculative program with D > 0 whose target rows the device allocates must
complete through `complete_packed_round`, which also takes its confidence
sidecar. The `complete_with_survival` and `complete_packed_round_with_survival`
variants add the `completion_speculative_survival` rows.

A plan freezes physical shape, logical lane work, request epochs, estimated
execution duration, and selection score. Commit checks ownership, epochs,
resource availability, and feedback dependencies without rerunning selection.
Cancellation stops further selection immediately; pages and state slots remain
owned through their last submitted fence.

The transport has two frame slots. Ordinary decode, complete speculative
generation, and consecutive nonterminal `PREFILL` chunks may occupy both when
they neither reach prompt completion or a conditioned-window limit nor arm or
land on a checkpoint cut, and only when no active age-priced decoding, resume,
or terminal-cleanup stream exists so active decoders re-compete with actual
completion feedback after every prefill chunk. Terminal prefill (`TERMINAL_PREFILL`), scored prefill,
mixed execution, resume, vision, and state operations drain the window. Unknown
or stale costs, grammar, copy-only proposals, host-fed pending tokens or
committed cursors, history inputs, and phase transitions also require completion
feedback. Dependency checks apply to the actual selected program. A finishing
prefill exposes its decoder and checkpoint operation only after completion.

Checkpoint retention uses the exact token endpoints supplied by the native
frontend under the anchor-budgeting and shared request-local allowance rules in
[exact endpoint capture](core-design.md#exact-endpoint-capture): zero snapshot
capacity disables cuts; when `scheduler_checkpoint_extra_work_fraction > 0`
(defaulting to 0.05), an interior message boundary is retained without charging
its split if the generation prompt opens a reasoning block
(`output.content.start == OutputStart::Reasoning`, so stripped reasoning tags
do not invalidate multi-turn prefix reuse), and otherwise is retained only when
its predicted prefill split fits that allowance (charging the split while
leaving the anchor snapshot copy uncharged); earlier messages plus a distinct
prompt end compete within that same allowance.
Prefill predictions use measured costs, including stale
estimates retained for dispatch ranking. Pricing skips unmeasured capacities
that consume no additional tokens over a smaller capacity, and unmeasured
capacities other than the chunk's pricing capacity: the smallest catalog
capacity covering the tokens remaining before the chunk's limit, falling back
to the largest catalog capacity when none does. Pure prefill dispatch follows
the natural-fit exploration limits in [Duration estimates](#duration-estimates),
and an atomic span can make the natural fit smaller than the pricing capacity.
An unmeasured pricing capacity that consumes additional tokens leaves the
prefill cost unknown, applying the unknown-cost anchor and extra-cut rules in
[exact endpoint capture](core-design.md#exact-endpoint-capture). Both prefill
and snapshot-copy predictions retain measured costs after expiry (using the
smallest measured snapshot batch until the smallest declared batch is observed,
and resetting the rolling window on the next execution). Unknown prefill costs
or unmeasured snapshot-copy costs disable prefill extras while preserving the
selected anchor; when the fraction is positive and no snapshot-copy cost has
been measured yet, terminal capture allows at most one in-flight discovery
capture (priced at zero) so requests whose anchor is already cached can observe
the snapshot cost. Productive
completed decode earns the same fraction of measured time for a distinct
terminal capture. There is no fixed capture count or concurrency-based snapshot
share.

An extra prefill cut is selected only with an obtainable snapshot destination.
If its work allowance is exceeded by the time prefill completes, its copy can be
skipped after the split has already executed. A row guarded for the later anchor
protects it from earlier
optional captures; mandatory execution
may revoke an unused guard. Armed destinations and in-flight copies retain their
rows through GPU completion and cancellation. The alias-aware global allocator
orders probationary (un-reused) victims ahead of reuse-protected victims and
uses demand recency, checkpoint role, and endpoint length within each tier
(with continuation inheritance and sticky turnover demotion specified in
[checkpoint lifetime](core-design.md#branching-and-lifetime)); optional
`Endpoint` captures additionally bound cumulative
age-discounted protected victim cost (`leaf_tokens / (1 + age)` for
higher-role/root leaves and role-destroying compactions) by their marginal token
gain beyond their resident parent, while leaving role-preserving single-child
compactions and older non-root `Endpoint` leaves eligible at zero protected
cost. Early finish under page pressure may
reclaim storage directly for the decoder state. See
[complete-state checkpoint ownership](core-design.md#exact-endpoint-capture)
for publication, preemption accounting, and retention rules.

Feedback-dependent candidates remain visible while ordinary work is queued.
Selection uses projected prices and ages at the queue's expected end. When the
final winner requires an empty window, the scheduler submits nothing until
queued work drains, then replans. Lower-value queueable work cannot displace that
winner merely because it is immediately submit-ready. This gate also applies to
discovery and probe selections.

There is no millisecond cap on either a frame or the sum of queued frames.
Expected finish times provide the planning start time of an appended frame. An
overrun suspends further queueing until completion supplies feedback; it does
not make that graph ineligible in later decisions.

At submission, the scheduler freezes each queued generation program's expected
token and delivery service. Selection projects that service into copies of
request prices at the queue's expected end. A request with a queued expected
delivery has projected age measured from that expected delivery, rather than
from its preceding observed publication. Observed service history changes only
from validated completions, and visible output age resets only when output is
actually published. Projection never publishes tokens or commits sampled state.

A queued speculative lane can advance by at most `min(lane ceiling, P)` tokens.
Output limits and continuation positions account for that bound. Page reservations
cover the full execution ceiling and declared draft storage, and stay
pinned through the lane's last submitted fence.

## Policy preferences

`PolicyConfig` can be supplied before admission through `configure_policy`.
Defaults specify these preferences:

| Field | Default | Meaning |
|---|---:|---|
| `output_token_value` | 64 | Prompt-value units per output token |
| `token_fairness` | 16 | Token-rate log-utility coefficient, value/ms |
| `delivery_fairness` | 4 | Delivery-rate log-utility coefficient, value/ms |
| `decode_age_price` | 0.1 | Linear output-age cost coefficient, value/ms² |
| `terminal_value` | 256 | Value per terminal retirement, in prompt-token units |
| `terminal_age_price` | 1 | Linear terminal-wait cost coefficient, value/ms² |
| `adaptation_ms` | 100 | Service-price adaptation time |
| `estimate_ttl_ns` | 30,000,000,000 | Timing freshness interval |
| `adaptive_verification_alpha` | 1 | Exponent on prefix-survival estimates in speculative selection scores |
| `coalescing_horizon_tokens` | 64 | Output-token horizon for decode-batch coalescing bonus on queued prefills |

These weights express a throughput/cadence tradeoff. They are not graph timing
measurements or latency guarantees. Setting fairness or age coefficients to zero
removes the corresponding preference; intrinsic throughput alone does not ensure
starvation freedom. `flare run` defaults to `--scheduler-policy balanced`,
which uses these coefficients. `--scheduler-policy throughput` retains token
fairness and output-token value while setting delivery fairness and decode-age
price to zero. It favors token throughput and can select longer output bursts.
It changes scheduling preferences without changing captured capacities or
sampling policy. `--scheduler-terminal-value` and `--scheduler-terminal-age-price`
override the terminal coefficients after preset selection. Values must be finite
and nonnegative; zero disables the corresponding preference. Disabling both
removes terminal service value under throughput policy. These coefficients are
preferences, not latency bounds. `--mtp-adaptive-verification-alpha` sets
`adaptive_verification_alpha`; it must be finite and greater than zero, and
[the CLI design](cli-design.md) describes its effect.

## Mixed execution contract

A mixed graph declares `batch_capacity` total physical request rows,
`token_capacity` decode verification positions per row, and `prefill_capacity`
prompt tokens. The batch capacity is an integer from 2 through `request_slots`
(at most 64), enumerated from the loaded core metadata; decode
width is 1 through the core's completion token capacity, which is eight when
the core declares none; prompt capacity is positive and aligned to 64. Other graph
families set `prefill_capacity` to zero. Core selection retains the explicit
`speculation_enabled` variant matching the loaded decode mode, including width
one with draft-state maintenance enabled. Fixed-width limits apply to mixed and
separate speculative graphs alike.

At most one active row performs prefill. `prefill_row`, an `int32[1]` input,
identifies its index in the dense active lane list; -1 means no prompt row.
`ScheduledStep::mixed` carries that role and the selected decode mode. Every row
has a logical query length. Packed token offsets are prefix sums of those
lengths, independent of physical slot IDs. Prompt tokens, positions, and image
metadata are uploaded at the prompt row's packed offset; decoder pending tokens
and proposals follow the model's captured input contract. Inactive rows and
unused token capacity must perform no state mutation. The maximum packed extent
is `prefill_capacity + (batch_capacity - 1) * token_capacity`; prompt capacity
is at least decode width, so a decode-only population also fits.

For each shape, selection compares the best decode-only cohort with the best
prompt row plus the highest-value decoders fitting the remaining row capacity.
A prompt-only population is legal. Every comparison uses the same useful value
per full graph duration; padding earns no value. Duration estimates are keyed
by graph kind, physical batch, decode width, and prompt capacity. Mixed shapes
also participate in service-rate references and prerequisite lookahead. For a
prerequisite followed by mixed inference, the prompt can be absent, already
ready, or enabled by the prerequisite. Each case leaves an exact two-stage
capacity problem for the decode and terminal rows.

Completion validates and updates each row by its phase. A prompt row commits
its full scheduled prompt extent and can publish one first output token; a
speculative row commits the accepted prefix. Prompt checkpoints, acceptance
learning, publication prices, cancellation generations, and fenced page
retirement follow the same contracts as in separate graphs. Mixed submissions require completion
feedback before another graph is queued. State-row reservation covers the
maximum verification width across separate and mixed catalogs.

A captured mixed forward must share the packed target execution across phases
and include proposals, accepted-state commit, output projection, collectives,
and sampling. Width one uses decode attention and direct updates while retaining
the draft context required by its selected mode. Recurrent-state rollback and
prompt absorption belong in the prepared model implementation. Helios executes
only supplied captures; it does not synthesize a mixed graph from serial prefills
and decodes.

Qwen shares target projections, hyperconnections, expert execution, and the
vocabulary projection across packed prompt and verification tokens. QSA consumes
per-row phase metadata. GDN and PLE gather their projected operands into fixed
prompt and decode workspaces for phase-specific convolution and recurrent-state
updates, then return the results to the packed target layout. Prompt consumption,
accepted verification prefixes, and draft-context absorption retain separate
state updates. Completion publication combines their disjoint physical slots.
Prompt image features use the prompt's packed offset. Workspaces are shared
across serial graph variants and allocated before capture.

Qwen allocates sampling, target-distribution, proposal, verification, and MTP
feedback buffers at the largest prepared capacity. Each variant binds contiguous
views of those typed buffers before compilation. Sequential proposal positions
reuse one workspace after copying their probabilities into the round's draft
probability buffer. Target probabilities, saved draft probabilities, verification
operands, and prompt residuals remain disjoint while simultaneously live. MTP
feedback rows and raw-cache backups are shared across serialized calls. Persistent
request state and overlapping b12x operations retain separate storage.

`ignition/components/capacity.py::mixed_shapes` bounds the joint catalog before
tuning and compilation when `--mixed-prefill` is enabled. Each batch bucket of at
least two rows has every prompt bucket at verification width one and one prompt
bucket for each wider width within the target-token envelope.
The latter bucket minimizes `max(P / P_min, P_max / P)`, balancing the worst
multiplicative distance to short and long prompt chunks; ties choose the smaller
bucket. The prompt bucket limits the prompt/depth combinations; the target-token
envelope limits the batch/depth combinations. Graph durations measured by Helios determine which
captured alternatives execute.

For each mixed batch bucket, speculative capture adds every prompt bucket at
width one and one graph per eligible wider width. Ordinary execution adds every
prompt bucket at width one without draft-state updates. Qwen concurrency four,
4096-token chunks, five draft tokens, and the default token capacity six add 22
speculative and 20 ordinary mixed graphs. Adaptive
speculative width one preserves draft state; loading with zero drafts selects
the ordinary catalog. Planning reports the same catalog used by preparation and
includes its maximum packed token extent in capture headroom.

## Verification

`helios/src/scheduler/policy_tests.rs` exercises the production selector with
measured synthetic catalogs: one, two, and sixteen long prefills; fitting and
padded tails; high- and low-acceptance speculation; heterogeneous cohorts;
padded batch capacities; long decode pairs; prefill/decode contention; graph
expiry and recovery; and output gaps. Mixed tests compare every legal cohort
against exhaustive useful-work/time enumeration, exercise fitting prompt tails,
ordinary and speculative decode rows, malformed completions, independent shape
expiry, and concurrent prompt/decode workloads. Native input tests check packed
prompt offsets, one query-length upload, row sampling masks, and role validation.
Scheduler lifecycle tests separately
exercise prescribed cache and resource transitions without assuming those
operations always outrank another runnable request. Run the scheduler and
runtime phase tests without a GPU:

```sh
cargo test --manifest-path helios/Cargo.toml --features server --lib scheduler::
cargo test --manifest-path helios/Cargo.toml --features server --lib \
  server::runtime::phase_tests::
```

Five- and sixteen-request startup traces cover zero, three, and seven accepted
drafts, with both untrained and preseeded acceptance histories. On the measured
synthetic catalog, each 64-token prompt must deliver its first output within
100 ms, subsequent gaps stay below 150 ms, and another hundred rounds give every
stream progress with a spread of at most one eight-token burst. A separate test
varies snapshot cost to check that enabling a shared decode batch wins only
when the complete sequence has sufficient value per time.

The runtime phase tests cover actual worker completion, publication, stop
buffering, and input packing. `tests/server/test_scheduler.py` exercises an idle
native HTTP service with four request slots and a 4096-token prefill capacity.
It checks complete responses for concurrent long prompts, two and four decode
streams, a long prompt arriving during decode, short/long prompt contention,
and cancellation followed by slot reuse. Run it for ordinary, fixed-width, and
adaptive speculative execution:

```sh
FLARE_RUN_CUDA_TESTS=1 FLARE_SCHEDULER_TEST_URL=http://127.0.0.1:18131 \
  .venv/bin/python -m pytest -q -s tests/server/test_scheduler.py
```

The HTTP tests print actual prompt/output token counts, client SSE arrival
gaps, and server graph-counter deltas. SSE arrival gaps are not GPU execution
times or per-token latencies. Mixed capture correctness requires cores that
contain mixed model forwards. Synthetic scheduler traces do not establish GPU
throughput.
