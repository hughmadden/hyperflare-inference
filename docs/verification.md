# Choose verification for Flare changes

Choose the smallest check that directly exercises the property at risk. Formal verification complements ordinary tests and real GPU execution; none substitutes for another.

## Select the check

| Property or change | Primary check | Example |
|---|---|---|
| Observable behavior, regression, feature integration, or rejection semantics | Ordinary Rust or Python tests | A stale completion returns an error without mutating another request. |
| Sequential Rust invariant over an input domain | Kani proof harness calling production code | Completion counts cannot produce an invalid slice; state-view extent arithmetic cannot overflow. |
| Safety depends on event ordering across actors or lifecycle transitions | TLA+ model checked with TLC + Rust trace conformance | Cancellation cannot free storage while a later frame or peer rank still references it. |
| CUDA ordering, captured state, inactive rows, allocation stability, or lifetimes | Real execution tests on assigned GPUs | A delayed copy cannot permit pinned-frame reuse; rollback preserves complete continuation state. |
| Latency, throughput, or memory cost | Target benchmark or live trace on exported core (`flare run`) | A scheduling change improves exported-core serving under the required workload. |
| Test sensitivity to plausible implementation faults | Mutation testing (`cargo-mutants` or `check.py --mutations`) | Changing an all-rank completion gate fails a relevant test. |

Add Kani when universal sequential inputs leave material gaps beyond examples; add TLA+ when ordering, ownership, or protocol state is central. Do not add tests that merely restate source text or duplicate assertions. Pure documentation edits require inspection and applicable existing checks only.

## Ordinary tests

Exercise the real production entry point and assert results, state preservation, resource ownership, and exact error classifications on rejection or cancellation. Keep generated test sequences bounded and deterministic, and state covered domains explicitly—mocks cannot prove the behavior they replace.

For tensor-parallel dispatch and transport coordinators (`helios/src/execution/{threaded,parallel,roce}*`), never use non-blocking closures as stand-ins for rank-zero CUDA submission. Couple rank-zero local submission and peer commit handlers through a blocking cross-rank `Barrier` so launching before publishing peer `Commit` deadlocks or fails immediately on CPU.

## Kani for sequential Rust properties

Place harnesses behind `#[cfg(kani)]` beside the production module and call the actual production function with `kani::any()`, real preconditions (`kani::assume()`), and independent postconditions (for example, `u128`/`i128` arithmetic oracles). Retain unwinding, undefined-function, overflow, and memory-safety checks; insufficient unwind bounds or solver failures are incomplete checks, never passes. Never constrain inputs merely to hide a counterexample.

Verify positive/reachability cases alongside rejection properties so an always-rejecting validator cannot pass. State exact covered domains and distinguish fixture construction/destruction from the borrowed function proved. Kani does not prove concurrency, CUDA behavior, or external systems. Pinned release, covered modules, and commands live in [verification/helios-lifecycle/README.md](../verification/helios-lifecycle/README.md#sequential-rust-proofs).

## TLA+ for lifecycle states and ordering

Derive actions from actual ownership, message, enqueue, completion, and retirement boundaries: serialized scheduler methods can be one action, but sequential peer sends are not one atomic broadcast, and publishing peer `Commit` must remain distinct from rank-zero local CUDA launch. Model partial failure and outstanding work after cancellation or poison.

State safety invariants independently of transitions; check liveness only with explicit fairness assumptions. Stop allocation at finite bounds without inventing identity wraparound. When a model yields a counterexample, replay it against actual Rust before revising a model error; preserve valid failing properties.

A TLC pass verifies only the bounded abstract specification. Connect it via Rust conformance tests calling production coordinator entry points (not only atomic/channel primitives) and checking observed edges against the specification's transition relation. Unbounded theorems or full refinement require proof beyond finite trace checking. Tooling, models, and commands live in [verification/helios-lifecycle/README.md](../verification/helios-lifecycle/README.md), [verification/selene-gdsf/README.md](../verification/selene-gdsf/README.md), and [helios-lifecycle/SKILL.md](../.agents/skills/helios-lifecycle/SKILL.md).

## Mutation testing

Prefer `cargo-mutants` scoped to affected functions and tests before wider runs. Distinguish caught, surviving, unviable (compile-error), and timed-out mutations; inspect survivors for equivalence rather than assuming missing tests. Use temporary scratch faults only when tool operators cannot express a guard (such as `.all` -> `.any`), require behavioral failure, restore source, and rerun. Pinned version and commands live in [verification/helios-lifecycle/README.md](../verification/helios-lifecycle/README.md#mutation-coverage-with-cargo-mutants).

## Maintain checks with code

Update affected tests, harnesses, model actions, bounds, and projections whenever covered Rust behavior or supported runtime geometries change. Never weaken a check to pass. Disclose unrun hardware cases and unsupported tooling honestly.
