# Hub-and-Spoke Disaggregated Execution

This document describes Flare's heterogeneous hub-and-spoke disaggregated execution model (`TOPOLOGY_HUB_SPOKE`) and its cohort-aware preparation, autotuning, and RoCEnante ABI-16 transport layers.

## Core v2 Protobuf Additions

All additions in `helios/proto/runtime_core.proto` and `helios/proto/core.proto` are additive proto3 fields keeping envelope version `2`. Unset legacy fields default to homogeneous symmetric execution, and unknown enum values fail closed:

- `ClusterTopology`: `TOPOLOGY_SYMMETRIC = 0`, `TOPOLOGY_HUB_SPOKE = 1`
- `RankRole`: `RANK_ROLE_SYMMETRIC = 0`, `RANK_ROLE_COORDINATOR = 1`, `RANK_ROLE_COMPUTE_PEER = 2`
- `Cluster`: `topology`, `peer_group_size`, `rank_roles`
- `BundleIndex`: `role`
- `RankArchitecture` and `DeploymentBody.rank_architectures`
- `RankBody`: `role` (alongside existing `architecture`)
- `Engram`: `owner_ranks` (explicit per-rank table ownership mask)

The runtime tracks three distinct quantities rather than collapsing them into one world size:

1. `physical_world`: total ranks in the cluster (for example, `3` for one coordinator plus two compute peers).
2. `model_tp`: coordinator tensor-parallel width (for example, `1`).
3. `expert_tp`: compute-peer partition width (`peer_group_size`, for example, `2`).

## Cohort-Aware Preparation and Autotuning

`ignition/preparation/tuning_cohorts.py` partitions ranks into homogeneous `TuningCohort` groups using `CollectivePreparation.register_group`:

- **Coordinator cohort** (for example, `(0,)`): maintains its own cache identity, scratch reservation, and kernel job list.
- **Compute-peer cohort** (for example, `(1, 2)`): shares candidate sharding across identical peer architectures and keeps cache reconciliation cohort-local.
- **Cross-cohort collective group** (all ranks): runs matched collective timing races (`comm.roce_hub_spoke`) in lockstep regardless of per-rank `_integrated` flags.

Transport launch knobs (`copy_threads`, `copy_blocks`, `rail_mode`, `poll_backoff_ns`, `transfer_path`) are expressed as native `b12x` `TuningContract` / `CollectiveBucket` search spaces controlled by `--autotune-effort off|default|audit`.

## RoCEnante ABI-16 Star Transport

When configured with `Shape::Star`:

- Only coordinator↔peer queue pairs are created (no peer↔peer QPs or credits).
- Explicit per-peer buffer offsets (`CTRL16_PEER_OFFSET`, `CTRL16_PEER_NBYTES`, `CTRL16_HUB_RANK`) prevent asymmetric boundary aliasing.
- Zero-byte peer operations complete via inline sequence advancement without stalling other peers.
- All-rail `acquire` waits precede striped payload reads.
- Linux `x86_64` RoCE support is enabled by default alongside `aarch64`.

## Governance Note

Per `docs/core-principles.md` §3, introducing a new captured-graph operation family or changing an existing captured-graph operation contract requires prior explicit approval from project owner Luke Alonso.
