# Hub-and-Spoke Disaggregated Execution

This document describes Flare's heterogeneous hub-and-spoke disaggregated execution model (`TOPOLOGY_HUB_SPOKE`) and its cohort-aware preparation, autotuning, and RoCEnante ABI-16 transport layers.

> **Implementation status:** Schema, deployment validation, cohort preparation, Star QP/MR isolation, and proxy-side peer-layout/credit/abort primitives are implemented and CPU-tested. The ABI-16 captured-graph GPU kernel op family (64-byte header producer, mapped-memory copy, zero-live echo, and receiving-side all-rail acquire barrier) is **designed, not implemented** pending prior explicit written approval from project owner Luke Alonso (`docs/core-principles.md` §3). Live multi-GPU qualification across mixed architectures has not yet been run.

## Core v2 Protobuf Additions

All additions in `helios/proto/runtime_core.proto` and `helios/proto/core.proto` are additive proto3 fields keeping envelope version `2`. Unset legacy fields default to homogeneous symmetric execution, and unknown enum values fail closed:

- `ClusterTopology`: `TOPOLOGY_UNSPECIFIED = 0`, `TOPOLOGY_TENSOR_PARALLEL = 1`, `TOPOLOGY_HUB_SPOKE = 2`
- `RankRole`: `RANK_ROLE_UNSPECIFIED = 0`, `RANK_ROLE_COORDINATOR = 1`, `RANK_ROLE_COMPUTE_PEER = 2`
- `Cluster`: `topology`, `peer_group_size`, `rank_roles`
- `BundleIndex`: `role`
- `RankArchitecture` and `DeploymentBody.rank_architectures`
- `RankBody`: `role` (alongside existing `architecture`)
- `Engram`: `owner_ranks` (explicit per-rank table ownership mask)

The runtime tracks three distinct quantities rather than collapsing them into one world size:

1. `physical_world`: total ranks in the cluster (for example, `3` for one coordinator plus two compute peers).
2. `model_tp`: coordinator tensor-parallel width (`tensor_parallel = 1` or `0`).
3. `expert_tp`: compute-peer partition width (`peer_group_size`, for example, `2`).

## Cohort-Aware Preparation and Autotuning

`ignition/preparation/tuning_cohorts.py` partitions ranks into homogeneous `TuningCohort` groups using `CollectivePreparation`:

- **Coordinator cohort** (for example, `(0,)`): maintains its own cache identity, scratch reservation, and kernel job list.
- **Compute-peer cohort** (for example, `(1, 2)`): shares candidate sharding across identical peer architectures using physical rank identities (`rank in active_cohort.ranks`) and keeps subgroup progress buffers, reconciliation, and cancellation votes cohort-local.
- **Cross-cohort collective group** (all ranks): runs matched collective timing races (`comm.roce_hub_spoke`, schema version `23`) in lockstep regardless of per-rank `_integrated` flags or `autotune_effort=off`.

`comm.roce` and `comm.roce_hub_spoke` both declare `query_schema_version = 23` and `config_schema_version = 23`, include peer host identities, `traffic_class`, and `link_speed_gbps` in cache/bucket keys, and exclude unimplemented runtime knobs until bound to executable kernel arguments.

## RoCEnante ABI-16 Star Transport

When configured with `Shape::Star`:

- **Implemented & CPU-tested:** Only coordinator↔peer queue pairs are created (no peer↔peer QPs allocated); the remote-writable credit MR is restricted strictly to the credit array (`0x1500..0x1600`), excluding all local `CTRL16_*` descriptors (`CTRL16_PEER_OFFSET = 0x1600`, `CTRL16_PEER_NBYTES = 0x1700`, `CTRL16_HUB_RANK = 0x1780`, `CTRL16_PROXY_ABORT = 0x1788`); explicit per-peer `PeerLayout` validates remote receive/flag/credit offsets against destination registrations; two-slot credit checks protect slot `s` before `s+2` reuse; and an active-step 500 ms no-progress watchdog writes sticky `CTRL16_PROXY_ABORT` before teardown.
- **Designed, not implemented:** Captured-graph GPU producer/consumer kernels for ABI-16 hub-spoke scatter/gather, dual-rail receiving-side hardware acquire barriers, and live multi-host GPU verification.

## Governance Note

Per `docs/core-principles.md` §3, introducing a new captured-graph operation family or changing an existing captured-graph operation contract requires prior explicit approval from project owner Luke Alonso.
