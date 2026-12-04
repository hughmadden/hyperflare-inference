# Prepared execution manifest

Execution ABI `6` describes graph execution and transport over one existing CUDA
context. A resource owner retains the context, graphs and allocations through
shutdown. `NativeResources` reconstructs these resources from a runtime core written
by Ignition before native serving starts. The model recipe defines the numerical behavior of each executable.

The Python representation is a dictionary with these fields:

```python
{
    "abi_version": 6,
    "context": int,                 # Existing CUcontext handle.
    "device": int,                  # Visible device ordinal.
    "max_active": int,              # 1 through 64.
    "completion_token_capacity": int, # Optional; zero or omitted resolves to eight.
    "input_frame_bytes": int,       # Positive, multiple of 8.
    "engram": EmbeddingBinding,     # Optional embedding-table binding; None or omitted without tables.
    "buffers": [
        {
            "name": str,
            "address": int,
            "nbytes": int,
            "dtype": str,
            "shape": [int, ...],
            "strides": [int, ...],  # Element strides; contiguous row-major.
        },
    ],
    "graphs": [
        {
            "name": str,
            "kind": str,
            "sampling_mode": str,   # general.
            "handle": int,          # Instantiated CUgraphExec handle.
            "batch_capacity": int,
            "token_capacity": int,  # W, including the pending token.
            "draft_tokens": int,    # Captured proposal depth D; read only for speculative graphs.
            "packed_token_capacity": int,  # P, explicit for speculative graphs; otherwise zero or omitted.
            "prefill_capacity": int,  # Prompt capacity of a mixed graph, otherwise zero.
            "confidence_width": int,  # Produced confidence prefixes, otherwise zero.
            "estimated_duration_ns": int,  # Zero denotes an indeterminate duration.
            "input_bindings": [
                {
                    "buffer_name": str,
                    "host_offset": int,
                    "nbytes": int,  # Entire named buffer extent.
                },
            ],
            "tuned_bindings": [
                {"buffer": str, "tuning_graph": str},
            ],
        },
    ],
    "tuning_graphs": [
        {
            "name": str,
            "handle": int,
            "outputs": [str, ...],
            "status_buffer": str,
        },
    ],
}
```

## Startup tuning bindings

A tuned binding names a persistent device buffer and the captured tuning graph
that produces it. The consumer reads the same storage directly. A producer can
write multiple outputs, and several consumers can share an output. Each output
has exactly one producer and cannot also receive request uploads or overlap
mutable request or cache state. Tuning graphs are self-contained and have no
request geometry, frame bindings, or request completion records.

The executor runs each referenced producer once after all ranks and transports
are ready, before dependent execution. All ranks agree on the producer order and
binding schema. Each producer has a separate contiguous `int32[1]` status buffer:
the executor initializes it to -1, and the graph writes 0 after successfully
publishing its outputs. A nonzero terminal status fails startup. CUDA failures
and deadlines retain the normal coordinated drain requirements.

Tuning graphs implement measurement and selection. Native execution treats their
outputs as opaque values; it neither interprets kernel protocols nor searches
configurations. Outputs remain fixed during serving. Core graph selection
retains referenced producers and their executable resources and removes unused
producers. Tuning storage remains owned through execution drain.

## Persistent worker graphs

An execution catalog may optionally declare `Execution.persistent_workers`
(repeated Protobuf message `PersistentWorker`, field 8) to run a dedicated
graph concurrently with serving graphs on a spatially partitioned CUDA Green
Context. Helios currently supports at most one persistent worker entry on
single-rank cores; cores declaring more than one entry, multi-rank cores, and
multi-host cluster cores declaring a persistent worker fail validation before
execution. Each `PersistentWorker` carries:

- `worker_sm_count`: positive streaming-multiprocessor count requested for the
  worker partition; `cuDevSmResourceSplit` rounds the worker group up to the
  device's co-scheduled SM alignment and assigns all remaining co-scheduled SMs
  to an explicit structured compute group.
- `graph`: name of a dedicated prepared graph in the rank bundle, disjoint from
  all serving graphs and startup tuning graphs.
- `stop_flag`: a `Reference` (`allocation` and `offset`) naming a
  4-byte-aligned, in-bounds 32-bit word inside a fixed `Memory::MappedHost`
  allocation.
- `metrics` and `metrics_count` (optional): when `metrics_count` is positive,
  `metrics` must be a `Reference` (`allocation` and `offset`) naming an
  8-byte-aligned, in-bounds range of `metrics_count * 8` bytes inside a fixed
  `Memory::MappedHost` allocation. When `metrics_count` is zero, `metrics` must
  be absent. Helios reads these 64-bit counters atomically from host memory
  without GPU synchronization and drains active telemetry readers before
  unmapping allocations during teardown.

`NativeResources` retains the device's primary CUDA context, partitions SMs
through `cuDevSmResourceSplit` into explicit structured worker and compute
green contexts (preserving co-scheduled SM alignment on the compute partition),
applies the core's recorded CUDA context limits and cache configuration to the
primary context and both green contexts, and loads all modules and instantiates
and uploads every graph executable under its partition's green context and
non-blocking stream (clamping cooperative launch grids to that partition's SM
count) before the persistent worker starts. Serving and copy streams open on
the compute green context obtained through `cuCtxFromGreenCtx`, while the
worker graph launches once on a dedicated non-blocking stream created inside
the worker green context after startup tuning finishes
(`GraphExecutor::finish_startup` or `NativeResources::start_persistent_worker`).
Launch is idempotent and zeroes the stop flag with release semantics before
invoking `cuGraphLaunch`.

During shutdown, `GraphExecutor::close` drains the compute and copy streams
first, then signals `1u32` (release) to the stop flag and polls `cuStreamQuery`
on the worker stream against a bounded timeout with CUDA context save/restore
before releasing pinned host buffers (`cuMemFreeHost`) and execution streams.
If the worker stream does not complete within the drain timeout or reports a
CUDA driver error, shutdown returns `ExecutionError::Drain` and marks the
worker `WorkerState::FailedDrain`. Resource teardown stops any still-running
worker, synchronizes the primary context, destroys worker and compute streams
only after context synchronization succeeds, destroys executables, modules, and
mappings, and destroys both green contexts before releasing virtual-address
reservations and the primary context. A failed worker drain follows the
standard failed-drain invariant: the driver and GPU resources remain retained
until process exit.

Ignition declares persistent workers through `PersistentWorker` entries on
`PreparedExecution` (and `PreparedModel`), exporting each `stop_flag` as an
allocation-relative `Reference` inside a fixed `Memory::MappedHost` allocation
and retaining both the `stop_flag` allocation and any non-numeric
descriptor-referenced `Memory::MappedHost` allocations during reachability
pruning. In-process Python execution (`GraphExecutor`,
`serve_tensor_parallel_rank`, and `Server`) rejects persistent-worker manifests
explicitly; persistent workers run only through exported cores served by
`flare run`.

## Asynchronous extent transfers

An execution catalog may optionally declare `Execution.async_transfers`
(repeated Protobuf message `AsyncTransfer`, field 9) alongside one or more
runtime-sized `Capacity::DEVICE_POOL` allocations and authenticated
`RankBody.external_extents` tables (repeated `ExternalExtentTable`, field 18 of
`RankBody`). Each `AsyncTransfer` channel connects a model's captured CUDA
graphs to a stateless, domain-agnostic host transfer worker that copies
4 KiB-aligned read-only extents from core storage (`O_DIRECT` + `io_uring` on
Linux, `pread` elsewhere) through an optional runtime-sized pinned host byte
pool (`HOST_POOL`) and a dedicated non-blocking CUDA Copy Engine stream into a
`Capacity::DEVICE_POOL` device byte pool (`DEVICE_POOL`).

Each `AsyncTransfer` entry declares:

- `name`: unique nonempty channel name on the rank.
- `device_pool`: name of a fixed-VA `Capacity::DEVICE_POOL` allocation on the
  rank, sized at startup from free VRAM and `--pool-vram-memory`.
- `control` and `control_bytes`: 64-byte-aligned `Reference` inside a fixed
  `Memory::MappedHost` allocation holding a 256-byte `ControlHeader` (four
  cache lines: startup geometry, producer doorbells `cmd_tail`/`active_epoch`,
  consumer progress `cmd_head`/`worker_state`/`last_error`, and lock-free
  telemetry counters), a power-of-two ring of 64-byte `TransferCommand` slots
  (`ring_capacity` in `[16, 4096]`), and `completion_slots` 64-bit host
  completion words.
- `device_completions` (optional): 8-byte-aligned `Reference` inside a fixed
  `Memory::Device` allocation holding `completion_slots` 64-bit completion
  words written in stream order on the channel's single Copy Engine stream by
  `cuStreamWriteValue64_v2` (when device attribute
  `CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS = 122` is supported) after
  Copy Engine DMA completes, with monotonic `fetch_max` host completion mirrors
  so deferred DMA mirrors cannot regress reused completion slots.
- `max_host_pool_bytes`: optional ceiling on the channel's pinned host pool
  (`0` disables the host pool).
- `alignment`: power-of-two direct-I/O and offset alignment (`>= 4096`).

Supported command opcodes are `DISK_TO_HOST` (`1`), `HOST_TO_DEV` (`2`),
`DISK_TO_DEV` (`3`, supporting either a caller host offset or sentinel
`u64::MAX` for internal pinned bounce staging when `host_pool_bytes == 0`), and
`CANCEL_EPOCH` (`4`). Priorities `DEMAND` (`0`), `PREFETCH` (`1`), and `WARM`
(`2`) feed a preemptible host queue with bounded background I/O and DMA depth;
`CANCEL_EPOCH` and `ControlHeader.active_epoch` drop queued non-demand commands
from older epochs while preserving `DEMAND`. Caller-supplied `signal_value`
cookies occupy the lower 63 bits (`(signal_value & (1 << 63)) == 0`); bit 63
(`COMPLETION_ERROR_BIT`) is reserved for fault sentinels
(`COMPLETION_ERROR_BIT | error_code`) emitted on `IoFailure` or `CudaFailure`
instead of the requested success value. Helios waits for each channel worker to
bind its CUDA context, create its event pool, and publish
`ControlHeader.worker_state = Running` before launching
`Execution.tuning_graphs` so startup tuning kernels read populated
`device_pool_bytes` and `host_pool_bytes` from `ControlHeader` and observe a
live channel. Cores that combine `Execution.async_transfers` with graphs
containing Copy Engine `Memory::Peer` copy nodes are rejected at load time,
because in-graph demand waits cannot serialize behind `CopyEngineGate` without
deadlocking the Copy Engine. Teardown drains serving streams, cancels queued
background transfers, drains in-flight storage I/O (bounded by a kernel timespec
on `io_uring`) and the Copy Engine stream within a bounded timeout, invalidates
mapped-host control telemetry before unmapping allocations, and retains pinned
host memory, storage handles, and CUDA handles until process exit if drain is
not confirmed.

Helios implements no model-specific routing, eviction, prefetch policy, or
cache directory layout inside `AsyncTransfer`; captured graphs own all slot
mapping and policy state. In-process Python execution rejects manifests with
`async_transfers`; async transfer channels run only through exported cores
served by `flare run`.

Execution ABI numbers are descriptive metadata and do not gate loading or rank
agreement. Every engine version loads the core layouts that earlier versions
supported. The
runtime validates graph operations, buffer geometry, and storage dependencies.

## Serving graph transport

`Execution.completion_token_capacity` is a uint32 core field. An omitted or
zero value resolves to eight tokens; a positive value is the token capacity T.
All ranks use the same resolved value. Completion records have 16 metadata fields
and T token fields. Generation logprobs have T token positions, and optional
survival outputs have T−1 positions. Proposal-confidence buffers may have
one through T−1 positions and must cover each graph’s confidence width. Cores
with T=1 omit these zero-depth outputs. Graph verification widths cannot exceed T; model
and operator limits may be smaller. Continuation-state geometry is independent
of completion token capacity.

Supported dtypes are `bool`, `uint8`, `float8_e4m3fn`, `int32`, `int64`,
`float32`, `float16`, and `bfloat16`. Shapes are nonempty and every extent is positive. `nbytes` equals
the contiguous element count times dtype size. Device addresses and host
offsets are aligned to that size. Names are nonempty and unique within their
lists. Graph executable handles are nonzero and unique. Registered device
spans do not overlap; captured weights and scratch need not appear in this I/O
manifest but must remain in the resource owner.

Graph kinds are `init`, `restore`, `snapshot`, `prefill`, `terminal_prefill`,
`scored_prefill`, `decode`, `speculative`, `mixed`, `resume`, and `vision`. Decode and speculative
batch capacities are positive integers through `request_slots` (at most 64);
Helios enumerates available batch capacities directly from the manifest rather
than hardcoding a fixed bucket list. Decode has one token per lane.
A speculative graph performs complete proposal, optional confidence/allocation,
verification, and commit work. It declares B/D/W/P explicitly: request capacity,
captured proposal depth, per-request target capacity, and aggregate target rows.
W is from 1 through T, the resolved completion token capacity; P is from B
through B × W, including rectangular P = B × W.
Core decoding resolves an omitted or zero `ExecutionGraph.packed_token_capacity`
to B × W for speculative graphs, so a core without that field loads as a
rectangular catalog. `ExecutionManifest::validate` requires the resolved value.
Width-one speculative graphs have D = 0 and maintain draft context. No standalone
proposal, verification, or packed-speculative graph kind exists.
A mixed graph has a batch capacity from 2 through the request
storage capacity, W from 1 through T, and a `prefill_capacity` that is a positive
multiple of 64. It binds the `int32[1]` `prefill_row` input. Every other kind
sets `prefill_capacity` to zero.
Prefill, terminal prefill, and scored prefill have batch capacity 1. Their token capacities are 1,
16, or a positive multiple of 64. The model configuration separately requires the captured
catalog for its `prefill_chunk_size`; transport validation does not infer a
scheduling policy or substitute a missing graph.
State operations
and resume use batch capacities from 1 through `request_slots` (at most 64),
enumerated directly from the manifest. Vision batch capacity is 1, and its
token capacity is a positive patch count. The model contract's
`vision.patch_capacities` lists the captured vision capacities in increasing
order, each a multiple of `patches_per_feature`. Batch capacity can
exceed `max_active` for padding, but must not exceed its next power of two.
Request storage capacity is `max_active.next_power_of_two()`. The manifest records
capture capacity. Runtime admission may use a smaller `SchedulerLimits.max_active`,
while `SchedulerLimits.request_slots` remains the captured transport capacity.
Transport buffers retain their shapes, strides, and completion-frame extent.
Continuation storage has one null row, an execution partition sized by selected
concurrency and verification width, and a prefix-cache partition. Request-to-row
bindings address those partitions independently of transport slot indices.
A loaded manifest contains only the selected graph
variants, and scheduling chooses verification widths from those actual graphs.

The sampling mode is `general` for every graph. Requests require a positive
normal FP32 temperature and use the same stochastic sampling executable.
Unsupported mode strings reject manifest parsing before CUDA initialization.
A model contract defines the required graph capacities.

Two graph inputs are reserved and required in every serving executable's bindings:

| Buffer | Dtype | Shape | Writer |
|---|---|---|---|
| `frame_index` | int32 | `[1]` | Native executor |
| `submission_sequence` | int64 | `[1]` | Native executor |
| `completion_records` | int64 | `[2,capacity,16+T]` | Captured graph finalizer |

`completion_records` is an output and cannot appear in input bindings. Each
buffer has one fixed host offset shared across all graph bindings that name
it. Different buffers' host spans do not overlap. A command can upload any
subset of its graph's non-reserved bindings, including aligned subranges;
omitted ranges preserve resident device values. Preparation initializes all
device inputs before handoff. The native executor always uploads the reserved
frame index and positive, monotonic submission sequence. Command callers
cannot override those two values.

Generation reporting uses `logprob_requested: int32[C]` as a boolean gate,
where C is padded request capacity. Sampling graphs also bind
`logprob_token_ids: int32[C,128]` and `logprob_token_id_counts: int32[C]`.
Counts are cleared every submission: zero selects natural top-20; 1..128 selects
the uploaded ID prefix. Sampling graphs require the complete input group.
`completion_logprobs: int32[2,C,T,258]` contains a chosen pair followed by up to
128 alternative pairs, each storing a token ID and FP32 logprob bits. Reporting
uses raw target logits before sampling transforms, gated by slot epoch and
committed output positions. The host retains each pending frame's selections
and appends its chosen pair only when absent from explicit alternatives.

For a reporting frame, one pitched D2H copy transfers `TC * 4(2+2W)` bytes,
with W the larger of 20 and the frame's largest explicit count. Source pitch
follows core storage; compact pinned decoding uses the copied pitch, while
mapped-host decoding uses core pitch. Frames without reporting copy no
generation payload. Natural width-20 readback uses 168TC bytes; explicit
width 128 uses 1,032TC.
Prompt output geometry and readback are independent of generation width.
A catalog with scored prefill graphs declares `prompt_target_tokens: int32[N]`
and `prompt_logprobs: int32[2,N,43]`, where N covers every scored graph's token
capacity, and requires generation logprob storage with at least 20 alternatives. Scored
prefill graphs, and no other kind, bind `prompt_target_tokens`.

With the 258-field layout, persistent `completion_logprobs` storage occupies
2,064TC bytes per rank, each private output occupies another 2,064TC, and the
two pinned generation frames occupy 2,064TC on discrete GPUs.
`logprob_token_ids` and `logprob_token_id_counts` occupy 516C bytes per rank,
and two input staging frames hold 1,032C bytes for them before alignment. A core
whose `completion_logprobs` last extent is 42 (a chosen pair and 20
alternatives, without explicit ID inputs) uses 336TC bytes for each of those
three output figures and has neither ID input. Allocator rounding and the
resulting KV capacity are properties of the complete core.

Each submission uploads 4C count bytes per rank with one upload descriptor,
whether or not it carries explicit IDs. Explicit prefixes upload a further
`4ΣN` bytes. The remote TP wire format carries `4C+24` bytes per peer for
counts, plus `4ΣN` payload bytes and 24 bytes per uploaded prefix per peer.
Same-process rank threads share uploads instead of using that wire format.
Natural finishing performs one count load and branch in addition to candidate
selection and normalization. Equal readback bytes do not imply equal total work
or efficiency.

An optional `readiness_timestamps` output has dtype int64 and contiguous shape
`[2,3*N]`, with `1 <= N <= 64`. Each frame holds one triple per embedding table:
GPU timestamps before its external readiness wait, after readiness, and after a
prepared all-rank reduction. Table indices follow the embedding catalog. Every
graph consuming embedding tables writes all triples for its selected frame.
Other graphs leave them untouched. The executor retains each frame's readback
through its transfer fence. For a core without this output, cost estimation uses
raw replay intervals.

Across ranks, the estimator takes the minimum readiness-through-reduction span
and the minimum reduction-only span separately for each table. Their difference
estimates delivery delay exposed after the last rank arrives, retaining the
reduction's own cost. This uses local durations and requires no cross-device
clock alignment. Differences between ranks' reduction completion instants remain
measurement error. The reported CUDA intervals and service charges retain all
elapsed time.

Each completion lane begins with eight signed 64-bit fields in this order:

1. Positive request generation, bounded by `INT64_MAX`.
2. Submission sequence.
3. Consumed-token count.
4. Generated-token count.
5. Sampled token ID, or `-1` when no token was sampled.
6. Status: `0` inactive, `1` running, `2` finished, `3` error.
7. Error code, `0` on success.
8. Reserved, `0`.

The (16+T)-field completion record includes these zero-based indices:

| Index | Meaning |
|---|---|
| 8 | Emitted token count, 0 through verification width |
| 9 | Offered draft count, 0 through width minus one |
| 10 | Accepted drafts within the emitted prefix |
| 11 | Bitmask of offered drafts supplied by copying; bit zero is the first draft |
| 12 | Reserved field; every prepared model contract requires `-1` |
| 13 | Committed draft-cache length, `max(consumed_tokens-lag_tokens,0)` for the declared completion cursor; `-1` without a draft cache |
| 14 | Reserved, `0` |
| 15 | Verification width, an integer from 1 through T |
| 16 through 15+T | Emitted token IDs in order, with unused entries `-1` |

Copy-source masks use the low 63 bits of the signed field and therefore describe
at most 63 copied drafts. This bound does not limit learned proposal depth.

The scalar token in field 4 equals the last vector token, or `-1` for an empty
vector. Accepted drafts number either `emitted_count-1` or `emitted_count`;
the latter occurs when EOS or the output budget clips inside the accepted draft
prefix. It never exceeds the offered count. Ordinary sampling emits at most
one token and reports width one. Maintenance and non-sampling prefill emit
zero tokens. Every serving graph in an ABI6 catalog writes the same
(16+T)-field layout.
The executor validates vector bounds, padding, epochs and transport-reserved
fields before delivering records. The model contract validates field 12 before
request state advances. A speculative completion requires a
token vector whose verification width (field 15) equals the submitted graph's
`token_capacity`, and its record's consumed-token increase since submission
must equal its emitted count; such a completion without a token vector is
invalid. Each speculative graph declares one fixed
`token_capacity`, so a finalizer writes that value into field 15 of every
record it emits.

ABI6 optionally declares `completion_speculative_survival`, a contiguous
`float32[2,capacity,T-1]` output indexed by completion frame, physical request
slot, and draft-prefix depth. Each value is the cumulative product of
`min(1, p(token)/q(token))` through that prefix, using the distributions used
for stochastic verification. Observed values must be finite, within `[0,1]`,
and nonincreasing. Unobserved suffixes and inactive/error slots contain `-1`.
Output/context limits bound logical draft depth; termination inside an accepted
prefix censors later positions. Prefill rows in mixed graphs contain `-1`.
The buffer cannot be an input binding.

Transport reads this output for speculative and mixed graphs with width greater
than one, using the completion stream and fence. Every rank validates its values;
rank zero supplies the scheduling observations without numeric consensus or an additional collective. Absent
buffers select binary completion feedback.
The probabilities affect future scheduling only, never token sampling or the
acceptance decision producing the completion.

The lane index is the physical request slot within the configured capacity. A captured finalizer scatters
packed model rows through the request-slot mapping. Every launch writes the
selected frame's records, marking unused lanes inactive. Records for
active lanes carry the submitted sequence and the corresponding request
generation. Finished requests suppress further mutation inside subsequent
graphs. The model scheduler requires an active completion for every submitted
live maintenance or vision lane; an inactive row cannot confirm a state copy.

The executor allocates two pinned input frames and two pinned completion
frames. Input updates, graph execution and production events use the model
stream. A copy stream waits for each production event, transfers the selected
completion row, and records its completion event. A frame remains occupied
until its transfer completes and its completion is consumed. Only decode and
complete speculative generation may occupy both frames. Grammar-constrained
work and host token stops require an empty window. Prefill, scored prefill,
mixed, resume, vision, and state operations also drain the window before replay.
Scheduler dependencies additionally serialize host-fed pending tokens and
committed cursors, history inputs, unknown or stale costs, and phase transitions.

Each graph descriptor carries `estimated_duration_ns`; zero denotes an
indeterminate duration. Ignition leaves this field at zero. Helios starts every
graph indeterminate and learns its cost from GPU completion intervals, including
tensor-parallel execution and excluding host queue wait. A first measurement sets
the estimate; fresh measurements use the median of up to nine observations.
Estimates become stale after 30 seconds without a valid observation and are replaced by the next valid replay.

Every submission uses preallocated CUDA timing events around the entire
captured graph. `FrameCompletion.timing.gpu_ns` retains each rank's local interval,
excluding input uploads and the completion transfer. Events and frames remain
occupied through the transfer fence. `timing.wall_ns` spans host dispatch through
observation of all participating ranks' completions, including input staging,
rank coordination, device queueing and completion delivery. A maximum of local
GPU intervals is not the rank group's wall interval. `timing.queued` identifies
frames dispatched with another frame outstanding; these host
intervals must not be summed as GPU busy time or treated as isolated service cost.
The Heliopause `ExecutionCompletion` exposes `gpu_ns`, `wall_ns` and `queued`.

Submission sequences also identify the ordered completion fence. Resource
retirement waits for the completed fence covering every operation that can
reference the resource. Shutdown retains graph owners, context owners, and
pinned host frames until both streams drain. An unconfirmed drain preserves
ownership and reports failure; it cannot authorize memory reuse.

The manifest describes transport and graph capacities. The model recipe's
request-state, page-table, positional and sampling input names are additional
named buffers and bindings. Shared input packing validates their semantic
bindings before serving requests.

## Native runtime core

`ignition export MODEL --gpus N[,N...]` prepares a native core in the shared
cache and reports its entry path. `flare run CACHE_ENTRY` loads that core in a
separate Rust process; the export process has closed the prepared model and
takes no part in serving. Each TP rank has its own resource bundle. Ranks on one
host run as threads in one `flare run` process (`RankPeers::Threads`). Ranks of
a multi-host core run in separate processes on their hosts; rank zero drives
them through the `RankPeers::Processes` streams joined at its rendezvous
address. The CUDA driver creates context, module, function, graph, and
executable handles from the core descriptions.

A core is one `.safetensors` file or a directory whose primary file is
`model.safetensors`. `NativeResources::core_format` reads the header's
`__metadata__.format` and selects one of two carriers:

- The payload format declares `"flare-payload"`. Its signed `CoreBody`,
  `DeploymentBody`, and `RankBody` records follow `proto/core.proto` and embed
  the `Execution`, `ServingContract`, and frontend messages of
  `proto/runtime_core.proto`. `ignition export` writes this format;
  [the core format design](../docs/core-format-design.md) specifies it.
- The logical-resource format, `CoreFormat::Legacy` in the loader, declares
  `"flare"` or `"flare-snapshot"`. `ignition export` does not produce it; Helios
  loads it.

A logical-resource primary file contains two one-dimensional `U8` tensors:
`flare.payload` holds all resource bytes and alignment padding;
`flare.metadata` follows it and holds the signed Protobuf `ProtectedIndex` from
which the loader reconstructs the `ModelIndex`. A header may also declare a
`flare.layout` tensor after `flare.metadata` that names companion files.
The JSON header is limited to 64 KiB and padded to place the payload on a 4 KiB
boundary. Stored allocations
and embedding tables from all ranks precede execution resources. Resource
spans are byte offsets relative to `flare.payload`, bounded by its size.
The index is limited to 128 MiB. The `ModelIndex` includes:

- Ordered rank bundles and peer-memory ownership and access declarations.
- Architecture, context flags, limits, cache settings, and address reservations.
- Allocations with packed payload spans, or runtime sizing by continuation rows
  and KV pages with fixed virtual bases and maximum virtual extents.
- Modules, globals, function symbols, parameter sizes, and function attributes.
- Graph declarations, function dependencies, and graph-body resource spans.
- Serving configuration, typed sampling and frontend settings, and tokenizer/chat-template resource spans.
- Offloaded Engram geometry, encoding, table spans, compact input names, and
  named external event waits.

Native manifests with Engram tables carry a shared host reader and rank-local
readiness events. Each table has two pinned payload frames and ready flags.
Single-plane `BF16` tables store raw `embedding_width * 2`-byte rows without a
scale plane (`scales` absent, `scale_buffer` empty, `scale_block == 0`,
`global_scale == 0`). Single-plane `FP8_E4M3_GLOBAL` tables store raw
`embedding_width`-byte FP8 E4M3 rows without a scale plane (`scales` absent,
`scale_buffer` empty, `scale_block == 0`) and a finite positive `global_scale`.
Tables with `EngramHash.Method.IDENTITY` use one lookup
head (`heads = 1`), empty `token_map` and hash arrays, `compressed_vocabulary == rows`,
and GPU request delivery (`request_buffer`): captured code publishes one `int64`
row ID per token in `[0, stored_rows)` (converting to partition-local indices
when sharded) or `-1` for inactive slots; out-of-range row IDs fail gathering.
Each rank queues its readiness wait, compact H2D copies, and event record before
launching the consumer. Transfer N+1 waits for the compute-stream start event
following graph N, protecting reusable device scratch. A host frame is reusable
only after every participating rank completes its consumer. Shutdown drains row
copy, model, and completion streams; their owners survive an unconfirmed drain.
The core memory budget includes both host staging frames once per shared
rank group.

An `EngramTable` using GPU request delivery (`request_buffer`) may optionally
declare `prefetch_buffer` (field `16`, buffer name up to 64 bytes, distinct from
all other table bindings). When present, every rank must back `prefetch_buffer`
with a 1-D `int64` `MappedHost` allocation of contiguous stride `[1]`, 8-byte
aligned offset, rank-uniform length `shape[0]`, and `3 <= shape[0] <= max_staged_rows + 2`
where `max_staged_rows = max_tokens * staged_heads`. Its layout is `[cap]` opaque
row IDs (`cap = shape[0] - 2`) starting at the buffer base, followed by the active
row count at `nbytes - 16` (`int64`) and the release-published submission sequence
at `nbytes - 8` (`int64`). The reader snapshots the mailbox only after observing
the step's synchronous `request_buffer` sequence and before signaling the staging
ready flag, and accounts for the `cap * 8`-byte per-table host warm queue inside
the core's host memory budget. Existing cores without `prefetch_buffer` load and
serve unchanged without advisory warming.

Graph declarations specify operation, sampling mode, B/D/W/P, confidence output
extent, and mixed prefill extent. D describes actual captured proposal work,
independent of W and P. The prepared contract's exact `QueryLength` binding or
ceiling `SpeculativePrefixLimit` binding determines allocation ownership.
Selection uses concrete metadata before reading graph bodies or loading kernels.
Tensor-parallel ranks must have identical selected physical catalogs.

Executable resource spans are one zstd level-3 frame per cubin or graph in the
payload format and in logical-resource cores with `ProtectedIndex.version` 6;
version 4 cores use the AES-GCM chunk reader described in the
[model contract](model-contract.md#ownership-and-bootstrap). The
manifest does not select a codec or carry executable keys. Graph bodies, module
images, globals, tensor payloads, and frontend assets are separate indexed spans
in the file. Each graph body contains its declared
number of nodes followed by its edges, encoded as u32 little-endian lengths
and Protobuf records. Records are limited to 1 MiB. Helios decodes one record
at a time and drops CUDA graph templates after instantiation. Tensor loading
uses 16 MiB of pinned staging memory across all ranks; module images are
mapped from the core while loading.

The schemas are `proto/runtime_core.proto` and, for payload-format records,
`proto/core.proto`. `prost-build` generates Rust bindings for both during builds
with `runtime-core`; these builds require `protoc`. Regenerate the checked-in
Python bindings, `ignition/preparation/runtime_core_pb2.py`, with:

```sh
protoc --proto_path=helios/proto --python_out=ignition/preparation helios/proto/runtime_core.proto
```

Allocation references name an allocation and byte offset. Explicit relocations
support 64-bit pointers and 128-byte CUDA tensor maps. Model export preserves
recorded addresses for opaque bindings. Device allocations use CUDA VMM;
request mailboxes use registered host storage. N-gram consumers read compact
GPU buffers populated by the shared table reader and per-rank copy streams.
Address collisions fail loading.
Runtime-sized allocations map physical prefixes after fixed resources and
selected graph executables have loaded. The configured headroom, selected
concurrency and verification width, and remaining memory determine row and
page counts. Serving performs no allocation or remapping.

Supported graph nodes are kernels, empty nodes, memset operations, named
external event waits, and contiguous device-to-device copies. Other node types and device-updatable
kernels reject export. Every recipe's core uses the shared native loader and scheduler.
Cores are trusted executable input. Listener configuration and API keys are
supplied when launching. Resources remain owned until replay drains; a failed
drain retains them until process termination. Incompatible files require
re-export. A core directory loads through its `model.safetensors` primary; there
is no JSON core loader.
