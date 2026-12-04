# Runtime cores: the preparation boundary and native serving

Flare serves a prepared model from a runtime core containing everything a Rust
process needs to rebuild the model's CUDA graphs and storage without a Python
interpreter. The [core format](core-format-design.md) defines a packed
`.safetensors` file and a directory form with `model.safetensors` plus immutable
payload companions. The Flare model cache stores the directory form. Engine upgrades preserve previously supported models without re-export.
Execution ABI labels do not gate loading; declared operations and layouts are validated. Preparation happens in Python with PyTorch, Transformers, and b12x. Serving requires the NVIDIA driver,
the core, the Rust `flare` executable, and its system library dependencies:
the C and C++ runtime libraries, plus `libibverbs.so.1` loaded lazily at run
time on aarch64 Linux builds only when serving multi-host RoCE cores. libjpeg-turbo is compiled from source through the `turbojpeg`
crate's `cmake` feature; the x86-64 Linux executable has no dynamic
libturbojpeg dependency. Python and preparation tools are not required.
The [core design](core-design.md) defines the model contracts, scheduling,
and cache behavior that the served process implements; this document defines
how the prepared state leaves the Python process and how it is reconstructed.

## 1. Components

![Flare component relationships](images/component-architecture.png)

| Component | Role | Implementation |
|---|---|---|
| ignition | Internal preparation command: plans, exports, and prepares cached cores for native serving | The Python command line under `ignition/cli/` |
| heliopause | CPython extension imported by Ignition. It owns preparation storage, export recording, graph serialization, payload transfer, and signed core publication | The `heliopause/` Rust crate; Python distribution `flare-heliopause`, import `flare_heliopause` |
| Helios | Rust runtime library. It rebuilds a core into a live CUDA context and serves it | The `helios/` crate, including `src/runtime_core/` and the server |
| flare | Shared application library for acquisition, publisher trust, core loading, and serving sessions | The `flare/` Rust crate |
| flare-cli | Public serving command. It uses Flare and Helios to load a core and run the terminal server | The `flare-cli/` Rust crate; section 5 |
| flare-winui | Native Windows desktop client using the shared application library through a C binding | C++/WinRT shell and Rust bridge under `flare-winui/` |

Preparation knowledge, recipes, planning, checkpoint acquisition, the kernel cache,
compilation, kernel optimization, and capture stay on the preparation host.
Prepared tuning graphs can select persistent runtime binding values during
native startup. Their candidate kernels, launch geometry, fixtures, and scratch
are already compiled and captured in the core. Ignition imports
`flare_heliopause` and passes graph handles, allocation declarations, tensor-view
metadata, and resource owners through `ignition/preparation/runtime_core.py`.
The Rust exporter in `heliopause/src/export/` reads the graph and storage,
records the core resources, and publishes the files while releasing the GIL.
`ignition export` writes the core, closes the
prepared model, and exits. `flare run CORE` loads it in a separate Rust
process. Graph handles and Python resource owners do not cross the process boundary. Helios has no CPython dependency;
heliopause owns the CPython hooks and preparation allocator and uses Helios's
CUDA interfaces. Heliopause has no executable or embedded interpreter. `flare` and Helios are
the public deployment surface. Ignition and heliopause are internal preparation
tools. Dependency direction is `flare → Helios` and `heliopause → Helios`;
Helios has no dependency on either preparation tool.

### Distribution builds

From the repository root, build public executables with:

```sh
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
```

The executable is `flare-cli/target/release/flare` (`flare.exe` on Windows). Docker and
native-serving CI use this build. The release profile strips symbols and retains
Rust panic messages, source locations, and unwinding behavior. Builds use the
stable toolchain without unstable compiler flags. Source paths, required dynamic
imports, API routes, metrics, and operational errors remain observable. Publisher
stamping through `python -m ignition.release` preserves the embedded
verification-profile section.

## 2. The preparation boundary

Ignition records the inputs this section describes while preparing a model, and
refuses to write a core when any of them is incomplete.

Ignition supplies captured graph handles, allocation and cache declarations,
tensor shapes, strides and numeric roles, compiler parameter signatures,
frontend metadata, and resource owners. File-backed embedding tables supply
checkpoint ranges; generated tokenizer and template assets supply text.
Heliopause owns CUPTI callbacks, graph introspection, pointer reachability,
device-to-host transfers, graph and core serialization, asset materialization,
cubin debug stripping and kernel pruning, hashing, compression, signing, conversion, rank payload channels,
and publication. Ordinary export retains each captured CUDA template and an
instantiated executable, together with its external CUDA pool and kernel owners.
This keeps one executable per exported graph resident during preparation.
Native export copies graph nodes, argument bytes, attributes, and annotated edges;
it performs function discovery, allocation binding, relocation checks, and
serialization while those resources remain alive. The Python executable is not
stored in the core: Helios reconstructs and instantiates graphs when loading it.
Diagnostic captures can also record metadata through post-instantiation hooks
before releasing their templates. Export retains graph resources, copied metadata,
storage, contexts, pool owners, and kernel owners until native CUDA work has drained.
A failed drain retains those
owners. Final assembly consumes rank indexes and open source file ranges
independently of the prepared model.

**Storage.** PyTorch's persistent device allocations come from one address range
reserved before model loading: 1 TiB per rank from `0x0800_0000_0000` on Linux
(48 GiB from `0x0c_0000_0000` on integrated SM87) or `0x0400_0000_0000` on Windows, backed on
demand with `cuMemCreate` and `cuMemMap` at allocation granularity. Cores
reserve GiB-aligned ranges covering stored allocations and the declared maximum
extents of dynamic caches; unused gaps in the preparation arena are omitted. PyTorch
allocates through a `MemPool` whose pluggable allocator is the Rust arena in
`heliopause/src/allocator.rs`, so weights, state, pages, and the
graph pool all live inside the range. Ordinary preparation and capture use
separate PyTorch pools backed by that arena. Mapped host buffers, including
n-gram request mailboxes, use fixed addresses from `0x0c00_0000_0000` when
the device rank ranges fit below it. Larger Linux layouts start host storage
at `0x2000_0000_0000` to avoid overlap. Each rank has a disjoint 1 TiB host
range (or a smaller range — 8 GiB before the device window at or above the
restore floor, or after the device windows, when the default host span cannot be
reserved on non-WDDM host-VMM devices, and up to 1 TiB within `1 << bits` on
narrow Windows WDDM adapters); on non-WDDM host-VMM devices the native allocator
holds the probed host reservation for the preparation process and reports the
selected host range and backing mode to Ignition. Linux maps and registers host pages when the device
supports identity-addressed host registration (`HOST_REGISTER_SUPPORTED` and
`CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM`); Windows and Linux devices lacking
either capability use host-backed CUDA VMM (`HOST_NUMA`).
Both expose the recorded address to the CPU and GPU. A CUPTI subscriber logs
driver allocations and removes records when their context is destroyed.
Persistent device allocations outside the arena are grouped into complete
VMM pages and placed within reservations aligned to the device's allocation
granularity. Reservations without retained allocations are omitted. Only their
live byte spans are considered for payload storage; page gaps are zero. Before
copying, the exporter checks that each external allocation belongs to the
serving context. On Linux integrated GPUs, preparation reserves the low address
window through its external device floor (`CoreStorage.EXTERNAL_FLOOR`: 256 GiB
by default, or 36 GiB for integrated GA10B / SM 8.7 with a 48 GiB device base
and 48 GiB reservation, leaving `[36 GiB, 40 GiB)` for external allocations and
`[40 GiB, 48 GiB)` for host VMM within both Orin Nano's ~96.5 GiB and AGX
Orin's 128 GiB VMM ceilings) without physical backing. Windows retains the
driver's low allocation pool. Export on either integrated platform rejects
reachable external device storage below that floor, where context mappings can
prevent replay.

The model exporter retains allocations reachable from graph arguments, copy
and memset endpoints, module globals, native execution buffers, and declared
peer storage. It follows pointer-bearing allocation contents while writing
tensor payloads. Checkpoint transfers record numeric tensor spans with weak
storage ownership; expired or resized storage cannot reuse those declarations.
Live floating-point tensor views supply additional numeric spans, excluding
integer aliases and holes in strided layouts. Native input/output buffers are
numeric by their execution contract. These spans are leaves in the traversal:
their storage is retained when referenced, but their values are not interpreted
as addresses.

Numeric-span discovery merges overlapping allocation coverage, excludes
zero-initialized storage, and deduplicates identical live tensor views. Integer
aliases crossing coverage boundaries suppress floating-view inference in
their covered bytes. Strided layouts
retain their holes; fragmented persistent views without bounded span metadata
remain conservative rather than expanding an unbounded interval catalog.

Preparation uses temporary PyTorch pools backed by the core allocator during
loading and tuning. Retiring a pool releases whole free segments before forward compilation;
live tensors retain their storage and addresses. Address candidates within those
pools must fall within requested allocation sizes, including in retired pools
with surviving tensors. Inactive blocks and the padding between a live block's
requested size and its allocator-rounded size are cleared and excluded from
payload reads. Their stale contents cannot retain other allocations, and stale
address candidates cannot retain those unused bytes' backing segments. This
filter excludes the private graph pool: its intermediates remain live through
captured replay even when their Python tensors have been released. Explicit
resource bindings retain their allocations independently of candidate scanning.

Compiler-declared scalar arguments are also leaves. Triton signatures are
checked against the driver's parameter sizes; kernels with integer-to-pointer
conversions, inline assembly, or opaque calls retain conservative argument
scanning. Untyped structs, tensor maps, globals, and integer/byte storage without
a numeric role are scanned for address candidates. This can retain false
positives and retains complete backing segments, including unused bytes within
a reachable segment. Argument-relative 8-byte-aligned kernel-argument values
inside the recorded address envelope that resolve to no active recorded
allocation (a gap between allocations or an inactive range) are reported on
stderr per rank as a non-blocking diagnostic without retaining inactive storage.
The preparation metadata does not enter the serving index.
Omitted arena allocations keep their virtual ranges reserved and physically unmapped,
so an unexpected access faults instead of reaching another allocation.

Before export, model recipes declare disposable KV and scratch storage,
including target and MTP page pools, operator workspaces, decoder and vision
intermediates, and sampling and verification temporaries. The graph memory
pool holds only graph-local intermediates and is also cleared, as are unused
bytes in the preparation allocator. Weight tensors, MTP weights, rotary
tables, pointer tables, and required initialized metadata retain their contents.

Serving accepts payload format 2 and signed format-4 and format-6 logical-resource
containers, with structural contract validation in every carrier. Execution ABI numbers
do not gate loading. Engine upgrades must preserve previously supported models. Unsigned rank staging cannot load.
The canonical format uses signed content IDs, payload-relative initializers,
and unsigned physical locations; see [payload cores](core-format-design.md).

`ModelIndex.contract`, stored as `DeploymentBody.contract` in a payload core, is
a typed `ServingContract`. It declares serving defaults
and a versioned `ModelContract` containing vocabulary bounds, vision capacities,
attention-history storage, page-table views, graph value sources and dependencies,
completion cursors, and frontend syntax. `ModelIndex` field 4 is reserved; arbitrary Protobuf
`Struct` configuration is not accepted. Execution ABI 6, model contract 3, and
payload format 2 are the versions Ignition writes; they are independent version
domains. Helios loads model contract versions 1 through 3 and rejects others.

Two prepared-contract fields fail validation when absent or out of
range. `vision` (Protobuf message `VisionCapacity`, Rust type
`VisionCapabilities`) must decode to a well-formed value: a
text-only core encodes the explicit all-zero value (`feature_slots`,
`features_per_request`, `max_images`, and `patches_per_feature` of 0
with empty `patch_capacities`), and an absent or null `vision` fails
the contract decode (a null submessage raises `invalid type: null,
expected struct VisionCapabilities`). Every graph contract also carries
`embedding_tables`, whose entries index the core's embedding-table
catalog and are validated against the catalog size at core
validation: a core that ships no embedding-table resources must
give every graph an empty `embedding_tables`, and any entry outside
the catalog fails with `graph requires an absent embedding-table
resource`.


Semantic bindings name a destination buffer and an enum-selected value source.
Indexing distinguishes scalar, submission row, active row, physical request row,
and packed-token storage. Offsets and padding are explicit. Omitted transfers
retain device bytes. Persistent state views contain byte offsets, strides, and
extents within declared buffers; graph state accesses describe reads and writes.
Paged key/value and latent histories refer to actual cache planes. Continuation
rows hold recurrent state, sliding windows, partial pages, and other captured
model histories. Shared cache allocation sizes the physical backing independently
of model identity. Native code implements no attention state-update computation.

Frontend enums independently select tool/reasoning parsers and image preparation
and layouts. Marker strings, feature tokens, and atomic
image spans are data. Enum zero and unknown identifiers are rejected; enum
numbers are stable and removed values must be reserved. Frontend identifiers
cannot select scheduler, cache, text-graph packing, or completion policy.
Message checkpoints derive from exact rendered prefixes without role filters.

The index stores complete recipe-declared sampling parameters in
`DefaultSamplingParameters` and structural frontend settings in
`FrontendSettings`. Sampling defaults are manually verified against model-card
recommendations for the default serving mode; checkpoint configuration does not
select sampling policy. Missing values reject loading rather than inheriting
another model's settings. `DefaultSamplingParameters.ranges` contains optional
inclusive `min` and `max` bounds for temperature, top-p, top-k, min-p, and the
repetition, presence, and frequency penalties. Each supplied range must contain
its declared default, and both endpoints must be valid sampler values. Numeric
request values are clamped to these bounds; omitted ranges fix parameters at
their defaults. Cores without range fields use this fixed-default policy. Seed
remains request-controlled.

`FrontendSettings` contains EOS token IDs, the special-token strings used by the
chat template, and optional image settings. Qwen image settings contain resize
area limits, learned-position geometry, and image/video token IDs. MiMo image
settings contain resize limits and channel normalization. DeepSeek's image profile
has fixed geometry validated by Ignition. Preparation reads and validates structural
checkpoint config files, then exports only these consumed fields. The only frontend
payload assets are `tokenizer.json` and the Jinja chat template; raw generation,
tokenizer, processor, and model configuration files are not included.

Payload descriptors bind destination ranges to signed content objects. Unsigned
locations supply physical placement. Payload aggregation and initializers are
defined in [payload cores](core-format-design.md). The metadata declares
rank bundles, peer-memory ownership, serving configuration, frontend assets,
allocations, kernels, and graph programs for each prepared deployment.

Graph bodies, cubins, module globals, packed tensor data, tokenizer data, and
other frontend assets live in separate indexed payload spans. A decoded graph body contains its declared number of nodes followed by its
edges. Each record is a little-endian u32 length followed by one Protobuf
`Node` or `Edge`, with a 1 MiB record limit. Kernel arguments, node attributes,
and edge data are Protobuf byte strings. Graph bodies are independent; the
loader need not read an unselected graph to locate or select another graph.
Rust bindings are generated by `prost-build`; Ignition uses checked-in Python
bindings generated by `protoc` from the same schema.

Allocation extents are separate from stored payloads. Each allocation has
ordered, disjoint `data_spans` containing destination byte offsets and lengths.
These are memory destinations and must leave `filename` empty.
Its payload concatenates those spans without padding. Declared disposable
ranges are excluded before device reads; remaining ranges are checked for
zero-filled 64 KiB blocks, which are also omitted. An entirely zero allocation
has an empty span list and no payload. Helios zeroes omitted regions and
copies only the stored spans to their declared offsets. Runtime-sized row and
KV allocations carry no tensor payload. The loader accepts the indexed file
format; incompatible cores must be exported again with Ignition.

Each preparation rank writes its resource file before the model file is
assembled. After all ranks finish exporting and peer ownership is recorded,
Ignition leases the payloads referenced by the rank files. In a single-host
tensor-parallel export, the supervisor monitors peer liveness while the ranks
close their prepared models. Each peer also releases its registered host buffers
and acknowledges completion. Rank zero then starts the 60-second deadline for
Gloo shutdown and peer exit. It joins the peers and releases its host buffers
before assembly. Final file assembly requires only rank files and their indexes.
N-gram table payloads are appended directly from checkpoint
file ranges during rank export, without materializing their contents in
preparation memory.

### Checkpoint codec layout

The optional `CacheContract.codec_layout` (`CodecLayout`) declares lossless
storage formats that Selene may use for cache write-back and restore across
memory, local disk, and pool tiers.
Cores without this field serve with compression off. Requesting compression
requires a supported layout.

The optional `CodecLayout.gpu_module` names a compiled cubin module stored in
each rank's `modules` table for GPU checkpoint compression. Helios skips loading
this module when `--lossless-kv-compression` is `off` or `cpu`, and loads it
lazily when `--lossless-kv-compression gpu` is requested. Cores exported without
`gpu_module` continue to serve with `off` and `cpu`.

A unit is one rank's share of a logical cache page or one continuation row.
Each field names an execution buffer, a byte offset and length within its
unit, and a storage encoding. Revision 1 field encodings and block sizes are
specified in [`selene-manager/PROTOCOL.md`](../selene-manager/PROTOCOL.md#lossless-packet-format).

### Native export transfers and progress

The exporter in `heliopause/src/export/` performs bulk I/O while the GIL is
released. CUDA downloads and storage commits each use a two-slot pinned ring
with 8 MiB per slot, reserving 32 MiB per preparation rank.
File transfer workers share bounded pools of 8 MiB buffers with 4 KiB alignment
padding, including a reserved scratch pool for unaligned source ranges.
Transfer concurrency uses the smaller of 1 GiB and one sixteenth of available
host RAM, divided across preparation ranks after accounting for capture's pinned
rings. Every rank retains at least one lazily allocated file buffer even when
this estimate cannot cover the minimum storage. Low available RAM reduces
concurrency; allocation and I/O failures propagate normally. Capture releases its
storage-transfer pool and pinned rings before materializing frontend assets.
Publication after model closure uses the full file-transfer budget. Concurrent
preparation and rank-transfer processes budget their pools independently.
Metadata and cubin images occupy separate retained storage.

Rank transfers borrow established control and fabric sockets. The binding retains
their Python owners until all native workers have joined, including cancellation
and error paths. Callers lend these sockets exclusively: they must not close them
or perform other reads and writes until the transfer returns. Native export
returns authenticated channel sequence counters for Python to restore before
resuming use.

Linux bulk reads and writes use `O_DIRECT` with `io_uring`; Windows uses
unbuffered overlapped I/O. Aligned bulk transfers bypass the filesystem page
cache. Unaligned source ranges use aligned scratch reads, and small headers,
leading bytes, and trailing bytes use positioned I/O where needed. Output files
retain their exact declared lengths. Direct-I/O errors fail the operation.

Payload publication verifies source bytes and existing cache objects before reuse.
During core payload assembly, Engram table weight and scale planes resolve across
up to eight concurrent workers, starting the largest planes first, stopping new
planes after the first error, and recording cache leases and deployment payloads
in declared table and shard order. Single-file planes pin their checkpoint range
directly and share the process-wide read-ahead digest pool (bounded to sixteen
concurrent read-ahead digests and 1 GiB of buffers across export and verification
workers); multi-file planes stream-hash their pieces through 4 MiB buffers to
reuse verified cache objects without staging or materialize uncached planes
through 4 MiB buffered writes.
Cache publication checks up to eight payloads concurrently, retaining each
verified object's file handle and cache lease until its staging link is created.
Object installation, staging links, and location records remain serialized.
Every duplicate source occurrence is verified; authorized cached-weight reuse
applies its own pinned-object checks.
A cache miss installs an immutable object without replacing existing entries.
`--no-weights` requires exact cached weight payloads, including tuned weights;
missing or corrupt required payloads fail publication. Executable and initial-state
payloads may be installed during this export.
Temporary uncompressed cubin and graph spans extracted during rank assembly skip
standalone digests and per-file `fsync` calls because executable sealing
compresses, hashes, and syncs each rank's archive before publication.

Native stderr rows omit the Flare banner. Rank-zero capture reports storage
clearing, graph inspection and serialization, module/global capture, storage scans,
weight materialization, and frontend assets. Each rank also writes a bounded
stderr summary when kernel-argument reachability scanning finds aligned
unresolved address candidates. Coordinators report export peer waits,
rank transfers, and preparation-resource release before publication.
Publication reports payload assembly, validation, frontend verification, each rank's
executable compression and installation, each rank's data verification and
installation, shared data, metadata signing, and final core commit. Combining
several source deployments first reports source payload verification.

Native phases animate and update elapsed time independently of Python. Byte totals
count plaintext executable inputs or data source occurrences, including duplicate
payloads verified before reuse; they do not claim physical disk throughput or
cache bytes written. Ignition prints one final export success or failure result
with the total elapsed time.

### File placement and addressing

Payload cores use signed content IDs and unsigned locations. Signed format-6
logical-resource containers use the archive reader and structural contract
validation. Payload conversion accepts only payload
cores; converting logical-resource containers requires re-export with Ignition.

Canonical payload cores do not use logical filenames, layout segments, or
key-free conversion of signed logical ranges: they use signed content ids,
payload-relative initializer slices, and unsigned `LocationSet` entries, with
a signing key required only when payload partitioning or signed semantics
change: `ignition sign` and `ignition combine` sign with a publisher key, and
`ignition edit` signs its output with the development key.
See [payload cores](core-format-design.md) for the present-state rules on
canonical forms, packing, publication, locations, and conversion.

### Preparation metadata

Exports through `ignition export` record `PreparationManifest`. Export
staging carries it as `ModelIndex.preparation` (field 12), and the published
payload core signs it as `DeploymentBody.preparation` (field 10).
`PreparationManifest` fixes only the core provenance fields (`version`,
`recipe`, `source_identity`, `checkpoint_repository`, `checkpoint_revision`,
`local_checkpoint`, and canonical `ignition export` arguments in
`reproduction_args` without host-local paths or secrets) and stores all
Ignition-owned preparation options in `repeated PreparationParameter` entries
ordered strictly by unique key. Adding or removing an Ignition-only option
requires no changes to `runtime_core.proto`, `core.proto`, or Helios. A local
checkpoint override is marked explicitly and carries no asserted upstream
revision.

Each `PreparationParameter` pairs a key and typed `PreparationValue` (boolean,
signed or unsigned 64-bit integer, finite 64-bit float, string, or nested list)
with a `PreparationParameterScope` that tells Rust how to compare preparation
compatibility without embedding Ignition option names or default-inheritance
rules:

- `PREPARATION_PARAMETER_SCOPE_DEPLOYMENT`: deployment-local preparation
  options (capacities, compiler, transport, tuning, and speculative shape
  settings). Retained for inspection and reproduction; ignored by core
  combination and cached-weight reuse.
- `PREPARATION_PARAMETER_SCOPE_COMBINE`: shared preparation semantics (such as
  `language_model_only`, `mla_compute_mode`, and
  `speculation.vocabulary_parallel_sampling`) that must agree across combined
  deployments without constraining target-only cached-weight reuse.
- `PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT`: target-model weight conversion
  and packing semantics (such as `online_mxfp8`, resolved `online_mxfp8_scope`,
  and `expert_scale_compression`) that must agree for both core combination and
  cached-weight reuse.
- `PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT`: draft-model weight semantics
  (`speculation.has_draft`, `speculation.method`, resolved
  `speculation.draft_body_quantization`, `speculation.draft_head_quantization`,
  and `speculation.markov_head_quantization`) that must agree for core
  combination and for cached-weight reuse when the export prepares a draft
  model. With `--reuse-weights --no-mtp`, the export omits draft-weight
  parameters and reuses target views independently of cached draft settings.

Ignition resolves effective defaults and inheritance before export—including
explicitly recording `online_mxfp8_scope` (`all` when omitted) and DFlash2's
effective `speculation.draft_body_quantization` (`mxfp8` when `online_mxfp8` is
enabled with `all` scope)—so core combination and cached-weight reuse perform
generic scope equality checks. Packed speculative preparation still requires an
explicit positive `speculation.graph_budget`.

`RebuildManifest` and `RebuildSpeculation` (`ModelIndex.rebuild` field 11 and
`DeploymentBody.rebuild` field 6) are deprecated and retained only for loading,
inspecting, combining, and reusing weights from cores exported with that
schema. During core combination and cached-weight reuse, Helios projects a
deprecated `RebuildManifest` into the equivalent scoped `PreparationManifest`
view (applying the empty-scope-to-`all` and DFlash2 inheritance rules) so
cores carrying `RebuildManifest` remain compatible with cores carrying
`PreparationManifest` without rewriting stored metadata or weight bytes. A
deployment carrying both `preparation` and `rebuild` is rejected.

Each recipe also supplies its named weight owners. After reachability pruning,
the exporter records retained tensor views in `BundleIndex.rebuild_weights`:
owner paths, packing-owner types, dtypes, shapes, element strides, and
allocation-relative byte offsets. The containing bundle identifies the rank.
Publication converts each rank's catalog into the `PreparedWeightCatalog` of
its `RankBody`, whose views reference allocations by index; allocation
initializers locate those bytes in payloads, and conversion between container
forms preserves the references. Aliased views
share storage. Ignition describes live tensor metadata; Heliopause resolves its
addresses against retained allocations and creates no weight copy.
Meta tensors, discarded storage, and disposable scratch are listed as
unavailable rather than treated as recoverable weights.

Payload rank bodies retain these catalogs inline or in a lossless zstd frame.
Verification authenticates rank metadata and checks decoded size bounds before
catalog consumers decompress one catalog at a time. The catalog contents and
weight reuse comparisons are independent of that encoding.

These catalogs describe prepared storage, whose names and packing can differ
from the original checkpoint. They do not serialize Python objects or execute
imports. A core-based graph rebuild requires a compatible recipe
importer that validates the catalog and supplies any unavailable inputs.
Designed, not implemented: that importer and a core rebuild command.
`--no-weights` prepares from the source checkpoint and reuses cached
payloads. Offloaded embedding planes are described by their typed table
metadata.

`flare inspect --json` reports `PreparationManifest` as `preparation` (with
human-readable scope names and native JSON parameter values) and deprecated
`RebuildManifest` as `rebuild`, leaving whichever is absent as null. Human-readable
`flare inspect` renders `reproduction_args` from `preparation` when present,
falling back to `rebuild` for legacy cores. For logical-resource cores,
per-rank tensor counts appear under `rebuild_weights` (`--all` includes the
tensor catalogs). For payload cores `preparation` and `rebuild` come from the
selected deployment's `DeploymentBody`, read after the signatures verify, or
from the bounded primary-file metadata with `--unverified`. With `--unverified`
they are null when no single deployment is selected, and each `deployments[]`
entry carries its own `preparation` and `rebuild`. `rebuild_weights` is null
for payload cores.
Helios ignores preparation and rebuild metadata during loading and replay,
including unfamiliar versions and scopes. Serving validates the execution
layout and prepared model contract independently. Changing signed preparation
metadata requires signing the core again.

### Publisher authentication and executable access

A payload core, the format `ignition export` publishes, signs its `CoreBody`,
each `DeploymentBody`, and each `RankBody` with Ed25519, and parent bodies
commit to their children by digest;
[payload cores](core-format-design.md#semantic-records) specifies that envelope
(`ProtectedCore`). A signed logical-resource container (`ProtectedIndex`,
formats 4 and 6) carries three ordered Ed25519 signature groups for what
every rank shares, and one signed `RankProtection` per rank for that rank's
resources:

| Group | Authenticated contents | Payload checks |
|---|---|---|
| 1 | Model index without rank bundles, publisher namespace, source URL, development marker, model license name and link when recorded, rank count, and SHA-256 commitments to groups 2–3 | Before publisher acceptance or CUDA initialization |
| 2 | Frontend asset spans and hashes | Before those contents are consumed |
| 3 | Ranges and SHA-256 of shared embedding tables, including padding | With `flare run --verify-weights` |
| Rank *r* | Rank *r*'s bundle; its cubin and graph spans, decoded and stored sizes, and compressed chunk hashes; its module global spans and hashes; and the ranges and SHA-256 of its stored allocations and embedding partitions, including padding | Bundle before loading; resources as for groups 2–3 |

Stored data is ordered by owner: shared tables, then each rank's allocations and table partitions.
Each owner's signed parts describe its contiguous ranges across files. Every signature
of the ranks a process serves is mandatory even when the stored-data scan is
omitted. A process verifies every rank, except a host serving one rank of a
multi-host core, which verifies the shared groups and its own rank only, so
a copy holding only that rank's bytes verifies completely and other ranks'
bytes or signatures do not affect it. Peer transfer sends ranges separately for
each logical file for `format: flare` cores, including headers and signed
padding. Snapshot transfer sends the complete metadata primary and only the whole
blobs selected for a rank. The agent stores core files in a directory per core
and rank. Content-addressed files are hash-verified on arrival and hardlinked
from the agent blob cache, which survives core-directory eviction. Agents and
controllers must speak the same agent protocol version (`PROTOCOL_VERSION` in
`flare-cli/src/orbit/mod.rs`, 6); the HELLO exchange rejects any other version
before files are sent.
Resource classification follows actual consumers in the signed index. Missing,
overlapping, unclassified, or incorrectly classified spans fail loading. The
128 MiB metadata limit applies to `flare.manifest`, to each spilled
`flare.body.<sha256>` external body record (stored and decoded), and to each
reconstructed rank body. The verifier accepts up to 1 GiB of reconstructed
metadata across the selected ranks and checks that aggregate bound before
decompressing external bodies or compressed weight catalogs. The core
contains the signing-key fingerprint, not the verification key. Keys come from
Helios's embedded publisher profiles or explicitly supplied profile files.

The exporter writes each cubin or graph as one zstd frame at level 3.
`ExecutableResource.stored` addresses the frame and `decoded_nbytes` is its
signed decoded length. `chunk_nbytes` is 4 MiB and `chunk_sha256` holds the
SHA-256 of each compressed chunk, with count
`ceil(stored.nbytes / 4 MiB)`. The stored and decoded lengths are each bounded
by 4 TiB. The decoder accepts one bounded zstd frame, caps its window at 8 MiB,
and rejects truncated or extra frames, trailing bytes, and decoded length
mismatch.

For payload format 2 and signed format 6, signatures authenticate the stored frame
and its signed decoded length. Helios authenticates each compressed chunk against
its signed commitment before feeding
it to the decoder; it does not require hashing the entire combined executable
payload first. Acceptance is a trust and license decision: the value passed to
`authorize` equals the signed publisher namespace exactly. It is not key
material. Weights and tables stay uncompressed and retain direct-I/O compatibility
and storage deduplication.

Signed format 4 uses the `flare-package-signature-v4` signature domain and
AES-256-GCM executable encoding. Each encrypted chunk contains up to 4 MiB of plaintext and a 16-byte
authentication tag. The reader validates the signed ciphertext hashes, derives the key
from the publisher key, core ID, accepted namespace, and resource offset, and
authenticates each chunk before exposing its plaintext. Loading these cores
does not modify their signatures, weights, or captured graphs. Signed format 6
uses the domain `flare-package-signature-v6` and payload format 2 uses
`flare-package-signature-v5`. These byte strings are fixed authentication
domains; changing their spelling would invalidate existing signatures.

`CoreClaim::read` returns what a core claims before verification: signer
fingerprint, namespace, official source, and development marker, syntax-checked
so a caller can resolve the signer's identity from them. `VerifiedCore::open`
authenticates the index and publisher binding against the supplied profiles,
for every rank or for one rank of a multi-host core, and exposes the recorded
license. `VerifiedCore::authorize` requires the acceptance string to equal the
signed publisher namespace exactly, records it, and optionally checks the
stored-data contents. Only its `AuthorizedCore` result can enter
`NativeModel::load` or `NativeResources::load`. Executable resources are
hash-checked, decoded according to their signed format, and length-checked before
CUDA receives them. Frontend assets retain signed digest checks. Open core
descriptors remain alive through native
use, including deferred frontend and embedding-table reads; replacing the
pathname cannot redirect those reads. Core files must remain immutable while
loaded. Signatures authenticate bytes and do not sandbox executable code.
Compression does not prevent a user controlling the runtime from recovering code.

Source builds contain no embedded publisher profiles:
`helios/src/runtime_core/publishers.json` is an empty array. Helios reserves an
ELF `.flare_publishers` section for release-provisioned profiles.
Embedded profiles verify signatures when the publisher's repository cannot be
consulted; they confer no verified identity. The private release command stamps
a JSON profile array into a separately named executable:

```sh
.venv/bin/python -m ignition.release flare-cli/target/release/flare \
  --output /path/to/distribution/flare --publishers /private/publishers.json
```

Each profile has `name`, `namespace`, and `public_key` (32 integer bytes), plus
an optional boolean `development`. The public key belongs to the Ed25519 key
used by Ignition. Names in profiles are claims; profile import does not grant
execution trust or verify identity. A key with conflicting profile attributes is
rejected.

Flare establishes identity from the publisher's own repository. On every load
that is not offline it fetches `publisher.json` from the root of the signed
official source on huggingface.co and requires the file to list the signing key
under the core's namespace. A file that omits the key rejects the core
outright, remembered or not, which is how a publisher revokes a key. An absent
file or an unreachable repository leaves the identity unverified unless an
earlier load confirmed it, and loading then needs the key from a profile or
remembered acceptance. Flare displays the publisher,
how its identity was established, the source, the recorded license and its
link, and the full key fingerprint. First use asks for the exact namespace,
which agrees to the license terms at the link, and remembers the key, its
namespace, its verification key, and how its identity was established.
Unattended approval requires both `--dangerously-approve-key FINGERPRINT` and
`--dangerously-accept-publisher NAMESPACE`; both must match even if trust was
previously remembered. Trust never transfers to a replacement key merely
because it uses the same namespace. `flare trust revoke FINGERPRINT` removes
remembered acceptance. Identity rests on control of the Hugging Face namespace,
the same account the model itself is published from.

## 3. Address rules

Parameter bytes are replayed verbatim, so a rebuilt process must reproduce
every recorded address. Three behaviors of the NVIDIA driver, characterized on
driver 610.57.04, constrain how that is done.

- The driver satisfies a `cuMemAddressReserve` request from its current
  64 MiB block whenever the request fits, ignoring the requested address, and
  maps a fresh block at the requested address only when the request does not
  fit. A fixed request of 64 MiB or less can therefore be moved, while a fixed
  request of 128 MiB through 1 TiB is honored at addresses from 8 TiB to
  127 TiB. A core uses large enclosing reservations and maps allocations
  at their recorded offsets inside them; it never relies on small fixed
  reservations. Preparation reserves a 1 TiB arena; runtime cores use
  GiB-aligned enclosing ranges for retained arena storage and external spans.
- Host memory mapped with `MAP_FIXED_NOREPLACE` and registered with the driver
  receives the same device address in every process.
- Tensor-map parameters embed a global address and are 128 opaque bytes;
  module constant and global symbols hold whatever preparation wrote. With
  identical addresses both replay unchanged.

Conditions that break address reproduction fail loudly: the loader compares
the reserved address with the recorded one and the registered host pointer
with the recorded device pointer before it loads any contents.

## 4. Rebuild and serving

`NativeResources::load` in `helios/src/runtime_core/mod.rs` rebuilds a
core in this order: create a context with the recorded flags, limits, and
cache configuration; reserve the recorded range and compare addresses; back
each device allocation at its recorded address and map each host region;
upload contents or zero-fill; apply storage relocations; load modules and
resolve functions, checking each kernel's parameter layout against the
core; set function attributes; add nodes, attributes, and edges; and
instantiate each graph with its recorded flags. The execution manifest is
then rebased onto the live addresses and validated, and the server starts
from this reconstructed contract. `flare run CORE` in
`flare-cli/src/main.rs` starts the shared server directly from the typed contract.

When a single-rank core declares an entry in `Execution.persistent_workers`
(repeated field 8; at most one entry is currently accepted, and multi-rank or
multi-host cluster cores declaring a persistent worker are rejected),
`NativeResources` resolves the CUDA driver Green Context entrypoints optionally
at driver load (failing load explicitly only when a core requires them on an
unsupported driver), retains the device's primary context, and partitions device
SMs with `cuDevSmResourceSplit` into disjoint structured SM resource groups:
two groups (a `worker` green context aligned to the device's co-scheduled SM
alignment and a `compute` backfill green context preserving co-scheduled SM
alignment for multi-CTA cluster launches) when prefix-cache offload does not use
GPU compression, or three groups (`worker`, one minimal aligned `codec` green
context, and `compute` backfill) when prefix-cache offload is enabled with
`--lossless-kv-compression gpu` (failing load explicitly if remaining SMs cannot
form a structured compute partition). Helios applies the core's recorded CUDA
context limits and cache configuration to the primary context and every created
green context (`worker`, `compute`, and `codec` when present), and opens
non-blocking streams for the worker and compute contexts. Offload transfers and
GPU KV-codec kernels bind the `codec` green context when present and the rank's
base context otherwise, while host slab registration remains portable
(`CU_MEMHOSTREGISTER_PORTABLE`) on the base context. All modules, kernels, graph
executables, and host prefix-store GPU codec modules are loaded, instantiated
under their partition's green context (clamping cooperative grids to that
partition's SM count), and uploaded on their partition's non-blocking stream
before the persistent worker starts; `ModelRuntime` opens the host prefix store
before constructing `RankExecutor` so `cuModuleLoadData` for embedded GPU codec
kernels finishes before any worker graph launches. The executor launches the
worker graph once on its worker stream only after startup completes, while
compute graphs replay on the compute green context. When the entry also declares
an optional mapped-host `metrics` reference with positive `metrics_count`,
Helios validates that the range is 8-byte aligned and in bounds for
`metrics_count` 64-bit counters and exposes read-only atomic snapshots of worker
state and counter values to Prometheus `/metrics`, `GET /v1/worker`, and the
serving dashboard without synchronizing GPU streams. Shutdown drains compute and
copy streams first, writes `1u32` (release) to the mapped-host `stop_flag`
reference, and polls `cuStreamQuery` on the worker stream against a bounded
drain timeout with context save/restore (returning `ExecutionError::Drain` and
retaining GPU resources on timeout). Multi-rank model teardown executes a
three-phase cross-rank barrier: first, every rank stops both persistent workers
and async-transfer workers without short-circuiting and synchronizes its CUDA
context before any rank frees shared memory; second, while `Memory::MappedHost`
mailboxes and CUDA contexts remain live, Engram background workers and prefix
offload workers join, after which every rank destroys its streams, executables,
modules, and allocations (draining active telemetry counter readers before
unmapping); third, every rank destroys all created green contexts (worker,
compute, and optional codec, clearing rather than restoring the caller's current
context if it referred to any destroyed green context), virtual-address
reservations, and primary CUDA contexts in reverse rank order. If any rank fails
drain, all ranks retain their CUDA and host resources until process
exit.

Before CUDA initialization or serving worker threads, Flare restricts
`CUDA_VISIBLE_DEVICES` to `--gpus`, resolving indices within an inherited mask.

When a core declares `Capacity::DEVICE_POOL` allocations and
`Execution.async_transfers` channels, `NativeModel` rejects cores whose graphs
also contain Copy Engine `Memory::Peer` copy nodes at load time, preventing
unbounded Copy Engine deadlocks when in-graph demand transfers cannot yield to
`CopyEngineGate`. During `allocate_caches`, discrete-GPU ranks reserve host RAM
after subtracting planned prefix-cache offload and vision input windows
(`host_future`), reserve `pinned_bytes.div_ceil(512) + 256 MiB` of VRAM per
rank for `cuMemHostRegister_v2` GPU MMU page tables and worker streams
(covering each channel's planned pinned `HOST_POOL` and bounded internal bounce
pool, which is disabled when channel alignment exceeds 32 MiB), and deduct the
pinned host reservation from prefix-cache capture growth. On integrated
unified-DRAM GPUs (such as GB10 and Jetson), `HOST_POOL`, `bounce_pool`,
`DEVICE_POOL`, and KV caches draw from the same physical DRAM: `HOST_POOL`
defaults to zero unless `--pool-ram-memory` is explicitly configured, explicit
host-pool limits are bounded above the minimum KV cache requirement, and the
full `pinned_bytes + pinned_bytes.div_ceil(512) + 256 MiB` is deducted from the
unified cache budget before sizing `DEVICE_POOL`. Helios then sizes each
`DEVICE_POOL` (leaving room for execution state rows and the minimum KV cache
requirement, bounded by `--pool-vram-memory` / `[memory] pool_vram`), agrees on
the elementwise minimum across local ranks and across multi-host cluster ranks
through `CacheAgreement::device_pools`, maps each pool at its fixed reserved
CUDA virtual address, and rewrites `Execution.buffers` views backed by that
allocation to `floor(agreed_bytes / row_bytes)` leading rows (truncating any
partial trailing row). `NativeResources::prepare_async_transfers` authenticates
and opens the 4 KiB-aligned `RankBody.external_extents` payload segments
directly (`O_DIRECT` on Linux), allocates each channel's runtime-sized pinned
`HOST_POOL` (clamped to the planned per-rank host ceiling from
`allocate_caches`, with an internal pinned bounce pool when enabled), writes
immutable startup geometry into the mapped-host `ControlHeader`, and blocks in
`start()` until each channel worker binds its CUDA context, allocates its event
pool, and publishes `ControlHeader.worker_state = Running` before executing
`Execution.tuning_graphs`. All device completion writes serialize on the
channel's single Copy Engine stream, host completion mirrors advance
monotonically via `fetch_max`, and storage or CUDA transfer failures publish
the bit-63 fault sentinel (`COMPLETION_ERROR_BIT | error_code`) rather than the
caller's requested success cookie. Partial DMA submission failures after
`cuMemcpyHtoDAsync_v2` retain their in-flight and bounce-slot ownership until
hardware stream drain is confirmed. Shutdown stops and drains all async
transfer channels after compute streams drain (bounding Linux `io_uring` waits
with a kernel timespec), invalidates mapped-host control telemetry before
unmapping device or mapped-host storage, and on unconfirmed drain transitions
the channel to `FailedDrain` while retaining pinned memory, storage handles,
and CUDA handles until process exit. Cores without `Execution.async_transfers`
channels bypass this path completely.
When omitted, the list contains the first N visible GPUs for the core's N
local ranks, or one GPU per host for a multi-host core. Core loading finishes
its progress threads before setting visibility. Hub revision detection queries
NVML in a separate process without initializing CUDA.
Rank order follows the selected list; Helios receives contiguous device ordinals
starting at zero, while loading progress retains the CLI's GPU labels. Flare
sets `CUDA_FORCE_PRELOAD_LIBRARIES=0` and `CUDA_DISABLE_JIT=1`. The loader requires
compiled cubins; missing native GPU code fails instead of compiling PTX.

`LoadOptions` selects runtime concurrency, maximum actual MTP draft count, and
adaptive or fixed prefix selection before CUDA initialization. Helios enumerates
available batch capacities directly from the loaded core's execution catalog
within `1..=request_slots` (up to 64) and requires at least one width-one graph
for each required execution kind rather than a hardcoded bucket list. Wider programs fit the
prepared aggregate target envelope. A core must include its configured
maximum prefill chunk; intermediate prefill capacities are optional.

`Execution.completion_token_capacity` (uint32 field 7) declares the maximum
tokens per completion. Zero or omission resolves to eight; positive values are
literal. ABI6 records contain 16 metadata fields followed by that many token
fields. Logprob storage uses the same token capacity. Optional survival storage
uses one fewer position. Proposal-confidence buffers may have one through T−1
positions and must cover every graph’s confidence width, where T is the completion
token capacity. Capacity one omits these zero-depth outputs. All ranks must agree on the resolved capacity. Graph widths
fit this capacity; continuation-state storage has independently declared geometry.

Execution metadata identifies complete speculative programs by B/D/W/P: request
capacity, captured proposal depth, per-request target capacity including the pending
token, and physical aggregate target rows. P is explicit for rectangular programs
as well as ragged programs. D is independent of W and must describe the captured
computation. The loader selects supported reductions from actual programs, rejects
uncaptured capacities, and verifies identical selected catalogs across ranks.
Each program's function dependencies allow kernel selection before graph-body
reads. Graph names do not select semantics.

`QueryLength` inputs bind exact host-selected lengths. `SpeculativePrefixLimit`
inputs bind immutable ceilings and leave actual lengths to a captured GPU causal
allocator. Fixed prefix selection supports host-allocated ragged programs; GPU
allocation requires adaptive selection. A confidence output declares
`confidence_width` and uses FP32 `[2, request_slots, draft_capacity]` frames.

`flare run` accepts `--max-concurrency`, `--mtp-draft-tokens`, and adaptive/fixed
selection flags. Unspecified values retain core defaults. A concurrency limit
of three requires the batch-four bucket. Zero drafts selects ordinary prefill,
decode, mixed, resume, and prefix-cache operations. The optional
`speculation_enabled` field selects complete serving modes for shared operations.
Preparation includes ordinary programs unless `--mtp-only` is selected. Width-one
speculative programs preserve draft context in both catalogs. Selection removes
unused variants before reading graph bodies; captured weights and storage remain
shared. There are no standalone
proposal or verification operations or separate packed-speculative operation.
Helios rejects graph operation identifiers 10, 11, and 13 and the graph kinds
`proposal`, `verification`, and `packed_speculative`. Designed, not
implemented: loading and serving cores that recorded those operations.

Unselected graph templates and executables are never reconstructed. Functions
used only by omitted graphs are dropped, as are unused modules without globals,
except the codec module named by `CodecLayout.gpu_module` while
`--lossless-kv-compression gpu` is active.
Modules with globals retain their persistent contents. Weights, MTP weights,
and fixed scratch remain intact because opaque kernel parameters and persistent
device storage can embed their addresses. `SchedulerLimits.max_active` controls
admission, while `request_slots` preserves the captured physical buffer strides,
and completion-frame extent. The scheduler selects from the
loaded graph catalog instead of deriving a capture budget.

Continuation storage and KV pools use runtime-sized allocation records. Each
record declares its capacity group, bytes per unit, fixed virtual base, alignment,
and maximum units. The core reserves the full virtual extent and stores no
tensor payload or prescribed physical size for these records. Per-rank 1 TiB
reservations place fixed resources in the lower half and runtime-sized regions
in the upper half. Maximum extents are chosen during preparation and validated
for overflow and overlap before loading.

Qwen preparation backs only a prefill chunk plus two pages per captured request
row unless its programmatic configuration supplies an explicit page count.
Forward compilation sees the full virtual tensor shapes. Physical backing is
allocated after compiler workers exit and before warmup and capture; it does
not constrain the serving cache or the checkpoint's context limit.

Shared cache records identify the owning rank, reader ranks, and full virtual
extent. Preparation exports a shareable handle for each physical chunk added
while growing the cache. Helios maps the owning rank's selected physical prefix
and grants every reader access to that prefix; peer records allocate no storage.

Helios maps physical prefixes after loading fixed storage, kernels, and graph
executables and uploading every selected graph. It leaves 64 MiB for driver
bookkeeping, execution streams, and events, plus the core's `reserve_bytes`
when configured. Ignition exports `memory.reserve` as this optional serving
reserve, which defaults to zero; preparation's warm-up and capture headroom does
not reduce the serving budget. All ranks use the same
row and page counts, limited by the rank with the smallest remaining budget.
On integrated GPUs such as GB10, that budget is Linux `MemAvailable`, capped
by CUDA's device total. CPU allocations, registered buffers, and GPU allocations
share physical DRAM; reclaimable page cache contributes to available memory,
while swap does not. Discrete GPUs use CUDA's free device-memory query.
Dedicated rows comprise one null row and the selected request capacity times
the recipe's execution rows per request. When one continuation row spans more
than one VMM allocation granule (`row_bytes >= 2 * alignment`), Helios aliases
the `floor(row_bytes / alignment)` full leading granules of null row zero onto
one shared zeroed physical granule while keeping row zero's partial tail and
all live rows uniquely backed, saving `(floor(row_bytes / alignment) - 1) *
alignment` physical bytes per rank. KV pages receive the remaining budget,
within their virtual maximum. The planner accounts for mapping alignment and
requires at least 8,192 cached tokens per active request.

The number of physical allocation handles and device mappings is also a driver
resource constraint. Linux UVM duplicates external mappings into a shared RM
client whose automatic handle range is 524,288 entries (`RS_UNIQUE_HANDLE_RANGE`
in NVIDIA drivers
[580.105.08](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/580.105.08/src/nvidia/inc/libraries/resserv/rs_client.h)
and [615.71.10](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/615.71.10/src/nvidia/generated/g_rs_client_nvoc.h)).
Exhaustion returns `NV_ERR_INSUFFICIENT_RESOURCES`, which CUDA can expose as
`CUDA_ERROR_OUT_OF_MEMORY` despite free framebuffer memory. Combining access
calls alone does not remove the underlying allocation and mapping objects.

The native cache layout reduces those objects without reducing KV pages or
snapshot rows. It first permutes the backing-plane assignment of chunks with
identical bytes per page, byte offset within the plane, and mapped length. Their
row positions and logical page coverage stay the same. It then reorders whole chunks inside an
uninterrupted interval of one snapshot row, merging adjacent spans of the same
KV plane into one backing allocation and one alias mapping. Only complete chunks
wholly contained in one row are reordered or merged. A plane span whose prefix
backs the final snapshot uses two physical handles. The snapshot maps the whole
first handle and the remaining bytes have only their KV mapping.

These transformations preserve every plane's byte coverage, physical byte
count, snapshot address and stride, and the exact set of KV pages conflicting
with each snapshot. The scheduler consumes the same exclusion ranges. Reader
permissions remain allocation-specific. The layout uses ordinary CUDA VMM
allocations at the recorded core addresses and requires no core re-export,
additional framebuffer reserve, allocation retry, or reduced cache capacity.

On a single Linux host, before allocating backing, Helios counts one physical handle for each fixed
allocation or cache chunk and one mapping for each actual device reader of each
virtual address. If the estimated total reaches the NVIDIA GPU kernel Resource
Manager (RM) automatic handle range (`RS_UNIQUE_HANDLE_RANGE`, 524,288 handles
shared across the host's Linux UVM client), the planner
packs the longest contiguous span available in a single plane at each snapshot
address, stopping once the aggregate estimate drops below the limit. A row can
extend toward high page IDs already covered by preceding rows. Each snapshot
retains its admissible low KV prefix, and each prefix of snapshot slots excludes
a subset of its previous pages. Individually retained snapshots can exclude
additional pages when active KV is fragmented.

If those spans still exceed the mapping range, the planner groups KV pages in
successively wider bands derived from CUDA allocation granularity and bytes per
page, stopping as soon as the aggregate fits. It measures each geometry's handle
count before creating any GPU backing and keeps reductions in that count. If
no searched grouping layout fits below the limit, startup fails
explicitly with the handle shortfall before creating GPU allocations. The
scheduler receives the actual intersection of each snapshot with its KV planes
as an enclosing page range. Wider bands can exclude more pages while a snapshot
is retained. Both policies keep the planned number of KV pages, snapshot slots
and physical bytes. The RM estimate covers the model's VMM objects; other driver
objects share the same 524,288-handle range, so deployments near the limit
(such as the 518,504-handle 3,103-page DCP16 layout, leaving 5,784 handles /
1.1%) rely on that remaining headroom.

Multi-host cache agreement exchanges page and row counts. Each host uses the
same canonical layout and includes its snapshot conflict ranges in the
scheduler contract hash. Other operating systems also retain canonical
placement.

Native startup and C1/C4 generation with 32K prefill are qualified for Kimi K3.1
Pro TP16 cores using DCP8 and DCP16 on one Linux configuration (sixteen RTX PRO
6000 Blackwell GPUs with NVIDIA driver 615.71.10), with default memory sizing
and explicit reserves of zero and 1 GiB. Prefix-compacted placements are
qualified on that configuration; wide-group compaction is verified by CPU unit
tests only and has not been mapped through a GPU driver. KV and snapshot
capacities match the physical-memory plan in all six configurations. CPU layout
tests compare every row's exact conflict set and complete byte coverage; GPU
tests preserve snapshot bytes while released KV pages are overwritten. These
checks do not constitute model-quality evaluation.

Immutable snapshot capacity is bounded by borrowable KV backing and the prepared
virtual extent. At load, CUDA virtual mappings expose the same allocation chunks
through the page planes and the snapshot part of the continuation range. Small interleaved runs of eligible page planes keep each snapshot's conflicting
page range close to its byte cost. Capacity planning and virtual mapping apply
identical plane eligibility: the densest planes always participate, planes whose
mapping granules span at most a row's ideal page cost participate, and when a
single row already spans at least two mapping-granule bands of the densest
planes, exact half-width planes (`largest == 2 * unit`) also participate.
Eligible plane chunks are ordered by descending logical-page interval midpoint so
half-width granules sit centered within the matching densest-plane band rather
than widening single-row conflict spans across adjacent bands; planes excluded by
these eligibility criteria remain dedicated to KV. Across ranks, the scheduler uses
the union of conflicting ranges.
Ranks loaded in separate processes must report identical cache capacities and
snapshot exclusions during the control-channel handshake; a mismatch rejects
startup before replay. Before cache allocation, hosts agree on the smallest row
and page capacities that all ranks can back.
An owned snapshot excludes all conflicting page ids; overlapping exclusions
are reference-counted. A snapshot fitting entirely in execution-allocation
alignment padding excludes no pages. Execution rows never alias KV pages.

Admission reserves the request's KV pages. System, prompt, and terminal snapshots
acquire backing at their capture boundaries, evicting unpinned checkpoints when
needed. Under page pressure (`need_pages > 0`), victim selection prioritizes
checkpoints that can release usable KV pages (leaf tail pages, or
snapshot-backing pages not held by any non-evictable owner) over rows whose
entire backing span is blocked by non-evictable owners. Among candidates with
equal page-release potential, selection preserves reuse protection and demand
recency, and within the same protection tier and recency epoch prefers
role-preserving single-child compactions that retain all cached KV pages in
their heir. When free KV pages already suffice and only a non-conflicting
snapshot row is needed, normal recency and protection eviction runs so a free
snapshot row is reclaimed without displacing hotter leaf pages. If active
requests or transfers hold all suitable backing, optional retention is skipped. An inbound host restore reserves both its row and pages
before transfer. A capacity-blocked restore waits while requests, transfers,
or fenced retirement may release backing and its accumulated wait plus estimated
transfer time remains below half the estimated prefill time it replaces. Wait-budget expiry
permits a recompute attempt even without resource progress. With no remaining
resource holder, admission tries recomputation immediately.
Snapshot and page ownership remain exclusive through graph
and transfer completion, including cancellation and duplicate publication.
Once generation drains, unused output-page reservations are released before
retaining the final checkpoint.

The loader writes the chosen physical row and page counts into `memory_capacity`.
Maintenance kernels consume those device scalars; kernels preserve fixed row
strides and base addresses. Request-to-row bindings separate transport slots
from execution rows. Virtual addresses and all physical mappings are fixed at
load; changing ownership requires no CUDA allocation or remapping. Model recipes declare row
contents and KV geometry; the memory planner does not depend on recurrent or
attention architecture.

The prepared context extent determines page-table shapes and captured workspace
sizes. The runtime sequence limit is the smaller of that extent and loaded KV
capacity after the model's per-request draft-page allowance. Runtime input packing
preserves the prepared strides. A core's prepared ceiling is fixed;
raising that ceiling requires export.

The `flare_snapshot_backing_pages` metric counts page ids excluded by owned
snapshots, including rows awaiting retirement. It counts overlapping exclusions
once. `flare_free_snapshots` counts unowned virtual slots; their backing may be
occupied by KV pages.

The loading display separates allocation capacity from payload bytes.
`Allocate model memory` reports GPU and host capacity. `Load weights` counts
only bytes present in allocation payload spans, including initialized model
metadata, and excludes disposable storage and elided zero blocks.

The loader reads only the bounded index before selection. It decodes selected
graph bodies one record at a time, retains dependency bookkeeping for one
graph, and destroys each CUDA graph template after instantiation and upload.
Cubins are mapped from their file spans while loading; no anonymous copy of
the full kernel catalog is required. Frontend assets are read from their own
file spans. The index and loader metadata are released after startup.

Cooperative kernels use resident worker grids and must tolerate a reduction in
their largest grid dimension, whether X, Y, or Z. If restoring the cooperative
launch attribute returns `CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE`, the loader
queries the kernel's maximum active blocks per SM for its captured block
dimensions and dynamic shared memory.
It multiplies that occupancy by the target device's SM count, reduces the largest
grid dimension to fit while preserving the other two, and retries the attribute
once. A grid that cannot fit by reducing one dimension rejects loading. Fitting
cooperative grids and ordinary launches retain their captured dimensions without
occupancy queries.

The loader releases clean core file pages before CUDA context creation and
after payload loading. On integrated GPUs, distribution and verification can fill
shared DRAM with file cache that the CUDA driver does not count as free memory.
Payload loading opens the core with `O_DIRECT`, bypassing the page cache.
Each rank uses four file-reader threads and four pinned staging buffers of
`4 MiB / rank_count`. Total staging is 16 MiB plus at most one 4 KiB alignment
block per buffer. Reads cover complete 4 KiB blocks; only declared payload
bytes are copied to their destinations. A partial final file block is accepted
when it contains the entire requested payload; missing payload bytes fail loading.
Each rank uploads device chunks asynchronously on its own CUDA stream, with
completion events guarding buffer reuse. Host-resident payloads are copied
from staging into their final mapped allocations. Readers join and uploads
drain before relocations, module loading, or graph execution.

The serving process contains no Python interpreter. Loader tests inspect
`/proc/self/maps` after reconstruction. Startup measurements separate context
creation, address reservation, payload transfer, module loading, graph upload,
and cache allocation.

## 5. The Flare command

Flare resolves its argument to a core, calls the linked Helios library,
supplies the bind address and API key, handles signals, and reports readiness.
Flare owns the terminal banner. Helios supplies loading stages with measured
progress, cycling bars for indeterminate work, results, and elapsed time.
Helios validates the core before reconstruction:
the core's GPU architecture matches the selected device, the recorded
address range is free, free device memory covers the recorded footprint, and
the core's prepared model contract version is one the Helios build
supports (versions 1 through 3). It does not pin a driver version or a Helios build, because sm_120
SASS loads on any driver that supports the architecture and a core stays
valid across Helios builds that keep the contract.

Flare acquires prepared cores from the Hub and resolves offline cores
through the shared model cache. Model recipes, preparation planning, and kernel
preparation belong to Ignition.

## 6. Tensor-parallel ranks as threads

Tensor-parallel serving uses one Rust process with one CUDA execution thread
per rank. Rank
zero's thread also runs the scheduler. In-process channels carry prepared
steps to peer threads; every rank validates the same fence and uploads before
commit. Completion records must agree on request epochs, token consumption,
and status. A 120-second deadline bounds a stranded collective. Shutdown
confirms drain on every rank before releasing any shared storage.

Preparation uses one Python process per rank. Each process reserves every
rank's 1 TiB arena; rank r owns device base `0x0800_0000_0000 + r * 2^40` on
Linux (`0x0400_0000_0000 + r * 2^40` on Windows) and host base
`0x0c00_0000_0000 + r * 2^40`, or `0x2000_0000_0000 + r * 2^40` when the Linux
device ranges extend past `0x0c00_0000_0000`. b12x collective allocations
use the native core allocator. POSIX descriptor passing shares VMM physical
allocations, and importers map each allocation at its owner's recorded address.
Collective signals and generation-tagged payloads are reset after all ranks
drain. Imported mappings are recorded as peer dependencies and stored only in
the owning rank's bundle.

Helios checks that rank allocations do not overlap and creates every device
context before mapping storage. Each mapping receives one `cuMemSetAccess`
grant containing its owner and the ranks whose bundles import that allocation
as peer memory. The signed reader declaration must include these ranks but may
contain unused ranks; cores with all-rank reader declarations therefore retain
compatibility without granting access outside the actual import group. Static
mappings receive access during allocation. Runtime-sized cache mappings receive
access after backing is mapped, before zeroing or graph use. Continuation aliases
have their own access permissions, independent of the KV plane they borrow.

For shared cache allocations, startup logs each reader GPU's `cuMemGetInfo_v2`
free bytes before and after its mapping grants, the signed used-byte delta,
owner, address, backed size, backing mapping count, and reader rank/device pairs.
Physical backing is already allocated at the first sample; no cache backing is
allocated between these samples. These observations include driver access state
and may include other processes' memory activity. They do not measure transient
peaks inside a driver call or establish a safe planning reserve. Remote KV bytes are
not charged as duplicated physical storage. A failed grant reports the exact
mapping range and readers while retaining the CUDA status.

Cache backing and access grants are attempted once. Allocation and access errors
abort startup with their original CUDA status; the loader does not reduce cache
capacity and retry. Capacities are published only after all ranks have mapped
and granted their cache. The fixed model and communication buffers are allocated
before cache sizing. Access to the runtime-sized cache itself follows its
physical mapping, so its mapping resources must fit alongside the chosen backing.
CUDA free bytes do not describe every driver resource limit.

Address reservations are established before allocation. Allocation, payload
loading, kernel loading, and execution preparation each run concurrently across
ranks, joining all rank threads between stages. Loading retains a process-wide
16 MiB pinned staging bound and displays aggregate progress for each stage.
Serving uses ordinary shared pointers; no IPC import,
Python process, or socket protocol is involved. Each model and TP size requires
independent numerical and serving validation. The
[rank-thread design](same-process-tp.md) specifies coordination and failure
handling.

## 7. Process images

A CRIU image taken with the driver's process checkpoint support restores a
loaded Helios process bit-exactly. The restore covers every state class a
prepared model holds: tensor maps, module symbols, pinned and registered
host memory, two devices with peer access in one process, and CUDA's legacy
IPC interface across a process tree launched inside a cuda-checkpoint job. Images are not
the production path. Restore moves the same bytes a core load moves, once
into anonymous host pages and once to the device, so it is bandwidth-bound in
the same way: at a 70 GB footprint, restore takes about 29 s from an NVMe
image and about 13 s from RAM. An image is valid only on the driver build that
produced it, bakes in the Helios binary, needs root and CRIU on the host,
holds the whole device footprint in host memory during dump and restore, and
is corrupted if any thread touches GPU-side driver state during the
checkpoint window, including a thread polling `cuEventQuery`.

Images are a validation tool: image a loaded Helios once, and after a
kernel, driver, or loader change compare a fresh load's replay against the
restored image.

## 8. Limitations

- Full-model relocation requires complete pointer and tensor-map bindings in
  parameters, persistent storage, and module globals. The loader accepts typed
  relocations, but the model exporter preserves addresses for opaque resources,
  so a core loads only at its recorded addresses.
- The sm_120 TMA tile path links against driver-provided code and reserves
  about 3.6 GiB of device memory per context when loaded. The memory plan does
  not account for that reservation.
- Logical-resource cores written from allocator segments pack weights in
  address order, so a change in allocation order or size renames later blobs of
  a rank, and each exported tensor-parallel size stores a complete copy of its
  weights. Payload cores store stable layer payloads and can hold several
  prepared TP deployments in one core;
  [payload cores](core-format-design.md) specifies them and states the
  qualification of derived TP materialization.
