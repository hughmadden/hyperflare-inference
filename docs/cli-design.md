# Ignition preparation and Flare serving commands

For environment setup and model-specific launch examples, see
[model preparation and serving](model-preparation.md).

Flare serves the model architectures its recipes support on NVIDIA SM87, SM103,
SM110, SM120, and SM121 GPUs. Recipes declare default checkpoints and supported preparation
capacities. The command line selects models, GPUs, concurrency, storage, and
listeners. The engine derives memory and execution geometry from those choices;
advanced preparation flags expose the explicit overrides listed below.

See [native inference APIs](api.md) for Chat Completions, raw Completions,
Anthropic Messages, stateless Responses, authentication, and client configuration.

## 1. Principles

- **Intent, not mechanism.** A parameter names a decision only the user can
  make: which GPUs, how many simultaneous requests, where to listen.
- **The engine is the recipe.** Per-model knowledge lives in external recipe
  packages (such as `hyperflare_recipes/recipes/`), never in core `ignition`.
  A recipe declares its checkpoints, pinned revisions, supported tensor-parallel
  sizes, memory cost model, sampling defaults, and a `RecipeParameters` instance
  declaring its preparation parameters, defaults, bounds, choices, validation
  rules, and manifest serialization. The command line generates each model's
  flags and `--help` output from that declaration without embedding model-specific
  names or flags in core `ignition`.
- **Derive execution geometry.** Context length, page count, GPU prefix-cache
  size, snapshot slots, graph capacities, worker counts, and body limits follow
  the recipe, host, and selected capacities. Advanced flags override the recipe's
  prefill chunk and speculation settings.
- **Memory follows the model and the host.** Weights, graphs and
  scratch, and live state come first. KV pages take everything else: the GPU's
  free memory at startup minus
  engine headroom. The page pool holds active requests and every cached prefix,
  so memory beyond what active requests need keeps more history resident.
  The configuration's GPU reserve leaves memory for processes started later.
  Runtime `--memory-limit` replaces that serving reserve with an occupied-memory
  cap, free-memory reserve, or fraction of total memory. `--kv-cache-limit`
  optionally bounds the shared page pool by one context or context times concurrency.
- **Estimate roughly, allocate from the device.** Before weights load, Flare
  estimates memory from the recipe's declared sizes, only to choose GPUs and to
  refuse a model that cannot fit. Allocation follows the memory the device has
  free during preparation, and `flare run` prints what it allocated. An estimate that
  does not fit fails before any socket opens, with the numbers and the settings
  that would make it fit.
- **No environment-variable behavior switches.** Flare reads environment
  variables only for CUDA device selection and non-Windows preparation toolkit
  dependency setup: `CUDA_VISIBLE_DEVICES` restricts which GPUs the caller
  exposed, which changes the GPU each index names, so Flare inspects it to
  interpret `--gpus`; on non-Windows hosts, when `[paths] cuda` is unset,
  `ignition.cli.environment` preserves a non-empty inherited `CUDA_HOME` before
  falling back to `/usr/local/cuda` (removing blank `CUDA_HOME` values when no
  toolkit source exists), and for any resolved toolkit it keeps a pre-set
  `TRITON_PTXAS_PATH` and prepends `<toolkit>/include` to `CPATH` when not
  already listed. Other variables that underlying libraries read are set by
  Flare from its own configuration, and b12x's from the recipe's declared
  settings, before those libraries are imported.
- **Two levels of precedence.** For Flare settings, flags override the
  configuration file, which overrides the recipe; no environment-variable
  settings layer exists. Host CUDA toolkit discovery on non-Windows hosts falls
  back through inherited `CUDA_HOME` and `/usr/local/cuda` only when
  `[paths] cuda` is unset.

## 2. Commands

The Python distribution and source package are named `ignition`. Install the
preparation environment with `uv sync --locked --extra prepare --extra test`,
then use `.venv/bin/ignition` or `.venv/bin/python -m ignition`.
Preparation commands install version-checked runtime patches after setting the
dependency environment; `uv run --locked --extra prepare ignition ...`
uses the same startup path. See [environment setup](model-preparation.md#environment-setup)
for patch application in standalone Python tools.

```
ignition export  [MODEL] [flags]                prepare a model in the shared cache
ignition debug-serve [MODEL] [flags]             run diagnostic HTTP requests without export
ignition bench [MODEL] [flags]                   measure prepared decode-round or prefill graph latency
ignition join ADDR:PORT --rank R --ranks N [--gpu INDEX]  run a peer rank of a multi-host preparation
ignition convert CORE [--output PATH] [flags]  convert a core to packed or directory form
ignition edit CORE --output PATH [flags]      edit frontend metadata without preparing the model
ignition keygen --directory DIR --name NAME --namespace NAMESPACE  create a production signing key
ignition key-password --signing-key PATH        change a signing key's passphrase
ignition sign CORE --output PATH [flags]        sign a development core for production
ignition combine CORE... --output PATH [flags]  combine signed cores' deployments into one core
```

Every command has exactly one name. `MODEL` is a recipe alias, a Hugging Face
repository id with an optional `@revision`, or a local checkpoint directory;
with no `MODEL`, `export` and `debug-serve` use `defaults.model` from the configuration file and
fail with a usage error if it is unset.
`bench` uses the explicit model, then `defaults.model`, then `qwen3.8-27b`.

`ignition --help` and bare preparation-command help (`ignition export --help`,
`ignition debug-serve --help`, `ignition bench --help`) show only the universal
core options and list every declared model alias, supported tensor-parallel
size, and default/maximum draft count. Put an alias or declared checkpoint
repository before `--help`—for example `ignition export step5-preview-nvfp4 --help`—to
dynamically generate that recipe's exact parameter groups, flags, defaults,
bounds, and choices from its `RecipeParameters` declaration. Help reads recipe
declarations offline without importing PyTorch, reading configuration files,
probing GPUs, or downloading checkpoint files. Unknown model aliases suggest a
close match when one exists.

Ignition exposes preparation and development launch commands. It prints
preparation progress without a banner. The Rust Flare executable displays the
Flare banner on a terminal and reports model loading through Helios.

`export` imports the `flare_heliopause` CPython extension in Ignition's process.
Ignition performs weight loading, tuning, compilation, warmup, and capture,
then hands graph handles, metadata, and retained resource owners to Heliopause.
The native exporter writes compiled CUDA modules, allocation contents, graph
descriptions, and frontend assets to content-addressed payload blobs with a
metadata-only `.safetensors` primary. Native stderr phases report scanning,
hashing, copying, cache reuse, compression, and publication progress. Export
publishes a directory entry in the shared model cache and selects it as the
model's default. Ignition exits without opening a listener after publication.
Launch the exported core
with `flare run CORE`.
Tensor-parallel cores contain one resource bundle per selected GPU and load
in one process with one execution thread per rank. API keys are excluded from
the core.

Build the public serving executable, which links the Helios library:

```sh
cargo build --release --manifest-path flare-cli/Cargo.toml
flare-cli/target/release/flare run CORE --gpus 0
```

```
flare run [CORE] [flags]               serve locally, join a rank, or launch peer agents
flare download REPOSITORY [flags]         download a prepared core
flare inspect CORE|MODEL[@VERSION] [--tensor-parallel N] [--rank N] [--unverified] [--memory-map] [--graphs] [--frontend] [--all] [--json | --plain]
flare doctor [--gpus N[,N...]] [--json | --plain]  check Linux PCIe TP>1 settings and DGX Spark CX7 readiness
flare agent [--listen IP:PORT]            run this host's rank agent
flare agent install [--join-code CODE | --accept-first] [--listen IP:PORT]
flare agent pair HOST... [--code CODE]    pair for --hosts or Orbit launches
flare agent reset                        forget authorized controllers and pairing codes
flare orbit pair HOST... [--code CODE]    pair this controller with hosts
flare orbit controllers add NAME KEY | remove KEY
flare orbit status [--cluster NAME]
flare orbit run [CORE] [--cluster NAME | --nodes NODE,...] [--name GROUP] [--persistent] [--executable PATH] [--dry-run] [serving flags] [--detach]
flare orbit attach [GROUP] [--cluster NAME]
flare orbit stop [GROUP] [--cluster NAME]
flare orbit rm GROUP                     remove a stopped definition or retained launch
flare orbit forget NODE                   remove a node from the orbit file
flare orbit push CORE --to NODE,...    stage core data without starting ranks
flare orbit cores [--cluster NAME]     what each node's cache holds
flare orbit ls | dashboard [--cluster NAME]  groups on the cluster's nodes; their live metrics
flare trust revoke FINGERPRINT [--trust-store PATH]
flare models list | inspect | download | downloads | select | remove | gc   manage the prepared-model cache
flare parallax [--url URL] [--interval-ms MS] [--json | --plain]  monitor live Parallax / persistent worker telemetry
```

[Local model management](#local-model-management) specifies the `flare models`
subcommands.

`flare run CORE --rank 0 --rendezvous HOST:PORT` serves rank zero of a
multi-host core. Each peer can run `flare run --rank N --rendezvous HOST:PORT`
without a local core: serving bootstrap receives its required ranges over
CX7, verifies the core and publisher trust, then joins capacity agreement.
A supplied local peer core must have the same export identity as rank zero.

`flare run CORE --hosts PEER1,PEER2,...` runs rank zero locally and starts
explicitly ordered peer agents. `--hosts` excludes rank zero. Pair the peers
with `flare agent pair` or reuse Orbit pairings. The head node needs no agent
or cluster definition. The shared registry and key default to
`~/.config/flare/orbit.toml` and `~/.config/flare/orbit/controller.key`;
`--agents-file` and `--controller-key` override them. Agents use their installed
serving executable. The rendezvous defaults to port 29800 on the head node's
address toward its first peer; an explicit `--rendezvous` overrides it.

Serving core distribution uses 1..64 streams per peer, selected by rank
zero's `--transfer-streams` (default 8). Direct and switched fabrics route to
the peer; `--roce-ring` uses intermediate ranks. `--core-cache` selects the
receiving rank's prepared-model cache. `--model-cache` and `--package-cache`
are accepted aliases. The default is `paths.core_cache`, otherwise
`~/.cache/flare/cores`; an existing `~/.cache/flare/packages` directory is used
when the `cores` directory does not exist. Rank zero's
`--stage-only` distributes and verifies cores without GPU loading, and exits
all ranks. Manual ranks need no agents, route signatures, or routing keys.
All launch modes use the same native distribution and serving bootstrap.

`flare orbit` commands take `--orbit-file PATH` and `--key-file PATH`,
defaulting to `~/.config/flare/orbit.toml` and
`~/.config/flare/orbit/controller.key`. `flare orbit run` takes the serving
flags of `flare run` and applies them to every rank; `--host`, `--port`,
`--served-model-name`, `--no-advertise`, `--scheduler-policy`, `--scheduler-terminal-value`,
`--scheduler-terminal-age-price`, and `--api-key-file` apply to rank zero. `--api-key-file` names a file rank zero must be able to read; Orbit does
not upload it. Core inputs are Hugging Face repositories
`ORG/NAME[@REVISION]`, controller-local files, or `NODE:/absolute/path` on a
paired node. Orbit downloads repository cores on a candidate node and
verifies their publisher on the controller. `--revision`, `--filename`,
`--tensor-parallel`, and `--offline` apply to that node's download into its own
cache. `--cache-dir` and `--core-cache` name controller paths and are not sent
to the node; `--token-file` is read on the controller.

Ranks use each node's installed agent executable by default. An explicit
`--executable PATH`, or a saved group's override, uploads the chosen build.
`--persistent --name GROUP` saves a launch for manual reuse;
`--detach` returns when processes start, before HTTP readiness is guaranteed.
See [Orbit](orbit.md) and the [multi-host guide](multi-host.md). `flare orbit`
and `flare agent` are implemented in Unix builds; Windows builds reject them.

For MSVC cross-compilation, native Windows builds, and GPU compatibility
requirements, see [Windows serving](windows.md).

The native device ordinal follows CUDA's visible device enumeration. Optional
`--api-key-file PATH` supplies authentication at launch. Loading requires
the core's GPU architecture and sufficient GPU and mapped host memory.
Recorded addresses must be available; an address collision fails startup.
The core records prepared concurrency, the available prefill and speculation
graphs, and maximum virtual extents for cache storage. `--max-concurrency N`
and `--mtp-draft-tokens N` select supported reductions at load time;
`--mtp-adaptive-verification` and `--no-mtp-adaptive-verification` select the
verification policy. Core defaults fill omitted settings; explicit
startup settings win. Execution ABI labels do not gate loading; engine upgrades
preserve previously supported model cores, ignoring any `COPY_DRAFT` graphs
present in a core. Omitted capacity flags use core
defaults. Only selected graphs and required kernels load. Continuation rows and KV pages receive physical
storage according to those selections and available GPU memory.

### GPU graph latency benchmark

`ignition bench` prepares the target and draft checkpoints, captures the selected
graph catalog, and measures complete speculative GPU rounds with CUDA events.
It opens no HTTP listener and exports no core. Supported recipes are
Qwen3.8-27B DFlash2 and Nemotron Bolt LiLiCorr on one local GPU, and
Kimi K3.1 Pro DSpark on sixteen local GPUs. Tensor-parallel samples report the
slowest rank's graph duration. Every rank finishes restoring request, cache,
recurrent, and sampling state before the timed graph starts.

```sh
.venv/bin/ignition bench qwen3.8-27b --gpus 0 --output /tmp/qwen38-rounds.json
.venv/bin/ignition bench qwen3.8-27b --gpus 0 \
  --batches 1,4 --contexts 2048,8192 --warmup 5 --repetitions 20 --seeds 3,7,11
.venv/bin/ignition bench qwen3.8-27b --gpus 0 --prefill \
  --prefill-chunk-size 4096 --contexts 0,4096 --output /tmp/qwen38-prefill.json
.venv/bin/ignition bench kimi-k3.1-pro --gpus 0-15 \
  --batches 8 --max-concurrency 8 --verify-width 8 --contexts 8192 \
  --speculative-token-capacity 64 --online-mxfp8 \
  --autotune-effort default --output /tmp/kimi31-rounds.json
.venv/bin/ignition bench nemotron-bolt-24gb --gpus 0 \
  --batches 1 --max-concurrency 1 --verify-width 8 --contexts 4096 \
  --output /tmp/nemotron-bolt-rounds.json
```

| Flag | Meaning | Default |
|---|---|---|
| `--prefill` | Measure one exact prefill chunk graph instead of a speculative round | off |
| `--prefill-chunk-size N` | Prepared prefill capacity; with `--prefill`, the exact timed chunk size, a positive multiple of 128 | Configured or recipe value; Qwen3.8-27B defaults to `4096` |
| `--batches LIST` | Distinct comma-separated request batches selected from `1,2,4,8`; prefill and verification prefixes require `1` | `1,2,4`; `1` with `--prefill`, `--speculation-study`, or `--verify-prefixes` |
| `--contexts LIST` | Distinct consumed context lengths before each measured graph, multiples of 128; prefill also allows zero | `512,2048,8192,16384`; `0` with `--prefill`; `8192` with `--speculation-study` |
| `--verify-width N` | Target tokens per request, including the pending token; `8,16`, or `8,13,16` with `--speculation-study` | `8` |
| `--verify-prefixes LIST` | Single-request packed prefixes measured from shared context, within `--verify-width`; proposal count remains fixed above prefix one. Cannot accompany `--prefill` or `--speculation-study` | unset |
| `--study-widths LIST` | Prepare selected widths from `8,13,16` together and measure each from shared prefilled state; requires `--speculation-study` and replaces `--verify-width` and `--mtp-draft-tokens` | unset |
| `--speculation-study` | Measure private single-request speculative graphs without native completion publication or export | off |
| `--warmup N` | Positive count of untimed restored rounds per case and seed | `5` |
| `--repetitions N` | Timed restored rounds per case and seed | `20` |
| `--seeds LIST` | Distinct input and sampling seeds | `0,1,2` |
| `--output PATH` | JSON destination for configuration, device identity, per-case statistics, and raw samples | None; table still prints |

The default matrix contains twelve cases: each batch at each context, with
verification width eight and aggregate target rows `P = B × 8`. Seven draft
tokens plus one pending token form each request's verification block. The
speculative token capacity is 128 unless configuration or an explicit flag
overrides it. Preparation accepts the normal GPU, memory, cache, compiler,
autotuning, precision, and overlap settings. Omitted concurrency defaults to the
largest selected batch; configured and explicit capacities must cover it.
The prepared request capacity is the largest selected batch. JSON distinguishes
that capacity from the concurrency requested through configuration or flags and
includes the operator configurations selected during preparation.
`--no-mtp` applies only with `--prefill`. Mixed prefill and prompt-logprob graphs
are unsupported.

For Kimi K3.1 Pro, compare packed verification prefixes without loading weights again:

```sh
.venv/bin/ignition bench kimi-k3.1-pro --gpus 0-15 \
  --mtp-draft-tokens 7 \
  --batches 1 --max-concurrency 1 --verify-prefixes 1,4,6,8 --contexts 8192 \
  --speculative-token-capacity 8 --prefill-chunk-size 4096 --online-mxfp8 \
  --autotune-effort default --output /tmp/kimi31-verification-prefixes.json
```

Each prefix restores the same request, cache and sampling state before replay.
For prefixes four, six and eight, the learned draft generates and samples all
seven proposals, then verifies the selected prefix. The graph
retains logical width eight while physical target rows are four, six or eight.
Prefix one uses the width-one serving graph: it omits proposal generation but
updates draft context, so it is not a target-only model measurement. JSON records
the executed draft-forward size and acceptance separately from replay latency.

Kimi K3.1 Pro and Nemotron Bolt support verification widths through eight.
Their selected catalogs contain the requested speculative rounds and the
initialization and prefill graphs needed to establish their contexts. Vision weights retain their configured
residency, while image graphs are omitted from this text benchmark.

For fifteen drafts plus the pending token, select `--mtp-draft-tokens 15` or
`--verify-width 16`. Specifying both requires matching values. This measures the
native width-sixteen graph, including verification, commit, and completion
publication, with core-defined ABI 6 completion capacity:

```sh
.venv/bin/ignition bench qwen3.8-27b-qad --gpus 0 \
  --batches 1 --max-concurrency 1 --contexts 4096 \
  --mtp-draft-tokens 15 --verify-width 16 --speculative-token-capacity 16 \
  --online-mxfp8 --draft-head-quantization mxfp8 \
  --output /tmp/qwen38-depth15-rounds.json
```

`--speculation-study` requires Qwen3.8-27B DFlash2. Batches and concurrency must be one; the default
context is 8192. Widths 8, 13, and 16 prepare respectively 7, 12, and 15 drafts.
The effective DFlash2 proposal block equals the selected width, independently
of the checkpoint's eight-token block declaration. Weights and checkpoint
configuration remain unchanged. For example:

```sh
.venv/bin/ignition bench qwen3.8-27b-qad --gpus 0 --speculation-study \
  --contexts 8192 --batches 1 --max-concurrency 1 --verify-width 13 \
  --mtp-draft-tokens 12 --speculative-token-capacity 64 \
  --online-mxfp8 --draft-head-quantization mxfp8 \
  --warmup 5 --repetitions 20 --seeds 0,1,2 --output /tmp/qwen38-study13.json
```

For a depth comparison with shared preparation, replace `--verify-width 13
--mtp-draft-tokens 12` with `--study-widths 8,13,16`. All selected graphs share
weights, one tuning session, a native prefill graph, and a pool sized for the
largest width. Each context and seed is prefilled once with an output budget of
twice the largest width. Every measured width restores that same request, cache,
recurrent state, and all proposal/target RNG state before replay. JSON records
shared sampling defaults, each sample's initial pending token and generation,
and each graph's effective block. Independently prepared single-width runs can
select different kernels and produce different prefill state; their acceptance
counts do not isolate the effect of depth.

Study graphs retain full draft generation, target verification, rejection
sampling, request and recurrent-state commit, draft-context update, and saved
hidden-state update. Caller-owned tensors expose their results; the timed graph
omits native completion-record publication. Study graphs have private capture
and compilation identities and cannot produce native core metadata. Native
exports declare the completion capacity required by the recipe's verification
catalog;
ordinary round benchmarks use width eight. Establish a width-eight study control
before comparing deeper studies; native and study latencies have different
publication boundaries.

JSON identifies study timing as `cuda_graph_speculation_study_latency_ms`, with
`native_completion_publication=false` and per-case `effective_draft_block`. Each seeded
sample contains one `acceptance` observation from a separate untimed diagnostic
graph: offered and accepted draft counts, committed draft and emitted token counts
after clipping, emitted token IDs, and cumulative acceptance probabilities along
the sampled proposal chain. `acceptance.observation_source` identifies whether that
diagnostic graph was compiled. The timed graph contains no diagnostic output copies.
Restored timing repetitions reuse the same RNG draw and are not independent
acceptance observations. Each timed replay records its actual committed emitted
token count in `emitted_counts`. `useful_tokens_per_gpu_second` divides the median
of those counts by the median graph time and converts milliseconds to seconds;
it does not measure serving throughput. Three default seeds provide an initial
screen, not a robust acceptance estimate.

With `--prefill`, each request has `context + chunk` prompt tokens. Admission
and the preceding context run outside timing; each measured replay processes
the final chunk and samples its pending token. For example, chunk 4096 at
context 4096 measures positions 4096–8191 after an untimed 4096-token prefix.
The selected graph has exactly the requested token capacity, without padding
to a larger bucket. Preparation includes that capacity and any smaller capacity
needed for a prefix remainder, and omits decode and speculative round graphs.
Complete-forward Inductor compilation is enabled by default; `--no-compile`
retains the diagnostic uncompiled capture path and JSON records
`configuration.compiled_forwards`.

Prefill timing includes target computation, vocabulary projection, sampling,
state commit, and DFlash2 context assimilation when speculation is enabled.
Use `--no-mtp` to omit the draft model and its context work. `--verify-width`
does not apply to prefill. The request and every persistent cache are restored
before each replay, outside timing. JSON uses metric
`cuda_graph_prefill_latency_ms` and records `chunk_tokens` and
`context_tokens` for each case; the table reports chunk and preceding context.

Each speculative case starts from a real tokenized and prefilled context. Context length
counts consumed positions before the pending token. Complete cache and
speculative state restoration occurs outside CUDA timing before every round.
A same-device snapshot retains one additional complete mutable-state copy
(about 3.8 GiB for the default matrix); weights and disposable scratch are not
duplicated. Snapshot allocation and copies occur outside the measured interval.
Benchmark requests use the supported `ignore_eos` stop policy to preserve fixed
round widths: sampled EOS tokens remain real pending and accepted tokens, while
EOS does not end the request. Sampling, proposal probabilities, and acceptance
are unchanged. JSON records `ignore_eos: true`.
Timing includes draft proposals, target verification, vocabulary projection,
sampling, and state commit. Preparation, context prefill, state restoration,
native scheduling, and HTTP are outside the measured interval.

The table reports each case's median and interquartile range in milliseconds.
The aggregate is the equal-weight arithmetic mean of case medians, with lower
values better. Equal weights describe matrix coverage rather than production
traffic. JSON retains every sample by seed. Progress prints after each seed and
updates `--output` with device identity, preparation configuration, and available
raw samples. Successful results have `status: complete`. A failed run preserves
partial samples with `status: incomplete`, its failure, and per-case completion
flags; it has no aggregate score. Scores from different GPU classes
remain separate. These measurements support graph optimization; serving
throughput and comparisons against other runtimes require exported
cores running through `flare run`.

## 3. Parameters

### 3.1 Ignition command-line flags

`export` and `debug-serve` accept the preparation flags below. `export` publishes a
directory entry in the shared model cache. Listener flags apply only to
`debug-serve`; native core serving uses `flare run` flags.

| Flag | Meaning | Default |
|---|---|---|
| `MODEL` | Alias such as `qwen3.8-flash`, Hugging Face repository id such as `org/name` or `org/name@revision`, or checkpoint directory | `defaults.model` |
| `--gpus LIST` | Indices relative to `CUDA_VISIBLE_DEVICES` when set, otherwise NVML indices: `0`, `0,1`, `0-3`. The count is the tensor-parallel size and must be one the recipe supports. | First GPUs that fit |
| `--max-concurrency N` | Maximum simultaneously active requests, 1 through the recipe's limit | `defaults.max_concurrency`, else the recipe default |
| `--host ADDR` | Listening address. `debug-serve` only. | `server.host`, else `127.0.0.1` |
| `--port N` | Listening port. `debug-serve` only. | `server.port`, else `8000` |
| `--verbose` | Per-phase detail on stderr | off |
| `--config PATH` | Configuration file | `~/.config/flare/config.toml` |
| `--image-concurrency N` | Maximum active image requests, 1 through the concurrency limit; vision recipes declaring `VisionParameters` only | The smaller of 4 and `--max-concurrency` |
| `--no-weights` | Export only when exact stored-data blobs are cached. `export` only. | Off |
| `--reuse-weights` | Reuse the cached default version's weight hashes and mappings without reading live or cached weight payloads; requires matching checkpoint and prepared layouts. `export` only. | Off |
| `--publisher-key PATH` | Public publisher profile authenticating the cached weight source; repeatable. `export` only. | Embedded profiles and the local development profile |
| `--repo-id NAMESPACE/REPOSITORY` | Hugging Face target printed with the exported entry path. Export validates the identifier; the value is not stored in the entry and does not change its cache location. `export` only. | Recipe `export_repository` when declared; otherwise no target is printed |
| `--official-source URL` | Published repository URL under the configured publisher namespace | `[publishing] official_source` |

Normal export reuses matching cached weight payloads automatically after hashing
the live prepared weights. `--no-weights` retains that hashing and rejects cache
misses. `--reuse-weights` instead takes the prepared weight bytes from the model's
cached default version. The two flags are mutually exclusive. Weight loading,
tuning, compilation, and capture still run; graphs and initial state are exported
from that preparation.

Weight reuse requires signed metadata for the same recipe, checkpoint revision,
GPU architecture, and tensor-parallel size, with matching named weight views,
shapes, strides, packing, and checkpoint mappings. Allocations may move or be
renamed, but the relative placement of views sharing an allocation must match.
Missing payloads or incompatible metadata fail export. Live weight values are
not compared: the cached version supplies the authoritative weight bytes. Cached
payload contents are not rehashed; preexisting byte corruption is not detected
by this mode.
Engram embedding-table weights and scales are also reused, including TP row
partitions. Their vocabulary map, hash parameters, table geometry, encoding,
global scale, and shard partitions must match; buffer and event names follow
the prepared graphs.

Preparation flags are declared on each recipe's `RecipeParameters` hierarchy and
grouped in `MODEL --help` by capacity/compression, speculative decoding, and
advanced options. Core `ignition` owns the universal `RecipeParameters` fields
(`--max-concurrency`, `--prefill-chunk-size`, `--autotune-effort`,
`--compile-workers`, `--lock-gpu-clocks`, `--no-compile`, `--roce-ring`,
`--roce-chain`) and the four Helios `GraphOperation` ABI parameter groups
(`SpeculationParameters`, `VisionParameters`, `PromptLogprobsParameters`, and
`MixedPrefillParameters`). Recipes compose additional domain parameter groups
and subclasses (such as `--expert-scale-compression`, `--online-mxfp8`,
`--online-mxfp8-scope`, `--native-dense-activations`, `--no-stream-overlap`,
`--no-context-parallel`, `--dcp-size`, `--draft-head-quantization`,
`--draft-body-quantization`, `--markov-head-quantization`,
`--mla-compute-mode`, `--vocabulary-parallel-sampling`, `--row-shard-prefill`,
`--row-shard-attention`, `--force-moe-decode-a16`, and
`--shard-hyperconnections`) directly in the recipe package. Passing a flag that
the selected recipe does not declare fails with a usage error naming the flag
and alias. Recipe values apply when flags are omitted; explicit flags take
precedence.

| Flag | Meaning | Default |
|---|---|---|
| `--prefill-chunk-size N` | Most prompt tokens processed in one prefill step, aligned to the recipe's chunk alignment. A larger chunk reaches a long prompt's first token sooner; while it runs, other active requests wait for their next token. Command line only. | The recipe's chunk |
| `--mixed-prefill` | Capture mixed prompt/decode graphs alongside separate graphs. Available on recipes declaring `MixedPrefillParameters` with concurrency of at least two; speculative methods whose `SpeculativeMethod` sets `mixed_prefill=False` reject it. Command line only; a core's catalog is fixed at export, so changing this flag requires re-export. | Disabled |
| `--prompt-logprobs` | Capture separate scored prefill graphs for raw prompt token logprobs. Available on recipes declaring `PromptLogprobsParameters`. See [the logprob contract](logprobs-design.md#prompt-scoring). Command line only. | Disabled |
| `--speculative-method METHOD` | Select the recipe's learned proposal method from the choices declared on `SpeculationParameters.supported_methods`. Command line only. Recorded in `PreparationManifest`; native serving replays the exported graphs. | Recipe declaration |
| `--no-mtp` | Disable multi-token speculation: load no draft model, keep no verification rows, and decode one token per step. Available on recipes declaring `SpeculationParameters`. | Speculation on |
| `--mtp-only` | Omit MTP-disabled prefill, decode, maintenance, and mixed graphs during preparation. Retain width-one speculative rounds and vision graphs. Requires positive draft depth; rejects `--no-mtp`. The core cannot load with native `--mtp-draft-tokens 0`. | Capture both execution modes |
| `--mtp-draft-tokens N` | Most draft tokens verified in one round; see `MODEL --help` for its limit. Verification capacities cover counts from 0 through `N` within the speculative token capacity. Each complete speculative program records its actual proposal depth independently of target width and aggregate rows. Prefix selection uses measured complete-program cost and completed acceptance or confidence. Zero retains draft state with width-one execution; `--no-mtp` excludes draft weights and state. | Recipe declaration |
| `--speculative-token-capacity N` | Maximum physical target-token rows in wider speculative graphs; width one covers every request bucket. Applies to every recipe declaring `SpeculationParameters`. Command line only. | Recipe declaration (or derived from concurrency and draft depth when omitted) |
| `--speculative-graph-budget N` | Maximum packed round graphs to capture, independently of physical target-token rows. Excludes mandatory width-one and ordinary graphs; requires packed learned speculation at positive draft depth. Must cover both physical-row endpoints for every eligible request bucket in `BATCH_CAPACITIES` (at least 18 at concurrency 32 with 128 target rows, or 20 at concurrency 64). Command line only. | Recipe declaration (64 for packed recipes) |
| `--no-mtp-adaptive-verification` | Default to fixed-width serving. Capture includes every smaller width within the speculative token capacity. GPU confidence allocation requires adaptive selection; host-allocated ragged programs support fixed selection. | Adaptive |
| `--language-model-only` | Prepare no vision encoder and serve text only, as vLLM's flag of the same name; requests with images are rejected and the encoder's weights, scratch, and graphs become KV pages. Available on recipes whose `VisionParameters` marks a separable encoder. | The recipe's image support |
| `--autotune-effort off\|default\|audit` | Kernel search effort. Off uses heuristics without races; default races the candidates that pass each kernel family's performance exclusions; audit lifts those exclusions and races every legal candidate, to check that the default search prunes no winners. Overrides `[preparation] autotune_effort`. | Default |
| `--lock-gpu-clocks` | Lock each tuning GPU at its maximum supported graphics frequency during b12x and Inductor autotuning, then reset driver clock defaults. Frozen warmup, capture, and serving remain unlocked. Requires root or noninteractive sudo access to `nvidia-smi`. Command line only; inactive with `--autotune-effort off`. | off |
| `--compile-workers N` | CPU compiler process budget per host, divided among local preparation ranks and bounded by available RAM and device memory. Applies to b12x kernel compilation and complete-forward compilation. Overrides `[preparation] compile_workers`. | Automatic |
| `--tuning-gpus LIST` | Local kernel-tuning GPUs. Start with the serving GPU list, then append complete replicas of that TP group on matching hardware. Serving TP size stays fixed. Command line only; cannot be combined with multi-host `--ranks`. | Serving GPUs |
| `--no-compile` | Development only: capture graphs without compiling forwards. A recipe never sets it. | off |

Recipe-specific parameters (such as expert scale compression, online MXFP8 conversion, draft quantization, context parallelism, stream overlap, MLA arithmetic, vocabulary-parallel sampling, row-sharded prefill/attention, MoE decode precision, and sharded hyperconnections) are command-line only and documented in `ignition export MODEL --help` and [model preparation](model-preparation.md). Every resolved `RecipeParameters` value serializes directly into `PreparationManifest` (`parameters` and `reproduction_args`), emitting only parameters declared by the selected recipe.

`--no-mtp` excludes explicit speculation flags and any recipe parameters marked `requires_speculation`. The `Select GPUs.` startup line summarizes the active settings emitted by each parameter group's `status_parts` hook (such as `up to N draft tokens`, `exactly N draft tokens`, `branches serialized`, or `expert scales csf`).

Gemma 4 defaults to four concurrent requests and six speculative target-token
rows, and Muse Spark to four concurrent requests and 32 target-token rows. Other
recipes default to 32 concurrent requests and 128 target-token rows.
Qwen3.8 Flash and GLM 5.3 use rectangular catalogs covering five
drafts through batch 16, four at batch 24, and three at batch 32. Step-5's
rectangular catalog covers its full three-draft depth at batch 32. Qwen3.8 27B, DeepSeek V4/V4.1,
MiMo V2.6 Pro, MiMo V2.6 Pro, Kimi K3, Kimi K3.1 Pro, Nemotron Bolt, MiniMax M3.1, and Muse
Spark use packed catalogs with a default
budget of 64 round graphs plus width-one continuations. Each recipe selects
its proposal and prefix-allocation mode.
DeepSeek V4.1 defaults to seven draft tokens, concurrency 32, a 4096-token
prefill chunk, 128 physical target rows, and at most 64 packed round graphs,
with packed GPU prefix selection.
Its catalog contains combined proposal/allocation/verification rounds and
width-one graphs; ordinary graphs serve `--mtp-draft-tokens 0`.
The [model preparation guide](model-preparation.md#deepseek-v41-flash) defines
the packed capacity selection. The row cap bounds target work and storage;
raising it permits longer aggregate prefixes at larger batches. The independent
graph budget controls catalog density between each batch's smallest wider round
and its maximum physical extent. Width-one and ordinary graphs do not consume
that budget. Budgets below the required endpoint count (two per eligible request bucket in
`BATCH_CAPACITIES`, e.g., 18 at concurrency 32 with 128 target rows) fail during
planning; budgets above the number of distinct valid capacities capture every
capacity.
In export/conversion examples, `CACHE_ENTRY` is the directory path printed by
`ignition export`. For eight requests with five drafts each, this example limits
physical target capacity to 24 rows while retaining six-token per-request prefixes:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --max-concurrency 8 --mtp-draft-tokens 5 \
  --speculative-token-capacity 24
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek41-tp4-c8-packed24.safetensors
```

Packed cores require adaptive execution at their captured draft depth, or
`--mtp-draft-tokens 0` for ordinary execution. Native serving uses all captured
packed capacities by default. Prefer `--mtp-max-verification-token-budget N` to
retain every captured capacity at or below a ceiling. This example limits the
24-row core above to at most 16 target rows per round:

```sh
./flare-cli/target/release/flare run \
  /data/flare-runtime/deepseek41-tp4-c8-packed24.safetensors \
  --gpus 0,1,2,3 --mtp-max-verification-token-budget 16
```

For a controlled comparison, replace the maximum flag with
`--mtp-verification-token-budget 16` to select one exact captured capacity per
batch, bounded by that batch's full prefix extent. The exact and maximum flags
are mutually exclusive and require a packed adaptive catalog.

A catalog containing only combined packed rounds and width-one continuations
allows a runtime row budget below the selected padded batch capacity. Batches
without a retained combined round use their width-one graphs. For the default DeepSeek V4.1 catalog (concurrency 32, 128 target rows, and 64
packed graphs across the nine request buckets 1, 2, 4, 6, 8, 12, 16, 24, and 32),
a maximum budget of eight retains every captured combined capacity at or below
eight across batches 1, 2, 4, and 6, while batches 8, 12, 16, 24, and 32 retain
width-one execution. An exact budget of four retains batches 1 and 2 at four
rows each, while batches 4 through 32 retain width-one execution. At least one
combined round must remain, and an uncaptured exact capacity fails selection.

Every speculative catalog contains complete generation programs identified by
B/D/W/P: request capacity, actual proposal draws, per-request target capacity,
and explicit aggregate target rows. No standalone proposal or verification
operation is loadable. Exact host lengths support fixed ragged selection; GPU
confidence allocation requires adaptive selection. Missing required capacities
fail before GPU initialization.

DeepSeek V4.1 defaults to BF16 MLA arithmetic. `--mla-compute-mode auto`
lets b12x choose arithmetic. Packed KV storage remains unchanged, and compatible
kernels still autotune. To use automatic MLA arithmetic with the recipe's
capacity defaults:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 --mla-compute-mode auto
```

The arithmetic choice applies to target, prefill, and draft attention and is
fixed in the exported graphs. Changing it requires another export.

CPU compilation and GPU tuning have independent controls. For a TP1 core,
`--gpus 0 --tuning-gpus 0-3 --compile-workers 24` uses four GPUs to benchmark
disjoint candidate subsets and at most six CPU compiler processes per tuning
replica. Each replica loads the model and its preparation storage; only the
serving GPU captures graphs. Helpers exit after tuning, allowing forward
compilation to use the full host CPU budget, bounded by memory. Compiler
processes dispatch b12x compilation without opening CUDA contexts; complete
forward workers also use the owning rank's GPU for Inductor preparation.

For TP2, `--gpus 0,1 --tuning-gpus 0-5` creates three independent TP2 groups.
Corresponding ranks share candidate results while collectives stay within each
replica. The resulting core still contains two ranks. Additional GPUs must
match the corresponding serving GPU model and have enough free memory for a
replica. Both GPU lists use `CUDA_VISIBLE_DEVICES` ordinals.

Without these flags, preparation sizes workers automatically and tunes on
the serving ranks, locally or across hosts. On integrated GPUs such as DGX Spark,
CPU and GPU allocations share one memory budget. Multi-host preparation keeps
its rank coordination, candidate sharing, and compiled-forward distribution;
`--compile-workers` sets a separate budget on each host. Local tuning replicas
are selected only by `--tuning-gpus`.

Every Ignition command accepts `--config`.

Multi-host `ignition export` and `ignition debug-serve` transfer checkpoint tensor
ranges and prepared export payloads over the discovered CX7 fabric interfaces.
Direct cables between two ranks and switched fabrics use direct peer TCP
connections. `--roce-ring` selects forwarding through rank neighbors for a
physical ring. `--transfer-streams N` selects 1 through 64 concurrent payload
streams per peer (default 8), split across the available rails in either topology.
Each rank owns its transfer helper; preparation requires no Orbit agents,
controller files, pairing, or route signatures. The shared preparation token,
read from `[preparation] checkpoint_token_file` (default
`~/.config/flare/agent.token`), authenticates checkpoint and export frames end
to end without encryption. Peer ranks run `ignition join`. Multi-host export
requires the checkpoint in rank zero's hub cache; it does not download it.
Metadata, endpoint exchange, and coordination use the rank rendezvous.
See [checkpoint preparation](multi-host.md#prepare-the-core) for credentials,
buffer bounds, and rendezvous traffic.

#### Development without core export

`ignition debug-serve` is for diagnosing model and preparation faults. It is
not intended for actual serving or apples-to-apples performance comparisons
against other runtimes. Use `ignition export` and `flare run CORE` for those
workflows. This restriction applies to native, `--direct`, and `--eager` modes.

For diagnosis, `ignition debug-serve` prepares graphs and hands them directly to
Helios in the same process. It requires a cached checkpoint and a Heliopause
build with the `qualification` feature. Requests execute in Rust without Python
callbacks. This command skips core export and reload; weight loading, kernel
tuning, compilation of missing forwards, and graph capture still run.
Diagnostics retain the bounded cache backing allocated during preparation.
Use an exported core for long-context capacity tests; native core loading
sizes the serving cache from the memory available after loading the model.

`ignition debug-serve --direct` schedules each step in Python and replays the
captured graphs without Helios, so it needs no `qualification` build; `--eager`
and `--graph-times PATH` apply only with `--direct`. See
[direct execution](direct-execution.md). `--prefix-cache-states N` is a
`debug-serve`-only advanced flag that fixes the number of cached request states
kept resident for prefix reuse; by default the plan sizes it from free memory.

Select idle serving GPUs explicitly. Tensor-parallel preparation distributes
forward compilation across the ranks within their memory budgets. Compiler
workers release their CUDA contexts before cache storage is materialized.
Build the extension once, then start a TP2 DeepSeek V4 development server
with recipe defaults:

```sh
uv pip install --python .venv/bin/python --no-deps ./heliopause \
  --config-settings 'build-args=--features=qualification'
.venv/bin/ignition debug-serve deepseek-v4-flash --gpus 0,1
```

Rebuild the extension after changing its Rust code. Python recipe and component
changes require preparation again but no Rust rebuild. Validate the chosen
configuration through an exported core before publishing native-serving
performance results.

The `deepseek-v4-flash` alias selects the lossless MXFP4-CSF checkpoint
`local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`.
The `deepseek-v4.1-flash` alias selects `deepseek-ai/DeepSeek-V4.1-Flash-1017`,
with CSF compression of its backbone and DSpark MXFP4 expert scales by default.
`--expert-scale-compression native` preserves native scales during preparation.
Compressed routed-expert scales remain in GPU memory. Serialized layers reuse scale buffers by expert geometry;
b12x prepares the scales needed by its selected MoE kernel before execution.
Kernel autotuning uses the selected effort across the supported execution plans.

DeepSeek V4.1 development serving keeps the complete Engram tables in shared
RAM. Allow about 189 GiB of host RAM, in addition to preparation and serving
memory. Rank zero loads the checkpoint spans once and shares their descriptors
with the local ranks. Requests gather rows from RAM without reading the
checkpoint files or calling Python. Each rank owns its delivery staging and
CUDA events. This development path supports ranks on one Linux host and uses
RAM only.

With four serving GPUs, run:

```sh
.venv/bin/ignition debug-serve deepseek-v4.1-flash --gpus 0,1,2,3
```

The command prepares and captures graphs, loads the RAM tables once, and starts
Helios directly. It does not write or reload a runtime core. The extension
build above is required once; model edits reuse cached kernel and forward
artifacts where their prepared computation is unchanged. Use an exported core
for final native performance validation: development ranks run in separate
processes with separate delivery staging, while the native CLI shares staging
between its rank threads.

For export, conversion, and native serving, use the
[DeepSeek V4.1 workflow](model-preparation.md#deepseek-v41-flash).
[Re-exporting with cached weights](model-preparation.md#re-exporting-with-cached-weights)
shows how to rebuild a compatible core with `--reuse-weights`.

### 3.2 Native serving flags

`flare run --scheduler-policy balanced` is the default and balances token
throughput with output cadence. For throughput-oriented serving, use
`flare run model.safetensors --gpus 0,1,2,3 --scheduler-policy throughput`.
This preference retains token-service fairness and can produce longer gaps
between larger output bursts. It uses the core's captured graphs.
Both policies retain terminal-retirement value and urgency. The independent
`--scheduler-terminal-value VALUE` (default 256 prompt-token units) and
`--scheduler-terminal-age-price PRICE` (default 1 value/ms²) override those
coefficients after policy selection. Values must be finite and nonnegative;
zero disables that term. Terminal age starts when termination is observed and
includes queued-work drainage. These are scheduling preferences, not deadlines.
The controls use the core's captured snapshot graphs and require no re-export.

`--scheduler-checkpoint-extra-work-fraction FRACTION` bounds optional checkpoint
work relative to productive request work. The default is `0.05`; values must be
finite and in `[0,1]`. It overrides
`[server] scheduler_checkpoint_extra_work_fraction`. Under a nonzero fraction,
an interior message endpoint before the prompt end is retained without charging
its split when the generation prompt opens a reasoning block
(`output.content.start == OutputStart::Reasoning`). Otherwise an interior
message endpoint serves as the conversation anchor only when splitting prefill
there adds predicted prefill work within the request's extra-work allowance
(reducing to zero added prefill work when the fraction is zero), and the
zero-split prompt end acts as the anchor when it does not.
When timing estimates are unavailable, a nonzero fraction keeps the last eligible
message endpoint as a best-effort anchor while zero falls back to the prompt end.
Zero snapshot capacity disables all checkpoint cuts. Any retained interior anchor
split, earlier messages, and a distinct prompt end share the fraction of estimated
uncached prefill work; a distinct terminal endpoint earns its allowance from
completed productive decode (allowing at most one in-flight zero-priced discovery
copy when no snapshot cost has been measured yet and the fraction is positive).
Extra work includes snapshot copies and additional prefill caused by
splitting chunks. Snapshot storage remains globally shared and reclaimable for
mandatory execution. This option requires no core re-export.

`flare run CORE` loads an exported file and reads host defaults from
`~/.config/flare/config.toml` using its Rust configuration reader. `--config PATH`
selects another file. Explicit flags override configuration values. `CORE` accepts a
local path or `MODEL[@VERSION]`. A model name resolves its selected version in
the Flare cache before any repository lookup. An unknown name can be a Hugging
Face repository ID with an optional `@revision`; Flare downloads its prepared
core before loading it. A
[serving container](container.md) distributes Flare and Helios without
Python or the CUDA toolkit. `flare --help` lists commands; `flare run --help`,
`flare run -h`, and `flare help run` describe every serving option, its defaults,
and accepted values.
Help also works after the core path and other options, without opening the
core or initializing CUDA. Options may precede or follow `CORE`;
value-taking options accept both `--option VALUE` and `--option=VALUE`.
Help exits with status 0; usage errors go to stderr with status 2. Its options are:

| Flag | Meaning | Default |
|---|---|---|
| `--publisher-keys PATH` | Additional JSON verification profiles; importing a key does not approve execution or verify identity | Embedded profiles, remembered keys, and the default development profile for development cores |
| `--dangerously-approve-key FINGERPRINT` | Explicitly approve this full lowercase SHA-256 key fingerprint; requires the matching publisher flag | Interactive first use or remembered trust |
| `--dangerously-accept-publisher NAMESPACE` | Accept this exact publisher namespace; requires the matching key flag | Interactive first use or remembered trust |
| `--trust-store PATH` | Persistent key/namespace acceptance file | `~/.config/flare/trust.toml` |
| `--verify-weights` | Verify the stored allocation and table ranges of the ranks served before loading model GPU resources | off |
| `--bypass-performance-check` | Skip Linux PCIe `TP > 1` host checks (`/proc/driver/nvidia/params` and IOMMU) after GPU initialization | off |
| `--gpus N[,N...]` | Selected GPUs in rank order; indices follow an inherited `CUDA_VISIBLE_DEVICES` list when present | First N visible GPUs for the core's N local ranks; one GPU per host for multi-host cores |
| `--host ADDR` | Listener IP address, IPv4 or IPv6 | `[server] host`, otherwise `127.0.0.1` |
| `--port N` | Listener port | `[server] port`, otherwise `8000` |
| `--served-model-name ALIAS` | Replace the core's serving aliases with this nonblank alias | Core aliases |
| `--api-key-file PATH` | File containing the serving API key; an empty file disables authentication | `[server] api_key`, otherwise no authentication |
| `--no-advertise` | Do not advertise the HTTP endpoint over mDNS | `[server] advertise`, otherwise a non-loopback listener is advertised |
| `--max-concurrency N` | Reduce concurrency within captured batch capacities | Model/default configuration, otherwise core default |
| `--kv-cache-limit concurrency\|context\|memory` | Bound shared KV history by prepared context times selected concurrency, one prepared context, or available memory | `memory` |
| `--memory-limit LIMIT` | Per-GPU occupied size (`30G`), free-memory reserve (`-30G`, including `-0G`), or fraction of total memory (`0.8`) | `[memory] reserve`, otherwise core serving reserve |
| `--mtp-draft-tokens N` | Reduce the maximum draft count; zero selects ordinary execution without draft generation, absorption, or draft-state maintenance | Core default |
| `--mtp-adaptive-verification` / `--no-mtp-adaptive-verification` | Adaptive or fixed selection among captured widths | Core default |
| `--mtp-adaptive-verification-alpha ALPHA` | Positive finite exponent on completed prefix-survival scheduling scores; below 1 favors longer verification prefixes | `1.0` |
| `--mtp-verification-token-budget N` | Select one exact captured packed verification capacity per batch | All captured capacities |
| `--mtp-max-verification-token-budget N` | Retain all captured packed verification capacities at or below a total-row ceiling | All captured capacities |
| `--embedding-table-storage disk\|ram` | PLE and Engram table storage; both modes deliver compact GPU rows | `disk` |
| `--embedding-table-cache-size SIZE` | Per-host RAM budget for cached disk-backed PLE/Engram rows, including the index, usage counters and miss workspace; accepts sizes such as `1G` or `2GiB`; `0` disables | `4GiB` on discrete GPUs; `1GiB` on unified-memory GPUs such as DGX Spark |
| `--embedding-table-resident-scales` / `--no-embedding-table-resident-scales` | Keep original embedding scale bytes in host RAM while weights remain on disk; adds to the row-cache budget | Enabled on discrete GPUs; disabled on unified-memory GPUs |
| `--no-embedding-table-prefetch` | Disable advisory host row-cache warming from graph-published lookahead mailboxes on disk tables | Enabled for disk tables with a row cache when the core declares `prefetch_buffer` |
| `--lossless-kv-compression off\|cpu\|gpu` | Lossless KV-cache checkpoint compression (`off` raw, `cpu` Zstd `ZKV1`, `gpu` core-embedded pure-CUDA rANS `GKV1`); see [prefix-cache-offload.md](prefix-cache-offload.md#0-lossless-kv-compression). | `[prefix_cache] compression`, otherwise `off` |
| `--prefix-cache-memory SIZE` | Warm host memory for prefix checkpoints and prepared inputs, such as `16G`; `0` disables warm retention | `[prefix_cache] memory`, otherwise `0` |
| `--prefix-cache-disk DIR` | Directory for prefix checkpoints and prepared inputs on disk | `[paths] prefix_cache`, otherwise disabled |
| `--prefix-cache-disk-limit SIZE` | Disk retention limit, such as `100G`; `0` disables | `[prefix_cache] disk_limit`, otherwise 10% of free space |
| `--prefix-cache-drain-on-shutdown[=DURATION\|on\|off]` | Drain host-memory records to local disk or to the pool at shutdown, optionally bounded by a duration such as `90s` or `2m`; the bare flag means `on`, and a value requires `=` | `[prefix_cache] drain_on_shutdown`, otherwise `off` |
| `--prefix-cache-max-age DURATION\|off` | Expire host records by time since last use | `[prefix_cache] max_age`, otherwise `off` |

The table omits flags specified elsewhere: `--config`, the scheduler flags above,
the multi-host flags in [section 2](#2-commands), the
[download options](#downloading-published-cores), `--embedding-table-workers`
below, and the `--prefix-cache-pool` flags in
[section 3.4](#34-configuration-boundaries).

`--mtp-adaptive-verification-alpha 0.5` scores each joint prefix-survival
probability `p` as `sqrt(p)` when choosing complete speculative programs
and packed budgets. `1.0` uses the probabilities directly; values above `1.0`
favor shorter prefixes. Confidence observations and token acceptance remain
unchanged. This serving option uses the core's captured graphs and does not enable
adaptive verification when fixed-width selection is configured.

`--embedding-table-workers 1|2|4|8` controls disk-reader workers.
Workers share 128 I/O slots and 8 MiB of direct-read staging per embedding table.
Windows defaults to four workers; other platforms default to one. Explicit worker
counts override the default. Large gathers use scoped helper threads, whose startup
cost is included in gather latency. Small gathers stay on the delivery thread.
Worker phase counters sum overlapping worker intervals and must not be subtracted
from elapsed gather time. RAM storage rejects this disk-only option.

Disk-backed embedding tables default to a 4 GiB host-RAM row cache per host,
or 1 GiB when any selected GPU shares host memory, as on DGX Spark. Explicit
cache sizes, including `0` to disable caching, override the hardware default.
RAM table storage and cores without embedding tables allocate no row cache
by default. An explicit nonzero cache requires disk storage and an embedding
table catalog. Each host shares its budget across embedding tables and local
tensor-parallel ranks. The loader commits cache memory before
sizing KV and continuation pools, so the cache uses part of the integrated GPU's
memory budget. The cache remains fixed in size while serving and warms
from requests each time the server starts.

`--embedding-table-resident-scales` loads the original scale plane into immutable
host RAM before KV sizing. Disk-backed tables enable this by default unless any
selected GPU shares host memory, as on DGX Spark. Explicit enable and disable
flags override the hardware default on each host. RAM table storage and cores
without embedding tables do not enable it automatically. It applies to every
table in the core's embedding catalog, including Qwen PLE and DeepSeek Engram. The loader uses the declared
weight and scale row sizes; it does not select behavior by model identity.
Weight rows remain on disk, and a row-cache miss reads
only the weight plane. The resident scale allocation is additional to
`--embedding-table-cache-size` and is included in the integrated GPU memory
budget. This option needs no re-export and requires disk table storage;
RAM table storage holds both planes in host memory. The metric
`flare_engram_resident_scale_bytes` reports the scale allocation separately from
the row cache.

Disk-backed embedding tables with a nonzero row cache automatically enable
advisory lookahead warming when the core declares per-table `prefetch_buffer`
mailboxes. Each table reader snapshots opaque next-chunk row IDs published by
the captured prefill graph before releasing `engram_ready` and warms the host
row cache in bounded micro-batches while the GPU computes, yielding immediately
to any ready or cancelled synchronous gather. Cores without `prefetch_buffer`
load and serve unchanged without warming. Pass `--no-embedding-table-prefetch`
to disable advisory warming explicitly. `/metrics` reports
`flare_engram_prefetch_rows_loaded_total` and `flare_engram_prefetch_errors_total`.

Ignition exports each recipe's canonical model name as its default serving
alias, such as `DeepSeek-V4.1-Flash`. Checkpoint selectors such as
`deepseek-v4.1-flash` select preparation inputs and configuration sections;
they do not set the advertised API name. A core serves the aliases embedded
when it was exported or edited, and generation responses carry the first
non-empty one.

`--served-model-name` changes the name advertised by `/v1/models`, accepted
for requests, and carried by generation responses. It replaces the core
aliases; the canonical model ID remains accepted and appears as the model
card's `root`. The override does not modify the core or change its identity.
`flare run` accepts numeric IPv4 and IPv6 addresses through `--host`; use an
unbracketed IPv6 address such as `--host ::1 --port 8001`.

A listener on a non-loopback address is advertised over mDNS/DNS-SD as an
instance of `_ai-gateway._tcp.local.`; a loopback listener, including the
default `127.0.0.1`, never is. `--no-advertise` disables the advertisement, as
does `[server] advertise = false`. The flag only disables: no flag advertises
an endpoint that the configuration file excludes. A peer rank accepts
`--no-advertise` and advertises nothing either way. The
[API reference](api.md#mdns-advertisement) specifies the advertised record and
its lifetime.

Selected concurrency and draft depth cannot exceed prepared capacity.
Concurrency three requires the batch-four bucket. Fixed host allocation selects
a supported captured width and retains width-one execution at every bucket.
Adaptive selection retains the permitted complete B/D/W/P programs. Actual D
cannot be inferred from W; an uncaptured draft-depth reduction fails explicitly.
GPU confidence allocation requires adaptive selection. Missing variants fail before GPU allocation. Continuation rows and
KV pages receive physical backing after graph upload, within fixed virtual
extents. Reducing execution state can leave more memory for KV pages.

### Runtime memory limits

`--kv-cache-limit memory` uses the remaining memory budget for KV.
`context` caps useful KV history at one prepared context; `concurrency` caps it
at one prepared context per selected active request. Concurrency three uses
three contexts even though its graphs use a batch-four bucket. Context means
prompt plus generated tokens. These modes leave `--max-concurrency` unchanged:
multiple shorter requests share the pool in `context` mode.

History caps round each context up to logical cache pages and add the selected
graphs' required private draft-page storage. They use the prepared context
ceiling before fitting the served context to physical memory. All modes remain
bounded by available memory and prepared virtual extents. The capped modes may
start with a smaller pool than their ceiling; their minimum is one history page
plus required draft storage per active request. The default memory mode has an
8,192-token-per-request startup floor. A pool below its minimum fails startup.
Prefix checkpoints borrow the shared KV backing and are evicted
under the shared policy in every mode.

`--memory-limit 30g` budgets at most 30 GiB for Flare on each selected GPU,
including loaded weights, graph and kernel setup, scratch, execution state,
and caches. `--memory-limit -30g` leaves 30 GiB free at startup.
`--memory-limit 0.8` uses 80% of CUDA-visible total memory as Flare's occupied
budget; it is not 80% of the memory currently free. Other processes still
constrain the actual available supply. Lowercase and uppercase size suffixes
use binary units, including `G`, `GB`, and `GiB`; occupied and reserve sizes
require a suffix. Bare numbers must be greater than zero and at most one. Zero,
negative fractions, nonfinite values, and overflowing sizes are rejected. Both
`--memory-limit -30g` and `--memory-limit=-30g` work.

An explicit memory flag or configured `[memory] reserve` replaces the default
serving reserve, driver margin, and integrated-GPU host and system reserves; no
additional hidden reserve is subtracted on top of an explicit limit. Without an
explicit limit, the core's serving reserve, driver margin, and (on integrated
GPUs) host allowance and system headroom apply. Integrated GPUs also count
resident host tables, embedding row caches, and prefix-cache host pools in the
same physical budget. Shared host memory is charged once per host. An occupied
cap smaller than known fixed resources fails before loading those resources.
The loader reconciles observed startup consumption after graph upload and before
allocating cache backing. Discrete occupied/fraction limits use NVIDIA NVML to
observe memory before CUDA context creation; Linux integrated devices use
`MemAvailable` instead.

These are startup sizing budgets, not OS-enforced quotas. Pools stay fixed
during serving; Flare does not resize them as other processes allocate memory.
Startup reports the requested policies, loaded footprint, per-rank cache
budgets, allocated KV tokens, and whether memory, the selected KV ceiling, or
prepared virtual extents limited the pool. TP ranks agree on a capacity each
can back. Runtime memory flags reuse the same prepared core and do not
alter preparation or captured graphs. They are absent
from `ignition export` and the diagnostic `ignition debug-serve` commands.

### Downloading published cores

```sh
flare download ORG/MODEL --gpus 0,1,2,3
flare run ORG/MODEL --gpus 0,1,2,3
flare download ORG/MODEL --revision gb10
flare run ORG/MODEL@gb202 --filename model.safetensors --gpus 0,1,2,3
```

These examples use `ORG/MODEL` as a repository placeholder. Repositories contain
prepared Flare cores, not source Transformers checkpoints. Hardware variants
are separate Hugging Face revisions named by NVIDIA GPU platform identifier
(Ampere `ga100`, `ga102`, `ga103`, `ga104`, `ga106`, `ga107`, `ga10b`;
Blackwell `gb10`, `gb100`, `gb102`, `gb10b`, `gb112`, `gb120`, `gb202`,
`gb203`, `gb205`, `gb206`, `gb207`, `gb300`). Automatic selection queries the
selected GPUs' PCI device identifiers through NVML without initializing CUDA,
falling back to CUDA compute capability for integrated Tegra GPUs (`ga10b`,
`gb10b`) that report no PCI ID. All selected GPUs must belong to the same
platform.
An unknown identifier or a driver unable to report it requires an explicit
revision. GPU selection follows `CUDA_VISIBLE_DEVICES` for both commands.
Revision detection runs in a short-lived process so NVML's worker threads cannot
overlap CUDA visibility changes. Without `--gpus`, it uses the first visible GPU.
After reading the core, `flare run` selects its required number of
local GPUs and narrows CUDA visibility before initializing the serving driver.
An explicit GPU list must match the core's local rank count.

An explicit `--revision` overrides `@revision` and hardware detection. It accepts
a branch, tag, or commit, and permits downloading on a machine without NVIDIA
hardware. For any platform revision beginning with `gb`, the shared CLI and
desktop downloader tries the corresponding `-tp1` revision if the initial revision
lookup returns HTTP 404; Ampere (`ga*`) revisions are not retried. Flare
downloads from the resolved commit and records it under the
requested revision for offline use. Flare excludes SHA-256 blob filenames and
`*-data-NN-of-NN.safetensors` companions when selecting the primary; multiple
primaries require `--filename`. Referenced companions resolve from the primary's
directory at that same commit. Offline resolution requires every referenced file.
Hardware selection does not infer tensor-parallel size or graph capacities from
filenames. The selected core must match the serving GPU count, topology, and
capacities; the native loader validates its contract.

`flare download` prints only the cached core path on stdout; resolution and
terminal download progress go to stderr. It does not load or execute the core,
or grant publisher trust. `flare run` applies signature checks and the
publisher-approval flow after resolution. An existing path, an absolute path, a
path starting with `./` or `../`, or a `.safetensors` path selects local serving.
Download options are rejected for local core paths.

Both commands accept these download options:

| Flag | Meaning | Default |
|---|---|---|
| `--revision REVISION` | Explicit Hub branch, tag, or commit | Recorded model origin, otherwise detected GPU platform revision |
| `--filename FILE` | Repository-relative prepared core filename | Sole primary `.safetensors` file |
| `--cache-dir PATH` | Parent for the shared Hugging Face download transport cache | Flare model cache |
| `--token-file PATH` | File containing a Hub access token (must exist and be non-empty when passed) | `HF_TOKEN`, then `$HF_TOKEN_PATH` / `$HF_HOME/token` / `~/.cache/huggingface/token` when present, otherwise unauthenticated |
| `--offline` | Resolve prepared cores only from the Flare model cache and skip the remote publisher identity check; make no network requests. Accepted with a local core path | Off |
| `--tensor-parallel N[,N...]` | Tensor-parallel deployments of the repository's core to install | The selected GPU count, or the core's sole deployment when neither `--tensor-parallel` nor `--gpus` is given |
| `--core-cache PATH` | Flare prepared-model cache directory | `paths.core_cache`, otherwise `~/.cache/flare/cores` |

Online acquisition uses the shared Hugging Face transport tree described under
[download cache](#download-cache), then installs the selected prepared
deployments in the Flare model cache. Repository snapshots are hardlinks into the
shared blob store, so resolved core files are directly readable and identical
bytes are stored once. The returned core is a leased Flare cache entry.

For payload-format cores with an unknown signing key, `flare run` and
`flare download` fetch `publisher.json` from the resolved repository commit and
verify the signed catalog before requesting import. The terminal disclosure shows
the fingerprint, namespace, profile URL, publisher identity status, and license.
Type the exact namespace to import the public profile and resume acquisition. Empty or mismatched
input cancels import. Unattended acquisition requires an explicit public profile
through `--publisher-keys PATH`; execution-approval flags do not import keys.

Imported profiles are stored in the trust file's `imported` list, separately from
execution approvals in `trusted`, and are available to the CLI and desktop client
when they use the same trust file. Import neither confirms publisher identity nor
accepts model execution or license terms. `flare run` still requires its separate
first-use acceptance, and online loads still enforce publisher revocation.
Existing trust files without `imported` remain readable; binaries that reject
unknown trust-file fields require a separate trust file after profiles are imported.

When a file is absent from a snapshot, Flare resolves its Hub ETag and size and
checks them against the blob namespace for that endpoint and repository.
Dependency planning resolves identities and sizes for the pinned commit in batch
through the Hub tree API, falling back to per-file `Range: bytes=0-0` probes for
any omitted path or when the tree endpoint is unavailable. An existing blob is
hardlinked into the snapshot without downloading its body, so revisions of one
repository share disk storage. Concurrent Flare downloads serialize the content
lookup and transfer on the content's lock file to preserve that sharing.

Dependency files with distinct content identities download concurrently across up
to eight file workers, ordered largest first, and paths that share one planned
ETag link to the completed blob without redundant transfers. Transfers negotiate
HTTP/2 over TLS (falling back to HTTP/1.1 when the server does not offer `h2`),
striped across 32 independent connection pools. Transfers resume a
partial file using HTTP range requests: when at least 8 MiB remain, Flare
fetches 4 MiB bounded ranges concurrently across a bounded sliding window (up to
32 streams for one file, 64 streams across active files) and appends completed
chunks sequentially so the partial stays a contiguous prefix, migrating a
stalled head-of-line chunk onto a fresh connection stripe once later chunks have
already finished. The first range
resolves any Hub redirect; subsequent ranges reuse that resolved URL directly
without sending the access token off-origin, and re-resolve from the repository
origin if an off-origin presigned URL returns `401`, `403`, or `410`. When fewer
than 8 MiB remain, or when the server answers the first range with `200` or an
unbounded `206`, Flare falls back to a single streaming range request. Every
transfer accepts only a response that describes exactly the bytes it supplies: a
`206` with `Content-Range` starting at the requested offset, within the requested
end for bounded ranges, and naming the file's declared length, or a `200`
carrying the complete body for an empty partial. A response that cannot be
appended reports the retained offset instead of replacing the saved bytes. Each
body response has a five-minute deadline; a deadline that interrupts received
bytes resumes from the new offset, and a transfer stops after five consecutive
attempts that add nothing. Revision resolution and file identity requests use
the same bounded backoff; authentication, missing repository or file, and
malformed-response failures are returned immediately. A file's identity is taken
from the repository response and never from a content host, so a CDN ETag cannot
change the cache identity; when a repository redirect already provides
`X-Repo-Commit`, `X-Linked-ETag` (or `ETag`), `X-Linked-Size`, and a valid
`Location`, per-file identity probes return without contacting the content host.
Redirect targets are resolved with standard URL reference resolution, followed
only for `http` or `https` without embedded credentials, at most six hops, and
the access token is sent only to the original scheme, host, and port.
Retries use bounded exponential backoff from 250 ms up to 10 s, extended to the
pause a `429` or `503` names in `Retry-After`, in either delta-seconds or
HTTP-date form, up to 60 s. A streaming response syncs its partial every 64 MiB or
five seconds. When the Hub ETag carries a SHA-256, the appended content is
verified against it; mismatched content is quarantined beside the partial and the
source is retried once before the acquisition fails. Content already retained in
the transport is hashed against the ETag's stated SHA-256 before it is reused; a
mismatch quarantines that file and downloads it again. An opaque ETag cannot
certify retained bytes, so signed core verification remains the authority: if
it fails, every transport byte is left intact and the error names the transport
root and how to inspect and reclaim it. Once the remote file set is
known, acquisition prints one advisory stderr line with the free space of the
transport parent and the model cache and the known remaining transfer size. A
filesystem whose free space cannot be queried prints `unknown`, which is distinct
from zero. Estimates never reject an acquisition.
A cached blob with an unexpected size or file type reports an error. Reuse
operates on complete files, without Xet chunk reconstruction. Core signature
verification occurs when serving.

A complete core file already present in the user Hugging Face cache is reused
without a transfer. The cache is `[paths].hub_cache` when configured and
`~/.cache/huggingface/hub` otherwise. Only the pinned commit's snapshot entry
qualifies: it must have the size the Hub reports and hash to the identity its
ETag states, which is the LFS SHA-256 (bare or `sha256:`-prefixed) for large files
and the Git blob identity for repository files tracked by Git; the verified bytes
are copied into the transport as an ordinary blob, so repository snapshots,
`models downloads`, and `gc --downloads` behave exactly as for a downloaded file.
Flare never creates, renames, links, locks, or changes permissions under the user
cache, and an abandoned copy is removed from the transport tree. A file with an opaque ETag or mismatched size or
identity is skipped with a warning and downloaded from the authoritative source.
`--offline` resolves Flare model-cache entries
only: it returns before a transport exists and never reads the user cache.

The download row's fraction and ETA describe only bytes the network must still
deliver: completed blobs, saved resume prefixes, certified user-cache files, and
content shared by several paths count once. Displayed transfer rate and ETA use
a rolling window over the active download phase so planning time does not depress
the reported rate. While any of those could still be
rejected and fetched instead — an unvalidated user-cache file, a content blob
whose stated SHA-256 has not been checked, or one identity naming two lengths —
the row shows transferred bytes and rate without a fraction or ETA, and a
completed acquisition reports the bytes it actually pulled as its total.

`flare run MODEL` leases the selected local default first. Locally exported
versions have no download origin and do not trigger repository lookup. A
version downloaded from Hugging Face retains its acquisition repository,
revision, filename, and TP selection independently of moving source references.
For an unqualified model name, Flare checks that recorded repository and revision
for updates, even when the repository differs from the signed model identity.
An unchanged commit requires no core transfer. A changed commit is acquired
and verified before the model default switches. An update naming a different
model is rejected. Failed checks or acquisitions leave the default unchanged;
`--offline` skips the check. Explicit `MODEL@VERSION` and core paths stay
pinned. `--revision` and `--filename` can override an unqualified HF-origin
model's source, but cannot override an explicit local version. A missing version
or default of a known local model is an error, not a repository lookup.

Successful downloads record repository, requested revision, resolved commit,
filename, TP selection, and the SHA-256 of the exact signed envelope authenticated
during acquisition in the Flare cache. Offline resolution uses those references
and verifies the selected entry's signatures and stored payloads. It never reads
or imports HF snapshots. A source record without an envelope digest is
readable but unbound; offline resolution rejects it with instructions to
refresh the source online or load a cached entry by explicit path. A bound record
whose entry envelope differs is rejected before the default changes. Automatic
filename resolution requires a preceding download that selected its filename
automatically; an explicit `--filename` resolves the corresponding recorded
core. Missing or evicted entries and unavailable TP deployments fail without
network access.
A branch resolves its last successfully acquired commit; requesting another TP
size cannot silently select an older commit. Cache paths and endpoint are
configured explicitly; native commands do not interpret `HF_HUB_CACHE` or
`HF_ENDPOINT`. Authentication checks `--token-file`, then `HF_TOKEN` (or
`HUGGING_FACE_HUB_TOKEN`), then `$HF_TOKEN_PATH`, `$HF_HOME/token`, or
`~/.cache/huggingface/token` so logged-in Hugging Face sessions automatically use
authenticated Hub connections.

### Core snapshots

`ignition export MODEL` publishes a prepared directory entry in the shared model
cache and prints its path. `--repo-id NAMESPACE/REPOSITORY`, or a recipe's
`export_repository` when the recipe declares one, names the Hugging Face target
that export validates and prints after the entry path; the target does not
change the entry. No recipe in `ignition/recipes/` declares `export_repository`.
For Qwen Flash:

```sh
ignition export qwen3.8-flash
ignition export qwen3.8-flash --no-weights
```

The cache holds the directory canonical form of each entry:

```text
~/.cache/flare/cores/
  blobs/<payload-id>.safetensors          # immutable payload objects
  blobs/legacy/<container-digest>.safetensors
  models/<model-key>/<version>/
    model.safetensors
    weights/layer-000.safetensors         # hardlink to a payload object
    deployments/<deployment>/rank-<n>/graphs.safetensors
  refs/<model-key>                        # selected default entry
  sources/<selector-sha256>               # download selectors to entries
  staging/                                # unpublished work
  locks/                                  # stable lock inodes
```

Payload object names hash the exact stored payload bytes, so entries and revisions
share one copy of each object through hard links. Entry companions keep readable
semantic names (`weights/…`, `deployments/…`) and are hard links to those objects,
never copies. The primary carries the signed manifest, the unsigned physical
locations, and any embedded frontend assets (such as the tokenizer and chat
template). Weight, executable, and state payloads live in companions.

Export always writes the directory canonical form in the cache.
`ignition convert CACHE_ENTRY --form packed --output FILE` writes a standalone
single-file core; `ignition convert CACHE_ENTRY --output DIR` writes a
standalone directory. `CACHE_ENTRY` is the path printed by export. Both forms use
the same metadata, payloads, signatures, and location records. Converting between them
needs no signing key or GPU. Conversion reports its work as the export does, on
standard error with elapsed time and byte counts: `Verify core`, `Verify stored
data`, `Write packed core` or `Write core companions`, and the final
publication of the destination. `Verify core` checks the metadata structure,
the commitment digests, and that every selected payload is present; conversion
does not authenticate signatures, which the loader does. `Verify stored data`
hashes each payload once against its signed identity and counts payload bytes.
The write phases count every byte written to the destination, including
container headers and alignment padding, so a finished write phase reports the
size of the files it produced. `--output` refuses an existing destination. A
destination on another filesystem is assembled by copying bytes, so those files
share no storage with the cache; a destination on the cache's filesystem shares
inodes where it can. Payload-format cores keep the semantic payload boundaries their export declared. No
command or configuration setting selects a size-sharding threshold.

Weight payloads are declared per semantic layer and stored as their own payload
objects; tuning-dependent layouts and residual initialization bytes form separate
payloads. Executable and state payloads are stored separately from weight
payloads. Whether a graph or capacity change leaves weight object identities
unchanged is an export-acceptance property for the supported recipes, not a format
guarantee.

For payload cores, `--no-weights` requires every stable and tuned weight
payload object the export names to be cached; a missing or changed weight payload
fails export before publishing the primary. Declared direct capture records no
allocation payload objects, so it needs no captured-allocation cache. Initial-state
payloads (residual state, module globals) and executable resources are not
weights: a graph or capacity change may produce new state and compressed executable
frames, which such an export writes normally.
The flag avoids temporary allocation files and duplicate weight writes. It
loads and prepares the checkpoint and reads captured storage to establish exact
content identity. Changed graph captures and compressed executable resources may
produce additional blobs. Regular exports also reuse matching cached payloads.

Multi-host preparation keeps the shared model cache on each host. Peers send
manifests; the coordinator requests only objects absent from its own cache and
holds leases on received objects until combining finishes. Native serving
distributes only the payload blobs needed by each rank and reuses blobs across
entries.

Convert an existing core without a GPU or private signing key:

```sh
ignition convert /models/existing.safetensors \
  --publisher-keys /keys/publisher.json
```

Conversion accepts payload-format cores and preserves their exact signed
bodies and payload bytes. Supply the public publisher profile for a production
core; the local development profile is loaded automatically. `--output`
selects a destination and `--form` selects packed or directory form. Without
`--output`, directory-form conversion installs the core as an entry in the shared
model cache and prints the entry path; `--form packed` requires `--output`.
Conversion
leaves its source intact. Conversion rejects logical-resource containers;
export them again with Ignition to obtain a payload core. Serving accepts
payload format 2 and signed format-4 and format-6 logical-resource containers,
with structural contract validation in both carriers. Execution ABI labels do not gate loading,
and engine upgrades preserve previously supported models.

The printed cache entry is self-contained and can be uploaded to its Hugging
Face repository with the Hugging Face upload client as either canonical form. Export
and conversion do not upload or change publisher trust. Removing an entry removes
its hard links; shared payload objects remain available for other entries, and
`flare models gc` reclaims objects nothing references.

### Editing core frontend metadata

`ignition edit` creates a development-signed copy of a payload-format core.
`--served-model-name NAME` replaces the served alias in every deployment while
preserving the canonical model identity. `--chat-template FILE` replaces the
prepared UTF-8 Jinja template. The native renderer validates its syntax and
message-boundary marks; templates for non-Jinja prompt encoders cannot be replaced.
At least one edit is required, and `--output` must not exist.

```sh
ignition edit /data/flare-runtime/model --output /data/flare-runtime/model-medium \
  --served-model-name nvidia/Qwen3.8-27B-NVFP4 \
  --chat-template /data/flare-runtime/chat-template-medium.jinja \
  --development-publisher /data/flare-runtime/development-publisher.json
```

The source stays unchanged. Stored weights, compressed kernels, CUDA graphs, and
execution capacities retain their exact bytes. Editing does not load a model,
compile, capture, or recompress executables. Companions are hardlinked on the same
filesystem and copied otherwise. Source signatures and structural metadata are
validated; unchanged weight bytes are not rehashed.

`--publisher-keys PATH` adds source public profiles and can be repeated.
`--development-publisher PATH` supplies a development source profile; it defaults
to `development-publisher.json` beside the configuration file. The output always
uses the local development key beside that configuration, regardless of configured
production publishing settings. Use `ignition sign` afterward for publication.

### Signing and local development

Final exports always carry signatures and zstd-compressed executable resources.
Configure published exports with all three values:

```toml
[publishing]
signing_key = "/private/flare-signing-key.pem"
namespace = "example-publisher"
official_source = "https://huggingface.co/example-publisher/MODEL"
```

The key must be an owner-only Ed25519 PKCS#8 PEM file. Encrypted keys prompt
for their passphrase in an interactive terminal; unencrypted keys are also
accepted. Runtime publisher profiles contain only the verification key.
`--official-source` overrides the configured repository URL. Setting any signing
identity field requires all three identity fields.

Payload-format cores keep their semantic payload boundaries in either
canonical form. Export, conversion, and signing write only this format.
See [core snapshots](#core-snapshots).

`ignition keygen` creates an encrypted production key and public profile.
`ignition key-password` changes the key's passphrase while preserving its identity.
`ignition sign` verifies and promotes an existing development core without
model preparation or GPU access. See [production signing](signing.md) for key
custody, commands, and core promotion.

`ignition combine CORE... --output DIR` writes one signed directory-form core
that keeps every deployment of the listed payload-format cores, such as the
tensor-parallel sizes of one model. It signs with `--signing-key`,
`--namespace`, and `--official-source`, each defaulting to its `[publishing]`
value; all three are required, and the local development key is not used. The
sources must already be signed under that namespace, so development cores are
promoted with `ignition sign` first. `--publisher-keys PATH` adds public profiles
that authenticate the sources and is repeatable. Sources must agree on model,
hardware, and publisher identity, frontend settings, sampling defaults, and
preparation inputs other than tensor-parallel size and capacities. Combining
needs no model preparation or GPU access, and `--output` must not exist.

With no publishing identity configured, Ignition creates and reuses
`development-signing-key.pem` beside its configuration file, with owner-only
permissions. It also writes `development-publisher.json` containing the public
verification profile. These cores use the explicit namespace and source
`local-development`, with no claim to be an official published checkpoint.
When `--publisher-keys` is omitted for a development core, Flare looks for
`~/.config/flare/development-publisher.json`. Explicit profile paths override
this lookup, and `--trust-store` does not relocate it. A missing default profile
leaves verification to embedded or remembered keys; an invalid profile is an
error. The key must match the core's signer and pass signature verification.

There is no unsigned runtime mode and no blanket approval for development keys.

Publisher identity, key, source, license, and verification disclosures appear
only on first acceptance of a signing-key fingerprint and publisher namespace.
On a terminal, the static startup banner prints before those disclosures and the
acceptance prompt. Remembered acceptance suppresses the disclosures, while
every load verifies signatures and executable resources.

Every signing key is verified the same way. On every load that is not
`--offline`, Flare fetches `publisher.json` from the root of the core's
signed official source on huggingface.co, the profile `ignition keygen` writes.
A file that lists the signing key under the core's namespace verifies the
identity. A file that exists but omits the key rejects the core with no
prompt and no override, remembered or not: the core was not signed by its
claimed publisher, or the key was revoked by removing it from the file. When
the file is absent, the repository is unreachable, or `--offline` is set, the
identity is unverified unless an earlier load confirmed it; loading then needs
the key from an embedded profile, `--publisher-keys`, or remembered acceptance,
and the disclosure names the reason. Embedded profiles and `--publisher-keys`
verify signatures only; they never confer a verified identity. Accepting a key
remembers its verification key and how its identity was established, so later
loads need no profile. A core downloaded from a repository other than its
signed official source prints a warning naming both on every load.

The disclosure names the model license the exporter recorded from the
checkpoint's model card, with a link to the license text in the repository.
Typing the publisher namespace agrees to the terms at that link and trusts the
signing key. The typed string must exactly equal the signed publisher namespace;
it records trust and license acceptance and is not executable key material.

To load a locally exported development core using the default public profile:

```sh
flare run model.safetensors --gpus 0
```

For a profile beside a custom Ignition configuration file or from another host,
pass its path with `--publisher-keys PATH`.

First interactive use requires typing `local-development`. For unattended
loading, supply both dangerous-approval flags with the exact fingerprint and
namespace. `flare trust revoke FINGERPRINT --trust-store PATH` removes acceptance;
omitting the path uses the default trust store. No official release key is
required for independent preparation and signing: a publisher is verified by
the `publisher.json` at its official source, as [production signing](signing.md)
describes. To test a production-signed core before publishing its key, pass
the `publisher.json` beside the signing key to `flare run --publisher-keys PATH`.

### 3.3 Configuration file

`~/.config/flare/config.toml`. All keys optional. Written on first export with
the resolved values present as comments.
Ignition and native Flare read this file; `--config PATH` selects another file.
An absent default file supplies no overrides; an explicitly selected missing
file or an invalid runtime setting is an error. Help does not read the file.

Native `flare run` applies `[server] host`, `port`, `api_key`, `advertise`, `thinking_token_budget`,
and `scheduler_checkpoint_extra_work_fraction`,
`[memory] reserve`, `[defaults] max_concurrency`, `[models.<name>] max_concurrency`, all `[prefix_cache]`
settings, and `[paths] prefix_cache`. Prepared-model acquisition and cache commands
use `[paths] core_cache`. Flags override these defaults, including explicit
zero limits and values equal to the built-in defaults. An empty `--api-key-file`
disables configured authentication; API keys are never forwarded as arguments.

Model overrides match the signed canonical model ID and serving aliases, independently
of the core filename and `--served-model-name`. Conflicting concurrency values
for matching names are rejected unless `--max-concurrency` supplies the value.
Configured concurrency must fit the core's prepared capacities.

`[publishing]`, `[preparation]`, `defaults.model`, and the checkpoint, kernel,
staging, and toolkit paths are preparation settings that native serving does not
read. `flare run` requires a core; it does not interpret an Ignition recipe
alias as a prepared core. `paths.hub_cache` selects only the user Hugging Face
cache that acquisition reads read-only; it does not select prepared-core
transport staging or the model cache.

Each Orbit node reads its own host configuration when its rank starts; saved group
options and explicit flags take precedence. `--config` on the controller selects
its local file, not a file on remote nodes. Every rank must use compatible serving
settings. `flare run --hosts` forwards resolved runtime options to its peer ranks.

```toml
[server]
host = "127.0.0.1"
port = 8000
api_key = ""                      # Empty: no authentication.
# advertise = false               # flare run: do not advertise a non-loopback listener over mDNS.
                                  # The desktop application advertises only when this is true.
# thinking_token_budget = 1536    # Optional default reasoning-token cap.
# scheduler_checkpoint_extra_work_fraction = 0.05  # Fraction of productive work for extra captures.

[defaults]
model = "qwen3.8-flash"
max_concurrency = 4

[preparation]
# compile_workers = 24           # Optional CPU process budget per host.
# autotune_effort = "default"     # off, default, audit.
# checkpoint_token_file = "~/.config/flare/agent.token"  # Shared token for multi-host preparation.

[memory]
reserve = "0"                     # GPU memory left for processes started later.

[prefix_cache]
memory = ""                      # Warm checkpoints and CPU inputs; empty or 0: no warm tier. Intake is additional.
drain_on_shutdown = "off"         # Pooled DRAM persistence: on, off, or a duration.
disk_limit = ""                  # Empty: 10% of free disk space when disk retention is enabled.
max_age = "off"                  # Expire host records by time since last use: off or a duration.
compression = "off"              # Lossless checkpoint compression: off, cpu, or gpu.

[models."qwen3.8-flash"]          # Per-model overrides of [defaults].
max_concurrency = 2

[paths]
hub_cache = "~/.cache/huggingface/hub"
kernel_cache = "~/.cache/flare/kernels"
core_cache = "~/.cache/flare/cores"
prefix_cache = ""                # Host checkpoint directory; empty: disk retention disabled.
export_staging = ""               # Rank files an export assembles from; empty: beside the core.
cuda = "/opt/cuda"                # Explicit CUDA toolkit directory for native builds.
```

Ignition keeps the configuration file schema static and host-oriented, and
rejects any section or key outside it. `[defaults]` accepts `model` and
`max_concurrency`; `[models.<alias>]` accepts `max_concurrency`; `[preparation]`
accepts `compile_workers`, `autotune_effort`, and `checkpoint_token_file`.
Recipe preparation options—including image concurrency, speculation method,
token capacity, graph budget, quantization, and layout flags—are controlled by
the recipe's `RecipeParameters` defaults and explicit command-line flags rather
than configuration-file keys. Native Flare ignores keys it does not use, except
in `[prefix_cache]`, where it accepts only `memory`, `disk_limit`,
`drain_on_shutdown`, `max_age`, and `compression`.

`[models.<alias>]` overrides `[defaults]`; flags override both.

Default request parameters, meaning the values a request receives for fields
it does not set, such as thinking, reasoning effort, sampling, and output
limit, have no configuration key or command-line flag other than
`[server] thinking_token_budget`.
Requests receive the checkpoint's template defaults, the recipe's manually
verified model-card sampling defaults, and the engine's output limit.
Sampling defaults are explicit core metadata; config-file sampling values
do not select them. Sampling requests are clamped to the core's inclusive
model-author ranges; parameters without ranges are fixed at their defaults.
The request controls the seed.

`memory.reserve` exists for one case: a process that starts after Flare and
needs GPU memory. Processes already running when Flare starts need no
setting, because supply is free memory rather than card size. Preparation records
it as the core's serving reserve. Native serving uses an explicit host configuration
value in preference to that recorded reserve.

The GPU prefix cache is derived. It holds model states at instruction,
prompt, and answer boundaries so that later requests repeating a prefix skip
recomputing it. Immutable snapshot capacity is bounded by borrowable KV backing
and the prepared virtual extent. Checkpoint work uses the request-local work
allowance described in [native serving flags](#32-native-serving-flags), without
a capture-count cap or a per-request snapshot share. Snapshot slots share physical
backing with KV pages and
acquire it only when retaining a checkpoint. Unpinned checkpoints are evicted
to admit requests. If active requests or transfers own all suitable backing,
the engine skips optional checkpoint retention. There is no dedicated snapshot
memory fraction or minimum resident checkpoint count.

### 3.4 Configuration boundaries

Configuration assigns each decision to one owner:

| Decision | Owner or interface |
|---|---|
| Checkpoint and revision | `MODEL`, including a local directory or `org/name@revision` |
| GPUs and TP size | `--gpus`; rank count follows the selected list |
| Concurrent requests | `--max-concurrency` |
| Active image requests and feature slots | `--image-concurrency`, otherwise `min(4, max_concurrency)` for vision recipes |
| Listener | Ignition and native Flare `--host` and `--port` |
| mDNS advertisement of the listener | On for a non-loopback native `flare run` listener; `[server] advertise = false` or native `--no-advertise` disables it. Off for the desktop application unless `[server] advertise = true` |
| Context limit | Checkpoint maximum; admission still requires sufficient shared cache capacity |
| KV pages and GPU prefix-cache rows | Derived from available memory, graph cost, and concurrency |
| KV history ceiling | Runtime `--kv-cache-limit` |
| Serving memory budget | Runtime `--memory-limit`, then configured `[memory] reserve`, then the core reserve |
| Preparation headroom | 1 GiB for compiled warmup and capture, plus 128 KiB per effective prefill token above 4096, including mixed prompt/decode rows |
| Serving driver margin | 64 MiB after graph upload |
| Prefill chunk | Recipe default, overridden by `--prefill-chunk-size` |
| Speculation | Recipe default, overridden by `--no-mtp` and the advanced speculation flags |
| Branch overlap | Recipe declaration, serialized by `--no-stream-overlap` |
| Weight format, KV precision, page geometry, kernel plans | Checkpoint metadata and recipe preparation |
| Queue, frontend workers, event capacity, body limit | Concurrency and recipe image limits |
| Compiler workers | Automatic memory-bounded sizing; `[preparation] compile_workers` or `--compile-workers` overrides |
| Kernel search effort | `--autotune-effort`, then `[preparation] autotune_effort`, otherwise `default` |
| Local tuning replicas | `--tuning-gpus`; independent of serving TP size |
| CUDA toolkit | `[paths] cuda`; otherwise on non-Windows hosts non-empty inherited `CUDA_HOME`, then `/usr/local/cuda` when present; otherwise native build libraries discover the system toolkit (on non-Windows hosts, a resolved toolkit also populates unset `TRITON_PTXAS_PATH` and prepends `<toolkit>/include` to `CPATH`) |
| Served names | Recipe canonical model name as the serving alias, plus the checkpoint repository ID, or a local checkpoint directory's name, as the model ID, exposed through `/v1/models`; native `--served-model-name` replaces the alias |
| API key | `[server] api_key`, overridden by native `--api-key-file`; excluded from cores |
| Sampling distribution controls | Recipe defaults and optional model-author ranges; request values clamp to ranges, or to defaults when no range exists |
| Seed, output limit, and stops | Request fields, with declared defaults for missing values |

Explicit request values take precedence within the declared sampling bounds. Speculation's benefit
depends on native confidence or measured acceptance and execution cost. Reducing the draft limit at
load time retains draft weights; freeing those weights requires preparation
with `--no-mtp`.

Host checkpoint and prepared-input retention share the memory and disk settings
in the [host retention design](prefix-cache-offload.md). Both tiers are
disabled unless configured. The memory setting includes registered checkpoint
slabs and ordinary retained CPU inputs; bounded transfer, preprocessing, and
decoded-source windows are accounted for separately at startup.

`--prefix-cache-pool ADDRESS` accepts `unix:PATH` for a local socket,
`HOST:PORT` for plain TCP, or `tls:HOST:PORT` for TLS. Network
addresses require a nonempty host and a port from 1 through 65535; IPv6
addresses use brackets, for example `[::1]:7000` or `tls:[::1]:7000`.
The manager's `--name` supplies the pool salt for scope and instance identities.
`--prefix-cache-pool-ca FILE` supplies the CA for a TLS manager;
without it, TLS verifies the manager against the host's trust store. A CA
cannot be used with a Unix socket or plaintext address. A manager declaring
a different encryption setting at startup fails attachment for TCP clients.
Unix-socket clients trust filesystem permissions and can use the same TLS manager.
The CA requires the pool flag. These command-line options are forwarded to
every rank and have no configuration-file key. See
[the pool section](prefix-cache-offload.md#215-sharing-through-a-pool).

## 4. Derived settings

| Setting | Derived from |
|---|---|
| Tensor-parallel size | Count of `--gpus`, or the smallest recipe-supported size whose estimate fits the first GPUs with enough free memory |
| Context limit | The smaller of the prepared context ceiling and loaded KV capacity after per-request draft-page storage; admission also checks available shared capacity |
| KV pages | Remaining supply after the runtime memory limit or core reserve, engine headroom, weights, graphs, scratch, and execution rows; bounded by `--kv-cache-limit` and prepared virtual extents. Retained snapshot rows borrow page backing; the load display reports total KV capacity |
| Prefix cache | Immutable snapshot capacity bounded by borrowable KV backing and the prepared virtual extent, acquired on demand and evicted under pressure; extra captures bounded by predicted work and global storage availability |
| Live state | One null row plus the recipe's execution rows per active request slot; GLM verification commits into one live row |
| Decode graph capacities | 1 through `--max-concurrency`, rounded to the recipe's captured set |
| Image feature arena | Prepared image concurrency times per-request feature capacity and embedding width; slots remain owned through request retirement |
| Prefill chunk | The recipe's chunk, 4,096 tokens in every declared recipe; `--prefill-chunk-size` overrides |
| Speculative catalog and draft counts | Recipe, overridden by `--no-mtp` and the `--mtp-*` flags; the draft count adapts from measured rounds unless fixed |
| Kernel selections | Autotuned during preparation; cached by checkpoint revision, recipe version, GPU, and settings |
| HTTP queue, workers, event capacity, body limit | `--max-concurrency` and the recipe's image limits |
| Compile workers | Automatic or explicit host process budget, divided among local ranks and bounded by host RAM and device memory |
| Sampling defaults | Complete Ignition recipe declaration, manually verified against the model card and exported in typed Protobuf fields |
| Template defaults | The checkpoint template's own defaults |
| Served names | Recipe canonical model name and checkpoint repository ID |

## 5. Command behavior

### 5.1 `ignition export`

Resolve `MODEL`, discover GPUs through NVML, and derive the preparation plan.
Download missing checkpoint weights, then prepare and publish an entry in the
shared model cache under `paths.core_cache`.
Export accepts no output path or form selection. Use `ignition convert` on the
printed cache entry path to create a standalone packed file or directory.
For multi-host export, the coordinator stages rank resources through Heliopause
and publishes the complete entry in its shared model cache.
`[paths] export_staging` selects the export workspace. `--no-weights` requires exact
cached weight payloads; initial state and executable resources may be produced
fresh. Export closes the prepared model and exits without starting a listener.
Preparation failures publish no entry.

SIGINT and SIGTERM end preparation immediately. Preparation exit codes are
0 for success, 2 for usage, 3 for fetch, 4 for capacity, and 5 for preparation.

### 5.2 `flare run`

Display the static Hyperflare banner once on a terminal. Validate the core,
initialize GPUs, allocate model memory, load weights and compiled kernels,
instantiate graphs, allocate caches, load frontend assets, and start HTTP.
Once HTTP has started, advertise a non-loopback listener over
[mDNS](api.md#mdns-advertisement) unless it is disabled, and withdraw the
advertisement before closing the listener. A failed advertisement prints one
`Could not advertise over mDNS` line and does not stop serving.
On Linux, when starting a single-process tensor-parallel core with more than one
local GPU, `flare run` runs the basic PCIe `TP > 1` checks
(`/proc/driver/nvidia/params` and Linux IOMMU mode; PCIe ACS is not checked
during `flare run`) immediately after GPU initialization and before model memory
allocation or weight loading. When all basic checks pass, no extra NVML
initialization runs. When a check fails and the initialized GPUs are not all
pairwise linked by NVLink, `flare run` aborts with an error directing the
operator to `flare doctor`, unless `--bypass-performance-check` is passed.
Loading performs no kernel compilation or graph capture. Helios reports each stage with a ten-column bracketed
progress bar, a result, and elapsed time.
Terminal bars use cyan completed segments, dark gray remaining segments, and
half-cell boundaries. Stages without a known total animate a cyan-to-gray
gradient across all ten cells.
The `Verify core` stage times signed metadata authentication before model
loading. After publisher acceptance, payload cores show `Verify stored data`
for the mandatory frontend and module-global checks. `--verify-weights` includes
allocation initializer payloads and shared or rank-sharded embedding-table planes
in that scan. Ordinary loading validates signed table descriptors and file
bounds without scanning table contents.
Distinct payloads are hashed by up to eight workers with bounded buffers and
byte progress. Executable resources are verified as part of kernel and graph
preparation.
Memory loading advances by bytes; kernel and execution preparation
advance by resource counts. Stages with no known total show a cycling bar.
Completed stages show `[    OK    ]`; a failed stage shows `[  FAILED  ]`.
A narrow terminal truncates the description while preserving status and timing.
Redirected output contains plain start and completion lines without animation.
After startup, a usable terminal switches to the live metrics dashboard.
Shutdown restores the terminal after draining active execution.

### 5.3 `flare inspect`

`flare inspect` and `flare models inspect` share the same arguments and inspection
implementation. The target accepts a local core path, `MODEL@VERSION`, or a
model identity selecting its default version. Model selection uses `--core-cache`
or configured model storage and holds a lease until inspection finishes. Existing
paths take precedence over model selectors, including paths containing `@`;
absolute paths and paths prefixed with `./` or `../` are always treated as paths.

Print a compact model summary: identity and publisher verification, architecture,
served names, context and execution capacities, cache history kinds, speculation,
sampling defaults and request ranges, and per-rank fixed memory and graph counts.

The command verifies the signed index using embedded publisher profiles, profiles
provided with `--publisher-keys` (development cores default to
`~/.config/flare/development-publisher.json`), and imported or accepted trust-store
keys.
It opens referenced companion files to check their layout, but reads no stored
weights, decodes no executables, initializes no GPU, and requests no license
acceptance. Verification uses no network access. `--rank N` selects one rank of a
multi-host core, including a copy holding only that rank's payloads.

A payload core may contain several tensor-parallel deployments.
`--tensor-parallel N` selects one by its authenticated prepared size. With no
selector, a single-deployment core selects its one deployment and a core with
several deployments fails with the available sizes. An absent size lists the
available sizes; a duplicated size fails rather than choosing one. `--rank`
selects a rank within the chosen deployment.

Detail flags are additive:

| Flag | Additional sections |
| --- | --- |
| `--memory-map` | Recorded allocation addresses, fixed and virtual byte extents, stored payload locations, runtime sizing formulas, address reservations, and execution buffer shapes and strides, for each selected rank |
| `--graphs` | Captured graph capacities, timing estimates, and node and edge counts for each selected rank |
| `--frontend` | Tokenizer, tool and reasoning parsers, markers, vision, frontend assets, and auxiliary embedding table layouts |
| `--all` | All detail sections, including core, model, cache, and speculation settings; JSON also includes the complete serving contract |

`--json` changes the format of the selected sections. With no detail flags it
prints the summary, excluding graph catalogs, allocation maps, frontend details,
and the full contract. Byte counts and addresses remain exact integers; absent
optional values remain null, and explicit zeroes are preserved. Cores contain
prepared serving metadata rather than the checkpoint's raw model configuration.

Text uses aligned values and tables inside light single-line boxes, with cyan
section labels and muted field labels on a terminal. A compact five-line outlined
block rendering of the first served name uses a gold-to-orange gradient and
spaced letters, with the exact name in the Model box's `name` field. Long names
wrap at separators, splitting individual words only when necessary. Names
containing unsupported characters appear only as ordinary text in the Model box.
The recorded model ID is used when no served name is present; its literal value is
also available in JSON and `--all`. Values wrap to the available width between
64 and 120 columns.
Redirected output and `--plain` disable styling; redirected output uses 80 columns.
`TERM=dumb` also disables styling. Tables wrap identifiers rather than truncating
them. The memory map distinguishes virtual reservations and cache capacity limits
from physical backing, which serving selects at load time.

`--unverified` reads only the bounded primary-file metadata, without requiring a
publisher key, verifying signatures, or opening companion files. Output explicitly
labels this mode unverified. It accepts the same section flags, JSON output, rank
selection, and tensor-parallel selection. The latter filters the decoded catalog
to the selected deployment and reports `selected_tensor_parallel` and the filtered
`rank_count`; a missing or duplicated size is an error. `--publisher-keys` and
`--trust-store` cannot be combined with it. Inspection accepts payload format version 2, including compressed executable
resources, and logical-resource containers whose signed `ProtectedIndex`
envelope has format 4 or 6.

### 5.4 `flare doctor`

Inspect Linux host readiness for tensor-parallel serving:

```sh
flare doctor [--gpus N[,N...]] [--json | --plain]
```

`--gpus` selects GPU indices relative to `CUDA_VISIBLE_DEVICES` when set,
otherwise NVML indices; omitting `--gpus` inspects all visible GPUs. NVML
queries each selected GPU's PCI bus identifier and checks pairwise NVLink P2P
status without creating a CUDA context. When all selected pairs have NVLink
P2P, PCIe checks are reported as not applicable.

On Linux PCIe hosts, `flare doctor` verifies:

- `/proc/driver/nvidia/params` sets `EnablePCIERelaxedOrderingMode: 1`,
  `EnableResizableBar: 1`, and `RegistryDwords` entries `ForceP2P=0x11`,
  `RMForceP2PType=1`, `RMPcieP2PType=1` or `2`, and `GrdmaPciTopoCheckOverride=1`.
- IOMMU is `off` (no active IOMMU groups for the selected GPUs) or in
  passthrough mode (`identity` in `/sys/bus/pci/devices/<bdf>/iommu_group/type`,
  falling back to kernel command-line flags when `type` is absent).
- PCIe Access Control Services (ACS, extended capability `0x000d`) P2P
  redirection bits (`ReqRedir`, `CmpltRedir`, `UpstreamFwd`, `EgressCtrl`) are
  disabled on the root ports and switch bridges along the PCIe P2P paths
  connecting the selected GPUs (from their lowest common ancestor downward).
  Reading PCIe extended configuration space from
  `/sys/bus/pci/devices/<bdf>/config` requires root (`CAP_SYS_ADMIN`); without
  it, ACS is reported as `unverified` and its remediation suggests running
  `sudo flare doctor`.

On Linux GB10 and RTX Spark N1X hosts, `flare doctor` checks the local
ConnectX-7 fabric for multi-host serving. `--gpus` does not affect this host
check. PCIe tuning checks are not applicable when exactly one GPU is selected
on these hosts and are unverified when no GPU is selected or detected.

- PCI identifies the ConnectX-7 physical function (`15b3:1021`) even if its
  RDMA driver has not bound. The fabric check is not applicable when the
  adapter is absent.
- The report uses serving's RoCEv2 GID index and lists the selected
  ConnectX-7 devices, interface names, IPv4 prefixes, and observed MTUs.
  One active device with an assigned IPv4 address and RoCEv2 GID is
  sufficient. The report identifies active devices skipped by discovery.
- The check warns if there is no driver, active link, or usable IPv4 RoCEv2
  endpoint. It warns if the address and prefix for a selected device or its
  MTU cannot be read. It also flags /0 and /32 prefixes, network and broadcast
  addresses, and overlapping subnets on different interfaces. Two link-local
  interfaces may share a subnet. Link-local IPv4 requires an LLDP-confirmed
  direct peer.

Compare the reported Ethernet MTUs with the settings on the intended peers
and switch.
NVIDIA's [Spark setup guide](https://build.nvidia.com/spark/connect-multiple-sparks/advance)
uses MTU 9000 for a direct two-node link and MTU 1500 for ring and switched
connections. Peer reachability requires a separate check.

The local check passed on four Linux DGX Sparks configured as a switched
cluster. Each host had two active interfaces on separate IPv4 /24 subnets,
RoCEv2 GID index 3, and Ethernet MTU 9000.

`--json` prints the structured report. `--plain` disables terminal styling and
conflicts with `--json`. Check statuses are `pass`, `fail`, `warn`, `unverified`,
and `not_applicable` in JSON. Only `fail` produces a nonzero exit status. On
non-Linux hosts, the command reports the checks as not applicable and exits zero.

## 6. Capacity errors

An estimate that does not fit fails `ignition export` before loading weights with the
requirement, what is available, and the options that satisfy it:

```
error: needs 68.3 GiB weights + 7.0 GiB graphs + 5.2 GiB live state
       + 0.8 GiB minimum pages (4 × 8,192 tokens) = 81.3 GiB;
       has 95.6 GiB free − 1.0 GiB headroom − 21.0 GiB reserve = 73.6 GiB.
       Options: [memory] reserve = "13G".
```

The requirement is the smallest estimate the engine accepts: weights, graphs,
live state, and 8,192 tokens of pages per active request. A tensor-parallel
plan states it per GPU. Every listed option
satisfies it on its own; the candidates are a smaller `reserve`, a lower
`--max-concurrency`, `--no-mtp`, and more GPUs. The error cannot occur without
a `reserve`, another process on the GPU, or a model that does not fit at all,
because pages otherwise shrink to supply.

The estimate is rough. A model near the limit can pass it and exhaust GPU
memory during preparation; `ignition export` reports that as a capacity error too, quoting
the failed allocation.

The same form applies to GPU selection, "deepseek-v4-flash needs 2 or 4 GPUs; 1
selected; use --gpus 0-1", and to requests rejected at admission over HTTP,
whose response body names the exceeded capacity and the setting that raises
it.

## 7. Caches and the first run

Compiled kernels and tuning selections live under `[paths].kernel_cache`,
keyed by checkpoint revision, recipe version, GPU, and settings. Repeating
`ignition export` reuses compatible tuning selections and compilation artifacts. Changing
`--max-concurrency`, `--gpus`, or the speculation flags can add graph shapes
and incur partial tuning.

FlashInfer's JIT build files also live under `paths.kernel_cache` (default
`~/.cache/flare/kernels`), in a separate directory for each resolved FlashInfer
installation. Editable checkouts can therefore compile independently even when
they share a core version and GPU architecture. The first use of an installation
can compile its sampling kernels; later launches reuse that installation's files.
Set `kernel_cache = "/data/flare-kernels"` in the configuration's `[paths]` table
to move preparation caches together. Keep the default unless another storage
location is needed.

`ignition export` prints checkpoint resolution, selected GPUs, preparation settings, and
each phase's counts and elapsed time. The phases include weight loading,
`Prepare embedding tables`, kernel tuning, forward compilation, KV allocation,
graph capture, and core export.

After export, launch `flare run CORE` to display the banner and native
loading stages without preparation.

Python-owned preparation phases come from `ignition.progress.phase`; on a
terminal they show an activity bar while running. The enclosing export phase
prints initial and final summaries while native subphase rows animate, with
its Python activity bar paused. `Select GPUs.` names the GPUs by index, followed
by `of CUDA_VISIBLE_DEVICES=...` when the caller restricted them, and reads
`speculation off` under `--no-mtp`. `Allocate KV cache.` reports the pages
allocated. A console too narrow for a row shortens its detail text and keeps
the status and elapsed time. `--verbose` adds each phase's detail lines.

## 8. Model resolution

A recipe declares each qualified checkpoint as an alias, a source, a revision,
and an architecture. Hub sources use repository IDs and pinned revisions;
local sources use absolute checkpoint directories and the revision `local`.
`MODEL` resolves in this order:

1. An existing directory is a checkpoint directory.
2. A string containing `/` is a Hugging Face repository id, optionally
   followed by `@revision`. Repository IDs match declared sources without
   regard to casing. A declared repository at its pinned revision, or with no
   revision, is the qualified checkpoint.
3. Anything else is an alias.

Any other directory or repository is served by the recipe whose architecture
its `config.json` names. For a repository, Flare reads `config.json` and the
safetensors index from the hub without downloading tensors; without
`@revision` it uses the repository's current commit and reports it. The
estimate sizes weights from that index and the recipe's placement. The
recipe's canonical model name remains the serving alias. An
architecture no recipe supports, or an alias no recipe declares, is a usage
error listing the supported aliases; a repository the hub cannot provide is a
fetch error.

The hub cache follows the Hugging Face hub library's convention unless
`[paths].hub_cache` is set. A hub alias reuses a complete snapshot of its pinned
revision, including a repository cache directory whose name differs only in
casing. A complete exact-case snapshot takes precedence. An incomplete snapshot
does not hide a complete case-variant snapshot; other revisions are never
substituted. If no complete snapshot exists, the alias downloads its pinned
revision. Explicit local directories retain their filesystem casing. A local
alias resolves its directory directly and fails if it is absent.
`kimi-k3-mxfp4-csf` names `/data/models/Kimi-K3-MXFP4-CSF`.
External draft checkpoints use the same hub cache as target checkpoints.
Kimi K3's Red Hat DSpark checkpoint, `RedHatAI/Kimi-K3-speculator.dspark` at revision
`38a88101e0d46bb22134b9da340f381b954d40d4`, is downloaded there during preparation
unless the target checkpoint supplies it in `dspark/`. Kimi K3.1 Pro's DSpark
draft is `Inferact/Kimi-K3.1-Pro-DSpark-preview` at revision
`6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94`.
Seven draft tokens and adaptive
verification are the defaults. `--no-mtp` prepares ordinary execution without
downloading or loading the draft checkpoint.

## 9. Recipe obligations

Every recipe declares:

- aliases, repository ids, revisions, architectures;
- each revision's stored tensor bytes by placement, device or auxiliary table
  storage, so the estimate needs no cached snapshot; another checkpoint's placement
  scales from these by its index's total size;
- supported tensor-parallel sizes and the concurrency range;
- a memory cost model: bytes per cached token, bytes per snapshot, bytes of
  live state per active request, and a graph-and-scratch estimate for a cold
  host;
- a prefill chunk and the decode capacities;
- its speculation settings,
  the draft model's share of weights and pages, and its costs with speculation
  disabled;
- image limits;
- per checkpoint, optionally, the bytes of weights one decode step reads for
  one request across every rank, dense weights plus the experts one token
  activates at their stored precision, which the serving contract records as
  `decode_weight_bytes` and the dashboards multiply by verification steps per
  second to show weight bandwidth.

Model-specific validation lives here, not in the entrypoint. A recipe that
cannot honor the settings reports a capacity error in the section 6 form.

### Experimental RoCE ring configuration

`ignition export` and `ignition debug-serve` accept `--roce-ring` or `--roce-chain` with `--ranks N`;
`flare run` and `flare orbit run` accept it with a multi-host core. Rank
order defines the ring, including the cluster's node order when agents launch
ranks. The transport accepts 2..16
ranks, while recipe validation retains each model's supported TP sizes. This
option is recorded in the preparation plan, sent to preparation peers, and
forwarded to serving peers. It changes native transport routing, not the
captured collective operation contracts. The same routing choice applies to
checkpoint and prepared export TCP transfers; manual preparation needs only the
rank rendezvous and the shared preparation token. `--transfer-streams N` selects
1..64 payload streams per peer (default 8) with direct or ring routing. Peers
connect using `ignition join`. Rank zero receives missing export files through
the authenticated streams before assembling and signing the core.

`flare orbit run` starts native serving ranks, which distribute core bytes
through CX7. `flare orbit push --to NODE,...` prestages through agents. A
target list with one node per core rank stages each rank's data on its node in
rank order; any other node count stages the complete core on every listed node.
Ring and chain prestaging require one node per rank in physical order. Both Orbit commands accept
`--transfer-streams N` (1..64, default 8). Named groups retain the stream count;
an explicit value overrides it. Agent control and prestaging use paired
identities, encrypted sessions, and signed grants without additional
configuration. Serving distribution uses plain TCP and normal core trust.
See [multi-host serving](multi-host.md) and [RoCE ring transport](roce-ring.md).

`--prompt-logprobs` is an opt-in preparation flag for `export` and
development `debug-serve`. It captures separate scored prefill graphs; default exports
contain no prompt scoring storage or graphs. See [the logprob contract](logprobs-design.md#prompt-scoring).

## 10. Non-goals

Topology files, model families, launch override blocks, per-host environment
maps, container orchestration, multiple models in one process,
and serving an architecture no recipe supports.
Cross-node tensor parallelism across supported hosts is in scope. The
`flare orbit` commands and `flare agent` own host discovery, pairing, core
distribution, and rank process management. `flare run` executes its assigned
rank. See [Orbit](orbit.md) and [multi-host serving](multi-host.md).

## Local model management

`flare models` manages the prepared-model cache selected by the global
`--core-cache PATH` flag, which resolves exactly as `HubOptions.core_cache`
does: an explicit path wins, then `paths.core_cache` from
`~/.config/flare/config.toml`, then `~/.cache/flare/cores`. The
`paths.package_cache` key is accepted as an alias of `paths.core_cache`;
specifying both names
is an error. If the default `cores` directory does not exist and
`~/.cache/flare/packages` does, Flare uses that directory in place without
moving files. The CLI and desktop use the same resolution.

```sh
flare models list [MODEL] [--json] [--offline]
flare models inspect CORE|MODEL[@VERSION] [inspection flags]
flare models download REPOSITORY [download flags]
flare models select MODEL@VERSION
flare models remove MODEL@VERSION [--clear-default]
flare models downloads [--cache-dir PATH] [--json]
flare models gc [--prune] [--json] [--downloads [--cache-dir PATH]]
```

`flare models download` is an alias for `flare download`, with identical flags,
configuration precedence, acquisition behavior, and core-path output.

Entries are immutable directory-form cores. `select` writes the model's
default ref atomically and refuses an entry that is not published. `remove`
refuses an entry that any process leases and refuses the selected default unless
`--clear-default` is given; it never replaces the default with another entry
silently. `gc` runs the cache's collection pass: it removes abandoned staging
trees, unreferenced payload objects, and unreferenced logical-resource
containers under `blobs/legacy/`. Without `--prune`, `gc` does not evict
published entries, selected refs, or leased objects. A failed export leaves only
an abandoned staging tree, which `gc` reclaims; an entry published under
`models/` is removed only by `models remove` or `models gc --prune`. There is no
automatic reclamation of published entries.

`gc --prune` removes superseded model versions before the collection pass so
that `gc` reclaims payload objects and legacy containers no longer referenced by
any remaining entry. Entries whose names follow the timestamped build scheme
(`<platform>-tp<N>[+tp<M>...]-<YYYYMMDDHHMM>[-<ordinal>]`) are grouped by model
and build (`<platform>-tp<N>[+tp<M>...]`) and ordered by timestamp and numeric
collision ordinal (`-2`, `-3`, ...). Within each `(model, build)` group, the
newest readable entry is retained and strictly older entries are removed.
Entries selected as a model's default ref, leased by another process, or named
outside the timestamped build scheme are preserved, and an unreadable entry
never displaces a readable entry as the retained anchor. `--prune` never changes
or clears a model's default ref.

An unlocked staging tree that holds recognizable Hugging Face transport data is
a resumable download partial, not abandoned export work. `gc` preserves it and
reports the count as `preserved_transport_trees`; `gc --downloads` is the only
reclamation path for those trees. Recognition requires a top-level directory
named `models--*`, `datasets--*`, or `spaces--*` that contains a `blobs`
directory. The [download cache](#download-cache) section calls these legacy
trees.

### Download cache

`flare models downloads` inspects the Hugging Face transport cache without
modifying it. `--cache-dir PATH` selects the download parent and defaults to the
model storage directory; it does not change the model cache. The transport root
is `<parent>/transport/hub/v1`:

```text
<parent>/transport/hub/v1/
  version                                                "flare-hub-transport 1\n"
  acquisition.lock                                       shared acquisition/exclusive reclamation lease
  blobs/<scope>/<key>                                    complete, content-addressed file
  blobs/<scope>/<key>.part                               resumable partial file
  blobs/<scope>/<key>.lock                               per-content transfer lock inode
  blobs/<scope>/.<key>.part.corrupt-<pid>-<n>            quarantined suspect bytes
  blobs/<scope>/.<key>.adopt-<pid>-<n>                   transient adoption copy
  repos/<scope>/<folder>/refs/<revision>                 commit text; informational
  repos/<scope>/<folder>/snapshots/<commit>/<path>       hardlink to blobs/<scope>/<key>
  repos/<scope>/<folder>/installed/<commit>              deferred cleanup marker
```

`acquisition.lock` is a stable inode. An acquisition holds it shared for its
whole lifetime; `gc --downloads` holds it exclusively and non-blockingly for the
entire shared-root pass. `<scope>` is the lowercase SHA-256 hex of the endpoint, a
NUL byte, and the Hugging Face repository folder. Content is shared across revisions of one
endpoint and repository but not across repositories, because Hub ETags are
repository-local. `<folder>` is the repository folder such as
`models--ORG--NAME`. `<key>` is a lossless file name for the Hub ETag: `_` becomes `_5F`, `.`
becomes `_2E`, and every other byte outside `[A-Za-z0-9-]` becomes `_XX`; `/`,
`\`, and NUL are rejected before encoding. For example `sha256:<hex>` becomes
`sha256_3A<hex>`. The alphabet excludes `.`, so keys cannot collide with the
`.part`, `.lock`, `.corrupt-*`, or `.adopt-*` suffixes. Complete files are
content-verified before publication; `.part` files hold resumable bytes and are
renamed into place after a successful transfer.
Quarantined files retain suspect bytes from a rejected response without
truncating them. `.<key>.adopt-<pid>-<n>` is a transient copy used while
adopting read-only Hugging Face cache content; it exists only while `<key>.lock`
is held, and a crash can leave one behind.

Flare also recognizes legacy transport trees outside the shared root:
`.flare-hub-staging-*` directories under `--cache-dir`, and trees under the
model cache's `staging/trees`. Legacy trees use
the Hugging Face layout directly: top-level `models--*` folders containing
`blobs/<etag>`, `<etag>.part`, and `<etag>.lock`, with optional `refs` and
`snapshots`. They have no version marker. The command reports them separately
from the shared root.

Inspection reports the marker state (`valid`, `missing`, or `foreign`), whether
an acquisition lease is held, complete, partial, and quarantined file counts and apparent byte totals, active transfer
counts, per-scope totals, repository refs and snapshots, and apparent bytes of
unique inodes retained below the root. `--json` prints one document with
`parent`, `transport`, and `legacy` objects. `transport` contains `root`,
`present`, `marker`, `acquisition_active`, aggregate `blobs`, `scopes`,
`repositories`, and `retained_bytes`. Each scope reports its `scope`, `blobs`, and
`retained_bytes`. A blob summary contains `complete_files`, `complete_bytes`,
`partial_files`, `partial_bytes`, `quarantined_files`, `quarantined_bytes`,
`adopted_files`, `adopted_bytes`, `lock_files`, `unknown_files`,
`active_files`, and `active_bytes`. Each
repository reports its `scope`, `folder`, `refs` with `revision` and parsed
`commit`, and `snapshots` with `commit`, `files`, and `bytes`. `legacy` contains
`trees`, `complete_bytes`, `partial_bytes`, and `active_trees`; each tree reports
`path`, `kind` (`cache_staging` or `explicit_staging`), `active`, and its
complete, partial, and unknown file counts. Snapshot bytes are apparent sizes of
hardlinks, so they duplicate blob bytes rather than adding disk usage. A missing
or foreign marker is reported but never reclaimed.

A successful installation reclaims its own transport copies. After the
acquisition releases its shared lease, it removes the resolved commit's snapshot
entries and each complete blob whose last hardlink they held. Blobs still
referenced by another commit, failed `.part` files, quarantined files, unknown
files, and lock inodes remain. Cleanup takes the exclusive acquisition lease. If
another acquisition is active, it records the installed commit under
`repos/<scope>/<folder>/installed/` and removes nothing; the next successful
cleanup processes every recorded commit for that repository, and an explicit
`gc --downloads` removes the records with the rest of the repository metadata.
A cleanup failure is reported but does not undo the installed core.

`gc --downloads` reclaims the shared root and legacy trees in addition to the
ordinary model-cache pass. `--cache-dir` requires `--downloads`. It acquires the
transport's exclusive acquisition lease before touching repository metadata or
blobs; when any acquisition holds the lease shared, the whole shared-root pass is
skipped and reported as active. Reclamation:

- Never removes the transport root, its `version` marker, `acquisition.lock`,
  any scope directory, or any `blobs/<scope>/<key>.lock` inode.
- Acquires each content's lock exclusively and non-blockingly before removing
  its complete `<key>`, `<key>.part`, quarantined file, or transient adoption
  copy. A held lock marks the file active and preserves it.
- Removes `repos/<scope>/<folder>` refs, snapshots, and deferred-cleanup
  records as disposable metadata.
  Snapshot entries are hardlinks, so removing them does not free blob bytes
  until the blob file itself is removed under its lock.
- Leaves unknown file names, foreign markers, and missing roots untouched.
- Reclaims a legacy `staging/trees/<txn>` tree only when the cache's
  `locks/staging/<txn>.lock` lease and every `<etag>.lock` or
  `<etag>.flare.lock` inside the tree are free.
- Preserves a legacy tree containing a file outside `blobs/`, `refs/`, and
  `snapshots/` rather than deleting data this command does not recognize.
- Holds the cache staging lease and every transfer lock in a legacy
  `staging/trees` tree until its deletion finishes. A cache staging tree with a
  live lease or transfer lock is preserved as active.
- Never removes a `.flare-hub-staging-*` directory. These directories have no
  operation lease, so a process writing that layout could start a transfer after any
  per-file lock check; safe inactivity cannot be established. They are reported
  as unverified legacy staging.

`gc --json` reports `staging_trees`, `payload_objects`, `legacy_containers`, and
`preserved_transport_trees`. With `--prune`, it adds a `pruned` object
containing `removed`, `preserved_default`, `preserved_leased`, and
`preserved_unrecognized`, each an array of `{model, model_key, version}`
objects. With `--downloads`, it adds a `downloads` object containing `present`,
`marker`, `acquisition_active`, `repository_refs`, `snapshot_files`,
`complete_files`, `complete_bytes`, `partial_files`, `partial_bytes`,
`active_files`, `active_bytes`, `quarantined_files`, `quarantined_bytes`,
`adopted_files`, `adopted_bytes`, `retained`, `legacy_trees`, `legacy_bytes`,
`legacy_active`, `legacy_unknown_trees`, `legacy_unverified`, and
`retained_bytes`. Each `retained` entry reports `scope`, `retained_bytes`,
`active_files`, and `active_bytes`.

Inspection is a read-only snapshot: a transfer that starts after a missing lock
is observed can make an inactive-looking file active. Reclamation and
post-install cleanup exclude acquisitions through the shared/exclusive transport
lease, so snapshot paths remain present for as long as an acquisition holds its
lease. Successful installation removes only consumed copies that no other
snapshot references; `gc --downloads` is the explicit path that removes
failed partials and other unused transport content. This command never reclaims
`.flare-hub-staging-*` directories because they carry
no lease that establishes inactivity. On platforms without inode identity,
`retained_bytes` counts each hardlinked path separately and post-install
cleanup cannot attribute consumed hardlinks, so those copies remain until an
explicit `gc --downloads`. An interrupted post-install cleanup can likewise
leave complete blobs without snapshot links; `gc --downloads` reclaims them.

Human-readable output groups versions by model, marks the selected default and
entries in use, and formats storage sizes in binary units and capacities with
digit separators. `--plain` disables terminal styling for every `models`
subcommand; redirected output is unstyled. `--json` retains exact byte counts
and structured fields. `inspect` uses the core inspection presentation.

`list` reports each model, its versions, the selected default, per-deployment
tensor-parallel size and serving capacities, and distinct storage figures:

- `logical_bytes` is the sum of unique payload lengths named by the signed
  manifests. It is not disk usage and is never reclaimable by deleting the cache.
- `disk_logical_bytes` sums apparent file sizes of unique inodes in the entry
  tree, so hard links are not double-counted.
- `disk_physical_bytes` sums allocated blocks (`st_blocks * 512`) of those same
  inodes, which is what the filesystem actually holds.
- `shared_logical_bytes` and `shared_physical_bytes` count inodes with more than
  one link. The filesystem cannot distinguish cache-internal sharing from
  external hard links, so both are reported as shared rather than reclaimable.
- `reclaimable_bytes` is reported only when it can be attributed: the entry is
  not the selected default, nothing leases it, and its single-linked inodes can
  be freed by removing the entry. Otherwise it is `null` with a
  `reclaimable_note` explaining why. `--json` preserves the same fields.

`list` metadata is explicitly unverified: it decodes the manifest to report
identity, deployments, and capacities without claiming authentication.
For downloaded versions with acquisition records, `list` checks Hugging Face
revision metadata. It reports `installed_updated_at` for the installed commit
and `update_available` for the tracked revision. An available update also has
`update_commit` and `update_updated_at` when the Hub reports a date. A matching
deployment already in the cache suppresses the offer. `--offline` skips Hub
lookups. Dates and uncompleted update checks are reported as unavailable.
`inspect` resolves `MODEL[@VERSION]` to the selected version while holding its
lease and then runs the normal core inspection path, so
`--json`, `--unverified`, `--publisher-keys`, `--trust-store`, `--rank`,
`--tensor-parallel`, and the section flags behave as they do for `flare inspect`. It has no separate
verification path.
