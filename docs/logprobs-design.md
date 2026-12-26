# Generation and prompt logprob contract

Generation and prompt logprobs are captured-graph operation contracts: Ignition
prepares reductions in shared sampling and commit components, while Helios owns
declared buffers, transfers, and wire presentation without model-specific
scheduling or cache policy. Wire formats are defined in
[api.md](api.md#generation-log-probabilities) and
[api.md](api.md#prompt-log-probabilities).

## Numerical meaning

For every returned token `t`, logprobs report `logits[t] - logsumexp(logits[:valid_vocabulary])`
accumulated in FP32 over the full valid model vocabulary (`[0, valid_vocabulary)`, excluding
trailing padded `lm_head` rows when `valid_vocabulary < vocabulary`) received by the sampler
before any sampling transform (penalties, grammar, temperature, top-k, top-p, min-p).
Speculative positions always use raw target logits (including correction
tokens, width-one rounds, and packed speculative rounds); draft probabilities
never enter reporting, and forced tokens (such as `thinking_token_budget`
closes) have no entry.

Exports provide `K = 20` natural alternatives ordered by decreasing FP32
logprob and increasing token ID on ties. Alternatively, a request may pass
`1..128` distinct `logprob_token_ids` reported in caller order with the same
full-vocabulary normalization and no natural alternatives. The chosen token is
stored separately (appended by the host only when absent from explicit
alternatives); unused alternative IDs are `-1` if vocabulary size is below `K`.
Reductions never alter sampling or Philox state.

## Persistent I/O, storage, and transfer sizing

`CompletionOutputs` (`ignition/components/completion.py`) allocates contiguous
row-major buffers for padded request capacity `C` and resolved
`completion_token_capacity` `T` (omitted or zero means `8`; positive values are
literal):

| Buffer | dtype | Shape | Meaning |
| --- | --- | --- | --- |
| `completion_records` | `int64` | `[2, C, 16 + T]` | ABI6 completion vectors |
| `completion_logprobs` | `int32` | `[2, C, T, 258]` | Chosen pair + up to 128 alt pairs (`[token_id, fp32_bits]`) |
| `logprob_requested` | `int32` | `[C]` | Nonzero for requesting lanes in this submission |
| `logprob_token_ids` | `int32` | `[C, 128]` | Caller-selected token IDs per slot |
| `logprob_token_id_counts` | `int32` | `[C]` | Explicit count (`0` = natural top-20; `1..128` = uploaded prefix) |

The input group is all-or-nothing on sampling graphs (declaring either ID input
requires all five buffers); `completion_logprobs` cannot be uploaded. Each
submission clears unused flags and counts, nonzero counts require the slot's
flag, and graphs without logprob outputs receive neither flags nor transfers.

- **Pitched D2H readback:** reporting frames copy `T * C * 4 * (2 + 2 * W)`
  bytes in one pitched D2H transfer, where `W = max(20, max_explicit_count)`
  (`168 * T * C` bytes at natural width-20; `1,032 * T * C` at explicit
  width-128). Source pitch follows core storage; compact pinned decoding uses
  the copied pitch, while mapped-host decoding uses core pitch. Frames with no
  requesting lane copy `0` bytes.
- **Storage footprints:** 258-field `completion_logprobs` takes `2,064 * T * C`
  bytes per rank, each mixed-role private output takes `2,064 * T * C`, and two
  pinned generation frames take `2,064 * T * C` on discrete GPUs.
  `logprob_token_ids` plus `logprob_token_id_counts` take `516 * C` bytes per
  rank (`1,032 * C` across two input staging frames before alignment). A
  42-field core (chosen + 20 natural alts, no ID inputs) uses `336 * T * C`
  bytes for each of those three output figures and neither ID input.
- **Upload bytes:** every submission uploads `4 * C` count bytes per rank (one
  descriptor) plus `4 * sum(N)` explicit ID bytes. Remote TP wire messages
  carry `4 * C + 24` bytes per peer for counts plus `4 * sum(N)` payload bytes
  and `24` bytes per uploaded prefix per peer; same-process rank threads share
  uploads directly.

## Writers, commit ordering, and kernel invariants

The logprob writer runs after token write/commit (and speculative acceptance
broadcast), reducing only lanes whose slot and epoch match the active record
and whose record emits a token. Duplicate, inactive, stale, rejected,
exhausted, and unoffered positions do no work, and packed columns beyond the
committed prefix are never read. Raw target logits stay disjoint from filtering
scratch and live until logprob writes finish. Maintenance, vision, and invalid
rounds write records only—readers check record emission, never stale payloads.
Mixed prompt/decode graphs keep disjoint private role outputs and merge only
the active frame so the inactive frame's in-flight transfer is untouched.

FlashInfer's deterministic graph-safe selection exceeds SM120 shared-memory
limits for this contract, so prepared tiled reductions run with no
`[rows, vocabulary]` FP32 copy, no runtime compilation, and no serving
allocation. Sort keys rank post-subtraction FP32 logprobs descending and token
IDs ascending (smallest ID wins cutoff ties), normalize signed zero (`-0.0`),
and exclude padded vocabulary lanes. Single-rank or gathered-logit paths use
`PreparedLogprobs` (`ignition/components/logprobs.py`); multi-rank
vocabulary-sharded speculative verification components live in
`local-inference-lab/hyperflare-recipes` and exchange compact 256-FP32-word
per-position all-gathers instead of full vocabulary matrices. Workspaces are
compiler-planned locals in the shared CUDA graph pool, export zero ranges
include completion frames, and a zero request flag skips vocabulary reads,
sorting, and payload writes.

## Transfer lifetime, TP, and text attribution

The executor copies the active frame after the producing graph event and
retains a physical-slot request mask per pending frame so stale unrelated lanes
are never decoded. Decoding completes before frame release. Chosen IDs must
match emitted token IDs (missing or mismatched entries fail the request rather
than dropping silently); errors and host stops suppress later tokens in the
frame. Only the coordinating TP rank copies payloads; peers keep identical
layouts and flags, and peer agreement never transports or compares logprobs.

Token byte lookup preserves byte-level and byte-fallback pieces before UTF-8
replacement and cleanup. The incremental decoder tracks provisional starts and
refines matching byte ranges (handling literal replacement characters and split
UTF-8 without prefix copies); completion offsets count at provisional starts.
String-stop filtering retains only contributing tokens before the stop
(partially returned tokens keep full bytes); silent ignored EOS keeps
generation order, while terminating EOS and token-ID stops produce no entry.
Queues remain bounded: streaming Chat/Completions drain without history, while
Responses retains output-part entries bounded by the prepared output/context
limit and selects a token only when its first text byte falls inside a
parser-reported content range (excluding reasoning, tool data, stripped
whitespace, delimiters, and synthetic content).

## Compatibility

Named buffers only (no dedicated Protobuf or completion-record fields) define
three core tiers:

1. **No logprob buffers (`K = 0`):** serves, advertises `allow_logprobs: false`,
   and rejects logprob requests with HTTP 400.
2. **Natural-only (`2 + 2 * K`, `1 <= K <= 20`):** declares
   `completion_logprobs` and `logprob_requested` without ID inputs; serves
   natural alternatives and rejects `logprob_token_ids`.
3. **Full 5-buffer bundle:** declares 258-field `completion_logprobs`,
   `logprob_requested`, `logprob_token_ids`, and `logprob_token_id_counts`;
   serves natural top-20 and up to 128 explicit IDs.

Sampling graphs must bind `logprob_requested` and, when declared, both ID
inputs; malformed layouts fail loading. `CompletionOutputs.allocate` always
allocates the 5-buffer bundle.

## Prompt scoring

Protobuf defines `SCORED_PREFILL` as operation `12` and `PROMPT_TARGET_TOKEN`
as value source `39` with no dedicated message fields. `--prompt-logprobs`
defaults off (no scoring buffers or graphs); enabled capacities start at `128`
and grow by 4x up to the chunk limit without altering ordinary catalogs.

Scored cores declare `prompt_target_tokens: int32[N]` (bound only by
`SCORED_PREFILL`, covering every scored graph's token capacity, where row `j`
is prompt token `chunk_start + j + 1` or `-1` at prompt end and inside image
spans) and `prompt_logprobs: int32[2, N, 43]` (actual token ID, FP32 logprob
bits, 1-based actual rank, and 20 `[token_id, fp32_bits]` alts; invalid rows
write `-1`, `NaN`, rank `0`, alt IDs `-1`), requiring generation logprob
storage with `>= 20` alternatives. Partial or malformed layouts fail load;
cores without scoring reject prompt logprob requests with HTTP 400.

`SCORED_PREFILL` updates identical cache, continuation, and draft state as
prefill and may sample the final chunk's next token (zero output budget runs
prefill only). The recipe-side scorer projects at most 64 rows at a time
(`[64, local_vocabulary]` max logits) with two compact 256-byte per-row
per-rank exchanges for global normalization, exact rank counting, and top-20
merging. Rank zero reads back each scored chunk into pinned storage without
holding full prompts on GPU and emits chunks before generated tokens; position
zero and image positions emit `null`.

Recipes using bounded sliding-window approximations in long ordinary prefill
evaluate all layers over all rows during `SCORED_PREFILL`, so the final prompt
token's score can differ from the first generated token's logprob. Uncached
prefill with non-deterministic routed-expert reduction order is not
bit-repeatable across fresh runs (one BF16 ULP can amplify across routing), so
accuracy checks compare against fresh-run spread rather than bitwise equality.
`--prompt-logprobs` adds fixed device memory for scoring buffers, scratch, and
scored-prefill graphs (reducing KV capacity) plus GPU scoring and CPU response
formatting (including Completions `echo` arrays), while unscored prefill and
decode keep unchanged GPU cost.

Helios selects `SCORED_PREFILL` independently of model identity: scored
requests bypass GPU and host prefix lookup while using shared reservation,
snapshot, and publication, and cannot enter a mixed graph's prompt role.
Readmission preserves prompt end and published score position, completes
remaining scores, and suppresses duplicates; unscored requests never select it.
Wire formats follow vLLM's
[completion](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/completion/serving.py)
and [chat](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/chat_completion/serving.py)
serving implementations.
