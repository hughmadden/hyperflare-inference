# Native inference APIs

Helios serves the loaded runtime core through four generation protocols.
Every protocol uses the same tokenizer, prepared chat template, image processor,
sampling defaults, scheduler, prefix cache, and CUDA graphs. Clients execute tools
and return their results in subsequent requests.

| Route | Input | Output |
| --- | --- | --- |
| `POST /v1/chat/completions` | Chat messages | Assistant message or chat chunks |
| `POST /v1/completions` | Raw text or token IDs, optionally batched | Text choices or completion chunks |
| `POST /v1/messages` | Anthropic messages and system blocks | Message content blocks or named SSE events |
| `POST /v1/messages/count_tokens` | Anthropic message request without generation | Exact prepared input token count |
| `POST /v1/responses` | Responses input items and instructions | Ordered output items or named SSE events |

`GET /v1/models` returns one card for the loaded model. Its `id` is the first
nonempty configured alias, or the checkpoint identifier when no alias is set.
`GET /v1/models/{model}` returns that same card for the checkpoint identifier or
any configured alias; repository IDs containing slashes are supported. Unknown
names return HTTP 404 with an OpenAI-style `model_not_found` error. Both routes
use the configured bearer authentication.

Model cards include the vLLM-compatible fields `id`, `object`, `created`,
`owned_by`, `root`, `parent`, `max_model_len`, and `permission`. `max_model_len`
is the effective serving context limit in tokens, including prompt and output.
`root` is the loaded model's identifier, `parent` is null, and `owned_by` is
`local`. `created` is the serving instance's discovery initialization time in
Unix seconds; cards and permission IDs stay stable until the server restarts.
Permissions advertise sampling and viewing. `allow_logprobs` reflects the loaded
core’s generation logprob outputs; fine-tuning, engine creation, and search
indices are disabled.

The additional `flare` object reports prepared and selected serving metadata:

| Field | Meaning |
| --- | --- |
| `vocab_size` | Prepared output vocabulary size |
| `max_top_logprobs` | Prepared natural alternative-token capacity, at most 20; zero for a core without generation logprob outputs |
| `max_concurrency` | Selected maximum active requests |
| `prefill_chunk_size` | Maximum tokens in a prefill chunk, not the context limit |
| `default_max_tokens` | Default output-token budget when a request omits it; remaining context also bounds output |
| `sampling_defaults` | Prepared seed, temperature, filters, and penalties used for omitted request fields |
| `thinking_token_budget` | Operator default reasoning-token cap for conversational requests; null when unset |
| `sampling_ranges` | Inclusive `{min, max}` bounds for distribution parameters; null fixes a parameter at its prepared default; seed is request-controlled |
| `core_parameters` | Ordered per-request FP32 parameters declared by the model core; each entry contains `name`, `default`, and an optional inclusive `range` with `min` and `max` |
| `max_images_per_prompt` | Context-derived upper bound on image count; image sizes, framing, text, output, and HTTP body size further constrain admission; zero for text-only cores |
| `max_image_tokens_per_prompt` | Context-derived upper bound on image tokens across the entire conversation; text, framing, and output also occupy context; zero for text-only cores |
| `image_feature_window_tokens` | Prepared feature storage per active image request; chunked prefill reuses this storage across windows, so it does not limit total conversation image tokens |
| `max_image_tokens_per_image` | Image tokens one image may cost after the profile's normalization; the smaller of one prepared vision graph and one feature window; zero for text-only cores |
| `max_image_pixels` | Largest decoded image extent (width times height) accepted before normalization; zero for text-only cores |
| `max_image_bytes` | Largest encoded image accepted; zero for text-only cores |
| `input_modalities` | `text`, plus `image` when vision is prepared |
| `output_modalities` | `text` |

Generation requests always use the loaded model, regardless of the request's
`model` string. Returned generation objects carry the first non-empty served
name when one is configured, and the loaded model's identifier otherwise;
`/v1/models` advertises that same name.

## Ollama model discovery

`GET /api/tags` lists the loaded model using Ollama's discovery response format.
Its `name` and `model` match the identifier in `/v1/models`. `POST /api/show`
accepts `{"model": "NAME"}` for that identifier, the checkpoint identifier, or any
configured alias. An optional boolean `verbose` is accepted; both modes return
the same metadata. Missing, empty, or incorrectly typed names return HTTP 400;
unknown names return HTTP 404. Discovery errors use `{"error": "message"}`.
Both routes require the configured bearer key, when enabled. `/api/show` accepts
uncompressed JSON within the HTTP body-size limit. Authentication errors use
the OpenAI error format.

`/api/show` reports `completion`, plus `vision` when vision graphs are prepared,
`tools` when a tool parser is declared, and `thinking` when a reasoning parser is
declared. `model_info` contains `general.name`, `flare.context_length` (the
effective prompt-plus-output limit), and `flare.vocab_size`. These values come
from the loaded contract and serving limits, without model-name inference.

`details.format` is `flare`. Unavailable family, parameter-count, and quantization
labels are empty strings; `families` is empty. The listing reports unknown artifact
size as zero and unknown modification time as `0001-01-01T00:00:00Z`. Its `digest`
is a SHA-256 cache key over the prepared model identity and discovery details;
it changes when the model or advertised metadata changes. It is not an Ollama
manifest digest. Templates and tensor inventories are not exposed.

OpenCode v2 can discover Flare through its built-in Ollama provider. Merge into
`~/.config/opencode/opencode.json`:

```json
{
  "providers": {
    "ollama": {
      "settings": {"baseURL": "http://127.0.0.1:8000/v1"}
    }
  }
}
```

Add `settings.apiKey` when authentication is enabled. OpenCode polls the discovery
endpoints and uses `/v1/chat/completions` for generation; choose a discovered model
with `/models`. Its Ollama integration reads context, tool, and vision metadata;
reasoning controls may require client configuration. Flare implements
Ollama discovery only: `/api/chat`, `/api/generate`, and model-management routes
are not supported.

## Generation log probabilities

Logprobs describe the raw next-token distribution over the complete vocabulary:
`logit(token) - logsumexp(logits)`, with FP32 accumulation, before temperature,
penalties, grammar masks, and top-k, top-p, or min-p filtering. Speculative output
uses the target model's distribution at each committed position. The chosen token
is always included, even when outside the alternatives. Natural alternatives are
ordered by decreasing logprob, with increasing token ID for ties.

`ignition export` writes cores that provide up to 20 natural alternatives and
support explicit token IDs. A core whose logprob output stores fewer alternatives
keeps that limit (1..20) as `flare.max_top_logprobs`. A core without generation
logprob outputs advertises `allow_logprobs: false` and `flare.max_top_logprobs: 0`.
Requests beyond the loaded core's capacity return HTTP 400.

For Chat Completions, set `logprobs: true` and optionally `top_logprobs: 0..20`.
A positive `top_logprobs` requires `logprobs: true`; zero alone is accepted and
requests no logprobs. Buffered responses and streaming choices carry:

```json
{"logprobs":{"content":[{"token":"OK","logprob":-0.25,"bytes":[79,75],
  "top_logprobs":[{"token":"OK","logprob":-0.25,"bytes":[79,75]}]}]}}
```

There is one entry per returned generated token, including reasoning, tool-call,
and control tokens. Stream chunks may carry entries with an empty text delta,
particularly when the tokenizer buffers incomplete UTF-8. Concatenate entries in
stream order. A token's text can span multiple deltas, including a final parser
flush; each text delta does not require a new logprob entry.
A terminating EOS or token-ID stop has no entry. An EOS under
`ignore_eos` keeps its entry. A token partially clipped by a string stop keeps its
entry and full bytes; tokens entirely beyond the stop have no entries. `bytes`
contains the token's exact bytes, including partial UTF-8; `token` uses UTF-8
replacement characters where needed for JSON.

Completions accepts integer `logprobs: 0..20`. Each choice's `logprobs` has
parallel `tokens`, `token_logprobs`, `top_logprobs`, and `text_offset` arrays.
`top_logprobs` contains one token-to-logprob object per generated token.
`text_offset` counts Unicode characters from the start of the completion, including
positions inside a decoder span released for several tokens. `echo: true` also
returns prompt entries when the core was exported with
`--prompt-logprobs`; see below.

Responses accepts `include: ["message.output_text.logprobs"]` with optional
`top_logprobs: 0..20`. Entries use the Chat token shape and appear in each
`output_text` part's `logprobs`, and in `response.output_text.delta` events.
Only tokens whose first text byte belongs to output text receive entries there;
reasoning, tool calls, and delimiters do not. A token spanning a delimiter and
answer belongs to the delimiter, even if its suffix contributes answer text.
A reasoning delimiter spelled out in ordinary answer text is output text and
receives entries.
Other `include` values are ignored.

On these three endpoints, `return_tokens_as_token_ids: true` changes chosen and
alternative token strings to `token_id:<id>`; bytes remain exact. `/v1/messages`
rejects `logprobs`, `top_logprobs`, `return_tokens_as_token_ids`, and
`logprob_token_ids` with HTTP 400. Requesting logprobs does not change sampling:
`temperature: 0` is clamped as described under
[Reasoning, sampling, and usage](#reasoning-sampling-and-usage). Single-token
continuations work with `max_tokens: 1`, `continue_final_message: true`,
`add_generation_prompt: false`, `logprobs: true`, and `top_logprobs: 20`, omitting
temperature to use the model's prepared default.

On Chat, Completions, and Responses, `logprob_token_ids: [id, ...]` replaces
natural generation alternatives with those IDs in caller order. The request must
also enable generation logprobs through that endpoint's fields above. Supply at
most 128 elements before deduplication;
IDs must be nonnegative integers within the model vocabulary. Duplicates are
removed in first-occurrence order. Null and empty arrays behave as omission.
The sampled token is appended only when absent, so explicit results contain at
most 129 entries. Values use full-vocabulary normalization. Numeric top-k
options accept only 0..20 and do not truncate explicit results.

Prompt scores and echoed prompt entries always use natural alternatives.
Completions accepts validated IDs with `echo: true, max_tokens: 0`, which returns
no generation positions. Completions `top_logprobs` maps are keyed by decoded
token string and keep the first entry when several IDs decode to the same string;
use `return_tokens_as_token_ids: true` to distinguish IDs. Messages
rejects `logprob_token_ids`. A core without explicit-ID inputs rejects nonempty
selections before admission with HTTP 400 and a message to re-export.

### Prompt log probabilities

Export with `ignition export … --prompt-logprobs` to capture scored prefill graphs.
The flag defaults off. Cores without those graphs return HTTP 400 for prompt
logprob requests and continue serving other requests unchanged.

Completions and Chat Completions accept integer `prompt_logprobs: 0..20`, independently
of generation logprob options. Streaming with this field is rejected, including
zero. Completions place the result at `choices[i].prompt_logprobs`; chat places it
at the response's top-level `prompt_logprobs`. The result is a list aligned with
prompt token positions (the rendered prompt for chat). Its first entry and image
positions are `null`. Each other entry maps token IDs to the actual token and up
to the requested number of alternatives. `decoded_token` remains decoded text
when `return_tokens_as_token_ids` changes the Completions token strings:

```json
[null, {"42":{"logprob":-0.25,"rank":1,"decoded_token":" answer"},
        "17":{"logprob":-2.5,"rank":2,"decoded_token":" question"}}]
```

Values describe the raw distribution before sampling transforms, as generation
logprobs do. Every rank is one plus the number of vocabulary entries with a
strictly greater reported logprob. Equal values share a rank. Alternatives use
decreasing logprob and increasing token ID to break ties. Non-finite logprobs are represented
as `-9999.0`. The actual token is always included, even outside the alternatives.

For Completions, `echo: true` with integer `logprobs: 0..20` requests prompt scoring
and prepends prompt entries to the Completions `logprobs` arrays. Position zero and
image positions have null `token_logprobs` and `top_logprobs`. Prompt `text_offset`
counts characters in the preceding decoded token strings; generated offsets start
after the echoed text. Streaming echo emits one logprob frame per completed
prompt chunk, before generated entries. Buffered completions also include
`choices[i].prompt_logprobs`. An explicit `prompt_logprobs` value overrides the
inferred count for that field; `logprobs` controls the Completions arrays.

For Completions, `max_tokens: 0` with prompt scoring submits the prompt and
returns zero generated tokens with `finish_reason: "length"`. Chat Completions
requires a positive output limit, including for prompt scores, as vLLM does.
Prompt and generation logprobs can share a request. Scoring starts from an uncached
prompt and may publish prefix checkpoints for other requests. Responses and Messages reject
`prompt_logprobs`.

## Transport and admission

Generation uses HTTP JSON or `stream: true` with SSE. WebSockets, background
execution, and hosted tools are unsupported; `GET /v1/responses` (including
WebSocket upgrade requests) returns HTTP 400 (`invalid_request_error`).
Anthropic requests require `anthropic-version: 2023-06-01`.

When a serving key is configured, OpenAI routes use `Authorization: Bearer KEY`.
Anthropic routes also accept `x-api-key: KEY`; supplying both headers requires
both to match. `/health` and `/metrics` are unauthenticated. Flare reads its
serving key from `[server] api_key` in its configuration file, or from
`--api-key-file`, which overrides it; an empty key disables authentication.
Client configuration does not affect it.

Generation request bodies support `identity`, `gzip`, zlib `deflate`, `br`, and `zstd` content
encodings. Both encoded and decoded bodies are bounded by `max_body_bytes`
(32 MiB by default). Decompression and frontend processing share the bounded
frontend worker pool. Invalid requests receive protocol-specific JSON errors;
failures after streaming begins produce protocol-specific terminal error events.

Chat Completions, Completions, and Responses errors are
`{"error": {"type", "message", "param": null, "code"}}`; Messages errors are
`{"type": "error", "error": {"type", "message"}}`. Malformed, unsupported, and
over-context requests return HTTP 400 (`invalid_request_error`); a missing or
invalid key returns 401 (`authentication_error`); an encoded or decoded body
over `max_body_bytes` returns 413 (`request_too_large`); an unknown
`Content-Encoding` returns 415; exhausted HTTP admission slots return 429
(`rate_limit_error`); and a full model request queue, paused admission, or an
unavailable runtime return 503. Execution and output-validation failures
return 500. 5xx errors use `server_error`, or `api_error` on Messages. On Chat
Completions, Completions, and Responses, typed HTTP 400 rejections set
`error.code` to `context_length_exceeded`, `unsupported_feature`,
`invalid_grammar`, or `invalid_image` while keeping `error.type` as
`invalid_request_error`. Responses for requests that reach model submission
carry an `x-request-id` header.

Streaming requests return HTTP 200 and SSE headers after frontend validation and
bounded enqueue, without waiting for GPU admission or prefill. Admission failures
after enqueue are terminal SSE errors under HTTP 200; buffered requests receive
the corresponding HTTP error status. Chat Completions emits its initial
`{"role":"assistant","content":""}` delta only after the first generated token
is available, including tokens hidden by stop matching or text decoding. Chunked
prefill and cache restoration produce no chat data chunks before that token.
A failure before the first token produces an error without a role chunk or
`[DONE]`. SSE keepalive comments may precede generation during waits longer than
15 seconds.

Each completion batch reserves one admission slot per generated choice. Every
child is prepared and validated before the group is submitted to the native
worker. An oversized group is rejected; temporary admission exhaustion returns
429. Disconnecting a stream cancels all unfinished children, and native work
drains before its resources are reclaimed. A connected reader can pause and
resume without losing generated output. Each response buffers up to its allowed
output length, including requested token observations and prompt scores. Storage
grows with queued data; large paused responses can retain more CPU memory.
Finished responses awaiting delivery count toward the admission limit,
but occupy no model execution slot or live KV cache.

## Health and metrics

`GET /health` returns `{"status":"ok"}` while the model runtime is healthy and
HTTP 503 with an error object otherwise. Neither this route nor `/metrics`
requires the serving key: both report aggregate state without request content.

`GET /metrics` returns Prometheus text exposition format 0.0.4 by default.
Counter and gauge names start with `flare_`, such as
`flare_generated_tokens_total`, `flare_active_requests`, and
`flare_free_kv_pages`. The only histograms describe host prefix-store lookups:
`flare_host_cache_missing_tokens`, `flare_host_cache_estimated_transfer_ns`, and
`flare_host_cache_estimated_prefill_ns`. Beyond the JSON fields below, the
text includes speculative and proposal counters by batch, width, or depth, graph
launches by kind, embedding row-cache counters, HTTP admission gauges, and
uptime.

The route returns one JSON object instead when the query contains `format=json`,
or when the `Accept` header gives `application/json` a higher quality than
`text/plain`; at equal quality the earlier media range wins. `format=prometheus`
selects text regardless of `Accept`, and any other `format` value returns HTTP
400. Requests without an `Accept` header, and Prometheus scrapers, receive text.
`flare_helios::server::Snapshot` deserializes the object, reading absent fields
as zero, and `flare_helios::server::view` holds the rate history and plots of
the serving terminal dashboard.

The fields in the table are integers except `learned_drafter`. Totals count from
server start; `active`, `pending`, the page fields, and the host record fields are
instantaneous gauges. The object also contains `first_response`, an object with
`median_seconds` (null without samples), `samples`, `window_seconds`, `capacity`,
and `truncated` describing server-side time from HTTP admission to the first
offered answer or reasoning text over a 60-second window, and one integer per
image-preparation and prepared-input cache metric under its Prometheus name
without the `flare_` prefix, such as `input_decoded_images_total`.

| Field | Meaning | Prometheus metric |
| --- | --- | --- |
| `prefill_tokens` | Prompt tokens consumed by completed prefill, excluding padding and prefix reuse | `flare_prefill_tokens_total` |
| `generated_tokens` | Committed generated tokens, including EOS and tokens withheld by text stops | `flare_generated_tokens_total` |
| `decode_weight_bytes` | Bytes of weights one decode step reads for one request, as the core's recipe declares for its checkpoint; zero when undeclared. Times verification steps per second it is the weight bandwidth the model consumes, shown as WEIGHTS on the dashboards | `flare_decode_weight_bytes` |
| `draft_steps` | Draft positions run by the learned drafter; zero without one | none |
| `verify_steps` | Completed speculative or verification graphs | sum of `flare_speculative_rounds_total` |
| `verification_drafts` | Draft positions allocated for progressing request rounds, including rejected drafts and excluding padding | `flare_verification_draft_tokens_total` |
| `verification_rounds` | Progressing decode or verification request rounds, including zero-draft rounds | `flare_verification_request_rounds_total` |
| `accepted_drafts` | Accepted draft tokens, excluding the bonus token | `flare_accepted_draft_tokens_total` |
| `draft_rounds` | Request rounds that offered at least one draft | `flare_draft_request_rounds_total` |
| `active` | Model slots with a live request | `flare_active_requests` |
| `pending` | Requests waiting in the model scheduler | `flare_pending_requests` |
| `completed` | Requests whose generation completed successfully | `flare_requests_completed_total` |
| `reasoning_budget_cuts` | Requests whose reasoning was closed by their hard token budget | `flare_reasoning_budget_cuts_total` |
| `failed` | Requests failed by admission, execution, grammar, or output processing | `flare_requests_failed_total` |
| `replay_gpu_ns` | Sum of maximum rank-local CUDA durations of completed graphs, including readiness waits | `flare_replay_gpu_nanoseconds_total` |
| `replay_readiness_wait_ns` | Exposed embedding readiness delay measured across ranks, for both RAM and disk delivery | `flare_replay_readiness_wait_nanoseconds_total` |
| `replay_readiness_samples` | Completed graphs with prepared readiness timing outputs; zero for cores without them | `flare_replay_readiness_samples_total` |
| `reused_tokens` | Tokens covered by GPU prefix-cache hits | `flare_cache_reused_tokens_total` |
| `cached_pages` | KV pages owned by immutable checkpoints | `flare_cached_kv_pages` |
| `free_pages` | KV pages reusable after completed GPU fences | `flare_free_kv_pages` |
| `total_pages` | Pages in the per-rank KV pool | `flare_total_kv_pages` |
| `page_tokens` | Logical history tokens per KV page | `flare_kv_page_tokens` |
| `host_hits` | Requests attached to a successfully restored host prefix | `flare_host_cache_hits_total` |
| `host_reused_tokens` | Successfully restored tokens beyond each request's admission GPU prefix | `flare_host_cache_reused_tokens_total` |
| `host_memory_records` | Checkpoint records in the host store's registered memory | `flare_host_cache_memory_records` |
| `host_disk_records` | Ready indexed checkpoint records in the host store's record directory | `flare_host_cache_disk_records` |
| `host_bytes_out` | Bytes copied from GPU checkpoints to the host store | `flare_host_cache_bytes_out_total` |
| `host_bytes_in` | Bytes copied from the host store into GPU pages and rows | `flare_host_cache_bytes_in_total` |
| `learned_drafter` | Boolean: the model has a learned drafter | none |

GPU checkpoint retention exports `flare_checkpoint_captures_total{role}` with
`anchor`, `message`, and `endpoint` roles, and
`flare_checkpoint_skips_total{reason}` with `unknown_cost`, `work_budget`, and
`storage` reasons. Skip counters count selection or capture rejections, not failed
requests. The `storage` reason includes optional `Endpoint` captures declined
when available storage cannot preserve running decode headroom or would evict
more age-discounted protected leaf tokens than the capture's marginal token gain.
`flare_checkpoint_extra_work_nanoseconds_total` sums charged predicted
extra prefill and copy work; it is not a GPU timing measurement.
`flare_checkpoint_anchor_reservations` reports unused anchor guards, excluding
armed destinations and in-flight copies.
`flare_host_cache_copyout_headroom_deferrals_total` counts local copy-out offers
deferred by the GPU headroom check before acquiring checkpoint pins.

Host retention also exports `flare_host_cache_held_total{tier}` and
`flare_host_cache_dropped_total{tier,reason}`, with `dram` and `nvme` tiers and
`end_of_chain`, `oversize`, `io_error`, and `pool_refused` (pooled deployments only)
drop reasons.

`flare_host_cache_root_records_total{tier,reason}` and
`flare_host_cache_root_pages_total{tier,reason}` count roots and their pages.
`first` means the checkpoint offered no ancestor. `no_held_ancestor` means
the tier stored a root despite receiving candidates.
`flare_host_cache_deeper_link_records_total{tier}` and
`flare_host_cache_deeper_link_pages_total{tier}` count records linked under a
later offered ancestor and the tail pages they carried. The scheduler offers
up to 256 ancestors per publication. A pool put offers up to 4096 candidates,
including local parents and the nearer ancestors offered along the chain.

For these four counters, `dram` counts copies started from the GPU and
`pool` counts puts the manager stored. `pool` is the shared manager, not this
process's local disk tier, which other `flare_host_cache_` families label
`nvme`. Pool root counters cover local roots
that the manager also stored as roots. A `Present` outcome and
a disk-only store's local writes contribute zero. The gauge
`flare_host_cache_parked_records` counts complete DRAM copies awaiting disk
writes. `flare_host_cache_store_skipped_total` includes duplicates, retries, and
unprofitable disk-only rejections; it is not a dropped-record counter, and
`flare_host_cache_store_reasons_total{reason}` breaks down synchronous non-queued
store outcomes (`inflight`, `slabs`, `queue`, `budget`, `oversize`, `present`,
`unprofitable`). Write-side profitability skips across tiers are exported by
`flare_host_cache_spill_skipped_unprofitable_total{tier}` and
`flare_host_cache_spill_skipped_unprofitable_bytes_total{tier}` (`tier="nvme"` or
`"pool"`), counting skipped write bytes (packed stored bytes when already
compressed in L1 DRAM, otherwise uncompressed tail-plus-row bytes). Local checkpoint pool capacity is
reported by `flare_host_cache_slots_in_use`, `flare_host_cache_slots_total`
(including automatic intake when local disk is enabled), and
`flare_host_cache_intake_slots`. Used slots include pages, row pieces, and
staging allocations. On-disk storage separates ready indexed records and their logical lengths
(`flare_host_cache_disk_records` and `flare_host_cache_disk_bytes`) from
uncommitted reservations for parked or in-flight writes
(`flare_host_cache_disk_reserved_records` and
`flare_host_cache_disk_reserved_bytes`). Pooled deployments also export
`flare_host_cache_pool_inbound_bytes_per_second{level}` with `neighbour_gpu`,
`host_dram`, `host_nvme`, and `remote_nvme` source levels for the pool's source
ranking estimates, leaving `flare_host_cache_inbound_bytes_per_second` for the
local store's measured restore rate.

When a loaded core declares `Execution.async_transfers` channels, `/metrics`
also exports lock-free per-channel gauges and counters labeled by `channel` and
the global `rank` ID: `flare_async_transfer_device_pool_bytes`,
`flare_async_transfer_host_pool_bytes`,
`flare_async_transfer_submitted_cmds_total`,
`flare_async_transfer_completed_cmds_total`,
`flare_async_transfer_canceled_cmds_total`,
`flare_async_transfer_rejected_cmds_total`,
`flare_async_transfer_bytes_disk_to_host_total`,
`flare_async_transfer_bytes_host_to_dev_total`,
`flare_async_transfer_bytes_disk_to_dev_total`, and
`flare_async_transfer_last_error`. Cores without async transfer channels omit
these series.

Dashboard DEPTH is the change in `verification_drafts` divided by the change in
`verification_rounds` over the sampling window. It averages each request's planned
draft-prefix length, including zero-draft rounds, rather than graph width or batch
capacity. For packed speculation, completion records report the prefixes allocated
on the GPU before target verification. Prefill, resume sampling, inactive padding,
failed lanes, and terminal rounds without progress do not enter this average.

## mDNS advertisement

A serving process advertises its HTTP endpoint over mDNS/DNS-SD, so a client on
the same link can find it without being given an address. The process that
serves the HTTP API registers one instance of the service type
`_ai-gateway._tcp.local.`: a single-process `flare run` and rank zero of a
multi-host group by default, and the desktop application when
`[server] advertise = true` is set. Peer ranks and `ignition debug-serve`
advertise nothing.

The record follows the DNS-SD profile for HTTP endpoints that serve AI wire
protocols, specified by the Internet-Draft
[`draft-su-ai-gateway-discovery-00`](https://datatracker.ietf.org/doc/html/draft-su-ai-gateway-discovery-00/).
The service name `ai-gateway` is the draft's proposal and is not registered
with IANA. The record describes the endpoint and its routes. It names no model:
a client reads `/v1/models`.

The listener's bind address selects what is advertised:

| Listener bind address | Advertised addresses |
| --- | --- |
| Loopback, such as `127.0.0.1` or `::1` | None; no instance is registered |
| `0.0.0.0` | The IPv4 addresses of every non-loopback interface |
| `::` | The IPv6 addresses of every non-loopback interface, except link-local ones (`fe80::/10`). Also their IPv4 addresses when the listener accepts IPv4: on Linux unless `net.ipv6.bindv6only` is set, and never on Windows |
| Any other address | That address, on the interface that holds it |

A wildcard listener publishes no IPv6 link-local address, because a client
can use one only on the link it belongs to and every interface's link-local
address has the same prefix. A `::` listener that accepts no IPv4, on a host
whose only IPv6 addresses are link-local, therefore has nothing to advertise
and reports that the advertisement could not start.

The default bind address is `127.0.0.1`, so an endpoint is advertised only when
`--host` or `[server] host` selects another address. `--no-advertise` and
`[server] advertise = false` disable the advertisement of `flare run`; see
[native serving flags](cli-design.md#32-native-serving-flags). The desktop
application advertises only when `[server] advertise = true` is set, because
its Settings have no control for the advertisement. Interfaces that
are down or point-to-point are not used. A wildcard listener follows interface
address changes while it serves.

The instance name is `<hostname>:<port>`: the host's name up to its first dot,
cut to 57 bytes, followed by the listener's port. Several servers on one host
therefore have distinct names. mDNS conflict resolution appends ` (N)` to a
name that another responder on the link already holds, so identify a server by
its `id`, not by its name. The SRV record carries the listener's bound port and
the target `flare-<id>.local.`, a host name that belongs to this advertisement.
The A and AAAA records of that name carry the advertised addresses; on each
link they are the addresses within that interface's subnets. Flare publishes no
records for the host's own `<hostname>.local.` name.

The TXT record carries these keys:

| Key | Value |
| --- | --- |
| `txtvers` | `1`, the version of this key set |
| `path` | `/`, the prefix the `/v1` routes are mounted under |
| `tls` | `0`: the listener speaks plain HTTP |
| `auth` | `1` when a serving key is configured, otherwise `0` |
| `protocols` | `chat-completions,responses,messages,completions,count-tokens`: the routes `/v1/chat/completions`, `/v1/responses` over HTTP, `/v1/messages`, `/v1/completions`, and `/v1/messages/count_tokens` |
| `product` | `flare` |
| `id` | The random 64-bit identifier of this server start, as 16 lowercase hexadecimal digits. Generated request identifiers such as `chatcmpl-<id>-<n>` contain the same digits |

The first four keys are the profile's required keys; the others are optional in
it. Flare publishes none of the profile's per-protocol DNS-SD subtypes, so a
client that browses a subtype such as `_responses._sub._ai-gateway._tcp` does
not find it; browse `_ai-gateway._tcp` and read `protocols`.

Flare registers the instance after the listener is bound and the model runtime
is ready. It sends the mDNS goodbye before it closes the listener, when the
operator stops it and when `flare run` exits because the runtime stopped
unexpectedly. The desktop application sends the goodbye when the model session
stops. A killed process sends no goodbye: clients keep its SRV and address
records for up to 120 seconds and its PTR and TXT records for up to 75
minutes. The unauthenticated `/health` route reports whether an advertised
endpoint is serving.

An advertisement that cannot start does not stop or delay serving. `flare run`
prints `Could not advertise over mDNS: REASON` to stderr once and serves
without it, and the desktop application reports the reason in its status
detail. The causes are an unavailable mDNS port (UDP 5353), no interface that
joins the mDNS multicast group, and an unreadable host name.

mDNS reaches one link. It does not cross routers or a container bridge
network, and a network that blocks multicast carries no advertisement; give
such clients the address directly.

## Conversation and tool semantics

The neutral request representation in `helios/src/server/inference.rs` separates
conversation messages from raw prompts. Conversation parts represent text,
images, reasoning, tool calls, and tool results. Protocol decoders populate these
types directly. `server/request.rs` lowers them into the prepared chat template
and model frontend; no endpoint translates through another endpoint's JSON.
When developer instructions are present, system and developer instructions become
one leading system message. Instruction sections retain their role labels and
request order; ordinary conversation messages retain their relative order.
Conversations without developer messages use the template's native system-role
rules where supported. The shared frontend probes the prepared template once for
inline system-message support. If the template rejects or omits inline system
text, noninitial system messages become user messages at the same positions,
with their text wrapped in `<system>...</system>`. Text blocks are joined with
blank lines. The leading system message and preceding conversation remain
unchanged. This conversion supplies a textual role cue; it does not provide a
native system role to models whose templates cannot represent one inline.

Text that a request supplies is ordinary text. A message, instruction, tool
schema, tool argument or object key that spells a control token of the model
(`<think>`, a role marker, an image placeholder) is tokenized as the characters
it spells; only controls the chat template writes keep their token IDs. A
control is an added token that is special, or that the chat template or one of
its defaults names (a role, reasoning, tool or image marker), or that the
model's prepared syntax names as a marker: its reasoning delimiters and terminal
markers, the markers of its tool-call parser (its delimiters and, for GLM, its
argument tags), and its image tokens. Every other added token is lexical text,
for example GLM's `/nothink` or a fill-in-the-middle marker, and request text
that spells one tokenizes to that token. Request text is ordinary text with one
exception: the RADIO image layout (the C-RADIO encoder of Nemotron) lets message
text place `<image>` placeholders, so text that spells `<image>` positions an
attached image when the spelled placeholders and the ones the template writes
together account for every attached image, and is ordinary text otherwise. Text
that spells a control counts more tokens in `usage.prompt_tokens` than the
single control token would, and its prefix-cache keys differ from those of a
prompt that holds the token. On models with a Jinja chat template, prefilling an
assistant message with `<think>` or a DSML opener through
`continue_final_message` or Anthropic continuation therefore does not start the
reply in reasoning or in a tool call. Generated control text that a client
echoes back as plain text in a later turn re-enters as ordinary tokens, so the
prefix cache does not cover that turn. DeepSeek and Inkling prompts use native
encoders that tokenize request text as ordinary text.

Model output parsers emit neutral semantic events. The ordered accumulator in
`server/output.rs` retains text, reasoning, and tool blocks. Protocol encoders use
the same accumulated output for buffered responses and SSE. When a model output
parser supplies no tool-call identifier, Helios synthesizes a deterministic
37-character ASCII identifier (`call_` followed by 32 lowercase hexadecimal
digits hashed from the request identifier—which embeds a random per-server-start
run ID and monotonic counter—together with the choice index on Chat Completions
and the call index). This format stays within the 40-character OpenAI Chat
Completions maximum and the `[a-zA-Z0-9_-]+` character set accepted across Chat
Completions, Responses, and Messages, keeping synthesized identifiers distinct
across calls, choices, requests, server restarts, and hosts. Tool arguments are
JSON objects, bounded to 8 MiB. The model parsers buffer tool envelopes until
they are complete, so argument events do not imply incremental generation of an
unfinished call. Truncated tool envelopes are omitted and the response reports
its output limit. At natural completion, tagged tool parsers accept a non-strict
call whose inner arguments are structurally complete and self-delimited when
only its closing wrapper tag is omitted; undecided openers, bare headers
without a closing argument delimiter, unclosed arguments, trailing text, and
unclosed strict calls remain errors.

DeepSeek reasoning and both DSML tool syntaxes use the pinned official
`deepseek-recipe` state machine. Helios adapts its actions into the same neutral
events, validates nonempty tool names and JSON objects with nonempty, unique
argument names, and publishes each call when its arguments complete. A parameter
tag that closes before its string attribute is discarded, so the following
well-formed parameter is parsed normally. A parameter marked `string="false"`
keeps its JSON type if its text decodes as one value
inside the argument object. If decoding fails, Helios retains the original
text as a JSON string. This includes valid JSON exceeding 126 levels of array
or object nesting within the parameter. The combined size of the UTF-8 tool
name and complete JSON argument object is limited to 1 MiB, including escapes
and delimiters. Helios rejects a larger call before publishing it. Closing the
outer calls block ends parsed output and discards subsequent generated text.
The official parser owns markup recognition, including its tolerance of omitted
or partial tags. Structured answers become verbatim when ordinary answer content
begins, preserving scalar JSON, Lark output, and markup inside string values.
Shared runtime handling owns token accounting, stop filtering, and termination.

The terminal event carries a termination cause, and each protocol maps the
cause to its finish reason. An output limit reports `length` on Chat
Completions and Completions, `max_tokens` on Messages, and `incomplete` with
`incomplete_details.reason` `max_output_tokens` on Responses, even when parsed
calls completed the answer. Otherwise, when parsed calls complete an answer the
user did not stop, Chat Completions reports `tool_calls` and Messages
`tool_use`; raw Completions rejects tool parameters. Any other cause reports
`stop` on Chat Completions and Completions, `stop_sequence` on Messages for a
matched string stop and `end_turn` for every other cause, including an honored
end-of-sequence token and an explicit token stop, and `completed` on Responses.
The cause is decided at the terminal token: an honored end-of-sequence token or
a matched string stop that lands on the final allowed token is the cause, so
the response reports the stop reason rather than the limit reason. A request
admitted with `ignore_eos` does not treat end-of-sequence tokens as
terminating, so one that exhausts its output limit reports the limit reason
even when its last generated token is end-of-sequence. A request the scheduler
cannot grow past page capacity also reports the limit reason before the
declared limit is reached.

A reasoning delimiter that the tokenizer encodes as one token, such as
`<think>`, `</think>`, `</mm:think>`, Gemma 4's `<channel|>`, or a
contract-defined think-tag delimiter, opens or closes reasoning only when the
model generates that token. When a model writes the same text in ordinary
pieces, for example while explaining a chat template, the text remains
reasoning or answer text. Delimiters that span several tokens, such as
Gemma 4's `<|channel>thought` or multi-token contract think-tag delimiters, are
matched as text, as are DeepSeek's delimiters, which the official parser
recognizes. Structured-output grammars follow the same rule: they end reasoning
only at the delimiter token. A structured answer may contain the delimiter
token, which it returns as text. If a model ever writes its real closing
delimiter in ordinary pieces, the rest of its output remains reasoning. Under a
structured-output grammar, reasoning then cannot end, so the request runs to
its token limit without an answer.

Qwen treats `<tool_call>` as an implicit end to reasoning. Function-tag calls
complete at `</function>` and accept omitted outer tool tags in answer content.
A `<tool_call>` or `<function=` tag starts a call only when followed by a
`<function=NAME>` header and a parameter or `</function>` tag; other mentions,
such as a quoted tag in prose, remain reasoning or answer text. A complete
call written in prose, inline or on its own lines, still parses as a call and
ends reasoning. A tag still undecided when generation ends is parsed as an
incomplete call. GLM's `<tool_call>` likewise starts a call only when followed
by a function name and an `<arg_key>` or `</tool_call>` tag.
Gemma 4's `<|tool_call>` opener, MiniMax's namespace-prefixed opener, and
tagged JSON (`TAGGED_JSON`) contract-defined openers always start a call; they
do not take part in this check. Tagged JSON expects a JSON object body
`{"name": "...", "arguments": ...}` between its declared open and close
delimiters (with `arguments` as a JSON object, a JSON-encoded object string,
`null`, or omitted as `{}`), and occurrences of the closing delimiter inside
JSON string literals remain part of the body. Strict function tool schemas
(`strict: true`) are not supported for tagged JSON tool calls, though
`response_format` JSON schemas remain supported. DeepSeek
DSML and XTML are parsed by their own parsers rather than this path.
A missing `</parameter>` is closed by the next parameter or function boundary.
When a non-strict tagged call omits its closing wrapper tag at natural
completion, each dialect accepts it only when its argument body is
self-delimited with no trailing non-whitespace: GLM requires at least one closed
`<arg_key>...</arg_key><arg_value>...</arg_value>` pair without `</tool_call>`,
function-tag parsers require at least one closed `<parameter=...>...</parameter>`
without `</function>` (also accepted when closed by `</tool_call>`), Gemma 4
requires a balanced `{...}` argument object without `<tool_call|>`, MiniMax
XML requires at least one closed parameter element without `</invoke>` (also
accepted when closed by `</tool_call>`), and tagged JSON requires a complete
tool-call JSON object with no unclosed JSON string. Bare headers without a closing argument
delimiter, undecided openers, unclosed arguments, strict calls missing their
wire closer, and calls cut off by output limits or stop sequences are never
recovered.
Parameter schemas guide
best-effort type conversion; non-strict schemas do not reject invalid values.
Qwen removes one leading and one trailing wrapping newline from parameter values;
MiMo's compact tags preserve their values verbatim, including indentation and
newlines.

Supported tools are client-executed JSON functions with `tool_choice` set to
`"auto"`, `"none"`, `"required"`, or a named tool. Anthropic's `{"type":"any"}`
selects required mode. Named selection uses
`{"type":"function","function":{"name":"lookup"}}` in Chat Completions,
`{"type":"tool","name":"lookup"}` in Messages, and
`{"type":"function","name":"lookup"}` in Responses. Responses custom tools use
`{"type":"custom","name":"lookup"}`; namespaced tools use `namespace__name`.
The selected tool must be declared and its type must match.

Named selection presents only the selected tool definition to the model, retaining
conversation history and adding no instructions or decoding constraints.
Buffered and streaming responses omit ordinary assistant answer text while
preserving reasoning and tool arguments. Usage includes all generated tokens,
including omitted answer text. Every returned call must target the selected tool,
and at least one completed call is required. A call to another tool fails before
that call is emitted. Missing and incomplete calls fail as in required mode.

With tools enabled and `tool_choice: "auto"`, parseable calls to
undeclared tools are returned with their generated names and arguments in both
buffered and streaming responses across all three chat APIs. Clients can repair
or reject these calls and provide feedback in a subsequent turn. Declared schemas
guide argument conversion where the tool syntax requires it; unknown tools have
no schema for that conversion. Malformed envelopes and empty names still fail
parsing. Tagged parameters, as in GLM, retain malformed JSON values as strings.
DeepSeek retains the original text of a `string="false"` parameter that cannot
be decoded inside the argument object. Invalid JSON in a whole argument document
or a typed XTML value fails parsing. Required mode needs at least one declared
tool, adds an instruction to call a tool to the prompt, and validates that
generation produced at least one
completed call to a declared tool. Sampling is unchanged; no calls are fabricated
and no retries are attempted. Missing calls, including output truncated before a
complete call, produce HTTP 500 for buffered requests or a terminal error event
for streams. A required-mode stream may deliver partial text before that error, but does not
emit a success terminator. Responses also supports text custom tools by presenting a
JSON `{ "input": string }` function to the model and restoring the custom call on
output. Anthropic's `type: "custom"` uses its ordinary `input_schema` contract.
Responses namespaces become unique `namespace__name` names in the model template
and regain their namespace on output; ambiguous names and duplicate namespace
declarations are rejected with HTTP 400, and empty namespace wrappers emit no
entry in `response.tools`.

Responses custom tools may specify Lark or regex grammars. Helios compiles them
before admission, includes their contract in the model's tool description, and
validates completed input against the exact bytes before emitting a completed
call. Invalid output fails the response; generation is not constrained to the
grammar and no automatic repair is attempted. Grammar compilation uses the same
bounded llguidance compiler as structured output.

`parallel_tool_calls: false` permits at most one tool call per response.
Anthropic's `tool_choice.disable_parallel_tool_use: true` applies the same limit.
When a second call begins, the server discards it and cancels further generation.
The response completes normally with the first call and usage: Chat uses
`finish_reason: "tool_calls"`, Messages uses `stop_reason: "tool_use"`, and
Responses emits a completed response containing the first tool call.
This applies to buffered and streamed requests. Combined with required mode, a
successful response contains exactly one call. The limit is checked before
validating the discarded call's name. The call-count limit alone does not enable constrained sampling.
Usage counts every generated token, including discarded output. Detection follows
the HTTP reader's pace: a slow or paused client delays cancellation while the
worker continues decoding. Cancellation is processed at submission boundaries;
already queued work retains its normal fences. If the worker processes
cancellation before natural completion, runtime metrics count the request as
cancelled rather than completed, despite the successful API response.
Raw token IDs and Chat logprobs published before the parser recognizes the second
call can include its opening tokens. Buffered token IDs can contain fewer entries
than the generated-token usage count.

Parallel tool results with unique IDs matching the preceding assistant's calls
are normalized to call order before chat-template rendering. Each result's text
and images move together; intervening non-tool messages keep their positions.
Missing, duplicate, or unknown IDs leave that group in its supplied order.
Results never move across another
assistant message.

Chat Completions and Responses accept `strict: true` for function tools when the
core declares a DeepSeek DSML, Qwen/ChatML function-tag, GLM argument-tag or
TMLv0 tool parser. Strict schemas must declare `"type": "object"` with
`"additionalProperties": false` at the root and on every nested object, list
every declared property in `"required"`, and use supported bounded JSON-schema
keywords (`properties`, `required`, `additionalProperties`, `items`,
`prefixItems`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`, local `$ref`
to `#`, `#/$defs/<name>`, or `#/definitions/<name>`, numeric bounds,
`multipleOf`, `minLength`, `maxLength`, and `pattern`). Function-tag and GLM
argument-tag syntaxes reject top-level properties that mix `"string"` with
any non-string type, including `"null"`. `enum` and `const` may specify a
compatible `type` but cannot be combined with other assertions; numeric `enum`
and `const` literals are parsed at IEEE 754 binary64 precision and must have
magnitude strictly below `2^53` (`9,007,199,254,740,992`, so integer literals
lie in `[-9,007,199,254,740,991, 9,007,199,254,740,991]`; pass larger exact
identifiers or higher-precision decimals as strings). With an active strict
tool, TMLv0 recognizes only declared tool names, including under
`tool_choice: "auto"`.

Object property names cannot contain `<`, `>`, or whitespace. Top-level property
names also exclude control characters, `"`, `'`, `&`, `\`, and `｜`.
Tag-delimited parsers reserve the following delimiters in top-level raw string
parameters:

| Tool syntax | Reserved delimiters |
| --- | --- |
| DeepSeek DSML | `｜DSML｜` control token (schema literals also exclude `｜DSML｜` text) |
| Qwen function tags | `</parameter>`, `<parameter=`, `</function>`, `</tool_call>` |
| GLM argument tags | `</arg_value>`, `</tool_call>` |

Admission rejects `const` and `enum` values containing a reserved delimiter in
such a parameter. For open strings (including `pattern`-constrained strings),
Qwen and GLM wire grammars intersect with a delimiter exclusion during
generation; a DSML value ends only at the `｜DSML｜` control token, so the same
characters emitted as ordinary text remain in the value.

Helios buffers a strict call until its arguments are complete and validated.
Even in a streaming response the client does not receive partial strict arguments.
An output limit or user stop omits a strict call that began but did not finish;
EOS inside such a call produces an error. A required or named tool choice
still fails if no qualifying call completed.
An active strict function tool attaches a request grammar for the entire
generation, including reasoning, prose, and tool calls. While generation is inside
an open reasoning region declared by the output envelope, tokens are validated on
the host without device masks so speculative widths and two-frame pipelining stay
active; once reasoning closes (or if a token violates the grammar), the runtime
transitions to device-masked decoding at MTP width one with one step in flight
for any decode batch containing it. Outside open reasoning—including prose when
`tool_choice: "auto"` produces only prose—device grammar enforcement applies
from the start. See the [native replay loop](core-design.md#native-replay-loop).
Active strict tools on unsupported parsers, `strict: true` on custom or
Messages tools, and invalid strict schemas return HTTP 400. Custom Lark
answer grammars cannot be combined with active strict tools on DSML, Qwen
function-tag, or GLM argument-tag parsers. Hosted search,
computer execution, file stores, audio, and remote image downloads are unsupported. Images must be
base64 PNG, JPEG, static WebP, or non-animated GIF data. Images are encoded sequentially into
bounded feature windows. Chunked prefill consumes each window before its storage
is reused; the total image tokens across a conversation may exceed
`image_feature_window_tokens`. Image count is bounded only by
`max_images_per_prompt` and the limits below. Each image
must fit a prepared vision graph and one feature window. The whole request must
fit the HTTP body limit and the context shared by images, text, and generated
output. Animated images are unsupported.

Image costs are the token counts that usage reports in
`prompt_tokens_details.multimodal_tokens.image`: the profile normalizes each
image to its own grid, then merges a fixed number of encoder patches into one
token. Admission costs every image before rejecting, so a budget rejection
(HTTP 400) states the whole request's image tokens against
`max_image_tokens_per_prompt`, with the patch counts in parentheses, and names
the first image that crossed the budget with its position, pixel size, and
tokens. Oversized single images are rejected against
`max_image_tokens_per_image` or `max_image_pixels` with the observed size.
Each profile applies its prepared resizing rules independently to each image.
Flare does not reduce image resolution as conversation history grows or to fit
a feature window. Chat templates add fixed framing tokens around each image that
count toward `prompt_tokens` but not toward the image budget or
`multimodal_tokens.image`.

Requests include the image data again when continuing a conversation. Prefix
identity includes the image content and its processing settings. When a reused
GPU or host checkpoint covers an image's entire input span, Flare skips its
preprocessing and vision graph. Appending an image preserves reuse of earlier
unchanged messages. A prefix ending inside an image requires that image's
complete vision computation.

Window transitions use a private snapshot of complete model state and restore
it under a fresh execution generation before reusing the feature arena. They
use the scheduler's ordinary snapshot and restore operations, so they need no
dedicated core metadata and no host cache tier. These internal transitions do
not count as cached prompt tokens.

Configured host memory and disk retention also cache source descriptions and
CPU vision inputs. These records can avoid decoding and preprocessing even when
changed text prevents prefix reuse; the vision graph still runs for images
outside the reused prefix. No persistent GPU image embeddings are retained.
Cache eviction or corruption causes reconstruction from the supplied image
data. Reuse does not increase image, context, or HTTP body limits.

Anthropic histories accept inline system text and preserve text, thinking, tool
use/results, errors, and image blocks. Message-level control metadata, including
`output_config.effort`, is ignored; top-level generation controls apply to the
request. Empty system messages produce no prompt text. Assistant-prefill messages
use the prepared template's continuation support. `context_management` may
request preservation of all thinking blocks
(`clear_thinking_20251015` with `keep: "all"`); active context edits are rejected.
`cache_control` on a user message's `text`, `image`, or `tool_result` block
marks the end of that block as a candidate prefix-checkpoint boundary, for the
first four such blocks in a request; `cache_control` elsewhere is ignored. The
markers do not change the rendered prompt, and the scheduler chooses among
candidate boundaries under its work allowance and global storage availability.
Hints remain advisory; they do not reserve a snapshot or override the
conversation-anchor priority described in
[exact endpoint capture](core-design.md#exact-endpoint-capture).

## Stateless Responses

Responses requests contain the complete conversation. `store` defaults to false;
`store: true`, `previous_response_id`, `conversation`, background requests, and
automatic truncation are rejected. No response retrieval or deletion service is
provided. Clients append returned output items and tool-result items to their
next request.

Output items retain their order and have stable IDs throughout a response.
SSE includes response, output-item, content-part, text/reasoning, and tool-call
lifecycle events with increasing sequence numbers. Success ends in
`response.completed`; exhausted output budgets end in `response.incomplete` with
`max_output_tokens`; generation failures end in `response.failed`. Responses SSE
does not use an OpenAI Chat `[DONE]` sentinel.

Response objects in buffered responses and SSE lifecycle events echo the
request's declared `tools` and `text.format` (defaulting to `{"type":"text"}`
when `text.format` is omitted or `null`). `function_call_output` and
`custom_tool_call_output` items honor an optional boolean `is_error` flag
(defaulting to `false` when omitted or `null`), applying the same failed
tool-result lowering as Chat Completions and Messages.

Readable reasoning is returned as `reasoning_text` content with an empty summary.
Opaque encrypted-only histories are rejected. Helios does not fabricate hosted
provider reasoning signatures or encrypted continuation state.

## Reasoning, sampling, and usage

Prepared model defaults fill omitted sampling fields. Numeric request values for
`temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`,
and `frequency_penalty` are clamped to the inclusive ranges declared in the
core. A parameter without a range is fixed at its prepared default, including
in cores exported without range metadata. Ranges must contain their defaults
and valid sampler values; temperature bounds are positive. For example,
`temperature: 0` becomes the declared minimum, or the default if no range exists.
Malformed types return HTTP 400; `top_k` must be an integer. `seed` is
request-controlled and uses its prepared default when omitted. Sampling defaults
and ranges come from the model author's recommendations declared in the recipe,
except for DeepSeek V4.1's repetition-penalty range based on measured use.

Every generation protocol accepts an optional top-level `core_parameters` JSON
object whose keys name FP32 parameters declared by the loaded model core
(and advertised under `flare.core_parameters` in `/v1/models`). Omitting
`core_parameters` or setting it to `null` uses prepared defaults for all
declared parameters. Non-object values, empty or undeclared names, booleans,
non-numeric values, non-finite numbers, values whose magnitude exceeds
`f32::MAX`, and nonzero values that underflow to FP32 zero return HTTP 400.

An omitted declared parameter uses its prepared default. A declaration with an
inclusive `range` clamps finite FP32 request values to `[min, max]`; a
declaration without a range accepts any finite FP32 value. Resolution
canonicalizes `-0.0` to `+0.0`. Declared core parameters are bound
independently of the six-column sampling layout. Prefix-cache identity hashes
every declared effective parameter in declaration order (length-prefixed name
and canonical FP32 bits) into the prefix root, so requests with different
resolved values cannot share checkpoints. For cores without declared core
parameters, the prefix root hashes only the domain tag and core identity.

The recipes use these default-mode settings. Parameters without an interval in
the table are fixed at their defaults. Bounds span the minimum and maximum values
across each card's task or mode presets, including intermediate values and
independent combinations. Qwen presence-penalty bounds are an explicit interval
in both cards. Changing request reasoning mode does not change sampling defaults.

| Recipe | Temperature | Top-p | Top-k | Declared interval | Model-card basis |
| --- | --- | --- | --- | --- | --- |
| `qwen38` | 1 | 0.95 | 20 | Temperature [0.7, 1]; top-p [0.8, 0.95]; presence penalty [0, 2] | [Qwen3.8-Flash-Next thinking/instruct presets](https://huggingface.co/Qwen/Qwen3.8-Flash-Next#best-practices) |
| `qwen38_dense` | 1 | 0.95 | 20 | Temperature [0.7, 1]; top-p [0.8, 0.95]; presence penalty [0, 2] | [Qwen3.8-27B thinking/instruct presets](https://huggingface.co/Qwen/Qwen3.8-27B#best-practices) |
| `glm53` | 1 | 0.95 | Disabled | Temperature [0.95, 1]; top-p [0.95, 1] | [GLM-5.3-Flash evaluation presets](https://huggingface.co/zai-org/GLM-5.3-Flash#footnotes) |
| `deepseek4` | 1 | 0.95 | Disabled | None | [DeepSeek-V4-Flash-Vision-Exp agent evaluations](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp#introduction) |
| `deepseek41` | 1 | 1 | Disabled | Repetition penalty [1, 1.1] | [DeepSeek-V4.1-Flash-1017 recommendations](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference) |
| `mimo_v2` | 1 | 0.95 | Disabled | None | [MiMo-V2.6-Pro-MOPD deployment](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-MOPD#4-deployment); [MiMo-V2.6-Flash-RL deployment](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL#5-deployment) |
| `kimi3` | 1 | 1 | Disabled | Top-p [0.95, 1] | [Kimi-K3 single-step/agentic evaluations](https://huggingface.co/moonshotai/Kimi-K3#3-evaluation-results) |
| `step5` | 1 | 0.95 | Disabled | None | [Step-5-Preview-NVFP4 inference recommendations](https://huggingface.co/stepfun-ai/Step-5-Preview-NVFP4#evaluation-notes) |
| `nemotron_h` | 1 | 0.95 | Disabled | None | [Nemotron-3.5-Bolt text recommendations](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB#model-summary) |
| `kimi31` | 1 | 0.95 | Disabled | None | [Kimi-K3.1-Pro evaluation settings](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#3-evaluation-results) |
| `minimax_m3` | 1 | 0.95 | Disabled | None | [MiniMax-M3.1-Flash usage recommendations](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash#usage) |
| `muse_spark` | 1 | 1 | Disabled | None | [Muse-Spark-Open-816B-A42B-NVFP4 model card](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4) |
| `gemma4` | 1 | 0.95 | 64 | None | [Gemma 4 model card sampling recommendations](https://huggingface.co/google/gemma-4-26B-A4B-it) |

All recipes default to `min_p=0`, `repetition_penalty=1`, and zero presence and
frequency penalties. Unspecified filters are disabled and unspecified penalties
are neutral. Disabled top-k is stored as `-1`; Step 5's recommended `0` has the
same meaning. Cores exported without ranges fix every distribution
parameter at their stored defaults, including Qwen presence penalties.

Native extensions such as `top_k`, `min_p`, repetition penalties, token stops,
`grammar`, and `chat_template_kwargs` are available. JSON output formats and
Lark output grammars constrain the final answer while permitting the model's
reasoning and tool-call envelopes. Tool arguments do not use the final-answer
schema. Active tools and thinking stay available under an output constraint; assistant continuation and
custom stops cannot be combined with output constraints.
For conversational JSON output, the schema and a JSON-only formatting instruction
are included in the system prompt as well as enforced by token masks.

JSON Schema output constraints (`response_format` with `type: "json_schema"` on
Chat Completions and Completions, `text.format` on Responses, and
`output_config.format` on Messages) validate every schema node against a closed
keyword allowlist before grammar compilation. Accepted structural and constraint
keywords are `$ref` (same-document `#` references only), `$defs`, `definitions`,
`type`, `const`, `enum`, `anyOf`, `oneOf`, `allOf`, `properties`,
`patternProperties`, `additionalProperties`, `required`, `minProperties`,
`maxProperties`, `items`, `prefixItems`, `additionalItems`, `minItems`,
`maxItems`, `minLength`, `maxLength`, `pattern`, `format`, `minimum`, `maximum`,
`exclusiveMinimum`, `exclusiveMaximum`, and `multipleOf`. Accepted metadata and
annotation keywords are `$anchor`, `$schema`, `$id`, `id`, `$comment`, `title`,
`description`, `default`, `readOnly`, `writeOnly`, `examples`,
`contentMediaType`, and `contentEncoding`. Any other keyword (such as
`deprecated`, `nullable`, `uniqueItems`, or compiler extensions like
`x-guidance`), external `$ref` targets, and schemas exceeding 262,144 bytes,
depth 64, or 8,192 nodes return HTTP 400.

String stops (`stop`, or `stop_sequences` on Messages) accept at most four
nonempty strings totaling at most 4096 UTF-8 bytes. Token stops
(`stop_token_ids` and `stop_token_sequences`) accept at most sixteen nonempty
sequences of at most 64 vocabulary IDs each. One request cannot combine string
stops with token stops. `ignore_eos: true` cannot be combined with an output
constraint. Violations return HTTP 400.

`thinking_token_budget` is a positive 32-bit integer accepted by Chat Completions,
Responses, and Messages. It caps generated reasoning tokens from the start of
this request's output. At the cap, if reasoning is unambiguously open, output
capacity remains, and any grammar allows it, Flare emits the prepared reasoning
close token and continues with the remaining output limit. For all reasoning
formats, any incomplete multi-byte UTF-8 tail tokens at a forced cut boundary are
trimmed from the re-prefilled continuation context before the close token is
appended. For TMLv0 content-header reasoning (`ContentHeaders`), when no tools or
grammar are active and output capacity remains beyond the frame opener, Flare also
emits the silent `<|message_model|><|content_text|>` control tokens after
`<|end_message|>` so continuation enters a text frame directly; when tools or a
grammar are active, only `<|end_message|>` is emitted. Forced close tokens count
as generated tokens within the output limit and are omitted from logprobs. No
transition text is inserted.
If reasoning closed earlier, a tool opener is still undecided, or the grammar
disallows the close, generation continues without an injected token.
EOS, user stops, and errors terminate normally without continuation.

The budget requires prepared reasoning syntax with a single-token close delimiter
when output starts in reasoning or a content-header frame. Unsupported formats and
raw Completions return HTTP 400 naming `thinking_token_budget`. When output starts
in content, the budget is accepted without a cut.

`[server] thinking_token_budget = N` sets a default for Chat Completions, Responses,
and Messages requests that omit a budget, including when the request field is null.
An explicit request budget, including Messages `thinking.budget_tokens`, wins.
The setting must be a positive 32-bit integer. Startup rejects cores without
reasoning syntax, a single-token close delimiter, or a supported default output start.
The default does not select reasoning effort or apply to raw Completions. Omitting
it leaves requests without a budget uncapped. `/v1/models` advertises it in
`flare.thinking_token_budget`.

On Messages, enabled or adaptive `thinking.budget_tokens` also caps reasoning on
supported formats and is an advisory effort hint on models that cannot honour a hard cap.
Explicit `thinking_token_budget` returns HTTP 400 on unsupported reasoning formats.
If both budget fields are present, their values must match. Budgets
also select effort: up to 5,000 map to low effort, up to 20,000 to high
effort, and larger budgets to maximum effort; explicit `output_config.effort` wins.
Messages budgets above the 32-bit output limit are accepted and never trigger a cut.
Responses and Anthropic named effort settings
(`reasoning.effort` and `output_config.effort`) accept named levels and map into
the same neutral levels. They do not accept numeric scores. The frontend resolves
those levels against the effort vocabulary accepted by the prepared template: for example Qwen uses
`low/medium/xhigh`. Native DeepSeek V4 and V4.1 prompt encoders accept
`low/high/xhigh/max` and default to thinking enabled and high effort.
DeepSeek V4 rejects numeric effort. DeepSeek V4.1 additionally accepts a JSON
integer from **1 through 100** in the native `reasoning_effort` option, either
at the request's top level or in `chat_template_kwargs`. Its named levels map
to scores `low=50`, `high=75`, `xhigh=75`, and `max=100`.
For `POST /v1/chat/completions`, for example:

```json
{
  "model": "DeepSeek-V4.1-Flash",
  "messages": [{"role": "user", "content": "Explain why this algorithm terminates."}],
  "reasoning_effort": 80,
  "max_tokens": 1024
}
```

Alternatively, replace `"reasoning_effort": 80` with
`"chat_template_kwargs": {"reasoning_effort": 80}`. Values outside 1–100,
floating-point numbers such as `80.0`, booleans, and numeric strings such as
`"80"` are rejected. Omitted values use prepared defaults; explicit `null`
selects the encoder's high default. Disabling thinking suppresses the effort
prefix. The score is a prompt hint, not a token count or hard reasoning budget;
Anthropic `thinking.budget_tokens` also sets `thinking_token_budget` as described above.

Both native DeepSeek encoders reject `drop_thinking`, assistant continuation,
and `add_generation_prompt=false`.
Explicit values are validated by the selected encoder. Cores exported with
Jinja templates follow their prepared template semantics.
Kimi K3 always uses thinking: its template ignores `enable_thinking=false` and
`thinking=false` without an error, preserves assistant reasoning history, and
accepts `low`, `high`, or `max` effort (default `max`).
The generation output limit includes reasoning and tool syntax.

Anthropic thinking blocks carry a deterministic `flare-thinking-v1:` marker
derived from their visible text. Replayed local markers are checked for matching
text. This marker is a local round-trip consistency check, not provider
authentication; readable thinking from other providers can be replayed.

Usage counts native prompt and generated tokens, including model control tokens.
Chat and Completions always include `prompt_tokens_details.cached_tokens`,
equivalent to enabling vLLM's `--enable-prompt-tokens-details`. This counts the
prompt tokens actually reused at admission, including restored prefixes; it is
zero when no prefix is reused. Cached tokens are part of `prompt_tokens`
and `total_tokens`. Image requests also include
`prompt_tokens_details.multimodal_tokens.image`, the image feature tokens already
included in the prompt total. Chat adds `completion_tokens_details.reasoning_tokens`,
the generated tokens the output pipeline published as reasoning; raw completions
has no reasoning region and omits it. Responses reports reuse through
`input_tokens_details.cached_tokens` and always includes the schema-required
`output_tokens_details.reasoning_tokens`, counted the same way.

Anthropic reports reused tokens in `cache_read_input_tokens` and the remaining
prompt tokens in `input_tokens`; their sum is the token-count endpoint's result.
`cache_creation_input_tokens` is zero because Flare does not separately
account for cache writes. These are native reuse counts, independent of
Anthropic cache-control billing policies. In streams, `message_start` initially
reports the full prompt with zero cache reads; `message_delta` supplies the final
input, output, and cache counts. Chat and Completions include final usage when
`stream_options.include_usage` is true. Chat token observation extensions
(`return_token_ids` and `return_token_timestamps`) preserve usage details,
including usage on the terminal chunk when token IDs are requested without a
separate usage chunk. Stop sequences report the exact matched string through
Anthropic `stop_sequence`.

For cumulative usage during Chat and Completions streaming, set
`"stream_options": {"include_usage": true, "continuous_usage_stats": true}`.
The `continuous_usage_stats` option defaults to false and is ignored without
`include_usage: true`. Enable it when measuring streams that may be cancelled
before the final usage chunk arrives. Each emitted chunk carries cumulative
native token counts; text chunks can combine multiple tokens, so counting
chunks does not measure generated tokens. The final usage chunk is also emitted.

## Raw completions

`prompt` accepts a string, an array of strings, a token-ID array, or an array of
token-ID arrays. Text uses the prepared tokenizer's normal special-token policy;
explicit IDs are preserved. Empty text requires a prepared BOS token; empty token
arrays are rejected. Raw prompts bypass chat templates and reasoning/tool parsers.

`n` generates independent choices for each prompt. Choice indices are
`prompt_index * n + choice_index`; buffered results use that order and streams may
interleave indices. The configured or explicit seed advances by choice index. `echo` prepends the
original text or decoded token prompt. `max_tokens: 0` performs tokenization and
optional echo without GPU submission. Prompt usage counts each input once;
cached usage uses the first choice's admission count for each input, independent
of completion order. Zero-token requests report zero cached tokens because they
do not perform a cache lookup. Completion usage sums all generated choices.
`best_of` must equal `n`; ranked sampling and suffix insertion (`suffix`) are
rejected, as are `tools`, `tool_choice`, and `thinking_token_budget`. Log
probabilities and prompt scoring follow
[Generation log probabilities](#generation-log-probabilities).

## Clients and tests

The OpenAI SDK uses `base_url="http://127.0.0.1:8000/v1"`. The Anthropic SDK uses
`base_url="http://127.0.0.1:8000"`. Supply the configured serving key as `api_key`;
an arbitrary nonempty key satisfies SDK construction when server authentication
is disabled. The SDK tests use the OpenAI and Anthropic SDK versions that
`uv.lock` pins for the `api-test` extra.

[Claude Code settings](clients/claude-code.json) configure its base URL, model,
and API key. Client settings may use environment variables; Helios behavior is
configured through its CLI, configuration file, and prepared core.

[Codex provider settings](clients/codex.toml) and its
[model catalog](clients/codex-models.json) select HTTP Responses, disable hosted
search, and describe local model capabilities. Set the catalog's context limit
to the loaded core's capacity. The catalog uses Codex's freeform `apply_patch`
tool with completed-input grammar validation.
The Responses and Messages routes are qualified with Codex 0.162.1 and Claude
Code 2.1.296; other client versions are not qualified. To qualify a client
version, run `tests/server/test_coding_clients.py` as shown below: it runs
Codex, and Claude Code in normal and bare modes, on a file inspection, editing,
and test-execution task in a temporary repository.

Install SDK test dependencies and run against an idle native service:

```sh
uv sync --locked --extra api-test
FLARE_API_TEST_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m pytest tests/server/test_protocols.py -q
FLARE_API_TEST_URL=http://127.0.0.1:8000 FLARE_RUN_CLIENT_TESTS=1 \
  .venv/bin/python -m pytest tests/server/test_coding_clients.py -q
cargo test --manifest-path helios/Cargo.toml --features server,runtime-core --lib
```

`FLARE_API_TEST_KEY` supplies an authenticated test endpoint's key. Coding-client
tests require the `codex` and `claude` executables on `PATH`. Run the scheduler
regressions in `tests/server/test_scheduler.py` against services with ordinary,
fixed-width, and adaptive speculative execution. They are skipped unless
`FLARE_RUN_CUDA_TESTS=1` and `FLARE_SCHEDULER_TEST_URL` names an otherwise idle
service with four request slots and a 4096-token prefill chunk. These
environment variables configure tests, not the native server.

## System One decisions

`POST /v1/systemone` accepts the [TypeSafe System One schema](https://api.typesafe.ai/openapi.json)
for `noul`, `choice`, and `score` questions:

```json
{"model":"local","state":{"message":"Charged twice"},"questions":{
  "refund":{"type":"noul","instructions":"Is a refund requested?"},
  "team":{"type":"choice","criteria":{"billing":null,"support":"Other help"}},
  "urgency":{"type":"score","criteria":["Routine","Urgent"]}}}
```

The response contains the loaded `model`, a named `answers` map, and
`usage: {input_tokens, output_tokens}`. Noul returns `noul: P(true)`; Choice
returns `choice`, named `probabilities`, and `confidence`; Score returns the
probability-weighted zero-based `score`, original levels in `legend`, indexed
`probabilities`, and `confidence`. Confidence follows the
[Jev formulas](https://docs.typesafe.ai/confidence), with first-option tie breaking
and singleton confidence one. Normalizing label probabilities does not provide
empirical calibration for the loaded model.

Requests require a model string, a string/object/array state and 1–64 named
questions. Instructions and descriptions preserve structured JSON. Choice has
1–128 criteria; Score has 1–10 nonnull levels. Available single-token labels and
prepared context/output capacities may lower these limits. Schema failures return
Jev-style HTTP 422 `detail` entries. Malformed JSON, incompatible templates and
unsupported cores return 400; authentication and operational errors use the
Chat Completions error format described under
[Transport and admission](#transport-and-admission).

The native scorer compiles independent questions after a common state message,
verifies distinct single-token synthetic labels after the complete rendered
prompt, and reads raw `logprob_token_ids` with one generated token per question.
Questions execute sequentially, allowing ordinary prefix reuse after the first
question. Usage sums actual logical prompt counts, including cached input, and
actual generated read tokens. No prose or streaming is returned. Dropping a
request cancels its current child through the ordinary generation lifetime.

The scorer uses the normal assistant generation prompt with thinking disabled
where supported and an `Answer:` cue in the final user turn. Labels are the
letters `A` through `Z`, then `AA` through `ZZ`, written without a leading space
because they are read as the start of the assistant reply. Labels are verified
as the first assistant token against the actual rendered prompt, including with
the native DeepSeek encoders. A core without the explicit-ID logprob inputs that
`logprob_token_ids` uses returns HTTP 400 and requires re-export.

PNG/JPEG [image assets](https://docs.typesafe.ai/images) require
`TypeSafe-Danger-Zone-Images: true` and a vision core. Supply base64 assets or
uncompressed multipart/form-data with an application/json `request` part first,
followed by uniquely named image parts. An asset's `part` takes precedence over
`data_base64`; every part must belong to exactly one asset. References replace
string values, including nested state/instructions/criteria, with whole-value
matches first and then nonoverlapping left-to-right matches. Keys remain text;
legends retain original references. Unused assets are rejected. The server's body,
context and image limits apply, including to expanded prompts. Multipart content
encoding must be identity (or absent); compressed multipart returns HTTP 415.
JSON supports the usual compressed encodings. Box,
audio/video and custom question types are unsupported.

## Decisions

`POST /v1/decisions` adapts the System One scorer to the concrete vLLM Decisions
text protocol. It accepts `model`, text `input` (or user messages containing text
and `input_text` parts), and an ordered array of 1–64 `questions`:

```json
{"model":"local","input":"Charged twice","questions":[
  {"type":"predicate","name":"refund","instructions":"Refund requested?"},
  {"type":"choice","instructions":"Which team?","choices":[
    {"value":"billing","description":"Payments"},{"value":false}]},
  {"type":"score","instructions":"Urgency?","levels":[
    {"label":"Routine"},{"label":"Urgent","description":"Act today"}]}]}
```

Instructions are required strings. Names are optional strings; omission returns
`name: null`, explicit null is invalid, and duplicate names are permitted.
Choices contain 2–128 distinct string/boolean values and optional string
descriptions. Scores contain 2–10 labeled levels with optional descriptions.
Single-token label availability and prepared capacities can further restrict
these bounds. Text parts join with newlines and messages with blank lines.
Nullable `safety_identifier` accepts up to 128 characters as inert caller metadata.
Unknown fields, images/assets, other roles and unsupported question types return
OpenAI-style HTTP 400 errors. Multipart is unsupported on this text-only route.

The response has the loaded `model`, ordered `answers`, and `usage`. Predicate
answers contain `probability`; Choice answers preserve the selected typed
`choice` and an array of `{value, probability}` entries. Score answers contain
`score` and `{value: index, label, probability}` entries. Choice/Score confidence
is the winning label's full-vocabulary probability: its normalized probability
multiplied by total raw label mass. System One uses its own Jev confidence
formulas. Neither route promises empirical calibration.

Usage sums actual logical input and generated read tokens across questions,
including `input_tokens_details.cached_tokens`, `output_tokens_details.reasoning_tokens: 0`
and `total_tokens`. Cache writes are not measured and are reported as zero.
The route shares System One's prompt compilation, exact-ID reads, sequential
child lifetime, template constraints and rejection of cores without explicit-ID
logprob inputs; it adds no second scoring path.

Input and instruction text that spells a control token is scored as ordinary
text, as in chat requests. Each label is checked against the token IDs of the
rendered prompt: the text after the prompt's last added token, encoded as
ordinary text, must take the label as exactly one new non-special token, and a
label that fails the check is unavailable.
