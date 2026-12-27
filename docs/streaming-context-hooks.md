# Streaming Execution and Context Hooks

`helios::stream` provides generic, topology-agnostic continuous streaming execution and opaque KV-context management hooks over `TP1`, `TP2`, `TOPOLOGY_HUB_SPOKE`, `TP4`, and `TP8`.

Flare intentionally provides **zero memory abstractions** (no consolidation, recall, summarization, or long-term memory stores). Application harnesses own all prompt templates, memory stores, compaction rules, and tool semantics on top of these primitives.

> **Implementation status:** HTTP routing, Managed QoS signed admission on generation routes, owner-namespaced checkpoints, transactional staging, RAII exclusive resume leases, canonical ordered turn history, incremental marker/boundary matching, contextual single-token evaluation, and Selene L3 named-pin integration are implemented and CPU-tested. Live GPU speculative KV rollback across mid-block truncations, live TLS/multi-turn serving parity, and hardware crash-power-loss fault injection are **not yet qualified on GPU hardware** (see `docs/design-review.md` §Testing hierarchy).

## HTTP API (`/v1/streams/*`)

All endpoints sit behind existing `--api-key-file` authentication, TLS, `DefaultBodyLimit`, and exact allowlist admission in Managed QoS mode. When Managed QoS mode is enabled, generation routes (`POST /v1/streams/{id}/resume` and `POST /v1/streams/{id}/evaluate`) require signed Ed25519 QoS grants, model scope checks, and `CallerOwner::from_signed_subject` isolation matching `POST /v1/chat/completions`.

| Method & Path | Purpose |
| --- | --- |
| `POST /v1/streams`, `GET /v1/streams` | Create or list caller-scoped streaming sessions. |
| `GET /v1/streams/{id}`, `DELETE /v1/streams/{id}` | Inspect (optional `?include_transcript=true`) or atomically close one stream. |
| `POST /v1/streams/{id}/inputs` | Enqueue text/multimodal inputs with `Delivery::{now, boundary, pause}`; validates image handles via `InputStore`. |
| `POST /v1/streams/{id}/resume` | Advance one bounded burst (or prefill-only `absorb: true`) under an exclusive RAII lease. |
| `POST /v1/streams/{id}/fork` | Atomically fork when all five unfed-input counters are zero (`409` otherwise). |
| `POST /v1/streams/{id}/snapshots` | Create an in-memory snapshot preserving decoder, marker, and DSML state. |
| `POST /v1/streams/{id}/snapshots/{snap_id}/restore` | Restore committed state from a snapshot. |
| `POST /v1/streams/{id}/evaluate` | Non-mutating contextual single-token option evaluation returning both `logprobs` and `probabilities`. |
| `GET /v1/streams/{id}/telemetry` | Producer-filtered SSE stream (`?generation=<u64>` validated before subscribing), excluding `batch` and unaccepted tokens. |
| `GET /v1/streams/checkpoints` | List owner-scoped durable named L3 checkpoint pins. |
| `POST /v1/streams/{id}/checkpoints` | Atomically save a named checkpoint pin via Selene L3 `DiskStore` (`503` if disabled, `409` if unfed > 0). |
| `GET /v1/streams/checkpoints/{checkpoint_id}` | Fetch owner-scoped checkpoint metadata and validate model/template compatibility. |
| `DELETE /v1/streams/checkpoints/{checkpoint_id}` | Unpin from Selene L3 first and remove owner-scoped metadata only after persistence succeeds. |

## Core Guarantees

- **Priority classes (`Class`):** `eval`, `interactive`, `background`, `replay`, `batch`. `batch` traffic is excluded from live telemetry and priority-work indicators.
- **Channels (`Channel(u8)`):** Caller-supplied delimiter table and per-channel sampling overrides applied to live worker requests, scanned incrementally within and across token pieces against `allow_channels` masks.
- **Delivery preemption (`Delivery`):** `now` preempts queued `boundary`/`pause` entries (including released tool results) and latches `barge_in_pending` while preserving already-accepted burst tokens.
- **Canonical ordered history:** Preserves immutable system prefix (rendered once with tools) plus every rendered input turn and accepted output token in order across Resume and Evaluate.
- **Transactional staging & RAII resume lease:** Concurrent Resume fails with `409 Conflict`; dropping or failing a request leaves inbox inputs intact and clears the generation lease safely.
- **Raw-byte incremental UTF-8 decoding:** Feeds `frontend.token_bytes(tok)` directly into `StreamUtf8Decoder` without lossy per-token UTF-8 replacement.
- **DSML parallel tool-call hold:** Enabled only for DSML frontends; tracks group opener before first invoke and holds early tool results until `group_close`.
- **Control-token injection guard:** Rejects `declared_control_tokens`, image placeholder token `129264`, and raw unescaped structural markers in untrusted user/tool inputs.
- **Durable named L3 checkpoint pins:** Owner-namespaced under `<prefix_cache_disk>/named_pins/` via Selene's `DiskStore::pin_named_checkpoint` using exclusive unique temp files (`O_NOFOLLOW`), record data and parent-directory fsync, atomic rename, directory fsync, and pending-pin tracking keyed by pin ID so deletes/supersedes cancel stale work. Note: `POST /v1/streams` verifies active Selene L3 pin existence and model/template fingerprint before opening, while full live KV-continuation replay across restart/eviction via `ContinuationService` is not yet GPU-qualified.
- **Designed, not yet GPU-qualified:** Mid-block GPU KV-state rollback for arbitrary truncation positions inside captured multi-token draft blocks (current implementation caps `width_one_parity` to 1 token and relies on worker finish/cancel boundaries).
