# Streaming Execution and Context Hooks

`helios::stream` provides generic, topology-agnostic continuous streaming execution and opaque KV-context management hooks over `TP1`, `TP2`, `TOPOLOGY_HUB_SPOKE`, `TP4`, and `TP8`.

Flare intentionally provides **zero memory abstractions** (no consolidation, recall, summarization, or long-term memory stores). Application harnesses own all prompt templates, memory stores, compaction rules, and tool semantics on top of these primitives.

## HTTP API (`/v1/streams/*`)

All endpoints sit behind existing `--api-key-file` authentication, TLS, `DefaultBodyLimit`, and exact allowlist admission in Managed QoS mode:

| Method & Path | Purpose |
| --- | --- |
| `POST /v1/streams`, `GET /v1/streams` | Create or list caller-scoped streaming sessions. |
| `GET /v1/streams/{id}`, `DELETE /v1/streams/{id}` | Inspect or close one stream. |
| `POST /v1/streams/{id}/inputs` | Enqueue text/multimodal inputs with `Delivery::{now, boundary, pause}`. |
| `POST /v1/streams/{id}/resume` | Advance one bounded burst using the immutable system prefix. |
| `POST /v1/streams/{id}/fork` | Atomically fork when all five unfed-input counters are zero (`409` otherwise). |
| `POST /v1/streams/{id}/snapshots` | Create an in-memory committed-state snapshot. |
| `POST /v1/streams/{id}/snapshots/{snap_id}/restore` | Restore committed state from a snapshot. |
| `POST /v1/streams/{id}/evaluate` | Non-mutating single-token option probability evaluation over the live prefix. |
| `GET /v1/streams/{id}/telemetry` | Producer-filtered SSE stream (`?generation=<u64>`), excluding `batch` and unaccepted speculative tokens. |
| `GET /v1/streams/checkpoints` | List durable named L3 checkpoint pins. |
| `POST /v1/streams/{id}/checkpoints` | Atomically save a named checkpoint pin when unfed counters are zero (`409` otherwise). |
| `GET /v1/streams/checkpoints/{checkpoint_id}` | Fetch checkpoint metadata and validate model compatibility. |
| `DELETE /v1/streams/checkpoints/{checkpoint_id}` | Remove a named checkpoint manifest and release all disk pins. |

## Core Guarantees

- **Priority classes (`Class`):** `eval`, `interactive`, `background`, `replay`, `batch`. `batch` traffic is excluded from live telemetry and priority-work indicators.
- **Channels (`Channel(u8)`):** Caller-supplied delimiter table and optional per-channel sampling overrides, enforced against `allow_channels` masks across speculative token blocks.
- **Delivery preemption (`Delivery`):** `now` preempts queued `boundary`/`pause` entries and latches `barge_in_pending` while a burst is actively feeding.
- **Speculative commit safety (`CommitParityMode`):** `rollback` (default) mirrors `decide_one_shot_clear_core` and parks in place only when zero tokens are skipped and no pending/error/deferred flags are set; `width_one_parity` caps step width to one token for deterministic diffs; `pre_commit_cap` exposes a pre-mutation cap hook.
- **Immutable system prefix:** Encoded once at stream creation (`thinking_mode = true`) so subsequent turn deltas and caller mode toggles never invalidate cached prefixes.
- **Persistent incremental UTF-8 decoder:** Holds trailing incomplete multi-byte sequences across token boundaries before evaluating markers or boundary delimiters.
- **DSML parallel tool-call hold:** Reuses `DsmlOutput` to emit `group_open`, `call_open`, `call_close`, and `group_close`. Tool results posted while a tool group remains open are acknowledged immediately (`held_for_tool_group`) and flushed into the inbox on `group_close`.
- **Control-token injection guard:** Rejects `declared_control_tokens`, image placeholder token `129264`, and raw unescaped structural markers in untrusted user/tool inputs.
- **Durable named L3 checkpoint pins:** Stored under `<prefix_cache_disk>/named_pins/<id>.json` using Selene's existing `--prefix-cache-disk` setting (no extra CLI flags). Record files are fsynced before temporary manifest write, `fsync`, atomic rename, and directory `fsync`. `Index::row_redundant` skips pinned nodes, and startup re-pins every complete ancestor chain before eviction or serving begins.

## Example Harness Patterns

- **Voice assistant harness:** Opens an `interactive` stream with `Channel(0)` (reasoning) and `Channel(1)` (spoken output), stores transcripts in an external database, pins its system/tool prefix via `save_checkpoint("voice-sys-v1")`, uses `delivery: "now"` for barge-in, calls `/evaluate` for non-mutating relevance scoring, and consumes `/telemetry` for latency metrics.
- **Coding agent harness:** Opens parallel `interactive` or `background` streams, forks cleanly at zero-unfed turn boundaries, and persists session memory strictly client-side.
