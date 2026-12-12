# Run two layer ranges with one scheduler

Use two compatible, independently signed cores on a trusted private network.
Each core owns a local tensor-parallel group. The first group runs the
embedding and early layers. The final group runs the remaining layers, owns
the HTTP service and schedules both groups. Each group must fit its own
weights, workspaces, device cache and resident state.

Run `flare inspect --json` on each core and read `model.identity`. Supply the
other core's identity to each process. Give both processes an identical
owner-only key file containing 32 random bytes encoded as 64 hex digits.
On Unix, require mode 0600. Use a separate key for each pair. The handshake
authenticates the peers and binds the key to the ordered model identities.
The tensor stream carries plaintext. Keep the link on an isolated network.

Start the first range, then the final range. For a local test with disjoint
GPU groups, the commands take this form.

```sh
flare run first --gpus 0,1 --stage-listen 127.0.0.1:18099 \
  --stage-key-file /run/flare/pair.key --stage-peer-identity "$FINAL_ID" \
  --kv-cache-limit 262144 --max-concurrency 4
flare run final --gpus 2,3 --stage-connect 127.0.0.1:18099 \
  --stage-key-file /run/flare/pair.key --stage-peer-identity "$FIRST_ID" \
  --kv-cache-limit 262144 --max-concurrency 4 --host 127.0.0.1
```

If the final group finishes loading first, it retries connection refusals
for up to 30 seconds. It never retries a failed handshake or reconnects to
a running session. The first process accepts one connection and exits after
drain. Restart both processes after a broken link. Stop the final process first for an
orderly shutdown. The first process exposes no HTTP endpoints.

## Core contract

Both cores export the same graph catalog, request capacity, page dimensions,
snapshot ranges and physical tier boundary. The first range reads the last
sample for each slot from the signed 64-bit `pipeline_pending` decode input.
Its forward graphs publish one rank-zero BF16 matrix named
`pipeline_out_<graph>`. The final range consumes that matrix through its
`pipeline_in_<graph>` upload. The recipe owns the contents of the matrix.

For single-request prefill and terminal prefill, the first range can bind a
single contiguous BF16 output named `pipeline_out_prefill_rows` with shape
`[1, max_tokens, columns_per_token]`. Each graph writes only its leading
rows. The first group finishes copying those rows to the host before
running another graph. The receiver still sees the graph-specific matrix
and never receives the unused tail. Decode keeps separate output buffers.

The scheduler can keep two frames in flight. While the final group runs
a prefill that needs no feedback, the first group can start another prefill.
Each decode request must wait for its previous sample. To overlap independent
decode requests, pass `--stage-decode-batch N` on the final stage. Choose a
positive cap that fits the core's active slots. Smaller batches can overlap
more often but add work per token. Compare time to first token, inter-token
gaps and total output over the entire request window at your target load.

If demand varies, add `--stage-split-from M` to the batch cap. At M or
more active decoders the scheduler aims to divide the work between
two frames. It counts the frame still waiting for samples, rounds half
the population up to an available graph size and respects the original
cap. For example, with a cap of 16 and a threshold of 8, eight active
decoders can use two four-lane frames and 32 can use two 16-lane
frames. Below the threshold the original cap still applies. The
scheduler can always choose a smaller graph. Leave the threshold unset
to use a fixed cap.

A large prefill can also delay a short request that arrives between
chunks. Set `--stage-prefill-slice N` on the final group to prefer chunks of
at most N tokens while an independent decoder, resume or short prompt
needs service. If the core uses terminal graphs, at least one size
at or below N must have both normal and terminal prefill graphs. After a
non-sampling chunk the scheduler needs a terminal variant to finish
the prompt. A request keeps its larger graph if the scheduler has no
valid smaller offer for the same slot. A chunk already running finishes
normally. The full catalog remains
available for a long prompt running alone. Leave the option unset to
keep the usual scheduling policy.

With balanced scheduling and `--stage-decode-batch`, short prompts
share the slice. The scheduler counts prompt work separately for
each stream from its first sample. Prompt graphs count even while the
stream waits for a snapshot that resumes decode. Once those graphs have
used at least N token slots, the scheduler defers single-request prefill
while the stream can run its snapshot or decode. A decode resets the
count only for the streams it serves. Serving one half of a split batch
leaves the other half's count intact.

Each graph counts once at its per-request width, including padding.
A 128-token slice can accommodate two 64-token graphs. A 128-token
graph with only 80 useful tokens uses the full slice. So does a packed
graph with two 128-token lanes. While single-request prefill waits,
the scheduler checks snapshot storage before ranking packed work.
If the batch no longer fits, other eligible graphs can run.

If all decoders are waiting for samples, prompt work stays eligible.
Initialization and checkpoint operations can still run.
While a decoder is due, the scheduler gives those operations no
immediate credit for a single-request prefill that must wait.

A snapshot graph copies as many eligible rows as it can hold. The
scheduler counts every row that resumes decode when sizing the next
frame. Only rows served in that frame earn decode credit. For example,
with six decoders, two waiting snapshots and a split threshold of eight,
copying both can trigger a four-lane frame. If the only snapshot graph
has two rows, the scheduler does not compare that choice with leaving
one row empty to keep seven decoders together.

The scheduler pairs disjoint decode slots. With the cap enabled, an
independent decode can also overlap a middle prefill chunk in either
order. Under balanced scheduling, if every decoder is waiting for
its sample, the scheduler waits for the next completion before choosing
a prompt chunk. This gives short requests a chance to compete between
chunks. The prompt must need no sample or checkpoint feedback. The
scheduler waits if a slot needs cleanup or a request is resuming.

With balanced scheduling, a decode cap and a slice, two middle chunks
for different requests can overlap while an eligible decoder competes
or only streams awaiting a snapshot before decode remain. Both graph
widths must fit in the slice together, including padding. The second
width must also fit the unused allowance of every waiting stream, even
if the last runnable decoder cancels. Otherwise the scheduler waits for
the preceding chunk to complete before reconsidering prompt work.

Slot generations invalidate discarded samples. Both groups complete a
page migration before either receives the next frame. A disagreement halts both stages. The link
supports plain prefill, terminal prefill, decode, vision and checkpoint
operations. Speculative and mixed graphs, sleep, nested distributed ranks
and pooled prefix stores require additional coordination and are rejected.

## Place live pages in host memory

Set the same `--kv-cache-limit TOTAL` and `--kv-cache-extend DEVICE:TOTAL`
in tokens on both stages. Size each tier for the more constrained group.
The scheduler can copy idle checkpoints to host-backed pages to free device
space and bring a hit back before a decode-heavy request. The two stages
copy their local planes concurrently. An eligible admission can wait for
earlier frames to finish when it can reuse host pages or reclaim device
space. A cold miss with room on the device can proceed immediately.
By default, arrivals on a busy server share a budget of 16 page copies
between frame completions. Swapping two pages counts as two copies.
An idle server can restore the whole prefix.

For long returning sessions, pass `--stage-migration-pages N` on the final
stage. This sets the shared copy budget and lets an unpinned prefix wait
for more than one GPU completion before admission. Choose at least two
pages to allow a swap. Each pass refreshes the prefix lookup, so other
requests may use, move or evict it between passes. When the last competing
request finishes or cancels and the pipeline drains, the waiting request
can resume promotion within its original deadline. After 16 waits or one
second it proceeds with any remaining pages in host memory. A copy that
has already started can finish after the deadline.
Short replies of fewer than eight tokens bypass promotion. Compare
inter-token gaps on existing requests with return time and throughput
on the longer requests when choosing N.

Each source remains pinned and each
destination remains private until both stages report completion. An error
on either stage prevents publication and stops the pair. The
`flare_device_kv_pages_promoted_total` and `flare_device_kv_pages_demoted_total`
counters track committed pages. The corresponding
`flare_device_kv_promotion_nanoseconds_total` and
`flare_device_kv_demotion_nanoseconds_total` count elapsed time in completed
copy batches across the pair. Count shared tokens once per page. Page size in
bytes depends on the local attention layers and the tensor-parallel layout.

## Retain prefixes on both stages

Enable local prefix storage on both commands together. Give each stage its
own directory and budget. For example, add `--prefix-cache-memory 16G`
for host memory and `--prefix-cache-disk /cache/first` on the first host
and `--prefix-cache-disk /cache/final` on the second for disk storage.
Set an explicit `--prefix-cache-disk-limit` for each directory. Keep the
directory and both model identities unchanged across restarts.

The final stage sends checkpoint keys, page numbers and state slots over
the existing connection. Each stage copies its own cache locally. Both
copies must finish before the scheduler releases the GPU pages. A lookup
can use a shorter common prefix when one stage has lost its longest match.
If a record disappears during admission, the scheduler recomputes the
missing prefix after outstanding copies finish. A transport failure stops
the pair with any unfinished transfers pinned. The HTTP counters describe
the final stage's local tier.

Use the same protocol version on both hosts. Check a repeated prefix, a
branched prefix, cancellation and slot reuse before serving other traffic.
