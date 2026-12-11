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

The first process accepts one connection and exits after drain. Restart
both processes after a broken link. Stop the final process first for an
orderly shutdown. The first process exposes no HTTP endpoints.

## Core contract

Both cores export the same graph catalog, request capacity, page dimensions,
snapshot ranges and physical tier boundary. The first range reads the last
sample for each slot from the signed 64-bit `pipeline_pending` decode input.
Its forward graphs publish one rank-zero BF16 matrix named
`pipeline_out_<graph>`. The final range consumes that matrix through its
`pipeline_in_<graph>` upload. The recipe owns the contents of the matrix.

The scheduler waits for each frame before issuing the next. Slot generations
invalidate discarded samples. Both groups complete a page migration before
either receives the next frame. A disagreement halts both stages. The link
supports plain prefill, terminal prefill, decode, vision and checkpoint
operations. Speculative and mixed graphs, sleep, nested distributed ranks
and independent prefix stores require additional coordination and are
rejected. Test a repeated prefix, a branched prefix, cancellation and slot
reuse before running a new pair on real traffic.
