# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validation, weakref memoization, and CUDA parity tests for compact Engram lookup and sampling."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
from types import SimpleNamespace

import pytest
import torch

from ignition.components import engram as engram_mod


def _dummy_inputs(tokens: int, heads: int, weight_width: int = 256, scale_width: int = 8, device: str = "cpu"):
    timings = SimpleNamespace(
        timestamps=torch.empty((0, 0), dtype=torch.int64, device=device),
        frame=torch.zeros((1,), dtype=torch.int32, device=device),
        intervals=1,
        enabled=False,
    )
    return engram_mod.EngramInputs(
        weights=torch.zeros((tokens * heads, weight_width), dtype=torch.uint8, device=device),
        scales=torch.full((tokens * heads, scale_width), 127, dtype=torch.uint8, device=device),
        hashes=torch.zeros((tokens, heads), dtype=torch.int64, device=device),
        ready=SimpleNamespace(cuda_event=0),
        timings=timings,
        interval=0,
    )


def test_prepared_engram_lookup_compact_rejects_packed_fp4_and_16b_scales():
    geometry = SimpleNamespace(layer_ids=(1,), num_embeddings=(1024,))
    session = SimpleNamespace()
    count = torch.tensor([2], dtype=torch.int32)
    out = torch.empty((4, 6 * 256), dtype=torch.bfloat16)

    # Valid compact 6-head FP8 / 8-byte scale lookup succeeds.
    ok = engram_mod.PreparedEngramLookup(
        _dummy_inputs(4, 6, 256, 8), out, count,
        layer=1, token_map=torch.arange(16, dtype=torch.int64),
        geometry=geometry, session=session, name="compact_ok", world_size=4,
    )
    assert ok.plan is None

    # Compact path with 128-byte packed FP4 or 16-byte scales must fail cleanly.
    with pytest.raises(ValueError, match="compact Engram lookup"):
        engram_mod.PreparedEngramLookup(
            _dummy_inputs(4, 6, 128, 8), out, count,
            layer=1, token_map=torch.arange(16, dtype=torch.int64),
            geometry=geometry, session=session, name="compact_fp4", world_size=4,
        )
    with pytest.raises(ValueError, match="compact Engram lookup"):
        engram_mod.PreparedEngramLookup(
            _dummy_inputs(4, 6, 256, 16), out, count,
            layer=1, token_map=torch.arange(16, dtype=torch.int64),
            geometry=geometry, session=session, name="compact_16b", world_size=4,
        )


def test_engram_inputs_allocate_validates_packed_fp4_scale_bytes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", lambda external=True: SimpleNamespace(record=lambda s: None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    timings = SimpleNamespace()

    inp = engram_mod.EngramInputs.allocate(2, "cpu", timings=timings, heads=24, packed_fp4=True, scale_bytes=16)
    assert inp.weights.shape == (48, 128) and inp.scales.shape == (48, 16)

    with pytest.raises(ValueError, match="scale_bytes"):
        engram_mod.EngramInputs.allocate(2, "cpu", timings=timings, heads=24, packed_fp4=False, scale_bytes=16)
    with pytest.raises(ValueError, match="scale_bytes"):
        engram_mod.EngramInputs.allocate(2, "cpu", timings=timings, heads=24, packed_fp4=True, scale_bytes=4)
    with pytest.raises(ValueError, match="scale_bytes"):
        engram_mod.EngramInputs.allocate(2, "cpu", timings=timings, heads=24, packed_fp4=False, scale_bytes=True)


def test_share_hash_token_map_memoizes_and_prunes_dead_entries(monkeypatch):
    @dataclass(frozen=True)
    class FakeState:
        token_map: torch.Tensor

    own_map = torch.arange(8, dtype=torch.int64)
    shared_map = torch.arange(8, dtype=torch.int64)
    pair_key = (id(own_map), id(shared_map))
    plan = SimpleNamespace(
        query=SimpleNamespace(operation="hash", vocab_size=8),
        _device=own_map.device,
        _materialize=lambda selection, device, _own_map=own_map: FakeState(token_map=_own_map),
    )
    equal_calls = []
    real_equal = torch.equal

    def counting_equal(a, b):
        equal_calls.append(True)
        return real_equal(a, b)

    monkeypatch.setattr(torch, "equal", counting_equal)
    engram_mod.share_hash_token_map(plan, shared_map)
    s1 = plan._materialize(None, own_map.device)
    s2 = plan._materialize(None, own_map.device)
    assert s1.token_map is shared_map and s2.token_map is shared_map
    assert len(equal_calls) == 1
    assert pair_key in engram_mod._VERIFIED_SHARED_TOKEN_MAPS

    # Releasing the tensors prunes the cached weakref entry cleanly via weakref.finalize.
    del s1, s2, plan, own_map, shared_map
    gc.collect()
    assert pair_key not in engram_mod._VERIFIED_SHARED_TOKEN_MAPS

    # Rejection paths: wrong operation, wrong dtype/shape, and mismatched contents.
    lookup_plan = SimpleNamespace(query=SimpleNamespace(operation="lookup", vocab_size=8), _device=torch.device("cpu"))
    with pytest.raises(ValueError, match="hash plans"):
        engram_mod.share_hash_token_map(lookup_plan, torch.arange(8, dtype=torch.int64))

    bad_plan = SimpleNamespace(
        query=SimpleNamespace(operation="hash", vocab_size=8),
        _device=torch.device("cpu"),
        _materialize=lambda selection, device: FakeState(token_map=torch.arange(8, dtype=torch.int64)),
    )
    with pytest.raises(ValueError, match="contiguous int64"):
        engram_mod.share_hash_token_map(bad_plan, torch.arange(8, dtype=torch.int32))
    with pytest.raises(ValueError, match="contiguous int64"):
        engram_mod.share_hash_token_map(bad_plan, torch.arange(7, dtype=torch.int64))
    engram_mod.share_hash_token_map(bad_plan, torch.arange(8, dtype=torch.int64) + 1)
    with pytest.raises(ValueError, match="differs from the plan"):
        bad_plan._materialize(None, torch.device("cpu"))


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
def test_cuda_compact_engram_lookup_and_sampling_grammar_split():
    from b12x.sequence import engram as b12x_engram
    from ignition.components import readiness, sampling
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.persistent import persistent_copy

    device = torch.device("cuda:0")

    # 1. Verify _compact_lookup_vec for even heads=6 (HEADS_PER_CTA=2), odd heads=3 (HEADS_PER_CTA=1),
    #    live invalid hashes (t < count), E8M0 edge values (0 -> 2^-127, 255 -> NaN), and unaligned fallback.
    for heads in (6, 3):
        tokens = 4
        fp8_vals = torch.randn((tokens * heads, 256), device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
        scales = torch.full((tokens * heads, 8), 127, dtype=torch.uint8, device=device)  # 1.0
        scales[0, 0] = 0    # E8M0 2^-127
        scales[0, 1] = 255  # E8M0 NaN
        hashes = torch.full((tokens, heads), 5, dtype=torch.int64, device=device)
        hashes[1, 0] = -1   # live token with one invalid head -> only head 0 zeroed
        hashes[2, :] = -1   # live token with all invalid heads -> entire row zeroed
        count = torch.tensor([3], dtype=torch.int32, device=device)
        out = torch.full((tokens, heads * 256), 9.0, dtype=torch.bfloat16, device=device)
        heads_per_cta, num_warps = engram_mod._compact_lookup_vec_cfg(heads)
        assert heads_per_cta == (2 if heads % 2 == 0 else 1)
        engram_mod._compact_lookup_vec[(tokens, heads // heads_per_cta, 1)](
            fp8_vals, scales, hashes, count, out, tokens,
            T=tokens, HEADS=heads, ROWS=1024, HEADS_PER_CTA=heads_per_cta,
            num_warps=num_warps,
        )
        torch.cuda.synchronize(device)
        # Token 0, head 0: block 0 has scale 2^-127 (flushes to ~0 in bf16), block 1 has NaN, blocks 2..7 == fp8_vals.
        assert torch.isnan(out[0, 32:64]).all()
        torch.testing.assert_close(out[0, 64:256], fp8_vals[0, 64:256].to(torch.bfloat16))
        # Token 1 (live): head 0 zeroed, remaining heads valid.
        assert torch.all(out[1, :256] == 0)
        torch.testing.assert_close(out[1, 256:], fp8_vals[heads + 1 : 2 * heads].reshape(-1).to(torch.bfloat16))
        # Token 2 (live, all invalid) and Token 3 (dead tail >= count): zeroed.
        assert torch.all(out[2] == 0)
        assert torch.all(out[3] == 0)

    # Unaligned slice exercises the scalar _compact_lookup fallback via _lookup_compact.
    ev = torch.cuda.Event(external=True)
    ev.record(torch.cuda.current_stream(device))
    frame = torch.zeros((1,), dtype=torch.int32, device=device)
    disabled_timings = readiness.ReadinessTimings(frame, 1, enabled=False)
    assert disabled_timings.buffers() == {}
    assert disabled_timings.timestamps.numel() == 0
    w_pad = torch.zeros((4 * 6 + 1, 256), dtype=torch.uint8, device=device)
    w_unaligned = w_pad.view(-1)[1 : 1 + 4 * 6 * 256].view(4 * 6, 256)
    s_ok = torch.full((4 * 6, 8), 127, dtype=torch.uint8, device=device)
    h_ok = torch.zeros((4, 6), dtype=torch.int64, device=device)
    c_ok = torch.tensor([2], dtype=torch.int32, device=device)
    o_ok = torch.ones((4, 6 * 256), dtype=torch.bfloat16, device=device)
    dummy = torch.zeros((1,), dtype=torch.bfloat16, device=device)
    engram_mod._lookup_compact(
        o_ok, w_unaligned, s_ok, h_ok, c_ok, o_ok,
        disabled_timings.timestamps, frame, dummy, dummy, 0, 0, 1024, ev.cuda_event,
    )
    torch.cuda.synchronize(device)
    assert torch.all(o_ok == 0)

    # 2. Verify share_hash_token_map on real b12x.sequence.engram.plan inside CoreStorage saves
    #    persistent arena bytes (no duplicate token_map bump-allocated into CoreStorage).
    from b12x.preparation import PreparationSession, PreparedCall

    vocab_size = 65_536
    token_map_list = [i % 4096 for i in range(vocab_size)]
    geom = b12x_engram.build_geometry(base_table_size=101, compressed_vocab_size=4096)
    storage = CoreStorage(device=0)
    try:
        with storage:
            shared_tm = persistent_copy(torch.tensor(token_map_list, dtype=torch.int64, device=device))
            used_after_shared = sum(a.used for a in storage._persistent_arenas)
            states = []
            with PreparationSession(device=device, autotune=False, compile_workers=1) as sess:
                reqs = []
                for i in range(4):
                    p = b12x_engram.plan(
                        b12x_engram.Caps(
                            device=device, max_tokens=16 + i, max_seqs=4, max_requests=4,
                            vocab_size=vocab_size, layer_id=1, tp_size=1, tp_rank=0,
                        ),
                        token_map=token_map_list,
                        geometry=geom,
                        invocation={"operation": "hash"},
                    )
                    engram_mod.share_hash_token_map(p, shared_tm)
                    reqs.append(
                        p.request(
                            name=f"shared_{i}",
                            prepare_call=lambda st, out=states: (out.append(st), PreparedCall(run=lambda: None))[1],
                        )
                    )
                sess.prepare(reqs)
            assert len(states) == 4 and all(st.token_map is shared_tm for st in states)
            used_after_4_shared = sum(a.used for a in storage._persistent_arenas)
            # 4 plans sharing token_map add only tiny multipliers/primes/offsets (< 64 KiB), NOT 4 * 512 KiB!
            assert (used_after_4_shared - used_after_shared) < (64 << 10), (
                used_after_4_shared - used_after_shared
            )
    finally:
        storage.close()

    # 3. Verify sampling._scores split (6-column SAMPLING_PARAMETERS): grammar-only neutral decode
    # masks disallowed tokens without touching Counts, while penalized decode applies penalties.
    V, WORDS = 128, 4
    logits = torch.linspace(-2.0, 2.0, V, device=device, dtype=torch.float32).unsqueeze(0).repeat(2, 1)
    scores = torch.empty_like(logits)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    epochs = torch.tensor([1, 1], dtype=torch.int64, device=device)
    live = torch.tensor([2], dtype=torch.int32, device=device)
    generation = torch.tensor([1, 1, 0, 0], dtype=torch.int64, device=device)
    status = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device)
    counts = torch.full((4, V), 100, dtype=torch.int32, device=device)
    params = torch.zeros((4, 6), dtype=torch.float32, device=device)
    params[:, 0] = 1.0  # temperature
    params[:, 3] = 1.0  # repetition
    params[1, 5] = 0.5  # frequency on slot 1
    grammar = torch.zeros((4, WORDS), dtype=torch.int32, device=device)
    grammar[0, 0] = 0x5  # tokens 0 and 2 allowed on slot 0
    grammar[1, 0] = 0x3  # tokens 0 and 1 allowed on slot 1
    grammar_enabled = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=device)
    sampling._scores[(2, 1)](
        logits, scores, slots, epochs, live, generation, status, counts, params,
        grammar, grammar_enabled, V=V, VALID=V, WORDS=WORDS, BLOCK=128, SLOTS=4,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(scores[0, 0], logits[0, 0])
    torch.testing.assert_close(scores[0, 2], logits[0, 2])
    assert torch.isneginf(scores[0, 1]) and torch.isneginf(scores[0, 3:]).all()
    torch.testing.assert_close(scores[1, 0], logits[1, 0] - 50.0)
    torch.testing.assert_close(scores[1, 1], logits[1, 1] - 50.0)
    assert torch.isneginf(scores[1, 2:]).all()
