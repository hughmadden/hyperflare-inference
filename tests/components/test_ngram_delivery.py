# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for staged PLE lookup views across NVFP4, FP8, and BF16 encodings."""

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components import ngram_delivery


class _FakeWait:
    def __init__(self, timings, interval, *, barrier=None):
        self.timings = timings
        self.interval = interval
        self.handle = 0

    def functional(self, *, session):
        return self

    def operands(self, source):
        b = torch.zeros((1, 8), dtype=torch.bfloat16, device=source.device)
        return b, torch.empty_like(b)


@pytest.mark.parametrize(
    ("mode", "row_bytes", "has_scales", "scale_dtype", "expected_weight_dtype", "expect_scale_2"),
    [
        ("nvfp4_group16", 64, True, torch.float32, torch.uint8, True),
        ("fp8_e4m3_per_tensor", 128, False, torch.bfloat16, torch.float8_e4m3fn, False),
        ("bf16", 256, False, None, torch.bfloat16, False),
    ],
)
def test_prepared_ple_lookup_views_and_fx_tracing(
    monkeypatch, mode, row_bytes, has_scales, scale_dtype, expected_weight_dtype, expect_scale_2
):
    tokens, heads = 4, 2
    seen_invocations = []
    seen_lookups = []

    class FakePlan:
        handle = 42

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    class FakeState:
        query = SimpleNamespace(quant_mode=mode)

        def run_lookup(self, weight, weight_scale, weight_scale_2, ids, count, out, *, token_count):
            seen_lookups.append((weight.dtype, tuple(weight.shape), weight_scale, weight_scale_2, token_count))

    monkeypatch.setattr(ngram_delivery, "PreparedReadinessWait", _FakeWait)
    monkeypatch.setattr(ngram_delivery, "wait_for_readiness", lambda *args: None)
    monkeypatch.setattr(ngram_delivery, "declare", lambda session, reqs: None)
    monkeypatch.setattr(ngram_delivery, "plan_from_handle", lambda handle: handle)
    monkeypatch.setattr(ngram_delivery, "require_prepared", lambda plan, name, device: FakeState())

    def fake_invocation(**kwargs):
        seen_invocations.append(kwargs)
        return kwargs

    monkeypatch.setattr(ngram_delivery.ple_embedding, "invocation_from_tensors", fake_invocation)
    monkeypatch.setattr(ngram_delivery.ple_embedding, "plan", lambda caps, **kwargs: FakePlan())

    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )
    table = SimpleNamespace(
        geometry=SimpleNamespace(
            geometry="geom",
            prime_sizes=(11, 13),
            table_offsets=(0, 11),
            multipliers=(3, 5),
        ),
        scale=None if scale_dtype is None else torch.tensor([0.25], dtype=scale_dtype),
        mailbox=SimpleNamespace(device_view=torch.zeros(tokens * heads + 1, dtype=torch.int64)),
        sequence=torch.zeros(1, dtype=torch.int64),
        layout=SimpleNamespace(caps=SimpleNamespace(head_count=heads)),
        hashes=torch.zeros((tokens, heads), dtype=torch.int64),
        weights=torch.zeros((tokens * heads, row_bytes), dtype=torch.uint8),
        scales=torch.zeros((tokens * heads, row_bytes // 8), dtype=torch.uint8) if has_scales else None,
        ready=SimpleNamespace(cuda_event=99),
        timings=timings,
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        committed_history=torch.zeros((1, 2), dtype=torch.int64),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
    )
    output = torch.empty((tokens, 128), dtype=torch.bfloat16)
    caps = SimpleNamespace(quant_mode=mode)

    lookup = ngram_delivery.PreparedPLELookup(
        table, metadata, output, caps, session=None, name=f"ple.{mode}"
    ).functional(session=None)

    assert len(seen_invocations) == 1
    inv = seen_invocations[0]
    assert inv["weight"].dtype == expected_weight_dtype
    if mode == "nvfp4_group16":
        assert inv["weight_scale"].dtype == torch.float8_e4m3fn
        assert inv["weight_scale_2"] is table.scale
    elif mode == "fp8_e4m3_per_tensor":
        assert inv["weight_scale"] is table.scale
        assert inv["weight_scale_2"] is None
    else:
        assert inv["weight_scale"] is None
        assert inv["weight_scale_2"] is None

    source = torch.zeros((tokens, 128), dtype=torch.bfloat16)
    result = lookup(source, metadata)
    assert result.shape == (tokens, 128)
    assert len(seen_lookups) == 1
    w_dtype, _, w_scale, w_scale_2, tok_count = seen_lookups[0]
    assert w_dtype == expected_weight_dtype
    assert tok_count == tokens
    if expect_scale_2:
        assert w_scale.dtype == torch.float8_e4m3fn
        assert w_scale_2 is table.scale
    elif mode == "fp8_e4m3_per_tensor":
        assert w_scale is table.scale
        assert w_scale_2 is None
    else:
        assert w_scale is None and w_scale_2 is None

    gm = make_fx(lambda s: lookup(s, metadata), tracing_mode="fake", _allow_non_fake_inputs=True)(source)
    ops = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
    assert any("staged_ple" in op for op in ops)
