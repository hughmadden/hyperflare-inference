# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compact Engram launch geometry and staged FP8 × E8M0 lookup."""

from dataclasses import replace
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from ignition.components import engram
from ignition.components.readiness import ReadinessTimings


class _ReachedWait(Exception):
    pass


@pytest.fixture
def launch(monkeypatch):
    # Stop at the first CUDA side effect, not at the validation under test.
    def stop(*args):
        raise _ReachedWait

    monkeypatch.setattr(engram, "wait_for_readiness", stop)
    return dict(
        source=torch.zeros(1),
        weight=torch.arange(6, dtype=torch.uint8)[:, None].repeat(1, 256) + 56,
        scales=torch.arange(6, dtype=torch.uint8)[:, None].repeat(1, 8) + 125,
        hashes=torch.tensor([[0, 7, -1], [2, -2, 8]], dtype=torch.int64),
        count=torch.tensor([2], dtype=torch.int32),
        out=torch.full((2, 3 * 256), 9, dtype=torch.bfloat16),
        timings=torch.empty((0, 0), dtype=torch.int64), frame=torch.zeros(1, dtype=torch.int32),
        barrier_input=torch.zeros(1, dtype=torch.bfloat16), barrier_output=torch.zeros(1, dtype=torch.bfloat16),
        interval=0, barrier=0, rows=8, event=0,
    )


@pytest.mark.parametrize("name", ["weight", "scales", "hashes", "out"])
def test_compact_rejects_row_padding_before_wait(launch, name):
    plane = launch[name]
    rows, width = plane.shape
    storage = torch.full((rows, width + 1), 99, dtype=plane.dtype)
    launch[name] = storage[:, :width].copy_(plane)
    # The flat address of row 1 would hit poison instead of its first value.
    assert storage.flatten()[width] != launch[name][1, 0]
    before = storage.clone()
    with pytest.raises(ValueError, match="contiguous"):
        engram._lookup_compact(**launch)
    assert torch.equal(storage, before)
    assert torch.all(launch["out"] == 9)


@pytest.mark.parametrize("name,shape,dtype", [
    ("weight", (5, 256), torch.uint8),
    ("weight", (6, 128), torch.uint8),
    ("weight", (6, 256), torch.int8),
    ("scales", (5, 8), torch.uint8),
    ("scales", (6, 16), torch.uint8),
    ("scales", (6, 8), torch.int8),
    ("hashes", (6,), torch.int64),
    ("hashes", (2, 0), torch.int64),
    ("hashes", (2, 3), torch.int32),
    ("count", (0,), torch.int32),
    ("count", (2,), torch.int32),
    ("count", (), torch.int32),
    ("count", (1,), torch.int64),
    ("out", (1, 768), torch.bfloat16),
    ("out", (2, 767), torch.bfloat16),
    ("out", (2, 768), torch.float16),
])
def test_compact_rejects_wrong_extent_or_dtype_before_wait(launch, name, shape, dtype):
    launch[name] = torch.zeros(shape, dtype=dtype)
    with pytest.raises(ValueError):
        engram._lookup_compact(**launch)


@pytest.mark.parametrize("rows", [0, -1])
def test_compact_rejects_invalid_table_size_before_wait(launch, rows):
    launch["rows"] = rows
    with pytest.raises(ValueError, match="rows"):
        engram._lookup_compact(**launch)


@pytest.mark.parametrize("offset", [None, "weight", "scales", "hashes", "count", "out"])
def test_compact_dense_dispatch_preserves_addresses(launch, offset):
    for name in ("weight", "scales"):
        plane = launch[name]
        launch[name] = torch.cat((plane, plane[:1]))  # Staging may exceed graph capacity.
    if offset is not None:
        plane = launch[offset]
        shifted = torch.empty(plane.numel() + 1, dtype=plane.dtype)[1:].view_as(plane)
        assert shifted.is_contiguous() and shifted.data_ptr() % 16 != 0
        launch[offset] = shifted.copy_(plane)
    with (
        patch.object(engram, "wait_for_readiness") as wait,
        patch.object(engram._compact_lookup, "run") as scalar,
        patch.object(engram._compact_lookup_vec, "run") as vector,
    ):
        engram._lookup_compact(**launch)
    wait.assert_called_once()
    selected, other = (scalar, vector) if offset in ("weight", "scales", "out") else (vector, scalar)
    selected.assert_called_once()
    other.assert_not_called()
    args = selected.call_args.args
    assert args[0].dtype == torch.float8_e4m3fn
    for index, name in enumerate(("weight", "scales", "hashes", "count", "out")):
        assert args[index].data_ptr() == launch[name].data_ptr()


def _prepare(inputs, out, count):
    return engram.PreparedEngramLookup(
        inputs, out, count, layer=1, token_map=(), session=None, name="compact",
        geometry=SimpleNamespace(layer_ids=(1,), num_embeddings=(8,)),
        world_size=24 // inputs.hashes.shape[1],
    )


def test_functional_lookup_validates_live_count_override(launch):
    inputs = engram.EngramInputs(
        launch["weight"], launch["scales"], launch["hashes"], SimpleNamespace(cuda_event=0),
        SimpleNamespace(frame=launch["frame"], timestamps=launch["timings"], intervals=1), 0,
    )
    lookup = _prepare(inputs, launch["out"], launch["count"]).functional(session=None)
    live_counts = torch.tensor([1, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="count"):
        lookup(launch["source"], live_counts)
    with pytest.raises(_ReachedWait):
        lookup(launch["source"], live_counts[:1])


def _staged_planes(heads):
    # Both orders of mixed pairs, a wholly invalid token, and a valid tail.
    hashes = torch.tensor([
        [0, -1, 7, 8, 3, 5],
        [-2, 6, 8, 9, -(1 << 40), (1 << 32) + 1],
        [8, -1, -3, -2, 8, 9],
        [1, 2, 0, 4, 6, 7],
    ], dtype=torch.int64)[:, :heads].contiguous()
    row = torch.arange(hashes.numel())[:, None]
    values = ((row * 19 + torch.arange(256) * 7) % 30 - 15).float()
    weight = values.to(torch.float8_e4m3fn).view(torch.uint8)
    scales = ((row * 5 + torch.arange(8)) % 9 + 123).byte()
    # E4M3FN 2, -1, 1 and 1, each scaled over a 32-column block.
    weight[0, :128] = torch.tensor([0x40, 0xB8, 0x38, 0x38], dtype=torch.uint8).repeat_interleave(32)
    scales[0, :4] = torch.tensor([0, 1, 254, 255], dtype=torch.uint8)
    invalid = ((hashes < 0) | (hashes >= 8)).flatten()
    weight[invalid] = 0x7F
    scales[invalid] = 255
    return weight, scales, hashes


def _reference(weight, scales, hashes, live):
    # CPU FP64 powers of two avoid relying on device subnormal or E8M0 conversion.
    factors = torch.ldexp(torch.ones_like(scales, dtype=torch.float64), scales.int() - 127)
    factors[scales == 255] = float("nan")
    decoded = weight.view(torch.float8_e4m3fn).float().double() * factors.repeat_interleave(32, dim=1)
    output = decoded.bfloat16().view(*hashes.shape, 256)
    output[(hashes < 0) | (hashes >= 8)] = 0
    active = live if 0 <= live <= len(hashes) else 0
    output[active:].zero_()
    return output.flatten(1)


@pytest.mark.parametrize("heads", [3, 6])
def test_compact_reference_bounds_and_masking(heads):
    planes = _staged_planes(heads)
    full = _reference(*planes, 4)
    assert torch.all(full[0, :32].view(torch.int16) == 0x0080)  # 2 × 2^-127 = 2^-126
    assert torch.all(full[0, 32:64] == -(2.0**-126))
    assert torch.all(full[0, 64:96].view(torch.int16) == 0x7F00)
    assert torch.isnan(full[0, 96:128]).all()
    assert torch.all(full[0, 256:512] == 0) and torch.any(full[0, 512:768] != 0)
    assert torch.any(full[1, 256:512] != 0) and torch.all(full[1, 512:] == 0)
    assert torch.all(full[2] == 0) and torch.any(full[3] != 0)
    assert torch.all(_reference(*planes, 3)[3] == 0)
    for live in (-1, 0, 5):
        assert torch.all(_reference(*planes, live) == 0)


def _assert_bf16(actual, expected):
    actual = actual.cpu()
    nan = torch.isnan(expected)
    assert torch.equal(torch.isnan(actual), nan)
    torch.testing.assert_close(actual.view(torch.int16)[~nan], expected.view(torch.int16)[~nan], rtol=0, atol=0)


def test_compact_oracle_detects_bit_and_nan_changes():
    expected = _reference(*_staged_planes(3), 4)
    actual = expected.clone()
    _assert_bf16(actual, expected)
    actual.view(torch.int16)[0, 0] ^= 1
    with pytest.raises(AssertionError):
        _assert_bf16(actual, expected)
    actual.copy_(expected)[0, 96] = 0
    with pytest.raises(AssertionError):
        _assert_bf16(actual, expected)


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1", reason="requires an assigned CUDA device")
@pytest.mark.parametrize("heads", [3, 6])
@pytest.mark.parametrize("offset", [None, "weights", "scales", "out"])
@torch.no_grad()
def test_cuda_compact_lookup_and_replay(heads, offset):
    if not torch.cuda.is_available():
        pytest.fail("FLARE_RUN_CUDA_TESTS=1 requires an assigned CUDA device")
    device = torch.device("cuda:0")
    planes = _staged_planes(heads)
    tokens = len(planes[2])
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    inputs = engram.EngramInputs.allocate(
        tokens, device, timings=ReadinessTimings(frame, 1), heads=heads, world=24 // heads,
    )
    if offset in ("weights", "scales"):
        plane = getattr(inputs, offset)
        shifted = torch.empty(plane.numel() + 1, dtype=plane.dtype, device=device)[1:].view_as(plane)
        inputs = replace(inputs, **{offset: shifted})
    start = 9 if offset == "out" else 8
    storage = torch.empty(tokens * heads * 256 + 16, dtype=torch.bfloat16, device=device)
    out = storage[start:start + tokens * heads * 256].view(tokens, heads * 256)
    for name, plane in (("weights", inputs.weights), ("scales", inputs.scales), ("out", out)):
        assert plane.is_contiguous() and (plane.data_ptr() % 16 != 0) == (offset == name)
    source = torch.zeros(1, device=device)
    count = torch.empty(1, dtype=torch.int32, device=device)
    lookup = _prepare(inputs, out, count)

    def stage(live):
        storage.fill_(9)
        count.fill_(live)
        inputs.weights.copy_(planes[0])
        inputs.scales.copy_(planes[1])
        inputs.hashes.copy_(planes[2])
        if live < tokens:
            inputs.weights[-heads:].fill_(0x7F)
            inputs.scales[-heads:].fill_(255)
        inputs.ready.record(torch.cuda.current_stream(device))

    stage(tokens)
    # Observe the selected Triton launch without replacing its computation.
    scalar, vector = engram._compact_lookup, engram._compact_lookup_vec
    with patch.object(scalar, "run", wraps=scalar.run) as one, patch.object(vector, "run", wraps=vector.run) as many:
        lookup(source)
        if offset is None:
            one.assert_not_called()
            many.assert_called_once()
            assert many.call_args.kwargs["HEADS_PER_CTA"] == (1 if heads == 3 else 2)
        else:
            one.assert_called_once()
            many.assert_not_called()
    _assert_bf16(out, _reference(*planes, tokens))

    compute = torch.cuda.Stream(device=device)
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph, stream=compute):
            lookup(source)
        for live in (tokens - 1, 1, 0, -1, tokens + 1, tokens):
            stage(live)
            with torch.cuda.stream(compute):
                inputs.timings.timestamps.zero_()
                graph.replay()
            compute.synchronize()
            before, ready, done = inputs.timings.timestamps[0].tolist()
            assert 0 < before <= ready == done  # No inter-rank barrier in this fixture.
            _assert_bf16(out, _reference(*planes, live))
            assert torch.all(storage[:start] == 9) and torch.all(storage[start + out.numel():] == 9)
    finally:
        graph.reset()
