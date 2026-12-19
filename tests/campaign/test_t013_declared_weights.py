# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Campaign regression tests for declared integer/byte weight classification (T013)."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from ignition.preparation import tensor_metadata
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.runtime_core import Allocation
from ignition.preparation.tensor_metadata import NumericStorage, live_metadata


@dataclass
class _QuantizedWeights:
    mxfp4_weight: torch.Tensor
    csf_offsets: torch.Tensor
    host_embed: torch.Tensor
    host_quant: torch.Tensor


def _cuda_view_property(monkeypatch, cuda_ids):
    original_device = torch.Tensor.device
    monkeypatch.setattr(
        torch.Tensor,
        "device",
        property(
            lambda self: SimpleNamespace(type="cuda")
            if id(self) in cuda_ids
            else original_device.__get__(self)
        ),
    )


def test_t013_declared_quantized_and_mapped_host_weights_are_numeric(monkeypatch):
    mxfp4_weight = torch.zeros((1024,), dtype=torch.uint8)
    csf_offsets = torch.zeros((256,), dtype=torch.int32)
    host_embed = torch.zeros((512,), dtype=torch.bfloat16)
    host_quant = torch.zeros((512,), dtype=torch.uint8)
    runtime_ptr_table = torch.zeros((256,), dtype=torch.uint8)
    outside_cpu_weight = torch.zeros((256,), dtype=torch.uint8)

    allocs = [
        Allocation("device-weights-0", mxfp4_weight.data_ptr(), mxfp4_weight.nbytes,
                   alignment=64, preserve_address=True),
        Allocation("device-weights-1", csf_offsets.data_ptr(), csf_offsets.nbytes,
                   alignment=64, preserve_address=True),
        Allocation("device-runtime-ptrs", runtime_ptr_table.data_ptr(), runtime_ptr_table.nbytes,
                   alignment=64, preserve_address=True),
        Allocation("host-embed", host_embed.data_ptr(), host_embed.nbytes,
                   alignment=64, preserve_address=True, memory="mapped_host"),
        Allocation("host-quant", host_quant.data_ptr(), host_quant.nbytes,
                   alignment=64, preserve_address=True, memory="mapped_host"),
    ]

    weights = _QuantizedWeights(
        mxfp4_weight=mxfp4_weight,
        csf_offsets=csf_offsets,
        host_embed=host_embed,
        host_quant=host_quant,
    )
    rebuild_weights = declare_weights(
        {"weights": weights, "outside": outside_cpu_weight},
        components={"weights": "weights", "outside": "weights"},
        layers=(),
    )

    tracked = [mxfp4_weight, csf_offsets, runtime_ptr_table,
               host_embed, host_quant, outside_cpu_weight]
    cuda_ids = {id(mxfp4_weight), id(csf_offsets), id(runtime_ptr_table)}
    monkeypatch.setattr(tensor_metadata.gc, "get_objects", lambda: tracked)
    _cuda_view_property(monkeypatch, cuda_ids)

    numeric_ranges, _ = live_metadata(
        allocs,
        NumericStorage(),
        {},
        rebuild_weights=rebuild_weights,
    )
    monkeypatch.undo()

    def covered(tensor):
        start, end = tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes
        return any(lo <= start and end <= hi for lo, hi in numeric_ranges)

    assert covered(mxfp4_weight)
    assert covered(csf_offsets)
    assert covered(host_embed)
    assert covered(host_quant)
    # Undeclared runtime uint8 pointer tables must remain opaque to export scanning.
    assert not covered(runtime_ptr_table)
    # Unmapped CPU tensors outside exported allocations are clipped out.
    assert not covered(outside_cpu_weight)


def test_t013_declared_weights_are_clipped_against_zero_ranges(monkeypatch):
    device_weight = torch.zeros((1024,), dtype=torch.uint8)
    host_weight = torch.zeros((1024,), dtype=torch.uint8)
    device_base = device_weight.data_ptr()
    host_base = host_weight.data_ptr()
    allocs = [
        Allocation("device-w", device_base, device_weight.nbytes,
                   alignment=64, preserve_address=True),
        Allocation("host-w", host_base, host_weight.nbytes,
                   alignment=64, preserve_address=True, memory="mapped_host"),
    ]
    rebuild_weights = declare_weights(
        {"device_w": device_weight, "host_w": host_weight},
        components={"device_w": "weights", "host_w": "weights"},
        layers=(),
    )

    monkeypatch.setattr(tensor_metadata.gc, "get_objects", lambda: [])
    _cuda_view_property(monkeypatch, {id(device_weight)})
    numeric_ranges, _ = live_metadata(
        allocs,
        NumericStorage(),
        {},
        zero_ranges=[(device_base + 256, 256), (host_base + 512, 256)],
        rebuild_weights=rebuild_weights,
    )
    monkeypatch.undo()

    expected = sorted([
        (device_base, device_base + 256),
        (device_base + 512, device_base + 1024),
        (host_base, host_base + 512),
        (host_base + 768, host_base + 1024),
    ])
    assert numeric_ranges == expected
