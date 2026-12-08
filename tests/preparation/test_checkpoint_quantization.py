# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Indexed checkpoint total_size bounds and ModelOpt quantization declarations."""

import json
import struct

import pytest

from ignition.preparation.checkpoint import CheckpointError, inspect_indexed_checkpoint
from ignition.preparation.quantization import (
    expert_format,
    linear_format,
    projection_group_format,
    quantized_layers,
)


def _write_indexed(directory, total_size):
    payload = bytes(range(16))
    header = json.dumps({
        "weight": {"dtype": "U8", "shape": [4, 4], "data_offsets": [0, len(payload)]},
    }).encode()
    (directory / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + payload
    )
    index = {"weight_map": {"weight": "weights.safetensors"}}
    if total_size is not ...:
        index["metadata"] = {"total_size": total_size}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return len(payload)


@pytest.mark.parametrize("delta", [0, 23_372_872])
def test_indexed_checkpoint_accepts_total_size_at_or_above_payload_bytes(tmp_path, delta):
    payload_bytes = _write_indexed(tmp_path, 16 + delta)
    manifest = inspect_indexed_checkpoint(tmp_path)
    assert manifest.tensors["weight"].nbytes == payload_bytes


@pytest.mark.parametrize("declared", [..., None, True, False, "16", 16.0, 15, 0, -1])
def test_indexed_checkpoint_rejects_invalid_or_undersized_total_size(tmp_path, declared):
    _write_indexed(tmp_path, declared)
    with pytest.raises(CheckpointError, match="index total_size is invalid"):
        inspect_indexed_checkpoint(tmp_path)


@pytest.mark.parametrize("method", ["modelopt", "modelopt_mixed"])
def test_quantized_layers_accepts_modelopt_and_modelopt_mixed(method):
    layers = {"proj": {"quant_algo": "FP8"}}
    config = {"quantization_config": {
        "quant_method": method,
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }}
    assert quantized_layers(config) is layers


@pytest.mark.parametrize("override", [
    {"quant_method": "fp8"},
    {"quant_algo": "FP8"},
    {"kv_cache_quant_algo": "FP8"},
])
def test_quantized_layers_rejects_unsupported_config(override):
    quant = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {},
    } | override
    with pytest.raises(ValueError, match="expected modelopt MIXED_PRECISION"):
        quantized_layers({"quantization_config": quant})


def test_projection_group_format_allows_uniform_tensor_fp8_and_rejects_mixed():
    layers = {
        "q": {"quant_algo": "FP8"},
        "k": {"quant_algo": "FP8"},
        "v": {"quant_algo": "FP8"},
        "nv": {"quant_algo": "NVFP4", "group_size": 16},
    }
    assert projection_group_format(layers, ("q", "k", "v")) == "tensor_fp8"
    with pytest.raises(ValueError, match="same quantization format"):
        projection_group_format(layers, ("q", "nv"))
    with pytest.raises(ValueError, match="nonempty"):
        projection_group_format(layers, ())


def test_indexed_checkpoint_accepts_f16_scale_headers(tmp_path):
    payload = bytes(16)
    header = json.dumps({
        "proj.weight_scale": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, len(payload)]},
    }).encode()
    (tmp_path / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + payload
    )
    index = {
        "weight_map": {"proj.weight_scale": "weights.safetensors"},
        "metadata": {"total_size": len(payload)},
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    manifest = inspect_indexed_checkpoint(tmp_path)
    meta = manifest.tensors["proj.weight_scale"]
    assert meta.dtype == "F16"
    assert meta.shape == (2, 4)
    assert meta.nbytes == 16


def test_hexint8_hexint6_and_plain8_quantization_parsing_and_group_seed_validation():
    layers = {
        "q": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 42},
        "k": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 42},
        "v_other": {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 99},
        "plain_g128": {"quant_algo": "PLAIN8", "group_size": 128, "weight_block_size": [1, 128]},
        "plain_pc": {"quant_algo": "PLAIN8", "group_size": -1, "weight_block_size": [1, -1]},
        "exp_pair": {
            "quant_algo": "HEXINT6",
            "group_size": 128,
            "rht_block_size": 128,
            "rht_seed_gu": 1001,
            "rht_seed_dn": 2002,
        },
        "exp_single": {
            "quant_algo": "HEXINT6",
            "group_size": 128,
            "rht_block_size": 128,
            "rht_seed": 77,
        },
    }
    assert linear_format(layers, "q") == "hx8"
    assert projection_group_format(layers, ("q", "k")) == "hx8"
    with pytest.raises(ValueError, match="rht_seed"):
        projection_group_format(layers, ("q", "v_other"))
    assert linear_format(layers, "plain_g128") == "plain8"
    assert linear_format(layers, "plain_pc") == "plain8"
    assert linear_format(layers, "exp_pair") == "hx6"
    assert linear_format(layers, "exp_single") == "hx6"
    assert expert_format(layers, "exp_pair") == ("hx6", "a16")
    assert expert_format(layers, "exp_single") == ("hx6", "a16")
    with pytest.raises(ValueError, match="expected FP4 or GGML"):
        expert_format(layers, "q")


@pytest.mark.parametrize("bad_entry", [
    {"quant_algo": "PLAIN8", "group_size": 64},
    {"quant_algo": "PLAIN8", "group_size": 128, "rht_block_size": 128},
    {"quant_algo": "PLAIN8", "group_size": 128, "weight_block_size": [1, -1]},
    {"quant_algo": "HEXINT8", "group_size": 64, "rht_block_size": 128, "rht_seed": 1},
    {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 64, "rht_seed": 1},
    {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128},
    {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": True},
    {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": "1"},
    {"quant_algo": "HEXINT8", "group_size": 128, "rht_block_size": 128, "rht_seed": 1, "weight_scale_encoding": "csf"},
    {"quant_algo": "HEXINT6", "group_size": 32, "rht_block_size": 128, "rht_seed_gu": 1, "rht_seed_dn": 2},
    {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 64, "rht_seed_gu": 1, "rht_seed_dn": 2},
    {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed_gu": 1},
    {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed_dn": 2},
    {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed_gu": 1, "rht_seed_dn": False},
    {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128},
    {"quant_algo": "HEXINT6", "group_size": 128, "rht_block_size": 128, "rht_seed": 1, "weight_scale_encoding": "csf"},
])
def test_hexint_and_plain8_rejects_invalid_declarations(bad_entry):
    with pytest.raises(ValueError, match="unsupported (HEXINT|PLAIN8)"):
        linear_format({"p": bad_entry}, "p")
