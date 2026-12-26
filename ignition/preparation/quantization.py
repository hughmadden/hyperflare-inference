# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Supported ModelOpt projection storage declarations."""

from collections.abc import Mapping


def quantized_layers(config):
    quant = config.get("quantization_config")
    if (not isinstance(quant, Mapping) or quant.get("quant_method") not in ("modelopt", "modelopt_mixed")
            or quant.get("quant_algo") != "MIXED_PRECISION"
            or quant.get("kv_cache_quant_algo") is not None):
        raise ValueError("expected modelopt MIXED_PRECISION with unquantized KV")
    layers = quant.get("quantized_layers")
    if not isinstance(layers, Mapping):
        raise ValueError("missing quantized_layers mapping")
    return layers


def linear_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing quantized_layers declaration")
    algo = entry.get("quant_algo")
    if algo == "FP8_PB_WO":
        if (entry.get("weight_block_size") != [128, 128] or entry.get("group_size") is not None
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported block-FP8 quantization {entry!r}")
        return "block_fp8"
    if algo in ("IQ2_XXS", "Q8_0"):
        group, payload = (256, 66) if algo == "IQ2_XXS" else (32, 34)
        if (entry.get("group_size") != group or entry.get("block_payload_bytes") != payload
                or entry.get("packing") != "ggml" or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid {algo} block encoding {entry!r}")
        return algo.lower()
    if algo == "FP8" and entry.get("group_size") is None and entry.get("weight_scale_encoding") is None:
        return "tensor_fp8"
    if algo == "PLAIN8":
        block = entry.get("weight_block_size")
        gs = entry.get("group_size")
        if (gs not in (128, -1)
                or entry.get("rht_block_size", 1) != 1
                or (block is not None and ((gs == 128 and block != [1, 128]) or (gs == -1 and block != [1, -1])))
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported PLAIN8 quantization {entry!r}")
        return "plain8"
    if algo == "HEXINT8":
        block = entry.get("weight_block_size")
        if (entry.get("group_size") != 128
                or entry.get("rht_block_size") != 128
                or type(entry.get("rht_seed")) is not int
                or (block is not None and block != [1, 128])
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported HEXINT8 quantization {entry!r}")
        return "hx8"
    if algo == "HEXINT6":
        block = entry.get("weight_block_size")
        has_pair = "rht_seed_gu" in entry or "rht_seed_dn" in entry
        seeds_ok = (
            (type(entry.get("rht_seed_gu")) is int and type(entry.get("rht_seed_dn")) is int)
            if has_pair
            else type(entry.get("rht_seed")) is int
        )
        if "rht_seed" in entry and type(entry.get("rht_seed")) is not int:
            seeds_ok = False
        if (entry.get("group_size") != 128
                or entry.get("rht_block_size") != 128
                or not seeds_ok
                or (block is not None and block != [1, 128])
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported HEXINT6 quantization {entry!r}")
        return "hx6"
    group = {"MXFP8": 32, "MXFP4": 32, "NVFP4": 16, "W4A16_NVFP4": 16}.get(algo)
    declared_group = entry.get("group_size")
    block = entry.get("weight_block_size")
    if algo == "MXFP8" and block == [1, 32] and declared_group is None:
        declared_group = 32
    if (group is None or declared_group != group
            or (block is not None and block != [1, group])):
        raise ValueError(f"{prefix}: unsupported linear quantization {entry!r}")
    if entry.get("weight_scale_encoding") is not None:
        raise ValueError(f"{prefix}: dense projections require ordinary block scales")
    return algo.lower() if algo in ("MXFP8", "MXFP4") else "nvfp4"


def projection_group_format(layers, prefixes):
    if not prefixes:
        raise ValueError("projection group must be nonempty")
    formats = [linear_format(layers, prefix) for prefix in prefixes]
    if len(set(formats)) != 1:
        raise ValueError("fused projections must use the same quantization format")
    fmt = formats[0]
    if fmt in ("hx8", "hx6"):
        seeds = {layers[prefix].get("rht_seed") for prefix in prefixes}
        if None in seeds or len(seeds) != 1:
            algo_name = "HEXINT8" if fmt == "hx8" else "HEXINT6"
            raise ValueError(f"fused {algo_name} projections must share the same rht_seed")
    return fmt


def expert_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing expert quantization declaration")
    if entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1"):
        if entry.get("quant_algo") == "NVFP4" and entry.get("group_size") == 16:
            return "nvfp4_csf", "a4"
        raise ValueError(f"{prefix}: unsupported compressed expert scales")
    fmt = linear_format(layers, prefix)
    if fmt == "hx6":
        return "hx6", "a16"
    if fmt in ("iq2_xxs", "q8_0"):
        return fmt, "a16"
    if fmt == "mxfp8":
        return fmt, "a8"
    if fmt not in ("nvfp4", "mxfp4"):
        raise ValueError(f"{prefix}: expected FP4 or GGML block-quantized experts")
    mode = "a16" if entry["quant_algo"] == "W4A16_NVFP4" else "a8" if fmt == "mxfp4" else "a4"
    return fmt, mode
