# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU unit tests for ignition EXLR8 v4 directory detection and dense inspection."""

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import struct

import pytest

from ignition import registry
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.parameters import RecipeParameters
from ignition.preparation.checkpoint import _DTYPE_BYTES, inspect_indexed_checkpoint

GIB = 1 << 30
MIB = 1 << 20


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[list[int], str]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a minimal valid safetensors file with zero-filled tensor payloads."""
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for name, (shape, dtype) in tensors.items():
        nbytes = math.prod(shape) * _DTYPE_BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw_header)))
        fh.write(raw_header)
        fh.write(b"\x00" * offset)


def _make_recipe(called: list[Path]) -> Recipe:
    base_ckpt = Checkpoint(
        alias="ergo-test",
        repository="Amazon-FMR/Ergo",
        revision="a" * 40,
        architecture="ErgoForCausalLM",
        stored_bytes=600 * GIB,
        device_bytes=600 * GIB,
    )

    def inspect_hook(metadata, replacement):
        called.append(metadata)
        return replace(replacement, device_bytes=296 * GIB, scale_compressed_device_bytes={})

    return Recipe(
        name="ergo-test",
        served_model_name="Ergo-Test",
        checkpoints=(base_ckpt,),
        context=1048576,
        page_tokens=128,
        ranks={8: RankCosts(7 * MIB, 1 * MIB, 3 * GIB, page_tokens=128)},
        prepare=lambda *a, **k: None,
        usage=lambda *a, **k: None,
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=0.99, top_k=-1),
        parameters=RecipeParameters(),
        inspect_replacement=inspect_hook,
    )


def test_checkpoint_dtype_table_supports_exlr8_f16_and_u64():
    assert _DTYPE_BYTES["F16"] == 2
    assert _DTYPE_BYTES["U64"] == 8


def test_ignition_resolves_and_inspects_synthetic_exlr8_directory(tmp_path: Path):
    exlr8_root = tmp_path / "exlr8-snapshot"
    exlr8_root.mkdir()
    (exlr8_root / "config.json").write_text(json.dumps({"architectures": ["ErgoForCausalLM"]}))
    (exlr8_root / "manifests").mkdir()
    (exlr8_root / "manifests" / "exlr8-manifest-k2.json").write_text(json.dumps({"format": "exlr8-v4"}))

    _write_safetensors(
        exlr8_root / "dense" / "exlr8-vocab.safetensors",
        {
            "tok_embeddings.weight": ([8, 4], "F16"),
            "output.scale_index": ([4], "U64"),
            "__pad.vocab": ([8], "U8"),
        },
        metadata={"contents": "vocab"},
    )
    _write_safetensors(
        exlr8_root / "dense" / "exlr8-layer-00.safetensors",
        {
            "attention.wqkv.weight": ([4, 4], "BF16"),
            "feed_forward.gate_kernel": ([4, 2], "F16"),
            "__pad.layer": ([16], "U8"),
        },
        metadata={"contents": "dense", "layer": "0", "tensor_prefix": "layers."},
    )
    _write_safetensors(
        exlr8_root / "experts" / "exlr8-layer-00.index.safetensors",
        {"offsets": ([4], "U64")},
    )

    called: list[Path] = []
    recipe = _make_recipe(called)
    hub_cache = tmp_path / "hub-cache"
    hub_cache.mkdir()

    resolved = registry.resolve(str(exlr8_root), recipes=(recipe,))
    assert called == [exlr8_root.resolve()]
    assert resolved.checkpoint.device_bytes == 296 * GIB
    assert resolved.cached(hub_cache)
    resolved.verify(hub_cache)

    indexed = inspect_indexed_checkpoint(exlr8_root)
    assert len(indexed.shards) == 2
    assert "tok_embeddings.weight" in indexed.tensors
    assert indexed.tensors["tok_embeddings.weight"].dtype == "F16"
    assert "output.scale_index" in indexed.tensors
    assert indexed.tensors["output.scale_index"].dtype == "U64"
    assert "layers.0.attention.wqkv.weight" in indexed.tensors
    assert "layers.0.feed_forward.gate_kernel" in indexed.tensors
    assert not any(name.startswith("__pad.") or ".__pad." in name for name in indexed.tensors)


def test_ignition_resolves_and_inspects_real_exlr8_directory(tmp_path: Path):
    env_root = os.environ.get("FLARE_TEST_EXLR8_ROOT")
    if not env_root:
        pytest.skip("FLARE_TEST_EXLR8_ROOT not set")
    exlr8_root = Path(env_root)
    if not (exlr8_root / "manifests").is_dir() or not any((exlr8_root / "manifests").glob("exlr8-manifest-*.json")):
        pytest.skip(f"EXLR8 manifest not present under {exlr8_root}")

    called: list[Path] = []
    recipe = _make_recipe(called)

    resolved = registry.resolve(str(exlr8_root), recipes=(recipe,))
    assert called == [exlr8_root.resolve()]
    assert resolved.checkpoint.device_bytes == 296 * GIB
    assert resolved.cached(tmp_path)
    resolved.verify(tmp_path)

    indexed = inspect_indexed_checkpoint(exlr8_root)
    assert len(indexed.shards) > 0
    assert "tok_embeddings.weight" in indexed.tensors
    assert "layers.0.attention.wqkv.weight" in indexed.tensors
    assert not any(name.startswith("__pad.") or ".__pad." in name for name in indexed.tensors)
