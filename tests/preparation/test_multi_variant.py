# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for multi-variant serving contracts and execution graph variants."""

from types import SimpleNamespace

import pytest
from google.protobuf import json_format

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.execution import GraphSignature, PreparedExecution


def _tensor(dtype, shape):
    strides, running = [], 1
    for extent in reversed(shape):
        strides.insert(0, running)
        running *= extent
    return SimpleNamespace(dtype=f"torch.{dtype}", shape=shape, stride=lambda: tuple(strides))


def test_graph_signature_and_manifest_roundtrip_variants(monkeypatch):
    signatures = {
        "init_b4": GraphSignature("init", 4, 1, ("tokens",)),
        "vision_256": GraphSignature("vision", 1, 256, ("tokens",)),
        "prefill_t1": GraphSignature("prefill", 1, 64, ("tokens", "fresh"), variant=""),
        "prefill_t2": GraphSignature("prefill", 1, 64, ("tokens", "fresh"), variant="t2"),
        "prefill_t3": GraphSignature("prefill", 1, 64, ("tokens", "fresh"), variant="t3"),
        "decode_t1": GraphSignature("decode", 4, 1, ("tokens",), variant=""),
        "decode_t2": GraphSignature("decode", 4, 1, ("tokens",), variant="t2"),
        "decode_t3": GraphSignature("decode", 4, 1, ("tokens",), variant="t3"),
        "spec_t1": GraphSignature("speculative", 4, 8, ("tokens",), draft_tokens=7, variant=""),
        "spec_t3": GraphSignature("speculative", 4, 8, ("tokens",), draft_tokens=7, variant="t3"),
    }
    execution = PreparedExecution(
        device=0,
        graphs={name: object() for name in signatures},
        signatures=signatures,
        buffers={
            "frame_index": _tensor("int32", (1,)),
            "submission_sequence": _tensor("int64", (1,)),
            "completion_records": _tensor("int64", (2, 4, 32)),
            "tokens": _tensor("int64", (64,)),
            "fresh": _tensor("bool", (1,)),
        },
    )
    spans = [(4096, 4), (8192, 8), (12288, 2048), (16384, 512), (20480, 1)]
    monkeypatch.setattr(execution, "_validate_resources", lambda: (9, list(range(10, 10 + len(signatures))), spans))

    manifest = execution.manifest()
    by_name = {g["name"]: g for g in manifest["graphs"]}
    assert "variant" not in by_name["init_b4"]
    assert "variant" not in by_name["vision_256"]
    assert "variant" not in by_name["prefill_t1"]
    assert by_name["prefill_t2"]["variant"] == "t2"
    assert by_name["prefill_t3"]["variant"] == "t3"
    assert by_name["spec_t3"]["variant"] == "t3"

    for name, graph in by_name.items():
        msg = pb.ExecutionGraph(**{k: v for k, v in graph.items() if k != "handle"})
        decoded = pb.ExecutionGraph.FromString(msg.SerializeToString())
        assert decoded.variant == signatures[name].variant


def test_graph_signature_rejects_whitespace_variant():
    with pytest.raises(ValueError, match="surrounding whitespace"):
        GraphSignature("decode", 1, 1, ("tokens",), variant=" t3 ")
    with pytest.raises(ValueError, match="string"):
        GraphSignature("decode", 1, 1, ("tokens",), variant=3)  # type: ignore[arg-type]


def test_model_variant_and_graph_contracts_roundtrip_protobuf():
    variants = [
        c.model_variant("Qwen4-35B-A3B", "", aliases=("qwen4-t1",), decode_weight_bytes=3_000_000_000),
        c.model_variant("Qwen4-35B-A3B-Looped-T2", "t2", decode_weight_bytes=4_500_000_000),
        c.model_variant(
            "Qwen4-35B-A3B-Looped-T2-CD",
            "t2",
            default_core_parameters={"loop_cd_omega": 0.20},
        ),
        c.model_variant("Qwen4-35B-A3B-Looped-T3", "t3", aliases=("qwen4-t3",), decode_weight_bytes=6_000_000_000),
        c.model_variant(
            "Qwen4-35B-A3B-Looped-T3-CD",
            "t3",
            default_core_parameters={"loop_cd_omega": 0.15},
        ),
    ]
    serving = pb.ServingContract()
    json_format.ParseDict(
        {
            "model_id": "Qwen4-35B-A3B",
            "model_variants": variants,
        },
        serving,
    )
    decoded = pb.ServingContract.FromString(serving.SerializeToString())
    assert len(decoded.model_variants) == 5
    assert [v.model_name for v in decoded.model_variants] == [
        "Qwen4-35B-A3B",
        "Qwen4-35B-A3B-Looped-T2",
        "Qwen4-35B-A3B-Looped-T2-CD",
        "Qwen4-35B-A3B-Looped-T3",
        "Qwen4-35B-A3B-Looped-T3-CD",
    ]
    assert [v.graph_variant for v in decoded.model_variants] == ["", "t2", "t2", "t3", "t3"]
    assert list(decoded.model_variants[0].aliases) == ["qwen4-t1"]
    assert decoded.model_variants[3].decode_weight_bytes == 6_000_000_000
    assert decoded.model_variants[4].default_core_parameters["loop_cd_omega"] == pytest.approx(0.15, abs=1e-6)

    signatures = {
        "init_b4": GraphSignature("init", 4, 1, ("admission_count",)),
        "decode_t1": GraphSignature("decode", 4, 1, ("live_rows",), variant=""),
        "decode_t3": GraphSignature("decode", 4, 1, ("live_rows",), variant="t3"),
    }
    inputs = {k: c.text_inputs(k) for k in ("init", "decode")}
    continuation = c.state_view("state_pool", 1024)
    pending = c.state_view("pending_tokens", 4)
    contracts = c.graph_contracts(signatures, inputs, continuation=continuation, pending=pending)
    by_graph = {entry["graph"]: entry for entry in contracts}
    assert "variant" not in by_graph["init_b4"]
    assert "variant" not in by_graph["decode_t1"]
    assert by_graph["decode_t3"]["variant"] == "t3"

    model_contract = c.model_contract(
        vocabulary=248320,
        vision=dict(feature_slots=4, features_per_request=4096, max_images=4, patches_per_feature=4, patch_capacities=[256]),
        page_tokens=64,
        page_tables=[{"buffer": "page_tables", "page_offset": 0}],
        graphs=contracts,
        frontend=c.frontend(
            tools=pb.QWEN_CODER,
            assistant_marker="<|im_start|>assistant\n",
            message_end_markers=("<|im_end|>",),
            prefix_boundary=c.prefix_boundary(["user"]),
        ),
        regions=[],
        core_parameters=[c.core_parameter("loop_cd_omega", 0.0, minimum=0.0, maximum=1.0)],
    )
    assert model_contract["version"] == 3
    assert model_contract["vision"]["feature_slots"] == 4
    mc_pb = pb.ModelContract()
    json_format.ParseDict(model_contract, mc_pb)
    mc_rt = pb.ModelContract.FromString(mc_pb.SerializeToString())
    assert mc_rt.version == 3
    assert {g.graph: g.variant for g in mc_rt.graphs} == {
        "init_b4": "",
        "decode_t1": "",
        "decode_t3": "t3",
    }


def test_model_variant_validation_rejects_bad_inputs():
    with pytest.raises(ValueError, match="model_name"):
        c.model_variant("  ")
    with pytest.raises(ValueError, match="graph_variant"):
        c.model_variant("m", " t2")
    with pytest.raises(ValueError, match="aliases"):
        c.model_variant("m", "", aliases=("bad ",))
    with pytest.raises(ValueError, match="decode_weight_bytes"):
        c.model_variant("m", "", decode_weight_bytes=0)
    with pytest.raises(ValueError, match="finite FP32"):
        c.model_variant("m", "t3", default_core_parameters={"loop_cd_omega": float("nan")})
