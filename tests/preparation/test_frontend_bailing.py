# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Validate Bailing image settings, layout enums, and protobuf wire roundtrip."""

import json

from google.protobuf import json_format
import pytest

from ignition.preparation import contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import (
    IMAGE_PROFILES,
    ImageProcessorSpec,
    PromptEncoder,
    image_settings,
    prepare_frontend,
)

_BASE_PAYLOAD = {
    "min_pixels": 4096,
    "max_pixels": 4194304,
    "position_side": 48,
    "image_token_id": 157157,
    "video_token_id": 156909,
    "image_mean": [0.48145466, 0.4578275, 0.40821073],
    "image_std": [0.26862954, 0.26130258, 0.27577711],
}


def test_bailing_profile_validates_wire_payload():
    assert "bailing" in IMAGE_PROFILES
    spec = ImageProcessorSpec(
        profile="bailing",
        extract=lambda image, model: dict(_BASE_PAYLOAD),
    )
    assert image_settings({}, {}, spec) == {"bailing": _BASE_PAYLOAD}

    for bad in (
        {k: v for k, v in _BASE_PAYLOAD.items() if k != "image_std"},
        {**_BASE_PAYLOAD, "extra": 1},
    ):
        with pytest.raises(ValueError, match="unsupported bailing image payload fields"):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="bailing",
                    extract=lambda i, m, payload=bad: payload,
                ),
            )

    for key, bad_value, match in (
        ("min_pixels", 0, "resize area"),
        ("min_pixels", True, "resize area"),
        ("max_pixels", 2048, "resize area"),
        ("position_side", 0, "position_side"),
        ("position_side", False, "position_side"),
        ("image_token_id", -1, "image_token_id"),
        ("image_token_id", 2**32, "image_token_id"),
        ("video_token_id", -1, "video_token_id"),
        ("video_token_id", True, "video_token_id"),
        ("image_mean", [0.5, 0.5], "image_mean"),
        ("image_mean", [float("nan"), 0.5, 0.5], "image_mean"),
        ("image_std", [0.0, 0.5, 0.5], "image_std"),
        ("image_std", [-0.1, 0.5, 0.5], "image_std"),
    ):
        bad = {**_BASE_PAYLOAD, key: bad_value}
        with pytest.raises(ValueError, match=match):
            image_settings(
                {},
                {},
                ImageProcessorSpec(
                    profile="bailing",
                    extract=lambda i, m, payload=bad: payload,
                ),
            )

    same_tokens = {**_BASE_PAYLOAD, "video_token_id": _BASE_PAYLOAD["image_token_id"]}
    with pytest.raises(ValueError, match="distinct"):
        image_settings(
            {},
            {},
            ImageProcessorSpec(
                profile="bailing",
                extract=lambda i, m, payload=same_tokens: payload,
            ),
        )


def test_bailing_image_and_frontend_contract_protobuf_roundtrip(tmp_path):
    assert p.BAILING_IMAGE_PREPARATION == 13
    assert p.BAILING_IMAGE_LAYOUT == 12

    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|role_end|>", "clean_up_tokenization_spaces": False})
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "bailing_moe_v3_vl",
                "image_token_id": 157157,
                "video_token_id": 156909,
                "vision_config": {
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 2304,
                },
            }
        )
    )
    (tmp_path / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "BailingMM2ImageProcessor",
                "processor_class": "BailingMM2Processor",
                "min_pixels": 4096,
                "max_pixels": 4194304,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": _BASE_PAYLOAD["image_mean"],
                "image_std": _BASE_PAYLOAD["image_std"],
            }
        )
    )
    spec = ImageProcessorSpec(
        profile="bailing",
        label="Bailing",
        image_processor_fields={
            "image_processor_type": "BailingMM2ImageProcessor",
            "processor_class": "BailingMM2Processor",
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
        },
        model_types=("bailing_moe_v3_vl",),
        vision_fields={
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 2304,
        },
        extract=lambda image, model: {
            "min_pixels": image["min_pixels"],
            "max_pixels": image["max_pixels"],
            "position_side": 48,
            "image_token_id": model["image_token_id"],
            "video_token_id": model["video_token_id"],
            "image_mean": image["image_mean"],
            "image_std": image["image_std"],
        },
    )

    prepared = prepare_frontend(
        tmp_path,
        eos_token_ids=[156892, 156895],
        image_spec=spec,
        prompt_encoder=PromptEncoder.PROMPT_JINJA,
    )
    assert prepared["image"] == {"bailing": _BASE_PAYLOAD}

    proto = json_format.ParseDict(prepared, p.FrontendSettings())
    decoded = p.FrontendSettings()
    decoded.ParseFromString(proto.SerializeToString())
    assert decoded.image.WhichOneof("profile") == "bailing"
    cfg = decoded.image.bailing
    assert cfg.min_pixels == 4096
    assert cfg.max_pixels == 4194304
    assert cfg.position_side == 48
    assert cfg.image_token_id == 157157
    assert cfg.video_token_id == 156909
    assert list(cfg.image_mean) == pytest.approx(_BASE_PAYLOAD["image_mean"])
    assert list(cfg.image_std) == pytest.approx(_BASE_PAYLOAD["image_std"])

    fc_dict = contract.frontend(
        tools=p.GLM_ARGUMENT_TAGS,
        reasoning_open="<think>",
        reasoning_close="</think>",
        terminal_markers=("<tool_call>",),
        assistant_marker="<role>ASSISTANT</role>",
        message_end_markers=("<|role_end|>",),
        prefix_boundary=None,
        image_preparation=p.BAILING_IMAGE_PREPARATION,
        image_layout=p.BAILING_IMAGE_LAYOUT,
        position_dimensions=3,
    )
    fc_proto = json_format.ParseDict(fc_dict, p.FrontendContract())
    fc_decoded = p.FrontendContract()
    fc_decoded.ParseFromString(fc_proto.SerializeToString())
    assert fc_decoded.tools.kind == p.GLM_ARGUMENT_TAGS
    assert fc_decoded.reasoning.kind == p.THINK_TAGS
    assert fc_decoded.image_preparation == p.BAILING_IMAGE_PREPARATION
    assert fc_decoded.image_layout == p.BAILING_IMAGE_LAYOUT
    assert fc_decoded.position_dimensions == 3
