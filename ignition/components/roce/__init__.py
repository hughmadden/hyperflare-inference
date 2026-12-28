# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Helios ABI-15/16 RoCE collectives backed by ``flare_heliopause.RoceProxy``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        API_VERSION,
        DEFAULT_MAX_GATHER_BYTES,
        DEFAULT_MAX_SIZE,
        HUB_SPOKE_ABI_VERSION,
        HUB_SPOKE_TUNING,
        PROXY_ABI_VERSION,
        SUPPORTED_DTYPES,
        SUPPORTED_WORLD_SIZES,
        AllReduce,
        RoceConfig,
        RoceHubSpokeConfig,
        RoceHubSpokeQuery,
        RoceHubSpokeRuntime,
        RoceQuery,
        WIRE_DTYPES,
        default_gid_index,
        discover_hcas,
        is_supported,
        plan,
        plan_hub_spoke,
        query_from_runtime,
    )

__all__ = [
    "API_VERSION",
    "PROXY_ABI_VERSION",
    "AllReduce",
    "DEFAULT_MAX_GATHER_BYTES",
    "DEFAULT_MAX_SIZE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_WORLD_SIZES",
    "HUB_SPOKE_ABI_VERSION",
    "HUB_SPOKE_TUNING",
    "RoceConfig",
    "RoceHubSpokeConfig",
    "RoceHubSpokeQuery",
    "RoceHubSpokeRuntime",
    "RoceQuery",
    "WIRE_DTYPES",
    "plan",
    "plan_hub_spoke",
    "query_from_runtime",
    "default_gid_index",
    "discover_hcas",
    "is_supported",
]


def __getattr__(name: str):
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
