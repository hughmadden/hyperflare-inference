# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
# Synced from flashinfer/experimental/b12x/comm/roce/_tuning.py (branch feat/afd-roce-exl3-autotune @ 3da6165c2).

"""Tunable collective contract for an existing caller-owned RoCE communicator.

Declaration and host enumeration do not discover HCAs, connect a proxy, or
qualify remote topology. In particular, two local GPUs provide no evidence of
remote RoCE support. Peer hosts and HCA selection remain caller metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from b12x.preparation import (
    CollectiveBucket,
    CollectiveGrid,
    FrozenMapping,
    Knob,
    ParameterBinding,
    ParameterSpace,
    TuningContract,
)


SURFACES = (
    "AllReduce.all_reduce",
    "AllReduce.all_gather",
    "AllReduce.all_gather_varlen",
    "AllReduce.reduce_scatter",
    "AllReduce.gather_shards",
)

THREADS_CANDIDATES = (128, 256, 512)
RAIL_MODES = ("single_rail", "dual_stripe")
ALGORITHMS = ("oneshot", "twoshot")
POLL_BACKOFF_NS_CANDIDATES = (0, 32, 64, 128)

PAYLOAD_TOKEN_BUCKETS: tuple[tuple[int, int], ...] = (
    (1, 16),
    (17, 128),
    (129, 1024),
    (1025, 8192),
)


@dataclass(frozen=True, kw_only=True)
class RoceQuery:
    surface: str
    world_size: int
    rank: int
    topology: str
    peer_hosts: tuple[str, ...]
    hca_names: tuple[str, ...]
    # Tensor geometry, dtype, gather layout and communicator capacity/launch
    # settings are supplied verbatim; optional payload_bytes / token_count /
    # link_speed_gbps / traffic_class enrich collective bucketing & isolation.
    call: FrozenMapping
    setup: FrozenMapping


@dataclass(frozen=True, kw_only=True)
class RoceConfig:
    """Selected launch, striping, algorithm, and poll-backoff settings for RoCE."""

    backend: str = "native"
    threads: int = 512
    rail_mode: str = "single_rail"
    algorithm: str = "oneshot"
    poll_backoff_ns: int = 0

    @classmethod
    def from_config(cls, payload: FrozenMapping) -> "RoceConfig":
        return cls(**dict(payload))


def _hca_count(query: RoceQuery) -> int:
    raw = query.setup.get("hca_count")
    if raw is not None:
        return max(1, int(raw))
    return max(1, len(query.hca_names))


def _allowed_rails(query: RoceQuery) -> tuple[str, ...]:
    # Rail count is fixed by Proxy.connect(); advertise only the active runtime rail mode
    # so autotuning never races identical candidates under different rail labels.
    if _hca_count(query) >= 2:
        return ("dual_stripe",)
    return ("single_rail",)


def _allowed_poll_backoff_ns() -> tuple[int, ...]:
    # Kernel poll loops do not yet consume a backoff parameter; keep only 0 executable.
    return (0,)


def _allowed_algorithms(query: RoceQuery) -> tuple[str, ...]:
    if query.surface != "AllReduce.all_reduce":
        return ("oneshot",)
    payload = _payload_bytes(query)
    max_size = query.setup.get("max_size")
    pipe_bytes = query.setup.get("pipe_bytes")
    can_oneshot = payload is None or max_size is None or payload <= int(max_size)
    can_twoshot = (
        int(query.setup.get("pipe_chunks", 0)) > 0
        and (payload is None or pipe_bytes is None or payload <= int(pipe_bytes))
    )
    out = []
    if can_oneshot:
        out.append("oneshot")
    if can_twoshot:
        out.append("twoshot")
    return tuple(out) if out else ("oneshot",)


def _validate_query(query: RoceQuery, _device) -> None:
    if not isinstance(query, RoceQuery):
        raise TypeError("query must be RoceQuery")
    if query.surface not in SURFACES:
        raise ValueError(f"unknown RoCE execution surface {query.surface!r}")
    if query.world_size not in range(2, 17):
        raise ValueError("RoCE supports world sizes 2 through 16")
    if not 0 <= query.rank < query.world_size:
        raise ValueError("rank must belong to the caller's process group")
    if query.topology != "roce_rdma":
        raise ValueError("RoCE requires caller-established RDMA topology")
    if len(query.peer_hosts) != query.world_size or not all(query.peer_hosts):
        raise ValueError("peer_hosts must identify every rank's host")


def _validate_config(query: RoceQuery, config: RoceConfig, _device) -> None:
    if not isinstance(config, RoceConfig):
        raise TypeError("config must be RoceConfig")
    if config.backend != "native":
        raise ValueError(f"unsupported RoCE backend {config.backend!r}")
    if config.threads not in THREADS_CANDIDATES:
        raise ValueError(f"threads must be one of {THREADS_CANDIDATES}, got {config.threads!r}")
    if config.rail_mode not in _allowed_rails(query):
        raise ValueError(
            f"rail_mode {config.rail_mode!r} is ineligible for hca_count={_hca_count(query)}"
        )
    if config.algorithm not in _allowed_algorithms(query):
        raise ValueError(
            f"algorithm {config.algorithm!r} is ineligible for surface={query.surface!r} "
            f"and pipe_chunks={query.setup.get('pipe_chunks', 0)}"
        )
    if config.poll_backoff_ns not in _allowed_poll_backoff_ns():
        raise ValueError(
            f"poll_backoff_ns must be one of {_allowed_poll_backoff_ns()}, "
            f"got {config.poll_backoff_ns!r}"
        )


def _default_config(query: RoceQuery, _device) -> RoceConfig:
    setup_threads = int(query.setup.get("threads", 512))
    threads = setup_threads if setup_threads in THREADS_CANDIDATES else 512
    rail_mode = "dual_stripe" if _hca_count(query) >= 2 else "single_rail"
    return RoceConfig(
        backend="native",
        threads=threads,
        rail_mode=rail_mode,
        algorithm="oneshot",
        poll_backoff_ns=0,
    )


def _parameters(query: RoceQuery, _device) -> ParameterSpace:
    return ParameterSpace.create(
        TUNING.knobs,
        values={
            "backend": ("native",),
            "threads": THREADS_CANDIDATES,
            "rail_mode": _allowed_rails(query),
            "algorithm": _allowed_algorithms(query),
            "poll_backoff_ns": _allowed_poll_backoff_ns(),
        },
    )


def _payload_bytes(query: RoceQuery) -> int | None:
    raw = query.call.get("payload_bytes")
    if raw is None:
        return None
    val = int(raw)
    return val if val > 0 else None


def _collective_signature(query: RoceQuery) -> dict[str, object]:
    dtypes = tuple(str(d) for d in query.call.get("dtypes", ()))
    return {
        "topology": query.topology,
        "world_size": query.world_size,
        "peer_hosts": tuple(query.peer_hosts),
        "hca_names": tuple(query.hca_names),
        "hca_count": _hca_count(query),
        "link_speed_gbps": int(query.setup.get("link_speed_gbps", 0)),
        "traffic_class": int(query.setup.get("traffic_class", 0)),
        "surface": query.surface,
        "dtypes": dtypes,
        "payload_bytes": _payload_bytes(query) or 0,
    }


def _token_bucket_bounds(tokens: int) -> tuple[int, int]:
    tokens = max(1, int(tokens))
    for low, high in PAYLOAD_TOKEN_BUCKETS:
        if low <= tokens <= high:
            return (low, high)
    upper = 1 << (tokens - 1).bit_length()
    return (upper // 2 + 1, upper)


def _collective_bucket(query: RoceQuery) -> CollectiveBucket | None:
    size_bytes = _payload_bytes(query)
    if size_bytes is None:
        return None
    raw_tokens = query.call.get("token_count")
    if raw_tokens is not None and int(raw_tokens) > 0:
        tokens = int(raw_tokens)
        low, high = _token_bucket_bounds(tokens)
        bytes_per_token = max(1, -(-size_bytes // tokens))
        upper_bytes = max(size_bytes, high * bytes_per_token)
        band = (
            PAYLOAD_TOKEN_BUCKETS.index((low, high))
            if (low, high) in PAYLOAD_TOKEN_BUCKETS
            else len(PAYLOAD_TOKEN_BUCKETS)
        )
        token_band = [low, high]
    else:
        step = max(16, (1 << (size_bytes.bit_length() - 1)) // 16)
        upper_bytes = -(-size_bytes // step) * step
        band = (size_bytes.bit_length() - 1) // 2
        token_band = [0, upper_bytes]
    return CollectiveBucket(
        identity={
            "version": 3,
            "topology": query.topology,
            "world_size": query.world_size,
            "peer_hosts": tuple(query.peer_hosts),
            "hca_names": tuple(query.hca_names),
            "hca_count": _hca_count(query),
            "link_speed_gbps": int(query.setup.get("link_speed_gbps", 0)),
            "traffic_class": int(query.setup.get("traffic_class", 0)),
            "surface": query.surface,
            "dtypes": tuple(str(d) for d in query.call.get("dtypes", ())),
            "pipe_chunks": int(query.setup.get("pipe_chunks", 0)),
            "token_band": token_band,
        },
        size_bytes=size_bytes,
        limit=16,
        grid=CollectiveGrid(upper_bytes=upper_bytes, band=band),
    )


def _encode_query(query: RoceQuery) -> dict[str, object]:
    return {
        "surface": query.surface,
        "world_size": query.world_size,
        "rank": query.rank,
        "topology": query.topology,
        "peer_hosts": query.peer_hosts,
        "hca_names": query.hca_names,
        "call": query.call,
        "setup": query.setup,
    }


TUNING = TuningContract(
    component_id="comm.roce",
    query_schema_version=23,
    config_schema_version=23,
    query_fields=frozenset(RoceQuery.__dataclass_fields__),
    config_fields=frozenset(RoceConfig.__dataclass_fields__),
    encode_query=_encode_query,
    encode_config=asdict,
    decode_config=RoceConfig.from_config,
    validate_query=_validate_query,
    validate_config=_validate_config,
    default_config=_default_config,
    knobs=(
        Knob(name="backend", values=("native",), binding=ParameterBinding.COMPILE),
        Knob(name="threads", values=THREADS_CANDIDATES, binding=ParameterBinding.COMPILE),
        Knob(name="rail_mode", values=None, binding=ParameterBinding.RUNTIME),
        Knob(name="algorithm", values=None, binding=ParameterBinding.COMPILE),
        Knob(
            name="poll_backoff_ns",
            values=None,
            binding=ParameterBinding.RUNTIME,
        ),
    ),
    parameters=_parameters,
    collective_signature=_collective_signature,
    collective_bucket=_collective_bucket,
)


__all__ = [
    "ALGORITHMS",
    "PAYLOAD_TOKEN_BUCKETS",
    "POLL_BACKOFF_NS_CANDIDATES",
    "RAIL_MODES",
    "RoceConfig",
    "RoceQuery",
    "SURFACES",
    "THREADS_CANDIDATES",
    "TUNING",
]
