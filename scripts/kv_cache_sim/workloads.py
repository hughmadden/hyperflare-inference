# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic multi-turn and mixed-session request workloads."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .model import (
    FULL_ATTN_GEOMETRY,
    HYBRID_RECURRENT_GEOMETRY,
    HostOffloadConfig,
    ModelGeometry,
    GIB,
    MIB,
)


@dataclass(frozen=True)
class RequestSpec:
    """One logical turn in a session."""

    arrival_s: float
    session_id: int
    session_class: str  # e.g. "long_coding", "subagent", "scan", "dead_giant", "active_chat"
    turn_index: int
    prompt_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    geometry: ModelGeometry
    offload: HostOffloadConfig
    duration_s: float
    target_class: str  # Primary class highlighted in summary metrics.


def generate_requests(scenario: Scenario, seed: int) -> list[RequestSpec]:
    rng = random.Random(seed)
    reqs: list[RequestSpec] = []
    next_sid = 1

    def add_session(
        start_s: float,
        session_class: str,
        turns: int,
        init_prompt: int,
        delta_range: tuple[int, int],
        output_range: tuple[int, int],
        think_range: tuple[float, float],
        max_tokens: int = 131_072,
    ) -> float:
        nonlocal next_sid
        sid = next_sid
        next_sid += 1
        t = start_s
        prompt = init_prompt
        for turn in range(turns):
            if t >= scenario.duration_s:
                break
            out_tok = rng.randint(*output_range)
            reqs.append(
                RequestSpec(
                    arrival_s=t,
                    session_id=sid,
                    session_class=session_class,
                    turn_index=turn,
                    prompt_tokens=min(prompt, max_tokens),
                    output_tokens=out_tok,
                )
            )
            prompt = min(max_tokens, prompt + out_tok + rng.randint(*delta_range))
            t += rng.uniform(*think_range)
        return t

    if scenario.name in (
        "ktsaou_mixed_attn",
        "ktsaou_mixed_recurrent",
        "ktsaou_congested_offload",
        "ktsaou_no_offload",
        "ktsaou_recurrent_no_offload",
    ):
        # 5 long-running coding sessions (30k-120k context, 45-90s think time).
        for i in range(5):
            add_session(
                start_s=i * 3.0,
                session_class="long_coding",
                turns=16,
                init_prompt=rng.randint(32_000, 72_000),
                delta_range=(1_500, 5_000),
                output_range=(400, 1_200),
                think_range=(45.0, 90.0),
            )
        # 10 concurrent subagent lanes, each running 5-10 turn sessions back-to-back
        # (~75 req/min total across the 10 lanes).
        for lane in range(10):
            t = rng.uniform(0.0, 4.0)
            while t < scenario.duration_s:
                turns = rng.randint(5, 10)
                t = add_session(
                    start_s=t,
                    session_class="subagent",
                    turns=turns,
                    init_prompt=rng.randint(2_048, 6_144),
                    delta_range=(512, 2_048),
                    output_range=(256, 768),
                    think_range=(5.0, 10.0),
                )
                t += rng.uniform(1.0, 3.0)

    elif scenario.name == "scan_resistance":
        # 5 active multi-turn sessions (16k-48k) bombarded by 1-shot 16k-32k scans.
        for i in range(5):
            add_session(
                start_s=i * 2.0,
                session_class="active_chat",
                turns=25,
                init_prompt=rng.randint(16_384, 32_768),
                delta_range=(512, 2_048),
                output_range=(256, 512),
                think_range=(18.0, 32.0),
            )
        t = 5.0
        while t < scenario.duration_s:
            add_session(
                start_s=t,
                session_class="scan",
                turns=1,
                init_prompt=rng.randint(16_384, 32_768),
                delta_range=(0, 0),
                output_range=(128, 256),
                think_range=(1.0, 1.0),
            )
            t += rng.uniform(1.2, 2.2)

    elif scenario.name == "abandoned_giants":
        # 8 active multi-turn sessions (8k-24k) + continuous stream of 80k-120k
        # single-turn dead giants that never return.
        for i in range(8):
            add_session(
                start_s=i * 1.5,
                session_class="active_chat",
                turns=30,
                init_prompt=rng.randint(8_192, 16_384),
                delta_range=(512, 1_536),
                output_range=(256, 512),
                think_range=(10.0, 20.0),
            )
        t = 8.0
        while t < scenario.duration_s:
            add_session(
                start_s=t,
                session_class="dead_giant",
                turns=1,
                init_prompt=rng.randint(80_000, 115_000),
                delta_range=(0, 0),
                output_range=(256, 512),
                think_range=(1.0, 1.0),
            )
            t += rng.uniform(12.0, 20.0)

    elif scenario.name == "turn1_giant_vs_subagents":
        # Periodic brand-new 80k-110k sessions (probationary on turn 1, then
        # reused on turns 2-5 with 40-60s think time) alongside 10 reused subagent lanes.
        for i in range(6):
            add_session(
                start_s=20.0 + i * 75.0,
                session_class="long_coding",
                turns=5,
                init_prompt=rng.randint(80_000, 105_000),
                delta_range=(1_024, 3_072),
                output_range=(400, 800),
                think_range=(40.0, 60.0),
            )
        for lane in range(10):
            t = rng.uniform(0.0, 3.0)
            while t < scenario.duration_s:
                t = add_session(
                    start_s=t,
                    session_class="subagent",
                    turns=rng.randint(6, 10),
                    init_prompt=rng.randint(2_048, 4_096),
                    delta_range=(512, 1_024),
                    output_range=(256, 512),
                    think_range=(4.0, 8.0),
                )
                t += rng.uniform(1.0, 2.0)

    elif scenario.name == "uniform_chat":
        for lane in range(16):
            t = rng.uniform(0.0, 5.0)
            while t < scenario.duration_s:
                t = add_session(
                    start_s=t,
                    session_class="active_chat",
                    turns=rng.randint(6, 14),
                    init_prompt=rng.randint(4_096, 16_384),
                    delta_range=(512, 2_048),
                    output_range=(256, 768),
                    think_range=(12.0, 28.0),
                )
                t += rng.uniform(2.0, 6.0)
    elif scenario.name == "host_scan_vs_reused_coding":
        # 10 long multi-turn coding sessions (28k-64k tokens, 35-70s think time)
        # whose active working set (~2.4 GiB) exceeds VRAM but fits comfortably in
        # a 3.5 GiB Host RAM tier, bombarded by one-shot 8k-16k batch scans whose
        # aggregate volume exceeds Host RAM.
        for i in range(10):
            add_session(
                start_s=i * 2.5,
                session_class="long_coding",
                turns=10,
                init_prompt=rng.randint(28_672, 57_344),
                delta_range=(1_024, 3_072),
                output_range=(400, 800),
                think_range=(35.0, 65.0),
            )
        t = 15.0
        while t < scenario.duration_s:
            add_session(
                start_s=t,
                session_class="cold_scan",
                turns=1,
                init_prompt=rng.randint(8_192, 16_384),
                delta_range=(0, 0),
                output_range=(128, 256),
                think_range=(1.0, 1.0),
            )
            t += rng.uniform(1.2, 2.4)
    else:
        raise ValueError(f"unknown scenario: {scenario.name}")

    reqs.sort(key=lambda r: (r.arrival_s, r.session_id, r.turn_index))
    return reqs


CONGESTED_TP2_OFFLOAD = HostOffloadConfig(
    enabled=True,
    d2h_bytes_per_sec=40.0 * MIB,  # Near unpressured CopyEngineGate (streak=64) / heavy churn
    max_pinned_copyout_fraction=0.05,
    fresh_first_copyout=True,
)
THROTTLED_TP2_OFFLOAD = HostOffloadConfig(
    enabled=True,
    d2h_bytes_per_sec=300.0 * MIB,
    fresh_first_copyout=True,
)
HOST_PRESSURED_OFFLOAD = HostOffloadConfig(
    enabled=True,
    ram_bytes=int(3.5 * GIB),
    d2h_bytes_per_sec=1024.0 * MIB,
    h2d_bytes_per_sec=16.0 * GIB,
    fresh_first_copyout=True,
)
NO_OFFLOAD = HostOffloadConfig(enabled=False)


SCENARIOS: list[Scenario] = [
    Scenario(
        name="ktsaou_mixed_attn",
        description="10 short multi-turn subagents + 5 long coding sessions (45-90s think), full-attn, 300 MiB/s D2H",
        geometry=FULL_ATTN_GEOMETRY,
        offload=THROTTLED_TP2_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
    Scenario(
        name="ktsaou_mixed_recurrent",
        description="10 short multi-turn subagents + 5 long coding sessions (45-90s think), hybrid recurrent, 300 MiB/s D2H",
        geometry=HYBRID_RECURRENT_GEOMETRY,
        offload=THROTTLED_TP2_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
    Scenario(
        name="ktsaou_congested_offload",
        description="Same mixed workload, full-attn, severely congested D2H (40 MiB/s, 5% pin cap -> copyout deferrals)",
        geometry=FULL_ATTN_GEOMETRY,
        offload=CONGESTED_TP2_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
    Scenario(
        name="ktsaou_no_offload",
        description="Same mixed workload, full-attn, VRAM only (no host offload)",
        geometry=FULL_ATTN_GEOMETRY,
        offload=NO_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
    Scenario(
        name="ktsaou_recurrent_no_offload",
        description="Same mixed workload, hybrid recurrent, VRAM only (no host offload)",
        geometry=HYBRID_RECURRENT_GEOMETRY,
        offload=NO_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
    Scenario(
        name="scan_resistance",
        description="5 active multi-turn sessions bombarded by 1-shot 16k-32k batch scans (VRAM only)",
        geometry=FULL_ATTN_GEOMETRY,
        offload=NO_OFFLOAD,
        duration_s=600.0,
        target_class="active_chat",
    ),
    Scenario(
        name="abandoned_giants",
        description="8 active 8k-24k multi-turn sessions + continuous 80k-115k dead single-turn giants (VRAM only)",
        geometry=FULL_ATTN_GEOMETRY,
        offload=NO_OFFLOAD,
        duration_s=600.0,
        target_class="active_chat",
    ),
    Scenario(
        name="turn1_giant_vs_subagents",
        description="Fresh turn-1 80k-105k coding sessions (40-60s think) vs 10 reused subagent lanes (VRAM only)",
        geometry=FULL_ATTN_GEOMETRY,
        offload=NO_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
    Scenario(
        name="uniform_chat",
        description="16 balanced multi-turn chat sessions (4k-20k tokens, VRAM only)",
        geometry=FULL_ATTN_GEOMETRY,
        offload=NO_OFFLOAD,
        duration_s=600.0,
        target_class="active_chat",
    ),
    Scenario(
        name="host_scan_vs_reused_coding",
        description="10 long coding sessions (28k-64k) in 3.5 GiB Host RAM vs one-shot 8k-16k batch scans",
        geometry=FULL_ATTN_GEOMETRY,
        offload=HOST_PRESSURED_OFFLOAD,
        duration_s=600.0,
        target_class="long_coding",
    ),
]
