# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify native Rust RoCE proxy ABI-15 contract and Ignition RoCE runtime wiring."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_vendored_c_roce_proxy_is_removed_in_favor_of_native_rust():
    assert not (ROOT / "helios" / "native" / "roce_proxy.c").exists()
    assert not (ROOT / "helios" / "native" / "roce_proxy_dlopen.c").exists()
    assert (ROOT / "helios" / "src" / "execution" / "roce_proxy" / "engine.rs").is_file()


def test_native_rust_roce_proxy_abi_and_layout_match_ignition_roce():
    import flare_heliopause
    from ignition.components.roce._proxy import ABI_VERSION, Layout, load

    assert int(flare_heliopause.roce_abi_version()) == ABI_VERSION == 15
    assert int(flare_heliopause.roce_blob_bytes()) == 1176
    assert load().roce_abi_version() == 15
    assert load().roce_blob_bytes() == 1176

    for world, slot_bytes, pipe_bytes, varlen_bytes in (
        (2, 4096, 0, 0),
        (4, 4096, 4096, 4096),
        (8, 2 << 20, 8 << 20, 1 << 20),
        (16, 2 << 20, 16 << 20, 0),
    ):
        raw = flare_heliopause.roce_layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        layout = Layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        assert len(raw) == 17
        assert layout.recv_off == raw[0] == 0
        assert layout.flag_off == raw[1]
        assert layout.send_off == raw[2]
        assert layout.ctrl_off == raw[3]
        assert layout.total_bytes == raw[4]
        assert layout.flag_stride == raw[5] == 128
        assert layout.slots == raw[6] == 2
        assert layout.pipe_send_off == raw[7] == layout.ctrl_off + 8192
        assert layout.pipe_recv_off == raw[8]
        assert layout.pipe_flag_off == raw[9]
        assert layout.shard_cap == raw[10]
        assert layout.max_chunks == raw[11] == 64
        assert layout.pipe_bytes == raw[12] == pipe_bytes
        assert layout.varlen_recv_off == raw[13]
        assert layout.varlen_flag_off == raw[14]
        assert layout.varlen_bytes == raw[15] == varlen_bytes
        assert layout.varlen_max_chunks == raw[16] == 512

    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(1, 4096)
    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(4, 4097)


def test_create_roce_runtime_forwards_per_hca_gids_and_rejects_silent_mixed_fallback(
    monkeypatch,
):
    from ignition.preparation import collectives

    recorded = {}

    class _AllReduceWithGids:
        def __init__(self, *, hca_names=None, gid_indices=None, gid_index=None, **kwargs):
            recorded["hca_names"] = hca_names
            recorded["gid_indices"] = gid_indices
            recorded["gid_index"] = gid_index

    class _AllReduceLegacy:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded["legacy_gid_index"] = gid_index

    from ignition.components import roce as roce_pkg

    fake_heliopause = SimpleNamespace(
        roce_devices=lambda: [("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        roce_gid_index=lambda: 3,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceWithGids)

    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["hca_names"] == ["roceP2p1s0f0", "rocep1s0f0"]
    assert recorded["gid_indices"] == [3, 5]
    assert recorded["gid_index"] is None

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceLegacy)
    with pytest.raises(RuntimeError, match="distinct GID indices"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
        )

    fake_heliopause.roce_devices = lambda: [("roce0", 3), ("roce1", 3)]
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 3

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 5))
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 5


def test_create_roce_runtime_opens_the_devices_the_host_configuration_selects(monkeypatch):
    from ignition.cli import environment
    from ignition.components import roce as roce_pkg
    from ignition.preparation import collectives

    recorded = {}
    requests = []

    class _AllReduce:
        def __init__(self, *, hca_names=None, gid_indices=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_indices=gid_indices, traffic_class=traffic_class)

    def roce_devices(devices=None):
        requests.append(devices)
        every = [("roceP2p1s0f0", 3), ("roceP2p1s0f1", 3), ("rocep1s0f1", 3)]
        return [device for device in every if devices is None or device[0] in devices]

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_devices=roce_devices))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)
    capacities = dict(group=None, device="cpu", max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128)

    monkeypatch.setattr(environment, "_roce_devices", ())
    monkeypatch.setattr(environment, "_roce_traffic_class", 0)
    collectives.create_roce_runtime(**capacities)
    assert requests == [None]
    assert recorded == {
        "hca_names": ["roceP2p1s0f0", "roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3, 3],
        "traffic_class": 0,
    }

    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(environment, "_roce_traffic_class", 106)
    collectives.create_roce_runtime(**capacities)
    assert requests[-1] == ["rocep1s0f1", "roceP2p1s0f1"]
    assert recorded == {
        "hca_names": ["roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3],
        "traffic_class": 106,
    }

    # An AllReduce without per-HCA GIDs still opens only the selected devices...
    class _AllReduceSingleGid:
        def __init__(self, *, hca_names=None, gid_index=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_index=gid_index, traffic_class=traffic_class)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceSingleGid)
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"hca_names": ["roceP2p1s0f1", "rocep1s0f1"], "gid_index": 3, "traffic_class": 106}

    # ...and one that cannot name devices refuses a selection rather than open every device.
    class _AllReduceAnyDevice:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded.clear()
            recorded.update(gid_index=gid_index)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceAnyDevice)
    with pytest.raises(RuntimeError, match=r"\[roce\] devices requires a RoCE AllReduce"):
        collectives.create_roce_runtime(**capacities)
    monkeypatch.setattr(environment, "_roce_devices", ())
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"gid_index": 3}
    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)

    # A Heliopause build that cannot select devices must not open every device instead.
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 3))
    with pytest.raises(RuntimeError, match=r"\[roce\] devices"):
        collectives.create_roce_runtime(**capacities)


def test_roce_components_do_not_read_ambient_env_switches(monkeypatch):
    from ignition.components.roce import _proxy, roce_oneshot

    for var in (
        "B12X_ROCE_TRAFFIC_CLASS",
        "NCCL_IB_TC",
        "B12X_ROCE_GID_INDEX",
        "NCCL_IB_GID_INDEX",
        "B12X_ROCE_HCA",
        "NCCL_IB_HCA",
        "B12X_ROCE_SPIN_LIMIT",
        "B12X_ROCE_LANES",
        "B12X_ROCE_RELAY",
    ):
        monkeypatch.setenv(var, "not-valid-999")

    assert _proxy._validate_traffic_class(0) == 0
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(256)
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(True)
    # _resolve_hcas_and_gids must use explicit arguments only and ignore ambient env vars.
    hcas, gids = roce_oneshot._resolve_hcas_and_gids(
        hca_names=("mlx5_0", "mlx5_1"),
        gid_indices=(3, 5),
    )
    assert hcas == ("mlx5_0", "mlx5_1")
    assert gids == (3, 5)


def test_proxy_reports_runtime_error_when_heliopause_lacks_roce_proxy(monkeypatch):
    from ignition.components.roce import _proxy

    fake_heliopause = SimpleNamespace(
        roce_abi_version=lambda: _proxy.ABI_VERSION,
        roce_blob_bytes=lambda: 1176,
    )
    monkeypatch.setattr(_proxy, "flare_heliopause", fake_heliopause)
    with pytest.raises(RuntimeError, match="RoceProxy"):
        _proxy.Proxy(
            world_size=2,
            rank=0,
            hca_names=("mlx5_0",),
            gid_index=3,
            region_ptr=0x1000,
            region_bytes=4096,
            slot_bytes=4096,
        )


def test_closed_ring_roce_thresholds_and_fused_addend_2d_gather_dispatch(monkeypatch):
    import contextlib
    import inspect
    import threading
    import torch
    from ignition.components.roce import _ring_scatter_gather_cute as rsg
    from ignition.components.roce.roce_oneshot import (
        DEFAULT_RING_AG_MIN_BYTES,
        DEFAULT_RING_CHUNK_BYTES,
        DEFAULT_RING_RS_MIN_BYTES,
        PACK_BYTES,
        RoceOneshotAllReduce,
        default_pipe_threshold,
    )

    assert RoceOneshotAllReduce.supports_ring_rs_addend is True
    assert DEFAULT_RING_CHUNK_BYTES == 128 << 10
    assert default_pipe_threshold(2) == 2 << 20
    assert default_pipe_threshold(3) == 1 << 20
    assert default_pipe_threshold(4) == 256 << 10
    assert default_pipe_threshold(4, ring=True) == 1 << 20
    assert default_pipe_threshold(4, ring_open=True) == 256 << 10
    assert default_pipe_threshold(8) == 1 << 20

    sig = inspect.signature(rsg._RoceRingScatterGatherLaunch.__call__)
    assert "col_row_packs" in sig.parameters
    assert "addend_base" in sig.parameters

    # Verify closed-ring _run_prepared_sharded and _launch_twoshot forward col_row_packs
    # and addend directly into ring_ag / ring_rs / ring_rsag without eager inp + addend.
    rt = object.__new__(RoceOneshotAllReduce)
    rt.world_size = 4
    rt.rank = 0
    rt.device = torch.device("cpu")
    rt._lock = threading.Lock()
    rt.ring = True
    rt.ring_open = False
    rt.ring_rs_ag = True
    rt.ring_rsag_allreduce = True
    rt.pipe_bytes = 64 << 20
    rt.max_size = 2 << 20
    rt._slot_bytes = 2 << 20
    rt._ring_rs_min_bytes = DEFAULT_RING_RS_MIN_BYTES
    rt._ring_ag_min_bytes = DEFAULT_RING_AG_MIN_BYTES
    rt._ring_chunk_packs = DEFAULT_RING_CHUNK_BYTES // PACK_BYTES
    rt.check_health = lambda: None
    rt._mark_stream = lambda capturing: None

    ring_rs_sentinel = object()
    ring_ag_sentinel = object()
    ring_rsag_sentinel = object()
    sg_ag_sentinel = object()
    sg_rs_sentinel = object()
    twoshot_sentinel = object()
    prepared = SimpleNamespace(
        ring_sg_launchers={
            ("ring_rs", torch.bfloat16): ring_rs_sentinel,
            ("ring_ag", torch.bfloat16): ring_ag_sentinel,
            ("ring_rsag", torch.bfloat16): ring_rsag_sentinel,
        },
        scatter_gather_launchers={
            ("gather_shards", torch.bfloat16): sg_ag_sentinel,
            ("reduce_scatter", torch.bfloat16): sg_rs_sentinel,
        },
        twoshot_launchers={torch.bfloat16: twoshot_sentinel},
    )

    calls = []

    def record_launch(launcher, inp, out, nbytes, capturing, **kwargs):
        calls.append((launcher, inp, out, nbytes, kwargs))

    rt._launch_pipelined = record_launch
    monkeypatch.setattr(torch.cuda, "device", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    # 1. 2D column-sharded gather_shards dispatches to ring_ag with col_row_packs > 0.
    shard_2d = torch.empty((64, 512), dtype=torch.bfloat16)  # 64 KiB shard -> 256 KiB gathered
    out_2d = torch.empty((64, 2048), dtype=torch.bfloat16)
    rt._run_prepared_sharded(
        "gather_shards",
        shard_2d,
        (256, 512),
        256 << 10,
        prepared=prepared,
        out=out_2d,
        stream=None,
        col_row_bytes=1024,
    )
    assert calls[-1] == (
        ring_ag_sentinel,
        shard_2d,
        out_2d,
        256 << 10,
        {"col_row_packs": 64, "ring_bidir": True},
    )

    # 2. Closed-ring reduce_scatter >= 4 MiB forwards addend in-kernel (inp stays untouched),
    # while below threshold falls back to scatter_gather with addend forwarded.
    rs_in = torch.ones((512, 4096), dtype=torch.bfloat16)  # 4 MiB
    rs_add = torch.ones_like(rs_in)
    rs_out = torch.empty((128, 4096), dtype=torch.bfloat16)
    rt._run_prepared_sharded(
        "reduce_scatter",
        rs_in,
        (128, 4096),
        4 << 20,
        prepared=prepared,
        out=rs_out,
        addend=rs_add,
        stream=None,
    )
    assert calls[-1][0] is ring_rs_sentinel
    assert calls[-1][1] is rs_in
    assert calls[-1][4] == {"col_row_packs": 0, "addend": rs_add, "ring_bidir": True}

    rt._run_prepared_sharded(
        "reduce_scatter",
        rs_in,
        (128, 4096),
        2 << 20,
        prepared=prepared,
        out=rs_out,
        addend=rs_add,
        stream=None,
    )
    assert calls[-1][0] is sg_rs_sentinel
    assert calls[-1][1] is rs_in
    assert calls[-1][4] == {"col_row_packs": 0, "addend": rs_add}

    # 3. Closed-ring ring_rsag all-reduce forwards addend in-kernel (inp stays untouched),
    # while below threshold falls back to twoshot.
    ar_in = torch.ones((1024, 4096), dtype=torch.bfloat16)  # 8 MiB
    ar_add = torch.ones_like(ar_in)
    ar_out = torch.empty_like(ar_in)
    rt._launch_twoshot(ar_in, ar_out, 8 << 20, prepared, False, addend=ar_add)
    assert calls[-1][0] is ring_rsag_sentinel
    assert calls[-1][1] is ar_in
    assert calls[-1][4] == {"addend": ar_add, "ring_bidir": True}

    rt._launch_twoshot(ar_in, ar_out, 2 << 20, prepared, False, addend=ar_add)
    assert calls[-1][0] is twoshot_sentinel
    assert calls[-1][1] is ar_in
    assert calls[-1][4] == {"addend": ar_add}


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires explicit CUDA test opt-in",
)
@pytest.mark.parametrize("dtype_name", ["bfloat16", "float16", "float32"])
def test_closed_ring_kernels_2d_gather_and_fused_addend_cuda(dtype_name):
    import torch
    from ignition.components.roce import _ring_scatter_gather_cute as rsg
    from ignition.components.roce._proxy import Layout

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")

    gpu = torch.device("cuda:0")
    dtype = getattr(torch, dtype_name)
    world = 4
    rank = 0

    def run_case(mode, nbytes, *, col_row_bytes=0, use_addend=False, epoch=0xFFFF_FFFF):
        layout = Layout(world, 4096, max(nbytes, 65536), 0)
        max_chunks = layout.max_chunks
        region = torch.zeros(layout.total_bytes, dtype=torch.uint8, device=gpu)
        counters = torch.zeros(32 + 4 * (2 * max_chunks + 4), dtype=torch.uint8, device=gpu)
        counters[:8].view(torch.uint64)[0] = epoch
        ctrl = region[layout.ctrl_off : layout.ctrl_off + 8192]
        seq = epoch + 1
        ctrl[128:136].view(torch.uint64)[0] = seq

        elem_bytes = torch.empty((), dtype=dtype).element_size()
        elems = nbytes // elem_bytes
        shard = elems // world
        half = shard // 2
        half_cap = layout.shard_cap // 2
        size_packs = nbytes // 16
        half_shard_packs = size_packs // (2 * world)
        chunk_packs = max(1, half_shard_packs // 4)
        chunks = (half_shard_packs + chunk_packs - 1) // chunk_packs

        sources = [
            ((torch.arange(elems, device=gpu, dtype=torch.int64) % 13) + r * 3 + 1).to(dtype)
            for r in range(world)
        ]
        addend = (
            ((torch.arange(elems, device=gpu, dtype=torch.int64) % 7) + 2).to(dtype)
            if use_addend
            else None
        )
        eff0 = (sources[0].float() + addend.float()).to(dtype) if use_addend else sources[0]
        eff_sources = [eff0, *sources[1:]]
        summed = torch.stack(eff_sources).float().sum(0).to(dtype)

        def put(offset, tensor):
            raw = tensor.contiguous().view(torch.uint8)
            region[offset : offset + raw.numel()].copy_(raw)

        for direction in range(2):
            for step in range(world - 1):
                shard_rank = ((-2 - step) if direction == 0 else (2 + step)) % world
                start = shard_rank * shard + direction * half
                ranks = [((-j) if direction == 0 else j) % world for j in range(1, step + 2)]
                partial = (
                    torch.stack([eff_sources[r][start : start + half] for r in ranks])
                    .float()
                    .sum(0)
                    .to(dtype)
                )
                put(layout.pipe_recv_off + (direction * (world - 1) + step) * half_cap, partial)

                gather_rank = ((-1 - step) if direction == 0 else (1 + step)) % world
                start = gather_rank * shard + direction * half
                gathered = sources[gather_rank] if mode == "ring_ag" else summed
                put(
                    layout.pipe_recv_off + ((2 + direction) * (world - 1) + step) * half_cap,
                    gathered[start : start + half],
                )

        for row in range(2 * world):
            for ch in range(chunks * (world - 1)):
                for rail in range(2):
                    off = layout.pipe_flag_off + ((row * max_chunks + ch) * 2 + rail) * 128
                    region[off : off + 8].view(torch.uint64)[0] = seq

        if mode == "ring_ag":
            inp = sources[0][:shard].contiguous()
            flat_ref = torch.cat([sources[r][r * shard : (r + 1) * shard] for r in range(world)])
            if col_row_bytes > 0:
                col_elems = col_row_bytes // elem_bytes
                rows = shard // col_elems
                ref = flat_ref.view(world, rows, col_elems).transpose(0, 1).contiguous().view(-1)
            else:
                ref = flat_ref
        elif mode == "ring_rs":
            inp = sources[0].contiguous()
            ref = summed[:shard]
        else:
            inp = sources[0].contiguous()
            ref = summed

        out = torch.full_like(ref, -99)
        fn = rsg.get_launcher(mode, dtype, world, rank, 128, 128, 2, max_chunks, 0)
        base = region.data_ptr()
        cbase = counters.data_ptr()
        fn(
            inp.data_ptr(),
            out.data_ptr(),
            size_packs,
            nbytes,
            chunk_packs,
            chunks,
            base + layout.pipe_send_off,
            base + layout.pipe_recv_off,
            base + layout.pipe_flag_off,
            layout.shard_cap,
            base + layout.ctrl_off,
            cbase,
            cbase + 32,
            cbase + 8,
            1_000_000,
            4,
            col_row_bytes // 16,
            addend.data_ptr() if use_addend else 0,
        )
        torch.cuda.synchronize(gpu)
        assert counters[:16].view(torch.uint64).cpu().tolist() == [seq, 0]
        assert torch.equal(out, ref)

        if use_addend and mode in ("ring_rs", "ring_rsag"):
            half_p_bytes = (size_packs // 2) * 16
            half_shard_bytes = half * elem_bytes
            cw_sh0, ccw_sh0 = 3, 1
            sent_cw0 = region[
                layout.pipe_send_off + cw_sh0 * half_shard_bytes : layout.pipe_send_off
                + (cw_sh0 + 1) * half_shard_bytes
            ].view(dtype)
            sent_ccw0 = region[
                layout.pipe_send_off
                + half_p_bytes
                + ccw_sh0 * half_shard_bytes : layout.pipe_send_off
                + half_p_bytes
                + (ccw_sh0 + 1) * half_shard_bytes
            ].view(dtype)
            assert torch.equal(sent_cw0, eff0[cw_sh0 * shard : cw_sh0 * shard + half])
            assert torch.equal(sent_ccw0, eff0[ccw_sh0 * shard + half : (ccw_sh0 + 1) * shard])

            cw_sh1, ccw_sh1 = 2, 2
            sent_cw1 = region[
                layout.pipe_send_off + cw_sh1 * half_shard_bytes : layout.pipe_send_off
                + (cw_sh1 + 1) * half_shard_bytes
            ].view(dtype)
            sent_ccw1 = region[
                layout.pipe_send_off
                + half_p_bytes
                + ccw_sh1 * half_shard_bytes : layout.pipe_send_off
                + half_p_bytes
                + (ccw_sh1 + 1) * half_shard_bytes
            ].view(dtype)
            exp_cw1 = (
                eff0[cw_sh1 * shard : cw_sh1 * shard + half].float()
                + eff_sources[3][cw_sh1 * shard : cw_sh1 * shard + half].float()
            ).to(dtype)
            exp_ccw1 = (
                eff0[ccw_sh1 * shard + half : (ccw_sh1 + 1) * shard].float()
                + eff_sources[1][ccw_sh1 * shard + half : (ccw_sh1 + 1) * shard].float()
            ).to(dtype)
            assert torch.equal(sent_cw1, exp_cw1)
            assert torch.equal(sent_ccw1, exp_ccw1)

    run_case("ring_ag", 65536, col_row_bytes=0)
    run_case("ring_ag", 65536, col_row_bytes=128)
    run_case("ring_ag", 262144, col_row_bytes=512)
    run_case("ring_rs", 65536, use_addend=False)
    run_case("ring_rs", 65536, use_addend=True)
    run_case("ring_rs", 262144, use_addend=True)
    run_case("ring_rsag", 65536, use_addend=False)
    run_case("ring_rsag", 65536, use_addend=True)
    run_case("ring_rsag", 262144, use_addend=True)
