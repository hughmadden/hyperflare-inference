# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Named elastic VMM regions preserve 2 MiB alignment, cursor progression, and export separation."""

import json
import sys
import types

import pytest

from ignition.preparation import core_storage, memory_inventory, runtime_core, tensor_metadata
from ignition.preparation.core_storage import CoreStorage


class _FakeCuda:
    def __init__(self):
        self.calls = []

    def call(self, name, *args):
        self.calls.append((name, args))


class _FakeDeviceRegion:
    def __init__(self, cuda, address, nbytes, device, *, gpudirect=False):
        self.cuda = cuda
        self.address = address
        self.nbytes = nbytes
        self.device = device
        self.gpudirect = gpudirect
        self.closed = False

    def close(self):
        self.closed = True


class _FakeDtype:
    def __init__(self, itemsize, name="uint8"):
        self.itemsize = itemsize
        self.name = name


class _FakeTensor:
    def __init__(self, address, shape, dtype, device, nbytes):
        self.address = address
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device
        self.nbytes = nbytes


def _make_storage(*, granularity=2 << 20, reservation_bytes=64 << 20):
    storage = object.__new__(CoreStorage)
    storage.DEVICE_BASE = 0x80000000000
    storage.RESERVATION_BYTES = reservation_bytes
    storage.device = 0
    storage.granularity = granularity
    storage.gpudirect = True
    storage.cuda = _FakeCuda()
    storage.host_regions = []
    storage.dynamic_regions = []
    storage.persistent_regions = []
    storage.elastic_regions = []
    storage._persistent_arena = None
    storage._persistent_closed = False
    storage._device_cursor = storage.DEVICE_BASE + reservation_bytes // 2
    storage._snapshot = lambda: {"mappings": {}}
    return storage


def _install_fake_torch_and_b12x(monkeypatch):
    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda kind, index=None: (kind, index)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    make_tensor = (
        lambda address, *, shape, dtype, device, nbytes: _FakeTensor(address, shape, dtype, device, nbytes)
    )
    seq_mod = types.ModuleType("b12x.sequence")
    seq_mod.tensor_from_pointer = make_tensor
    disk_table = types.ModuleType("b12x.sequence._shared.disk_table")
    disk_table._tensor_from_pointer = make_tensor
    for mod_name, mod_obj in (
        ("b12x", types.ModuleType("b12x")),
        ("b12x.sequence", seq_mod),
        ("b12x.sequence._shared", types.ModuleType("b12x.sequence._shared")),
        ("b12x.sequence._shared.disk_table", disk_table),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    monkeypatch.setattr(core_storage, "DeviceRegion", _FakeDeviceRegion)


def test_device_allocate_named_alignment_mappings_and_close(monkeypatch):
    _install_fake_torch_and_b12x(monkeypatch)
    storage = _make_storage(granularity=2 << 20, reservation_bytes=128 << 20)
    cursor0 = storage._device_cursor
    u8 = _FakeDtype(1, "uint8")

    # Non-multiple of 2 MiB raw size should round backing region up to 2 MiB while tensor keeps raw nbytes.
    raw_shape = (3, 1024, 1024)  # 3 MiB raw -> 4 MiB aligned VMM region
    t0 = storage.device_allocate_named("elastic-L3-w13", raw_shape, u8)
    assert t0.address == cursor0
    assert t0.shape == raw_shape
    assert t0.device == ("cuda", 0)
    assert t0.nbytes == 3 << 20
    assert len(storage.elastic_regions) == 1
    r0 = storage.elastic_regions[0]
    assert r0.name == "elastic-L3-w13"
    assert r0.address == cursor0
    assert r0.nbytes == 4 << 20
    assert r0.gpudirect is True
    assert storage._device_cursor == cursor0 + (4 << 20)

    # Second allocation starts at the advanced cursor.
    t1 = storage.device_allocate_named("elastic-L3-w2", (2, 1024, 1024), u8)
    assert t1.address == cursor0 + (4 << 20)
    assert storage.elastic_regions[1].name == "elastic-L3-w2"
    assert storage.elastic_regions[1].nbytes == 2 << 20
    assert storage._device_cursor == cursor0 + (6 << 20)

    # CoreStorage.mappings must NOT duplicate elastic_regions.
    assert storage.mappings == {}

    # CoreStorage.close() closes elastic regions cleanly and is idempotent.
    storage.close()
    assert r0.closed is True
    assert storage.elastic_regions[1].closed is True
    assert any(call[0] == "cuCtxSynchronize" for call in storage.cuda.calls)
    sync_count = sum(1 for call in storage.cuda.calls if call[0] == "cuCtxSynchronize")
    storage.close()
    assert sum(1 for call in storage.cuda.calls if call[0] == "cuCtxSynchronize") == sync_count


def test_device_allocate_named_validation_and_exhaustion(monkeypatch):
    _install_fake_torch_and_b12x(monkeypatch)
    storage = _make_storage(granularity=2 << 20, reservation_bytes=8 << 20)
    u8 = _FakeDtype(1, "uint8")

    with pytest.raises(ValueError, match="nonempty string"):
        storage.device_allocate_named("", (1024,), u8)
    with pytest.raises(ValueError, match="nonempty"):
        storage.device_allocate_named("elastic-L3-w13", (0, 1024), u8)

    storage.device_allocate_named("elastic-L3-w13", (2 << 20,), u8)
    with pytest.raises(ValueError, match="duplicate"):
        storage.device_allocate_named("elastic-L3-w13", (2 << 20,), u8)

    # Only 2 MiB remains before DEVICE_BASE + RESERVATION_BYTES.
    with pytest.raises(MemoryError, match="exhausted"):
        storage.device_allocate_named("elastic-L3-w2", (4 << 20,), u8)


def test_export_model_includes_elastic_regions_in_zero_ranges(monkeypatch, tmp_path):
    _install_fake_torch_and_b12x(monkeypatch)
    granularity = 2 << 20
    storage = _make_storage(granularity=granularity, reservation_bytes=128 << 20)
    u8 = _FakeDtype(1, "uint8")

    # Allocate two elastic regions: one with a 1 MiB VMM alignment tail (3 MiB raw -> 4 MiB backed)
    # and one exact 2 MiB region not listed in prepared.export_zero_ranges.
    t_w13 = storage.device_allocate_named("elastic-L3-w13", (3, 1024, 1024), u8)
    t_w2 = storage.device_allocate_named("elastic-L3-w2", (2, 1024, 1024), u8)
    r_w13, r_w2 = storage.elastic_regions
    assert (r_w13.address, r_w13.nbytes) == (t_w13.address, 4 << 20)
    assert (r_w2.address, r_w2.nbytes) == (t_w2.address, 2 << 20)

    fixed_addr = storage.DEVICE_BASE
    dyn_region = types.SimpleNamespace(
        name="kv-cache",
        address=storage.DEVICE_BASE + (16 << 20),
        nbytes=2 << 20,
        extent=16 << 20,
        group=0,
        unit_bytes=1_318_912,
        maximum=10,
    )
    storage.dynamic_regions.append(dyn_region)
    storage.rank = 0
    storage.world = 8
    storage.local_ranks = 8
    storage.integrated = False
    storage.peer_storage = None
    storage.transports = []
    storage.numeric_storage = object()
    storage.graph_pool = types.SimpleNamespace(
        snapshot=lambda *, include_traces=False: [{"address": fixed_addr + (4 << 20), "total_size": 2 << 20}]
    )
    storage._snapshot = lambda: {"mappings": {str(fixed_addr): 4 << 20}}
    storage.unused_ranges = lambda: [(fixed_addr + (1 << 20), fixed_addr + (2 << 20))]
    monkeypatch.setattr(CoreStorage, "error", property(lambda self: None))

    fixed_zero = (fixed_addr + 0x1000, 0x2000)
    dyn_zero = (dyn_region.address + 0x1000, 0x2000)
    elastic_raw_zero = (t_w13.address, t_w13.nbytes)

    prepared = types.SimpleNamespace(
        _consumed=False,
        export_zero_ranges=(fixed_zero, dyn_zero, elastic_raw_zero),
        buffers={},
        graphs={},
        export_events={},
        server_config={},
        core_data=None,
        rebuild_weights=None,
        export_manifest=lambda: {},
    )
    images = types.SimpleNamespace(allocations={}, native=object())

    captured = {}

    class _FakeNativeOutput:
        def __init__(self, allocations):
            self._allocations = allocations

        def summary(self):
            return json.dumps({
                "allocations": self._allocations,
                "module_globals": [],
                "external": [],
                "export_counts": {"kernels": 0, "modules": 0, "cubin_bytes": 0},
            })

    fake_heliopause = types.ModuleType("flare_heliopause")
    fake_heliopause.current_context = lambda: (0x1234, 0)
    fake_heliopause.export_synchronize = lambda ctx, owners: None

    def _fake_export_capture(request_json, owners, recorder):
        req = json.loads(request_json)
        captured["request"] = req
        return _FakeNativeOutput(req["allocations"])

    fake_heliopause.export_capture = _fake_export_capture
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)

    try:
        import ignition.preparation.rebuild_manifest  # noqa: F401
    except ImportError:
        fake_rebuild = types.ModuleType("ignition.preparation.rebuild_manifest")
        fake_rebuild.rebuild_weights_metadata = lambda value: None
        fake_rebuild.weight_payload_request = lambda value: None
        monkeypatch.setitem(sys.modules, "ignition.preparation.rebuild_manifest", fake_rebuild)

    def _fake_live_metadata(allocations, declared, buffers, *, zero_ranges=()):
        captured["live_metadata_allocations"] = list(allocations)
        captured["live_metadata_zero_ranges"] = list(zero_ranges)
        return [], {}

    monkeypatch.setattr(tensor_metadata, "live_metadata", _fake_live_metadata)
    monkeypatch.setattr(memory_inventory, "collect_inventory", lambda *args, **kwargs: {})

    core = runtime_core.export_model(prepared, images, storage, tmp_path / "core", options={})

    zero_ranges = [tuple(item) for item in captured["request"]["zero_ranges"]]
    assert zero_ranges == captured["live_metadata_zero_ranges"]
    # Normal fixed zero ranges are kept; dynamic zero ranges remain excluded.
    assert fixed_zero in zero_ranges
    assert dyn_zero not in zero_ranges
    # Elastic entries from prepared.export_zero_ranges are retained AND every elastic VMM region
    # (including any 2 MiB alignment tail) is explicitly included so initial-state excludes all bytes.
    assert elastic_raw_zero in zero_ranges
    assert (r_w13.address, r_w13.nbytes) in zero_ranges
    assert (r_w2.address, r_w2.nbytes) in zero_ranges
    assert (fixed_addr + (4 << 20), 2 << 20) in zero_ranges
    assert (fixed_addr + (1 << 20), 1 << 20) in zero_ranges

    # Named elastic allocations remain intact with initialize="zero" and preserve_address=True.
    allocs_by_name = {a["name"]: a for a in captured["request"]["allocations"]}
    for region in (r_w13, r_w2):
        alloc = allocs_by_name[region.name]
        assert alloc["address"] == region.address
        assert alloc["nbytes"] == region.nbytes
        assert alloc["alignment"] == granularity
        assert alloc["initialize"] == "zero"
        assert alloc["preserve_address"] is True
        assert alloc["memory"] == "device"
        assert alloc["sizing"] is None
    assert {a.name for a in core.allocations} >= {"elastic-L3-w13", "elastic-L3-w2"}

    # Verify live_metadata's exclusion bounds are identical with elastic ranges in zero_ranges
    # (elastic allocations already have initialize="zero") and memory_inventory still attributes
    # elastic backing exclusively to "Elastic expert cache" (priority 110 > Disposable priority 10).
    alloc_objs = captured["live_metadata_allocations"]
    non_zero_spans = tensor_metadata.merge_ranges(
        (a.address, a.address + a.nbytes) for a in alloc_objs if a.initialize != "zero"
    )
    zero_alloc_spans = [(a.address, a.address + a.nbytes) for a in alloc_objs if a.initialize == "zero"]
    bounds_without_elastic_zr = tensor_metadata.subtract_ranges(
        non_zero_spans,
        tensor_metadata.merge_ranges(
            zero_alloc_spans
            + [(addr, addr + sz) for addr, sz in zero_ranges if addr not in (r_w13.address, r_w2.address)]
        ),
    )
    bounds_with_elastic_zr = tensor_metadata.subtract_ranges(
        non_zero_spans,
        tensor_metadata.merge_ranges(zero_alloc_spans + [(addr, addr + sz) for addr, sz in zero_ranges]),
    )
    assert bounds_with_elastic_zr == bounds_without_elastic_zr

    claims = [
        memory_inventory.Claim(t_w13.address, t_w13.address + t_w13.nbytes, "Disposable storage", "export_zero_ranges", priority=10),
        memory_inventory.Claim(r_w13.address, r_w13.address + r_w13.nbytes, "Elastic expert cache", r_w13.name, priority=110),
        memory_inventory.Claim(r_w2.address, r_w2.address + r_w2.nbytes, "Elastic expert cache", r_w2.name, priority=110),
    ]
    rows = memory_inventory.attribute(
        [(r_w13.address, r_w13.address + r_w13.nbytes), (r_w2.address, r_w2.address + r_w2.nbytes)],
        claims,
    )
    assert rows == [
        {"category": "Elastic expert cache", "owner": "elastic-L3-w13", "source": "", "nbytes": r_w13.nbytes},
        {"category": "Elastic expert cache", "owner": "elastic-L3-w2", "source": "", "nbytes": r_w2.nbytes},
    ]
