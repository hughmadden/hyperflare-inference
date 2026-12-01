# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Chunked mapped-host weight arenas preserve UVA views, THP alignment, and export ranges."""

import os

import pytest

torch = pytest.importorskip("torch")

from ignition.preparation.packed_host_weights import (
    DEFAULT_ALIGNMENT, DEFAULT_CHUNK_BYTES, PackedHostWeights, THP_BYTES,
)
from ignition.preparation.provenance import lookup, record_sources
from ignition.preparation.tensor_metadata import NumericStorage


class _FakeHostRegion:
    """CPU-backed stand-in for `HostRegion` with identical host/device view pointers."""

    def __init__(self, address, extent):
        # Allocate a 256B-aligned slice inside a CPU tensor so data_ptr alignment tests stay exact.
        self._raw = torch.zeros(extent + 4096, dtype=torch.uint8)
        lead = (-self._raw.data_ptr()) % 4096
        view = self._raw[lead:lead + extent]
        self.address = view.data_ptr()
        self.virtual_address = address
        self.extent = extent
        self.nbytes = extent
        self.closed = False
        self.host_view = view
        self.device_view = view


class _FakeCoreStorage:
    HOST_BASE = 0xc0000000000
    HOST_RESERVATION_BYTES = 1 << 40

    def __init__(self, *, device=0, initial_cursor_offset=0, fail_on_call=None):
        self.device = device
        self._host_cursor = self.HOST_BASE + initial_cursor_offset
        self.host_regions = []
        self._weight_arenas = []
        self.numeric_storage = NumericStorage()
        self.allocated_names = []
        self.fail_on_call = fail_on_call

    def host_allocate(self, name, shape, dtype):
        if self.fail_on_call is not None and len(self.allocated_names) == self.fail_on_call:
            raise MemoryError("simulated host allocation failure")
        extent = 1
        for dim in shape:
            extent *= dim
        extent *= dtype.itemsize
        if self._host_cursor + extent > self.HOST_BASE + self.HOST_RESERVATION_BYTES:
            raise MemoryError("native core host-address range exhausted")
        region = _FakeHostRegion(self._host_cursor, extent)
        self._host_cursor += region.extent
        self.host_regions.append(region)
        self.allocated_names.append(name)
        return region


def test_chunk_allocation_thp_cursor_alignment_and_numeric_recording():
    # Start with a 4 KiB-misaligned cursor as if a small host region was allocated earlier.
    storage = _FakeCoreStorage(initial_cursor_offset=4096)
    arena = PackedHostWeights(storage, chunk_bytes=2 * THP_BYTES)
    assert arena in storage._weight_arenas
    assert DEFAULT_CHUNK_BYTES == 2 << 30
    assert DEFAULT_ALIGNMENT == 256

    host_a, dev_a = arena.allocate((16, 32), torch.int32)
    assert host_a.data_ptr() == dev_a.data_ptr()
    assert host_a.data_ptr() % 256 == 0
    assert len(arena.regions) == 1
    assert arena.regions[0].virtual_address % THP_BYTES == 0
    assert arena.regions[0].extent == 2 * THP_BYTES
    assert storage.allocated_names == ["host-weights-0"]

    # Writes through one view are immediately visible through its twin view.
    host_a.fill_(0x1234567)
    assert torch.equal(dev_a, host_a)

    # Custom 4 KiB alignment records the alignment hole cleanly.
    host_b, dev_b = arena.allocate((32, 64), torch.bfloat16, alignment=4096)
    assert host_b.data_ptr() == dev_b.data_ptr()
    assert host_b.data_ptr() % 4096 == 0
    assert host_b.data_ptr() - host_a.data_ptr() == 4096

    # Oversized tensor (> chunk_bytes) gets one 2 MiB-aligned chunk of its own.
    big_elements = (2 * THP_BYTES + 4096) // 4
    host_big, dev_big = arena.allocate((big_elements,), torch.int32)
    assert len(arena.regions) == 2
    assert arena.regions[1].extent == 3 * THP_BYTES
    assert arena.regions[1].virtual_address % THP_BYTES == 0
    assert host_big.data_ptr() == dev_big.data_ptr()

    # Subsequent small tensor fits inside chunk 0 via first-fit (no 3rd VMA created).
    host_c, dev_c = arena.allocate((64,), torch.uint8)
    assert len(arena.regions) == 2
    assert arena.regions[0].address <= host_c.data_ptr() < arena.regions[0].address + arena.regions[0].extent

    # Every chunk's full byte range is recorded in numeric_storage.
    recorded = storage.numeric_storage.ranges()
    for region in arena.regions:
        assert any(start <= region.address and end >= region.address + region.nbytes
                   for start, end in recorded)


def test_tensor_packing_preserves_raw_bits_strides_memo_and_provenance():
    storage = _FakeCoreStorage()
    arena = PackedHostWeights(storage, chunk_bytes=THP_BYTES)

    raw = torch.randint(0, 256, (19, 32 * 4), dtype=torch.uint8)
    source = raw.view(torch.float32)[3:].transpose(0, 1)
    expected = source.contiguous().view(torch.uint8).clone()
    record_sources(source, [dict(tensor="layers.3.moe.w1", ranges=((0, 32), (0, 16)))],
                   packing="nvfp4-packed", statistics_domain="checkpoint")
    origin = lookup(source)

    host_view, dev_view = arena.tensor(source)
    assert host_view.data_ptr() == dev_view.data_ptr()
    assert host_view.data_ptr() % 256 == 0
    assert (host_view.shape, host_view.stride()) == (source.shape, source.stride())
    assert (dev_view.shape, dev_view.stride()) == (source.shape, source.stride())
    assert torch.equal(dev_view.contiguous().view(torch.uint8), expected)
    assert lookup(dev_view) == origin
    assert lookup(host_view) == origin

    # Repeated packing of source or either returned view returns the exact same pair.
    assert arena.tensor(source) == (host_view, dev_view)
    assert arena.tensor(host_view) == (host_view, dev_view)
    assert arena.tensor(dev_view) == (host_view, dev_view)

    # Non-dense or grad-requiring or empty tensors are rejected.
    with pytest.raises(ValueError, match="nonoverlapping dense"):
        arena.tensor(source[:, ::2])
    with pytest.raises(ValueError, match="nonoverlapping dense"):
        arena.tensor(torch.ones((1, 4)).expand(4, 4))
    with pytest.raises(ValueError, match="inference tensors"):
        arena.tensor(torch.zeros((4, 4), requires_grad=True))
    with pytest.raises(ValueError, match="nonempty"):
        arena.tensor(torch.empty((0, 4), dtype=torch.float32))


def test_freeze_and_inactive_ranges_exclude_only_holes_and_tails():
    storage = _FakeCoreStorage()
    arena = PackedHostWeights(storage, chunk_bytes=THP_BYTES, alignment=256)

    _, dev_a = arena.allocate((17,), torch.uint8)   # 17 bytes -> 239-byte alignment hole before next
    _, dev_b = arena.allocate((128,), torch.int32)  # 512 bytes starting at offset 256
    assert arena.inactive_ranges() == []

    arena.freeze()
    inactive = arena.inactive_ranges()
    region = arena.regions[0]
    assert inactive == [
        (region.address + 17, region.address + 256),
        (region.address + 256 + 512, region.address + region.extent),
    ]
    for live in (dev_a, dev_b):
        start, end = live.data_ptr(), live.data_ptr() + live.nbytes
        assert not any(left < end and start < right for left, right in inactive)

    with pytest.raises(RuntimeError, match="frozen"):
        arena.allocate((4,), torch.uint8)
    with pytest.raises(RuntimeError, match="frozen"):
        arena.tensor(torch.zeros((4,), dtype=torch.uint8))


def test_validation_and_cursor_rollback_on_failure():
    storage = _FakeCoreStorage(initial_cursor_offset=4096, fail_on_call=0)
    with pytest.raises(ValueError, match="multiples"):
        PackedHostWeights(storage, chunk_bytes=1 << 20)
    with pytest.raises(ValueError, match="power of two"):
        PackedHostWeights(storage, chunk_bytes=THP_BYTES, alignment=300)
    with pytest.raises(ValueError, match="exceed"):
        PackedHostWeights(storage, chunk_bytes=THP_BYTES, alignment=4 << 20)

    arena = PackedHostWeights(storage, chunk_bytes=THP_BYTES)
    with pytest.raises(MemoryError, match="simulated"):
        arena.allocate((64,), torch.int32)
    assert storage._host_cursor == storage.HOST_BASE + 4096
    assert arena.regions == []


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available(),
    reason="requires an assigned CUDA GPU",
)
@torch.no_grad()
def test_packed_host_weights_with_real_core_storage_cuda():
    from ignition.preparation.core_storage import CoreStorage

    with CoreStorage(device=0) as storage:
        arena = PackedHostWeights(storage, chunk_bytes=2 * THP_BYTES)
        src = torch.randint(-1000, 1000, (8, 256), device="cuda:0", dtype=torch.int32)
        host_view, dev_view = arena.tensor(src)
        torch.cuda.synchronize()
        assert host_view.device.type == "cpu"
        assert dev_view.device == torch.device("cuda", 0)
        assert host_view.data_ptr() == dev_view.data_ptr()
        assert host_view.data_ptr() % THP_BYTES == 0
        assert torch.equal(host_view, src.cpu())

        # Verify CPU writes propagate through UVA to the CUDA view.
        host_view.fill_(42)
        assert torch.equal(dev_view.cpu(), torch.full((8, 256), 42, dtype=torch.int32))

        arena.freeze()
        excluded = storage.unused_ranges()
        live_start, live_end = dev_view.data_ptr(), dev_view.data_ptr() + dev_view.nbytes
        assert any(left == live_end and right > left for left, right in excluded)
        assert not any(left < live_end and live_start < right for left, right in excluded)
