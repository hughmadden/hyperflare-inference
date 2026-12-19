# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Campaign regression tests for non-VMM CoreStorage host-region guard pages (T014)."""

import mmap

import pytest
import torch

from ignition.preparation.core_storage import CoreStorage


def _storage_stub(*, host_vmm, reservation_bytes=1 << 30):
    storage = CoreStorage.__new__(CoreStorage)
    storage.cuda = None
    storage.device = 0
    storage.integrated = False
    storage._host_vmm = host_vmm
    storage._host_reserved = host_vmm
    storage._host_error = None
    storage.HOST_BASE = 0x0C00_0000_0000
    storage.HOST_RESERVATION_BYTES = reservation_bytes
    storage._host_cursor = storage.HOST_BASE
    storage.host_regions = []
    return storage


def test_t014_non_vmm_host_regions_are_separated_by_guard_page(monkeypatch):
    from ignition.preparation import core_storage

    class FakeRegion:
        def __init__(self, cuda, address, extent, shape, dtype, device, **kwargs):
            self.address = address
            self.extent = extent
            self.closed = False

        def close(self):
            self.closed = True

    monkeypatch.setattr(core_storage, "HostRegion", FakeRegion)
    monkeypatch.setattr(
        core_storage,
        "HostVmmRegion",
        lambda *a, **k: FakeRegion(*a, **k),
    )

    # Non-VMM mode (mmap + cuMemHostRegister_v2) must leave one unmapped guard page
    # between consecutive page-exact host registrations so export zero-range merging
    # cannot issue a single memset spanning two distinct registrations.
    storage = _storage_stub(host_vmm=False)
    r1 = storage.host_allocate("request_histogram", (mmap.PAGESIZE // 4,), torch.int32)
    r2 = storage.host_allocate("grammar_proposal_mailbox", (64,), torch.int64)
    assert r1.address == storage.HOST_BASE
    assert r1.extent == mmap.PAGESIZE
    assert r1.address % mmap.PAGESIZE == 0
    assert r2.address % mmap.PAGESIZE == 0
    assert r2.address >= r1.address + r1.extent + mmap.PAGESIZE
    assert r1.address + r1.extent < r2.address
    assert storage._host_cursor == r2.address + r2.extent + mmap.PAGESIZE

    # An allocation ending exactly at the reservation limit succeeds; a subsequent
    # allocation fails with MemoryError without mutating cursor or host_regions.
    end = storage.HOST_BASE + storage.HOST_RESERVATION_BYTES
    storage._host_cursor = end - mmap.PAGESIZE
    r3 = storage.host_allocate("exact_end", (mmap.PAGESIZE // 4,), torch.int32)
    assert r3.address == end - mmap.PAGESIZE
    assert r3.address + r3.extent == end
    cursor_after_end = storage._host_cursor
    with pytest.raises(MemoryError, match="host-address range exhausted"):
        storage.host_allocate("past_end", (64,), torch.int64)
    assert len(storage.host_regions) == 3
    assert storage._host_cursor == cursor_after_end

    # VMM mode shares a single virtual reservation and remains contiguous.
    vmm_storage = _storage_stub(host_vmm=True)
    v1 = vmm_storage.host_allocate("first", (64,), torch.int64)
    v2 = vmm_storage.host_allocate("second", (64,), torch.int64)
    assert v1.address == vmm_storage.HOST_BASE
    assert v2.address == v1.address + v1.extent
    assert vmm_storage._host_cursor == v2.address + v2.extent
