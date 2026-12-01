# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation-only, 2 MiB THP-aligned mapped-host arena for immutable weights."""

import math
import weakref

from .provenance import lookup, record_sources

THP_BYTES = 2 << 20
DEFAULT_CHUNK_BYTES = 2 << 30
DEFAULT_ALIGNMENT = 256


def _validate_alignment(value, label="host weight alignment"):
    if type(value) is not int or value <= 0 or value & (value - 1):
        raise ValueError(f"{label} must be a positive power of two")
    if value > THP_BYTES:
        raise ValueError(f"{label} must not exceed {THP_BYTES} bytes")


def _layout(shape, dtype, stride):
    import torch

    shape = (shape,) if type(shape) is int else tuple(shape)
    if any(type(size) is not int or size < 0 for size in shape):
        raise ValueError("host weight dimensions must be nonnegative integers")
    if not isinstance(dtype, torch.dtype):
        raise TypeError("host weights require a torch dtype")
    if stride is None:
        strides, step = [], 1
        for size in reversed(shape):
            strides.append(step)
            step *= max(1, size)
        stride = tuple(reversed(strides))
    else:
        stride = tuple(stride)
        if len(stride) != len(shape) or any(type(step) is not int or step < 0 for step in stride):
            raise ValueError("host weight strides must match the shape and be nonnegative integers")
    if not math.prod(shape):
        raise ValueError("host weight allocation must be nonempty")
    span = 1
    for step, size in sorted((step, size) for size, step in zip(shape, stride) if size > 1):
        if step < span:
            raise ValueError("host weights require nonoverlapping strides")
        span += (size - 1) * step
    return shape, stride, span * dtype.itemsize


def _is_dense_nonoverlapping(shape, stride):
    width = 1
    for step, size in sorted((step, size) for size, step in zip(shape, stride) if size > 1):
        if step != width:
            return False
        width *= size
    return True


def _slice_view(base, offset, nbytes, shape, stride, dtype):
    typed = base[offset:offset + nbytes].view(dtype)
    return typed.as_strided(shape, stride, typed.storage_offset())


class PackedHostWeights:
    """Pack immutable numeric weights into 2 MiB-aligned MappedHost chunks.

    Allocating large chunks (default 2 GiB) through `CoreStorage.host_allocate`
    keeps multi-gigabyte NUMA-pinned host weights in a handful of 2 MiB THP
    VMAs instead of hundreds of per-tensor mappings. Each sub-slice returns a
    `(host_view, device_view)` pair sharing the exact same UVA address, every
    chunk is registered in `storage.numeric_storage`, and unused alignment
    holes plus frozen chunk tails are exposed via `inactive_ranges()`.
    """

    def __init__(self, storage, *, chunk_bytes=DEFAULT_CHUNK_BYTES,
                 alignment=DEFAULT_ALIGNMENT, name_prefix="host-weights"):
        if type(chunk_bytes) is not int or chunk_bytes <= 0 or chunk_bytes % THP_BYTES:
            raise ValueError(f"host weight arena chunks must be positive multiples of {THP_BYTES} bytes")
        _validate_alignment(alignment)
        if not isinstance(name_prefix, str) or not name_prefix:
            raise ValueError("host weight arena name prefix must be a nonempty string")
        self.storage = storage
        self.chunk_bytes = chunk_bytes
        self.alignment = alignment
        self.name_prefix = name_prefix
        self.regions = []
        self.chunks = []
        self.offsets = []
        self.padding = []
        self.memo = {}
        self.frozen = False
        arenas = getattr(storage, "_weight_arenas", None)
        if isinstance(arenas, list) and self not in arenas:
            arenas.append(self)

    @property
    def allocated_bytes(self):
        return sum(region.extent for region in self.regions)

    @property
    def used_bytes(self):
        return sum(self.offsets)

    def _allocate_region(self, min_bytes):
        import torch

        capacity = max(self.chunk_bytes, -(-min_bytes // THP_BYTES) * THP_BYTES)
        name = f"{self.name_prefix}-{len(self.regions)}"
        previous_cursor = getattr(self.storage, "_host_cursor", None)
        aligned_cursor = None
        if type(previous_cursor) is int and previous_cursor % THP_BYTES:
            aligned_cursor = -(-previous_cursor // THP_BYTES) * THP_BYTES
            self.storage._host_cursor = aligned_cursor
        try:
            region = self.storage.host_allocate(name, (capacity,), torch.uint8)
        except BaseException:
            if aligned_cursor is not None and getattr(self.storage, "_host_cursor", None) == aligned_cursor:
                self.storage._host_cursor = previous_cursor
            raise
        self.storage.numeric_storage.record(region.device_view)
        self.regions.append(region)
        self.chunks.append(region.device_view)
        self.offsets.append(0)
        return region

    def _reserve(self, nbytes, alignment):
        if self.frozen:
            raise RuntimeError("immutable host weight arena is frozen")
        for index, region in enumerate(self.regions):
            first = -(-(region.address + self.offsets[index]) // alignment) * alignment - region.address
            if first + nbytes <= region.nbytes:
                break
        else:
            region = self._allocate_region(nbytes)
            index = len(self.regions) - 1
            first = -(-region.address // alignment) * alignment - region.address
            if first + nbytes > region.nbytes:
                raise MemoryError("host weight chunk cannot satisfy alignment for requested allocation")
        if first > self.offsets[index]:
            self.padding.append((region.address + self.offsets[index], region.address + first))
        self.offsets[index] = first + nbytes
        return region, first

    def allocate(self, shape, dtype, *, stride=None, alignment=None):
        """Reserve an aligned `(host_view, device_view)` pair sharing one UVA."""
        if self.frozen:
            raise RuntimeError("immutable host weight arena is frozen")
        align = self.alignment if alignment is None else alignment
        _validate_alignment(align)
        shape, stride, nbytes = _layout(shape, dtype, stride)
        effective_align = math.lcm(align, dtype.itemsize)
        region, first = self._reserve(nbytes, effective_align)
        host_view = _slice_view(region.host_view, first, nbytes, shape, stride, dtype)
        device_view = _slice_view(region.device_view, first, nbytes, shape, stride, dtype)
        self.storage.numeric_storage.record(device_view)
        pair = (host_view, device_view)
        self.memo[id(host_view)] = (weakref.ref(host_view), pair)
        self.memo[id(device_view)] = (weakref.ref(device_view), pair)
        return pair

    def tensor(self, source, *, alignment=None):
        """Copy an immutable numeric CPU or owning-GPU tensor into mapped host storage."""
        import torch

        if self.frozen:
            raise RuntimeError("immutable host weight arena is frozen")
        if not source.numel():
            raise ValueError("host weight packing requires nonempty tensors")
        owning = torch.device("cuda", self.storage.device)
        if ((source.device.type != "cpu" and source.device != owning)
                or source.requires_grad or source.is_conj() or source.is_neg()):
            raise ValueError("host weight packing requires CPU or owning-GPU inference tensors")
        previous = self.memo.get(id(source))
        if previous is not None and previous[0]() is source:
            return previous[1]
        if not _is_dense_nonoverlapping(source.shape, source.stride()):
            raise ValueError("host weight packing requires nonoverlapping dense storage")
        align = self.alignment if alignment is None else alignment
        _validate_alignment(align)
        extent = source.nbytes
        effective_align = math.lcm(align, source.dtype.itemsize)
        region, first = self._reserve(extent, effective_align)
        # Copy raw storage bytes bit-for-bit without numeric casts.
        physical = source.as_strided((source.numel(),), (1,), source.storage_offset()).view(torch.uint8)
        if source.device.type == "cpu":
            region.host_view[first:first + extent].copy_(physical)
        else:
            region.device_view[first:first + extent].copy_(physical)
        host_view = _slice_view(region.host_view, first, extent, source.shape, source.stride(), source.dtype)
        device_view = _slice_view(region.device_view, first, extent, source.shape, source.stride(), source.dtype)
        self.storage.numeric_storage.record(device_view)
        origin = lookup(source)
        if origin is not None:
            record_sources(device_view, **origin)
            record_sources(host_view, **origin)
        pair = (host_view, device_view)
        self.memo[id(source)] = (weakref.ref(source), pair)
        self.memo[id(host_view)] = (weakref.ref(host_view), pair)
        self.memo[id(device_view)] = (weakref.ref(device_view), pair)
        return pair

    def freeze(self):
        self.frozen = True
        self.memo.clear()

    def inactive_ranges(self):
        """Exclude only immutable alignment holes and the frozen unused tails."""
        if not self.frozen:
            return []
        return [*self.padding, *((region.address + used, region.address + region.extent)
                                for region, used in zip(self.regions, self.offsets) if used < region.extent)]
