# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Share preparation operands while functional forwards allocate their own values."""

from contextlib import nullcontext
from dataclasses import dataclass, field
import gc
from math import prod
from typing import Any

import torch

from .cuda_backing import check_cuda_backing


_POOL_STATE = ("declaration_tensor.pool_state",)


@dataclass
class _DeclarationPoolState:
    pool: Any
    exclude_prefixes: tuple[str, ...] = ()
    pool_keys: set[Any] = field(default_factory=set)
    retired_pools: list[Any] = field(default_factory=list)


def _record_retired_pool(state: _DeclarationPoolState, pool) -> None:
    if pool is not None and pool not in state.retired_pools:
        state.retired_pools.append(pool)


def set_declaration_pool(
    examples,
    pool,
    *,
    exclude_prefixes=(),
):
    """Route subsequent declaration_tensor allocations into a ScratchPool (except excluded prefixes).

    Passing ``pool=None`` clears the active declaration pool binding without retiring prior pools,
    retaining any previously bound or flushed pools for :func:`retire_declaration_pools`.
    Callers that need bounded declaration VRAM across phases should call
    :func:`flush_declaration_pool` at phase boundaries once all caller-held operands from the
    current pool are no longer accessed on GPU.
    """
    if examples is None:
        return
    prior = examples.get(_POOL_STATE)
    if pool is None:
        if isinstance(prior, _DeclarationPoolState):
            _record_retired_pool(prior, prior.pool)
            prior.pool = None
            if not prior.retired_pools and not prior.pool_keys:
                examples.pop(_POOL_STATE, None)
        return
    if isinstance(exclude_prefixes, (str, bytes)):
        raise TypeError("exclude_prefixes must be an iterable of strings, not a bare string")
    prefixes = tuple(exclude_prefixes)
    if any(not isinstance(prefix, str) for prefix in prefixes):
        raise TypeError("exclude_prefixes entries must be strings")
    if isinstance(prior, _DeclarationPoolState):
        if prior.pool is not pool:
            _record_retired_pool(prior, prior.pool)
        prior.pool = pool
        prior.exclude_prefixes = prefixes
        return
    examples[_POOL_STATE] = _DeclarationPoolState(
        pool=pool,
        exclude_prefixes=prefixes,
    )


def flush_declaration_pool(
    examples,
    *,
    next_pool=None,
    retire: bool = False,
):
    """Evict cached pool-backed declaration tensors at an explicit phase boundary and release backing.

    Evicts every cache key allocated inside the active declaration pool, runs garbage collection,
    and either retires the pool (when ``retire=True`` via ``pool.retire(discard_unbacked=True)``)
    or releases its physical backing via ``pool.release_backing()`` and records it on
    ``state.retired_pools`` for explicit caller retirement before export.

    Callers must only invoke this at a phase boundary where no caller-held GPU tensor from the
    flushed pool will be dereferenced again (metadata-only forwards such as Dynamo compilation
    inspect tensor metadata without dereferencing device pointers).
    """
    if examples is None:
        return None
    state = examples.get(_POOL_STATE)
    if not isinstance(state, _DeclarationPoolState):
        if next_pool is not None:
            set_declaration_pool(examples, next_pool)
        return None
    old_pool = state.pool
    check_cuda_backing()
    for stale_key in tuple(state.pool_keys):
        examples.pop(stale_key, None)
    state.pool_keys.clear()
    gc.collect()
    if old_pool is not None:
        if hasattr(old_pool, "release_backing") and not getattr(old_pool, "unbacked", None):
            old_pool.release_backing()
        if retire and hasattr(old_pool, "retire"):
            old_pool.retire(discard_unbacked=True)
        else:
            _record_retired_pool(state, old_pool)
    if next_pool is None:
        if state.retired_pools:
            state.pool = None
        else:
            examples.pop(_POOL_STATE, None)
    else:
        state.pool = next_pool
    return old_pool


def retire_declaration_pools(examples) -> None:
    """Retire all active and previously flushed declaration pools cleanly before export."""
    if examples is None:
        return
    state = examples.get(_POOL_STATE)
    if not isinstance(state, _DeclarationPoolState):
        return
    check_cuda_backing()
    for stale_key in tuple(state.pool_keys):
        examples.pop(stale_key, None)
    state.pool_keys.clear()
    pools = list(state.retired_pools)
    if state.pool is not None and state.pool not in pools:
        pools.append(state.pool)
    state.pool = None
    gc.collect()
    failed_pools = []
    first_error: BaseException | None = None
    for pool in pools:
        if not hasattr(pool, "retire"):
            continue
        try:
            pool.retire(discard_unbacked=True)
        except BaseException as exc:
            failed_pools.append(pool)
            if first_error is None:
                first_error = exc
            else:
                first_error.add_note(f"additional declaration pool retirement failure: {exc!r}")
    state.retired_pools[:] = failed_pools
    if not failed_pools:
        examples.pop(_POOL_STATE, None)
    if first_error is not None:
        raise first_error


def declaration_tensor(examples, role, shape, dtype, device):
    device = torch.device(device)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if examples is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = role, shape, dtype, device
    if key not in examples:
        storage_key = role, dtype, device
        storage = examples.get(storage_key)
        elements = prod(shape)
        state = examples.get(_POOL_STATE)
        if storage is None or storage.numel() < elements:
            use_pool = (
                isinstance(state, _DeclarationPoolState)
                and state.pool is not None
                and not any(role.startswith(p) for p in state.exclude_prefixes)
            )
            ctx = state.pool if use_pool else nullcontext()
            with ctx:
                storage = examples[storage_key] = torch.zeros(shape, dtype=dtype, device=device)
            if use_pool:
                state.pool_keys.add(storage_key)
            elif isinstance(state, _DeclarationPoolState):
                state.pool_keys.discard(storage_key)
        examples[key] = storage.view(-1)[:elements].view(shape)
        if isinstance(state, _DeclarationPoolState) and storage_key in state.pool_keys:
            state.pool_keys.add(key)
    return examples[key]
