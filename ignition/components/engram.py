# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compact b12x Engram lookup behind a captured external readiness event."""

from dataclasses import dataclass
from types import SimpleNamespace
import weakref

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall
from b12x.sequence import engram
from b12x.sequence.engram import hash_op, lookup_op

from ignition.components.ngram_delivery import publish_advisory_requests, publish_requests
from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings, wait_for_readiness
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tuning import declare


@triton.jit(do_not_specialize=["prepared_tokens"])
def _compact_lookup(
    weight,
    scales,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
    T: tl.constexpr,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
):
    t, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, 256)
    nt = tl.load(num_tokens)
    live = (t < nt) & (t < prepared_tokens) & (nt >= 0) & (nt <= T)
    local_row = t.to(tl.int64) * HEADS + head
    row = tl.load(hashes + local_row, live, -1).to(tl.int64)
    local = live & (row >= 0) & (row < ROWS)
    quant = tl.load(weight + local_row * 256 + col.to(tl.int64), local, 0.0).to(tl.float32)
    exponent = tl.load(scales + local_row * 8 + (col // 32).to(tl.int64), local, 127).to(tl.uint32)
    # E8M0 byte zero is 2^-127, not floating point zero; 255 is NaN.
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exponent == 0, 2.0**-127, scale)
    scale = tl.where(exponent == 255, float("nan"), scale)
    result = (quant * scale).to(tl.bfloat16)
    tl.store(out + local_row * 256 + col.to(tl.int64), tl.where(local, result, 0))


def _compact_lookup_vec_cfg(heads: int) -> tuple[int, int]:
    """Return ``(heads_per_cta, num_warps)`` for coalesced vectorized compact lookup."""
    if heads % 2 == 0:
        return 2, 1
    return 1, 1


@triton.jit(do_not_specialize=["prepared_tokens"])
def _compact_lookup_vec(
    weight,
    scales,
    hashes,
    num_tokens,
    out,
    prepared_tokens,
    T: tl.constexpr,
    HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    """Coalesced 16B-vectorized compact Engram lookup.

    With ``HEADS_PER_CTA=2, num_warps=1``, each warp loads 512 contiguous FP8 bytes
    (16B/thread ``ld.global.v4.b32``), 16 contiguous E8M0 scale bytes (1 coalesced load),
    and stores 1024 contiguous BF16 bytes (2x 16B/thread ``st.global.v4.b32``) with 0 B
    local stack. Dead tail tokens and all-invalid head groups skip global memory loads entirely.
    """
    t = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    nt = tl.load(num_tokens).to(tl.int64)
    live = (t < nt) & (t < prepared_tokens) & (nt >= 0) & (nt <= T)
    base_row = t * HEADS + group * HEADS_PER_CTA
    col = tl.max_contiguous(
        tl.multiple_of(tl.arange(0, HEADS_PER_CTA * 256), 16),
        HEADS_PER_CTA * 256,
    )
    out_ptr = out + base_row * 256 + col
    if live:
        if HEADS_PER_CTA == 1:
            row = tl.load(hashes + base_row).to(tl.int64)
            local = (row >= 0) & (row < ROWS)
            if local:
                sidx = tl.arange(0, 8)
                exp = tl.load(scales + base_row * 8 + sidx).to(tl.uint32)
                # E8M0 byte zero is 2^-127, not floating point zero; 255 is NaN.
                scale_s = (exp << 23).to(tl.float32, bitcast=True)
                scale_s = tl.where(exp == 0, 2.0**-127, scale_s)
                scale_s = tl.where(exp == 255, float("nan"), scale_s)
                scale_w = tl.reshape(tl.broadcast_to(scale_s[:, None], (8, 32)), (256,))
                quant = tl.load(weight + base_row * 256 + col).to(tl.float32)
                tl.store(out_ptr, (quant * scale_w).to(tl.bfloat16))
            else:
                tl.store(out_ptr, tl.zeros((256,), dtype=tl.bfloat16))
        else:
            hidx = tl.arange(0, HEADS_PER_CTA)
            row = tl.load(hashes + base_row + hidx).to(tl.int64)
            local_h = (row >= 0) & (row < ROWS)
            if tl.sum(local_h.to(tl.int32), axis=0) > 0:
                sidx = tl.arange(0, HEADS_PER_CTA * 8)
                exp = tl.load(scales + base_row * 8 + sidx).to(tl.uint32)
                # E8M0 byte zero is 2^-127, not floating point zero; 255 is NaN.
                scale_s = (exp << 23).to(tl.float32, bitcast=True)
                scale_s = tl.where(exp == 0, 2.0**-127, scale_s)
                scale_s = tl.where(exp == 255, float("nan"), scale_s)
                scale_w = tl.reshape(
                    tl.broadcast_to(scale_s[:, None], (HEADS_PER_CTA * 8, 32)),
                    (HEADS_PER_CTA * 256,),
                )
                quant = tl.load(weight + base_row * 256 + col).to(tl.float32)
                local_w = tl.reshape(
                    tl.broadcast_to(local_h[:, None], (HEADS_PER_CTA, 256)),
                    (HEADS_PER_CTA * 256,),
                )
                result = tl.where(local_w, (quant * scale_w).to(tl.bfloat16), 0)
                tl.store(out_ptr, result)
            else:
                tl.store(out_ptr, tl.zeros((HEADS_PER_CTA * 256,), dtype=tl.bfloat16))
    else:
        tl.store(out_ptr, tl.zeros((HEADS_PER_CTA * 256,), dtype=tl.bfloat16))


@torch.library.custom_op("flare::staged_engram", mutates_args=("out", "timings", "barrier_output"))
def _lookup(source: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
            hashes: torch.Tensor, count: torch.Tensor, out: torch.Tensor,
            timings: torch.Tensor, frame: torch.Tensor, barrier_input: torch.Tensor,
            barrier_output: torch.Tensor, interval: int, barrier: int, plan: int, event: int) -> None:
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    lookup_op(plan, weight if weight.shape[-1] == 128 else weight.view(torch.float8_e4m3fn),
              scales, hashes, count, out, hashes.shape[0], True)


@_lookup.register_fake
def _lookup_fake(source, weight, scales, hashes, count, out, timings, frame,
                 barrier_input, barrier_output, interval, barrier, plan, event):
    pass


@torch.library.custom_op("flare::staged_engram_compact", mutates_args=("out", "timings", "barrier_output"))
def _lookup_compact(source: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor,
                    hashes: torch.Tensor, count: torch.Tensor, out: torch.Tensor,
                    timings: torch.Tensor, frame: torch.Tensor, barrier_input: torch.Tensor,
                    barrier_output: torch.Tensor, interval: int, barrier: int,
                    rows: int, event: int) -> None:
    if hashes.ndim != 2 or hashes.dtype != torch.int64:
        raise ValueError("flare::staged_engram_compact requires int64 hashes [tokens, heads]")
    tokens, heads = hashes.shape
    _validate_staged_heads(heads)
    if rows < 1:
        raise ValueError("flare::staged_engram_compact requires positive table rows")
    if count.shape != (1,) or count.dtype != torch.int32:
        raise ValueError("flare::staged_engram_compact requires an int32 count [1]")
    if out.shape != (tokens, heads * 256) or out.dtype != torch.bfloat16:
        raise ValueError("flare::staged_engram_compact requires bfloat16 output [tokens, heads * 256]")
    if (
        weight.ndim != 2
        or weight.dtype != torch.uint8
        or weight.shape[0] < tokens * heads
        or weight.shape[-1] != 256
    ):
        raise ValueError(
            f"flare::staged_engram_compact requires 256-byte uint8 FP8 weights with >= {tokens * heads} rows, "
            f"got shape {tuple(weight.shape)} {weight.dtype}"
        )
    if (
        scales.ndim != 2
        or scales.dtype != torch.uint8
        or scales.shape[0] < tokens * heads
        or scales.shape[-1] != 8
    ):
        raise ValueError(
            f"flare::staged_engram_compact requires 8-byte uint8 E8M0 scales with >= {tokens * heads} rows, "
            f"got shape {tuple(scales.shape)} {scales.dtype}"
        )
    # Both kernels use flat offsets. Only alignment can fall back to scalar loads.
    for name, tensor in (("weight", weight), ("scales", scales), ("hashes", hashes), ("count", count), ("out", out)):
        if not tensor.is_contiguous() or tensor.device != source.device:
            raise ValueError(f"flare::staged_engram_compact requires contiguous {name} on {source.device}")
    wait_for_readiness(source, event, timings, frame, interval, barrier_input, barrier_output, barrier)
    if tokens:
        weight_fp8 = weight.view(torch.float8_e4m3fn)
        if (
            (weight.data_ptr() & 15) == 0
            and (scales.data_ptr() & 15) == 0
            and (out.data_ptr() & 15) == 0
        ):
            heads_per_cta, num_warps = _compact_lookup_vec_cfg(heads)
            _compact_lookup_vec[(tokens, heads // heads_per_cta, 1)](
                weight_fp8, scales, hashes, count, out, tokens,
                T=tokens, HEADS=heads, ROWS=rows, HEADS_PER_CTA=heads_per_cta,
                num_warps=num_warps,
            )
        else:
            _compact_lookup[(tokens, heads, 1)](
                weight_fp8, scales, hashes, count, out, tokens,
                T=tokens, HEADS=heads, ROWS=rows, num_warps=4,
            )


@_lookup_compact.register_fake
def _lookup_compact_fake(source, weight, scales, hashes, count, out, timings, frame,
                         barrier_input, barrier_output, interval, barrier, rows, event):
    pass


_CANONICAL_HEADS = 24


def _validate_staged_heads(heads: int, *, world: int | None = None) -> None:
    if type(heads) is not int or not 1 <= heads <= _CANONICAL_HEADS or _CANONICAL_HEADS % heads != 0:
        raise ValueError("Engram staged heads must divide 24")
    if world is not None:
        if type(world) is not int or world < 1:
            raise ValueError("Engram world size must be a positive integer")
        legal = (
            (_CANONICAL_HEADS,)
            if (world == 1 or _CANONICAL_HEADS % world != 0)
            else (_CANONICAL_HEADS, _CANONICAL_HEADS // world)
        )
        if heads not in legal:
            raise ValueError(
                f"Engram staged heads {heads} is invalid for world size {world}; expected one of {legal}"
            )


@dataclass(frozen=True)
class EngramInputs:
    weights: torch.Tensor
    scales: torch.Tensor
    hashes: torch.Tensor
    ready: object
    timings: ReadinessTimings
    interval: int

    @classmethod
    def allocate(cls, tokens, device, *, timings, interval=0, heads=24, world=None,
                 packed_fp4=False, scale_bytes=8):
        _validate_staged_heads(heads, world=world)
        valid_scales = (8, 16) if packed_fp4 else (8,)
        if type(scale_bytes) is not int or scale_bytes not in valid_scales:
            raise ValueError(
                f"Engram scale_bytes must be in {valid_scales} for packed_fp4={bool(packed_fp4)}, "
                f"got {scale_bytes!r}"
            )
        ready = torch.cuda.Event(external=True)
        ready.record(torch.cuda.current_stream(device))
        # Staged rows: 256 FP8 bytes, or 128 bytes of packed 4-bit pairs; scales: 8 E8M0 bytes,
        # or 16 bytes of eight FP16 scales for packed 4-bit rows.
        return cls(torch.zeros((tokens * heads, 128 if packed_fp4 else 256), dtype=torch.uint8, device=device),
                   torch.zeros((tokens * heads, scale_bytes), dtype=torch.uint8, device=device),
                   torch.full((tokens, heads), -1, dtype=torch.int64, device=device), ready, timings, interval)

    def buffers(self, layer):
        return {f"engram_{layer}_{name}": getattr(self, name) for name in ("weights", "scales", "hashes")}


_VERIFIED_SHARED_TOKEN_MAPS: dict[tuple[int, int], tuple[weakref.ref, weakref.ref]] = {}


def share_hash_token_map(plan, token_map):
    """Make a b12x Engram hash plan's materialized state read ``token_map`` instead of its own copy."""
    from dataclasses import replace

    if plan.query.operation != "hash":
        raise ValueError("only Engram hash plans own a token map")
    if (token_map.dtype != torch.int64 or token_map.ndim != 1 or not token_map.is_contiguous()
            or token_map.numel() != plan.query.vocab_size or token_map.device != plan._device):
        raise ValueError("a shared Engram token map must be a contiguous int64 vector of the plan's vocabulary "
                         "on the plan's device")
    original = plan._materialize

    def materialize(selection, device):
        try:
            from b12x._lib.device_constants import active_scope, persistent_constant_allocator
        except ImportError:
            active_scope = persistent_constant_allocator = None

        if active_scope is not None and persistent_constant_allocator is not None:
            parent_alloc = active_scope().allocator

            def _alloc(shape, *, dtype, device):
                # Allocate the plan's transient token_map copy in ephemeral Torch memory instead
                # of bumping CoreStorage's persistent arena; smaller geometry constants still use
                # the enclosing persistent allocator.
                if tuple(shape) == tuple(token_map.shape) and dtype == torch.int64:
                    return torch.empty(shape, dtype=dtype, device=device)
                if parent_alloc is not None:
                    return parent_alloc(shape, dtype=dtype, device=device)
                return torch.empty(shape, dtype=dtype, device=device)

            with persistent_constant_allocator(_alloc):
                state = original(selection, device)
        else:
            state = original(selection, device)
        own = state.token_map
        if own.shape != token_map.shape or own.dtype != token_map.dtype:
            raise ValueError("a shared Engram token map differs from the plan's own token map")
        pair_key = (id(own), id(token_map))
        cached = _VERIFIED_SHARED_TOKEN_MAPS.get(pair_key)
        if cached is None or cached[0]() is not own or cached[1]() is not token_map:
            if not torch.equal(own, token_map):
                raise ValueError("a shared Engram token map differs from the plan's own token map")
            entry = (weakref.ref(own), weakref.ref(token_map))
            _VERIFIED_SHARED_TOKEN_MAPS[pair_key] = entry
            finalizers: list[weakref.finalize] = []

            def _prune(key=pair_key, expected=entry, peers=finalizers):
                if _VERIFIED_SHARED_TOKEN_MAPS.get(key) is expected:
                    _VERIFIED_SHARED_TOKEN_MAPS.pop(key, None)
                for fin in peers:
                    fin.detach()

            finalizers.append(weakref.finalize(own, _prune))
            finalizers.append(weakref.finalize(token_map, _prune))
        return replace(state, token_map=token_map)

    object.__setattr__(plan, "_materialize", materialize)
    return plan


class PreparedEngramLookup:
    def __init__(self, inputs, output, count, *, layer, token_map, geometry, session, name,
                 barrier=None, world_size=None):
        tokens = output.shape[0]
        if inputs.hashes.ndim != 2 or inputs.hashes.shape[0] < tokens:
            raise ValueError(
                f"Engram lookup requires [>= {tokens}, heads] hashes, got shape {tuple(inputs.hashes.shape)}"
            )
        heads = inputs.hashes.shape[1]
        world = world_size if world_size is not None else getattr(getattr(barrier, "runtime", None), "world_size", None)
        _validate_staged_heads(heads, world=world)
        if (output.ndim != 2 or output.shape[1] != heads * 256
                or output.dtype != torch.bfloat16 or not output.is_contiguous()):
            raise ValueError("Engram lookup output must match contiguous [tokens, heads * 256] bfloat16")
        if (
            inputs.weights.ndim != 2
            or inputs.weights.dtype != torch.uint8
            or inputs.weights.shape[0] < tokens * heads
        ):
            raise ValueError(
                f"Engram lookup requires uint8 weights with >= {tokens * heads} rows, "
                f"got shape {tuple(inputs.weights.shape)} {inputs.weights.dtype}"
            )
        if (
            inputs.scales.ndim != 2
            or inputs.scales.dtype != torch.uint8
            or inputs.scales.shape[0] < tokens * heads
        ):
            raise ValueError(
                f"Engram lookup requires uint8 scales with >= {tokens * heads} rows, "
                f"got shape {tuple(inputs.scales.shape)} {inputs.scales.dtype}"
            )
        self.weights = inputs.weights[:tokens * heads]
        self.scales = inputs.scales[:tokens * heads]
        self.hashes = inputs.hashes[:tokens]
        self.count, self.output = count, output
        self.handle = inputs.ready.cuda_event
        self.wait = PreparedReadinessWait(inputs.timings, inputs.interval, barrier=barrier)
        self.table_rows = geometry.num_embeddings[geometry.layer_ids.index(layer)]
        if heads == _CANONICAL_HEADS:
            if self.weights.shape[-1] not in (128, 256):
                raise ValueError(
                    f"Engram lookup requires 128-byte (packed FP4) or 256-byte (FP8) weights, "
                    f"got width {self.weights.shape[-1]}"
                )
            packed_fp4 = self.weights.shape[-1] == 128
            valid_scale_widths = (8, 16) if packed_fp4 else (8,)
            if self.scales.shape[-1] not in valid_scale_widths:
                raise ValueError(
                    f"Engram lookup requires scale width in {valid_scale_widths}, got {self.scales.shape[-1]}"
                )
            self.plan = engram.plan(engram.Caps(device=output.device, max_tokens=tokens,
                max_seqs=tokens, max_requests=tokens, vocab_size=len(token_map), layer_id=layer,
                tp_size=1, tp_rank=0), token_map=token_map, geometry=geometry,
                invocation={"operation": "lookup", "compact_rows": True,
                            **({"packed_fp4": True} if packed_fp4 else {})})
            binding = SimpleNamespace(
                weight=self.weights if packed_fp4 else self.weights.view(torch.float8_e4m3fn),
                scale_bytes=self.scales, hash_ids=self.hashes, num_tokens=count, out=output)
            declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
                run=lambda: state.run_lookup(binding, tokens, clear_tail=True), owners=(inputs, binding))),))
        else:
            if self.weights.shape[-1] != 256 or self.scales.shape[-1] != 8:
                raise ValueError(
                    f"compact Engram lookup (heads={heads} < {_CANONICAL_HEADS}) supports only "
                    f"256-byte FP8 weights and 8-byte E8M0 scales, got weights width {self.weights.shape[-1]} "
                    f"and scales width {self.scales.shape[-1]}"
                )
            self.plan = None

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), self.output.dtype
        self.count = self.output = None
        self.wait.functional(session=session)
        return self

    def __call__(self, source, count=None):
        output = self.output
        if output is None:
            shape, dtype = self.output_layout
            output = torch.empty(shape, dtype=dtype, device=source.device)
        barrier_input, barrier_output = self.wait.operands(source)
        live = self.count if count is None else count
        if self.plan is None:
            _lookup_compact(source, self.weights, self.scales, self.hashes, live,
                            output, self.wait.timings.timestamps, self.wait.timings.frame,
                            barrier_input, barrier_output, self.wait.interval, self.wait.handle,
                            self.table_rows, self.handle)
        else:
            _lookup(source, self.weights, self.scales, self.hashes, live,
                    output, self.wait.timings.timestamps, self.wait.timings.frame,
                    barrier_input, barrier_output, self.wait.interval, self.wait.handle,
                    self.plan.handle, self.handle)
        return output


class PreparedEngramRequests:
    """Hash packed token rows on the GPU and release their mapped delivery mailbox."""

    def __init__(self, inputs, token_ids, starts, history, counts, mailbox, sequence, *,
                 layer, token_map, geometry, session, name, row_mapping=None, head_indices=None,
                 shared_token_map=None):
        tokens, rows = token_ids.numel(), history.shape[0]
        device = token_ids.device
        self.mask = torch.ones(tokens, dtype=torch.bool, device=device)
        self.slots = torch.arange(rows, dtype=torch.int32, device=device)
        self.compressed = torch.empty(tokens, dtype=torch.int64, device=device)
        self.requests = torch.empty(tokens, dtype=torch.int32, device=device)
        self.hashes = inputs.hashes[:tokens]
        local_heads = self.hashes.shape[1]
        world = None
        if row_mapping is not None:
            if row_mapping.ndim != 2 or row_mapping.shape[1] != 3 or row_mapping.dtype != torch.int64 or row_mapping.device != device:
                raise ValueError("embedding row mapping must have int64 source bounds and a destination per head")
            if row_mapping.shape[0] == _CANONICAL_HEADS:
                owned = int((row_mapping[:, 2] >= 0).sum().item())
                world = _CANONICAL_HEADS // owned if owned > 0 and _CANONICAL_HEADS % owned == 0 else 1
        _validate_staged_heads(local_heads, world=world)
        self.mailbox, self.sequence = mailbox, sequence
        if head_indices is not None:
            indices_list = head_indices.tolist() if isinstance(head_indices, torch.Tensor) else list(head_indices)
            if (len(indices_list) != local_heads
                    or any(type(head) is not int or not 0 <= head < _CANONICAL_HEADS for head in indices_list)
                    or len(set(indices_list)) != local_heads):
                raise ValueError("head_indices must name distinct canonical heads matching staged width")
            self.head_indices = persistent_copy(torch.tensor(indices_list, dtype=torch.int64, device=device))
        elif local_heads < _CANONICAL_HEADS:
            raise ValueError("compact Engram request staging requires explicit head_indices")
        else:
            self.head_indices = None
        if row_mapping is not None:
            if row_mapping.shape[0] == _CANONICAL_HEADS and self.head_indices is not None:
                row_mapping = persistent_copy(torch.index_select(row_mapping, 0, self.head_indices))
            elif row_mapping.shape[0] != local_heads:
                raise ValueError("embedding row mapping must have int64 source bounds and a destination per head")
        self.row_mapping = row_mapping
        self.full_hashes = (
            torch.empty((tokens, 24), dtype=torch.int64, device=device)
            if self.head_indices is not None else self.hashes
        )
        self.args = (token_ids, self.mask, starts, self.slots, history, counts[1:], counts[:1],
                     self.full_hashes, self.compressed, self.requests, tokens)
        self.plan = engram.plan(engram.Caps(device=device, max_tokens=tokens, max_seqs=rows,
            max_requests=rows, vocab_size=len(token_map), layer_id=layer, tp_size=1, tp_rank=0),
            token_map=token_map, geometry=geometry, invocation={"operation": "hash"})
        if shared_token_map is not None:
            share_hash_token_map(self.plan, shared_token_map)
        binding = SimpleNamespace(**dict(zip(("token_ids", "token_mask", "query_start_loc", "request_slots",
            "committed_history", "num_seqs", "num_tokens", "hash_ids", "compressed", "request_ids"), self.args[:-1])))
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run(binding, tokens), owners=(binding,))),))

    def functional(self):
        self.mask = self.slots = self.compressed = self.requests = self.full_hashes = self.args = None
        return self

    def _hash_window(self, token_ids, starts, history, counts, *, args=None, full_hashes=None, dest=None):
        if args is None:
            tokens, rows = token_ids.numel(), history.shape[0]
            device = token_ids.device
            mask = torch.ones(tokens, dtype=torch.bool, device=device)
            slots = torch.arange(rows, dtype=torch.int32, device=device)
            compressed = torch.empty(tokens, dtype=torch.int64, device=device)
            requests = torch.empty(tokens, dtype=torch.int32, device=device)
            full_hashes = (
                torch.empty((tokens, 24), dtype=torch.int64, device=device)
                if self.head_indices is not None or dest is None else dest
            )
            args = (token_ids, mask, starts, slots, history, counts[1:], counts[:1],
                    full_hashes, compressed, requests, tokens)
        hash_op(self.plan.handle, *args)
        selected = (
            torch.index_select(full_hashes, 1, self.head_indices)
            if self.head_indices is not None else full_hashes
        )
        if self.row_mapping is not None:
            # Preserve canonical hash geometry; remap only the storage rows of owned heads.
            start, end, destination = self.row_mapping.unbind(1)
            valid = (destination >= 0) & (selected >= start) & (selected < end)
            mapped = torch.where(valid, selected - start + destination, -1)
        else:
            mapped = selected
        if dest is not None:
            if self.row_mapping is not None or self.head_indices is not None:
                dest.copy_(mapped)
            return dest
        return mapped.contiguous()

    def __call__(self, token_ids=None, starts=None, history=None, counts=None):
        self._hash_window(
            token_ids, starts, history, counts,
            args=self.args, full_hashes=self.full_hashes, dest=self.hashes,
        )
        publish_requests(self.hashes, self.mailbox, self.sequence)

    def publish_lookahead(self, token_ids, starts, history, counts, live_rows, mailbox):
        """Hash an upcoming prompt window during graph capture and publish to an advisory mailbox."""
        mapped = self._hash_window(token_ids, starts, history, counts)
        publish_advisory_requests(mapped, live_rows, mailbox, self.sequence)
