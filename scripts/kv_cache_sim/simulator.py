# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Discrete-event simulator coupling PrefixCache eviction and HostStore D2H/H2D.

Models Selene's prefix-tree HostStore (shared ancestor pages per session,
marginal tail bytes per turn, single-child interior row compaction, and exact
demonstrated-reuse signaling on profitable restores) under both `host_lru` and
`host_gdsf` (`SELENE-GDSF-CLOCK`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .cache import CheckpointNode, EvictionPolicy, PrefixCache, RetentionRole
from .workloads import Scenario, generate_requests

HOST_GDSF_REUSE_MULTIPLIER = 4


class HostPolicy(str, Enum):
    HOST_LRU = "host_lru"
    HOST_GDSF = "host_gdsf"


@dataclass
class HostEntry:
    key: tuple[int, int]
    session_id: int
    consumed_tokens: int
    parent_key: Optional[tuple[int, int]]
    tail_bytes: int
    row_bytes: int
    prefill_saved_ns: int
    has_row: bool = True
    child_count: int = 0
    accessed: int = 0
    clock_base_l: int = 0
    reused: bool = False


@dataclass
class InflightCopyout:
    node_id: int
    key: tuple[int, int]
    consumed_tokens: int
    tail_pages: int
    total_bytes: int
    prefill_saved_ns: int
    finish_s: float


@dataclass
class SimulationResult:
    scenario: str
    policy: str
    total_requests: int
    total_recompute_s: float
    total_restore_s: float
    vram_hit_token_frac: float
    effective_hit_token_frac: float
    all_p95_ttft_ms: float
    target_p50_ttft_ms: float
    target_p95_ttft_ms: float
    target_full_prefill_misses: int
    target_turns_after_0: int
    abandoned_copyouts: int
    leaf_evictions: int
    compactions: int
    host_policy: str = HostPolicy.HOST_LRU.value
    host_evictions: int = 0
    host_evicted_bytes: int = 0
    host_restores: int = 0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def run_simulation(
    scenario: Scenario,
    policy: EvictionPolicy,
    seed: int = 1,
    host_policy: HostPolicy = HostPolicy.HOST_LRU,
) -> SimulationResult:
    reqs = generate_requests(scenario, seed)
    geom = scenario.geometry
    offload = scenario.offload
    cache = PrefixCache(geom, policy)

    # Prefix-tree Host RAM store mirroring Selene `Index<L>`.
    host_ram: dict[tuple[int, int], HostEntry] = {}
    host_bytes_used = 0
    host_clock = 0
    host_inflation_l = 0
    host_evictions = 0
    host_evicted_bytes = 0
    host_restores = 0

    # Serialized D2H offload pipe + deferred unpinned copy-out queue.
    inflight: list[InflightCopyout] = []
    deferred_copyouts: list[int] = []
    d2h_free_at_s = 0.0
    max_copyout_pinned_pages = max(
        1, int(geom.vram_pages * offload.max_pinned_copyout_fraction)
    )

    abandoned_copyouts = 0
    total_recompute_ns = 0
    total_restore_ns = 0
    total_prompt_tokens = 0
    vram_reused_tokens = 0
    effective_reused_tokens = 0
    all_ttft_ms: list[float] = []
    target_ttft_ms: list[float] = []
    target_full_prefill_misses = 0
    target_turns_after_0 = 0

    def pinned_copyout_pages() -> int:
        return sum(c.tail_pages for c in inflight)

    def invalidate_vram_host_hint(key: tuple[int, int]) -> None:
        nid = cache.by_key.get(key)
        if nid is not None and nid in cache.nodes:
            cache.nodes[nid].host_restore_ns = None

    def host_deepest_ancestor(session_id: int, consumed_tokens: int) -> Optional[HostEntry]:
        best: Optional[HostEntry] = None
        for entry in host_ram.values():
            if entry.session_id == session_id and entry.consumed_tokens < consumed_tokens:
                if best is None or entry.consumed_tokens > best.consumed_tokens:
                    best = entry
        return best

    def host_cascade(
        leaf: HostEntry,
        pinned_key: Optional[tuple[int, int]] = None,
    ) -> tuple[list[tuple[int, int]], int, Optional[HostEntry]]:
        keys = [leaf.key]
        reclaimed = leaf.tail_bytes + (leaf.row_bytes if leaf.has_row else 0)
        cur_key = leaf.parent_key
        while cur_key is not None and cur_key in host_ram:
            parent = host_ram[cur_key]
            if parent.key != pinned_key and parent.child_count == 1 and not parent.has_row:
                keys.append(parent.key)
                reclaimed += parent.tail_bytes
                cur_key = parent.parent_key
            else:
                break
        # Find deepest surviving usable fallback endpoint (`has_row`).
        fb: Optional[HostEntry] = None
        scan = cur_key
        while scan is not None and scan in host_ram:
            anc = host_ram[scan]
            if anc.has_row:
                fb = anc
                break
            scan = anc.parent_key
        return keys, reclaimed, fb

    def host_leaf_priority(
        leaf: HostEntry,
        pinned_key: Optional[tuple[int, int]] = None,
    ) -> tuple[Optional[int], int]:
        _, reclaimed, fb = host_cascade(leaf, pinned_key)
        if not leaf.has_row:
            return 0, reclaimed
        if reclaimed <= 0 or leaf.prefill_saved_ns <= 0:
            return None, reclaimed
        if fb is not None and fb.prefill_saved_ns <= 0:
            return None, reclaimed
        fb_ns = fb.prefill_saved_ns if fb is not None else 0
        if leaf.prefill_saved_ns < fb_ns:
            return None, reclaimed
        marginal_ns = leaf.prefill_saved_ns - fb_ns
        mult = HOST_GDSF_REUSE_MULTIPLIER if leaf.reused else 1
        return leaf.clock_base_l + (mult * marginal_ns) // reclaimed, reclaimed

    def host_has_ready_row_below(entry: HostEntry) -> bool:
        cur = entry
        while cur.child_count == 1:
            child = next((e for e in host_ram.values() if e.parent_key == cur.key), None)
            if child is None:
                return False
            if child.has_row:
                return True
            cur = child
        return False

    def host_evict_lru(pinned_key: Optional[tuple[int, int]] = None) -> bool:
        nonlocal host_bytes_used, host_evictions, host_evicted_bytes
        candidates: list[tuple[tuple[int, tuple[int, int]], HostEntry, bool]] = []
        for entry in host_ram.values():
            if entry.key == pinned_key:
                continue
            if entry.child_count == 0:
                candidates.append(((entry.accessed, entry.key), entry, False))
            elif (
                entry.parent_key is not None
                and entry.child_count == 1
                and entry.has_row
                and entry.row_bytes > 0
                and host_has_ready_row_below(entry)
            ):
                candidates.append(((entry.accessed, entry.key), entry, True))
        if not candidates:
            return False
        _, victim, is_compact = min(candidates, key=lambda item: item[0])
        if is_compact:
            victim.has_row = False
            host_bytes_used -= victim.row_bytes
            host_evicted_bytes += victim.row_bytes
            invalidate_vram_host_hint(victim.key)
            return True
        rem_keys, reclaimed, _ = host_cascade(victim, pinned_key)
        for k in rem_keys:
            ev = host_ram.pop(k)
            if ev.parent_key is not None and ev.parent_key in host_ram:
                host_ram[ev.parent_key].child_count -= 1
            invalidate_vram_host_hint(k)
        host_bytes_used -= reclaimed
        host_evictions += len(rem_keys)
        host_evicted_bytes += reclaimed
        return True

    def host_evict_one(pinned_key: Optional[tuple[int, int]] = None) -> bool:
        nonlocal host_bytes_used, host_inflation_l, host_evictions, host_evicted_bytes
        if not host_ram:
            return False
        if host_policy == HostPolicy.HOST_LRU:
            return host_evict_lru(pinned_key)

        best_rank: Optional[tuple[int, int, tuple[int, int]]] = None
        best_entry: Optional[HostEntry] = None
        best_is_compact = False
        best_prio = 0
        saw_priced = any(e.prefill_saved_ns > 0 for e in host_ram.values())
        if not saw_priced:
            return host_evict_lru(pinned_key)
        for entry in host_ram.values():
            if entry.key == pinned_key:
                continue
            if entry.child_count == 0:
                prio, _ = host_leaf_priority(entry, pinned_key)
                if prio is None:
                    return host_evict_lru(pinned_key)
                rank = (prio, entry.accessed, entry.key)
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_entry = entry
                    best_is_compact = False
                    best_prio = prio
            elif entry.parent_key is not None and entry.child_count == 1 and entry.has_row and host_has_ready_row_below(entry):
                if entry.row_bytes <= 0:
                    return host_evict_lru(pinned_key)
                # Single-child redundant interior row compaction: priority 0, non-aging.
                rank = (0, entry.accessed, entry.key)
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_entry = entry
                    best_is_compact = True
                    best_prio = 0
        if best_entry is None:
            return False
        if best_is_compact:
            best_entry.has_row = False
            host_bytes_used -= best_entry.row_bytes
            host_evicted_bytes += best_entry.row_bytes
            invalidate_vram_host_hint(best_entry.key)
            return True
        rem_keys, reclaimed, _ = host_cascade(best_entry, pinned_key)
        for k in rem_keys:
            ev = host_ram.pop(k)
            if ev.parent_key is not None and ev.parent_key in host_ram:
                host_ram[ev.parent_key].child_count -= 1
            invalidate_vram_host_hint(k)
        host_bytes_used -= reclaimed
        host_evictions += len(rem_keys)
        host_evicted_bytes += reclaimed
        if reclaimed > 0 and best_prio > 0:
            host_inflation_l = max(host_inflation_l, best_prio)
        return True

    def host_insert(item: InflightCopyout) -> bool:
        nonlocal host_bytes_used, host_clock
        if item.key in host_ram:
            host_clock += 1
            host_ram[item.key].accessed = host_clock
            return True
        parent = host_deepest_ancestor(item.key[0], item.consumed_tokens)
        parent_tokens = parent.consumed_tokens if parent is not None else 0
        delta_pages = geom.pages_for_tokens(parent_tokens, item.consumed_tokens)
        tail_bytes = delta_pages * geom.bytes_per_page
        row_bytes = geom.bytes_per_snapshot
        needed = tail_bytes + row_bytes
        # Reject oversized admissions BEFORE evicting residents.
        if needed > offload.ram_bytes:
            invalidate_vram_host_hint(item.key)
            return False
        # Pin prospective parent during eviction without mutating child_count so it is
        # neither evicted nor prematurely compacted if admission fails.
        pinned_key = parent.key if parent is not None else None
        while host_ram and host_bytes_used + needed > offload.ram_bytes:
            if not host_evict_one(pinned_key):
                break
        if host_bytes_used + needed > offload.ram_bytes:
            invalidate_vram_host_hint(item.key)
            return False
        if parent is not None:
            parent.child_count += 1
        host_clock += 1
        inherited_reuse = False
        host_ram[item.key] = HostEntry(
            key=item.key,
            session_id=item.key[0],
            consumed_tokens=item.consumed_tokens,
            parent_key=parent.key if parent is not None else None,
            tail_bytes=tail_bytes,
            row_bytes=row_bytes,
            prefill_saved_ns=item.prefill_saved_ns,
            has_row=True,
            child_count=0,
            accessed=host_clock,
            clock_base_l=host_inflation_l,
            reused=inherited_reuse,
        )
        host_bytes_used += needed
        return True

    def host_lookup(session_id: int, prompt_tokens: int, vram_tokens: int) -> Optional[HostEntry]:
        nonlocal host_clock
        if not offload.enabled:
            return None
        best: Optional[HostEntry] = None
        for entry in host_ram.values():
            if (
                entry.has_row
                and entry.session_id == session_id
                and vram_tokens < entry.consumed_tokens <= prompt_tokens
            ):
                if best is None or entry.consumed_tokens > best.consumed_tokens:
                    best = entry
        if best is not None:
            host_clock += 1
            best.accessed = host_clock
        return best

    def host_record_reuse(key: tuple[int, int]) -> None:
        nonlocal host_clock
        entry = host_ram.get(key)
        if entry is not None:
            host_clock += 1
            entry.accessed = host_clock
            entry.reused = True
            entry.clock_base_l = host_inflation_l

    def advance_copyouts(now_s: float) -> None:
        nonlocal abandoned_copyouts, d2h_free_at_s
        if not offload.enabled:
            return
        still_inflight: list[InflightCopyout] = []
        for item in inflight:
            if item.finish_s <= now_s:
                admitted = host_insert(item)
                if item.node_id in cache.nodes:
                    cache.unpin(item.node_id)
                    if admitted:
                        restore_ns = offload.restore_ns(item.total_bytes)
                        cache.mark_host_resident(item.node_id, restore_ns)
                    else:
                        invalidate_vram_host_hint(item.key)
            else:
                still_inflight.append(item)
        inflight[:] = still_inflight

        remaining_deferred: list[int] = []
        for nid in deferred_copyouts:
            node = cache.nodes.get(nid)
            if node is None:
                abandoned_copyouts += 1
                continue
            if node.key in host_ram:
                continue
            if pinned_copyout_pages() + node.tail_pages <= max_copyout_pinned_pages:
                _enqueue_copyout(node, now_s)
            else:
                remaining_deferred.append(nid)
        deferred_copyouts[:] = remaining_deferred

    def _enqueue_copyout(node: CheckpointNode, now_s: float) -> None:
        nonlocal d2h_free_at_s
        chain_pages = cache.total_chain_pages(node.id)
        total_bytes = geom.checkpoint_bytes(chain_pages)
        copy_bytes = geom.checkpoint_bytes(node.tail_pages)
        start_s = max(now_s, d2h_free_at_s)
        finish_s = start_s + offload.copyout_s(copy_bytes)
        d2h_free_at_s = finish_s
        cache.pin(node.id)
        inflight.append(
            InflightCopyout(
                node_id=node.id,
                key=node.key,
                consumed_tokens=node.consumed_tokens,
                tail_pages=node.tail_pages,
                total_bytes=total_bytes,
                prefill_saved_ns=geom.prefill_ns(0, node.consumed_tokens),
                finish_s=finish_s,
            )
        )

    def offer_copyout(node: CheckpointNode, now_s: float) -> None:
        if not offload.enabled or node.key in host_ram:
            return
        if any(c.node_id == node.id for c in inflight):
            return
        if offload.fresh_first_copyout:
            if pinned_copyout_pages() + node.tail_pages <= max_copyout_pinned_pages:
                _enqueue_copyout(node, now_s)
            elif node.id not in deferred_copyouts:
                deferred_copyouts.append(node.id)
        else:
            if node.id not in deferred_copyouts:
                deferred_copyouts.append(node.id)
            advance_copyouts(now_s)

    for req in reqs:
        now_s = req.arrival_s
        advance_copyouts(now_s)
        epoch = cache.new_use_epoch()

        vram_hit = cache.lookup(req.session_id, req.prompt_tokens)
        vram_tokens = vram_hit.consumed_tokens if vram_hit is not None else 0
        host_hit = host_lookup(req.session_id, req.prompt_tokens, vram_tokens)

        restore_ns = 0
        parent_id: Optional[int] = vram_hit.id if vram_hit is not None else None
        effective_tokens = vram_tokens

        if host_hit is not None:
            missing_pages = geom.pages_for_tokens(vram_tokens, host_hit.consumed_tokens)
            restore_bytes = geom.checkpoint_bytes(missing_pages)
            cand_restore_ns = offload.restore_ns(restore_bytes)
            saved_prefill_ns = geom.prefill_ns(vram_tokens, host_hit.consumed_tokens)
            if cand_restore_ns * 2 < saved_prefill_ns:
                host_record_reuse(host_hit.key)
                host_restores += 1
                cache.evict_until(
                    missing_pages + geom.snapshot_backing_pages,
                    1,
                )
                restored = cache.publish(
                    session_id=req.session_id,
                    parent_id=parent_id,
                    consumed_tokens=host_hit.consumed_tokens,
                    role=RetentionRole.ANCHOR,
                    use_epoch=epoch,
                    host_restore_ns=cand_restore_ns,
                )
                cache.touch_hit(restored.id, epoch)
                parent_id = restored.id
                effective_tokens = host_hit.consumed_tokens
                restore_ns = cand_restore_ns
        elif vram_hit is not None:
            cache.touch_hit(vram_hit.id, epoch)

        recompute_ns = geom.prefill_ns(effective_tokens, req.prompt_tokens)
        total_recompute_ns += recompute_ns
        total_restore_ns += restore_ns
        total_prompt_tokens += req.prompt_tokens
        vram_reused_tokens += vram_tokens
        effective_reused_tokens += effective_tokens

        ttft_ms = (recompute_ns + restore_ns) / 1e6
        all_ttft_ms.append(ttft_ms)
        if req.session_class == scenario.target_class:
            target_ttft_ms.append(ttft_ms)
            if req.turn_index > 0:
                target_turns_after_0 += 1
                if effective_tokens == 0:
                    target_full_prefill_misses += 1

        if parent_id is not None and parent_id in cache.nodes:
            cache.pin(parent_id)

        prompt_suffix_pages = geom.pages_for_tokens(effective_tokens, req.prompt_tokens)
        cache.evict_until(prompt_suffix_pages + geom.snapshot_backing_pages, 1)
        anchor_node = cache.publish(
            session_id=req.session_id,
            parent_id=parent_id,
            consumed_tokens=req.prompt_tokens,
            role=RetentionRole.ANCHOR,
            use_epoch=epoch,
        )
        offer_copyout(anchor_node, now_s)

        terminal_tokens = req.prompt_tokens + req.output_tokens
        output_pages = geom.pages_for_tokens(req.prompt_tokens, terminal_tokens)
        if output_pages > 0 or terminal_tokens > req.prompt_tokens:
            cache.evict_until(output_pages + geom.snapshot_backing_pages, 1)
            term_node = cache.publish(
                session_id=req.session_id,
                parent_id=anchor_node.id,
                consumed_tokens=terminal_tokens,
                role=RetentionRole.ENDPOINT,
                use_epoch=epoch,
            )
            offer_copyout(term_node, now_s)

        if parent_id is not None and parent_id in cache.nodes:
            cache.unpin(parent_id)

    return SimulationResult(
        scenario=scenario.name,
        policy=policy.value,
        total_requests=len(reqs),
        total_recompute_s=total_recompute_ns / 1e9,
        total_restore_s=total_restore_ns / 1e9,
        vram_hit_token_frac=(vram_reused_tokens / max(1, total_prompt_tokens)),
        effective_hit_token_frac=(effective_reused_tokens / max(1, total_prompt_tokens)),
        all_p95_ttft_ms=_percentile(all_ttft_ms, 95.0),
        target_p50_ttft_ms=_percentile(target_ttft_ms, 50.0),
        target_p95_ttft_ms=_percentile(target_ttft_ms, 95.0),
        target_full_prefill_misses=target_full_prefill_misses,
        target_turns_after_0=target_turns_after_0,
        abandoned_copyouts=abandoned_copyouts,
        leaf_evictions=cache.leaf_evictions,
        compactions=cache.compactions,
        host_policy=host_policy.value,
        host_evictions=host_evictions,
        host_evicted_bytes=host_evicted_bytes,
        host_restores=host_restores,
    )
