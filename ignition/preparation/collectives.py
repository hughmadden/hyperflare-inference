# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bootstrap coordination of b12x collectives over an established Gloo group."""

import json
import pickle
import struct
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class _CollectiveTuningHeader:
    """Lightweight readiness descriptor exchanged during progress polling."""

    key: object
    ranks: tuple[int, ...]
    step: object


def _all_gather_pickled(group, value, packet, received):
    data = pickle.dumps(value, protocol=pickle.DEFAULT_PROTOCOL)
    outgoing = memoryview(packet.numpy())
    incoming = [memoryview(buf.numpy()) for buf in received]
    capacity = len(outgoing) - 8
    struct.pack_into("<Q", outgoing, 0, len(data))
    if len(data) <= capacity:
        outgoing[8:8 + len(data)] = data
    dist.all_gather(received, packet, group=group)
    sizes = [struct.unpack_from("<Q", buf, 0)[0] for buf in incoming]
    if any(size > capacity for size in sizes):
        states = [None] * len(received)
        dist.all_gather_object(states, value, group=group)
        return states
    return [pickle.loads(buf[8:8 + size]) for buf, size in zip(incoming, sizes, strict=True)]


def host_identity():
    """This boot of this host; ranks sharing it can map each other's memory through CUDA IPC."""
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def create_roce_runtime(group, device, *, max_tokens, pipe_tokens, hidden_size, gather_bytes, core_storage=None,
                        varlen_bytes=0, ring=False, ring_open=False):
    """Allocate RoCEnante for ranks on separate DGX Sparks: BF16 hidden reductions and logit gathers.

    One runtime serves every reduction and gather in rank-serial order. Reductions of up
    to `max_tokens` rows, and at least the two-shot threshold, run one-shot: every rank
    sends its whole payload to every peer, which is fastest for decode rows. Longer
    reductions, up to `pipe_tokens` rows, run as a pipelined two-shot reduce-scatter and
    all-gather, which moves a ring's bytes for prefill chunks.

    With `core_storage`, the pinned region is core host storage at a recorded address and
    the runtime is registered for export, so a native rank can rebuild the transport over it.
    `varlen_bytes` sizes each rank's contribution to variable-length gathers; zero prepares none.
    """
    import flare_heliopause
    from ignition.components import roce

    if any(type(value) is not int or value <= 0 for value in (max_tokens, pipe_tokens, hidden_size, gather_bytes)):
        raise ValueError("RoCE capacities must be positive integers")
    # Below this size the runtime always reduces one-shot (b12x's two-shot threshold is 1 or 2 MiB).
    nbytes = max(max_tokens * hidden_size * 2, 2 << 20)
    pipe_bytes = pipe_tokens * hidden_size * 2
    if nbytes % 16 or pipe_bytes % 16 or gather_bytes % 16:
        raise ValueError("RoCE capacities must occupy complete 16-byte packs")
    import torch

    region = None if core_storage is None else (
        lambda size: core_storage.host_allocate("roce", (size,), torch.uint8).host_view)
    if type(varlen_bytes) is not int or varlen_bytes < 0 or varlen_bytes % 16:
        raise ValueError("variable-length gather capacity must be a nonnegative multiple of 16 bytes")
    # Each host uses the HCAs and per-device GID indices native serving discovers for it, within
    # the devices its `[roce] devices` configuration admits.
    import inspect

    from ignition.cli import environment

    selected = environment.roce_devices()
    traffic_class = environment.roce_traffic_class()
    roce_devices = getattr(flare_heliopause, "roce_devices", None)
    gid_kwargs: dict[str, object]
    if roce_devices is None:
        if selected:
            raise RuntimeError("[roce] devices requires a flare_heliopause build whose roce_devices selects devices")
        gid_kwargs = {"gid_index": flare_heliopause.roce_gid_index()}
    else:
        devices = roce_devices(list(selected)) if selected else roce_devices()
        parameters = inspect.signature(roce.AllReduce.__init__).parameters
        if "gid_indices" in parameters:
            gid_kwargs = {
                "hca_names": [name for name, _ in devices],
                "gid_indices": [gid for _, gid in devices],
            }
        else:
            distinct = sorted({gid for _, gid in devices})
            if len(distinct) > 1:
                raise RuntimeError(
                    f"host RoCE devices use distinct GID indices {distinct} ({devices}); "
                    "RoCE AllReduce must support per-HCA gid_indices"
                )
            gid_kwargs = {"gid_index": distinct[0] if distinct else flare_heliopause.roce_gid_index()}
            if selected:
                # Without hca_names this AllReduce opens every RDMA device on the host, including
                # the ones `[roce] devices` excludes.
                if "hca_names" not in parameters:
                    raise RuntimeError(
                        "[roce] devices requires a RoCE AllReduce that accepts hca_names"
                    )
                gid_kwargs["hca_names"] = [name for name, _ in devices]
    runtime = roce.AllReduce(exchange_group=group, device=device, max_size=nbytes, max_gather_bytes=gather_bytes,
                             pipe_bytes=pipe_bytes, region_allocator=region,
                             traffic_class=traffic_class,
                             **gid_kwargs,
                             ring=ring, **({"ring_open": True} if ring_open else {}),
                             **({"max_varlen_bytes": varlen_bytes} if varlen_bytes else {}))
    if core_storage is not None:
        core_storage.transports.append(runtime)
    return runtime

# RoCEnante kernels poll a peer's flag about once per microsecond and give up after this many
# polls, so a dead peer surfaces as an error instead of a hung kernel. b12x's default of 20
# million polls, about 20 s, suits serving. Compiled warmup's first pass builds and benchmarks each
# forward's Triton kernels between collective launches, and the rank that compiled a forward meets
# its kernels warm while its peer builds them, so one rank can trail the other by minutes within
# one forward. Warmup waits about ten minutes instead; captured graphs keep the serving wait.
WARMUP_SPIN_LIMIT = 600_000_000


@contextmanager
def warmup_wait(runtime, coordinator):
    """Widen `runtime`'s collective wait while compiled forwards warm on ranks spanning hosts.

    The wait is a RoCEnante launch argument, so the widened value applies to warmup launches
    and the value restored on exit is what capture bakes into serving graphs. Runtimes without
    a poll limit, such as PCIe reductions, are left unchanged.
    """
    limit = None if runtime is None or coordinator is None or not coordinator.spans_hosts else getattr(
        runtime, "spin_limit", None)
    if limit is None:
        yield
        return
    runtime.spin_limit = max(limit, WARMUP_SPIN_LIMIT)
    try:
        yield
    finally:
        runtime.spin_limit = limit


def _blocked_operation(state, default_ranks):
    for index in (5, 3, 4, 1):
        value = state[index]
        if value:
            ranks = (getattr(value, "ranks", default_ranks) if index in (5, 3) else
                     getattr(value[0], "ranks", default_ranks) if index == 4 else value[0][1])
            return index, tuple(ranks)
    return None, None


def _rank_can_advance(states, all_ranks, rank, state):
    operation, local_ranks = _blocked_operation(state, all_ranks)
    if operation is None:
        return not state[0]
    if not local_ranks or rank not in local_ranks or any(peer not in all_ranks for peer in local_ranks):
        return True
    members = [peer_state for peer_state, peer_rank in zip(states, all_ranks, strict=True) if peer_rank in local_ranks]
    if any(peer[0] for peer in members):
        return True
    if not all(peer[operation] for peer in members):
        return False
    if operation == 5:
        return not any(
            peer[5] is None
            or getattr(peer[5], "key", None) != getattr(state[5], "key", None)
            or getattr(peer[5], "step", None) != getattr(state[5], "step", None)
            or tuple(peer[5].ranks) != local_ranks
            for peer in members
        )
    if operation == 3:
        return not any(peer[3] is None or tuple(getattr(peer[3], "ranks", all_ranks)) != local_ranks
                       for peer in members)
    if operation == 4:
        return not any({tuple(getattr(contribution, "ranks", all_ranks)) for contribution in peer[4]} != {local_ranks}
                       for peer in members)
    if any(tuple(ranks) != local_ranks for _, ranks in state[1]):
        return True
    return not any(peer[1] != state[1] for peer in members)


def _describe_rank_state(state):
    if state[0]:
        return "done"
    if state[5] is not None:
        return (f"collective_tuning(key={getattr(state[5], 'key', None)!r}, "
                f"step={getattr(state[5], 'step', None)!r}, ranks={getattr(state[5], 'ranks', None)!r})")
    if state[3] is not None:
        return f"cache(ranks={getattr(state[3], 'ranks', None)!r})"
    if state[4]:
        keys = [getattr(item, "key", None) for item in state[4][:3]]
        return f"tuning(keys={keys!r}, count={len(state[4])}, ranks={getattr(state[4][0], 'ranks', None)!r})"
    if state[1]:
        return f"collective(pending={state[1]!r})"
    return "running"


def _format_deadlock(all_ranks, states):
    grouped = {}
    for rank, state in zip(all_ranks, states, strict=True):
        grouped.setdefault(_describe_rank_state(state), []).append(rank)
    return "; ".join(f"ranks {tuple(ranks)}: {label}" for label, ranks in grouped.items())


def _tuning_results(contributions):
    """Select the fastest completed candidate for each sharded tuning race."""
    races = {}
    for item in contributions:
        races.setdefault(item.key, []).append(item)
    results = []
    for key in sorted(races):
        completed = [item for item in races[key] if item.assignment is not None]
        if not completed:
            raise RuntimeError(f"no rank completed a candidate of tuning race {key!r}")
        results.append(min(completed, key=lambda item: (item.latency_us, item.candidate_index)))
    return tuple(results)


def _selected_plan_catalog(requests):
    from b12x.preparation import is_composite_plan, plan_variants
    from .tuning_shards import portable_declaration

    by_name = {request.name: request for request in requests}
    identities = {}

    def identity(name):
        if name not in identities:
            request = by_name[name]
            identities[name] = (portable_declaration(request.plan),
                                tuple(identity(dependency) for dependency in request.dependencies))
        return identities[name]

    entries = []

    def selected(plan, key, name, request_component, variant=()):
        if is_composite_plan(plan):
            for count, child in plan_variants(plan).items():
                selected(child, (key, count), name, request_component, (*variant, count))
        else:
            config = plan.selection.config
            entries.append((plan, key, (name, variant, plan.component_id), request_component,
                            plan.contract.config_payload(config), config))

    for request in requests:
        if request.collective is None:
            selected(request.plan, identity(request.name), request.name, request.plan.component_id)
    return entries


def _stable_declaration_text(value):
    """Portable ordering key for declaration metadata across ranks and processes."""
    if isinstance(value, Mapping):
        return "{" + ",".join(
            f"{json.dumps(str(key))}:{_stable_declaration_text(item)}"
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        ) + "}"
    if isinstance(value, (tuple, list)):
        return "[" + ",".join(_stable_declaration_text(item) for item in value) + "]"
    if isinstance(value, (set, frozenset)):
        return "{" + ",".join(sorted(_stable_declaration_text(item) for item in value)) + "}"
    if isinstance(value, str):
        return json.dumps(value)
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, bytes):
        return "bytes:" + value.hex()
    return f"{type(value).__name__}:{value!r}"


class CollectivePreparation:
    """Authorize matching collective declarations and synchronize kernel entry.

    Local compilation may complete at different times on each rank. This
    coordinator releases a collective only after all group members report the
    same declaration. When the session shards tuning, it also relays b12x's
    two exchanges: every rank's cached selections, which b12x reconciles in
    rank order, and candidate results, selecting the fastest result for each
    race. It is unused after graph handoff.
    """

    def __init__(self, group, *, timeout=timedelta(minutes=2)):
        if dist.get_backend(group) != "gloo":
            raise ValueError("collective preparation requires a Gloo control group")
        self.group = group
        self.ranks = tuple(dist.get_process_group_ranks(group))
        self.control_groups = {self.ranks: group}
        self.operation_ranks = {}
        self._divergent_decl_cohorts = {}
        self._decl_key_members = {}
        self.timeout = timeout
        hosts = [None] * len(self.ranks)
        dist.all_gather_object(hosts, host_identity(), group=group)
        # Each rank's host, in group order; ranks on one host share its CPUs and CUDA IPC.
        self.hosts = tuple(hosts)
        self.local_ranks = self.hosts.count(host_identity())
        self._progress_packet = torch.zeros(2048, dtype=torch.uint8, device="cpu")
        self._progress_received = list(torch.empty((len(self.ranks), 2048), dtype=torch.uint8, device="cpu").unbind())
        self._subgroup_packets = {}

    def _exchange_progress(self, value):
        return _all_gather_pickled(self.group, value, self._progress_packet, self._progress_received)

    def _pack_collective_tuning(self, requirement):
        if requirement is None:
            return None
        ranks = tuple(getattr(requirement, "ranks", ()))
        control_groups = getattr(self, "control_groups", None)
        if control_groups and ranks in control_groups:
            return _CollectiveTuningHeader(
                getattr(requirement, "key", None),
                ranks,
                getattr(requirement, "step", None),
            )
        return requirement

    def _exchange_subgroup_payload(self, value, ranks):
        group = self.control_groups[ranks]
        packets = getattr(self, "_subgroup_packets", None)
        if packets is None:
            packets = {}
            self._subgroup_packets = packets
        buffers = packets.get(ranks)
        if buffers is None:
            packet = torch.zeros(2048, dtype=torch.uint8, device="cpu")
            received = list(torch.empty((len(ranks), 2048), dtype=torch.uint8, device="cpu").unbind())
            buffers = (packet, received)
            packets[ranks] = buffers
        packet, received = buffers
        return tuple(_all_gather_pickled(group, value, packet, received))

    def register_group(self, ranks, group):
        """Retain a control subgroup used by hybrid TP/DCP collective barriers."""
        ranks = tuple(ranks)
        if not ranks or any(rank not in self.ranks for rank in ranks) or ranks in self.control_groups:
            raise ValueError("collective subgroup must be a new nonempty subset of the control ranks")
        self.control_groups[ranks] = group

    def _global_rank(self):
        try:
            return dist.get_rank()
        except (RuntimeError, ValueError):
            return self.ranks[0]

    def _local_index(self):
        return self.ranks.index(self._global_rank())

    def _remember_operation_ranks(self, states):
        """Record each operation's control group for final per-group selection checks."""
        local_rank = self._global_rank()

        def remember(key, ranks):
            ranks = tuple(ranks)
            if local_rank in ranks:
                self.operation_ranks[key] = ranks

        for state in states:
            if type(state[0]) is bool:
                for key, ranks in state[1]:
                    remember(key, ranks)
                if state[5] is not None and getattr(state[5], "key", None) is not None:
                    remember(state[5].key, state[5].ranks)
                for contribution in state[4]:
                    if getattr(contribution, "key", None) is not None and getattr(contribution, "ranks", None) is not None:
                        remember(contribution.key, contribution.ranks)
            else:
                for key, ranks in state[0]:
                    remember(key, ranks)
                if state[1] is not None and getattr(state[1], "key", None) is not None:
                    remember(state[1].key, state[1].ranks)

    def _members(self, states, ranks):
        """Select only the local operation's control group from a TP-wide progress exchange."""
        ranks = tuple(ranks)
        if not ranks or self._global_rank() not in ranks or any(rank not in self.ranks for rank in ranks):
            raise ValueError("collective operation requires a subgroup containing the local rank")
        return [state for state, rank in zip(states, self.ranks, strict=True) if rank in ranks]

    @property
    def spans_hosts(self):
        return len(set(self.hosts)) > 1

    def same_on_every_rank(self, value):
        reference = [value if dist.get_rank() == self.ranks[0] else None]
        dist.broadcast_object_list(reference, src=self.ranks[0], group=self.group)
        matching = torch.tensor(int(value == reference[0]), dtype=torch.int32, device="cpu")
        dist.all_reduce(matching, op=dist.ReduceOp.MIN, group=self.group)
        return bool(matching.item())

    def gather_tuning_metadata(self, produce):
        """Exchange local planning metadata or deliver a failing rank's error to every peer."""
        error = None
        try:
            value = produce()
        except Exception as exc:
            value, error = None, exc
        gathered = [None] * len(self.ranks)
        dist.all_gather_object(gathered, (value, None if error is None else f"{type(error).__name__}: {error}"),
                               group=self.group)
        failures = [(rank, detail) for rank, (_, detail) in zip(self.ranks, gathered, strict=True)
                    if detail is not None]
        if failures:
            raise RuntimeError(f"rank tuning metadata failed: {failures}") from error
        return [item for item, _ in gathered]

    def share_selections(self, cache):
        """Adopt rank zero's cached kernel selections on every rank.

        Ranks on other hosts keep their own tuning caches, and independent races choose
        different kernels for about a quarter of GLM's requests. Compiled forwards bind rank
        zero's scratch layouts, so every rank must run the same selections.
        """
        records = [cache.records if dist.get_rank() == self.ranks[0] else None]
        dist.broadcast_object_list(records, src=self.ranks[0], group=self.group)
        if dist.get_rank() != self.ranks[0]:
            # The session's agreed records, which b12x's own cross-rank reconciliation sets, take
            # precedence over the rank's file. Saving a newly tuned key reloads that file, so
            # replacing only the loaded records would restore the rank's own choices.
            cache.set_agreed_records(records[0])

    def agree_selections(self, selections):
        """Fail before compilation when matching ranks selected different kernels.

        Per-name fallback, declaration-equivalent alias cohorts and rank-unique
        declarations are checked independently, so partially shared aliases
        cannot bypass validation by agreeing one name at a time.
        """
        local = {item["name"]: (item["component"], json.dumps(item["config"], sort_keys=True))
                 for item in selections}
        gathered = [None] * len(self.ranks)
        dist.all_gather_object(gathered, local, group=self.group)
        operation_ranks = getattr(self, "operation_ranks", {})
        cohorts_map = getattr(self, "_divergent_decl_cohorts", {})
        members_map = getattr(self, "_decl_key_members", {})
        differing = set()
        cohort_differing = set()
        for name, (component, _) in local.items():
            ranks = operation_ranks.get(name, self.ranks)
            positions = [index for index, rank in enumerate(self.ranks) if rank in ranks]
            present = [index for index in positions if name in gathered[index]]
            if not present:
                continue
            cohorts = cohorts_map.get((name, component))
            component_matches = all(
                gathered[index][name][0] == component for index in present
            )
            if cohorts is None or any(index not in cohorts for index in present) or not component_matches:
                if len(present) < 2:
                    continue
                root = gathered[present[0]]
                for index in present[1:]:
                    if root[name] != gathered[index][name]:
                        differing.add(name)
                continue
            if all(cohorts[index][2] for index in present):
                # Name-fallback components (ordinary uneven tails, including aliased
                # ones) must agree on every rank, even when only rank zero carries a
                # unique declaration and the shared declaration cohort matches itself.
                # Keep validating declaration-equivalent alias cohorts below so each
                # name agreeing with itself cannot hide an intra-rank alias conflict.
                root = gathered[present[0]]
                if any(root[name] != gathered[index][name] for index in present[1:]):
                    cohort_differing.add(name)
            position_set = set(positions)
            checked_sigs = set()
            for index in present:
                sig, _, _ = cohorts[index]
                if sig in checked_sigs:
                    continue
                checked_sigs.add(sig)
                members = [
                    (pos, member_name, member_comp)
                    for pos, member_name, member_comp in members_map.get(sig, ())
                    if pos in position_set
                    and member_comp == component
                    and member_name in gathered[pos]
                ]
                if not members:
                    continue
                root_pos, root_name, _ = members[0]
                root_selection = gathered[root_pos][root_name]
                if any(
                    root_selection != gathered[other_pos][other_name]
                    for other_pos, other_name, _ in members[1:]
                ):
                    cohort_differing.add(name)
                    break
            if name in cohort_differing:
                continue
            unique_positions = [index for index in present if cohorts[index][1]]
            if unique_positions:
                home_value = gathered[present[0]][name]
                if any(gathered[index][name] != home_value for index in unique_positions):
                    cohort_differing.add(name)
        if cohort_differing:
            all_differing = sorted(differing | cohort_differing)
            raise RuntimeError(
                f"{len(all_differing)} kernel selections differ across matching rank cohorts, "
                f"such as {all_differing[:3]}; preparing again reconciles shared tuning decisions"
            )
        differing = sorted(differing)
        if differing:
            raise RuntimeError(f"{len(differing)} kernel selections differ from rank zero's, such as "
                               f"{differing[:3]}; preparing again adopts rank zero's tuning decisions")

    def reconcile_selections(self, requests):
        """Choose one actual configuration for matching requests or declarations across ranks.

        Declaration-equivalent aliases are grouped as b12x's preparation session
        coalesces them and reconciled with cross-rank declaration cohorts. Each
        connected component chooses one configuration in canonical rank-first
        order, independent of input request order. Shared-name fallback applies
        only when every shared name in the component uses it; candidate targets
        are then ordered by their canonical home record so rank zero keeps
        precedence and a later rank-local or partially shared alias cannot
        override an earlier target. Rotated declaration cohorts remain anchored
        by shared declaration keys. Shared-plan bindings are checked for every
        associated target before changes are returned.
        """
        self._divergent_decl_cohorts = {}
        self._decl_key_members = {}
        from b12x.preparation import declaration_key, expand_requests

        entries = _selected_plan_catalog(requests)
        expanded, _ = expand_requests(tuple(requests))
        alias_groups = {}
        dependency_keys = {}
        for request in expanded:
            dependencies = tuple(
                dict.fromkeys(dependency_keys[name] for name in request.dependencies)
            )
            ranks = None if request.collective is None else tuple(request.collective.ranks)
            group_key = (declaration_key(request.plan), dependencies, ranks)
            dependency_keys[request.name] = group_key
            alias_groups.setdefault(group_key, len(alias_groups))
        entry_groups = {}
        for request in expanded:
            parts = request.name.split("/m")
            root = parts[0]
            try:
                counts = tuple(int(part) for part in parts[1:]) if len(parts) > 1 else ()
            except ValueError:
                root = request.name
                counts = ()
            group_key = (
                declaration_key(request.plan),
                tuple(
                    dict.fromkeys(dependency_keys[name] for name in request.dependencies)
                ),
                None if request.collective is None else tuple(request.collective.ranks),
            )
            entry_groups.setdefault(
                (id(request.plan), root, counts, request.plan.component_id), set()
            ).add(alias_groups[group_key])
        plan_slots = {}
        local = []
        for plan, decl_key, name_key, request_component, payload, config in entries:
            slot = plan_slots.setdefault(id(plan), len(plan_slots))
            entry_key = (
                id(plan),
                name_key[0],
                tuple(name_key[1]),
                name_key[2],
            )
            local.append(
                (
                    decl_key,
                    name_key,
                    request_component,
                    payload,
                    config,
                    slot,
                    tuple(sorted(entry_groups.get(entry_key, ()))),
                )
            )
        gathered = [None] * len(self.ranks)
        dist.all_gather_object(gathered, local, group=self.group)

        def canonical_key(entry):
            decl_key, name_key, request_component, _, _, _, _ = entry
            name, variant, child_component = name_key
            return (
                name,
                tuple(variant),
                child_component,
                request_component,
                _stable_declaration_text(decl_key),
            )

        records = []
        for rank_pos, rank_entries in enumerate(gathered):
            for local_idx in sorted(
                range(len(rank_entries)), key=lambda idx: canonical_key(rank_entries[idx])
            ):
                decl_key, name_key, request_component, payload, config, slot, groups = (
                    rank_entries[local_idx]
                )
                records.append(
                    {
                        "rank_pos": rank_pos,
                        "local_idx": local_idx,
                        "decl_key": decl_key,
                        "name_key": name_key,
                        "request_component": request_component,
                        "payload": payload,
                        "config": config,
                        "slot": slot,
                        "groups": groups,
                    }
                )
        # Assign canonical index explicitly to preserve rank order then canonical order.
        for order, record in enumerate(records):
            record["order"] = order

        decl_participants = {}
        name_participants = {}
        for rank_entries in gathered:
            seen_decl, seen_name = set(), set()
            for decl_key, name_key, *_ in rank_entries:
                if decl_key not in seen_decl:
                    seen_decl.add(decl_key)
                    decl_participants[decl_key] = decl_participants.get(decl_key, 0) + 1
                if name_key not in seen_name:
                    seen_name.add(name_key)
                    name_participants[name_key] = name_participants.get(name_key, 0) + 1
        common_decl = {key for key, count in decl_participants.items() if count > 1}
        common_name = {key for key, count in name_participants.items() if count > 1}

        chosen_decl = {}
        chosen_name = {}
        chosen_name_order = {}
        chosen_name_home = {}
        name_decls = {}
        request_name_ranks = {}
        for record in records:
            chosen_decl.setdefault(record["decl_key"], (record["payload"], record["config"]))
            if record["name_key"] not in chosen_name:
                chosen_name[record["name_key"]] = (record["payload"], record["config"])
                chosen_name_order[record["name_key"]] = record["order"]
                chosen_name_home[record["name_key"]] = record["rank_pos"]
            name_decls.setdefault(record["name_key"], set()).add(record["decl_key"])
            request_name_ranks.setdefault(record["name_key"][0], set()).add(record["rank_pos"])
        common_request_name = {
            name for name, ranks in request_name_ranks.items() if len(ranks) > 1
        }

        def uses_chosen_name(name_key):
            if name_key not in common_name:
                return False
            decls = name_decls[name_key]
            return len(decls) == 1 or not (decls <= common_decl)

        parent = list(range(len(records)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first, second):
            first_root, second_root = find(first), find(second)
            if first_root != second_root:
                parent[second_root] = first_root

        by_decl = {}
        by_rank_group = {}
        for index, record in enumerate(records):
            by_decl.setdefault(record["decl_key"], []).append(index)
            for group in record["groups"]:
                by_rank_group.setdefault((record["rank_pos"], group), []).append(index)
        for indices in (*by_decl.values(), *by_rank_group.values()):
            for index in indices[1:]:
                union(indices[0], index)

        components = {}
        for index in range(len(records)):
            components.setdefault(find(index), []).append(index)
        component_targets = {}
        component_name_fallback = {}
        for root, indices in components.items():
            ordered = sorted(indices, key=lambda index: records[index]["order"])
            component_names = {records[index]["name_key"] for index in ordered}
            shared_names = {name for name in component_names if name in common_name}
            # Ordinary uneven tails reconcile by shared request-name fallback, but
            # every candidate target carries its canonical record order: a later name
            # or rank-local alias can never override an earlier rank-zero declaration
            # or shared-name target (for example a partially shared alias z that is
            # declaration-equivalent to x/y and appears first on nonzero ranks).
            # Rotated multi-name components (whose shared names include
            # declaration-only cohorts) remain declaration anchored.
            if shared_names and all(uses_chosen_name(name) for name in shared_names):
                candidates = [
                    (chosen_name_order[name], *chosen_name[name])
                    for name in shared_names
                ]
                candidates.extend(
                    (
                        records[index]["order"],
                        records[index]["payload"],
                        records[index]["config"],
                    )
                    for index in ordered
                )
                candidates.sort(key=lambda item: item[0])
                _, payload, config = candidates[0]
                home_ranks = {chosen_name_home[name] for name in shared_names}
                local_names = component_names - shared_names
                local_conflict = any(
                    records[index]["name_key"] in local_names
                    and (
                        records[index]["name_key"][0] in common_request_name
                        or (
                            records[index]["rank_pos"] in home_ranks
                            and records[index]["payload"] != payload
                        )
                    )
                    for index in ordered
                )
                if not local_conflict:
                    component_targets[root] = (payload, config)
                    component_name_fallback[root] = True
                    continue
            anchored = [
                index for index in ordered
                if records[index]["decl_key"] in common_decl
            ]
            if anchored:
                target_index = anchored[0]
                target = chosen_decl[records[target_index]["decl_key"]]
            else:
                named = [
                    index for index in ordered
                    if uses_chosen_name(records[index]["name_key"])
                ]
                if named:
                    target_index = named[0]
                    target = chosen_name[records[target_index]["name_key"]]
                else:
                    first = ordered[0]
                    target = (records[first]["payload"], records[first]["config"])
            component_targets[root] = target
            component_name_fallback[root] = False

        changed = any(
            record["payload"] != component_targets[find(index)][0]
            for index, record in enumerate(records)
        )
        # Check every target associated with each local shared Plan before filtering
        # unchanged records: an initially matching binding must not hide a conflict with
        # another declaration cohort bound to the same Plan object.
        plan_targets = {}
        for index, record in enumerate(records):
            if record["rank_pos"] != self._local_index():
                continue
            plan = entries[record["local_idx"]][0]
            target_payload, config = component_targets[find(index)]
            computed_payload = plan.contract.config_payload(config)
            previous_payload = plan_targets.get(record["slot"])
            if previous_payload is None:
                plan_targets[record["slot"]] = computed_payload
            elif previous_payload != computed_payload:
                raise ValueError("one plan has conflicting rank-shared configurations")
        configs = {}
        for index, record in enumerate(records):
            target_payload, config = component_targets[find(index)]
            if record["payload"] == target_payload:
                continue
            if record["rank_pos"] != self._local_index():
                continue
            plan = entries[record["local_idx"]][0]
            if plan in configs and plan.contract.config_payload(configs[plan]) != target_payload:
                raise ValueError("one plan has conflicting rank-shared configurations")
            configs[plan] = config

        # Publish declaration-cohort metadata only after conflict checks succeed.
        record_fallback = {}
        for index in range(len(records)):
            record_fallback[index] = component_name_fallback[find(index)]
        record_by_position = {
            (record["rank_pos"], record["local_idx"]): index
            for index, record in enumerate(records)
        }
        rank_request_decls = []
        for rank_pos, rank_entries in enumerate(gathered):
            by_request = {}
            for local_idx, (decl_key, name_key, request_component, *_rest) in enumerate(rank_entries):
                _, variant, child_component = name_key
                record_index = record_by_position[(rank_pos, local_idx)]
                by_request.setdefault((name_key[0], request_component), []).append(
                    (
                        variant,
                        child_component,
                        decl_key,
                        record_fallback[record_index],
                    )
                )
            rank_request_decls.append({
                req_key: (
                    tuple(sorted(
                        ((variant, child, decl) for variant, child, decl, _ in items),
                        key=lambda item: (item[0], item[1], _stable_declaration_text(item[2])),
                    )),
                    all(fallback for *_, fallback in items),
                )
                for req_key, items in by_request.items()
            })
        cohorts = {}
        members = {}
        for rank_pos, by_request in enumerate(rank_request_decls):
            for req_key, (decl_sig, name_fallback) in by_request.items():
                has_unique = any(
                    decl_participants.get(decl_key, 0) <= 1
                    for _, _, decl_key in decl_sig
                )
                cohorts.setdefault(req_key, {})[rank_pos] = (
                    decl_sig, has_unique, name_fallback
                )
                members.setdefault(decl_sig, []).append(
                    (rank_pos, req_key[0], req_key[1])
                )
        self._divergent_decl_cohorts = cohorts
        self._decl_key_members = members
        return configs, changed

    def __call__(self, progress):
        if progress.ready_cache is not None or progress.ready_tuning:
            raise ValueError("collective preparation does not shard tuning candidates")
        pending = tuple((item.key, item.ranks) for item in progress.ready_collectives)
        local_tuning = progress.ready_collective_tuning
        local = (pending, self._pack_collective_tuning(local_tuning))
        states = self._exchange_progress(local)
        self._remember_operation_ranks(states)
        if not all(item[0] or item[1] is not None for item in states):
            return None
        if all(item[1] is not None for item in states):
            local_entry = states[self._local_index()][1]
            local_ranks = tuple(local_entry.ranks)
            members = self._members(states, local_ranks)
            values = tuple(item[1] for item in members)
            if any(
                getattr(item, "key", None) != getattr(local_entry, "key", None)
                or getattr(item, "step", None) != getattr(local_entry, "step", None)
                or tuple(item.ranks) != local_ranks
                for item in values
            ):
                return None
            if isinstance(local_entry, _CollectiveTuningHeader):
                return self._exchange_subgroup_payload(local_tuning, local_ranks)
            return values
        local = states[self._local_index()][0]
        ranks = local[0][1]
        states = [item[0] for item in self._members(states, ranks)]
        if any(state != local for state in states):
            raise RuntimeError(f"collective preparation declarations differ across ranks: {states}")
        key, _ = local[0]
        return key

    def prepare(self, session, requests, *, progress=None, autotune=None, selected_configs=None):
        """Drive a mixed local/collective job until every rank has finished.

        A finished rank must still exchange readiness while its peers compile
        or finish local work. Returning on local completion can strand peers in
        their next control-group exchange.
        """
        job = None
        state = None
        error = None
        authorization = {"collective_key": None}
        try:
            while True:
                try:
                    if job is None:
                        options = {} if selected_configs is None else {"selected_configs": selected_configs}
                        job = session.begin(requests, autotune=autotune, **options)
                    if state is None or not state.done:
                        state = job.advance(**authorization)
                        if progress is not None:
                            progress(state)
                except Exception as exc:  # noqa: BLE001 - Every rank must receive preparation failures.
                    error = exc
                pending = () if state is None else tuple((item.key, item.ranks) for item in state.ready_collectives)
                local_tuning = None if state is None else state.ready_collective_tuning
                local = (state is not None and state.done, pending,
                         None if error is None else f"{type(error).__name__}: {error}",
                         None if state is None else state.ready_cache, () if state is None else tuple(state.ready_tuning),
                         self._pack_collective_tuning(local_tuning))
                states = self._exchange_progress(local)
                self._remember_operation_ranks(states)
                failures = [(rank, item[2]) for rank, item in zip(self.ranks, states, strict=True) if item[2] is not None]
                if failures:
                    raise RuntimeError(f"rank preparation failed: {failures}") from error
                if all(item[0] for item in states):
                    return job.result()
                authorization = {"collective_key": None}
                local = states[self._local_index()]
                operation, local_ranks = _blocked_operation(local, self.ranks)
                if operation is None:
                    if local[0]:
                        for item in states:
                            peer_operation, ranks = _blocked_operation(item, self.ranks)
                            if peer_operation is not None and self._global_rank() in ranks:
                                raise RuntimeError("a rank finished before its peer's collective declaration")
                        if not any(_rank_can_advance(states, self.ranks, rank, item)
                                   for rank, item in zip(self.ranks, states, strict=True)):
                            raise RuntimeError(
                                f"collective preparation deadlocked across ranks: {_format_deadlock(self.ranks, states)}")
                    continue
                members = self._members(states, local_ranks)
                def busy(item):
                    return item[1] or item[3] is not None or item[4] or item[5] is not None
                if any(item[0] for item in members) and any(busy(item) for item in members):
                    raise RuntimeError("a rank finished before its peer's collective declaration")
                ready = all(item[operation] for item in members)
                if ready and operation == 5:
                    if not any(
                        item[5] is None
                        or getattr(item[5], "key", None) != getattr(local[5], "key", None)
                        or getattr(item[5], "step", None) != getattr(local[5], "step", None)
                        or tuple(item[5].ranks) != local_ranks
                        for item in members
                    ):
                        if isinstance(local[5], _CollectiveTuningHeader):
                            authorization = {
                                "collective_tuning": self._exchange_subgroup_payload(local_tuning, local_ranks)
                            }
                        else:
                            authorization = {"collective_tuning": tuple(item[5] for item in members)}
                elif ready and operation == 3:
                    if not any(item[3] is None or tuple(getattr(item[3], "ranks", self.ranks)) != local_ranks
                               for item in members):
                        # Each operation reconciles its own group's cached selections, first rank first.
                        authorization = {"cache": tuple(item[3] for item in members)}
                elif ready and operation == 4:
                    contributions = [item[4] for item in members]
                    if not any({tuple(getattr(contribution, "ranks", self.ranks)) for contribution in group} != {local_ranks}
                               for group in contributions):
                        races = [sorted(contribution.key for contribution in group) for group in contributions]
                        if any(keys != races[0] for keys in races[1:]):
                            reference = set(races[0])
                            counts = dict(zip(local_ranks, map(len, races), strict=True))
                            differences = {}
                            for rank, keys in zip(local_ranks[1:], races[1:], strict=True):
                                missing, extra = reference - set(keys), set(keys) - reference
                                if missing or extra:
                                    differences[rank] = {"missing": len(missing), "extra": len(extra),
                                                         "examples": sorted(missing | extra)[:2]}
                            raise RuntimeError(f"tuning races differ across ranks: counts={counts}, differences={differences}")
                        results = _tuning_results(contribution for group in contributions for contribution in group)
                        authorization = {"tuning": results[0] if len(results) == 1 else results}
                elif ready:
                    if any(tuple(ranks) != local_ranks for _, ranks in local[1]):
                        raise ValueError("collective declaration mixes incompatible control groups")
                    if not any(item[1] != local[1] for item in members):
                        authorization = {"collective_key": local[1][0][0]}
                if authorization == {"collective_key": None} and not any(
                        _rank_can_advance(states, self.ranks, rank, item)
                        for rank, item in zip(self.ranks, states, strict=True)):
                    raise RuntimeError(
                        f"collective preparation deadlocked across ranks: {_format_deadlock(self.ranks, states)}")
        except BaseException as failure:
            try:
                if job is not None:
                    if state is not None and state.done:
                        job.result().close()
                    else:
                        job.close()
            except BaseException as cleanup:  # noqa: BLE001 - Preserve the distributed failure.
                failure.add_note(f"preparation cleanup failed: {cleanup!r}")
            raise

    def barrier(self, key, ranks):
        ranks = tuple(ranks)
        if ranks not in self.control_groups:
            raise ValueError(f"collective {key!r} does not span its control group")
        dist.monitored_barrier(group=self.control_groups[ranks], timeout=self.timeout, wait_all_ranks=True)
