# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for heterogeneous TuningCohort preparation and per-rank host assignments."""

from __future__ import annotations

import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from b12x.preparation import (
    CollectiveRequirement,
    DeviceIdentity,
    Knob,
    MemoryRequirements,
    Plan,
    TuningContract,
)

from ignition.preparation.tuning import RecordedPreparationSession
from ignition.preparation.tuning_cohorts import (
    build_tuning_cohorts,
    cohort_for_rank,
    partition_cross_cohort_requests,
)


SM120 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")


def _req(name: str, size: int, *, collective_ranks=None, dependencies=()):
    contract = TuningContract(
        component_id="test.cohort",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"size"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"size": q},
        encode_config=lambda c: {"width": c},
        decode_config=lambda d: d["width"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 1,
        knobs=(Knob(name="width", values=(1, 2)),),
    )
    plan = Plan(
        contract=contract,
        query=size,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    collective = (
        None if collective_ranks is None else CollectiveRequirement(name, tuple(collective_ranks))
    )
    return plan.request(
        name=name,
        dependencies=dependencies,
        prepare_call=lambda s: None,
        benchmark_call=lambda s: None,
        collective=collective,
    )


def _mark_selected(req, config=1, source="autotuned"):
    object.__setattr__(
        req.plan,
        "_prepared",
        SimpleNamespace(closed=False, selection=SimpleNamespace(source=source, config=config)),
    )


def test_build_tuning_cohorts_and_cross_cohort_partition():
    cohorts = build_tuning_cohorts(
        [
            (0, SM120, False),
            (1, SM121, True),
            (2, SM121, True),
        ]
    )
    assert len(cohorts) == 2
    assert cohorts[0].ranks == (0,)
    assert cohorts[0].is_integrated is False
    assert cohorts[1].ranks == (1, 2)
    assert cohorts[1].is_integrated is True
    assert cohort_for_rank(cohorts, 0).cohort_id == cohorts[0].cohort_id
    assert cohort_for_rank(cohorts, 2).cohort_id == cohorts[1].cohort_id

    local_a = _req("attn", 32)
    cross_op = _req("hub_spoke_exchange", 64, collective_ranks=(0, 1, 2))
    dep_on_cross = _req("after_exchange", 64, dependencies=("hub_spoke_exchange",))
    peer_local_coll = _req("peer_only_coll", 32, collective_ranks=(1, 2))

    # For cohort (0,), peer_only_coll spans outside (0,) so it stays cross-cohort.
    local0, cross0 = partition_cross_cohort_requests(
        (local_a, cross_op, dep_on_cross, peer_local_coll), (0,)
    )
    assert [r.name for r in local0] == ["attn"]
    assert {r.name for r in cross0} == {"hub_spoke_exchange", "after_exchange", "peer_only_coll"}

    # For cohort (1, 2), peer_only_coll stays cohort-local while hub_spoke_exchange is cross-cohort.
    local12, cross12 = partition_cross_cohort_requests(
        (local_a, cross_op, dep_on_cross, peer_local_coll), (1, 2)
    )
    assert {r.name for r in local12} == {"attn", "peer_only_coll"}
    assert {r.name for r in cross12} == {"hub_spoke_exchange", "after_exchange"}


@pytest.mark.parametrize("rank,is_integrated,device_id,expected_shard_calls,expected_shared_cache", [
    (0, False, SM120, [], False),
    (1, True, SM121, [(1, (1, 2)), (0, (0,)), (1, (1, 2))], True),
    (2, True, SM121, [(2, (1, 2)), (0, (0,)), (2, (1, 2))], True),
])
def test_heterogeneous_tune_isolates_cohorts_and_matches_cross_cohort_jobs(
    monkeypatch, rank, is_integrated, device_id, expected_shard_calls, expected_shared_cache
):
    local_req = _req("moe_local" if rank > 0 else "attn_local", 32)
    cross_req = _req("hub_spoke_dispatch", 64, collective_ranks=(0, 1, 2))
    _mark_selected(local_req, config=1)
    _mark_selected(cross_req, config=1)

    events = []
    shard_calls = []

    class _FakeSubCoord:
        def __init__(self, ranks):
            self.ranks = tuple(ranks)
            self._progress_received = [None] * len(ranks)

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("sub_prepare", self.ranks, tuple(r.name for r in job)))
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def tuning_cancelled(self, local):
            events.append(("sub_cancel_vote", self.ranks))
            return bool(local)

    class _FakeCoordinator:
        ranks = (0, 1, 2)
        local_ranks = 1
        spans_hosts = True
        group = "world-group"

        def gather_tuning_metadata(self, produce):
            val = produce()
            # Simulate world-wide metadata for cohort discovery vs cross-cohort catalog.
            if isinstance(val, tuple) and len(val) == 3 and isinstance(val[2], bool):
                return [(0, SM120, False), (1, SM121, True), (2, SM121, True)]
            return [val, val, val]

        def ensure_all_subgroups(self, cohorts):
            events.append(("ensure_all_subgroups", tuple(tuple(c.ranks) for c in cohorts)))

        def ensure_subgroup(self, ranks):
            return None if len(ranks) == 1 else f"subgroup-{ranks}"

        def subgroup_coordinator(self, ranks):
            return _FakeSubCoord(ranks)

        def cohort_same_on_every_rank(self, ranks, value):
            events.append(("cohort_same", ranks))
            return True

        def cohort_share_selections(self, ranks, cache):
            events.append(("cohort_share", ranks, cache))

        def share_selections(self, cache):
            raise AssertionError("global share_selections must not broadcast SM120 cache to SM121")

        def cohort_reconcile_selections(self, ranks, reqs):
            events.append(("cohort_reconcile", ranks, tuple(r.name for r in reqs)))
            return {}, False

        def reconcile_selections(self, reqs):
            events.append(("world_reconcile", tuple(r.name for r in reqs)))
            return {}, False

        def cohort_agree_selections(self, ranks, selections):
            events.append(("cohort_agree", ranks, [s["name"] for s in selections]))

        def agree_selections(self, selections):
            events.append(("world_agree", [s["name"] for s in selections]))

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("coord_prepare", self.ranks, tuple(r.name for r in job)))
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def tuning_cancelled(self, local):
            return bool(local)

    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="RTX 5090" if rank == 0 else "GB10", is_integrated=is_integrated),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20))

    import b12x.preparation as b12x_prep

    def fake_base_prepare(self, job, *, progress=None, autotune=None):
        events.append(("local_prepare", tuple(r.name for r in job)))
        return SimpleNamespace(
            coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
            rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
            parent_triton_compilations=0, close=lambda: None,
        )

    monkeypatch.setattr(b12x_prep.PreparationSession, "prepare", fake_base_prepare)

    reserve_args = []
    session = object.__new__(RecordedPreparationSession)
    session._thread = threading.get_ident()
    session._job = None
    session.state = "READY"
    session.session_id = 0
    session._deferred_results = []
    session._require_collecting = lambda: None
    session._recorded_requests = {local_req.name: local_req, cross_req.name: cross_req}
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = _FakeCoordinator()
    session.device = SimpleNamespace(ordinal=0, identity=device_id)
    session.selection_cache = lambda: f"cache-{rank}"

    # Exercise the real b12x shard validator directly.
    def checked_configure_shard(sr, srs):
        b12x_prep.PreparationSession.configure_tuning_shard(session, sr, srs)
        shard_calls.append((sr, tuple(srs)))

    session.configure_tuning_shard = checked_configure_shard
    session._reserve_scratch = lambda reqs, **kw: reserve_args.append(kw) or {}
    session.requested_compile_workers = None
    session.compile_workers = 1
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()

    assert shard_calls == expected_shard_calls
    assert ("ensure_all_subgroups", ((0,), (1, 2))) in events
    if expected_shared_cache:
        assert ("cohort_share", (1, 2), f"cache-{rank}") in events
        assert ("cohort_agree", (1, 2), ["moe_local"]) in events
        assert ("sub_prepare", (1, 2), ("moe_local",)) in events
        assert reserve_args[0] == {"cohort_group": "subgroup-(1, 2)", "cohort_single": False}
    else:
        assert not any(e[0] == "cohort_share" for e in events)
        assert ("local_prepare", ("attn_local",)) in events
        assert reserve_args[0] == {"cohort_group": None, "cohort_single": True}
    # Cross-cohort collective runs over world group and participates in world agreement.
    assert ("coord_prepare", (0, 1, 2), ("hub_spoke_dispatch",)) in events
    assert ("world_reconcile", ("hub_spoke_dispatch",)) in events
    assert ("world_agree", ["hub_spoke_dispatch"]) in events


def test_heterogeneous_autotune_off_still_discovers_cohorts_and_matches_cross_cohort(monkeypatch):
    reqs = [_req(f"c{i}", 16, collective_ranks=(0, 1, 2)) for i in range(97)]
    for req in reqs:
        _mark_selected(req, config=1, source="default")

    events = []

    class _FakeSubCoord:
        def __init__(self, ranks):
            self.ranks = tuple(ranks)
            self._progress_received = [None] * len(ranks)

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("sub_prepare", self.ranks, len(job), autotune))
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def tuning_cancelled(self, local):
            return bool(local)

    class _FakeCoord:
        ranks = (0, 1, 2)
        local_ranks = 1
        spans_hosts = True
        group = "world-group"

        def gather_tuning_metadata(self, produce):
            val = produce()
            if isinstance(val, tuple) and len(val) == 3 and isinstance(val[2], bool):
                return [(0, SM120, False), (1, SM121, True), (2, SM121, True)]
            return [val, val, val]

        def ensure_all_subgroups(self, cohorts):
            events.append(("ensure_all_subgroups", tuple(tuple(c.ranks) for c in cohorts)))

        def ensure_subgroup(self, ranks):
            return None if len(ranks) == 1 else f"subgroup-{ranks}"

        def subgroup_coordinator(self, ranks):
            return _FakeSubCoord(ranks)

        def reconcile_selections(self, reqs):
            events.append(("world_reconcile", len(reqs)))
            return {}, False

        def agree_selections(self, selections):
            events.append(("world_agree", len(selections)))

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("world_prepare", len(job), autotune))
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def tuning_cancelled(self, local):
            return bool(local)

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="RTX 5090", is_integrated=False),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20))

    session = object.__new__(RecordedPreparationSession)
    session._thread = threading.get_ident()
    session._job = None
    session.state = "READY"
    session.session_id = 0
    session._deferred_results = []
    session._require_collecting = lambda: None
    session._recorded_requests = {r.name: r for r in reqs}
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = False
    session._coordinator = _FakeCoord()
    session.device = SimpleNamespace(ordinal=0, identity=SM120)
    session._reserve_scratch = lambda reqs, **kw: {}
    session.requested_compile_workers = None
    session.compile_workers = 1
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "off"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()

    assert ("ensure_all_subgroups", ((0,), (1, 2))) in events
    assert ("world_prepare", 97, False) in events
    assert ("world_agree", 97) in events


def test_roce_tuning_contracts_schema_v23_fabric_identity_and_executable_candidates():
    from ignition.components.roce import _hub_spoke_tuning, _preparation, _tuning

    assert _tuning.TUNING.query_schema_version == 23
    assert _tuning.TUNING.config_schema_version == 23
    assert _hub_spoke_tuning.HUB_SPOKE_TUNING.query_schema_version == 23
    assert _hub_spoke_tuning.HUB_SPOKE_TUNING.config_schema_version == 23

    fake_rt = SimpleNamespace(
        _threads=256,
        _layout=SimpleNamespace(slots=2, flag_stride=128, max_chunks=64, varlen_max_chunks=0),
        rail_count=2,
        traffic_class=42,
        link_speed_gbps=200,
        max_size=2 << 20,
        pipe_bytes=16 << 20,
        max_varlen_bytes=0,
        world_size=2,
        rank=0,
        ring=False,
        ring_open=False,
        hca_names=("mlx5_0", "mlx5_1"),
    )
    q1 = _preparation.query_from_runtime(
        fake_rt,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",), "payload_bytes": 4096, "token_count": 8},
        topology="roce_rdma",
        peer_hosts=("node-a", "node-b"),
    )
    assert q1.setup["traffic_class"] == 42
    assert q1.setup["link_speed_gbps"] == 200

    # Changing traffic class, link speed, or peer identities must change signature and bucket.
    fake_rt_tc = SimpleNamespace(**{**fake_rt.__dict__, "traffic_class": 106})
    q_tc = _preparation.query_from_runtime(
        fake_rt_tc,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",), "payload_bytes": 4096, "token_count": 8},
        topology="roce_rdma",
        peer_hosts=("node-a", "node-b"),
    )
    q_peers = _preparation.query_from_runtime(
        fake_rt,
        surface="AllReduce.all_reduce",
        call={"dtypes": ("bfloat16",), "payload_bytes": 4096, "token_count": 8},
        topology="roce_rdma",
        peer_hosts=("node-a", "node-c"),
    )
    sig1 = _tuning.TUNING.collective_signature(q1)
    assert sig1 != _tuning.TUNING.collective_signature(q_tc)
    assert sig1 != _tuning.TUNING.collective_signature(q_peers)
    b1 = _tuning.TUNING.collective_bucket(q1)
    assert b1.identity != _tuning.TUNING.collective_bucket(q_tc).identity
    assert b1.identity != _tuning.TUNING.collective_bucket(q_peers).identity

    # Unimplemented rail/poll-backoff variations are excluded from the search space.
    space = _tuning.TUNING.parameters(q1, None)
    by_name = {k.name: tuple(k.values) for k in space.knobs}
    assert by_name["rail_mode"] == ("dual_stripe",)
    assert by_name["poll_backoff_ns"] == (0,)
    assert by_name["algorithm"] == ("oneshot", "twoshot")
    with pytest.raises(ValueError, match="poll_backoff_ns"):
        _tuning.TUNING.validate_config(
            q1, _tuning.RoceConfig(rail_mode="dual_stripe", poll_backoff_ns=32), None
        )
    with pytest.raises(ValueError, match="rail_mode"):
        _tuning.TUNING.validate_config(q1, _tuning.RoceConfig(rail_mode="single_rail"), None)


def test_subgroup_coordinator_sizes_progress_buffers_without_mutating_world(monkeypatch):
    from ignition.preparation import collectives

    created = []
    monkeypatch.setattr(collectives, "host_identity", lambda: "host-0")
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: [0, 1, 2])
    monkeypatch.setattr(dist, "all_gather_object", lambda out, val, group=None: out.__setitem__(slice(None), [val, val, val]))
    monkeypatch.setattr(dist, "new_group", lambda ranks, backend=None, timeout=None: created.append(tuple(ranks)) or f"g-{tuple(ranks)}")

    world = collectives.CollectivePreparation("world")
    assert len(world._progress_received) == 3
    sub = world.subgroup_coordinator((1, 2))
    assert created == [(1, 2)]
    assert world.ranks == (0, 1, 2)
    assert world.group == "world"
    assert sub.ranks == (1, 2)
    assert sub.group == "g-(1, 2)"
    assert len(sub._progress_received) == 2
    assert len(world._progress_received) == 3


def test_cohort_reconciliation_votes_on_cohort_group_not_world(monkeypatch):
    local_req = _req("moe_local", 32)
    _mark_selected(local_req, config=1)
    events = []

    class _SubCoord:
        ranks = (1, 2)

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("sub_reconcile_prepare", tuple(r.name for r in job)))
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def tuning_cancelled(self, local):
            events.append(("sub_cancel_vote", self.ranks))
            return False

    class _WorldCoord:
        ranks = (0, 1, 2)
        local_ranks = 1
        spans_hosts = True
        group = "world"

        def gather_tuning_metadata(self, produce):
            val = produce()
            if isinstance(val, tuple) and len(val) == 3 and isinstance(val[2], bool):
                return [(0, SM120, False), (1, SM121, True), (2, SM121, True)]
            return [val, val, val]

        def ensure_all_subgroups(self, cohorts):
            pass

        def ensure_subgroup(self, ranks):
            return "sub-12"

        def subgroup_coordinator(self, ranks):
            return _SubCoord()

        def cohort_same_on_every_rank(self, ranks, value):
            return True

        def cohort_share_selections(self, ranks, cache):
            pass

        def cohort_reconcile_selections(self, ranks, reqs):
            return {local_req.plan: 1}, True

        def cohort_agree_selections(self, ranks, selections):
            pass

        def tuning_cancelled(self, local):
            if any(ev[0] == "sub_reconcile_prepare" for ev in events):
                raise AssertionError("cohort reconciliation must not vote on the world group")
            return False

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda ordinal: SimpleNamespace(name="GB10", is_integrated=True))
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20))

    session = object.__new__(RecordedPreparationSession)
    session._thread = threading.get_ident()
    session._job = None
    session.state = "READY"
    session.session_id = 0
    session._deferred_results = []
    session._require_collecting = lambda: None
    session._recorded_requests = {local_req.name: local_req}
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = _WorldCoord()
    session.device = SimpleNamespace(ordinal=0, identity=SM121)
    session.selection_cache = lambda: "cache-1"
    session.configure_tuning_shard = lambda sr, srs: None
    session._reserve_scratch = lambda reqs, **kw: {}
    session.requested_compile_workers = None
    session.compile_workers = 1
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()
    assert events == [
        ("sub_reconcile_prepare", ("moe_local",)),
        ("sub_reconcile_prepare", ("moe_local",)),
        ("sub_cancel_vote", (1, 2)),
    ]


def test_host_ranks_prepare_dispatches_per_rank_assignments(monkeypatch, tmp_path):
    from ignition.preparation import host_ranks

    owner = host_ranks.HostRendezvous(
        "127.0.0.1:0",
        3,
        identity="same",
        topology={"host": "r0", "boot_id": "r0", "rdma": [], "gpu": {"name": "RTX 5090"}},
        checkpoint_token_file=_write_tmp_token(tmp_path / "agent.token"),
    )
    sent = {}

    def fake_send_assignment(control, assignment):
        sent[control] = (assignment["config"], assignment["prepare"])

    def fake_recv(control):
        return {"report": {"rank": control}}

    class _DummyModel:
        memory_report = {}

        def manifest(self):
            return {}

    owner.peers = {
        1: SimpleNamespace(control="ctrl-1", executor="exec-1"),
        2: SimpleNamespace(control="ctrl-2", executor="exec-2"),
    }
    root_seen = []

    def coord_fn(snapshot, cfg, *, rank, group, progress):
        root_seen.append((rank, cfg))
        return _DummyModel()

    def peer_fn(snapshot, cfg, *, rank, group, progress):
        raise AssertionError("peer_fn should only be sent to peers")

    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "send_json", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "receive_json", fake_recv)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "send_assignment", fake_send_assignment)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **kw: SimpleNamespace(port=12345))
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(dist, "group", SimpleNamespace(WORLD=object()))
    import ignition.preparation.checkpoint_source as cs

    class _FakeSource:
        def __init__(self, *a, **kw):
            pass

        def close(self):
            pass

    class _FakeReader:
        def __init__(self, *a, **kw):
            self.thread = SimpleNamespace(start=lambda: None)

        def wait_ready(self):
            pass

        def join(self):
            pass

    monkeypatch.setattr(cs, "RootSource", _FakeSource)
    monkeypatch.setattr(cs, "SourceServer", _FakeReader)

    snap = tmp_path / "ckpt"
    snap.mkdir()
    try:
        owner.prepare(
            snap,
            "default-cfg",
            coord_fn,
            checkpoint=SimpleNamespace(repository=str(snap), revision="rev"),
            rank_assignments={
                0: ("coord-cfg", coord_fn),
                1: ("peer1-cfg", peer_fn),
                2: ("peer2-cfg", peer_fn),
            },
        )
    finally:
        owner.listener.close()

    assert root_seen == [(0, "coord-cfg")]
    assert sent == {"ctrl-1": ("peer1-cfg", peer_fn), "ctrl-2": ("peer2-cfg", peer_fn)}


def _write_tmp_token(path: Path) -> Path:
    path.write_bytes(b"test-rendezvous-shared-secret-key-0123456789abcdef")
    path.chmod(0o600)
    return path


def test_rank_group_forwards_rank_assignments(monkeypatch):
    from ignition.preparation import rank_group

    captured = {}

    class _FakeRanks:
        def prepare(self, snapshot, config, prepare, *, checkpoint=None, progress=None,
                    core_storage=None, rank_assignments=None):
            captured["rank_assignments"] = rank_assignments
            return "ok"

    import flare_heliopause  # noqa: F401 - confirms native binding importable

    assignments = {0: ("coord", lambda *a: None), 1: ("peer", lambda *a: None)}
    out = rank_group.prepare_group(
        "snap", "cfg", lambda *a: None, ranks=_FakeRanks(), rank_assignments=assignments
    )
    assert out == "ok"
    assert captured["rank_assignments"] is assignments
