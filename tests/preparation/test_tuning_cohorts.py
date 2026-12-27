# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for heterogeneous TuningCohort preparation and per-rank host assignments."""

from __future__ import annotations

import subprocess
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
    (1, True, SM121, [(0, (1, 2)), (0, (0,)), (0, (1, 2))], True),
    (2, True, SM121, [(1, (1, 2)), (0, (0,)), (1, (1, 2))], True),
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

    class _FakeCoordinator:
        ranks = (0, 1, 2)
        local_ranks = 1
        spans_hosts = True
        group = "world-group"

        def gather_tuning_metadata(self, produce):
            assert callable(produce)
            return [(0, SM120, False), (1, SM121, True), (2, SM121, True)]

        def ensure_subgroup(self, ranks):
            return None if len(ranks) == 1 else f"subgroup-{ranks}"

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

        def cohort_agree_selections(self, ranks, selections):
            events.append(("cohort_agree", ranks, [s["name"] for s in selections]))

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
    session.configure_tuning_shard = lambda sr, srs: shard_calls.append((sr, tuple(srs)))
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
    if expected_shared_cache:
        assert ("cohort_share", (1, 2), f"cache-{rank}") in events
        assert ("cohort_agree", (1, 2), ["moe_local"]) in events
        assert ("coord_prepare", (1, 2), ("moe_local",)) in events
        assert reserve_args[0] == {"cohort_group": "subgroup-(1, 2)", "cohort_single": False}
    else:
        assert not any(e[0] == "cohort_share" for e in events)
        assert ("local_prepare", ("attn_local",)) in events
        assert reserve_args[0] == {"cohort_group": None, "cohort_single": True}
    # Cross-cohort collective always runs over full coordinator group (0, 1, 2).
    assert ("coord_prepare", (0, 1, 2), ("hub_spoke_dispatch",)) in events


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


def test_pr2_diff_has_no_private_household_vocabulary():
    repo_root = Path(__file__).resolve().parents[2]
    diff = subprocess.check_output(["git", "-C", str(repo_root), "diff", "HEAD"], text=True)
    added = "\n".join(
        line[1:]
        for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ).lower()
    for banned in ("turq", "kiosk", "hugh", "khmer", "romeo", "spark1", "spark2", "cartridge", "breath"):
        assert banned not in added, f"banned private token {banned!r} in PR-2 diff"
