# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Export graph metadata follows instantiation, reset, and collection."""

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
import gc
import itertools
import sys
from types import SimpleNamespace
import weakref


def _patch_current_context(monkeypatch, fn):
    try:
        import flare_heliopause
    except ModuleNotFoundError:
        monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(current_context=fn))
    else:
        monkeypatch.setattr(flare_heliopause, "current_context", fn)

import pytest
import torch
import torch.cuda.graphs as _torch_cuda_graphs
from torch.cuda.graphs import CUDAGraph

if hasattr(_torch_cuda_graphs, "_RetainedCallbacks"):
    _RetainedCallbacks = _torch_cuda_graphs._RetainedCallbacks
    _register_destroy_callback = CUDAGraph.register_destroy_callback
    _retain_object = CUDAGraph.retain_object
else:
    from ignition.runtime_patches.cuda_graphs import (
        _RetainedCallbacks,
        register_destroy_callback as _register_destroy_callback,
        retain_object as _retain_object,
    )

from ignition.preparation import capture, runtime_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.runtime_core import (
    CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
    CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
    RecordedExportGraph, _graphs, capture_graph, instantiate_graph, record_export_graph,
)


def _fallback_register_post_instantiate_hook(self, hook):
    from torch.utils.hooks import RemovableHandle

    handle = RemovableHandle(self._post_instantiate_hooks)
    self._post_instantiate_hooks[handle.id] = hook
    return handle


class Graph:
    register_post_instantiate_hook = getattr(
        CUDAGraph, "register_post_instantiate_hook", _fallback_register_post_instantiate_hook
    )
    register_destroy_callback = _register_destroy_callback
    retain_object = _retain_object

    def __init__(self, keep_graph=False, exec_flags=CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH):
        self.keep_graph = keep_graph
        self.exec_flags = exec_flags
        self._post_instantiate_hooks = OrderedDict()
        self._arm()
        self.template = self.executable = 0
        self.instantiations = 0
        self._executable = next(self._handles)

    def _arm(self):
        self._retained = _RetainedCallbacks()
        self._finalizer = weakref.finalize(self, self._retained.fire)

    def capture_end(self):
        self.template = 11
        if not self.keep_graph:
            self.instantiate()
            self.template = 0

    def instantiate(self):
        assert self.template == 11
        self.executable = self._executable
        self.instantiations += 1
        for hook in self._post_instantiate_hooks.values():
            hook(self)

    def raw_cuda_graph(self):
        if not self.template:
            raise RuntimeError("graph template was released")
        return self.template

    def raw_cuda_graph_exec(self):
        if not self.executable:
            raise RuntimeError("graph is not instantiated")
        return self.executable

    def reset(self):
        self._retained.fire()
        self._finalizer.detach()
        self._arm()
        self.template = self.executable = 0


class Recorder:
    def __init__(self):
        self.records = {}
        self.events = []
        self.fail = False
        self.templates = {}
        self.template_flags = {}
        self.sequence = itertools.count(1)

    def record_graph(self, template, executable):
        assert template == 11 and executable >= 12
        self.records[executable] = template
        self.events.append("record")
        if self.fail:
            raise RuntimeError("native graph copy failed")

    def release_graph(self, executable):
        self.records.pop(executable, None)
        self.events.append("release")

    def record_template(self, template, flags):
        assert template == 11
        if self.fail:
            raise RuntimeError("native graph copy failed")
        recorded = next(self.sequence)
        self.templates[recorded] = template
        self.template_flags[recorded] = flags
        self.events.append("record-template")
        return recorded

    def release_template(self, recorded):
        self.templates.pop(recorded, None)
        self.events.append("release-template")


@pytest.fixture
def recorder(monkeypatch):
    native = Recorder()
    monkeypatch.setattr(Graph, "_handles", itertools.count(12), raising=False)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(ModuleImages, "current", classmethod(lambda cls: SimpleNamespace(native=native)))
    monkeypatch.setattr(runtime_core, "_executable_instantiation_flags", lambda graph: graph.exec_flags)
    return native


def test_recording_releases_template_and_reset_invalidates_reused_executable(recorder):
    graph = capture_graph(retain_graphs=True)
    assert not graph.keep_graph
    graph.capture_end()
    instantiate_graph(graph)
    assert graph.instantiations == 1
    assert _graphs({"decode": graph}) == [dict(name="decode", graph=0, executable=12)]
    with pytest.raises(RuntimeError, match="template was released"):
        graph.raw_cuda_graph()
    graph.reset()
    assert not recorder.records
    assert graph._flare_graph_metadata.executable == 0
    graph.capture_end()
    assert recorder.records == {12: 11}
    assert recorder.events == ["record", "release", "record"]
    reference = weakref.ref(graph)
    del graph
    gc.collect()
    assert reference() is None
    assert not recorder.records
    assert recorder.events[-1] == "release"


def test_recording_failure_releases_partial_metadata_and_propagates(recorder):
    graph = capture_graph(retain_graphs=True)
    recorder.fail = True
    with pytest.raises(RuntimeError, match="native graph copy failed"):
        graph.capture_end()
    assert not recorder.records
    assert graph._flare_graph_metadata.executable == 0
    graph.reset()
    recorder.fail = False
    graph.capture_end()
    assert recorder.records == {12: 11}


def test_recording_preserves_live_template_and_unretained_capture_paths(monkeypatch, recorder):
    unretained = capture_graph()
    unretained.capture_end()
    assert not recorder.records
    monkeypatch.setattr(ModuleImages, "current", classmethod(lambda cls: None))
    retained = capture_graph(retain_graphs=True)
    retained.capture_end()
    instantiate_graph(retained)
    assert retained.keep_graph
    assert _graphs({"decode": retained}) == [dict(name="decode", graph=11, executable=13)]


def test_shared_capture_records_after_all_warmups_without_reinstantiation(monkeypatch, recorder):
    calls, state = [], {"capturing": False}
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)

    @contextmanager
    def graph_scope(graph, **kwargs):
        assert calls[:2] == [("first", False), ("second", False)]
        state["capturing"] = True
        try:
            yield
        finally:
            state["capturing"] = False
        graph.capture_end()

    for name, value in dict(current_stream=lambda device: stream, stream=lambda stream: nullcontext(),
                            synchronize=lambda device: None, graph=graph_scope,
                            mem_get_info=lambda device: (1024, 2048), memory_allocated=lambda device: 0,
                            memory_reserved=lambda device: 0).items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *args, **kwargs: None)
    functions = {name: lambda name=name: calls.append((name, state["capturing"]))
                 for name in ("first", "second")}
    graphs, compiled = capture.capture_forwards(functions,
        {name: SimpleNamespace(kind="decode") for name in functions}, session=SimpleNamespace(capture=nullcontext),
        device="cpu", stream=stream, pool=None, compile_decoder=False, retain_graphs=True)
    assert not compiled
    assert all(graph.instantiations == 1 for graph in graphs.values())
    assert calls == [("first", False), ("second", False), ("first", True), ("second", True)]
    assert recorder.events == ["record", "record"]


def test_export_instantiates_and_retains_executable(monkeypatch, recorder):
    _patch_current_context(monkeypatch, lambda: (100, 0))
    storage = SimpleNamespace(pool=SimpleNamespace(id=(0, 1)), graph_pool=SimpleNamespace(id=(0, 2)))
    graph = Graph(keep_graph=True)
    graph.pools = lambda: [(0, 2)]
    graph.capture_end()
    kernel_owner = SimpleNamespace()
    returned = record_export_graph(graph, storage, owners=(kernel_owner,))
    expected_combined = (
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    )
    assert returned is graph
    assert graph.instantiations == 1
    assert graph.template == 11
    assert graph.executable == 12
    assert graph._flare_instantiation_flags == expected_combined
    assert _graphs({"decode": graph}) == [
        dict(name="decode", graph=11, instantiate_flags=expected_combined)
    ]
    assert not recorder.templates
    assert recorder.events == []

    no_autofree = Graph(keep_graph=True, exec_flags=0)
    no_autofree.pools = lambda: [(0, 2)]
    no_autofree.capture_end()
    record_export_graph(no_autofree, storage, owners=(kernel_owner,))
    assert no_autofree._flare_instantiation_flags == CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    assert _graphs({"decode": no_autofree}) == [
        dict(name="decode", graph=11, instantiate_flags=CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY)
    ]

    preserved_only = Graph(keep_graph=True, exec_flags=CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH)
    preserved_only.pools = lambda: [(0, 2)]
    preserved_only.capture_end()
    record_export_graph(preserved_only, storage, owners=(kernel_owner,), instantiation_flags=0)
    assert preserved_only._flare_instantiation_flags == CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH

    plain = Graph(keep_graph=True)
    plain.pools = lambda: [(0, 2)]
    plain.capture_end()
    record_export_graph(plain, storage, owners=(kernel_owner,))
    assert plain._flare_instantiation_flags == expected_combined
    record_export_graph(plain, storage, owners=(kernel_owner,), instantiation_flags=None)
    assert not hasattr(plain, "_flare_instantiation_flags")
    assert _graphs({"decode": plain}) == [dict(name="decode", graph=11, executable=plain.executable)]

    recorded_meta = capture_graph(retain_graphs=True)
    recorded_meta.pools = lambda: [(0, 2)]
    recorded_meta.capture_end()
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        record_export_graph(recorded_meta, storage, owners=(kernel_owner,))
    assert recorded_meta.instantiations == 1 and not recorded_meta._retained.objects
    assert not hasattr(recorded_meta, "_flare_instantiation_flags")
    recorded_meta._flare_instantiation_flags = expected_combined
    record_export_graph(recorded_meta, storage, owners=(kernel_owner,), instantiation_flags=None)
    assert not hasattr(recorded_meta, "_flare_instantiation_flags")
    assert _graphs({"decode": recorded_meta}) == [
        dict(name="decode", graph=0, executable=recorded_meta.executable)
    ]

    released = Graph(keep_graph=False)
    released.pools = lambda: [(0, 2)]
    released.capture_end()
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        record_export_graph(released, storage, owners=(kernel_owner,))
    assert released.instantiations == 1 and not released._retained.objects
    assert not hasattr(released, "_flare_instantiation_flags")

    zero_template = Graph(keep_graph=True)
    zero_template.pools = lambda: [(0, 2)]
    zero_template.raw_cuda_graph = lambda: 0
    with pytest.raises(ValueError, match="retained CUDA graph template"):
        record_export_graph(zero_template, storage, owners=(kernel_owner,))
    assert zero_template.instantiations == 0 and not zero_template._retained.objects
    assert not hasattr(zero_template, "_flare_instantiation_flags")

    unsupported_exec = Graph(keep_graph=True, exec_flags=2)
    unsupported_exec.pools = lambda: [(0, 2)]
    unsupported_exec.capture_end()
    unsupported_exec._flare_instantiation_flags = expected_combined
    with pytest.raises(ValueError, match="unsupported CUDA instantiation flags"):
        record_export_graph(unsupported_exec, storage, owners=(kernel_owner,))
    assert not hasattr(unsupported_exec, "_flare_instantiation_flags")

    bad = Graph(keep_graph=True)
    bad.pools = lambda: [(0, 2)]
    bad.capture_end()
    with pytest.raises(ValueError, match="instantiation flags"):
        record_export_graph(bad, storage, instantiation_flags=2)
    assert bad.instantiations == 0 and not bad._retained.objects


def test_executable_instantiation_flags_reuses_cached_cuda_driver(monkeypatch):
    import ctypes as C

    inits = 0
    observed_handles = []
    flags_by_handle = {21: 1, 22: 9}

    class FakeCuda:
        def __init__(self):
            nonlocal inits
            inits += 1

        def call(self, name, executable, out_flags):
            assert name == "cuGraphExecGetFlags"
            handle = int(executable.value)
            observed_handles.append(handle)
            C.cast(out_flags, C.POINTER(C.c_uint64))[0] = flags_by_handle[handle]

    runtime_core._cuda_driver.cache_clear()
    try:
        monkeypatch.setattr(runtime_core, "_Cuda", FakeCuda)
        first = SimpleNamespace(raw_cuda_graph_exec=lambda: 21)
        second = SimpleNamespace(raw_cuda_graph_exec=lambda: 22)
        assert runtime_core._executable_instantiation_flags(first) == 1
        assert runtime_core._executable_instantiation_flags(second) == 9
        assert inits == 1
        assert observed_handles == [21, 22]
    finally:
        runtime_core._cuda_driver.cache_clear()


def _patch_export_capture(monkeypatch, stream, *, on_graph=None):
    class ExportGraph(Graph):
        def pools(self):
            return [(0, 2)]

    @contextmanager
    def graph_scope(graph, **kwargs):
        if on_graph is not None:
            on_graph(graph, kwargs)
        yield
        graph.capture_end()

    monkeypatch.setattr(torch.cuda, "CUDAGraph", ExportGraph)
    for name, value in dict(current_stream=lambda device: stream, stream=lambda stream: nullcontext(),
                            synchronize=lambda device: None, graph=graph_scope,
                            mem_get_info=lambda device: (1024, 2048), memory_allocated=lambda device: 0,
                            memory_reserved=lambda device: 0).items():
        monkeypatch.setattr(torch.cuda, name, value)
    monkeypatch.setattr(capture, "_warmup_stream", lambda device: stream)
    monkeypatch.setattr(capture, "_seed_warmup_workspaces", lambda *args, **kwargs: None)


def test_capture_forwards_export_sets_node_priority_instantiation_flag(monkeypatch, recorder):
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    storage = SimpleNamespace(
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=nullcontext,
        retain_transient_backing=nullcontext,
    )
    _patch_export_capture(monkeypatch, stream)
    graphs, _ = capture.capture_forwards(
        {"prefill": lambda: None, "decode": lambda: None},
        {"prefill": SimpleNamespace(kind="prefill"), "decode": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    expected_combined = (
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    )
    assert _graphs(graphs) == [
        dict(name="prefill", graph=11, instantiate_flags=expected_combined),
        dict(name="decode", graph=11, instantiate_flags=expected_combined),
    ]


@pytest.mark.parametrize("release", ("reset", "collection"))
def test_export_graph_retains_external_owners_until_release(recorder, release):
    class Owner:
        pass

    first_pool, second_pool, kernel_owner = Owner(), Owner(), Owner()
    first_pool.id, second_pool.id = (0, 1), (0, 2)
    storage = SimpleNamespace(pool=first_pool, graph_pool=second_pool)
    references = tuple(weakref.ref(owner) for owner in (first_pool, second_pool, kernel_owner))
    graph = Graph(keep_graph=True)
    graph.pools = lambda: [(0, 2)]
    graph.capture_end()
    returned = record_export_graph(graph, storage, owners=(kernel_owner,))
    assert returned is graph
    graph_reference = weakref.ref(graph)
    del first_pool, second_pool, kernel_owner, storage
    gc.collect()
    assert all(reference() is not None for reference in references)

    drained = []
    class Stream:
        def synchronize(self):
            assert all(reference() is not None for reference in references)
            drained.append(True)

    graph._retained.replay_streams.add(Stream())
    if release == "reset":
        graph.reset()
        assert all(reference() is None for reference in references)
        assert graph_reference() is graph
    del graph, returned
    gc.collect()
    assert graph_reference() is None
    assert all(reference() is None for reference in references)
    assert drained == [True]


def test_export_instantiation_failure_retains_owners_until_reset(monkeypatch, recorder):
    class Owner:
        pass

    owner = Owner()
    reference = weakref.ref(owner)
    storage = SimpleNamespace(pool=SimpleNamespace(id=(0, 1)), graph_pool=SimpleNamespace(id=(0, 2)))
    graph = Graph(keep_graph=True)
    graph.pools = lambda: [(0, 2)]
    graph.capture_end()

    def fail_instantiation():
        raise RuntimeError("graph instantiation failed")

    monkeypatch.setattr(graph, "instantiate", fail_instantiation)
    with pytest.raises(RuntimeError, match="graph instantiation failed"):
        record_export_graph(graph, storage, owners=(owner,))
    del owner
    gc.collect()
    assert reference() is not None
    graph.reset()
    assert reference() is None


def test_export_rejects_unowned_pool_without_destroying_template(monkeypatch, recorder):
    storage = SimpleNamespace(pool=SimpleNamespace(id=(0, 1)), graph_pool=SimpleNamespace(id=(0, 2)))
    graph = Graph(keep_graph=True)
    graph.pools = lambda: [(0, 3)]
    graph.capture_end()
    with pytest.raises(ValueError, match="without an external owner"):
        record_export_graph(graph, storage)
    assert graph.template == 11
    assert graph.instantiations == 0 and not graph._retained.objects
    assert not recorder.templates


def test_export_releases_metadata_on_collection(recorder):
    owner = RecordedExportGraph(recorder, 1, 100, ())
    recorder.templates[1] = 11
    reference = weakref.ref(owner)
    del owner
    gc.collect()
    assert reference() is None
    assert not recorder.templates


def test_export_resources_accept_recorded_graphs_and_executable_tuners(monkeypatch, recorder):
    from ignition.preparation.graphs import PreparedGraphBundle

    _patch_current_context(monkeypatch, lambda: (100, 0))
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda ordinal: (12, 0))
    recorded = RecordedExportGraph(recorder, 1, 100, ())
    tuner = Graph(keep_graph=True)
    tuner.capture_end()
    tuner.instantiate()
    bundle = PreparedGraphBundle(device=0, graphs={"decode": recorded, "tuner": tuner}, buffers={})
    assert bundle._validate_resources(export_graphs=True) == (100, [1, tuner.executable], [])
    with pytest.raises(TypeError, match="CUDAGraph"):
        bundle._validate_resources()
    recorded.context = 101
    with pytest.raises(ValueError, match="another CUDA context"):
        bundle._validate_resources(export_graphs=True)
    recorded.context = 100
    recorded.reset()
    with pytest.raises(ValueError, match="released"):
        bundle._validate_resources(export_graphs=True)


def test_seed_warmup_workspaces_warms_both_mm_and_addmm(monkeypatch):
    events = []
    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))

    monkeypatch.setattr(capture, "_warmup_pools", {})
    monkeypatch.setattr(torch.cuda, "device", lambda value: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "MemPool", lambda: "pool")
    monkeypatch.setattr(torch.cuda, "stream", lambda value: nullcontext())
    monkeypatch.setattr(torch.cuda, "use_mem_pool", lambda value: nullcontext())

    real_mm, real_addmm = torch.mm, torch.addmm

    def record_mm(*args, **kwargs):
        events.append("mm")
        return real_mm(*args, **kwargs)

    def record_addmm(*args, **kwargs):
        events.append("addmm")
        return real_addmm(*args, **kwargs)

    monkeypatch.setattr(torch, "mm", record_mm)
    monkeypatch.setattr(torch, "addmm", record_addmm)

    capture._seed_warmup_workspaces(stream, "cpu")
    assert events == ["mm", "addmm", "sync"]


def test_capture_forwards_integrated_storage_probes_and_reseals_low_window(monkeypatch, recorder):
    events = []
    stream = SimpleNamespace(
        wait_stream=lambda other: None,
        synchronize=lambda: events.append("stream_sync"),
    )

    @contextmanager
    def transient():
        events.append("transient_enter")
        yield
        events.append("transient_exit")
        storage.seal_low_window()

    storage = SimpleNamespace(
        integrated=True,
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=transient,
        retain_transient_backing=nullcontext,
        seal_low_window=lambda: events.append("seal_low_window"),
    )
    monkeypatch.setattr(capture, "os", SimpleNamespace(name="posix"))
    _patch_export_capture(
        monkeypatch,
        stream,
        on_graph=lambda _graph, kwargs: events.append(
            "probe_capture" if "pool" not in kwargs else "serving_capture"
        ),
    )
    capture.capture_forwards(
        {"prefill": lambda: None, "decode": lambda: None},
        {"prefill": SimpleNamespace(kind="prefill"), "decode": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    # Probe capture runs inside transient storage, whose exit synchronizes and reseals before the
    # first serving capture; each exported graph reseals again after record_export_graph.
    capture_phase = events[events.index("probe_capture"):]
    assert capture_phase == [
        "probe_capture",
        "transient_exit",
        "seal_low_window",
        "serving_capture",
        "seal_low_window",
        "serving_capture",
        "seal_low_window",
    ]


def test_capture_forwards_integrated_storage_skips_probe_and_reseal_on_windows(monkeypatch, recorder):
    events = []
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    storage = SimpleNamespace(
        integrated=True,
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=nullcontext,
        retain_transient_backing=nullcontext,
        seal_low_window=lambda: events.append("seal_low_window"),
    )
    monkeypatch.setattr(capture, "os", SimpleNamespace(name="nt"))
    _patch_export_capture(
        monkeypatch,
        stream,
        on_graph=lambda _graph, kwargs: events.append(
            "probe_capture" if "pool" not in kwargs else "serving_capture"
        ),
    )
    capture.capture_forwards(
        {"decode": lambda: None},
        {"decode": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    assert events == ["serving_capture"]


def test_capture_forwards_records_min_compute_sms_and_emits_only_when_nonzero(monkeypatch, recorder):
    from b12x._lib.utils.device import record_min_compute_sms

    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    storage = SimpleNamespace(
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=nullcontext,
        retain_transient_backing=nullcontext,
    )
    _patch_export_capture(monkeypatch, stream)

    def clustered_forward():
        record_min_compute_sms(8)
        record_min_compute_sms(32)
        record_min_compute_sms(16)

    graphs, _ = capture.capture_forwards(
        {"plain": lambda: None, "clustered": clustered_forward},
        {"plain": SimpleNamespace(kind="decode"), "clustered": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    assert not hasattr(graphs["plain"], "_flare_min_compute_sms")
    assert graphs["clustered"]._flare_min_compute_sms == 32
    expected_flags = (
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    )
    assert _graphs(graphs) == [
        dict(name="plain", graph=11, instantiate_flags=expected_flags),
        dict(name="clustered", graph=11, instantiate_flags=expected_flags, min_compute_sms=32),
    ]

    recorded = RecordedExportGraph(recorder, 7, 100, ())
    recorded._flare_min_compute_sms = 24
    assert _graphs({"rec": recorded}, recorder=recorder) == [
        dict(name="rec", recorded=7, min_compute_sms=24)
    ]
    recorded_zero = RecordedExportGraph(recorder, 8, 100, ())
    assert _graphs({"zero": recorded_zero}, recorder=recorder) == [
        dict(name="zero", recorded=8)
    ]

    graphs["plain"]._flare_min_compute_sms = -1
    with pytest.raises(ValueError, match="min_compute_sms must be a nonnegative integer"):
        _graphs({"plain": graphs["plain"]})
    graphs["plain"]._flare_min_compute_sms = True
    with pytest.raises(ValueError, match="min_compute_sms must be a nonnegative integer"):
        _graphs({"plain": graphs["plain"]})


def test_capture_forwards_records_cooperative_grid_policies_and_validates(monkeypatch, recorder):
    from ignition.runtime_patches.static_triton import record_cooperative_grid_policy

    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    storage = SimpleNamespace(
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=nullcontext,
        retain_transient_backing=nullcontext,
    )
    _patch_export_capture(monkeypatch, stream)

    def mixed_forward():
        record_cooperative_grid_policy(0x2000, "fixed")
        record_cooperative_grid_policy(0x1000, "clamp_largest_axis")

    graphs, _ = capture.capture_forwards(
        {"plain": lambda: None, "mixed": mixed_forward},
        {"plain": SimpleNamespace(kind="decode"), "mixed": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    assert not hasattr(graphs["plain"], "_flare_cooperative_grid_policies")
    assert graphs["mixed"]._flare_cooperative_grid_policies == {
        0x1000: "clamp_largest_axis",
        0x2000: "fixed",
    }
    expected_flags = (
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    )
    assert _graphs(graphs) == [
        dict(name="plain", graph=11, instantiate_flags=expected_flags),
        dict(
            name="mixed",
            graph=11,
            instantiate_flags=expected_flags,
            cooperative_grid_policies=[
                {"function": 0x1000, "policy": "clamp_largest_axis"},
                {"function": 0x2000, "policy": "fixed"},
            ],
        ),
    ]

    recorded = RecordedExportGraph(recorder, 7, 100, ())
    recorded._flare_cooperative_grid_policies = {0x3000: "fixed"}
    assert _graphs({"rec": recorded}, recorder=recorder) == [
        dict(
            name="rec",
            recorded=7,
            cooperative_grid_policies=[{"function": 0x3000, "policy": "fixed"}],
        )
    ]

    graphs["plain"]._flare_cooperative_grid_policies = {0: "fixed"}
    with pytest.raises(ValueError, match="function handle must be a positive integer"):
        _graphs({"plain": graphs["plain"]})
    graphs["plain"]._flare_cooperative_grid_policies = {0x1000: "fixed", "bad": "fixed"}
    with pytest.raises(ValueError, match="function handle must be a positive integer"):
        _graphs({"plain": graphs["plain"]})
    graphs["plain"]._flare_cooperative_grid_policies = {123: "unknown"}
    with pytest.raises(ValueError, match="unsupported cooperative_grid_policy"):
        _graphs({"plain": graphs["plain"]})
    graphs["plain"]._flare_cooperative_grid_policies = {123: ["fixed"]}
    with pytest.raises(ValueError, match="unsupported cooperative_grid_policy"):
        _graphs({"plain": graphs["plain"]})


def test_capture_forwards_records_per_node_kernel_sm_bindings_and_export_gate(monkeypatch, recorder):
    from ignition.runtime_patches.static_triton import record_cooperative_kernel_capture

    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    storage = SimpleNamespace(
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=nullcontext,
        retain_transient_backing=nullcontext,
    )
    _patch_export_capture(monkeypatch, stream)

    def multi_launch_forward():
        # Same CUfunction launched twice with different CUgraphNode handles and reserve_sms.
        record_cooperative_kernel_capture(
            0x1234,
            policy="clamp_largest_axis",
            reserve_sms=4,
            min_compute_sms=1,
            node=0x7001,
        )
        record_cooperative_kernel_capture(
            0x1234,
            policy="clamp_largest_axis",
            reserve_sms=0,
            min_compute_sms=1,
            node=0x7002,
        )

    graphs, _ = capture.capture_forwards(
        {"mixed": multi_launch_forward},
        {"mixed": SimpleNamespace(kind="prefill")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    assert graphs["mixed"]._flare_min_compute_sms == 5
    assert graphs["mixed"]._flare_kernel_sm_bindings == (
        {
            "node": 0x7001,
            "policy": "clamp_largest_axis",
            "reserve_sms": 4,
            "min_compute_sms": 1,
        },
        {
            "node": 0x7002,
            "policy": "clamp_largest_axis",
            "reserve_sms": 0,
            "min_compute_sms": 1,
        },
    )
    expected_flags = (
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    )
    assert _graphs(graphs, max_irreducible_min_compute_sms=110) == [
        dict(
            name="mixed",
            graph=11,
            instantiate_flags=expected_flags,
            min_compute_sms=5,
            kernel_sm_bindings=[
                {
                    "node": 0x7001,
                    "function": 0,
                    "policy": "clamp_largest_axis",
                    "reserve_sms": 4,
                    "min_compute_sms": 1,
                },
                {
                    "node": 0x7002,
                    "function": 0,
                    "policy": "clamp_largest_axis",
                    "reserve_sms": 0,
                    "min_compute_sms": 1,
                },
            ],
            max_irreducible_min_compute_sms=110,
        )
    ]

    graphs["mixed"]._flare_kernel_sm_bindings = ({"node": 0, "function": 0, "reserve_sms": 0, "min_compute_sms": 1},)
    with pytest.raises(ValueError, match="requires a positive node or function handle"):
        _graphs({"mixed": graphs["mixed"]})
    graphs["mixed"]._flare_kernel_sm_bindings = ({"node": 1, "reserve_sms": -1, "min_compute_sms": 1},)
    with pytest.raises(ValueError, match="reserve_sms must be a nonnegative integer"):
        _graphs({"mixed": graphs["mixed"]})
    graphs["mixed"]._flare_kernel_sm_bindings = ({"node": 1, "reserve_sms": 0, "min_compute_sms": 1},)
    for bad_gate in (True, "110", -1, {"mixed": True}, {"mixed": "110"}):
        with pytest.raises(ValueError, match="max_irreducible_min_compute_sms must be a nonnegative integer"):
            _graphs({"mixed": graphs["mixed"]}, max_irreducible_min_compute_sms=bad_gate)


@pytest.mark.skipif(
    __import__("os").environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an assigned CUDA_VISIBLE_DEVICES",
)
def test_live_cuda_capture_frontier_node_attribution_and_heliopause_export(tmp_path):
    import ctypes as C
    import os
    from pathlib import Path
    import struct
    import subprocess
    import sys

    from cuda.bindings import driver as cuda
    from ignition.preparation import runtime_core_pb2 as pb
    from ignition.preparation.core_file import read_sources_record
    from ignition.preparation.runtime_core import Allocation, Argument, Kernel, RuntimeCore
    from ignition.runtime_patches.static_triton import (
        record_cooperative_kernel_capture,
        track_capture_kernel_sm_bindings,
    )

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign CUDA_VISIBLE_DEVICES before running GPU tests"
    out = torch.zeros(4, dtype=torch.int32, device="cuda")
    major, minor = torch.cuda.get_device_capability(0)
    cu_src = tmp_path / "coop_attr.cu"
    cubin = tmp_path / "coop_attr.cubin"
    cu_src.write_text(
        'extern "C" __global__ void record_slot(int* out, int slot) {\n'
        "    if (threadIdx.x == 0 && blockIdx.x == 0) out[slot] = gridDim.x;\n"
        "}\n"
    )
    nvcc = next(
        (p for p in ("/usr/local/cuda-13.2/bin/nvcc", "/opt/cuda/bin/nvcc") if Path(p).exists()),
        "nvcc",
    )
    subprocess.run(
        [nvcc, "--cubin", "-O3", f"-arch=sm_{major}{minor}", str(cu_src), "-o", str(cubin)],
        check=True,
    )

    err, mod = cuda.cuModuleLoad(str(cubin).encode())
    assert err == cuda.CUresult.CUDA_SUCCESS
    err, fn = cuda.cuModuleGetFunction(mod, b"record_slot")
    assert err == cuda.CUresult.CUDA_SUCCESS
    fn_handle = int(fn)

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph(keep_graph=True)

    out_ptr = C.c_uint64(out.data_ptr())
    slot0 = C.c_int32(0)
    slot1 = C.c_int32(1)
    args0 = (C.c_void_p * 2)(C.addressof(out_ptr), C.addressof(slot0))
    args1 = (C.c_void_p * 2)(C.addressof(out_ptr), C.addressof(slot1))

    # Warm up the stream before graph capture.
    torch.cuda.synchronize()
    with track_capture_kernel_sm_bindings() as sm_bindings:
        with torch.cuda.graph(graph, stream=stream):
            (err,) = cuda.cuLaunchCooperativeKernel(
                fn, 4, 1, 1, 32, 1, 1, 0, cuda.CUstream(stream.cuda_stream), C.addressof(args0)
            )
            assert err == cuda.CUresult.CUDA_SUCCESS
            record_cooperative_kernel_capture(
                fn_handle,
                policy="clamp_largest_axis",
                reserve_sms=4,
                min_compute_sms=1,
                stream=stream,
            )
            (err,) = cuda.cuLaunchCooperativeKernel(
                fn, 4, 1, 1, 32, 1, 1, 0, cuda.CUstream(stream.cuda_stream), C.addressof(args1)
            )
            assert err == cuda.CUresult.CUDA_SUCCESS
            record_cooperative_kernel_capture(
                fn_handle,
                policy="clamp_largest_axis",
                reserve_sms=0,
                min_compute_sms=2,
                stream=stream,
            )

    assert len(sm_bindings) == 2
    node0 = sm_bindings[0]["node"]
    node1 = sm_bindings[1]["node"]
    assert isinstance(node0, int) and node0 > 0
    assert isinstance(node1, int) and node1 > 0
    assert node0 != node1

    err_c, _, count = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), 0)
    assert err_c == cuda.CUresult.CUDA_SUCCESS and count == 2
    err_n, graph_nodes, _ = cuda.cuGraphGetNodes(cuda.CUgraph(graph.raw_cuda_graph()), count)
    assert err_n == cuda.CUresult.CUDA_SUCCESS
    assert {node0, node1} == {int(n) for n in graph_nodes}

    graph._flare_kernel_sm_bindings = tuple(sm_bindings)
    graph.instantiate()

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "helios/tests"))
    try:
        from fixture_frontend import server_config
    finally:
        sys.path.pop(0)

    core = RuntimeCore(
        allocations=[Allocation("out", out.data_ptr(), out.numel() * 4, initialize="zero")],
        modules={"coop_attr": cubin},
        kernels=[Kernel(fn_handle, "coop_attr", (Argument(8), Argument(4)))],
    )
    stage = tmp_path / "rank.json"
    core.write(
        stage,
        {"step": graph},
        sources=True,
        server=server_config(tmp_path),
        max_irreducible_min_compute_sms=16,
    )
    index, locate, _ = read_sources_record(stage)
    bundle = index.ranks[0]
    g_entry = bundle.graphs[0]
    assert g_entry.min_compute_sms == 5
    span = bundle.resources[g_entry.resource]
    source_path, offset, length = locate(span)[0]
    with source_path.open("rb") as fh:
        fh.seek(offset)
        raw = fh.read(length)
    pos = 0
    kernels = []
    for _ in range(g_entry.node_count):
        (rec_len,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        node_pb = pb.Node.FromString(raw[pos : pos + rec_len])
        pos += rec_len
        if node_pb.WhichOneof("operation") == "kernel":
            kernels.append(node_pb.kernel)
    assert len(kernels) == 2
    observed = sorted(
        (k.cooperative_grid_policy, k.reserve_sms, k.min_compute_sms) for k in kernels
    )
    assert observed == [
        (pb.COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS, 0, 2),
        (pb.COOPERATIVE_GRID_POLICY_CLAMP_LARGEST_AXIS, 4, 1),
    ]

    # Export ceiling below node0's required 5 SMs fails closed via Heliopause.
    with pytest.raises(RuntimeError, match="exceeding export ceiling 4"):
        core.write(
            tmp_path / "rank_fail.json",
            {"step": graph},
            sources=True,
            server=server_config(tmp_path),
            max_irreducible_min_compute_sms=4,
        )

    cuda.cuModuleUnload(mod)


def test_export_record_template_preserves_flags_and_releases_on_error(monkeypatch, recorder):
    monkeypatch.setenv("FLARE_EXPORT_RECORD_TEMPLATE", "1")
    _patch_current_context(monkeypatch, lambda: (100, 0))
    storage = SimpleNamespace(
        pool=SimpleNamespace(id=(0, 1)),
        graph_pool=SimpleNamespace(id=(0, 2)),
        transient=nullcontext,
        retain_transient_backing=nullcontext,
    )
    expected_combined = (
        CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
        | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY
    )

    # (a) Default instantiation_flags preserves AUTO_FREE_ON_LAUNCH | USE_NODE_PRIORITY (9)
    # without instantiating a CUgraphExec during export.
    default_graph = Graph(keep_graph=True)
    default_graph.pools = lambda: [(0, 2)]
    default_graph.capture_end()
    recorded_default = record_export_graph(default_graph, storage, owners=(SimpleNamespace(),))
    assert isinstance(recorded_default, RecordedExportGraph)
    assert default_graph.instantiations == 0
    assert default_graph.template == 0
    assert recorder.template_flags[recorded_default.recorded] == expected_combined
    assert _graphs({"decode": recorded_default}, recorder=recorder) == [
        dict(name="decode", recorded=recorded_default.recorded)
    ]

    # End-to-end capture_forwards under FLARE_EXPORT_RECORD_TEMPLATE=1 records flags == 9.
    stream = SimpleNamespace(wait_stream=lambda other: None, synchronize=lambda: None)
    _patch_export_capture(monkeypatch, stream)
    captured_graphs, _ = capture.capture_forwards(
        {"decode": lambda: None},
        {"decode": SimpleNamespace(kind="decode")},
        session=SimpleNamespace(capture=nullcontext),
        device="cpu",
        stream=stream,
        pool=(0, 2),
        compile_decoder=False,
        retain_graphs=True,
        warmup_storage=storage,
    )
    assert isinstance(captured_graphs["decode"], RecordedExportGraph)
    assert recorder.template_flags[captured_graphs["decode"].recorded] == expected_combined
    assert _graphs(captured_graphs, recorder=recorder) == [
        dict(name="decode", recorded=captured_graphs["decode"].recorded)
    ]

    # (b) instantiation_flags=None preserves AUTO_FREE_ON_LAUNCH (1) for uninstantiated graphs,
    # and reads live executable flags when a graph is already instantiated.
    none_flags_graph = Graph(keep_graph=True)
    none_flags_graph.pools = lambda: [(0, 2)]
    none_flags_graph.capture_end()
    recorded_none = record_export_graph(none_flags_graph, storage, instantiation_flags=None)
    assert isinstance(recorded_none, RecordedExportGraph)
    assert none_flags_graph.instantiations == 0
    assert recorder.template_flags[recorded_none.recorded] == CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH

    live_exec_zero = Graph(keep_graph=True, exec_flags=0)
    live_exec_zero.pools = lambda: [(0, 2)]
    live_exec_zero.capture_end()
    live_exec_zero.instantiate()
    recorded_live_default = record_export_graph(live_exec_zero, storage)
    assert recorder.template_flags[recorded_live_default.recorded] == CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY

    live_exec_zero_none = Graph(keep_graph=True, exec_flags=0)
    live_exec_zero_none.pools = lambda: [(0, 2)]
    live_exec_zero_none.capture_end()
    live_exec_zero_none.instantiate()
    recorded_live_none = record_export_graph(live_exec_zero_none, storage, instantiation_flags=None)
    assert recorder.template_flags[recorded_live_none.recorded] == 0

    recorded_default.reset()
    captured_graphs["decode"].reset()
    recorded_none.reset()
    recorded_live_default.reset()
    recorded_live_none.reset()
    assert not recorder.templates

    bad_live_exec = Graph(keep_graph=True, exec_flags=2)
    bad_live_exec.pools = lambda: [(0, 2)]
    bad_live_exec.capture_end()
    bad_live_exec.instantiate()
    with pytest.raises(ValueError, match="unsupported CUDA instantiation flags"):
        record_export_graph(bad_live_exec, storage)
    assert not recorder.templates

    # (c) Injected graph.reset() failure releases the recorded template without double-release.
    failing_reset = Graph(keep_graph=True)
    failing_reset.pools = lambda: [(0, 2)]
    failing_reset.capture_end()

    def boom_reset():
        raise RuntimeError("graph reset failed")

    monkeypatch.setattr(failing_reset, "reset", boom_reset)
    events_before = len(recorder.events)
    with pytest.raises(RuntimeError, match="graph reset failed"):
        record_export_graph(failing_reset, storage)
    assert not recorder.templates
    assert recorder.events[events_before:] == ["record-template", "release-template"]
    gc.collect()
    assert recorder.events[events_before:] == ["record-template", "release-template"]

    # Injected RecordedExportGraph construction failure also releases the recorded template.
    failing_owners_graph = Graph(keep_graph=True)
    failing_owners_graph.pools = lambda: [(0, 2)]
    failing_owners_graph.capture_end()

    class FailingOwners:
        def __iter__(self):
            raise RuntimeError("owners iteration failed")

    events_before = len(recorder.events)
    with pytest.raises(RuntimeError, match="owners iteration failed"):
        record_export_graph(failing_owners_graph, storage, owners=FailingOwners())
    assert not recorder.templates
    assert recorder.events[events_before:] == ["record-template", "release-template"]
