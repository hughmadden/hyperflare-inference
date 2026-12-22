# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler fixes install independently in every preparation process."""

import subprocess
import sys
import textwrap

import pytest

from ignition import runtime_patches
from ignition.errors import PreparationError


_FACTOR = 3
_DEFAULT = object()


def _example(value, default=_DEFAULT, *, offset=2):
    def scale():
        return value * _FACTOR
    return scale() + offset


def test_checked_replacement_retains_live_globals_defaults_and_nested_functions(monkeypatch):
    replacement = runtime_patches._replace(_example, (("value * _FACTOR", "value * _FACTOR + 1"),))
    assert replacement(4) == 15
    assert _example(4) == 14
    monkeypatch.setattr(sys.modules[__name__], "_FACTOR", 5)
    assert replacement(4, offset=7) == 28
    assert replacement.__globals__ is _example.__globals__
    assert replacement.__defaults__ is _example.__defaults__
    assert replacement.__kwdefaults__ is _example.__kwdefaults__


@pytest.mark.parametrize("before", ["missing context", "value"])
def test_missing_or_ambiguous_context_is_rejected(before):
    with pytest.raises(PreparationError, match="context is missing or ambiguous"):
        runtime_patches._replace(_example, ((before, "replacement"),))


def test_incompatible_triton_version_is_rejected_before_installation(monkeypatch):
    monkeypatch.setattr(runtime_patches, "_TRITON_APPLIED", False)
    monkeypatch.setattr(runtime_patches, "version", lambda name: "3.7.0")
    with pytest.raises(PreparationError, match="require triton==3.8.0"):
        runtime_patches.apply_triton()
    assert not runtime_patches._TRITON_APPLIED


@pytest.mark.parametrize("platform", ["linux", "win32"])
def test_missing_triton_is_allowed_only_on_windows(monkeypatch, platform):
    from types import SimpleNamespace

    def missing(name):
        raise runtime_patches.PackageNotFoundError(name)

    monkeypatch.setattr(runtime_patches, "_TRITON_APPLIED", False)
    monkeypatch.setattr(runtime_patches, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(runtime_patches, "version", missing)
    if platform == "win32":
        runtime_patches.apply_triton()
    else:
        with pytest.raises(PreparationError, match="require the preparation dependencies"):
            runtime_patches.apply_triton()
    assert not runtime_patches._TRITON_APPLIED


def _run(source):
    subprocess.run([sys.executable, "-c", textwrap.dedent(source)], check=True, timeout=180)


def test_apply_is_idempotent_and_keeps_dependency_sources_unchanged():
    _run('''
        from pathlib import Path
        import torch
        from torch._dynamo import output_graph, symbolic_convert
        from torch._inductor import memory, scheduler, pattern_matcher
        from torch._inductor.fx_passes import post_grad
        from torch._inductor.runtime import static_triton_launcher, triton_heuristics
        from triton.runtime import build
        from ignition import runtime_patches

        modules = (output_graph, symbolic_convert, memory, scheduler, pattern_matcher, post_grad,
                   static_triton_launcher, triton_heuristics, build)
        before = {Path(module.__file__): Path(module.__file__).read_bytes() for module in modules}
        generic_matcher = pattern_matcher.PatternMatcherPass.apply
        torch.compiler.config.cache_key_tag = "caller-tag"
        runtime_patches.apply()
        targets = (memory.assign_memory_planning_info_for_scheduler_nodes,
                   post_grad.decompose_auto_functionalized, scheduler.BaseSchedulerNode.decide_inplace_update,
                   output_graph.OutputGraph.check_event_record_after_input_mutation,
                   output_graph.OutputGraph.check_input_mutation_on_current_stream)
        expected_tag = "caller-tag;" + runtime_patches.identity()
        assert torch.compiler.config.cache_key_tag == expected_tag
        runtime_patches.apply()
        assert targets == (memory.assign_memory_planning_info_for_scheduler_nodes,
                           post_grad.decompose_auto_functionalized, scheduler.BaseSchedulerNode.decide_inplace_update,
                           output_graph.OutputGraph.check_event_record_after_input_mutation,
                           output_graph.OutputGraph.check_input_mutation_on_current_stream)
        assert torch.compiler.config.cache_key_tag == expected_tag
        assert pattern_matcher.PatternMatcherPass.apply is generic_matcher
        assert all(path.read_bytes() == content for path, content in before.items())
        assert not torch.cuda.is_initialized()
    ''')


def test_incompatible_version_and_context_publish_no_partial_patch():
    _run('''
        import torch
        from torch._dynamo.output_graph import OutputGraph
        from torch._inductor import scheduler
        from torch._inductor.fx_passes import post_grad
        from ignition import runtime_patches
        from ignition.errors import PreparationError

        original = (OutputGraph.check_event_record_after_input_mutation,
                    post_grad.decompose_auto_functionalized, scheduler.BaseSchedulerNode.decide_inplace_update)
        version = torch.__version__
        torch.__version__ = "unsupported"
        try:
            runtime_patches.apply()
        except PreparationError as error:
            assert "require torch==" in str(error)
        else:
            raise AssertionError("unsupported Torch accepted")
        torch.__version__ = version
        from ignition.runtime_patches import scheduler as patches
        builder = patches.replacements
        def incompatible():
            raise PreparationError("missing scheduler context")
        patches.replacements = incompatible
        try:
            runtime_patches.apply()
        except PreparationError as error:
            assert "missing scheduler context" in str(error)
        else:
            raise AssertionError("incompatible source accepted")
        assert original == (OutputGraph.check_event_record_after_input_mutation,
                            post_grad.decompose_auto_functionalized, scheduler.BaseSchedulerNode.decide_inplace_update)
        assert not runtime_patches._APPLIED
        patches.replacements = builder
        runtime_patches.apply()
    ''')


@pytest.mark.parametrize("kind", ["SPAWN", "FORK"])
def test_inductor_worker_installs_matching_patch_identity_before_first_job(kind):
    _run('''
        import torch
        from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool
        from ignition import runtime_patches

        runtime_patches.apply()
        pool = SubprocPool(1, kind=SubprocKind.KIND)
        try:
            worker_tag = pool.submit(eval, "__import__('torch').compiler.config.cache_key_tag").result(timeout=30)
            assert worker_tag == torch.compiler.config.cache_key_tag
            pool.submit(runtime_patches.apply).result(timeout=30)
            repeated = pool.submit(eval, "__import__('torch').compiler.config.cache_key_tag").result(timeout=30)
            assert repeated == worker_tag
        finally:
            pool.shutdown()
    '''.replace("SubprocKind.KIND", f"SubprocKind.{kind}"))


def test_triton_bootstrap_does_not_import_torch():
    _run('''
        import sys
        from ignition import runtime_patches
        runtime_patches.apply_triton()
        from triton.runtime.build import platform_key
        assert platform_key.__module__ == "ignition.runtime_patches.triton"
        assert "torch" not in sys.modules
    ''')


def test_direct_spawned_inductor_worker_installs_before_first_job():
    _run('''
        import multiprocessing
        import os
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial
        from ignition import runtime_patches
        from torch._inductor import async_compile

        runtime_patches.apply()
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                initializer=partial(async_compile._async_compile_initializer, os.getpid())) as pool:
            tag = pool.submit(eval, "__import__('torch').compiler.config.cache_key_tag").result(timeout=120)
            assert tag == runtime_patches.identity()
    ''')


def test_python_subprocess_env_preserves_sys_path_precedence():
    _run('''
        import os
        import sys
        import torch
        from ignition import runtime_patches
        from torch._inductor import autotune_process, cpu_vec_isa, utils as inductor_utils
        from torch._inductor.compile_worker import subproc_pool

        sys.path.insert(0, "/tmp/flare-overlay-site-packages")
        runtime_patches.apply()
        patched = inductor_utils.python_subprocess_env
        assert subproc_pool.python_subprocess_env is patched
        assert autotune_process.python_subprocess_env is patched
        assert cpu_vec_isa.python_subprocess_env is patched
        entries = subproc_pool.python_subprocess_env()["PYTHONPATH"].split(os.pathsep)
        torch_package_root = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
        assert entries[0] == "/tmp/flare-overlay-site-packages"
        assert entries[-1] == torch_package_root
    ''')


def test_b12x_offline_worker_installs_triton_fix_before_first_job():
    _run('''
        from ignition import runtime_patches
        from b12x._lib.compile_pool import CompilePool

        runtime_patches.apply()
        with CompilePool(device_ordinal=0, compute_capability=(12, 0), device_uuid="runtime-patch-test",
                         product_name="NVIDIA RTX PRO 6000 Blackwell", sm_count=188,
                         max_shared_memory_per_block=101376, max_shared_memory_per_multiprocessor=102400,
                         workers=1) as pool:
            result = pool._pool.apply_async(eval, ("(__import__('triton.runtime.build', fromlist=['platform_key'])."
                "platform_key.__module__, __import__('torch').cuda.is_initialized())",)).get(timeout=120)
            assert result == ("ignition.runtime_patches.triton", False)
    ''')


def test_cuda_graph_destroy_callbacks_and_object_retention_are_available_after_apply():
    _run('''
        import gc
        import weakref
        from ignition import runtime_patches
        import torch
        from torch.cuda import graphs

        runtime_patches.apply()
        assert hasattr(graphs, "_RetainedCallbacks")
        assert hasattr(graphs.CUDAGraph, "register_destroy_callback")
        assert hasattr(graphs.CUDAGraph, "retain_object")
        assert not torch.cuda.is_initialized()

        class Retained:
            pass

        class FakeGraph:
            _arm_retained = getattr(graphs.CUDAGraph, "_arm_retained")
            register_destroy_callback = graphs.CUDAGraph.register_destroy_callback
            retain_object = graphs.CUDAGraph.retain_object

            def __init__(self):
                self._retained_finalizer = None
                self._arm_retained()

            def reset(self):
                self._retained.fire()
                if self._retained_finalizer is not None:
                    self._retained_finalizer.detach()
                self._arm_retained()

        events = []
        owner = Retained()
        owner_ref = weakref.ref(owner)
        graph = FakeGraph()
        graph.register_destroy_callback(lambda: events.append("first"))
        graph.retain_object(owner, synchronize_before_release=True)
        del owner
        gc.collect()
        assert owner_ref() is not None
        assert graph._retained.sync_before_fire is True

        synced = []
        class Stream:
            def synchronize(self):
                synced.append(owner_ref() is not None)

        graph._retained.replay_streams.add(Stream())
        graph.reset()
        gc.collect()
        assert synced == [True]
        assert events == ["first"]
        assert owner_ref() is None

        second_events = []
        graph.register_destroy_callback(lambda: second_events.append("gc"))
        graph_ref = weakref.ref(graph)
        del graph
        gc.collect()
        assert graph_ref() is None
        assert second_events == ["gc"]
    ''')


def test_fx_graph_runnable_repro_is_deferred_when_structured_tracing_is_disabled():
    _run('''
        import types
        import torch
        from torch._inductor import compile_fx
        from ignition import runtime_patches

        runtime_patches.apply()
        code = compile_fx._InProcessFxCompile.codegen_and_compile.__code__
        nested = {c.co_name for c in code.co_consts if isinstance(c, types.CodeType)}
        assert "_fx_graph_runnable_payload" in nested
        assert not torch.cuda.is_initialized()
    ''')


def test_ngc_26_08_versions_are_accepted():
    assert "2.14.0a0+4fdf77b940.nv26.08" in runtime_patches._SUPPORTED_TORCH_VERSIONS
    assert "3.8.0+git4c7e62b7.nv26.8" in runtime_patches._SUPPORTED_TRITON_VERSIONS


def test_cuda_graphs_backport_helpers_work_standalone():
    import gc
    import weakref
    from ignition.runtime_patches import cuda_graphs

    class Retained:
        pass

    class FakeGraph:
        _arm_retained = cuda_graphs._arm_retained
        register_destroy_callback = cuda_graphs.register_destroy_callback
        retain_object = cuda_graphs.retain_object

        def __init__(self):
            self._retained_finalizer = None
            self._arm_retained()

        def reset(self):
            self._retained.fire()
            if self._retained_finalizer is not None:
                self._retained_finalizer.detach()
            self._arm_retained()

    events = []
    owner = Retained()
    owner_ref = weakref.ref(owner)
    graph = FakeGraph()
    graph.register_destroy_callback(lambda: events.append("first"))
    graph.retain_object(owner, synchronize_before_release=True)
    del owner
    gc.collect()
    assert owner_ref() is not None
    assert graph._retained.sync_before_fire is True

    synced = []

    class Stream:
        def synchronize(self):
            synced.append(owner_ref() is not None)

    graph._retained.replay_streams.add(Stream())
    graph.reset()
    gc.collect()
    assert synced == [True]
    assert events == ["first"]
    assert owner_ref() is None

    second_events = []
    graph.register_destroy_callback(lambda: second_events.append("gc"))
    graph_ref = weakref.ref(graph)
    del graph
    gc.collect()
    assert graph_ref() is None
    assert second_events == ["gc"]
