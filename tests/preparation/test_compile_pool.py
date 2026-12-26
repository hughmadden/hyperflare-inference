# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiler workers receive tensor layouts and aliases without tensor contents."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses import FakeTensor

from ignition.preparation.forward_metadata import dumps, loads


@pytest.mark.parametrize("integrated,expected", [(False, 2), (True, 1)])
def test_compiler_concurrency_accounts_for_shared_device_ram(monkeypatch, integrated, expected):
    from ignition.preparation import compile_pool, host_memory

    free = (24 if host_memory.os.name == "nt" else 2) if integrated else 72
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    pool = compile_pool.CompilePool("cuda:0")
    assert pool.workers == expected
    assert pool.options["compile_threads"] == 1


def test_forward_compiler_uses_explicit_host_budget_without_eight_worker_cap(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (96 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 1032 << 30)
    monkeypatch.setattr(host_memory, "cpu_workers", lambda requested=None: requested or 64)
    monkeypatch.setattr(compile_pool, "cpu_workers", host_memory.cpu_workers)
    assert compile_pool.CompilePool("cuda:0", compile_workers=32).workers == 32
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (12 << 30, 96 << 30))
    # A discrete GPU's worker holds 1 GiB.
    assert compile_pool.CompilePool("cuda:0", compile_workers=32, headroom_bytes=2 << 30).workers == 10


def test_metadata_preserves_tensor_aliases_and_offsets():
    storage = torch.empty(1024, dtype=torch.uint8)
    original = SimpleNamespace(storage=storage, part=storage.view(torch.float32)[16:48],
        alias=storage.view(torch.bfloat16), independent=torch.empty(1024, dtype=torch.uint8))
    original.again = original.part
    restored = loads(dumps(original))
    assert restored.again is restored.part
    assert isinstance(restored.storage, FakeTensor)
    for name in ('storage', 'part', 'alias', 'independent'):
        source, target = getattr(original, name), getattr(restored, name)
        assert (target.shape, target.stride(), target.storage_offset(), target.dtype, target.device) == (
            source.shape, source.stride(), source.storage_offset(), source.dtype, source.device)
    assert restored.storage.untyped_storage()._cdata == restored.part.untyped_storage()._cdata
    assert restored.storage.untyped_storage()._cdata == restored.alias.untyped_storage()._cdata
    assert restored.storage.untyped_storage()._cdata != restored.independent.untyped_storage()._cdata


def test_metadata_size_is_independent_of_storage_size():
    small = torch.empty(16, device='meta')
    large = torch.empty(1 << 35, device='meta')
    assert len(dumps(large)) < len(dumps(small)) + 32
    restored = loads(dumps(large))
    assert restored.numel() == 1 << 35
    assert restored.untyped_storage().device.type == 'meta'


def test_checkpoint_model_class_loads_in_fresh_worker(tmp_path):
    import subprocess
    import sys

    cache = tmp_path / 'modules'
    source = tmp_path / 'checkpoint'
    source.mkdir()
    (source / 'modeling_test.py').write_text(
        'import torch\n'
        'class CheckpointLayer(torch.nn.Linear):\n'
        '    pass\n'
    )
    payload = tmp_path / 'forward.pkl'
    producer = '''
import sys
from pathlib import Path
from transformers import dynamic_module_utils
from ignition.preparation.forward_metadata import dumps
dynamic_module_utils.HF_MODULES_CACHE = sys.argv[1]
layer = dynamic_module_utils.get_class_from_dynamic_module(
    'modeling_test.CheckpointLayer', sys.argv[2], local_files_only=True)
Path(sys.argv[3]).write_bytes(dumps(layer(16, 32, device='meta')))
'''
    subprocess.run([sys.executable, '-c', producer, str(cache), str(source), str(payload)],
                   check=True, capture_output=True, text=True)
    code = '''
import sys
from pathlib import Path
from transformers import dynamic_module_utils
from torch._subclasses import FakeTensor
from ignition.preparation.forward_metadata import loads
dynamic_module_utils.HF_MODULES_CACHE = sys.argv[1]
assert sys.argv[1] not in sys.path
assert not any(name.startswith('transformers_modules.') for name in sys.modules)
layer = loads(Path(sys.argv[2]).read_bytes())
assert type(layer).__name__ == 'CheckpointLayer'
assert isinstance(layer.weight, FakeTensor)
assert tuple(layer.weight.shape) == (32, 16)
'''
    subprocess.run([sys.executable, '-c', code, str(cache), str(payload)],
                   check=True, capture_output=True, text=True)


def test_preparation_closures_cannot_execute_in_compiler():
    owner = SimpleNamespace(callback=lambda: pytest.fail('preparation must not run'))
    restored = loads(dumps(owner))
    with pytest.raises(RuntimeError, match='process-local resource'):
        restored.callback.anything


@pytest.mark.parametrize("kind", ["storage", "session", "recorded_session"])
def test_preparation_resources_do_not_serialize_active_core_storage(kind):
    from b12x.preparation import PreparationSession
    from ignition.preparation.core_storage import CoreStorage
    from ignition.preparation.tensor_metadata import NumericStorage, _NUMERIC_STORAGE
    from ignition.preparation.tuning import RecordedPreparationSession

    with NumericStorage() as registry:
        storage = CoreStorage.__new__(CoreStorage)
        storage.numeric_storage = registry
        resource = storage
        if kind != "storage":
            cls = PreparationSession if kind == "session" else RecordedPreparationSession
            resource = cls.__new__(cls)
            resource.benchmark_storage = storage
        restored = loads(dumps(SimpleNamespace(resource=resource, alias=resource)))
        assert restored.resource is restored.alias
        with pytest.raises(RuntimeError, match="process-local resource"):
            restored.resource.numeric_storage
        assert storage.numeric_storage is registry and _NUMERIC_STORAGE.get() is registry


def test_native_lock_methods_are_not_rebound_in_worker():
    from threading import Lock

    lock = Lock()
    restored = loads(dumps(SimpleNamespace(lock=lock, acquire=lock.acquire)))
    assert not lock.locked()
    with pytest.raises(RuntimeError, match='process-local resource'):
        restored.lock.acquire


def _probe_worker_runtime():
    import os
    import torch
    from ignition import runtime_patches

    torch_root = os.path.dirname(os.path.dirname(os.path.abspath(torch.__file__)))
    return (
        runtime_patches._APPLIED,
        os.environ.get("PYTHONPATH", "").split(os.pathsep),
        torch_root,
    )


@pytest.mark.parametrize('operator', [torch.ops.aten, torch.ops.aten.add, torch.ops.aten.add.Tensor])
def test_resolvable_torch_operator_bindings_survive_worker_roundtrip(operator):
    restored = loads(dumps(SimpleNamespace(operator=operator)))
    assert restored.operator is operator
    if operator is torch.ops.aten:
        result = restored.operator.add.Tensor(torch.ones(1), torch.ones(1))
    else:
        result = restored.operator(torch.ones(1), torch.ones(1))
    assert torch.equal(result, torch.full((1,), 2.))


def test_custom_resolvable_and_rank_local_torch_ops_roundtrip_accurately():
    from ignition.preparation import compilation

    assert compilation._snapshot is not None
    restored_global = loads(dumps(SimpleNamespace(op=torch.ops.flare.snapshot.default)))
    assert restored_global.op is torch.ops.flare.snapshot.default

    @torch.library.custom_op("flare_test_local_ops::rank_only", mutates_args=())
    def _rank_only(x: torch.Tensor) -> torch.Tensor:
        return x

    restored_local = loads(dumps(SimpleNamespace(
        overload=torch.ops.flare_test_local_ops.rank_only.default,
        packet=torch.ops.flare_test_local_ops.rank_only,
        missing_ns=torch.ops.flare_nonexistent_ns_474,
    )))
    with pytest.raises(RuntimeError, match='process-local resource Torch operator binding'):
        restored_local.overload(torch.ones(1))
    with pytest.raises(RuntimeError, match='process-local resource Torch operator binding'):
        restored_local.packet(torch.ones(1))
    with pytest.raises(RuntimeError, match='process-local resource Torch operator binding'):
        restored_local.missing_ns.anything


def test_anonymous_builtin_method_is_process_local():
    import types

    anonymous = torch.ops.aten.add.Tensor._op
    assert isinstance(anonymous, types.BuiltinMethodType) and not anonymous.__name__
    restored = loads(dumps(SimpleNamespace(method=anonymous)))
    with pytest.raises(RuntimeError, match=r'process-local resource .*\.<anonymous>'):
        restored.method()


def test_importable_native_extensions_remain_available_to_workers(monkeypatch):
    import sys
    import types
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    import torch._C

    assert isinstance(torch._C.__spec__.loader, ExtensionFileLoader)
    restored = loads(dumps(SimpleNamespace(module=torch._C)))
    assert restored.module is torch._C

    editable_name = "flare_editable_ext_test"
    editable = types.ModuleType(editable_name)
    editable_spec = ModuleSpec(editable_name, ExtensionFileLoader(editable_name, "/virtual/editable_ext.so"))
    editable.__spec__ = editable_spec

    class EditableFinder:
        @staticmethod
        def find_spec(fullname, path=None, target=None):
            return editable_spec if fullname == editable_name else None

    monkeypatch.setitem(sys.modules, editable_name, editable)
    monkeypatch.setattr(sys, "meta_path", [EditableFinder, *sys.meta_path])
    restored_editable = loads(dumps(SimpleNamespace(module=editable)))
    assert restored_editable.module is editable


def test_unimportable_native_extension_module_is_process_local():
    import types
    from importlib.machinery import ExtensionFileLoader, ModuleSpec

    extension = types.ModuleType("flare_nonexistent_jit_ext")
    extension.__spec__ = ModuleSpec("flare_nonexistent_jit_ext",
                                    ExtensionFileLoader("flare_nonexistent_jit_ext", "/nonexistent/ext.so"))
    restored = loads(dumps(SimpleNamespace(module=extension)))
    with pytest.raises(RuntimeError, match="process-local resource native extension flare_nonexistent_jit_ext"):
        restored.module.launch


def test_metadata_preserves_custom_tensor_attributes_and_ignores_lazy_fake_attrs():
    from torch._subclasses import FakeTensorMode
    from ignition.preparation.forward_metadata import _tensor_user_attributes

    plain = torch.empty(16, dtype=torch.float32)
    annotated = torch.empty((16, 32), dtype=torch.float8_e4m3fn)
    annotated.sf = torch.empty((16, 1), dtype=torch.int32)
    annotated.scale_mode = "block"
    restored = loads(dumps(SimpleNamespace(plain=plain, annotated=annotated)))
    assert isinstance(restored.plain, FakeTensor)
    assert isinstance(restored.annotated, FakeTensor)
    assert not hasattr(restored.plain, "sf")
    assert isinstance(restored.annotated.sf, FakeTensor)
    assert tuple(restored.annotated.sf.shape) == (16, 1)
    assert restored.annotated.sf.dtype == torch.int32
    assert restored.annotated.scale_mode == "block"

    mode = FakeTensorMode(allow_non_fake_inputs=True)
    fake = mode.from_tensor(torch.ones(4))
    fake.constant = torch.ones(4)
    fake.real_tensor = torch.ones(4)
    fake.item_memo = 1.0
    fake.pytype = torch.Tensor
    fake._debug_trace = "trace"
    fake.user_tag = "keep"
    assert _tensor_user_attributes(fake) == {"user_tag": "keep"}


import enum


class _DynamicIgnitionEnum(enum.Enum):
    __module__ = "ignition.test_enum_identity"
    ALPHA = "alpha"

    def __getattr__(self, name):
        raise AttributeError(name)


def test_metadata_preserves_ignition_enum_and_builtin_subclass_identity(monkeypatch):
    import sys
    import types
    from ignition.preparation.frontend import PromptEncoder

    member = PromptEncoder.PROMPT_JINJA
    assert loads(dumps(member)) is member

    mod = types.ModuleType("ignition.test_enum_identity")
    mod._DynamicIgnitionEnum = _DynamicIgnitionEnum
    monkeypatch.setitem(sys.modules, "ignition.test_enum_identity", mod)
    assert loads(dumps(_DynamicIgnitionEnum.ALPHA)) is _DynamicIgnitionEnum.ALPHA


def test_compile_pool_starts_real_worker_with_runtime_patches_and_sys_path_precedence(tmp_path):
    import os
    from pathlib import Path
    import subprocess
    import sys

    if os.name == "nt":
        pytest.skip("SubprocPool child runtime-patch test targets POSIX SubprocPool")

    sentinel = str(tmp_path / "overlay-site-packages")
    code = '''
import os
import sys
from pathlib import Path

sentinel = sys.argv[1]
output = Path(sys.argv[2])
sys.path.insert(0, sentinel)

from ignition import runtime_patches
from ignition.preparation import compile_pool
from tests.preparation.test_compile_pool import _probe_worker_runtime

assert runtime_patches._APPLIED is False
with compile_pool.CompilePool("cuda:0", workers=1) as pool:
    future = pool.submit_payload(b"invalid", output)
    try:
        future.result(timeout=30)
    except Exception:
        pass
    assert runtime_patches._APPLIED is True
    worker_applied, worker_pythonpath, torch_root = pool.pool.submit(_probe_worker_runtime).result(timeout=30)
assert worker_applied is True
assert worker_pythonpath[0] == sentinel
assert worker_pythonpath[-1] == torch_root
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    subprocess.run([sys.executable, "-c", code, sentinel, str(tmp_path / "dummy.bin")],
                   check=True, env=env, capture_output=True, text=True)


def test_selected_plan_metadata_survives_without_registering_a_worker_plan():
    from b12x.preparation.types import Plan, plan_from_handle, require_prepared

    plan = Plan(contract=SimpleNamespace(component_id='test.layout'), query=None,
                _compile_jobs=lambda *args: (), _memory_requirements=lambda *args: None,
                _materialize=lambda *args: None)
    selected = SimpleNamespace(closed=False, state=SimpleNamespace(tiles=17, scratch=torch.empty(32)),
                               selection=SimpleNamespace(config='selected'))
    object.__setattr__(plan, '_prepared', selected)
    restored = loads(dumps(plan))
    state = require_prepared(restored, 'test.layout')
    assert state.tiles == 17 and isinstance(state.scratch, FakeTensor)
    assert restored.selection.config == 'selected'
    assert restored.handle == plan.handle and plan_from_handle(plan.handle) is plan


def test_attention_layout_restores_before_forwarding_attribute_lookups():
    from b12x.attention._shared.contiguous.api import AttentionPlan, VarlenAttentionPlan

    for kind in (AttentionPlan, VarlenAttentionPlan):
        plan = kind(key=SimpleNamespace(tokens=128), compiled=object(), cutlass_dtype=float)
        restored = loads(dumps(plan))
        assert restored.tokens == 128



# A discrete GPU's worker holds 1 GiB, so 3 GiB free compile three forwards at once.
@pytest.mark.parametrize(("requested", "free_gib", "workers", "threads"),
                         [(None, 95, 8, 1), (None, 3, 3, 1), (32, 95, 32, 1), (32, 3, 3, 1)])
def test_compile_pool_sizes_workers_from_free_device_memory(monkeypatch, requested, free_gib, workers, threads):
    from ignition.preparation import compile_pool

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_gib << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr("ignition.preparation.host_memory.available_bytes", lambda: 1032 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 64)
    pool = compile_pool.CompilePool("cuda:0", compile_workers=requested)
    assert (pool.workers, pool.options["compile_threads"]) == (workers, threads)


@pytest.mark.parametrize("integrated,workers,threads", [(False, 2, 1), (True, 1, 1)])
def test_compiler_reuses_its_budgeted_worker_pool(monkeypatch, tmp_path, integrated, workers, threads):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (72 << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    executors = []

    class Executor:
        def __init__(self, count, *, kind=None, mp_context=None):
            self.calls, self.closed = [], False
            assert count == workers
            if compile_pool.os.name == "nt":
                assert mp_context.get_start_method() == "spawn"
            else:
                assert kind == subproc_pool.SubprocKind.SPAWN
            executors.append(self)

        def submit(self, function, *arguments):
            self.calls.append(arguments)
            future = Future()
            future.set_result(None)
            return future

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(subproc_pool, "SubprocPool", Executor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", Executor)
    with compile_pool.CompilePool("cuda:0") as pool:
        pool.submit(SimpleNamespace(), tmp_path / "first.bin")
        pool.submit(SimpleNamespace(), tmp_path / "second.bin")
    (executor,) = executors
    assert [call[3] for call in executor.calls] == [str(tmp_path / "first.bin"), str(tmp_path / "second.bin")]
    assert all(call[2]["compile_threads"] == threads for call in executor.calls)
    assert executor.closed and compile_pool._OPTIONS["compile_threads"] == 16


def test_compile_pool_propagates_bound_source_roots_to_workers(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import aot, compile_pool, forward_metadata, host_memory
    from ignition.preparation.source_identity import current_source_roots, source_roots

    pkg_dir = tmp_path / "bound_recipe_pkg"
    pkg_dir.mkdir()
    captured = []

    class Executor:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, function, *arguments):
            captured.append((function, arguments))
            future = Future()
            future.set_result(None)
            return future

        def shutdown(self):
            pass

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (48 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    monkeypatch.setattr(subproc_pool, "SubprocPool", Executor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", Executor)

    with source_roots((("bound_recipe_pkg", pkg_dir),)):
        with compile_pool.CompilePool("cuda:0", workers=1) as pool:
            pool.submit(SimpleNamespace(), tmp_path / "out.bin")
    assert len(captured) == 1
    fn, args = captured[0]
    assert fn is compile_pool._compile_forward
    assert args[6] == (("bound_recipe_pkg", str(pkg_dir)),)

    observed_roots = []
    monkeypatch.setattr(compile_pool.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_grad_enabled", lambda flag: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setattr(forward_metadata, "loads", lambda payload: "forward")

    def fake_aot_forward(forward, *, options=None):
        observed_roots.append(current_source_roots())
        return "artifact"

    monkeypatch.setattr(aot, "aot_forward", fake_aot_forward)
    monkeypatch.setattr(aot, "_save_compiled_function", lambda artifact, path: None)
    compile_pool._compile_forward(*args)
    assert observed_roots == [(("bound_recipe_pkg", pkg_dir),)]
    assert current_source_roots() == ()


def test_compile_pool_propagates_active_sm_budget_to_workers(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from contextlib import contextmanager
    import b12x._lib.utils.device as b12x_dev
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import aot, compile_pool, forward_metadata, host_memory, kv_codec

    gb10 = kv_codec.compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gb10)

    active_limits: dict[int, list[int]] = {}

    @contextmanager
    def _fake_limit_active_sm_count(max_sms, *, device=None):
        assert isinstance(device, int) and not isinstance(device, bool)
        active_limits.setdefault(device, []).append(int(max_sms))
        try:
            yield min(active_limits[device])
        finally:
            active_limits[device].pop()

    def _fake_active_sm_count_limit(device=None):
        assert isinstance(device, int) and not isinstance(device, bool)
        stack = active_limits.get(device)
        return min(stack) if stack else None

    monkeypatch.setattr(
        b12x_dev, "limit_active_sm_count", _fake_limit_active_sm_count, raising=False
    )
    monkeypatch.setattr(
        b12x_dev, "active_sm_count_limit", _fake_active_sm_count_limit, raising=False
    )

    captured = []

    class Executor:
        def __init__(self, *args, **kwargs):
            pass

        def submit(self, function, *arguments):
            captured.append((function, arguments))
            future = Future()
            future.set_result(None)
            return future

        def shutdown(self):
            pass

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (48 << 30, 96 << 30))
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False)
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 64 << 30)
    monkeypatch.setattr(subproc_pool, "SubprocPool", Executor)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", Executor)

    with kv_codec.reserve_codec_sm_budget(0):
        with compile_pool.CompilePool("cuda:0", workers=1) as pool:
            pool.submit(SimpleNamespace(), tmp_path / "out.bin")

    assert len(captured) == 1
    fn, args = captured[0]
    assert fn is compile_pool._compile_forward
    assert args[7] == (gb10, 46)
    assert kv_codec.active_codec_sm_budget(0) is None
    assert kv_codec.active_sm_cap(0) is None

    observed_worker_state = []
    monkeypatch.setattr(compile_pool.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(torch, "set_grad_enabled", lambda flag: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)

    def fake_loads(_payload):
        observed_worker_state.append(
            ("loads", kv_codec.active_codec_sm_budget(0), kv_codec.active_sm_cap(0))
        )
        return "forward"

    def fake_aot_forward(forward, *, options=None):
        observed_worker_state.append(
            ("aot_forward", kv_codec.active_codec_sm_budget(0), kv_codec.active_sm_cap(0))
        )
        return "artifact"

    monkeypatch.setattr(forward_metadata, "loads", fake_loads)
    monkeypatch.setattr(aot, "aot_forward", fake_aot_forward)
    monkeypatch.setattr(aot, "_save_compiled_function", lambda artifact, path: None)
    compile_pool._compile_forward(*args)

    assert observed_worker_state == [
        ("loads", gb10, 46),
        ("aot_forward", gb10, 46),
    ]
    assert kv_codec.active_codec_sm_budget(0) is None
    assert kv_codec.active_sm_cap(0) is None


@pytest.mark.parametrize("integrated,workers", [(False, 2), (True, 1)])
def test_compilation_preserves_configured_headroom(monkeypatch, integrated, workers):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (72 << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    assert compile_pool.CompilePool("cuda:0", headroom_bytes=16 << 30).workers == workers
    with pytest.raises(MemoryError, match="headroom"):
        compile_pool.CompilePool("cuda:0", headroom_bytes=(72 << 30) - (512 << 20))


@pytest.mark.parametrize("pools,workers", [(1, [2]), (2, [1, 1]), (4, [1, 1, 0, 0])])
def test_ranks_sharing_a_host_split_its_compilers(monkeypatch, pools, workers):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (72 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    resources = [compile_pool.compiler_resources("cuda:0") for _ in range(pools)]
    assert compile_pool.allocate_workers(resources, [16] * pools, ["host"] * pools) == workers


def test_windows_compiler_workers_fit_host_ram_with_larger_device_budget(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(compile_pool, "os", SimpleNamespace(name="nt"))
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    monkeypatch.setattr(compile_pool, "device_memory_info", lambda device: (105 << 30, 110 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 48 << 30)
    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=8 << 30)
    assert (pool.workers, pool.options["compile_threads"]) == (1, 1)


def test_host_admission_leaves_zero_worker_ranks_when_ram_cannot_cover_every_owner():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(32, 104 << 30, 16, 32 << 30, 8 << 30)] * 16
    workers = allocate_workers(resources, [8] * 16, ["host"] * 16)
    assert workers == [1] * 3 + [0] * 13
    assert sum(workers) * (32 << 30) + (8 << 30) == 104 << 30


@pytest.mark.parametrize("limit,capacity,jobs,expected", [(3, 8, 100, 3), (16, 1, 100, 2), (16, 8, 1, 1)])
def test_host_admission_respects_cpu_device_and_missing_work_limits(limit, capacity, jobs, expected):
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(capacity, 1024 << 30, limit, 32 << 30, 8 << 30)] * 2
    workers = allocate_workers(resources, [jobs, 0], ["host"] * 2)
    assert sum(workers) == expected
    assert max(workers) <= capacity


def test_shared_device_admission_counts_host_and_device_storage_once():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(16, 76 << 30, 16, 34 << 30, 8 << 30)] * 4
    assert allocate_workers(resources, [10] * 4, ["host"] * 4) == [1, 1, 0, 0]
    resources = [CompilerResources(16, 84 << 30, 16, 34 << 30, 16 << 30)] * 4
    assert allocate_workers(resources, [10] * 4, ["host"] * 4) == [1, 1, 0, 0]


def test_host_admission_uses_conservative_peer_samples_and_independent_host_budgets():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(8, free << 30, limit, 32 << 30, 8 << 30)
                 for free, limit in [(136, 16), (136, 4), (72, 16), (136, 16)]]
    assert allocate_workers(resources, [10] * 4, ["a", "b", "a", "b"]) == [1, 2, 1, 2]


def test_cached_host_needs_no_compiler_capacity_but_missing_work_requires_one():
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(0, 0, 16, 32 << 30, 8 << 30)]
    assert allocate_workers(resources, [0], ["cached"]) == [0]
    with pytest.raises(MemoryError, match="host 'missing'.*1 missing forwards.*no capacity"):
        allocate_workers(resources, [1], ["missing"])


@pytest.mark.parametrize("shared_bytes,available", [(0, 10), (2, 12), (2, 24)])
def test_minimum_worker_allowance_preserves_one_worker_per_host(shared_bytes, available):
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    resources = [CompilerResources(8, available << 30, 16, (32 + shared_bytes) << 30, 8 << 30)] * 4
    assert allocate_workers(resources, [10] * 4, ["a", "b", "a", "b"]) == [1, 1, 0, 0]
    resources = [CompilerResources(8, 11 << 30, 16, 34 << 30, 8 << 30)] * 2
    with pytest.raises(MemoryError, match="no capacity"):
        allocate_workers(resources, [10] * 2, ["a"] * 2)


def test_explicit_forward_workers_are_bounded_by_cpu_affinity(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setattr(host_memory.os, "sched_getaffinity", lambda _: set(range(3)))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 1024 << 30)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (96 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    assert compile_pool.CompilePool("cuda:0", compile_workers=32).workers == 3


def test_admitted_pool_does_not_resample_resources(monkeypatch):
    from ignition.preparation import compile_pool

    monkeypatch.setattr(compile_pool, "compiler_resources", lambda *args, **kwargs: pytest.fail("resampled"))
    pool = compile_pool.CompilePool("cuda:0", workers=2)
    assert pool.workers == 2 and pool.options["compile_threads"] == 1


def _patch_compiler_memory(monkeypatch, *, integrated, available_gib, free_gib=None, total_gib=121,
                           reclaim_host_gib=0, reclaim_free_gib=0, cpu_limit=16, os_name=None):
    from ignition.preparation import compile_pool, host_memory

    state = {
        "available": int(available_gib * (1 << 30)),
        "free": int((available_gib if free_gib is None else free_gib) * (1 << 30)),
        "flushes": 0,
        "host_samples": 0,
    }

    def empty_cache():
        state["flushes"] += 1
        state["available"] += int(reclaim_host_gib * (1 << 30))
        state["free"] += int(reclaim_free_gib * (1 << 30))

    def available_bytes():
        state["host_samples"] += 1
        return state["available"]

    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", cpu_limit)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or cpu_limit)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=integrated))
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(host_memory, "available_bytes", available_bytes)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (state["free"], int(total_gib * (1 << 30))))
    if os_name is not None:
        monkeypatch.setattr(host_memory, "os", SimpleNamespace(name=os_name))
    return compile_pool, state


@pytest.mark.parametrize(
    ("headroom_gib", "initial_gib", "reclaimed_gib", "expected_workers"),
    [
        # Integrated GPU where device free - headroom_bytes < device_bytes (2 GiB):
        # empty_cache() runs and must also update host available_bytes() before clamping.
        (7, 8, 5, 1),
        # Integrated GPU where free - headroom_bytes >= device_bytes (4.5 >= 2 GiB), yet
        # host available - _HEADROOM_BYTES (1.5 GiB) is below the 4 GiB minimum worker allowance.
        (5, 9.5, 4, 1),
        # Integrated GPU where reclaimed cached segments unlock a second forward compiler worker.
        (8, 44, 34, 2),
    ],
)
def test_shared_memory_compiler_resources_resamples_host_available_after_empty_cache(
    monkeypatch, headroom_gib, initial_gib, reclaimed_gib, expected_workers
):
    compile_pool, state = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=initial_gib,
        reclaim_host_gib=reclaimed_gib, reclaim_free_gib=reclaimed_gib, os_name="posix",
    )
    resources = compile_pool.compiler_resources("cuda:0", headroom_bytes=headroom_gib << 30)
    assert state["flushes"] == 1
    assert resources.available == int((initial_gib + reclaimed_gib) * (1 << 30))
    assert compile_pool.allocate_workers([resources], [16], ["host"]) == [expected_workers]


def test_windows_shared_memory_compiler_resources_resamples_host_available_after_empty_cache(monkeypatch):
    compile_pool, state = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=10, free_gib=105, total_gib=110,
        reclaim_host_gib=4, os_name="nt",
    )
    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=8 << 30)
    assert state["flushes"] == 1
    assert pool.workers == 1


@pytest.mark.parametrize(
    ("free_gib", "reclaim_gib", "compile_workers", "expected_capacity"),
    [
        (2, 4, None, 6),
        # Explicit compile_workers > 8 flushes even when free >= 8 GiB if below requested workers.
        (9, 4, 12, 13),
    ],
)
def test_discrete_compiler_resources_flushes_cache_to_recover_device_worker_capacity(
    monkeypatch, free_gib, reclaim_gib, compile_workers, expected_capacity
):
    compile_pool, state = _patch_compiler_memory(
        monkeypatch, integrated=False, available_gib=512, free_gib=free_gib, total_gib=96,
        reclaim_free_gib=reclaim_gib,
    )
    resources = compile_pool.compiler_resources("cuda:0", compile_workers=compile_workers)
    assert state["flushes"] == 1
    assert state["host_samples"] == 1
    assert resources.capacity == expected_capacity


@pytest.mark.parametrize(
    ("integrated", "available_gib", "free_gib", "total_gib"),
    [
        (False, 512, 16, 96),
        (True, 300, 300, 512),
    ],
)
def test_compiler_resources_skips_empty_cache_when_memory_already_covers_max_workers(
    monkeypatch, integrated, available_gib, free_gib, total_gib
):
    compile_pool, state = _patch_compiler_memory(
        monkeypatch, integrated=integrated, available_gib=available_gib, free_gib=free_gib,
        total_gib=total_gib, os_name="posix",
    )
    resources = compile_pool.compiler_resources("cuda:0")
    assert state["flushes"] == 0
    assert resources.capacity == 8


@pytest.mark.parametrize("fail_flush", [False, True])
def test_prepare_ranks_flushes_cuda_cache_before_resource_barrier(monkeypatch, tmp_path, fail_flush):
    import torch.distributed as dist
    from ignition.preparation import aot, compile_pool

    events = []
    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.root = tmp_path
    cache.device = torch.device("cuda:0")
    cache.headroom_bytes = 0
    cache.options = {}
    cache.compile_workers = None
    cache.lock_gpu_clocks = False
    coordinator = SimpleNamespace(group=object(), ranks=(0,), hosts=("host-a",), spans_hosts=False)

    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, obj, group=None: out.__setitem__(0, obj))
    monkeypatch.setattr(dist, "barrier", lambda group=None: events.append("barrier"))
    monkeypatch.setattr(aot, "release_unused", lambda *args, **kwargs: events.append("release_unused"))

    def empty_cache():
        events.append("empty_cache")
        if fail_flush:
            raise RuntimeError("cache flush failed")

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    def fake_resources(*args, **kwargs):
        events.append("compiler_resources")
        return compile_pool.CompilerResources(1, 64 << 30, 1, 32 << 30, 8 << 30)

    monkeypatch.setattr(compile_pool, "compiler_resources", fake_resources)
    if fail_flush:
        with pytest.raises(RuntimeError, match="cache flush failed"):
            cache._prepare_ranks({}, {}, coordinator, progress=None, materialize=None, warmup=None, before_run=None)
    else:
        assert cache._prepare_ranks({}, {}, coordinator, progress=None, materialize=None, warmup=None, before_run=None) == {}
    assert events[:4] == ["release_unused", "empty_cache", "barrier", "compiler_resources"]


@pytest.mark.parametrize("recorded", [False, True])
def test_compiler_does_not_serialize_preparation_session_resources(recorded):
    from contextvars import ContextVar
    from b12x.preparation import PreparationSession
    from ignition.preparation.tuning import RecordedPreparationSession

    session = object.__new__(RecordedPreparationSession if recorded else PreparationSession)
    context = ContextVar("test_preparation_resource")
    token = context.set("owning rank")
    session.resource = token
    try:
        original = SimpleNamespace(session=session, selected=SimpleNamespace(tile=64),
                                   source=torch.empty(16))
        restored = loads(dumps(original))
        assert restored.selected.tile == 64
        assert isinstance(restored.source, FakeTensor)
        with pytest.raises(RuntimeError, match="process-local resource b12x preparation session"):
            restored.session.prepare()
        assert session.resource is token
    finally:
        context.reset(token)


@pytest.mark.parametrize(
    ("total_gib", "available_mib", "headroom_mib", "cpu_limit", "expected_workers", "expected_flushes"),
    [
        # 8 GiB unified SoC with ~520 MiB free (e.g. Gemma 4 E4B): admits 1 worker via min_worker_bytes.
        (7.37, 520, 128, 6, 1, 1),
        # Exact single-worker floor (128 MiB headroom + 256 MiB worker = 384 MiB).
        (7.37, 384, 128, 6, 1, 1),
        # 8 GiB unified SoC with ~1980 MiB free (e.g. Gemma 4 E2B): 1 worker below 2 GiB concurrency step.
        (7.37, 1980, 128, 6, 1, 1),
        # 8 GiB unified SoC with ~4300 MiB free: admits 2 workers (2 * 2 GiB + 128 MiB <= 4300 MiB).
        (7.37, 4300, 128, 6, 2, 1),
        # 16 GiB unified SoC (Orin NX) with 9 GiB free: admits 4 concurrent workers ((9 GiB - 128 MiB) // 2 GiB).
        (16, 9 * 1024, 128, 6, 4, 1),
        # 16 GiB unified SoC with enough free RAM to cover all 6 CPU workers skips empty_cache().
        (16, 13 * 1024, 128, 6, 6, 0),
    ],
)
def test_small_integrated_compile_pool_admits_bounded_workers(
    monkeypatch, total_gib, available_mib, headroom_mib, cpu_limit, expected_workers, expected_flushes
):
    compile_pool, state = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=available_mib / 1024, total_gib=total_gib,
        cpu_limit=cpu_limit, os_name="posix",
    )
    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=headroom_mib << 20)
    assert pool.workers == expected_workers
    assert state["flushes"] == expected_flushes


@pytest.mark.parametrize(
    ("available_mib", "headroom_mib"),
    [
        # Below 128 MiB OS floor + 256 MiB single-worker floor.
        (383, 128),
        # Default headroom_bytes=0 still enforces the 128 MiB OS floor + 256 MiB worker floor.
        (300, 0),
        # Explicit reserve/headroom is honored verbatim and never clamped.
        (1980, 2048),
    ],
)
def test_small_integrated_compile_pool_rejects_exhausted_memory_and_honors_explicit_headroom(
    monkeypatch, available_mib, headroom_mib
):
    compile_pool, _ = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=available_mib / 1024, total_gib=8,
        cpu_limit=6, os_name="posix",
    )
    with pytest.raises(MemoryError, match="no capacity"):
        compile_pool.CompilePool("cuda:0", headroom_bytes=headroom_mib << 20)


def test_small_integrated_compile_pool_boundaries_resampling_and_multi_rank(monkeypatch):
    # Empty-cache resampling recovers admission on <= 16 GiB Linux integrated SoCs.
    compile_pool, state = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=300 / 1024, total_gib=8,
        reclaim_host_gib=256 / 1024, reclaim_free_gib=256 / 1024, cpu_limit=6, os_name="posix",
    )
    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=128 << 20)
    assert state["flushes"] == 1
    assert pool.workers == 1

    # Multi-rank host sharing on small integrated SoCs caps total workers at the host budget.
    compile_pool, _ = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=5, total_gib=16, cpu_limit=6, os_name="posix",
    )
    resources = [compile_pool.compiler_resources("cuda:0", headroom_bytes=128 << 20) for _ in range(2)]
    assert compile_pool.allocate_workers(resources, [8, 8], ["host", "host"]) == [1, 1]

    # Exact > 16 GiB integrated boundary keeps the full 8 GiB / 34 GiB / 4 GiB integrated budget.
    compile_pool, _ = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=12, total_gib=16 + 1 / (1 << 30),
        cpu_limit=8, os_name="posix",
    )
    res_large = compile_pool.compiler_resources("cuda:0")
    assert (res_large.worker_bytes, res_large.headroom, res_large.min_worker_bytes) == (34 << 30, 8 << 30, 4 << 30)

    # Windows WDDM iGPUs reporting <= 16 GiB GPU budget keep full host budgets.
    compile_pool, _ = _patch_compiler_memory(
        monkeypatch, integrated=True, available_gib=24, free_gib=16, total_gib=16,
        cpu_limit=8, os_name="nt",
    )
    res_win = compile_pool.compiler_resources("cuda:0")
    assert (res_win.worker_bytes, res_win.headroom, res_win.min_worker_bytes) == (34 << 30, 8 << 30, 4 << 30)

    # 16 GiB discrete GPU stays on the discrete 1 GiB device / 8 GiB host / 2 GiB min budget.
    compile_pool, _ = _patch_compiler_memory(
        monkeypatch, integrated=False, available_gib=64, free_gib=4, total_gib=16, cpu_limit=16, os_name="posix",
    )
    res_disc = compile_pool.compiler_resources("cuda:0", headroom_bytes=1 << 30)
    assert (res_disc.capacity, res_disc.worker_bytes, res_disc.headroom, res_disc.min_worker_bytes) == (
        3, 32 << 30, 8 << 30, 2 << 30,
    )
    with pytest.raises(ValueError, match="min_worker_bytes"):
        compile_pool.CompilerResources(1, 4 << 30, 1, 2 << 30, 128 << 20)
    with pytest.raises(ValueError, match="positive"):
        compile_pool.CompilerResources(1, 4 << 30, 1, 2 << 30, 128 << 20, 0)


def _gpu_props(
    *,
    name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
    major=12,
    minor=0,
    multi_processor_count=188,
    shared_memory_per_block_optin=101376,
    is_integrated=False,
    uuid=None,
):
    return SimpleNamespace(
        name=name,
        major=major,
        minor=minor,
        multi_processor_count=multi_processor_count,
        shared_memory_per_block_optin=shared_memory_per_block_optin,
        is_integrated=is_integrated,
        uuid=uuid,
    )


def test_resolve_compile_gpus_handles_cuda_visible_devices_and_rejects_invalid_or_duplicates(monkeypatch):
    from ignition.planning import Gpu
    from ignition.preparation import compile_pool

    # Without CUDA_VISIBLE_DEVICES, logical ints map to their numeric strings.
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: _gpu_props(uuid=f"0000000{idx}-0000-0000-0000-000000000000"),
    )
    resolved = compile_pool._resolve_compile_gpus((0, 1, 2, 3), "cuda:0")
    assert [(item.env_entry, item.visible_ordinal) for item in resolved] == [
        ("0", 0), ("1", 1), ("2", 2), ("3", 3),
    ]

    # With CUDA_VISIBLE_DEVICES set, logical indices map through parent entries unambiguously.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9,10,11")
    resolved_cvd = compile_pool._resolve_compile_gpus("0-3", "cuda:0")
    assert [(item.env_entry, item.visible_ordinal) for item in resolved_cvd] == [
        ("8", 0), ("9", 1), ("10", 2), ("11", 3),
    ]
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        compile_pool._resolve_compile_gpus((0, 4), "cuda:0")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        compile_pool._resolve_compile_gpus((0,), "cuda:0")

    # After environment.apply restricts CUDA_VISIBLE_DEVICES to serving UUIDs, Gpu descriptors
    # keep visible_ordinal for serving GPUs and mark masked helpers as external (visible_ordinal=None).
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa,GPU-bbbb")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: _gpu_props(uuid=("aaaa", "bbbb")[idx]),
    )
    descriptors = (
        Gpu(0, "RTX", "GPU-aaaa", 96 << 30, 80 << 30, (12, 0)),
        Gpu(1, "RTX", "GPU-bbbb", 96 << 30, 80 << 30, (12, 0)),
        Gpu(2, "RTX", "GPU-cccc", 96 << 30, 95 << 30, (12, 0)),
        Gpu(3, "RTX", "GPU-dddd", 96 << 30, 95 << 30, (12, 0)),
    )
    resolved_uuids = compile_pool._resolve_compile_gpus(descriptors, "cuda:0")
    assert [(item.env_entry, item.visible_ordinal) for item in resolved_uuids] == [
        ("GPU-aaaa", 0), ("GPU-bbbb", 1), ("GPU-cccc", None), ("GPU-dddd", None),
    ]

    # Duplicates (by index, by UUID, and mixed index + same GPU's UUID) fail closed.
    with pytest.raises(ValueError, match="duplicate compile GPU"):
        compile_pool._resolve_compile_gpus((0, 0), "cuda:0")
    with pytest.raises(ValueError, match="duplicate compile GPU"):
        compile_pool._resolve_compile_gpus(("GPU-cccc", "GPU-cccc"), "cuda:0")
    with pytest.raises(ValueError, match="duplicate compile GPU"):
        compile_pool._resolve_compile_gpus((0, "GPU-aaaa"), "cuda:0")

    # Invalid types, values, and non-CUDA targets fail closed.
    for bad in ("", "   ", (True,), (-1,), ("",), ("gpu-bad",), ("0,1",), (torch.device("cpu"),)):
        with pytest.raises(ValueError):
            compile_pool._resolve_compile_gpus(bad, "cuda:0")
    with pytest.raises(ValueError, match="non-empty"):
        compile_pool.CompilePool("cuda:0", compile_gpus="")
    with pytest.raises(ValueError, match="CUDA target device"):
        compile_pool._resolve_compile_gpus((0,), "cpu")


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"major": 8, "minor": 9}, "compute capability"),
        ({"multi_processor_count": 144}, "multi_processor_count"),
        ({"name": "NVIDIA GeForce RTX 5090"}, "model"),
        ({"shared_memory_per_block_optin": 65536}, "shared_memory_per_block_optin"),
        ({"is_integrated": True}, "memory topology"),
    ],
)
def test_compile_pool_hardware_parity_rejects_mismatched_helper_gpu(monkeypatch, override, match):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    props_by_dev = {
        0: _gpu_props(uuid="aaaa"),
        1: _gpu_props(uuid="bbbb", **override),
    }

    def fake_props(dev):
        idx = dev.index if isinstance(dev, torch.device) else int(dev)
        return props_by_dev[idx]

    monkeypatch.setattr(torch.cuda, "get_device_properties", fake_props)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 512 << 30)

    with pytest.raises(ValueError, match=match):
        compile_pool.compiler_resources("cuda:0", compile_gpus=(0, 1))
    with pytest.raises(ValueError, match=match):
        compile_pool.CompilePool("cuda:0", compile_gpus=(0, 1), workers=2)


def test_external_helper_gpu_parity_and_worker_side_hardware_guard(monkeypatch):
    from ignition.preparation import compile_pool

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _gpu_props(uuid="aaaa"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    monkeypatch.setattr(compile_pool, "_nvml_cuda_cores_for_device", lambda _uuid, _env, **_kw: 24064)

    mismatched_external = compile_pool._ProbedCompileGpu(
        spec=compile_pool._ResolvedCompileGpu("GPU-bbbb", "GPU-bbbb", None, "uuid:bbbb"),
        hardware=compile_pool._GpuHardwareProfile(
            name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
            major=12,
            minor=0,
            multi_processor_count=None,
            shared_memory_per_block_optin=None,
            is_integrated=False,
            cuda_cores=16384,
            uuid="bbbb",
        ),
        free_bytes=95 << 30,
        total_bytes=96 << 30,
    )
    monkeypatch.setattr(compile_pool, "_probe_external_gpu", lambda _spec, **_kw: mismatched_external)
    with pytest.raises(ValueError, match="CUDA core count"):
        compile_pool.CompilePool("cuda:0", compile_gpus=("GPU-aaaa", "GPU-bbbb"), workers=2)

    # Worker-side guard fails closed before compilation if bound worker GPU differs.
    expected = _gpu_props().name, 12, 0, 188, 101376, False
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _gpu_props(multi_processor_count=170))
    with pytest.raises(ValueError, match="multi_processor_count"):
        compile_pool._verify_worker_hardware(torch.device("cuda:0"), expected)


def test_rank_sharding_and_cuda_visible_devices_ordinal_padding():
    from ignition.preparation import compile_pool

    specs = tuple(
        compile_pool._ResolvedCompileGpu(entry, f"gpu{i}", i, f"entry:{entry}")
        for i, entry in enumerate(("8", "9", "10", "11"))
    )
    # Disjoint strided partitioning across world_size=1, 2, 4.
    assert [s.env_entry for s in compile_pool._partition_compile_gpus(specs, rank=0, world_size=1)] == [
        "8", "9", "10", "11",
    ]
    assert [s.env_entry for s in compile_pool._partition_compile_gpus(specs, rank=0, world_size=2)] == ["8", "10"]
    assert [s.env_entry for s in compile_pool._partition_compile_gpus(specs, rank=1, world_size=2)] == ["9", "11"]
    assert [
        [s.env_entry for s in compile_pool._partition_compile_gpus(specs, rank=r, world_size=4)]
        for r in range(4)
    ] == [["8"], ["9"], ["10"], ["11"]]
    # Fewer helper GPUs than ranks leaves higher ranks with an empty slice (no VRAM double-counting).
    assert compile_pool._partition_compile_gpus(specs[:1], rank=0, world_size=2) == (specs[0],)
    assert compile_pool._partition_compile_gpus(specs[:1], rank=1, world_size=2) == ()

    # Ordinal padding preserves logical_ordinal for ranks 0..3 with strictly distinct entries.
    pool = ("8", "9", "10", "11")
    assert compile_pool._worker_cuda_env("8", logical_ordinal=0, padding_pool=pool) == ("8", 0)
    assert compile_pool._worker_cuda_env("9", logical_ordinal=1, padding_pool=pool) == ("8,9", 1)
    assert compile_pool._worker_cuda_env("10", logical_ordinal=2, padding_pool=pool) == ("8,9,10", 2)
    assert compile_pool._worker_cuda_env("11", logical_ordinal=3, padding_pool=pool) == ("8,9,10,11", 3)
    for target, ordinal in (("8", 0), ("9", 1), ("10", 2), ("11", 3)):
        cvd, resolved_ord = compile_pool._worker_cuda_env(target, logical_ordinal=ordinal, padding_pool=pool)
        parts = cvd.split(",")
        assert len(parts) == len(set(parts))
        assert parts[resolved_ord] == target

    # Edge cases: fewer distinct GPUs than logical_ordinal + 1 fall back to ordinal 0 without duplicates.
    assert compile_pool._worker_cuda_env("9", logical_ordinal=1, padding_pool=("9",)) == ("9", 0)
    assert compile_pool._worker_cuda_env("9", logical_ordinal=2, padding_pool=("8", "9")) == ("9", 0)


def test_multi_gpu_worker_sizing_bounds_vram_host_ram_and_compile_workers(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9,10,11")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 64)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)

    # Serving GPU 0 has only 2 GiB free (1 GiB headroom -> cap 1); idle GPUs 1..3 have 95 GiB free.
    free_by_idx = {0: 2 << 30, 1: 95 << 30, 2: 95 << 30, 3: 95 << 30}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev: (free_by_idx[dev.index if isinstance(dev, torch.device) else int(dev)], 96 << 30),
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 512 << 30)

    res = compile_pool.compiler_resources("cuda:0", headroom_bytes=1 << 30, compile_gpus=(0, 1, 2, 3))
    assert res.per_gpu_capacities == (1, 8, 8, 8)
    assert res.capacity == 25
    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30, compile_gpus=(0, 1, 2, 3))
    # Host RAM (512 - 8) // 32 = 15 workers; GPU 0 capped at 1, remaining 14 spread across GPUs 1..3.
    assert pool.workers == 15
    assert [(spec.env_entry, n) for spec, n in pool._helper_plan] == [("8", 1), ("9", 5), ("10", 5), ("11", 4)]

    # Tight host RAM (140 GiB -> 4 workers) bounds total workers across all 4 helper GPUs.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 140 << 30)
    tight_ram_pool = compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30, compile_gpus=(0, 1, 2, 3))
    assert tight_ram_pool.workers == 4
    assert [(spec.env_entry, n) for spec, n in tight_ram_pool._helper_plan] == [
        ("8", 1), ("9", 1), ("10", 1), ("11", 1),
    ]

    # Explicit --compile-workers caps total workers and skips zero-worker sub-pools.
    capped_pool = compile_pool.CompilePool(
        "cuda:0", headroom_bytes=1 << 30, compile_workers=2, compile_gpus=(0, 1, 2, 3),
    )
    assert capped_pool.workers == 2
    assert [(spec.env_entry, n) for spec, n in capped_pool._helper_plan] == [("8", 1), ("9", 1)]

    # Full serving GPU (cap 0) receives zero workers; idle helpers carry all admitted workers.
    free_by_idx[0] = 512 << 20
    idle_only = compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30, compile_gpus=(0, 1, 2, 3))
    assert idle_only.workers == 4
    assert [(spec.env_entry, n) for spec, n in idle_only._helper_plan] == [("9", 2), ("10", 1), ("11", 1)]

    # Multi-rank TP2 disjointly splits GPUs and shares host RAM and --compile-workers cap.
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 512 << 30)
    free_by_idx[0] = 2 << 30
    free_by_idx[1] = 2 << 30
    res_r0 = compile_pool.compiler_resources(
        "cuda:0", headroom_bytes=1 << 30, compile_workers=10, compile_gpus=(0, 1, 2, 3), rank=0, world_size=2,
    )
    res_r1 = compile_pool.compiler_resources(
        "cuda:1", headroom_bytes=1 << 30, compile_workers=10, compile_gpus=(0, 1, 2, 3), rank=1, world_size=2,
    )
    assert res_r0.per_gpu_capacities == (1, 95)
    assert res_r1.per_gpu_capacities == (1, 95)
    admitted = compile_pool.allocate_workers([res_r0, res_r1], [12, 12], ["host", "host"])
    assert admitted == [5, 5]
    pool_r1 = compile_pool.CompilePool(
        "cuda:1", workers=5, compile_gpus=(0, 1, 2, 3), rank=1, world_size=2,
        per_gpu_capacities=res_r1.per_gpu_capacities,
    )
    assert [(spec.env_entry, n) for spec, n in pool_r1._helper_plan] == [("9", 1), ("11", 4)]


def test_multi_gpu_compile_pool_posix_dispatch_env_isolation_and_shutdown(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool

    monkeypatch.setattr(compile_pool.os, "name", "posix")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9,10,11")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    compile_pool.runtime_patches.apply()
    monkeypatch.setattr("ignition.preparation.kv_codec.snapshot_active_sm_budget", lambda _dev: (None, None))

    created = []

    class FakeSubprocPool:
        def __init__(self, nprocs, *, kind=None):
            assert kind == subproc_pool.SubprocKind.SPAWN
            self.nprocs = nprocs
            self.child_cvd = subproc_pool.python_subprocess_env().get("CUDA_VISIBLE_DEVICES")
            self.parent_cvd_during_spawn = compile_pool.os.environ.get("CUDA_VISIBLE_DEVICES")
            self.calls = []
            self.closed = False
            created.append(self)

        def submit(self, fn, *args):
            self.calls.append((fn, args))
            fut = Future()
            fut.set_result(None)
            return fut

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(subproc_pool, "SubprocPool", FakeSubprocPool)

    # Rank 1 with 4-GPU pool gets GPUs ("9", "11") padded at logical ordinal 1 without mutating parent env.
    with compile_pool.CompilePool("cuda:1", workers=4, compile_gpus=(0, 1, 2, 3), rank=1, world_size=2) as pool:
        for idx in range(6):
            pool.submit_payload(f"p{idx}".encode(), tmp_path / f"f{idx}.bin")
        assert compile_pool.os.environ["CUDA_VISIBLE_DEVICES"] == "8,9,10,11"

    assert len(created) == 2
    assert [(p.child_cvd, p.nprocs) for p in created] == [("8,9", 2), ("8,11", 2)]
    assert all(p.parent_cvd_during_spawn == "8,9,10,11" for p in created)
    assert all(p.closed for p in created)
    # Round-robin dispatch across sub-pools preserves worker_device=cuda:1 and expected_hardware.
    assert [len(p.calls) for p in created] == [3, 3]
    for sub in created:
        for fn, args in sub.calls:
            assert fn is compile_pool._compile_forward
            assert args[1] == torch.device("cuda:1")
            assert args[8] == (
                "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 188, 101376, False,
            )

    # Shutdown still closes every remaining sub-pool if one sub-pool raises during shutdown.
    created.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with compile_pool.CompilePool("cuda:0", workers=2, compile_gpus=(0, 1)) as pool:
            pool.submit_payload(b"p", tmp_path / "x.bin")

            def failing_shutdown():
                created[0].closed = True
                raise RuntimeError("boom")

            created[0].shutdown = failing_shutdown
    assert all(p.closed for p in created)


def test_multi_gpu_compile_pool_windows_uses_worker_initializer_without_mutating_parent_env(monkeypatch, tmp_path):
    from concurrent.futures import Future
    import subprocess
    import sys
    from ignition.preparation import _worker_env, compile_pool

    monkeypatch.setattr(compile_pool, "os", SimpleNamespace(name="nt", environ=dict(compile_pool.os.environ)))
    compile_pool.os.environ["CUDA_VISIBLE_DEVICES"] = "8,9"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    monkeypatch.setattr(compile_pool.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr("ignition.preparation.kv_codec.snapshot_active_sm_budget", lambda _dev: (None, None))

    init_specs = []
    parent_cvds_during_submit = []
    closed = []

    class FakeProcessPoolExecutor:
        def __init__(self, max_workers, *, mp_context=None, initializer=None, initargs=()):
            assert mp_context.get_start_method() == "spawn"
            self.max_workers = max_workers
            init_specs.append((initializer, initargs))

        def submit(self, fn, *args):
            parent_cvds_during_submit.append(compile_pool.os.environ.get("CUDA_VISIBLE_DEVICES"))
            fut = Future()
            fut.set_result(None)
            return fut

        def shutdown(self):
            closed.append(True)

    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", FakeProcessPoolExecutor)

    with compile_pool.CompilePool("cuda:0", workers=2, compile_gpus=(0, 1)) as pool:
        pool.submit_payload(b"a", tmp_path / "a.bin")
        pool.submit_payload(b"b", tmp_path / "b.bin")
        assert compile_pool.os.environ["CUDA_VISIBLE_DEVICES"] == "8,9"

    assert init_specs == [
        (_worker_env.set_cuda_visible_devices, ("8",)),
        (_worker_env.set_cuda_visible_devices, ("9",)),
    ]
    assert parent_cvds_during_submit == ["8,9", "8,9"]
    assert len(closed) == 2

    # Confirm the worker initializer updates child CUDA_VISIBLE_DEVICES without importing torch.
    check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys; from ignition.preparation._worker_env import set_cuda_visible_devices; "
            "set_cuda_visible_devices('GPU-test-worker'); "
            "assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-test-worker'; "
            "assert 'torch' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0


def test_overlapping_multi_gpu_pool_launches_isolate_child_env_without_mutating_parent(monkeypatch, tmp_path):
    from concurrent.futures import Future
    import threading
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool

    monkeypatch.setattr(compile_pool.os, "name", "posix")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-1111,GPU-bbbb-2222")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    props_by_idx = {
        0: _gpu_props(uuid="aaaa-1111"),
        1: _gpu_props(uuid="bbbb-2222"),
    }
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: props_by_idx[dev.index if isinstance(dev, torch.device) else int(dev)],
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    compile_pool.runtime_patches.apply()
    monkeypatch.setattr("ignition.preparation.kv_codec.snapshot_active_sm_budget", lambda _dev: (None, None))

    both_spawning = threading.Barrier(2)
    observer_done = threading.Event()
    observed_child_cvds: dict[str, str | None] = {}
    observed_parent_cvds: list[str | None] = []
    observer_results: dict[str, object] = {}

    class SynchronizedSubprocPool:
        def __init__(self, nprocs, *, kind=None):
            child_cvd = subproc_pool.python_subprocess_env().get("CUDA_VISIBLE_DEVICES")
            observed_parent_cvds.append(compile_pool.os.environ.get("CUDA_VISIBLE_DEVICES"))
            both_spawning.wait(timeout=10)
            assert observer_done.wait(timeout=10)
            # Re-read child env after concurrent threads overlapped inside __init__.
            assert subproc_pool.python_subprocess_env().get("CUDA_VISIBLE_DEVICES") == child_cvd
            observed_child_cvds[threading.current_thread().name] = child_cvd

        def submit(self, fn, *args):
            fut = Future()
            fut.set_result(None)
            return fut

        def shutdown(self):
            pass

    monkeypatch.setattr(subproc_pool, "SubprocPool", SynchronizedSubprocPool)

    errors: list[BaseException] = []

    def launch(name: str, helper_uuid: str):
        try:
            with compile_pool.CompilePool("cuda:0", workers=1, compile_gpus=(helper_uuid,)) as pool:
                pool.submit_payload(b"p", tmp_path / f"{name}.bin").result(timeout=10)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def observer():
        try:
            # Wait until both pools have entered __init__, then resolve logical helper 1 and check ordinary child env.
            while len(observed_parent_cvds) < 2:
                pass
            observer_results["resolved"] = compile_pool._resolve_compile_gpus((1,), "cuda:0")
            observer_results["ordinary_child_cvd"] = subproc_pool.python_subprocess_env().get(
                "CUDA_VISIBLE_DEVICES"
            )
            observer_results["parent_cvd"] = compile_pool.os.environ.get("CUDA_VISIBLE_DEVICES")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)
        finally:
            observer_done.set()

    t_a = threading.Thread(target=launch, args=("pool-a", "GPU-aaaa-1111"), name="pool-a")
    t_b = threading.Thread(target=launch, args=("pool-b", "GPU-bbbb-2222"), name="pool-b")
    t_obs = threading.Thread(target=observer, name="observer")
    t_a.start()
    t_b.start()
    t_obs.start()
    for t in (t_a, t_b, t_obs):
        t.join(timeout=15)

    assert errors == []
    assert observed_child_cvds == {"pool-a": "GPU-aaaa-1111", "pool-b": "GPU-bbbb-2222"}
    assert observed_parent_cvds == ["GPU-aaaa-1111,GPU-bbbb-2222", "GPU-aaaa-1111,GPU-bbbb-2222"]
    assert [(s.env_entry, s.visible_ordinal) for s in observer_results["resolved"]] == [
        ("GPU-bbbb-2222", 1),
    ]
    assert observer_results["ordinary_child_cvd"] == "GPU-aaaa-1111,GPU-bbbb-2222"
    assert observer_results["parent_cvd"] == "GPU-aaaa-1111,GPU-bbbb-2222"


def test_forward_cache_root_ignores_compile_gpus(monkeypatch, tmp_path):
    from ignition.preparation import aot

    monkeypatch.setattr(aot.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr(aot.runtime_patches, "identity", lambda: "patch-id")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _gpu_props())
    monkeypatch.setattr("ignition.preparation.kv_codec.effective_device_sm_count", lambda _dev, sms: sms)

    single = aot.ForwardCache(namespace={"model": "demo"}, device="cuda:0", root=tmp_path)
    multi = aot.ForwardCache(
        namespace={"model": "demo"}, device="cuda:0", root=tmp_path, compile_gpus=(0, 1, 2, 3),
    )
    assert single.root == multi.root


def test_multi_gpu_compile_pool_dynamic_dispatch_and_partial_spawn_cleanup(monkeypatch, tmp_path):
    from concurrent.futures import Future
    from torch._inductor.compile_worker import subproc_pool
    from ignition.preparation import compile_pool

    monkeypatch.setattr(compile_pool.os, "name", "posix")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    monkeypatch.setattr(compile_pool.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr("ignition.preparation.kv_codec.snapshot_active_sm_budget", lambda _dev: (None, None))

    # Dynamic least-busy dispatch: pool 0 holds an unfinished job while pool 1 completes immediately.
    created = []

    class ControlledPool:
        def __init__(self, nprocs, *, kind=None):
            self.nprocs = nprocs
            self.calls = []
            self.closed = False
            created.append(self)

        def submit(self, fn, *args):
            fut = Future()
            self.calls.append((args[3], fut))
            return fut

        def shutdown(self):
            self.closed = True

    monkeypatch.setattr(subproc_pool, "SubprocPool", ControlledPool)
    with compile_pool.CompilePool(
        "cuda:0", workers=3, compile_gpus=(0, 1), per_gpu_capacities=(1, 2),
    ) as pool:
        f0 = pool.submit_payload(b"0", tmp_path / "0.bin")  # pool 0 (1/1 busy)
        f1 = pool.submit_payload(b"1", tmp_path / "1.bin")  # pool 1 (1/2 busy)
        f2 = pool.submit_payload(b"2", tmp_path / "2.bin")  # pool 1 (2/2 busy, lower ratio than pool 0)
        f1.set_result(None)  # frees a slot on pool 1 while pool 0 is still busy
        f3 = pool.submit_payload(b"3", tmp_path / "3.bin")  # routes to pool 1 (1/2 < 1/1)
        f0.set_result(None)
        f2.set_result(None)
        f3.set_result(None)

    assert [path for path, _ in created[0].calls] == [str(tmp_path / "0.bin")]
    assert [path for path, _ in created[1].calls] == [
        str(tmp_path / "1.bin"), str(tmp_path / "2.bin"), str(tmp_path / "3.bin"),
    ]
    assert all(p.closed for p in created)

    # Partial spawn failure shuts down already-created sub-pools and leaves parent env untouched.
    created.clear()

    class FailingSecondPool(ControlledPool):
        def __init__(self, nprocs, *, kind=None):
            if len(created) == 1:
                raise OSError("spawn failed on second GPU")
            super().__init__(nprocs, kind=kind)

    monkeypatch.setattr(subproc_pool, "SubprocPool", FailingSecondPool)
    with pytest.raises(OSError, match="spawn failed on second GPU"):
        with compile_pool.CompilePool("cuda:0", workers=2, compile_gpus=(0, 1)) as pool:
            pool.submit_payload(b"a", tmp_path / "a.bin")
    assert len(created) == 1 and created[0].closed
    assert compile_pool.os.environ["CUDA_VISIBLE_DEVICES"] == "8,9"


def test_explicit_empty_compile_gpus_disables_bound_helpers_in_pool(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(
            uuid=f"0000000{dev if isinstance(dev, int) else (torch.device(dev).index or 0)}",
        ),
    )
    free_by_idx = {0: 2 << 30, 1: 95 << 30}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev: (
            free_by_idx[dev if isinstance(dev, int) else (torch.device(dev).index or 0)],
            96 << 30,
        ),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 512 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 16)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)

    with compile_pool.bind_compile_gpus((1,)):
        # Explicit empty override disables the bound helper in BOTH admission and pool sizing.
        res = compile_pool.compiler_resources("cuda:0", headroom_bytes=1 << 30, compile_gpus=())
        assert res.capacity == 1
        assert res.per_gpu_capacities is None

        pool = compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30, compile_gpus=())
        assert pool.workers == 1
        assert pool._helper_plan is None

        # Inheriting (compile_gpus=None) still uses the bound helper GPU 1.
        bound_pool = compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30)
        assert bound_pool.workers == 8
        assert [(spec.env_entry, n) for spec, n in bound_pool._helper_plan] == [("9", 8)]


def test_compile_pool_explicit_workers_without_capacities_samples_live_per_gpu_limits(monkeypatch):
    from ignition.preparation import compile_pool

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    # GPU 0 is full (0 workers beyond 1 GiB headroom), GPU 1 fits 8 workers.
    free_by_idx = {0: 512 << 20, 1: 8 << 30}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev: (free_by_idx[dev.index if isinstance(dev, torch.device) else int(dev)], 96 << 30),
    )

    pool = compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30, workers=2, compile_gpus=(0, 1))
    assert [(spec.env_entry, n) for spec, n in pool._helper_plan] == [("9", 2)]

    with pytest.raises(ValueError, match="exceeds helper GPU capacity 8"):
        compile_pool.CompilePool("cuda:0", headroom_bytes=1 << 30, workers=10, compile_gpus=(0, 1))


def test_external_integrated_gpu_memory_rules_and_worker_optin_shared_mem_guard(monkeypatch):
    import sys
    from ignition.preparation import compile_pool, host_memory

    class FakeNotSupportedError(Exception):
        pass

    # 1. Windows integrated helper GPU returns NVML memory AND shared CUDA budget -> is_integrated=True.
    fake_nvml = SimpleNamespace(
        NotSupportedError=FakeNotSupportedError,
        init_v2=lambda: None,
        shutdown=lambda: None,
        device_get_handle_by_uuid=lambda _u: "handle",
        device_get_name=lambda _h: "NVIDIA GeForce RTX Laptop GPU",
        device_get_cuda_compute_capability=lambda _h: (12, 0),
        device_get_uuid=lambda _h: "GPU-bbbb-2222",
        device_get_num_gpu_cores=lambda _h: 4096,
        device_get_memory_info_v2=lambda _h: SimpleNamespace(total=8 << 30, free=6 << 30),
        device_get_pci_info_v3=lambda _h: SimpleNamespace(bus_id="0000:01:00.0"),
    )
    monkeypatch.setitem(sys.modules, "cuda", SimpleNamespace(bindings=SimpleNamespace(nvml=fake_nvml)))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvml=fake_nvml))
    monkeypatch.setitem(sys.modules, "cuda.bindings.nvml", fake_nvml)

    monkeypatch.setattr(compile_pool, "os", SimpleNamespace(name="nt", environ=dict(compile_pool.os.environ)))
    monkeypatch.setattr(
        compile_pool,
        "_probe_external_integrated_memory",
        lambda entry, bus_id, *, required: (32 << 30, 24 << 30),
    )
    spec = compile_pool._ResolvedCompileGpu("GPU-bbbb-2222", "GPU-bbbb-2222", None, "uuid:bbbb-2222")
    probed_win = compile_pool._probe_external_gpu(spec)
    assert probed_win.hardware.is_integrated is True
    assert (probed_win.total_bytes, probed_win.free_bytes) == (32 << 30, 24 << 30)

    # 2. Linux integrated helper GPU raises NVML NotSupportedError -> probes real shared DRAM (never 0).
    monkeypatch.setattr(compile_pool, "os", SimpleNamespace(name="posix", environ=dict(compile_pool.os.environ)))
    fake_nvml.device_get_memory_info_v2 = lambda _h: (_ for _ in ()).throw(FakeNotSupportedError("unsupported"))
    monkeypatch.setattr(
        compile_pool,
        "_probe_external_integrated_memory",
        lambda entry, bus_id, *, required: (128 << 30, 96 << 30),
    )
    probed_linux = compile_pool._probe_external_gpu(spec)
    assert probed_linux.hardware.is_integrated is True
    assert (probed_linux.total_bytes, probed_linux.free_bytes) == (128 << 30, 96 << 30)

    # Ensure compiler_resources does not drive available memory to zero on integrated external helpers.
    compile_pool.os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-aaaa-1111"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: _gpu_props(
            name="NVIDIA GeForce RTX Laptop GPU",
            is_integrated=True,
            uuid="aaaa-1111",
        ),
    )
    monkeypatch.setattr(compile_pool, "_nvml_cuda_cores_for_device", lambda _u, _e, **_kw: 4096)
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 96 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 16)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    res = compile_pool.compiler_resources("cuda:0", compile_gpus=("GPU-bbbb-2222",))
    assert res.available == 96 << 30
    assert res.capacity > 0

    # 3. Fail-closed opt-in shared memory check on visible helpers AND inside _verify_worker_hardware.
    expected = _gpu_props().name, 12, 0, 188, 101376, False
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: _gpu_props(shared_memory_per_block_optin=None),
    )
    with pytest.raises(ValueError, match="missing shared_memory_per_block_optin"):
        compile_pool._verify_worker_hardware(torch.device("cuda:0"), expected)

    compile_pool.os.environ["CUDA_VISIBLE_DEVICES"] = "8,9"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    props_map = {
        0: _gpu_props(uuid="aaaa-1111", shared_memory_per_block_optin=101376),
        1: _gpu_props(uuid="bbbb-2222", shared_memory_per_block_optin=None),
    }
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: props_map[dev if isinstance(dev, int) else (torch.device(dev).index or 0)],
    )
    with pytest.raises(ValueError, match="missing shared_memory_per_block_optin"):
        compile_pool.compiler_resources("cuda:0", compile_gpus=(0, 1))


def test_unindexed_cuda_uses_current_device_and_prefix_mask_dedups_full_uuid(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    # 1. Unindexed "cuda" resolves via torch.cuda.current_device() (ordinal 1) for headroom and helper selection.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    props_by_idx = {
        0: _gpu_props(uuid="aaaa-1111-2222-3333-444444444444"),
        1: _gpu_props(uuid="bbbb-1111-2222-3333-444444444444"),
    }
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: props_by_idx[
            (torch.cuda.current_device() if dev.index is None else dev.index)
            if isinstance(dev, torch.device)
            else int(dev)
        ],
    )
    free_by_idx = {0: 90 << 30, 1: 2 << 30}
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda dev: (
            free_by_idx[
                (torch.cuda.current_device() if dev.index is None else dev.index)
                if isinstance(dev, torch.device)
                else int(dev)
            ],
            96 << 30,
        ),
    )
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 512 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 16)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)

    # Headroom (1 GiB) must be subtracted from current device 1 (2 GiB free -> capacity 1, NOT 2).
    res = compile_pool.compiler_resources("cuda", headroom_bytes=1 << 30, compile_gpus=(1,))
    assert res.per_gpu_capacities == (1,)
    assert res.capacity == 1

    # Unindexed torch.device("cuda") helper selector resolves to current device 1 ("9"), not 0 ("8").
    resolved_dev = compile_pool._resolve_compile_gpus((torch.device("cuda"),), "cuda")
    assert [(s.env_entry, s.visible_ordinal) for s in resolved_dev] == [("9", 1)]

    # 2. Prefix mask + mixed logical index and full UUID deduplicate on full physical UUID.
    full_u0 = "aaaa-1111-2222-3333-444444444444"
    full_u1 = "bbbb-1111-2222-3333-444444444444"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _gpu_props(uuid=full_u0))

    with pytest.raises(ValueError, match="duplicate compile GPU"):
        compile_pool._resolve_compile_gpus((0, f"GPU-{full_u0}"), "cuda:0")
    with pytest.raises(ValueError, match="duplicate compile GPU"):
        compile_pool._resolve_compile_gpus(("GPU-aaaa", f"GPU-{full_u0}"), "cuda:0")

    # Distinct external full UUID resolves cleanly and canonicalizes visible prefix to full UUID.
    resolved_mix = compile_pool._resolve_compile_gpus((0, f"GPU-{full_u1}"), "cuda:0")
    assert [(s.env_entry, s.visible_ordinal, s.dedup_key) for s in resolved_mix] == [
        (f"GPU-{full_u0}", 0, f"uuid:{full_u0}"),
        (f"GPU-{full_u1}", None, f"uuid:{full_u1}"),
    ]

    # Distinct masked external GPU sharing the same parent prefix as visible GPU 0 is NOT hijacked
    # as visible ordinal 0 once full visible UUIDs are known.
    full_u0_sibling = "aaaa-2222-3333-4444-555555555555"
    resolved_sibling = compile_pool._resolve_compile_gpus((0, f"GPU-{full_u0_sibling}"), "cuda:0")
    assert [(s.env_entry, s.visible_ordinal, s.dedup_key) for s in resolved_sibling] == [
        (f"GPU-{full_u0}", 0, f"uuid:{full_u0}"),
        (f"GPU-{full_u0_sibling}", None, f"uuid:{full_u0_sibling}"),
    ]

    # Ordinal padding keys on full physical identity and upgrades mixed numeric+UUID slots to full UUIDs.
    spec_prefix = compile_pool._ResolvedCompileGpu("GPU-aaaa", "GPU-aaaa", 0, f"uuid:{full_u0}")
    spec_full = compile_pool._ResolvedCompileGpu(f"GPU-{full_u0}", f"GPU-{full_u0}", 0, f"uuid:{full_u0}")
    assert compile_pool._worker_cuda_env(
        spec_full, logical_ordinal=1, padding_pool=(spec_prefix, spec_full),
    ) == (f"GPU-{full_u0}", 0)

    spec_num0 = compile_pool._ResolvedCompileGpu("8", "cuda:0", 0, f"uuid:{full_u0}")
    spec_ext1 = compile_pool._ResolvedCompileGpu(f"GPU-{full_u1}", f"GPU-{full_u1}", None, f"uuid:{full_u1}")
    assert compile_pool._worker_cuda_env(
        spec_ext1, logical_ordinal=1, padding_pool=(spec_num0, spec_ext1),
    ) == (f"GPU-{full_u0},GPU-{full_u1}", 1)


def test_nvml_session_is_hoisted_honors_need_memory_false_and_formats_mig_uuids(monkeypatch):
    import sys
    from ignition.preparation import compile_pool

    class FakeNotSupportedError(Exception):
        pass

    counts = {"init": 0, "shutdown": 0, "mem_info": 0, "integrated_probe": 0}
    seen_uuid_lookups: list[str] = []

    def fake_handle_by_uuid(uuid_str: str):
        seen_uuid_lookups.append(uuid_str)
        return uuid_str

    fake_nvml = SimpleNamespace(
        NotSupportedError=FakeNotSupportedError,
        init_v2=lambda: counts.__setitem__("init", counts["init"] + 1),
        shutdown=lambda: counts.__setitem__("shutdown", counts["shutdown"] + 1),
        device_get_handle_by_uuid=fake_handle_by_uuid,
        device_get_name=lambda _h: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        device_get_cuda_compute_capability=lambda _h: (12, 0),
        device_get_uuid=lambda h: h,
        device_get_num_gpu_cores=lambda _h: 24064,
        device_get_memory_info_v2=lambda _h: (
            counts.__setitem__("mem_info", counts["mem_info"] + 1),
            SimpleNamespace(total=96 << 30, free=95 << 30),
        )[1],
        device_get_pci_info_v3=lambda _h: SimpleNamespace(bus_id="0000:01:00.0"),
    )
    monkeypatch.setitem(sys.modules, "cuda", SimpleNamespace(bindings=SimpleNamespace(nvml=fake_nvml)))
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(nvml=fake_nvml))
    monkeypatch.setitem(sys.modules, "cuda.bindings.nvml", fake_nvml)
    monkeypatch.setattr(
        compile_pool,
        "_probe_external_integrated_memory",
        lambda *_a, **_kw: (
            counts.__setitem__("integrated_probe", counts["integrated_probe"] + 1),
            (32 << 30, 24 << 30),
        )[1],
    )

    # One hoisted init/shutdown across target + two external helpers, skipping memory & Windows probes
    # when need_memory=False (e.g., already-admitted per_gpu_capacities).
    monkeypatch.setattr(compile_pool, "os", SimpleNamespace(name="nt", environ={"CUDA_VISIBLE_DEVICES": "GPU-aaaa"}))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: _gpu_props(uuid="aaaa"))

    pool = compile_pool.CompilePool(
        "cuda:0",
        workers=2,
        compile_gpus=("GPU-aaaa", "GPU-bbbb", "GPU-cccc"),
        per_gpu_capacities=(0, 4, 4),
    )
    assert pool.workers == 2
    assert counts["init"] == 1
    assert counts["shutdown"] == 1
    assert counts["mem_info"] == 0
    assert counts["integrated_probe"] == 0

    # _nvml_cuda_cores_for_device formats normalized MIG UUIDs via _format_uuid_env_entry.
    seen_uuid_lookups.clear()
    assert compile_pool._nvml_cuda_cores_for_device("mig-1234", None) == 24064
    assert seen_uuid_lookups == ["MIG-1234"]


def test_bind_compile_gpus_normalizes_range_grammar(monkeypatch):
    from ignition.preparation import compile_pool, host_memory

    with compile_pool.bind_compile_gpus("0-3"):
        assert compile_pool.current_compile_gpus() == (0, 1, 2, 3)
    assert compile_pool.current_compile_gpus() == ()

    for bad in ("", "0,3-1", "3-1", "abc"):
        with pytest.raises(ValueError):
            with compile_pool.bind_compile_gpus(bad):
                pass

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 512 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 16)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)
    with compile_pool.bind_compile_gpus("0-1"):
        res = compile_pool.compiler_resources("cuda:0")
        assert res.per_gpu_capacities == (8, 8)


class _CoordinatedForward:
    def __init__(self, variant: str, rank: int):
        self.compilation_variant = variant
        self.rank = rank


def _coordinated_compile_gpus_rank(rank, world, store, root, mode, outcome):
    from concurrent.futures import Future
    from contextlib import nullcontext
    from inspect import signature
    import os
    from pathlib import Path
    from types import MappingProxyType

    import torch.distributed as dist
    from torch._dynamo.guards import GuardManagerWrapper
    from torch._inductor.compile_worker import subproc_pool

    from ignition.preparation import aot, compile_pool, host_memory, inductor_tuning

    try:
        os.environ["GLOO_SOCKET_IFNAME"] = "lo"
        os.environ["CUDA_VISIBLE_DEVICES"] = "8,9"
        torch.cuda.device_count = lambda: 2
        torch.cuda.get_device_properties = lambda dev: _gpu_props(
            uuid=f"0000000{dev if isinstance(dev, int) else (torch.device(dev).index or 0)}",
        )
        free_by_idx = {0: 2 << 30, 1: 95 << 30} if mode == "explicit_empty" else {0: 90 << 30, 1: 90 << 30}
        torch.cuda.mem_get_info = lambda dev: (
            free_by_idx[dev if isinstance(dev, int) else (torch.device(dev).index or 0)],
            96 << 30,
        )
        torch.cuda.empty_cache = lambda: None
        torch.cuda.current_stream = lambda _dev: SimpleNamespace(synchronize=lambda: None)
        host_memory.available_bytes = lambda: 256 << 30
        compile_pool.cpu_workers = lambda requested=None: requested or 16
        compile_pool._OPTIONS["compile_threads"] = 16
        compile_pool.runtime_patches.apply()
        import ignition.preparation.kv_codec as kv_codec

        kv_codec.snapshot_active_sm_budget = lambda _dev: (None, None)

        pool_records = []

        class FakeSubprocPool:
            def __init__(self, nprocs, *, kind=None):
                self.nprocs = nprocs
                self.child_cvd = subproc_pool.python_subprocess_env().get("CUDA_VISIBLE_DEVICES")
                pool_records.append((nprocs, self.child_cvd))

            def submit(self, fn, payload, worker_device, options, path, *rest):
                from ignition.preparation.forward_metadata import loads

                fwd = loads(payload)
                Path(path).write_text(
                    f"{fwd.compilation_variant}:owner={fwd.rank}:compiler={rank}:cvd={self.child_cvd}"
                )
                fut = Future()
                fut.set_result(None)
                return fut

            def shutdown(self):
                pass

        subproc_pool.SubprocPool = FakeSubprocPool

        class FakeArtifact:
            def __init__(self, payload: bytes):
                backend = aot.StorageBackend.__new__(aot.StorageBackend)
                backend.artifact = SimpleNamespace(inner_fn=SimpleNamespace(compiled_fn=lambda _o: None))
                backend._serialized_artifact = b"backend"
                backend._cuda_allocation_sizes = ()
                backend._tuning_frozen = False
                guards = SimpleNamespace(
                    check=lambda arguments: isinstance(arguments["forward"], _CoordinatedForward),
                    check_verbose=lambda _arguments: "mismatch",
                )
                self._artifacts = SimpleNamespace(
                    signature=signature(lambda forward: None),
                    runtime_env=SimpleNamespace(closure=()),
                    guard_manager=GuardManagerWrapper(root=guards),
                    compiled_fn=backend,
                    guards_state=b"guards",
                    compiler_graph=SimpleNamespace(),
                )
                self.fn = lambda _o: None
                self.payload = payload

            def __call__(self, _owner):
                return self.fn(_owner)

            def save_compiled_function(self, path):
                Path(path).write_bytes(self.payload)

        class FakeSelections(inductor_tuning.InductorSelections):
            def register(self, bound):
                state = bound.artifact._artifacts
                self.forwards[id(bound)] = state.compiled_fn, state.compiler_graph, {}

            def freeze(self, bound):
                self.forwards[id(bound)][0]._tuning_frozen = True

        inductor_tuning.InductorSelections = FakeSelections
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            FakeArtifact(Path(path).read_bytes()), forward, True,
        )
        aot.ForwardCache._allocation_sizes = lambda self, path: ()

        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root = Path(root)
        cache.device = torch.device("cuda", rank)
        cache.headroom_bytes = 1 << 30
        cache.options = MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        cache.compile_gpus = () if mode == "explicit_empty" else (0,)

        variant = "sample" if rank == 0 else "consume"
        functions = {name: _CoordinatedForward(variant, rank) for name in ("a", "b")}
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=tuple(range(world)),
            hosts=("host",) * world,
            spans_hosts=False,
            local_ranks=world,
            barrier=lambda _key, _ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        binding = compile_pool.bind_compile_gpus((1,)) if mode == "explicit_empty" else nullcontext()
        with binding:
            selected = cache._prepare_ranks(
                functions,
                {name: name for name in functions},
                coordinator,
                progress=lambda _msg: None,
                materialize=lambda: None,
                warmup=nullcontext,
                before_run=None,
            )
        outcome.put((rank, {
            "selected": sorted(selected),
            "pools": pool_records,
            "artifacts": sorted(p.read_text() for p in Path(root).glob("*.bin")),
        }))
    except BaseException:  # noqa: BLE001
        import traceback

        outcome.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_prepare_ranks_uses_disjoint_compile_gpus_and_lends_when_helpers_fewer_than_ranks(monkeypatch, tmp_path):
    import multiprocessing
    from ignition.preparation import compile_pool, host_memory

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "8,9")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: _gpu_props(uuid=f"0000000{dev.index if isinstance(dev, torch.device) else int(dev)}"),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (90 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 256 << 30)
    monkeypatch.setattr(compile_pool, "cpu_workers", lambda requested=None: requested or 16)
    monkeypatch.setitem(compile_pool._OPTIONS, "compile_threads", 16)

    # Single helper GPU shared across a 2-rank local host: rank 0 owns it, rank 1 gets capacity 0
    # and lends its missing forwards to rank 0 without double-counting VRAM.
    r0 = compile_pool.compiler_resources("cuda:0", compile_gpus=(0,), rank=0, world_size=2)
    r1 = compile_pool.compiler_resources("cuda:1", compile_gpus=(0,), rank=1, world_size=2)
    assert r0.per_gpu_capacities == (8,) and r0.capacity == 8
    assert r1.per_gpu_capacities == () and r1.capacity == 0
    workers = compile_pool.allocate_workers([r0, r1], [4, 4], ["host", "host"])
    assert workers == [7, 0]

    # End-to-end coordinated 2-rank _prepare_ranks with 1 helper GPU: rank 1 lends all forwards to rank 0.
    ctx = multiprocessing.get_context("spawn")
    root_single = tmp_path / "single_helper"
    root_single.mkdir()
    outcome = ctx.Queue()
    procs = [
        ctx.Process(
            target=_coordinated_compile_gpus_rank,
            args=(rank, 2, tmp_path / "store_single", str(root_single), "single_helper", outcome),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    results = dict(outcome.get(timeout=60) for _ in procs)
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert isinstance(results[0], dict), results[0]
    assert isinstance(results[1], dict), results[1]
    assert results[0]["selected"] == ["a", "b"]
    assert results[1]["selected"] == ["a", "b"]
    assert len(results[0]["pools"]) == 1 and results[0]["pools"][0][1] == "8"
    assert results[1]["pools"] == []
    assert all("compiler=0:cvd=8" in item for item in results[0]["artifacts"])
    assert len(results[0]["artifacts"]) == 4

    # Coordinated 2-rank _prepare_ranks with explicit compile_gpus=() inside bind_compile_gpus((1,)):
    # explicit disablement applies to both admission and pool creation (never spawns helper mask "9").
    root_empty = tmp_path / "explicit_empty"
    root_empty.mkdir()
    outcome_empty = ctx.Queue()
    procs_empty = [
        ctx.Process(
            target=_coordinated_compile_gpus_rank,
            args=(rank, 2, tmp_path / "store_empty", str(root_empty), "explicit_empty", outcome_empty),
        )
        for rank in range(2)
    ]
    for p in procs_empty:
        p.start()
    results_empty = dict(outcome_empty.get(timeout=60) for _ in procs_empty)
    for p in procs_empty:
        p.join(timeout=60)
        assert p.exitcode == 0
    assert isinstance(results_empty[0], dict), results_empty[0]
    assert isinstance(results_empty[1], dict), results_empty[1]
    assert results_empty[0]["selected"] == ["a", "b"]
    assert results_empty[1]["selected"] == ["a", "b"]
    # Neither rank used helper GPU "9" from the outer bind_compile_gpus((1,)) scope.
    assert results_empty[0]["pools"] == [(1, "8,9")]
    assert results_empty[1]["pools"][0][1] == "8,9"


def test_shutdown_compile_pool_verifies_root_starttime_before_terminating(monkeypatch):
    import threading
    from ignition.preparation import compile_pool

    killed: list[tuple[int, int]] = []
    terminated = False
    hard_killed = False
    shutdown_started = threading.Event()
    release_shutdown = threading.Event()

    class _FakeProcess:
        pid = 424242

        def poll(self):
            return None

        def terminate(self):
            nonlocal terminated
            terminated = True

        def kill(self):
            nonlocal hard_killed
            hard_killed = True

    class _FakePool:
        process = _FakeProcess()
        pending_futures = {1: object()}

        def shutdown(self):
            shutdown_started.set()
            release_shutdown.wait(timeout=2.0)

    starttime_calls = {"count": 0}

    def _fake_starttime(pid: int) -> bytes | None:
        assert pid == 424242
        starttime_calls["count"] += 1
        # Snapshot before watchdog.start() returns b"1000"; watchdog recheck sees recycled PID b"9999".
        return b"1000" if starttime_calls["count"] == 1 else b"9999"

    monkeypatch.setattr(compile_pool, "_proc_starttime", _fake_starttime)
    monkeypatch.setattr(compile_pool, "_descendant_pids", lambda _pid: [(555555, b"2000")])
    monkeypatch.setattr(compile_pool.os, "kill", lambda pid, sig: killed.append((pid, sig)))

    def _release_later():
        assert shutdown_started.wait(timeout=2.0)
        # Wait past the 0.5s watchdog grace window so _terminate_if_stalled executes.
        threading.Event().wait(0.75)
        release_shutdown.set()

    releaser = threading.Thread(target=_release_later, daemon=True)
    releaser.start()
    compile_pool._shutdown_compile_pool(_FakePool())
    releaser.join(timeout=2.0)

    assert starttime_calls["count"] >= 2, "watchdog must snapshot and re-verify root process starttime"
    assert killed == [], f"recycled root PID must not signal descendants: {killed}"
    assert not terminated, "recycled root PID must not call process.terminate()"
    assert not hard_killed, "recycled root PID must not call process.kill()"



