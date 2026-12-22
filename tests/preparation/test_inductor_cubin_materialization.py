# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Atomic shared-cache cubin materialization under multi-rank concurrency."""

import multiprocessing
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch._inductor.runtime import static_triton_launcher as launcher
from torch._inductor.runtime import triton_heuristics as heuristics
from torch._inductor.triton_bundler import (
    StaticallyLaunchedAutotuner,
    TritonBundle,
    TritonBundler,
    TritonKernelArtifact,
    TritonKernelArtifacts,
)

from ignition import runtime_patches
from ignition.preparation import aot, inductor_tuning
from ignition.runtime_patches import static_triton


def _make_static_kernel(*, name="triton_poi_fused_add_0", kernel_hash="hash-cold-race", cubin_bytes=b"cubin-payload"):
    signature = {0: "*fp32", 1: "i32", 2: "constexpr"}
    fn = SimpleNamespace(
        __name__=name,
        arg_names=["pointer", "count", "width"],
        params=[SimpleNamespace(num=2, is_constexpr=True)],
    )
    metadata = SimpleNamespace(
        num_warps=4,
        shared=0,
        num_ctas=1,
        global_scratch_size=0,
        profile_scratch_size=0,
        launch_cooperative_grid=False,
        launch_pdl=False,
        tensordesc_meta=None,
    )
    src = SimpleNamespace(fn=fn, signature=signature, constants={2: 16})
    compiled = SimpleNamespace(
        src=src,
        metadata=metadata,
        hash=kernel_hash,
        _cubin_path=None,
        asm={"cubin": cubin_bytes},
    )
    return launcher.StaticallyLaunchedCudaKernel(compiled)


def _make_static_result(
    *,
    name="triton_poi_fused_add_0",
    kernel_hash="hash-cold-race",
    cubin_bytes=b"cubin-payload",
    device=0,
    device_type="cuda",
):
    kernel = _make_static_kernel(name=name, kernel_hash=kernel_hash, cubin_bytes=cubin_bytes)
    config = SimpleNamespace(kwargs={"XBLOCK": 64}, num_warps=4, num_stages=2)
    compile_meta = {"device": device}
    if device_type is not None:
        compile_meta["device_type"] = device_type
    result = heuristics.StaticTritonCompileResult(
        kernel,
        config,
        compile_meta,
        {"kernel_name": name},
    )
    result._flare_config_state = dict(vars(config))
    return result


def test_materialize_selected_cubin_computes_path_atomically_without_raw_reload(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    payload = b"\x7fELF" + b"A" * 8192 + b"END"
    long_name = "triton_poi_fused_" + "x" * 240
    result = _make_static_result(name=long_name, kernel_hash="cold-hash-1", cubin_bytes=payload, device=2)

    def forbidden(*args, **kwargs):
        raise AssertionError("non-atomic reload_cubin_path / reload_cubin_from_raw must not be called")

    monkeypatch.setattr(result, "reload_cubin_path", forbidden)
    monkeypatch.setattr(result.kernel, "reload_cubin_from_raw", forbidden)

    expected = (
        tmp_path
        / heuristics.triton_hash_to_path_key("cold-hash-1")
        / f"{long_name[:150]}.cubin"
    )
    assert not expected.parent.exists()

    # Cold cache: creates parent directory and publishes complete cubin atomically.
    inductor_tuning._materialize_selected_cubin(result)
    assert result.kernel.cubin_path == str(expected)
    assert expected.read_bytes() == payload

    # Matching on-disk cubin: binds path without rewriting the file.
    result.kernel.cubin_path = None
    monkeypatch.setattr(
        static_triton.os,
        "replace",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected rewrite of matching cubin")),
    )
    inductor_tuning._materialize_selected_cubin(result)
    assert result.kernel.cubin_path == str(expected)

    # Stale non-None cubin_path pointing to a deleted file still recovers atomically.
    monkeypatch.undo()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(result, "reload_cubin_path", forbidden)
    monkeypatch.setattr(result.kernel, "reload_cubin_from_raw", forbidden)
    expected.unlink()
    result.kernel.cubin_path = str(tmp_path / "stale" / "deleted.cubin")
    inductor_tuning._materialize_selected_cubin(result)
    assert result.kernel.cubin_path == str(expected)
    assert expected.read_bytes() == payload

    # Truncated on-disk cubin: atomically replaces with the selected bytes.
    expected.write_bytes(b"truncated")
    result.kernel.cubin_path = None
    inductor_tuning._materialize_selected_cubin(result)
    assert result.kernel.cubin_path == str(expected)
    assert expected.read_bytes() == payload


def test_cubin_location_handles_rank_agnostic_device_and_rejects_bad_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    resolved_devices = []
    monkeypatch.setattr(
        heuristics,
        "_resolve_load_device",
        lambda device, device_type: resolved_devices.append((device, device_type)) or 0,
    )
    result = _make_static_result(name="rank_agnostic_kernel", kernel_hash="agnostic-hash", device=None)
    inductor_tuning._materialize_selected_cubin(result)
    assert resolved_devices == [(None, "cuda")]
    assert Path(result.kernel.cubin_path).read_bytes() == b"cubin-payload"

    bad_type = _make_static_result(name="bad_type", kernel_hash="bad-hash", device=0, device_type="invalid")
    with pytest.raises(ValueError, match="unsupported static Triton kernel device_type"):
        inductor_tuning._materialize_selected_cubin(bad_type)

    none_type = _make_static_result(name="none_type", kernel_hash="none-hash", device=0, device_type=None)
    none_type.compile_meta["device_type"] = None
    with pytest.raises(ValueError, match="unsupported static Triton kernel device_type"):
        inductor_tuning._materialize_selected_cubin(none_type)

    no_raw = _make_static_result(name="no_raw", kernel_hash="no-raw-hash", device=0)
    no_raw.kernel.cubin_raw = None
    with pytest.raises(ValueError, match="lacks its compiled cubin bytes"):
        inductor_tuning._materialize_selected_cubin(no_raw)


def test_write_cubin_atomic_cleans_up_temp_files_and_handles_windows_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "hash-dir" / "kernel.cubin"
    original = b"original-complete-cubin"
    replacement = b"replacement-complete-cubin"
    static_triton.write_cubin_atomic(target, original)
    assert target.read_bytes() == original

    # Failed os.replace leaves prior target intact and removes temp file.
    def failing_replace(src, dst):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(static_triton.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated rename failure"):
        static_triton.write_cubin_atomic(target, replacement)
    assert target.read_bytes() == original
    assert list(target.parent.glob("*.tmp")) == []

    # Failed write leaves prior target intact and removes temp file.
    monkeypatch.undo()

    class FailingFile:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write(self, data):
            raise OSError("simulated disk full")

    def failing_fdopen(fd, mode):
        os.close(fd)
        return FailingFile()

    monkeypatch.setattr(static_triton.os, "fdopen", failing_fdopen)
    with pytest.raises(OSError, match="simulated disk full"):
        static_triton.write_cubin_atomic(target, replacement)
    assert target.read_bytes() == original
    assert list(target.parent.glob("*.tmp")) == []

    # Windows PermissionError during os.replace never performs a non-atomic copy:
    # it succeeds only if another publisher already wrote the exact target bytes.
    monkeypatch.undo()
    monkeypatch.setattr(static_triton.sys, "platform", "win32")

    def win_locked_replace_same(src, dst):
        # Simulate another process publishing identical bytes before our replace.
        Path(dst).write_bytes(replacement)
        raise PermissionError("file in use by peer rank")

    monkeypatch.setattr(static_triton.os, "replace", win_locked_replace_same)
    static_triton.write_cubin_atomic(target, replacement)
    assert target.read_bytes() == replacement
    assert list(target.parent.glob("*.tmp")) == []

    def win_locked_replace_different(src, dst):
        raise PermissionError("file in use with stale content")

    monkeypatch.setattr(static_triton.os, "replace", win_locked_replace_different)
    with pytest.raises(PermissionError, match="stale content"):
        static_triton.write_cubin_atomic(target, b"different-bytes")
    assert target.read_bytes() == replacement
    assert list(target.parent.glob("*.tmp")) == []


def test_selected_and_snapshot_recover_cubin_raw_from_disk_or_fail_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    payload = b"\x7fELF-on-disk"
    result = _make_static_result(name="disk_recovery_kernel", kernel_hash="disk-hash", cubin_bytes=payload)
    inductor_tuning._materialize_selected_cubin(result)
    disk_path = Path(result.kernel.cubin_path)
    # Simulate load_kernel() clearing both cubin_path and cubin_raw.
    result.kernel.cubin_path = None
    result.kernel.cubin_raw = None

    tuner = SimpleNamespace(
        inductor_meta={"kernel_name": "disk_recovery_kernel"},
        compile_results=[result],
        launchers=[SimpleNamespace(config=result.config)],
        _prune_compile_results_to_launcher=lambda launcher_obj: None,
        prepare_for_pickle=lambda: None,
        restore_after_unpickle=lambda state: None,
    )
    selected = inductor_tuning._selected(tuner)
    assert selected.kernel.cubin_raw == payload
    assert selected.kernel.cubin_path == str(disk_path)

    entry = StaticallyLaunchedAutotuner("k", "disk_recovery_kernel", tuner)
    snapped = inductor_tuning._snapshot(entry, tuner)
    assert snapped.kernel.compile_results[0].kernel.cubin_raw == payload

    disk_path.unlink()
    with pytest.raises(RuntimeError, match="not found"):
        inductor_tuning._selected(tuner)


class _BundledFrozenTuner:
    def __init__(self, result, kernel_name):
        self.compile_results = [result]
        self.launchers = [SimpleNamespace(config=result.config)]
        self.inductor_meta = {"kernel_name": kernel_name}
        self.triton_meta = {"device": 0, "device_type": "cuda"}

    def _prune_compile_results_to_launcher(self, launcher_obj):
        pass

    def is_statically_launchable(self):
        return True


class _BundledFrozenGraph:
    def __init__(self, bundle, source_code):
        self.device_idxs = [0]
        self.source_code = source_code
        self._triton_bundle = bundle
        self.inductor_post_grad_graph_str = None
        self.cache_linemap = None


class _BundledFrozenEntry:
    def __init__(self, graph):
        self.compiled_fw = SimpleNamespace(result=graph)


@pytest.mark.parametrize("prepopulate", ["empty", "cubin_only", "partial_json"])
def test_load_inductor_frozen_recovers_bundled_companions_and_winner_cubin(
    tmp_path, monkeypatch, prepopulate
):
    from torch._functorch._aot_autograd import aot_autograd_result, runtime_wrappers
    from torch._inductor.async_compile import CompiledTritonKernels

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    kernel_hash = "bundle-hash-1"
    path_key = heuristics.triton_hash_to_path_key(kernel_hash)
    kernel_name = "triton_bundled_kernel"
    cubin_bytes = b"\x7fELF-selected-winner"
    companion_template = b"{\"dir\": \"[REPLACE]\"}"
    kernel_source = f"def {kernel_name}(): pass"
    source_code = (
        f"{kernel_name} = async_compile.triton({kernel_name!r}, {kernel_source!r})\n"
        f"def call(args):\n    {kernel_name}.run()\n"
    )
    cache_key = CompiledTritonKernels.key(kernel_source)

    result = _make_static_result(name=kernel_name, kernel_hash=kernel_hash, cubin_bytes=cubin_bytes)
    result.kernel.cubin_path = None
    tuner = _BundledFrozenTuner(result, kernel_name)
    bundle = TritonBundle(
        kernel_artifacts=[
            TritonKernelArtifacts(
                path_key,
                0,
                [
                    TritonKernelArtifact(f"{kernel_name}.json", companion_template),
                    TritonKernelArtifact(f"{kernel_name}.cubin", b"stale-bundled-cubin"),
                ],
            )
        ],
        static_autotuners=[StaticallyLaunchedAutotuner(cache_key, kernel_name, tuner)],
    )
    entry = _BundledFrozenEntry(_BundledFrozenGraph(bundle, source_code))
    data = pickle.dumps((entry, {}, {}))

    kernel_dir = tmp_path / path_key
    if prepopulate == "cubin_only":
        # Simulate an interrupted prior run leaving a non-empty cubin-only directory.
        static_triton.write_cubin_atomic(kernel_dir / f"{kernel_name}.cubin", b"truncated-prior")
    elif prepopulate == "partial_json":
        # Simulate an interrupted prior run leaving a truncated companion JSON file.
        static_triton.write_cubin_atomic(kernel_dir / f"{kernel_name}.json", b'{"dir":')

    def fake_deserialize(loaded_entry):
        TritonBundler.read_and_emit(loaded_entry.compiled_fw.result._triton_bundle)
        serializer = runtime_wrappers.SerializableCompiledFunction(lambda *args: None, lambda: loaded_entry)
        compiled = SimpleNamespace(__wrapped__=serializer, serialize_fn=serializer.serialize_fn, serialize=serializer.serialize)
        return compiled

    monkeypatch.setattr(aot_autograd_result, "deserialize_bundled_cache_entry", fake_deserialize)
    monkeypatch.setattr(aot, "relocate_inductor", lambda entry_obj, orig, freeze_tuning=False: None)
    monkeypatch.setattr(aot, "_needs_relocate_or_freeze", lambda orig, frozen: True)

    with torch._inductor.config.patch(bundle_triton_into_fx_graph_cache=True, use_static_triton_launcher=True):
        artifact, _ = aot._load_inductor(data, torch.device("cuda", 0), frozen=True)

    loaded_result = artifact._flare_graph._triton_bundle.static_autotuners[0].kernel.compile_results[0]
    assert (kernel_dir / f"{kernel_name}.json").read_bytes() == f'{{"dir": "{kernel_dir}"}}'.encode()
    assert (kernel_dir / f"{kernel_name}.cubin").read_bytes() == cubin_bytes
    assert loaded_result.kernel.cubin_path == str(kernel_dir / f"{kernel_name}.cubin")


def test_install_materializes_pickled_static_winner_before_make_launchers(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    payload = b"\x7fELF" + b"W" * 4096 + b"WIN"
    winner = _make_static_result(name="triton_winner_kernel", kernel_hash="winner-hash", cubin_bytes=payload, device=0)
    encoded = pickle.dumps(winner)

    monkeypatch.setattr(
        launcher.StaticallyLaunchedTritonKernel,
        "reload_cubin_from_raw",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("reload_cubin_from_raw must not run during _install")),
    )

    observed = []

    class FakeTuner:
        def __init__(self):
            self.triton_meta = {"device": 3, "device_type": "cuda"}
            self.inductor_meta = {"kernel_name": "triton_winner_kernel"}
            self.compile_results = []
            self.launchers = []
            self._cached_launcher = object()

        def _make_launchers(self):
            assert len(self.compile_results) == 1
            installed = self.compile_results[0]
            assert installed.kernel.cubin_path is not None
            observed.append(Path(installed.kernel.cubin_path).read_bytes())
            self.launchers = [object()]

    tuner = FakeTuner()
    inductor_tuning._install(tuner, encoded)
    assert observed == [payload]
    assert tuner.compile_results[0].compile_meta["device"] == 3


def _multiprocess_worker(
    mode,
    cache_dir,
    rounds,
    payload,
    barrier,
    worker_id,
    result_queue,
):
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    if mode == "patched_reload":
        runtime_patches.apply()
    else:
        def forbidden(*args, **kwargs):
            raise AssertionError("reload_cubin_from_raw must not be called by _materialize_selected_cubin")

        launcher.StaticallyLaunchedTritonKernel.reload_cubin_from_raw = forbidden

    try:
        for round_idx in range(rounds):
            kernel_hash = f"shared-race-{mode}-{round_idx}"
            kernel_name = f"triton_shared_kernel_{round_idx}"
            result = _make_static_result(
                name=kernel_name,
                kernel_hash=kernel_hash,
                cubin_bytes=payload,
                device=worker_id,
            )
            result.kernel.cubin_path = None
            target = (
                Path(cache_dir)
                / heuristics.triton_hash_to_path_key(kernel_hash)
                / f"{kernel_name[:150]}.cubin"
            )
            barrier.wait(timeout=30)
            if mode == "materialize":
                inductor_tuning._materialize_selected_cubin(result)
            else:
                result.reload_cubin_path()
            assert result.kernel.cubin_path == str(target)
            observed = target.read_bytes()
            if observed != payload:
                raise AssertionError(
                    f"worker {worker_id} round {round_idx}: read {len(observed)} bytes, expected {len(payload)}"
                )
        result_queue.put((worker_id, None))
    except BaseException as exc:
        result_queue.put((worker_id, f"{type(exc).__name__}: {exc}"))


def _concurrent_reader_worker(mode, cache_dir, rounds, payload, reader_ready, stop_event, result_queue):
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    targets = [
        Path(cache_dir)
        / heuristics.triton_hash_to_path_key(f"shared-race-{mode}-{round_idx}")
        / f"triton_shared_kernel_{round_idx}.cubin"
        for round_idx in range(rounds)
    ]
    seen = set()
    reads = 0
    try:
        reader_ready.set()
        while not stop_event.is_set():
            for idx, target in enumerate(targets):
                try:
                    data = target.read_bytes()
                except FileNotFoundError:
                    if idx in seen:
                        raise AssertionError(f"cubin disappeared after first visibility: {target}")
                    continue
                seen.add(idx)
                reads += 1
                if data != payload:
                    raise AssertionError(
                        f"concurrent reader saw partial/corrupt cubin at {target}: "
                        f"len={len(data)} expected={len(payload)}"
                    )
        result_queue.put(("reader", None, reads))
    except BaseException as exc:
        result_queue.put(("reader", f"{type(exc).__name__}: {exc}", reads))


def _cleanup_processes(procs):
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


@pytest.mark.parametrize("mode", ["materialize", "patched_reload"])
def test_multiprocess_shared_triton_cache_never_exposes_truncated_cubin(tmp_path, mode):
    ctx = multiprocessing.get_context("spawn")
    workers = 4
    rounds = 20
    # 512 KiB payload spans multiple OS write buffers so non-atomic open("wb") races expose partial reads.
    payload = b"\x7fELF" + (bytes(range(256)) * 2048) + b"CUBIN-TRAILER"
    barrier = ctx.Barrier(workers)
    reader_ready = ctx.Event()
    stop_event = ctx.Event()
    result_queue = ctx.Queue()

    reader = ctx.Process(
        target=_concurrent_reader_worker,
        args=(mode, str(tmp_path), rounds, payload, reader_ready, stop_event, result_queue),
    )
    procs = [
        ctx.Process(
            target=_multiprocess_worker,
            args=(mode, str(tmp_path), rounds, payload, barrier, rank, result_queue),
        )
        for rank in range(workers)
    ]

    reader.start()
    try:
        assert reader_ready.wait(timeout=15), "concurrent reader process did not become ready"
        for proc in procs:
            proc.start()

        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0, f"worker process exited with {proc.exitcode}"
    finally:
        stop_event.set()
        reader.join(timeout=15)
        _cleanup_processes([reader, *procs])

    assert reader.exitcode == 0, f"reader process exited with {reader.exitcode}"

    outcomes = [result_queue.get(timeout=5) for _ in range(workers + 1)]
    errors = [item for item in outcomes if item[1] is not None]
    assert errors == [], f"multiprocess cubin race failures: {errors}"
    reader_outcomes = [item for item in outcomes if item[0] == "reader"]
    assert len(reader_outcomes) == 1 and reader_outcomes[0][2] > 0

    for round_idx in range(rounds):
        target = (
            tmp_path
            / heuristics.triton_hash_to_path_key(f"shared-race-{mode}-{round_idx}")
            / f"triton_shared_kernel_{round_idx}.cubin"
        )
        assert target.read_bytes() == payload
        assert list(target.parent.glob("*.tmp")) == []


def _replacement_writer(cache_dir, kernel_hash, kernel_name, payloads, rounds, barrier, result_queue):
    os.environ["TRITON_CACHE_DIR"] = cache_dir
    try:
        for round_idx in range(rounds):
            payload = payloads[round_idx % len(payloads)]
            result = _make_static_result(name=kernel_name, kernel_hash=kernel_hash, cubin_bytes=payload)
            result.kernel.cubin_path = None
            barrier.wait(timeout=30)
            inductor_tuning._materialize_selected_cubin(result)
        result_queue.put(("writer", None))
    except BaseException as exc:
        result_queue.put(("writer", f"{type(exc).__name__}: {exc}"))


def _replacement_reader(target_path, valid_payloads, rounds, barrier, result_queue):
    target = Path(target_path)
    reads = 0
    try:
        for _ in range(rounds):
            barrier.wait(timeout=30)
            for _ in range(50):
                data = target.read_bytes()
                reads += 1
                if data not in valid_payloads:
                    raise AssertionError(f"reader observed torn cubin: len={len(data)}")
        result_queue.put(("reader", None, reads))
    except BaseException as exc:
        result_queue.put(("reader", f"{type(exc).__name__}: {exc}", reads))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX atomic replace over open reader")
def test_multiprocess_concurrent_replacement_of_existing_cubin_is_atomic(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    kernel_hash = "replace-race-hash"
    kernel_name = "triton_replace_kernel"
    payload_a = b"\x7fELF" + (b"A" * 262144) + b"END-A"
    payload_b = b"\x7fELF" + (b"B" * 262144) + b"END-B"
    target = tmp_path / heuristics.triton_hash_to_path_key(kernel_hash) / f"{kernel_name}.cubin"
    static_triton.write_cubin_atomic(target, payload_a)

    rounds = 15
    barrier = ctx.Barrier(3)
    result_queue = ctx.Queue()
    writer1 = ctx.Process(
        target=_replacement_writer,
        args=(str(tmp_path), kernel_hash, kernel_name, (payload_a, payload_b), rounds, barrier, result_queue),
    )
    writer2 = ctx.Process(
        target=_replacement_writer,
        args=(str(tmp_path), kernel_hash, kernel_name, (payload_b, payload_a), rounds, barrier, result_queue),
    )
    reader = ctx.Process(
        target=_replacement_reader,
        args=(str(target), (payload_a, payload_b), rounds, barrier, result_queue),
    )
    all_procs = [writer1, writer2, reader]
    for proc in all_procs:
        proc.start()
    try:
        for proc in all_procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0, f"process exited with {proc.exitcode}"
    finally:
        _cleanup_processes(all_procs)

    outcomes = [result_queue.get(timeout=5) for _ in range(3)]
    errors = [item for item in outcomes if item[1] is not None]
    assert errors == [], f"replacement race failures: {errors}"
    assert target.read_bytes() in (payload_a, payload_b)
    assert list(target.parent.glob("*.tmp")) == []


def test_write_cubin_atomic_recovers_from_transient_preread_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "transient_preread.cubin"
    target.write_bytes(b"stale-bytes")
    payload = b"\x7fELF-healed-bytes"

    real_read_bytes = Path.read_bytes
    calls = {"count": 0}

    def flaky_read_bytes(self):
        if self == target and calls["count"] == 0:
            calls["count"] += 1
            raise PermissionError("transient lock during concurrent replace")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read_bytes)
    static_triton.write_cubin_atomic(target, payload)
    assert calls["count"] == 1
    assert real_read_bytes(target) == payload
    assert list(tmp_path.glob("*.tmp")) == []


def test_cubin_location_falls_back_when_resolve_load_device_is_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delattr(heuristics, "_resolve_load_device", raising=False)
    long_name = "triton_poi_fused_ngc2608_" + "z" * 240
    result_explicit = _make_static_result(name=long_name, kernel_hash="ngc-hash-1", device=2)
    expected = (
        tmp_path
        / heuristics.triton_hash_to_path_key("ngc-hash-1")
        / f"{long_name[:150]}.cubin"
    )
    assert inductor_tuning._cubin_location(result_explicit) == str(expected)

    result_none_device = _make_static_result(name=long_name, kernel_hash="ngc-hash-2", device=None)
    expected_none = (
        tmp_path
        / heuristics.triton_hash_to_path_key("ngc-hash-2")
        / f"{long_name[:150]}.cubin"
    )
    assert inductor_tuning._cubin_location(result_none_device) == str(expected_none)
