# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Agree and retain compiled Inductor kernel selections before graph capture."""

import copy
import hashlib
import inspect
import os
import pickle
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

import torch
from b12x.preparation import types as lifecycle

from .compilation import _preserve_forward_error
from .core_storage import guard_cuda_backing
from .device_binding import (_device_source, _filter_static_autotuners, _freeze_tuning_winners,
                             _iter_triton_assignments)


def _prune_static_compile_results(tuner, *, require_single=True):
    """Prune to the selected static launcher and reject non-static TritonCompileResult entries."""
    from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult

    kernel_name = getattr(tuner, "inductor_meta", {}).get("kernel_name", "<unknown>")
    launchers = getattr(tuner, "launchers", ())
    if len(launchers) == 1:
        tuner._prune_compile_results_to_launcher(launchers[0])
    results = list(tuner.compile_results)
    static_results = [result for result in results if isinstance(result, StaticTritonCompileResult)]
    non_static = [
        f"{type(result).__module__}.{type(result).__qualname__}"
        for result in results
        if not isinstance(result, StaticTritonCompileResult)
    ]
    if non_static:
        if not require_single and static_results:
            tuner.compile_results = static_results
            results = static_results
        else:
            raise TypeError(
                f"Inductor kernel {kernel_name!r} retained non-static compile result(s) "
                f"{non_static}; prepared forwards require a portable StaticTritonCompileResult"
            )
    if require_single:
        if len(results) != 1:
            raise RuntimeError(
                f"Inductor kernel {kernel_name!r} must retain one static compile result, "
                f"got {len(results)}"
            )
        return results[0]
    if not results:
        raise TypeError(
            f"Inductor kernel {kernel_name!r} has no static compile results; "
            "prepared forwards require a portable StaticTritonCompileResult"
        )
    return results


def _sanitize_static_bundle(bundle, *, frozen=True):
    """Ensure no non-static TritonCompileResult survives into pickle.dumps."""
    if bundle is None:
        return
    for entry in bundle.static_autotuners:
        _prune_static_compile_results(entry.kernel, require_single=frozen)


def _selected(tuner):
    if len(tuner.launchers) != 1:
        raise RuntimeError(f"Inductor kernel {tuner.inductor_meta['kernel_name']} has no final launcher")
    result = _prune_static_compile_results(tuner, require_single=True)
    result = copy.copy(result)
    result.kernel = copy.copy(result.kernel)
    result._flare_config_state = copy.deepcopy(vars(result.config))
    if result.kernel.cubin_raw is None:
        result.reload_cubin_path()
        result.kernel.cubin_raw = Path(result.kernel.cubin_path).read_bytes()
    return result


def _cubin_location(result):
    import torch._inductor.runtime.triton_heuristics as _th

    GPU_KERNEL_BIN_EXTS = _th.GPU_KERNEL_BIN_EXTS
    StaticTritonCompileResult = _th.StaticTritonCompileResult
    triton_cache_dir = _th.triton_cache_dir
    triton_hash_to_path_key = _th.triton_hash_to_path_key
    resolve_load_device = getattr(_th, "_resolve_load_device", None)

    kernel = result.kernel
    if isinstance(result, StaticTritonCompileResult):
        compile_meta = result.compile_meta or {}
        device_type = (
            "hip" if torch.version.hip else compile_meta.get("device_type", "cuda")
        )
        if device_type not in GPU_KERNEL_BIN_EXTS:
            raise ValueError(f"unsupported static Triton kernel device_type {device_type!r}")
        binary_ext = GPU_KERNEL_BIN_EXTS[device_type]
        if resolve_load_device is not None:
            cache_device = resolve_load_device(compile_meta.get("device"), device_type)
        else:
            raw_device = compile_meta.get("device")
            if raw_device is None:
                cache_device = (
                    torch.cuda.current_device()
                    if device_type == "cuda" and torch.cuda.is_initialized()
                    else 0
                )
            else:
                cache_device = raw_device
        kernel_stem = kernel.name[:150]
        return os.path.join(
            triton_cache_dir(cache_device),
            triton_hash_to_path_key(kernel.hash),
            f"{kernel_stem}{binary_ext}",
        )
    path = getattr(kernel, "cubin_path", None)
    if not path:
        raise ValueError("selected Inductor kernel lacks its cubin path")
    return path


def _materialize_selected_cubin(result):
    from ignition.runtime_patches.static_triton import write_cubin_atomic

    raw = result.kernel.cubin_raw
    if raw is None:
        raise ValueError("selected Inductor kernel lacks its compiled cubin bytes")
    # Compute the cache path directly and publish atomically so sibling ranks sharing
    # TRITON_CACHE_DIR never run reload_cubin_from_raw's non-atomic open("wb").
    target = Path(_cubin_location(result))
    write_cubin_atomic(target, raw)
    result.kernel.cubin_path = str(target)


def _tuner_matches_winner(tuner, winner_key):
    if winner_key is None or len(tuner.compile_results) != 1 or len(getattr(tuner, "launchers", ())) != 1:
        return False
    result = tuner.compile_results[0]
    raw = getattr(getattr(result, "kernel", None), "cubin_raw", None)
    if raw is None:
        return False
    return (vars(result.config), raw) == winner_key


def _install(tuner, encoded):
    result = pickle.loads(encoded)
    result.config.__dict__.clear()
    result.config.__dict__.update(result._flare_config_state)
    result.compile_meta = dict(result.compile_meta, device=tuner.triton_meta['device'])
    _materialize_selected_cubin(result)
    tuner.compile_results = [result]
    tuner.launchers = []
    tuner._cached_launcher = None
    tuner.inductor_meta = {**tuner.inductor_meta, 'dynamic_scale_rblock': False}
    tuner.__dict__.pop('_could_rblock_scale', None)
    tuner._make_launchers()


def _snapshot(entry, tuner):
    _prune_static_compile_results(tuner, require_single=True)
    state = tuner.prepare_for_pickle()
    try:
        saved = copy.deepcopy(tuner)
    finally:
        tuner.restore_after_unpickle(state)
    saved._reload_kernel = None
    for result, live in zip(saved.compile_results, tuner.compile_results, strict=True):
        result._flare_config_state = copy.deepcopy(vars(live.config))
        result.config.__dict__.clear()
        result.config.__dict__.update(result._flare_config_state)
        if result.kernel.cubin_raw is None:
            result.reload_cubin_path()
            result.kernel.cubin_raw = Path(result.kernel.cubin_path).read_bytes()
    return replace(entry, kernel=saved)


def _kernel_globals(graph):
    pending, visited, matches = [graph.current_callable], set(), {}
    while pending:
        function = pending.pop()
        if inspect.ismethod(function):
            function = function.__func__
        if id(function) in visited or not inspect.isfunction(function):
            continue
        visited.add(id(function))
        if Path(function.__code__.co_filename).stem == graph.cache_key:
            matches[id(function.__globals__)] = function.__globals__
        for cell in function.__closure__ or ():
            pending.append(cell.cell_contents)
    if len(matches) != 1:
        raise RuntimeError("compiled forward does not retain one generated Python module")
    return next(iter(matches.values()))


def _execution_identity(source_identity, source, device, kernels, bindings=()):
    """Identify executable code without device ordinals or process-local bindings."""
    normalized = _device_source(source, device, 0)
    programs = tuple(sorted((name, pickle.dumps(config, protocol=5),
                             hashlib.sha256(cubin).digest()) for name, config, cubin in kernels))
    return hashlib.sha256(pickle.dumps(("prepared-forward-v2", source_identity, normalized, programs, bindings),
                                      protocol=5)).hexdigest()


class InductorSelections:
    """One canonical winner per exact generated kernel across a preparation catalog."""

    def __init__(self, device, *, coordinator=None, lock_gpu_clocks=False, source_identity=None):
        self.device = torch.device(device)
        self.coordinator = coordinator
        self.lock_gpu_clocks = lock_gpu_clocks
        self.source_identity = source_identity
        self.winners = {}
        self.winner_keys = {}
        self.instances = {}
        self.forwards = {}
        self._installed_updates = set()

    def _gather(self, value):
        if self.coordinator is None:
            return [value]
        import torch.distributed as dist

        values = [None] * len(self.coordinator.ranks)
        dist.all_gather_object(values, value, group=self.coordinator.group)
        return values

    def _check(self, failure):
        failures = self._gather(failure)
        if any(failures):
            raise RuntimeError(f"Inductor preparation failed across ranks: {failures}")

    def register(self, bound):
        from torch._inductor.async_compile import CompiledTritonKernels
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner

        backend = bound.backend
        graph = backend.artifact._flare_graph
        original, = graph.device_idxs
        entries = ({} if graph._triton_bundle is None else
                   {entry.cache_key: entry for entry in graph._triton_bundle.static_autotuners})
        module = _kernel_globals(graph) if entries else {}
        bindings = {}
        replaced = False
        discovered = []
        for name, source in _iter_triton_assignments(graph.source_code):
            cache_key = CompiledTritonKernels.key(source)
            tuner = module.get(name)
            if not isinstance(tuner, CachingAutotuner) or cache_key not in entries:
                kind = f'{type(tuner).__module__}.{type(tuner).__qualname__}'
                raise TypeError(
                    f'generated Inductor kernel {name!r} in graph {graph.cache_key} lacks its static '
                    f'autotuner binding: live_type={kind}, source_key={cache_key}, '
                    f'bundled={cache_key in entries}, static_entries={len(entries)}')
            identity = CompiledTritonKernels.key(_device_source(source, original, 0))
            bindings[cache_key] = identity, entries[cache_key], tuner
            discovered.append((identity, tuner))
        if graph._triton_bundle is not None:
            _filter_static_autotuners(graph._triton_bundle, graph.source_code, bindings)
        installed = []
        saved_tuners = []
        try:
            for identity, tuner in discovered:
                instances = self.instances.get(identity)
                if instances is None or id(tuner) not in instances:
                    if identity in self.winners and not _tuner_matches_winner(tuner, self.winner_keys.get(identity)):
                        saved_tuners.append((tuner, dict(tuner.__dict__)))
                        _install(tuner, self.winners[identity])
                        replaced = True
                    self.instances.setdefault(identity, {})[id(tuner)] = tuner
                    installed.append((identity, id(tuner)))
        except BaseException:
            for tuner, state in reversed(saved_tuners):
                tuner.__dict__.clear()
                tuner.__dict__.update(state)
            for identity, tuner_id in installed:
                bucket = self.instances.get(identity)
                if bucket is not None:
                    bucket.pop(tuner_id, None)
                    if not bucket:
                        self.instances.pop(identity, None)
            raise
        self.forwards[id(bound)] = backend, graph, bindings
        if replaced:
            self._installed_updates.add(id(bound))

    @contextmanager
    def _tuning(self, bindings, *, frozen):
        stack = None
        saved = []
        tuners = {id(tuner): tuner for _, _, tuner in bindings.values()}

        def selection(method):
            def run(*args, **kwargs):
                nonlocal stack
                if stack is not None:
                    return method(*args, **kwargs)
                with ExitStack() as active:
                    stack = active
                    try:
                        return method(*args, **kwargs)
                    finally:
                        stack = None
            return run

        def benchmark(method):
            def run(*args, **kwargs):
                if frozen:
                    raise RuntimeError("frozen Inductor kernel attempted to benchmark")
                if self.lock_gpu_clocks:
                    if stack is None:
                        raise RuntimeError("Inductor benchmark ran outside kernel selection")
                    if not getattr(stack, '_flare_clocks_locked', False):
                        from .clocks import locked_gpu_clocks
                        uuid = str(torch.cuda.get_device_properties(self.device).uuid)
                        stack.enter_context(locked_gpu_clocks(uuid))
                        stack._flare_clocks_locked = True
                return method(*args, **kwargs)
            return run

        def compile_result(tuner, method):
            def run(*args, **kwargs):
                result = method(*args, **kwargs)
                # Refinement searches otherwise retain only their launcher, which
                # cannot carry the selected cubin into another process.
                if result not in tuner.compile_results:
                    tuner.compile_results.append(result)
                return result
            return run

        try:
            for tuner in tuners.values():
                for name in ('autotune_to_one_config', '_combo_sequential_autotune',
                             'coordinate_descent_tuning', 'bench', '_precompile_config'):
                    previous = tuner.__dict__.get(name)
                    saved.append((tuner, name, previous, name in tuner.__dict__))
                    method = getattr(tuner, name)
                    wrapper = (compile_result(tuner, method) if name == '_precompile_config' else
                               benchmark(method) if name == 'bench' else selection(method))
                    setattr(tuner, name, wrapper)
            yield
        finally:
            for tuner, name, previous, present in reversed(saved):
                if present:
                    setattr(tuner, name, previous)
                else:
                    delattr(tuner, name)

    def _warm_bounds(self, bounds, run_fn, warmup, *, variant_tag, before_run=None):
        bounds = tuple(bounds)
        combined_bindings = {}
        per_bound_was_frozen = []
        per_bound_installed = []
        per_bound_identities = []
        for bound in bounds:
            backend, _, bindings = self.forwards[id(bound)]
            per_bound_was_frozen.append(bool(backend._tuning_frozen))
            per_bound_installed.append(id(bound) in self._installed_updates)
            per_bound_identities.append({identity for identity, _, _ in bindings.values()})
            for cache_key, entry in bindings.items():
                combined_bindings[(id(bound), cache_key)] = entry
        was_all_frozen = all(per_bound_was_frozen)
        inventory = sorted({identity for identity, _, _ in combined_bindings.values()})
        variants = {}
        for variant, identities in self._gather((variant_tag, inventory)):
            if variant in variants and variants[variant] != identities:
                raise RuntimeError(f"equivalent compiled forward variant {variant!r} has different Inductor kernels")
            variants[variant] = identities

        def run_once(frozen):
            try:
                with (_preserve_forward_error() as invoke, warmup(), guard_cuda_backing(self, bounds, run_fn),
                      self._tuning(combined_bindings, frozen=frozen)):
                    if before_run is not None:
                        before_run()
                    invoke(run_fn)
                with guard_cuda_backing(self, bounds, run_fn):
                    torch.cuda.current_stream(self.device).synchronize()
            except BaseException as error:
                # The transient pool can fail its own fence after dispatch has
                # returned, before the compiled catalog owns these executables.
                if lifecycle.cuda_work_quarantined():
                    lifecycle.quarantine_cuda_work(self, bounds, run_fn)
                # Report the same failure epoch to peers without replacing the
                # local error and its auxiliary-stream cleanup diagnostics.
                if isinstance(error, Exception) and self.coordinator is not None:
                    try:
                        self._check(f"{type(error).__name__}: {error}")
                    except Exception as status:
                        error.add_note(str(status))
                raise
            self._check(None)

        run_once(was_all_frozen)
        reconciled_identities = self._reconcile_identities(combined_bindings)
        local_bound_modified = tuple(
            (not was_frozen) or installed or bool(identities & reconciled_identities)
            for was_frozen, installed, identities in zip(
                per_bound_was_frozen, per_bound_installed, per_bound_identities, strict=True
            )
        )
        gathered_flags = self._gather(local_bound_modified)
        any_bound_modified = tuple(
            any(rank_flags[index] for rank_flags in gathered_flags)
            for index in range(len(bounds))
        )
        if any(any_bound_modified):
            run_once(True)
        actual, failure = {}, None
        try:
            for identity, _, tuner in combined_bindings.values():
                selected = _selected(tuner)
                actual[identity] = vars(selected.config), selected.kernel.cubin_raw
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        self._check(failure)
        gathered = self._gather(actual)
        agreed = {}
        for rank in gathered:
            for identity, selection in rank.items():
                if identity in agreed and agreed[identity] != selection:
                    raise RuntimeError("equivalent Inductor kernels disagree after frozen warmup")
                agreed[identity] = selection
        for bound in bounds:
            self._installed_updates.discard(id(bound))
        return frozenset(id(bound) for bound, modified in zip(bounds, any_bound_modified, strict=True) if modified)

    def warm(self, bound, warmup, *, before_run=None):
        variant_tag = getattr(bound.owner, 'compilation_variant', 'shared')
        return bool(self._warm_bounds((bound,), bound, warmup, variant_tag=variant_tag, before_run=before_run))

    def warm_composite(self, bounds, run_fn, warmup, *, before_run=None):
        """Warm and reconcile a sequence of compiled stage templates executed together via ``run_fn``."""
        bounds = tuple(bounds)
        variant_tag = tuple(
            bound.variant if getattr(bound, 'variant', None) is not None
            else getattr(bound.owner, 'compilation_variant', 'shared')
            for bound in bounds
        )
        return self._warm_bounds(bounds, run_fn, warmup, variant_tag=variant_tag, before_run=before_run)

    def _reconcile_identities(self, bindings):
        import torch.distributed as dist

        local = {identity: tuner for identity, _, tuner in bindings.values()}
        inventories = self._gather(sorted(local))
        owners = {}
        for rank, identities in enumerate(inventories):
            for identity in identities:
                if identity not in self.winners:
                    owners.setdefault(identity, rank)
        me = 0 if self.coordinator is None else self.coordinator.ranks.index(dist.get_rank())
        payload, failure = {}, None
        try:
            for identity, owner in owners.items():
                if owner == me:
                    selected = _selected(local[identity])
                    payload[identity] = (
                        pickle.dumps(selected),
                        (vars(selected.config), selected.kernel.cubin_raw),
                    )
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        self._check(failure)
        for owner in sorted(set(owners.values())):
            message = [payload if owner == me else None]
            if self.coordinator is not None:
                dist.broadcast_object_list(message, src=self.coordinator.ranks[owner],
                                           group=self.coordinator.group)
            for identity, (encoded, winner_key) in message[0].items():
                self.winners[identity] = encoded
                self.winner_keys[identity] = winner_key
        changed = set()
        failure = None
        try:
            for identity in set(local) | set(owners):
                winner_key = self.winner_keys.get(identity)
                for tuner in self.instances.get(identity, {}).values():
                    if not _tuner_matches_winner(tuner, winner_key):
                        _install(tuner, self.winners[identity])
                        changed.add(identity)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
        self._check(failure)
        return changed

    def freeze(self, bound, *, update_serialized=True):
        import zlib

        backend, graph, bindings = self.forwards[id(bound)]
        if update_serialized:
            snapshots = [_snapshot(entry, tuner) for _, entry, tuner in bindings.values()]
            bundle = graph._triton_bundle
            if bundle is not None:
                bundle = replace(bundle, static_autotuners=snapshots)
                _sanitize_static_bundle(bundle, frozen=True)
                _freeze_tuning_winners(bundle)
            entry, kernels, constants = pickle.loads(zlib.decompress(backend._serialized_artifact))
            entry.compiled_fw.result._triton_bundle = bundle
            backend._serialized_artifact = zlib.compress(pickle.dumps((entry, kernels, constants)), level=1)
        backend._tuning_frozen = True
        if self.source_identity is not None:
            from torch.utils._pytree import tree_map
            from .aot import _serialized_invocations

            device, = graph.device_idxs
            selected = [(identity, _selected(tuner)) for identity, _, tuner in bindings.values()]
            description = (backend.signature,
                tuple((item.index, item.view, item.region) for item in backend.inputs),
                _serialized_invocations(backend.invocations))
            description = tree_map(lambda value: torch.device(value.type)
                                   if isinstance(value, torch.device) else value, description)
            bound.execution_identity = _execution_identity(self.source_identity, graph.source_code, device,
                ((identity, vars(result.config), result.kernel.cubin_raw) for identity, result in selected),
                description)

    def release(self, bound):
        _, _, bindings = self.forwards.pop(id(bound))
        self._installed_updates.discard(id(bound))
        for identity, _, tuner in bindings.values():
            instances = self.instances.get(identity)
            if instances is not None:
                instances.pop(id(tuner), None)
        if not self.forwards:
            self.instances.clear()
