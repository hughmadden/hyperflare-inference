# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preserve Triton's launch-attribute ABI and atomic cubin reloads in static Inductor launchers."""

from contextlib import contextmanager
from functools import cached_property
import inspect
import os
from pathlib import Path
import sys
import tempfile
import textwrap
import threading

from . import _replace


def write_cubin_atomic(path, data: bytes) -> None:
    """Publish cubin bytes via a unique sibling temp file and os.replace."""
    if not isinstance(data, bytes):
        raise TypeError(f"expected bytes for cubin payload, got {type(data).__name__}")
    target = Path(path)
    try:
        if target.read_bytes() == data:
            return
    except OSError:
        pass
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(data)
        try:
            os.replace(tmp_path, target)
        except PermissionError:
            if sys.platform == "win32":
                try:
                    if target.read_bytes() == data:
                        tmp_path.unlink(missing_ok=True)
                        return
                except OSError:
                    pass
            raise
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

COOPERATIVE_GRID_POLICIES = ("clamp_largest_axis", "fixed")
_CAPTURE_COOPERATIVE_POLICIES_LOCAL = threading.local()
_CAPTURE_KERNEL_SM_BINDINGS_LOCAL = threading.local()


def validate_nonnegative_int(value: object, label: str) -> int:
    """Return ``value`` if it is a nonnegative plain ``int``, otherwise raise ``ValueError``."""
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer, got {value!r}")
    return value


def kernel_required_compute_sms(reserve_sms: int, min_compute_sms: int) -> int:
    """Return the minimum compute-partition SMs required by a kernel launch."""
    validate_nonnegative_int(reserve_sms, "reserve_sms")
    validate_nonnegative_int(min_compute_sms, "min_compute_sms")
    return (reserve_sms + max(1, min_compute_sms)) if reserve_sms > 0 else min_compute_sms


def _validate_cooperative_policy_args(
    policy: str,
    min_compute_sms: int | None,
    reserve_sms: int = 0,
) -> None:
    if policy not in COOPERATIVE_GRID_POLICIES:
        raise ValueError(f"unsupported cooperative_grid_policy {policy!r}")
    validate_nonnegative_int(reserve_sms, "cooperative reserve_sms")
    if min_compute_sms is not None:
        validate_nonnegative_int(min_compute_sms, "cooperative min_compute_sms")
        if policy == "fixed" and min_compute_sms == 0:
            raise ValueError(
                "fixed cooperative_grid_policy requires a positive min_compute_sms or None"
            )


def _check_cooperative_policy_conflict(entry: dict[int, str], function: int, policy: str) -> None:
    previous = entry.get(function)
    if previous is not None and previous != policy:
        raise ValueError(
            f"conflicting cooperative_grid_policy for function {function:#x}: "
            f"{previous!r} vs {policy!r}"
        )


def _check_kernel_sm_binding_conflict(
    entries: list[dict[str, object]],
    *,
    node: int,
    function: int,
    policy: str | None,
) -> None:
    if policy is None:
        return
    for existing in entries:
        existing_policy = existing.get("policy")
        if existing_policy is None or existing_policy == policy:
            continue
        if node > 0:
            if existing.get("node", 0) == node:
                raise ValueError(
                    f"conflicting cooperative_grid_policy for node {node:#x}: "
                    f"{existing_policy!r} vs {policy!r}"
                )
        elif existing.get("node", 0) == 0 and existing.get("function", 0) == function:
            raise ValueError(
                f"conflicting cooperative_grid_policy for function {function:#x}: "
                f"{existing_policy!r} vs {policy!r}"
            )


def declare_cooperative_grid_policy(policy: str, *, min_compute_sms: int | None = None):
    """Declare cooperative grid-scaling metadata on a Triton kernel or autotuner.

    Clamp-safe cooperative Triton kernels that size their work distribution from
    ``tl.num_programs(0)`` should declare ``policy="clamp_largest_axis"`` and,
    when applicable, their true minimum SM floor in ``min_compute_sms`` rather
    than inheriting the fail-closed ``"fixed"`` full-grid default.
    """
    _validate_cooperative_policy_args(policy, min_compute_sms)

    def _apply(target):
        seen: set[int] = set()
        current = target
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            setattr(current, "_flare_cooperative_grid_policy", policy)
            setattr(current, "_flare_cooperative_min_compute_sms", min_compute_sms)
            current = getattr(current, "fn", None)
        return target

    return _apply


def _declared_cooperative_grid_policy(kernel) -> tuple[str, int | None]:
    candidates = [getattr(kernel, "metadata", None)]
    src = getattr(kernel, "src", None)
    fn = getattr(src, "fn", None) if src is not None else None
    seen: set[int] = set()
    while fn is not None and id(fn) not in seen:
        seen.add(id(fn))
        candidates.append(fn)
        fn = getattr(fn, "fn", None)
    for obj in candidates:
        if obj is None:
            continue
        policy = getattr(obj, "_flare_cooperative_grid_policy", None)
        if policy is not None:
            min_sms = getattr(obj, "_flare_cooperative_min_compute_sms", None)
            _validate_cooperative_policy_args(policy, min_sms)
            return policy, min_sms
        policy = getattr(obj, "cooperative_grid_policy", None)
        if policy is not None:
            min_sms = getattr(obj, "cooperative_min_compute_sms", None)
            _validate_cooperative_policy_args(policy, min_sms)
            return policy, min_sms
    return "fixed", None


@contextmanager
def track_capture_cooperative_policies():
    """Track per-function cooperative grid policies launched during graph capture."""
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_COOPERATIVE_POLICIES_LOCAL.stack = stack
    entry: dict[int, str] = {}
    stack.append(entry)
    succeeded = False
    try:
        yield entry
        succeeded = True
    finally:
        stack.pop()
    if succeeded and stack:
        parent = stack[-1]
        for function, policy in entry.items():
            _check_cooperative_policy_conflict(parent, function, policy)
        parent.update(entry)


def record_cooperative_grid_policy(function: int, policy: str) -> None:
    """Record a cooperative grid-scaling policy on any active capture tracker."""
    if policy not in COOPERATIVE_GRID_POLICIES:
        raise ValueError(f"unsupported cooperative_grid_policy {policy!r}")
    if type(function) is not int or function <= 0:
        raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    if not stack:
        return
    entry = stack[-1]
    _check_cooperative_policy_conflict(entry, function, policy)
    entry[function] = policy


def _has_active_cooperative_policy_tracker() -> bool:
    stack = getattr(_CAPTURE_COOPERATIVE_POLICIES_LOCAL, "stack", None)
    return bool(stack)


def _has_active_kernel_sm_binding_tracker() -> bool:
    stack = getattr(_CAPTURE_KERNEL_SM_BINDINGS_LOCAL, "stack", None)
    return bool(stack)


@contextmanager
def track_capture_kernel_sm_bindings():
    """Track per-CUgraphNode kernel SM bindings captured within a CUDA graph."""
    stack = getattr(_CAPTURE_KERNEL_SM_BINDINGS_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _CAPTURE_KERNEL_SM_BINDINGS_LOCAL.stack = stack
    entry: list[dict[str, object]] = []
    stack.append(entry)
    succeeded = False
    try:
        yield entry
        succeeded = True
    finally:
        stack.pop()
    if succeeded and stack:
        parent = stack[-1]
        for item in entry:
            _check_kernel_sm_binding_conflict(
                parent,
                node=int(item.get("node", 0)),
                function=int(item.get("function", 0)),
                policy=item.get("policy"),
            )
        parent.extend(entry)


def _captured_frontier_kernel_node(stream: object | None, *, function: int | None = None) -> int:
    """Return the unique captured CUgraphNode handle at ``stream``'s capture frontier, or 0."""
    if stream is None:
        return 0
    raw_stream = getattr(stream, "cuda_stream", stream)
    try:
        stream_int = int(raw_stream)
    except (TypeError, ValueError):
        return 0
    # Reject null and small synthetic handles used in CPU unit tests before calling libcuda.
    if stream_int < 0x10000:
        return 0
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return 0
    from cuda.bindings import driver as cuda

    ctx_err, ctx = cuda.cuCtxGetCurrent()
    if ctx_err == cuda.CUresult.CUDA_ERROR_NOT_INITIALIZED:
        return 0
    if ctx_err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuCtxGetCurrent failed while attributing captured kernel node (status={ctx_err})"
        )
    if ctx is None or int(ctx) == 0:
        return 0
    info = cuda.cuStreamGetCaptureInfo(cuda.CUstream(stream_int))
    err, status = info[0], info[1]
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(
            f"cuStreamGetCaptureInfo failed while attributing captured kernel node (status={err})"
        )
    if status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
        return 0
    deps = info[4] if len(info) > 4 else ()
    matches: list[int] = []
    for dep in deps:
        err_t, ntype = cuda.cuGraphNodeGetType(dep)
        if err_t != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError(
                f"cuGraphNodeGetType failed while attributing captured kernel node (status={err_t})"
            )
        if ntype != cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            continue
        if function is not None and function > 0:
            err_p, params = cuda.cuGraphKernelNodeGetParams(dep)
            if err_p != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    "cuGraphKernelNodeGetParams failed while attributing captured kernel node "
                    f"(status={err_p})"
                )
            node_func = int(params.func) if params.func else 0
            if node_func == 0:
                kern = getattr(params, "kern", None)
                if kern is not None and int(kern) != 0:
                    err_k, resolved_fn = cuda.cuKernelGetFunction(kern)
                    if err_k != cuda.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(
                            "cuKernelGetFunction failed while attributing captured kernel node "
                            f"(status={err_k})"
                        )
                    node_func = int(resolved_fn) if resolved_fn else 0
            if node_func != int(function):
                continue
        matches.append(int(dep))
    if len(matches) == 1:
        return matches[0]
    return 0


def record_kernel_sm_binding(
    *,
    node: int = 0,
    function: int = 0,
    policy: str | None = None,
    reserve_sms: int = 0,
    min_compute_sms: int = 0,
) -> None:
    """Record a per-node (or function-keyed fallback) kernel SM binding on any active tracker."""
    if policy is not None and policy not in COOPERATIVE_GRID_POLICIES:
        raise ValueError(f"unsupported cooperative_grid_policy {policy!r}")
    validate_nonnegative_int(node, "kernel node handle")
    validate_nonnegative_int(function, "kernel function handle")
    if node == 0 and function == 0:
        raise ValueError("kernel SM binding requires a positive node or function handle")
    validate_nonnegative_int(reserve_sms, "reserve_sms")
    validate_nonnegative_int(min_compute_sms, "min_compute_sms")
    stack = getattr(_CAPTURE_KERNEL_SM_BINDINGS_LOCAL, "stack", None)
    if not stack:
        return
    _check_kernel_sm_binding_conflict(
        stack[-1],
        node=node,
        function=function,
        policy=policy,
    )
    record: dict[str, object] = {
        "reserve_sms": reserve_sms,
        "min_compute_sms": min_compute_sms,
    }
    if node > 0:
        record["node"] = node
    else:
        record["function"] = function
    if policy is not None:
        record["policy"] = policy
    stack[-1].append(record)


def _has_active_min_compute_sms_tracker() -> bool:
    device_mod = sys.modules.get("b12x._lib.utils.device")
    if device_mod is None:
        return False
    local = getattr(device_mod, "_CAPTURE_MIN_COMPUTE_SMS_LOCAL", None)
    return bool(getattr(local, "stack", None))


def _query_cooperative_blocks_per_sm(function: int, block_threads: int, shared_bytes: int) -> int:
    from cuda.bindings import driver as cuda

    err, blocks_per_sm = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        cuda.CUfunction(int(function)),
        int(block_threads),
        int(shared_bytes),
    )
    if err != cuda.CUresult.CUDA_SUCCESS or int(blocks_per_sm) <= 0:
        raise RuntimeError(
            "cuOccupancyMaxActiveBlocksPerMultiprocessor failed for cooperative Triton kernel "
            f"(status={err}, blocks_per_sm={blocks_per_sm}, threads={block_threads}, shared={shared_bytes})"
        )
    return int(blocks_per_sm)


def record_cooperative_kernel_capture(
    function: int,
    *,
    policy: str,
    min_compute_sms: int | None = None,
    reserve_sms: int = 0,
    total_ctas: int | None = None,
    block_threads: int | None = None,
    shared_bytes: int | None = None,
    blocks_per_sm: int | None = None,
    stream: object | None = None,
    node: int | None = None,
) -> None:
    """Record cooperative grid policy and minimum SM floor on active capture trackers.

    Callers must declare ``policy`` explicitly (``"clamp_largest_axis"`` or
    ``"fixed"``). When ``policy == "clamp_largest_axis"``, ``min_compute_sms``
    records only the kernel's explicit minimum SM floor (when positive) and
    never pins the graph to the export GPU's full SM count. When
    ``policy == "fixed"``, ``min_compute_sms`` must be a positive integer or
    ``None`` (in which case the floor defaults to
    ``ceil(total_ctas / blocks_per_sm)``). Callers passing ``stream=`` without
    an explicit ``node=`` must invoke this helper immediately after launching
    the kernel on ``stream`` so the stream's capture frontier holds that
    kernel's ``CUgraphNode``.
    """
    _validate_cooperative_policy_args(policy, min_compute_sms, reserve_sms=reserve_sms)
    if type(function) is not int or function <= 0:
        raise ValueError(f"cooperative function handle must be a positive integer, got {function!r}")
    if total_ctas is not None and (type(total_ctas) is not int or total_ctas <= 0):
        raise ValueError(f"cooperative total_ctas must be a positive integer, got {total_ctas!r}")
    if node is not None:
        validate_nonnegative_int(node, "cooperative node handle")
    policy_active = _has_active_cooperative_policy_tracker()
    min_sms_active = _has_active_min_compute_sms_tracker()
    binding_active = _has_active_kernel_sm_binding_tracker()
    if not policy_active and not min_sms_active and not binding_active:
        return
    resolved_node = int(node) if node is not None and node > 0 else _captured_frontier_kernel_node(
        stream, function=function
    )
    if policy_active and resolved_node == 0:
        _check_cooperative_policy_conflict(
            _CAPTURE_COOPERATIVE_POLICIES_LOCAL.stack[-1], function, policy
        )
    if binding_active:
        _check_kernel_sm_binding_conflict(
            _CAPTURE_KERNEL_SM_BINDINGS_LOCAL.stack[-1],
            node=resolved_node,
            function=0 if resolved_node > 0 else function,
            policy=policy,
        )
    required_sms: int | None = None
    if min_sms_active or binding_active:
        if min_compute_sms is not None:
            if min_compute_sms > 0:
                required_sms = min_compute_sms
        elif policy == "fixed":
            if total_ctas is None:
                raise ValueError(
                    "fixed cooperative capture requires positive total_ctas or explicit min_compute_sms"
                )
            resolved_bps = blocks_per_sm
            if resolved_bps is None:
                if block_threads is None or type(block_threads) is not int or block_threads <= 0:
                    raise ValueError(
                        f"fixed cooperative capture occupancy query requires positive integer block_threads, got {block_threads!r}"
                    )
                try:
                    validate_nonnegative_int(shared_bytes, "shared_bytes")
                except ValueError:
                    raise ValueError(
                        "fixed cooperative capture occupancy query requires nonnegative integer "
                        f"shared_bytes, got {shared_bytes!r}"
                    ) from None
                resolved_bps = _query_cooperative_blocks_per_sm(
                    function,
                    block_threads,
                    shared_bytes,
                )
            elif type(resolved_bps) is not int or resolved_bps <= 0:
                raise RuntimeError(
                    f"cooperative kernel has invalid occupancy blocks_per_sm={resolved_bps!r}"
                )
            required_sms = (total_ctas + resolved_bps - 1) // resolved_bps
    if binding_active:
        record_kernel_sm_binding(
            node=resolved_node,
            function=0 if resolved_node > 0 else function,
            policy=policy,
            reserve_sms=reserve_sms,
            min_compute_sms=required_sms or 0,
        )
    elif policy_active:
        record_cooperative_grid_policy(function, policy)
    if min_sms_active:
        effective_floor = kernel_required_compute_sms(reserve_sms, required_sms or 0)
        if effective_floor > 0:
            from b12x._lib.utils.device import record_min_compute_sms

            record_min_compute_sms(effective_floor)


def _record_cooperative_capture(self, function, grid_x, grid_y, grid_z, stream=None) -> None:
    total_ctas = int(grid_x) * int(grid_y) * int(grid_z)
    if total_ctas <= 0:
        return
    policy = getattr(self, "cooperative_grid_policy", "fixed")
    min_sms = getattr(self, "cooperative_min_compute_sms", None)
    record_cooperative_kernel_capture(
        int(function),
        policy=policy,
        min_compute_sms=min_sms,
        total_ctas=total_ctas,
        block_threads=int(self.num_warps) * 32,
        shared_bytes=int(self.shared),
        stream=stream,
    )


def _attributes_launcher(self):
    from triton.backends.driver import expand_signature
    from triton.backends.nvidia.driver import (
        annotate_arguments,
        make_kernel_signature,
        wrap_handle_tensordesc,
    )
    from triton.runtime import driver

    launch = driver.active.utils.launch
    signature = dict(enumerate(self.runtime_signature))
    expanded = expand_signature(signature.values(), self.tensordesc_meta, "nvTmaDesc")
    return (
        wrap_handle_tensordesc(launch, signature, self.tensordesc_meta),
        annotate_arguments(expanded),
        make_kernel_signature(expanded),
    )


def _run_launch_attributes(self, function, grid_x, grid_y, grid_z, stream, args, cooperative, pdl):
    if len(args) != len(self.runtime_signature):
        raise AssertionError(f"Expected {len(self.runtime_signature)} args, got {len(args)}")
    launch, annotations, signature = self._attributes_launcher
    # Triton's launcher appends both null scratch arguments. Positions six and
    # seven of its ABI carry the cooperative and programmatic-stream-serialization
    # launch attributes that the static C launcher cannot express.
    launch(
        grid_x, grid_y, grid_z, stream, function, cooperative, pdl,
        (self.num_warps, 1, self.shared), None, None, None, None, None,
        annotations, signature, args,
    )
    if cooperative:
        _record_cooperative_capture(self, function, grid_x, grid_y, grid_z, stream=stream)


def _cuda_getstate(self):
    from torch._inductor.runtime.static_triton_launcher import StaticallyLaunchedTritonKernel

    state = StaticallyLaunchedTritonKernel.__getstate__(self)
    state.pop("_attributes_launcher", None)
    if "functions" in state:
        state["functions"] = {}
    if "modules" in state:
        state["modules"] = {}
    return state


def replacements():
    from torch._inductor.runtime.static_triton_launcher import (
        StaticallyLaunchedCudaKernel,
        StaticallyLaunchedTritonKernel,
    )
    from torch._inductor.runtime.triton_heuristics import (
        CachingAutotuner,
        StaticTritonCompileResult,
    )

    init_source = textwrap.dedent(inspect.getsource(StaticallyLaunchedTritonKernel.__init__))
    if 'self._has_tensordesc = False\n' in init_source:
        init_edits = (
            (
                '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
                '    self._has_tensordesc = False\n',
                '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
                '    self.launch_cooperative_grid = getattr(kernel.metadata, "launch_cooperative_grid", False)\n'
                '    self.launch_pdl = getattr(kernel.metadata, "launch_pdl", False)\n'
                '    from ignition.runtime_patches.static_triton import _declared_cooperative_grid_policy\n'
                '    self.cooperative_grid_policy, self.cooperative_min_compute_sms = _declared_cooperative_grid_policy(kernel)\n'
                '    self._has_tensordesc = False\n',
            ),
        )
    else:
        init_edits = (
            (
                '    # pyrefly: ignore [missing-attribute]\n'
                '    self.arg_tys = self.arg_ty_from_signature(kernel.src)\n',
                '    self.tensordesc_meta = getattr(kernel.metadata, "tensordesc_meta", None)\n'
                '    self.launch_cooperative_grid = getattr(kernel.metadata, "launch_cooperative_grid", False)\n'
                '    self.launch_pdl = getattr(kernel.metadata, "launch_pdl", False)\n'
                '    from ignition.runtime_patches.static_triton import _declared_cooperative_grid_policy\n'
                '    self.cooperative_grid_policy, self.cooperative_min_compute_sms = _declared_cooperative_grid_policy(kernel)\n'
                '    self._has_tensordesc = False\n'
                '    # pyrefly: ignore [missing-attribute]\n'
                '    self.arg_tys = self.arg_ty_from_signature(kernel.src)\n',
            ),
        )
    initialize = _replace(StaticallyLaunchedTritonKernel.__init__, init_edits, allow_applied=True)
    argument_types = _replace(StaticallyLaunchedTritonKernel.arg_ty_from_signature, (
        (
            '    self.full_constexprs = constants\n'
            '    # Despite requiring them to be passed in, the triton CUDA launcher\n',
            '    self.full_constexprs = constants\n'
            '    self.runtime_signature = tuple(\n'
            '        signature[i] for i in sorted(signature)\n'
            '        if signature[i] != "constexpr" and i not in constants\n'
            '    )\n'
            '    # Despite requiring them to be passed in, the triton CUDA launcher\n',
        ),
    ), allow_applied=True)
    run_source = textwrap.dedent(inspect.getsource(StaticallyLaunchedTritonKernel.run))
    if 'if self._has_tensordesc:\n' in run_source:
        run_edits = (
            (
                '    # Get rid of constants before passing to cubin launcher\n'
                '\n'
                '    if self._has_tensordesc:\n',
                '    # Get rid of constants before passing to cubin launcher\n'
                '\n'
                '    cooperative = getattr(self, "launch_cooperative_grid", False)\n'
                '    pdl = getattr(self, "launch_pdl", False)\n'
                '    if cooperative or pdl:\n'
                '        self._run_launch_attributes(function, grid_x, grid_y, grid_z, stream, args,\n'
                '                                    cooperative, pdl)\n'
                '        return\n'
                '\n'
                '    if self._has_tensordesc:\n',
            ),
        )
    else:
        run_edits = (
            (
                '    if self.function is None:\n'
                '        raise AssertionError("load_kernel() must be called before run()")\n',
                '    function = (\n'
                '        self.functions[self._current_device()]\n'
                '        if getattr(self, "device_agnostic", False)\n'
                '        else self.function\n'
                '    )\n'
                '    if function is None:\n'
                '        raise AssertionError("load_kernel() must be called before run()")\n',
            ),
            (
                '    # Get rid of constants before passing to cubin launcher\n'
                '\n'
                '    arg_tys = self.arg_tys\n',
                '    # Get rid of constants before passing to cubin launcher\n'
                '\n'
                '    cooperative = getattr(self, "launch_cooperative_grid", False)\n'
                '    pdl = getattr(self, "launch_pdl", False)\n'
                '    if cooperative or pdl:\n'
                '        self._run_launch_attributes(function, grid_x, grid_y, grid_z, stream, args,\n'
                '                                    cooperative, pdl)\n'
                '        return\n'
                '\n'
                '    arg_tys = self.arg_tys\n',
            ),
            (
                '    self.C_impl._launch_kernel(\n'
                '        self.function,\n',
                '    self.C_impl._launch_kernel(\n'
                '        function,\n',
            ),
        )
    run = _replace(StaticallyLaunchedTritonKernel.run, run_edits, allow_applied=True)
    fast_source = textwrap.dedent(inspect.getsource(CachingAutotuner._build_fast_launcher))
    if '# compile-on-one-rank kernels keep their loaded handles per device, so\n' in fast_source:
        fast_edits = (
            (
                '        kernel = runner.__self__\n'
                '        # compile-on-one-rank kernels keep their loaded handles per device, so\n',
                '        kernel = runner.__self__\n'
                '        # The fast launch ABI cannot retain cooperative or PDL launch attributes.\n'
                '        if getattr(kernel, "launch_cooperative_grid", False) or getattr(\n'
                '            kernel, "launch_pdl", False\n'
                '        ):\n'
                '            return None\n'
                '        # compile-on-one-rank kernels keep their loaded handles per device, so\n',
            ),
        )
    else:
        fast_edits = (
            (
                '        kernel = runner.__self__\n'
                '        cu_function = kernel.function\n',
                '        kernel = runner.__self__\n'
                '        # The fast launch ABI cannot retain cooperative or PDL launch attributes.\n'
                '        if getattr(kernel, "launch_cooperative_grid", False) or getattr(\n'
                '            kernel, "launch_pdl", False\n'
                '        ):\n'
                '            return None\n'
                '        cu_function = kernel.function\n',
            ),
        )
    fast_launcher = _replace(CachingAutotuner._build_fast_launcher, fast_edits, allow_applied=True)
    can_launch = _replace(StaticTritonCompileResult.can_statically_launch, (
        ('@staticmethod\n', ''),
        (
            '        if getattr(kernel.metadata, "launch_pdl", False) or getattr(\n'
            '            kernel.metadata, "launch_cooperative_grid", False\n'
            '        ):\n'
            '            raise CannotStaticallyLaunchKernel(\n'
            '                "static launch does not support launch attributes"\n'
            '            )\n',
            '        if (getattr(kernel.metadata, "launch_cooperative_grid", False) or getattr(kernel.metadata, "launch_pdl", False)) and (\n'
            '            triton_meta.get("device_type") != "cuda" or torch.version.hip\n'
            '        ):\n'
            '            raise CannotStaticallyLaunchKernel(\n'
            '                "static launch attributes require CUDA"\n'
            '            )\n',
        ),
        (
            'f"{kernel.src.fn.__name__}{binary_ext}"',
            'f"{kernel.src.fn.__name__[:150]}{binary_ext}"',
        ),
    ), allow_applied=True)
    reload_path = _replace(StaticTritonCompileResult.reload_cubin_path, (
        (
            'f"{self.kernel.name}{binary_ext}"',
            'f"{self.kernel.name[:150]}{binary_ext}"',
        ),
    ), allow_applied=True)
    reload_from_raw = _replace(StaticallyLaunchedTritonKernel.reload_cubin_from_raw, (
        (
            '        os.makedirs(os.path.dirname(filepath), exist_ok=True)\n'
            '        with open(filepath, "wb") as f:\n'
            '            f.write(self.cubin_raw)\n'
            '            self.cubin_path = filepath  # pyre-ignore\n',
            '        from ignition.runtime_patches.static_triton import write_cubin_atomic\n'
            '\n'
            '        write_cubin_atomic(filepath, self.cubin_raw)\n'
            '        self.cubin_path = filepath  # pyre-ignore\n',
        ),
    ), allow_applied=True)
    from torch._higher_order_ops import triton_kernel_wrap

    analyze_access = _replace(triton_kernel_wrap.analyze_kernel_access.fn, (
        (
            '@MemoizeWithCycleCheck\n',
            '',
        ),
        (
            '    def _find_arg_access_count(\n'
            '        initial_stack: list[Param | Intermediate],\n'
            '        skip_loads: bool,\n'
            '    ) -> dict[int, int]:\n'
            '        """DFS traversal to find argument indices that are accessed (and how many times they are accessed)."""\n'
            '        access_count = dict()\n'
            '        stack = initial_stack[:]\n'
            '\n'
            '        while stack:\n'
            '            arg = stack.pop()\n'
            '\n'
            '            if isinstance(arg, Param):\n'
            '                if arg.idx >= num_args:\n'
            '                    continue\n'
            '                if tensor_arg_indices is not None and arg.idx not in tensor_arg_indices:\n'
            '                    continue\n'
            '                if arg.idx not in access_count:\n'
            '                    access_count[arg.idx] = 1\n'
            '                else:\n'
            '                    access_count[arg.idx] += 1\n'
            '            elif isinstance(arg, Intermediate) and not arg.fake():\n'
            '                for op in ops[arg]:\n'
            '                    if skip_loads and op.name == "tt.load":\n'
            '                        continue\n'
            '                    if op.name in POINTER_ONLY_OPS:\n'
            '                        stack.append(op.args[0])\n'
            '                    else:\n'
            '                        stack.extend(op.args)\n'
            '\n'
            '        return access_count\n',
            '    def _find_arg_access_count(\n'
            '        initial_stack: list[Param | Intermediate],\n'
            '        skip_loads: bool,\n'
            '    ) -> dict[int, int]:\n'
            '        """Linear-time DAG traversal (clamped at 2) to find accessed argument indices."""\n'
            '        if not skip_loads:\n'
            '            access_count: dict[int, int] = {}\n'
            '            visited: set[Intermediate] = set()\n'
            '            stack = initial_stack[:]\n'
            '            while stack:\n'
            '                arg = stack.pop()\n'
            '                if isinstance(arg, Param):\n'
            '                    if arg.idx >= num_args:\n'
            '                        continue\n'
            '                    if tensor_arg_indices is not None and arg.idx not in tensor_arg_indices:\n'
            '                        continue\n'
            '                    access_count[arg.idx] = 1\n'
            '                elif isinstance(arg, Intermediate) and not arg.fake():\n'
            '                    if arg in visited:\n'
            '                        continue\n'
            '                    visited.add(arg)\n'
            '                    for op in ops[arg]:\n'
            '                        if op.name in POINTER_ONLY_OPS:\n'
            '                            stack.append(op.args[0])\n'
            '                        else:\n'
            '                            stack.extend(op.args)\n'
            '            return access_count\n'
            '\n'
            '        def _children(node: Intermediate):\n'
            '            out = []\n'
            '            for op in ops[node]:\n'
            '                if op.name == "tt.load":\n'
            '                    continue\n'
            '                if op.name in POINTER_ONLY_OPS:\n'
            '                    out.append(op.args[0])\n'
            '                else:\n'
            '                    out.extend(op.args)\n'
            '            return out\n'
            '\n'
            '        memo: dict[Intermediate, dict[int, int]] = {}\n'
            '        visiting: set[Intermediate] = set()\n'
            '        cyclic: set[Intermediate] = set()\n'
            '        for root in initial_stack:\n'
            '            if not (isinstance(root, Intermediate) and not root.fake()) or root in memo:\n'
            '                continue\n'
            '            dfs: list[tuple[Intermediate, bool]] = [(root, False)]\n'
            '            while dfs:\n'
            '                node, expanded = dfs.pop()\n'
            '                if expanded:\n'
            '                    visiting.discard(node)\n'
            '                    if node in memo:\n'
            '                        continue\n'
            '                    counts: dict[int, int] = {}\n'
            '                    for child in _children(node):\n'
            '                        if isinstance(child, Param):\n'
            '                            if child.idx >= num_args:\n'
            '                                continue\n'
            '                            if tensor_arg_indices is not None and child.idx not in tensor_arg_indices:\n'
            '                                continue\n'
            '                            prev = counts.get(child.idx, 0)\n'
            '                            counts[child.idx] = 2 if prev >= 1 else 1\n'
            '                        elif isinstance(child, Intermediate) and not child.fake():\n'
            '                            sub = memo.get(child)\n'
            '                            if sub:\n'
            '                                for idx, cnt in sub.items():\n'
            '                                    prev = counts.get(idx, 0)\n'
            '                                    nxt = prev + cnt\n'
            '                                    counts[idx] = 2 if nxt >= 2 else nxt\n'
            '                    if node in cyclic:\n'
            '                        for idx in counts:\n'
            '                            counts[idx] = 2\n'
            '                    memo[node] = counts\n'
            '                else:\n'
            '                    if node in memo:\n'
            '                        continue\n'
            '                    if node in visiting:\n'
            '                        cyclic.add(node)\n'
            '                        continue\n'
            '                    visiting.add(node)\n'
            '                    dfs.append((node, True))\n'
            '                    for child in _children(node):\n'
            '                        if isinstance(child, Intermediate) and not child.fake():\n'
            '                            if child in visiting:\n'
            '                                cyclic.add(child)\n'
            '                            elif child not in memo:\n'
            '                                dfs.append((child, False))\n'
            '\n'
            '        access_count = {}\n'
            '        for arg in initial_stack:\n'
            '            if isinstance(arg, Param):\n'
            '                if arg.idx >= num_args:\n'
            '                    continue\n'
            '                if tensor_arg_indices is not None and arg.idx not in tensor_arg_indices:\n'
            '                    continue\n'
            '                prev = access_count.get(arg.idx, 0)\n'
            '                access_count[arg.idx] = 2 if prev >= 1 else 1\n'
            '            elif isinstance(arg, Intermediate) and not arg.fake():\n'
            '                for idx, cnt in memo.get(arg, {}).items():\n'
            '                    prev = access_count.get(idx, 0)\n'
            '                    nxt = prev + cnt\n'
            '                    access_count[idx] = 2 if nxt >= 2 else nxt\n'
            '\n'
            '        if cyclic:\n'
            '            seen: set[Intermediate] = set()\n'
            '            q: list[Param | Intermediate] = list(cyclic)\n'
            '            while q:\n'
            '                arg = q.pop()\n'
            '                if isinstance(arg, Param):\n'
            '                    if arg.idx >= num_args:\n'
            '                        continue\n'
            '                    if tensor_arg_indices is not None and arg.idx not in tensor_arg_indices:\n'
            '                        continue\n'
            '                    access_count[arg.idx] = 2\n'
            '                elif isinstance(arg, Intermediate) and not arg.fake():\n'
            '                    if arg in seen:\n'
            '                        continue\n'
            '                    seen.add(arg)\n'
            '                    q.extend(_children(arg))\n'
            '\n'
            '        return access_count\n',
        ),
    ), allow_applied=True)

    items = [
        (triton_kernel_wrap.analyze_kernel_access, 'fn', analyze_access),
        (StaticallyLaunchedTritonKernel, '__init__', initialize),
        (StaticallyLaunchedTritonKernel, 'arg_ty_from_signature', argument_types),
        (StaticallyLaunchedTritonKernel, 'run', run),
        (StaticallyLaunchedTritonKernel, 'reload_cubin_from_raw', reload_from_raw),
        (StaticallyLaunchedCudaKernel, '_attributes_launcher', cached_property(_attributes_launcher)),
        (StaticallyLaunchedCudaKernel, '_run_launch_attributes', _run_launch_attributes),
        (StaticallyLaunchedCudaKernel, '__getstate__', _cuda_getstate),
        (CachingAutotuner, '_build_fast_launcher', fast_launcher),
        (StaticTritonCompileResult, 'can_statically_launch', staticmethod(can_launch)),
        (StaticTritonCompileResult, 'reload_cubin_path', reload_path),
    ]
    if hasattr(StaticallyLaunchedTritonKernel, '_agnostic_cubin_path'):
        agnostic_cubin_path = _replace(StaticallyLaunchedTritonKernel._agnostic_cubin_path, (
            (
                '    os.makedirs(os.path.dirname(self.cubin_path), exist_ok=True)\n'
                '    with open(self.cubin_path, "wb") as f:\n'
                '        f.write(self.cubin_raw)\n',
                '    from ignition.runtime_patches.static_triton import write_cubin_atomic\n'
                '\n'
                '    write_cubin_atomic(self.cubin_path, self.cubin_raw)\n',
            ),
        ), allow_applied=True)
        items.insert(4, (StaticallyLaunchedTritonKernel, '_agnostic_cubin_path', agnostic_cubin_path))
    return items
