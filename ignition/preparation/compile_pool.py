# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import json
import multiprocessing
import os
import signal
import subprocess
import sys
import threading

import torch

from ignition import runtime_patches

from . import host_memory
from .compilation import _OPTIONS, _compile_options, _defer_full_collection
from .host_memory import cpu_workers, device_memory_info

# Device memory one compiler worker can hold: its CUDA context plus Inductor's constant folding.
_WORKER_DEVICE_BYTES = 2 << 30
# A discrete GPU's worker holds only device memory, about 0.7 GiB for Kimi K3's 93-layer forwards.
_DISCRETE_WORKER_DEVICE_BYTES = 1 << 30
_WORKER_DEVICE_BYTES_OVERRIDE: ContextVar[int | None] = ContextVar(
    "flare_worker_device_bytes_override", default=None
)
_COMPILE_GPUS: ContextVar[tuple[object, ...]] = ContextVar(
    "flare_compile_gpus", default=()
)
# Linux integrated SoCs with <= 16 GiB DRAM: measured 120 MiB CUDA context and 930 MiB MemAvailable
# delta (1000 MiB VmHWM) for one spawned Inductor worker on 8 GiB Orin Nano. Concurrent workers
# require 2 GiB each (total shared DRAM, including device storage); the single-worker floor admits
# one worker down to 256 MiB free beyond headroom, relying on swap or page reclamation on tight
# 8 GiB exports such as Gemma 4 E4B (~520 MiB free).
_SMALL_INTEGRATED_WORKER_DEVICE_BYTES = 256 << 20
_SMALL_INTEGRATED_FORWARD_WORKER_BYTES = 2 << 30
_SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES = 256 << 20
_DEFAULT_MAX_WORKERS = 8


def _default_worker_device_bytes(*, shared: bool) -> int:
    override = _WORKER_DEVICE_BYTES_OVERRIDE.get()
    if override is not None:
        return override
    return _WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES


def _default_discrete_worker_device_bytes() -> int:
    return _default_worker_device_bytes(shared=False)


@contextmanager
def worker_device_bytes_override(nbytes: int | None):
    """Temporarily scope the default worker device-memory estimate for a forward-compile block."""
    if nbytes is not None and (type(nbytes) is not int or nbytes < 1):
        raise ValueError("worker_device_bytes_override must be None or a positive integer")
    if nbytes is None:
        yield
        return
    token = _WORKER_DEVICE_BYTES_OVERRIDE.set(nbytes)
    try:
        yield
    finally:
        _WORKER_DEVICE_BYTES_OVERRIDE.reset(token)


def current_compile_gpus() -> tuple[object, ...]:
    """Return the bound local helper GPUs for forward compilation, or empty when unset."""
    return _COMPILE_GPUS.get()


@contextmanager
def bind_compile_gpus(gpus=None):
    """Scope local helper GPUs for `CompilePool` and `compiler_resources` calls."""
    if gpus is None:
        yield
        return
    if isinstance(gpus, str):
        normalized = tuple(_parse_compile_gpu_tokens(gpus))
    elif isinstance(gpus, (bytes, bytearray)):
        raise TypeError("compile_gpus must be a sequence of GPU indices, UUIDs, or Gpu descriptors")
    else:
        normalized = tuple(gpus)
    token = _COMPILE_GPUS.set(normalized)
    try:
        yield
    finally:
        _COMPILE_GPUS.reset(token)


def _resolve_effective_compile_gpus(compile_gpus) -> tuple[bool, object]:
    """Resolve `(use_helpers, selection)` while distinguishing `None` (inherit) from `()` (disable)."""
    if compile_gpus is not None:
        if isinstance(compile_gpus, (str, bytes, bytearray)):
            return True, compile_gpus
        try:
            items = tuple(compile_gpus)
        except TypeError:
            return True, compile_gpus
        if items:
            return True, items
        return False, ()
    bound = _COMPILE_GPUS.get()
    if bound:
        return True, bound
    return False, None


def _worker_memory_budget(*, shared: bool, total_bytes: int, headroom_bytes: int) -> tuple[int, int, int, int]:
    """Return `(device_bytes, worker_bytes, min_worker_bytes, headroom)` for one device topology."""
    if shared and host_memory.is_small_integrated_memory(total_bytes):
        return (
            _SMALL_INTEGRATED_WORKER_DEVICE_BYTES,
            _SMALL_INTEGRATED_FORWARD_WORKER_BYTES,
            _SMALL_INTEGRATED_MIN_FORWARD_WORKER_BYTES,
            max(host_memory._SMALL_INTEGRATED_HEADROOM_BYTES, headroom_bytes),
        )
    device_bytes = _default_worker_device_bytes(shared=shared)
    worker_bytes = host_memory.FORWARD_WORKER_BYTES + (device_bytes if shared else 0)
    min_worker_bytes = host_memory._WORKER_BYTES + (device_bytes if shared else 0)
    headroom = max(host_memory._HEADROOM_BYTES, headroom_bytes if shared else 0)
    return device_bytes, worker_bytes, min_worker_bytes, headroom


def _normalize_uuid(raw: object) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    lower = text.lower()
    if lower.startswith("gpu-"):
        lower = lower[4:]
    return lower or None


def _is_uuid_spec(text: str) -> bool:
    return (text.startswith("GPU-") and len(text) > 4) or (text.startswith("MIG-") and len(text) > 4)


def _format_uuid_env_entry(norm_uuid: str, *, original: str | None = None) -> str:
    if norm_uuid.startswith("mig-"):
        if original is not None and original.startswith("MIG-") and original.lower() == norm_uuid:
            return original
        return f"MIG-{norm_uuid[4:]}"
    return f"GPU-{norm_uuid}"


def _resolve_cuda_device_ordinal(device: torch.device) -> int:
    """Resolve an explicit or unindexed CUDA device to its active integer ordinal."""
    if device.index is not None:
        return int(device.index)
    try:
        return int(torch.cuda.current_device())
    except (RuntimeError, AssertionError):
        return 0


def _validate_rank_and_world(rank: int, world_size: int) -> tuple[int, int]:
    if type(world_size) is not int or world_size < 1:
        raise ValueError(f"world_size must be a positive integer, got {world_size!r}")
    if type(rank) is not int or not 0 <= rank < world_size:
        raise ValueError(f"rank must satisfy 0 <= rank < {world_size}, got {rank!r}")
    return rank, world_size


@dataclass(frozen=True)
class _GpuHardwareProfile:
    name: str
    major: int
    minor: int
    multi_processor_count: int | None
    shared_memory_per_block_optin: int | None
    is_integrated: bool | None
    cuda_cores: int | None = None
    uuid: str | None = None

    def worker_fingerprint(self) -> tuple[str, int, int, int | None, int | None, bool | None]:
        return (
            self.name.strip(),
            self.major,
            self.minor,
            self.multi_processor_count,
            self.shared_memory_per_block_optin,
            self.is_integrated,
        )


@dataclass(frozen=True)
class _ResolvedCompileGpu:
    env_entry: str
    label: str
    visible_ordinal: int | None
    dedup_key: str


@dataclass(frozen=True)
class _ProbedCompileGpu:
    spec: _ResolvedCompileGpu
    hardware: _GpuHardwareProfile
    free_bytes: int
    total_bytes: int


def _hardware_from_torch_props(props, *, label: str) -> _GpuHardwareProfile:
    name = getattr(props, "name", None)
    major = getattr(props, "major", None)
    minor = getattr(props, "minor", None)
    sm_count = getattr(props, "multi_processor_count", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} device properties missing device name")
    if type(major) is not int or type(minor) is not int or major < 0 or minor < 0:
        raise ValueError(f"{label} device properties missing valid compute capability")
    if type(sm_count) is not int or sm_count <= 0:
        raise ValueError(f"{label} device properties missing valid multi_processor_count")
    shared_optin = getattr(props, "shared_memory_per_block_optin", None)
    if shared_optin is not None and (type(shared_optin) is not int or shared_optin <= 0):
        raise ValueError(f"{label} device properties have invalid shared_memory_per_block_optin")
    is_integrated = bool(getattr(props, "is_integrated", False))
    uuid = _normalize_uuid(getattr(props, "uuid", None))
    return _GpuHardwareProfile(
        name=name.strip(),
        major=major,
        minor=minor,
        multi_processor_count=sm_count,
        shared_memory_per_block_optin=shared_optin,
        is_integrated=is_integrated,
        uuid=uuid,
    )


def _probe_target_hardware(device: torch.device) -> _GpuHardwareProfile:
    try:
        props = torch.cuda.get_device_properties(device)
    except (RuntimeError, AssertionError, ValueError) as error:
        raise ValueError(f"cannot inspect target compile device {device}: {error}") from error
    return _hardware_from_torch_props(props, label=f"target device {device}")


class _NvmlSession:
    """Lazily initialize NVML once across a probe sweep and shut down cleanly on exit."""

    def __init__(self) -> None:
        self._nvml = None

    def acquire(self):
        if self._nvml is None:
            from cuda.bindings import nvml

            nvml.init_v2()
            self._nvml = nvml
        return self._nvml

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        if self._nvml is not None:
            nvml = self._nvml
            self._nvml = None
            nvml.shutdown()


def _nvml_cuda_cores_for_device(
    uuid: str | None,
    env_entry: str | None,
    *,
    nvml_session: _NvmlSession | None = None,
) -> int | None:
    local_session = _NvmlSession() if nvml_session is None else None
    session = local_session if local_session is not None else nvml_session
    try:
        nvml = session.acquire()
        handle = None
        if uuid is not None:
            norm = _normalize_uuid(uuid)
            if norm is not None:
                formatted = _format_uuid_env_entry(norm, original=uuid)
                try:
                    handle = nvml.device_get_handle_by_uuid(formatted)
                except Exception:  # noqa: BLE001 - Fall through to index lookup.
                    handle = None
        if handle is None and env_entry is not None:
            if _is_uuid_spec(env_entry):
                handle = nvml.device_get_handle_by_uuid(env_entry)
            elif env_entry.isdecimal():
                handle = nvml.device_get_handle_by_index_v2(int(env_entry))
        if handle is None:
            return None
        return int(nvml.device_get_num_gpu_cores(handle))
    except Exception:  # noqa: BLE001 - NVML/num_gpu_cores are optional when unavailable.
        return None
    finally:
        if local_session is not None:
            local_session.__exit__(None, None, None)


_EXTERNAL_INTEGRATED_MEMORY_SCRIPT = (
    "import json, sys; "
    "from ignition.planning import _integrated_memory; "
    "bus_id = sys.argv[1] or None; "
    "required = sys.argv[2] == '1'; "
    "result = _integrated_memory(bus_id, required=required, index=0); "
    "print(json.dumps(None if result is None else [int(result[0]), int(result[1])]))"
)


def _probe_external_integrated_memory(
    env_entry: str,
    bus_id: str | None,
    *,
    required: bool,
) -> tuple[int, int] | None:
    """Query integrated GPU memory in a child process where `env_entry` is CUDA-visible."""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = env_entry
    try:
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                _EXTERNAL_INTEGRATED_MEMORY_SCRIPT,
                "" if bus_id is None else bus_id,
                "1" if required else "0",
            ],
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"cannot inspect integrated compile GPU {env_entry!r}: {error}") from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise ValueError(f"cannot inspect integrated compile GPU {env_entry!r}: {detail}")
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"missing integrated memory probe output for compile GPU {env_entry!r}")
    try:
        parsed = json.loads(lines[-1])
    except Exception as error:  # noqa: BLE001
        raise ValueError(
            f"invalid integrated memory probe output for compile GPU {env_entry!r}: {completed.stdout!r}"
        ) from error
    if parsed is None:
        if required:
            raise ValueError(f"compile GPU {env_entry!r} did not report integrated memory")
        return None
    total, free = int(parsed[0]), int(parsed[1])
    if os.name != "nt":
        # Match `host_memory.device_memory_info`: bound Linux integrated free memory by cgroup limits.
        free = min(total, free, host_memory.available_bytes())
    return total, free


def _probe_external_gpu(
    spec: _ResolvedCompileGpu,
    *,
    need_memory: bool = True,
    nvml_session: _NvmlSession | None = None,
) -> _ProbedCompileGpu:
    """Query hardware properties and live free VRAM via NVML for a GPU masked from parent CUDA."""
    local_session = _NvmlSession() if nvml_session is None else None
    session = local_session if local_session is not None else nvml_session
    try:
        nvml = session.acquire()
        if _is_uuid_spec(spec.env_entry):
            handle = nvml.device_get_handle_by_uuid(spec.env_entry)
        elif spec.env_entry.isdecimal():
            handle = nvml.device_get_handle_by_index_v2(int(spec.env_entry))
        else:
            raise ValueError(f"unsupported external compile GPU specifier {spec.env_entry!r}")
        raw_name = nvml.device_get_name(handle)
        name = (raw_name.decode() if isinstance(raw_name, bytes) else str(raw_name)).strip()
        major, minor = (int(v) for v in nvml.device_get_cuda_compute_capability(handle))
        raw_uuid = nvml.device_get_uuid(handle)
        uuid = _normalize_uuid(raw_uuid.decode() if isinstance(raw_uuid, bytes) else raw_uuid)
        try:
            cuda_cores = int(nvml.device_get_num_gpu_cores(handle))
        except nvml.NotSupportedError:
            cuda_cores = None

        if need_memory:
            def _pci_bus_id() -> str | None:
                try:
                    raw_bus = nvml.device_get_pci_info_v3(handle).bus_id
                except nvml.NotSupportedError:
                    return None
                return raw_bus.decode() if isinstance(raw_bus, bytes) else str(raw_bus)

            try:
                memory = nvml.device_get_memory_info_v2(handle)
                total_bytes, free_bytes, is_integrated = int(memory.total), int(memory.free), False
                if os.name == "nt":
                    shared = _probe_external_integrated_memory(spec.env_entry, _pci_bus_id(), required=False)
                    if shared is not None:
                        total_bytes, free_bytes = shared
                        is_integrated = True
            except nvml.NotSupportedError:
                # Integrated GPUs (GB10, Jetson Orin) allocate from system memory and may not expose PCI info.
                shared = _probe_external_integrated_memory(spec.env_entry, _pci_bus_id(), required=True)
                if shared is None:
                    raise ValueError(f"compile GPU {spec.label} did not report integrated memory")
                total_bytes, free_bytes = shared
                is_integrated = True
        else:
            total_bytes, free_bytes, is_integrated = 0, 0, None
    except ValueError:
        raise
    except Exception as error:  # noqa: BLE001 - Any invalid UUID, ordinal, or NVML error fails closed.
        raise ValueError(f"cannot inspect compile GPU {spec.label} through NVML: {error}") from error
    finally:
        if local_session is not None:
            local_session.__exit__(None, None, None)
    hardware = _GpuHardwareProfile(
        name=name,
        major=major,
        minor=minor,
        multi_processor_count=None,
        shared_memory_per_block_optin=None,
        is_integrated=is_integrated,
        cuda_cores=cuda_cores,
        uuid=uuid,
    )
    return _ProbedCompileGpu(spec=spec, hardware=hardware, free_bytes=free_bytes, total_bytes=total_bytes)


def _probe_compile_gpu(
    spec: _ResolvedCompileGpu,
    *,
    need_memory: bool = True,
    nvml_session: _NvmlSession | None = None,
) -> _ProbedCompileGpu:
    if spec.visible_ordinal is None:
        return _probe_external_gpu(spec, need_memory=need_memory, nvml_session=nvml_session)
    dev = torch.device("cuda", spec.visible_ordinal)
    try:
        props = torch.cuda.get_device_properties(spec.visible_ordinal)
    except (RuntimeError, AssertionError, ValueError) as error:
        raise ValueError(f"compile GPU {spec.label} is not a valid CUDA device: {error}") from error
    hardware = _hardware_from_torch_props(props, label=f"compile GPU {spec.label}")
    if need_memory:
        free_bytes, total_bytes = device_memory_info(dev)
    else:
        free_bytes, total_bytes = 0, 0
    return _ProbedCompileGpu(spec=spec, hardware=hardware, free_bytes=free_bytes, total_bytes=total_bytes)


def _validate_hardware_parity(
    target: _GpuHardwareProfile,
    helper: _GpuHardwareProfile,
    *,
    helper_label: str,
    require_optin_shared_mem: bool = False,
) -> None:
    if (helper.major, helper.minor) != (target.major, target.minor):
        raise ValueError(
            f"compile GPU {helper_label} compute capability SM{helper.major}{helper.minor} "
            f"does not match target device SM{target.major}{target.minor}"
        )
    if (
        target.is_integrated is not None
        and helper.is_integrated is not None
        and helper.is_integrated != target.is_integrated
    ):
        raise ValueError(
            f"compile GPU {helper_label} memory topology (integrated={helper.is_integrated}) "
            f"does not match target device (integrated={target.is_integrated})"
        )
    if helper.name.strip() != target.name.strip():
        raise ValueError(
            f"compile GPU {helper_label} model {helper.name!r} does not match target device {target.name!r}"
        )
    if (
        target.multi_processor_count is not None
        and helper.multi_processor_count is not None
        and helper.multi_processor_count != target.multi_processor_count
    ):
        raise ValueError(
            f"compile GPU {helper_label} multi_processor_count={helper.multi_processor_count} "
            f"does not match target device multi_processor_count={target.multi_processor_count}"
        )
    if target.shared_memory_per_block_optin is not None:
        if helper.shared_memory_per_block_optin is None:
            if require_optin_shared_mem:
                raise ValueError(
                    f"compile GPU {helper_label} is missing shared_memory_per_block_optin "
                    f"(target requires {target.shared_memory_per_block_optin})"
                )
        elif helper.shared_memory_per_block_optin != target.shared_memory_per_block_optin:
            raise ValueError(
                f"compile GPU {helper_label} shared_memory_per_block_optin={helper.shared_memory_per_block_optin} "
                f"does not match target device shared_memory_per_block_optin={target.shared_memory_per_block_optin}"
            )
    if (
        target.cuda_cores is not None
        and helper.cuda_cores is not None
        and helper.cuda_cores != target.cuda_cores
    ):
        raise ValueError(
            f"compile GPU {helper_label} CUDA core count {helper.cuda_cores} "
            f"does not match target device CUDA core count {target.cuda_cores}"
        )


def _verify_worker_hardware(device, expected_hardware) -> None:
    """Fail closed inside a worker subprocess if the bound GPU differs from the target export GPU."""
    exp_name, exp_major, exp_minor, exp_sms, exp_optin, exp_integrated = expected_hardware
    actual = _hardware_from_torch_props(
        torch.cuda.get_device_properties(device),
        label=f"worker device {device}",
    )
    expected = _GpuHardwareProfile(
        name=exp_name,
        major=exp_major,
        minor=exp_minor,
        multi_processor_count=exp_sms,
        shared_memory_per_block_optin=exp_optin,
        is_integrated=exp_integrated,
    )
    _validate_hardware_parity(
        expected,
        actual,
        helper_label=f"worker {device}",
        require_optin_shared_mem=True,
    )


def _visible_cuda_uuid_maps(
    cvd_entries: tuple[str, ...] | None,
) -> tuple[dict[int, str], dict[str, int], dict[int, str]]:
    """Return `(ordinal_to_full_uuid, full_uuid_to_ordinal, cvd_uuid_prefixes)` for visible devices."""
    ordinal_to_full_uuid: dict[int, str] = {}
    full_uuid_to_ordinal: dict[str, int] = {}
    cvd_uuid_prefixes: dict[int, str] = {}
    if cvd_entries is not None:
        for ordinal, entry in enumerate(cvd_entries):
            if _is_uuid_spec(entry):
                norm = _normalize_uuid(entry)
                if norm is not None:
                    cvd_uuid_prefixes[ordinal] = norm
    try:
        count = int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001 - CPU-only or uninitialized driver returns no visible devices.
        count = 0
    for ordinal in range(count):
        try:
            props = torch.cuda.get_device_properties(ordinal)
        except Exception:  # noqa: BLE001
            continue
        norm = _normalize_uuid(getattr(props, "uuid", None))
        if norm is not None:
            ordinal_to_full_uuid[ordinal] = norm
            full_uuid_to_ordinal.setdefault(norm, ordinal)
    return ordinal_to_full_uuid, full_uuid_to_ordinal, cvd_uuid_prefixes


def _parse_compile_gpu_tokens(compile_gpus) -> list[object]:
    if isinstance(compile_gpus, str):
        from ignition.errors import UsageError
        from ignition.planning import parse_gpus

        raw_parts = [part.strip() for part in compile_gpus.split(",")]
        if not raw_parts or any(not part for part in raw_parts):
            raise ValueError(f"compile_gpus expects non-empty GPU indices or UUIDs, got {compile_gpus!r}")
        tokens: list[object] = []
        for part in raw_parts:
            if _is_uuid_spec(part):
                tokens.append(part)
            else:
                try:
                    tokens.extend(parse_gpus(part, flag="compile_gpus"))
                except UsageError as error:
                    raise ValueError(str(error)) from error
        return tokens
    if isinstance(compile_gpus, (bytes, bytearray)):
        raise TypeError("compile_gpus must be a sequence of GPU indices, UUIDs, or Gpu descriptors")
    try:
        items = list(compile_gpus)
    except TypeError as error:
        raise TypeError("compile_gpus must be a sequence of GPU indices, UUIDs, or Gpu descriptors") from error
    if not items:
        raise ValueError("compile_gpus must not be empty")
    return items


def _resolve_compile_gpus(compile_gpus, target_device) -> tuple[_ResolvedCompileGpu, ...]:
    """Resolve helper GPU specs against parent `CUDA_VISIBLE_DEVICES` and reject invalid/duplicate entries."""
    target = torch.device(target_device)
    if target.type != "cuda":
        raise ValueError(f"compile_gpus requires a CUDA target device, got {target}")
    raw_items = _parse_compile_gpu_tokens(compile_gpus)
    parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    cvd_entries: tuple[str, ...] | None = (
        tuple(entry.strip() for entry in parent_cvd.split(",") if entry.strip())
        if parent_cvd is not None
        else None
    )
    ordinal_to_full_uuid, full_uuid_to_ordinal, cvd_uuid_prefixes = _visible_cuda_uuid_maps(cvd_entries)

    def resolve_logical_index(idx: int, *, label: str) -> _ResolvedCompileGpu:
        if idx < 0:
            raise ValueError(f"compile GPU index must be nonnegative, got {idx}")
        if cvd_entries is not None:
            if idx >= len(cvd_entries):
                raise ValueError(
                    f"compile GPU index {idx} is outside CUDA_VISIBLE_DEVICES ({len(cvd_entries)} visible)"
                )
            env_entry = cvd_entries[idx]
        else:
            env_entry = str(idx)
        visible_ordinal = idx
        full_uuid = ordinal_to_full_uuid.get(visible_ordinal)
        if full_uuid is not None:
            dedup_key = f"uuid:{full_uuid}"
            if _is_uuid_spec(env_entry):
                env_entry = _format_uuid_env_entry(full_uuid, original=env_entry)
        elif visible_ordinal in cvd_uuid_prefixes:
            dedup_key = f"uuid:{cvd_uuid_prefixes[visible_ordinal]}"
        else:
            dedup_key = f"entry:{env_entry}"
        return _ResolvedCompileGpu(
            env_entry=env_entry,
            label=label,
            visible_ordinal=visible_ordinal,
            dedup_key=dedup_key,
        )

    def resolve_uuid_entry(uuid_str: str, *, label: str) -> _ResolvedCompileGpu:
        norm = _normalize_uuid(uuid_str)
        if norm is None:
            raise ValueError(f"invalid compile GPU UUID {uuid_str!r}")
        visible_ordinal = full_uuid_to_ordinal.get(norm)
        canonical_uuid = norm
        if visible_ordinal is None and ordinal_to_full_uuid:
            prefix_matches = [
                (ordinal, full_uuid)
                for ordinal, full_uuid in ordinal_to_full_uuid.items()
                if full_uuid.startswith(norm)
            ]
            if len(prefix_matches) > 1:
                raise ValueError(f"ambiguous compile GPU UUID prefix {uuid_str!r}")
            if len(prefix_matches) == 1:
                visible_ordinal, canonical_uuid = prefix_matches[0]
        if visible_ordinal is None and cvd_uuid_prefixes:
            cvd_matches = [
                (ordinal, prefix)
                for ordinal, prefix in cvd_uuid_prefixes.items()
                if ordinal not in ordinal_to_full_uuid
                and (prefix == norm or norm.startswith(prefix) or prefix.startswith(norm))
            ]
            if len(cvd_matches) > 1:
                raise ValueError(f"ambiguous compile GPU UUID {uuid_str!r}")
            if len(cvd_matches) == 1:
                visible_ordinal, matched_prefix = cvd_matches[0]
                if len(matched_prefix) > len(canonical_uuid):
                    canonical_uuid = matched_prefix
        env_entry = (
            _format_uuid_env_entry(canonical_uuid, original=uuid_str)
            if canonical_uuid != norm
            else uuid_str
        )
        return _ResolvedCompileGpu(
            env_entry=env_entry,
            label=label,
            visible_ordinal=visible_ordinal,
            dedup_key=f"uuid:{canonical_uuid}",
        )

    resolved: list[_ResolvedCompileGpu] = []
    seen_keys: set[str] = set()
    for item in raw_items:
        if type(item) is bool:
            raise ValueError("compile GPU index must be a nonnegative integer, not bool")
        if type(item) is int:
            spec = resolve_logical_index(item, label=f"cuda:{item}")
        elif isinstance(item, torch.device):
            if item.type != "cuda":
                raise ValueError(f"compile_gpus entries must be CUDA devices, got {item}")
            idx = _resolve_cuda_device_ordinal(item)
            spec = resolve_logical_index(idx, label=str(item))
        elif isinstance(item, str):
            text = item.strip()
            if not text or "," in text or any(ch.isspace() for ch in text):
                raise ValueError(f"invalid compile GPU specification {item!r}")
            if text.isdecimal():
                spec = resolve_logical_index(int(text), label=f"cuda:{text}")
            elif _is_uuid_spec(text):
                spec = resolve_uuid_entry(text, label=text)
            else:
                raise ValueError(f"invalid compile GPU specification {item!r}")
        elif hasattr(item, "uuid") and hasattr(item, "index"):
            raw_uuid = str(item.uuid).strip() if item.uuid is not None else ""
            raw_index = item.index
            if type(raw_index) is not int or raw_index < 0:
                raise ValueError(f"compile GPU descriptor has invalid index {raw_index!r}")
            if _is_uuid_spec(raw_uuid):
                spec = resolve_uuid_entry(raw_uuid, label=f"GPU {raw_index} ({raw_uuid})")
            else:
                spec = resolve_logical_index(raw_index, label=f"GPU {raw_index}")
        else:
            raise TypeError(f"unsupported compile GPU entry: {item!r}")

        if spec.dedup_key in seen_keys:
            raise ValueError(f"duplicate compile GPU specification: {spec.label}")
        seen_keys.add(spec.dedup_key)
        resolved.append(spec)
    return tuple(resolved)


def _canonicalize_resolved_spec(
    spec: _ResolvedCompileGpu,
    hardware_uuid: str | None,
) -> _ResolvedCompileGpu:
    if hardware_uuid is None:
        return spec
    dedup_key = f"uuid:{hardware_uuid}"
    env_entry = spec.env_entry
    if _is_uuid_spec(env_entry):
        env_entry = _format_uuid_env_entry(hardware_uuid, original=env_entry)
    if dedup_key == spec.dedup_key and env_entry == spec.env_entry:
        return spec
    return replace(spec, env_entry=env_entry, dedup_key=dedup_key)


def _partition_compile_gpus(
    specs: Sequence[_ResolvedCompileGpu],
    *,
    rank: int,
    world_size: int,
) -> tuple[_ResolvedCompileGpu, ...]:
    """Assign each local rank a disjoint strided slice of helper GPUs."""
    rank, world_size = _validate_rank_and_world(rank, world_size)
    return tuple(specs[rank::world_size])


def _worker_cuda_env(
    target: _ResolvedCompileGpu | str,
    *,
    logical_ordinal: int,
    padding_pool: Sequence[_ResolvedCompileGpu | str],
) -> tuple[str, int]:
    """Build `(CUDA_VISIBLE_DEVICES, worker_ordinal)` placing `target` at `logical_ordinal` when possible.

    CUDA reports zero devices when `CUDA_VISIBLE_DEVICES` contains duplicate physical GPUs,
    and stops parsing when numeric indices and UUIDs are mixed. Filter padding slots by
    resolved physical identity and normalize mixed numeric/UUID slots to full UUIDs when
    available. When fewer than `logical_ordinal` distinct compatible padding GPUs exist,
    expose only `target` at ordinal 0 so workers still initialize cleanly and
    `ForwardCache._load` relocates the artifact.
    """
    def _entry_and_key(item: _ResolvedCompileGpu | str) -> tuple[str, str]:
        if isinstance(item, _ResolvedCompileGpu):
            return item.env_entry, item.dedup_key
        return item, item

    def _uuid_entry(entry: str, key: str) -> str | None:
        if _is_uuid_spec(entry):
            return entry
        if key.startswith("uuid:"):
            return _format_uuid_env_entry(key[5:])
        return None

    target_entry, target_key = _entry_and_key(target)
    if logical_ordinal == 0:
        return target_entry, 0

    distinct: list[tuple[str, str]] = []
    seen_keys = {target_key}
    for candidate in padding_pool:
        cand_entry, cand_key = _entry_and_key(candidate)
        if cand_key in seen_keys or cand_entry == target_entry:
            continue
        seen_keys.add(cand_key)
        distinct.append((cand_entry, cand_key))

    if len(distinct) < logical_ordinal:
        return target_entry, 0

    chosen = distinct[:logical_ordinal]
    all_entries = [entry for entry, _ in chosen] + [target_entry]
    has_uuid = any(_is_uuid_spec(entry) for entry in all_entries)
    has_numeric = any(not _is_uuid_spec(entry) for entry in all_entries)
    if has_uuid and has_numeric:
        target_uuid = _uuid_entry(target_entry, target_key)
        if target_uuid is not None:
            uuid_dummies = []
            for cand_entry, cand_key in distinct:
                cand_uuid = _uuid_entry(cand_entry, cand_key)
                if cand_uuid is not None and cand_uuid != target_uuid:
                    uuid_dummies.append(cand_uuid)
            if len(uuid_dummies) >= logical_ordinal:
                return ",".join((*uuid_dummies[:logical_ordinal], target_uuid)), logical_ordinal
        return target_entry, 0

    return ",".join((*all_entries[:-1], target_entry)), logical_ordinal


def _assign_workers_to_gpus(per_gpu_capacities: Sequence[int], total_workers: int) -> tuple[int, ...]:
    """Distribute `total_workers` evenly across helper GPUs without exceeding any GPU's VRAM cap."""
    assigned = [0] * len(per_gpu_capacities)
    remaining = total_workers
    while remaining > 0:
        eligible = [idx for idx, cap in enumerate(per_gpu_capacities) if assigned[idx] < cap]
        if not eligible:
            break
        chosen = min(eligible, key=lambda idx: (assigned[idx], idx))
        assigned[chosen] += 1
        remaining -= 1
    return tuple(assigned)


def _gpu_headroom_bytes(
    spec: _ResolvedCompileGpu,
    *,
    target_ordinal: int,
    world_size: int,
    headroom_bytes: int,
) -> int:
    if spec.visible_ordinal == target_ordinal:
        return headroom_bytes
    if world_size > 1 and spec.visible_ordinal is not None and spec.visible_ordinal < world_size:
        return headroom_bytes
    return 0


def _compute_per_gpu_capacities(
    my_probed: Sequence[_ProbedCompileGpu],
    *,
    target_ordinal: int,
    world_size: int,
    device_bytes: int,
    headroom_bytes: int,
    apply_default_cap: bool,
) -> tuple[int, ...]:
    caps = []
    for item in my_probed:
        reserved = _gpu_headroom_bytes(
            item.spec,
            target_ordinal=target_ordinal,
            world_size=world_size,
            headroom_bytes=headroom_bytes,
        )
        raw = max(0, (item.free_bytes - reserved) // device_bytes)
        caps.append(min(_DEFAULT_MAX_WORKERS, raw) if apply_default_cap else raw)
    return tuple(caps)


def _validate_and_probe_compile_gpus(
    device: torch.device,
    compile_gpus,
    *,
    rank: int,
    world_size: int,
    need_memory: bool,
) -> tuple[_GpuHardwareProfile, tuple[_ResolvedCompileGpu, ...], tuple[_ProbedCompileGpu, ...]]:
    """Resolve, parity-validate every helper GPU against `device`, and return this rank's probed slice."""
    rank, world_size = _validate_rank_and_world(rank, world_size)
    resolved_all = _resolve_compile_gpus(compile_gpus, device)
    target_hw = _probe_target_hardware(device)
    has_external = any(spec.visible_ordinal is None for spec in resolved_all)
    my_initial = set(_partition_compile_gpus(resolved_all, rank=rank, world_size=world_size))
    canonical_specs: list[_ResolvedCompileGpu] = []
    probed_all: list[_ProbedCompileGpu] = []
    seen_canonical_keys: set[str] = set()
    with _NvmlSession() as nvml_session:
        if has_external and target_hw.cuda_cores is None:
            parent_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
            target_ord = _resolve_cuda_device_ordinal(device)
            target_env = None
            if parent_cvd is not None:
                entries = [entry.strip() for entry in parent_cvd.split(",") if entry.strip()]
                if target_ord < len(entries):
                    target_env = entries[target_ord]
            else:
                target_env = str(target_ord)
            target_cores = _nvml_cuda_cores_for_device(
                target_hw.uuid, target_env, nvml_session=nvml_session,
            )
            if target_cores is not None:
                target_hw = replace(target_hw, cuda_cores=target_cores)
        for spec in resolved_all:
            probed = _probe_compile_gpu(
                spec,
                need_memory=need_memory and spec in my_initial,
                nvml_session=nvml_session,
            )
            _validate_hardware_parity(
                target_hw,
                probed.hardware,
                helper_label=spec.label,
                require_optin_shared_mem=spec.visible_ordinal is not None,
            )
            canonical_spec = _canonicalize_resolved_spec(spec, probed.hardware.uuid)
            if canonical_spec.dedup_key in seen_canonical_keys:
                raise ValueError(f"duplicate compile GPU specification: {spec.label}")
            seen_canonical_keys.add(canonical_spec.dedup_key)
            canonical_specs.append(canonical_spec)
            probed_all.append(replace(probed, spec=canonical_spec))
    resolved_canonical = tuple(canonical_specs)
    my_probed = tuple(probed_all[rank::world_size])
    return target_hw, resolved_canonical, my_probed


@dataclass(frozen=True)
class CompilerResources:
    capacity: int
    available: int
    limit: int
    worker_bytes: int
    headroom: int
    min_worker_bytes: int | None = None
    per_gpu_capacities: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.min_worker_bytes is None:
            if self.worker_bytes < host_memory.FORWARD_WORKER_BYTES:
                raise ValueError("min_worker_bytes is required when worker_bytes is below FORWARD_WORKER_BYTES")
            object.__setattr__(
                self,
                "min_worker_bytes",
                self.worker_bytes - host_memory.FORWARD_WORKER_BYTES + host_memory._WORKER_BYTES,
            )
        elif self.min_worker_bytes <= 0:
            raise ValueError("min_worker_bytes must be positive")


def _sample_single_device_resources(device, *, headroom_bytes, compile_workers, limit):
    shared = torch.cuda.get_device_properties(device).is_integrated
    free, total = device_memory_info(device)
    device_bytes, worker_bytes, min_worker_bytes, headroom = _worker_memory_budget(
        shared=shared, total_bytes=total, headroom_bytes=headroom_bytes,
    )
    max_workers = limit if compile_workers is not None else min(limit, _DEFAULT_MAX_WORKERS)
    available = host_memory.available_bytes()
    if shared:
        available = min(available, free)
    if (available - headroom < max_workers * worker_bytes if shared
            else free - headroom_bytes < max_workers * device_bytes):
        torch.cuda.empty_cache()
        free = device_memory_info(device)[0]
        if shared:
            available = min(host_memory.available_bytes(), free)
    capacity = max(0, (free - headroom_bytes) // device_bytes)
    if compile_workers is None:
        capacity = min(_DEFAULT_MAX_WORKERS, capacity)
    return CompilerResources(capacity, available, limit, worker_bytes, headroom, min_worker_bytes)


def _sample_multi_gpu_resources(
    device: torch.device,
    effective_gpus,
    *,
    headroom_bytes: int,
    compile_workers: int | None,
    limit: int,
    rank: int,
    world_size: int,
) -> tuple[CompilerResources, _GpuHardwareProfile, tuple[_ResolvedCompileGpu, ...], tuple[_ProbedCompileGpu, ...]]:
    target_hw, resolved_all, my_probed = _validate_and_probe_compile_gpus(
        device, effective_gpus, rank=rank, world_size=world_size, need_memory=True,
    )
    shared = target_hw.is_integrated
    target_ordinal = _resolve_cuda_device_ordinal(device)
    total_ref = min(item.total_bytes for item in my_probed) if my_probed else device_memory_info(device)[1]
    device_bytes, worker_bytes, min_worker_bytes, headroom = _worker_memory_budget(
        shared=shared, total_bytes=total_ref, headroom_bytes=headroom_bytes,
    )
    available = host_memory.available_bytes()
    if not my_probed:
        return (
            CompilerResources(
                0, available, limit, worker_bytes, headroom, min_worker_bytes,
                per_gpu_capacities=(),
            ),
            target_hw,
            resolved_all,
            my_probed,
        )

    per_gpu_caps = _compute_per_gpu_capacities(
        my_probed,
        target_ordinal=target_ordinal,
        world_size=world_size,
        device_bytes=device_bytes,
        headroom_bytes=headroom_bytes,
        apply_default_cap=compile_workers is None,
    )
    if shared:
        available = min(available, min(item.free_bytes for item in my_probed))
    max_workers = limit if compile_workers is not None else min(limit, _DEFAULT_MAX_WORKERS * len(my_probed))
    owns_target = any(item.spec.visible_ordinal == target_ordinal for item in my_probed)
    needs_flush = (
        available - headroom < max_workers * worker_bytes
        if shared
        else owns_target and sum(per_gpu_caps) < max_workers
    )
    if needs_flush:
        torch.cuda.empty_cache()
        refreshed = []
        for item in my_probed:
            if item.spec.visible_ordinal == target_ordinal:
                free_now, total_now = device_memory_info(torch.device("cuda", target_ordinal))
                refreshed.append(_ProbedCompileGpu(item.spec, item.hardware, free_now, total_now))
            else:
                refreshed.append(item)
        my_probed = tuple(refreshed)
        per_gpu_caps = _compute_per_gpu_capacities(
            my_probed,
            target_ordinal=target_ordinal,
            world_size=world_size,
            device_bytes=device_bytes,
            headroom_bytes=headroom_bytes,
            apply_default_cap=compile_workers is None,
        )
        if shared:
            available = min(host_memory.available_bytes(), min(item.free_bytes for item in my_probed))

    resources = CompilerResources(
        sum(per_gpu_caps),
        available,
        limit,
        worker_bytes,
        headroom,
        min_worker_bytes,
        per_gpu_capacities=per_gpu_caps,
    )
    return resources, target_hw, resolved_all, my_probed


def compiler_resources(
    device,
    *,
    headroom_bytes=0,
    options=None,
    compile_workers=None,
    compile_gpus=None,
    rank=0,
    world_size=1,
):
    """Sample a rank's device capacity and its host's compiler memory budget."""
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative byte count")
    options = _compile_options(options)
    limit = min(cpu_workers(compile_workers), cpu_workers())
    if compile_workers is None:
        limit = min(limit, options['compile_threads'])
    use_helpers, effective_gpus = _resolve_effective_compile_gpus(compile_gpus)
    if not use_helpers:
        return _sample_single_device_resources(
            device, headroom_bytes=headroom_bytes, compile_workers=compile_workers, limit=limit,
        )
    resources, _, _, _ = _sample_multi_gpu_resources(
        torch.device(device),
        effective_gpus,
        headroom_bytes=headroom_bytes,
        compile_workers=compile_workers,
        limit=limit,
        rank=rank,
        world_size=world_size,
    )
    return resources


def allocate_workers(resources, counts, hosts):
    """Admit forward compiler workers once per host, including zero-worker owners."""
    workers = [0] * len(resources)
    for host in dict.fromkeys(hosts):
        members = [rank for rank, name in enumerate(hosts) if name == host]
        jobs = sum(counts[rank] for rank in members)
        if not jobs:
            continue
        available = min(resources[rank].available for rank in members)
        headroom = max(resources[rank].headroom for rank in members)
        limit = min(jobs, min(resources[rank].limit for rank in members))
        remaining = available - headroom
        for _ in range(limit):
            able = [rank for rank in members if workers[rank] < resources[rank].capacity
                    and resources[rank].worker_bytes <= remaining]
            if not able:
                break
            rank = min(able, key=lambda rank: (workers[rank], rank))
            workers[rank] += 1
            remaining -= resources[rank].worker_bytes
        if not any(workers[rank] for rank in members):
            # Small forwards can fit below the concurrency estimate. Preserve one worker per host
            # under the minimum allowance without multiplying that allowance by the rank count.
            able = [rank for rank in members if resources[rank].capacity
                    and resources[rank].min_worker_bytes <= remaining]
            if able:
                workers[able[0]] = 1
            else:
                raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                                  f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")
    return workers


@_defer_full_collection()
def _compile_forward(
    payload,
    device,
    options,
    path,
    num_threads,
    grad_enabled,
    extra_roots=(),
    sm_budget=(None, None),
    expected_hardware=None,
):
    runtime_patches.apply()
    from .aot import _StageCompilePayload, _save_compiled_function, aot_forward
    from .device_binding import bind_device
    from .forward_metadata import loads
    from .kv_codec import bind_active_sm_budget
    from .source_identity import source_roots as bind_source_roots

    torch.set_num_threads(num_threads)
    torch.set_grad_enabled(grad_enabled)
    torch.cuda.set_device(device)
    if expected_hardware is not None:
        _verify_worker_hardware(device, expected_hardware)
    # Propagate bound source roots and active SM budgets into spawned workers so
    # guard pickling and active-SM queries match the parent rank.
    with bind_source_roots(extra_roots), bind_active_sm_budget(device, sm_budget):
        # A lent forward's metadata names its owner's GPU; it loads bound to this worker's.
        with bind_device(device):
            loaded = loads(payload)
        if isinstance(loaded, _StageCompilePayload):
            stage_options = dict(options)
            if loaded.isolate_outputs and stage_options.get("memory_pool") == "combined":
                # Keep returned stage carry tensors out of the expandable intermediate pool so
                # downstream stages do not pin upstream intermediate pools in the CUDA graph pool.
                stage_options["memory_pool"] = "intermediates"
            artifact = aot_forward(loaded.forward, options=stage_options, example_args=loaded.example_args)
        else:
            artifact = aot_forward(loaded, options=options)
    _save_compiled_function(artifact, path)


def _proc_starttime(pid: int) -> bytes | None:
    try:
        with open(f"/proc/{pid}/stat", "rb") as stat_file:
            stat = stat_file.read()
    except OSError:
        return None
    rparen = stat.rfind(b")")
    if rparen < 0:
        return None
    parts = stat[rparen + 2 :].split()
    return parts[19] if len(parts) > 19 else None


def _descendant_pids(root_pid: int) -> list[tuple[int, bytes]]:
    """Snapshot `(pid, starttime)` descendants of `root_pid` on Linux without external tools."""
    if os.name != "posix":
        return []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return []
    children_by_ppid: dict[int, list[tuple[int, bytes]]] = {}
    for entry in entries:
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/stat", "rb") as stat_file:
                stat = stat_file.read()
        except OSError:
            continue
        rparen = stat.rfind(b")")
        if rparen < 0:
            continue
        parts = stat[rparen + 2 :].split()
        if len(parts) <= 19:
            continue
        try:
            ppid = int(parts[1])
        except ValueError:
            continue
        children_by_ppid.setdefault(ppid, []).append((pid, parts[19]))
    descendants: list[tuple[int, bytes]] = []
    queue = list(children_by_ppid.get(root_pid, ()))
    seen = {root_pid}
    while queue:
        pid, starttime = queue.pop(0)
        if pid in seen:
            continue
        seen.add(pid)
        descendants.append((pid, starttime))
        queue.extend(children_by_ppid.get(pid, ()))
    return descendants


def _pool_has_pending_work(pool) -> bool:
    pending = getattr(pool, "pending_futures", None)
    if not isinstance(pending, dict):
        return False
    lock = getattr(pool, "futures_lock", None)
    if lock is not None:
        with lock:
            return bool(pending)
    return bool(pending)


def _shutdown_compile_pool(pool) -> None:
    """Shut down a compiler pool, terminating in-flight SubprocPool workers promptly on abort."""
    process = getattr(pool, "process", None)
    if (
        process is None
        or not _pool_has_pending_work(pool)
        or not callable(getattr(process, "poll", None))
        or not callable(getattr(process, "terminate", None))
        or process.poll() is not None
    ):
        pool.shutdown()
        return

    # On PyTorch builds where SubprocMain's ProcessPoolExecutor finalizer waits for running
    # worker jobs instead of aborting them on SHUTDOWN, SubprocPool.shutdown() can block in
    # process.wait(300) for the full remaining compile duration. Give normal shutdown a brief
    # window, then terminate the supervisor and its worker descendants so peer-failure aborts
    # complete promptly without leaving orphaned compile workers.
    done = threading.Event()
    root_starttime = _proc_starttime(process.pid)

    def _root_matches() -> bool:
        if process.poll() is not None:
            return False
        if root_starttime is not None and _proc_starttime(process.pid) != root_starttime:
            return False
        return True

    def _terminate_if_stalled() -> None:
        if done.wait(timeout=0.5) or not _root_matches():
            return
        descendants = _descendant_pids(process.pid)
        for pid, starttime in reversed(descendants):
            if _proc_starttime(pid) == starttime:
                try:
                    os.kill(pid, signal.SIGTERM)
                except OSError:
                    pass
        if not _root_matches():
            return
        try:
            process.terminate()
        except OSError:
            pass
        if done.wait(timeout=0.5) or not _root_matches():
            return
        kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
        for pid, starttime in reversed(descendants):
            if _proc_starttime(pid) == starttime:
                try:
                    os.kill(pid, kill_sig)
                except OSError:
                    pass
        if not _root_matches():
            return
        try:
            process.kill()
        except OSError:
            pass

    watchdog = threading.Thread(target=_terminate_if_stalled, name="compile-pool-abort", daemon=True)
    watchdog.start()
    try:
        pool.shutdown()
    finally:
        done.set()
        watchdog.join(timeout=2.0)


@dataclass
class _SubPoolEntry:
    pool: object
    cvd: str
    worker_device: torch.device
    workers: int


class _MultiGPUCompilePool:
    """Shard forward compilation across multiple homogeneous local GPUs."""

    def __init__(
        self,
        logical_device: torch.device,
        gpu_worker_plan: Sequence[tuple[_ResolvedCompileGpu, int]],
        padding_pool: Sequence[_ResolvedCompileGpu],
        *,
        expected_hardware=None,
    ):
        from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool
        from ignition.runtime_patches.workers import subprocess_env_override

        from ._worker_env import set_cuda_visible_devices

        if not gpu_worker_plan:
            raise ValueError("multi-GPU compile pool requires at least one GPU worker slot")
        self._entries: list[_SubPoolEntry] = []
        self._in_flight: list[int] = []
        self._rr = 0
        self._dispatch_lock = threading.Lock()
        self._expected_hardware = expected_hardware
        self._closed = False
        logical_ordinal = _resolve_cuda_device_ordinal(logical_device)
        is_windows = os.name == "nt"

        try:
            for spec, worker_count in gpu_worker_plan:
                if worker_count <= 0:
                    continue
                cvd, worker_ordinal = _worker_cuda_env(
                    spec,
                    logical_ordinal=logical_ordinal,
                    padding_pool=padding_pool,
                )
                worker_device = torch.device("cuda", worker_ordinal)
                if is_windows:
                    # Set CUDA_VISIBLE_DEVICES inside each spawned worker before Torch/CUDA imports,
                    # leaving the parent process environment untouched.
                    subpool = ProcessPoolExecutor(
                        worker_count,
                        mp_context=multiprocessing.get_context("spawn"),
                        initializer=set_cuda_visible_devices,
                        initargs=(cvd,),
                    )
                else:
                    # Overlay CUDA_VISIBLE_DEVICES onto the child subprocess launch env only.
                    with subprocess_env_override({"CUDA_VISIBLE_DEVICES": cvd}):
                        subpool = SubprocPool(worker_count, kind=SubprocKind.SPAWN)
                self._entries.append(
                    _SubPoolEntry(
                        pool=subpool,
                        cvd=cvd,
                        worker_device=worker_device,
                        workers=worker_count,
                    )
                )
                self._in_flight.append(0)
        except BaseException:
            self.shutdown()
            raise

    def _select_entry(self) -> tuple[int, _SubPoolEntry]:
        with self._dispatch_lock:
            n = len(self._entries)
            chosen = min(
                range(n),
                key=lambda i: (
                    self._in_flight[i] / self._entries[i].workers,
                    self._in_flight[i],
                    (i - self._rr) % n,
                ),
            )
            self._rr = (chosen + 1) % n
            self._in_flight[chosen] += 1
            return chosen, self._entries[chosen]

    def _on_complete(self, index: int) -> None:
        with self._dispatch_lock:
            if self._in_flight[index] > 0:
                self._in_flight[index] -= 1

    def _submit_to_entry(self, index: int, entry: _SubPoolEntry, fn, *args):
        try:
            future = entry.pool.submit(fn, *args)
        except BaseException:
            self._on_complete(index)
            raise
        future.add_done_callback(lambda _future, idx=index: self._on_complete(idx))
        return future

    def submit_compile(self, payload, options, path, num_threads, grad_enabled, extra_roots, sm_budget):
        index, entry = self._select_entry()
        return self._submit_to_entry(
            index,
            entry,
            _compile_forward,
            payload,
            entry.worker_device,
            options,
            path,
            num_threads,
            grad_enabled,
            extra_roots,
            sm_budget,
            self._expected_hardware,
        )

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error = None
        for entry in self._entries:
            try:
                _shutdown_compile_pool(entry.pool)
            except BaseException as error:  # noqa: BLE001 - Ensure every remaining sub-pool shuts down.
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error


class CompilePool:
    def __init__(
        self,
        device,
        *,
        headroom_bytes=0,
        options=None,
        compile_workers=None,
        workers=None,
        compile_gpus=None,
        rank=0,
        world_size=1,
        per_gpu_capacities=None,
    ):
        """Use admitted workers, or size one rank's pool from its host and device resources."""
        self.device = torch.device(device)
        self.pool = None
        options = _compile_options(options)
        use_helpers, effective_gpus = _resolve_effective_compile_gpus(compile_gpus)
        self._helper_plan: tuple[tuple[_ResolvedCompileGpu, int], ...] | None = None
        self._padding_pool: tuple[_ResolvedCompileGpu, ...] = ()
        self._expected_hardware = None

        if not use_helpers:
            if workers is None:
                resources = compiler_resources(
                    self.device,
                    headroom_bytes=headroom_bytes,
                    options=options,
                    compile_workers=compile_workers,
                    **({"compile_gpus": ()} if effective_gpus == () else {}),
                )
                workers = allocate_workers([resources], [resources.limit], ["local"])[0]
            if type(workers) is not int or workers < 1:
                raise ValueError("forward compiler pool requires a positive admitted worker count")
            self.workers = workers
            # Nested Inductor pools would escape the host's admitted process budget.
            self.options = dict(options, compile_threads=1)
            return

        if workers is None:
            if type(headroom_bytes) is not int or headroom_bytes < 0:
                raise ValueError("headroom_bytes must be a nonnegative byte count")
            limit = min(cpu_workers(compile_workers), cpu_workers())
            if compile_workers is None:
                limit = min(limit, options['compile_threads'])
            resources, target_hw, resolved_all, my_probed = _sample_multi_gpu_resources(
                self.device,
                effective_gpus,
                headroom_bytes=headroom_bytes,
                compile_workers=compile_workers,
                limit=limit,
                rank=rank,
                world_size=world_size,
            )
            workers = allocate_workers([resources], [resources.limit], ["local"])[0]
            per_gpu_capacities = resources.per_gpu_capacities
            my_specs = tuple(item.spec for item in my_probed)
        else:
            if type(workers) is not int or workers < 1:
                raise ValueError("forward compiler pool requires a positive admitted worker count")
            if per_gpu_capacities is None and (type(headroom_bytes) is not int or headroom_bytes < 0):
                raise ValueError("headroom_bytes must be a nonnegative byte count")
            target_hw, resolved_all, my_probed = _validate_and_probe_compile_gpus(
                self.device,
                effective_gpus,
                rank=rank,
                world_size=world_size,
                need_memory=per_gpu_capacities is None,
            )
            my_specs = tuple(item.spec for item in my_probed)

        if type(workers) is not int or workers < 1:
            raise ValueError("forward compiler pool requires a positive admitted worker count")
        if not my_specs:
            raise ValueError(f"compile_gpus assigns no helper GPU to rank {rank} of {world_size}")

        if per_gpu_capacities is not None:
            caps = tuple(per_gpu_capacities)
            if len(caps) != len(my_specs) or any(type(c) is not int or c < 0 for c in caps):
                raise ValueError("per_gpu_capacities must match the rank's assigned helper GPUs")
        else:
            target_ordinal = _resolve_cuda_device_ordinal(self.device)
            total_ref = min(item.total_bytes for item in my_probed)
            device_bytes, _, _, _ = _worker_memory_budget(
                shared=target_hw.is_integrated,
                total_bytes=total_ref,
                headroom_bytes=headroom_bytes,
            )
            caps = _compute_per_gpu_capacities(
                my_probed,
                target_ordinal=target_ordinal,
                world_size=world_size,
                device_bytes=device_bytes,
                headroom_bytes=headroom_bytes,
                apply_default_cap=False,
            )
            owns_target = any(item.spec.visible_ordinal == target_ordinal for item in my_probed)
            if owns_target and sum(caps) < workers:
                torch.cuda.empty_cache()
                refreshed = []
                for item in my_probed:
                    if item.spec.visible_ordinal == target_ordinal:
                        free_now, total_now = device_memory_info(torch.device("cuda", target_ordinal))
                        refreshed.append(_ProbedCompileGpu(item.spec, item.hardware, free_now, total_now))
                    else:
                        refreshed.append(item)
                my_probed = tuple(refreshed)
                caps = _compute_per_gpu_capacities(
                    my_probed,
                    target_ordinal=target_ordinal,
                    world_size=world_size,
                    device_bytes=device_bytes,
                    headroom_bytes=headroom_bytes,
                    apply_default_cap=False,
                )

        if sum(caps) < workers:
            raise ValueError(
                f"admitted worker count {workers} exceeds helper GPU capacity {sum(caps)}"
            )

        counts = _assign_workers_to_gpus(caps, workers)
        self._helper_plan = tuple(
            (spec, count)
            for spec, count in zip(my_specs, counts, strict=True)
            if count > 0
        )
        self._padding_pool = resolved_all
        self._expected_hardware = target_hw.worker_fingerprint()
        self.workers = workers
        # Nested Inductor pools would escape the host's admitted process budget.
        self.options = dict(options, compile_threads=1)

    @staticmethod
    def compile_payload(forward, *, example_args=None, isolate_outputs=False):
        from .aot import _StageCompilePayload

        if example_args is None and not isolate_outputs:
            return forward
        return _StageCompilePayload(
            forward,
            None if example_args is None else tuple(example_args),
            isolate_outputs=isolate_outputs,
        )

    def submit(self, forward, path, *, example_args=None, isolate_outputs=False):
        from .forward_metadata import dumps

        target = self.compile_payload(
            forward, example_args=example_args, isolate_outputs=isolate_outputs,
        )
        return self.submit_payload(dumps(target), path)

    def submit_payload(self, payload, path):
        """Compile a forward serialized by `forward_metadata.dumps`, possibly on another rank, into `path`."""
        from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool
        from .kv_codec import snapshot_active_sm_budget
        from .source_identity import current_source_roots

        if self.pool is None:
            runtime_patches.apply()
            if self._helper_plan is not None:
                self.pool = _MultiGPUCompilePool(
                    self.device,
                    self._helper_plan,
                    self._padding_pool,
                    expected_hardware=self._expected_hardware,
                )
            elif os.name == "nt":
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            else:
                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)
        extra_roots = tuple((label, str(root)) for label, root in current_source_roots())
        sm_budget = snapshot_active_sm_budget(self.device)
        if isinstance(self.pool, _MultiGPUCompilePool):
            return self.pool.submit_compile(
                payload, self.options, str(path),
                torch.get_num_threads(), torch.is_grad_enabled(), extra_roots,
                sm_budget,
            )
        return self.pool.submit(_compile_forward, payload, self.device, self.options, str(path),
                                torch.get_num_threads(), torch.is_grad_enabled(), extra_roots,
                                sm_budget)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self.pool is not None:
            _shutdown_compile_pool(self.pool)
