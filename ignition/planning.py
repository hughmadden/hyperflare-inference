# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Derive a serving plan from a recipe's cost model and the host's free GPU memory.

Weights, graphs, scratch and execution rows have dedicated storage. KV pages
take the remaining supply after headroom and the configured reserve. Immutable
prefix snapshots borrow KV backing while retained; an idle snapshot slot costs
no physical memory. Active requests need at least 8,192 tokens each.
"""

from dataclasses import dataclass, field, replace
import os
from pathlib import Path

from ignition.declaration import Checkpoint, Recipe
from ignition.errors import CapacityError, UsageError
from ignition.parameters import ParameterContext, RecipeParameters, SpeculationParameters
from ignition.preparation.host_memory import is_small_integrated_memory
from ignition.preparation.pcie_topology import normalize_pci_bus_id
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning_replicas import TuningReplica

# Free memory kept after the final KV allocation during preparation. Headroom
# covers the transient working memory of compiled warm-up and graph capture,
# measured at 0.83 GiB for one Qwen rank with 4096-token prefill chunks. Part of
# it holds chunk activations, so chunk tokens past 4096 add HEADROOM_CHUNK_TOKEN_BYTES
# each (8192-token chunks need about 1.3 GiB on GB300). Linux integrated SoCs with
# <= 16 GiB DRAM use SMALL_INTEGRATED_HEADROOM_BYTES (128 MiB; Gemma 4 E4B measured
# 68 MiB capture delta across 21 graphs on 8 GiB Jetson Orin Nano). Helios sizes its
# caches after graph upload with a separate driver margin. Graphs, scratch, and the
# CUDA context are planned separately.
HEADROOM_BYTES = 1 << 30
SMALL_INTEGRATED_HEADROOM_BYTES = 128 << 20
HEADROOM_CHUNK_TOKENS = 4096
HEADROOM_CHUNK_TOKEN_BYTES = 128 << 10
MINIMUM_REQUEST_TOKENS = 8192
# Each exchange can retain prompt and terminal checkpoints; snapshot slots have
# virtual capacity for about four recent exchanges per concurrent request.
CACHE_STATES_PER_REQUEST = 8
SUPPORTED_CAPABILITIES = ((8, 7), (10, 3), (11, 0), (12, 0), (12, 1))
ENGINE_CAPABILITIES = (*SUPPORTED_CAPABILITIES, (8, 0), (8, 6), (8, 9))
SUPPORTED_ARCHITECTURES = "SM87, SM103, SM110, SM120, or SM121"
_GIB = 1 << 30


def preparation_capabilities(recipe: Recipe) -> tuple[tuple[int, int], ...]:
    capabilities = (SUPPORTED_CAPABILITIES if recipe.preparation_capabilities is None
                    else recipe.preparation_capabilities)
    if any(capability not in ENGINE_CAPABILITIES for capability in capabilities):
        raise UsageError(f"{recipe.name} declares an unsupported preparation capability")
    return capabilities


@dataclass(frozen=True)
class Gpu:
    index: int
    name: str
    uuid: str
    total_bytes: int
    free_bytes: int
    capability: tuple[int, int]
    integrated: bool = False
    pci_bus_id: str | None = None

    def __post_init__(self):
        if isinstance(self.pci_bus_id, str):
            try:
                canonical = normalize_pci_bus_id(self.pci_bus_id)
            except ValueError:
                # Preserve unrecognized optional PCI strings for ordinary non-topology planning.
                return
            if canonical != self.pci_bus_id:
                object.__setattr__(self, "pci_bus_id", canonical)

    @property
    def supported(self) -> bool:
        """Whether Ignition can prepare this device for a recipe that declares it."""
        return self.capability in ENGINE_CAPABILITIES


def base_headroom_bytes(gpus: tuple[Gpu, ...]) -> int:
    """Base preparation headroom before chunk-size and recipe adjustments."""
    if gpus and all(gpu.integrated and is_small_integrated_memory(gpu.total_bytes) for gpu in gpus):
        return SMALL_INTEGRATED_HEADROOM_BYTES
    return HEADROOM_BYTES


def _nvml_pci_bus_id(nvml, handle) -> tuple[str | None, str | None]:
    """Query optional PCI bus ID metadata from NVML.

    Returns ``(raw_bus_id, canonical_bus_id)`` when NVML supplies a valid
    canonical 4-hex or zero-extended NVML 8-hex PCI bus ID, and ``(None, None)``
    when PCI queries are unsupported, absent, empty, or unparseable.
    """
    getter = getattr(nvml, "device_get_pci_info_v3", None)
    if getter is None:
        return None, None
    unsupported = tuple(
        err
        for err in (
            getattr(nvml, "NotSupportedError", None),
            getattr(nvml, "FunctionNotFoundError", None),
            getattr(nvml, "NVMLError", None),
            AttributeError,
            NotImplementedError,
        )
        if isinstance(err, type) and issubclass(err, BaseException)
    )
    try:
        pci_info = getter(handle)
    except unsupported:
        return None, None
    raw = getattr(pci_info, "bus_id", None)
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).split(b"\x00", 1)[0].decode("ascii")
        except UnicodeDecodeError:
            return None, None
    elif isinstance(raw, str):
        raw = raw.split("\x00", 1)[0]
    else:
        return None, None
    raw = raw.strip()
    if not raw:
        return None, None
    try:
        canonical = normalize_pci_bus_id(raw)
    except ValueError:
        return None, None
    return raw, canonical


def _uuid_bytes(value) -> bytes | None:
    """Extract 16 raw UUID bytes from an NVML UUID string or CUDA ``CUuuid`` value."""
    if value is None:
        return None
    if hasattr(value, "bytes"):
        value = value.bytes
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        if len(raw) == 16:
            return raw
        try:
            value = raw.decode("ascii")
        except UnicodeDecodeError:
            return None
    elif isinstance(value, (tuple, list)) and len(value) == 16 and all(type(item) is int for item in value):
        if not all(-128 <= item <= 255 for item in value):
            return None
        return bytes(item & 0xFF for item in value)
    if isinstance(value, str):
        text = value.strip()
        if text.lower().startswith("gpu-"):
            text = text[4:]
        compact = text.replace("-", "")
        if len(compact) == 32:
            try:
                return bytes.fromhex(compact)
            except ValueError:
                return None
    return None


def _cuda_uuid_matches(nvml_uuid: str | None, cuda_uuid) -> bool:
    if not isinstance(nvml_uuid, str) or not nvml_uuid.strip():
        return False
    nvml_raw = _uuid_bytes(nvml_uuid)
    cuda_raw = _uuid_bytes(cuda_uuid)
    if nvml_raw is not None and cuda_raw is not None:
        return nvml_raw == cuda_raw
    if isinstance(cuda_uuid, str):
        return nvml_uuid.strip().lower() == cuda_uuid.strip().lower()
    return False


def _resolve_cuda_device(
    driver,
    checked,
    bus_id: str | None,
    *,
    index: int | None,
    uuid: str | None,
    single_cuda_device: bool | None,
):
    """Map one NVML device to its CUDA driver device handle without ordinal guessing."""
    if bus_id is not None:
        try:
            normalize_pci_bus_id(bus_id)
        except ValueError as error:
            raise CapacityError(f"cannot identify integrated GPU with invalid PCI bus ID {bus_id!r}") from error
        return checked(driver.cuDeviceGetByPCIBusId, bus_id.encode())

    uuid_getter = getattr(driver, "cuDeviceGetUuid_v2", None) or getattr(driver, "cuDeviceGetUuid", None)
    count_getter = getattr(driver, "cuDeviceGetCount", None)
    device_getter = getattr(driver, "cuDeviceGet", None)

    if uuid is not None and uuid_getter is not None and count_getter is not None and device_getter is not None:
        count = checked(count_getter)
        matches = []
        for ordinal in range(count):
            candidate = checked(device_getter, ordinal)
            candidate_uuid = checked(uuid_getter, candidate)
            if _cuda_uuid_matches(uuid, candidate_uuid):
                matches.append(candidate)
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise CapacityError(f"ambiguous CUDA device UUID match for GPU {uuid!r}")
        raise CapacityError(f"cannot identify GPU {uuid!r} in CUDA without a matching PCI bus ID or UUID")

    if device_getter is None:
        raise CapacityError("cannot identify integrated GPU without PCI bus ID or CUDA device lookup")
    if count_getter is not None:
        count = checked(count_getter)
        if count != 1:
            raise CapacityError(
                f"cannot safely map NVML index {index} across {count} CUDA devices without a PCI bus ID or CUDA UUID"
            )
    if single_cuda_device is False:
        raise CapacityError(
            f"cannot safely map NVML index {index} across multiple GPUs without a PCI bus ID or CUDA UUID"
        )
    if single_cuda_device is True:
        return checked(device_getter, 0)
    if index is not None:
        return checked(device_getter, index)
    raise CapacityError("cannot identify integrated GPU without PCI bus ID or device index")


def discover_gpus() -> tuple[Gpu, ...]:
    """Enumerate NVML devices and include the shared CUDA budget on Windows iGPUs."""
    try:
        from cuda.bindings import nvml

        nvml.init_v2()
    except Exception as error:  # noqa: BLE001 - Import and driver failures share one report.
        raise CapacityError(f"cannot enumerate GPUs through NVML: {error}") from error
    try:
        cuda_entries = []
        for index in range(nvml.device_get_count_v2()):
            handle = nvml.device_get_handle_by_index_v2(index)
            try:
                capability = tuple(nvml.device_get_cuda_compute_capability(handle))
            except nvml.NotSupportedError:
                # NVML also enumerates non-CUDA devices, including Windows NPUs.
                continue
            cuda_entries.append((index, handle, capability))

        single_cuda_device = len(cuda_entries) == 1
        gpus = []
        for index, handle, capability in cuda_entries:
            name = nvml.device_get_name(handle)
            uuid = nvml.device_get_uuid(handle)
            raw_bus_id, pci_bus_id = _nvml_pci_bus_id(nvml, handle)
            integrated = False
            try:
                memory = nvml.device_get_memory_info_v2(handle)
                total, free = memory.total, memory.free
                if os.name == "nt":
                    shared = _integrated_memory(
                        raw_bus_id,
                        required=False,
                        index=index,
                        uuid=uuid,
                        single_cuda_device=single_cuda_device,
                    )
                    if shared is not None:
                        total, free = shared
                        integrated = True
            except nvml.NotSupportedError:
                # Integrated GPUs (GB10, Jetson Orin) allocate from system memory and may not expose PCI info.
                total, free = _integrated_memory(
                    raw_bus_id,
                    index=index,
                    uuid=uuid,
                    single_cuda_device=single_cuda_device,
                )
                integrated = True
            gpus.append(Gpu(index, name, uuid, total, free, capability, integrated=integrated, pci_bus_id=pci_bus_id))
        return tuple(gpus)
    finally:
        nvml.shutdown()


def _integrated_memory(
    bus_id: str | None,
    *,
    required: bool = True,
    index: int | None = None,
    uuid: str | None = None,
    single_cuda_device: bool | None = None,
) -> tuple[int, int] | None:
    """Query shared DRAM on Linux or the dedicated-plus-shared CUDA budget on Windows."""
    from cuda.bindings import driver

    def checked(call, *arguments):
        status, *values = call(*arguments)
        if status != driver.CUresult.CUDA_SUCCESS:
            raise CapacityError(f"cannot query integrated GPU memory: {call.__name__}: {status}")
        return values[0] if len(values) == 1 else tuple(values) if values else None

    checked(driver.cuInit, 0)
    device = _resolve_cuda_device(
        driver,
        checked,
        bus_id,
        index=index,
        uuid=uuid,
        single_cuda_device=single_cuda_device,
    )
    if not checked(driver.cuDeviceGetAttribute, driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_INTEGRATED, device):
        if not required:
            return None
        label = bus_id if bus_id is not None else (uuid if uuid is not None else f"index {index}")
        raise CapacityError(f"GPU {label} does not report device memory and is not an integrated GPU")
    if os.name == "nt":
        context = checked(driver.cuDevicePrimaryCtxRetain, device)
        try:
            checked(driver.cuCtxPushCurrent, context)
            try:
                free, total = checked(driver.cuMemGetInfo)
                return total, free
            finally:
                checked(driver.cuCtxPopCurrent)
        finally:
            checked(driver.cuDevicePrimaryCtxRelease, device)
    total = checked(driver.cuDeviceTotalMem, device)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return total, min(total, int(line.split()[1]) * 1024)
    raise CapacityError("Linux MemAvailable is required to size integrated GPU memory")


def restrict_gpus(gpus: tuple[Gpu, ...], visible: str) -> tuple[Gpu, ...]:
    """Renumber GPUs as a caller's CUDA_VISIBLE_DEVICES value enumerates them.

    Integer entries are NVML indices and other entries are GPU UUID prefixes.
    """
    restricted = []
    for entry in filter(None, (value.strip() for value in visible.split(","))):
        if entry.isdecimal():
            matches = [gpu for gpu in gpus if gpu.index == int(entry)]
        else:
            matches = [gpu for gpu in gpus if gpu.uuid.startswith(entry)]
        if len(matches) != 1 or matches[0] in restricted:
            raise UsageError(f"CUDA_VISIBLE_DEVICES entry {entry!r} does not name one distinct GPU")
        restricted.append(matches[0])
    return tuple(replace(gpu, index=index) for index, gpu in enumerate(restricted))


def parse_gpus(text: str, *, flag: str = "--gpus") -> tuple[int, ...]:
    """Parse `0`, `0,1`, or `0-3` into distinct GPU indices."""
    indices = []
    for part in text.split(","):
        first, dash, last = part.strip().partition("-")
        if not first.isdecimal() or (dash and not last.isdecimal()):
            raise UsageError(f"{flag} expects indices such as 0, 0,1, or 0-3; got {text!r}")
        start = int(first)
        end = int(last) if dash else start
        if start > end:
            raise UsageError(f"{flag} expects distinct indices in increasing ranges; got {text!r}")
        indices.extend(range(start, end + 1))
    if not indices or len(set(indices)) != len(indices):
        raise UsageError(f"{flag} expects distinct indices in increasing ranges; got {text!r}")
    return tuple(indices)


def format_gpus(indices) -> str:
    indices = tuple(indices)
    if len(indices) > 1 and indices == tuple(range(indices[0], indices[-1] + 1)):
        return f"{indices[0]}-{indices[-1]}"
    return ",".join(map(str, indices))


@dataclass(frozen=True)
class Plan:
    """Per-rank memory demand and supply for one checkpoint on selected GPUs."""

    recipe: Recipe
    checkpoint: Checkpoint
    gpus: tuple[Gpu, ...]
    parameters: RecipeParameters
    cache_target: int
    cache_states: int
    pages: int
    weights_bytes: int
    graph_bytes: int
    hub_cache: Path | None = None
    tuning_gpus: tuple[Gpu, ...] = ()
    tuning_replica: TuningReplica | None = None
    benchmark_selection: BenchmarkSelection | None = None
    lcm_shards: int | None = None
    compile_gpus: tuple[Gpu, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if not isinstance(self.parameters, RecipeParameters):
            raise TypeError("Plan.parameters must be a RecipeParameters instance")
        _validate_checkpoint_context(self.recipe, self.checkpoint)
        if self.parameters.tensor_parallel != self.world_size:
            object.__setattr__(self, "parameters", replace(self.parameters, tensor_parallel=self.world_size))
        context = self.parameter_context
        self.parameters.validate(context)
        _validate_declared_context(self.recipe, self.checkpoint, self.declared_context)
        if self.benchmark_selection is not None:
            selection = self.benchmark_selection
            if not isinstance(selection, BenchmarkSelection):
                raise UsageError("benchmark selection requires explicit complete-round geometry")
            if self.world_size not in self.recipe.benchmark_world_sizes:
                raise UsageError(
                    f"benchmark graph preparation is not supported for {self.checkpoint.alias} on {self.world_size} GPUs"
                )
            if selection.speculation_study and not self.recipe.speculation_study:
                raise UsageError(
                    f"speculation studies require a recipe that declares speculation_study ({self.checkpoint.alias} does not)"
                )
            required_widths = (8,) if selection.speculation_study else selection.selected_verification_widths
            if not selection.prefill_chunk and (
                self.speculation is None or not set(required_widths) <= set(self.speculation.widths)
            ):
                raise UsageError("benchmark rounds require the selected speculative width")
            if selection.max_batch > self.concurrency:
                raise UsageError("benchmark batches exceed --max-concurrency")
            if not selection.prefill_chunk and selection.max_batch * selection.width > self.speculative_token_capacity:
                raise UsageError("benchmark rounds exceed the speculative token capacity")
            if selection.required_context > self.context:
                raise UsageError("benchmark workload and output allowance exceed the prepared context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk:
                raise UsageError("benchmark chunk must match --prefill-chunk-size")
            if self.prompt_logprobs or self.mixed_prefill:
                raise UsageError("benchmark graph preparation does not implement scored or mixed prefill")

    @property
    def world_size(self) -> int:
        return len(self.gpus)

    @property
    def parameter_context(self) -> ParameterContext:
        from ignition.preparation.core_snapshot import current_lcm_shards

        return ParameterContext(
            recipe=self.recipe,
            checkpoint=self.checkpoint,
            root=self.parameters,
            defaults=self.recipe.parameters,
            gpus=self.gpus,
            world_size=self.world_size,
            lcm_shards=self.lcm_shards if self.lcm_shards is not None else current_lcm_shards(),
        )

    @property
    def concurrency(self) -> int:
        return self.parameters.max_concurrency

    @property
    def prefill_chunk(self) -> int:
        return self.parameters.prefill_chunk

    @property
    def speculation(self) -> SpeculationParameters | None:
        return self.parameters.speculation

    @property
    def reserve_bytes(self) -> int:
        return self.parameters.reserve_bytes

    @property
    def compile_workers(self) -> int | None:
        return self.parameters.compile_workers

    @property
    def autotune_effort(self) -> str:
        return self.parameters.autotune_effort

    @property
    def lock_gpu_clocks(self) -> bool:
        return self.parameters.lock_gpu_clocks

    @property
    def roce_ring(self) -> bool:
        return self.parameters.roce_ring

    @property
    def roce_chain(self) -> bool:
        return self.parameters.roce_chain

    @property
    def prompt_logprobs(self) -> bool:
        return bool(self.parameters.prompt_logprobs and self.parameters.prompt_logprobs.enabled)

    @property
    def mixed_prefill(self) -> bool:
        return bool(self.parameters.mixed_prefill and self.parameters.mixed_prefill.enabled)

    @property
    def mixed_shapes(self):
        if self.parameters.mixed_prefill is None:
            return ()
        return self.parameters.mixed_prefill.shapes(self.concurrency, self.prefill_chunk, self.speculation)

    @property
    def language_model_only(self) -> bool:
        return bool(self.parameters.vision and self.parameters.vision.language_model_only)

    @property
    def image_concurrency(self) -> int:
        if self.parameters.vision is None:
            return 0
        return self.parameters.vision.effective_image_concurrency(self.concurrency)

    @property
    def max_images(self) -> int:
        return 0 if self.language_model_only else self.recipe.max_images

    @property
    def speculative_token_capacity(self) -> int:
        return 0 if self.speculation is None else self.speculation.effective_token_capacity(self.concurrency)

    @property
    def costs(self):
        base = self.recipe.costs(self.world_size, self.speculation, self.checkpoint)
        return self.parameters.adjust_rank_costs(base, self.parameter_context)

    @property
    def live_rows(self) -> int:
        return self.recipe.live_rows(self.concurrency, self.speculation)

    @property
    def live_bytes(self) -> int:
        return self.live_rows * self.costs.state_row_bytes

    @property
    def fixed_bytes(self) -> int:
        return self.weights_bytes + self.graph_bytes + self.live_bytes

    @property
    def demand_pages(self) -> int:
        return 0 if self.page_tokens == 0 else self.concurrency * (self.declared_context // self.page_tokens)

    @property
    def page_tokens(self) -> int:
        return self.parameters.adjust_page_tokens(self.recipe.page_tokens, self.parameter_context)

    @property
    def minimum_pages(self) -> int:
        return 0 if self.page_tokens == 0 else self.concurrency * (MINIMUM_REQUEST_TOKENS // self.page_tokens)

    @property
    def free_bytes(self) -> int:
        return min(gpu.free_bytes for gpu in self.gpus)

    @property
    def headroom_bytes(self) -> int:
        chunk_extra = (
            0
            if self.page_tokens == 0
            else max(0, self.prefill_chunk - HEADROOM_CHUNK_TOKENS) * HEADROOM_CHUNK_TOKEN_BYTES
        )
        base = base_headroom_bytes(self.gpus) + chunk_extra
        return self.parameters.adjust_headroom_bytes(base, self.parameter_context)

    @property
    def supply_bytes(self) -> int:
        return self.free_bytes - self.headroom_bytes - self.reserve_bytes

    @property
    def page_bytes(self) -> int:
        return self.pages * self.costs.page_bytes

    @property
    def tokens(self) -> int:
        return self.pages * self.page_tokens

    @property
    def declared_context(self) -> int:
        """The longest sequence the checkpoint and resolved parameters serve, before page limits."""
        return self.parameters.adjust_context(self.recipe.base_context(self.checkpoint), self.parameter_context)

    @property
    def context(self) -> int:
        """The longest sequence one request may reach."""
        return self.declared_context if self.page_tokens == 0 else min(self.declared_context, self.tokens)

    @property
    def guaranteed_tokens(self) -> int:
        """Tokens every request can hold while all admitted requests are active."""
        if self.page_tokens == 0:
            return self.declared_context
        return min(self.declared_context, self.pages // self.concurrency * self.page_tokens)

    @property
    def snapshots(self) -> int:
        return self.cache_states

    @property
    def fits(self) -> bool:
        return (self.pages >= self.minimum_pages
                and self.fixed_bytes + self.page_bytes <= self.supply_bytes)

    def to_dict(self) -> dict:
        param_dict = self.parameters.to_dict(self.parameter_context)
        return {
            "alias": self.checkpoint.alias,
            "repository": self.checkpoint.repository,
            "revision": self.checkpoint.revision,
            "architecture": self.checkpoint.architecture,
            "gpus": [
                {"index": gpu.index, "name": gpu.name, "uuid": gpu.uuid,
                 "free_bytes": gpu.free_bytes, "total_bytes": gpu.total_bytes}
                for gpu in self.gpus
            ],
            "tensor_parallel": self.world_size,
            **param_dict,
            "tuning_gpus": [gpu.index for gpu in self.tuning_gpus],
            "compile_gpus": [gpu.index for gpu in self.compile_gpus],
            "benchmark_selection": None if self.benchmark_selection is None else self.benchmark_selection.to_dict(),
            "context": self.context,
            "checkpoint_context": self.declared_context,
            "weights_bytes": self.weights_bytes,
            "mapped_host_bytes": self.checkpoint.mapped_host_bytes,
            "graph_bytes": self.graph_bytes,
            "mixed_shapes": self.mixed_shapes,
            "live_bytes": self.live_bytes,
            "prefix_cache_states": self.cache_states,
            "prefix_cache_target": self.cache_target,
            "snapshot_virtual_bytes": self.snapshots * self.costs.state_row_bytes,
            "snapshots": self.snapshots,
            "pages": self.pages,
            "demand_pages": self.demand_pages,
            "page_tokens": self.page_tokens,
            "page_bytes": self.page_bytes,
            "tokens": self.tokens,
            "guaranteed_tokens": self.guaranteed_tokens,
            "free_bytes": self.free_bytes,
            "headroom_bytes": self.headroom_bytes,
            "reserve_bytes": self.reserve_bytes,
            "supply_bytes": self.supply_bytes,
        }


def _validate_declared_context(recipe: Recipe, checkpoint: Checkpoint, declared: int) -> None:
    if recipe.page_tokens == 0:
        if type(declared) is not int or not 1 <= declared < 2**31:
            raise UsageError(
                f"{checkpoint.alias} declared context ({declared!r}) must be a positive int32"
            )
        return
    if type(declared) is not int or not 64 <= declared < 2**31 or declared % 64:
        raise UsageError(
            f"{checkpoint.alias} declared context ({declared!r}) must be a 64-aligned positive int32"
        )
    if declared % recipe.page_tokens:
        raise UsageError(
            f"{checkpoint.alias} context ({declared:,}) must be a multiple of"
            f" the recipe page size ({recipe.page_tokens})"
        )


def _validate_checkpoint_context(recipe: Recipe, checkpoint: Checkpoint) -> None:
    if checkpoint.context is not None:
        _validate_declared_context(recipe, checkpoint, checkpoint.context)


def _normalize_parameters(recipe: Recipe, parameters: RecipeParameters | None,
                          reserve_bytes: int | None) -> RecipeParameters:
    params = recipe.parameters if parameters is None else parameters
    if reserve_bytes is not None:
        params = replace(params, reserve_bytes=reserve_bytes)
    if (params.speculation is not None and params.speculation.packed_verification
            and params.speculation.draft_tokens > 0
            and params.speculation.graph_budget is None
            and recipe.parameters.speculation is not None):
        params = replace(
            params,
            speculation=replace(params.speculation, graph_budget=recipe.parameters.speculation.graph_budget),
        )
    return params


def fit(recipe: Recipe, checkpoint: Checkpoint, gpus: tuple[Gpu, ...], *,
        parameters: RecipeParameters | None = None,
        reserve_bytes: int | None = None,
        cache_states: int | None = None,
        explicit_flags: frozenset[str] = frozenset(),
        lcm_shards: int | None = None) -> Plan:
    """Size pages and the prefix cache to the supply; the result may not fit.

    Weights come from the checkpoint's stored tensors and graphs and scratch from
    the recipe's estimate, adjusted through `parameters` hooks.
    """
    from ignition.preparation.core_snapshot import current_lcm_shards

    params = _normalize_parameters(recipe, parameters, reserve_bytes)
    _validate_checkpoint_context(recipe, checkpoint)
    params = replace(params, tensor_parallel=len(gpus))
    effective_lcm_shards = current_lcm_shards() if lcm_shards is None else lcm_shards
    context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        gpus=gpus,
        world_size=len(gpus),
        lcm_shards=effective_lcm_shards,
        explicit_flags=explicit_flags,
    )
    params.validate(context)
    base_costs = recipe.costs(len(gpus), params.speculation, checkpoint)
    costs = params.adjust_rank_costs(base_costs, context)
    weights = recipe.weights_bytes(checkpoint, len(gpus), params)
    plan = Plan(
        recipe=recipe,
        checkpoint=checkpoint,
        gpus=gpus,
        parameters=params,
        cache_target=0,
        cache_states=0,
        pages=0,
        weights_bytes=weights,
        graph_bytes=costs.graph_bytes,
        lcm_shards=effective_lcm_shards,
    )
    available = plan.supply_bytes - plan.fixed_bytes
    if plan.page_tokens == 0 or costs.page_bytes == 0:
        if plan.page_tokens != 0 or costs.page_bytes != 0:
            raise UsageError(
                f"{recipe.name} must declare both page_tokens and page_bytes as zero or both positive"
            )
        target = 0 if cache_states is None else cache_states
        pages = 0
    else:
        row_limit = CACHE_STATES_PER_REQUEST * plan.concurrency
        if costs.state_row_bytes > 0:
            row_limit = min(row_limit, max(1, available // costs.state_row_bytes))
        target = row_limit if cache_states is None else cache_states
        pages = max(available // costs.page_bytes, plan.minimum_pages)
    return replace(
        plan,
        cache_target=target,
        cache_states=target,
        pages=pages,
    )


def _gib(value: int) -> str:
    return f"{value / _GIB:.1f}"


def _per_gpu(plan: Plan) -> str:
    return " per GPU" if plan.world_size > 1 else ""


def _shortfall(plan: Plan, options: list[str], scope: str) -> CapacityError:
    need = plan.fixed_bytes + plan.page_bytes
    page_line = (
        f"= {_gib(need)} GiB{_per_gpu(plan)};"
        if plan.page_tokens == 0
        else (
            f"+ {_gib(plan.page_bytes)} GiB minimum pages ({plan.concurrency} × {MINIMUM_REQUEST_TOKENS:,} tokens)"
            f" = {_gib(need)} GiB{_per_gpu(plan)};"
        )
    )
    lines = [
        f"needs {_gib(plan.weights_bytes)} GiB weights + {_gib(plan.graph_bytes)} GiB graphs"
        f" + {_gib(plan.live_bytes)} GiB live state",
        page_line,
        f"has {_gib(plan.free_bytes)} GiB free − {_gib(plan.headroom_bytes)} GiB headroom"
        f" − {_gib(plan.reserve_bytes)} GiB reserve = {_gib(plan.supply_bytes)} GiB.",
        f"Options: {', or '.join(options)}." if options
        else f"No setting makes {plan.checkpoint.alias} fit on {scope}.",
    ]
    return CapacityError("\n".join(lines))


def host_shape_error(roce_ring: bool, roce_chain: bool, hosts: int | None) -> str | None:
    """Why a ring or chain cannot be formed over ``hosts`` ranks on separate hosts, or None when it can.

    A ring or a chain needs 2 to 16 ranks in rank order on separate hosts; the two shapes exclude each
    other. ``hosts`` is the rank count, or None when ranks share one host."""
    if roce_ring and roce_chain:
        return "--roce-ring and --roce-chain exclude each other"
    if not (roce_ring or roce_chain):
        return None
    flag = "--roce-ring" if roce_ring else "--roce-chain"
    if hosts is None or not 2 <= hosts <= 16:
        return f"{flag} requires at least two hosts in rank order, at most 16, each rank on its own host"
    return None


def plan(recipe: Recipe, checkpoint: Checkpoint, gpus: tuple[Gpu, ...], *,
         selected: tuple[int, ...] | None = None,
         parameters: RecipeParameters | None = None,
         reserve_bytes: int | None = None,
         cache_states: int | None = None,
         explicit_flags: frozenset[str] = frozenset(),
         lcm_shards: int | None = None) -> Plan:
    """Select GPUs and size the plan, or raise a capacity error that lists working settings.

    Without `selected`, the plan uses the smallest supported tensor-parallel size
    for which enough GPUs fit, taking the first such GPUs in index order.
    """
    from ignition.preparation.core_snapshot import current_lcm_shards

    params = _normalize_parameters(recipe, parameters, reserve_bytes)
    _validate_checkpoint_context(recipe, checkpoint)
    effective_lcm_shards = current_lcm_shards() if lcm_shards is None else lcm_shards
    pre_context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        lcm_shards=effective_lcm_shards,
        explicit_flags=explicit_flags,
    )
    params.validate(pre_context)

    world_sizes = recipe.checkpoint_tensor_parallel(checkpoint)
    capabilities = preparation_capabilities(recipe)
    architectures = (SUPPORTED_ARCHITECTURES if capabilities == SUPPORTED_CAPABILITIES else
                     ", ".join(f"SM{major}{minor}" for major, minor in capabilities))
    supported = tuple(gpu for gpu in gpus if gpu.capability in capabilities)
    chosen = None
    if selected is not None:
        if any(index >= len(gpus) for index in selected):
            raise UsageError(f"--gpus {format_gpus(selected)} names a GPU this host does not have;"
                             f" it has {len(gpus)}")
        chosen = tuple(gpus[index] for index in selected)
        for gpu in chosen:
            if gpu.capability not in capabilities:
                raise CapacityError(f"GPU {gpu.index} ({gpu.name}) is not an {architectures} device")
    filter_gpus = chosen if chosen is not None else supported
    plan_sizes = params.filter_world_sizes(world_sizes, replace(pre_context, gpus=filter_gpus))
    if not plan_sizes:
        raise UsageError(f"no supported tensor-parallel size remains for {checkpoint.alias} with the selected parameters")
    sizes = " or ".join(map(str, plan_sizes))
    if chosen is not None:
        if len(chosen) not in plan_sizes:
            # Let parameter validation surface explicit UsageErrors (such as TP restrictions)
            # before falling back to a generic capacity/GPU-count error.
            params.validate(replace(pre_context, gpus=chosen, world_size=len(chosen)))
            size = min(plan_sizes, key=lambda size: (size < len(chosen), size))
            first = max(0, min(selected[0], len(gpus) - size))
            example = format_gpus(range(first, first + size))
            raise CapacityError(f"{checkpoint.alias} needs {sizes} GPUs; {len(chosen)} selected; use --gpus {example}")
    elif len(supported) < plan_sizes[0]:
        raise CapacityError(f"{checkpoint.alias} needs {sizes} {architectures} GPUs; this host has {len(supported)}")

    def fitted(group: tuple[Gpu, ...], candidate_params: RecipeParameters = params, *,
               flags: frozenset[str] = explicit_flags) -> Plan:
        return fit(
            recipe, checkpoint, group, parameters=candidate_params, cache_states=cache_states,
            explicit_flags=flags, lcm_shards=effective_lcm_shards,
        )

    def automatic(world_size: int, candidate_params: RecipeParameters = params, *,
                  flags: frozenset[str] = explicit_flags) -> Plan:
        """Plan the first GPUs that each fit, else the GPUs with the most free memory."""
        fitting = [gpu for gpu in supported if fitted((gpu,) * world_size, candidate_params, flags=flags).fits]
        if len(fitting) < world_size:
            fitting = sorted(sorted(supported, key=lambda gpu: -gpu.free_bytes)[:world_size],
                             key=lambda gpu: gpu.index)
        return fitted(tuple(fitting[:world_size]), candidate_params, flags=flags)

    def candidates(candidate_params: RecipeParameters = params, *, flags: frozenset[str] = explicit_flags) -> list[Plan]:
        if chosen is not None:
            return [fitted(chosen, candidate_params, flags=flags)]
        candidate_sizes = candidate_params.filter_world_sizes(
            world_sizes, replace(pre_context, root=candidate_params, gpus=filter_gpus)
        )
        return [automatic(size, candidate_params, flags=flags) for size in candidate_sizes if size <= len(supported)]

    def attempt(candidate_params: RecipeParameters = params, *, flags: frozenset[str] = frozenset()) -> Plan | None:
        return next((candidate for candidate in candidates(candidate_params, flags=flags) if candidate.fits), None)

    result = attempt(params, flags=explicit_flags)
    if result is not None:
        if result.page_tokens > 0 and params.prefill_chunk > result.context:
            raise UsageError(f"--prefill-chunk-size {params.prefill_chunk:,} exceeds the {result.context:,}-token context"
                             " this plan allows")
        return result

    closest = min(candidates(params, flags=explicit_flags), key=lambda candidate: (
        candidate.fixed_bytes + candidate.page_bytes - candidate.supply_bytes))
    options: list[str] = []
    if params.reserve_bytes > 0:
        for reserve in range((params.reserve_bytes - 1) // _GIB, -1, -1):
            if attempt(replace(params, reserve_bytes=reserve * _GIB)) is not None:
                options.append(f'[memory] reserve = "{reserve}G"' if reserve else '[memory] reserve = "0"')
                break
    relief_context = ParameterContext(
        recipe=recipe,
        checkpoint=checkpoint,
        root=params,
        defaults=recipe.parameters,
        gpus=closest.gpus,
        world_size=closest.world_size,
        lcm_shards=effective_lcm_shards,
        explicit_flags=explicit_flags,
    )
    options.extend(params.capacity_relief_options(attempt, relief_context))
    if chosen is not None:
        for size in plan_sizes:
            if len(chosen) < size <= len(supported) and (larger := automatic(size)).fits:
                options.append(f"--gpus {format_gpus(gpu.index for gpu in larger.gpus)}")
                break
    scope = "this host" if chosen is None else f"GPU {format_gpus(gpu.index for gpu in chosen)}"
    raise _shortfall(closest, options, scope)
