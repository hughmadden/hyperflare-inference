# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""A small fixed scheduler and the graph inputs it packs, mirroring Helios for paged text models.

This is the CPU half of Ignition's diagnostic direct execution. It owns request
slots, state rows, KV pages and an exact-prompt prefix cache, chooses each step,
packs that step's uploads from the prepared semantic input bindings, and
interprets the completion records the graph writes. It replicates only what
reproducing model-level faults needs:

- FIFO admission into free slots. Each request reserves every page its prompt,
  output limit and widest verification round can reach, plus the draft page.
- Initialization, or restoration of a cached checkpoint whose consumed prefix
  is exactly the prompt, batched across the requests admitted together, then
  resume sampling after a restore.
- One prefill chunk per step, padded to the smallest prepared capacity.
- Decode rounds chosen as Helios chooses them (`policy.py`): every prepared
  batch capacity and verification width competes, carrying its highest-valued
  decoding requests, and the graph with the best expected value per graph time
  wins, from each request's observed acceptance, Helios's service prices and
  output ages, and Helios's expiring estimates of each graph's time. Decode
  rounds and prefill chunks alternate while both have work.
- A snapshot at the prompt endpoint of every prompt not yet cached, published as
  a checkpoint that later identical prompts restore, sharing its complete pages.

Partial-prefix reuse, terminal checkpoints, grammar masks, copied proposals and
pipelined submission are not reproduced: each step completes before the next.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, deque
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from ignition.components.capacity import completion_token_capacity
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.contract import wire_fp32

from .policy import Accounting, Policy

INACTIVE, RUNNING, FINISHED, ERROR = 0, 1, 2, 3
_MAINTENANCE = ("init", "restore", "snapshot")
_TEXT_FORWARD_KINDS = ("prefill", "terminal_prefill", "scored_prefill", "resume", "decode", "speculative", "mixed")


def _row_contiguous(tensor):
    """Whether a buffer's rows are densely packed; None when the buffer does not report its layout."""
    flags = getattr(tensor, "flags", None)
    if hasattr(flags, "c_contiguous"):
        return bool(flags.c_contiguous)
    contiguous = getattr(tensor, "is_contiguous", None)
    return bool(contiguous()) if callable(contiguous) else None


def _core_parameter_rows(shape):
    """Rows in a width-one buffer shape, or -1 without a row dimension or with a wider trailing one."""
    if len(shape) < 1 or any(extent != 1 for extent in shape[1:]):
        return -1
    return shape[0]


class AdmissionError(ValueError):
    """A request the prepared capacities cannot serve."""


class CompletionError(RuntimeError):
    """A completion record that contradicts the submitted step; execution state is no longer trusted."""


@dataclass(frozen=True)
class Layout:
    """Prepared capacities and state geometry the scheduler packs against."""

    capacity: int
    max_active: int
    context: int
    page_tokens: int
    table_width: int
    pages: int
    snapshots: int
    prefill_chunk: int
    vocabulary: int
    eos: tuple[int, ...]
    graphs: MappingProxyType
    bindings: dict
    buffer_specs: dict
    page_views: dict
    widths: tuple[int, ...] = ()
    fixed_width: int | None = None
    state_rows_per_request: int | None = None
    draft_pages: int = 0
    record_fields: int = 24
    confidence_widths: dict = field(default_factory=dict)
    completion_cursors: dict = field(default_factory=dict)
    # Buffer name to whether its rows are densely packed (True, False, or None when unreported).
    buffer_contiguity: dict = field(default_factory=dict, kw_only=True)
    core_parameters: tuple[dict, ...] = field(default=(), kw_only=True)

    def __post_init__(self):
        if not 1 <= self.max_active <= self.capacity or self.pages <= 0 or self.page_tokens <= 0:
            raise ValueError("direct execution requires positive pages and slots within request capacity")
        if type(self.record_fields) is not int or self.record_fields <= 16:
            raise ValueError("completions require a positive token-vector capacity")
        completion_token_capacity(self.record_fields - 16)
        if (self.max_width > self.completion_token_capacity
                or any(key[0] == "speculative" and key[2] > self.completion_token_capacity for key in self.graphs)):
            raise ValueError("verification width exceeds completion token capacity")
        object.__setattr__(self, "graphs", MappingProxyType(dict(self.graphs)))
        parameters = tuple(dict(parameter) for parameter in self.core_parameters)
        names = [parameter.get("name") for parameter in parameters]
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("direct execution requires distinct named core parameters")
        for parameter in parameters:
            try:
                default = wire_fp32(parameter.get("default_value"))
            except ValueError:
                raise ValueError("core parameter defaults must be finite FP32 values") from None
            range_ = parameter.get("range")
            if range_ is None:
                normalized_range = None
            elif not isinstance(range_, dict) or set(range_) != {"min", "max"}:
                raise ValueError("core parameter ranges must be finite and contain their default")
            else:
                try:
                    minimum, maximum = wire_fp32(range_["min"]), wire_fp32(range_["max"])
                except ValueError:
                    raise ValueError("core parameter ranges must be finite and contain their default") from None
                if minimum > maximum or not minimum <= default <= maximum:
                    raise ValueError("core parameter ranges must be finite and contain their default")
                normalized_range = {"min": minimum, "max": maximum}
            parameter["default_value"] = default
            parameter["range"] = normalized_range
        graph_kinds = {name: key[0] for key, name in self.graphs.items()}
        name_set = set(names)
        saw_text_forward = False
        for graph_name, graph_bindings in self.bindings.items():
            kind = graph_kinds.get(graph_name)
            text_forward = kind in _TEXT_FORWARD_KINDS
            if text_forward:
                saw_text_forward = True
            bound = set()
            for binding in graph_bindings:
                if binding["source"] != wire.CORE_PARAMETER:
                    if binding.get("parameter", ""):
                        raise ValueError("only core-parameter bindings may name a parameter")
                    continue
                if not text_forward:
                    raise ValueError("core-parameter bindings belong only to text forward graphs")
                if (binding.get("parameter") not in name_set
                        or binding["indexing"] not in (wire.SUBMISSION_ROW, wire.REQUEST_ROW, wire.ACTIVE_ROW)
                        or binding.get("value_offset", 0) != 0 or binding.get("padding", 0) != 0
                        or binding.get("tensor", "")
                        or binding["buffer"] not in self.buffer_specs
                        or self.buffer_specs[binding["buffer"]][0] != np.dtype("float32")
                        or _core_parameter_rows(self.buffer_specs[binding["buffer"]][1]) < self.capacity
                        or self.buffer_contiguity.get(binding["buffer"]) is not True):
                    raise ValueError("direct core-parameter bindings require one named FP32 value per request row")
                bound.add(binding["parameter"])
            if text_forward and bound != name_set:
                raise ValueError("every selected text forward graph must bind every declared core parameter")
        if name_set and not saw_text_forward:
            raise ValueError("declared core parameters require at least one selected text forward graph")
        object.__setattr__(self, "core_parameters", parameters)

    @classmethod
    def of(cls, model):
        """Read a prepared model's serving configuration and graph catalog."""
        config, buffers = model.server_config, model.buffers
        speculative = any(signature.kind == "speculative" or signature.speculation_enabled is True
                          for signature in model.signatures.values())
        graphs = {}
        for name, signature in model.signatures.items():
            if (signature.kind in ("init", "restore", "snapshot", "prefill", "terminal_prefill", "decode", "resume", "speculative")
                    and signature.speculation_enabled in (None, speculative)):
                key = (signature.kind, signature.batch_capacity, signature.token_capacity)
                if signature.kind == "speculative":
                    key += (signature.packed_token_capacity, signature.draft_tokens)
                elif signature.kind in ("prefill", "terminal_prefill") and signature.batch_capacity >= 2:
                    key += (signature.packed_token_capacity,)
                graphs[key] = name
        return cls(capacity=buffers["row_slot_ids"].numel(), max_active=model.max_active,
                   context=config["max_sequence_tokens"], page_tokens=config["model_contract"]["cache"]["page_tokens"],
                   table_width=buffers["page_tables"].shape[1], pages=config["pages"],
                   snapshots=config["snapshots"], prefill_chunk=config["prefill_chunk_size"],
                   vocabulary=config["model_contract"]["vocabulary"],
                   eos=tuple(config["frontend"]["eos_token_ids"]), graphs=graphs,
                   widths=tuple(config.get("speculative_widths") or sorted({s.token_capacity
                       for s in model.signatures.values() if s.kind in ("speculative",)})) if speculative else (),
                   fixed_width=config.get("speculative_fixed_width") if speculative else None,
                   bindings={g["graph"]: g["inputs"] for g in config["model_contract"]["graphs"] if g["graph"] in graphs.values()},
                   buffer_specs={name: (np.dtype(str(tensor.dtype).removeprefix("torch.")), tuple(tensor.shape))
                       for name, tensor in buffers.items() if name in {b["buffer"] for g in config["model_contract"]["graphs"] if g["graph"] in graphs.values() for b in g["inputs"]}},
                   buffer_contiguity={binding["buffer"]: _row_contiguous(buffers[binding["buffer"]])
                       for g in config["model_contract"]["graphs"] if g["graph"] in graphs.values()
                       for binding in g["inputs"]
                       if binding["source"] == wire.CORE_PARAMETER and binding["buffer"] in buffers},
                   core_parameters=tuple(config["model_contract"].get("core_parameters", ())),
                   page_views={v["buffer"]: v["page_offset"] for v in config["model_contract"]["cache"]["page_tables"]},
                   state_rows_per_request=max(g["state_rows_per_request"] for g in config["model_contract"]["graphs"] if g["graph"] in graphs.values()),
                   draft_pages=max((v["page_offset"] for v in config["model_contract"]["cache"]["page_tables"]), default=0),
                   record_fields=buffers["completion_records"].shape[-1],
                   confidence_widths={name: signature.confidence_width for name, signature in model.signatures.items()
                                      if signature.confidence_width},
                   completion_cursors={g["graph"]: None if g["draft_cursor"] is None else g["draft_cursor"]["lag_tokens"]
                       for g in config["model_contract"]["graphs"] if "draft_cursor" in g and g["graph"] in graphs.values()})

    def resolve_core_parameters(self, requested):
        if not isinstance(requested, (dict, MappingProxyType)):
            raise AdmissionError("core_parameters must be a JSON object")
        names = {parameter["name"] for parameter in self.core_parameters}
        unknown = set(requested) - names
        if unknown:
            raise AdmissionError(
                "core_parameters contains unknown parameters: " + ", ".join(sorted(unknown)))
        resolved = {}
        for parameter in self.core_parameters:
            name = parameter["name"]
            if name in requested:
                try:
                    narrowed = wire_fp32(requested[name])
                except ValueError as exc:
                    raise AdmissionError(f"core_parameters.{name} must be a finite FP32 number") from exc
            else:
                narrowed = parameter["default_value"]
            range_ = parameter.get("range")
            if range_ is not None:
                narrowed = min(max(narrowed, range_["min"]), range_["max"])
            resolved[name] = 0.0 if narrowed == 0.0 else narrowed
        return resolved

    def core_parameter_identity(self, core_parameters):
        return tuple(
            (parameter["name"], int(np.float32(core_parameters[parameter["name"]]).view(np.uint32)))
            for parameter in self.core_parameters
        )

    @property
    def completion_token_capacity(self):
        return self.record_fields - 16

    @property
    def speculative(self):
        return bool(self.widths)

    @property
    def max_width(self):
        return max(self.widths, default=1)

    @property
    def execution_width(self):
        """Helios's widest loaded verification width, which numbers each slot's state-row columns."""
        if not self.widths:
            return 1
        return self.fixed_width or self.max_width

    @property
    def execution_rows(self):
        return self.state_rows_per_request or self.execution_width

    def state_row(self, slot):
        return 1 + slot * self.execution_rows

    def snapshot_row(self, snapshot):
        return 1 + self.max_active * self.execution_rows + snapshot

    def capacities(self, kind, *, width=None):
        """Prepared capacities of one graph kind: token capacities for prefill, batch capacities otherwise."""
        if kind in ("prefill", "terminal_prefill"):
            return sorted({key[2] for key in self.graphs if len(key) == 3 and key[0] == kind and key[1] == 1})
        return sorted({key[1] for key in self.graphs
                       if len(key) == 3 and key[0] == kind and (width is None or key[2] == width)})

    @property
    def terminal_prefill_window(self):
        terminal = set(self.capacities("terminal_prefill"))
        if not terminal:
            return 0
        return max((capacity for capacity in self.capacities("prefill") if capacity not in terminal), default=0)

    def prefill_kind(self, consumed, tokens, prompt_length):
        """Select `terminal_prefill` for the terminal chunk (or penultimate SWA tail) when available."""
        terminal = set(self.capacities("terminal_prefill"))
        if not terminal:
            return "prefill"
        capacity = next((c for c in self.capacities("prefill") if c >= tokens), None)
        if capacity is None or capacity not in terminal:
            return "prefill"
        end = consumed + tokens
        window = self.terminal_prefill_window
        if end >= prompt_length or (window > 0 and prompt_length - end <= window):
            return "terminal_prefill"
        return "prefill"

    @property
    def packed_shapes(self):
        return tuple(key for key in self.graphs if len(key) == 5)

    def graph(self, kind, size, width=1):
        """Name and capacities of the smallest prepared graph holding `size` rows, or prefill tokens."""
        is_prefill = kind in ("prefill", "terminal_prefill")
        for capacity in self.capacities(kind, width=None if is_prefill else width):
            if capacity >= size:
                key = (kind, 1, capacity) if is_prefill else (kind, capacity, width)
                return self.graphs[key], key[1], key[2]
        raise AdmissionError(f"no prepared {kind} graph holds {size}" + (f" at width {width}" if width > 1 else ""))


@dataclass(frozen=True)
class SamplingParameters:
    seed: int = 0
    temperature: float = 1.
    top_p: float = 1.
    min_p: float = 0.
    repetition_penalty: float = 1.
    presence_penalty: float = 0.
    frequency_penalty: float = 0.
    top_k: int = -1

    def __post_init__(self):
        values = (self.temperature, self.top_p, self.min_p, self.repetition_penalty,
                  self.presence_penalty, self.frequency_penalty)
        if any(not math.isfinite(value) for value in values):
            raise AdmissionError("sampling parameters must be finite")
        if (math.copysign(1.0, self.temperature) < 0
                or 0 < self.temperature < float.fromhex("0x1p-126")):
            raise AdmissionError("temperature must be zero or a positive normal FP32 value")
        if not 0 < self.top_p <= 1 or not 0 <= self.min_p <= 1 or self.repetition_penalty <= 0:
            raise AdmissionError("require 0 < top_p <= 1, 0 <= min_p <= 1 and repetition_penalty > 0")
        if type(self.seed) is not int or not 0 <= self.seed < 1 << 64 or type(self.top_k) is not int:
            raise AdmissionError("seed must be a uint64 and top_k an integer")

    def values(self):
        """The six FP32 admission parameters, in Helios's order."""
        return (self.temperature, self.top_p, self.min_p, self.repetition_penalty,
                self.presence_penalty, self.frequency_penalty)


class Acceptance:
    """Helios's per-request acceptance of each draft depth: a 0.5 prior worth two observations."""

    MEMORY = 128.

    def __init__(self, token_capacity=0):
        self.depths = [[.5, 2.] for _ in range(completion_token_capacity(token_capacity) - 1)]
        self.native_confidence = False

    def confidence(self, values):
        self.depths[:len(values)] = [[float(p), 2.] for p in values]
        self.native_confidence = True

    def observe(self, offered, accepted, rejected):
        if offered == 0 or self.native_confidence:
            return
        for depth in range(accepted):
            self._observe(depth, True)
        if rejected and accepted < offered:
            self._observe(accepted, False)

    def _observe(self, depth, accepted):
        entry = self.depths[depth]
        entry[1] = min(entry[1] + 1., self.MEMORY)
        entry[0] += (float(accepted) - entry[0]) / entry[1]

    def expected(self, width):
        """Expected tokens one round of `width` emits: the pending token, then each accepted draft."""
        chain, total = 1., float(width != 0)
        for probability, _ in self.depths[:min(max(width - 1, 0), len(self.depths))]:
            chain *= probability
            total += chain
        return total

    def expectations(self, maximum):
        """`expected(width)` for every width through `maximum`, computed in one pass."""
        chain, total, values = 1., 1., [0., 1.]
        for probability, _ in self.depths[:min(max(maximum - 1, 0), len(self.depths))]:
            chain *= probability
            total += chain
            values.append(total)
        return values


@dataclass
class Checkpoint:
    """An immutable snapshot row holding exact prompt and core-parameter identity."""

    tokens: tuple
    snapshot: int
    pages: tuple[int, ...]
    pins: int = 0
    used: int = 0
    core_parameter_identity: tuple = ()

    @property
    def consumed(self):
        return len(self.tokens)

    # Without declared core parameters the key is the tokens alone; with them it
    # is (core-parameter identity, tokens). The two shapes never compare equal.
    @property
    def cache_key(self):
        return (
            self.tokens
            if not self.core_parameter_identity
            else (self.core_parameter_identity, self.tokens)
        )


class Request:
    def __init__(self, ident, prompt, max_new_tokens, sampling, *, ignore_eos=False,
                 core_parameters=None):
        self.ident, self.prompt = ident, list(prompt)
        self.max_new_tokens, self.sampling, self.ignore_eos = max_new_tokens, sampling, ignore_eos
        if core_parameters is not None and not isinstance(core_parameters, dict):
            raise AdmissionError("core_parameters must be a JSON object")
        self._core_parameters = {} if core_parameters is None else core_parameters.copy()
        self.slot = self.prefix = self.capture = self.error = self.finish_reason = None
        self.generation = self.consumed = self.reused = self.shared = self.rounds = 0
        self.pages, self.generated = [], []
        self.phase = "queued"
        self.finished_early = False
        self.acceptance = Acceptance()
        self.accounting = Accounting()
        # Sequence of the last step that carried the request; Helios's `last_use` fence.
        self.last_use = 0

    @property
    def core_parameters(self):
        return self._core_parameters

    def __deepcopy__(self, memo):
        from copy import deepcopy

        copied = object.__new__(type(self))
        memo[id(self)] = copied
        for key, value in self.__dict__.items():
            if isinstance(value, MappingProxyType):
                setattr(copied, key, MappingProxyType(deepcopy(dict(value), memo)))
            else:
                setattr(copied, key, deepcopy(value, memo))
        return copied

    @property
    def pending_token(self):
        return (self.prompt + self.generated)[self.consumed]

    @property
    def done(self):
        return self.phase == "done"


@dataclass(frozen=True)
class Lane:
    request: Request
    start: int
    tokens: int


@dataclass
class Step:
    kind: str
    graph: str
    batch: int
    width: int
    lanes: list
    sequence: int
    participants: object = None
    packed_tokens: int = 0
    draft_tokens: int = 0

    @property
    def shape(self):
        key = (self.kind, self.batch, self.width)
        return key + (self.packed_tokens, self.draft_tokens) if self.packed_tokens else key

    @property
    def frame(self):
        return self.sequence % 2


class PagePool:
    """Reference-counted KV pages; the smallest free page IDs go first, as in Helios."""

    def __init__(self, count):
        self.free = list(range(count))
        self.references = [0] * count

    @property
    def available(self):
        return len(self.free)

    def take(self, count):
        if count > len(self.free):
            raise AdmissionError("KV pages are exhausted")
        pages = [heapq.heappop(self.free) for _ in range(count)]
        for page in pages:
            self.references[page] = 1
        return pages

    def retain(self, pages):
        for page in pages:
            if self.references[page] <= 0:
                raise RuntimeError("retaining a free KV page")
            self.references[page] += 1

    def release(self, pages):
        for page in pages:
            if self.references[page] <= 0:
                raise RuntimeError("releasing a free KV page")
            self.references[page] -= 1
            if self.references[page] == 0:
                heapq.heappush(self.free, page)


class Scheduler:
    def __init__(self, layout, *, prefix_cache=True):
        self.layout = layout
        self.prefix_cache = prefix_cache and layout.snapshots > 0
        self.queue = deque()
        self.slots = [None] * layout.max_active
        self.generations = [0] * layout.max_active
        self.page_pool = PagePool(layout.pages)
        self.free_snapshots = list(range(layout.snapshots))
        self.cache = {}
        self.clock = 0
        self.sequence = 0
        self.last_kind = None
        self.policy = Policy(layout)
        self.rounds = Counter()
        self.steps = Counter()
        self.device_errors = Counter()
        self.stats = Counter()

    # Admission and retirement.

    def validate(self, request):
        prompt, layout = request.prompt, self.layout
        request._core_parameters = MappingProxyType(layout.resolve_core_parameters(request.core_parameters))
        if not prompt or any(type(t) is not int or not 0 <= t < layout.vocabulary for t in prompt):
            raise AdmissionError("the prompt must be a nonempty list of vocabulary token IDs")
        if type(request.max_new_tokens) is not int or not 1 <= request.max_new_tokens < 1 << 31:
            raise AdmissionError("the output limit must be between 1 and 2147483647 tokens")
        if len(prompt) + request.max_new_tokens > layout.context:
            raise AdmissionError(f"prompt of {len(prompt)} tokens plus an output limit of {request.max_new_tokens}"
                                 f" tokens exceeds this server's context of {layout.context} tokens")
        if self._pages_needed(request, 0) > layout.pages:
            raise AdmissionError("the request needs more KV pages than the prepared model holds")

    def submit(self, request):
        self.validate(request)
        request.accounting = Accounting(arrival_ns=self.now_ns, last_progress_ns=self.now_ns)
        self.queue.append(request)

    @property
    def now_ns(self):
        """The scheduling clock, which the caller advances; see `advance_to`."""
        return self.policy.now_ns

    def advance_to(self, now_ns):
        """Set the scheduling clock, in nanoseconds; it must not go back.

        Helios's clock is wall time. The direct server advances this one by each
        step's graph time, and by wall time only while it waits for requests,
        so Python's host work between steps ages no request and expires no
        graph estimate, and an eager step counts as its graph time.
        """
        self.policy.advance_to(now_ns)

    @property
    def active(self):
        return [request for request in self.slots if request is not None]

    @property
    def idle(self):
        return not self.queue and not self.active

    def _limit(self, request):
        return min(len(request.prompt) + request.max_new_tokens + self.layout.max_width - 1, self.layout.context)

    def _pages_needed(self, request, shared):
        return -(-self._limit(request) // self.layout.page_tokens) - shared + self.layout.draft_pages

    def _evict(self, pages=0, snapshots=0):
        """Drop least recently used unpinned checkpoints until the requested resources are free."""
        while self.page_pool.available < pages or len(self.free_snapshots) < snapshots:
            candidates = [c for c in self.cache.values() if c.pins == 0]
            if not candidates:
                return False
            victim = min(candidates, key=lambda c: c.used)
            del self.cache[victim.cache_key]
            self.page_pool.release(victim.pages)
            heapq.heappush(self.free_snapshots, victim.snapshot)
            self.stats["checkpoint_evictions"] += 1
        return True

    def _admit(self):
        while self.queue:
            request = self.queue[0]
            slot = next((index for index, occupant in enumerate(self.slots) if occupant is None), None)
            if slot is None:
                return
            hit = self.cache.get(self._cache_key(request)) if self.prefix_cache else None
            shared = hit.pages if hit is not None else ()
            needed = self._pages_needed(request, len(shared))
            if hit is not None:
                hit.pins += 1
            if not self._evict(pages=needed):
                if hit is not None:
                    hit.pins -= 1
                if not self.active:
                    self.queue.popleft()
                    self._retire(request, error="KV pages are exhausted by cached checkpoints")
                    continue
                return
            self.queue.popleft()
            self.generations[slot] += 1
            self.slots[slot] = request
            request.slot, request.generation = slot, self.generations[slot]
            request.acceptance = Acceptance(self.layout.completion_token_capacity)
            self.page_pool.retain(shared)
            request.pages = [*shared, *self.page_pool.take(needed)]
            request.shared = len(shared)
            if hit is not None:
                self.clock += 1
                hit.used = self.clock
                request.prefix, request.consumed = hit, hit.consumed
                request.reused = hit.consumed
                request.phase = "restore"
                self.stats["prefix_hits"] += 1
            else:
                request.phase = "init"

    def _retire(self, request, *, error=None):
        if request.slot is not None:
            self.slots[request.slot] = None
            self.page_pool.release(request.pages)
            request.pages = []
        if request.prefix is not None and request.phase == "restore":
            request.prefix.pins -= 1
        if request.capture is not None:
            heapq.heappush(self.free_snapshots, request.capture)
            request.capture = None
        if error is not None:
            request.error = error
            request.finish_reason = "error"
            self.stats["failed"] += 1
        else:
            stopped = request.generated and request.generated[-1] in self.layout.eos and not request.ignore_eos
            request.finish_reason = "stop" if stopped else "length"
            self.stats["completed"] += 1
        request.phase = "done"

    def fail_all(self, error):
        retired = []
        for request in [*self.active, *self.queue]:
            self._retire(request, error=error)
            retired.append(request)
        self.queue.clear()
        return retired

    # Step selection.

    def _step(self, kind, size, lanes, width=1):
        graph, batch, tokens = self.layout.graph(kind, size, width)
        return self._commit(Step(kind, graph, batch, tokens, lanes, 0))

    def _commit(self, step, rates=None):
        """Number the step and record what Helios's `commit` records: last use and service participants."""
        active = self.active
        if rates is None:
            rates = self.policy.rates(active)[0]
        step.participants = self.policy.participants(active, rates)
        self.sequence += 1
        step.sequence = self.sequence
        for lane in step.lanes:
            lane.request.last_use = self.sequence
        return step

    def _phase(self, phase):
        return [request for request in self.active if request.phase == phase]

    def plan(self):
        """The next step, or None when nothing can run."""
        captures = self._phase("snapshot")
        if captures:
            return self._step("snapshot", len(captures), [Lane(r, r.consumed, 1) for r in captures])
        self._admit()
        for phase in ("restore", "init"):
            admitted = self._phase(phase)
            if admitted:
                return self._step(phase, len(admitted), [Lane(r, r.consumed, 1) for r in admitted])
        resuming = self._phase("resume")
        if resuming:
            # Resume samples from the saved hidden state and consumes nothing.
            return self._step("resume", len(resuming), [Lane(r, r.consumed, 0) for r in resuming])
        decoding, prefilling = self._phase("decode"), self._phase("prefill")
        if decoding and (not prefilling or self.last_kind not in ("decode", "speculative")):
            rates, expected = self.policy.rates(self.active)
            chosen = self.policy.decode_round(decoding, self.active, rates, expected)
            if chosen is not None:
                kind = chosen.kind
                limit = min(chosen.width, chosen.draft_tokens + 1) if chosen.draft_tokens else chosen.width
                tokens = [self._round_tokens(r, limit) for r in chosen.requests]
                if (chosen.packed_tokens and self.layout.fixed_width is None
                        and self.layout.graphs[chosen.shape] not in self.layout.confidence_widths):
                    tokens = self.policy.packed_lengths(chosen.requests, limit, chosen.packed_tokens)
                lanes = tuple(Lane(r, r.consumed, n) for r, n in zip(chosen.requests, tokens))
                step = Step(kind, self.layout.graphs[chosen.shape], chosen.batch, chosen.width, lanes, 0,
                            packed_tokens=chosen.packed_tokens, draft_tokens=chosen.draft_tokens)
                return self._commit(step, rates)
        if prefilling:
            request = min(prefilling, key=lambda r: r.ident)
            tokens = min(len(request.prompt) - request.consumed, self.layout.prefill_chunk)
            kind = self.layout.prefill_kind(request.consumed, tokens, len(request.prompt))
            return self._step(kind, tokens, [Lane(request, request.consumed, tokens)])
        return None

    def _round_tokens(self, request, width):
        return max(1, min(width, self.layout.context - request.consumed,
                          request.max_new_tokens - len(request.generated)))

    def pack(self, step):
        from .packing import pack
        return pack(self.layout, step)

    # Completion.

    def complete(self, step, records, graph_ns=None, *, confidence=None):
        """Apply one step's completion records; returns the requests it retired.

        `graph_ns` is the step's graph time, which Helios's estimates and service
        prices observe; None observes nothing, as Helios does without GPU timing.
        """
        layout = self.layout
        records = np.asarray(records)
        if records.shape != (layout.capacity, layout.record_fields):
            raise CompletionError(f"completion records have shape {records.shape}")
        lanes = {lane.request.slot: lane for lane in step.lanes}
        for slot, record in enumerate(records):
            if record[5] != INACTIVE and slot not in lanes:
                raise CompletionError(f"slot {slot} reported status {record[5]} outside step {step.sequence}")
        if step.graph in layout.confidence_widths:
            self._validate_packed_completion(step, records, confidence)
        self.policy.costs.observe(step.shape, graph_ns)
        self.steps[step.kind] += 1
        if step.kind in ("speculative",):
            self.rounds[(step.batch, step.width)] += 1
        self.last_kind = step.kind
        retired, useful, published = [], {}, []
        live = list(self.active)
        for row, lane in enumerate(step.lanes):
            request = lane.request
            record = records[request.slot]
            status, code = int(record[5]), int(record[6])
            if status == INACTIVE or record[0] != request.generation or record[1] != step.sequence:
                raise CompletionError(f"{step.graph} completion for request {request.ident} is inactive or stale:"
                                      f" {record[:8].tolist()}")
            if status == ERROR:
                self.device_errors[code] += 1
                self._retire(request, error=code)
                retired.append(request)
                continue
            if step.kind in _MAINTENANCE:
                if record[2] != request.consumed or record[3] != len(request.generated) or record[4] != -1:
                    raise CompletionError(f"{step.graph} counters disagree for request {request.ident}:"
                                          f" {record[:8].tolist()}")
                if step.kind == "snapshot":
                    self._publish(request)
                    if request.finished_early:
                        self._retire(request)
                        retired.append(request)
                    else:
                        request.phase = "decode"
                elif step.kind == "restore":
                    request.prefix.pins -= 1
                    request.phase = "resume" if request.consumed == len(request.prompt) else "prefill"
                else:
                    request.phase = "prefill"
                continue
            emitted = int(record[3]) - len(request.generated)
            width = lane.tokens if step.kind in ("speculative",) else 1
            consumed = int(record[2])
            if (not 0 <= emitted <= width or consumed < request.consumed or consumed > lane.start + lane.tokens
                    or (step.kind in ("speculative",) and consumed - request.consumed != emitted)
                    or (step.kind not in ("speculative",) and status == RUNNING and consumed != lane.start + lane.tokens)):
                raise CompletionError(f"{step.graph} progress disagrees for request {request.ident}:"
                                      f" {record[:8].tolist()}")
            if int(record[8]) != emitted:
                raise CompletionError(f"{step.graph} token vector disagrees for request {request.ident}")
            tokens = [int(token) for token in record[16:16 + emitted]]
            if step.kind in ("speculative",):
                if step.graph in layout.confidence_widths:
                    request.acceptance.confidence(confidence[row][:step.draft_tokens])
                offered = min(int(record[9]), lane.tokens - 1)
                accepted = min(int(record[10]), offered)
                request.acceptance.observe(offered, accepted, int(record[8]) > int(record[10]))
                request.rounds += 1
            is_prefill = step.kind in ("prefill", "terminal_prefill")
            if emitted or (is_prefill and consumed > request.consumed):
                # Helios's `credit`: committed prompt and output tokens are this step's useful service.
                useful[request.slot] = (consumed - request.consumed if is_prefill else 0) + emitted
                request.accounting.last_progress_ns = self.now_ns
            if emitted:
                request.accounting.pending_publication_fence = step.sequence
                published.append(request)
            request.consumed = consumed
            request.generated.extend(tokens)
            finished = status == FINISHED or len(request.generated) >= request.max_new_tokens
            if is_prefill and consumed == len(request.prompt) and self._capture(request):
                request.finished_early = finished
                continue
            if finished:
                self._retire(request)
                retired.append(request)
            elif consumed < len(request.prompt):
                request.phase = "prefill"
            else:
                request.phase = "decode" if request.generated else "resume"
        self.policy.observe_service(step.sequence, step.participants, useful, live, graph_ns)
        for request in published:
            self.policy.published(request, step.sequence)
        return retired

    def _validate_packed_completion(self, step, records, confidence):
        if (step.shape not in self.layout.graphs or self.layout.graphs[step.shape] != step.graph
                or not 0 < len(step.lanes) <= step.batch <= step.packed_tokens):
            raise CompletionError("packed completion has no matching prepared round")
        confidence = np.asarray(confidence, dtype=float)
        if confidence.ndim != 2 or confidence.shape[0] < step.batch or confidence.shape[1] < step.draft_tokens:
            raise CompletionError("packed completion requires its terminal confidence sidecar")
        physical = 0
        for row, lane in enumerate(step.lanes):
            request = lane.request
            record = records[request.slot]
            status, emitted, offered, accepted = map(int, (record[5], record[8], record[9], record[10]))
            if (status not in (RUNNING, FINISHED, ERROR) or request.done
                    or record[0] != request.generation or record[1] != step.sequence
                    or lane.start != request.consumed
                    or not 1 <= lane.tokens <= min(step.width, step.draft_tokens + 1)):
                raise CompletionError("packed completion is inactive, stale, or has an invalid frozen ceiling")
            width = int(record[15])
            tokens = record[16:16 + max(emitted, 0)]
            if (not 1 <= width <= self.layout.completion_token_capacity or not 0 <= emitted <= width or not 0 <= offered < width
                    or not max(emitted - 1, 0) <= accepted <= min(emitted, offered)
                    or record[7] != 0 or record[11] != 0 or record[12] != -1
                    or record[13] < -1 or record[14] != 0
                    or any(not 0 <= token < self.layout.vocabulary for token in tokens)
                    or any(token != -1 for token in record[16 + max(emitted, 0):])
                    or record[4] != (tokens[-1] if emitted else -1)
                    or (status == ERROR and emitted != 0)):
                raise CompletionError("packed completion contains an invalid bounded token vector")
            if status == ERROR:
                continue
            if step.graph in self.layout.completion_cursors:
                lag = self.layout.completion_cursors[step.graph]
                expected_cursor = -1 if lag is None else max(int(record[2]) - lag, 0)
                if record[13] != expected_cursor:
                    raise CompletionError("packed completion violates its prepared history cursor")
            emitted_delta = int(record[3]) - len(request.generated)
            if (width != step.width or offered >= lane.tokens or emitted != emitted_delta
                    or emitted > offered + 1 or emitted > lane.tokens
                    or record[2] - request.consumed != emitted
                    or not request.consumed <= record[2] <= lane.start + lane.tokens
                    or record[2] > self.layout.context or record[3] > request.max_new_tokens
                    or (status == RUNNING and emitted == 0)):
                raise CompletionError("packed completion exceeds its frozen output or context limits")
            if not np.all(np.isfinite(confidence[row, :step.draft_tokens])
                          & (confidence[row, :step.draft_tokens] >= 0)
                          & (confidence[row, :step.draft_tokens] <= 1)):
                raise CompletionError("packed completion has invalid terminal confidence")
            physical += offered + 1
        if physical > step.packed_tokens:
            raise CompletionError("packed completion exceeds its physical row capacity")

    def _cache_key(self, request):
        tokens = tuple(request.prompt)
        if not self.layout.core_parameters:
            return tokens
        return self.layout.core_parameter_identity(request.core_parameters), tokens

    def _capture(self, request):
        """Reserve a snapshot row for the request's prompt endpoint unless that prompt is cached or in capture."""
        if not self.prefix_cache:
            return False
        key = self._cache_key(request)
        parameter_identity = key[0] if self.layout.core_parameters else None
        if key in self.cache or any(
                r.capture is not None
                and r.prompt == request.prompt
                and (parameter_identity is None
                     or self.layout.core_parameter_identity(r.core_parameters) == parameter_identity)
                for r in self.active):
            return False
        if not self.free_snapshots and not self._evict(snapshots=1):
            return False
        request.capture = heapq.heappop(self.free_snapshots)
        request.phase = "snapshot"
        return True

    def _publish(self, request):
        pages = tuple(request.pages[:request.consumed // self.layout.page_tokens])
        self.page_pool.retain(pages)
        self.clock += 1
        tokens = tuple(request.prompt[:request.consumed])
        parameter_identity = self.layout.core_parameter_identity(request.core_parameters)
        checkpoint = Checkpoint(
            tokens,
            request.capture,
            pages,
            used=self.clock,
            core_parameter_identity=parameter_identity,
        )
        self.cache[checkpoint.cache_key] = checkpoint
        request.capture = None
        self.stats["checkpoints"] += 1
