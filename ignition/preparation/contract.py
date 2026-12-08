# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Semantic host uploads and persistent-state dependencies of prepared programs."""

from enum import IntEnum
import math
import numbers
import struct

from . import runtime_core_pb2 as p

_FP32_MAX = 3.4028234663852886e38


class CodecEncoding(IntEnum):
    """Lossless KV-checkpoint field encodings matching Selene's codec table."""

    BYTES = 0
    FLOAT32_MATRIX_128 = 1
    BFLOAT16 = 2
    CONVOLUTION_20 = 20
    CONVOLUTION_32 = 32
    LATENT_528 = 40
    INDEX_132 = 41
    FP8_PAGE_512 = 42
    WINDOW_FP4 = 45
    LATENT_FP4 = 47
    LATENT_576 = 48

    @property
    def block_bytes(self) -> int:
        return _CODEC_BLOCK_BYTES[self]

    @property
    def offset_alignment(self) -> int:
        return 4 if self is CodecEncoding.FLOAT32_MATRIX_128 else 1


_CODEC_BLOCK_BYTES = {
    CodecEncoding.BYTES: 1,
    CodecEncoding.FLOAT32_MATRIX_128: 65_536,
    CodecEncoding.BFLOAT16: 2,
    CodecEncoding.CONVOLUTION_20: 20,
    CodecEncoding.CONVOLUTION_32: 32,
    CodecEncoding.LATENT_528: 135_168,
    CodecEncoding.INDEX_132: 8_448,
    CodecEncoding.FP8_PAGE_512: 32_768,
    CodecEncoding.WINDOW_FP4: 33_792,
    CodecEncoding.LATENT_FP4: 18_432,
    CodecEncoding.LATENT_576: 73_728,
}


def wire_fp32(value, label="value"):
    """Validate and narrow a numeric value to canonical finite FP32."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite FP32 number")
    try:
        wide = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite FP32 number") from error
    if not math.isfinite(wide) or abs(wide) > _FP32_MAX:
        raise ValueError(f"{label} must be a finite FP32 number")
    narrowed = struct.unpack("<f", struct.pack("<f", wide))[0]
    if not math.isfinite(narrowed) or (wide != 0.0 and narrowed == 0.0):
        raise ValueError(f"{label} is outside the finite FP32 range")
    return 0.0 if narrowed == 0.0 else narrowed


def binding(buffer, source, indexing=p.SUBMISSION_ROW, *, offset=0, padding=0, tensor="",
            parameter=""):
    result = dict(buffer=buffer, source=source, indexing=indexing, value_offset=offset,
                  padding=padding, tensor=tensor)
    if parameter:
        result["parameter"] = parameter
    return result


def state_view(buffer, stride, *, offset=0, nbytes=None):
    return dict(buffer=buffer, offset=offset, stride=stride, nbytes=stride if nbytes is None else nbytes)


def text_inputs(kind):
    """Uploads for the shared admission, paged-text, and state-transfer components."""
    b = binding
    values = [b("request_state_rows", p.LIVE_STATE_ROWS, p.REQUEST_ROW)]
    if kind not in ("init", "restore"):
        values += [b("row_slot_ids", p.REQUEST_SLOT, padding=-1),
                   b("row_generations", p.REQUEST_GENERATION), b("live_rows", p.LIVE_ROWS, p.SCALAR)]
    if kind != "resume":
        values += [b("page_tables", p.PAGE_TABLE, p.REQUEST_ROW),
                   b("draft_page_tables", p.PAGE_TABLE, p.REQUEST_ROW)]
    if kind in ("prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed", "resume"):
        values += [b("sampling_grammar_mask", p.GRAMMAR_MASK, p.REQUEST_ROW)]
        if kind != "resume":
            values += [b("sample_enabled", p.SAMPLE_ENABLED)]
            values += [b("query_lengths", p.QUERY_LENGTH)]
    if kind in ("prefill", "terminal_prefill", "scored_prefill", "mixed"):
        values += [b("token_ids", p.PROMPT_TOKEN, p.PACKED_TOKEN),
                   b("prefill_positions", p.PROMPT_POSITION, p.PACKED_TOKEN),
                   b("vision_token_indices", p.IMAGE_FEATURE_INDEX, p.PACKED_TOKEN),
                   b("vision_feature_slot", p.IMAGE_FEATURE_SLOT, p.SCALAR, padding=-1),
                   b("vision_left", p.IMAGE_LEFT_CONTEXT, p.PACKED_TOKEN),
                   b("vision_right", p.IMAGE_RIGHT_CONTEXT, p.PACKED_TOKEN),
                   b("lookahead_token_ids", p.PROMPT_LOOKAHEAD_TOKEN, p.PACKED_TOKEN),
                   b("lookahead_query_lengths", p.PROMPT_LOOKAHEAD_LENGTH)]
    if kind == "scored_prefill":
        values += [b("prompt_target_tokens", p.PROMPT_TARGET_TOKEN, p.PACKED_TOKEN, padding=-1)]
    if kind == "mixed":
        values += [b("prefill_row", p.PREFILL_ROW, p.SCALAR)]
    if kind in ("init", "restore", "snapshot"):
        source = b("state_source_slots", p.CONSTANT, offset=-1, padding=-1) if kind == "init" else b(
            "state_source_slots", p.PREFIX_STATE_ROW if kind == "restore" else p.LIVE_STATE_ROW, padding=-1)
        values += [source, b("state_destination_slots", p.SNAPSHOT_STATE_ROW if kind == "snapshot" else p.LIVE_STATE_ROW, padding=-1),
                   b("state_request_slots", p.REQUEST_SLOT, padding=-1),
                   b("state_operation", p.CONSTANT, offset=int(kind == "init")),
                   b("state_expected_consumed", p.SNAPSHOT_CONSUMED_TOKENS if kind == "snapshot" else p.CONSUMED_TOKENS, padding=-1),
                   b("state_num_ops", p.LIVE_ROWS, p.SCALAR)]
    if kind in ("init", "restore"):
        values += [b("admission_count", p.LIVE_ROWS, p.SCALAR), b("admission_slots", p.REQUEST_SLOT, padding=-1),
                   b("admission_generations", p.REQUEST_GENERATION)]
        for name, source in (("seed_bits", p.SAMPLING_SEED), ("parameters", p.SAMPLING_PARAMETERS),
                             ("top_k", p.SAMPLING_TOP_K), ("max_new_tokens", p.MAX_NEW_TOKENS),
                             ("eos_token_ids", p.EOS_TOKEN_IDS), ("eos_count", p.EOS_COUNT),
                             ("histogram", p.PROMPT_HISTOGRAM), ("grammar_mask", p.GRAMMAR_MASK),
                             ("grammar_enabled", p.GRAMMAR_ENABLED)):
            values.append(b("admission_" + name, source, p.ACTIVE_ROW))
    return {v["buffer"]: v for v in values}


def graph_contracts(signatures, inputs, *, continuation, pending, cursor=None, rows=1, embedding_tables=()):
    """Bind semantic uploads to the captured catalog; omitted transfers retain device bytes."""
    result = []
    for name, signature in signatures.items():
        kind = signature.kind
        selected = dict(inputs[kind])
        if kind == "speculative" and "speculative_prefix_limits" in signature.inputs:
            selected["speculative_prefix_limits"] = binding("speculative_prefix_limits", p.SPECULATIVE_PREFIX_LIMIT)
        values = [selected[field] for field in signature.inputs if field in selected]
        states = [] if kind == "vision" else [dict(view=continuation, access=p.READ_WRITE)]
        if pending is not None and kind not in ("snapshot", "vision"):
            states.append(dict(view=pending, access=p.WRITE if kind in ("init", "restore") else p.READ_WRITE))
        entry = dict(graph=name, kind=p.GraphOperation.Value(kind.upper()), inputs=values, state=states,
            tuned_bindings=[],
            state_rows_per_request=signature.token_capacity if rows is None and kind == "speculative" else (rows or 1),
            draft_cursor=cursor if signature.speculation_enabled and kind in ("speculative", "mixed") else None,
            embedding_tables=list(embedding_tables) if kind in (
                "prefill", "terminal_prefill", "scored_prefill", "decode", "speculative", "mixed") else [],
            pending_token=pending if kind not in ("init", "restore", "snapshot", "vision") else None)
        if getattr(signature, "variant", ""):
            entry["variant"] = signature.variant
        result.append(entry)
    return result


def frontend(*, tools, assistant_marker, message_end_markers, prefix_boundary, wrapping_newlines=0,
             tag_separator="", tool_open="", tool_close="", reasoning_open="<think>",
             reasoning_close="</think>", terminal_markers=(), image_preparation=None,
             image_layout=None, position_dimensions=0, rejected_tokens=(), image_tokens=None):
    if bool(tool_open) != bool(tool_close):
        raise ValueError("tool_open and tool_close must either both be nonempty or both be empty")
    if tool_open and tool_open == tool_close:
        raise ValueError("tool_open and tool_close must be distinct")
    tool_spec = dict(kind=tools, wrapping_newlines=wrapping_newlines, tag_separator=tag_separator)
    if tool_open:
        tool_spec["open"] = tool_open
        tool_spec["close"] = tool_close
    return dict(tools=tool_spec,
        reasoning=dict(kind=p.THINK_TAGS, open=reasoning_open, close=reasoning_close,
                       wrapping_newlines=wrapping_newlines, terminal_markers=list(terminal_markers)),
        image_preparation=image_preparation, image_layout=image_layout, position_dimensions=position_dimensions,
        rejected_tokens=list(rejected_tokens), assistant_marker=assistant_marker,
        message_end_markers=list(message_end_markers), prefix_boundary=prefix_boundary, image_tokens=image_tokens)


def prefix_boundary(roles, *, append_role=None, minimum_messages=1, required_start="", required_end="", required_marker=""):
    return dict(roles=list(roles), append_role=append_role, continue_final_message=append_role is not None,
        minimum_messages=minimum_messages, required_start=required_start, required_end=required_end,
        required_marker=required_marker)


def model_variant(model_name, graph_variant="", *, aliases=(), decode_weight_bytes=None,
                  default_core_parameters=None):
    """Declare one selectable served model variant sharing this core's weights and cache pool."""
    if not isinstance(model_name, str) or not model_name.strip() or model_name != model_name.strip():
        raise ValueError("model variant model_name must be a nonempty trimmed string")
    if not isinstance(graph_variant, str) or graph_variant != graph_variant.strip():
        raise ValueError("model variant graph_variant must be a string without surrounding whitespace")
    alias_list = []
    for alias in aliases:
        if not isinstance(alias, str) or not alias.strip() or alias != alias.strip():
            raise ValueError("model variant aliases must be nonempty trimmed strings")
        alias_list.append(alias)
    result = dict(model_name=model_name, graph_variant=graph_variant)
    if alias_list:
        result["aliases"] = alias_list
    if decode_weight_bytes is not None:
        if not _is_int(decode_weight_bytes) or int(decode_weight_bytes) <= 0:
            raise ValueError("model variant decode_weight_bytes must be a positive integer")
        result["decode_weight_bytes"] = int(decode_weight_bytes)
    if default_core_parameters:
        if not isinstance(default_core_parameters, dict):
            raise TypeError("model variant default_core_parameters must be a dict")
        parsed_params = {}
        for param_name, param_value in default_core_parameters.items():
            if not isinstance(param_name, str) or not param_name:
                raise ValueError("default_core_parameters keys must be nonempty strings")
            parsed_params[param_name] = wire_fp32(
                param_value, f"model variant {model_name!r} default_core_parameters[{param_name!r}]"
            )
        result["default_core_parameters"] = parsed_params
    return result


def core_parameter(name, default, *, minimum=None, maximum=None):
    """Declare one named per-request FP32 core parameter."""
    if not isinstance(name, str) or not name:
        raise ValueError("core parameter name must be a nonempty string")
    default_value = wire_fp32(default, f"core parameter {name!r} default")
    if (minimum is None) != (maximum is None):
        raise ValueError("core parameter range requires both minimum and maximum")
    result = dict(name=name, default_value=default_value)
    if minimum is not None:
        min_value = wire_fp32(minimum, f"core parameter {name!r} minimum")
        max_value = wire_fp32(maximum, f"core parameter {name!r} maximum")
        if min_value > max_value or not min_value <= default_value <= max_value:
            raise ValueError(
                f"core parameter {name!r} range [{min_value}, {max_value}] must contain default {default_value}")
        result["range"] = dict(min=min_value, max=max_value)
    return result


def model_contract(*, vocabulary, input_vocabulary=None, vision=None, page_tokens, page_tables, graphs, frontend,
                   regions, codec_layout=None, core_parameters=()):
    result = dict(version=3, vocabulary=vocabulary, input_vocabulary=input_vocabulary or vocabulary,
        vision={"feature_slots": 0, **(vision or dict(features_per_request=0, max_images=0, patches_per_feature=0, patch_capacities=[]))},
        cache=dict(page_tokens=page_tokens, page_tables=page_tables, regions=regions,
                   **({"codec_layout": codec_layout} if codec_layout else {})), graphs=graphs, frontend=frontend)
    if core_parameters:
        result["core_parameters"] = list(core_parameters)
    return result


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _validate_codec_encoding(value, *, offset, length, label):
    if not _is_int(value):
        raise ValueError(f"codec encoding for {label} must be an integer CodecEncoding")
    raw_encoding = int(value)
    try:
        encoding = CodecEncoding(raw_encoding)
    except ValueError as error:
        raise ValueError(f"unsupported codec encoding {raw_encoding} for {label}") from error
    if not _is_int(offset) or int(offset) < 0:
        raise ValueError(f"codec field offset for {label} must be a nonnegative integer")
    if not _is_int(length) or int(length) <= 0:
        raise ValueError(f"codec field length for {label} must be a positive integer")
    offset_int = int(offset)
    length_int = int(length)
    if length_int % encoding.block_bytes != 0:
        raise ValueError(
            f"codec field {label} length {length_int} is not a multiple of "
            f"{encoding.name} block size {encoding.block_bytes}"
        )
    if offset_int % encoding.offset_alignment != 0:
        raise ValueError(
            f"codec field {label} offset {offset_int} is not aligned to "
            f"{encoding.offset_alignment} bytes for {encoding.name}"
        )
    return int(encoding)


def default_field_encoding(name, dtype, shape):
    """Conservative lossless encoding for standard continuation and BF16 fields.

    Recipes with model-specific FP8, FP4, or packed uint8 KV/latent planes can
    classify those planes first and delegate remaining fields here.
    """
    dtype_name = str(dtype)
    dims = tuple(shape)
    if name.endswith(".recurrent") and dtype_name == "torch.float32" and dims[-2:] == (128, 128):
        return CodecEncoding.FLOAT32_MATRIX_128
    if dtype_name == "torch.bfloat16":
        if (name.endswith(".convolution") or name.endswith("_convolution")) and dims and dims[-1] in (10, 16):
            return CodecEncoding.CONVOLUTION_20 if dims[-1] == 10 else CodecEncoding.CONVOLUTION_32
        return CodecEncoding.BFLOAT16
    return CodecEncoding.BYTES


def codec_layout(pool, regions, buffers, *, field_encoding=None, state_buffer=None):
    """Serialize the recipe's encoding for each contiguous checkpoint field.

    Continuation-state entries in ``regions`` (``kind == CONTINUATION_STATE``)
    are skipped from the paged-plane loop and select the buffer name for
    ``pool.layout.regions`` when ``state_buffer`` is omitted.
    """
    if state_buffer is not None and (not isinstance(state_buffer, str) or not state_buffer):
        raise ValueError("state_buffer must be a nonempty string")
    row_regions = getattr(pool.layout, "regions", ())
    if field_encoding is None or not row_regions:
        return None
    continuation_buffer = None
    page_regions = []
    for region in regions:
        if region.get("kind") == p.CONTINUATION_STATE:
            view = region["storage"]
            if view.get("offset", 0) or view["nbytes"] != view["stride"]:
                return None
            buf = view["buffer"]
            if continuation_buffer is not None and continuation_buffer != buf:
                raise ValueError(
                    f"conflicting CONTINUATION_STATE buffers: {continuation_buffer!r} and {buf!r}"
                )
            continuation_buffer = buf
        else:
            page_regions.append(region)
    if state_buffer is not None and continuation_buffer is not None and state_buffer != continuation_buffer:
        raise ValueError(
            f"state_buffer {state_buffer!r} disagrees with CONTINUATION_STATE buffer {continuation_buffer!r}"
        )
    row_buffer = state_buffer or continuation_buffer or "state_pool"
    row_bytes = getattr(pool.layout, "row_bytes", None)
    fields = []
    previous_end = 0
    for r in sorted(row_regions, key=lambda item: item.offset):
        if not _is_int(r.offset) or not _is_int(r.nbytes):
            raise ValueError(f"continuation state region {r.name!r} requires integer offset and nbytes")
        r_offset = int(r.offset)
        r_nbytes = int(r.nbytes)
        if r_offset < previous_end or r_nbytes <= 0:
            raise ValueError(f"continuation state region {r.name!r} has invalid or overlapping extent")
        if row_bytes is not None and r_offset + r_nbytes > row_bytes:
            raise ValueError(f"continuation state region {r.name!r} exceeds row_bytes {row_bytes}")
        encoding = _validate_codec_encoding(
            field_encoding(r.name, r.dtype, r.shape),
            offset=r_offset,
            length=r_nbytes,
            label=f"{row_buffer}:{r.name}",
        )
        fields.append(dict(buffer=row_buffer, offset=r_offset, length=r_nbytes, encoding=encoding))
        previous_end = r_offset + r_nbytes
    seen_buffers = set()
    for region in page_regions:
        view = region["storage"]
        name = view["buffer"]
        if name == row_buffer:
            raise ValueError(f"paged codec field {name!r} collides with continuation state buffer")
        if name in seen_buffers:
            raise ValueError(f"duplicate codec layout buffer {name!r}")
        seen_buffers.add(name)
        tensor = buffers[name]
        if view["offset"] or not tensor[0].is_contiguous():
            return None
        length = tensor[0].numel() * tensor.element_size()
        if length == 0 or length > view["stride"] or view["nbytes"] != view["stride"]:
            return None
        encoding = _validate_codec_encoding(
            field_encoding(name, tensor.dtype, tensor.shape[1:]),
            offset=0,
            length=length,
            label=name,
        )
        fields.append(dict(buffer=name, offset=0, length=length, encoding=encoding))
    return dict(revision=1, fields=fields)


def vision_inputs(fields):
    return {name: binding(name, p.REQUEST_SLOT if name == "vision_slot" else
                         p.REQUEST_GENERATION if name == "vision_generation" else
                         p.IMAGE_FEATURE_SLOT if name == "vision_feature_slot" else p.IMAGE_TENSOR,
                         p.SCALAR, tensor=name) for name in fields}


def history_region(buffers, name, tensor, kind, *, tokens_per_record=1, window_tokens=0):
    """Register a physical history plane with one leading row per cache unit."""
    buffers[name] = tensor
    stride = tensor.stride(0) * tensor.element_size()
    return dict(kind=kind, storage=state_view(name, stride),
                tokens_per_record=tokens_per_record, window_tokens=window_tokens)
