# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Defer Inductor fx_graph_runnable serialization until structured tracing listens.

Torch 2.14.0a0 builds the runnable FX graph string via ``save_graph_repro``
unconditionally before calling ``trace_structured``. On large model graphs with
many custom Triton kernels registered in ``kernel_side_table``, eager repro
generation repeatedly parses kernel ASTs and concatenates gigabytes of unused
source text even when structured tracing is disabled. Torch 2.14.1 defers
``save_graph_repro`` inside ``payload_fn``; this patch applies the same lazy
path when ``_InProcessFxCompile.codegen_and_compile`` still evaluates it eagerly.
"""

import inspect
import textwrap

from . import _replace

_EAGER_REPRO = """\
        fd = io.StringIO()
        torch._dynamo.repro.after_aot.save_graph_repro(
            fd, gm, example_inputs, "inductor", save_dir=None
        )
        runnable_graph_str = fd.getvalue()

        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "fx_graph_runnable",
                "encoding": "string",
            },
            payload_fn=lambda: runnable_graph_str,
        )"""

_LAZY_REPRO = """\
        produced: list[str] = []

        def _fx_graph_runnable_payload() -> str:
            fd = io.StringIO()
            torch._dynamo.repro.after_aot.save_graph_repro(
                fd, gm, example_inputs, "inductor", save_dir=None
            )
            produced.append(fd.getvalue())
            return produced[0]

        trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "fx_graph_runnable",
                "encoding": "string",
            },
            payload_fn=_fx_graph_runnable_payload,
        )
        runnable_graph_str = produced[0] if produced else \"\""""


def replacements():
    """Return checked replacements for lazy ``fx_graph_runnable`` generation."""
    from torch._inductor import compile_fx

    method = compile_fx._InProcessFxCompile.codegen_and_compile
    source = textwrap.dedent(inspect.getsource(method))
    if "def _fx_graph_runnable_payload" in source and _EAGER_REPRO not in source:
        return ()
    edits = [(_EAGER_REPRO, _LAZY_REPRO)]
    if source.startswith("@override\n"):
        edits.insert(0, ("@override\n", ""))
    return (
        (
            compile_fx._InProcessFxCompile,
            "codegen_and_compile",
            _replace(method, tuple(edits)),
        ),
    )
