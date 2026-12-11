# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward metadata pickling guards for process-local CUDA driver handles."""

import io

import pytest


def test_cuda_bindings_handles_serialize_unavailable_while_int_enums_pass_through():
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    pytest.importorskip("cutlass")
    pytest.importorskip("b12x")
    pytest.importorskip("tvm_ffi")

    from ignition.preparation import forward_metadata

    pickler = forward_metadata._ForwardPickler(io.BytesIO())

    driver = pytest.importorskip("cuda.bindings.driver")
    handle = driver.CUfunction(0)
    reduced = pickler.reducer_override(handle)
    assert isinstance(reduced, tuple)
    assert reduced[0] is forward_metadata._Unavailable
    assert "cuda.bindings.driver.CUfunction" in reduced[1][0]

    restored = forward_metadata.loads(forward_metadata.dumps(handle))
    assert isinstance(restored, forward_metadata._Unavailable)
    assert "cuda.bindings.driver.CUfunction" in restored.description

    assert pickler.reducer_override(driver.CUresult.CUDA_SUCCESS) is NotImplemented
