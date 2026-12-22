# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for linear-time TTIR access analysis in ignition.runtime_patches."""

import time

from ignition import runtime_patches


def test_analyze_kernel_access_linear_on_deep_diamond_dag_and_exact_epilogue():
    runtime_patches.apply()
    from torch._higher_order_ops import triton_kernel_wrap as tkw

    Intermediate = tkw.Intermediate
    Op = tkw.Op
    Param = tkw.Param

    # Depth-80 diamond DAG: 2^80 paths from v80 to Param(0) (read) and Param(1) (write).
    ops: dict[Intermediate, list[Op]] = {}
    v0 = Intermediate(0)
    ops[v0] = [Op("arith.addptr", None, [Param(0)], v0)]
    for i in range(1, 81):
        prev = Intermediate(i - 1)
        cur = Intermediate(i)
        ops[cur] = [Op("arith.select", None, [prev, prev], cur)]
    # Read sink depends on deep diamond root v80; write sink writes Param(1) once.
    v_ld = Intermediate(900)
    v_st = Intermediate(901)
    ops[v_ld] = [Op("tt.load", None, [Intermediate(80)], v_ld)]
    ops[v_st] = [Op("tt.store", None, [Param(1), v_ld], v_st)]

    tkw.analyze_kernel_access.reset()
    t0 = time.perf_counter()
    accesses = tkw.analyze_kernel_access({"fn": ops}, "fn", 2, ("x", "out"), frozenset({0, 1}))
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"expected linear-time analysis, took {dt:.3f}s"
    assert {d.name for d in accesses.read_writes.reads} == {"x"}
    assert {d.name for d in accesses.read_writes.writes} == {"out"}
    assert accesses.can_fuse_epilogue is True

    # Diamond write DAG: 2^80 write paths to Param(1) -> must finish fast and forbid epilogue fusion.
    ops_w: dict[Intermediate, list[Op]] = {
        v0: [Op("arith.addptr", None, [Param(1)], v0)],
    }
    for i in range(1, 81):
        prev = Intermediate(i - 1)
        cur = Intermediate(i)
        ops_w[cur] = [Op("arith.select", None, [prev, prev], cur)]
    ops_w[v_st] = [Op("tt.store", None, [Intermediate(80)], v_st)]
    tkw.analyze_kernel_access.reset()
    t1 = time.perf_counter()
    accesses_w = tkw.analyze_kernel_access({"fn": ops_w}, "fn", 2, ("x", "out"), frozenset({0, 1}))
    assert (time.perf_counter() - t1) < 1.0
    assert {d.name for d in accesses_w.read_writes.writes} == {"out"}
    assert accesses_w.can_fuse_epilogue is False

    # Cyclic scf.for-like write graph: must terminate, report written Param, and disable epilogue fusion.
    v10, v11, v12 = Intermediate(10), Intermediate(11), Intermediate(12)
    ops_cyc: dict[Intermediate, list[Op]] = {
        v10: [Op("scf.for", None, [Param(1), v11], v10)],
        v11: [Op("arith.addptr", None, [v10], v11)],
        v12: [Op("tt.store", None, [v11], v12)],
    }
    tkw.analyze_kernel_access.reset()
    accesses_cyc = tkw.analyze_kernel_access({"fn": ops_cyc}, "fn", 2, ("x", "out"), frozenset({0, 1}))
    assert {d.name for d in accesses_cyc.read_writes.writes} == {"out"}
    assert accesses_cyc.can_fuse_epilogue is False
