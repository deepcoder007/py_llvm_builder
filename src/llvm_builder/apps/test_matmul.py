#!/usr/bin/env python3
"""
NxN matrix multiplication unit test + benchmark, using the cffi-based Python
binding (lang/python/llvm_builder_cffi). Compares the JIT'd matmul against
pure-Python, NumPy, pandas, and PyTorch implementations.

Prereq:
    bash build_scripts/build_lang.sh

Run unittest:
    python3 lang/python/test_matmul.py

Run benchmark sweep:
    python3 lang/python/test_matmul.py bench
"""

import os
import sys
import time
import unittest


import llvm_builder_cffi as llvm
import numpy as np
import pandas as pd


EXPECTED_C_N5 = [
    [  55,  110,  165,  220,  275],
    [ 130,  260,  390,  520,  650],
    [ 205,  410,  615,  820, 1025],
    [ 280,  560,  840, 1120, 1400],
    [ 355,  710, 1065, 1420, 1775],
]


def python_matmul(a, b, n):
    c = [[0] * n for _ in range(n)]
    for i in range(n):
        ai = a[i]
        ci = c[i]
        for j in range(n):
            s = 0
            for k in range(n):
                s += ai[k] * b[k][j]
            ci[j] = s
    return c


def make_inputs(n):
    a = [[i * n + j + 1 for j in range(n)] for i in range(n)]
    b = [[(i + 1) * (j + 1) for j in range(n)] for i in range(n)]
    a_np = np.array(a, dtype=np.int32)
    b_np = np.array(b, dtype=np.int32)
    return a, b, a_np, b_np


def time_reps(fn, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def bench_jit(n, reps):
    i32_ft = llvm.DType.i32("")
    row_ft = i32_ft.array("", n)
    row_ptr_ft = row_ft.ref("")
    mat_ft = row_ptr_ft.array("", n)

    @llvm.struct_type
    class matmul_ctx:
        mat1: mat_ft.ref
        mat2: mat_ft.ref
        mat3: mat_ft.ref
        i:    llvm.DType.i32

    jit = llvm.Executor(matmul_ctx)
    cursor = llvm.Cursor("matmul", matmul_ctx)

    @llvm.cursor_module(jit, cursor)
    def _build():
        # Inner: write the entire ctx.i-th row of mat3 in one call.
        # Fence per j keeps each section's DAG to a single cell so the
        # seal walk stays O(N) per section instead of O(N^2) for the
        # whole row.
        @llvm.module_fn(jit)
        def matmul_row(ctx):
            mat1v = ctx.field("mat1")
            mat2v = ctx.field("mat2")
            mat3v = ctx.field("mat3")
            i_val = ctx.field("i").load()
            for j in range(n):
                llvm.FunctionContext.fence(f"col_{j}")
                dot = mat1v.entry(i_val).entry(0).load() * mat2v.entry(0).entry(j).load()
                for k in range(1, n):
                    dot = dot + mat1v.entry(i_val).entry(k).load() * mat2v.entry(k).entry(j).load()
                mat3v.entry(i_val).entry(j).store(dot)

        @llvm.module_fn(jit)
        def matmul_fn(ctx):
            i_field = ctx.field("i")
            for i in range(n):
                i_field.store(llvm.Value.from_int32(i))
                matmul_row.call_fn()

    ns = jit.get_global_namespace()
    ctx_def = ns.struct_info("matmul_ctx")
    matmul_fn = ns.event_fn_info("matmul_fn")

    ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
    ctx_obj.allocate()

    a_np = np.array(
        [[i * n + j + 1 for j in range(n)] for i in range(n)],
        dtype=np.int32)
    b_np = np.array(
        [[(i + 1) * (j + 1) for j in range(n)] for i in range(n)],
        dtype=np.int32)
    c_np = np.zeros((n, n), dtype=np.int32)

    mat1 = llvm.RuntimeObject.from_numpy(mat_ft, a_np)
    mat2 = llvm.RuntimeObject.from_numpy(mat_ft, b_np)
    mat3 = llvm.RuntimeObject.from_numpy(mat_ft, c_np)

    ctx_obj.set_object("mat1", mat1)
    ctx_obj.set_object("mat2", mat2)
    ctx_obj.set_object("mat3", mat3)
    ctx_obj.set_int32("i", 0)
    ctx_obj.freeze()

    jit_times = time_reps(lambda: matmul_fn.bind(ctx_obj).on_event(), reps)

    return jit_times, c_np.tolist()


def bench_baselines(n, reps, run_python):
    import torch

    a, b, a_np, b_np = make_inputs(n)
    a_df = pd.DataFrame(a_np)
    b_df = pd.DataFrame(b_np)
    a_t = torch.from_numpy(a_np.copy())
    b_t = torch.from_numpy(b_np.copy())
    try:
        torch.matmul(a_t, b_t)
        torch_inputs = (a_t, b_t)
    except RuntimeError:
        torch_inputs = (a_t.float(), b_t.float())

    np.matmul(a_np, b_np)
    a_df.dot(b_df)

    py_times = time_reps(lambda: python_matmul(a, b, n), reps) if run_python else []
    np_times = time_reps(lambda: np.matmul(a_np, b_np), reps)
    pd_times = time_reps(lambda: a_df.dot(b_df), reps)
    torch_times = time_reps(lambda: torch.matmul(*torch_inputs), reps)

    return py_times, np_times, pd_times, torch_times, np.matmul(a_np, b_np).tolist()


def fmt_us(seconds_list):
    if not seconds_list:
        return f"{'-':>10}/{'-':>10}/{'-':>10}"
    us = sorted(s * 1e6 for s in seconds_list)
    return f"{us[0]:>10.2f}/{us[len(us) // 2]:>10.2f}/{us[-1]:>10.2f}"


class TestMatmul(unittest.TestCase):
    def test_matmul_produces_expected_output(self):
        _times, result = bench_jit(5, reps=1)
        self.assertEqual(result, EXPECTED_C_N5)


SIZES = [5, 10, 15, 20, 25, 30, 50, 100, 200, 500]
JIT_MAX_N = 50   # row-kernel called once per i; inner is unrolled N*N (build slow at large N)
PY_MAX_N = 200   # pure-python triple loop becomes impractical above this
REPS = 5


def run_benchmark():
    cols = ["jit", "python", "numpy", "pandas", "torch"]
    header = f"{'N':>6}  " + "  ".join(
        f"{c + '_us (min/med/max)':>34}" for c in cols
    ) + f"  {'match':>6}"
    print(header, flush=True)
    for n in SIZES:
        run_py = n <= PY_MAX_N
        run_jit = n <= JIT_MAX_N
        jit_t = []
        jit_result = None
        if run_jit:
            jit_t, jit_result = bench_jit(n, REPS)
        py_t, np_t, pd_t, torch_t, ref = bench_baselines(n, REPS, run_py)
        if jit_result is None:
            match = "-"
        else:
            match = "yes" if jit_result == ref else "NO"
        print(
            f"{n:>6}  "
            f"{fmt_us(jit_t):>34}  "
            f"{fmt_us(py_t):>34}  "
            f"{fmt_us(np_t):>34}  "
            f"{fmt_us(pd_t):>34}  "
            f"{fmt_us(torch_t):>34}  "
            f"{match:>6}",
            flush=True,
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "bench":
        run_benchmark()
    else:
        unittest.main()
