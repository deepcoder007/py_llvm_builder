#!/usr/bin/env python3
"""
NxN matrix multiplication benchmark using a BLAS-style fast variant.

Same JIT framework as test_matmul.py, but the row kernel uses i-k-j saxpy
ordering — the canonical inner-loop shape used by BLAS DGEMM (and PyTorch's
CPU matmul):

  - A[i][k] is loaded N times per row instead of N^2 (held in one register
    while it multiplies through every j).
  - B[k][*] is streamed sequentially across j (cache-friendly).
  - C[i][*] is kept in N SSA accumulators that LLVM can register-allocate;
    each cell is written to memory exactly once.

Run unittest:
    python3 lang/python/test_fast_matmul.py

Run benchmark sweep:
    python3 lang/python/test_fast_matmul.py bench
"""

import os
import sys
import unittest


import llvm_builder_cffi as llvm
import numpy as np
from llvm_builder.apps.test_matmul import (
    EXPECTED_C_N5,
    bench_baselines,
    fmt_us,
    time_reps,
)


def bench_jit_fast(n, reps):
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

    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        # Row kernel: writes mat3[ctx.i][*] using i-k-j saxpy ordering.
        row_fn = mod.create_function("matmul_row_fast")
        with llvm.FunctionContext(row_fn):
            ctx = llvm.Value.context()
            mat1v = ctx.field("mat1")
            mat2v = ctx.field("mat2")
            mat3v = ctx.field("mat3")
            i_val = ctx.field("i").load()

            # k=0: initialise N accumulators to A[i][0] * B[0][j].
            llvm.FunctionContext.fence("k_0")
            a_i0 = mat1v.entry(i_val).entry(0).load()
            sums = [a_i0 * mat2v.entry(0).entry(j).load() for j in range(n)]

            # k=1..N-1: sums[j] += A[i][k] * B[k][j]  (saxpy).
            for k in range(1, n):
                llvm.FunctionContext.fence(f"k_{k}")
                a_ik = mat1v.entry(i_val).entry(k).load()
                for j in range(n):
                    sums[j] = sums[j] + a_ik * mat2v.entry(k).entry(j).load()

            # Flush accumulators to C[i][*].
            llvm.FunctionContext.fence("store")
            for j in range(n):
                mat3v.entry(i_val).entry(j).store(sums[j])
            llvm.FunctionContext.do_return(0)

        # Outer driver: for i in 0..N: ctx.i = i; row_fn().
        fn = mod.create_function("matmul_fn")
        with llvm.FunctionContext(fn):
            ctx = llvm.Value.context()
            i_field = ctx.field("i")
            for i in range(n):
                i_field.store(llvm.Value.from_int32(i))
                row_fn.call_fn()
            llvm.FunctionContext.do_return(0)

        jit.process_module_fn(row_fn)
        jit.process_module_fn(fn)
        mod.get_function("matmul_row_fast").verify()
        mod.get_function("matmul_fn").verify()
        assert mod.is_init()

        pkg = llvm.Package()
        pkg.add(cursor)
        jit.add_package(pkg)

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

        jit_result = c_np.tolist()

    return jit_times, jit_result


class TestFastMatmul(unittest.TestCase):
    def test_fast_matmul_produces_expected_output(self):
        _times, result = bench_jit_fast(5, reps=1)
        self.assertEqual(result, EXPECTED_C_N5)


SIZES = [5, 10, 15, 20, 25, 30, 50, 100, 200, 500]
JIT_MAX_N = 50   # row_fn build cost grows superlinearly past this point
PY_MAX_N = 200
REPS = 5


def run_benchmark():
    cols = ["jit_fast", "python", "numpy", "pandas", "torch"]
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
            jit_t, jit_result = bench_jit_fast(n, REPS)
        py_t, np_t, pd_t, torch_t, ref = bench_baselines(n, REPS, run_py)
        match = "-" if jit_result is None else ("yes" if jit_result == ref else "NO")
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
