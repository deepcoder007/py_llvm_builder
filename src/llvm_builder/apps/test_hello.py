#!/usr/bin/env python3

import os

import sys
import time
import unittest


import llvm_builder_cffi as llvm
import numpy as np


EXPECTED_C_N5 = [
    [  55,  110,  165,  220,  275],
    [ 130,  260,  390,  520,  650],
    [ 205,  410,  615,  820, 1025],
    [ 280,  560,  840, 1120, 1400],
    [ 355,  710, 1065, 1420, 1775],
]

def time_reps(fn, reps):
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def build_model(cursor : llvm.Cursor, n: int):

    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        ctx = llvm.Value.context()
        col_fn = mod.create_function("matmul_row_col")
        row_fn = mod.create_function("matmul_row")
        fn = mod.create_function("matmul_fn")
        assert not col_fn._has_error()
        assert not row_fn._has_error()
        assert not fn._has_error()
        with llvm.FunctionContext(col_fn):
            mat1v = ctx["mat1"]
            mat2v = ctx["mat2"]
            mat3v = ctx["mat3"]
            assert not ctx["i"]._has_error()
            assert not ctx["j"]._has_error()
            i_val = ctx["i"].load()
            j_val = ctx["j"].load()
            dot = mat1v[i_val][0].load() * mat2v[0][j_val].load()
            for k in range(1, n):
                dot = dot + mat1v[i_val][k].load() * mat2v[k][j_val].load()
            mat3v[i_val][j_val].store(dot)
            llvm.FunctionContext.do_return(0)


        with llvm.FunctionContext(row_fn):
            mat1v = ctx["mat1"]
            mat2v = ctx["mat2"]
            mat3v = ctx["mat3"]
            i_val = ctx["i"].load()
            j_field = ctx["j"]
            for j in range(n):
                j_field.store(llvm.Value.from_int32(j))
                col_fn.call_fn()
            llvm.FunctionContext.do_return(0)

        with llvm.FunctionContext(fn):
            i_field = ctx["i"]
            for i in range(n):
                i_field.store(llvm.Value.from_int32(i))
                row_fn.call_fn()
            llvm.FunctionContext.do_return(0)

        assert mod.is_init()

def bench_jit(n, reps):
    i32_ft = llvm.DType.i32("")
    row_ft = i32_ft.array("", n)
    row_ptr_ft = row_ft.ref("")
    mat_ft = row_ptr_ft.array("", n)
    ctx_ft = llvm.DType.mk_struct("matmul_ctx", [
        mat_ft.ref("mat1"),
        mat_ft.ref("mat2"),
        mat_ft.ref("mat3"),
        mat_ft.ref("mat4"),
        llvm.DType.i32("i"),
        llvm.DType.i32("j"),
    ])
    assert not ctx_ft._has_error()

    jit = llvm.Executor(ctx_ft)
    cursor = llvm.Cursor("matmul", ctx_ft)
    build_model(cursor, n)

    pkg = llvm.Package()
    pkg.add(cursor)
    jit.add_package(pkg)

    ns = jit.get_global_namespace()
    ctx_def = ns.struct_info("matmul_ctx")
    matmul_fn = ns.event_fn_info("matmul_fn")

    ctx_obj = llvm.RuntimeObject.from_type(ctx_def)
    ctx_obj.allocate()
    assert not ctx_obj._has_error()

    ii, jj = np.indices((n, n), dtype=np.int32)
    a_np = ii * n + jj + 1
    b_np = (ii + 1) * (jj + 1)
    mat1 = llvm.RuntimeObject.from_numpy(mat_ft, a_np)
    mat2 = llvm.RuntimeObject.from_numpy(mat_ft, b_np)
    ctx_obj.set_object("mat1", mat1)
    ctx_obj.set_object("mat2", mat2)
    mat3 = ctx_obj.get_object("mat3")
    assert not mat1._has_error()
    assert not mat2._has_error()
    assert not mat3._has_error()

    ctx_obj.set_int32("i", 0)
    ctx_obj.freeze()

    assert not matmul_fn._has_error()
    assert not ctx_obj._has_error()
    jit_times = time_reps(lambda: matmul_fn.bind(ctx_obj).on_event(), reps)
    assert not matmul_fn._has_error()
    assert not ctx_obj._has_error()

    jit_result = []
    for i in range(n):
        res = []
        mat3_i = mat3.get_object_at(i)
        assert not mat3_i._has_error(), f"Entry:[{mat3_i._error_log()}]"
        for j in range(n):
            res.append(mat3_i.get_int32_at(j))
        jit_result.append(res)

    print('Result:')
    for x in jit_result:
        print(x)

    return jit_times, jit_result

class TestMatmul(unittest.TestCase):
    def test_matmul_produces_expected_output(self):
        _times, result = bench_jit(5, reps=1)
        self.assertEqual(result, EXPECTED_C_N5)

if __name__ == "__main__":
    unittest.main()
