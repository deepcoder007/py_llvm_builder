"""Port of `src/unit_tests/test_llvm_linear_algebra.x.cpp`.

Covers `addition` (parametrized over i32/i64/u32/u64),
`dot_product_matmul_10x10`, `multiplication`, `multiplication_dynamic`.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class _IntSpec:
    """Bundles per-type DType ctor, Value ctor, and Object setter/getter names."""

    def __init__(self, name, dtype_ctor, value_ctor, set_by_name, get_by_name,
                 set_by_index, get_by_index):
        self.name = name
        self.dtype_ctor = dtype_ctor
        self.value_ctor = value_ctor
        self.set_by_name = set_by_name
        self.get_by_name = get_by_name
        self.set_by_index = set_by_index
        self.get_by_index = get_by_index


def _make_specs():
    return [
        _IntSpec("int32", llvm.DType.i32, llvm.Value.from_int32,
                 "set_int32", "get_int32", "set_int32_at", "get_int32_at"),
        _IntSpec("int64", llvm.DType.i64, llvm.Value.from_int64,
                 "set_int64", "get_int64", "set_int64_at", "get_int64_at"),
        _IntSpec("uint32", llvm.DType.u32, llvm.Value.from_uint32,
                 "set_uint32", "get_uint32", "set_uint32_at", "get_uint32_at"),
        _IntSpec("uint64", llvm.DType.u64, llvm.Value.from_uint64,
                 "set_uint64", "get_uint64", "set_uint64_at", "get_uint64_at"),
    ]


def _mk_ctx_type(spec, ctx_name):
    elem_ft = spec.dtype_ctor("")
    arr5_ft = elem_ft.array(5, "arr")
    arr5_ptr_ft = arr5_ft.ref("arr_ptr")
    mat_ft = arr5_ptr_ft.array(5, "mat")

    @llvm.struct_type(ctx_name)
    class _ctx:
        arg1: spec.dtype_ctor
        arg2: spec.dtype_ctor
        arg3: spec.dtype_ctor
        res:  spec.dtype_ctor
        vec1: arr5_ft.ref
        vec2: arr5_ft.ref
        vec3: arr5_ft.ref
        mat1: mat_ft.ref
        mat2: mat_ft.ref
        mat3: mat_ft.ref

    return _ctx


def _sample_body(spec, ctx):
    arg1 = ctx["arg1"].load()
    arg2 = ctx["arg2"].load()
    arg3 = ctx["arg3"].load()
    output = ctx["res"]
    c1 = spec.value_ctor(101)
    c2 = spec.value_ctor(999)
    res = arg1 + arg2
    res2 = res + c1
    res3 = res2 + c2
    res4 = res2 + arg3
    res5 = res3 + res4
    output.store(res5)


def _vector_add_body(ctx):
    vec1 = ctx["vec1"]
    vec2 = ctx["vec2"]
    vec3 = ctx["vec3"]
    output = ctx["res"]
    for i in range(5):
        llvm.FunctionContext.fence(f"iter_{i}")
        sum_v = vec1[i].load() + vec2[i].load()
        vec3[i].store(sum_v)
        output.store(sum_v)


def _matrix_add_body(ctx):
    mat1 = ctx["mat1"]
    mat2 = ctx["mat2"]
    mat3 = ctx["mat3"]
    for i in range(5):
        for j in range(5):
            sum_v = mat1[i][j].load() + mat2[i][j].load()
            mat3[i][j].store(sum_v)


def _run_addition_for_spec(spec, ctx_name, tc):
    ctx_type = _mk_ctx_type(spec, ctx_name)
    jit = llvm.Executor(ctx_type)
    cursor = llvm.Cursor(f"pointer_op_{spec.name}", ctx_type)

    @llvm.cursor_module(jit, cursor)
    def _build():
        def sample_fn(ctx):
            _sample_body(spec, ctx)
        sample_fn.__name__ = f"sample_fn_name_{spec.name}"
        llvm.module_fn(jit)(sample_fn)

        def vec_add(ctx):
            _vector_add_body(ctx)
        vec_add.__name__ = f"vector_addition_{spec.name}"
        llvm.module_fn(jit)(vec_add)

        def mat_add(ctx):
            _matrix_add_body(ctx)
        mat_add.__name__ = f"matrix_addition_{spec.name}"
        llvm.module_fn(jit)(mat_add)

    ns = jit.get_global_namespace()
    ctx_struct = ns.struct_info(ctx_name)

    set_by_name = getattr(llvm.RuntimeObject, spec.set_by_name)
    get_by_name = getattr(llvm.RuntimeObject, spec.get_by_name)
    set_by_index = getattr(llvm.RuntimeObject, spec.set_by_index)
    get_by_index = getattr(llvm.RuntimeObject, spec.get_by_index)

    fn = ns.event_fn_info(f"sample_fn_name_{spec.name}")
    for i in range(10):
        obj = llvm.RuntimeObject.from_type(ctx_struct)
        obj.allocate()
        set_by_name(obj, "arg1", i)
        set_by_name(obj, "arg2", i + 1)
        set_by_name(obj, "arg3", i + 2)
        obj.freeze()
        fn.bind(obj).on_event()
        res = i + (i + 1)
        res2 = res + 101
        res3 = res2 + 999
        res4 = res2 + (i + 2)
        res5 = res3 + res4
        if spec.name == "uint32":
            res5 = res5 & 0xFFFFFFFF
        elif spec.name == "uint64":
            res5 = res5 & 0xFFFFFFFFFFFFFFFF
        tc.assertEqual(get_by_name(obj, "res"), res5,
                       f"{spec.name} sample i={i}")

    fn = ns.event_fn_info(f"vector_addition_{spec.name}")
    for i in range(5):
        obj = llvm.RuntimeObject.from_type(ctx_struct)
        obj.allocate()
        arr_type = spec.dtype_ctor("").array(5)
        vec1 = llvm.RuntimeObject.from_type(arr_type)
        vec2 = llvm.RuntimeObject.from_type(arr_type)
        vec3 = llvm.RuntimeObject.from_type(arr_type)
        for j in range(5):
            set_by_index(vec1, j, i * 100 + j)
            set_by_index(vec2, j, i * 100 + 10 * j)
            set_by_index(vec3, j, 0)
        obj.set_object("vec1", vec1)
        obj.set_object("vec2", vec2)
        obj.set_object("vec3", vec3)
        obj.freeze()
        fn.bind(obj).on_event()
        for j in range(5):
            want = (i * 100 + j) + (i * 100 + 10 * j)
            if spec.name == "uint32":
                want = want & 0xFFFFFFFF
            elif spec.name == "uint64":
                want = want & 0xFFFFFFFFFFFFFFFF
            tc.assertEqual(get_by_index(vec3, j), want,
                           f"{spec.name} vec_add i={i} j={j}")

    fn = ns.event_fn_info(f"matrix_addition_{spec.name}")
    elem_type = spec.dtype_ctor("")
    mat_row_ptr_arr_type = elem_type.array(5).ref().array(5)
    for _trial in range(5):
        obj = llvm.RuntimeObject.from_type(ctx_struct)
        obj.allocate()
        mat1 = llvm.RuntimeObject.from_type(mat_row_ptr_arr_type)
        mat2 = llvm.RuntimeObject.from_type(mat_row_ptr_arr_type)
        mat3 = llvm.RuntimeObject.from_type(mat_row_ptr_arr_type)
        for j in range(5):
            row1 = llvm.RuntimeObject.from_type(elem_type.array(5))
            row2 = llvm.RuntimeObject.from_type(elem_type.array(5))
            row3 = llvm.RuntimeObject.from_type(elem_type.array(5))
            for k in range(5):
                set_by_index(row1, k, k * 100 + j)
                set_by_index(row2, k, k * 100 + 10 * j)
                set_by_index(row3, k, 0)
            mat1.set_object_at(j, row1)
            mat2.set_object_at(j, row2)
            mat3.set_object_at(j, row3)
        obj.set_object("mat1", mat1)
        obj.set_object("mat2", mat2)
        obj.set_object("mat3", mat3)
        obj.freeze()
        fn.bind(obj).on_event()
        for j in range(5):
            row3 = mat3.get_object_at(j)
            for k in range(5):
                want = (k * 100 + j) + (k * 100 + 10 * j)
                if spec.name == "uint32":
                    want = want & 0xFFFFFFFF
                elif spec.name == "uint64":
                    want = want & 0xFFFFFFFFFFFFFFFF
                tc.assertEqual(get_by_index(row3, k), want,
                               f"{spec.name} mat_add j={j} k={k}")


class TestLinearAlgebra(unittest.TestCase):
    def test_addition(self):
        for spec in _make_specs():
            _run_addition_for_spec(spec, f"{spec.name}_ctx", self)

    def test_dot_product_matmul_10x10(self):
        N = 10
        row_ft = llvm.DType.i32().array(N)
        mat_ft = row_ft.ref().array(N)

        @llvm.struct_type
        class matmul_dot_ctx:
            mat1: mat_ft.ref
            mat2: mat_ft.ref
            mat3: mat_ft.ref
            row_idx: llvm.DType.i32
            col_idx: llvm.DType.i32

        jit = llvm.Executor(matmul_dot_ctx)
        cursor = llvm.Cursor("matmul_dot_10", matmul_dot_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def dot_product_10(ctx):
                mat1 = ctx["mat1"]
                mat2 = ctx["mat2"]
                row_idx = ctx["row_idx"].load()
                col_idx = ctx["col_idx"].load()
                sum_v = llvm.Value.from_int32(0)
                for k in range(N):
                    sum_v = sum_v + (
                        mat1[row_idx][k].load() * mat2[k][col_idx].load()
                    )
                return sum_v

            @llvm.module_fn(jit)
            def matmul_dot_fn(ctx):
                mat3 = ctx["mat3"]
                for i in range(N):
                    for j in range(N):
                        llvm.FunctionContext.fence(f"matmul_{i}_{j}")
                        ctx["row_idx"].store(llvm.Value.from_int32(i))
                        ctx["col_idx"].store(llvm.Value.from_int32(j))
                        dot_val = dot_product_10.call_fn()
                        mat3[i][j].store(dot_val)

        ns = jit.get_global_namespace()
        matmul_fn = ns.event_fn_info("matmul_dot_fn")

        row_type = llvm.DType.i32().array(N)
        mat_type = row_type.ref().array(N)
        obj = llvm.RuntimeObject.from_type(matmul_dot_ctx)
        obj.allocate()
        mat1 = llvm.RuntimeObject.from_type(mat_type)
        mat2 = llvm.RuntimeObject.from_type(mat_type)
        mat3 = llvm.RuntimeObject.from_type(mat_type)
        mat3.allocate()
        for i in range(N):
            row1 = llvm.RuntimeObject.from_type(row_type)
            row2 = llvm.RuntimeObject.from_type(row_type)
            for j in range(N):
                row1.set_int32_at(j, i * N + j + 1)
                row2.set_int32_at(j, (i + 1) * (j + 1))
            mat1.set_object_at(i, row1)
            mat2.set_object_at(i, row2)
        obj.set_object("mat1", mat1)
        obj.set_object("mat2", mat2)
        obj.set_object("mat3", mat3)
        obj.freeze()
        res = matmul_fn.bind(obj).on_event()
        self.assertNotEqual(res, -1)
        for i in range(N):
            row3 = mat3.get_object_at(i)
            r1 = mat1.get_object_at(i)
            for j in range(N):
                expected = 0
                for k in range(N):
                    r2 = mat2.get_object_at(k)
                    expected += r1.get_int32_at(k) * r2.get_int32_at(j)
                self.assertEqual(row3.get_int32_at(j), expected,
                                 f"10x10[{i}][{j}]")

    def test_multiplication(self):
        N = 5
        row_ft = llvm.DType.i32().array(N)
        mat_ft = row_ft.ref().array(N)

        @llvm.struct_type
        class matmul_ctx:
            mat1: mat_ft.ref
            mat2: mat_ft.ref
            mat3: mat_ft.ref

        jit = llvm.Executor(matmul_ctx)
        cursor = llvm.Cursor("matmul", matmul_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def matmul_fn(ctx):
                mat1 = ctx["mat1"]
                mat2 = ctx["mat2"]
                mat3 = ctx["mat3"]
                for i in range(N):
                    for j in range(N):
                        dot = llvm.Value.from_int32(0)
                        for k in range(N):
                            dot = dot + mat1[i][k].load() * mat2[k][j].load()
                        mat3[i][j].store(dot)

        ns = jit.get_global_namespace()
        matmul_fn = ns.event_fn_info("matmul_fn")

        row_type = llvm.DType.i32().array(N)
        mat_type = row_type.ref().array(N)
        obj = llvm.RuntimeObject.from_type(matmul_ctx)
        obj.allocate()
        mat1 = llvm.RuntimeObject.from_type(mat_type)
        mat2 = llvm.RuntimeObject.from_type(mat_type)
        mat3 = llvm.RuntimeObject.from_type(mat_type)
        mat3.allocate()
        for i in range(N):
            row1 = llvm.RuntimeObject.from_type(row_type)
            row2 = llvm.RuntimeObject.from_type(row_type)
            for j in range(N):
                row1.set_int32_at(j, i * N + j + 1)
                row2.set_int32_at(j, (i + 1) * (j + 1))
            mat1.set_object_at(i, row1)
            mat2.set_object_at(i, row2)
        obj.set_object("mat1", mat1)
        obj.set_object("mat2", mat2)
        obj.set_object("mat3", mat3)
        obj.freeze()
        res = matmul_fn.bind(obj).on_event()
        self.assertNotEqual(res, -1)

        expected = [
            [55, 110, 165, 220, 275],
            [130, 260, 390, 520, 650],
            [205, 410, 615, 820, 1025],
            [280, 560, 840, 1120, 1400],
            [355, 710, 1065, 1420, 1775],
        ]
        for i in range(5):
            row = mat3.get_object_at(i)
            for j in range(5):
                self.assertEqual(row.get_int32_at(j), expected[i][j],
                                 f"mat3[{i}][{j}]")

    def test_multiplication_dynamic(self):
        MAX_N = 10
        row_ft = llvm.DType.i32().array(MAX_N)
        mat_ft = row_ft.ref().array(MAX_N)

        @llvm.struct_type
        class mat_ctx:
            matA: mat_ft.ref
            matB: mat_ft.ref
            matC: mat_ft.ref
            size: llvm.DType.i32

        jit = llvm.Executor(mat_ctx)
        cursor = llvm.Cursor("mat_dynamic_ops", mat_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def matrix_add(ctx):
                matA = ctx["matA"]
                matB = ctx["matB"]
                matC = ctx["matC"]
                size = ctx["size"].load()
                for i in range(MAX_N):
                    for j in range(MAX_N):
                        llvm.FunctionContext.fence(f"add_{i}_{j}")
                        i_in = llvm.Value.from_int32(i) < size
                        j_in = llvm.Value.from_int32(j) < size
                        in_bounds = i_in.cond(j_in, llvm.Value.from_bool(False))
                        sum_v = matA[i][j].load() + matB[i][j].load()
                        existing = matC[i][j].load()
                        matC[i][j].store(in_bounds.cond(sum_v, existing))

            @llvm.module_fn(jit)
            def matrix_mul(ctx):
                matA = ctx["matA"]
                matB = ctx["matB"]
                matC = ctx["matC"]
                size = ctx["size"].load()
                for i in range(MAX_N):
                    for j in range(MAX_N):
                        llvm.FunctionContext.fence(f"mul_{i}_{j}")
                        i_in = llvm.Value.from_int32(i) < size
                        j_in = llvm.Value.from_int32(j) < size
                        in_bounds = i_in.cond(j_in, llvm.Value.from_bool(False))
                        dot = llvm.Value.from_int32(0)
                        zero = llvm.Value.from_int32(0)
                        for k in range(MAX_N):
                            k_in = llvm.Value.from_int32(k) < size
                            product = matA[i][k].load() * matB[k][j].load()
                            dot = dot + k_in.cond(product, zero)
                        existing = matC[i][j].load()
                        matC[i][j].store(in_bounds.cond(dot, existing))

        ns = jit.get_global_namespace()
        add_fn = ns.event_fn_info("matrix_add")
        mul_fn = ns.event_fn_info("matrix_mul")

        row_type = llvm.DType.i32().array(MAX_N)
        mat_type = row_type.ref().array(MAX_N)

        def make_matrix(data, size):
            mat = llvm.RuntimeObject.from_type(mat_type)
            for i in range(10):
                row = llvm.RuntimeObject.from_type(row_type)
                for j in range(size):
                    if i < size:
                        row.set_int32_at(j, data[i][j])
                mat.set_object_at(i, row)
            return mat

        def make_output_matrix():
            m = llvm.RuntimeObject.from_type(mat_type)
            m.allocate()
            return m

        def run_add(size, dataA, dataB):
            obj = llvm.RuntimeObject.from_type(mat_ctx)
            obj.allocate()
            matC = make_output_matrix()
            obj.set_object("matA", make_matrix(dataA, size))
            obj.set_object("matB", make_matrix(dataB, size))
            obj.set_object("matC", matC)
            obj.set_int32("size", size)
            obj.freeze()
            add_fn.bind(obj).on_event()
            for i in range(size):
                row = matC.get_object_at(i)
                for j in range(size):
                    self.assertEqual(row.get_int32_at(j),
                                     dataA[i][j] + dataB[i][j])

        def run_mul(size, dataA, dataB):
            obj = llvm.RuntimeObject.from_type(mat_ctx)
            obj.allocate()
            matC = make_output_matrix()
            obj.set_object("matA", make_matrix(dataA, size))
            obj.set_object("matB", make_matrix(dataB, size))
            obj.set_object("matC", matC)
            obj.set_int32("size", size)
            obj.freeze()
            mul_fn.bind(obj).on_event()
            for i in range(size):
                row = matC.get_object_at(i)
                for j in range(size):
                    expected = 0
                    for k in range(size):
                        expected += dataA[i][k] * dataB[k][j]
                    self.assertEqual(row.get_int32_at(j), expected)

        def pad(rows, n):
            out = [[0] * 10 for _ in range(10)]
            for i, r in enumerate(rows):
                for j, v in enumerate(r):
                    out[i][j] = v
            return out

        a3 = pad([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3)
        b3 = pad([[9, 8, 7], [6, 5, 4], [3, 2, 1]], 3)
        run_add(3, a3, b3)
        run_mul(3, a3, b3)

        a5 = pad([
            [1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15],
            [16, 17, 18, 19, 20], [21, 22, 23, 24, 25],
        ], 5)
        b5 = pad([
            [25, 24, 23, 22, 21], [20, 19, 18, 17, 16], [15, 14, 13, 12, 11],
            [10, 9, 8, 7, 6], [5, 4, 3, 2, 1],
        ], 5)
        run_add(5, a5, b5)
        run_mul(5, a5, b5)


if __name__ == "__main__":
    unittest.main()
