"""IEEE half-precision (f16) scalar support.

Exercises the new `DType.f16` / `Value.from_float16` end to end: f16 struct and
array fields, f16 constants and arithmetic (lowered to LLVM `half`), f16<->f32
casts, scalar get/set, and zero-copy numpy `float16` round-trips. Half math is
checked against numpy's own float16 (both round to IEEE half), so results match
bit-for-bit.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import llvm_builder_cffi as llvm


class TestF16(unittest.TestCase):
    def test_dtype_properties(self):
        t = llvm.DType.f16("x")
        self.assertEqual(t.name(), "x")
        self.assertTrue(t.is_float())
        self.assertTrue(t.is_scalar())
        self.assertEqual(t.field_size(), 2)

    def test_numpy_dtype_mapping(self):
        from llvm_builder_cffi.executor import _numpy_dtype_for_scalar
        self.assertEqual(_numpy_dtype_for_scalar(llvm.DType.f16()),
                         np.dtype(np.float16))

    def test_affine_matches_numpy_half(self):
        # out[i] = in[i] * scale + 0.5, all in half precision.
        n = 6
        f16 = llvm.DType.f16
        arr_ft = f16().array(n)
        ctx_ft = llvm.DType.mk_struct(
            "f16_affine_ctx",
            [arr_ft.ref("inp"), arr_ft.ref("out"), f16("scale")])

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("f16_affine", ctx_ft)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def affine(ctx):
                inp, out = ctx["inp"], ctx["out"]
                scale = ctx["scale"].load()
                half = llvm.Value.from_float16(0.5)
                for i in range(n):
                    out[i].store(inp[i].load() * scale + half)

        ns = jit.get_global_namespace()
        fn = ns.event_fn_info("affine")
        ctx_def = ns.struct_info("f16_affine_ctx")

        a = np.array([1.0, -2.0, 0.5, 3.25, -0.75, 10.0], dtype=np.float16)
        o = np.zeros(n, dtype=np.float16)
        obj = llvm.RuntimeObject.from_type(ctx_def)
        obj.allocate()
        obj.set_object("inp", llvm.RuntimeObject.from_numpy(arr_ft, a))
        obj.set_object("out", llvm.RuntimeObject.from_numpy(arr_ft, o))
        obj.set_float16("scale", 1.5)
        obj.freeze()
        fn.bind(obj).on_event()

        want = (a * np.float16(1.5) + np.float16(0.5)).astype(np.float16)
        np.testing.assert_array_equal(o, want)
        self.assertEqual(obj.get_float16("scale"), np.float16(1.5))

    def test_f16_f32_cast_roundtrip(self):
        # Read f16, widen to f32, scale, narrow back to f16.
        n = 4
        f16 = llvm.DType.f16
        f32 = llvm.DType.f32
        in_ft = f16().array(n)
        out_ft = f16().array(n)
        ctx_ft = llvm.DType.mk_struct(
            "f16_cast_ctx", [in_ft.ref("inp"), out_ft.ref("out")])

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("f16_cast", ctx_ft)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def widen_scale(ctx):
                inp, out = ctx["inp"], ctx["out"]
                three = llvm.Value.from_float32(3.0)
                for i in range(n):
                    wide = inp[i].load().cast(f32())   # half -> float
                    out[i].store((wide * three).cast(f16()))  # float -> half

        ns = jit.get_global_namespace()
        fn = ns.event_fn_info("widen_scale")
        ctx_def = ns.struct_info("f16_cast_ctx")

        a = np.array([1.5, -2.0, 0.25, 4.0], dtype=np.float16)
        o = np.zeros(n, dtype=np.float16)
        obj = llvm.RuntimeObject.from_type(ctx_def)
        obj.allocate()
        obj.set_object("inp", llvm.RuntimeObject.from_numpy(in_ft, a))
        obj.set_object("out", llvm.RuntimeObject.from_numpy(out_ft, o))
        obj.freeze()
        fn.bind(obj).on_event()

        want = (a.astype(np.float32) * 3.0).astype(np.float16)
        np.testing.assert_array_equal(o, want)

    def test_array_scalar_accessors(self):
        n = 3
        arr_ft = llvm.DType.f16().array(n)
        obj = llvm.RuntimeObject.from_type(arr_ft)
        obj.allocate()
        for i, v in enumerate([1.5, -0.25, 2.0]):
            obj.set_float16_at(i, v)
        self.assertEqual([obj.get_float16_at(i) for i in range(n)],
                         [1.5, -0.25, 2.0])


if __name__ == "__main__":
    unittest.main()
