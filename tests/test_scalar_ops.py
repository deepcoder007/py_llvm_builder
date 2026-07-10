#!/usr/bin/env python3
# Smoke test for the Tier-1 scalar ops exposed through the Python binding.

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class ScalarOpsTest(unittest.TestCase):
    def test_scalar_ops(self):
        @llvm.struct_type
        class sops_args:
            a: llvm.DType.f64
            b: llvm.DType.f64
            lo: llvm.DType.f64
            hi: llvm.DType.f64
            o_min: llvm.DType.f64
            o_max: llvm.DType.f64
            o_floor: llvm.DType.f64
            o_ceil: llvm.DType.f64
            o_abs: llvm.DType.f64
            o_clamp: llvm.DType.f64
            o_pow: llvm.DType.f64
            x: llvm.DType.i32
            y: llvm.DType.i32
            o_and: llvm.DType.i32
            o_or: llvm.DType.i32
            o_xor: llvm.DType.i32
            o_shr: llvm.DType.i32
            o_not: llvm.DType.i32

        jit = llvm.Executor(sops_args)
        cursor = llvm.Cursor("sops", sops_args)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def sops_fn(ctx):
                a = ctx["a"].load()
                b = ctx["b"].load()
                ctx["o_min"].store(a.min(b))
                ctx["o_max"].store(a.max(b))
                ctx["o_floor"].store(a.floor())
                ctx["o_ceil"].store(a.ceil())
                ctx["o_abs"].store(a.abs())
                ctx["o_clamp"].store(a.clamp(ctx["lo"].load(), ctx["hi"].load()))
                ctx["o_pow"].store(a.pow(b))
                x = ctx["x"].load()
                y = ctx["y"].load()
                ctx["o_and"].store(x.bit_and(y))
                ctx["o_or"].store(x.bit_or(y))
                ctx["o_xor"].store(x.bit_xor(y))
                ctx["o_shr"].store(x.shr(y))
                ctx["o_not"].store(x.bit_not())

        ns = jit.get_global_namespace()
        args = ns.struct_info("sops_args")
        fn = ns.event_fn_info("sops_fn")

        cases = [(-2.5, 3.0, -1.0, 1.0, -12, 3), (2.4, 0.5, 1.0, 2.0, 255, 4)]
        for a, b, lo, hi, x, y in cases:
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            obj.set_float64("a", a)
            obj.set_float64("b", b)
            obj.set_float64("lo", lo)
            obj.set_float64("hi", hi)
            obj.set_int32("x", x)
            obj.set_int32("y", y)
            obj.freeze()
            fn.bind(obj).on_event()

            self.assertAlmostEqual(obj.get_float64("o_min"), min(a, b))
            self.assertAlmostEqual(obj.get_float64("o_max"), max(a, b))
            self.assertAlmostEqual(obj.get_float64("o_floor"), math.floor(a))
            self.assertAlmostEqual(obj.get_float64("o_ceil"), math.ceil(a))
            self.assertAlmostEqual(obj.get_float64("o_abs"), abs(a))
            self.assertAlmostEqual(obj.get_float64("o_clamp"), min(max(a, lo), hi))
            self.assertAlmostEqual(obj.get_float64("o_pow"), a ** b)
            self.assertEqual(obj.get_int32("o_and"), x & y)
            self.assertEqual(obj.get_int32("o_or"), x | y)
            self.assertEqual(obj.get_int32("o_xor"), x ^ y)
            self.assertEqual(obj.get_int32("o_shr"), x >> y)
            # ~x as a 32-bit signed value
            self.assertEqual(obj.get_int32("o_not"), ~x)


if __name__ == "__main__":
    unittest.main()
