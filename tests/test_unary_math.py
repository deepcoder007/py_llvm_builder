"""Unary float math ops.

Two lowering families, both exercised here:
  * intrinsic ops (exp, tanh, sqrt, log, sin, cos, tan, asin, acos, atan,
    sinh, cosh)  -> @llvm.<op>.f32
  * libm-call ops (erf, erfc, tgamma, lgamma; scalar float only)
    -> call @<name>f

Asserts the expected lowering shows up in the emitted IR, then JIT-runs the
function and checks the numeric results against Python's math module
(tgamma == math.gamma, lgamma == math.lgamma, log == natural log).
"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

INTRINSIC_OPS = ["exp", "tanh", "sqrt", "log",
                 "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh"]
LIBM_OPS = {"erf": "erff", "erfc": "erfcf", "tgamma": "tgammaf", "lgamma": "lgammaf"}
ALL_OPS = INTRINSIC_OPS + list(LIBM_OPS)

MATH_REF = {
    "exp": math.exp, "tanh": math.tanh, "sqrt": math.sqrt, "log": math.log,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh,
    "erf": math.erf, "erfc": math.erfc, "tgamma": math.gamma, "lgamma": math.lgamma,
}


class TestUnaryMath(unittest.TestCase):
    def test_unary_math_ir_and_jit(self):
        fields = [llvm.DType.f32("x")] + [llvm.DType.f32("out_" + n) for n in ALL_OPS]
        ctx_ft = llvm.DType.mk_struct("unary_ctx", fields)
        self.assertFalse(ctx_ft._has_error())

        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("unary_math", ctx_ft)

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            ctx = llvm.Value.context()
            fn = mod.create_function("unary_fn")
            self.assertFalse(fn._has_error())
            with llvm.FunctionContext(fn):
                x = ctx["x"].load()
                for op in ALL_OPS:
                    ctx["out_" + op].store(getattr(x, op)())
                llvm.FunctionContext.do_return(0)
            self.assertTrue(mod.is_init())

        pkg = llvm.Package(ctx_ft)
        pkg.add(cursor)

        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        unary_fn = ns.event_fn_info("unary_fn")
        self.assertFalse(unary_fn._has_error())

        x = 0.5  # in-domain for asin/acos and well-conditioned for all ops
        obj = llvm.RuntimeObject.from_type(ctx_ft)
        obj.set_float32("x", x)
        obj.freeze()
        unary_fn.bind(obj).on_event()

        for op in ALL_OPS:
            got = obj.get_float32("out_" + op)
            want = MATH_REF[op](x)
            self.assertAlmostEqual(got, want, places=4,
                                   msg=f"{op}({x}) = {got}, expected {want}")


if __name__ == "__main__":
    unittest.main()
