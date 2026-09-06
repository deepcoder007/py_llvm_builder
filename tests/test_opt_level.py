"""Backend codegen optimization level on the Executor (LbOptLevel).

  1. an Executor built the default way reports O0
  2. each of the four levels round-trips through opt_level()
  3. a function JITed through an O1 executor computes the same result
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _make_ctx_type(name):
    @llvm.struct_type(name)
    class _Ctx:
        lhs: llvm.DType.i32
        rhs: llvm.DType.i32
        out: llvm.DType.i32
    return _Ctx


class TestOptLevel(unittest.TestCase):
    def test_enum_values(self):
        self.assertEqual(int(llvm.OptLevel.O0), 0)
        self.assertEqual(int(llvm.OptLevel.O1), 1)
        self.assertEqual(int(llvm.OptLevel.O2), 2)
        self.assertEqual(int(llvm.OptLevel.O3), 3)

    def test_default_executor_is_o0(self):
        ctx_type = _make_ctx_type("opt_default_ctx")
        jit = llvm.Executor(ctx_type)
        self.assertEqual(jit.opt_level(), llvm.OptLevel.O0)
        self.assertFalse(jit.enable_debug())

    def test_each_level_round_trips(self):
        for level in (llvm.OptLevel.O0, llvm.OptLevel.O1,
                      llvm.OptLevel.O2, llvm.OptLevel.O3):
            with self.subTest(level=level):
                ctx_type = _make_ctx_type(f"opt_rt_ctx_{int(level)}")
                jit = llvm.Executor(ctx_type, opt=level)
                self.assertEqual(jit.opt_level(), level)
                self.assertFalse(jit.enable_debug())

    def test_debug_flag_survives_opt_level(self):
        ctx_type = _make_ctx_type("opt_debug_ctx")
        jit = llvm.Executor(ctx_type, enable_debug=True, opt=llvm.OptLevel.O2)
        self.assertEqual(jit.opt_level(), llvm.OptLevel.O2)
        self.assertTrue(jit.enable_debug())

    def test_compiled_fn_runs_at_o1(self):
        ctx_type = _make_ctx_type("opt_run_ctx")
        jit = llvm.Executor(ctx_type, opt=llvm.OptLevel.O1)
        self.assertEqual(jit.opt_level(), llvm.OptLevel.O1)
        cursor = llvm.Cursor("opt_run_cursor", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def opt_run_fn(ctx):
                ctx["out"].store(ctx["lhs"].load() * ctx["rhs"].load())

        ns = jit.get_global_namespace()
        struct_info = ns.struct_info("opt_run_ctx")
        opt_run_fn = ns.event_fn_info("opt_run_fn")
        for i in range(10):
            obj = llvm.RuntimeObject.from_type(struct_info)
            obj.set_int32("lhs", i)
            obj.set_int32("rhs", i + 3)
            obj.freeze()
            opt_run_fn.bind(obj).on_event()
            self.assertEqual(obj.get_int32("out"), i * (i + 3))


if __name__ == "__main__":
    unittest.main()
