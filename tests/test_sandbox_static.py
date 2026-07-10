"""Static-sandbox tests: op-allowlist policy + opt-in module verification."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi import ErrorContext, SandboxPolicy


class TestSandboxPolicy(unittest.TestCase):

    def _fnptr_ctx(self):
        fn_ref = llvm.DType.fn().ref

        @llvm.struct_type
        class fp_ctx:
            fptr: fn_ref
            out: llvm.DType.f64

        return fp_ctx

    def _array_ctx(self):
        row = llvm.DType.i32().array(8).ref

        @llvm.struct_type
        class arr_ctx:
            arr: row
            i: llvm.DType.i32
            out: llvm.DType.i32

        return arr_ctx

    def test_restrictive_blocks_indirect_call(self):
        ctx_t = self._fnptr_ctx()
        cursor = llvm.Cursor("sb_call", ctx_t)
        cursor.set_sandbox_policy(SandboxPolicy.restrictive())
        with llvm.CursorContext(cursor):
            fn = cursor.main_module().create_function("f")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                call = c["fptr"].call_fn()
                self.assertTrue(call._has_error())
                ErrorContext.clear()
                c["out"].store(llvm.Value.from_float64(0.0))
                llvm.FunctionContext.do_return(0)

    def test_restrictive_blocks_dynamic_index(self):
        ctx_t = self._array_ctx()
        cursor = llvm.Cursor("sb_idx", ctx_t)
        cursor.set_sandbox_policy(SandboxPolicy.restrictive())
        with llvm.CursorContext(cursor):
            fn = cursor.main_module().create_function("f")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                entry = c["arr"].entry(c["i"].load())
                self.assertTrue(entry._has_error())
                ErrorContext.clear()
                c["out"].store(llvm.Value.from_int32(0))
                llvm.FunctionContext.do_return(0)

    def test_permissive_allows_indirect_call(self):
        ctx_t = self._fnptr_ctx()
        cursor = llvm.Cursor("sb_perm", ctx_t)  # default = permissive
        with llvm.CursorContext(cursor):
            fn = cursor.main_module().create_function("f")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                call = c["fptr"].call_fn()
                self.assertFalse(call._has_error())
                c["out"].store(llvm.Value.from_float64(0.0))
                llvm.FunctionContext.do_return(0)


class TestVerifyModules(unittest.TestCase):

    def test_verify_modules_accepts_valid_and_runs(self):
        @llvm.struct_type
        class ctx_t:
            a: llvm.DType.i32
            b: llvm.DType.i32
            out: llvm.DType.i32

        jit = llvm.Executor(ctx_t)
        jit.set_verify_modules(True)   # strict verification on load
        cursor = llvm.Cursor("verify_ok", ctx_t)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def add_fn(c):
                c["out"].store(c["a"].load() + c["b"].load())
                return llvm.Value.from_int32(0)

        self.assertFalse(jit._has_error())
        ns = jit.get_global_namespace()
        obj = llvm.RuntimeObject.from_type(ctx_t)
        obj["a"] = 3
        obj["b"] = 4
        obj.freeze()
        ns.event_fn_info("add_fn").bind(obj).on_event()
        self.assertEqual(obj["out"], 7)


if __name__ == "__main__":
    unittest.main()
