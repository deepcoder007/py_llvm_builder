"""Mirror of src/unit_tests/test_executor_unload.x.cpp.

Exercises the tracked-package lifecycle on the Executor:
  1. add_package_tracked + remove_package after binding drops symbols
  2. remove_package on a package that was never invoked still succeeds
  3. double remove_package marks an error / returns False
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi import ffi


def _make_ctx_type(name):
    @llvm.struct_type(name)
    class _Ctx:
        x: llvm.DType.i32
    return _Ctx


def _make_verify_ctx_type(name):
    fn_ft = llvm.DType.fn()

    @llvm.struct_type(name)
    class _Ctx:
        x: llvm.DType.i32
        verify_fn_ptr: fn_ft.ref
    return _Ctx


def _make_trivial_package(jit, ctx_type, fn_name):
    cursor = llvm.Cursor(fn_name + "_cursor", ctx_type)

    @llvm.cursor_module(jit, cursor, finalize=False)
    def _build():
        def fn(ctx):
            ctx["x"].store(llvm.Value.from_int32(7))
        fn.__name__ = fn_name
        llvm.module_fn(jit)(fn)

    pkg = llvm.Package(ctx_type)
    pkg.add(cursor)
    cursor.cleanup()
    return pkg


def _make_verify_package(jit, ctx_type, fn_name):
    cursor = llvm.Cursor(fn_name + "_cursor", ctx_type)

    @llvm.cursor_module(jit, cursor, finalize=False)
    def _build():
        def fn(ctx):
            ctx["verify_fn_ptr"].call_fn()
        fn.__name__ = fn_name
        llvm.module_fn(jit)(fn)

    pkg = llvm.Package(ctx_type)
    pkg.add(cursor)
    cursor.cleanup()
    return pkg


class TestExecutorUnload(unittest.TestCase):
    def test_1_remove_after_bind_drops_symbols(self):
        ctx_type = _make_ctx_type("ul_args_basic")
        jit = llvm.Executor(ctx_type)
        pkg = _make_trivial_package(jit, ctx_type, "ulOnly")

        loaded = jit.add_package_tracked(pkg)
        self.assertTrue(loaded.is_valid())
        self.assertTrue(jit.contains_symbol_definition("ulOnly"))

        ns = jit.get_global_namespace()
        self.assertFalse(ns.event_fn_info("ulOnly")._has_error())

        self.assertTrue(jit.remove_package(loaded))
        self.assertFalse(loaded.is_valid())
        self.assertFalse(jit.contains_symbol_definition("ulOnly"))

        ns2 = jit.get_global_namespace()
        self.assertTrue(ns2.event_fn_info("ulOnly")._has_error())

    def test_2_remove_pre_bind_succeeds(self):
        ctx_type = _make_ctx_type("ul_args_pre")
        jit = llvm.Executor(ctx_type)
        pkg = _make_trivial_package(jit, ctx_type, "ulPre")

        loaded = jit.add_package_tracked(pkg)
        self.assertTrue(loaded.is_valid())

        self.assertTrue(jit.remove_package(loaded))
        self.assertFalse(loaded.is_valid())

    def test_3_double_remove_marks_error(self):
        ctx_type = _make_ctx_type("ul_args_dbl")
        jit = llvm.Executor(ctx_type)
        pkg = _make_trivial_package(jit, ctx_type, "ulDbl")

        loaded = jit.add_package_tracked(pkg)
        self.assertTrue(jit.remove_package(loaded))
        self.assertFalse(jit._has_error())

        self.assertFalse(jit.remove_package(loaded))
        self.assertTrue(jit._has_error())

    def test_4_cached_event_fn_invalidated_on_remove(self):
        ctx_type = _make_ctx_type("ul_args_cached")
        jit = llvm.Executor(ctx_type)
        pkg = _make_trivial_package(jit, ctx_type, "ulCached")

        loaded = jit.add_package_tracked(pkg)
        self.assertTrue(loaded.is_valid())
        self.assertFalse(jit._has_error())

        cached_fn = jit.get_global_namespace().event_fn_info("ulCached")
        self.assertFalse(cached_fn._has_error())

        self.assertTrue(jit.remove_package(loaded))
        self.assertFalse(jit._has_error())

        llvm.ErrorContext.clear()
        obj = llvm.RuntimeObject.from_type(ctx_type)
        obj.set_int32("x", 0)
        obj.freeze()
        self.assertEqual(cached_fn.bind(obj).on_event(), -1)
        self.assertTrue(llvm.ErrorContext.has_error())
        llvm.ErrorContext.clear()

    def test_5_current_event_object_via_tls(self):
        # Before any on_event, no Object is in flight on this thread —
        # current_event_object() returns an Object with has_error() set.
        no_obj_h = llvm.lib.lb_event_fn_current_event_object()
        self.assertNotEqual(no_obj_h, ffi.NULL)
        self.assertTrue(llvm.RuntimeObject(_ptr=no_obj_h)._has_error())
        llvm.ErrorContext.clear()

        ctx_type = _make_verify_ctx_type("ul_args_tls")
        jit = llvm.Executor(ctx_type)
        pkg = _make_verify_package(jit, ctx_type, "ulTls")

        loaded = jit.add_package_tracked(pkg)
        self.assertTrue(loaded.is_valid())
        self.assertFalse(jit._has_error())

        ev = jit.get_global_namespace().event_fn_info("ulTls")
        self.assertFalse(ev._has_error())

        state = {"call_count": 0, "obj_was_valid": False}

        def verify_callback(rt_obj):
            state["call_count"] += 1
            if rt_obj._has_error():
                return -1
            state["obj_was_valid"] = True
            x = rt_obj.get_int32("x")
            rt_obj.set_int32("x", x * 2)
            return 0

        obj = llvm.RuntimeObject.from_type(ctx_type)
        obj.set_int32("x", 21)
        obj.set_fn("verify_fn_ptr", verify_callback)
        obj.freeze()

        self.assertEqual(ev.bind(obj).on_event(), 0)
        self.assertEqual(state["call_count"], 1)
        self.assertTrue(state["obj_was_valid"])
        self.assertEqual(obj.get_int32("x"), 42)

        post_h = llvm.lib.lb_event_fn_current_event_object()
        self.assertTrue(llvm.RuntimeObject(_ptr=post_h)._has_error())
        llvm.ErrorContext.clear()


if __name__ == "__main__":
    unittest.main()
