#!/usr/bin/env python3

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class ValueDiddleTest(unittest.TestCase):
    def setUp(self):
        llvm.ErrorContext.clear()

    # The spec example verbatim:
    #   v = 1; v.diddle(100)
    #   c.store(v + 100)   -> 200, the effect is inside the region
    #   e = v + 1          -> computed, never committed
    #   v.clear_diddle()
    #   d.store(v + 100)   -> 101, the original v
    #   f.store(e)         -> 2,   e re-reads the original v
    def test_spec_example(self):
        @llvm.struct_type
        class diddle_spec_ctx:
            c: llvm.DType.i64
            d: llvm.DType.i64
            f: llvm.DType.i64

        jit = llvm.Executor(diddle_spec_ctx)
        cursor = llvm.Cursor("diddle_spec", diddle_spec_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def diddle_spec_fn(ctx):
                v = llvm.Value.from_int64(1)
                v.diddle(llvm.Value.from_int64(100))
                ctx["c"].store(v + llvm.Value.from_int64(100))
                e = v + llvm.Value.from_int64(1)
                v.clear_diddle()
                ctx["d"].store(v + llvm.Value.from_int64(100))
                ctx["f"].store(e)

        ns = jit.get_global_namespace()
        args = ns.struct_info("diddle_spec_ctx")
        fn = ns.event_fn_info("diddle_spec_fn")
        o = llvm.RuntimeObject.from_type(args)
        o.allocate()
        o.freeze()
        fn.bind(o).on_event()
        self.assertEqual(o.get_int64("c"), 200)
        self.assertEqual(o.get_int64("d"), 101)
        self.assertEqual(o.get_int64("f"), 2)
        self.assertFalse(llvm.ErrorContext.has_error())

    # Same shape, but e is a stack cell. Writing the cell is itself an effect, so
    # it captures the diddled value and survives the clear: f == 101, not 2.
    def test_cell_captures_the_diddle(self):
        @llvm.struct_type
        class diddle_cell_ctx:
            c: llvm.DType.i64
            d: llvm.DType.i64
            f: llvm.DType.i64

        jit = llvm.Executor(diddle_cell_ctx)
        cursor = llvm.Cursor("diddle_cell", diddle_cell_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def diddle_cell_fn(ctx):
                v = llvm.Value.from_int64(1)
                e_cell = llvm.Value.mk_stack_var(llvm.DType.i64())
                v.diddle(llvm.Value.from_int64(100))
                ctx["c"].store(v + llvm.Value.from_int64(100))
                e_cell.store(v + llvm.Value.from_int64(1))
                v.clear_diddle()
                ctx["d"].store(v + llvm.Value.from_int64(100))
                ctx["f"].store(e_cell.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("diddle_cell_ctx")
        fn = ns.event_fn_info("diddle_cell_fn")
        o = llvm.RuntimeObject.from_type(args)
        o.allocate()
        o.freeze()
        fn.bind(o).on_event()
        self.assertEqual(o.get_int64("c"), 200)
        self.assertEqual(o.get_int64("d"), 101)
        self.assertEqual(o.get_int64("f"), 101)
        self.assertFalse(llvm.ErrorContext.has_error())

    # A type mismatch is refused through the error context and leaves the handle
    # undiddled. Refs must agree on the pointee, and a ref never matches a scalar.
    def test_type_mismatch_rejected(self):
        @llvm.struct_type
        class diddle_type_ctx:
            c: llvm.DType.i64
            d: llvm.DType.i64
            small: llvm.DType.i32

        jit = llvm.Executor(diddle_type_ctx)
        cursor = llvm.Cursor("diddle_type", diddle_type_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def diddle_type_fn(ctx):
                v = llvm.Value.from_int64(1)
                v.diddle(llvm.Value.from_int32(2))
                self.assertTrue(llvm.ErrorContext.has_error())
                llvm.ErrorContext.clear()
                ctx["c"].store(v)               # still the original
                self.assertFalse(llvm.ErrorContext.has_error())

                big = ctx["d"]
                big.diddle(ctx["small"])        # ref<i64> vs ref<i32>
                self.assertTrue(llvm.ErrorContext.has_error())
                llvm.ErrorContext.clear()

                big.diddle(llvm.Value.from_int64(3))    # ref<i64> vs bare i64
                self.assertTrue(llvm.ErrorContext.has_error())
                llvm.ErrorContext.clear()

                # Same-typed but differently named ref fields are compatible.
                c_ref = ctx["c"]
                c_ref.diddle(ctx["d"])
                self.assertFalse(llvm.ErrorContext.has_error())
                c_ref.clear_diddle()

        ns = jit.get_global_namespace()
        args = ns.struct_info("diddle_type_ctx")
        fn = ns.event_fn_info("diddle_type_fn")
        o = llvm.RuntimeObject.from_type(args)
        o.allocate()
        o.freeze()
        fn.bind(o).on_event()
        self.assertEqual(o.get_int64("c"), 1)
        self.assertFalse(llvm.ErrorContext.has_error())


if __name__ == "__main__":
    unittest.main()
