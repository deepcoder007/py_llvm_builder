#!/usr/bin/env python3
"""Tests for the newly exported value.h / record.h / function.h surface:
categorical DType, Value.cond_select (categorical select), deriv / operand /
node_hash / lazy_load, Function.return_value / for_each_store, ValueMap
empty / clear, and DType encode / decode."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

KIND_LAZY_LOAD = 9
KIND_CATEGORICAL_SELECT = 17


class TestCategorical(unittest.TestCase):
    def test_dtype_categorical_introspection(self):
        sig = llvm.DType.categorical("signal", ["BUY", "SELL", "HOLD"])
        self.assertFalse(sig._has_error())
        self.assertTrue(sig.is_categorical())
        self.assertEqual(sig.scalar_kind(), llvm.ScalarKind.categorical)
        self.assertEqual(sig.num_categories(), 3)
        self.assertEqual(sig.category_label(0), "BUY")
        self.assertEqual(sig.category_label(1), "SELL")
        self.assertEqual(sig.category_label(2), "HOLD")

        # duplicate labels are rejected
        bad = llvm.DType.categorical("bad", ["X", "X"])
        self.assertTrue(bad._has_error())

        # encode / decode round-trip preserves the categorical field
        ctx_ft = llvm.DType.mk_struct("cat_ctx", [sig, llvm.DType.i32("px")])
        spec = ctx_ft.encode()
        self.assertTrue(spec)
        rebuilt = llvm.DType.decode(spec)
        self.assertFalse(rebuilt._has_error())
        sig_def = rebuilt.field_by_name("signal")
        self.assertTrue(sig_def.is_categorical())
        self.assertEqual(sig_def.num_categories(), 3)
        self.assertEqual(sig_def.category_label(2), "HOLD")
        self.assertTrue(sig_def.is_valid_struct_field())

    def test_cond_select_jit(self):
        ctx_ft = llvm.DType.mk_struct("cat_ctx", [
            llvm.DType.categorical("signal", ["BUY", "SELL", "HOLD"]),
            llvm.DType.i32("bid"),
            llvm.DType.i32("ask"),
            llvm.DType.i32("mid"),
            llvm.DType.i32("px"),
        ])
        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("cat", ctx_ft)

        captured = {}

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def cat_fn(ctx):
                sig = ctx["signal"].load()
                bid = ctx["bid"].load()
                ask = ctx["ask"].load()
                mid = ctx["mid"].load()
                picked = sig.cond_select([bid, ask, mid])
                self.assertFalse(picked._has_error())
                self.assertEqual(picked.kind(), KIND_CATEGORICAL_SELECT)
                # wrong arity -> error-state value
                self.assertTrue(sig.cond_select([bid, ask])._has_error())
                ctx["px"].store(picked)

            stores = []
            cat_fn.for_each_store(lambda v: stores.append(v.kind()))
            captured["stores"] = len(stores)
            captured["rv_ok"] = not cat_fn.return_value()._has_error()

        self.assertEqual(captured["stores"], 1)
        self.assertTrue(captured["rv_ok"])

        ns = jit.get_global_namespace()
        cat_fn = ns.event_fn_info("cat_fn")
        bid, ask, mid = 10, 20, 30
        expected = [bid, ask, mid]
        for idx in range(3):
            obj = llvm.RuntimeObject.from_type(ctx_ft)
            obj.set_int32("signal", idx)
            obj.set_int32("bid", bid)
            obj.set_int32("ask", ask)
            obj.set_int32("mid", mid)
            obj.freeze()
            self.assertEqual(cat_fn.bind(obj).on_event(), 0)
            self.assertEqual(obj.get_int32("px"), expected[idx])

    def test_value_ops_and_value_map(self):
        ctx_ft = llvm.DType.mk_struct("xy_ctx", [
            llvm.DType.f64("x"), llvm.DType.f64("y"), llvm.DType.f64("out"),
        ])
        jit = llvm.Executor(ctx_ft)
        cursor = llvm.Cursor("xy", ctx_ft)
        captured = {}

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def xy_fn(ctx):
                x = ctx["x"].load()
                expr = x * x
                # operand: both operands of x*x are x
                captured["operand_same"] = expr.operand(0).same(x)
                # hash is stable
                captured["hash_stable"] = (expr.node_hash() == expr.node_hash())
                # deriv d(x*x)/dx is non-null and error-free
                d = expr.deriv(x)
                captured["deriv_ok"] = (not d._has_error()) and (not d.is_null())
                # lazy_load yields a lazy-load node
                captured["lazy_kind"] = ctx["x"].lazy_load().kind()

                # ValueMap empty / clear
                m = llvm.ValueMap()
                captured["empty0"] = m.empty()
                m.add(x, expr)
                captured["empty1"] = m.empty()
                captured["size1"] = len(m)
                m.clear()
                captured["empty2"] = m.empty()
                captured["size2"] = len(m)

                ctx["out"].store(expr)

        self.assertTrue(captured["operand_same"])
        self.assertTrue(captured["hash_stable"])
        self.assertTrue(captured["deriv_ok"])
        self.assertEqual(captured["lazy_kind"], KIND_LAZY_LOAD)
        self.assertTrue(captured["empty0"])
        self.assertFalse(captured["empty1"])
        self.assertEqual(captured["size1"], 1)
        self.assertTrue(captured["empty2"])
        self.assertEqual(captured["size2"], 0)


if __name__ == "__main__":
    unittest.main()
