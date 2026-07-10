#!/usr/bin/env python3

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

VALUE_TYPE_NAMES = [
    "null", "constant", "context", "binary", "unary", "conditional",
    "typecast", "inner_entry", "load", "lazy_load", "store", "event_switch",
    "load_vector_entry", "store_vector_entry", "mk_ptr", "fn_call", "fn_ptr_call",
    "categorical_select",
]

KIND_CONSTANT = 1
KIND_LOAD = 8
KIND_STORE = 10

FIELDS = [
    "sum", "product", "pair_sum_ab", "pair_sum_bc",
    "pair_sum_ac", "pair_prod_ab", "pair_prod_bc", "pair_prod_ac",
]


def _sample_for(outer):
    base = float(outer)
    return (1.0 + 0.5 * base, -2.0 + 0.25 * base, 3.0 - 0.1 * base)


class FunctionForEachValueTest(unittest.TestCase):
    def test_dummy3(self):
        record_t = llvm.DType.mk_struct("record", [
            llvm.DType.f64("a"),
            llvm.DType.f64("b"),
            llvm.DType.f64("c"),
            llvm.DType.f64("sum"),
            llvm.DType.f64("product"),
            llvm.DType.f64("pair_sum_ab"),
            llvm.DType.f64("pair_sum_bc"),
            llvm.DType.f64("pair_sum_ac"),
            llvm.DType.f64("pair_prod_ab"),
            llvm.DType.f64("pair_prod_bc"),
            llvm.DType.f64("pair_prod_ac"),
        ])
        args_t = llvm.DType.mk_struct("args", [record_t.ref("record")])

        jit = llvm.Executor(args_t)
        cursor = llvm.Cursor("dummy3_compute", args_t)

        visited_kinds = []

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def compute_fn_single(ctx):
                rec = ctx["record"]
                a = rec["a"].load()
                b = rec["b"].load()
                c = rec["c"].load()

                rec["sum"].store(a + b + c)
                rec["product"].store(a * b * c)
                rec["pair_sum_ab"].store(a + b)
                rec["pair_sum_bc"].store(b + c)
                rec["pair_sum_ac"].store(a + c)
                rec["pair_prod_ab"].store(a * b)
                rec["pair_prod_bc"].store(b * c)
                rec["pair_prod_ac"].store(a * c)

            print("---- for_each_value over compute graph ----")

            def _log(value):
                kind = value.kind()
                name = (VALUE_TYPE_NAMES[kind]
                        if 0 <= kind < len(VALUE_TYPE_NAMES) else "other")
                idx = len(visited_kinds)
                visited_kinds.append(kind)
                suffix = " (constant)" if kind == KIND_CONSTANT else ""
                print(f"  [{idx:3d}] {name}{suffix}")

            compute_fn_single.for_each_value(_log)
            print(f"---- visited {len(visited_kinds)} distinct value(s) ----")

        store_count = visited_kinds.count(KIND_STORE)
        self.assertEqual(store_count, 8)
        self.assertGreaterEqual(visited_kinds.count(KIND_CONSTANT), 1)
        self.assertGreaterEqual(visited_kinds.count(KIND_LOAD), 3)
        self.assertGreater(len(visited_kinds), store_count)

        ns = jit.get_global_namespace()
        args_def = ns.struct_info("args")
        record_def = ns.struct_info("record")
        compute_fn = ns.event_fn_info("compute_fn_single")
        self.assertIsNotNone(record_def)
        self.assertFalse(compute_fn._has_error())

        for iteration in range(10):
            a, b, c = _sample_for(iteration)

            obj = llvm.RuntimeObject.from_type(args_def)
            obj.allocate()
            rec = obj.get_object("record")
            rec.set_float64("a", a)
            rec.set_float64("b", b)
            rec.set_float64("c", c)
            for f in FIELDS:
                rec.set_float64(f, 0.0)
            obj.freeze()

            compute_fn.bind(obj).on_event()

            expected = {
                "sum": a + b + c,
                "product": a * b * c,
                "pair_sum_ab": a + b,
                "pair_sum_bc": b + c,
                "pair_sum_ac": a + c,
                "pair_prod_ab": a * b,
                "pair_prod_bc": b * c,
                "pair_prod_ac": a * c,
            }
            for f in FIELDS:
                self.assertAlmostEqual(rec.get_float64(f), expected[f], places=9,
                                       msg=f"iter {iteration} field {f}")


if __name__ == "__main__":
    unittest.main()
