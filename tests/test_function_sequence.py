"""Port of `src/unit_tests/test_llvm_function_sequence.x.cpp` combinator tests.

Covers the eleven Function combinators: sequence, sequence_return_last,
sequence_until_error, sequence_until_success, sequence_sum, fallback,
with_cleanup, select, guard, branch_table, repeat_n. Each case checks both the
returned code and the per-leaf execution counters, mirroring the framework
GoogleTests.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def make_counter_leaf(mod, name, field, ret):
    """Leaf that increments context field `field` by one and returns `ret`.

    Incrementing (rather than storing) lets a test observe how many times each
    leaf actually ran. Builds into `mod` (the cursor_module module).
    """
    fn = mod.create_function(name)
    with llvm.FunctionContext(fn):
        c = llvm.Value.context()
        c[field].store(c[field].load() + llvm.Value.from_int32(1))
        llvm.FunctionContext.do_return(ret)
    return fn


def make_ret_field_leaf(mod, name, ran_field, ret_field):
    """Like make_counter_leaf, but returns the runtime value of `ret_field`.

    Lets a test steer a predicate/selector from the input object while still
    observing execution via `ran_field`.
    """
    fn = mod.create_function(name)
    with llvm.FunctionContext(fn):
        c = llvm.Value.context()
        c[ran_field].store(c[ran_field].load() + llvm.Value.from_int32(1))
        llvm.FunctionContext.do_return(c[ret_field].load())
    return fn


class FunctionCombinatorsTest(unittest.TestCase):
    def _run(self, ns, args_name, fn_name, presets=None):
        fn = ns.event_fn_info(fn_name)
        self.assertFalse(fn._has_error())
        args = ns.struct_info(args_name)
        obj = llvm.RuntimeObject.from_type(args)
        for i in range(args.num_fields()):
            obj.set_int32(args.field(i).name(), 0)
        if presets:
            for k, v in presets.items():
                obj.set_int32(k, v)
        obj.freeze()
        ret = fn.bind(obj).on_event()
        return ret, obj

    def test_until_success_and_fallback(self):
        ctx_type = llvm.DType.mk_struct("args", [
            llvm.DType.i32("c_f7"),
            llvm.DType.i32("c_f9"),
            llvm.DType.i32("c_ok"),
            llvm.DType.i32("c_ok2"),
        ])
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("function_combinators_a", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            f7 = make_counter_leaf(mod, "A_f7", "c_f7", 7)
            f9 = make_counter_leaf(mod, "A_f9", "c_f9", 9)
            ok = make_counter_leaf(mod, "A_ok", "c_ok", 0)
            ok2 = make_counter_leaf(mod, "A_ok2", "c_ok2", 0)

            fns = [
                llvm.Function.sequence_until_success("A_sus_mid", [f7, ok, f9]),
                llvm.Function.sequence_until_success("A_sus_fail", [f7, f9]),
                llvm.Function.sequence_until_success("A_sus_first", [ok, f7]),
                llvm.Function.fallback("A_fb_recover", f7, ok2),
                llvm.Function.fallback("A_fb_primary", ok, f9),
            ]
            for fn in fns:
                self.assertFalse(fn._has_error())
                fn.verify()

        ns = jit.get_global_namespace()

        # stop at first success in the middle: f7 fails, ok succeeds, f9 skipped.
        ret, o = self._run(ns, "args", "A_sus_mid")
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_f7"), 1)
        self.assertEqual(o.get_int32("c_ok"), 1)
        self.assertEqual(o.get_int32("c_f9"), 0)
        # all fail: run every callee, return the last code (9).
        ret, o = self._run(ns, "args", "A_sus_fail")
        self.assertEqual(ret, 9)
        self.assertEqual(o.get_int32("c_f7"), 1)
        self.assertEqual(o.get_int32("c_f9"), 1)
        # first succeeds: return 0, later callee skipped.
        ret, o = self._run(ns, "args", "A_sus_first")
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_ok"), 1)
        self.assertEqual(o.get_int32("c_f7"), 0)
        # fallback recovers: primary f7 fails, secondary ok2 runs, return 0.
        ret, o = self._run(ns, "args", "A_fb_recover")
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_f7"), 1)
        self.assertEqual(o.get_int32("c_ok2"), 1)
        # fallback primary succeeds: secondary skipped, return 0.
        ret, o = self._run(ns, "args", "A_fb_primary")
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_ok"), 1)
        self.assertEqual(o.get_int32("c_f9"), 0)

    def test_with_cleanup_select_guard(self):
        ctx_type = llvm.DType.mk_struct("args", [
            llvm.DType.i32("c_body"),
            llvm.DType.i32("c_clean"),
            llvm.DType.i32("c_then"),
            llvm.DType.i32("c_else"),
            llvm.DType.i32("c_pred"),
            llvm.DType.i32("c_gbody"),
            llvm.DType.i32("pin"),
        ])
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("function_combinators_b", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            body5 = make_counter_leaf(mod, "B_body5", "c_body", 5)
            body0 = make_counter_leaf(mod, "B_body0", "c_body", 0)
            clean = make_counter_leaf(mod, "B_clean", "c_clean", 0)
            pred = make_ret_field_leaf(mod, "B_pred", "c_pred", "pin")
            then_fn = make_counter_leaf(mod, "B_then", "c_then", 3)
            else_fn = make_counter_leaf(mod, "B_else", "c_else", 4)
            gbody = make_counter_leaf(mod, "B_gbody", "c_gbody", 6)

            fns = [
                llvm.Function.with_cleanup("B_wc5", body5, clean),
                llvm.Function.with_cleanup("B_wc0", body0, clean),
                llvm.Function.select("B_sel", pred, then_fn, else_fn),
                llvm.Function.guard("B_grd", pred, gbody),
            ]
            for fn in fns:
                self.assertFalse(fn._has_error())
                fn.verify()

        ns = jit.get_global_namespace()

        # with_cleanup, body returns 5: return 5, cleanup still runs.
        ret, o = self._run(ns, "args", "B_wc5", {"pin": 0})
        self.assertEqual(ret, 5)
        self.assertEqual(o.get_int32("c_body"), 1)
        self.assertEqual(o.get_int32("c_clean"), 1)
        # with_cleanup, body returns 0: return 0, cleanup still runs.
        ret, o = self._run(ns, "args", "B_wc0", {"pin": 0})
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_body"), 1)
        self.assertEqual(o.get_int32("c_clean"), 1)
        # select, predicate true: then runs, else skipped, return then's code (3).
        ret, o = self._run(ns, "args", "B_sel", {"pin": 1})
        self.assertEqual(ret, 3)
        self.assertEqual(o.get_int32("c_pred"), 1)
        self.assertEqual(o.get_int32("c_then"), 1)
        self.assertEqual(o.get_int32("c_else"), 0)
        # select, predicate false: else runs, then skipped, return else's code (4).
        ret, o = self._run(ns, "args", "B_sel", {"pin": 0})
        self.assertEqual(ret, 4)
        self.assertEqual(o.get_int32("c_pred"), 1)
        self.assertEqual(o.get_int32("c_else"), 1)
        self.assertEqual(o.get_int32("c_then"), 0)
        # guard, predicate true: body runs, return body's code (6).
        ret, o = self._run(ns, "args", "B_grd", {"pin": 1})
        self.assertEqual(ret, 6)
        self.assertEqual(o.get_int32("c_pred"), 1)
        self.assertEqual(o.get_int32("c_gbody"), 1)
        # guard, predicate false: body skipped, return 0.
        ret, o = self._run(ns, "args", "B_grd", {"pin": 0})
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_pred"), 1)
        self.assertEqual(o.get_int32("c_gbody"), 0)

    def test_linear_sequences(self):
        ctx_type = llvm.DType.mk_struct("args", [
            llvm.DType.i32("c_a"),
            llvm.DType.i32("c_b"),
            llvm.DType.i32("c_c"),
            llvm.DType.i32("c_e"),
        ])
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("function_combinators_d", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            a = make_counter_leaf(mod, "D_a", "c_a", 0)
            b = make_counter_leaf(mod, "D_b", "c_b", 0)
            c = make_counter_leaf(mod, "D_c", "c_c", 7)
            err = make_counter_leaf(mod, "D_e", "c_e", 4)

            fns = [
                llvm.Function.sequence("D_seq", [a, b, c]),
                llvm.Function.sequence_return_last("D_last", [a, b, c]),
                llvm.Function.sequence_until_error("D_ue_clean", [a, b, c]),
                llvm.Function.sequence_until_error("D_ue_stop", [a, err, b]),
            ]
            for fn in fns:
                self.assertFalse(fn._has_error())
                fn.verify()

        ns = jit.get_global_namespace()

        # sequence: run every callee in order, return 0 whatever they returned.
        ret, o = self._run(ns, "args", "D_seq")
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_a"), 1)
        self.assertEqual(o.get_int32("c_b"), 1)
        self.assertEqual(o.get_int32("c_c"), 1)
        # sequence_return_last: same run, but the last callee's code comes back.
        ret, o = self._run(ns, "args", "D_last")
        self.assertEqual(ret, 7)
        self.assertEqual(o.get_int32("c_a"), 1)
        self.assertEqual(o.get_int32("c_b"), 1)
        self.assertEqual(o.get_int32("c_c"), 1)
        # sequence_until_error, nobody errors: run all, return the last code.
        ret, o = self._run(ns, "args", "D_ue_clean")
        self.assertEqual(ret, 7)
        self.assertEqual(o.get_int32("c_a"), 1)
        self.assertEqual(o.get_int32("c_b"), 1)
        self.assertEqual(o.get_int32("c_c"), 1)
        # sequence_until_error, middle callee fails: stop there, return its code.
        ret, o = self._run(ns, "args", "D_ue_stop")
        self.assertEqual(ret, 4)
        self.assertEqual(o.get_int32("c_a"), 1)
        self.assertEqual(o.get_int32("c_e"), 1)
        self.assertEqual(o.get_int32("c_b"), 0)

    def test_branch_table_sum_repeat(self):
        ctx_type = llvm.DType.mk_struct("args", [
            llvm.DType.i32("sin"),
            llvm.DType.i32("c_seld"),
            llvm.DType.i32("c_a"),
            llvm.DType.i32("c_b"),
            llvm.DType.i32("c_def"),
            llvm.DType.i32("c_1"),
            llvm.DType.i32("c_2"),
            llvm.DType.i32("c_3"),
            llvm.DType.i32("c_rep"),
        ])
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("function_combinators_c", ctx_type)

        @llvm.cursor_module(jit, cursor)
        def _build(mod):
            selector = make_ret_field_leaf(mod, "C_sel", "c_seld", "sin")
            ca = make_counter_leaf(mod, "C_a", "c_a", 11)
            cb = make_counter_leaf(mod, "C_b", "c_b", 12)
            cdef = make_counter_leaf(mod, "C_def", "c_def", 13)
            a1 = make_counter_leaf(mod, "C_1", "c_1", 1)
            a2 = make_counter_leaf(mod, "C_2", "c_2", 2)
            a3 = make_counter_leaf(mod, "C_3", "c_3", 3)
            rep = make_counter_leaf(mod, "C_rep", "c_rep", 5)

            fns = [
                llvm.Function.branch_table("C_bt", selector,
                                           [(1, ca), (2, cb)], cdef),
                llvm.Function.sequence_sum("C_sum", [a1, a2, a3]),
                llvm.Function.repeat_n("C_rep3", rep, 3),
                llvm.Function.repeat_n("C_rep0", rep, 0),
            ]
            for fn in fns:
                self.assertFalse(fn._has_error())
                fn.verify()

        ns = jit.get_global_namespace()

        # branch_table, first case matches: ca runs, others skipped, return 11.
        ret, o = self._run(ns, "args", "C_bt", {"sin": 1})
        self.assertEqual(ret, 11)
        self.assertEqual(o.get_int32("c_a"), 1)
        self.assertEqual(o.get_int32("c_b"), 0)
        self.assertEqual(o.get_int32("c_def"), 0)
        # branch_table, second case matches: cb runs, return 12.
        ret, o = self._run(ns, "args", "C_bt", {"sin": 2})
        self.assertEqual(ret, 12)
        self.assertEqual(o.get_int32("c_a"), 0)
        self.assertEqual(o.get_int32("c_b"), 1)
        self.assertEqual(o.get_int32("c_def"), 0)
        # branch_table, no case matches: default runs, return 13.
        ret, o = self._run(ns, "args", "C_bt", {"sin": 5})
        self.assertEqual(ret, 13)
        self.assertEqual(o.get_int32("c_a"), 0)
        self.assertEqual(o.get_int32("c_b"), 0)
        self.assertEqual(o.get_int32("c_def"), 1)
        # sequence_sum: run all three, return 1 + 2 + 3 = 6.
        ret, o = self._run(ns, "args", "C_sum", {"sin": 0})
        self.assertEqual(ret, 6)
        self.assertEqual(o.get_int32("c_1"), 1)
        self.assertEqual(o.get_int32("c_2"), 1)
        self.assertEqual(o.get_int32("c_3"), 1)
        # repeat_n three times: body runs 3 times, return last code (5).
        ret, o = self._run(ns, "args", "C_rep3", {"sin": 0})
        self.assertEqual(ret, 5)
        self.assertEqual(o.get_int32("c_rep"), 3)
        # repeat_n zero times: body never runs, return 0.
        ret, o = self._run(ns, "args", "C_rep0", {"sin": 0})
        self.assertEqual(ret, 0)
        self.assertEqual(o.get_int32("c_rep"), 0)


if __name__ == "__main__":
    unittest.main()
