#!/usr/bin/env python3
# Ranged / stepped loop forms: FunctionContext.loop_begin_range and
# loop_begin_step, plus the LoopCheck direction guard. The counted
# loop_begin(count) form is covered by the vectorization tests.

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def stepped_trip(start, end, step):
    """Native reference for the RUNTIME direction rule: a zero step runs zero
    iterations, a negative step walks down. Returns (trips, last_index)."""
    trips, last = 0, -999
    if step == 0:
        return trips, last
    i = start
    while (i < end) if step > 0 else (i > end):
        trips += 1
        last = i
        i += step
    return trips, last


class LoopFormsTest(unittest.TestCase):
    def test_stepped_integer_sum(self):
        @llvm.struct_type
        class step_ctx:
            n: llvm.DType.i64
            step: llvm.DType.i64
            result: llvm.DType.i64

        jit = llvm.Executor(step_ctx)
        cursor = llvm.Cursor("step", step_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def step_fn(ctx):
                acc = llvm.Value.mk_stack_var(llvm.DType.i64())
                acc.store(llvm.Value.from_int64(0))
                i = llvm.FunctionContext.loop_begin_step(
                    llvm.Value.from_int64(0), ctx["n"].lazy_load(),
                    ctx["step"].lazy_load(), llvm.LoopCheck.NONE)
                self.assertFalse(i._has_error())
                self.assertEqual(i.type(), llvm.DType.i64())
                acc.store(acc.load() + i)
                llvm.FunctionContext.loop_end()
                ctx["result"].store(acc.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("step_ctx")
        fn = ns.event_fn_info("step_fn")

        for n in (0, 1, 3, 10, 17):
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            obj.set_int64("n", n)
            obj.set_int64("step", 3)
            obj.set_int64("result", -1)
            obj.freeze()
            fn.bind(obj).on_event()
            self.assertEqual(obj.get_int64("result"), sum(range(0, n, 3)))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_range_form_walks_start_to_end(self):
        @llvm.struct_type
        class range_ctx:
            lo: llvm.DType.i64
            hi: llvm.DType.i64
            result: llvm.DType.i64

        jit = llvm.Executor(range_ctx)
        cursor = llvm.Cursor("range", range_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def range_fn(ctx):
                acc = llvm.Value.mk_stack_var(llvm.DType.i64())
                acc.store(llvm.Value.from_int64(0))
                i = llvm.FunctionContext.loop_begin_range(
                    ctx["lo"].lazy_load(), ctx["hi"].lazy_load())
                acc.store(acc.load() + i)
                llvm.FunctionContext.loop_end()
                ctx["result"].store(acc.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("range_ctx")
        fn = ns.event_fn_info("range_fn")

        for lo, hi in ((0, 0), (0, 5), (3, 9), (7, 2)):
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            obj.set_int64("lo", lo)
            obj.set_int64("hi", hi)
            obj.set_int64("result", -1)
            obj.freeze()
            fn.bind(obj).on_event()
            self.assertEqual(obj.get_int64("result"), sum(range(lo, hi)))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_descending_runtime_check(self):
        @llvm.struct_type
        class desc_ctx:
            start: llvm.DType.i64
            end: llvm.DType.i64
            step: llvm.DType.i64
            trips: llvm.DType.i64
            last: llvm.DType.i64

        jit = llvm.Executor(desc_ctx)
        cursor = llvm.Cursor("desc", desc_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def desc_fn(ctx):
                cnt = llvm.Value.mk_stack_var(llvm.DType.i64())
                cnt.store(llvm.Value.from_int64(0))
                last = llvm.Value.mk_stack_var(llvm.DType.i64())
                last.store(llvm.Value.from_int64(-999))
                i = llvm.FunctionContext.loop_begin_step(
                    ctx["start"].lazy_load(), ctx["end"].lazy_load(),
                    ctx["step"].lazy_load(), llvm.LoopCheck.RUNTIME)
                cnt.store(cnt.load() + llvm.Value.from_int64(1))
                last.store(i)
                llvm.FunctionContext.loop_end()
                ctx["trips"].store(cnt.load())
                ctx["last"].store(last.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("desc_ctx")
        fn = ns.event_fn_info("desc_fn")

        # One compiled function walks up or down purely on the runtime sign.
        for start, end, step in ((10, 0, -1), (0, 10, 1), (9, 0, -3), (0, 0, -1)):
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            obj.set_int64("start", start)
            obj.set_int64("end", end)
            obj.set_int64("step", step)
            obj.set_int64("trips", -1)
            obj.set_int64("last", -1)
            obj.freeze()
            fn.bind(obj).on_event()
            want_trips, want_last = stepped_trip(start, end, step)
            self.assertEqual(obj.get_int64("trips"), want_trips)
            self.assertEqual(obj.get_int64("last"), want_last)
        # 10 down to 1 inclusive.
        self.assertEqual(stepped_trip(10, 0, -1)[0], 10)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_zero_step_runtime_check_no_trips(self):
        @llvm.struct_type
        class zstep_ctx:
            step: llvm.DType.i64
            trips: llvm.DType.i64

        jit = llvm.Executor(zstep_ctx)
        cursor = llvm.Cursor("zstep", zstep_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def zstep_fn(ctx):
                cnt = llvm.Value.mk_stack_var(llvm.DType.i64())
                cnt.store(llvm.Value.from_int64(0))
                llvm.FunctionContext.loop_begin_step(
                    llvm.Value.from_int64(0), llvm.Value.from_int64(5),
                    ctx["step"].lazy_load(), llvm.LoopCheck.RUNTIME)
                cnt.store(cnt.load() + llvm.Value.from_int64(1))
                llvm.FunctionContext.loop_end()
                ctx["trips"].store(cnt.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("zstep_ctx")
        fn = ns.event_fn_info("zstep_fn")

        # step 0 must bail out in the pre-header, not hang.
        for step, want_trips in ((0, 0), (1, 5), (2, 3), (5, 1)):
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            obj.set_int64("step", step)
            obj.set_int64("trips", -1)
            obj.freeze()
            fn.bind(obj).on_event()
            self.assertEqual(obj.get_int64("trips"), want_trips)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_float_loop_index_is_float(self):
        @llvm.struct_type
        class f64_ctx:
            hi: llvm.DType.f64
            total: llvm.DType.f64
            trips: llvm.DType.i64

        jit = llvm.Executor(f64_ctx)
        cursor = llvm.Cursor("f64loop", f64_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def f64_fn(ctx):
                total = llvm.Value.mk_stack_var(llvm.DType.f64())
                total.store(llvm.Value.from_float64(0.0))
                cnt = llvm.Value.mk_stack_var(llvm.DType.i64())
                cnt.store(llvm.Value.from_int64(0))
                x = llvm.FunctionContext.loop_begin_step(
                    llvm.Value.from_float64(0.0), ctx["hi"].lazy_load(),
                    llvm.Value.from_float64(0.25), llvm.LoopCheck.NONE)
                self.assertFalse(x._has_error())
                # The index takes the shared type, so f64 here -- NOT i64.
                self.assertEqual(x.type(), llvm.DType.f64())
                total.store(total.load() + x)
                cnt.store(cnt.load() + llvm.Value.from_int64(1))
                llvm.FunctionContext.loop_end()
                ctx["total"].store(total.load())
                ctx["trips"].store(cnt.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("f64_ctx")
        fn = ns.event_fn_info("f64_fn")

        for hi, want_trips in ((0.0, 0), (0.25, 1), (1.0, 4), (2.0, 8)):
            obj = llvm.RuntimeObject.from_type(args)
            obj.allocate()
            obj.set_float64("hi", hi)
            obj.set_float64("total", -1.0)
            obj.set_int64("trips", -1)
            obj.freeze()
            fn.bind(obj).on_event()
            # Repeated addition, so the reference must accumulate the same way.
            want_total, x = 0.0, 0.0
            while x < hi:
                want_total += x
                x += 0.25
            self.assertEqual(obj.get_int64("trips"), want_trips)
            self.assertEqual(obj.get_float64("total"), want_total)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_type_mismatch_returns_error_value(self):
        llvm.ErrorContext.clear()

        @llvm.struct_type
        class mm_ctx:
            n: llvm.DType.i64

        jit = llvm.Executor(mm_ctx)
        cursor = llvm.Cursor("mm", mm_ctx)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def mm_fn(ctx):
                # start/step are i64, end is f64: no implicit promotion.
                bad_step = llvm.FunctionContext.loop_begin_step(
                    llvm.Value.from_int64(0), llvm.Value.from_float64(4.0),
                    llvm.Value.from_int64(1), llvm.LoopCheck.NONE)
                self.assertTrue(bad_step._has_error())
                # The 2-arg range form applies the same rule.
                bad_range = llvm.FunctionContext.loop_begin_range(
                    llvm.Value.from_int64(0), llvm.Value.from_float64(4.0))
                self.assertTrue(bad_range._has_error())
                # A float count is an error for the 1-arg form too.
                bad_count = llvm.FunctionContext.loop_begin(
                    llvm.Value.from_float64(2.0))
                self.assertTrue(bad_count._has_error())

        # The mismatch is reported on the returned Value, not pushed onto the
        # global error stack; reset it anyway so the next test starts clean.
        llvm.ErrorContext.clear()


def _build_loop_fn(jit, ctx_type, fn_name, emit):
    """One cursor, one module, one event function named `fn_name`, registered
    with `jit`. Mirrors the C++ build_loop_fn helper."""
    cursor = llvm.Cursor(fn_name + "_cur", ctx_type)

    @llvm.cursor_module(jit, cursor)
    def _build():
        def loop_fn(ctx):
            emit(ctx)
        loop_fn.__name__ = fn_name
        llvm.module_fn(jit)(loop_fn)

    return jit.get_global_namespace().event_fn_info(fn_name)


def _emit_and_capture(ctx_type, fn_name, emit):
    """Build the function straight onto a cursor module and read its IR back.
    Deliberately skips Executor.process_module_fn: the optimizer folds the
    whole unrolled body to a single constant store, which would hide the
    block structure this test is about."""
    cursor = llvm.Cursor(fn_name + "_ir_cur", ctx_type)
    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        fn = mod.create_function(fn_name)
        with llvm.FunctionContext(fn):
            emit(llvm.Value.context())
            llvm.FunctionContext.do_return(0)
        fn.verify()
        ir = mod.get_ir()
    cursor.cleanup()
    return ir


def _run_static(fn, args_type, n=0):
    obj = llvm.RuntimeObject.from_type(args_type)
    obj.allocate()
    obj.set_int64("n", n)
    obj.set_int64("result", -1)
    obj.freeze()
    assert obj.get_int64("result") == -1
    fn.bind(obj).on_event()
    return obj.get_int64("result")


def nested_double_sum_ref(m, n):
    return sum(i * n + j for i in range(m) for j in range(n))


class StaticLoopTest(unittest.TestCase):
    """The unrolled twins: loop_begin*(..., is_static=True) emits N literal
    copies at build time instead of a header/backedge loop."""

    def test_static_rejects_variable_bounds(self):
        llvm.ErrorContext.clear()

        @llvm.struct_type
        class sreject_ctx:
            n: llvm.DType.i64
            result: llvm.DType.i64

        jit = llvm.Executor(sreject_ctx)
        cursor = llvm.Cursor("static_reject", sreject_ctx)

        @llvm.cursor_module(jit, cursor, finalize=False)
        def _build():
            @llvm.module_fn(jit)
            def reject_fn(ctx):
                runtime = ctx["n"].lazy_load()
                zero = llvm.Value.from_int64(0)
                one = llvm.Value.from_int64(1)
                ten = llvm.Value.from_int64(10)

                # A runtime bound in any of the three positions is refused.
                self.assertTrue(llvm.FunctionContext.loop_begin(
                    runtime, is_static=True)._has_error())
                self.assertTrue(llvm.FunctionContext.loop_begin_range(
                    zero, runtime, is_static=True)._has_error())
                self.assertTrue(llvm.FunctionContext.loop_begin_step(
                    runtime, ten, one, llvm.LoopCheck.NONE,
                    is_static=True)._has_error())
                self.assertTrue(llvm.FunctionContext.loop_begin_step(
                    zero, ten, runtime, llvm.LoopCheck.NONE,
                    is_static=True)._has_error())
                # A zero step has no trip count to compute.
                self.assertTrue(llvm.FunctionContext.loop_begin_step(
                    zero, ten, llvm.Value.from_int64(0), llvm.LoopCheck.NONE,
                    is_static=True)._has_error())
                # A float index cannot be unrolled by an integer trip count.
                self.assertTrue(llvm.FunctionContext.loop_begin_range(
                    llvm.Value.from_float64(0.0), llvm.Value.from_float64(4.0),
                    is_static=True)._has_error())

                # The same bounds are fine without the flag, and fine as
                # constants with it.
                dyn = llvm.FunctionContext.loop_begin(runtime)
                self.assertFalse(dyn._has_error())
                llvm.FunctionContext.loop_end()
                stat = llvm.FunctionContext.loop_begin(ten, is_static=True)
                self.assertFalse(stat._has_error())
                llvm.FunctionContext.loop_end()

        llvm.ErrorContext.clear()

    def test_static_matches_dynamic(self):
        @llvm.struct_type
        class smatch_ctx:
            n: llvm.DType.i64
            result: llvm.DType.i64

        # The accumulator is created BEFORE the loop and written through inside
        # it. If the unroller failed to identity-bind the slot, every unrolled
        # copy would get its own alloca and the total would come out as the
        # last iteration's value alone.
        def emit_body(ctx, is_static, trips):
            acc = llvm.Value.mk_stack_var(llvm.DType.i64())
            acc.store(llvm.Value.from_int64(0))
            i = llvm.FunctionContext.loop_begin(
                llvm.Value.from_int64(trips), is_static=is_static)
            self.assertFalse(i._has_error())
            acc.store(acc.load() + i)
            llvm.FunctionContext.loop_end()
            ctx["result"].store(acc.load())

        for trips in (1, 2, 5, 17):
            want = sum(range(trips))
            for is_static in (False, True):
                tag = f"{'stat' if is_static else 'dyn'}_{trips}"
                jit = llvm.Executor(smatch_ctx)
                fn = _build_loop_fn(
                    jit, smatch_ctx, tag,
                    lambda ctx, s=is_static, t=trips: emit_body(ctx, s, t))
                args = jit.get_global_namespace().struct_info("smatch_ctx")
                self.assertEqual(_run_static(fn, args), want)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_static_emits_no_branch(self):
        @llvm.struct_type
        class sir_ctx:
            n: llvm.DType.i64
            result: llvm.DType.i64

        trips = 6

        def emit_body(ctx, is_static):
            acc = llvm.Value.mk_stack_var(llvm.DType.i64())
            acc.store(llvm.Value.from_int64(0))
            i = llvm.FunctionContext.loop_begin(
                llvm.Value.from_int64(trips), is_static=is_static)
            acc.store(acc.load() + i)
            llvm.FunctionContext.loop_end()
            ctx["result"].store(acc.load())

        dyn_ir = _emit_and_capture(sir_ctx, "ir_dyn",
                                   lambda c: emit_body(c, False))
        stat_ir = _emit_and_capture(sir_ctx, "ir_stat",
                                    lambda c: emit_body(c, True))

        # The dynamic form is a real loop: header/body/exit blocks, backedge.
        self.assertNotEqual(dyn_ir.count("loop_hdr_"), 0)
        self.assertNotEqual(dyn_ir.count("loop_body_"), 0)

        # The static form has none of that, and carries one add per iteration.
        self.assertEqual(stat_ir.count("loop_hdr_"), 0)
        self.assertEqual(stat_ir.count("loop_body_"), 0)
        self.assertEqual(stat_ir.count("loop_exit_"), 0)
        self.assertEqual(stat_ir.count(" br "), 0)
        self.assertEqual(stat_ir.count(" add i64 "), trips)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_static_zero_trip_count(self):
        @llvm.struct_type
        class szero_ctx:
            n: llvm.DType.i64
            result: llvm.DType.i64

        def emit_body(ctx):
            acc = llvm.Value.mk_stack_var(llvm.DType.i64())
            acc.store(llvm.Value.from_int64(7))
            i = llvm.FunctionContext.loop_begin(
                llvm.Value.from_int64(0), is_static=True)
            self.assertFalse(i._has_error())
            acc.store(acc.load() + llvm.Value.from_int64(100))
            llvm.FunctionContext.loop_end()
            ctx["result"].store(acc.load())

        jit = llvm.Executor(szero_ctx)
        fn = _build_loop_fn(jit, szero_ctx, "zero_fn", emit_body)
        args = jit.get_global_namespace().struct_info("szero_ctx")
        # The body never runs, so the seed value survives untouched.
        self.assertEqual(_run_static(fn, args), 7)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_static_descending_step(self):
        @llvm.struct_type
        class sdesc_ctx:
            n: llvm.DType.i64
            result: llvm.DType.i64

        def emit_body(ctx):
            acc = llvm.Value.mk_stack_var(llvm.DType.i64())
            acc.store(llvm.Value.from_int64(0))
            i = llvm.FunctionContext.loop_begin_step(
                llvm.Value.from_int64(10), llvm.Value.from_int64(0),
                llvm.Value.from_int64(-3), llvm.LoopCheck.NONE, is_static=True)
            self.assertFalse(i._has_error())
            acc.store(acc.load() + i)
            llvm.FunctionContext.loop_end()
            ctx["result"].store(acc.load())

        jit = llvm.Executor(sdesc_ctx)
        fn = _build_loop_fn(jit, sdesc_ctx, "desc_fn", emit_body)
        args = jit.get_global_namespace().struct_info("sdesc_ctx")
        # 10 + 7 + 4 + 1 == 22; the trip count is known so NONE needs no guard.
        self.assertEqual(_run_static(fn, args), 22)
        self.assertEqual(sum(range(10, 0, -3)), 22)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_static_nested_forms(self):
        @llvm.struct_type
        class snest_ctx:
            n: llvm.DType.i64
            result: llvm.DType.i64

        m, n = 4, 3

        def emit_nest(ctx, outer_static, inner_static):
            acc = llvm.Value.mk_stack_var(llvm.DType.i64())
            acc.store(llvm.Value.from_int64(0))
            i = llvm.FunctionContext.loop_begin(
                llvm.Value.from_int64(m), is_static=outer_static)
            j = llvm.FunctionContext.loop_begin(
                llvm.Value.from_int64(n), is_static=inner_static)
            acc.store(acc.load() + i * llvm.Value.from_int64(n) + j)
            llvm.FunctionContext.loop_end()
            llvm.FunctionContext.loop_end()
            ctx["result"].store(acc.load())

        want = nested_double_sum_ref(m, n)
        modes = ((False, False), (True, False), (False, True), (True, True))
        for tag, (outer, inner) in enumerate(modes):
            jit = llvm.Executor(snest_ctx)
            fn = _build_loop_fn(
                jit, snest_ctx, f"nest_{tag}",
                lambda ctx, o=outer, i=inner: emit_nest(ctx, o, i))
            args = jit.get_global_namespace().struct_info("snest_ctx")
            self.assertEqual(_run_static(fn, args), want)
        self.assertFalse(llvm.ErrorContext.has_error())


if __name__ == "__main__":
    unittest.main()
