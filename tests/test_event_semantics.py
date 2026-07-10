"""Port of `src/unit_tests/test_llvm_event_semantics.x.cpp`."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _i32_field(name, ev_of):
    """An i32 struct field, tagged with its event names if `ev_of` lists any.

    Field events live on the context type; the Cursor constructor reads them.
    An untagged field means the global event set."""
    d = llvm.DType.i32(name)
    evs = ev_of.get(name)
    return d.events(evs) if evs else d


class TestEventSemantics(unittest.TestCase):
    def test_basic_test(self):
        names = [
            "arg1_ev1", "arg1_ev2", "arg1_ev3", "arg2_ev1", "arg2_ev2", "arg2_ev3",
            "sum_ev1", "sum_ev2", "sum_ev3", "sum_ev12", "sum_ev23", "sum_ev31",
        ]

        ev_of = {
            "arg1_ev1": ["ev1"], "arg1_ev2": ["ev2"], "arg1_ev3": ["ev3"],
            "arg2_ev1": ["ev1"], "arg2_ev2": ["ev2"], "arg2_ev3": ["ev3"],
        }

        @llvm.struct_type("context_st")
        class ctx_type:
            _f: llvm.field_group(_i32_field(n, ev_of) for n in names)

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("event_def", ctx_type)
        with llvm.CursorContext(cursor):
            ev1 = llvm.Event.from_name("ev1")
            ev2 = llvm.Event.from_name("ev2")
            ev3 = llvm.Event.from_name("ev3")

            # The cursor picked the field events up off the context type.
            for fname, evs in ev_of.items():
                got = cursor.field_event(fname)
                self.assertFalse(got.is_global())
                self.assertEqual(got.count(), 1)
                self.assertEqual(got.at(0).name(), evs[0])
            # An untagged field is global. Assert is_global(), not
            # `not contains(...)`: contains() answers True for any event on a
            # global set, so the negative form passes vacuously.
            self.assertTrue(cursor.field_event("sum_ev1").is_global())

            def body():
                ctx = llvm.Value.context()
                a1_1 = ctx["arg1_ev1"].load()
                a1_2 = ctx["arg1_ev2"].load()
                a1_3 = ctx["arg1_ev3"].load()
                a2_1 = ctx["arg2_ev1"].load()
                a2_2 = ctx["arg2_ev2"].load()
                a2_3 = ctx["arg2_ev3"].load()
                ctx["sum_ev1"].store(a1_1 + a2_1)
                ctx["sum_ev2"].store(a1_2 + a2_2)
                ctx["sum_ev3"].store(a1_3 + a2_3)
                ctx["sum_ev12"].store(a1_1 + a2_2)
                ctx["sum_ev23"].store(a1_2 + a2_3)
                ctx["sum_ev31"].store(a1_3 + a2_1)
                llvm.FunctionContext.do_return(a1_1)

            module = cursor.main_module()
            @llvm.module_fn(jit, module=module, event=ev1, auto_return=False)
            def on_ev1(ctx):
                body()

            @llvm.module_fn(jit, module=module, event=ev2, auto_return=False)
            def on_ev2(ctx):
                body()

            @llvm.module_fn(jit, module=module, event=ev3, auto_return=False)
            def on_ev3(ctx):
                body()

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        ctx_st = ns.struct_info("context_st")
        ev1_fn = ns.event_fn_info("on_ev1")
        ev2_fn = ns.event_fn_info("on_ev2")
        ev3_fn = ns.event_fn_info("on_ev3")

        for i in range(20):
            obj = llvm.RuntimeObject.from_type(ctx_st)
            obj.freeze()
            obj.set_int32("arg1_ev1", i)
            obj.set_int32("arg1_ev2", i + 1)
            obj.set_int32("arg1_ev3", i + 2)
            obj.set_int32("arg2_ev1", i + 3)
            obj.set_int32("arg2_ev2", i + 4)
            obj.set_int32("arg2_ev3", i + 5)

            if i % 3 == 0:
                self.assertEqual(ev1_fn.bind(obj).on_event(), i)
                self.assertEqual(obj.get_int32("sum_ev1"), i * 2 + 3)
                self.assertEqual(obj.get_int32("sum_ev2"), 0)
                self.assertEqual(obj.get_int32("sum_ev3"), 0)
                self.assertEqual(obj.get_int32("sum_ev12"), i * 2 + 4)
                self.assertEqual(obj.get_int32("sum_ev23"), 0)
                self.assertEqual(obj.get_int32("sum_ev31"), i * 2 + 5)
            elif i % 3 == 1:
                self.assertEqual(ev2_fn.bind(obj).on_event(), i)
                self.assertEqual(obj.get_int32("sum_ev1"), 0)
                self.assertEqual(obj.get_int32("sum_ev2"), i * 2 + 5)
                self.assertEqual(obj.get_int32("sum_ev3"), 0)
                self.assertEqual(obj.get_int32("sum_ev12"), i * 2 + 4)
                self.assertEqual(obj.get_int32("sum_ev23"), i * 2 + 6)
                self.assertEqual(obj.get_int32("sum_ev31"), 0)
            else:
                self.assertEqual(ev3_fn.bind(obj).on_event(), i)
                self.assertEqual(obj.get_int32("sum_ev1"), 0)
                self.assertEqual(obj.get_int32("sum_ev2"), 0)
                self.assertEqual(obj.get_int32("sum_ev3"), i * 2 + 7)
                self.assertEqual(obj.get_int32("sum_ev12"), 0)
                self.assertEqual(obj.get_int32("sum_ev23"), i * 2 + 6)
                self.assertEqual(obj.get_int32("sum_ev31"), i * 2 + 5)

    def test_event_switch_impl(self):
        ev_of = {"arg1": ["ev1"], "arg2": ["ev2"], "sum_ev3": ["ev1", "ev3"]}

        @llvm.struct_type("context_st")
        class ctx_type:
            _f: llvm.field_group(
                _i32_field(n, ev_of)
                for n in ("arg1", "arg2", "sum_raw", "sum_ev3"))

        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("event_switch", ctx_type)
        with llvm.CursorContext(cursor):
            ev1 = llvm.Event.from_name("ev1")
            ev2 = llvm.Event.from_name("ev2")
            ev3 = llvm.Event.from_name("ev3")
            self.assertEqual(cursor.field_event("sum_ev3").count(), 2)
            self.assertTrue(cursor.field_event("sum_raw").is_global())

            def body():
                ctx = llvm.Value.context()
                a1 = ctx["arg1"].load()
                a2 = ctx["arg2"].load()
                s = a1 + a2
                ctx["sum_raw"].store(s)
                sw = ctx["sum_ev3"].event_switch(s)
                llvm.FunctionContext.do_return(sw)

            module = cursor.main_module()
            @llvm.module_fn(jit, module=module, event=ev1, auto_return=False)
            def on_ev1(ctx):
                body()

            @llvm.module_fn(jit, module=module, event=ev2, auto_return=False)
            def on_ev2(ctx):
                body()

            @llvm.module_fn(jit, module=module, event=ev3, auto_return=False)
            def on_ev3(ctx):
                body()

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        ctx_st = ns.struct_info("context_st")
        ev1_fn = ns.event_fn_info("on_ev1")
        ev2_fn = ns.event_fn_info("on_ev2")
        ev3_fn = ns.event_fn_info("on_ev3")
        obj = llvm.RuntimeObject.from_type(ctx_st)
        obj.freeze()
        l_curr_sum = 0
        for i in range(20):
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 1)
            if i % 3 == 0:
                r = ev1_fn.bind(obj).on_event()
                self.assertEqual(r, i * 2 + 1)
                self.assertEqual(obj.get_int32("sum_raw"), i * 2 + 1)
                self.assertEqual(obj.get_int32("sum_ev3"), i * 2 + 1)
            elif i % 3 == 1:
                r = ev2_fn.bind(obj).on_event()
                self.assertEqual(r, l_curr_sum)
                self.assertEqual(obj.get_int32("sum_raw"), i * 2 + 1)
                self.assertEqual(obj.get_int32("sum_ev3"), i * 2 + 1)
            else:
                r = ev3_fn.bind(obj).on_event()
                self.assertEqual(r, l_curr_sum)
                self.assertEqual(obj.get_int32("sum_raw"), l_curr_sum)
                self.assertEqual(obj.get_int32("sum_ev3"), l_curr_sum)
            l_curr_sum = i * 2 + 1

    def test_multi_update(self):
        names = [
            "arg1", "arg2", "sum_raw", "sum_prev", "sum_prev_prev",
            "sum_ev3", "sum_ev31", "sum_ev312", "sum_ev3123", "sum_ev31231",
            "sum_ev312312",
        ]

        ev_of = {
            "arg1": ["ev1"], "arg2": ["ev2"],
            "sum_ev3": ["ev3"], "sum_ev31": ["ev1"], "sum_ev312": ["ev2"],
            "sum_ev3123": ["ev3"], "sum_ev31231": ["ev1"],
            "sum_ev312312": ["ev2"],
        }

        @llvm.struct_type("context_st")
        class ctx_type:
            _f: llvm.field_group(_i32_field(n, ev_of) for n in names)
        jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor("multi_event_switch", ctx_type)
        with llvm.CursorContext(cursor):
            ev1 = llvm.Event.from_name("ev1")
            ev2 = llvm.Event.from_name("ev2")
            ev3 = llvm.Event.from_name("ev3")
            self.assertTrue(cursor.field_event("sum_prev").is_global())

            def body():
                ctx = llvm.Value.context()
                a1 = ctx["arg1"].load()
                a2 = ctx["arg2"].load()
                s = a1 + a2
                ctx["sum_raw"].store(s)
                ctx["sum_prev"].store(ctx["sum_raw"].load())
                ctx["sum_prev_prev"].store(ctx["sum_prev"].load())
                s3 = ctx["sum_ev3"].event_switch(s)
                s31 = ctx["sum_ev31"].event_switch(s3)
                s312 = ctx["sum_ev312"].event_switch(s31)
                s3123 = ctx["sum_ev3123"].event_switch(s312)
                s31231 = ctx["sum_ev31231"].event_switch(s3123)
                s312312 = ctx["sum_ev312312"].event_switch(s31231)
                llvm.FunctionContext.do_return(s312312)

            module = cursor.main_module()
            @llvm.module_fn(jit, module=module, event=ev1, auto_return=False)
            def on_ev1(ctx):
                body()

            @llvm.module_fn(jit, module=module, event=ev2, auto_return=False)
            def on_ev2(ctx):
                body()

            @llvm.module_fn(jit, module=module, event=ev3, auto_return=False)
            def on_ev3(ctx):
                body()

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        jit.add_package(pkg)
        ns = jit.get_global_namespace()
        ctx_st = ns.struct_info("context_st")
        ev1_fn = ns.event_fn_info("on_ev1")
        ev2_fn = ns.event_fn_info("on_ev2")
        ev3_fn = ns.event_fn_info("on_ev3")
        obj = llvm.RuntimeObject.from_type(ctx_st)
        obj.freeze()

        l_curr_sum = 0
        l_prev_sum = 0
        l_sum_ev3 = 0
        l_sum_ev31 = 0
        l_sum_ev312 = 0
        l_sum_ev3123 = 0
        l_sum_ev31231 = 0
        l_sum_ev312312 = 0
        result_eval = 0
        for i in range(20):
            obj.set_int32("arg1", i)
            obj.set_int32("arg2", i + 1)
            l_prev_prev_sum = l_prev_sum
            l_prev_sum = l_curr_sum
            if i % 3 == 0:
                r = ev1_fn.bind(obj).on_event()
                l_curr_sum = i * 2 + 1
                l_sum_ev3 = l_curr_sum
                l_sum_ev312 = l_sum_ev31
                l_sum_ev312312 = l_sum_ev31231
            elif i % 3 == 1:
                r = ev2_fn.bind(obj).on_event()
                l_curr_sum = i * 2 + 1
                l_sum_ev3 = l_curr_sum
                l_sum_ev3123 = l_sum_ev312
                result_eval = l_sum_ev312312
            else:
                r = ev3_fn.bind(obj).on_event()
                l_sum_ev31 = l_sum_ev3
                l_sum_ev31231 = l_sum_ev3123
            self.assertEqual(obj.get_int32("sum_raw"), l_curr_sum)
            self.assertEqual(obj.get_int32("sum_prev"), l_prev_sum)
            self.assertEqual(obj.get_int32("sum_prev_prev"), l_prev_prev_sum)
            self.assertEqual(obj.get_int32("sum_ev3"), l_sum_ev3)
            self.assertEqual(obj.get_int32("sum_ev31"), l_sum_ev31)
            self.assertEqual(obj.get_int32("sum_ev312"), l_sum_ev312)
            self.assertEqual(obj.get_int32("sum_ev3123"), l_sum_ev3123)
            self.assertEqual(obj.get_int32("sum_ev31231"), l_sum_ev31231)
            self.assertEqual(obj.get_int32("sum_ev312312"), l_sum_ev312312)
            self.assertEqual(r, result_eval)


def _taint_ctx(name):
    """The taint context from the C++ suite: one ev1-scoped input, four
    unscoped outputs and a heap blob for the local-heap slot factory."""
    t = llvm.DType.mk_struct(name, [
        llvm.DType.i32("in_ev1").events(["ev1"]),
        llvm.DType.i32("out_direct"),
        llvm.DType.i32("out_const"),
        llvm.DType.i32("out_stack"),
        llvm.DType.i32("out_heap"),
        llvm.DType.heap("scratch", 64),
    ])
    assert not t._has_error()
    return t


class TestEventScoping(unittest.TestCase):
    """Function-level event scoping and the slot factories' event sets."""

    def test_slot_factories_reject_empty_event_set(self):
        llvm.ErrorContext.clear()
        ctx_type = _taint_ctx("slot_reject_ctx")

        cursor = llvm.Cursor("slot_reject_cur", ctx_type)
        with llvm.CursorContext(cursor):
            module = cursor.main_module()
            fn = module.create_function("slot_reject_fn")
            with llvm.FunctionContext(fn):
                empty = llvm.EventSet()
                self.assertTrue(empty.is_null())
                self.assertFalse(empty.is_global())
                self.assertEqual(empty.count(), 0)

                # A slot may not carry the empty set...
                stack = llvm.Value.mk_stack_var(llvm.DType.i32(), empty)
                self.assertTrue(stack._has_error())
                self.assertIn("only a constant", stack._error_log())
                llvm.ErrorContext.clear()

                heap = llvm.Value.mk_local_heap_var(llvm.DType.i32(), empty)
                self.assertTrue(heap._has_error())
                llvm.ErrorContext.clear()

                named = llvm.Value.mk_global_heap_var(
                    llvm.DType.i32(), "shared", empty)
                self.assertTrue(named._has_error())
                llvm.ErrorContext.clear()

                # ...while a constant may carry it, and is the only thing that may.
                self.assertTrue(llvm.Value.from_int32(0).events().is_null())

                ok_default = llvm.Value.mk_stack_var(llvm.DType.i32())
                self.assertFalse(ok_default._has_error())
                self.assertFalse(ok_default.events().is_null())

                ok_global = llvm.Value.mk_stack_var(
                    llvm.DType.i32(), llvm.EventSet.global_())
                self.assertFalse(ok_global._has_error())
                self.assertTrue(ok_global.events().is_global())

                only_ev1 = llvm.EventSet()
                only_ev1.add_event(llvm.Event.from_name("ev1"))
                ok_narrow = llvm.Value.mk_local_heap_var(llvm.DType.i32(), only_ev1)
                self.assertFalse(ok_narrow._has_error())
                self.assertFalse(ok_narrow.events().is_null())

                ctx = llvm.Value.context()
                ctx["out_direct"].store(llvm.Value.from_int32(1))
                llvm.FunctionContext.do_return(0)
            module.get_function("slot_reject_fn").verify()
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_function_event_is_a_property_of_the_function(self):
        llvm.ErrorContext.clear()
        ctx_type = _taint_ctx("fn_event_ctx")

        cursor = llvm.Cursor("fn_event_cur", ctx_type)
        with llvm.CursorContext(cursor):
            module = cursor.main_module()
            ev1 = llvm.Event.from_name("ev1")
            self.assertFalse(ev1.is_global())

            fe_global = module.create_function("fe_global")
            self.assertFalse(fe_global._has_error())
            self.assertTrue(fe_global.event().is_global())

            fe_scoped = module.create_function("fe_scoped", event=ev1)
            self.assertFalse(fe_scoped._has_error())
            self.assertFalse(fe_scoped.event().is_global())
            self.assertEqual(fe_scoped.event(), ev1)

            self.assertNotEqual(fe_global.event(), ev1)
            self.assertEqual(module.get_function("fe_scoped").event(), ev1)

            # An explicitly empty event is refused, and nothing is registered
            # for it. The C++ core hands back an errored Function; this binding
            # never gets that far -- an errored Event trips the handle guard on
            # the way in -- so the observable half is that no symbol appears.
            with self.assertRaises(AssertionError):
                module.create_function("fe_null_ev",
                                       event=llvm.Event.null("no event"))
            self.assertFalse(module.contains("fe_null_ev"))
            llvm.ErrorContext.clear()

            # A default-constructed Event is the global one, refused the same
            # way: omitting the argument is how a global function is asked for.
            with self.assertRaises(AssertionError):
                module.create_function("fe_default_ev", event=llvm.Event())
            self.assertFalse(module.contains("fe_default_ev"))
            llvm.ErrorContext.clear()

            with llvm.FunctionContext(fe_scoped):
                self.assertEqual(llvm.FunctionContext.event(), ev1)
                llvm.FunctionContext.do_return(0)
            with llvm.FunctionContext(fe_global):
                self.assertTrue(llvm.FunctionContext.event().is_global())
                llvm.FunctionContext.do_return(0)
            # Outside any function the current event is global.
            self.assertTrue(llvm.FunctionContext.event().is_global())
        self.assertFalse(llvm.ErrorContext.has_error())


STATIC_TRIPS = 5


class _StaticLoopEvBuild:
    def __init__(self, jit, ir, fn_name, ctx_name):
        self.jit = jit
        self.ir = ir
        self.fn_name = fn_name
        self.ctx_name = ctx_name


def _build_static_loop_fn(scoped, tag):
    fn_name = "sloopev_fn_" + tag
    ctx_name = "sloopev_ctx_" + tag
    ctx_type = llvm.DType.mk_struct(ctx_name, [
        llvm.DType.i64("n"),
        llvm.DType.i64("result"),
    ])
    assert not ctx_type._has_error()

    jit = llvm.Executor(ctx_type)
    cursor = llvm.Cursor("sloopev_cur_" + tag, ctx_type)
    with llvm.CursorContext(cursor):
        mod = cursor.main_module()
        fn = (mod.create_function(fn_name, event=llvm.Event.from_name("sloopev_ev1"))
              if scoped else mod.create_function(fn_name))
        assert not fn._has_error()
        assert fn.event().is_global() != scoped
        with llvm.FunctionContext(fn):
            ctx = llvm.Value.context()
            acc = llvm.Value.mk_stack_var(llvm.DType.i64())
            acc.store(llvm.Value.from_int64(0))
            i = llvm.FunctionContext.loop_begin_step(
                llvm.Value.from_int64(0), llvm.Value.from_int64(STATIC_TRIPS),
                llvm.Value.from_int64(1), llvm.LoopCheck.NONE, is_static=True)
            assert not i._has_error()
            # The index reads the loop's own stack slot, and a slot's event set
            # defaults to global -- so it matches whatever event the function
            # carries. That is why the unrolled body below is not gated.
            assert i.events().is_global()
            acc.store(acc.load() + i)
            llvm.FunctionContext.loop_end()
            ctx["result"].store(acc.load())
            llvm.FunctionContext.do_return(0)
        mod.get_function(fn_name).verify()
        ir = mod.get_ir()
        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        cursor.cleanup()
        jit.add_package(pkg)
    assert not jit._has_error()
    return _StaticLoopEvBuild(jit, ir, fn_name, ctx_name)


class TestStaticLoopEventScoping(unittest.TestCase):
    """The static twin of the counted loop under event scoping. A static loop is
    unrolled at build time into N straight-line copies with literal indices, so
    it has no header, no backedge and no runtime trip count to corrupt -- an
    event scope changes nothing about it."""

    def _run(self, build):
        ns = build.jit.get_global_namespace()
        obj = llvm.RuntimeObject.from_type(ns.struct_info(build.ctx_name))
        obj.allocate()
        obj.set_int64("n", 0)
        obj.set_int64("result", -1)
        obj.freeze()
        self.assertEqual(obj.get_int64("result"), -1)
        self.assertEqual(ns.event_fn_info(build.fn_name).bind(obj).on_event(), 0)
        return obj.get_int64("result")

    def test_static_loop_under_event_scoping(self):
        llvm.ErrorContext.clear()

        glob = _build_static_loop_fn(False, "glob")
        ev1 = _build_static_loop_fn(True, "ev1")
        self.assertFalse(llvm.ErrorContext.has_error())

        # Unrolled in both: no loop sections, one add per iteration.
        for ir in (glob.ir, ev1.ir):
            self.assertEqual(ir.count("loop_hdr_"), 0)
            self.assertEqual(ir.count("loop_body_"), 0)
            self.assertEqual(ir.count("add i64"), STATIC_TRIPS)
        # The event scope suppresses nothing: same store count, same result.
        self.assertEqual(ev1.ir.count("store i64"), glob.ir.count("store i64"))

        want = (STATIC_TRIPS * (STATIC_TRIPS - 1)) // 2
        self.assertEqual(self._run(glob), want)
        self.assertEqual(self._run(ev1), want)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_static_loop_refuses_the_anchoring_workaround(self):
        """A dynamic loop can anchor its constants to a ctx field so they
        inherit that field's event set. That turns a literal into a runtime
        expression, and a static loop needs literal bounds -- so it refuses."""
        llvm.ErrorContext.clear()
        ctx_type = llvm.DType.mk_struct("sloopev_anch_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64("result"),
        ])
        cursor = llvm.Cursor("sloopev_anch_cur", ctx_type)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function(
                "sloopev_anch_fn", event=llvm.Event.from_name("sloopev_ev1"))
            with llvm.FunctionContext(fn):
                ctx = llvm.Value.context()
                anchored = ctx["n"].lazy_load() * llvm.Value.from_int64(0)
                bad = llvm.FunctionContext.loop_begin_step(
                    anchored, llvm.Value.from_int64(3), llvm.Value.from_int64(1),
                    llvm.LoopCheck.NONE, is_static=True)
                self.assertTrue(bad._has_error())
                self.assertIn("compile-time integer constants", bad._error_log())
                llvm.ErrorContext.clear()

                # The same function still takes a literal-bounded static loop.
                ok = llvm.FunctionContext.loop_begin(
                    llvm.Value.from_int64(3), is_static=True)
                self.assertFalse(ok._has_error())
                llvm.FunctionContext.loop_end()
                llvm.FunctionContext.do_return(0)
            mod.get_function("sloopev_anch_fn").verify()
        cursor.cleanup()
        self.assertFalse(llvm.ErrorContext.has_error())


if __name__ == "__main__":
    unittest.main()
