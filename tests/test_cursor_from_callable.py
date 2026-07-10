#!/usr/bin/env python3
"""Cursor.from_callable + the Value.field type hint through the Python binding.

Mirrors src/unit_tests/test_cursor_from_callable.x.cpp: from_callable derives a
context struct from the fields a builder touches, Value.field(name, hint) is how
the builder declares them, and the same hint widens reads against a hand-written
context when that is lossless.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

_NO_FIELD = 0xFFFFFFFF


def _ctx_struct_of(cursor):
    return cursor.context().inner_type()


def _run_single_fn(cursor, name, a_value):
    """Load `cursor` into a fresh Executor, run its single function against one
    object, and return ctx["out"]."""
    ctx_struct = _ctx_struct_of(cursor)
    jit = llvm.Executor(ctx_struct)
    pkg = llvm.Package(ctx_struct)
    pkg.add(cursor)
    cursor.cleanup()
    jit.add_package(pkg)

    ns = jit.get_global_namespace()
    rt_struct = ns.struct_info(ctx_struct.name())
    fn = ns.event_fn_info(f"{name}_fn")

    obj = llvm.RuntimeObject.from_type(rt_struct)
    obj.allocate()
    obj.set_int64("a", a_value)
    obj.set_int64("out", 0)
    obj.freeze()
    fn.bind(obj).on_event()
    return obj.get_int64("out")


class CursorFromCallableTest(unittest.TestCase):
    def test_minimum_field_set(self):
        # "spare" is declared but never loaded or stored -- it is still part of
        # the context. "never_touched" is not declared at all, so it is absent.
        def _build():
            ctx = llvm.Value.context()
            a = ctx.field("a", llvm.DType.i64())
            out = ctx.field("out", llvm.DType.i64())
            unused = ctx.field("spare", llvm.DType.i64())
            self.assertFalse(unused._has_error())
            out.store(a.load() * llvm.Value.from_int64(2))

        c = llvm.Cursor.from_callable("min_set", _build)
        self.assertFalse(c._has_error(), c._error_log())

        ctx_t = _ctx_struct_of(c)
        self.assertEqual(ctx_t.num_fields(), 3)
        self.assertNotEqual(ctx_t.field_index("a"), _NO_FIELD)
        self.assertNotEqual(ctx_t.field_index("out"), _NO_FIELD)
        self.assertNotEqual(ctx_t.field_index("spare"), _NO_FIELD)
        self.assertEqual(ctx_t.field_index("never_touched"), _NO_FIELD)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_declaration_order_is_preserved(self):
        def _build():
            ctx = llvm.Value.context()
            ctx.field("z", llvm.DType.i64())
            ctx.field("a", llvm.DType.i32())
            ctx.field("m", llvm.DType.f64())

        c = llvm.Cursor.from_callable("decl_order", _build)
        self.assertFalse(c._has_error(), c._error_log())

        ctx_t = _ctx_struct_of(c)
        self.assertEqual(ctx_t.num_fields(), 3)
        self.assertEqual([ctx_t.field(i).name() for i in range(3)], ["z", "a", "m"])
        # and the hints really became the field types
        self.assertEqual(ctx_t.field(0), llvm.DType.i64("z"))
        self.assertEqual(ctx_t.field(1), llvm.DType.i32("a"))
        self.assertEqual(ctx_t.field(2), llvm.DType.f64("m"))
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_struct_and_module_naming(self):
        def _build():
            ctx = llvm.Value.context()
            ctx.field("out", llvm.DType.i64()).store(llvm.Value.from_int64(1))

        c = llvm.Cursor.from_callable("my_cursor", _build)
        self.assertFalse(c._has_error(), c._error_log())
        self.assertEqual(c.name(), "my_cursor")
        self.assertEqual(_ctx_struct_of(c).name(), "my_cursor_ctx")
        self.assertEqual(c.main_module().name(), "my_cursor")
        self.assertFalse(c.main_module().get_function("my_cursor_fn")._has_error())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_repeated_access_collapses_to_one_field(self):
        def _build():
            ctx = llvm.Value.context()
            a1 = ctx.field("a", llvm.DType.i64())
            b = ctx.field("b", llvm.DType.i64())
            a2 = ctx.field("a", llvm.DType.i64())
            b.store(a1.load() + a2.load())

        c = llvm.Cursor.from_callable("dedup", _build)
        self.assertFalse(c._has_error(), c._error_log())
        ctx_t = _ctx_struct_of(c)
        self.assertEqual(ctx_t.num_fields(), 2)
        self.assertEqual([ctx_t.field(i).name() for i in range(2)], ["a", "b"])
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_unhinted_field_access_errors(self):
        def _build():
            ctx = llvm.Value.context()
            a = ctx["a"]      # no hint -- the field cannot be invented
            self.assertTrue(a._has_error())

        c = llvm.Cursor.from_callable("unhinted", _build)
        self.assertTrue(c._has_error())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_conflicting_hints_for_one_name_error(self):
        def _build():
            ctx = llvm.Value.context()
            ctx.field("a", llvm.DType.i64())
            ctx.field("a", llvm.DType.f64())

        c = llvm.Cursor.from_callable("conflict", _build)
        self.assertTrue(c._has_error())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_jit_round_trip(self):
        def _build():
            ctx = llvm.Value.context()
            a = ctx.field("a", llvm.DType.i64())
            out = ctx.field("out", llvm.DType.i64())
            out.store(a.load() * llvm.Value.from_int64(2))

        c = llvm.Cursor.from_callable("rt", _build)
        self.assertFalse(c._has_error(), c._error_log())
        self.assertEqual(_run_single_fn(c, "rt", 21), 42)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_explicit_return_is_not_double_closed(self):
        def _build():
            ctx = llvm.Value.context()
            a = ctx.field("a", llvm.DType.i64())
            out = ctx.field("out", llvm.DType.i64())
            out.store(a.load() + llvm.Value.from_int64(1))
            llvm.FunctionContext.do_return(0)

        c = llvm.Cursor.from_callable("explicit_ret", _build)
        self.assertFalse(c._has_error(), c._error_log())
        self.assertEqual(_run_single_fn(c, "explicit_ret", 41), 42)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_builder_exception_is_reraised(self):
        # A cffi callback cannot unwind through C, so the binding stashes the
        # exception and re-raises it once from_callable has returned.
        def _build():
            llvm.Value.context().field("a", llvm.DType.i64())
            raise ValueError("builder blew up")

        with self.assertRaises(ValueError):
            llvm.Cursor.from_callable("boom", _build)
        llvm.ErrorContext.clear()

    def test_argument_errors(self):
        empty_name = llvm.Cursor.from_callable(
            "", lambda: llvm.Value.context().field("a", llvm.DType.i64()))
        self.assertTrue(empty_name._has_error())

        no_fields = llvm.Cursor.from_callable("no_fields", lambda: None)
        self.assertTrue(no_fields._has_error())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_two_cursors_in_one_process(self):
        def _double():
            ctx = llvm.Value.context()
            ctx.field("out", llvm.DType.i64()).store(
                ctx.field("a", llvm.DType.i64()).load() * llvm.Value.from_int64(2))

        def _plus_five():
            ctx = llvm.Value.context()
            ctx.field("out", llvm.DType.i64()).store(
                ctx.field("a", llvm.DType.i64()).load() + llvm.Value.from_int64(5))

        c1 = llvm.Cursor.from_callable("twin_one", _double)
        c2 = llvm.Cursor.from_callable("twin_two", _plus_five)
        self.assertFalse(c1._has_error(), c1._error_log())
        self.assertFalse(c2._has_error(), c2._error_log())
        self.assertEqual(_run_single_fn(c1, "twin_one", 10), 20)
        self.assertEqual(_run_single_fn(c2, "twin_two", 10), 15)
        self.assertFalse(llvm.ErrorContext.has_error())


class FieldTypeHintTest(unittest.TestCase):
    """Hints against a hand-written context (from_callable not involved)."""

    def test_widened_load_against_declared_context(self):
        # Declared i8, read as i64. The load must sign-extend.
        ctx_t = llvm.DType.mk_struct("widen_ctx", [
            llvm.DType.i8("a"),
            llvm.DType.i64("out"),
        ])
        jit = llvm.Executor(ctx_t)
        cursor = llvm.Cursor("widen", ctx_t)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def widen_fn(ctx):
                a = ctx.field("a", llvm.DType.i64())
                self.assertFalse(a._has_error())
                a_val = a.load()
                self.assertEqual(a_val.type(), llvm.DType.i64())
                ctx["out"].store(a_val * llvm.Value.from_int64(2))

        ns = jit.get_global_namespace()
        rt_struct = ns.struct_info("widen_ctx")
        fn = ns.event_fn_info("widen_fn")
        for value in (21, -5):
            obj = llvm.RuntimeObject.from_type(rt_struct)
            obj.allocate()
            obj.set_int8("a", value)
            obj.set_int64("out", 0)
            obj.freeze()
            fn.bind(obj).on_event()
            self.assertEqual(obj.get_int64("out"), value * 2)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_widened_store_is_refused(self):
        ctx_t = llvm.DType.mk_struct("widen_store_ctx", [
            llvm.DType.i8("a"),
            llvm.DType.i64("out"),
        ])
        cursor = llvm.Cursor("widen_store", ctx_t)
        with llvm.CursorContext(cursor):
            ir_fn = cursor.main_module().create_function("widen_store_fn")
            with llvm.FunctionContext(ir_fn):
                ctx = llvm.Value.context()
                # The pointer node is still ref<i8>, so the pre-existing
                # pointer/value type-match check is satisfied and the only thing
                # that can reject this is the widened-view guard.
                a = ctx.field("a", llvm.DType.i64())
                self.assertFalse(a._has_error())
                self.assertEqual(a.type(), llvm.DType.i8().ref())
                a.store(llvm.Value.from_int8(7))
                self.assertTrue(a._has_error())
                llvm.FunctionContext.do_return(0)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_lossy_hint_returns_error_value(self):
        ctx_t = llvm.DType.mk_struct("lossy_ctx", [
            llvm.DType.i32("a"),
            llvm.DType.f64("b"),
            llvm.DType.i64("out"),
        ])
        cursor = llvm.Cursor("lossy", ctx_t)
        with llvm.CursorContext(cursor):
            ir_fn = cursor.main_module().create_function("lossy_fn")
            with llvm.FunctionContext(ir_fn):
                ctx = llvm.Value.context()
                self.assertTrue(ctx.field("a", llvm.DType.i8())._has_error())     # narrowing
                self.assertTrue(ctx.field("b", llvm.DType.i8())._has_error())     # f64 -> i8
                self.assertTrue(ctx.field("a", llvm.DType.u32())._has_error())    # sign crossing
                self.assertTrue(ctx.field("out", llvm.DType.f64())._has_error())  # i64 -> f64
                # an exact hint is always accepted and changes nothing
                self.assertFalse(ctx.field("a", llvm.DType.i32())._has_error())
                llvm.FunctionContext.do_return(0)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_exact_hint_matches_unhinted_access(self):
        ctx_t = llvm.DType.mk_struct("exact_ctx", [
            llvm.DType.i8("small"),
            llvm.DType.i64("a"),
        ])
        cursor = llvm.Cursor("exact", ctx_t)
        with llvm.CursorContext(cursor):
            ir_fn = cursor.main_module().create_function("exact_fn")
            with llvm.FunctionContext(ir_fn):
                ctx = llvm.Value.context()
                plain = ctx["a"]
                hinted = ctx.field("a", llvm.DType.i64())
                self.assertFalse(hinted._has_error())
                self.assertTrue(plain.same(hinted))

                plain_small = ctx["small"]
                widened_small = ctx.field("small", llvm.DType.i64())
                self.assertFalse(widened_small._has_error())
                self.assertFalse(plain_small.same(widened_small))
                llvm.FunctionContext.do_return(0)
        self.assertFalse(llvm.ErrorContext.has_error())


class LosslessConvertibleTest(unittest.TestCase):
    def test_allowed(self):
        allowed = [
            (llvm.DType.i32(), llvm.DType.i32()),   # identity
            (llvm.DType.i8(), llvm.DType.i16()),    # signed widening
            (llvm.DType.i8(), llvm.DType.i64()),
            (llvm.DType.i32(), llvm.DType.i64()),
            (llvm.DType.u8(), llvm.DType.u32()),    # unsigned widening
            (llvm.DType.u32(), llvm.DType.u64()),
            (llvm.DType.f16(), llvm.DType.f32()),   # float widening
            (llvm.DType.f32(), llvm.DType.f64()),
            (llvm.DType.bool(), llvm.DType.i32()),  # bool -> integer
            (llvm.DType.bool(), llvm.DType.u8()),
            (llvm.DType.i16(), llvm.DType.f32()),   # mantissa covers the source
            (llvm.DType.i32(), llvm.DType.f64()),
            (llvm.DType.u8(), llvm.DType.f16()),
        ]
        for src, dst in allowed:
            with self.subTest(src=src.encode(), dst=dst.encode()):
                self.assertTrue(src.is_lossless_convertible_to(dst))

    def test_rejected(self):
        rejected = [
            (llvm.DType.i64(), llvm.DType.i32()),   # narrowing
            (llvm.DType.f64(), llvm.DType.f32()),
            (llvm.DType.i32(), llvm.DType.u32()),   # sign crossing
            (llvm.DType.u32(), llvm.DType.i32()),
            (llvm.DType.u8(), llvm.DType.i16()),
            (llvm.DType.i64(), llvm.DType.f64()),   # mantissa too narrow
            (llvm.DType.i32(), llvm.DType.f32()),
            (llvm.DType.f64(), llvm.DType.i32()),   # float -> int
            (llvm.DType.f32(), llvm.DType.i64()),
            (llvm.DType.i32(), llvm.DType.bool()),  # nothing widens into bool
            (llvm.DType.i32().ref(), llvm.DType.i64().ref()),        # non-scalars
            (llvm.DType.i32().array(4), llvm.DType.i64().array(4)),
            (llvm.DType.categorical("c", ["a", "b"]), llvm.DType.i32()),
        ]
        for src, dst in rejected:
            with self.subTest(src=src.encode(), dst=dst.encode()):
                self.assertFalse(src.is_lossless_convertible_to(dst))


if __name__ == "__main__":
    unittest.main()
