#!/usr/bin/env python3
"""Debug-only struct fields through the Python binding.

Mirrors src/unit_tests/test_debug_only_fields.x.cpp.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def _debug_io_ctx(name="dbg_io_ctx"):
    return llvm.DType.mk_struct(name, [
        llvm.DType.i32("n"),
        llvm.DType.i32("hits").as_debug_only(),
        llvm.DType.i32("trace").as_debug_only(),
    ])


def _build_copy_cursor(jit, name, ctx_type, enable_debug):
    """Cursor with one function: trace = hits + 1, both fields debug-only."""
    cursor = llvm.Cursor(name, ctx_type, enable_debug=enable_debug)

    @llvm.cursor_module(jit, cursor, finalize=False)
    def _build():
        def _copy(c):
            c["trace"].store(c["hits"].load() + llvm.Value.from_int32(1))
        _copy.__name__ = name + "_fn"
        llvm.module_fn(jit)(_copy)

    return cursor


def _cursor_ir(cursor):
    with llvm.CursorContext(cursor):
        return cursor.main_module().get_ir()


class DebugOnlyDTypeTest(unittest.TestCase):
    def test_meta_flag_and_copy_on_write(self):
        base = llvm.DType.i64("counter")
        self.assertFalse(base.is_debug_only())

        alias = base
        dbg = base.as_debug_only()
        self.assertFalse(dbg._has_error())
        self.assertTrue(dbg.is_debug_only())
        # copy-on-write: neither the original nor an alias is disturbed
        self.assertFalse(base.is_debug_only())
        self.assertFalse(alias.is_debug_only())
        self.assertEqual(dbg.name(), "counter")
        self.assertTrue(dbg.is_scalar())

    def test_composes_with_private_and_events_both_orders(self):
        a = llvm.DType.f64("px").as_private().as_debug_only().events(["tick"])
        self.assertFalse(a._has_error())
        self.assertTrue(a.is_private())
        self.assertTrue(a.is_debug_only())
        self.assertEqual([a.event_name(i) for i in range(a.num_events())], ["tick"])

        b = llvm.DType.f64("px").events(["tick"]).as_debug_only().as_private()
        self.assertFalse(b._has_error())
        self.assertTrue(b.is_private())
        self.assertTrue(b.is_debug_only())
        self.assertEqual([b.event_name(i) for i in range(b.num_events())], ["tick"])

    def test_legal_on_ref_fields_unlike_private(self):
        cells = llvm.DType.i64().array(4, "cells")
        ref = cells.ref("trace").as_debug_only()
        self.assertFalse(ref._has_error())
        self.assertTrue(ref.is_debug_only())
        # private is scalar-only; debug-only is legal on any valid struct field
        self.assertTrue(cells.ref("trace2").as_private()._has_error())

    def test_absent_from_type_identity(self):
        plain = llvm.DType.i32("x")
        dbg = llvm.DType.i32("x").as_debug_only()
        self.assertEqual(plain, dbg)

        s1 = llvm.DType.mk_struct("ident_ctx", [llvm.DType.i32("n"), plain])
        s2 = llvm.DType.mk_struct("ident_ctx", [llvm.DType.i32("n"), dbg])
        self.assertFalse(s1._has_error())
        self.assertFalse(s2._has_error())
        self.assertTrue(s1.is_superset_of(s2))
        self.assertTrue(s2.is_superset_of(s1))
        self.assertEqual(s1.field_size(), s2.field_size())

    def test_codec_round_trip(self):
        ctx = llvm.DType.mk_struct("codec_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64("hits").as_debug_only(),
            llvm.DType.f64("px").as_private().as_debug_only().events(["tick"]),
        ])
        self.assertFalse(ctx._has_error())

        text = ctx.encode()
        back = llvm.DType.decode(text)
        self.assertFalse(back._has_error())
        self.assertEqual(back.encode(), text)
        self.assertFalse(back.field_by_name("n").is_debug_only())
        self.assertTrue(back.field_by_name("hits").is_debug_only())
        px = back.field_by_name("px")
        self.assertTrue(px.is_debug_only())
        self.assertTrue(px.is_private())
        self.assertEqual([px.event_name(i) for i in range(px.num_events())],
                         ["tick"])

    def test_untagged_encoding_is_byte_identical(self):
        # An untagged type must encode exactly as it did before the flag
        # existed, otherwise every stored v1 spec silently stops matching.
        plain = llvm.DType.mk_struct("plain_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.f32("y"),
        ])
        text = plain.encode()
        self.assertNotIn("debug", text)
        back = llvm.DType.decode(text)
        self.assertFalse(back._has_error())
        self.assertEqual(back.encode(), text)

    def test_to_public_keeps_debug_fields(self):
        # privacy and debug are orthogonal: to_public collapses private runs only
        ctx = llvm.DType.mk_struct("pub_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64("hits").as_debug_only(),
        ])
        pub = ctx.to_public()
        self.assertFalse(pub._has_error())
        self.assertEqual(pub.num_fields(), 2)
        self.assertNotEqual(pub.field_index("hits"), 0xFFFFFFFF)
        self.assertTrue(pub.field_by_name("hits").is_debug_only())
        self.assertEqual(pub.field_size(), ctx.field_size())


class DebugOnlyValueTest(unittest.TestCase):
    """Definition-time taint. No JIT needed."""

    def test_inert_read_is_valid_and_tainted(self):
        llvm.ErrorContext.clear()
        ctx_t = llvm.DType.mk_struct("dbg_read_ctx", [
            llvm.DType.i32("n"),
            llvm.DType.i32("hits").as_debug_only(),
        ])
        cursor = llvm.Cursor("dbg_read", ctx_t)  # debug OFF
        seen = {}

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("read_fn")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                seen["dbg"] = c["hits"].load()
                seen["plain"] = c["n"].load()
                llvm.FunctionContext.do_return(0)

        # debug off, yet the read is a VALID value, not an error
        self.assertFalse(seen["dbg"]._has_error())
        self.assertTrue(seen["dbg"].is_debug_only())
        self.assertFalse(seen["plain"]._has_error())
        self.assertFalse(seen["plain"].is_debug_only())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_taint_propagates_through_ops(self):
        llvm.ErrorContext.clear()
        ctx_t = llvm.DType.mk_struct("dbg_taint_ctx", [
            llvm.DType.i32("n"),
            llvm.DType.f64("w"),
            llvm.DType.i32("hits").as_debug_only(),
        ])
        cursor = llvm.Cursor("dbg_taint", ctx_t, enable_debug=True)

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("taint_fn")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                dbg = c["hits"].load()
                plain = c["n"].load()

                # binary, either operand order
                self.assertTrue((dbg + plain).is_debug_only())
                self.assertTrue((plain + dbg).is_debug_only())
                self.assertFalse((plain + plain).is_debug_only())

                # unary
                self.assertTrue(dbg.abs().is_debug_only())
                self.assertFalse(plain.abs().is_debug_only())

                # typecast
                self.assertTrue(dbg.cast(llvm.DType.i64()).is_debug_only())

                # conditional: through the value arm and through the condition
                cond = plain.lt(llvm.Value.from_int32(3))
                self.assertTrue(cond.cond(dbg, plain).is_debug_only())
                dbg_cond = dbg.lt(llvm.Value.from_int32(3))
                self.assertTrue(dbg_cond.is_debug_only())
                self.assertTrue(dbg_cond.cond(plain, plain).is_debug_only())

                # deep chain stays tainted
                deep = ((dbg + plain) * plain).cast(llvm.DType.i64())
                self.assertTrue(deep.is_debug_only())

                llvm.FunctionContext.do_return(0)

        self.assertFalse(llvm.ErrorContext.has_error())

    def test_store_debug_value_to_normal_field_invalidates_function(self):
        llvm.ErrorContext.clear()
        ctx_t = llvm.DType.mk_struct("dbg_leak_ctx", [
            llvm.DType.i32("out"),
            llvm.DType.i32("hits").as_debug_only(),
        ])
        cursor = llvm.Cursor("dbg_leak", ctx_t, enable_debug=True)

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("leak_fn")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                c["out"].store(c["hits"].load())
                llvm.FunctionContext.do_return(0)
            self.assertTrue(fn._has_error())

            # The poison lives on the shared Impl, so a FRESH handle sees it too.
            refetched = mod.get_function("leak_fn")
            self.assertTrue(refetched._has_error())
            self.assertNotEqual(refetched._error_log(), "")

        llvm.ErrorContext.clear()

    def test_store_debug_value_to_debug_field_is_ok(self):
        llvm.ErrorContext.clear()
        ctx_t = llvm.DType.mk_struct("dbg_ok_ctx", [
            llvm.DType.i32("n"),
            llvm.DType.i32("hits").as_debug_only(),
            llvm.DType.i32("trace").as_debug_only(),
        ])
        cursor = llvm.Cursor("dbg_ok", ctx_t, enable_debug=True)

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("ok_fn")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                c["trace"].store(c["hits"].load() + c["n"].load())
                llvm.FunctionContext.do_return(0)
            self.assertFalse(fn._has_error())
            self.assertFalse(mod.get_function("ok_fn")._has_error())

        self.assertFalse(llvm.ErrorContext.has_error())

    def test_leak_rule_applies_with_debug_disabled_too(self):
        llvm.ErrorContext.clear()
        ctx_t = llvm.DType.mk_struct("dbg_leak_off_ctx", [
            llvm.DType.i32("out"),
            llvm.DType.i32("hits").as_debug_only(),
        ])
        cursor = llvm.Cursor("dbg_leak_off", ctx_t)  # debug OFF

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            fn = mod.create_function("leak_off_fn")
            with llvm.FunctionContext(fn):
                c = llvm.Value.context()
                c["out"].store(c["hits"].load())
                llvm.FunctionContext.do_return(0)
            self.assertTrue(mod.get_function("leak_off_fn")._has_error())

        llvm.ErrorContext.clear()


class DebugOnlyJitTest(unittest.TestCase):
    def _run(self, name, enable_debug, trace_sentinel):
        ctx_t = _debug_io_ctx()
        jit = llvm.Executor(ctx_t, enable_debug=enable_debug)
        cursor = _build_copy_cursor(jit, name, ctx_t, enable_debug)
        pkg = llvm.Package(ctx_t, enable_debug=enable_debug)
        self.assertTrue(pkg.add(cursor))
        jit.add_package(pkg)
        self.assertFalse(jit._has_error())

        ns = jit.get_global_namespace()
        obj = llvm.RuntimeObject.from_type(ns.struct_info("dbg_io_ctx"))
        obj.allocate()
        obj.set_int32("hits", 41)
        obj.set_int32("trace", trace_sentinel)
        obj.freeze()
        ns.event_fn_info(name + "_fn").bind(obj).on_event()
        return obj.get_int32("trace")

    def test_debug_enabled_reads_and_writes_normally(self):
        llvm.ErrorContext.clear()
        self.assertEqual(self._run("dbg_on", True, 0), 42)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_debug_disabled_drops_the_write(self):
        # debug off: the store never reached the IR, so the sentinel survives
        llvm.ErrorContext.clear()
        self.assertEqual(self._run("dbg_off", False, 7), 7)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_debug_disabled_emits_no_load_for_the_debug_field(self):
        llvm.ErrorContext.clear()
        ctx_t = _debug_io_ctx()

        jit_on = llvm.Executor(ctx_t, enable_debug=True)
        ir_on = _cursor_ir(_build_copy_cursor(jit_on, "ir_on", ctx_t, True))

        jit_off = llvm.Executor(ctx_t)
        ir_off = _cursor_ir(_build_copy_cursor(jit_off, "ir_off", ctx_t, False))

        # the debug build loads and stores; the release build does neither
        self.assertIn("load", ir_on)
        self.assertIn("store", ir_on)
        self.assertNotIn("load", ir_off)
        self.assertNotIn("store", ir_off)
        self.assertFalse(llvm.ErrorContext.has_error())


class DebugOnlyMatchTest(unittest.TestCase):
    def test_default_flag_is_false_everywhere(self):
        ctx_t = _debug_io_ctx()
        self.assertFalse(llvm.Cursor("defaults", ctx_t).enable_debug())
        self.assertFalse(llvm.Package(ctx_t).enable_debug())
        self.assertFalse(llvm.Executor(ctx_t).enable_debug())

    def test_matching_flags_accept(self):
        llvm.ErrorContext.clear()
        ctx_t = _debug_io_ctx()
        jit = llvm.Executor(ctx_t, enable_debug=True)
        cursor = _build_copy_cursor(jit, "m_ok", ctx_t, True)
        pkg = llvm.Package(ctx_t, enable_debug=True)
        self.assertTrue(pkg.add(cursor))
        self.assertTrue(cursor.enable_debug())
        self.assertTrue(pkg.enable_debug())
        self.assertTrue(jit.enable_debug())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_package_rejects_mismatched_cursor_both_directions(self):
        ctx_t = _debug_io_ctx()

        llvm.ErrorContext.clear()
        jit = llvm.Executor(ctx_t, enable_debug=True)
        dbg_cursor = _build_copy_cursor(jit, "m_a", ctx_t, True)
        plain_pkg = llvm.Package(ctx_t)
        self.assertFalse(plain_pkg.add(dbg_cursor))
        # rejection warns, it does not put the package into an error state
        self.assertFalse(plain_pkg._has_error())
        self.assertTrue(llvm.ErrorContext.has_error())

        llvm.ErrorContext.clear()
        jit2 = llvm.Executor(ctx_t)
        plain_cursor = _build_copy_cursor(jit2, "m_b", ctx_t, False)
        dbg_pkg = llvm.Package(ctx_t, enable_debug=True)
        self.assertFalse(dbg_pkg.add(plain_cursor))
        self.assertFalse(dbg_pkg._has_error())
        self.assertTrue(llvm.ErrorContext.has_error())
        llvm.ErrorContext.clear()

    def test_executor_rejects_mismatched_package_both_directions(self):
        ctx_t = _debug_io_ctx()

        llvm.ErrorContext.clear()
        builder = llvm.Executor(ctx_t, enable_debug=True)
        dbg_cursor = _build_copy_cursor(builder, "x_a", ctx_t, True)
        dbg_pkg = llvm.Package(ctx_t, enable_debug=True)
        self.assertTrue(dbg_pkg.add(dbg_cursor))
        plain_exec = llvm.Executor(ctx_t)
        plain_exec.add_package(dbg_pkg)
        # this side marks the executor, unlike the package path
        self.assertTrue(plain_exec._has_error())

        llvm.ErrorContext.clear()
        builder2 = llvm.Executor(ctx_t)
        plain_cursor = _build_copy_cursor(builder2, "x_b", ctx_t, False)
        plain_pkg = llvm.Package(ctx_t)
        self.assertTrue(plain_pkg.add(plain_cursor))
        dbg_exec = llvm.Executor(ctx_t, enable_debug=True)
        dbg_exec.add_package(plain_pkg)
        self.assertTrue(dbg_exec._has_error())
        llvm.ErrorContext.clear()


if __name__ == "__main__":
    unittest.main()
