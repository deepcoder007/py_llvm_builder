"""Port of `src/unit_tests/test_object_codec.x.cpp`.

Round-trips `RuntimeObject.encode` / `RuntimeObject.decode` over an in-memory
byte buffer, plus a `Package` encode/decode round-trip that loads the restored
package into a fresh Executor and calls the function.
"""
import gc
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class _MemStream:
    """In-memory byte buffer exposing a write sink and a read source, mirroring
    the C++ MemStream helper in the reference test."""

    def __init__(self, data: bytes = b""):
        self.buf = bytearray(data)
        self.pos = 0

    def sink(self):
        def _write(chunk: bytes) -> bool:
            self.buf.extend(chunk)
            return True
        return _write

    def source(self):
        def _read(n: int):
            # Must fully fill n bytes; signal EOF/short read with a short
            # return so decode() can detect truncation.
            if self.pos + n > len(self.buf):
                return None
            out = bytes(self.buf[self.pos:self.pos + n])
            self.pos += n
            return out
        return _read


def _codec_test_cb(_rt_obj):
    return 7


def _free_handle(handle):
    """Deterministically release a wrapper's native handle so a JIT/Executor
    is not kept alive past its scope (the JIT symbol table is process-global)."""
    h = getattr(handle, "_h", None)
    if h and h != llvm.ffi.NULL and handle._FREE is not None:
        handle._FREE(h)
        handle._release()


class TestObjectCodec(unittest.TestCase):

    def test_struct_scalars_and_nested_ref(self):
        inner = llvm.DType.mk_struct("inner", [
            llvm.DType.i32("a"),
            llvm.DType.f32("b"),
            llvm.DType.i16("s"),
            llvm.DType.u8("u"),
        ])
        outer = llvm.DType.mk_struct("outer", [
            llvm.DType.i32("x"),
            llvm.DType.f64("y"),
            llvm.DType.categorical("c", ["lo", "mid", "hi"]),
            inner.ref("child"),
        ])

        o = llvm.RuntimeObject.from_type(outer)
        o.allocate()
        o.set_int32("x", 7)
        o.set_float64("y", 2.5)
        o.set_int32("c", 1)
        child = o.get_object("child")
        child.set_int32("a", 11)
        child.set_float32("b", 1.5)
        child.set_int16("s", -300)
        child.set_uint8("u", 200)

        m = _MemStream()
        self.assertTrue(o.encode(m.sink()))

        d = llvm.RuntimeObject.decode(m.source())
        self.assertFalse(d._has_error())
        self.assertEqual(d.type(), outer)
        self.assertEqual(d.get_int32("x"), 7)
        self.assertEqual(d.get_float64("y"), 2.5)
        self.assertEqual(d.get_int32("c"), 1)
        d_child = d.get_object("child")
        self.assertFalse(d_child._has_error())
        self.assertEqual(d_child.get_int32("a"), 11)
        self.assertEqual(d_child.get_float32("b"), 1.5)
        self.assertEqual(d_child.get_int16("s"), -300)
        self.assertEqual(d_child.get_uint8("u"), 200)
        self.assertTrue(d.freeze())

    def test_top_level_scalar_array(self):
        arr_t = llvm.DType.i32("e").array(4, "arr")
        o = llvm.RuntimeObject.from_type(arr_t)
        for i in range(4):
            o.set_int32_at(i, i * 100 + 1)

        m = _MemStream()
        self.assertTrue(o.encode(m.sink()))

        d = llvm.RuntimeObject.decode(m.source())
        self.assertFalse(d._has_error())
        self.assertEqual(d.type(), arr_t)
        self.assertEqual(d.num_elements(), 4)
        self.assertEqual(d.type().field_size(), arr_t.field_size())
        for i in range(4):
            self.assertEqual(d.get_int32_at(i), i * 100 + 1)

    def test_array_of_ref(self):
        inner = llvm.DType.mk_struct("inner", [
            llvm.DType.i32("a"),
            llvm.DType.i32("b"),
        ])
        arr_t = inner.ref("e").array(3, "arr")
        o = llvm.RuntimeObject.from_type(arr_t)
        o.allocate()
        for i in range(3):
            el = o.get_object_at(i)
            self.assertFalse(el._has_error())
            el.set_int32("a", i * 10)
            el.set_int32("b", i * 10 + 1)

        m = _MemStream()
        self.assertTrue(o.encode(m.sink()))

        d = llvm.RuntimeObject.decode(m.source())
        self.assertFalse(d._has_error())
        self.assertEqual(d.type(), arr_t)
        for i in range(3):
            el = d.get_object_at(i)
            self.assertFalse(el._has_error())
            self.assertEqual(el.get_int32("a"), i * 10)
            self.assertEqual(el.get_int32("b"), i * 10 + 1)

    def test_pointer_object(self):
        inner = llvm.DType.mk_struct("inner", [
            llvm.DType.i32("a"),
            llvm.DType.f64("b"),
        ])
        ptr_t = inner.ref("p")
        o = llvm.RuntimeObject.from_type(ptr_t)
        o.allocate()
        target = o.deref()
        self.assertFalse(target._has_error())
        target.set_int32("a", 99)
        target.set_float64("b", -4.25)

        m = _MemStream()
        self.assertTrue(o.encode(m.sink()))

        d = llvm.RuntimeObject.decode(m.source())
        self.assertFalse(d._has_error())
        self.assertEqual(d.type(), ptr_t)
        d_target = d.deref()
        self.assertFalse(d_target._has_error())
        self.assertEqual(d_target.get_int32("a"), 99)
        self.assertEqual(d_target.get_float64("b"), -4.25)

    def test_top_level_fn_pointer_unfrozen(self):
        s = llvm.DType.mk_struct("s", [
            llvm.DType.fn().ref("cb"),
            llvm.DType.i32("result"),
        ])
        o = llvm.RuntimeObject.from_type(s)
        o.allocate()
        o.set_int32("result", 5)

        m = _MemStream()
        self.assertTrue(o.encode(m.sink()))

        d = llvm.RuntimeObject.decode(m.source())
        self.assertFalse(d._has_error())
        self.assertEqual(d.get_int32("result"), 5)

        # The fn-pointer was not serialized: the object is returned unfrozen and
        # the fn field is reported null until the caller re-binds it.
        self.assertIn("cb", d.null_fields())
        d.set_fn("cb", _codec_test_cb)
        self.assertTrue(d.freeze())

    def test_truncated_and_garbage_streams(self):
        s = llvm.DType.mk_struct("s", [
            llvm.DType.i32("x"),
            llvm.DType.i32("y"),
        ])
        o = llvm.RuntimeObject.from_type(s)
        o.set_int32("x", 1)
        o.set_int32("y", 2)

        full = _MemStream()
        self.assertTrue(o.encode(full.sink()))

        # Truncated: drop the final 3 bytes of the body.
        trunc = _MemStream(bytes(full.buf[:-3]))
        d_trunc = llvm.RuntimeObject.decode(trunc.source())
        self.assertTrue(d_trunc._has_error())

        # Garbage: wrong magic.
        garbage = _MemStream(bytes([0x00, 0x11, 0x22, 0x33,
                                    0x44, 0x55, 0x66, 0x77]))
        d_garbage = llvm.RuntimeObject.decode(garbage.source())
        self.assertTrue(d_garbage._has_error())


class TestPackageRoundTrip(unittest.TestCase):
    """Build a one-function package, persist it (file + stream), restore it,
    load into a fresh Executor and confirm the function still runs.

    The JIT symbol table is process-global, so only one Executor that *defines*
    the symbols is ever alive: the build cursor_module uses finalize=False (it
    never loads into the build JIT), and each test frees its Executor before
    returning."""

    def _build_package(self, sym_name, struct_name):
        @llvm.struct_type(struct_name)
        class ctx_type:
            a: llvm.DType.i32
            b: llvm.DType.i32
            out: llvm.DType.i32

        build_jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor(sym_name, ctx_type)

        @llvm.cursor_module(build_jit, cursor, finalize=False)
        def _build():
            @llvm.module_fn(build_jit)
            def add_fn(ctx):
                ctx["out"].store(ctx["a"].load() + ctx["b"].load())

        pkg = llvm.Package(ctx_type)
        pkg.add(cursor)
        cursor.cleanup()
        # The build JIT never loaded any symbols (finalize=False); drop it so
        # only the loader Executor below defines `add_fn`.
        _free_handle(build_jit)
        gc.collect()
        return pkg, ctx_type, struct_name

    def _run_and_check(self, pkg, ctx_type, struct_name):
        jit = llvm.Executor(ctx_type)
        try:
            jit.add_package(pkg)
            ns = jit.get_global_namespace()
            args = ns.struct_info(struct_name)
            add_fn = ns.event_fn_info("add_fn")
            obj = llvm.RuntimeObject.from_type(args)
            obj.set_int32("a", 17)
            obj.set_int32("b", 25)
            obj.freeze()
            add_fn.bind(obj).on_event()
            self.assertEqual(obj.get_int32("out"), 42)
        finally:
            _free_handle(jit)
            gc.collect()

    def test_encode_decode_round_trip(self):
        pkg, ctx_type, struct_name = self._build_package("rt_stream_v1", "rt_stream_ctx")
        m = _MemStream()
        self.assertTrue(pkg.encode(m.sink()))
        self.assertGreater(len(m.buf), 0)

        restored = llvm.Package.decode(m.source())
        self.assertFalse(restored._has_error())
        self._run_and_check(restored, ctx_type, struct_name)


class TestPackageReplay(unittest.TestCase):
    """Port of the replay tests in `lang/c/tests/test_package_serialize.c`.

    `Package.add_with_replay` also stores the cursor's build log, so a decoded
    package can be turned back into a live, authorable cursor — optionally
    retargeted onto a different context layout."""

    def _build_package(self, cursor_name, struct_name, with_replay):
        @llvm.struct_type(struct_name)
        class ctx_type:
            a: llvm.DType.i32
            b: llvm.DType.i32
            result: llvm.DType.i32

        build_jit = llvm.Executor(ctx_type)
        cursor = llvm.Cursor(cursor_name, ctx_type)

        @llvm.cursor_module(build_jit, cursor, finalize=False)
        def _build():
            @llvm.module_fn(build_jit)
            def add_fn(ctx):
                ctx["result"].store(ctx["a"].load() + ctx["b"].load())

        pkg = llvm.Package(ctx_type)
        if with_replay:
            self.assertTrue(pkg.add_with_replay(cursor))
        else:
            self.assertTrue(pkg.add(cursor))
        self.assertFalse(pkg._has_error())
        # The build JIT never loaded any symbols (finalize=False); drop it so
        # only the Executor built off the rebuilt cursor defines `add_fn`.
        _free_handle(build_jit)
        gc.collect()
        return pkg, ctx_type

    def _round_trip(self, pkg):
        m = _MemStream()
        self.assertTrue(pkg.encode(m.sink()))
        restored = llvm.Package.decode(m.source())
        self.assertFalse(restored._has_error())
        return restored

    def _rebuild_and_run(self, pkg, cursor_name, run_ctx, new_ctx=None):
        """Rebuild `cursor_name` out of the replay graph, JIT the rebuilt
        cursor and run add_fn once. `run_ctx` is the layout the rebuilt cursor
        targets, which is not always the layout it was authored against."""
        cur = (pkg.rebuild_cursor(cursor_name) if new_ctx is None
               else pkg.rebuild_cursor(cursor_name, new_ctx))
        self.assertIsInstance(cur, llvm.Cursor)
        self.assertFalse(cur._has_error())

        jit = llvm.Executor(run_ctx)
        try:
            with llvm.CursorContext(cur):
                mod = cur.main_module()
                fn = mod.get_function("add_fn")
                self.assertTrue(jit.process_module_fn(fn))

            pkg2 = llvm.Package(run_ctx)
            self.assertTrue(pkg2.add(cur))
            jit.add_package(pkg2)
            self.assertFalse(jit._has_error())

            ns = jit.get_global_namespace()
            add_fn = ns.event_fn_info("add_fn")
            self.assertFalse(add_fn._has_error())

            obj = llvm.RuntimeObject.from_type(run_ctx)
            obj.set_int32("a", 7)
            obj.set_int32("b", 5)
            obj.freeze()
            add_fn.bind(obj).on_event()
            self.assertEqual(obj.get_int32("result"), 12)
        finally:
            _free_handle(jit)
            gc.collect()

    def test_replay_round_trip(self):
        llvm.ErrorContext.clear()
        pkg, ctx_type = self._build_package("replay_model", "py_replay_ctx", True)
        pkg2 = self._round_trip(pkg)

        self.assertTrue(pkg2.has_replay_graph())
        self.assertEqual(pkg2.replay_cursor_names(), ["replay_model"])

        # the rebuilt cursor is live: JIT it and run it
        self._rebuild_and_run(pkg2, "replay_model", ctx_type)

    def test_replay_absent_reports_errors(self):
        llvm.ErrorContext.clear()

        # a package added the plain way carries no graph
        plain, _ = self._build_package("plain_model", "py_noreplay_ctx", False)
        plain2 = self._round_trip(plain)
        self.assertFalse(plain2.has_replay_graph())
        self.assertEqual(plain2.replay_cursor_names(), [])

        c1 = plain2.rebuild_cursor("plain_model")
        self.assertIsInstance(c1, llvm.Cursor)
        self.assertTrue(c1._has_error())
        self.assertIn("no replay graph", c1._error_log())

        # an unknown cursor name in a package that does carry a graph
        withr, _ = self._build_package("replay_model", "py_unknown_ctx", True)
        c2 = withr.rebuild_cursor("no_such_cursor")
        self.assertIsInstance(c2, llvm.Cursor)
        self.assertTrue(c2._has_error())
        self.assertGreater(len(c2._error_log()), 0)

        llvm.ErrorContext.clear()

    def _build_evented(self, cursor_name, struct_name):
        """One scoped function and one global one over the same context. The
        function's event is a property of the FUNCTION, not of the context, so
        it has to ride along in the replay graph."""
        ctx_type = llvm.DType.mk_struct(struct_name, [
            llvm.DType.f64("a"),
            llvm.DType.f64("b"),
            llvm.DType.f64("c"),
            llvm.DType.f64("result"),
        ])
        self.assertFalse(ctx_type._has_error())

        cursor = llvm.Cursor(cursor_name, ctx_type)
        with llvm.CursorContext(cursor):
            mod = cursor.main_module()

            scoped = mod.create_function(
                "on_ev1", event=llvm.Event.from_name("ev1"))
            self.assertFalse(scoped._has_error())
            self.assertFalse(scoped.event().is_global())
            with llvm.FunctionContext(scoped):
                ctx = llvm.Value.context()
                ctx["result"].store(ctx["a"].load() + ctx["b"].load())
                llvm.FunctionContext.do_return(0)

            glob = mod.create_function("on_any")
            self.assertTrue(glob.event().is_global())
            with llvm.FunctionContext(glob):
                ctx = llvm.Value.context()
                ctx["c"].store(ctx["a"].load())
                llvm.FunctionContext.do_return(0)
        return cursor, ctx_type

    def test_function_event_survives_the_round_trip(self):
        llvm.ErrorContext.clear()
        cursor, ctx_type = self._build_evented("rp_ev", "py_rp_ev_ctx")

        pkg = llvm.Package(ctx_type)
        self.assertTrue(pkg.add_with_replay(cursor))
        dec = self._round_trip(pkg)
        self.assertTrue(dec.has_replay_graph())

        cur = dec.rebuild_cursor("rp_ev")
        self.assertFalse(cur._has_error())
        with llvm.CursorContext(cur):
            mod = cur.main_module()
            # The scope came back by NAME, not by handle identity: an Event
            # minted outside a cursor context never compares equal to one that
            # came from a cursor, so the name is what the round-trip preserves.
            scoped = mod.get_function("on_ev1").event()
            self.assertFalse(scoped.is_global())
            self.assertEqual(scoped.name(), "ev1")
            self.assertTrue(mod.get_function("on_any").event().is_global())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_replay_retarget(self):
        llvm.ErrorContext.clear()
        pkg, _ = self._build_package("replay_model", "py_retarget_ctx", True)
        pkg2 = self._round_trip(pkg)

        # same fields, reversed order: every offset moves
        ctx2 = llvm.DType.mk_struct("py_retarget_ctx", [
            llvm.DType.i32("result"),
            llvm.DType.i32("b"),
            llvm.DType.i32("a"),
        ])
        self._rebuild_and_run(pkg2, "replay_model", ctx2, ctx2)


if __name__ == "__main__":
    unittest.main()
