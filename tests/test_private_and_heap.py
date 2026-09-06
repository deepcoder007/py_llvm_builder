#!/usr/bin/env python3
"""Private (opaque) struct fields + heap-memory temporaries through the Python binding.

Mirrors src/unit_tests/test_dtype_private_codec.x.cpp and test_llvm_heap_memory.x.cpp.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


class _MemStream:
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
            if self.pos + n > len(self.buf):
                return None
            out = bytes(self.buf[self.pos:self.pos + n])
            self.pos += n
            return out
        return _read


class PrivateFieldsTest(unittest.TestCase):
    def test_to_public_and_encode(self):
        # [i8 x, i8 secret_a (private), i32 secret_b (private), i32 y]
        t = llvm.DType.mk_struct("wire", [
            llvm.DType.i8("x"),
            llvm.DType.i8("secret_a").as_private(),
            llvm.DType.i32("secret_b").as_private(),
            llvm.DType.i32("y"),
        ])
        self.assertFalse(t._has_error())

        pub = t.to_public()
        # public projection preserves total size and public-field offsets
        self.assertEqual(pub.field_size(), t.field_size())
        self.assertEqual(pub.num_fields(), 3)  # the two private fields merged to 1 opaque
        opaque_count = sum(1 for i in range(pub.num_fields()) if pub.field(i).is_opaque())
        self.assertEqual(opaque_count, 1)

        # full schema keeps privacy; public schema hides names/types, emits opaque
        full = t.encode()
        self.assertEqual(llvm.DType.decode(full).to_public().encode(), pub.encode())
        pub_str = t.encode(public=True)
        self.assertIn("opaque", pub_str)
        self.assertNotIn("private", pub_str)
        self.assertNotIn("secret_a", pub_str)
        self.assertNotIn("secret_b", pub_str)

    def test_object_public_roundtrip(self):
        t = llvm.DType.mk_struct("obj_pub", [
            llvm.DType.i8("x"),
            llvm.DType.i8("secret_a").as_private(),
            llvm.DType.i32("secret_b").as_private(),
            llvm.DType.i32("y"),
        ])
        obj = llvm.RuntimeObject.from_type(t)
        obj.allocate()
        obj.set_int8("x", 7)
        obj.set_int8("secret_a", 42)
        obj.set_int32("secret_b", 123456)
        obj.set_int32("y", 9)

        m = _MemStream()
        self.assertTrue(obj.encode(m.sink(), public=True))
        d = llvm.RuntimeObject.decode(m.source())
        self.assertFalse(d._has_error())
        # decoded is the public projection: same size, public scalars intact
        self.assertEqual(d.type().field_size(), t.field_size())
        self.assertEqual(d.get_int8("x"), 7)
        self.assertEqual(d.get_int32("y"), 9)

    def test_guards(self):
        self.assertTrue(llvm.DType.i32("ok").as_private().is_private())
        self.assertTrue(llvm.DType.i32().array(4).ref("r").as_private()._has_error())
        self.assertFalse(llvm.DType.opaque("blob", 8, 4)._has_error())


class HeapMemoryTest(unittest.TestCase):
    def _build_and_run(self, seed, n):
        llvm.FunctionContext.set_heap_seed(seed)
        ctx = llvm.DType.mk_struct("heap_py_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64("result"),
            llvm.DType.heap("scratch", 4096),
        ])
        jit = llvm.Executor(ctx)
        cursor = llvm.Cursor("heap_py", ctx)
        slots = []

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def heap_py_fn(c):
                v = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                slots.append(v)
                v.store(c["n"].lazy_load() + llvm.Value.from_int64(7))
                c["result"].store(v.load())

        ns = jit.get_global_namespace()
        args = ns.struct_info("heap_py_ctx")
        fn = ns.event_fn_info("heap_py_fn")
        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()
        obj.set_int64("n", n)
        obj.set_int64("result", -1)
        obj.freeze()
        fn.bind(obj).on_event()
        off = slots[0].heap_offset() if slots else 0xFFFFFFFF
        return obj.get_int64("result"), off

    def test_roundtrip_and_seed(self):
        llvm.ErrorContext.clear()
        r_a, off_a = self._build_and_run(0xA5A5, 20)
        r_b, off_b = self._build_and_run(0x1234, 20)
        r_a2, off_a2 = self._build_and_run(0xA5A5, 20)
        llvm.FunctionContext.clear_heap_seed()

        self.assertEqual(r_a, 27)
        self.assertEqual(r_b, 27)
        self.assertEqual(r_a2, 27)
        # offsets are inside the blob and 8-aligned
        for off in (off_a, off_b, off_a2):
            self.assertLess(off, 4096)
            self.assertEqual(off % 8, 0)
        # same seed+name -> identical layout (reproducible)
        self.assertEqual(off_a, off_a2)
        # Layout varies with the seed -- asserted over a SAMPLE, not over one
        # hand-picked pair. Anonymous heap cells are function-private now, and a
        # function's slack is capped, so a lone i64 has only a handful of legal
        # offsets; any given seed pair collides a noticeable fraction of the
        # time. Picking a pair that happens not to collide would hide that.
        seen = {self._build_and_run(0x5EED + i * 0x9E37, 20)[1] for i in range(8)}
        llvm.FunctionContext.clear_heap_seed()
        self.assertGreaterEqual(len(seen), 2)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_overflow_fails(self):
        # A heap placement failure belongs to the function that caused it, not
        # to the program: ErrorContext never sees it. The function goes null on
        # the spot, and since the blob is cursor-wide every function defined
        # after it in the same cursor is null too, naming the culprit.
        #
        # Built with create_function instead of @llvm.module_fn: the decorator
        # routes through Executor.process_module_fn, whose _assert_ok raises an
        # AssertionError on the now-errored function before the test could look
        # at it.
        llvm.ErrorContext.clear()
        ctx = llvm.DType.mk_struct("heap_of_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.heap("scratch", 4),  # too small for an i64
        ])
        cursor = llvm.Cursor("heap_of", ctx)

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            bad = mod.create_function("heap_of_fn")
            with llvm.FunctionContext(bad):
                v = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                self.assertTrue(v._has_error())
                llvm.FunctionContext.do_return(0)
            self.assertTrue(bad._has_error())
            self.assertIn("heap_of_fn", bad._error_log())
            self.assertIn("heap", bad._error_log())
            self.assertFalse(llvm.ErrorContext.has_error())

            after = mod.create_function("heap_of_after")
            self.assertTrue(after._has_error())
            self.assertIn("heap_of_fn", after._error_log())

        self.assertFalse(llvm.ErrorContext.has_error())

    def test_depth_cap_unsatisfiable(self):
        # The ctx's only blob sits inside the "layer" ref, so reaching it costs
        # two dependent loads. Capping at one leaves nowhere to put the cell,
        # which fails the same way an overflow does.
        llvm.ErrorContext.clear()
        layer = llvm.DType.mk_struct("heap_cap_layer", [
            llvm.DType.heap("scratch", 128),
            llvm.DType.i64("tag"),
        ])
        ctx = llvm.DType.mk_struct("heap_cap_ctx", [
            llvm.DType.i64("n"),
            layer.ref("layer"),
        ])
        cursor = llvm.Cursor("heap_cap", ctx)

        with llvm.CursorContext(cursor):
            mod = cursor.main_module()
            capped = mod.create_function("heap_cap_fn")
            with llvm.FunctionContext(capped):
                v = llvm.Value.mk_local_heap_var(llvm.DType.i64(), max_indirections=1)
                self.assertTrue(v._has_error())
                llvm.FunctionContext.do_return(0)
            self.assertTrue(capped._has_error())
            self.assertIn("heap_cap_fn", capped._error_log())
            self.assertIn("at most 1 indirection", capped._error_log())
            self.assertFalse(llvm.ErrorContext.has_error())

        llvm.ErrorContext.clear()


class NamedHeapVarTest(unittest.TestCase):
    """Mirrors src/unit_tests/test_named_heap_var.x.cpp.

    mk_global_heap_var is cursor-scoped: every function in the cursor asking
    for that name lands on the same blob byte offset.
    """

    def test_shared_across_functions(self):
        llvm.ErrorContext.clear()
        ctx = llvm.DType.mk_struct("nhv_py_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64("result"),
            llvm.DType.heap("scratch", 256),
        ])
        jit = llvm.Executor(ctx)
        cursor = llvm.Cursor("nhv_py", ctx)
        slots = []

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def nhv_py_writer(c):
                acc = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "acc")
                slots.append(acc)
                acc.store(c["n"].lazy_load() * llvm.Value.from_int64(3))

            @llvm.module_fn(jit)
            def nhv_py_reader(c):
                # Never written here; without sharing this reads unrelated bytes.
                acc = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "acc")
                slots.append(acc)
                c["result"].store(acc.load())

        self.assertEqual(len(slots), 2)
        self.assertFalse(slots[0]._has_error())
        self.assertFalse(slots[1]._has_error())
        self.assertEqual(slots[0].heap_offset(), slots[1].heap_offset())

        ns = jit.get_global_namespace()
        obj = llvm.RuntimeObject.from_type(ns.struct_info("nhv_py_ctx"))
        obj.allocate()
        obj.set_int64("n", 14)
        obj.set_int64("result", -1)
        obj.freeze()
        ns.event_fn_info("nhv_py_writer").bind(obj).on_event()
        ns.event_fn_info("nhv_py_reader").bind(obj).on_event()
        self.assertEqual(obj.get_int64("result"), 42)
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_anonymous_stays_unshared(self):
        llvm.ErrorContext.clear()
        ctx = llvm.DType.mk_struct("nhv_anon_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.heap("scratch", 256),
        ])
        jit = llvm.Executor(ctx)
        cursor = llvm.Cursor("nhv_anon", ctx)
        slots = []

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def nhv_anon_fn(c):
                # Two anonymous cells are two distinct unshared slots.
                a = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                b = llvm.Value.mk_local_heap_var(llvm.DType.i64())
                slots.extend((a, b))
                a.store(llvm.Value.from_int64(1))
                b.store(llvm.Value.from_int64(2))

        self.assertFalse(slots[0]._has_error())
        self.assertFalse(slots[1]._has_error())
        self.assertNotEqual(slots[0].heap_offset(), slots[1].heap_offset())
        self.assertFalse(llvm.ErrorContext.has_error())

    def test_empty_name_errors(self):
        """An empty name is a malformed share request, not an anonymous cell."""
        llvm.ErrorContext.clear()
        ctx = llvm.DType.mk_struct("nhv_empty_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.heap("scratch", 256),
        ])
        jit = llvm.Executor(ctx)
        cursor = llvm.Cursor("nhv_empty", ctx)
        seen = {}

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def nhv_empty_fn(c):
                seen["empty"] = llvm.Value.mk_global_heap_var(
                    llvm.DType.i64(), "")
                seen["none"] = llvm.Value.mk_global_heap_var(
                    llvm.DType.i64(), None)

        self.assertTrue(seen["empty"]._has_error())
        self.assertIn("must be non-empty", seen["empty"]._error_log())
        self.assertTrue(seen["none"]._has_error())
        self.assertIn("must not be NULL", seen["none"]._error_log())
        llvm.ErrorContext.clear()

    def test_type_mismatch_errors(self):
        llvm.ErrorContext.clear()
        ctx = llvm.DType.mk_struct("nhv_mm_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.heap("scratch", 256),
        ])
        jit = llvm.Executor(ctx)
        cursor = llvm.Cursor("nhv_mm", ctx)
        seen = {}

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def nhv_mm_fn(c):
                first = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "acc")
                bad = llvm.Value.mk_global_heap_var(llvm.DType.f64(), "acc")
                again = llvm.Value.mk_global_heap_var(llvm.DType.i64(), "acc")
                seen.update(first=first, bad=bad, again=again)
                first.store(c["n"].lazy_load())

        self.assertFalse(seen["first"]._has_error())
        self.assertTrue(seen["bad"]._has_error())
        self.assertIn("does not match", seen["bad"]._error_log())
        self.assertIn("acc", seen["bad"]._error_log())
        # Redeclaring with the original type is still fine, still the same cell.
        self.assertFalse(seen["again"]._has_error())
        self.assertEqual(seen["first"].heap_offset(), seen["again"].heap_offset())
        llvm.ErrorContext.clear()


if __name__ == "__main__":
    unittest.main()
