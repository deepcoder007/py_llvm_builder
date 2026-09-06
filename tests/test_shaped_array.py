#!/usr/bin/env python3
# Shaped arrays: DType.array(shape) tags a flat [N x T] with the dims whose
# product is N, and Value.at(indices) folds N row-major indices back into the
# one flat entry index. Storage never changes -- a shaped array and its flat
# twin have the same field_size, offsets and lowered type.

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm
from llvm_builder_cffi._ffi import ffi, lib


class ShapedDTypeTest(unittest.TestCase):
    def test_shape_rank_and_dim(self):
        t = llvm.DType.i64().array([3, 4], "cells")
        self.assertFalse(t._has_error())
        self.assertEqual(t.num_elements(), 12)
        self.assertEqual(t.rank(), 2)
        self.assertEqual(t.shape(), [3, 4])
        self.assertEqual(t.dim(0), 3)
        self.assertEqual(t.dim(1), 4)
        self.assertEqual(t.dim(2), 0)

        cube = llvm.DType.i64().array((2, 3, 4))
        self.assertEqual(cube.num_elements(), 24)
        self.assertEqual(cube.rank(), 3)
        self.assertEqual(cube.shape(), [2, 3, 4])

    def test_flat_array_is_rank_one_and_non_array_is_rank_zero(self):
        flat = llvm.DType.i64().array(12)
        self.assertEqual(flat.rank(), 1)
        self.assertEqual(flat.shape(), [12])
        self.assertEqual(flat.dim(0), 12)

        self.assertEqual(llvm.DType.i64().rank(), 0)
        self.assertEqual(llvm.DType.i64().shape(), [])
        self.assertEqual(llvm.DType.i64().array(4).ref().rank(), 0)

    def test_rank_one_shape_normalizes_to_flat(self):
        self.assertEqual(llvm.DType.i64().array([12]), llvm.DType.i64().array(12))
        self.assertEqual(llvm.DType.i64().array([12]).rank(), 1)

    def test_raw_shape_with_capacity_below_rank(self):
        # lb_dtype_shape reports the true rank but writes only min(rank, cap).
        t = llvm.DType.i64().array([2, 3, 4])
        out = ffi.new("uint32_t[]", [99, 99, 99, 99])
        self.assertEqual(int(lib.lb_dtype_shape(t._h, out, 2)), 3)
        self.assertEqual([int(out[i]) for i in range(4)], [2, 3, 99, 99])

        out = ffi.new("uint32_t[]", [99, 99, 99, 99])
        self.assertEqual(int(lib.lb_dtype_shape(t._h, out, 0)), 3)
        self.assertEqual([int(out[i]) for i in range(4)], [99, 99, 99, 99])

    def test_rejects_empty_zero_and_overflowing_shapes(self):
        self.assertTrue(llvm.DType.i64().array([])._has_error())
        self.assertTrue(llvm.DType.i64().array([3, 0])._has_error())
        self.assertTrue(llvm.DType.i64().array([0, 3])._has_error())
        self.assertTrue(llvm.DType.i64().array([0x10000, 0x10000])._has_error())
        self.assertFalse(llvm.DType.i64().array([3, 4], "named")._has_error())

    def test_storage_layout_matches_the_flat_twin(self):
        self.assertEqual(llvm.DType.i64().array([3, 4]).field_size(),
                         llvm.DType.i64().array(12).field_size())
        self.assertEqual(llvm.DType.i32().array([2, 3, 4]).field_size(),
                         llvm.DType.i32().array(24).field_size())

        shaped_ctx = llvm.DType.mk_struct("py_shaped_layout_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64().array([3, 4], "cells").ref("m"),
            llvm.DType.i64("out")])
        flat_ctx = llvm.DType.mk_struct("py_flat_layout_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64().array(12, "cells").ref("m"),
            llvm.DType.i64("out")])
        self.assertEqual(shaped_ctx.field_size(), flat_ctx.field_size())
        self.assertEqual(shaped_ctx.num_fields(), flat_ctx.num_fields())
        for i in range(shaped_ctx.num_fields()):
            self.assertEqual(shaped_ctx.field_offset(i), flat_ctx.field_offset(i))

    def test_encode_decode_round_trip_keeps_the_rank(self):
        t = llvm.DType.i64().array([3, 4], "cells")
        spec = t.encode()
        self.assertIn("(shape 3 4)", spec)
        back = llvm.DType.decode(spec)
        self.assertFalse(back._has_error())
        self.assertEqual(back, t)
        self.assertEqual(back.rank(), 2)
        self.assertEqual(back.shape(), [3, 4])
        self.assertEqual(back.encode(), spec)

        ref = llvm.DType.i64().array([2, 3, 4], "cube").ref("p")
        ref_back = llvm.DType.decode(ref.encode())
        self.assertEqual(ref_back, ref)
        self.assertEqual(ref_back.inner_type().rank(), 3)

        # A flat array must encode exactly as it did before shapes existed.
        self.assertNotIn("shape", llvm.DType.i64().array(12).encode())
        self.assertNotIn("shape", llvm.DType.i64().array([12]).encode())


class ShapedIndexTest(unittest.TestCase):
    def _fire(self, stem, dims, cells, emit):
        # Build a ctx carrying one shaped array, JIT `emit`, fire it once and
        # hand back the `cells` i64 slots that landed in the backing buffer.
        ctx_t = llvm.DType.mk_struct(f"{stem}_ctx", [
            llvm.DType.i64("n"),
            llvm.DType.i64().array(dims, "cells").ref("shaped")])
        jit = llvm.Executor(ctx_t)
        cursor = llvm.Cursor(stem, ctx_t)

        @llvm.cursor_module(jit, cursor)
        def _build():
            @llvm.module_fn(jit)
            def shaped_fn(ctx):
                emit(ctx)

        ns = jit.get_global_namespace()
        args = ns.struct_info(f"{stem}_ctx")
        fn = ns.event_fn_info("shaped_fn")

        obj = llvm.RuntimeObject.from_type(args)
        obj.allocate()
        obj.set_int64("n", cells)
        buf = llvm.RuntimeObject.from_type(llvm.DType.i64().array(cells))
        for i in range(cells):
            buf.set_int64_at(i, -1)
        obj.set_object("shaped", buf)
        obj.freeze()

        fn.bind(obj).on_event()
        self.assertFalse(llvm.ErrorContext.has_error())
        after = obj.get_object("shaped")
        return [after.get_int64_at(i) for i in range(cells)]

    def test_store_through_at_is_row_major_2d(self):
        def emit(ctx):
            i = llvm.FunctionContext.loop_begin(llvm.Value.from_int64(3))
            j = llvm.FunctionContext.loop_begin(llvm.Value.from_int64(4))
            ctx["shaped"].at([i, j]).store(i * llvm.Value.from_int64(10) + j)
            llvm.FunctionContext.loop_end()
            llvm.FunctionContext.loop_end()

        got = self._fire("py_sa_2d", [3, 4], 12, emit)
        self.assertEqual(got, [r * 10 + c for r in range(3) for c in range(4)])

    def test_store_through_at_is_row_major_3d(self):
        def emit(ctx):
            a = llvm.FunctionContext.loop_begin(llvm.Value.from_int64(2))
            b = llvm.FunctionContext.loop_begin(llvm.Value.from_int64(3))
            d = llvm.FunctionContext.loop_begin(llvm.Value.from_int64(4))
            ctx["shaped"].at([a, b, d]).store(
                a * llvm.Value.from_int64(100) + b * llvm.Value.from_int64(10) + d)
            llvm.FunctionContext.loop_end()
            llvm.FunctionContext.loop_end()
            llvm.FunctionContext.loop_end()

        got = self._fire("py_sa_3d", [2, 3, 4], 24, emit)
        self.assertEqual(got, [x * 100 + y * 10 + z
                               for x in range(2) for y in range(3) for z in range(4)])

    def test_at_on_a_flat_array_takes_one_index(self):
        def emit(ctx):
            i = llvm.FunctionContext.loop_begin(llvm.Value.from_int64(6))
            ctx["shaped"].at([i]).store(i * llvm.Value.from_int64(3))
            llvm.FunctionContext.loop_end()

        got = self._fire("py_sa_flat", 6, 6, emit)
        self.assertEqual(got, [i * 3 for i in range(6)])

    def _definition_fails(self, stem, emit):
        # Build a body that is expected to produce an errored Value and report
        # whether it did. Nothing is JITed, so an expected failure costs nothing.
        ctx_t = llvm.DType.mk_struct(f"{stem}_ctx", [
            llvm.DType.i64("j"),
            llvm.DType.i64().array([3, 4], "cells").ref("shaped")])
        jit = llvm.Executor(ctx_t)
        cursor = llvm.Cursor(stem, ctx_t)
        seen = []

        @llvm.cursor_module(jit, cursor, finalize=False)
        def _build():
            @llvm.module_fn(jit, verify=False)
            def bad_fn(ctx):
                seen.append(emit(ctx)._has_error())
                llvm.ErrorContext.clear()

        llvm.ErrorContext.clear()
        return seen[0]

    def test_wrong_index_count_errors(self):
        i64c = llvm.Value.from_int64
        self.assertTrue(self._definition_fails(
            "py_sa_under", lambda ctx: ctx["shaped"].at([i64c(0)])))
        self.assertTrue(self._definition_fails(
            "py_sa_over", lambda ctx: ctx["shaped"].at([i64c(0), i64c(1), i64c(2)])))
        self.assertTrue(self._definition_fails(
            "py_sa_none", lambda ctx: ctx["shaped"].at([])))

    def test_constant_index_out_of_its_axis_errors(self):
        i64c = llvm.Value.from_int64
        # 4 is a legal flat offset into the 12 cells but not a legal column.
        self.assertTrue(self._definition_fails(
            "py_sa_oob_col", lambda ctx: ctx["shaped"].at([i64c(0), i64c(4)])))
        self.assertTrue(self._definition_fails(
            "py_sa_oob_row", lambda ctx: ctx["shaped"].at([i64c(3), i64c(0)])))
        self.assertFalse(self._definition_fails(
            "py_sa_in_range", lambda ctx: ctx["shaped"].at([i64c(2), i64c(3)])))


if __name__ == "__main__":
    unittest.main()
