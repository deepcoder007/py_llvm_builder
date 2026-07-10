"""Port of `src/unit_tests/test_object_wrap_relative.x.cpp`.

Per-Object relative/absolute address mode for ref fields. A relative-mode
object encodes each ref as a self-relative offset from the slot, so a graph
laid out in one buffer stays valid after the buffer is mapped at a different
base address in another process. The second process is simulated by copying
the buffer into a distinct allocation and re-wrapping it (and corrupting the
original, so a stale absolute read would be detectably wrong).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm

ffi = llvm.ffi
RO = llvm.RuntimeObject
Mode = llvm.AddressMode


def align8(n):
    return (n + 7) & ~7


def make_inner():
    return llvm.DType.mk_struct("wrap_rel_inner", [llvm.DType.i32("x"), llvm.DType.i32("y")])


def cptr(seg, off=0):
    return ffi.cast("char *", seg) + off


def slot_i64(seg, off):
    return int(ffi.cast("int64_t *", cptr(seg, off))[0])


def slot_u64(seg, off):
    return int(ffi.cast("uint64_t *", cptr(seg, off))[0])


class WrapRelativeTest(unittest.TestCase):
    def test_absolute_default_unchanged(self):
        llvm.ErrorContext.clear()
        inner_t = make_inner()
        outer_t = llvm.DType.mk_struct("wrap_rel_outer",
                                       [llvm.DType.i32("a"), inner_t.ref("inner")])
        off_inner = outer_t.field_offset(1)
        inner_off = align8(outer_t.field_size())

        seg = ffi.new("char[]", 128)
        outer = RO.wrap_buffer(outer_t, cptr(seg), 128, True)
        inner = RO.wrap_buffer(inner_t, cptr(seg, inner_off), 128 - inner_off, True)
        self.assertEqual(outer.address_mode(), Mode.ABSOLUTE)

        inner.set_int32("x", 7)
        outer.set_object("inner", inner)

        # Absolute mode stores the raw pointer value.
        want = int(ffi.cast("uintptr_t", cptr(seg, inner_off)))
        self.assertEqual(slot_u64(seg, off_inner), want)
        self.assertEqual(outer.get_object("inner").get_int32("x"), 7)

    def test_struct_ref_base_independent(self):
        llvm.ErrorContext.clear()
        inner_t = make_inner()
        outer_t = llvm.DType.mk_struct("wrap_rel_outer2",
                                       [llvm.DType.i32("a"), inner_t.ref("inner")])
        off_inner = outer_t.field_offset(1)
        inner_off = align8(outer_t.field_size())
        used = inner_off + inner_t.field_size()

        seg_a = ffi.new("char[]", 256)
        outer = RO.wrap_buffer_with_mode(outer_t, cptr(seg_a), 256, True, Mode.RELATIVE)
        inner = RO.wrap_buffer_with_mode(inner_t, cptr(seg_a, inner_off), 256 - inner_off,
                                         True, Mode.RELATIVE)
        self.assertEqual(outer.address_mode(), Mode.RELATIVE)
        inner.set_int32("x", 11)
        inner.set_int32("y", 22)
        outer.set_object("inner", inner)

        # Self-relative offset, not an absolute pointer.
        self.assertEqual(slot_i64(seg_a, off_inner), inner_off - off_inner)
        self.assertEqual(outer.get_object("inner").get_int32("x"), 11)

        # Second process: copy bytes to a distinct buffer, then corrupt the
        # original so a stale absolute read would be detectably wrong.
        seg_b = ffi.new("char[]", 256)
        ffi.memmove(seg_b, seg_a, used)
        ffi.cast("int32_t *", cptr(seg_a, inner_off))[0] = 999   # corrupt seg_a.x
        ffi.cast("int32_t *", cptr(seg_a, inner_off + 4))[0] = 888  # corrupt seg_a.y

        outer_b = RO.wrap_buffer_with_mode(outer_t, cptr(seg_b), 256, True, Mode.RELATIVE)
        got_b = outer_b.get_object("inner")
        self.assertFalse(got_b._has_error())
        # Rehydrated against seg_b, so it reads the original values, not seg_a's.
        self.assertEqual(got_b.get_int32("x"), 11)
        self.assertEqual(got_b.get_int32("y"), 22)

    def test_array_ref_base_independent(self):
        llvm.ErrorContext.clear()
        inner_t = make_inner()
        arr_t = inner_t.ref("e").array(2, "arr")
        off0 = align8(arr_t.field_size())
        off1 = off0 + inner_t.field_size()
        used = off1 + inner_t.field_size()

        seg_a = ffi.new("char[]", 256)
        arr = RO.wrap_buffer_with_mode(arr_t, cptr(seg_a), 256, True, Mode.RELATIVE)
        e0 = RO.wrap_buffer_with_mode(inner_t, cptr(seg_a, off0), 256 - off0, True, Mode.RELATIVE)
        e1 = RO.wrap_buffer_with_mode(inner_t, cptr(seg_a, off1), 256 - off1, True, Mode.RELATIVE)
        e0.set_int32("x", 100)
        e1.set_int32("x", 200)
        arr.set_object_at(0, e0)
        arr.set_object_at(1, e1)

        seg_b = ffi.new("char[]", 256)
        ffi.memmove(seg_b, seg_a, used)
        ffi.cast("int32_t *", cptr(seg_a, off0))[0] = -1   # corrupt originals
        ffi.cast("int32_t *", cptr(seg_a, off1))[0] = -1

        arr_b = RO.wrap_buffer_with_mode(arr_t, cptr(seg_b), 256, True, Mode.RELATIVE)
        self.assertEqual(arr_b.get_object_at(0).get_int32("x"), 100)
        self.assertEqual(arr_b.get_object_at(1).get_int32("x"), 200)

    def test_mode_uniformity_guard(self):
        llvm.ErrorContext.clear()
        inner_t = make_inner()
        outer_t = llvm.DType.mk_struct("wrap_rel_guard",
                                       [llvm.DType.i32("a"), inner_t.ref("inner")])
        off_inner = outer_t.field_offset(1)
        inner_off = align8(outer_t.field_size())

        seg = ffi.new("char[]", 128)
        # relative container, absolute child -> rejected.
        outer_rel = RO.wrap_buffer_with_mode(outer_t, cptr(seg), 128, True, Mode.RELATIVE)
        inner_abs = RO.wrap_buffer(inner_t, cptr(seg, inner_off), 128 - inner_off, True)
        outer_rel.set_object("inner", inner_abs)
        self.assertEqual(slot_i64(seg, off_inner), 0)
        self.assertTrue(outer_rel.get_object("inner")._has_error())


if __name__ == "__main__":
    unittest.main()
