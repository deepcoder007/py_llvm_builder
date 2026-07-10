#!/usr/bin/env python3
"""RuntimeView over the cffi Python binding.

Exercises reinterpreting a RuntimeObject's bytes: an i32 buffer as f32, an f64
struct field as two i32 words, a 1-D array reshaped/transposed to nd, reversed,
and arbitrarily permuted, plus write-through and clean failure modes.
"""

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import llvm_builder_cffi as llvm


def mk_i32_array(n):
    o = llvm.RuntimeObject.from_type(llvm.DType.i32().array(n))
    for i in range(n):
        o[i] = i
    return o


class TestView(unittest.TestCase):
    def test_reinterpret_i32_as_f32(self):
        fvals = [1.5, -2.25, 3.75, 0.0]
        o = llvm.RuntimeObject.from_type(llvm.DType.i32().array(4))
        for i, f in enumerate(fvals):
            o[i] = struct.unpack("<i", struct.pack("<f", f))[0]
        v = llvm.RuntimeView.over(o, llvm.DType.f32())
        self.assertFalse(v._has_error())
        self.assertEqual(v.rank(), 1)
        self.assertEqual(v.num_elements(), 4)
        for i, f in enumerate(fvals):
            self.assertEqual(v.get(i), f)

    def test_reinterpret_struct_field_f64_as_two_i32(self):
        st = llvm.DType.mk_struct("py_view_field_ctx", [llvm.DType.f64("x")])
        o = llvm.RuntimeObject.from_type(st)
        d = 3.141592653589793
        o["x"] = d
        v = llvm.RuntimeView.over_field(o, "x", llvm.DType.i32())
        self.assertFalse(v._has_error())
        self.assertEqual(v.num_elements(), 2)
        words = struct.unpack("<ii", struct.pack("<d", d))
        self.assertEqual(v.get(0), words[0])
        self.assertEqual(v.get(1), words[1])

    def test_reshape_and_index(self):
        o = mk_i32_array(12)
        v = llvm.RuntimeView.over(o, llvm.DType.i32()).reshape((3, 4))
        self.assertFalse(v._has_error())
        self.assertEqual(v.rank(), 2)
        self.assertEqual(v.shape(), (3, 4))
        for r in range(3):
            for c in range(4):
                self.assertEqual(v.get((r, c)), r * 4 + c)

    def test_transpose(self):
        o = mk_i32_array(12)
        v = llvm.RuntimeView.over(o, llvm.DType.i32()).reshape((3, 4)).transpose((1, 0))
        self.assertEqual(v.shape(), (4, 3))
        for c in range(4):
            for r in range(3):
                self.assertEqual(v.get((c, r)), r * 4 + c)

    def test_reverse(self):
        n = 6
        o = mk_i32_array(n)
        v = llvm.RuntimeView.over(o, llvm.DType.i32()).reverse()
        for i in range(n):
            self.assertEqual(v.get(i), n - 1 - i)

    def test_arbitrary_permutation(self):
        vals = [10, 20, 30, 40]
        o = llvm.RuntimeObject.from_type(llvm.DType.i32().array(4))
        for i, x in enumerate(vals):
            o[i] = x
        perm = [2, 0, 3, 1]
        v = llvm.RuntimeView.over(o, llvm.DType.i32()).permute(perm)
        for i in range(4):
            self.assertEqual(v.get(i), vals[perm[i]])

    def test_write_through(self):
        o = mk_i32_array(4)
        v = llvm.RuntimeView.over(o, llvm.DType.i32())
        self.assertTrue(v.is_writable())
        v.set(2, 99)
        self.assertEqual(o[2], 99)
        # A differently-typed view writes the same bytes.
        vf = llvm.RuntimeView.over(o, llvm.DType.f32())
        vf.set(0, 1.5)
        self.assertEqual(o[0], struct.unpack("<i", struct.pack("<f", 1.5))[0])

    def test_to_object(self):
        n = 5
        o = mk_i32_array(n)
        rev = llvm.RuntimeView.over(o, llvm.DType.i32()).reverse().to_object()
        self.assertFalse(rev._has_error())
        self.assertEqual(rev.num_elements(), n)
        for i in range(n):
            self.assertEqual(rev[i], n - 1 - i)

    def test_negatives(self):
        o = mk_i32_array(12)
        base = llvm.RuntimeView.over(o, llvm.DType.i32())
        self.assertTrue(base.reshape((5, 5))._has_error())

        o4 = mk_i32_array(4)
        b4 = llvm.RuntimeView.over(o4, llvm.DType.i32())
        self.assertTrue(b4.permute([0, 0, 1, 2])._has_error())

        # out-of-bounds get returns the sentinel and flags the error context.
        self.assertEqual(base.get(100), 2147483647)
        llvm.ErrorContext.clear()


if __name__ == "__main__":
    unittest.main()
