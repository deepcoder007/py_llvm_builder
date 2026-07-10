from __future__ import annotations

import gc
import unittest

import numpy as np

import llvm_builder_cffi as llvm


class NdArrayOwned(unittest.TestCase):
    def test_zeros_basic(self):
        nd = llvm.NdArray.zeros((3, 4), llvm.DType.f32())
        self.assertEqual(nd.shape, (3, 4))
        self.assertEqual(nd.strides, (4, 1))
        self.assertEqual(nd.ndim, 2)
        self.assertEqual(nd.size, 12)
        self.assertEqual(nd.nbytes, 12 * 4)
        self.assertEqual(nd.__dlpack_device__(), (1, 0))
        self.assertNotEqual(nd.data_ptr(), 0)
        self.assertIsInstance(nd.runtime_object(), llvm.RuntimeObject)

    def test_zeros_default_is_zero(self):
        nd = llvm.NdArray.zeros((5,), llvm.DType.i32())
        arr = nd.to_numpy()
        self.assertEqual(arr.dtype, np.int32)
        self.assertEqual(arr.shape, (5,))
        self.assertTrue((arr == 0).all())

    def test_to_numpy_is_zero_copy_view(self):
        nd = llvm.NdArray.zeros((3, 4), llvm.DType.f32())
        a = nd.to_numpy()
        self.assertTrue(a.flags.writeable)
        a[0, 0] = 1.5
        a[2, 3] = -7.25
        b = np.from_dlpack(nd)
        self.assertEqual(b[0, 0], 1.5)
        self.assertEqual(b[2, 3], -7.25)

    def test_to_numpy_copy(self):
        nd = llvm.NdArray.zeros((4,), llvm.DType.i64())
        a = nd.to_numpy()
        a[:] = np.array([1, 2, 3, 4], dtype=np.int64)
        c = nd.to_numpy(copy=True)
        c[0] = 999
        self.assertNotEqual(nd.to_numpy()[0], 999)


class NdArrayConsumer(unittest.TestCase):
    def test_from_numpy_f32(self):
        src = np.arange(12, dtype=np.float32).reshape(3, 4)
        nd = llvm.NdArray.from_dlpack(src)
        self.assertEqual(nd.shape, (3, 4))
        self.assertTrue(nd.dtype.is_float())
        self.assertEqual(nd.dtype.field_size(), 4)
        np.testing.assert_array_equal(nd.to_numpy(), src)

    def test_from_numpy_round_trip_mutation(self):
        src = np.zeros((2, 3), dtype=np.float64)
        nd = llvm.NdArray.from_dlpack(src)
        nd.to_numpy()[1, 2] = 42.5
        self.assertEqual(src[1, 2], 42.5)

    def test_from_numpy_dtypes_round_trip(self):
        cases = [np.int8, np.int16, np.int32, np.int64,
                 np.uint8, np.uint32, np.float32, np.float64]
        for np_dt in cases:
            with self.subTest(np_dt=np_dt):
                src = np.arange(6, dtype=np_dt).reshape(2, 3)
                nd = llvm.NdArray.from_dlpack(src)
                self.assertEqual(nd.shape, (2, 3))
                self.assertEqual(nd.to_numpy().dtype, np.dtype(np_dt))
                np.testing.assert_array_equal(nd.to_numpy(), src)

    def test_from_numpy_rejects_non_contiguous(self):
        src = np.arange(20, dtype=np.float32).reshape(4, 5)
        sliced = src[:, ::2]
        self.assertFalse(sliced.flags.c_contiguous)
        with self.assertRaises(Exception):
            llvm.NdArray.from_dlpack(sliced)


class NdArrayLifecycle(unittest.TestCase):
    def test_drop_consumer_before_source(self):
        src = np.arange(8, dtype=np.int32)
        nd = llvm.NdArray.from_dlpack(src)
        del nd
        gc.collect()
        np.testing.assert_array_equal(src, np.arange(8, dtype=np.int32))

    def test_drop_source_after_handover(self):
        # numpy keeps the source array alive via the DLPack manager until
        # the consumer releases it.
        src = np.arange(8, dtype=np.int32)
        nd = llvm.NdArray.from_dlpack(src)
        del src
        gc.collect()
        np.testing.assert_array_equal(nd.to_numpy(),
                                      np.arange(8, dtype=np.int32))


try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@unittest.skipUnless(_HAS_TORCH, "torch not installed")
class NdArrayTorchInterop(unittest.TestCase):
    def test_from_torch(self):
        import torch
        t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        nd = llvm.NdArray.from_dlpack(t)
        self.assertEqual(nd.shape, (3, 4))
        nd.to_numpy()[2, 2] = 555.0
        self.assertEqual(t[2, 2].item(), 555.0)

    def test_to_torch(self):
        import torch
        nd = llvm.NdArray.zeros((2, 3), llvm.DType.f64())
        nd.to_numpy()[:] = np.arange(6, dtype=np.float64).reshape(2, 3)
        t = torch.from_dlpack(nd)
        self.assertEqual(tuple(t.shape), (2, 3))
        self.assertEqual(t.dtype, torch.float64)
        self.assertEqual(t[1, 2].item(), 5.0)


if __name__ == "__main__":
    unittest.main()
