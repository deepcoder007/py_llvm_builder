"""Tests for the NumPy-style tensor DSL frontend (forward + in-house autodiff)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llvm_builder_cffi import bench
from llvm_builder_cffi import tensor_frontend as tf
from llvm_builder_cffi.tensor_lower import DType, Tensor

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def _rng():
    return np.random.default_rng(1234)


class TestForward(unittest.TestCase):

    def test_matmul_bias_relu(self):
        x = Tensor.input("x", (2, 3))
        w = Tensor.input("w", (3, 4))
        b = Tensor.input("b", (4,))
        model = tf.create({"y": (x @ w + b).relu()}).compile()
        r = _rng()
        xn, wn, bn = (r.standard_normal((2, 3)), r.standard_normal((3, 4)),
                      r.standard_normal(4))
        got = model.forward(x=xn, w=wn, b=bn)["y"]
        exp = np.maximum(xn @ wn + bn, 0.0)
        np.testing.assert_allclose(got, exp, atol=1e-9)

    def test_elementwise_broadcast(self):
        a = Tensor.input("a", (2, 3))
        b = Tensor.input("b", (3,))     # broadcasts over rows
        model = tf.create({"y": (a * b) - a / 2.0}).compile()
        r = _rng()
        an, bn = r.standard_normal((2, 3)), r.standard_normal(3)
        got = model.forward(a=an, b=bn)["y"]
        np.testing.assert_allclose(got, an * bn - an / 2.0, atol=1e-9)

    def test_reductions(self):
        x = Tensor.input("x", (3, 4))
        model = tf.create({"s": x.sum(), "mu": x.mean(), "mx": x.max()}).compile()
        xn = _rng().standard_normal((3, 4))
        out = model.forward(x=xn)
        np.testing.assert_allclose(out["s"], xn.sum(), atol=1e-9)
        np.testing.assert_allclose(out["mu"], xn.mean(), atol=1e-9)
        np.testing.assert_allclose(out["mx"], xn.max(), atol=1e-9)

    def test_softmax_rows(self):
        x = Tensor.input("x", (2, 5))
        model = tf.create({"y": x.softmax()}).compile()
        xn = _rng().standard_normal((2, 5))
        got = model.forward(x=xn)["y"]
        sm = np.exp(xn - xn.max(1, keepdims=True))
        sm /= sm.sum(1, keepdims=True)
        np.testing.assert_allclose(got, sm, atol=1e-9)
        np.testing.assert_allclose(got.sum(1), np.ones(2), atol=1e-9)

    def test_transpose_reshape(self):
        x = Tensor.input("x", (2, 3))
        model = tf.create({"t": x.T, "r": x.reshape((3, 2))}).compile()
        xn = _rng().standard_normal((2, 3))
        out = model.forward(x=xn)
        np.testing.assert_allclose(out["t"], xn.T, atol=1e-9)
        np.testing.assert_allclose(out["r"], xn.reshape(3, 2), atol=1e-9)

    def test_activations(self):
        x = Tensor.input("x", (6,))
        model = tf.create({
            "tanh": x.tanh(), "sig": x.sigmoid(), "gelu": x.gelu(),
        }).compile()
        xn = _rng().standard_normal(6)
        out = model.forward(x=xn)
        np.testing.assert_allclose(out["tanh"], np.tanh(xn), atol=1e-9)
        np.testing.assert_allclose(out["sig"], 1 / (1 + np.exp(-xn)), atol=1e-9)
        gref = 0.5 * xn * (1 + np.tanh(np.sqrt(2 / np.pi) * (xn + 0.044715 * xn ** 3)))
        np.testing.assert_allclose(out["gelu"], gref, atol=1e-9)


class TestBackward(unittest.TestCase):

    def _numeric_grad(self, loss_np, arrays, wrt, h=1e-6):
        base = arrays[wrt].copy()
        g = np.zeros(base.size)
        for i in range(base.size):
            up = base.copy().reshape(-1); dn = base.copy().reshape(-1)
            up[i] += h; dn[i] -= h
            a_up = dict(arrays); a_up[wrt] = up.reshape(base.shape)
            a_dn = dict(arrays); a_dn[wrt] = dn.reshape(base.shape)
            g[i] = (loss_np(a_up) - loss_np(a_dn)) / (2 * h)
        return g.reshape(base.shape)

    def test_linear_mse_grad_vs_numeric(self):
        x = Tensor.input("x", (2, 3))
        w = Tensor.input("w", (3, 2))
        t = Tensor.input("t", (2, 2))
        pred = x @ w
        loss = ((pred - t) * (pred - t)).mean()
        model = tf.create({"pred": pred}, grad_of=loss).compile()
        r = _rng()
        arrays = {"x": r.standard_normal((2, 3)), "w": r.standard_normal((3, 2)),
                  "t": r.standard_normal((2, 2))}
        grads = model.backward(**arrays)

        def loss_np(a):
            d = a["x"] @ a["w"] - a["t"]
            return float(np.mean(d * d))

        for name in ("x", "w", "t"):
            num = self._numeric_grad(loss_np, arrays, name)
            np.testing.assert_allclose(grads[name], num, atol=1e-5)

    def test_tanh_chain_grad(self):
        x = Tensor.input("x", (5,))
        loss = x.tanh().sum()
        model = tf.create({"y": x.tanh()}, grad_of=loss).compile()
        xn = _rng().standard_normal(5)
        grad = model.backward(x=xn)["x"]
        np.testing.assert_allclose(grad, 1 - np.tanh(xn) ** 2, atol=1e-9)

    @unittest.skipUnless(_HAS_TORCH, "torch not installed")
    def test_grad_matches_torch(self):
        r = _rng()
        xn = r.standard_normal((2, 3)); wn = r.standard_normal((3, 2))
        tn = r.standard_normal((2, 2))

        x = Tensor.input("x", (2, 3)); w = Tensor.input("w", (3, 2))
        t = Tensor.input("t", (2, 2))
        pred = x @ w
        loss = ((pred - t) * (pred - t)).mean()
        grads = tf.create({"pred": pred}, grad_of=loss).compile().backward(x=xn, w=wn, t=tn)

        tx = torch.tensor(xn, requires_grad=True)
        tw = torch.tensor(wn, requires_grad=True)
        tt = torch.tensor(tn)
        tloss = ((tx @ tw - tt) ** 2).mean()
        tloss.backward()
        np.testing.assert_allclose(grads["x"], tx.grad.numpy(), atol=1e-9)
        np.testing.assert_allclose(grads["w"], tw.grad.numpy(), atol=1e-9)

    def test_compile_without_grad_rejects_backward(self):
        x = Tensor.input("x", (3,))
        model = tf.create({"y": x.exp()}).compile()
        with self.assertRaises(RuntimeError):
            model.backward(x=np.zeros(3))

    def test_grad_of_must_be_scalar(self):
        x = Tensor.input("x", (3,))
        with self.assertRaises(ValueError):
            tf.create({"y": x.exp()}, grad_of=x.exp())  # non-scalar


class TestSimd(unittest.TestCase):
    """The vectorized forward path must match the scalar path bit-for-bit-ish."""

    def _both(self, outputs_fn, **arrays):
        # Build the same expression twice (nodes are single-use per model) and
        # compare scalar vs vectorized forward.
        scal = tf.create(outputs_fn(), vectorize=False).compile().forward(**arrays)
        vec = tf.create(outputs_fn(), vectorize=True).compile().forward(**arrays)
        for k in scal:
            np.testing.assert_allclose(vec[k], scal[k], atol=1e-9,
                                       err_msg=f"scalar vs vector mismatch on {k}")
        return vec

    def test_matmul_bias_relu_parity(self):
        r = _rng()
        arrays = {"x": r.standard_normal((2, 3)), "w": r.standard_normal((3, 4)),
                  "b": r.standard_normal(4)}

        def outs():
            x = Tensor.input("x", (2, 3)); w = Tensor.input("w", (3, 4))
            b = Tensor.input("b", (4,))
            return {"y": (x @ w + b).relu()}

        got = self._both(outs, **arrays)
        exp = np.maximum(arrays["x"] @ arrays["w"] + arrays["b"], 0.0)
        np.testing.assert_allclose(got["y"], exp, atol=1e-9)

    def test_reductions_and_softmax_parity(self):
        r = _rng()
        xn = r.standard_normal((2, 5))

        def outs():
            x = Tensor.input("x", (2, 5))
            return {"s": x.sum(), "mu": x.mean(), "mx": x.max(),
                    "sm": x.softmax()}

        got = self._both(outs, x=xn)
        np.testing.assert_allclose(got["s"], xn.sum(), atol=1e-9)
        sm = np.exp(xn - xn.max(1, keepdims=True))
        sm /= sm.sum(1, keepdims=True)
        np.testing.assert_allclose(got["sm"], sm, atol=1e-9)

    def test_activations_transpose_parity(self):
        r = _rng()
        xn = r.standard_normal((3, 2))

        def outs():
            x = Tensor.input("x", (3, 2))
            return {"t": x.T, "g": x.gelu(), "s": x.sigmoid()}

        self._both(outs, x=xn)

    def test_vectorized_forward_matches_scalar(self):
        # The SIMD emitters now live in the C++ core; the "IR contains vector
        # types" assertion is covered by the C++ suite
        # (src/tensor/unit_tests/test_tensor_simd.x.cpp::forward_ir_is_vectorized).
        # Here we confirm the vectorized path runs and is numerically exact.
        x = Tensor.input("x", (8,))
        xn = _rng().standard_normal(8)
        got = tf.create({"y": x.tanh()}, vectorize=True).compile().forward(x=xn)["y"]
        np.testing.assert_allclose(got, np.tanh(xn), atol=1e-9)


class TestBenchIntegration(unittest.TestCase):

    def test_bench_measures_tensor_kernel(self):
        # The Phase-A harness can time a tensor-DSL forward kernel end to end.
        xn = _rng().standard_normal((8, 8))
        wn = _rng().standard_normal((8, 8))

        def build():
            x = Tensor.input("x", (8, 8))
            w = Tensor.input("w", (8, 8))
            model = tf.create({"y": (x @ w).tanh()}).compile()
            model.forward(x=xn, w=wn)  # warm the buffers
            return lambda: model.forward(x=xn, w=wn)

        b = bench.run_bench("tensor_matmul_tanh", build, reps=10, warmup=2)
        self.assertGreaterEqual(b.run_ms, 0.0)
        self.assertGreater(b.build_ms, 0.0)


class TestDType(unittest.TestCase):
    """Non-f64 dtypes compute in their own dtype, and casts convert correctly."""

    def test_int32_add(self):
        a = Tensor.input("a", (4,), DType.I32)
        b = Tensor.input("b", (4,), DType.I32)
        model = tf.create({"y": a + b}).compile()
        self.assertEqual(model.output_dtype("y"), DType.I32)
        an = np.array([1, 2, 3, 2 ** 30], dtype=np.int32)
        bn = np.array([10, 20, 30, 2 ** 30], dtype=np.int32)
        got = model.forward(a=an, b=bn)["y"]
        self.assertEqual(got.dtype, np.int32)
        # The last lane wraps in int32 (2**30 + 2**30 == 2**31), which only
        # matches if the kernel really computes in int32 rather than f64.
        np.testing.assert_array_equal(got, an + bn)

    def test_cast_f32_to_i32_truncates(self):
        x = Tensor.input("x", (4,), DType.F32)
        model = tf.create({"y": x.cast(DType.I32)}).compile()
        self.assertEqual(model.output_dtype("y"), DType.I32)
        xn = np.array([1.9, -2.7, 3.5, 100.99], dtype=np.float32)
        got = model.forward(x=xn)["y"]
        self.assertEqual(got.dtype, np.int32)
        np.testing.assert_array_equal(got, xn.astype(np.int32))  # trunc toward 0

    def test_int32_cast_f64_exp(self):
        z = Tensor.input("z", (3,), DType.I32)
        model = tf.create({"y": z.cast(DType.F64).exp()}).compile()
        self.assertEqual(model.output_dtype("y"), DType.F64)
        zn = np.array([0, 1, 2], dtype=np.int32)
        got = model.forward(z=zn)["y"]
        np.testing.assert_allclose(got, np.exp(zn.astype(np.float64)), atol=1e-9)


class TestError(unittest.TestCase):
    """Bad-argument ops flag the node instead of aborting."""

    def test_dtype_mismatch_add_flags_error(self):
        a = Tensor.input("a", (4,), DType.F64)
        b = Tensor.input("b", (4,), DType.I32)
        bad = a + b
        self.assertTrue(bad._has_error())
        self.assertNotEqual(bad._error_log(), "")

    def test_sigmoid_on_int_flags_error(self):
        z = Tensor.input("z", (4,), DType.I32)
        self.assertTrue(z.sigmoid()._has_error())

    def test_wellformed_op_has_no_error(self):
        a = Tensor.input("a", (4,), DType.F64)
        b = Tensor.input("b", (4,), DType.F64)
        self.assertFalse((a + b)._has_error())


class TestForwardSession(unittest.TestCase):
    """The zero-copy forward session runs in place over caller-owned buffers."""

    def _model(self):
        x = Tensor.input("x", (2, 3))
        w = Tensor.input("w", (3, 4))
        b = Tensor.input("b", (4,))
        return tf.create({"y": (x @ w + b).relu()}).compile()

    def test_zero_copy_forward_matches_numpy(self):
        model = self._model()
        r = _rng()
        xn = np.ascontiguousarray(r.standard_normal((2, 3)), dtype=np.float64)
        wn = np.ascontiguousarray(r.standard_normal((3, 4)), dtype=np.float64)
        bn = np.ascontiguousarray(r.standard_normal(4), dtype=np.float64)
        out = np.zeros((2, 4), dtype=np.float64)

        with model.forward_session() as sess:
            sess.bind("x", xn)
            sess.bind("w", wn)
            sess.bind("b", bn)
            sess.bind("y", out)
            sess.ready()
            sess.run()

            exp = np.maximum(xn @ wn + bn, 0.0)
            np.testing.assert_allclose(out, exp, atol=1e-9)

            # Mutate an input buffer in place and re-run with no re-bind.
            xn[:] = r.standard_normal((2, 3))
            sess.run()
            exp2 = np.maximum(xn @ wn + bn, 0.0)
            np.testing.assert_allclose(out, exp2, atol=1e-9)

    def test_bind_rejects_wrong_dtype(self):
        model = self._model()
        sess = model.forward_session()
        with self.assertRaises(ValueError):
            sess.bind("x", np.zeros((2, 3), dtype=np.float32))

    def test_bind_rejects_wrong_size(self):
        model = self._model()
        sess = model.forward_session()
        with self.assertRaises(ValueError):
            sess.bind("x", np.zeros((2, 2), dtype=np.float64))

    def test_bind_rejects_unknown_field(self):
        model = self._model()
        sess = model.forward_session()
        with self.assertRaises(ValueError):
            sess.bind("nope", np.zeros((2, 3), dtype=np.float64))
        with self.assertRaises(ValueError):
            sess.bind("nope", np.zeros((2, 4), dtype=np.float64))

    def test_fields_and_read(self):
        model = self._model()
        sess = model.forward_session()
        # A forward session's fields are the graph inputs plus named outputs.
        self.assertEqual(set(sess.fields), {"x", "w", "b", "y"})
        r = _rng()
        bufs = {
            "x": np.ascontiguousarray(r.standard_normal((2, 3))),
            "w": np.ascontiguousarray(r.standard_normal((3, 4))),
            "b": np.ascontiguousarray(r.standard_normal(4)),
            "y": np.zeros((2, 4)),
        }
        with sess:
            for name, buf in bufs.items():
                sess.bind(name, buf)
            sess.ready().run()
            exp = np.maximum(bufs["x"] @ bufs["w"] + bufs["b"], 0.0)
            np.testing.assert_allclose(sess.read("y"), exp, atol=1e-9)

    def test_convenience_forward_matches_session(self):
        model = self._model()
        r = _rng()
        xn, wn, bn = (r.standard_normal((2, 3)), r.standard_normal((3, 4)),
                      r.standard_normal(4))
        conv = model.forward(x=xn, w=wn, b=bn)["y"]
        exp = np.maximum(xn @ wn + bn, 0.0)
        np.testing.assert_allclose(conv, exp, atol=1e-9)


class TestBackwardSession(unittest.TestCase):
    """The zero-copy backward session runs the grad kernel over caller buffers."""

    def _model(self):
        x = Tensor.input("x", (2, 3))
        w = Tensor.input("w", (3, 2))
        t = Tensor.input("t", (2, 2))
        pred = x @ w
        loss = ((pred - t) * (pred - t)).mean()
        return tf.create({"pred": pred}, grad_of=loss).compile()

    def test_grad_fields_are_inputs_plus_grads(self):
        sess = self._model().backward_session()
        # Inputs plus one grad_<input> per float input.
        self.assertEqual(set(sess.fields),
                         {"x", "w", "t", "grad_x", "grad_w", "grad_t"})

    def test_zero_copy_backward_matches_convenience(self):
        model = self._model()
        r = _rng()
        arrays = {
            "x": np.ascontiguousarray(r.standard_normal((2, 3))),
            "w": np.ascontiguousarray(r.standard_normal((3, 2))),
            "t": np.ascontiguousarray(r.standard_normal((2, 2))),
        }
        want = model.backward(**arrays)

        grads = {n: np.zeros(shape) for n, shape in
                 (("grad_x", (2, 3)), ("grad_w", (3, 2)), ("grad_t", (2, 2)))}
        with model.backward_session() as sess:
            for name, buf in arrays.items():
                sess.bind(name, buf)
            for name, buf in grads.items():
                sess.bind(name, buf)
            sess.ready().run()
            for inp in ("x", "w", "t"):
                np.testing.assert_allclose(
                    sess.read("grad_" + inp), want[inp], atol=1e-9)

    def test_backward_session_needs_grad_of(self):
        x = Tensor.input("x", (3,))
        model = tf.create({"y": x.exp()}).compile()
        with self.assertRaises(RuntimeError):
            model.backward_session()


if __name__ == "__main__":
    unittest.main()
