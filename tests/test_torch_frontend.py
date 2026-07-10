#!/usr/bin/env python3
"""Unit tests for the PyTorch -> llvm_builder frontend (``torch_frontend``).

These demonstrate, simplest to most complex, that the forward AND backward
propagation of a PyTorch model can run inside this JIT framework and agree with
PyTorch:

  1. a single ``nn.Linear``                     — forward + grads
  2. ``nn.Linear`` + ``nn.ReLU``                — forward + grads (both ReLU branches)
  3. ``nn.Linear`` + ``nn.Sigmoid`` / ``nn.Tanh`` — smooth activations (exp/tanh)
  4. an MLP ``Linear -> ReLU -> Linear``        — forward + all grads
  5. a deeper MLP mixing ReLU + Tanh + Sigmoid  — forward + all grads
  6. SGD training loops (ReLU, and Tanh+Sigmoid) — loss curve + final weights

Sigmoid and Tanh exercise the framework's ``exp``/``tanh`` math primitives: the
frontend lowers ``aten.sigmoid``/``aten.tanh`` (and their autograd-derived
backward graphs) to JIT IR using ``Value.exp`` / ``Value.tanh``.

Backprop is *not* hand-derived here: ``from_torch`` lets PyTorch's autograd build
the backward graph, then compiles that graph to JIT IR. We therefore check the
JIT gradients against ``torch`` autograd ``.grad`` directly.

The torch reference uses ``.double()`` and ``MSELoss(reduction="sum")`` so the
reference math is f64 and its loss/gradient definitions match what we compile
(SSE, ``dL/dy = 2(y - t)``); agreement is then at the f64 rounding floor.

Run::

    python3 lang/python/tests/test_torch_frontend.py
    cd lang/python && python3 -m unittest tests.test_torch_frontend -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

try:
    import torch
    import torch.nn as nn
    from llvm_builder_cffi import torch_frontend as tf
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

ATOL = 1e-6


@unittest.skipUnless(_HAS_TORCH, "PyTorch not available")
class TestTorchFrontend(unittest.TestCase):
    def _assert_forward(self, model, x_np):
        lm = tf.from_torch(model)
        y_jit = lm.forward(x_np)
        y_torch = model(torch.from_numpy(x_np)).detach().numpy()
        np.testing.assert_allclose(y_jit, y_torch, rtol=0, atol=ATOL)
        return lm

    def _assert_grads(self, model, lm, x_np, target_np):
        """Compare JIT grads (params + input) to torch autograd ``.grad``."""
        x_t = torch.from_numpy(x_np).clone().requires_grad_(True)
        loss_fn = nn.MSELoss(reduction="sum")
        loss = loss_fn(model(x_t), torch.from_numpy(target_np))
        model.zero_grad()
        loss.backward()

        grads = lm.backward(target_np)
        for name, p in model.named_parameters():
            np.testing.assert_allclose(
                grads[name], p.grad.detach().numpy(), rtol=0, atol=ATOL,
                err_msg=f"gradient mismatch for {name}")
        np.testing.assert_allclose(
            grads["input"], x_t.grad.detach().numpy(), rtol=0, atol=ATOL,
            err_msg="input gradient mismatch")
        self.assertAlmostEqual(lm.loss(), float(loss), places=6)

    def test_single_linear(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 3)).double()
        x = np.random.default_rng(0).standard_normal(4)
        target = np.random.default_rng(1).standard_normal(3)
        lm = self._assert_forward(model, x)
        self._assert_grads(model, lm, x, target)

    def test_linear_relu(self):
        torch.manual_seed(1)
        model = nn.Sequential(nn.Linear(5, 4), nn.ReLU()).double()
        # Hand-pick an input whose pre-activations mix signs so both ReLU
        # branches (pass-through and zeroed) are exercised in forward & backward.
        x = np.array([1.0, -2.0, 0.5, -1.5, 0.25])
        target = np.array([0.3, -0.1, 0.7, 0.0])
        lm = self._assert_forward(model, x)
        # Sanity: at least one unit on each side of the ReLU.
        pre = model[0](torch.from_numpy(x)).detach().numpy()
        self.assertTrue((pre > 0).any() and (pre <= 0).any(),
                        "test input should straddle the ReLU threshold")
        self._assert_grads(model, lm, x, target)

    def test_linear_sigmoid(self):
        # Sigmoid uses the framework's exp primitive: sigmoid(x)=1/(1+exp(-x)).
        torch.manual_seed(4)
        model = nn.Sequential(nn.Linear(4, 3), nn.Sigmoid()).double()
        x = np.random.default_rng(6).standard_normal(4)
        target = np.random.default_rng(7).standard_normal(3)
        lm = self._assert_forward(model, x)
        self._assert_grads(model, lm, x, target)

    def test_linear_tanh(self):
        # Tanh maps directly onto the framework's tanh primitive.
        torch.manual_seed(5)
        model = nn.Sequential(nn.Linear(4, 3), nn.Tanh()).double()
        x = np.random.default_rng(8).standard_normal(4)
        target = np.random.default_rng(9).standard_normal(3)
        lm = self._assert_forward(model, x)
        self._assert_grads(model, lm, x, target)

    def test_mlp(self):
        torch.manual_seed(2)
        model = nn.Sequential(
            nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3)).double()
        x = np.random.default_rng(2).standard_normal(6)
        target = np.random.default_rng(3).standard_normal(3)
        lm = self._assert_forward(model, x)
        self._assert_grads(model, lm, x, target)

    def test_mlp_mixed_activations(self):
        # Deeper net mixing all three activations in one backward chain.
        torch.manual_seed(6)
        model = nn.Sequential(
            nn.Linear(5, 7), nn.Tanh(),
            nn.Linear(7, 6), nn.ReLU(),
            nn.Linear(6, 3), nn.Sigmoid()).double()
        x = np.random.default_rng(10).standard_normal(5)
        target = np.random.default_rng(11).random(3)   # sigmoid targets in (0,1)
        lm = self._assert_forward(model, x)
        self._assert_grads(model, lm, x, target)

    def _run_training(self, model, x, target, lr, steps):
        """Run identical SGD on torch and the JIT model; assert they agree."""
        # Compile first so the JIT model snapshots the *initial* weights.
        lm = tf.from_torch(model)
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss(reduction="sum")
        x_t = torch.from_numpy(x)
        target_t = torch.from_numpy(target)

        torch_curve, jit_curve = [], []
        for _ in range(steps):
            opt.zero_grad()
            loss = loss_fn(model(x_t), target_t)
            torch_curve.append(float(loss))   # pre-step loss
            loss.backward()
            opt.step()
            jit_curve.append(lm.train_step(x, target, lr))

        np.testing.assert_allclose(jit_curve, torch_curve, rtol=0, atol=ATOL)
        self.assertLess(jit_curve[-1], jit_curve[0])  # loss actually decreased
        jit_params = lm.parameters()
        for name, p in model.named_parameters():
            np.testing.assert_allclose(
                jit_params[name], p.detach().numpy(), rtol=0, atol=ATOL,
                err_msg=f"final weight mismatch for {name}")

    def test_training_loop(self):
        torch.manual_seed(3)
        model = nn.Sequential(
            nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 2)).double()
        x = np.random.default_rng(4).standard_normal(4)
        target = np.random.default_rng(5).standard_normal(2)
        self._run_training(model, x, target, lr=0.05, steps=20)

    def test_training_loop_tanh_sigmoid(self):
        torch.manual_seed(8)
        model = nn.Sequential(
            nn.Linear(3, 6), nn.Tanh(), nn.Linear(6, 2), nn.Sigmoid()).double()
        x = np.random.default_rng(12).standard_normal(3)
        target = np.random.default_rng(13).random(2)
        self._run_training(model, x, target, lr=0.1, steps=30)


if __name__ == "__main__":
    unittest.main()
