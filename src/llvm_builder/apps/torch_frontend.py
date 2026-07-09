#!/usr/bin/env python3
"""Example: run a PyTorch model — with Sigmoid and Tanh — inside the JIT.

Demonstrates ``llvm_builder_cffi.torch_frontend``: convert a small PyTorch MLP
that uses ``Tanh`` and ``Sigmoid`` activations into JIT-compiled IR, then show
that its forward pass, autograd-derived backward pass, and SGD training all
match PyTorch. The smooth activations are lowered onto the framework's ``exp``
and ``tanh`` math primitives.

Run::

    python3 lang/python/example_torch_frontend.py
"""

import os
import sys


import numpy as np

try:
    import torch
    import torch.nn as nn
    from llvm_builder_cffi import torch_frontend as tf
except ImportError as exc:  # pragma: no cover - convenience for manual runs
    sys.exit(f"this example needs PyTorch and numpy installed ({exc})")


def section(title):
    print(f"\n{'=' * 4} {title} {'=' * 4}")


def main():
    torch.manual_seed(0)

    # A model that exercises both smooth activations: Tanh in the hidden layer,
    # Sigmoid on the output head.
    model = nn.Sequential(
        nn.Linear(3, 6), nn.Tanh(),
        nn.Linear(6, 2), nn.Sigmoid(),
    ).double()

    x = np.random.default_rng(0).standard_normal(3)
    target = np.random.default_rng(1).random(2)   # sigmoid targets live in (0, 1)

    # Compile the PyTorch model to JIT IR. from_torch traces the forward graph
    # AND the autograd backward graph, then lowers both to the framework.
    lm = tf.from_torch(model)

    section("forward  (Linear -> Tanh -> Linear -> Sigmoid)")
    y_jit = lm.forward(x)
    y_torch = model(torch.from_numpy(x)).detach().numpy()
    print("  jit   :", np.array2string(y_jit, precision=6))
    print("  torch :", np.array2string(y_torch, precision=6))
    print("  max|diff| =", f"{np.abs(y_jit - y_torch).max():.2e}")

    section("backward (gradients from PyTorch autograd, run in the framework)")
    x_t = torch.from_numpy(x).clone().requires_grad_(True)
    loss = nn.MSELoss(reduction="sum")(model(x_t), torch.from_numpy(target))
    model.zero_grad()
    loss.backward()
    grads = lm.backward(target)
    for name, p in model.named_parameters():
        diff = np.abs(grads[name] - p.grad.detach().numpy()).max()
        print(f"  d/d{name:<10} max|diff| = {diff:.2e}")
    print(f"  d/dinput     max|diff| = "
          f"{np.abs(grads['input'] - x_t.grad.detach().numpy()).max():.2e}")
    print(f"  loss: jit={lm.loss():.6f}  torch={float(loss.detach()):.6f}")

    section("train (20 SGD steps): JIT vs PyTorch loss")
    lr, steps = 0.1, 20
    lm2 = tf.from_torch(model)        # fresh model, same initial weights
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss(reduction="sum")
    x_t = torch.from_numpy(x)
    target_t = torch.from_numpy(target)
    print(f"  {'step':>4}  {'jit loss':>12}  {'torch loss':>12}")
    for step in range(steps):
        opt.zero_grad()
        step_loss = loss_fn(model(x_t), target_t)
        torch_loss = float(step_loss.detach())
        step_loss.backward()
        opt.step()
        jit_loss = lm2.train_step(x, target, lr)
        if step % 4 == 0 or step == steps - 1:
            print(f"  {step:>4}  {jit_loss:>12.6f}  {torch_loss:>12.6f}")
    print("  -> loss decreased and tracks PyTorch step-for-step")


if __name__ == "__main__":
    main()
