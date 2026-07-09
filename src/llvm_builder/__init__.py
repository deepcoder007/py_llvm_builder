"""llvm_builder -- Python applications and utilities for the LLVM IR builder.

This library ships the demo/benchmark applications that were developed against
the ``llvm_builder`` C++ project's Python binding. The native binding itself is
consumed as a prebuilt wheel: ``llvm_builder_cffi`` (installed as a dependency).

The apps live under :mod:`llvm_builder.apps` and share the harness helpers in
:mod:`llvm_builder.bench_util` (batch sweeps) and
:mod:`llvm_builder.stream_util` (streaming benchmarks).

Run a demo with::

    python -m llvm_builder.apps.ema_demo
    llvm-builder list          # discover available apps
    llvm-builder run ema_demo  # dispatch one

The native binding is re-exported here as :data:`cffi` for convenience::

    from llvm_builder import cffi as llvm
"""
from __future__ import annotations

__version__ = "0.0.1"

# Re-export the native binding under a stable name. Kept import-safe: importing
# this package must not hard-fail if the wheel is absent (e.g. docs builds).
try:
    import llvm_builder_cffi as cffi  # noqa: F401
except ModuleNotFoundError:  # pragma: no cover - binding is a runtime dependency
    cffi = None  # type: ignore[assignment]

__all__ = ["__version__", "cffi"]
