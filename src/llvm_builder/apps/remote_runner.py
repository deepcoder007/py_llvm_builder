#!/usr/bin/env python3
"""Remote-JIT demo (consumer): load serialized models, JIT them, run their tests.

Part two of the *remote JIT* pair. It reads the ``remote.pkg`` file written by
the ``remote`` app, and for each model:

  1. decodes the portable ``Package`` (never built in this process),
  2. loads it into a fresh ``Executor``, which JIT-compiles it to native code,
  3. decodes the shipped unit-test cases, runs the ``compute`` function on each,
     and checks ``result == expected``,
  4. optionally benchmarks the compiled function (``--bench`` / ``--bench=N``).

The context type is recovered from the decoded test objects themselves, so the
runner needs nothing but the file -- no source, no shared type definitions. That
is the whole point: the models were compiled *here*, from bytes produced
*elsewhere*.

This is a Python port of the C++ ``dummy_runner`` example app (renamed *dummy*
-> *remote*).

Run::

    llvm-builder run remote                 # first, produce remote.pkg
    llvm-builder run remote_runner          # then, load + JIT + test it
    llvm-builder run remote_runner --bench  # also benchmark each model
    llvm-builder run remote_runner my_models.pkg
    python -m llvm_builder.apps.remote_runner

Self-test (in-memory round-trip, no file needed)::

    python -m unittest llvm_builder.apps.remote_runner
"""
from __future__ import annotations

import os
import sys
import time
import unittest

import llvm_builder_cffi as llvm

from llvm_builder.apps import remote as remote_producer
from llvm_builder.remote_util import (
    DEFAULT_PACKAGE_PATH,
    MAGIC,
    file_source,
    free_executor,
    get_str,
    get_u32,
    struct_field_names,
)

DEFAULT_BENCH_ITERS = 100_000


def _input_names(ctx):
    """Field names that are inputs (everything except expected/result)."""
    return [n for n in struct_field_names(ctx) if n not in ("expected", "result")]


def run_one_model(source, model_name, bench_iters):
    """Decode one model from ``source`` and run all its cases.

    Returns ``(cases, failures)``. Raises ``ValueError`` on a truncated or
    invalid stream.
    """
    pkg = llvm.Package.decode(source)
    if pkg._has_error():
        raise ValueError(f"failed to decode package for {model_name!r}: "
                         f"{pkg._error_log()}")

    n_tests = get_u32(source)
    if n_tests is None:
        raise ValueError(f"truncated file (test count for {model_name!r})")

    # Decode every test object first: each carries its own type, which lets us
    # rebuild the Executor's context type from the file alone.
    objs = []
    for ti in range(n_tests):
        obj = llvm.RuntimeObject.decode(source)
        if obj._has_error():
            raise ValueError(f"failed to decode test {ti} of {model_name!r}: "
                             f"{obj._error_log()}")
        objs.append(obj)

    print(f"\n=== model {model_name!r} : {n_tests} unit-test case(s) ===")
    if not objs:
        print("  (no test cases; nothing to JIT for this model)")
        return 0, 0

    ctx_type = objs[0].type()
    inputs = _input_names(ctx_type)

    jit = llvm.Executor(ctx_type)
    jit.add_package(pkg)
    if jit._has_error():
        raise ValueError(f"JIT failed to load {model_name!r}: {jit._error_log()}")

    try:
        ns = jit.get_global_namespace()
        compute = ns.event_fn_info("compute")
        if compute._has_error():
            raise ValueError(f"no 'compute' function in {model_name!r}")

        failures = 0
        for ti, obj in enumerate(objs):
            ret = compute.bind(obj).on_event()
            result = obj.get_int32("result")
            expected = obj.get_int32("expected")
            passed = result == expected
            shown = " ".join(f"{name}={obj.get_int32(name)}" for name in inputs)
            print(f"  [{'PASS' if passed else 'FAIL'}] case {ti}  {shown} "
                  f"-> result={result} expected={expected} (ret={ret})")
            if not passed:
                failures += 1

        if bench_iters:
            _bench_model(model_name, compute, objs, bench_iters)

        passed_n = n_tests - failures
        print(f"--- model {model_name!r}: {passed_n}/{n_tests} passed ---")
        return n_tests, failures
    finally:
        # Free before the next model: the JIT symbol table is process-global and
        # every model defines a function named 'compute'.
        free_executor(jit)


def _bench_model(model_name, compute, objs, bench_iters):
    """Fire ``compute`` over every object ``bench_iters`` times; report ns/call."""
    # Warm-up pass.
    sink = 0
    for obj in objs:
        sink += compute.bind(obj).on_event()

    t0 = time.perf_counter_ns()
    for _ in range(bench_iters):
        for obj in objs:
            sink += compute.bind(obj).on_event()
    t1 = time.perf_counter_ns()

    total_calls = bench_iters * len(objs)
    mean_ns = (t1 - t0) / total_calls
    print(f"*** bench {model_name!r}: {total_calls} on_event call(s) over "
          f"{len(objs)} context(s) x {bench_iters} iter(s)")
    print(f"      mean = {mean_ns:.1f} ns/call, throughput = "
          f"{1e9 / mean_ns:,.0f} calls/s (sink={sink})")


def run_file(model_path, bench_iters=0) -> int:
    """Load, JIT, and test every model in ``model_path``. Returns an exit code."""
    with open(model_path, "rb") as f:
        source = file_source(f)

        magic = get_u32(source)
        if magic != MAGIC:
            print(f"[remote_runner] {model_path!r} is not a remote model file",
                  file=sys.stderr)
            return 1
        n_models = get_u32(source)
        if n_models is None:
            print("[remote_runner] truncated file (no model count)",
                  file=sys.stderr)
            return 1

        print(f"[remote_runner] loaded {model_path} with {n_models} model(s)")

        total_cases = 0
        total_failures = 0
        for mi in range(n_models):
            model_name = get_str(source)
            if model_name is None:
                print(f"[remote_runner] truncated file (model {mi} name)",
                      file=sys.stderr)
                return 1
            try:
                cases, failures = run_one_model(source, model_name, bench_iters)
            except ValueError as exc:
                print(f"[remote_runner] {exc}", file=sys.stderr)
                return 1
            total_cases += cases
            total_failures += failures

    print(f"\n[remote_runner] {total_cases - total_failures}/{total_cases} "
          f"test case(s) passed across {n_models} model(s)")
    if total_failures:
        print(f"[remote_runner] FAIL: {total_failures} case(s) failed",
              file=sys.stderr)
        return total_failures
    print("[remote_runner] PASS")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    model_path = DEFAULT_PACKAGE_PATH
    bench_iters = 0
    for arg in argv:
        if arg == "--bench":
            bench_iters = DEFAULT_BENCH_ITERS
        elif arg.startswith("--bench="):
            bench_iters = int(arg[len("--bench="):])
        else:
            model_path = arg

    if not os.path.exists(model_path):
        if model_path == DEFAULT_PACKAGE_PATH:
            print(f"[remote_runner] {model_path} not found; running the "
                  f"'remote' producer to create it first...\n")
            rc = remote_producer.write_models(model_path)
            if rc != 0:
                return rc
            print()
        else:
            print(f"[remote_runner] cannot open {model_path!r}", file=sys.stderr)
            return 1

    return run_file(model_path, bench_iters)


# ---------------------------------------------------------------------------
# Self-test: a full build -> encode -> decode -> JIT -> run round-trip, entirely
# in memory (no file). Run with: python -m unittest llvm_builder.apps.remote_runner
# ---------------------------------------------------------------------------
class TestRemoteRoundTrip(unittest.TestCase):
    def test_in_memory_round_trip(self):
        from llvm_builder.remote_util import (
            MODELS, MemStream, build_package, put_str, put_u32,
        )

        # Produce into an in-memory buffer (same bytes the file would hold).
        m = MemStream()
        sink = m.sink()
        put_u32(sink, MAGIC)
        put_u32(sink, len(MODELS))
        for model in MODELS:
            pkg = build_package(model.name, model.ctx, model.emit)
            put_str(sink, model.name)
            self.assertTrue(pkg.encode(sink))
            put_u32(sink, len(model.cases))
            for case_values in model.cases:
                self.assertTrue(model.make_case_object(case_values).encode(sink))

        # Consume from the same buffer.
        source = m.source()
        self.assertEqual(get_u32(source), MAGIC)
        n_models = get_u32(source)
        self.assertEqual(n_models, len(MODELS))
        for _ in range(n_models):
            name = get_str(source)
            cases, failures = run_one_model(source, name, bench_iters=0)
            self.assertGreater(cases, 0)
            self.assertEqual(failures, 0, f"{name} had {failures} failing case(s)")


if __name__ == "__main__":
    raise SystemExit(main())
