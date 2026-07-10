"""Tests for the reusable benchmark + regression harness (bench.py)."""

import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llvm_builder_cffi import bench


class TestBench(unittest.TestCase):

    def test_best_ms_is_min(self):
        # A function that sleeps ~2ms should report >= ~2ms as its minimum.
        ms = bench.best_ms(lambda: time.sleep(0.002), reps=3)
        self.assertGreaterEqual(ms, 1.5)

    def test_run_bench_returns_callable_timing(self):
        counter = {"n": 0}

        def build():
            def fire():
                counter["n"] += 1
            return fire

        b = bench.run_bench("count", build, reps=5, warmup=2)
        self.assertEqual(b.label, "count")
        self.assertEqual(b.reps, 5)
        self.assertGreaterEqual(b.run_ms, 0.0)
        # warmup(2) + verify(0) + reps(5) fires = 7
        self.assertEqual(counter["n"], 7)

    def test_run_bench_verify_failure_raises(self):
        def build():
            return lambda: None

        with self.assertRaises(AssertionError):
            bench.run_bench("bad", build, reps=2, warmup=0,
                            verify=lambda h: False)

    def test_run_bench_requires_callable_without_run(self):
        with self.assertRaises(TypeError):
            bench.run_bench("nope", lambda: 42, reps=1, warmup=0)

    def test_compare_ratios(self):
        fast = bench.Bench("fast", 0.0, 1.0, 5)
        slow = bench.Bench("slow", 0.0, 3.0, 5)
        rows = bench.compare(fast, slow)
        labels = {label: ratio for label, _, ratio in rows}
        self.assertAlmostEqual(labels["fast"], 1.0)
        self.assertAlmostEqual(labels["slow"], 3.0)

    def test_baseline_roundtrip_and_regression(self):
        tmpdir = tempfile.mkdtemp()
        try:
            path = os.path.join(tmpdir, "baseline.json")
            base_bench = bench.Bench("kern", build_ms=10.0, run_ms=1.0, reps=5)
            bench.save_baseline(path, [base_bench])

            loaded = bench.load_baseline(path)
            self.assertEqual(loaded["version"], 1)
            self.assertIn("kern", loaded["benches"])
            self.assertAlmostEqual(loaded["benches"]["kern"]["run_ms"], 1.0)

            # 50% slower than baseline -> regression at tol=0.15
            slower = bench.Bench("kern", build_ms=10.0, run_ms=1.5, reps=5)
            reg = bench.check_regression(slower, loaded, tol=0.15)
            self.assertTrue(reg.is_regression)
            self.assertAlmostEqual(reg.pct, 0.5)

            # within tolerance -> not a regression
            same = bench.Bench("kern", build_ms=10.0, run_ms=1.05, reps=5)
            self.assertFalse(bench.check_regression(same, loaded, tol=0.15).is_regression)

            # unknown label -> never a regression (first-run case)
            fresh = bench.Bench("new_kern", build_ms=1.0, run_ms=9.0, reps=5)
            self.assertFalse(bench.check_regression(fresh, loaded).is_regression)
        finally:
            import shutil
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_load_missing_baseline_is_empty(self):
        self.assertEqual(bench.load_baseline("/nonexistent/xyz.json"), {})


if __name__ == "__main__":
    unittest.main()
