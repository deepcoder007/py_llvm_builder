#!/usr/bin/env python3
"""
Generic numerical differentiation on top of the llvm_builder cffi binding.
"""

import math
import unittest

import llvm_builder_cffi as llvm


def python_callback(pyfunc):
    def f(rt):                          # rt: the live RuntimeObject
        rt.set_float64("fx", pyfunc(rt.get_float64("x")))
    return f


def _build_diff_jit():
    f64 = llvm.DType.f64
    f64_t = llvm.DType.f64()
    fn_ref = llvm.DType.fn().ref       # name -> fn-pointer DType factory

    @llvm.struct_type
    class diff_ctx:
        x:     f64
        h:     f64
        fx:    f64
        f_ptr: fn_ref
        dfx:   f64

    jit = llvm.Executor(diff_ctx)
    cursor = llvm.Cursor("differentiate", diff_ctx)

    @llvm.cursor_module(jit, cursor)
    def _build():
        @llvm.module_fn(jit)
        def eval_f(ctx):
            ctx["f_ptr"].call_fn()

        @llvm.module_fn(jit)
        def diff(ctx):
            x = ctx["x"].load()
            h = ctx["h"].load()

            ctx["x"].store(x + h)        # store and call are ordered sinks:
            ctx["f_ptr"].call_fn()       # the callee sees ctx.x == x + h
            llvm.FunctionContext.fence("after_plus")
            # Reads that must observe a store / callee write from a prior section
            # are current-value reads (lazy_load), not entry snapshots (load).
            fx_plus = ctx["fx"].lazy_load()
            fplus_slot = llvm.Value.mk_stack_var(f64_t)
            fplus_slot.store(fx_plus)

            cur = ctx["x"].lazy_load()   # x + h
            h2 = ctx["h"].load()
            ctx["x"].store(cur - h2 - h2)
            ctx["f_ptr"].call_fn()
            llvm.FunctionContext.fence("after_minus")
            fx_minus = ctx["fx"].lazy_load()

            fx_plus_v = fplus_slot.load()
            h3 = ctx["h"].load()
            two_h = h3 + h3
            ctx["dfx"].store((fx_plus_v - fx_minus) / two_h)

            cur2 = ctx["x"].lazy_load()  # x - h
            h4 = ctx["h"].load()
            ctx["x"].store(cur2 + h4)

    ns = jit.get_global_namespace()
    ctx_def = ns.struct_info("diff_ctx")
    return jit, ctx_def


def bench_jit_diff(f, xs, h):
    jit, ctx_def = _build_diff_jit()
    ns = jit.get_global_namespace()
    eval_fn = ns.event_fn_info("eval_f")
    diff_fn = ns.event_fn_info("diff")

    obj = llvm.RuntimeObject.from_type(ctx_def)
    obj.set_float64("h", h)
    obj.set_float64("x", 0.0)
    obj.set_float64("fx", 0.0)
    obj.set_float64("dfx", 0.0)
    obj.set_fn("f_ptr", f)           # <-- the generic function as a field
    obj.freeze()

    fxs, dfxs = [], []
    for x in xs:
        obj.set_float64("x", float(x))
        eval_fn.bind(obj).on_event()
        fxs.append(obj.get_float64("fx"))
        diff_fn.bind(obj).on_event()
        dfxs.append(obj.get_float64("dfx"))
    return fxs, dfxs


COEFFS = (1.0, 2.0, 3.0, 4.0)        # f(x) = x^3 + 2x^2 + 3x + 4
SAMPLE_XS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0)


def python_f(coeffs, x):
    a, b, c, d = coeffs
    return ((a * x + b) * x + c) * x + d


def analytical_df(coeffs, x):
    a, b, c, _ = coeffs
    return (3 * a * x + 2 * b) * x + c


def cubic_callback(coeffs):
    def f(rt):
        rt.set_float64("fx", python_f(coeffs, rt.get_float64("x")))
    return f


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


NONPOLY_EXAMPLES = [
    ("log",
     math.log,
     lambda x: 1.0 / x,
     (0.25, 0.5, 1.0, 2.0, 5.0, 10.0)),
    ("log1p_sq",                                   # log(1 + x^2)
     lambda x: math.log(1.0 + x * x),
     lambda x: 2.0 * x / (1.0 + x * x),
     (-3.0, -1.0, 0.0, 0.5, 2.0, 4.0)),
    ("x_log_x",                                    # x*log(x) -> log(x)+1
     lambda x: x * math.log(x),
     lambda x: math.log(x) + 1.0,
     (0.25, 0.5, 1.0, 3.0, 7.0)),
    ("exp_2x",                                     # exp(2x) -> 2 exp(2x)
     lambda x: math.exp(2.0 * x),
     lambda x: 2.0 * math.exp(2.0 * x),
     (-2.0, -0.5, 0.0, 1.0, 2.0)),
    ("gaussian",                                   # exp(-x^2) -> -2x exp(-x^2)
     lambda x: math.exp(-x * x),
     lambda x: -2.0 * x * math.exp(-x * x),
     (-2.0, -1.0, 0.0, 0.5, 1.5, 3.0)),
    ("exp_times_sin",                              # exp(x) sin(x)
     lambda x: math.exp(x) * math.sin(x),
     lambda x: math.exp(x) * (math.sin(x) + math.cos(x)),
     (-1.0, 0.0, 1.0, 2.0, 3.0)),
    ("expneg_cos3x",                               # exp(-x) cos(3x)
     lambda x: math.exp(-x) * math.cos(3.0 * x),
     lambda x: -math.exp(-x) * (math.cos(3.0 * x) + 3.0 * math.sin(3.0 * x)),
     (-1.0, 0.0, 0.5, 1.0, 2.0)),
    ("softplus",                                   # log(1+e^x) -> sigmoid(x)
     lambda x: math.log1p(math.exp(x)),
     _sigmoid,
     (-4.0, -1.0, 0.0, 1.0, 4.0)),
    ("sqrt_1px2",                                  # sqrt(1+x^2) -> x/sqrt(1+x^2)
     lambda x: math.sqrt(1.0 + x * x),
     lambda x: x / math.sqrt(1.0 + x * x),
     (-3.0, -1.0, 0.0, 0.5, 2.0, 5.0)),
    ("sigmoid",                                    # 1/(1+e^-x) -> s(1-s)
     _sigmoid,
     lambda x: _sigmoid(x) * (1.0 - _sigmoid(x)),
     (-3.0, -1.0, 0.0, 1.0, 3.0)),
    ("tanh",                                       # tanh -> 1 - tanh^2
     math.tanh,
     lambda x: 1.0 - math.tanh(x) ** 2,
     (-2.0, -0.5, 0.0, 1.0, 2.5)),
    ("log_exp_trig_combo",                         # softplus(x) + sin(x) e^{-x/10}
     lambda x: math.log1p(math.exp(x)) + math.sin(x) * math.exp(-0.1 * x),
     lambda x: _sigmoid(x)
               + math.exp(-0.1 * x) * (math.cos(x) - 0.1 * math.sin(x)),
     (-2.0, 0.0, 1.0, 2.0, 3.0)),
]


class TestDifferentiate(unittest.TestCase):
    # --- cubic / polynomial baseline ------------------------------------
    def test_f_matches_python(self):
        fxs, _ = bench_jit_diff(cubic_callback(COEFFS), SAMPLE_XS, h=1e-3)
        for x, fx in zip(SAMPLE_XS, fxs):
            self.assertEqual(fx, python_f(COEFFS, x), f"f(x={x}) mismatch")

    def test_numerical_derivative_close_to_analytical(self):
        h = 1e-4
        _, dfxs = bench_jit_diff(cubic_callback(COEFFS), SAMPLE_XS, h=h)
        for x, dfx in zip(SAMPLE_XS, dfxs):
            want = analytical_df(COEFFS, x)
            tol = 1e-6 * (1.0 + abs(want))
            self.assertTrue(
                math.isclose(dfx, want, rel_tol=0, abs_tol=tol),
                f"df/dx(x={x}) = {dfx!r}, want ~{want!r} (tol={tol:.2e})",
            )

    def test_smaller_step_increases_accuracy(self):
        xs = (1.5,)
        _, df_h1 = bench_jit_diff(cubic_callback(COEFFS), xs, h=1e-2)
        _, df_h2 = bench_jit_diff(cubic_callback(COEFFS), xs, h=1e-4)
        want = analytical_df(COEFFS, xs[0])
        err1 = abs(df_h1[0] - want)
        err2 = abs(df_h2[0] - want)
        self.assertGreater(err1, 0.0)
        self.assertLess(err2 * 100, err1,
                        f"h=1e-4 error {err2:.3e} not <<1/100 h=1e-2 "
                        f"error {err1:.3e}")

    def test_constant_function_has_zero_derivative(self):
        coeffs = (0.0, 0.0, 0.0, 17.0)
        xs = (-3.0, 0.0, 4.2)
        _, dfxs = bench_jit_diff(cubic_callback(coeffs), xs, h=1e-3)
        for x, dfx in zip(xs, dfxs):
            self.assertEqual(dfx, 0.0, f"const-fn df/dx(x={x}) = {dfx}")

    def test_linear_function_has_constant_derivative(self):
        coeffs = (0.0, 0.0, 7.0, 11.0)
        xs = (-2.0, 1.5, 100.0)
        _, dfxs = bench_jit_diff(cubic_callback(coeffs), xs, h=1e-3)
        for x, dfx in zip(xs, dfxs):
            self.assertAlmostEqual(dfx, 7.0, places=8,
                                   msg=f"linear df/dx(x={x}) = {dfx}")

    # --- complex non-polynomial examples --------------------------------
    def test_nonpolynomial_examples(self):
        h = 1e-5
        for label, f, df, xs in NONPOLY_EXAMPLES:
            _, dfxs = bench_jit_diff(python_callback(f), xs, h=h)
            for x, dfx in zip(xs, dfxs):
                want = df(x)
                with self.subTest(fn=label, x=x):
                    self.assertTrue(
                        math.isclose(dfx, want, rel_tol=1e-5, abs_tol=1e-7),
                        f"d/dx {label}(x={x}) = {dfx!r}, want ~{want!r}",
                    )

    def test_same_jit_differentiates_different_functions(self):
        xs = (0.5, 1.0, 2.0)
        _, dlog = bench_jit_diff(python_callback(math.log), xs, h=1e-5)
        _, dexp = bench_jit_diff(python_callback(math.exp), xs, h=1e-5)
        for x, dl, de in zip(xs, dlog, dexp):
            self.assertTrue(math.isclose(dl, 1.0 / x, rel_tol=1e-5, abs_tol=1e-7))
            self.assertTrue(math.isclose(de, math.exp(x), rel_tol=1e-5, abs_tol=1e-7))


if __name__ == "__main__":
    unittest.main()
