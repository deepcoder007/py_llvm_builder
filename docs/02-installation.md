# 2. Installation

This page gets you from an empty terminal to a running demo. It assumes only
that you have **Python 3.10 or newer** installed. No compiler, no C, no C++.

## The two packages

There are two things to install:

| Package | What it is | How you get it |
|---------|-----------|----------------|
| `llvm_builder_cffi` | The native compiler engine (a prebuilt binary wheel). This is the part that actually turns your math into machine code. | From the **vendored wheel** included in this repo. |
| `llvm_builder` | This Python library — the harnesses (`ChunkedJit`, `StreamingJit`), the demo apps, and the `llvm-builder` command. | Installed from this repo with `pip`. |

Because `llvm_builder_cffi` is shipped as a *prebuilt wheel*, you never compile
anything yourself. It is **not on public PyPI**, so it must be installed from the
bundled wheel file under `vendor/`.

> **Platform note.** The bundled wheel in this repo is built for **Linux x86-64**
> (its filename ends in `linux_x86_64.whl`). On other platforms you'll need a
> matching wheel for your system.

## Step-by-step

Run these from the root of the project (the folder containing `pyproject.toml`).

### 1. Create and activate a virtual environment

A virtual environment keeps these packages isolated from the rest of your
system.

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
```

Your prompt should now show `(.venv)`.

### 2. Install the native engine (the prebuilt wheel)

```bash
pip install vendor/llvm_builder_cffi-0.0.1-py3-none-linux_x86_64.whl
```

### 3. Install this library

Install it in "editable" mode (`-e`) with the extras you want. The extras pull
in the libraries the demos compare against:

```bash
pip install -e ".[all]"
```

| Extra | Pulls in | Needed for |
|-------|----------|-----------|
| `demos` | polars, scipy, pandas | The `*_demo` apps and `test_ema_timeseries` |
| `torch` | torch | `torch_frontend`, `test_matmul` |
| `bench` | numba | `stream_ema_bench` (an optional comparison worker) |
| `all` | all of the above | Everything |
| `dev` | pytest, ruff | Running the test suite / linting |

If you only want to write your own kernels and don't care about the reference
demos, the bare install is enough:

```bash
pip install -e .
```

`numpy` comes in automatically either way — it's a hard dependency used by every
kernel.

## Check that it works

### Confirm the engine imports

```bash
python -c "import llvm_builder_cffi as llvm; print('engine OK:', llvm.ping())"
```

If that prints without an `ImportError`, the native engine is installed
correctly.

### List the demo apps

```bash
llvm-builder list
```

You should see a list like:

```
Available llvm_builder apps (run with `llvm-builder run <name>`):

  biquad_demo              Batch demo: 2nd-order IIR (biquad) low-pass filter, Direct Form I.
  drawdown_demo            Batch demo: running high-water-mark drawdown (prefix-max scan).
  ema_demo                 Batch demo 1/6: exponential moving average (1st-order recurrence).
  ...
```

### Run your first demo

```bash
llvm-builder run ema_demo
```

This builds an exponential-moving-average kernel, compiles it, and sweeps it
across a range of input sizes — printing a throughput table that compares the
JIT against pure Python and polars. (The very large sizes are skipped
automatically if you don't have the RAM for them.)

You can also run any app straight as a module:

```bash
python -m llvm_builder.apps.ema_demo
```

### Run the correctness tests

Many apps carry `unittest` checks that verify the compiled kernel produces
exactly the right numbers:

```bash
python -m unittest llvm_builder.apps.ema_demo   # one app
pytest                                           # all the test_*.py apps
```

## Using the library from your own code

Once installed, these are the imports you'll use:

```python
import llvm_builder_cffi as llvm                        # the engine
# or, equivalently, via this package's re-export:
from llvm_builder import cffi as llvm

from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep
from llvm_builder.stream_util import StreamingJit, realtime_batches, run_stream_bench
```

Throughout this documentation, `llvm` always means `llvm_builder_cffi`.

## Troubleshooting the install

- **`ModuleNotFoundError: No module named 'llvm_builder_cffi'`** — the wheel in
  step 2 didn't install. Make sure your virtual environment is active and the
  path to the wheel is correct.
- **The wheel won't install ("not a supported wheel on this platform")** — the
  bundled wheel is Linux x86-64 only. You need a wheel built for your OS/CPU.
- **`llvm-builder: command not found`** — step 3 didn't run, or the venv isn't
  active. Re-activate with `source .venv/bin/activate`.
- **A demo errors with "No module named 'polars'" (or scipy/torch/numba)** — you
  installed without the extra that demo needs. Re-run `pip install -e ".[all]"`.

---

Previous: [← 1. Introduction](01-introduction.md) · Next: **[3. Getting Started →](03-getting-started.md)**
