# llvm_builder (Python library)

Python **applications and benchmark harnesses** for the
[`llvm_builder`](https://gitlab.com/strategy_builder_framework/llvm_builder) LLVM IR
builder. This package is a thin, pure-Python library: it contains the demo apps
and shared harness utilities and depends on the native binding — shipped
separately as the prebuilt wheel **`llvm_builder_cffi`** (the Python artifact of
the upstream C++ project). No C++ toolchain or system LLVM is needed to use it.

```
src/llvm_builder/
├── __init__.py          # re-exports the binding as `llvm_builder.cffi`
├── bench_util.py        # ChunkedJit batch-sweep harness
├── stream_util.py       # StreamingJit real-time streaming harness
├── cli.py               # `llvm-builder` command-line entry point
└── apps/                # the demo / benchmark / test applications
    ├── ema_demo.py, biquad_demo.py, fir_demo.py, gelu_demo.py, ...
    ├── stream_ema_demo.py, stream_anomaly_demo.py, stream_welford_demo.py, ...
    └── test_matmul.py, test_fast_matmul.py, torch_frontend.py, test_hello.py, ...
vendor/
└── llvm_builder_cffi-0.0.1-py3-none-linux_x86_64.whl   # the native binding wheel
```

## Install

The native binding (`llvm_builder_cffi`) is **not on public PyPI**. Install it
from the vendored wheel bundled here, then install this library:

```bash
python -m venv .venv && source .venv/bin/activate

# 1. the native binding (prebuilt wheel = the llvm_builder python artifact)
pip install vendor/llvm_builder_cffi-0.0.1-py3-none-linux_x86_64.whl

# 2. this library, with the extras the demos need
pip install -e ".[all]"
```

Extras (install only what you need):

| Extra    | Pulls in                 | Needed by                                   |
|----------|--------------------------|---------------------------------------------|
| `demos`  | polars, scipy, pandas    | the `*_demo` apps and `test_ema_timeseries` |
| `torch`  | torch                    | `torch_frontend`, `test_matmul`             |
| `bench`  | numba                    | `stream_ema_bench` (optional worker)        |
| `all`    | all of the above         | everything                                  |

If the binding is published to a private index later, drop the vendored wheel
and just `pip install ".[all]"` — `llvm_builder_cffi>=0.0.1` is already a
declared dependency.

## Run the apps

```bash
llvm-builder list                 # discover available apps
llvm-builder run ema_demo         # run one; extra args are forwarded
llvm-builder run test_matmul bench

# equivalently, straight from the module:
python -m llvm_builder.apps.ema_demo
```

Many apps also carry `unittest` correctness checks:

```bash
python -m unittest llvm_builder.apps.ema_demo
pytest                            # runs the test_*.py apps
```

## Using the binding from your own code

```python
from llvm_builder import cffi as llvm     # == import llvm_builder_cffi as llvm
from llvm_builder.bench_util import ChunkedJit, gaussian_padded, run_sweep
from llvm_builder.stream_util import StreamingJit
```

## Relationship to the upstream project

The applications here were copied from `lang/python/apps` of the upstream
`llvm_builder` C++ repo and repackaged as an installable, `src`-layout library.
The only changes to the app sources were mechanical: the `sys.path` bootstrap
hacks were removed and the local `bench_util` / `stream_util` / `test_matmul`
imports were rewritten to absolute `llvm_builder.*` package imports.
