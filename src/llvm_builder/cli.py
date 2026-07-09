"""``llvm-builder`` command-line entry point.

Discovers the runnable modules under :mod:`llvm_builder.apps` and dispatches to
them, preserving each module's own ``if __name__ == "__main__"`` behaviour by
executing it with :func:`runpy.run_module`.

    llvm-builder list                 # show available apps
    llvm-builder run ema_demo         # run one (extra args are forwarded)
    llvm-builder run test_matmul bench
"""
from __future__ import annotations

import argparse
import ast
import os
import pkgutil
import runpy
import sys

from . import apps, __version__

_APPS_PKG = apps.__name__


def discover() -> list[str]:
    """Return the sorted names of runnable modules in :mod:`llvm_builder.apps`."""
    return sorted(
        m.name
        for m in pkgutil.iter_modules(apps.__path__)
        if not m.ispkg and m.name != "__init__"
    )


def _summary(name: str) -> str:
    """First docstring line of an app, read via ``ast`` (no import, no heavy deps)."""
    path = os.path.join(apps.__path__[0], f"{name}.py")
    try:
        with open(path, encoding="utf-8") as fh:
            doc = ast.get_docstring(ast.parse(fh.read())) or ""
    except (OSError, SyntaxError):
        return ""
    return doc.strip().splitlines()[0] if doc.strip() else ""


def _run(name: str, argv: list[str]) -> int:
    available = discover()
    if name not in available:
        print(f"error: unknown app {name!r}", file=sys.stderr)
        print("available: " + ", ".join(available), file=sys.stderr)
        return 2
    # Forward remaining args as the target module's argv, and run it as __main__
    # so its `if __name__ == "__main__":` block fires.
    sys.argv = [f"{_APPS_PKG}.{name}", *argv]
    runpy.run_module(f"{_APPS_PKG}.{name}", run_name="__main__", alter_sys=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llvm-builder",
        description="Run the llvm_builder demo/benchmark applications.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("list", help="list available apps")

    run_p = sub.add_parser("run", help="run an app (extra args are forwarded to it)")
    run_p.add_argument("app", help="app name, e.g. ema_demo")
    run_p.add_argument("args", nargs=argparse.REMAINDER, help="args forwarded to the app")

    ns = parser.parse_args(argv)

    if ns.cmd == "list" or ns.cmd is None:
        print("Available llvm_builder apps (run with `llvm-builder run <name>`):\n")
        for name in discover():
            print(f"  {name:<24} {_summary(name)}")
        return 0

    if ns.cmd == "run":
        return _run(ns.app, ns.args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
