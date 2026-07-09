#!/usr/bin/env python3
"""Remote-JIT demo (producer): build integer models and serialize them to a file.

Part one of a two-app pair that demonstrates *remote JIT* -- compiling code in
one process and running it in another. This app builds three tiny models over an
integer context struct:

    add_model   result = a + b
    mul_model   result = a * b
    poly_model  result = a * b + c

For each model it encodes the compiled ``Package`` (the portable, not-yet-JITed
model) followed by a batch of unit-test cases (each a serialized
``RuntimeObject`` carrying its inputs and the expected answer) into a single
binary file -- ``remote.pkg`` by default.

Nothing is JIT-compiled here: building and serializing a package is pure. The
companion app ``remote_runner`` reads the file, JIT-compiles each model, and
checks it against the shipped test cases.

This is a Python port of the C++ ``dummy`` example app (renamed *dummy* ->
*remote*).

Run::

    llvm-builder run remote                 # writes remote.pkg
    llvm-builder run remote my_models.pkg   # writes to a chosen path
    python -m llvm_builder.apps.remote
"""
from __future__ import annotations

import sys

from llvm_builder.remote_util import (
    DEFAULT_PACKAGE_PATH,
    MAGIC,
    MODELS,
    build_package,
    file_sink,
    put_str,
    put_u32,
)


def write_models(out_path: str) -> int:
    """Build every model and serialize it (with its test cases) to ``out_path``.

    File layout::

        u32 magic (MDL1)
        u32 model_count
        repeated model_count times:
            str  model_name
            ...  encoded Package        (self-delimiting)
            u32  test_count
            ...  encoded RuntimeObject  (self-delimiting) * test_count
    """
    with open(out_path, "wb") as f:
        sink = file_sink(f)
        put_u32(sink, MAGIC)
        put_u32(sink, len(MODELS))

        for model in MODELS:
            pkg = build_package(model.name, model.ctx, model.emit)
            put_str(sink, model.name)
            if not pkg.encode(sink):
                print(f"[remote] failed to encode package for {model.name!r}",
                      file=sys.stderr)
                return 1

            put_u32(sink, len(model.cases))
            for case_values in model.cases:
                obj = model.make_case_object(case_values)
                if not obj.encode(sink):
                    print(f"[remote] failed to encode a test case for "
                          f"{model.name!r}", file=sys.stderr)
                    return 1

            print(f"[remote] wrote model {model.name!r} ({model.formula}) with "
                  f"{len(model.cases)} unit-test case(s)")

    print(f"[remote] wrote {len(MODELS)} models to {out_path}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    out_path = argv[0] if argv else DEFAULT_PACKAGE_PATH
    return write_models(out_path)


if __name__ == "__main__":
    raise SystemExit(main())
