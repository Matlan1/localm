#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that the runtime in use still words its compute buffer report the way
``localm.inference.backends.llamacpp._logtap`` parses it.

The context-growth gate charges the compute buffer llama.cpp logs when it
creates a context (``<device> compute buffer size = N MiB``). A llama.cpp build
that rewords that line leaves the gate charging the configured reserve instead,
so a pin bump runs this check.

Usage:
    python scripts/check_llama_log_contract.py --model PATH_TO_A_SMALL.gguf

The runtime is the one the loader resolves (``LLAMA_CPP_LIB`` selects another).
Loads the model with every layer on the CPU, creates a context, and exits 0
when at least one compute buffer line parsed, 1 when none did (with the
native log it saw), 2 when the model could not be loaded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a small GGUF file")
    args = ap.parse_args(argv)
    path = Path(args.model)
    if not path.is_file():
        print(f"no such model file: {path}", file=sys.stderr)
        return 2
    from localm.inference.backends.llamacpp import _logtap
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    position = _logtap.mark()
    try:
        llm = LlamaCpp(str(path), n_ctx=512, n_gpu_layers=0, verbose=True)
    except Exception as exc:
        print(f"the model did not load: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        found = _logtap.lines_since(position)
    finally:
        llm.close()
    if not found:
        print("FAIL: llama.cpp logged no '<device> compute buffer size = N MiB' line "
              "the log tap parses; the wording changed. Update _logtap._COMPUTE_RE.")
        return 1
    print("PASS: " + ", ".join(f"{name} {size / 1024 ** 2:.2f} MiB" for name, size in found))
    return 0


if __name__ == "__main__":
    sys.exit(main())
