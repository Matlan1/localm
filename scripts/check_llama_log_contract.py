#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that the runtime in use still words its compute buffer report the way
``localm.inference.backends.llamacpp._logtap`` parses it.

The context-growth gate charges the compute buffer llama.cpp logs when it
creates a context (``<device> compute buffer size = N MiB``), and measures the
buffer of a larger context before creating it on a model handle loaded without
its weights (``LlamaCpp.measure_compute_buffer``). A llama.cpp build that
rewords that line, or logs only host (CPU) lines, leaves the gate with no
measurement, so a pin bump runs this check on a machine whose GPU the runtime
uses.

Usage:
    python scripts/check_llama_log_contract.py --model PATH_TO_A_SMALL.gguf

The runtime is the one the loader resolves (``LLAMA_CPP_LIB`` selects another).
Loads the model with every layer on the GPU and creates a context. Exits 0
when a DEVICE compute buffer line parsed for that context and for the
metadata-only measurement of a larger one and the context creation logged
``_weight_pieces.MEMORY_DONE_LINE`` (where the split of its memory module into
pieces ends), 1 when one of these is missing (with the lines it saw, host lines
included), 2 when the model could not be loaded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a small GGUF file")
    args = ap.parse_args(argv)
    path = Path(args.model)
    if not path.is_file():
        print(f"no such model file: {path}", file=sys.stderr)
        return 2
    from localm.inference.backends.llamacpp import _logtap
    from localm.inference.backends.llamacpp._weight_pieces import MEMORY_DONE_LINE
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    position = _logtap.mark()
    marker: list = []

    def _watch(line: str) -> None:
        if MEMORY_DONE_LINE in line:
            marker.append(line)
    _logtap.add_listener(_watch)
    try:
        llm = LlamaCpp(str(path), n_ctx=512, n_gpu_layers=99, verbose=True)
    except Exception as exc:
        print(f"the model did not load: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        _logtap.remove_listener(_watch)
    try:
        seen = _logtap.lines_since(position)
        live = llm.compute_buffer_bytes()
        measured = llm.measure_compute_buffer(1024)
    finally:
        llm.close()
    shown = ", ".join(f"{name} {size / 1024 ** 2:.2f} MiB" for name, size in seen) or "none"
    if live is None or measured is None:
        which = ("the created context" if live is None else "the metadata-only measurement")
        print(f"FAIL: no DEVICE '<device> compute buffer size = N MiB' line parsed for "
              f"{which} (lines seen: {shown}). Either the wording changed (update "
              f"_logtap._COMPUTE_RE) or no GPU device was used (run on a GPU machine).")
        return 1
    if not marker:
        print(f"FAIL: the context creation did not log {MEMORY_DONE_LINE!r}, so the "
              f"split of a context's memory module into pieces never ends and its compute "
              f"buffers are split too (update _weight_pieces.MEMORY_DONE_LINE).")
        return 1
    print(f"PASS: created context {live / 1024 ** 2:.2f} MiB, measured 1024-cell context "
          f"{measured / 1024 ** 2:.2f} MiB (lines seen: {shown})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
