#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that the runtime in use still returns the memory breakdown of a context
in the layout ``localm.inference.backends.llamacpp._breakdown`` reads.

``llama_get_memory_breakdown`` returns a C++ ``std::map`` by value, which
localm reads by the layout of the standard library the runtime was built with
(MSVC STL, libstdc++, libc++). A pin bump can change the symbol, the layout or
what the figures mean, so every bump runs this check on each platform whose
runtime can be loaded.

Usage:
    python scripts/check_llama_breakdown_contract.py --model PATH_TO_A_SMALL.gguf

The runtime is the one the loader resolves (``LLAMA_CPP_LIB`` selects another).
Loads the model, creates a context for real, reads the breakdown of the same
context on the metadata-only handle, and compares the two: the compute buffer
of every buffer type equals the line the real creation logged, the context
(KV cache and recurrent state) bytes of every buffer type equal those of the
real context, and the model bytes together equal the model buffers the real
load reported. Exits 0 when the
read was accepted and every comparison holds, 1 when the read was refused or a
comparison fails (with the reason), 2 when the model could not be loaded.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_MIB = 1024 ** 2
_ROUNDING_MIB = 0.05


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a small GGUF file")
    args = ap.parse_args(argv)
    path = Path(args.model)
    if not path.is_file():
        print(f"no such model file: {path}", file=sys.stderr)
        return 2
    from localm.inference.backends.llamacpp import _logtap
    from localm.inference.backends.llamacpp.llama import LlamaCpp
    n_ctx = 512
    position = _logtap.mark()
    try:
        llm = LlamaCpp(str(path), n_ctx=n_ctx, n_gpu_layers=99, verbose=False)
    except Exception as exc:
        print(f"the model did not load: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    try:
        live_lines = _logtap.lines_since(position)
        live_compute: dict[str, int] = {}
        for name, size in live_lines:
            live_compute[name] = live_compute.get(name, 0) + size
        live_model_mib = sum(b["mib"] for b in llm.weight_placement)
        read = llm.measure_breakdown(n_ctx)
        from localm.inference.backends.llamacpp import _breakdown
        live_read = _breakdown.read_breakdown(llm._ctx_ptr, logged_compute=live_lines)
    finally:
        llm.close()
    if read.figures is None:
        print(f"FAIL: the breakdown was refused: {read.why}")
        return 1
    problems = []
    for name, size in sorted(live_compute.items()):
        got = read.figures.get(name)
        if got is None or abs(got.compute - size) > _ROUNDING_MIB * _MIB:
            problems.append(f"{name} compute: real creation {size / _MIB:.2f} MiB, "
                            f"breakdown {(got.compute if got else 0) / _MIB:.2f} MiB")
    probe_model_mib = sum(f.model for f in read.figures.values()) / _MIB
    if live_model_mib and abs(probe_model_mib - live_model_mib) > _ROUNDING_MIB * max(1, len(read.figures)):
        problems.append(f"model buffers: real load {live_model_mib:.2f} MiB, "
                        f"breakdown {probe_model_mib:.2f} MiB")
    if live_read.figures is None:
        problems.append(f"the breakdown of the real context was refused: {live_read.why}")
    else:
        for name, live in sorted(live_read.figures.items()):
            got = read.figures.get(name)
            got_context = got.context if got else 0
            if abs(got_context - live.context) > _ROUNDING_MIB * _MIB:
                problems.append(f"{name} context: real context {live.context / _MIB:.2f} MiB, "
                                f"breakdown {got_context / _MIB:.2f} MiB")
    shown = "; ".join(f"{name} model {f.model / _MIB:.2f} context {f.context / _MIB:.2f} "
                      f"compute {f.compute / _MIB:.2f} MiB" for name, f in sorted(read.figures.items()))
    if problems:
        print("FAIL: " + "; ".join(problems) + f" (breakdown: {shown})")
        return 1
    print(f"PASS: {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
