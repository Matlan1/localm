"""Ask the llama.cpp runtime whether it accepts a GGUF file, reading no weights.

Run as ``python -m localm.inference.backends.llamacpp._dry_load <file>``. The file
is loaded with ``no_alloc`` on the CPU (the tensor table and metadata are checked,
no weight data is read or allocated). The last line printed on stdout is
``RESULT {"loaded": bool}``; llama.cpp's own messages go to stderr.

Exit codes: 0 the file was asked about (loaded or refused), 3 the runtime could not
be loaded.
"""
from __future__ import annotations

import json
import sys


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: _dry_load <file.gguf>", file=sys.stderr)
        return 2
    from . import _api as api
    from ._structs import set_use_mmap
    try:
        api.llama_backend_init()
        params = api.llama_model_default_params()
    except Exception as exc:  # noqa: BLE001 - reported to the parent as exit code 3.
        print(f"runtime: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    if not hasattr(params, "no_alloc"):
        print("runtime: this llama.cpp build has no no_alloc load parameter", file=sys.stderr)
        return 3
    params.no_alloc = True
    params.n_gpu_layers = 0
    set_use_mmap(params, False)
    model = api.llama_model_load_from_file(argv[1], params)
    if model:
        api.llama_model_free(model)
    print("RESULT " + json.dumps({"loaded": bool(model)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
