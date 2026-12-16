"""Ask transformers which weight names of a model folder its model class does not read.

Run as ``python -m localm.inference.backends._hf_dry_load <folder>``. The model is built
on the ``meta`` device (no weight is read or allocated) with the classes localm loads
the folder with and no folder code is run. The last line printed on stdout is
``RESULT <json>`` with ``unexpected_keys`` (weights in the files the model has no
parameter for), ``missing_keys`` and the ``mismatched`` count, or ``ERROR <text>`` when the
model cannot be built.

Exit codes: 0 an answer was printed, 3 torch or transformers is not installed.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any


def _model_class(transformers, config: dict):
    architecture = (config.get("architectures") or [None])[0]
    found = getattr(transformers, architecture, None) if isinstance(architecture, str) else None
    return found if found is not None else transformers.AutoModelForCausalLM


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: _hf_dry_load <folder>", file=sys.stderr)
        return 2
    try:
        import torch  # noqa: F401
        import transformers
    except ImportError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 3
    from localm.model_manager import folder_code
    folder = Path(argv[1])
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        module = folder_code.LOCALM_OWN_TYPES.get(config.get("model_type"))
        if module is not None:
            importlib.import_module(module).register()
        from localm.inference.backends.awq import register_native_awq_quantizer
        register_native_awq_quantizer()
        loaded: Any = _model_class(transformers, config).from_pretrained(
            str(folder), device_map="meta", output_loading_info=True, trust_remote_code=False)
        _model, info = loaded
    except Exception as exc:  # noqa: BLE001 - the parent reports it as a model that could not be built.
        print("ERROR " + " ".join(f"{type(exc).__name__}: {exc}".split())[:300], flush=True)
        return 0
    print("RESULT " + json.dumps({"unexpected_keys": sorted(map(str, info.get("unexpected_keys", []))),
                                  "missing_keys": sorted(map(str, info.get("missing_keys", []))),
                                  "mismatched": len(info.get("mismatched_keys", []))}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
