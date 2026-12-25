# SPDX-License-Identifier: AGPL-3.0-or-later
"""ExLlama plugin: registers an inference backend for Hugging Face folders
quantized as EXL3 (``config.json`` ``quantization_config.quant_method``).

The backend (``backend.py``) runs the model in an isolated child process
(``worker.py``) on an NVIDIA GPU through ExLlamaV3.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from localm.plugins.contract import InferenceBackendDescriptor


def is_exl3(model_path: str) -> bool:
    """True when *model_path* is a folder whose ``config.json`` names
    ``quantization_config.quant_method`` "exl3" (any case) and does not flag
    ``load_in_4bit`` / ``load_in_8bit``; False for anything else, including an
    unreadable or malformed ``config.json``. Never raises."""
    try:
        folder = Path(model_path)
        if not folder.is_dir():
            return False
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(config, dict):
        return False
    qconf = config.get("quantization_config")
    if not isinstance(qconf, dict):
        return False
    if qconf.get("load_in_4bit") or qconf.get("load_in_8bit"):
        return False
    method = qconf.get("quant_method")
    return isinstance(method, str) and method.lower() == "exl3"


def claims(model_path: str) -> bool:
    """True for an EXL3 model folder (see :func:`is_exl3`)."""
    return is_exl3(model_path)


def create(model_path: str, **opts):
    """An unloaded :class:`backend.ExllamaBackend` for *model_path*."""
    from .backend import ExllamaBackend
    return ExllamaBackend(model_path, device=opts.get("device"), n_ctx=opts.get("n_ctx"))


def refusal(model_path: str) -> Optional[str]:
    """The sentence a load of *model_path* would be refused with on this
    machine, or None (see :func:`backend.load_refusal`)."""
    if not is_exl3(model_path):
        return None
    from .backend import load_refusal
    return load_refusal()


DESCRIPTOR = InferenceBackendDescriptor(
    name="exllama", claims=claims, create=create, label="ExLlama (EXL3)",
    refusal=refusal)


def register(host) -> None:
    host.register_inference_backend(DESCRIPTOR)


def unregister() -> None:
    """Nothing to release: the host removes the backend descriptor."""
