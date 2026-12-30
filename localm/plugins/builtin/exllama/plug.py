# SPDX-License-Identifier: AGPL-3.0-or-later
"""ExLlama plugin: registers an inference backend for Hugging Face folders
quantized as EXL2 or EXL3 (``localm.model_manager.exl_layout.runtime_format``).

The backend (``backend.py``) runs the model in an isolated child process
(``worker.py``) on an NVIDIA GPU through ExLlamaV3.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from localm.model_manager.exl_layout import runtime_format
from localm.plugins.contract import InferenceBackendDescriptor


def claims(model_path: str) -> bool:
    """True for an EXL2 or EXL3 model folder. Never raises."""
    return bool(runtime_format(Path(model_path)))


def create(model_path: str, **opts):
    """An unloaded :class:`backend.ExllamaBackend` for *model_path*."""
    from .backend import ExllamaBackend
    return ExllamaBackend(model_path, device=opts.get("device"), n_ctx=opts.get("n_ctx"),
                          fmt=runtime_format(Path(model_path)))


def refusal(model_path: str) -> Optional[str]:
    """The sentence a load of *model_path* would be refused with on this
    machine, or None (see :func:`backend.load_refusal`)."""
    fmt = runtime_format(Path(model_path))
    if not fmt:
        return None
    from .backend import load_refusal
    return load_refusal(model_path, fmt)


DESCRIPTOR = InferenceBackendDescriptor(
    name="exllama", claims=claims, create=create, label="ExLlama (EXL2 / EXL3)",
    refusal=refusal)


def register(host) -> None:
    host.register_inference_backend(DESCRIPTOR)


def unregister() -> None:
    """Nothing to release: the host removes the backend descriptor."""
