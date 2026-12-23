# SPDX-License-Identifier: AGPL-3.0-or-later
"""Converting a registered model whose weight types llama.cpp cannot read
(``gguf_repack``), in place or as a copy that is registered beside it. The CLI,
the GUI and ``localm run`` all convert through here."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from ..debuglog import logger
from . import gguf_repack

# Registry keys that describe a model's file contents, not carried to a copy.
_FILE_KEYS = ("sha256", "integrity", "integrity_ack")


def _copy_name(name: str, reg: dict) -> str:
    base = f"{name}-Q2_0"
    candidate, n = base, 2
    while candidate in reg:
        candidate, n = f"{base}-{n}", n + 1
    return candidate


def _register_copy(name: str, entry: dict, copy: Path) -> str:
    """Register the converted *copy* of the model *name* the way its own entry
    is, under a name of its own, and return that name. An entry that already has
    the copy as its file is returned instead."""
    from localm.config import load_registry, update_registry

    from . import _entry_path

    for other, data in load_registry().items():
        path = _entry_path(data)
        if path and Path(path).resolve() == copy.resolve():
            return other
    added = {}

    def _add(reg: dict) -> None:
        new = _copy_name(name, reg)
        reg[new] = {**{k: v for k, v in entry.items() if k not in _FILE_KEYS},
                    "path": str(copy), "source": "local"}
        added["name"] = new

    update_registry(_add)
    return added["name"]


def convert_registered(name: str, mode: str, cancel=None,
                       announce: Optional[Callable[[str], None]] = None,
                       progress: Optional[Callable[[int, int], None]] = None) -> str:
    """Convert the registered model *name* and return the name of the model that
    can be loaded: *name* itself for *mode* ``in_place``, the registered copy
    for ``copy``. The result is scanned like a newly added file.

    The other arguments and what it raises are
    :func:`gguf_repack.convert_to_copy`'s; ConversionImpossible also when *name*
    has no file."""
    from localm.config import load_registry

    from . import MODELS_DIR, _entry_path, model_scan, placing
    from .registry import forget_stored_digest, is_shared_model_path, may_delete

    if mode not in gguf_repack.MODES:
        raise ValueError(f"mode must be one of {', '.join(gguf_repack.MODES)}")
    entry = load_registry().get(name)
    path = _entry_path(entry) if isinstance(entry, dict) else None
    if not isinstance(entry, dict) or not path:
        raise gguf_repack.ConversionImpossible(f"{name} has no model file")
    source = Path(path)
    if mode == "in_place":
        own = may_delete(source)
        gguf_repack.convert_in_place(source, cancel, announce, progress)
        for part in gguf_repack._parts(source):
            forget_stored_digest(part)
            if own:
                placing.note_own(part)
        result = name
    else:
        copy = gguf_repack.convert_to_copy(
            source, cancel, announce, progress,
            folder=MODELS_DIR if is_shared_model_path(source) else None)
        for part in gguf_repack._parts(copy):
            placing.note_own(part)
        result = _register_copy(name, entry, copy)
    try:
        model_scan.scan_registered([result])
    except Exception:  # noqa: BLE001 - the conversion succeeded; the scan is reported as not done.
        logger.warning("the integrity scan of %s did not run", result, exc_info=True)
    return result
