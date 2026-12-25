# SPDX-License-Identifier: AGPL-3.0-or-later
"""The registry entry of a downloaded embedding model."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from localm.debuglog import logger


def register_embedding_download(path: str, name: str) -> Optional[str]:
    """Put the embedding model file *path*, downloaded for the known key *name*, into the
    registry as type ``embedding``, and return the name it got.

    None, with nothing changed, when *path* is not directly in LocaLM's embeddings
    folder (the user's own file, or a registered model) or is registered already, and,
    logged at WARNING, when the registry cannot be written. Never raises."""
    try:
        from localm.config import load_registry
        from localm.inference.embedder import (_EMBEDDING_PINS, KNOWN_EMBEDDING_MODELS,
                                               _embeddings_dir, file_sha256)
        from localm.model_manager import _register, _sanitize_name, find_aliases_by_path
        p = Path(path).resolve()
        if p.parent != _embeddings_dir().resolve() or find_aliases_by_path(p, load_registry()):
            return None
        reg_name = _sanitize_name(f"embedding-{name}")
        source = KNOWN_EMBEDDING_MODELS.get(name)
        pin = _EMBEDDING_PINS.get(source) if source is not None else None
        digest = pin[1] if pin is not None and file_sha256(p) == pin[1].lower() else None
        _register(reg_name, p, source="setup-embeddings", model_type="embedding", sha256=digest)
        return reg_name
    except Exception as e:  # noqa: BLE001 - the model works without the entry.
        logger.warning("the embedding model is installed but could not be added to the model "
                       "list (%s: %s)", type(e).__name__, e)
        return None
