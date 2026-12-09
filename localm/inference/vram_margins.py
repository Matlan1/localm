# SPDX-License-Identifier: AGPL-3.0-or-later
"""Video memory margins learned per model file and GPU, kept across restarts.

A context creation that pushed a model's memory out of VRAM on Windows raises
the margin that model keeps free below the Windows video memory budget
(``GgufWorker._vram_margin``). The largest margin learned for a model file on a
GPU is kept in ``<data dir>/vram_margins.json`` and applied to later loads of
that file on that GPU. Deleting the file resets every learned margin.

The file holds one entry per model file and GPU: the GPU's name, the model
file's name and size, the margin in bytes and when it was learned. It holds no
conversation data.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

FILE_NAME = "vram_margins.json"

_lock = threading.Lock()


def margins_path() -> Path:
    """The file the learned margins are kept in, in the data directory."""
    from localm.config import HOME_DIR
    return Path(HOME_DIR) / FILE_NAME


def margin_key(model_path: str, gpu: str) -> Optional[str]:
    """The entry key for *model_path* on the GPU named *gpu*: the GPU name,
    the file name and the file size; None when the file cannot be read."""
    try:
        size = os.path.getsize(model_path)
    except OSError:
        return None
    return f"{gpu}|{os.path.basename(model_path)}|{size}"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def recall(model_path: str, gpu: Optional[str]) -> Optional[int]:
    """The margin in bytes learned for *model_path* on the GPU named *gpu*, or
    None when none was learned, *gpu* is None, or the file cannot be read.
    Never raises."""
    if not gpu:
        return None
    key = margin_key(model_path, gpu)
    if key is None:
        return None
    with _lock:
        entry = _read(margins_path()).get(key)
    margin = entry.get("margin") if isinstance(entry, dict) else None
    return margin if isinstance(margin, int) and margin > 0 else None


def remember(model_path: str, gpu: Optional[str], margin: int) -> bool:
    """Keep *margin* bytes for *model_path* on the GPU named *gpu* when it is
    larger than the one kept. True when it was written; False when it was not
    larger, *gpu* is None, or the file could not be written (logged at
    WARNING). Logs a write at INFO. Never raises."""
    from localm.debuglog import logger
    if not gpu or not isinstance(margin, int) or margin <= 0:
        return False
    key = margin_key(model_path, gpu)
    if key is None:
        return False
    path = margins_path()
    with _lock:
        data = _read(path)
        old = data.get(key)
        if isinstance(old, dict) and isinstance(old.get("margin"), int) and old["margin"] >= margin:
            return False
        data[key] = {"margin": int(margin), "learned": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            from localm.storekit import atomic_write
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write(path, json.dumps(data, indent=1, sort_keys=True) + "\n")
        except OSError as exc:
            logger.warning("vram margins: the margin learned for %s could not be kept in %s "
                           "(%s); it applies until the model is unloaded",
                           os.path.basename(model_path), path, exc)
            return False
    logger.info("vram margins: keeping %.2f GB free below the Windows video memory budget "
                "for %s on %s from now on, also after a restart (delete %s to reset)",
                margin / 1024 ** 3, os.path.basename(model_path), gpu, path)
    return True
