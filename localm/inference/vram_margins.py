# SPDX-License-Identifier: AGPL-3.0-or-later
"""Video memory margins learned per model file and GPU, kept across restarts.

A context creation that pushed a model's memory out of VRAM on Windows raises
the margin that model keeps free below the Windows video memory budget
(``GgufWorker._vram_margin``). The largest margin learned for a model file on a
GPU is kept in ``<data dir>/vram_margins.json`` and applied to later loads of
that file on that GPU. Deleting the file resets every learned margin from the
next load of each model. A file that cannot be parsed is kept aside as
``vram_margins.json.corrupt-<time>`` (logged at WARNING) and not overwritten.

The file holds one entry per model file and GPU: the GPU's name, the model
file's name and size, the margin in bytes, when it was learned, and what it
was learned from (:data:`PUSH_OUT`, :data:`DEATH_AFTER_GROW`,
:data:`DEATH_GPU_FAULT`). It holds no conversation data.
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


def _read(path: Path) -> Optional[dict]:
    """The entries in *path*: {} when it does not exist; None when it could
    not be read (logged at WARNING). A file whose text is not a JSON object is
    renamed to ``<name>.corrupt-<time>`` and read as {} (logged at WARNING;
    when the rename fails, None). Caller holds ``_lock``."""
    from localm.debuglog import logger
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except OSError as exc:
        logger.warning("vram margins: %s could not be read (%s); learned margins are not "
                       "applied or kept until it can be", path, exc)
        return None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        data = None
    if isinstance(data, dict):
        return data
    aside = path.with_name(f"{path.name}.corrupt-{time.strftime('%Y%m%d-%H%M%S')}")
    try:
        path.rename(aside)
    except OSError as exc:
        logger.warning("vram margins: %s is not a valid margins file and could not be "
                       "moved aside (%s); learned margins are not applied or kept until "
                       "it is fixed or deleted", path, exc)
        return None
    logger.warning("vram margins: %s was not a valid margins file; it is kept as %s and "
                   "learned margins start over", path, aside)
    return {}


PUSH_OUT = "push-out"
DEATH_AFTER_GROW = "worker death after a grow that did not fit"
DEATH_GPU_FAULT = "worker death with a GPU memory or device fault"


def recall_entry(model_path: str, gpu: Optional[str]) -> Optional[tuple[int, str]]:
    """``(margin, source)``: the margin in bytes learned for *model_path* on
    the GPU named *gpu* and what it was learned from (:data:`PUSH_OUT` for an
    entry that names none), or None when none was learned, *gpu* is None, or
    the file cannot be read. Never raises."""
    if not gpu:
        return None
    key = margin_key(model_path, gpu)
    if key is None:
        return None
    with _lock:
        data = _read(margins_path())
    entry = data.get(key) if data is not None else None
    margin = entry.get("margin") if isinstance(entry, dict) else None
    if isinstance(margin, bool) or not isinstance(margin, int) or margin <= 0:
        return None
    source = entry.get("source") if isinstance(entry, dict) else None
    return margin, source if isinstance(source, str) and source else PUSH_OUT


def recall(model_path: str, gpu: Optional[str]) -> Optional[int]:
    """The margin of :func:`recall_entry`, or None. Never raises."""
    found = recall_entry(model_path, gpu)
    return found[0] if found is not None else None


def remember(model_path: str, gpu: Optional[str], margin: int,
             source: str = PUSH_OUT) -> bool:
    """Keep *margin* bytes for *model_path* on the GPU named *gpu*, learned
    from *source*, when it is larger than the one kept. The read, the
    comparison and the write run under ``storekit.store_lock`` on the file,
    so processes sharing the data folder never lose each other's entries.
    True when it was written; False when it was not larger, *gpu* is None,
    or the file could not be locked, read or written (logged at WARNING).
    Logs a write at INFO. Never raises."""
    from localm.debuglog import logger
    if not gpu or not isinstance(margin, int) or margin <= 0:
        return False
    key = margin_key(model_path, gpu)
    if key is None:
        return False
    path = margins_path()
    from localm.storekit import atomic_write, store_lock
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, store_lock(path):
            data = _read(path)
            if data is None:
                return False
            old = data.get(key)
            if (isinstance(old, dict) and isinstance(old.get("margin"), int)
                    and old["margin"] >= margin):
                return False
            data[key] = {"margin": int(margin),
                         "learned": time.strftime("%Y-%m-%d %H:%M:%S"), "source": source}
            atomic_write(path, json.dumps(data, indent=1, sort_keys=True) + "\n")
    except (OSError, RuntimeError) as exc:
        logger.warning("vram margins: the margin learned for %s could not be kept in %s "
                       "(%s: %s); it applies until the model is unloaded",
                       os.path.basename(model_path), path, type(exc).__name__, exc)
        return False
    logger.info("vram margins: keeping %.2f GB free below the Windows video memory budget "
                "for %s on %s from now on, learned from a %s, also after a restart (delete %s "
                "to reset; that applies from the next load)", margin / 1024 ** 3,
                os.path.basename(model_path), gpu, source, path)
    return True
