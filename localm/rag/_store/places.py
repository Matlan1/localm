# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where localm's data folder has been, as far as the documents of the collections and the
folder itself say (``localm.models_folder.places``)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from pathlib import Path
from typing import Iterable, Optional

from localm.debuglog import logger as _log
from localm.models_folder import add_places, data_parts, former_rel, linked_folders, was_data_folder
from localm.rag import store as _st

from .confine import LocalmFolders

# Entries of the data folder into which nobody but localm writes: a file of one of these with
# the same place and content elsewhere tells of a data folder there.
_ONLY_LOCALM = frozenset({
    "chats", "sessions", "logs", "memory", "coder", "checkpoints", "jobs", "activity",
    "bug-reports", "gallery_index", "gui_images", "gui_video", "gui_music", "mcp-images"})

_lock = threading.Lock()
_learned: set[str] = set()


def _way(source: str, home: Path) -> Optional[tuple]:
    """``(path, inside)`` for ``places``: over which path *source*, a file in the data folder
    *home*, was read, when that is not known yet; else None."""
    if former_rel(source, home) is not None:
        return None
    parts = data_parts(source, home)
    text = source.replace("\\", "/")
    for inside, rel in ("", parts), (parts[0] if parts else "", parts[1:]):
        end = "/" + "/".join(rel)
        if rel and text.lower().endswith(end.lower()):
            return source[:len(source) - len(end)], inside
    return None


def note_ways(sources: Iterable[str]) -> None:
    """Keep over which paths each of *sources* leads into the data folder, those that are not
    known yet."""
    from localm.config import home_dir
    home, folders = home_dir(), LocalmFolders()
    add_places(home, dict(way for s in sources if folders.hold(s) and (way := _way(s, home))))


def _moved_from(docs: dict, home: Path) -> set:
    """The paths at which the data folder *home* was when some of the documents *docs* (of
    meta.json) were read. The path of such a document ends in the place of a file in *home*
    that has the content that was read, in a folder only localm writes into; and what stands
    before that is gone or was a data folder."""
    found: set = set()
    for source, entry in docs.items():
        if not isinstance(entry, dict) or source.startswith("upload:") or not entry.get("hash"):
            continue
        for cut in re.finditer(r"[\\/]", source):
            before, place = source[:cut.start()], source[cut.end():].replace("\\", "/")
            if before in found:
                break
            if place.partition("/")[0].lower() not in _ONLY_LOCALM or "/" not in place:
                continue
            try:
                if os.path.getsize(home / place) != entry.get("size"):
                    continue
                with open(home / place, "rb") as f:
                    same = hashlib.file_digest(f, "sha256").hexdigest() == entry["hash"]
            except (OSError, ValueError):
                continue
            if same and (not os.path.exists(source[:cut.end()]) or was_data_folder(source[:cut.end()])):
                found.add(before)
                break
    return found


def _learn_from(meta_file: Path, home: Path) -> None:
    """``learn_places`` for the documents of one collection."""
    try:
        docs = json.loads(meta_file.read_text(encoding="utf-8")).get("docs")
    except (OSError, ValueError, AttributeError, RecursionError) as e:
        _log.debug("rag: places: %s was not read: %s", meta_file.parent.name, type(e).__name__)
        return
    if isinstance(docs, dict):
        note_ways(s for s in docs if not s.startswith("upload:"))
        add_places(home, dict.fromkeys(_moved_from(
            {s: e for s, e in docs.items() if former_rel(s, home) is None}, home), ""))


def learn_places() -> None:
    """Keep where the data folder is, what its links lead to, and, by the documents of all
    collections, over which other paths it was read and where it was before. Once for each
    data folder while this process runs; another thread that asks meanwhile waits. What the disk
    refuses is logged."""
    from localm.config import home_dir
    home = home_dir()
    if str(home) in _learned:
        return
    with _lock:
        if str(home) in _learned:
            return
        try:
            add_places(home, {str(home): "", os.path.realpath(home): "", **linked_folders(home)})
            base = _st.rag_dir()
            for meta_file in [*base.glob("*/meta.json"), *base.glob(f"{_st._CLOSED_DIR}/*/meta.json")]:
                _learn_from(meta_file, home)
        except OSError as e:
            _log.warning("rag: could not look everywhere the data folder has been: %s", e.strerror or type(e).__name__)
        _learned.add(str(home))
