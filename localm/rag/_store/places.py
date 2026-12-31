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
from typing import Any, Iterable, Optional

from localm.debuglog import logger as _log
from localm.models_folder import (add_places, below, data_file_owners, data_parts, former_parts, linked_folders, places,
                                  was_data_folder)
from localm.rag import store as _st

from .confine import LocalmFolders

# Entries of the data folder into which nobody but localm writes: a file of one of these with
# the same place and content elsewhere tells of a data folder there.
_ONLY_LOCALM = frozenset({
    "chats", "sessions", "logs", "memory", "coder", "checkpoints", "jobs", "activity",
    "bug-reports", "gallery_index", "gui_images", "gui_video", "gui_music", "mcp-images"})

_lock = threading.Lock()
# By data folder: the meta.json files that ``learn_places`` has still to go through.
_left: dict[str, list] = {}


def _way(source: str, home: Path) -> Optional[tuple]:
    """``(path, inside)`` for ``places``: over which path *source*, a file in the data folder
    *home* or in a folder that one of its entries is a link to, was read; None for any other
    file."""
    parts = data_parts(source, home)
    inside, rel = ("", parts) if below(source, home) is not None else (parts[0] if parts else "", parts[1:])
    end = "/" + "/".join(rel)
    if rel and source.replace("\\", "/").lower().endswith(end.lower()):
        return source[:len(source) - len(end)], inside
    return None


def _ways(sources: Iterable[str], home: Path) -> dict:
    """The ways (``_way``) of those of *sources* that no known place tells of."""
    folders, known = LocalmFolders(), places(home)
    return dict(way for s in sources
                if folders.hold(s) and not former_parts(s, home, known) and (way := _way(s, home)))


def note_ways(sources: Iterable[str]) -> None:
    """Keep over which paths each of *sources* leads into the data folder, those that are not
    known yet."""
    from localm.config import home_dir
    add_places(home_dir(), _ways(sources, home_dir()))


def _is_keys_own(entry: dict, parts: tuple, owners: Any) -> bool:
    """Whether the key that added the document *entry* wrote the file at *parts* of the data
    folder itself: in a folder of its own there, or a picture, song or video it made. Without
    *owners* (``data_file_owners``) each file of a gallery that a key added counts."""
    by = entry.get("by")
    return bool(by) and (by in parts or (
        owners.maker(parts) == by if owners is not None else parts[0].startswith("gui_")))


def _moved_from(docs: dict, home: Path, found: set) -> None:
    """Add to *found* the paths at which the data folder *home* was when some of the documents
    *docs* (of meta.json) were read. The path of such a document ends in the place of a file in
    *home* that has the content that was read, in a folder only localm writes into; and what
    stands before that is gone, or was a data folder and the file is not the own one of the key
    that added the document."""
    known, owners = places(home), data_file_owners()
    for source, entry in docs.items():
        if (not isinstance(entry, dict) or source.startswith("upload:") or not entry.get("hash")
                or former_parts(source, home, known)):
            continue
        for cut in re.finditer(r"[\\/]", source):
            before, place = source[:cut.start()], source[cut.end():].replace("\\", "/")
            if place.partition("/")[0].lower() not in _ONLY_LOCALM or "/" not in place:
                continue
            if before in found:
                break
            try:
                if os.path.getsize(home / place) != entry.get("size"):
                    continue
                with open(home / place, "rb") as f:
                    same = hashlib.file_digest(f, "sha256").hexdigest() == entry["hash"]
            except (OSError, ValueError):
                continue
            if same and (not os.path.exists(source[:cut.end()]) or was_data_folder(source[:cut.end()])
                         and not _is_keys_own(entry, tuple(place.split("/")), owners)):
                found.add(before)
                break


def _learn_from(meta_file: Path, home: Path, ways: dict, moved: set) -> bool:
    """``learn_places`` for the documents of one collection, into *ways* and *moved*; whether
    that is done, which it is not while the disk refuses the file."""
    try:
        docs = json.loads(meta_file.read_text(encoding="utf-8")).get("docs")
    except FileNotFoundError:
        return True
    except (ValueError, AttributeError, RecursionError) as e:
        _log.debug("rag: places: %s was not read: %s", meta_file.parent.name, type(e).__name__)
        return True
    except OSError as e:
        _log.info("rag: places: %s cannot be read now: %s", meta_file.parent.name, e.strerror or type(e).__name__)
        return False
    if isinstance(docs, dict):
        ways.update(_ways((s for s in docs if not s.startswith("upload:")), home))
        _moved_from(docs, home, moved)
    return True


def learn_places() -> None:
    """Keep where the data folder is, what its links lead to, and, by the documents of all
    collections, over which other paths it was read and where it was before. Once for each
    data folder while this process runs, a collection the disk refuses again with the next
    call; another thread that asks meanwhile waits. What the disk refuses is logged."""
    from localm.config import home_dir
    home = home_dir()
    if _left.get(str(home)) == []:
        return
    with _lock:
        files, ways, moved = _left.get(str(home)), {}, set()
        if files is None:
            base = _st.rag_dir()
            files = [*base.glob("*/meta.json"), *base.glob(f"{_st._CLOSED_DIR}/*/meta.json")]
            ways = {str(home): "", os.path.realpath(home): "", **linked_folders(home)}
        left = [f for f in files if not _learn_from(f, home, ways, moved)]
        add_places(home, {**dict.fromkeys(moved, ""), **ways})
        _left[str(home)] = left
