# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a key other than the owner's is told of documents and indexed folders: names, the
indexed folder's own name and the path inside it, and texts without any path on the disk."""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Optional

from localm.storekit import atomic_write_private, store_lock

from ..collection_lock import without_lock_file

logger = logging.getLogger("localm.rag")

# Used for the short codes when the secret cannot be kept on disk.
_THIS_RUN = secrets.token_hex(16).encode()

# Where an absolute path starts in a text: a drive, a UNC prefix, ``~``, a ``/`` root, or a
# ``\`` root with a folder below it.
_PATH_START = re.compile(r"""(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\[^\\\s]|(?<![\w.])~[\\/]|(?:(?<=[\s'"(=:\[])|^)(?:/(?=[^/\s])|\\(?=[^\\\s/'"]+\\))""")


def is_within(path: str, folder: str) -> bool:
    """Whether *path* is *folder* or lies below it."""
    path, folder = os.path.normcase(path), os.path.normcase(folder)
    return path == folder or path.startswith(os.path.join(folder, ""))


def namer(roots: list, home: Optional[str] = None) -> Callable[[str], str]:
    """A function that names a path from the innermost of the indexed *roots* that holds
    it, with ``/`` between its parts; a path none holds by its own last part. An ``upload:``
    name stays as it is. A root that is the *home* folder, or holds it, is left out of the
    name together with the folders down to *home*; its own name is ``.``."""
    home = home or str(Path.home())
    known = [(os.path.normcase(root), os.path.join(os.path.normcase(root), ""), root, is_within(home, root))
             for root in sorted(roots, key=len, reverse=True)]

    def name(path: str) -> str:
        if path.startswith("upload:"):
            return path
        norm = os.path.normcase(path)
        found = next((k for k in known if norm == k[0] or norm.startswith(k[1])), None)
        if found is None:
            return os.path.basename(os.path.normpath(path)) or path
        top, holds_home = found[2], found[3]
        head = ""
        if not holds_home:
            head = os.path.basename(os.path.normpath(top))
        elif is_within(path, home):
            top = home
        rest = "" if norm == os.path.normcase(top) else path[len(os.path.join(top, "")):]
        return "/".join(part for part in (head, rest.replace("\\", "/")) if part) or "."

    return name


def plain_name(path: str, roots: list, home: Optional[str] = None) -> str:
    """*path* as ``namer(roots, home)`` names it."""
    return namer(roots, home)(path)


def shown_names(paths: Iterable[str], roots: list, home: Optional[str] = None) -> dict:
    """``{path: name}`` of *paths* (``namer``). Paths that would get one name each get,
    before it, a code that follows from the folder they lie in, so a path's code is the
    same from call to call."""
    name = namer(roots, home)
    named = {path: name(path) for path in paths}
    alike = shared_names(named.values())
    if not alike:
        return named
    salt = _salt()
    return {path: f"{_code(path, salt)}/{said}" if said in alike else said for path, said in named.items()}


def shared_names(names: Iterable[str]) -> set:
    """Those of *names* that come up more than once."""
    return {said for said, count in Counter(names).items() if count > 1}


def sendable(paths: Iterable[str], roots: list, home: Optional[str] = None) -> dict:
    """``{name: path}`` of the names that mean one of *paths*: each one's name of
    ``shown_names``, and its name with its code, which also holds while no other path is
    named alike."""
    paths, name, salt = list(paths), namer(roots, home), _salt()
    coded = {f"{_code(path, salt)}/{name(path)}": path for path in paths}
    return {**coded, **{said: path for path, said in shown_names(paths, roots, home).items()}}


def names_in(text: str, names: dict) -> str:
    """*text* with every path of *names* written as its name where the path ends there or
    goes on below it, the longest paths first. A path named ``.`` is not replaced."""
    for path in sorted(names, key=len, reverse=True):
        said = names[path]
        if said not in ("", ".") and path in text:
            text = re.sub(re.escape(path) + r"""(?=$|[\\/'":\s),;]|\.(?:\s|$))""", lambda _m, said=said: said, text)
    return text


def told_a_key(text: str, names: dict) -> str:
    """*text* as a key other than the owner's is given it: the paths of *names* written as
    their names (``names_in``), and every line ended before any other absolute path.
    *names* holds absolute paths only. A lock refusal loses the sentence about its lock
    file whole."""
    text = without_lock_file(text)
    if not _PATH_START.search(text):
        return text
    lines = []
    for line in names_in(text, names).split("\n"):
        found = _PATH_START.search(line)
        lines.append(line if found is None else line[:found.start()].rstrip(" :'\"(=") or "...")
    return "\n".join(lines)


def _salt() -> bytes:
    """The secret the short codes are made with, kept in the Knowledge folder; one of this
    run's own when it cannot be kept."""
    from localm.rag import store as _st
    kept = _st.rag_dir() / "names.salt"
    try:
        if not kept.is_file():
            kept.parent.mkdir(parents=True, exist_ok=True)
            with store_lock(kept):
                if not kept.is_file():
                    atomic_write_private(kept, secrets.token_hex(16), retrying=True)
        return kept.read_bytes()
    except OSError as exc:
        logger.warning("rag: %s could not be kept (%s); short codes change at the next start", kept.name, exc)
        return _THIS_RUN


def _code(path: str, salt: bytes) -> str:
    folder = os.path.normcase(os.path.dirname(path))
    return hmac.new(salt, folder.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()[:6]
