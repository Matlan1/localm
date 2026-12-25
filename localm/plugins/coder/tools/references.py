# SPDX-License-Identifier: AGPL-3.0-or-later
"""find_references: who declares, calls or uses a name, in every file of the project.

The files are read when the question is asked (``..uses`` sorts each place), so the
answer is never older than the files. It says what it did not search, and never that
something is unused."""

from __future__ import annotations

import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from .. import data_guard, uses
from ..indexer import _find_files, _shown
from ..syntaxcheck import MAX_TREE_SITTER_BYTES
from .base import NOTHING, ToolResult, _confine, because

# Seconds one search may take, and how many of them finding and parsing one file may.
SEARCH_S = 20.0
_FIND_S = 8.0
_PARSE_S = 5.0
_MAX_FILES = 20_000
# Places an answer lists; above it only their number, by what stands before the name
# and by folder.
_MAX_LISTED = 200
_MAX_KEPT = 20_000
_MAX_NAME = 200

_NOT_SEEN = ("Not seen by this search: ignored and hidden files, folders such as node_modules, "
             "other projects, and names put together at run time.")


def _name_of(symbol: str) -> tuple[str, str]:
    """The name to look for in *symbol* as a person or a model writes it
    (``Cart::total()``, ``Shop\\format_price``, ``router.Handle``) and what stands
    before it ("" for nothing)."""
    parts = re.split(r"::|->|\?\.|[.\\#/]", re.sub(r"\s*\(.*$", "", symbol.strip(), flags=re.S).lstrip("&*$"))
    parts = [part.strip() for part in parts if part.strip()]
    return (parts[-1], parts[-2] if len(parts) > 1 else "") if parts else ("", "")


def _text_of(path: Path, needle: bytes, overlay) -> Optional[bytes]:
    """What *path* holds (a change of this session kept in *overlay* first) as UTF-8, or
    None when *needle* is not in it or it is a binary file. Raises OSError when it cannot
    be read, or holds *needle* and is too large."""
    kept = overlay.current(path) if overlay is not None else None
    if kept is not None:
        data = kept.encode("utf-8", "replace")
        return data if needle in data else None
    with open(path, "rb") as fh:
        data = fh.read(MAX_TREE_SITTER_BYTES + 1)
        if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
            data = data.decode("utf-16", "replace").encode("utf-8", "replace")
        elif b"\0" in data[:8192]:
            return None
        if len(data) <= MAX_TREE_SITTER_BYTES:
            return data if needle in data else None
        while data and needle not in data:
            data = data[-len(needle):] + more if (more := fh.read(MAX_TREE_SITTER_BYTES)) else b""
    if data:
        raise OSError("too large")
    return None


def _files(cwd: Path, base: Path, overlay) -> tuple[list[str], bool]:
    """The files to search at or below *base*, as names below *cwd*, and whether the
    look for them was cut short."""
    below = base.relative_to(cwd).as_posix()
    if base.is_file() or (overlay is not None and overlay.current(base) is not None):
        return [below], False
    found = _find_files(cwd, _MAX_FILES, _FIND_S)
    names = {*found.files, *found.unknown}
    if overlay is not None:
        names.update(p.relative_to(cwd).as_posix() for p in overlay.new_files(base, "**/*"))
    if below != ".":
        names = {name for name in names if name.startswith(f"{below}/")}
    return sorted(names), found.capped or bool(found.unopened)


def tool_find_references(cwd: Path, symbol: str = "", path: str = ".", _overlay=None,
                         _cancel: Optional[Callable[[], bool]] = None) -> ToolResult:
    """Every place in the project where *symbol* is declared, called or used otherwise.

    *symbol* is a name, also with what stands before it (``Cart.total``): calls written
    that way come first. *path* limits the search to a file or a folder. *_overlay* holds
    the changes of a session in patch mode, *_cancel* says whether the run was stopped."""
    name, before = _name_of(symbol or "")
    if not name or len(name) > _MAX_NAME or re.search(r"\s", name):
        return ToolResult.error("find_references needs the name of a function, method or class as `symbol`.")
    try:
        base = _confine(cwd, path or ".")
    except PermissionError as e:
        return ToolResult.error(str(e))
    root = cwd.resolve()
    if not base.exists() and not (_overlay is not None and list(_overlay.new_files(base, "**/*"))):
        return ToolResult.error(f"Path not found: {path}")
    search, stopped = _Search(name, before), _cancel or (lambda: False)
    search.run(root, base, _overlay, stopped)
    return ToolResult.error("The search was stopped.") if stopped() else search.answer()


class _Search:
    """One search for *name*, wanted as ``before.name``."""

    def __init__(self, name: str, before: str):
        self.name, self.before = name, before
        self.found: list[tuple[str, uses.Use]] = []
        self.searched = self.left = self.localm = 0
        self.unread: list[str] = []            # files that could not be read or are too large
        self.as_text: set[str] = set()         # files with the name that were not read as code
        self.cut = self.many = False

    def run(self, root: Path, base: Path, overlay, stopped: Callable[[], bool]) -> None:
        """Search the files, until the time is over or *stopped* says so."""
        end = time.monotonic() + SEARCH_S

        def late() -> bool:
            return stopped() or time.monotonic() > end

        if stopped():
            return
        names, self.cut = _files(root, base, overlay)
        needle = self.name.encode("utf-8")
        targets = data_guard.protected_targets()
        for at, name in enumerate(names):
            if late() or len(self.found) >= _MAX_KEPT:
                self.left, self.many = len(names) - at, len(self.found) >= _MAX_KEPT
                return
            file = root / name
            try:
                if data_guard.protected_file(file, targets=targets):
                    self.localm += 1
                    continue
                data = _text_of(file, needle, overlay)
            except FileNotFoundError:
                continue
            except OSError:
                self.unread.append(name)
                continue
            self.searched += 1
            if data is not None:
                self._sort(name, data, late, end)

    def _sort(self, name: str, data: bytes, late: Callable[[], bool], end: float) -> None:
        """Sort the places in the file *name*; as text only when parsing takes too long."""
        seconds = max(0.0, min(_PARSE_S, end - time.monotonic()))
        ending = os.path.splitext(name)[1].lower()
        try:
            places, code = uses.find(data, ending, self.name, late, seconds)
        except TimeoutError:
            places, code = uses.find(data, "", self.name, lambda: False, _PARSE_S)
        if places and not code:
            self.as_text.add(name)
        self.found += [(name, use) for use in places[:_MAX_KEPT]]

    # -- the answer ----------------------------------------------------------

    def _of(self, *kinds: str) -> list[tuple[str, uses.Use]]:
        return [(file, use) for file, use in self.found if use.kind in kinds]

    def _missing(self) -> str:
        """What was not searched, "" when nothing is missing."""
        parts = []
        if self.left:
            parts.append(f"{self.left} file(s) were left when " + ("there were too many places"
                                                                   if self.many else "the time was over"))
        if self.cut:
            parts.append("the look for files was cut short")
        if self.unread:
            more = f" and {len(self.unread) - 5} more" if len(self.unread) > 5 else ""
            parts.append(f"could not be read, or hold the name and are too large: {', '.join(map(_shown, self.unread[:5]))}{more}")
        if self.localm:
            parts.append(f"{self.localm} file(s) with localm's own keys or settings")
        return "; ".join(parts)

    def answer(self) -> ToolResult:
        """The result for the model."""
        declared, called = self._of(uses.DECLARED), self._of(uses.CALLED)
        other, text, comment = self._of(uses.OTHER), self._of(uses.TEXT, uses.UNREAD), self._of(uses.COMMENT)
        missing = self._missing()
        used = called + other + text
        counts = [f"{len(group)} {what}" for group, what in (
            (called, "call(s)"), (other, "other use(s)"), (declared, "declaration(s)"),
            (text, "in text or in code that could not be read"), (comment, "in comments")) if group]
        out = [f"`{_shown(self.name)}`: {', '.join(counts) or 'not found'} in {self.searched} files searched."]
        if missing:
            out.append(f"NOT COMPLETE: {missing}.")
        owners = sorted({".".join(filter(None, (use.where, use.before))) or "outside of a class"
                         for _file, use in declared})
        if len(owners) > 1:
            shown = ", ".join(map(_shown, owners[:6])) + (f" and {len(owners) - 6} more" if len(owners) > 6 else "")
            out.append(f"Several things have this name ({shown}). Which one a call means is not known here: "
                       "look at what stands before the name.")
        if not used:
            what = "Only its declaration was found, no use of it" if declared else "No use of it was found"
            out.append(f"{what}{' so far' if missing else ''}. This does not mean that it can be deleted: "
                       "settings, templates and names put together at run time are not seen. grep for it first.")
        if len(self.found) > _MAX_LISTED:
            out += self._summed(called)
            called, other, text, declared = (group[:_MAX_LISTED // 4] for group in (called, other, text, declared))
        first = [c for c in called if self.before and c[1].before.lower() == self.before.lower()]
        rest = [c for c in called if c not in first] if first else called
        out += self._listed(f"Called as {_shown(self.before)} ... {_shown(self.name)}", first)
        out += self._listed("Called" if not first else "Called otherwise", rest)
        out += self._listed("Other uses", other)
        out += self._listed("In text or in code that could not be read, may be a use", text)
        out += self._listed("Declared", declared)
        if comment:
            out.append("In comments: " + ", ".join(f"{_shown(file)}:{use.line}" for file, use in comment[:30])
                       + (f" and {len(comment) - 30} more" if len(comment) > 30 else ""))
        if self.as_text:
            shown = ", ".join(map(_shown, sorted(self.as_text)[:8]))
            out.append(f"Read as text, not as code: {shown}" + (" ..." if len(self.as_text) > 8 else ""))
        out.append(_NOT_SEEN)
        result = ToolResult(ok=True, output="\n".join(out), truncated=bool(missing) or len(self.found) > _MAX_LISTED,
                            summary=f"{len(used)} use(s) of '{self.name}'", outcome="" if self.found else NOTHING)
        return result.noted("", "search not complete", because("search_cut")) if missing else result

    @staticmethod
    def _listed(title: str, places: list[tuple[str, uses.Use]]) -> list[str]:
        """The lines of one group, "" for an empty one."""
        lines = []
        for file, use in places:
            where = f" in {_shown(use.where)}" if use.where else ""
            word = f" [{use.word}]" if use.word else ""
            lines.append(f"  {_shown(file)}:{use.line}{where}{word}: {_shown(use.line_text)}")
        return [f"{title}:", *lines] if lines else []

    def _summed(self, called: list[tuple[str, uses.Use]]) -> list[str]:
        """Too many places for a list: the calls by what stands before the name, and all by folder."""
        owners = Counter(use.before or "nothing" for _file, use in called).most_common(12)
        folders = Counter(file.rpartition("/")[0] or "." for file, _use in self.found).most_common(12)
        return [f"{len(self.found)} places are too many to list them all; the first of each kind are below. "
                "Ask with `path` for one folder or file.",
                "Before the name in calls: " + ", ".join(f"{_shown(o)} {n}" for o, n in owners),
                "By folder: " + ", ".join(f"{_shown(f)} {n}" for f, n in folders)]
