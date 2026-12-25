# SPDX-License-Identifier: AGPL-3.0-or-later
"""find_references: who declares, calls or uses a name, in every file of the project.

The files are read when the question is asked (``..uses`` sorts each place), so the
answer is never older than the files. It says what it did not search, and never that
something is unused."""

from __future__ import annotations

import os
import re
import stat
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

from .. import data_guard, uses
from ..indexer import _find_files, _shown
from ..syntaxcheck import MAX_TREE_SITTER_BYTES
from .base import NOTHING, ToolResult, _confine, _read_budget, _truncate, because

# Seconds one search may take, and how many of them the look for files, reading one file
# as code and searching one as text may.
SEARCH_S = 20.0
_FIND_S = 8.0
_PARSE_S = 5.0
_TEXT_S = 5.0
_MAX_FILES = 20_000
# Places an answer lists; above it only their number, by what stands before the name
# and by folder.
_MAX_LISTED = 200
_MAX_KEPT = uses.MOST
_MAX_NAME = 200

_NOT_SEEN = ("Not seen by this search: ignored and hidden files, folders such as node_modules, other "
             "projects, names put together at run time, and other spellings of the name (user-card for "
             "UserCard, getTotal for a property total).")
_NAME = re.compile(r"[\w$]+[!?]?")


def _name_of(symbol: str) -> tuple[str, str]:
    """The name to look for in *symbol* as a person or a model writes it
    (``Cart::total()``, ``Shop\\format_price``, ``Apply<Order>``, "`total`") and what
    stands before it ("" for nothing). ("", "") when there is no name in it, as in
    ``operator+``."""
    text = re.sub(r"\(.*", "", symbol.strip().strip("`'\""), flags=re.S)
    cut = 1
    while cut:
        text, cut = re.subn(r"<[^<>]*>|\[[^\[\]]*\]", "", text)
    parts = [part.strip().lstrip("&*@~:") for part in re.split(r"::|->|\?\.|[.\\#/]", text)]
    parts = [part for part in parts if part]
    name = parts[-1].removesuffix("=").rstrip() if parts else ""
    if name.startswith("operator") and not name[8:].isalnum() or not _NAME.fullmatch(name):
        return "", ""
    return name, parts[-2].lstrip("$") if len(parts) > 1 else ""


def _text_of(path: Path, name: str, overlay, late: Callable[[], bool]) -> Optional[bytes]:
    """What *path* holds (a change of this session kept in *overlay* first) as UTF-8, or
    None when *name* is not in it or it is no text file. Raises OSError when it cannot be
    read, or holds *name* and is too large, and TimeoutError when *late*."""
    word, alike = uses.needle(name, path.suffix.lower())

    def holds(data: bytes, code: str = "utf-8") -> bool:
        return word.encode(code) in (data.lower() if alike else data)

    kept = overlay.current(path) if overlay is not None else None
    if kept is not None:
        data = kept.encode("utf-8", "replace")
        return data if holds(data) else None
    if not stat.S_ISREG(path.stat().st_mode):
        return None
    with open(path, "rb") as fh:
        data = fh.read(MAX_TREE_SITTER_BYTES + 1)
        code = {b"\xff\xfe": "utf-16-le", b"\xfe\xff": "utf-16-be"}.get(data[:2], "utf-8")
        if code == "utf-8" and b"\0" in data[:8192]:
            return None
        if len(data) <= MAX_TREE_SITTER_BYTES:
            if code != "utf-8":
                data = data[2:].decode(code, "replace").encode("utf-8", "replace")
            return data if holds(data) else None
        while not holds(data, code):
            if late():
                raise TimeoutError(path.name)
            more = fh.read(MAX_TREE_SITTER_BYTES)
            if not more:
                return None
            data = data[-4 * len(word):] + more
    raise OSError("too large")


def _files(root: Path, base: Path, overlay, late: Callable[[], bool]) -> tuple[list[str], bool, int]:
    """The files to search at or below *base*, as names below *root*, whether the look for
    them was cut short, and how many links were not followed. A folder the search of the
    whole project leaves out is searched when it is *base*."""
    below = base.relative_to(root).as_posix()
    if base.is_file() or (overlay is not None and overlay.current(base) is not None):
        return [below], False, 0
    found = _find_files(root, _MAX_FILES, _FIND_S, stop=late)
    names = {*found.files, *found.unknown}
    if below != ".":
        names = {name for name in names if name.startswith(f"{below}/")}
        if not names or found.capped:
            found = _find_files(base, _MAX_FILES, _FIND_S, stop=late)
            names.update(f"{below}/{name}" for name in (*found.files, *found.unknown))
    if overlay is not None:
        names.update(p.relative_to(root).as_posix() for p in overlay.new_files(base, "**/*"))
    return sorted(names), found.capped or bool(found.unopened), found.others.get("links", 0)


def tool_find_references(cwd: Path, symbol: str = "", path: str = ".", _overlay=None,
                         _cancel: Optional[Callable[[], bool]] = None,
                         _allowed: Optional[Callable[[str], bool]] = None) -> ToolResult:
    """Every place in the project where *symbol* is declared, called or used otherwise.

    *symbol* is a name, also with what stands before it (``Cart.total``): calls written
    that way come first. *path* limits the search to a file or a folder. *_overlay* holds
    the changes of a session in patch mode, *_cancel* says whether the run was stopped,
    *_allowed* which files a restricted session may see."""
    name, before = _name_of(symbol) if isinstance(symbol, str) and len(symbol) <= 5 * _MAX_NAME else ("", "")
    if not name or len(name) > _MAX_NAME:
        return ToolResult.error("find_references needs the name of a function, method or class as `symbol`, "
                                "such as total or Cart.total. Use grep for operators and other text.")
    try:
        base = _confine(cwd, path or ".")
    except PermissionError as e:
        return ToolResult.error(str(e))
    if not base.exists() and not (_overlay is not None and (
            _overlay.current(base) is not None or list(_overlay.new_files(base, "**/*")))):
        return ToolResult.error(f"Path not found: {path}")
    search, stopped = _Search(name, before), _cancel or (lambda: False)
    search.run(cwd.resolve(), base, _overlay, stopped, _allowed)
    return ToolResult.error("The search was stopped.") if stopped() else search.answer()


class _Search:
    """One search for *name*, wanted as ``before.name``."""

    def __init__(self, name: str, before: str):
        self.name, self.before = name, before
        self.found: list[tuple[str, uses.Use]] = []
        self.searched = self.left = self.localm = self.links = 0
        self.unread: list[str] = []            # files that could not be read, or hold the name and are too large
        self.slow: list[str] = []              # files whose search did not end in time
        self.as_text: set[str] = set()         # files with the name that were not read as code
        self.cut = self.many = self.scoped = False

    def run(self, root: Path, base: Path, overlay, stopped: Callable[[], bool],
            allowed: Optional[Callable[[str], bool]] = None) -> None:
        """Search the files *allowed*, until the time is over or *stopped* says so."""
        end = time.monotonic() + SEARCH_S

        def late() -> bool:
            return stopped() or time.monotonic() > end

        names, self.cut, self.links = _files(root, base, overlay, late)
        if allowed is not None:
            names, self.scoped = [name for name in names if allowed(name)], True
        targets = data_guard.protected_targets()
        for at, name in enumerate(names):
            if late() or self.many:
                self.left = len(names) - at
                return
            file = root / name
            try:
                if data_guard.protected_file(file, targets=targets):
                    self.localm += 1
                    continue
                data = _text_of(file, self.name, overlay, late)
            except FileNotFoundError:
                continue
            except TimeoutError:
                self.slow.append(name)
                continue
            except OSError:
                self.unread.append(name)
                continue
            self.searched += 1
            if data is not None:
                self._sort(name, data, late)

    def _sort(self, name: str, data: bytes, late: Callable[[], bool]) -> None:
        """Sort the places in the file *name*; as text only when reading it as code takes
        too long. Never raises for the time."""
        ending = os.path.splitext(name)[1].lower()
        try:
            places, code = uses.find(data, ending, self.name, late, _PARSE_S)
        except TimeoutError:
            try:
                places, code = uses.find(data, ending, self.name, late, _TEXT_S, as_code=False)
            except TimeoutError:
                self.slow.append(name)
                return
        if places and not code:
            self.as_text.add(name)
        room = _MAX_KEPT - len(self.found)
        self.many = len(places) > room
        self.found += [(name, use) for use in places[:room]]

    # -- the answer ----------------------------------------------------------

    def _of(self, *kinds: str) -> list[tuple[str, uses.Use]]:
        return [(file, use) for file, use in self.found if use.kind in kinds]

    def _missing(self) -> str:
        """What was not searched, "" when nothing is missing."""
        def named(files: list[str]) -> str:
            return ", ".join(map(_shown, files[:5])) + (f" and {len(files) - 5} more" if len(files) > 5 else "")

        parts = []
        if self.many:
            parts.append(f"there are more than {_MAX_KEPT} places, the rest was not counted")
        if self.left:
            parts.append(f"{self.left} file(s) were left" + ("" if self.many else " when the time was over"))
        if self.cut:
            parts.append("the look for files was cut short")
        if self.slow:
            parts.append(f"not searched to the end: {named(self.slow)}")
        if self.unread:
            parts.append(f"could not be read, or hold the name and are too large: {named(self.unread)}")
        if self.localm:
            parts.append(f"{self.localm} file(s) with localm's own keys or settings")
        return "; ".join(parts)

    def _things(self) -> list[str]:
        """What has this name, as far as the declarations tell: a class or the like for each
        owner, and the file as well when one owner has it with a body in several."""
        files: dict[str, set[str]] = {}
        for file, use in self._of(uses.DECLARED):
            owner = ".".join(filter(None, (use.where.replace("::", "."), use.before)))
            files.setdefault(owner, set()).update({file} if use.word != uses.NO_BODY else ())
        for owner in sorted(files, key=len):
            longer = next((o for o in files if o != owner and o.endswith(f".{owner}")), None)
            if owner and longer:
                files[longer] |= files.pop(owner)
        return [f"{owner or 'outside of a class'}{' in ' + file if len(where) > 1 else ''}"
                for owner, where in sorted(files.items()) for file in (sorted(where) if len(where) > 1 else [""])]

    def answer(self) -> ToolResult:
        """The result for the model, within its room; what is cut is kept for read_output."""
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
        if self.scoped:
            out.append("Only the files of this session's scope were searched, others may use the name too.")
        things = self._things()
        if len(things) > 1:
            shown = ", ".join(map(_shown, things[:6])) + (f" and {len(things) - 6} more" if len(things) > 6 else "")
            out.append(f"Several things have this name ({shown}). Which one a call means is not known here: "
                       "look at what stands before the name.")
        if not self.searched:
            out.append("No file was searched, so this says nothing about uses. Use grep, or another `path`.")
        elif not used:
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
        if self.links:
            out.append(f"Not followed: {self.links} link(s) in the project.")
        out.append(_NOT_SEEN)
        text_out, cut = _truncate("\n".join(out), _read_budget())
        result = ToolResult(ok=True, output=text_out, truncated=cut or bool(missing) or len(self.found) > _MAX_LISTED,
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
                *(["Before the name in calls: " + ", ".join(f"{_shown(o)} {n}" for o, n in owners)] if owners else []),
                "By folder: " + ", ".join(f"{_shown(f)} {n}" for f, n in folders)]
