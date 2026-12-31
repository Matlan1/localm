# SPDX-License-Identifier: AGPL-3.0-or-later
"""find_references: who declares, calls or uses a name, in every file of the project.

The files are read when the question is asked; ``..uses`` sorts each place."""

from __future__ import annotations

import os
import re
import stat
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional

from localm import textfile
from .. import data_guard, languages, uses
from ..indexer import _SKIP_DIRS, _find_files, _Found, _shown
from ..spill import spill
from ..syntaxcheck import MAX_TREE_SITTER_BYTES
from .base import NOTHING, ToolResult, _confine, _read_budget, because

# Seconds for one search; in it for the look for files, one file as code, one as text, the hidden files.
SEARCH_S = 20.0
_FIND_S, _PARSE_S, _TEXT_S, _ASIDE_S = 8.0, 5.0, 5.0, 5.0
_MAX_FILES = 20_000
_MAX_LISTED = 200              # with more places than this an answer also sums them up
_MAX_KEPT = uses.MOST
_MAX_NAME = 200

_FIXED = ("This search goes by the name. It does not see what the language, a library or another name calls, "
          "nor installed packages. Look for those too before you delete it.")
_SLOW, _BINARY, _UNREAD = ("not searched to the end", "binary files hold the name",
                           "could not be read, or hold the name and are too large")
_WHY: dict[type, str] = {TimeoutError: _SLOW, ValueError: _BINARY,
                         UnicodeDecodeError: "in an old encoding, not searched for this name"}
# Folders of installed packages, caches and localm's own files: never looked into.
_PACKAGES = re.compile(r"node_modules|site-packages|\.next|\.nuxt|\.?venv|__pycache__|\..*_cache|\.hypothesis|\.git|\.hg|\.svn|\.localcoder")
# Code that calls a name it puts together: getattr(x, "do_" + kind), this[name], $this->$name.
_BUILT = (r"""\bgetattr\(\s*[\w.]+\s*,\s*(?:f["']|["']\w*["']\s*[+%]|[a-z]\w*\s*[,)+])|\bthis\[\s*[\w`]|->\$|::\$\w+\("""
          r"""|\b[gG]et(?:Declared)?Methods?\(""")
_BUILT_RUBY = r"""\b(?:public_)?send\(?\s*["':]?\w+["']?\s*[+)#]"""
# Names that a test program, the start of a program or the language itself calls.
_BY_NAME = re.compile(r"(?i:main|init|setup|teardown)|[Tt]est.*|.*(?:Tests?|TestCase|Spec)|__\w+__")
_KEYWORD = re.compile(r"(?<!export )(?<!default )(?<!public )(?<!static )(?<!async )(?:(?:export|default|public|static|async) )*(?:def|class|function|func|fn|fun|interface|struct|enum|trait)\s+")
_NAME = re.compile(r"[\w$]+(?:-[\w$]+)*[!?]?")


def _name_of(symbol: str) -> tuple[str, str]:
    """The name to look for in *symbol* as a person or a model writes it
    (``Cart::total()``, ``Shop\\format_price``, ``Apply<Order>``, "`total`") and what
    stands before it ("" for nothing). ("", "") when there is no name in it, as in
    ``operator+``."""
    text = re.sub(r"\(.*", "", _KEYWORD.sub("", " ".join(symbol.strip().split("\n")[0].strip("`'\" \r").split()), count=1))
    text = re.sub(r"^[\w./\\-]+\.\w+:(?=[^:])", "", text)              # file.py:name
    cut = 1
    while cut:
        text, cut = re.subn(r"<[^<>]*>|\[[^\[\]]*\]", "", text)
    parts = [part.strip().lstrip("&*@~:") for part in re.split(r"::|->|\?\.|[.\\#/]", text)]
    parts = [part for part in parts if part]
    name = parts[-1].removesuffix("=").rstrip() if parts else ""
    if name.startswith("operator") and not name[8:].isalnum() or not _NAME.fullmatch(name):
        return "", ""
    return name, parts[-2].lstrip("$") if len(parts) > 1 else ""


def _text_of(path: Path, holds: Callable[[bytes, str], object], overlay, late: Callable[[], bool],
             ascii_name: bool = True) -> Optional[bytes]:
    """What *path* holds (first a change kept in *overlay*) as UTF-8, or None when *holds*, asked with bytes and
    their encoding, says no or it is no file. Raises OSError when it cannot be read or holds it and is too large, ValueError
    for such a binary file, UnicodeDecodeError when it may hide a name that is not *ascii_name*, TimeoutError when *late*."""
    kept = overlay.current(path) if overlay is not None else None
    if kept is not None:
        data = kept.encode("utf-8", "replace")
        return data if holds(data, "utf-8") else None
    if not stat.S_ISREG(path.stat().st_mode):
        return None
    with open(path, "rb") as fh:
        data = fh.read(MAX_TREE_SITTER_BYTES + 1)
        code = {b"\xff\xfe": "utf-16-le", b"\xfe\xff": "utf-16-be"}.get(data[:2], "utf-8")
        if code == "utf-8" and b"\0" in data[:8192]:
            if holds(data, code) or holds(data, "utf-16-le"):
                raise ValueError("binary")
            return None
        if len(data) <= MAX_TREE_SITTER_BYTES:
            if code != "utf-8":
                data = textfile.decode(data).encode("utf-8", "replace")
            try:
                data.decode("utf-8" if not ascii_name else "latin-1")
            except UnicodeDecodeError:
                data = textfile.decode(data).encode("utf-8", "replace")
                if not holds(data, "utf-8"):
                    raise
            return data if holds(data, "utf-8") else None
        while not holds(data, code):
            if late():
                raise TimeoutError(path.name)
            more = fh.read(MAX_TREE_SITTER_BYTES)
            if not more:
                return None
            data = data[-4 * _MAX_NAME:] + more
    raise OSError("too large")


def _files(root: Path, base: Path, overlay, late: Callable[[], bool]) -> tuple[list[str], _Found]:
    """The files of the project at *root*, as names below it, with all at or below *base*, and the look for them."""
    below = base.relative_to(root).as_posix()
    found = _find_files(root, _MAX_FILES, _FIND_S, stop=late)
    names = {*found.files, *found.unknown, 
             *(name for name in found.tracked if not any(map(_PACKAGES.fullmatch, name.split("/"))))}
    if base.is_file():
        names.add(below)
    elif below != "." and (found.capped or not any(name.startswith(f"{below}/") for name in names)):
        inside = _find_files(base, _MAX_FILES, _FIND_S, stop=late)
        names.update(f"{below}/{name}" for name in (*inside.files, *inside.unknown))
    if overlay is not None:
        names.update(p.relative_to(root).as_posix() for p in overlay.new_files(root, "**/*"))
    return sorted(names), found


def _set_aside(root: Path, names: list[str], end: float, late: Callable[[], bool]) -> Iterator[Path]:
    """The files in *names*, but no packages, other projects and links. TimeoutError at *end* and when *late*."""
    stack = [root / name for name in reversed(names)]
    while stack:
        if late() or time.monotonic() > end:
            raise TimeoutError
        path = stack.pop()
        try:
            if path.is_symlink() or path.is_junction():
                continue
            if not path.is_dir():
                yield path
            elif not _PACKAGES.fullmatch(path.name):
                inside = sorted(path.iterdir())
                stack += [] if {".git", "pyvenv.cfg"} & {entry.name for entry in inside} else inside
        except OSError:
            continue


def _holding(files: Iterable[Path], words: str, overlay, late: Callable[[], bool], name: str = "") -> list[Path]:
    """The *files* that hold *words*, with *name* also those not searched. localm's own stay closed. May raise TimeoutError."""
    held, targets, rx = [], data_guard.protected_targets(), re.compile(words.encode("utf-8"))
    for file in files:
        if late():
            raise TimeoutError
        if data_guard.protected_file(file, targets=targets):
            continue
        try:
            if _text_of(file, lambda data, code: name.encode(code) in data and (code != "utf-8" or rx.search(data)),
                        overlay, late) is not None:
                held.append(file)
        except (OSError, ValueError) as e:
            if isinstance(e, TimeoutError):
                raise
            if name and not isinstance(e, FileNotFoundError):
                held.append(file)
    return held


def tool_find_references(cwd: Path, symbol: str = "", path: str = ".", _overlay=None,
                         _cancel: Optional[Callable[[], bool]] = None,
                         _allowed: Optional[Callable[[str], bool]] = None) -> ToolResult:
    """Every place in the project where *symbol* is declared, called or used otherwise.

    *symbol* is a name, also with what stands before it (``Cart.total``): calls written
    that way come first. The places in the file or folder *path* are listed with their
    lines, those in the rest of the project only by name and line. *_overlay* holds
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
    if stopped():
        return ToolResult.error("The search was stopped.")
    if not search.found and before and f".{name}".lower() in uses.GRAMMARS:
        return ToolResult.error(f"{_shown(symbol)} looks like a file. Ask for a function, method or class in it, or grep for {before}.")
    return search.answer()


def _names(root: Path, files: Iterable[Path]) -> list[str]:
    return [file.relative_to(root).as_posix() for file in files]


def _some(names: list[str], most: int = 5) -> str:
    """The first of *names* for an answer, and how many more there are."""
    return ", ".join(map(_shown, names[:most])) + (f" and {len(names) - most} more" if len(names) > most else "")


class _Search:
    """One search for *name*, wanted as ``before.name``."""

    def __init__(self, name: str, before: str):
        self.name, self.before = name, before
        self.found: list[tuple[str, uses.Use]] = []
        self.searched = self.left = self.localm = 0
        self.look = _Found(Path(), 0, lambda: False)       # how the files were looked for
        self.part = ""                         # the file or folder whose places are listed with their lines
        self.endings: set[str] = set()         # of the files searched
        self.scripts: dict[str, str] = {}      # files treated by another ending than their own -> that ending
        self.aside: list[str] = []             # hidden and ignored files that hold the name
        self.built: list[str] = []             # the same in folders such as build and dist
        self.marks: list[str] = []             # through what it may be called without its name
        self.spelled: list[str] = []           # other spellings that occur, each with a file
        self.lost: dict[str, list[str]] = {}   # why files were not searched -> those files
        self.as_text: set[str] = set()         # files with the name that were not read as code
        self.many = self.scoped = False
        self.data = False

    def run(self, root: Path, base: Path, overlay, stopped: Callable[[], bool],
            allowed: Optional[Callable[[str], bool]] = None) -> None:
        """Search the files *allowed* and those the project leaves out, until the time is over or *stopped*."""
        end = time.monotonic() + SEARCH_S

        def late() -> bool:
            return stopped() or time.monotonic() > end

        names, self.look = _files(root, base, overlay, late)
        self.part = base.relative_to(root).as_posix() if base != root else ""
        if allowed is not None:
            names, self.scoped = [name for name in names if allowed(name)], getattr(allowed, "scoped", True)
            note = getattr(allowed, "data_note", None)
            self.data = note is not None and bool(note(base))
            self.look.linked = [name for name in self.look.linked if allowed(name)]
        targets = data_guard.protected_targets()
        for at, name in enumerate(names):
            if late() or self.many:
                self.left = len(names) - at
                return
            file = root / name
            if data_guard.protected_file(file, targets=targets):
                self.localm += 1
                continue
            try:
                data = _text_of(file, lambda data, code, name=name: self._holds(name, data, code), overlay, late, self.name.isascii())
            except FileNotFoundError:
                continue
            except (OSError, ValueError) as e:
                self.lost.setdefault(_WHY.get(type(e), _UNREAD), []).append(name)
                continue
            self.searched += 1
            self.endings.add(self._ending(name))
            if data is not None:
                self._sort(name, data, late)
        output = [name for name in self.look.passed if name.rpartition("/")[2] in _SKIP_DIRS and (root / name).is_dir()]
        known, rx = set(names), rf"(?<![\w$]){re.escape(self.name)}(?!\w)"
        for left_out, found in (([n for n in self.look.passed if n not in output], self.aside), (output, self.built)):
            aside = (file for file in _set_aside(root, left_out, time.monotonic() + _ASIDE_S, late)
                     if (rel := file.relative_to(root).as_posix()) not in known and (allowed is None or allowed(rel)))
            try:
                found += _names(root, _holding(aside, rx, overlay, late, self.name))
            except TimeoutError:
                found.append("not all were looked into")
        try:
            self._ways(root, names, overlay, late)
        except TimeoutError:
            self.lost.setdefault(_SLOW, []).append(f"the files, for other ways to {self.name}")

    def _ending(self, name: str) -> str:
        return self.scripts.get(name) or os.path.splitext(name)[1].lower()

    def _holds(self, name: str, data: bytes, code: str) -> bool:
        """Whether *data*, the start or a further piece of the file *name*, may use the name. Keeps by which ending the file is treated."""
        if name not in self.scripts and (ending := languages.ending_of(name, data[:1000].decode(code, "replace"))) != self._ending(name):
            self.scripts[name] = ending
        word, alike = uses.needle(self.name, self._ending(name))
        return word.encode(code).lower() in data.lower() if alike else word.encode(code) in data

    def _ways(self, root: Path, names: list[str], overlay, late: Callable[[], bool]) -> None:
        """Look in *names* for other spellings and, without a use, for what may call it. May raise TimeoutError."""
        files, declared = [root / name for name in names], self._of(uses.DECLARED)
        words = {(self._ending(file), use.word) for file, use in declared}
        ways = {way for ending, word in words or {(ending, None) for ending in self.endings}
                for way in uses.other_spellings(self.name, ending, word)}
        for shown, rx, ending in sorted(ways):
            held = _holding((file for name, file in zip(names, files, strict=True) if ending in ("", self._ending(name))), rx, overlay, late)
            self.spelled += [f"{shown} in {name}" for name in _names(root, held[:1])]
        said = {word for _ending, word in words} | {use.word for _file, use in self._of(uses.OTHER)} & {"default export"}
        if self._of(uses.CALLED, uses.OTHER, uses.TEXT, uses.UNREAD):
            said &= {"default export"}
        elif _holding(sorted({root / file for file, _use in declared}), _BUILT, overlay, late) or _holding(
                sorted({root / file for file, _use in declared if self._ending(file) == ".rb"}), _BUILT_RUBY, overlay, late):
            said.add("a name that its file puts together at run time")
        self.marks = sorted(said - {"", uses.NO_BODY, uses.VALUE})

    def _sort(self, name: str, data: bytes, late: Callable[[], bool]) -> None:
        """Sort the places in the file *name*; as text only when reading it as code takes
        too long. Never raises for the time."""
        ending = self._ending(name)
        for seconds, as_code in ((_PARSE_S, True), (_TEXT_S, False)):
            try:
                places, code = uses.find(data, ending, self.name, late, seconds, as_code)
                break
            except TimeoutError:
                continue
        else:
            self.lost.setdefault(_SLOW, []).append(name)
            return
        if places and not code:
            self.as_text.add(name)
        room = _MAX_KEPT - len(self.found)
        self.many = len(places) > room
        self.found += [(name, use) for use in places[:room]]

    def _of(self, *kinds: str) -> list[tuple[str, uses.Use]]:
        return [(file, use) for file, use in self.found if use.kind in kinds]

    def _missing(self) -> str:
        """What was meant to be searched and was not, "" when nothing is missing."""
        parts = []
        if self.many:
            parts.append(f"there are more than {_MAX_KEPT} places, the rest was not counted")
        if self.left:
            parts.append(f"{self.left} file(s) were left" + ("" if self.many else " when the time was over"))
        if self.look.capped or self.look.unopened:
            parts.append("the look for files was cut short")
        parts += [f"{why}: {_some(files)}" for why, files in self.lost.items() if why != _BINARY]
        return "; ".join(parts)

    def _things(self) -> list[str]:
        """What has this name: each owner, and the file as well when one has it with a body in several."""
        files: dict[str, set[str]] = {}
        for file, use in self._of(uses.DECLARED):
            owner = ".".join(filter(None, (use.where.replace("::", "."), use.before)))
            if owner.rpartition(".")[2].lstrip("~") != self.name:                        # no constructor
                files.setdefault(owner, set()).update({file} if use.word != uses.NO_BODY else ())
        longer = {owner.split(".", at)[-1]: owner for owner in files for at in range(1, owner.count(".") + 1)}
        for owner in sorted(files, key=len):
            if owner and owner in longer:
                files[longer[owner]] |= files.pop(owner)
        return [f"{owner or 'outside of a class'}{' in ' + file if len(where) > 1 else ''}"
                for owner, where in sorted(files.items()) for file in (sorted(where) if len(where) > 1 else [""])]

    def _more(self, used: bool) -> str:
        """What the search did when it found no use, and what it saw that may hold more."""
        doubts = [
            self._missing() and "the search is not complete",
            self.marks and f"it may be called through {_some(self.marks)}",
            not used and _BY_NAME.fullmatch(self.name) and "tests and the start of a program are called by such a name",
            "" if self.searched else "no file was searched, use grep",
            self.scoped and "only the files of this session's scope were searched",
            self.data and "LocaLM's data folder was not searched",
            self.look.linked and f"link(s) not followed: {_some(self.look.linked)}",
            _BINARY in self.lost and f"{_BINARY}: {_some(self.lost[_BINARY])}",
            self.aside and f"hidden or ignored files hold the name: {_some(self.aside)}",
            self.spelled and f"it is also written {_some(self.spelled)}, ask for these too"]
        said = "; ".join(doubt for doubt in doubts if doubt)
        done = (("Besides its declaration, the name" if self._of(uses.DECLARED) else "The name") + " stands "
                + ("only in comments" if self._of(uses.COMMENT) else "nowhere") + f" in the {self.searched} files searched.")
        return " ".join(([] if used else [done]) + ([f"There may be uses that are not listed: {said}."] if said else []))

    def answer(self) -> ToolResult:
        """The result for the model, within its room. When not every place fits, each group
        says how many more there are and how read_output shows all."""
        things = self._things()
        text = whole = self._text(_MAX_KEPT, things)
        room = _read_budget()
        if len(whole) > room:
            kept, most = spill(whole), _MAX_LISTED
            while len(text) > room and most > 2:
                most = most * 4 // 5
                text = self._text(most, things, kept)
        result = ToolResult(ok=True, output=text[:room], truncated=text != whole or bool(self._missing()),
                            summary=f"{len(self._of(uses.CALLED, uses.OTHER, uses.TEXT, uses.UNREAD))} use(s) of '{self.name}'",
                            outcome="" if self.found else NOTHING)
        return result.noted("", "search not complete", because("search_cut")) if self._missing() else result

    def _text(self, most: int, things: list[str], kept: Optional[str] = None) -> str:
        """The answer with at most *most* places of each group; *kept* is where all are."""
        declared, called = self._of(uses.DECLARED), self._of(uses.CALLED)
        other, text, comment = self._of(uses.OTHER), self._of(uses.TEXT, uses.UNREAD), self._of(uses.COMMENT)
        counts = [f"{len(group)} {what}" for group, what in (
            (called, "call(s)"), (other, "other use(s)"), (declared, "declaration(s)"),
            (text, "in text or in code that could not be read"), (comment, "in comments")) if group]
        out = [f"`{_shown(self.name)}`: {', '.join(counts) or 'not found'} in {self.searched} files searched."]
        if self._missing():
            out.append(f"NOT COMPLETE: {self._missing()}.")
        if len(things) > 1:
            out.append(f"Several things have this name ({_some(things)}). Which one a call means is not known here: "
                       "look at what stands before the name.")
        if more := self._more(bool(called + other + text)):
            out.append(more)
        near = {file for file, _use in self.found if f"{file}/".startswith(f"{self.part}/" if self.part else "")}
        if away := [f"{file}:{use.line} ({use.kind})" for file, use in self.found if file not in near]:
            out.append(f"{len(away)} more place(s) with this name outside of {_shown(self.part)}: {_some(away, 30)}. "
                       "Leave out `path` to see their lines.")
        called, other, text, declared, comment = (
            [place for place in group if place[0] in near] for group in (called, other, text, declared, comment))
        if len(self.found) > _MAX_LISTED:
            out += self._summed(called)
        if kept:
            out.append(f'Not every place fits here. All of them: read_output(id="{kept}", offset=N, limit=N), '
                       f'or only some: read_output(id="{kept}", pattern="..."), or ask with `path`.')
        first = [c for c in called if self.before and c[1].before.lower() == self.before.lower()]
        rest = [c for c in called if c[1].before.lower() != self.before.lower()] if first else called
        for title, places in ((f"Called as {_shown(self.before)} ... {_shown(self.name)}", first),
                              ("Called otherwise" if first else "Called", rest), ("Other uses in the code, they break too when the name changes", other),
                              ("In text or in code that could not be read, may be a use", text), ("Declared", declared)):
            out += self._listed(title, places, most)
        if comment:
            out.append("In comments: " + _some([f"{file}:{use.line}" for file, use in comment], 30))
        if self.as_text:
            out.append(f"Read as text, not as code: {_some(sorted(self.as_text), 8)}")
        if self.built:
            out.append(f"Left out, but they hold the name: {_some(self.built)}")
        if self.localm:
            out.append(f"{self.localm} file(s) with localm's own keys or settings were not searched.")
        return "\n".join([*out, _FIXED])

    @staticmethod
    def _listed(title: str, places: list[tuple[str, uses.Use]], most: int) -> list[str]:
        """The lines of one group with at most *most* of its *places*, none for an empty one."""
        lines = []
        for file, use in places[:most]:
            about = (f" in {use.where}" if use.where else "") + (f" [{use.word}]" if use.word else "")
            lines.append(f"  {_shown(file)}:{use.line}{_shown(about)}: {_shown(use.line_text)}")
        if len(places) > most:
            lines.append(f"  ... and {len(places) - most} more")
        return [f"{title}:", *lines] if lines else []

    def _summed(self, called: list[tuple[str, uses.Use]]) -> list[str]:
        """The calls by what stands before the name, and all places by folder."""
        owners = Counter(use.before or "nothing" for _file, use in called).most_common(12)
        folders = Counter(file.rpartition("/")[0] or "." for file, _use in self.found).most_common(12)
        return [f"{title}: " + ", ".join(f"{_shown(of)} {n}" for of, n in counted)
                for title, counted in (("Before the name in calls", owners), ("By folder", folders)) if counted]
