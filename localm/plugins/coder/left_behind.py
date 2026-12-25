# SPDX-License-Identifier: AGPL-3.0-or-later
"""Names an edit took away, and where the project still means them. ``uses`` sorts each
place; here it is told apart whether it means what was removed or something else."""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, NamedTuple, Optional

from . import data_guard, uses
from .indexer import _SKIP_DIRS

_LOOK_S = 5.0           # seconds for one look through the project
_READ_S = 2.0           # and for one file
_SHOWN = 12             # places named after an edit
_OTHERS = 40            # files without a label that are looked at for another thing with the name
NAMES, MAY = "names the removed one", "may mean the removed one"
_SELF = frozenset({"", "this", "self", "cls", "static", "super", "base", "parent"})
_NAMESPACE = re.compile(rb"^\s*(?:namespace|package)\s+(?:[\w.\\:]*[.\\:])?(\w+)", re.M)
_IMPORTS = re.compile(r"\b(?:import|from|use|using|include|require\w*)\b")
_WORDS = re.compile(r"[a-z0-9][A-Z]|[A-Za-z0-9]_[A-Za-z0-9]")        # in a name of two or more words
_PROSE = re.compile(r"\.(?:md|markdown|txt|rst|adoc|log|csv|lock)$")
_TEST = re.compile(r"test|(?<![a-z])tests?$|Tests?$", re.I)
_HEADED = ("c", "cpp")                                               # a function has a head and a body there


class Spot(NamedTuple):
    """One place: the file, its line, the text there, the name, and whether it NAMES the removed thing or MAY mean it."""
    path: str
    line: int
    text: str
    name: str
    means: str


@dataclass
class Gone:
    """The *name* the file *path* no longer declares (*head*: only announced there), the class it belonged to (*owner*),
    what others call that or its place by (*labels*), the names the file declares since (*new*), the *spots* that still
    mean it, the files that declare the same now (*homes*) or another thing with the name (*others*, in *classes*), and
    how many more files have the word (*more*). *cut*: not every file was looked at."""
    name: str
    path: str
    owner: str
    head: bool
    labels: frozenset[str]
    new: tuple[str, ...] = ()
    spots: list[Spot] = field(default_factory=list)
    homes: list[str] = field(default_factory=list)
    others: list[str] = field(default_factory=list)
    classes: frozenset[str] = frozenset()
    more: int = 0
    cut: bool = False


Declared = Counter[tuple[str, str, bool]]
Files = Iterable[tuple[str, Callable[..., Optional[bytes]]]]


def _plain(word: str) -> str:
    return word.strip("_$").lower()


def _place(path: str, data: bytes) -> frozenset[str]:
    """What others call the place of a thing outside of a class by: its namespace or package, else its file."""
    return frozenset(_plain(m.decode()) for m in _NAMESPACE.findall(data)) or frozenset({_plain(Path(path).stem)})


def gone(path: str, before: str, after: str, late: Callable[[], bool]) -> tuple[list[Gone], Declared]:
    """The names *path* declared with the text *before* and declares less often with *after*, without those it
    imports now, and what it declares since. Nothing for a file that cannot be read as code, or worse than before."""
    ending, data, new = Path(path).suffix.lower(), before.encode("utf-8", "replace"), after.encode("utf-8", "replace")
    now = uses.declared(new, ending, late, _READ_S)
    had = uses.declared(data, ending, late, _READ_S)
    if had is None or now is None or now[1] > had[1]:
        return [], Counter()
    left = Counter(name for _owner, name, _head in had[0].elements())
    left.subtract(name for _owner, name, _head in now[0].elements())
    came, found = now[0] - had[0], {}
    for owner, name, head in had[0] - now[0]:
        if left[name] > 0 and name != owner and not name.startswith("__") and not (
                _TEST.match(name) and _TEST.search(Path(path).stem)) and not any(
                use.word == "import" for use in uses.find(new, ending, name, late, _READ_S)[0]):
            fresh = sorted({other for around, other, _head in came if around == owner})
            found.setdefault(name, Gone(name, path, owner, head, frozenset({_plain(owner)}) if owner else _place(path, data),
                                        tuple(fresh[:3])))
    return list(found.values()), came


def _names_one(data: bytes, ending: str, labels: Iterable[str], late: Callable[[], bool]) -> bool:
    """Whether the file text *data* has one of *labels* outside of comments."""
    rx = rb"(?<![A-Za-z0-9])(?:" + b"|".join(re.escape(label.encode()) for label in labels) + rb")(?![A-Za-z0-9])"
    words = {m.group() for m in re.finditer(rb"\w*" + rx + rb"\w*", data, re.I)}
    return any(use.kind != uses.COMMENT for word in sorted(words)[:4]
               for use in uses.find(data, ending, word.decode("utf-8", "replace"), late, _READ_S)[0])


class _Here(NamedTuple):
    """What a file says about the name in it: whether it holds a label (*near*), declares or imports another
    thing with the name (*own*), was read as *code*, and its *imports*."""
    near: bool
    own: bool
    code: bool
    imports: list[str]


def _means(one: Gone, use: uses.Use, path: str, here: _Here) -> str:
    """What the place *use* has to do with *one*; "" when it is something else."""
    before, where = _plain(use.before), {_plain(part) for part in use.where.split(".")}
    line = use.line_text.lower()
    if before in one.labels or use.word == "import" and any(label in line for label in one.labels) or before and any(
            label in said and re.search(rf"\bas\s+{re.escape(use.before.lower())}\b", said) for said in here.imports for label in one.labels):
        return NAMES
    if before in one.classes or before in _SELF and (here.own or where & one.classes - one.labels):
        return ""
    if use.kind != uses.TEXT and before in _SELF and (where & one.labels if one.owner else path == one.path):
        return NAMES
    if not one.others and _WORDS.search(one.name.strip("_")) and (          # nothing else has this name
            use.kind == uses.CALLED or before or use.word in ("import", "base", "attribute", *(["type"] if one.name[0].isupper() else []))
            if use.kind != uses.TEXT else not here.code and not _PROSE.search(path)):
        return MAY
    if not here.near or use.kind == uses.TEXT or not one.owner and before not in _SELF:
        return ""
    return MAY if before or use.kind == uses.CALLED or not one.owner else ""


def look(found: list[Gone], files: Files, came: set[tuple[str, str]], late: Callable[[], bool]) -> None:
    """Fill in where each of *found* is still meant in *files*: names with a function that gives a file's text when it
    holds what it is asked for. *came* are the names, with their file, that the task has declared outside of a class."""
    kept: dict[str, list[tuple[str, uses.Use, _Here, set[str]]]] = {one.name: [] for one in found}
    places: dict[str, frozenset[str]] = {}
    words = [(one, one.name.lower().encode()) for one in found if len(one.name) > 2]        # no look for a shorter one
    for path, read in files:
        ending = Path(path).suffix.lower()
        if late():
            for one in found:
                one.cut = True
            break
        if ".min." in path or _SKIP_DIRS & set(path.split("/")[:-1]):
            continue
        try:
            data = read(lambda data, code: code == "utf-8" and any(word in data.lower() for _one, word in words)) or b""
        except (OSError, ValueError):
            continue
        small = data.lower()
        here = [one for one, word in words if word in small and uses.pattern(one.name, ending).search(data)]
        close = [one for one in here if any(label.encode() in small for label in one.labels)]
        there = uses.declared(data, ending, late, _READ_S) if close or any(one.more < _OTHERS for one in here) else None
        for one in here:
            owners = {(owner, head) for owner, name, head in (there[0] if there else ()) if name == one.name}
            heirs = {_plain(owner) for owner, bases in (there[2] if there else {}).items()
                     if one.owner and _plain(one.owner) in map(_plain, bases)}
            same = {head for owner, head in owners if _plain(owner) == _plain(one.owner)}
            headed = uses.GRAMMARS.get(ending, ("",))[0] in _HEADED and bool(same) and one.head not in same
            if one.head in same and (one.owner or path == one.path or (one.name, path) in came):
                one.homes.append(path)
                places[path] = _place(path, data)
            elif {_plain(owner) for owner, _head in owners} - heirs and not headed:
                one.others.append(path)
                one.classes |= {_plain(owner) for owner, _head in owners} - {"", *heirs}
            try:
                near = one in close and _names_one(data, ending, one.labels, late)
                if not near and not _WORDS.search(one.name.strip("_")):
                    one.more += 1
                    continue
                found_here, code = uses.find(data, ending, one.name, late, _READ_S)
            except TimeoutError:
                one.cut = True
                continue
            own = ("", one.head) in owners and not headed or any(use.word == "import" and _IMPORTS.search(use.line_text) and not any(
                label in use.line_text.lower() for label in one.labels) for use in found_here)
            imports = [line.lower() for line in data.decode("utf-8", "replace").splitlines() if _IMPORTS.search(line)] if near else []
            kept[one.name] += [(path, use, _Here(near, own, code, imports), {_plain(one.owner)} if headed else heirs)
                               for use in found_here if use.kind != uses.COMMENT]
    for one in found:
        spots: dict[tuple[str, int], Spot] = {}
        for path, use, about, kin in kept[one.name]:
            if use.kind == uses.DECLARED:              # the head of a removed body, or a class that extends the one
                owner = _plain(use.before or use.where.rpartition(".")[2])
                means = "" if owner not in kin else NAMES if owner == _plain(one.owner) else MAY
            else:
                means = _means(one, use, path, about)
            if means:
                spot = spots.setdefault((path, use.line), Spot(path, use.line, use.line_text, one.name, means))
                spots[path, use.line] = spot._replace(means=NAMES if NAMES in (means, spot.means) else MAY)
        one.spots = list(spots.values())
        one.more += len({path for path, *_rest in kept[one.name]} - {path for path, _line in spots} - {*one.others, *one.homes})
        if one.homes:                                   # it moved: only its old place can be wrong now
            old = one.labels - frozenset().union(*(places[path] for path in one.homes))
            one.spots = [spot for spot in one.spots if old and not one.owner and spot.means == NAMES]


def _at(spots: list[Spot]) -> str:
    """*spots* in short: ``a.cs:6, b.cs:7,11 and 3 more``."""
    lines: dict[str, list[str]] = {}
    for spot in spots[:_SHOWN]:
        lines.setdefault(spot.path, []).append(str(spot.line))
    return ", ".join(f"{path}:{','.join(at)}" for path, at in lines.items()) + (
        f" and {len(spots) - _SHOWN} more" if len(spots) > _SHOWN else "")


class LeftBehind:
    """The names that went in one task, and what was said about them."""

    def __init__(self) -> None:
        self.kept: dict[tuple[str, str], Gone] = {}
        self.came: set[tuple[str, str]] = set()

    def after(self, root: Path, changes: list[tuple[str, str, str]], allowed: Optional[Callable[[str], bool]],
              stopped: Callable[[], bool]) -> str:
        """What to say after an edit that made *changes* (file, text before, text now) below *root*; "" for nothing.
        Places *allowed* says no to are only counted. Takes at most ``_LOOK_S`` seconds."""
        from .tools.references import _files, _text_of
        end, targets = time.monotonic() + _LOOK_S, data_guard.protected_targets()

        def late() -> bool:
            return stopped() or time.monotonic() > end

        def of(names: Iterable[str]) -> Files:
            for name in names:
                file = root / name
                if file.is_file() and not data_guard.protected_file(file, targets=targets):
                    yield name, lambda holds, file=file: _text_of(file, holds, None, late)

        went: dict[tuple[str, str], Gone] = {}
        back: set[tuple[str, str]] = set()
        for path, before, now in changes:
            lost, came = gone(path, before, now, late)
            went.update({(one.owner, one.name): one for one in lost})
            back |= {(owner, name) for owner, name, _head in came}
            self.came |= {(name, path) for owner, name, _head in came if not owner}
        if went:
            look(list(went.values()), of(_files(root, root, None, late)[0]), self.came, late)
        said = [self._first(one, allowed) for one in went.values()]
        touched = {path for path, _before, _now in changes}
        for key, one in self.kept.items():
            if key in went or not one.spots or not (key in back or touched & {spot.path for spot in one.spots}):
                continue
            fresh = replace(one, spots=[], homes=[], others=[])
            look([fresh], of(sorted({spot.path for spot in one.spots} | touched)), self.came, late)
            if len(fresh.spots) != len(one.spots) and not fresh.cut:
                one.spots = fresh.spots
                if not any(new.name == one.name and new.spots for new in went.values()):
                    said.append(f"`{one.name}`: {self._where(one, allowed)}" if one.spots else f"`{one.name}`: none left.")
        self.kept.update(went)
        lines = [line for line in dict.fromkeys(said) if line]
        return "[left behind] " + "\n".join(lines) if lines else ""

    @staticmethod
    def _where(one: Gone, allowed: Optional[Callable[[str], bool]]) -> str:
        seen = [spot for spot in one.spots if allowed is None or allowed(spot.path)]
        parts = [f"{says}: {_at(spots)}" for means, says in ((NAMES, "still named at"), (MAY, "may be meant at"))
                 if (spots := [spot for spot in seen if spot.means == means])]
        if len(seen) < len(one.spots):
            parts.append(f"{len(one.spots) - len(seen)} more outside of this session's scope")
        return "; ".join(parts) + "."

    def _first(self, one: Gone, allowed: Optional[Callable[[str], bool]]) -> str:
        """The first words about *one*; "" when it has moved or another name came for it, and no place is left."""
        if len(one.name) < 3:
            return "" if one.new else f"`{one.name}` is no longer in {one.path}."
        if not one.spots and one.cut:
            return f"`{one.name}` is no longer in {one.path}. Not every file was looked at, so it may still be used."
        if not one.spots:
            word = f", but {one.more} more file(s) have the word" if one.more else ""
            return "" if one.homes or one.new else f"`{one.name}` is no longer in {one.path}; nothing in the project uses it{word}."
        if one.homes:
            return f"`{one.name}` moved from {one.path} to {', '.join(one.homes[:3])}, but its old place is {self._where(one, allowed)}"
        new = f" (new there: {', '.join(f'`{name}`' for name in one.new)})" if one.new else ""
        return (f"`{one.name}` is no longer declared in {one.path}{new}, but {self._where(one, allowed)}"
                + " Change those that mean the removed one."
                + (f" Something else is called `{one.name}` too, in {', '.join(one.others[:3])}: leave that as it is." if one.others else "")
                + (" Not every file was looked at." if one.cut else ""))

    def places(self, root: Path, means: str, allowed: Optional[Callable[[str], bool]]) -> list[Spot]:
        """The places below *root* that *means* fits and *allowed* lets see, each once and only while its line is there."""
        found = dict.fromkeys(spot for one in self.kept.values() for spot in one.spots
                              if spot.means == means and (allowed is None or allowed(spot.path)))
        return [spot for spot in found if (root / spot.path).is_file() and spot.text.removeprefix("... ").removesuffix(" ...")
                in (root / spot.path).read_text(encoding="utf-8", errors="replace")]
