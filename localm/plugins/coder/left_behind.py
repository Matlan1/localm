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
_NAMESPACE = re.compile(rb"^\s*namespace\s+(?:[\w\\]*\\)?(\w+)", re.M)
_IMPORTS = re.compile(r"\b(?:import|from|use|using|include|require\w*)\b")


class Spot(NamedTuple):
    """One place: the file, its line, the text there and whether it NAMES the removed thing or MAY mean it."""
    path: str
    line: int
    text: str
    means: str


@dataclass
class Gone:
    """The *name* the file *path* no longer declares, the class it belonged to (*owner*), what others call that by
    (*labels*), the names the file declares since (*new*), the *spots* that still mean it, where another thing with the name is declared (*others*, in *classes*) and how many
    more files have the word (*more*). *cut*: not every file was looked at."""
    name: str
    path: str
    owner: str
    labels: frozenset[str]
    new: tuple[str, ...] = ()
    spots: list[Spot] = field(default_factory=list)
    others: list[str] = field(default_factory=list)
    classes: frozenset[str] = frozenset()
    more: int = 0
    cut: bool = False


def _plain(word: str) -> str:
    return word.strip("_$").lower()


def gone(path: str, before: str, after: str, late: Callable[[], bool]) -> list[Gone]:
    """The names *path* declared with the text *before* and declares less often with *after*, without those it
    imports now. None for a file that cannot be read as code, or worse than before."""
    ending, data, new = Path(path).suffix.lower(), before.encode("utf-8", "replace"), after.encode("utf-8", "replace")
    had = uses.declared(data, ending, late, _READ_S)
    now = uses.declared(new, ending, late, _READ_S) if had else None
    if not had or now is None or now[1] > had[1]:
        return []
    left = Counter(name for _owner, name in had[0].elements())
    left.subtract(name for _owner, name in now[0].elements())
    found: dict[str, Gone] = {}
    for owner, name in had[0] - now[0]:
        if left[name] > 0 and len(name) > 2 and name != owner and not name.startswith("__") and not any(
                use.word == "import" for use in uses.find(new, ending, name, late, _READ_S)[0]):
            near = {owner} if owner else {Path(path).stem, *(m.decode() for m in _NAMESPACE.findall(data)),
                                          *([Path(path).parent.name] if ending == ".go" else [])}
            fresh = sorted({n for o, n in now[0] - had[0] if o == owner})
            found.setdefault(name, Gone(name, path, owner, frozenset(map(_plain, near)), tuple(fresh[:3])))
    return list(found.values())


def _names_one(data: bytes, ending: str, labels: Iterable[str], late: Callable[[], bool]) -> bool:
    """Whether the file text *data* has one of *labels* outside of comments."""
    rx = rb"(?<![A-Za-z0-9])(?:" + b"|".join(re.escape(label.encode()) for label in labels) + rb")(?![A-Za-z0-9])"
    words = {m.group() for m in re.finditer(rb"\w*" + rx + rb"\w*", data, re.I)}
    return any(use.kind != uses.COMMENT for word in sorted(words)[:4]
               for use in uses.find(data, ending, word.decode("utf-8", "replace"), late, _READ_S)[0])


def _means(one: Gone, use: uses.Use, others: set[str], own: bool, alias: bool) -> str:
    """What the place *use* has to do with *one*; "" when it is something else. *others* are the classes that
    declare the name too, *own* says whether the file declares or imports another thing with the name, *alias*
    whether what stands before it is another word for a label there."""
    before, where = _plain(use.before), {_plain(part) for part in use.where.split(".")}
    if before in one.labels or alias or use.word == "import" and any(label in use.line_text.lower() for label in one.labels):
        return NAMES
    if before in others or before in _SELF and (own or where & others - one.labels):
        return ""
    if use.kind == uses.TEXT or not one.owner and before not in _SELF:
        return ""
    if one.owner and before in _SELF and where & one.labels:
        return NAMES
    return MAY if before or use.kind == uses.CALLED or not one.owner else ""


def look(found: list[Gone], files: Iterable[tuple[str, Callable[..., Optional[bytes]]]], late: Callable[[], bool]) -> None:
    """Fill in where each of *found* is still meant in *files*: names with a function that gives a file's text when it
    holds what it is asked for. Looked at closely are only the files that also hold a label."""
    kept: dict[str, list[tuple[str, uses.Use, bool, bool]]] = {one.name: [] for one in found}
    others: dict[str, dict[str, set[str]]] = {one.name: {} for one in found}        # name -> file -> classes there
    words = [(one, one.name.lower().encode()) for one in found]
    for path, read in files:
        ending = Path(path).suffix.lower()
        if late():
            for one in found:
                one.cut = True
            break
        if ".min." in path or _SKIP_DIRS & set(path.split("/")[:-1]):
            continue
        try:
            data = read(lambda data, code: code == "utf-8" and any(word in data.lower() for _one, word in words))
        except (OSError, ValueError):
            continue
        small = data.lower() if data else b""
        here = [one for one, word in words if word in small and uses.pattern(one.name, ending).search(data or b"")]
        near = {one.name for one in here if any(label.encode() in small for label in one.labels)}
        there = uses.declared(data, ending, late, _READ_S) if data and (near or any(one.more < _OTHERS for one in here)) else None
        for one in here:
            classes = {_plain(owner) for owner, name in (there[0] if there else ()) if name == one.name} - one.labels
            if classes - ({""} if path == one.path or not one.owner and _plain(Path(path).stem) in one.labels else set()):
                others[one.name][path] = classes
            try:
                if one.name in near and _names_one(data or b"", ending, one.labels, late):
                    places = [use for use in uses.find(data or b"", ending, one.name, late, _READ_S)[0] if use.kind != uses.COMMENT]
                    own = "" in classes or any(use.word == "import" and _IMPORTS.search(use.line_text) and not any(
                        label in use.line_text.lower() for label in one.labels) for use in places)
                    said = [line.lower() for line in (data or b"").decode("utf-8", "replace").splitlines() if _IMPORTS.search(line)]
                    kept[one.name] += [(path, use, own, bool(use.before) and any(
                        label in line and re.search(rf"\bas\s+{re.escape(use.before.lower())}\b", line) for line in said for label in one.labels))
                        for use in places]
                else:
                    one.more += 1
            except TimeoutError:
                one.cut = True
    for one in found:
        one.classes |= {name for there in others[one.name].values() for name in there} - {""}
        spots: dict[tuple[str, int], Spot] = {}
        for path, use, own, alias in kept[one.name]:
            if use.kind == uses.DECLARED and _plain(use.before or use.where.rpartition(".")[2]) not in one.labels:
                continue
            if means := _means(one, use, set(one.classes), own, alias):
                spot = spots.setdefault((path, use.line), Spot(path, use.line, use.line_text, means))
                spots[path, use.line] = spot._replace(means=NAMES if NAMES in (means, spot.means) else MAY)
        one.others, one.spots = sorted(others[one.name]), list(spots.values())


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
        self.kept: dict[tuple[str, frozenset[str]], Gone] = {}

    def after(self, root: Path, changes: list[tuple[str, str, str]], allowed: Optional[Callable[[str], bool]],
              stopped: Callable[[], bool]) -> str:
        """What to say after an edit that made *changes* (file, text before, text now) below *root*; "" for nothing.
        Places *allowed* says no to are only counted. Takes at most ``_LOOK_S`` seconds."""
        from .tools.references import _files, _text_of
        end, targets = time.monotonic() + _LOOK_S, data_guard.protected_targets()

        def late() -> bool:
            return stopped() or time.monotonic() > end

        def of(names: Iterable[str]) -> Iterable[tuple[str, Callable[..., Optional[bytes]]]]:
            for name in names:
                file = root / name
                if file.is_file() and not data_guard.protected_file(file, targets=targets):
                    yield name, lambda holds, file=file: _text_of(file, holds, None, late)

        went: dict[tuple[str, frozenset[str]], Gone] = {}
        for path, before, now in changes:
            went.update({(one.name, one.labels): one for one in gone(path, before, now, late)})
            there = uses.declared(now.encode("utf-8", "replace"), Path(path).suffix.lower(), late, _READ_S) if self.kept else None
            for key in [key for key, one in self.kept.items() if there and there[0][one.owner, one.name] and one.path == path]:
                del self.kept[key]                     # declared there again
        if went:
            look(list(went.values()), of(_files(root, root, None, late)[0]), late)
        said = [self._first(one, allowed) for one in went.values()]
        touched = {path for path, _before, _now in changes}
        for key, one in self.kept.items():
            if key in went or not one.spots or not touched & {spot.path for spot in one.spots}:
                continue
            fresh = replace(one, spots=[], others=[])
            look([fresh], of(sorted({spot.path for spot in one.spots} | touched)), late)
            if len(fresh.spots) != len(one.spots) and not fresh.cut:
                one.spots = fresh.spots
                said.append(f"`{one.name}`: {self._where(one, allowed)}" if one.spots else f"`{one.name}`: none left.")
        self.kept.update(went)
        said = [line for line in said if line]
        return "[left behind] " + "\n".join(said) if said else ""

    @staticmethod
    def _where(one: Gone, allowed: Optional[Callable[[str], bool]]) -> str:
        seen = [spot for spot in one.spots if allowed is None or allowed(spot.path)]
        parts = [f"{says}: {_at(spots)}" for means, says in ((NAMES, "still named at"), (MAY, "may be meant at"))
                 if (spots := [spot for spot in seen if spot.means == means])]
        if len(seen) < len(one.spots):
            parts.append(f"{len(one.spots) - len(seen)} more outside of this session's scope")
        return "; ".join(parts) + "."

    def _first(self, one: Gone, allowed: Optional[Callable[[str], bool]]) -> str:
        """The first words about *one*, "" when no place is left that means it."""
        if not one.spots:
            return ""
        new = f" (new there: {', '.join(f'`{name}`' for name in one.new)})" if one.new else ""
        return (f"`{one.name}` is no longer declared in {one.path}{new}, but {self._where(one, allowed)}"
                + " Change those that mean the removed one."
                + (f" Something else is called `{one.name}` too, in {', '.join(one.others[:3])}: leave that as it is." if one.others else "")
                + (" Not every file was looked at." if one.cut else ""))

    def places(self, means: str, allowed: Optional[Callable[[str], bool]]) -> list[Spot]:
        """The places left that *means* fits, as they were after the last edit."""
        return [spot for one in self.kept.values() for spot in one.spots
                if spot.means == means and (allowed is None or allowed(spot.path))]
