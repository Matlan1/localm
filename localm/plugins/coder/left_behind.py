# SPDX-License-Identifier: AGPL-3.0-or-later
"""Names an edit took away, and where the project still means them. ``uses`` sorts each
place; here it is told apart whether it means what was removed or something else."""

from __future__ import annotations

import posixpath
import re
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Iterator, NamedTuple, Optional

from . import data_guard, uses
from .indexer import _SKIP_DIRS

_LOOK_S = 5.0           # seconds for one look through the project
_READ_S = 2.0           # and for one file
_SHOWN = 12             # places named after an edit
_NAMED = 8              # names spoken of after an edit
_LOOKED = 60            # names looked for after an edit
_OTHERS = 40            # files without a label that are looked at for another thing with the name
NAMES, MAY = "names the removed one", "may mean the removed one"
_SELF = frozenset({"", "this", "self", "cls", "static"})
_ABOVE = frozenset({"super", "base", "parent"})
_NAMESPACE = re.compile(rb"^\s*(?:namespace|package)\s+(?:[\w.\\:]*[.\\:])?(\w+)", re.M)
_WORDS = re.compile(r"[a-z0-9][A-Z]|[A-Za-z0-9]_[A-Za-z0-9]")        # in a name of two or more words
_PROSE = re.compile(r"\.(?:md|markdown|txt|rst|adoc|log|csv|lock)$")
_TEST = re.compile(r"test|(?<![a-z])tests?$|Tests?$", re.I)
_EVERY = frozenset("toString equals hashCode clone ToString Equals GetHashCode Clone to_s inspect description".split())  # in every object
_HEADED = frozenset({"c", "cpp"})                                    # a function has a head and a body there
_MODULES = frozenset({"python", "javascript", "typescript", "tsx"})  # a file is reached through its import
_ONE_SPACE = frozenset({"c", "cpp", "csharp", "java", "kotlin", "scala", "php", "go", "swift"})  # one name, one thing in a namespace
_BARE = frozenset({"c", "cpp", "csharp", "java", "kotlin", "scala", "swift", "ruby"})  # a member needs no ``this`` there
_IMPORTS = {True: re.compile(r"^[ \t]*from[ \t]+(?P<of>[.\w]+)[ \t]+import[ \t]+(?P<what>\((?:[^)#]|#[^\n]*\n)*\)|[^\n#]*)|^[ \t]*import[ \t]+(?P<all>[^\n#]+)", re.M),
            False: re.compile(r"\b(?:import|export)\s+(?:type\s+)?(?P<what>[\w$*{},\s]+?)\s*from\s*['\"](?P<of>[^'\"\n]+)"
                              r"|\b(?:const|let|var)\s+(?P<all>[\w$]+|\{[^}]*\})\s*=\s*(?:await\s+)?(?:require|import)\(\s*['\"](?P<at>[^'\"\n]+)")}
# How a member is declared where the grammar shows no declaration, with its name for ``@``.
_SETS = {"python": r"\bself\.@\s*(?::[^=\n]+)?=(?!=)|^[ \t]*(?:[\w, ]*,\s*)?@\s*(?:,[\w, ]*)?=(?!=)", "ruby": r"\b(?:attr_\w+|alias(?:_method)?\b)[^\n]*?:?\b@\b|@@\s*\|?\|?=(?!=)",
         "php": r"\b(?:public|private|protected|readonly)\b[^;(){}]*\$@\b", "scala": r"\b(?:val|var)\s+@\b", "csharp": r"\brecord\b[^;{]*\b@\s*[,)]",
         "kotlin": r"\b(?:val|var)\s+@\b", **dict.fromkeys(("typescript", "tsx"), r"\b(?:const|let|var)\s*[\[{][^=]*\b@\b[^=]*[\]}]\s*=|\b(?:public|private|protected|readonly)\s+@\??\s*[:,)=]"),
         "javascript": r"\b(?:const|let|var)\s*[\[{][^=]*\b@\b[^=]*[\]}]\s*=|\bthis\.@\s*=(?!=)"}


class Spot(NamedTuple):
    """One place: the file, its line, the text there, the name, and whether it NAMES the removed thing or MAY mean it."""
    path: str
    line: int
    text: str
    name: str
    means: str


@dataclass
class Gone:
    """The *name* the file *path* no longer declares (*head*: only announced there), the class it belonged to (*owner*, with
    the classes in its head, *bases*), what others call that or its place by (*labels*), the names the file declares since
    (*new*), the *spots* that still mean it, the files that declare the same now (*homes*) or another thing with the name
    (*others*, in *classes*), and how many more files have the word (*more*). *cut*: not every file was looked at."""
    name: str
    path: str
    owner: str
    head: bool
    labels: frozenset[str]
    bases: frozenset[str] = frozenset()
    new: tuple[str, ...] = ()
    spots: list[Spot] = field(default_factory=list)
    homes: list[str] = field(default_factory=list)
    others: list[str] = field(default_factory=list)
    classes: frozenset[str] = frozenset()
    more: int = 0
    cut: bool = False
    root: str = ""                                          # the name of the project's folder
    twins: frozenset[tuple[str, ...]] = frozenset()         # other modules whose whole name is the end of its own

    @property
    def silent(self) -> bool:
        """Whether only the removal is said: a very short name, or a method that every object has."""
        return len(self.name) < 3 or self.name in _EVERY


Files = Iterable[tuple[str, Callable[..., Optional[bytes]]]]


def _plain(word: str) -> str:
    return word.strip("_$").lower()


def _key(path: str) -> str:
    return uses.GRAMMARS.get(Path(path).suffix.lower(), ("",))[0]


def _spaces(data: bytes) -> frozenset[str]:
    return frozenset(_plain(m.decode()) for m in _NAMESPACE.findall(data))


def _module(path: str) -> list[str]:
    """The parts another file imports *path* by: ``pkg/m.py`` and ``pkg/m/__init__.py`` are ``pkg.m``."""
    parts = re.sub(r"\.(?:py|[mc]?[jt]sx?|vue|d\.ts)$", "", path).split("/")
    return parts[:-1] if parts[-1] in ("__init__", "index") else parts


def _reaches(module: str, importer: str, one: Gone) -> bool:
    """Whether *module*, as the file *importer* writes it, is the file of *one*."""
    target, folder = _module(one.path), importer.split("/")[:-1]
    if module.startswith("."):
        if importer.endswith(".py"):
            up = len(module) - len(module.lstrip("."))
            return folder[:len(folder) - up + 1] + [part for part in module.strip(".").split(".") if part] == target
        return _module(posixpath.normpath("/".join([*folder, module]))) == target
    if not importer.endswith(".py") and "/" not in module:  # an installed package
        return False
    parts = [part for part in re.split(r"\." if importer.endswith(".py") else "/", re.sub(r"\.[mc]?[jt]sx?$", "", module)) if part not in ("", "@", "~")]
    return bool(parts) and [one.root, *target][-len(parts):] == parts and tuple(parts) not in one.twins


def _imported(text: str, importer: str) -> Iterator[tuple[str, dict[str, str], str]]:
    """Each module *text* imports, the names it takes from it (with what they are called there, ``*`` for all)
    and what the module itself is called ("" for nothing)."""
    python = importer.endswith(".py")
    text = text if python else re.sub(r"(?m)(?:^|(?<=[\s,{]))//[^\n]*", "", text)
    for found in _IMPORTS[python].finditer(text):
        parts = found.groupdict()
        words = re.sub(r"[(){}]|\btype\s", " ", re.sub(r"#[^\n]*", "", parts.get("what") or parts.get("all") or "")).split(",")
        pairs = [pair for word in words if (pair := re.split(r"\s+as\s+|\s*:\s*", word.strip())) and pair[0]]
        if python and parts["all"]:
            yield from ((pair[0], {}, pair[-1].split(".")[-1]) for pair in pairs)
        elif parts.get("at"):
            whole = "{" not in parts["all"]
            yield parts["at"], {} if whole else {pair[0]: pair[-1] for pair in pairs}, pairs[0][-1] if whole and pairs else ""
        else:
            named = {pair[0]: pair[-1] for pair in pairs}
            star = named.get("*", "*")
            yield parts["of"], {name: local for name, local in named.items() if name != "*" or star == "*"}, "" if star == "*" else star
            if python:
                yield from ((f"{parts['of'].rstrip('.') or ''}.{name}" if parts["of"].strip(".") else parts["of"] + name, {}, local)
                            for name, local in named.items() if name != "*")


class _Here(NamedTuple):
    """What a file says about a name: whether it holds a label (*near*), declares or imports another thing with the
    name (*own*), imports the one (*linked*), was read as *code*, and what it calls the module of the one (*called*)."""
    near: bool
    own: bool
    linked: bool
    code: bool
    called: frozenset[str]


def gone(path: str, before: str, after: str, late: Callable[[], bool]) -> Optional[tuple[list[Gone], Counter]]:
    """The names *path* declared with the text *before* and declares less often with *after*, without those it
    imports or declares in another form now, and what it declares since. None for a text that cannot be read as
    code, or worse than before."""
    ending, data, new = Path(path).suffix.lower(), before.encode("utf-8", "replace"), after.encode("utf-8", "replace")
    now = uses.declared(new, ending, late, _READ_S)
    had = uses.declared(data, ending, late, _READ_S)
    if had is None or now is None or now[1] > had[1]:
        return None
    left = Counter(name for _owner, name, _head in had[0].elements())
    left.subtract(name for _owner, name, _head in now[0].elements())
    came, key = now[0] - had[0], _key(path)
    taken = {local for _module, names, _whole in _imported(after, path) for local in names.values()} if key in _MODULES else set()
    fresh_classes = sorted(now[2].keys() - had[2].keys())
    found: dict[str, Gone] = {}
    for owner, name, head in had[0] - now[0]:
        sets = _SETS.get(key)
        if (left[name] <= 0 or now[0][owner, name, head] or name == owner or name.startswith("__") or name in found or _TEST.match(name) and _TEST.search(Path(path).stem)
                or not owner and name in taken or sets and re.search(sets.replace("@@", "\0").replace("@", re.escape(name)).replace("\0", f"@{re.escape(name)}"), after, re.M)):
            continue
        labels = {owner, *(fresh_classes if owner not in now[2] and len(fresh_classes) == 1 else [])} if owner else _spaces(data) or {Path(path).stem}
        fresh = sorted({other for around, other, _head in came if around == owner or around in labels})
        found[name] = Gone(name, path, owner, head, frozenset(filter(None, map(_plain, labels))),
                           frozenset(map(_plain, had[2].get(owner, ()))) if owner else frozenset(), tuple(fresh[:3]))
    if "*" in taken and key in _MODULES:
        found = {name: one for name, one in found.items() if one.owner}
    return list(found.values()), came


def _names_one(data: bytes, ending: str, labels: Iterable[str], late: Callable[[], bool]) -> bool:
    """Whether the file text *data* has one of *labels* outside of comments."""
    rx = rb"(?<![A-Za-z0-9])(?:" + b"|".join(re.escape(label.encode()) for label in labels) + rb")(?![A-Za-z0-9])"
    words = {m.group() for m in re.finditer(rb"[$_]{0,3}" + rx + rb"\w{0,80}", data, re.I)}
    return any(use.kind != uses.COMMENT for word in sorted(words)[:4]
               for use in uses.find(data, ending, word.decode("utf-8", "replace"), late, _READ_S)[0])


def _means(one: Gone, use: uses.Use, path: str, here: _Here) -> str:
    """What the place *use* has to do with *one*; "" when it is something else."""
    before, where, key = _plain(use.before), {_plain(part) for part in use.where.split(".")}, _key(path)
    if use.binds and not before or before in _ABOVE:
        return ""
    bare = before in _SELF
    if key in _MODULES and not one.owner:                       # the import says it
        if use.word == "import" or use.kind != uses.TEXT and bare:
            if here.linked or path == one.path:
                return NAMES
        elif before and (use.before in here.called or use.kind == uses.TEXT and before in one.labels):
            return NAMES
    elif before in one.labels:
        return MAY if one.bases else NAMES
    if use.kind != uses.TEXT and bare and one.owner and where & one.labels and (before or key in _BARE):
        return MAY if one.bases else NAMES
    if before in one.classes or bare and (here.own or where & one.classes - one.labels) or bare and one.owner and not before and key not in _BARE:
        return ""
    if not one.others and _WORDS.search(one.name.strip("_")) and (          # nothing else has this name
            use.kind == uses.CALLED or before or use.word in ("base", "attribute", *(["type"] if one.name[0].isupper() else []))
            if use.kind != uses.TEXT else not here.code and not _PROSE.search(path)):
        return MAY
    if not here.near or use.kind == uses.TEXT or not one.owner and (not bare or key in _MODULES):
        return ""
    return MAY if before or use.kind == uses.CALLED or not one.owner else ""


def look(found: list[Gone], files: Files, came: set[tuple[str, str]], late: Callable[[], bool], known: frozenset[str] = frozenset()) -> None:
    """Fill in where each of *found* is still meant in *files*: names with a function that gives a file's text when it
    holds what it is asked for. *came* are the names, with their file, that the task has declared outside of a class,
    *known* files are looked at as if they held a label."""
    kept: dict[str, list[tuple[str, uses.Use, _Here, set[str]]]] = {one.name: [] for one in found}
    words = [(one, one.name.encode().lower()) for one in found if not one.silent]
    for path, read in files:
        ending, key = Path(path).suffix.lower(), _key(path)
        if late():
            for one in found:
                one.cut = True
            break
        if ".min." in path or _SKIP_DIRS & set(path.split("/")[:-1]):
            continue
        try:
            data = read(lambda data, code: code == "utf-8" and any(word in data.lower() for _one, word in words)) or b""
        except FileNotFoundError:
            continue
        except (OSError, ValueError):                       # it holds a name and is too large, or no text
            for one, _word in words:
                one.cut = True
            continue
        small = data.lower()
        here = [one for one, word in words if word in small and uses.pattern(one.name, ending).search(data)]
        close = [one for one in here if path in known or any(label.encode() in small for label in one.labels)]
        there = uses.declared(data, ending, late, _READ_S) if close or any(one.more < _OTHERS for one in here) else None
        heads = {_plain(owner): set(map(_plain, bases)) for owner, bases in (there[2] if there else {}).items()}
        imports = list(_imported(data.decode("utf-8", "replace"), path)) if key in _MODULES and here else []
        for one in here:
            own_class = _plain(one.owner)
            owners = {(_plain(owner), head) for owner, name, head in (there[0] if there else ()) if name == one.name}
            heirs = {owner for owner, bases in heads.items() if one.owner and own_class in bases}
            alike = {head for owner, head in owners if owner == own_class or owner in one.labels}
            if not one.owner and path != one.path and not (
                    (one.name, path) in came or key in _ONE_SPACE and (_spaces(data) or {""}) & (one.labels | {""})
                    or key in _MODULES and _module(path) == _module(one.path)):
                alike = set()
            headed = key in _HEADED and bool(alike) and one.head not in alike
            if one.head in alike or {owner for owner, _head in owners} & one.bases or (
                    path != one.path and imports and _module(path) == _module(one.path) and any(
                        "*" in names or one.name in (*names, *names.values()) for _module_, names, _whole in imports)):
                one.homes.append(path)
            elif {owner for owner, _head in owners} - heirs and not headed:
                one.others.append(path)
                one.classes |= {owner for owner, _head in owners} - {"", *heirs}
            linked = [names for module, names, _whole in imports if (one.name in names or "*" in names) and _reaches(module, path, one)]
            called = frozenset(whole for module, _names, whole in imports if whole and _reaches(module, path, one))
            own = not linked and any(one.name in (*names, *names.values()) for _module, names, _whole in imports) or (
                path != one.path and not headed and any(owner == "" for owner, _head in owners))
            try:
                near = path in known or one in close and _names_one(data, ending, one.labels, late)
                if not (near or linked or called or path == one.path or _WORDS.search(one.name.strip("_"))):
                    one.more += 1
                    continue
                places, code = uses.find(data, ending, one.name, late, _READ_S)
            except TimeoutError:
                one.cut = True
                continue
            bound = {use.where for use in places if use.binds and not use.before}
            keyed = path != one.path and any(use.binds == "pair" for use in places)     # an object here has a key of that name
            about = _Here(near, own, bool(linked), code, called)
            kept[one.name] += [(path, use, about, {own_class} if headed else heirs) for use in places if use.kind != uses.COMMENT
                               and not (not use.before and use.kind in (uses.OTHER, uses.CALLED) and use.where and use.where in bound)
                               and not (keyed and use.before and use.kind == uses.OTHER and _plain(use.before) not in one.labels)]
    for one in found:
        spots: dict[tuple[str, int], Spot] = {}
        for path, use, about, kin in kept[one.name]:
            if use.kind == uses.DECLARED:                   # the head of a removed body, or a class that extends the one
                owner = _plain(use.before or use.where.rpartition(".")[2])
                means = "" if owner not in kin else NAMES if owner == _plain(one.owner) else MAY
            else:
                means = _means(one, use, path, about)
            old_place = _plain(use.before) in one.labels if use.kind == uses.TEXT else (
                about.linked and use.word == "import" or use.before in about.called)
            if one.homes and (one.owner or not old_place):  # it moved: only what names its old file can be wrong now
                means = ""
            if means:
                spot = spots.setdefault((path, use.line), Spot(path, use.line, use.line_text, one.name, means))
                spots[path, use.line] = spot._replace(means=NAMES if NAMES in (means, spot.means) else MAY)
        one.spots = list(spots.values()) if not any(_module(home) == _module(one.path) for home in one.homes) else []
        one.more += len({path for path, *_rest in kept[one.name]} - {path for path, _line in spots})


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
        self.readable: dict[str, str] = {}                  # what a file held before an edit it cannot be read after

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
            before = self.readable.pop(path, before)
            found = gone(path, before, now, late)
            if found is None:
                self.readable[path] = before
                continue
            went.update({(one.owner, one.name): one for one in found[0]})
            back |= {(owner, name) for owner, name, _head in found[1]}
            self.came |= {(name, path) for owner, name, _head in found[1] if not owner}
        news = list(went.values())
        for one in news[_LOOKED:]:
            one.cut = True
        if news:
            names, listed = _files(root, root, None, late)
            modules = {tuple(_module(name)) for name in names if _key(name) in _MODULES}
            for one in news:
                own = tuple(_module(one.path))
                one.root, one.twins = root.name, frozenset(part for at in range(1, len(own)) if (part := own[at:]) in modules)
            look(news[:_LOOKED], of(names), self.came, late)
            for one in news:
                one.cut |= bool(listed.capped)
        said = [line for one in news if (line := self._first(one, allowed))]
        touched = {path for path, _before, _now in changes}
        for key, one in self.kept.items():
            old = frozenset(spot.path for spot in one.spots)
            if key in went or not old or not (key in back or touched & old):
                continue
            fresh = replace(one, spots=[], homes=[], others=[], more=0)
            look([fresh], of(sorted({*old, *touched, *one.homes, *one.others})), self.came, late, old)
            if fresh.cut and not one.cut:
                continue
            changed = [spot[:1] + spot[2:] for spot in fresh.spots] != [spot[:1] + spot[2:] for spot in one.spots]
            one.spots, one.homes, one.others, one.classes = fresh.spots, fresh.homes, fresh.others, fresh.classes
            if changed and not any(new.name == one.name and new.spots for new in news):
                said.append(f"`{one.name}`: {self._where(one, allowed)}" if one.spots else f"`{one.name}`: none left.")
        self.kept.update(went)
        said = list(dict.fromkeys(said))
        more = [f"{len(said) - _NAMED} more names went or changed; look for them with find_references."] if len(said) > _NAMED else []
        return "[left behind] " + "\n".join([*said[:_NAMED], *more]) if said else ""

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
        if one.silent:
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
                + " Change those that mean the removed one, unless the task tells you to leave them."
                + (f" Something else is called `{one.name}` too, in {', '.join(one.others[:3])}: leave that as it is." if one.others else "")
                + (" Not every file was looked at." if one.cut else ""))

    def places(self, root: Path, means: str, allowed: Optional[Callable[[str], bool]]) -> list[Spot]:
        """The places below *root* that *means* fits and *allowed* lets see, each once, with the line it has now; none
        of a name its file declares again, and none whose line is gone."""
        texts: dict[str, list[str]] = {}
        where: dict[str, dict[str, list[int]]] = {}         # the numbers of the lines with one text, for each file

        def lines(path: str) -> list[str]:
            if path not in texts:
                from .tools.references import _text_of
                try:
                    data = _text_of(root / path, lambda *_any: True, None, lambda: False) or b""
                except (OSError, ValueError):
                    data = b""
                texts[path] = data.decode("utf-8", "replace").splitlines()
                where[path] = {}
                for number, line in enumerate(texts[path], 1):
                    where[path].setdefault(line.strip(), []).append(number)
            return texts[path]

        found: dict[Spot, None] = {}
        for one in self.kept.values():
            spots = [spot for spot in one.spots if spot.means == means and (allowed is None or allowed(spot.path))]
            there = uses.declared("\n".join(lines(one.path)).encode("utf-8"), Path(one.path).suffix.lower(), lambda: False, _READ_S) if spots else None
            if there and any((owner, name) == (one.owner, one.name) for owner, name, _head in there[0]):
                continue
            for spot in spots:
                text = spot.text.removeprefix("... ").removesuffix(" ...")
                now = lines(spot.path)
                at = ([number for number, line in enumerate(now, 1) if text in line] if text != spot.text else where[spot.path].get(text))
                if at:
                    found[spot._replace(line=min(at, key=lambda number: abs(number - spot.line)))] = None
        return list(found)
