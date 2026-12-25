# SPDX-License-Identifier: AGPL-3.0-or-later
"""Names an edit took away, and where the project still means them. ``uses`` sorts each
place; here it is told apart whether it means what was removed or something else."""

from __future__ import annotations

import posixpath
import re
import sys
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
_HELD = 20              # variables of a file whose class is looked for
_OTHERS = 40            # files without a label that are looked at for another thing with the name
NAMES, MAY = "names the removed one", "may mean the removed one"
_SELF = frozenset({"", "this", "self", "cls", "static"})
_ABOVE = frozenset({"super", "base", "parent"})
_NAMESPACE = re.compile(rb"^[ \t]*(?:namespace|package)\s+(?:[\w.\\:]*[.\\:])?(\w+)", re.M)
_WORDS = re.compile(r"[a-z0-9][A-Z]|[A-Za-z0-9]_[A-Za-z0-9]")        # in a name of two or more words
_PROSE = re.compile(r"\.(?:md|markdown|txt|rst|adoc|log|csv|lock)$")
_TEST = re.compile(r"test|(?<![a-z])tests?$|Tests?$", re.I)
_EVERY = frozenset("toString equals hashCode clone ToString Equals GetHashCode Clone to_s inspect description".split())  # in every object
_HEADED = frozenset({"c", "cpp"})                                    # a function has a head and a body there
_MODULES = frozenset({"python", "javascript", "typescript", "tsx"})  # a file is reached through its import
_ONE_SPACE = frozenset({"c", "cpp", "csharp", "java", "kotlin", "scala", "php", "go", "swift"})  # one name, one thing in a namespace
_BARE = frozenset({"c", "cpp", "csharp", "java", "kotlin", "scala", "swift", "ruby"})  # a member needs no ``this`` there
_IMPORTS = {True: re.compile(r"^[ \t]*from[ \t]+(?P<of>[.\w]+)[ \t]+import[ \t]+(?P<what>\((?:[^)#]|#[^\n]*\n){0,4000}\)|[^\n#]*)|^[ \t]*import[ \t]+(?P<all>[^\n#]+)", re.M),
            False: re.compile(r"\b(?:import|export)\s+(?:type\s+)?(?P<what>[\w$*{},\s]{1,4000}?)\s*from\s*['\"](?P<of>[^'\"\n]+)"
                              r"|\b(?:const|let|var)\s+(?P<all>[\w$]+|\{[^}]*\})\s*=\s*(?:await\s+)?(?:require|import)\(\s*['\"](?P<at>[^'\"\n]+)")}
# How a file gives a name where the grammar shows no declaration of it, with the name for ``@``.
_JS_SETS = (r"\b(?:const|let|var)\s*[\[{][^=]{0,500}\b@\b[^=]{0,500}[\]}]\s*=|\bas\s+@\b|\b(?:exports|prototype)\.@\s*=(?!=)"
            r"|\bmodule\.exports\s*=\s*\{[^}]{0,2000}\b@\s*[:,}]")
_HEAD = r"\b(?:class|record|struct)\s+\w+[^{;(]{0,200}\([^)]{0,2000}\b@\s*[,):=]"
_SETS = {"python": r"^\s*self\.@\s*(?::[^=\n]+)?=(?!=)|^\w+\.@\s*=(?!=)|^[ \t]*(?:[\w, ]*,\s*)?@\s*(?:,[\w, ]*)?=(?!=)",
         "ruby": r"\b(?:attr_\w+|alias\w*|delegate|def_delegators?|scope|define_method|has_\w+|belongs_to|field)\b[^\n]{0,300}?:?\b@\b|@@\s*\|?\|?=(?!=)",
         "php": r"\b(?:public|private|protected|readonly)\b[^;(){}]*\$@\b", "java": _HEAD, "csharp": _HEAD, "scala": r"\b(?:val|var)\s+@\b|" + _HEAD,
         "kotlin": r"\b(?:val|var)\s+@\b|" + _HEAD, "rust": r"\bpub\s+use\b[^;]*\b@\s*[,;}]", "javascript": _JS_SETS + r"|\bthis\.@\s*=(?!=)",
         **dict.fromkeys(("typescript", "tsx"), _JS_SETS + r"|\b(?:public|private|protected|readonly)\s+@\??\s*[:,)=]")}
_OPEN = re.compile(r"__getattr__|method_missing|\b__call\b|\b__get\b|\[ObservableProperty|\bpub\s+use\b[^;]{0,200}\*|@(?:Getter|Setter|Data|Value)\b"
                   r"|^\s*\*?(?:\w+\.)?[A-Z]\w*[ \t]*$", re.M)
_NEWS = re.compile(r"change|histor|release|news", re.I)              # a file that tells what was
_LONG = re.compile(rb"[^\n]{4000}")                                  # a line of a packed file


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
    (*others*, in the classes *kinds*), and the files that only have the word (*rest*). *exact*: the class as it is written;
    *spaces*: the namespaces of the file, *package* the first in full. *loose*: the name may still come from elsewhere, so no
    place surely misses it; *near_home*: a home lies in the same namespace. *cut*: not every file was looked at."""
    name: str
    path: str
    owner: str
    head: bool
    labels: frozenset[str]
    bases: frozenset[str] = frozenset()
    exact: frozenset[str] = frozenset()
    spaces: frozenset[str] = frozenset()
    package: str = ""
    new: tuple[str, ...] = ()
    spots: list[Spot] = field(default_factory=list)
    homes: list[str] = field(default_factory=list)
    others: list[str] = field(default_factory=list)
    kinds: frozenset[str] = frozenset()
    rest: list[str] = field(default_factory=list)
    loose: bool = False
    near_home: bool = False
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
    target, folder, python = _module(one.path), importer.split("/")[:-1], importer.endswith(".py")
    if module.startswith("."):
        if python:
            up = len(module) - len(module.lstrip("."))
            return folder[:len(folder) - up + 1] + [part for part in module.strip(".").split(".") if part] == target
        return _module(posixpath.normpath("/".join([*folder, module]))) == target
    if not python and "/" not in module:                    # an installed package
        return False
    parts = [part for part in re.split(r"\." if python else "/", re.sub(r"\.[mc]?[jt]sx?$", "", module)) if part not in ("", "@", "~")]
    if not parts or python and len(parts) < len(target) and parts[0] in sys.stdlib_module_names:
        return False
    return [one.root, *target][-len(parts):] == parts and tuple(parts) not in one.twins


class _Import(NamedTuple):
    """One import: the *module*, the *names* taken from it with what they are called here (``*`` for all, ``default``
    for the main one of JavaScript), what the module itself is called (*whole*), its *lines*, and whether it takes the module alone (*plain*)."""
    module: str
    names: dict[str, str]
    whole: str
    lines: range
    plain: bool = False


def _imported(text: str, importer: str) -> Iterator[_Import]:
    """The imports in *text*."""
    python = importer.endswith(".py")
    text = text if python else re.sub(r"(?m)(?:^|(?<=[\s,{]))//[^\n]*", "", text)
    line, seen = 1, 0
    for found in _IMPORTS[python].finditer(text):
        line, seen = line + text.count("\n", seen, found.start()), found.start()
        lines = range(line, line + found.group().count("\n") + 1)
        parts = found.groupdict()
        said = re.sub(r"\btype\s", " ", re.sub(r"#[^\n]*", "", parts.get("what") or parts.get("all") or ""))
        main, brace, inner = ("", "{", said) if python else said.partition("{")
        pairs = [pair for word in re.sub(r"[(){}]", " ", inner).split(",") if (pair := re.split(r"\s+as\s+|\s*:\s*", word.strip())) and pair[0]]
        named = {pair[0]: pair[-1] for pair in pairs}
        if python and parts["all"]:
            yield from (_Import(pair[0], {}, pair[-1] if len(pair) > 1 else pair[0].split(".")[-1], lines, True) for pair in pairs)
            continue
        mains = [re.split(r"\s+as\s+", word.strip()) for word in main.split(",") if word.strip()]
        whole = next((word[-1] for word in mains if word[0] == "*" and len(word) > 1), mains[0][0] if parts.get("at") and mains else "")
        named.update({"*": "*"} if ["*"] in mains else {})
        if not parts.get("at") and (main_one := next((word[0] for word in mains if len(word) == 1 and word[0] != "*"), "")):
            named["default"] = main_one
        yield _Import(parts.get("of") or parts["at"], named, whole, lines, not named)
        if python:
            dot = "" if parts["of"].endswith(".") else "."
            yield from (_Import(f"{parts['of']}{dot}{name}", {}, local, lines) for name, local in named.items() if name != "*")


class _Here(NamedTuple):
    """What a file says about a name: whether it holds a label (*near*), declares or imports another thing with the name (*own*),
    was read as *code*, gives the name to a parameter or variable of its own (*bound*), takes the owner's name from elsewhere
    (*foreign*), the lines that import the one (*linked*), what it calls the module of the one (*called*) and other modules (*strange*), and the classes
    its variables are declared with (*types*, None among them for one that cannot be told)."""
    near: bool
    own: bool
    code: bool
    bound: bool
    foreign: bool
    linked: frozenset[int]
    called: frozenset[str]
    strange: frozenset[str]
    types: dict[str, set[Optional[str]]]


def _types(data: bytes, word: str, key: str) -> set[Optional[str]]:
    """The classes the variable *word* is declared with in *data*, with None when it also gets something else; empty when
    it is not declared there."""
    name = re.escape(word.encode())
    kind = rb"(?!(?:return|const|else|new|delete|throw|case|goto|struct|auto|typedef|in|not)\b)[A-Za-z_]\w*" if key in _HEADED else rb"[A-Z]\w*"
    said = re.findall(rb"(?<![\w.:])(" + kind + rb")(?:<[^<>;\n]*>)?[ \t]*[*&?]*[ \t]+[*&$]*" + name + rb"\b(?=\s*[=;,)({:]|\s+in\b)", data)
    said += re.findall(rb"(?<![\w.])" + name + rb"\s*\??:\s*(?:&|\*|mut\s|'\w+\s)*([A-Za-z_]\w*)(?!\s*[(.\w])", data)
    said += re.findall(rb"(?<![\w.])" + name + rb"\s+[*&]?([A-Z]\w*)\b", data) if key == "go" else []
    made = re.findall(rb"(?:^|[;{}(),]|\b(?:const|let|var|val|auto|final|mut|if|while|with))[ \t]*[$]?" + name + rb"\s*:?=(?!=)\s*(?:new\s+|&)?(?:([A-Z]\w*)(?:\.new\b|\s*[({<]))?", data, re.M)
    unknown = (b"" in made or re.search(rb"\b(?:def|function|fn|func)\b[^\n]*[(,]\s*[*&$]*" + name + rb"\s*[,)=]"
                                                      rb"|[(,]\s*" + name + rb"\s*(?:,[^()]*)?\)?\s*=>|(?<![\w.])" + name + rb"\s*:?=[^\n;]{0,300}\)\s*[.{]\s*\w|\bfor\b[^\n]*\b" + name + rb"\s+(?:in|of)\b", data))
    return {word.decode("utf-8", "replace") for word in [*said, *made] if word} | ({None} if unknown else set())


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
    taken = {local for each in _imported(after, path) for local in each.names.values()} if key in _MODULES else set()
    fresh_classes = sorted(now[2].keys() - had[2].keys())
    found: dict[str, Gone] = {}
    for owner, name, head in had[0] - now[0]:
        sets = _SETS.get(key)
        if (left[name] <= 0 or now[0][owner, name, head] or name == owner or name.startswith("__") or name in found or _TEST.match(name) and _TEST.search(Path(path).stem)
                or not owner and name in taken or sets and re.search(sets.replace("@@", "\0").replace("@", re.escape(name)).replace("\0", f"@{re.escape(name)}"), after, re.M)):
            continue
        spaces, package = _spaces(data), re.search(rb"^[ \t]*(?:namespace|package)\s+([\w.\\:]+)", data, re.M)
        labels = {owner, *(fresh_classes if owner not in now[2] and len(fresh_classes) == 1 else [])} if owner else spaces or {Path(path).stem}
        fresh = sorted({other for around, other, _head in came if around == owner or around in labels})
        bases = {*had[2].get(owner, ()), *now[2].get(owner, ())} if owner else ()
        found[name] = Gone(name, path, owner, head, frozenset(filter(None, map(_plain, labels))), frozenset(map(_plain, bases)),
                           frozenset(labels) if owner else frozenset(), spaces, new=tuple(fresh[:3]),
                           package=package.group(1).decode() if package else "", loose=bool(_OPEN.search(after)))
    return [one for one in found.values() if one.owner or "*" not in taken], came


def _names_one(data: bytes, ending: str, labels: Iterable[str], late: Callable[[], bool]) -> bool:
    """Whether the file text *data* has one of *labels* outside of comments."""
    rx = rb"(?<![A-Za-z0-9])(?:" + b"|".join(re.escape(label.encode()) for label in labels) + rb")(?![A-Za-z0-9])"
    words = {m.group() for m in re.finditer(rb"[$_]{0,3}" + rx + rb"\w{0,80}", data, re.I)}
    return any(use.kind != uses.COMMENT for word in sorted(words)[:4]
               for use in uses.find(data, ending, word.decode("utf-8", "replace"), late, _READ_S)[0])


def _means(one: Gone, use: uses.Use, path: str, here: _Here) -> str:
    """What the place *use* has to do with *one*: NAMES only for what the file proves, MAY for what fits, "" for something else."""
    before, where, key = _plain(use.before), {_plain(part) for part in use.where.split(".")}, _key(path)
    text, bare, inside = use.kind == uses.TEXT, not use.before, bool(set(use.where.split(".")) & one.exact)
    sure = MAY if here.foreign or one.exact & one.kinds else NAMES          # another class has the same name
    types = here.types.get(use.before, set())
    if use.binds and bare:                                  # Cart(total=1), new Cart { Total = 1 }
        made = one.owner and use.binds != "pair" and re.search(rf"(?<!\w){re.escape(one.owner)}(?:\s+\w+\s*=)?\s*[({{]", use.line_text)
        return MAY if made and not inside else ""
    if before in _ABOVE or use.before in here.strange:
        return ""
    if key in _MODULES and not one.owner:                   # a function of a module: the import says it
        if use.word == "import":
            return NAMES if use.line in here.linked or path == one.path and not here.own else ""
        if text:
            spelled = re.search(rf"([\w.]+)\.{re.escape(one.name)}(?!\w)", use.line_text)
            return NAMES if spelled and key == "python" and _reaches(spelled.group(1), "a.py", one) else ""
        if bare and (here.linked or path == one.path):
            return MAY if here.own or here.bound else NAMES
        if use.before in here.called:
            return MAY if here.bound else NAMES
        if before and before in _SELF:
            return ""
    elif not one.owner:                                     # one of a package, namespace or file
        if before in one.labels:
            return MAY if here.bound else NAMES
    elif not text and types and types <= one.exact:                   # a variable that is declared with the class
        return sure
    elif not text and None not in types and types & one.kinds:
        return ""
    elif use.before in one.exact and (key not in _HEADED or use.before != before):
        return "" if here.foreign and key not in _MODULES else sure
    elif inside and not text and (before in _SELF - {""} or bare and use.kind == uses.CALLED and key in _BARE):
        return MAY if here.bound and bare or path != one.path else sure
    elif bare and inside and not text and key in _BARE:
        return MAY
    elif before in one.labels:                              # a variable that is spelled like the class
        return "" if text or here.foreign or None in types and path in one.others else MAY
    classes = set(map(_plain, one.kinds))
    if before in classes or bare and (here.own or where & classes - one.labels) or bare and one.owner and key not in _BARE:
        return ""
    if not one.others and _WORDS.search(one.name.strip("_")) and (          # nothing else has this name
            use.kind == uses.CALLED or before or use.word in ("base", "attribute", *(["type"] if one.name[0].isupper() else []))
            if not text else not here.code and not _PROSE.search(path)):
        return MAY
    if not here.near or text or not one.owner and (not bare or key in _MODULES):
        return ""
    return MAY if before or use.kind == uses.CALLED or not one.owner else ""


def look(found: list[Gone], files: Files, came: set[tuple[str, str, str]], late: Callable[[], bool], known: frozenset[str] = frozenset()) -> None:
    """Fill in where each of *found* is still meant in *files*: names with a function that gives a file's text when it
    holds what it is asked for. *came* is what the task has declared, as (class, name, file); *known* files are looked
    at as if they held a label."""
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
        there = uses.declared(data, ending, late, _READ_S) if close or any(len(one.rest) < _OTHERS for one in here) else None
        heads = {_plain(owner): set(map(_plain, bases)) for owner, bases in (there[2] if there else {}).items()}
        imports = list(_imported(data.decode("utf-8", "replace"), path)) if key in _MODULES and here else []
        for one in here:
            one.rest += [path] if path != one.path else []
            own_class = _plain(one.owner)
            owners = {(_plain(owner), head) for owner, name, head in (there[0] if there else ()) if name == one.name}
            heirs = {owner for owner, bases in heads.items() if one.owner and own_class in bases}
            alike = {head for owner, head in owners if owner == own_class or owner in one.labels}
            shares = bool((_spaces(data) or {_plain(Path(path).stem)}) & one.labels)
            if path != one.path and not (any((name, file) == (one.name, path) and bool(owner) == bool(one.owner) for owner, name, file in came)
                                         or key in _HEADED or key in _ONE_SPACE and key == _key(one.path) and _spaces(data) == one.spaces
                                         and (key != "go" or posixpath.dirname(path) == posixpath.dirname(one.path))
                                         or key in _MODULES and _module(path) == _module(one.path)):
                alike = set()
            headed = key in _HEADED and bool(alike) and one.head not in alike
            if one.head in alike or {owner for owner, _head in owners} & one.bases or path != one.path and _module(path) == _module(one.path) and any(
                    "*" in each.names or one.name in (*each.names, *each.names.values()) for each in imports):
                one.homes.append(path)
                one.near_home |= shares
            elif {owner for owner, _head in owners} - heirs and not headed:
                one.others.append(path)
                one.kinds |= {owner for owner, name, _head in (there[0] if there else ()) if name == one.name and _plain(owner) not in heirs} - {""}
            ours = [each for each in imports if _reaches(each.module, path, one)]
            named = any(one.name in (*each.names, *each.names.values()) for each in imports if each not in ours)
            linked = frozenset(line for each in ours if one.name in each.names or "*" in each.names and not named for line in each.lines)
            called = frozenset(each.whole for each in ours if each.whole) - {each.whole for each in imports if each not in ours}
            strange = frozenset(each.whole for each in imports if each.whole and each.plain) - {each.whole for each in ours}
            if imports or not one.owner:
                foreign = any(one.owner in (*each.names, *each.names.values()) and each not in ours for each in imports)
            else:
                taken = re.search(rb"^\s*(?:import|using|use)\b[^\n;]*\b" + re.escape(one.owner.encode()) + rb"\b", data, re.M)
                foreign = taken is not None and not re.search(rf"\b{re.escape(one.package or Path(one.path).stem)}\b", taken.group().decode("utf-8", "replace"))
            try:
                near = path in known or one in close and _names_one(data, ending, one.labels, late)
                if not (near or linked or called or path == one.path or _WORDS.search(one.name.strip("_"))):
                    continue
                places, code = uses.find(data, ending, one.name, late, _READ_S)
                linked -= {use.line for use in places if use.kind == uses.TEXT}     # an import in a string
                own = named or path != one.path and not headed and any(use.kind == uses.DECLARED for use in places)
            except TimeoutError:
                one.cut = True
                continue
            bound = {use.where for use in places if use.binds and not use.before}
            holders = {use.before for use in places if use.before and (use.before in called or not one.owner and _plain(use.before) in one.labels)}
            shadowed = any(re.search(rb"[(,]\s*[*&]?" + re.escape(word.encode()) + rb"\s*(?:[,:)=]|\s[\w*&\[])"
                                     rb"|(?<![\w.])" + re.escape(word.encode()) + rb"\s*:?=(?!=)|\bfor\s+" + re.escape(word.encode()) + rb"\b", data) for word in holders)
            keyed = path != one.path and any(use.binds == "pair" for use in places)     # an object here has a key of that name
            held = [] if _LONG.search(data) else sorted({use.before for use in places if use.before and one.owner} - {"this", "self", *one.exact})[:_HELD]
            about = _Here(near, own, code, bool(bound) or shadowed, foreign, linked, called, strange, {word: _types(data, word, key) for word in held})
            for use in places:
                deep = not use.before and use.kind in (uses.OTHER, uses.CALLED) and not use.binds and any(
                    at and (use.where == at or use.where.startswith(f"{at}.")) for at in bound)
                if use.kind == uses.COMMENT or deep or keyed and use.before and use.kind == uses.OTHER and _plain(use.before) not in one.labels:
                    continue
                kept[one.name].append((path, use, about, {own_class} if headed else heirs))
                if path == one.path and use.kind not in (uses.CALLED, uses.DECLARED) and use.word != "import" and (
                        use.before == "prototype" or not use.before and _plain(use.where) in ("", own_class) and (use.binds in ("", "pair"))):
                    one.loose = True                        # the file has the name in a form that may still give it
    for one in found:
        one.loose |= bool(one.bases) or any(name == one.name and (owner or one.owner) for owner, name, _path in came)
        spots: dict[tuple[str, int], Spot] = {}
        for path, use, about, kin in kept[one.name]:
            if use.kind == uses.DECLARED:                   # the head of a removed body, or a class that extends the one
                owner = _plain(use.before or use.where.rpartition(".")[2])
                means = "" if owner not in kin else NAMES if owner == _plain(one.owner) else MAY
            else:
                means = _means(one, use, path, about)
            if one.homes:                                   # it moved: only what names its old place can be wrong now
                old_place = means == NAMES and (use.word == "import" or use.before in about.called or use.kind == uses.TEXT) if _key(path) in _MODULES \
                    else not one.near_home and _plain(use.before) in one.labels
                means = means if old_place and not one.owner and not one.loose else ""
            if _PROSE.search(path):
                means = MAY if means and not _NEWS.search(path) else ""
            elif one.loose and means:
                means = MAY
            if means:
                spot = spots.setdefault((path, use.line), Spot(path, use.line, use.line_text, one.name, means))
                spots[path, use.line] = spot._replace(means=NAMES if NAMES in (means, spot.means) else MAY)
        one.spots = list(spots.values()) if not any(_module(home) == _module(one.path) for home in one.homes) else []
        one.rest = [path for path in one.rest if path not in {path for path, _line in spots}]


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
        self.came: set[tuple[str, str, str]] = set()        # what the edits declared: class, name, file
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
            self.came |= {(owner, name, path) for owner, name, _head in found[1]}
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
            fresh = replace(one, spots=[], homes=[], others=[], rest=[], near_home=False)
            look([fresh], of(sorted({*old, *touched, *one.homes, *one.others})), self.came, late, old)
            if fresh.cut and not one.cut:
                continue
            changed = [spot[:1] + spot[2:] for spot in fresh.spots] != [spot[:1] + spot[2:] for spot in one.spots]
            one.spots, one.homes, one.others, one.kinds = fresh.spots, fresh.homes, fresh.others, fresh.kinds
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
        new = f" (new there: {', '.join(f'`{name}`' for name in one.new)})" if one.new else ""
        if not one.spots and one.cut:
            return f"`{one.name}` is no longer in {one.path}. Not every file was looked at, so it may still be used."
        if not one.spots:
            end = (f". No place was found that means it, but {len(one.rest)} more file(s) have the word: {', '.join(one.rest[:3])}."
                   if one.rest else "; nothing in the project uses it.")
            quiet = one.homes or one.new and not (one.rest and _WORDS.search(one.name.strip("_")))
            return "" if quiet else f"`{one.name}` is no longer in {one.path}{new}{end}"
        if one.homes:
            return f"`{one.name}` moved from {one.path} to {', '.join(one.homes[:3])}, but its old place is {self._where(one, allowed)}"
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
