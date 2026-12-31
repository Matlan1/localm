# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which test files a change inside Python modules needs, read by definition instead of by file.

A module is read as its units: every function, method and nested function (``Class.method``, ``create_app.handler``), every
class, every name assigned at the top level, every entry of a table assigned there (``DEFAULTS["port"]``: a dict with
texts as keys, or a list of calls whose first argument is a text), and every import (``import name``).

``changed_units`` compares two versions of a module. Comments and blank lines do not count; a docstring does, as it is the
help of a command and the description of a route or a tool. The units that use an import whose source changed count as
changed. It answers None where only the whole module can stand for the change: a statement at the top level that is no
definition, a star import, a module that is new, gone or does not parse.

``reach`` follows each changed unit to the test files that are about it:

  * a unit with a route decorator gives the test files that spell the route;
  * a test file spells the unit's name, and imports or names its module, imports a module that imports it, or the name is
    defined in no other module;
  * a unit that no test file spells is replaced by the units that use it, in its own module and in the modules that import
    it, and so on;
  * a method is used by the classes built on its class, and an import by the modules that import the name from there;
  * where that ends without a test file, the test files that import or name the module stand in, unless the
    definition is new.

Stdlib only.
"""

from __future__ import annotations

import ast
import functools
import re
from typing import Callable, NamedTuple

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_WORD = re.compile(r"[A-Za-z_]\w*")
_DEFINED = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)|^(\w+)[ \t]*(?::[^=\n]+)?=(?!=)", re.M)
#: A name that more test files than this spell says little about a change: of them count those that spell a word of the
#: changed definition that no more than this many spell.
HUB = 60
#: How many levels of users above a definition that tests spell are followed too.
EXTRA = 9
#: A definition with more users than this is a tool of the whole program: its users are not followed.
USERS = 25
_IMPORT = "import "
_ROUTE = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "api_route", "websocket", "route"})


class Unit(NamedTuple):
    """One definition: its text without its docstring and without the units inside it, the *names* it uses (the words of a
    string without a blank included), those it reads from an object as *attrs*, how it reaches
    each as *links* (``name``, ``.attribute``, ``owner.attribute``, ``module:name`` for an import, ``'word`` for a string), the *routes* it answers, whether it is a
    method, and whether it is *hidden* inside a function, where no other module reaches it. An
    *entry* of a table is used by its key. *commands* are the terminal commands it is registered for, each with the group
    it is registered at, *bases* the classes a class is built on, and *order* the keys of a table."""
    dump: str
    names: frozenset[str]
    attrs: frozenset[str]
    links: frozenset[str]
    routes: tuple[str, ...] = ()
    method: bool = False
    hidden: bool = False
    entry: bool = False
    commands: tuple[tuple[str, str], ...] = ()
    bases: frozenset[str] = frozenset()
    order: tuple[str, ...] = ()


def _spell(root: ast.AST, without: frozenset[int] = frozenset(), whole: bool = False) -> tuple[str, frozenset[str], frozenset[str], frozenset[str]]:
    """What *root* says, the names it uses, those it reads from an object and its links (see Unit), without its docstring, the definitions
    inside it and the nodes *without*, given by their id."""
    said: list[str] = []
    names: set[str] = set()
    attrs: set[str] = set()
    links: set[str] = set()
    called: dict[str, str] = {}
    todo: list = [root]
    while todo:
        one = todo.pop()
        if id(one) in without:
            continue
        if isinstance(one, list):
            said.append("[")
            todo.append("]")
            todo.extend(reversed(one))
        elif not isinstance(one, ast.AST):
            said.append(repr(one))
        elif one is root or whole or not isinstance(one, _DEFS):
            said.append(type(one).__name__)
            todo.extend(getattr(one, field, None) for field in reversed(one._fields) if field not in ("ctx", "type_comment"))
            if isinstance(one, ast.Name):
                names.add(one.id)
                links.add(one.id)
            elif isinstance(one, ast.Attribute):
                names.add(one.attr)
                attrs.add(one.attr)
                links.add("." + one.attr)
                owner = one.value.id if isinstance(one.value, ast.Name) else one.value.attr if isinstance(one.value, ast.Attribute) else ""
                if owner:
                    links.add(f"{owner}.{one.attr}")
            elif isinstance(one, (ast.Import, ast.ImportFrom)):
                names.update(part for alias in one.names for part in alias.name.split("."))
                home = (one.module or "").rsplit(".", 1)[-1] if isinstance(one, ast.ImportFrom) else ""
                links.update(f"{home}:{alias.name}" for alias in one.names)
                called.update({alias.asname: alias.name.rsplit(".", 1)[-1] for alias in one.names if alias.asname})
            elif isinstance(one, ast.Constant) and isinstance(one.value, str) and " " not in one.value and len(one.value) < 200:
                names.update(_WORD.findall(one.value))
                links.update("'" + word for word in _WORD.findall(one.value))
        else:
            said.append("(" + getattr(one, "name", "") + ")")
    links |= {f"{called[owner]}.{name}" for owner, _, name in (link.partition(".") for link in links) if owner in called}
    return " ".join(said), frozenset(names), frozenset(attrs), frozenset(links)


def _routes(node: ast.AST) -> tuple[str, ...]:
    """The fixed start of every route *node* is registered for."""
    found = []
    for dec in getattr(node, "decorator_list", ()):
        if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in _ROUTE and dec.args):
            continue
        arg = dec.args[0]
        text = arg.value if isinstance(arg, ast.Constant) else (
            arg.values[0].value if isinstance(arg, ast.JoinedStr) and arg.values and isinstance(arg.values[0], ast.Constant) else "")
        if isinstance(text, str) and text.startswith("/"):
            found.append(text.split("{", 1)[0])
    return tuple(found)


def _commands(node: ast.AST) -> tuple[tuple[str, str], ...]:
    """``(the name of the group function, the command)`` of every terminal command *node* is registered for."""
    found = []
    for dec in getattr(node, "decorator_list", ()):
        if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr in ("command", "group"):
            named = [arg.value for arg in dec.args[:1] if isinstance(arg, ast.Constant)] + [
                kw.value.value for kw in dec.keywords if kw.arg == "name" and isinstance(kw.value, ast.Constant)]
            group = dec.func.value.id if isinstance(dec.func.value, ast.Name) else ""
            found.append((group, str(named[0]) if named else node.name.replace("_", "-")))
    return tuple(found)


def _assigned(stmt: ast.stmt) -> list[str]:
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) else []
    return [one.id for one in targets if isinstance(one, ast.Name)] if all(isinstance(one, ast.Name) for one in targets) else []


def _entries(stmt: ast.stmt) -> list[tuple[str, ast.AST, ast.AST | None]]:
    """``(key, value, the node of the key)`` of every entry of the table *stmt* assigns, none when it assigns no table."""
    value = getattr(stmt, "value", None)
    if isinstance(value, ast.Dict):
        found = [(key.value, one, key) for key, one in zip(value.keys, value.values, strict=True)
                 if isinstance(key, ast.Constant) and isinstance(key.value, str)]
        return found if len(found) == len(value.keys) > 1 else []
    if isinstance(value, ast.List):
        found = []
        for one in value.elts:
            first = one.args[0] if isinstance(one, ast.Call) and one.args else next(
                (kw.value for kw in one.keywords if kw.arg == "key"), None) if isinstance(one, ast.Call) else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                found.append((first.value, one, None))
        return found if len(found) == len(value.elts) > 1 else []
    return []


@functools.lru_cache(maxsize=4096)
def units(source: str) -> tuple[dict[str, Unit], str, frozenset[str]] | None:
    """``(units by name, the other top-level statements, the names they use)`` of *source*, None when it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    found: dict[str, Unit] = {}
    rest: list[ast.AST] = []

    def put(name: str, new: Unit) -> None:
        if old := found.get(name):
            new = new._replace(dump=old.dump + new.dump, names=old.names | new.names, attrs=old.attrs | new.attrs,
                               links=old.links | new.links, routes=old.routes + new.routes, commands=old.commands + new.commands,
                               bases=old.bases | new.bases, order=old.order + new.order)
        found[name] = new

    def add(name: str, node: ast.AST, method: bool = False, hidden: bool = False) -> None:
        bases = frozenset(link.rsplit(".", 1)[-1] for base in getattr(node, "bases", ()) for link in _spell(base)[3])
        put(name, Unit(*_spell(node), _routes(node), method, hidden, commands=_commands(node), bases=bases))

    def inside(node: ast.AST, prefix: str, of_class: bool, hidden: bool) -> None:
        for one in ast.iter_child_nodes(node):
            if isinstance(one, _DEFS):
                name = prefix + one.name
                add(name, one, of_class and not isinstance(one, ast.ClassDef), hidden)
                inside(one, name + ".", isinstance(one, ast.ClassDef), hidden or not isinstance(one, ast.ClassDef))
            else:
                inside(one, prefix, of_class, hidden)

    for at, stmt in enumerate(tree.body):
        if isinstance(stmt, _DEFS):
            add(stmt.name, stmt)
            inside(stmt, stmt.name + ".", isinstance(stmt, ast.ClassDef), not isinstance(stmt, ast.ClassDef))
        elif names := _assigned(stmt):
            table = _entries(stmt)
            for key, value, _ in table:
                put(f'{names[0]}["{key}"]', Unit(*_spell(value), entry=True))
            for name in names:
                put(name, Unit(*_spell(stmt, frozenset(id(one) for _, value, key in table for one in (value, key) if one)),
                               order=tuple(key for key, _, _ in table)))
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                name = alias.asname or alias.name.split(".")[0]
                home = f"{'.' * stmt.level}{stmt.module or ''}:" if isinstance(stmt, ast.ImportFrom) else ""
                add(_IMPORT + name, ast.Constant(value=home + alias.name))
        elif not (at == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
            rest.append(stmt)
    said, _, _, names = zip(*(_spell(one, whole=True) for one in rest), strict=True) if rest else ((), (), (), ())
    return found, "\n".join(said), frozenset().union(*names)


def changed_units(old: str, new: str) -> set[str] | None:
    """The units that differ between two versions of a module, or None when the whole module stands for the change."""
    before, after = units(old), units(new)
    if not old or not new or before is None or after is None or before[1] != after[1]:
        return None
    differ = {name for name in before[0].keys() | after[0].keys()
              if (a := before[0].get(name)) is None or (b := after[0].get(name)) is None or a.dump != b.dump
              or [key for key in a.order if key in b.order] != [key for key in b.order if key in a.order]}
    if _IMPORT + "*" in differ:
        return None
    moved = {name.removeprefix(_IMPORT) for name in differ if name.startswith(_IMPORT) and name in before[0] and name in after[0]}
    differ |= {name for name, one in after[0].items() if moved & one.names and not name.startswith(_IMPORT)}
    return {name for name in differ if not name.startswith(_IMPORT) or name in before[0]}


def _with_docs(tree: ast.Module):
    """*tree*'s definitions at every depth and the module itself, each for _spell."""
    yield tree
    yield from (one for one in ast.walk(tree) if isinstance(one, _DEFS))


@functools.cache
def _used_names(text: str) -> tuple[frozenset[str], frozenset[str], frozenset[str]] | None:
    """The names *text* uses outside its comments, those it reads from an object, and its links; None when it does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    read = [_spell(one) for one in _with_docs(tree)]
    return frozenset().union(*(names for _, names, _, _ in read)), frozenset().union(
        *(attrs for _, _, attrs, _ in read)), frozenset().union(*(links for _, _, _, links in read))


def _called(name: str) -> str:
    """The name others use for the unit *name*: the class for one of its special methods."""
    if name.startswith(_IMPORT):
        return name.removeprefix(_IMPORT)
    if name.endswith('"]'):
        return name.split('["', 1)[1][:-2]
    parts = name.split(".")
    while len(parts) > 1 and parts[-1].startswith("__") and parts[-1].endswith("__"):
        parts.pop()
    return parts[-1]


class Tests(NamedTuple):
    """The test files: *text* gives the source of one, *imports* the modules each imports, *importing* the test files that
    import any of some modules."""
    files: list[str]
    text: Callable[[str], str]
    imports: dict[str, set[str]]


class Reader:
    """Follows changed units through the modules *sources* (``{module: path}``), read with *read*; *importers* gives the
    modules that import one."""

    def __init__(self, sources: dict[str, str], read: Callable[[str], str], importers: Callable[[str], set[str]],
                 tests: Tests, before: dict[str, str] | None = None, extra: int = EXTRA) -> None:
        self.sources, self.read, self.importers, self.tests, self.extra = sources, read, importers, tests, extra
        self.before = before or {}
        self._used = functools.cache(self._used_in)
        self._own = functools.cache(lambda test: frozenset(m[1] or m[2] for m in _DEFINED.finditer(tests.text(test))))
        self._near = functools.cache(self._tests_near)
        self._spread = functools.cache(self._spread_of)
        self._index = functools.cache(self._index_of)
        self.users = functools.cache(self._units_using)
        self._words = {test: frozenset(_WORD.findall(tests.text(test))) for test in tests.files}
        self._tests_with: dict[str, list[str]] = {}
        for test in tests.files:
            for word in self._words[test]:
                self._tests_with.setdefault(word, []).append(test)

    @functools.cached_property
    def _homes(self) -> dict[str, int]:
        """In how many modules each name is defined."""
        count: dict[str, int] = {}
        for rel in self.sources.values():
            for name in {m[1] or m[2] for m in _DEFINED.finditer(self.read(rel))}:
                count[name] = count.get(name, 0) + 1
        return count

    def _used_in(self, test: str) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        """The names the test file uses outside its comments, those it reads from an object, and its links."""
        return _used_names(self.tests.text(test)) or (self._words[test], self._words[test], frozenset())

    def _tests_near(self, mod: str, name: str) -> frozenset[str]:
        """The test files that import or name *mod* or a module that imports *name* from it."""
        close = {mod} | {home for home in self.importers(mod) if self._defines(home, _IMPORT + name)}
        return frozenset(test for test in self.tests.files
                         if self.tests.imports[test] & close or any(one in self.tests.text(test) for one in close))

    def spelling(self, mod: str, unit: str) -> dict[str, str]:
        name = _called(unit)
        own = self._unit(mod, unit)
        if own is None or own.hidden:
            return {}
        if unit.startswith(_IMPORT):
            last = mod.rsplit(".", 1)[-1]
            return {test: f"names {name} of {mod}" for test in self._tests_with.get(name, ())
                    if {f"{last}:{name}", f"{last}.{name}"} & self._used(test)[2] or f"{mod}.{name}" in self.tests.text(test)}
        near = self._near(mod, name)
        alone = self._homes.get(name, 0) <= 1 and len(name) > 5
        method = own.method and not alone and name == unit.rsplit(".", 1)[-1]
        found = {}
        for test in self._tests_with.get(name, ()):
            if not (alone or test in near):
                continue
            names, attrs, _ = self._used(test)
            if name in (attrs if method or name in self._own(test) else names) and (not method or self._direct(mod, unit, test, names)):
                found[test] = f"names {name} of {mod}"
        return found

    def _direct(self, mod: str, unit: str, test: str, names: frozenset[str]) -> bool:
        """Whether the test file has the class of the method *unit* or its module at hand."""
        return unit.split(".")[-2] in names or mod in self.tests.imports[test] or mod in self.tests.text(test)

    def _unit(self, mod: str, unit: str) -> Unit | None:
        for source in (self.read(self.sources[mod]), self.before.get(mod, "")):
            if (found := units(source)) and unit in found[0]:
                return found[0][unit]
        return None

    def _about(self, tests: dict[str, str], mod: str, unit: str, own_tests: bool = True) -> dict[str, str]:
        """Of more than HUB *tests*, those that spell a word that came or went in *unit* (any word of it when none did) and that
        no more than HUB test files spell. Where none does, all of them when they are the *own_tests* of the unit, and none
        when they are those of something that uses it."""
        if len(tests) <= HUB or (one := self._unit(mod, unit)) is None:
            return tests
        old = units(self.before.get(mod, ""))
        words = one.names ^ old[0][unit].names if old and unit in old[0] else one.names
        for some in (words, one.names):
            own = {word for word in some if len(word) > 4 and self._spread(word) <= HUB}
            if kept := {test: f"{why}, and {min(own & self._words[test])}" for test, why in tests.items() if own & self._words[test]}:
                return kept
        return tests if own_tests else {}

    def about(self, tests: dict[str, str], mod: str, unit: str) -> dict[str, str]:
        """Of *tests*, found another way than by the name of *unit*, those about its change: all of them up to HUB,
        of more those that spell a word of the change."""
        return self._about(tests, mod, unit, own_tests=False)

    def _spread_of(self, word: str) -> int:
        return len(self._tests_with.get(word, ()))

    def answering(self, mod: str, unit: str, routes: tuple[str, ...]) -> dict[str, str]:
        return {test: f"names route {route} of {mod}" for route in routes if len(route) > 1 for test in self.tests.files
                if route in self.tests.text(test)}

    def calling(self, mod: str, commands: tuple[tuple[str, str], ...]) -> dict[str, str]:
        """The test files that call one of *commands* in the terminal's words: ``["key", "list"]``."""
        found = {}
        for group, command in commands:
            above = self._unit(mod, group)
            before = rf"""["']{re.escape(above.commands[0][1])}["']\s*,\s*""" if above and above.commands and above.commands[0][0] != "click" else (
                r"""(?:[\[(]\s*|localm["']\s*,\s*)""")
            said = re.compile(rf"""{before}["']{re.escape(command)}["']""")
            for test in self._tests_with.get(command.split("-")[0], ()):
                if said.search(self.tests.text(test)):
                    found[test] = f"calls the command {command} of {mod}"
        return found

    def _index_of(self, mod: str) -> tuple[dict[str, set[str]], frozenset[str]]:
        """The units of *mod* by each of their links, and the links of its other statements."""
        read = units(self.read(self.sources[mod]))
        links: dict[str, set[str]] = {}
        for unit, one in read[0].items() if read else ():
            if not unit.startswith(_IMPORT):
                for link in one.links:
                    links.setdefault(link, set()).add(unit)
        return links, read[2] if read else frozenset()

    def _ways(self, home: str, mod: str, name: str, unit: str, method: bool) -> set[str]:
        """The links by which a unit of *home* reaches *name* of *mod*."""
        links, rest = self._index(home)
        if unit.endswith('"]'):
            return {"'" + name}
        if method:
            owner = unit.split(".")[-2]
            return {"." + name} if home == mod or self._homes.get(name, 0) <= 2 or owner in links or owner in rest or (
                self._defines(home, _IMPORT + owner)) else set()
        if home == mod:
            return {name, "'" + name}
        short = {part for part in mod.split(".")[-2:]}
        read = units(self.read(self.sources[home]))
        said = {alias.removeprefix(_IMPORT): one.dump for alias, one in read[0].items() if alias.startswith(_IMPORT)} if read else {}
        ways = {f"{one}{sign}{name}" for one in short for sign in ".:"}
        ways |= {f"{alias}.{name}" for alias, dump in said.items() if re.search(rf"[:.']{re.escape(mod.rsplit('.', 1)[-1])}'", dump)}
        ways |= {alias for alias, dump in said.items() if dump.endswith(f":{name}' None") or f":{name}'" in dump}
        return ways

    def _passes_on(self, home: str, mod: str, name: str) -> bool:
        """Whether *home* imports *name* from *mod* or a module of its name."""
        one = self._unit(home, _IMPORT + name)
        return one is not None and re.search(rf"[.']{re.escape(mod.rsplit('.', 1)[-1])}:", one.dump) is not None

    def _built_on(self, home: str, name: str) -> list[str]:
        """The classes of *home* that are built on the class *name*."""
        read = units(self.read(self.sources[home]))
        return [unit for unit, one in read[0].items() if name in one.bases] if read else []

    def _defines(self, mod: str, name: str) -> bool:
        """Whether *mod* has a definition of its own called *name*."""
        read = units(self.read(self.sources[mod]))
        return read is not None and name in read[0]

    def _units_using(self, mod: str, unit: str) -> frozenset[tuple[str, str]]:
        """The units that use *unit* of *mod*; the name "" is the module's other statements."""
        name = _called(unit)
        method = (own := self._unit(mod, unit)) is not None and own.method and name == unit.rsplit(".", 1)[-1]
        found = set()
        homes = {mod, *self.importers(mod)}
        if own is not None and own.entry:
            if "_" in name:
                homes = set(self.sources)
            if any(link.isidentifier() for link in own.links):
                found |= self.users(mod, unit.split("[", 1)[0])
        for home in homes:
            links, rest = self._index(home)
            for way in self._ways(home, mod, name, unit, method):
                found.update((home, other) for other in links.get(way, ()) if (home, other) != (mod, unit))
                if way in rest:
                    found.add((home, ""))
            # The module passes the name on to those that import it from there.
            if home != mod and not method and self._passes_on(home, mod, name):
                found.add((home, _IMPORT + name))
            if method:
                found.update((home, other) for other in self._built_on(home, unit.split(".")[-2]))
        if "." in unit:
            parent = unit.rsplit(".", 1)[0]
            read = units(self.read(self.sources[mod]))
            if read and parent in read[0] and not found:
                found.add((mod, parent))
        return frozenset(found)

    def reach(self, mod: str, unit: str) -> dict[str, str]:
        """``{test file: reason}`` for the change of *unit* of *mod*."""
        found: dict[str, str] = {}
        seen, open_ = {(mod, unit)}, [(mod, unit, 0)]
        while open_:
            above: list[tuple[str, str, int]] = []
            for home, name, more in open_:
                if not name:
                    continue
                one = self._unit(home, name)
                routes = one.routes if one else ()
                here = self.answering(home, name, routes) if routes else self.spelling(home, name)
                if one and one.commands:
                    here = {**self.calling(home, one.commands), **here}
                wide = len(here) > HUB
                for test, why in self._about(here, mod, unit, (home, name) == (mod, unit)).items():
                    found.setdefault(test, why if (home, name) == (mod, unit) else f"{why}, which uses {_called(unit)}")
                if routes or wide or (here and more >= self.extra):
                    continue
                users = self.users(home, name)
                many = sum(not user[1].startswith(_IMPORT) for user in users) > USERS
                for user in () if many else users:
                    if user not in seen:
                        seen.add(user)
                        above.append((*user, more + bool(here)))
            open_ = above
        old = units(self.before.get(mod, ""))
        if not found and not unit.startswith(_IMPORT) and not (old and unit not in old[0]):
            every = {test: f"imports or names {mod}" for test in self.tests.files
                     if mod in self.tests.imports[test] or mod in self.tests.text(test)}
            found = self._about(every, mod, unit)
        return found
