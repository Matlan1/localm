# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which test files a change inside Python modules needs, read by definition instead of by file.

A module is read as its units: every function, method and nested function (``Class.method``, ``create_app.handler``), every
class, and every name assigned at the top level. An import that is gone is ``import name``; the units that use an
import whose source changed count as changed. ``changed_units`` compares two versions of a module: comments, docstrings
and blank lines do not count. It answers None where only the whole module can stand for the change: a statement at the top
level that is no definition, a module that is new, gone or does not parse.

``reach`` follows each changed unit to the test files that are about it:

  * a unit with a route decorator gives the test files that spell the route;
  * a test file spells the unit's name, and imports or names its module, imports a module that imports it, or the name is
    defined in no other module;
  * a unit that no test file spells is replaced by the units that use it, in its own module and in the modules that import
    it, and so on;
  * where that ends without a test file, the test files that import or name the module stand in.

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
_IMPORT = "import "
_ROUTE = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "api_route", "websocket", "route"})


class Unit(NamedTuple):
    """One definition: its text without its docstring and without the units inside it, the *names* it uses, and
    the *routes* it answers."""
    dump: str
    names: frozenset[str]
    routes: tuple[str, ...]


def _spell(root: ast.AST) -> tuple[str, frozenset[str]]:
    """What *root* says and the names it uses, without its docstring and the definitions inside it: names, attributes, and the
    words of a string without a blank."""
    said: list[str] = []
    names: set[str] = set()
    body = getattr(root, "body", None)
    doc = body[0] if (isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                      and isinstance(body[0].value.value, str)) else None
    todo: list = [root]
    while todo:
        one = todo.pop()
        if isinstance(one, list):
            said.append("[")
            todo.append("]")
            todo.extend(reversed(one))
        elif not isinstance(one, ast.AST):
            said.append(repr(one))
        elif one is not doc and (one is root or not isinstance(one, _DEFS)):
            said.append(type(one).__name__)
            todo.extend(getattr(one, field, None) for field in reversed(one._fields) if field not in ("ctx", "type_comment"))
            if isinstance(one, ast.Name):
                names.add(one.id)
            elif isinstance(one, ast.Attribute):
                names.add(one.attr)
            elif isinstance(one, (ast.Import, ast.ImportFrom)):
                names.update(part for alias in one.names for part in alias.name.split("."))
            elif isinstance(one, ast.Constant) and isinstance(one.value, str) and " " not in one.value and len(one.value) < 200:
                names.update(_WORD.findall(one.value))
        else:
            said.append("(" + getattr(one, "name", "doc") + ")" if one is not doc else "")
    return " ".join(said), frozenset(names)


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


def _assigned(stmt: ast.stmt) -> list[str]:
    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) else []
    return [one.id for one in targets if isinstance(one, ast.Name)] if all(isinstance(one, ast.Name) for one in targets) else []


@functools.lru_cache(maxsize=4096)
def units(source: str) -> tuple[dict[str, Unit], str, frozenset[str]] | None:
    """``(units by name, the other top-level statements, the names they use)`` of *source*, None when it does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    found: dict[str, Unit] = {}
    rest: list[ast.AST] = []

    def add(name: str, node: ast.AST) -> None:
        new = Unit(*_spell(node), _routes(node))
        if name in found:
            old = found[name]
            new = Unit(old.dump + new.dump, old.names | new.names, old.routes + new.routes)
        found[name] = new

    def inside(node: ast.AST, prefix: str) -> None:
        for one in ast.iter_child_nodes(node):
            if isinstance(one, _DEFS):
                name = prefix + one.name
                add(name, one)
                inside(one, name + ".")
            else:
                inside(one, prefix)

    for at, stmt in enumerate(tree.body):
        if isinstance(stmt, _DEFS):
            add(stmt.name, stmt)
            inside(stmt, stmt.name + ".")
        elif names := _assigned(stmt):
            for name in names:
                add(name, stmt)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                name = alias.asname or alias.name.split(".")[0]
                home = f"{'.' * stmt.level}{stmt.module or ''}:" if isinstance(stmt, ast.ImportFrom) else ""
                add(_IMPORT + name, ast.Constant(value=home + alias.name))
        elif not (at == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)):
            rest.append(stmt)
    said, names = zip(*map(_spell, rest), strict=True) if rest else ((), ())
    return found, "\n".join(said), frozenset().union(*names)


def changed_units(old: str, new: str) -> set[str] | None:
    """The units that differ between two versions of a module, or None when the whole module stands for the change."""
    before, after = units(old), units(new)
    if not old or not new or before is None or after is None or before[1] != after[1]:
        return None
    differ = {name for name in before[0].keys() | after[0].keys()
              if (a := before[0].get(name)) is None or (b := after[0].get(name)) is None or a.dump != b.dump}
    moved = {name.removeprefix(_IMPORT) for name in differ if name.startswith(_IMPORT) and name in before[0] and name in after[0]}
    differ |= {name for name, one in after[0].items() if moved & one.names and not name.startswith(_IMPORT)}
    return {name for name in differ if not name.startswith(_IMPORT) or name not in after[0]}


def _with_docs(tree: ast.Module):
    """*tree*'s definitions at every depth and the module itself, each for _spell."""
    yield tree
    yield from (one for one in ast.walk(tree) if isinstance(one, _DEFS))


def _called(name: str) -> str:
    """The name others use for the unit *name*: the class for one of its special methods."""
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
                 tests: Tests, before: dict[str, str] | None = None, extra: int = 0) -> None:
        self.sources, self.read, self.importers, self.tests, self.extra = sources, read, importers, tests, extra
        self.before = before or {}
        self._used = functools.cache(self._used_in)
        self._near = functools.cache(self._tests_near)
        self.users = functools.cache(self._units_using)
        self._words = {test: frozenset(_WORD.findall(tests.text(test))) for test in tests.files}

    @functools.cached_property
    def _homes(self) -> dict[str, int]:
        """In how many modules each name is defined."""
        count: dict[str, int] = {}
        for rel in self.sources.values():
            for name in {m[1] or m[2] for m in _DEFINED.finditer(self.read(rel))}:
                count[name] = count.get(name, 0) + 1
        return count

    def _used_in(self, test: str) -> frozenset[str]:
        """The names the test file uses outside its comments and docstrings."""
        try:
            tree = ast.parse(self.tests.text(test))
        except (SyntaxError, ValueError):
            return self._words[test]
        return frozenset().union(*(names for _, names in map(_spell, _with_docs(tree))))

    def _tests_near(self, mod: str) -> frozenset[str]:
        """The test files that import or name *mod*, or import a module that imports it."""
        close = {mod, *self.importers(mod)}
        return frozenset(test for test in self.tests.files
                         if self.tests.imports[test] & close or mod in self.tests.text(test))

    def spelling(self, mod: str, unit: str) -> dict[str, str]:
        name = _called(unit)
        near = self._near(mod)
        alone = self._homes.get(name, 0) <= 1 and len(name) > 5
        return {test: f"names {name} of {mod}" for test in self.tests.files
                if name in self._words[test] and (test in near or alone) and name in self._used(test)}

    def answering(self, mod: str, unit: str, routes: tuple[str, ...]) -> dict[str, str]:
        return {test: f"names route {route} of {mod}" for route in routes if len(route) > 1 for test in self.tests.files
                if route in self.tests.text(test)}

    def _units_using(self, mod: str, unit: str) -> frozenset[tuple[str, str]]:
        """The units that use *unit* of *mod*; the name "" is the module's other statements."""
        name = _called(unit)
        found = set()
        for home in {mod, *self.importers(mod)}:
            read = units(self.read(self.sources[home]))
            if read is None:
                continue
            found.update((home, other) for other, one in read[0].items()
                         if name in one.names and (home, other) != (mod, unit) and not other.startswith(_IMPORT))
            if name in read[2]:
                found.add((home, ""))
        if "." in unit:
            parent = unit.rsplit(".", 1)[0]
            read = units(self.read(self.sources[mod]))
            if read and parent in read[0] and not found:
                found.add((mod, parent))
        return frozenset(found)

    def _routes_of(self, mod: str, unit: str) -> tuple[str, ...]:
        for source in (self.read(self.sources[mod]), self.before.get(mod, "")):
            if (found := units(source)) and unit in found[0]:
                return found[0][unit].routes
        return ()

    def reach(self, mod: str, unit: str) -> dict[str, str]:
        """``{test file: reason}`` for the change of *unit* of *mod*."""
        if unit.startswith(_IMPORT):
            spelled = {f"{home}.{unit.removeprefix(_IMPORT)}" for home in (mod, mod.rsplit(".", 1)[-1])}
            return {test: f"names {unit.removeprefix(_IMPORT)} of {mod}" for test in self.tests.files
                    if any(name in self.tests.text(test) for name in spelled)}
        found: dict[str, str] = {}
        seen, open_ = {(mod, unit)}, [(mod, unit, 0)]
        while open_:
            above: list[tuple[str, str, int]] = []
            for home, name, more in open_:
                if not name:
                    continue
                routes = self._routes_of(home, name)
                here = self.answering(home, name, routes) if routes else self.spelling(home, name)
                for test, why in here.items():
                    found.setdefault(test, why if (home, name) == (mod, unit) else f"{why}, which uses {_called(unit)}")
                if routes or (here and more >= self.extra):
                    continue
                for user in self.users(home, name):
                    if user not in seen:
                        seen.add(user)
                        above.append((*user, more + bool(here)))
            open_ = above
        if not found:
            found.update({test: f"imports or names {mod}" for test in self.tests.files
                          if mod in self.tests.imports[test] or mod in self.tests.text(test)})
        return found
