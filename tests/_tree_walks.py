# SPDX-License-Identifier: AGPL-3.0-or-later
"""Find the directory walks a Python module makes over this checkout.

`tree_walks(source)` returns the (line, kind) of every place *source* lists a
folder of this checkout: `rglob`, `glob`, `iterdir` or `walk` on an anchored
path, `os.walk`, `os.listdir`, `os.scandir`, `glob.glob` or `glob.iglob` of
one, a `git ls-files` call given one, and a call into another module that is
handed an anchored folder (`mod.Analyzer(REPO)`), which is how a test runs a
script's own walk over the real tree.

A path is anchored when it derives from `__file__`, from the `__file__` or
`__path__` of a module of this repository, from an attribute of a module named
like a root (`cp.REPO`, `mod.ROOT`), from `importlib.resources.files` of a
package of this repository, or from a name, parameter, parameter default,
`self` attribute or function return value that is anchored. Derivation follows
`/`, `.parent`, `.parents[n]`, `Path()`, `str()`, `sorted()`, `os.path.join`
and the like, never an arbitrary call, so a value computed from an anchored
path (a subprocess result, a parsed file) is not anchored. Names resolve per
function scope; within one scope the analysis is flow-insensitive, so a name
bound once to an anchored path counts as anchored everywhere in that scope.
Stdlib only.
"""

from __future__ import annotations

import ast
import re

_SOURCE_ROOTS = ("localm", "scripts", "tests")
_WALK_METHODS = {"rglob", "glob", "iterdir", "walk"}
_WALK_FUNCTIONS = {("os", "walk"), ("os", "listdir"), ("os", "scandir"), ("glob", "glob"),
                   ("glob", "iglob")}
_ROOT_NAME = re.compile(r"^_*[A-Z_]*(REPO|ROOT|PKG|PACKAGE)[A-Z_]*$")
_PATH_PARENTS = {"parent", "parents"}
_PATH_WRAPPERS = {"Path", "PurePath", "PosixPath", "WindowsPath", "PurePosixPath", "str", "sorted",
                  "list", "tuple", "next", "iter", "reversed", "set", "frozenset"}
_PATH_METHODS = {"resolve", "absolute", "joinpath", "with_name", "with_suffix", "expanduser"}
_OS_PATH_FUNCTIONS = {"join", "dirname", "abspath", "realpath", "normpath"}
_NOT_A_CALLEE = {"self", "cls", "os", "pathlib", "shutil", "subprocess", "monkeypatch", "ap",
                 "parser"}
_NOT_A_WALK = {"relative_to", "is_relative_to", "setattr", "setenv", "add_argument", "startswith"}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_WALK_TOKEN = re.compile(r"\b(rglob|glob|iglob|iterdir|walk|listdir|scandir)\s*\(|ls-files"
                         r"|(REPO|ROOT|PKG|PACKAGE)\b")


def _bound_names(target: ast.AST):
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _bound_names(element)
    elif isinstance(target, ast.Starred):
        yield from _bound_names(target.value)


def _own_package_name(node: ast.AST) -> bool:
    return (isinstance(node, ast.Constant) and isinstance(node.value, str)
            and node.value.split(".", 1)[0] in _SOURCE_ROOTS)


def _a_folder(expr: ast.AST) -> bool:
    """Whether *expr* reads as a folder: a root-like name or attribute, a
    `.parent`, or a `/` join whose last literal part has no file suffix."""
    if isinstance(expr, ast.Name):
        return bool(_ROOT_NAME.match(expr.id))
    if isinstance(expr, ast.Attribute):
        return bool(_ROOT_NAME.match(expr.attr)) or expr.attr in _PATH_PARENTS
    if isinstance(expr, ast.Subscript):
        return _a_folder(expr.value)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        right = expr.right
        if isinstance(right, ast.Constant) and isinstance(right.value, str):
            return "." not in right.value.rsplit("/", 1)[-1]
        return False
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Name) and func.id in ("Path", "str") and expr.args:
            return _a_folder(expr.args[0])
        if isinstance(func, ast.Attribute) and func.attr == "resolve":
            return _a_folder(func.value)
    return False


class _TreeWalks:
    def __init__(self, tree: ast.Module) -> None:
        self.parent: dict[ast.AST, ast.AST] = {}
        self.assigned: dict[ast.AST, set[str]] = {}
        self.bindings: list[tuple[ast.AST, list[str], ast.AST]] = []
        self.attribute_bindings: list[tuple[ast.AST, str, ast.AST]] = []
        self.calls: list[tuple[ast.AST, ast.Call]] = []
        self.functions: dict[str, list[ast.AST]] = {}
        self.classes: dict[str, list[ast.AST]] = {}
        self.own: set[str] = set()
        self.tainted: set[tuple[ast.AST, str]] = set()
        self.tainted_attributes: set[str] = set()
        self.anchored_functions: set[str] = set()
        self._index(tree, tree)

    def _index(self, node: ast.AST, scope: ast.AST) -> None:
        self.assigned.setdefault(scope, set())
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, ast.ClassDef):
                self.assigned[scope].add(child.name)
                self.classes[child.name] = [
                    f for f in child.body
                    if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and f.name == "__init__"]
            if isinstance(child, _SCOPES):
                inner = child
                self.parent[child] = scope
                args = child.args
                self.assigned[child] = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs
                                        + [x for x in (args.vararg, args.kwarg) if x]}
                if not isinstance(child, ast.Lambda):
                    self.functions.setdefault(child.name, []).append(child)
                    self.assigned[scope].add(child.name)
                positional = args.posonlyargs + args.args
                for param, default in zip(positional[len(positional) - len(args.defaults):],
                                          args.defaults, strict=True):
                    self.bindings.append((child, [param.arg], default))
                for param, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
                    if default is not None:
                        self.bindings.append((child, [param.arg], default))
            pairs: list[tuple[ast.AST, ast.AST]] = []
            if isinstance(child, ast.Assign):
                pairs = [(t, child.value) for t in child.targets]
            elif isinstance(child, (ast.AnnAssign, ast.AugAssign)) and child.value is not None:
                pairs = [(child.target, child.value)]
            elif isinstance(child, (ast.For, ast.AsyncFor, ast.comprehension)):
                pairs = [(child.target, child.iter)]
            elif isinstance(child, ast.NamedExpr):
                pairs = [(child.target, child.value)]
            elif isinstance(child, ast.withitem) and child.optional_vars is not None:
                pairs = [(child.optional_vars, child.context_expr)]
            for target, value in pairs:
                if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                        and target.value.id in ("self", "cls")):
                    self.attribute_bindings.append((scope, target.attr, value))
                    continue
                names = list(_bound_names(target))
                self.assigned[scope].update(names)
                self.bindings.append((scope, names, value))
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                relative = isinstance(child, ast.ImportFrom) and child.level > 0
                for alias in child.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    self.assigned[scope].add(bound)
                    full = (child.module or "") if isinstance(child, ast.ImportFrom) else alias.name
                    if relative or full.split(".", 1)[0] in _SOURCE_ROOTS:
                        self.own.add(bound)
            if isinstance(child, ast.Call):
                self.calls.append((scope, child))
            self._index(child, inner)

    def _owner(self, scope: ast.AST, name: str) -> ast.AST:
        while name not in self.assigned.get(scope, ()) and scope in self.parent:
            scope = self.parent[scope]
        return scope

    def anchored(self, scope: ast.AST, expr: ast.AST) -> bool:
        """Whether *expr*, evaluated in *scope*, is a path inside this checkout."""
        def again(e: ast.AST) -> bool:
            return self.anchored(scope, e)

        if isinstance(expr, ast.Name):
            return expr.id == "__file__" or (self._owner(scope, expr.id), expr.id) in self.tainted
        if isinstance(expr, ast.Attribute):
            base = expr.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if expr.attr in ("__file__", "__path__"):
                return isinstance(base, ast.Name) and base.id in self.own
            if isinstance(expr.value, ast.Name):
                if expr.value.id in ("self", "cls"):
                    return expr.attr in self.tainted_attributes
                if _ROOT_NAME.match(expr.attr):
                    return True
            return expr.attr in _PATH_PARENTS and again(expr.value)
        if isinstance(expr, ast.Subscript):
            return again(expr.value)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
            return again(expr.left)
        if isinstance(expr, (ast.Tuple, ast.List, ast.Set)):
            return any(again(e) for e in expr.elts)
        if isinstance(expr, ast.Starred):
            return again(expr.value)
        if isinstance(expr, ast.IfExp):
            return again(expr.body) or again(expr.orelse)
        if isinstance(expr, ast.BoolOp):
            return any(again(v) for v in expr.values)
        if isinstance(expr, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return again(expr.elt)
        if not isinstance(expr, ast.Call):
            return False
        func = expr.func
        args = list(expr.args) + [k.value for k in expr.keywords]
        if isinstance(func, ast.Name):
            if func.id in self.anchored_functions:
                return True
            if func.id in _PATH_WRAPPERS:
                return any(again(x) for x in args)
            return func.id == "files" and bool(expr.args) and _own_package_name(expr.args[0])
        if isinstance(func, ast.Attribute):
            if func.attr == "files" and expr.args and _own_package_name(expr.args[0]):
                return True
            if (func.attr in _PATH_WRAPPERS and isinstance(func.value, ast.Name)
                    and func.value.id in ("pathlib", "builtins")):
                return any(again(x) for x in args)
            if func.attr in _PATH_METHODS or func.attr in _WALK_METHODS:
                return again(func.value)
            if (isinstance(func.value, ast.Attribute) and func.value.attr == "path"
                    and func.attr in _OS_PATH_FUNCTIONS):
                return any(again(x) for x in args)
        return False

    def _propagate(self) -> None:
        changed = True

        def mark(scope: ast.AST, name: str) -> None:
            nonlocal changed
            key = (self._owner(scope, name), name)
            if key not in self.tainted:
                self.tainted.add(key)
                changed = True

        while changed:
            changed = False
            for scope, names, value in self.bindings:
                if self.anchored(scope, value):
                    for name in names:
                        mark(scope, name)
            for scope, attr, value in self.attribute_bindings:
                if attr not in self.tainted_attributes and self.anchored(scope, value):
                    self.tainted_attributes.add(attr)
                    changed = True
            for name, defs in self.functions.items():
                if name in self.anchored_functions:
                    continue
                if any(isinstance(r, ast.Return) and r.value is not None and self.anchored(f, r.value)
                       for f in defs for r in ast.walk(f)):
                    self.anchored_functions.add(name)
                    changed = True
            for scope, call in self.calls:
                func = call.func
                if isinstance(func, ast.Name):
                    targets = [(f, 0) for f in self.functions.get(func.id, ())]
                    targets += [(f, 1) for f in self.classes.get(func.id, ())]
                elif (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                      and func.value.id in ("self", "cls")):
                    targets = [(f, 1) for f in self.functions.get(func.attr, ())]
                else:
                    continue
                for f, skip in targets:
                    params = [a.arg for a in f.args.posonlyargs + f.args.args][skip:]
                    for i, arg in enumerate(call.args):
                        if i < len(params) and self.anchored(scope, arg):
                            mark(f, params[i])
                    for kw in call.keywords:
                        if kw.arg and self.anchored(scope, kw.value):
                            mark(f, kw.arg)
            for defs in self.functions.values():
                for f in defs:
                    for a in f.args.posonlyargs + f.args.args + f.args.kwonlyargs:
                        if a.arg in self.anchored_functions:
                            mark(f, a.arg)

    def walks(self) -> list[tuple[int, str]]:
        self._propagate()
        found: list[tuple[int, str]] = []
        for scope, node in self.calls:
            func = node.func
            if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and (func.value.id, func.attr) in _WALK_FUNCTIONS):
                if node.args and self.anchored(scope, node.args[0]):
                    found.append((node.lineno, f"{func.value.id}.{func.attr}"))
                continue
            if isinstance(func, ast.Attribute) and func.attr in _WALK_METHODS \
                    and self.anchored(scope, func.value):
                found.append((node.lineno, func.attr))
                continue
            arguments = list(node.args) + [k.value for k in node.keywords]
            literals = [c.value for c in ast.walk(node) if isinstance(c, ast.Constant)]
            if "ls-files" in literals and any(self.anchored(scope, a) for a in arguments):
                found.append((node.lineno, "git ls-files"))
                continue
            if (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                    and func.value.id not in _NOT_A_CALLEE
                    and func.attr not in _PATH_METHODS | _WALK_METHODS | _PATH_WRAPPERS | _NOT_A_WALK
                    and not self.anchored(scope, func.value)
                    and any(_a_folder(a) and self.anchored(scope, a) for a in arguments)):
                found.append((node.lineno, f"hands a checkout folder to {func.value.id}.{func.attr}"))
        return sorted(set(found))


def tree_walks(source: str) -> list[tuple[int, str]]:
    """(line, kind) of every walk *source* makes over a folder of this
    checkout, in line order. Empty for source that does not parse."""
    if not _WALK_TOKEN.search(source):
        return []
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    return _TreeWalks(tree).walks()


def script_names(source: str) -> set[str]:
    """The file names ending in `.py` that *source* spells as a whole string
    literal or as the last part of one (`"scripts/x.py"`, `/ "x.py"`)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return set()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value.endswith(".py") and " " not in node.value:
            out.add(node.value.rsplit("/", 1)[-1])
    return out


_TESTS = (ast.FunctionDef, ast.AsyncFunctionDef)
_CHECKOUT_PACKAGES = ("tests", "scripts")
#: What a test that starts a Python of the checkout mentions.
_STARTS_PYTHON = {"executable", "selfcmd", "multiprocessing"}
#: Functions and names pytest applies to the tests of a class or module unasked.
_APPLIED = {"setup_method", "setup_class", "setup_function", "setup_module", "setUp", "setUpClass",
            "setUpModule", "pytestmark"}


class _Unit:
    """A function, or a statement outside of one: the names it binds, the names
    it mentions, and its nodes, with the decorators and bases of its class."""

    def __init__(self, node: ast.stmt, scope: str, header: list[ast.expr]):
        self.node = node
        self.nodes = [node, *header]
        self.qualname = f"{scope}{node.name}" if isinstance(node, _TESTS) else ""
        if isinstance(node, _TESTS):
            self.binds = {node.name}
            self.autouse = any("autouse" in ast.unparse(d) for d in node.decorator_list)
        else:
            self.binds = {n.id for n in ast.walk(node)
                          if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            self.binds |= {scope.rstrip(":").rsplit("::", 1)[-1]} if scope else set()
            self.autouse = False
        self.mentions = set()
        for n in (n for part in self.nodes for n in ast.walk(part)):
            if isinstance(n, ast.Name):
                self.mentions.add(n.id)
            elif isinstance(n, ast.Attribute):
                self.mentions.add(n.attr)
            elif isinstance(n, ast.arg):
                self.mentions.add(n.arg)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.isidentifier():
                self.mentions.add(n.value)
        self.is_test = bool(self.qualname) and self.qualname.rsplit("::", 1)[-1].startswith("test")
        if self.is_test:
            self.mentions |= _APPLIED
        self.first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


def _units(tree: ast.Module) -> list[_Unit]:
    units: list[_Unit] = []

    def add(body: list[ast.stmt], scope: str, header: list[ast.expr]) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                add(node.body, f"{scope}{node.name}::", [*header, *node.decorator_list, *node.bases])
            elif not isinstance(node, (ast.Import, ast.ImportFrom)):
                units.append(_Unit(node, scope, header))
    add(tree.body, "", [])
    return units


def _has_tests_without_a_name_here(tree: ast.Module) -> bool:
    """Whether pytest finds tests in the file that `_units` does not name: under
    an `if` or `try` outside of a function, or inherited by a test class."""
    def in_blocks(body: list[ast.stmt]) -> bool:
        for node in body:
            if isinstance(node, ast.ClassDef):
                bases = {ast.unparse(b).rsplit(".", 1)[-1] for b in node.bases}
                if node.name.startswith("Test") and bases - {"object", "TestCase"} or in_blocks(node.body):
                    return True
            elif not isinstance(node, _TESTS) and any(
                    isinstance(n, (*_TESTS, ast.ClassDef)) and n.name.lower().startswith("test")
                    for n in ast.walk(node)):
                return True
        return False
    return in_blocks(tree.body)


def _checkout_imports(tree: ast.Module) -> set[str]:
    """The names a module imports from tests/ or scripts/."""
    return {(a.asname or a.name).split(".")[0] for n in ast.walk(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names
            if _of_the_checkout(getattr(n, "module", None) or a.name)}


def _names_a_checkout_path(node: ast.AST) -> bool:
    return any((isinstance(n, ast.Name) and n.id == "__file__")
               or (isinstance(n, ast.Attribute) and n.attr in ("__file__", "__path__"))
               or (isinstance(n, ast.Constant) and n.value == "ls-files") for n in ast.walk(node))


def _of_the_checkout(module: str) -> bool:
    """Whether an imported *module* is one of tests/ or scripts/, by package or
    as a tests/ helper imported by its bare name."""
    return (module.split(".")[0] in _CHECKOUT_PACKAGES
            or (module.startswith("_") and module != "__future__"))


def _reading(tree: ast.Module, source: str, imported: set[str]) -> tuple[set[_Unit], list[_Unit]]:
    """``(units that reach the checkout, all units)`` of a module, where a name
    in *imported* or a started Python reaches it too."""
    walks = [line for line, _kind in tree_walks(source)]
    units = _units(tree)
    reading = {u for u in units if _names_a_checkout_path(u.node) or u.mentions & (imported | _STARTS_PYTHON)
               or any(u.first <= line <= (u.node.end_lineno or 0) for line in walks)}
    while True:
        names = {name for u in reading for name in u.binds}
        more = {u for u in units if u not in reading and u.mentions & names}
        if not more:
            return reading, units
        reading |= more


def reading_fixtures(source: str) -> set[str]:
    """The fixtures of a conftest.py that can read the checkout."""
    reading, _units_of_it = _reading(ast.parse(source), source, set())
    return {u.qualname for u in reading if u.qualname
            and any("fixture" in ast.unparse(d) for d in u.node.decorator_list)}


def reading_tests(source: str) -> tuple[set[str], set[str]]:
    """``(tests that can read the checkout, all tests)`` of a test file, each as
    ``name`` or ``Class::name``. A test can read it when it reaches, through the
    file's own functions, fixtures and module-level names, a walk `tree_walks`
    finds, a path taken from `__file__`, a name imported from tests/ or scripts/,
    or a started Python. An automatic fixture that does makes it every test, and
    so do tests this cannot name. Not followed: a fixture of a conftest.py (see
    `reading_fixtures`) and a localm function that reads the checkout. A file
    that does not parse has none."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(), set()
    reading, units = _reading(tree, source, _checkout_imports(tree))
    every = {u.qualname for u in units if u.is_test}
    if any(u.autouse for u in reading) or _has_tests_without_a_name_here(tree):
        return every, every
    return {u.qualname for u in reading if u.is_test}, every


def walking_tests(source: str) -> set[str]:
    """The tests of a test file with a walk over the checkout in their own body."""
    lines = [line for line, _kind in tree_walks(source)]
    return {u.qualname for u in _units(ast.parse(source)) if u.is_test
            and any(u.first <= line <= (u.node.end_lineno or 0) for line in lines)}


_SYSTEM_ATTRIBUTES = {
    "read_bytes", "symlink_to", "is_symlink", "samefile", "chmod", "getencoding", "getpreferredencoding",
    "check_output", "Popen", "lstat"}
_OS_ATTRIBUTES = {"name", "sep", "altsep", "linesep", "environ", "stat", "access", "listdir", "walk", "scandir"}
_LISTINGS = {"rglob", "glob", "iterdir"}
#: Methods that only read a value: a localm constant they are called on runs nothing.
_VALUE_METHODS = {"items", "keys", "values", "splitlines", "finditer"}
#: Helpers of tests/ that only run or read what they are given.
_PLAIN_HELPERS = {"tests._one_scan", "tests._tree_walks"}


def system_signs(source: str, tests: set[str]) -> set[str]:
    """What in *tests*, and in the functions and names of the file they reach,
    can make the result differ from one system to another: the system's name, a
    started process but git, whose lists of the tracked files are the same everywhere, bytes and line ends, text without a stated encoding, file
    rights, links, path separators, a folder listing kept in its order, a call
    into localm, and a helper of tests/ or scripts/."""
    tree = ast.parse(source)
    units = _units(tree)
    localm_names, helpers = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                module, name = getattr(n, "module", None) or a.name, (a.asname or a.name).split(".")[0]
                if module.split(".")[0] == "localm":
                    localm_names.add(name)
                elif _of_the_checkout(module) and module not in _PLAIN_HELPERS:
                    helpers.add(name)
    reached = [u for u in units if u.qualname in tests]
    while True:
        names = {name for u in reached for name in u.mentions}
        more = [u for u in units if u not in reached and not u.is_test and u.binds & names]
        if not more:
            break
        reached += more
    signs: set[str] = set()
    git = {id(n) for u in reached for part in u.nodes for call in ast.walk(part) if _starts_git(call) for n in ast.walk(call)}
    for node in (n for u in reached for part in u.nodes for n in ast.walk(part)):
        if isinstance(node, ast.Name) and node.id in ("subprocess", "platform"):
            if id(node) not in git:
                signs.add(node.id)
        elif isinstance(node, ast.Name) and node.id in helpers:
            signs.add(f"the helper {node.id}")
        elif isinstance(node, ast.Constant) and node.value == "\\":
            signs.add("a backslash")
        elif isinstance(node, ast.Attribute):
            owner = node.value.id if isinstance(node.value, ast.Name) else ""
            if (node.attr in _SYSTEM_ATTRIBUTES or (owner == "os" and node.attr in _OS_ATTRIBUTES)
                    or (owner == "sys" and node.attr == "platform")):
                signs.add(f"{owner}.{node.attr}".lstrip("."))
        if isinstance(node, ast.Call):
            called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            owner = node.func
            while isinstance(owner, ast.Attribute):
                owner = owner.value
            if isinstance(owner, ast.Name) and owner.id in localm_names and called not in _VALUE_METHODS:
                signs.add(f"a call of localm's {called}")
            keywords = {k.arg for k in node.keywords}
            if "newline" in keywords:
                signs.add("newline=")
            if (called in ("read_text", "write_text", "open") and "encoding" not in keywords
                    and not (called == "read_text" and node.args)):
                signs.add(f"{called}() without an encoding")
            if called == "str" and any(isinstance(n, ast.Attribute) and n.attr == "relative_to"
                                       for a in node.args for n in ast.walk(a)):
                signs.add("str() of a relative path")
            if called in ("list", "tuple") and any(_is_listing(a) for a in node.args):
                signs.add("the order of a folder listing")
        if isinstance(node, ast.ListComp) and any(_is_listing(g.iter) for g in node.generators):
            signs.add("the order of a folder listing")
    return signs


def _starts_git(node: ast.AST) -> bool:
    """A call subprocess.run(["git", ...]) that lists tracked files or searches them."""
    return (isinstance(node, ast.Call) and ast.unparse(node.func) in ("subprocess.run", "subprocess.check_output")
            and bool(node.args) and isinstance(node.args[0], ast.List)
            and [e.value for e in node.args[0].elts[:1] if isinstance(e, ast.Constant)] == ["git"]
            and any(isinstance(e, ast.Constant) and e.value in ("ls-files", "grep") for e in node.args[0].elts))


def _is_listing(node: ast.AST) -> bool:
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr in _LISTINGS)
