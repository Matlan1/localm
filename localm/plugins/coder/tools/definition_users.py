# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which top-level names a Python edit removed, and where the project still imports
or uses them. Matching is done on the syntax tree (imports of the module, the name
used through a module alias, the name used in the changed file itself), not on
words, and the answer says how much of the project was searched."""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..indexer import _SKIP_DIRS

# Most Python files one search reads, the largest file it reads, and the most
# files it names.
SEARCH_FILE_LIMIT = 4000
SEARCH_BYTES_LIMIT = 1_000_000
USERS_NAMED = 8

_COMPOUND_BODIES = ("body", "orelse", "finalbody", "handlers")


def module_definitions(text: str) -> Optional[dict[str, str]]:
    """The names a Python module defines at its top level (functions, classes,
    assigned names), also inside ``if``, ``try``, ``with``, ``for`` and ``while``
    blocks at that level, mapped to what each is. None when *text* does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return None
    found: dict[str, str] = {}
    stack: list[ast.stmt] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            found[node.name] = "function"
        elif isinstance(node, ast.ClassDef):
            found[node.name] = "class"
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        found[name.id] = "module-level assignment"
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found[node.target.id] = "module-level assignment"
        else:
            for field_name in _COMPOUND_BODIES:
                for child in getattr(node, field_name, None) or []:
                    stack.append(child)
            for case in getattr(node, "cases", None) or []:
                stack.extend(case.body)
    return found


def dotted_module(rel: Path) -> str:
    """The dotted module name of the project file *rel* (relative to the root)."""
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _same_module(imported: str, target: str) -> bool:
    return bool(imported) and (imported == target or target.endswith("." + imported))


def _resolved_from(importer: Path, node: ast.ImportFrom) -> str:
    """The dotted module an ``ImportFrom`` of the file *importer* names."""
    module = node.module or ""
    if not node.level:
        return module
    package = list(importer.parent.parts)
    base = package[:len(package) - (node.level - 1)] if node.level > 1 else package
    return ".".join([*base, *([module] if module else [])])


@dataclass
class UserSearch:
    """What a search for the users of a removed name found and covered."""
    users: list[str] = field(default_factory=list)
    searched: int = 0
    truncated: bool = False
    unparsed: int = 0

    def coverage(self) -> str:
        """What was searched and what was not, in a sentence."""
        text = (f"{self.searched} Python file(s) of the project were searched for imports "
                "of the module and uses of the name; other languages, configuration, "
                "documents and dynamic access (getattr, strings) are not searched")
        if self.truncated:
            text += f"; the search stopped after {SEARCH_FILE_LIMIT} files, so more were not read"
        if self.unparsed:
            text += f"; {self.unparsed} file(s) could not be parsed"
        return text + "."


def _binds(function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda, name: str) -> bool:
    """True when the function or lambda *function* binds *name* itself: as a
    parameter, an assignment target, an import, or a nested definition."""
    args = function.args
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs,
              *([args.vararg] if args.vararg else []), *([args.kwarg] if args.kwarg else [])]
    if any(a.arg == name for a in params):
        return True
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store | ast.Del):
            return True
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) and node.name == name:
            return True
        if isinstance(node, ast.Import | ast.ImportFrom) and any(
                (a.asname or a.name.split(".")[0]) == name for a in node.names):
            return True
    return False


def _first_global_use(node: ast.AST, name: str) -> int:
    """The line of the first read of the module-level *name* below *node*, 0 when
    there is none; a function that binds the name itself is skipped."""
    if isinstance(node, ast.Name):
        return node.lineno if node.id == name and isinstance(node.ctx, ast.Load) else 0
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) and _binds(node, name):
        outer = [*getattr(node, "decorator_list", []), *node.args.defaults,
                 *[d for d in node.args.kw_defaults if d is not None]]
        return next((line for line in (_first_global_use(c, name) for c in outer) if line), 0)
    for child in ast.iter_child_nodes(node):
        line = _first_global_use(child, name)
        if line:
            return line
    return 0


def _file_users(tree: ast.AST, importer: Path, target: str, name: str) -> str:
    """How the parsed file *importer* uses *name* of the module *target*: "" when
    it does not, else ``line`` and a tag: ``:N (imports it)`` or ``:N (uses it)``."""
    star = False
    prefixes: set[str] = set()
    first_import = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _resolved_from(importer, node)
            for alias in node.names:
                if _same_module(module, target):
                    if alias.name == name:
                        first_import = first_import or node.lineno
                    elif alias.name == "*":
                        star = True
                elif _same_module(".".join(p for p in (module, alias.name) if p), target):
                    prefixes.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if _same_module(alias.name, target):
                    prefixes.add(alias.asname or alias.name)
    if first_import:
        return f":{first_import} (imports it)"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == name and prefixes:
            if _unparsed(node.value) in prefixes:
                return f":{node.lineno} (uses it)"
    if star:
        line = _first_global_use(tree, name)
        if line:
            return f":{line} (uses it through a star import)"
    return ""


def _unparsed(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except (ValueError, RecursionError):
        return ""


def find_users(cwd: Path, changed: Path, after: str, name: str) -> UserSearch:
    """Where *name*, removed from the module *changed* (now holding *after*), is
    still used: in the module itself, and in every other Python file of the
    project under *cwd* that imports the module or reaches the name through it."""
    result = UserSearch()
    try:
        rel = changed.relative_to(cwd)
    except ValueError:
        rel = Path(changed.name)
    target = dotted_module(rel)
    try:
        own = ast.parse(after)
    except (SyntaxError, ValueError, RecursionError):
        own = None
    line = _first_global_use(own, name) if own is not None else 0
    if line:
        result.users.append(f"{rel.as_posix()}:{line} (this file)")
    stack = [cwd]
    while stack:
        folder = stack.pop()
        try:
            entries = sorted(os.scandir(folder), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in _SKIP_DIRS and not entry.name.startswith("."):
                        stack.append(Path(entry.path))
                    continue
                if not entry.name.endswith(".py") or Path(entry.path) == changed:
                    continue
                if result.searched >= SEARCH_FILE_LIMIT:
                    result.truncated = True
                    continue
                result.searched += 1
                if entry.stat().st_size > SEARCH_BYTES_LIMIT:
                    continue
                text = Path(entry.path).read_text(encoding="utf-8", errors="replace")
                if name not in text:
                    continue
                try:
                    tree = ast.parse(text)
                except (SyntaxError, ValueError, RecursionError):
                    result.unparsed += 1
                    continue
                path = Path(entry.path).relative_to(cwd)
                how = _file_users(tree, path, target, name)
                if how:
                    result.users.append(path.as_posix() + how)
            except (OSError, ValueError):
                continue
    if len(result.users) > USERS_NAMED:
        extra = len(result.users) - USERS_NAMED
        result.users = result.users[:USERS_NAMED] + [f"{extra} more file(s)"]
    return result
