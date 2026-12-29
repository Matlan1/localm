# SPDX-License-Identifier: AGPL-3.0-or-later
"""The mistakes in a Python text that break it when it runs, or that cannot be meant: 18 of the
things pyflakes finds, under the names ruff gives them.

Needs pyflakes and the standard library alone. ``pycheck`` runs this file as a program with
``-I -B -S`` and the folder pyflakes lies in as its argument. It then answers each JSON request
on a line of stdin (the arguments of :func:`mistakes`) with one line: ``{"ok": true, "found":
[[line, rule, message], ...]}``, or ``{"ok": false, "msg": ...}`` for a text it cannot read."""

from __future__ import annotations

import ast
import io
import json
import os
import re
import sys
import tokenize

RULES = {
    "UndefinedName": "F821", "UndefinedLocal": "F823", "PercentFormatInvalidFormat": "F501", "PercentFormatExpectedMapping": "F502",
    "PercentFormatExpectedSequence": "F503", "PercentFormatMissingArgument": "F505", "PercentFormatMixedPositionalAndNamed": "F506",
    "PercentFormatPositionalCountMismatch": "F507", "PercentFormatStarRequiresSequence": "F508",
    "PercentFormatUnsupportedFormatCharacter": "F509", "StringDotFormatInvalidFormat": "F521", "StringDotFormatMissingArgument": "F524",
    "StringDotFormatMixingAutomatic": "F525", "AssertTuple": "F631", "IsLiteral": "F632", "InvalidPrintSyntax": "F633", "IfTuple": "F634",
    "RaiseNotImplemented": "F901"}
# The names the module site adds to the built-in ones. The checker process runs without it.
_SITE_NAMES = ("copyright", "credits", "exit", "help", "license", "quit")
# The built-in names a Python version has besides those of the version before.
_NAMES_SINCE = {(3, 13): ("PythonFinalizationError",),
                (3, 15): ("ImportCycleError", "__lazy_import__", "frozendict", "sentinel")}
_DEFERRED = (3, 14)          # the first version that reads annotations only when they are asked for
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_BLOCKS = (*_LOOPS, ast.Match, ast.With, ast.AsyncWith)
_RUFF = re.compile(r"#\s*ruff\s*:\s*(?P<what>ignore|file-ignore|disable)\s*\[(?P<codes>[^\]#]*)\]", re.I)
_NOQA = re.compile(r"#\s*(?P<file>(?:ruff|flake8)\s*:\s*)?noqa(?:\s*:\s*(?P<codes>[A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*))?", re.I)


def _switched_off(src: str) -> list[tuple[int, int, str]]:
    """``(first line, last line, rules)`` of each ``noqa`` comment and each ``ruff:`` comment that ignores
    or disables rules, "" for every rule. One behind a text or a statement of several lines covers all of
    them, a ``ruff: ignore`` on a line of its own the next statement; a disabled rule stays so to the end."""
    marks, texts, starts, lines, waiting = [], {}, [], src.split("\n"), []

    def begin(line: int) -> int:
        line = texts.get(line, line)
        while line > 1 and lines[line - 2].endswith("\\"):
            line = texts.get(line - 1, line - 1)
        return line
    for token in tokenize.generate_tokens(io.StringIO(src).readline):
        kind, line = tokenize.tok_name[token.type], token.end[0]
        if kind.endswith("STRING_START"):
            starts.append(token.start[0])
        elif kind == "STRING" or kind.endswith("STRING_END"):
            texts[line] = min(texts.get(line, line), token.start[0] if kind == "STRING" else starts.pop())
        elif kind == "NEWLINE":
            marks += [(first, line, codes) for first, codes in waiting]
            waiting = []
        elif kind == "COMMENT" and _RUFF.search(token.string):
            for what, codes in ((m["what"].lower(), m["codes"].upper()) for m in _RUFF.finditer(token.string)):
                if what == "ignore" and not token.line[:token.start[1]].strip():
                    waiting.append((line, codes))
                else:
                    marks.append({"ignore": (begin(line), line), "disable": (line, sys.maxsize)}.get(what, (0, sys.maxsize)) + (codes,))
        elif kind == "COMMENT" and (m := _NOQA.search(token.string)):
            first, last = (0, sys.maxsize) if m["file"] else (begin(line), line)
            marks.append((first, last, (m["codes"] or "").upper()))
    return marks


def _own(statement) -> set[int]:
    """The ``id`` of each name in *statement* that a comprehension sets for itself."""
    return {id(n) for one in ast.walk(statement) if isinstance(one, ast.comprehension) for n in ast.walk(one.target)}


def _needs(statement) -> set[str]:
    """The names *statement* reads each time it runs: not those it reads in one case only, nor those that a
    comprehension in it sets for itself."""
    names, parts, own = set(), [statement], _own(statement)
    if isinstance(statement, ast.AugAssign) and isinstance(statement.target, ast.Name):
        names.add(statement.target.id)
    while parts:
        node = parts.pop()
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
        elif isinstance(node, ast.IfExp):
            names |= _needs(node.body) & _needs(node.orelse)
        parts += ([node.test] if isinstance(node, ast.IfExp) else node.values[:1] if isinstance(node, ast.BoolOp)
                  else [] if isinstance(node, ast.Lambda) else ast.iter_child_nodes(node))
    return names - {n.id for n in ast.walk(statement) if id(n) in own and isinstance(n, ast.Name)}


def _set_in(loop):
    """The names that the body of *loop* sets in a statement that does not need them itself."""
    done = set()
    for node in (n for part in loop.body for n in ast.walk(part)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield from (a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.stmt) and not hasattr(node, "body") and not isinstance(node, ast.Match):
            names, own = [n for n in ast.walk(node) if isinstance(n, ast.Name)], _own(node)
            done.update(map(id, names))
            yield from {n.id for n in names if isinstance(n.ctx, ast.Store) and id(n) not in own} - _needs(node)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and id(node) not in done:
            yield node.id
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name


def _may_be_there(tree: ast.Module):
    """Whether the name *name* used at *line* can have a value although pyflakes sees none: ``(name, line) -> bool``.
    So it is where a NameError is caught by name, for a name that the same loop sets without needing it or that is
    deleted in a loop, a ``match`` or a ``with``, for one that stands only in a text such as a quoted type, for ``_``,
    and in a text that makes names with ``exec`` or ``globals``."""
    caught, loops, used, deleted, made = [], {}, set(), {"_"}, False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add((node.id, node.lineno))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("exec", "globals"):
            made = True
        elif isinstance(node, (ast.Try, ast.TryStar, ast.With)):
            catching = [h.type for h in node.handlers if h.type] if not isinstance(node, ast.With) else [i.context_expr for i in node.items]
            if any(getattr(n, "id", getattr(n, "attr", "")) in ("NameError", "UnboundLocalError") for one in catching for n in ast.walk(one)):
                caught.append((node.lineno, node.body[-1].end_lineno))
        if isinstance(node, _BLOCKS):
            deleted |= {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del)}
        if isinstance(node, _LOOPS):
            for name in _set_in(node):
                loops.setdefault(name, []).append((max(node.body[0].lineno, node.lineno + 1), node.end_lineno))

    def there(name: str, line: int) -> bool:
        return (made or name in deleted or (name, line) not in used or any(first <= line <= last for first, last in caught)
                or any(first <= line <= last for first, last in loops.get(name, ())))
    return there


def _counted(tree: ast.Module) -> set[tuple[int, int]]:
    """The places of each ``%`` whose right side is a tuple with something in it or a dictionary."""
    return {(node.lineno, node.col_offset) for node in ast.walk(tree) if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod)
            and (isinstance(node.right, ast.Dict) or isinstance(node.right, ast.Tuple) and node.right.elts)}


def mistakes(src: str, name: str = "x.py", version=None) -> list[tuple[int, str, str]]:
    """``(line, rule, message)`` of each mistake in *src*, the text of the file *name*, by line. *version* is the
    Python ``(3, 14)`` the text is for: where it is later than the running one, its built-in names count and annotations
    are read the way it does. Raises what ``ast.parse`` raises for a text it cannot read."""
    from pyflakes import checker
    tree = ast.parse(src, name)
    here, known = sys.version_info[:2], set(_SITE_NAMES)
    if version and tuple(version) > here:
        known |= {word for since, words in _NAMES_SINCE.items() if here < since <= tuple(version) for word in words}
        if here < _DEFERRED <= tuple(version):
            tree.body.insert(0, ast.ImportFrom("__future__", [ast.alias("annotations", None, lineno=1, col_offset=0)], 0,
                                               lineno=1, col_offset=0))
    off, there, counted = _switched_off(src), _may_be_there(tree), _counted(tree)
    found = set()
    for m in checker.Checker(tree, filename=name, builtins=known).messages:
        rule = RULES.get(type(m).__name__)
        said = m.message_args if isinstance(m.message_args, tuple) else (m.message_args,)
        if (rule is None or rule in ("F821", "F823") and there(str(said[0]), m.lineno)
                or rule in ("F502", "F503", "F507") and (m.lineno, m.col) not in counted):
            continue
        found.add((m.lineno, rule, m.message % said))
    return sorted(one for one in found if not any(
        first <= one[0] <= last and (not codes or one[1] in codes) for first, last, codes in off))


def _serve() -> None:
    for variable in [v for v in os.environ if v.upper().startswith("PYFLAKES_")]:
        del os.environ[variable]
    sys.path.append(sys.argv[1])
    for line in sys.stdin:
        try:
            answer = {"ok": True, "found": mistakes(**json.loads(line))}
        except Exception as e:                                     # noqa: BLE001
            answer = {"ok": False, "msg": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    _serve()
