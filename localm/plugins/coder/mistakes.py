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
# The built-in names a Python version has besides those of the version before.
_NAMES_SINCE = {(3, 13): ("PythonFinalizationError",),
                (3, 15): ("ImportCycleError", "__lazy_import__", "frozendict", "sentinel")}
_DEFERRED = (3, 14)          # the first version that reads annotations only when they are asked for
_NOQA = re.compile(r"#\s*(?P<file>(?:ruff|flake8)\s*:\s*)?noqa(?:\s*:\s*(?P<codes>[A-Z]+[0-9]+(?:[,\s]+[A-Z]+[0-9]+)*))?", re.I)


def _switched_off(src: str) -> list[tuple[int, int, str]]:
    """``(first line, last line, rules)`` of each ``noqa`` comment, "" for every rule. One behind a
    text of several lines covers all of them."""
    marks, texts, starts = [], {}, []
    for token in tokenize.generate_tokens(io.StringIO(src).readline):
        kind, line = tokenize.tok_name[token.type], token.end[0]
        if kind.endswith("STRING_START"):
            starts.append(token.start[0])
        elif kind == "STRING" or kind.endswith("STRING_END"):
            texts[line] = min(texts.get(line, line), token.start[0] if kind == "STRING" else starts.pop())
        elif kind == "COMMENT" and (m := _NOQA.search(token.string)):
            first, last = (0, sys.maxsize) if m["file"] else (texts.get(line, line), line)
            marks.append((first, last, (m["codes"] or "").upper()))
    return marks


def mistakes(src: str, name: str = "x.py", version=None) -> list[tuple[int, str, str]]:
    """``(line, rule, message)`` of each mistake in *src*, the text of the file *name*, by line. *version* is the
    Python ``(3, 14)`` the text is for: where it is later than the running one, its built-in names count and annotations
    are read the way it does. Raises what ``ast.parse`` raises for a text it cannot read."""
    from pyflakes import checker
    tree = ast.parse(src, name)
    here, known = sys.version_info[:2], set()
    if version and tuple(version) > here:
        known = {word for since, words in _NAMES_SINCE.items() if here < since <= tuple(version) for word in words}
        if here < _DEFERRED <= tuple(version):
            tree.body.insert(0, ast.ImportFrom("__future__", [ast.alias("annotations", None, lineno=1, col_offset=0)], 0,
                                               lineno=1, col_offset=0))
    off = _switched_off(src)
    found = {(m.lineno, RULES[type(m).__name__], m.message % m.message_args)
             for m in checker.Checker(tree, filename=name, builtins=known or None).messages if type(m).__name__ in RULES}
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
