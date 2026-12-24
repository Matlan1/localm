# SPDX-License-Identifier: AGPL-3.0-or-later
"""What scripts/affected_tests.py works out from the text of a file alone, once per process.

Each test loads its own copy of the script, so that it can replace parts of it, and
builds its own graph of the source tree. `share` has the copies use one store for the
answers that need the text parsed. An answer belongs to the text itself, so a changed
text is worked out anew, and it is a frozenset, so no test can change it for the next.
"""
from __future__ import annotations

import hashlib
import inspect
import re

_FUNCTIONS = ("imported_names", "named_distributions", "route_prefixes")
_answers: dict[tuple, frozenset[str]] = {}


def share(script):
    """*script*, a freshly loaded copy of the module, with its answers shared."""
    for name in _FUNCTIONS:
        setattr(script, name, _shared(script, name, inspect.unwrap(getattr(script, name))))
    return script


def _value(part):
    """What stands in the key for *part*, a constant or function of the script: equal
    for two copies of the script, and different once one of them has it replaced."""
    if isinstance(part, re.Pattern):
        return part.pattern, part.flags
    return getattr(part, "__code__", None) or repr(part)


def _names(code) -> list[str]:
    """The names *code* uses, those of its lambdas and generator expressions too."""
    inner = [name for const in code.co_consts if inspect.iscode(const) for name in _names(const)]
    return [*code.co_names, *inner]


def _parts(script, work) -> list[str]:
    """The constants and functions of *script* that *work* uses, itself or through another function."""
    found: list[str] = []
    todo = _names(work.__code__)
    while todo:
        name = todo.pop()
        part = getattr(script, name, None)
        if name in found or not hasattr(script, name) or inspect.ismodule(part):
            continue
        found.append(name)
        todo += _names(part.__code__) if hasattr(part, "__code__") else []
    return sorted(found)


def _shared(script, name: str, work):
    parts = _parts(script, work)

    def answer(source: str, *rest) -> frozenset[str]:
        text = hashlib.sha256(source.encode("utf-8", "surrogatepass")).digest()
        key = (name, text, rest, tuple(_value(getattr(script, p)) for p in parts))
        if key not in _answers:
            _answers[key] = frozenset(work(source, *rest))
        return _answers[key]
    return answer
