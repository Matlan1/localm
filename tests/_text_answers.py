# SPDX-License-Identifier: AGPL-3.0-or-later
"""What scripts/affected_tests.py works out from the text of a file alone, once per process.

Each test loads its own copy of the script, so that it can replace parts of it, and
builds its own graph of the source tree. `share` has the copies use one store for the
answers that need the text parsed. An answer belongs to the text itself, so a changed
text is worked out anew, and it is a frozenset, so no test can change it for the next.
"""
from __future__ import annotations

import hashlib

_FUNCTIONS = ("imported_names", "named_distributions", "route_prefixes")
_answers: dict[tuple, frozenset[str]] = {}


def share(script):
    """*script*, a freshly loaded copy of the module, with its answers shared."""
    for name in _FUNCTIONS:
        setattr(script, name, _shared(script, name, getattr(script, name)))
    return script


def _shared(script, name: str, work):
    constants = [n for n in work.__code__.co_names if n.isupper() and hasattr(script, n)]

    def answer(source: str, *rest) -> frozenset[str]:
        text = hashlib.sha256(source.encode("utf-8", "surrogatepass")).digest()
        key = (name, text, rest, tuple(repr(getattr(script, c)) for c in constants))
        if key not in _answers:
            _answers[key] = frozenset(work(source, *rest))
        return _answers[key]
    return answer
