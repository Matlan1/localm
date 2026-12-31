# SPDX-License-Identifier: AGPL-3.0-or-later
"""Path-aware glob scope matching: compile a gitignore/pathspec-style glob into a
full-relative-path regex, cached per scope. Used by the Agent scope enforcement."""

from __future__ import annotations

import re

from ..marks import stars_once

# Compiled scope patterns, keyed by the scope string.
_SCOPE_RE_CACHE: dict[str, re.Pattern[str]] = {}

def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """
    Compile a path-aware glob into a regex anchored to a full relative path.

    Semantics (gitignore / pathspec style), unlike plain ``fnmatch``:
      - ``*``  matches any run of characters WITHIN one path segment - it does
        NOT cross ``/``. So ``src/*.py`` matches ``src/a.py`` but not
        ``src/a/b.py``.
      - ``**`` matches across segments. ``**/`` matches any number of leading
        directories (including none); a trailing ``**`` matches the rest.
      - ``?``  matches a single non-``/`` character.
      - all other characters are matched literally.
    """
    i, n = 0, len(pattern)
    out = ["(?s:"]
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern[i:i + 2] == "**":
                j = i
                while j < n and pattern[j] == "*":
                    j += 1
                if pattern[j:j + 1] == "/":
                    # '**/' -> zero or more leading directory segments
                    out.append("(?:[^/]+/)*")
                    i = j + 1
                else:
                    out.append(".*")
                    i = j
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "/":
            out.append("/")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append(r")\Z")
    return re.compile(stars_once(out))

def _scope_pattern(scope: str) -> re.Pattern[str]:
    rx = _SCOPE_RE_CACHE.get(scope)
    if rx is None:
        rx = _glob_to_regex(scope)
        _SCOPE_RE_CACHE[scope] = rx
    return rx


def scope_place(scope: str, folder: str) -> frozenset:
    """How far into *scope* the relative path *folder* reaches. For two folders with the same
    answer the scope (:func:`_scope_pattern`) holds the same of the files below them."""
    steps = re.findall(r"\*{2,}/|\*{2,}|.", scope, re.S)

    def reached(places: set[tuple[int, bool]]) -> set[tuple[int, bool]]:
        """*places* and those behind a ``*`` or ``**`` that stands for nothing."""
        todo = list(places)
        while todo:
            at, within = todo.pop()
            if not within and at < len(steps) and steps[at][0] == "*" and (at + 1, False) not in places:
                places.add((at + 1, False))
                todo.append((at + 1, False))
        return places

    # A place is a step of the scope, and whether it is within a folder that "**/" stands for.
    places = reached({(0, False)})
    for char in folder and folder.rstrip("/") + "/":
        after: set[tuple[int, bool]] = set()
        for at, within in places:
            step = steps[at] if at < len(steps) else ""
            if step.startswith("**"):
                if not step.endswith("/"):
                    after.add((at, False))
                elif char != "/" or within:
                    after.add((at, char != "/"))
            elif step == "*":
                if char != "/":
                    after.add((at, False))
            elif step == char or step == "?" and char != "/":
                after.add((at + 1, False))
        places = reached(after)
    return frozenset(places)


def _leads_to_scope(scope: str, rel: str) -> bool:
    """Whether a file of *scope* may lie under the folder *rel* or be found by the glob *rel*."""
    steps = scope.replace("\\", "/").split("/")
    for at, (step, part) in enumerate(zip(steps, filter(None, rel.split("/")), strict=False), 1):
        if "**" in step or {"*", "?"} & set(part):
            return True
        if at == len(steps) or not _scope_pattern(step).match(part):
            return False
    return True
