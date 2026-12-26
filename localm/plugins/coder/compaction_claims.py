# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a compaction summary may say as fact.

A summary is written by the model, so a line of it that says work is done, works
or passes is a claim. :func:`mark_claims` tags each such line, checks the files it
names against the files the harness recorded as changed, and checks a "tests pass"
against the last test run the harness read.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

_PATH = re.compile(
    r"(?<![\w/.\\-])((?:[\w.-]+[/\\])*[\w.-]+\.(?:py|mjs|cjs|jsx|tsx|js|ts|json|toml|md|txt|yml|yaml|cfg|ini|rs|go|java|c|cpp|h|css|html|sh|bat))\b")
_CHANGE_CLAIM = re.compile(
    r"\b(?:creat(?:ed|es)|add(?:ed|s)|modif(?:ied|ies)|chang(?:ed|es)|updat(?:ed|es)|"
    r"implement(?:ed|s)|fix(?:ed|es)|wr(?:ote|itten)|edit(?:ed|s)|refactor(?:ed|s)|"
    r"remov(?:ed|es)|renam(?:ed|es))\b", re.IGNORECASE)
_DONE_CLAIM = re.compile(
    r"\b(?:done|complete[d]?|works?|working|implemented|handled|finished|resolved|"
    r"safeguard|in place|ready)\b", re.IGNORECASE)
_PASS_CLAIM = re.compile(
    r"\b(?:tests?\s+(?:all\s+)?pass(?:es|ed|ing)?|all\s+tests\s+pass|passes|passing|"
    r"verified|green)\b", re.IGNORECASE)

_MARK = re.compile(r"(?<!\s)\s*\[(?:claim|not confirmed:(?:(?!\[not confirmed:)[^\]])*)\]\s*$")

CLAIM_NOTE = (
    "(Written by the model from the earlier part of the session. A line that says work "
    "is done, works or passes is a claim, marked [claim]; the working state below was "
    "recorded by the harness and is the fact.)")


def _norm(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def mark_claims(summary: str, changed: Iterable[str],
                last_test_state: Optional[str]) -> str:
    """*summary* with its done-claims marked. Each line that says work is done,
    works or passes ends in ``[claim]``; a line that says a file was created or
    changed, for a file the harness recorded no change to (*changed*, paths
    relative to the project), ends in ``[not confirmed: no change to <file> is
    recorded]``; a line that says tests pass while the last test run the harness
    read (*last_test_state*: ``passed``, ``failed``, ...; None when none ran) did
    not pass ends in ``[not confirmed: <the last run's state>]``."""
    recorded = {_norm(p) for p in changed}
    out = []
    for line in (summary or "").split("\n"):
        line = _MARK.sub("", line)
        notes = []
        if line.lstrip().startswith(("- ", "* ")):
            paths = [_norm(p) for p in _PATH.findall(line)]
            if _CHANGE_CLAIM.search(line):
                unrecorded = [p for p in paths
                              if not any(r == p or r.endswith("/" + p) for r in recorded)]
                if unrecorded:
                    notes.append("not confirmed: no change to "
                                 + ", ".join(unrecorded[:3]) + " is recorded")
            if _PASS_CLAIM.search(line) and last_test_state != "passed":
                notes.append("not confirmed: the last test run "
                             + (f"was {last_test_state}" if last_test_state else "was never read"))
            if not notes and (_DONE_CLAIM.search(line) or _CHANGE_CLAIM.search(line)
                              or _PASS_CLAIM.search(line)):
                notes.append("claim")
        out.append(line + (f" [{'; '.join(notes)}]" if notes else ""))
    return "\n".join(out)
