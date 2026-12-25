# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the output of a test run shows about the tests that did not fail: their names, and the numbers of its total lines."""

from __future__ import annotations

import re
from typing import NamedTuple

from .failure_report import _ANSI, _LINE_MAX, _name


class Shown(NamedTuple):
    """*passed* and *skipped* are names as ``failure_report.failing_ids`` gives them. *red*, *green* and
    *left* are the failed, passed and skipped tests the total lines count, all of them together, *all* is
    their sum. *whole* is True when every counted test has a line with its name."""
    passed: frozenset
    skipped: frozenset
    red: int
    green: int
    left: int
    whole: bool

    @property
    def all(self) -> int:
        return self.red + self.green + self.left


# The line of one test: its name and how it ended.
_ONE_TEST = re.compile("|".join((
    r"^(?P<pytest>\S+::\S.*?) (?P<pytest_end>PASSED|SKIPPED|FAILED|ERROR)(?: \(.*\))?(?: +\[ *\d+%\])?$",
    r"^\[gw\d+\] \[ *\d+%\] (?P<xdist_end>PASSED|SKIPPED|FAILED|ERROR) (?P<xdist>\S+::\S.*)$",
    r"^(?P<unittest>\w+ \([\w.]+\)) \.\.\. (?P<unittest_end>ok|skipped|FAIL|ERROR)\b.*$",
    r"^test (?P<cargo>\S.*?)(?: - (?:should panic|compile fail|compile))? \.\.\. (?P<cargo_end>ok|ignored|FAILED)(?:,.*)?$",
    r"^ +(?P<nextest_end>PASS|FLAKY \d+/\d+|SKIP|FAIL) \[[^\]]*\] +(?:\([ \d]+/\d+\) +)?(?P<nextest>\S.*)$",
    r"^ *\d+/\d+ Test +#\d+: (?P<ctest>\S+(?: [^ .]\S*)*) \.*(?: *\*\*\*| +)(?P<ctest_end>Passed|Skipped|Not Run \(Disabled\)|[A-Z]\w+).*$",
    r"^ *\d+/\d+ (?P<meson>\S+(?: \S+)*?) +(?P<meson_end>OK|SKIP|FAIL|ERROR|TIMEOUT) +[\d.]+s.*$",
    r"^ *--- (?P<go_end>PASS|SKIP|FAIL): (?P<go>\S+)(?: \(.*\))?$",
    r"^  (?P<dotnet_end>Passed|Skipped|Failed) (?P<dotnet>\S.*) \[(?:< )?[\d.,]+ (?:ms|s|m|h)\b.*\]$",
    r"^\s*(?P<node_end>\u2714|\ufe63) (?P<node>.+?)(?: \([\d.]+ms\))?(?: # (?:SKIP|TODO).*)?$")))
_ENDED_WELL = ("PASS", "ok", "OK", "FLAKY", "Passed", "\u2714")
_LEFT_OUT = ("SKIP", "skipped", "ignored", "Skipped", "Not Run (Disabled)", "\ufe63")

# A line with the numbers of a whole run or of one of its parts.
_TOTAL = re.compile(
    r"^(?:=+ )?\d+ (?:passed|failed|skipped|errors?|deselected|xfailed|xpassed)\b.* in [\d.:]+ ?s\b"   # pytest
    r"|^Ran \d+ tests? in |^(?:OK|FAILED) \(.*=\d+\)$"                                  # unittest
    r"|^test result: |^ +Summary \[|^\d+% tests passed\b|^(?:Ok|Fail|Skipped|Timeout): +\d+ *$"
    r"|^(?:\[\w+\] )?Tests run: \d+, (?!.*Time elapsed)|^\S+!\s+[-:] +\S+: +\d+, "      # Maven, .NET
    r"|^\d+ tests? completed, |^Tests: +\d+|^ +Tests +\d+ |^ +\d+ (?:passing|failing|pending)\b"
    r"|^\d+ examples?, |^(?:\u2139|#) (?:pass|fail|skipped|todo) \d+$")
_ALL = re.compile(r"\bRan (\d+) tests? in|Tests run: (\d+)|out of (\d+)|^(\d+) (?:examples?|tests? completed),|^Tests: (\d+), Assertions")
_WORDS = {
    "red": "failed|failing|failures?|errors?|fail|timeout",
    "green": "passed|passing|pass|ok",
    "left": "skipped|ignored|pending|todo"}
_NUMBERS = {
    what: re.compile(rf"(?<![\w.])(\d+) +(?:tests? +)?(?:{words})\b|(?<![\w])(?:{words})(?:[:=] *| )(\d+)\b", re.IGNORECASE)
    for what, words in _WORDS.items()}


def shown_tests(text: str) -> Shown:
    """Read the output *text* of a test run."""
    ended: dict[bool, set[str]] = {True: set(), False: set()}
    sums, counted, listed = dict.fromkeys(_NUMBERS, 0), 0, 0
    for line in _ANSI.sub("", text or "").splitlines():
        line = line.rstrip()
        if len(line) > _LINE_MAX:
            continue
        if found := _ONE_TEST.match(line):
            said = {key: value for key, value in found.groupdict().items() if value is not None}
            end = next(value for key, value in said.items() if key.endswith("_end"))
            name = _name(next(value for key, value in said.items() if not key.endswith("_end")))
            listed += 1
            if end.startswith(_ENDED_WELL) or end.startswith(_LEFT_OUT):
                ended[end.startswith(_ENDED_WELL)].add(name)
        elif _TOTAL.match(line):
            for what, pattern in _NUMBERS.items():
                sums[what] += sum(int(a or b) for a, b in pattern.findall(line))
            counted += sum(int(next(filter(None, found))) for found in _ALL.findall(line))
    green = max(sums["green"], counted - sums["red"] - sums["left"])
    total = sums["red"] + green + sums["left"]
    if not total and "=== RUN " in (text or ""):          # go test -v has no total line
        total = len(re.findall(r"^=== RUN ", text, re.MULTILINE))
    return Shown(frozenset(ended[True]), frozenset(ended[False]), sums["red"], green, sums["left"],
                 bool(total) and total == listed)
