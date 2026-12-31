# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the output of a test run shows test by test: how each named one ended, and the numbers of its total lines."""

from __future__ import annotations

import re
from typing import NamedTuple

from .failure_report import _ANSI, _LINE_MAX, _name


class Shown(NamedTuple):
    """*passed*, *skipped* and *failed* are names of single tests as ``failure_report.failing_ids`` gives them. *red*, *green* and
    *left* are the failed, passed and skipped tests the total lines count, all of them together, *all* is
    the number they give for all tests or that sum, *parts* how many such lines there are (one for each project or program).
    *empty* are Go packages in which no test ran. *whole* is True when every test has a line with its name and none was
    deselected or expected to fail."""
    passed: frozenset
    skipped: frozenset
    failed: frozenset
    red: int
    green: int
    left: int
    all: int
    whole: bool
    parts: int
    empty: frozenset


# The line of one test: its name and how it ended.
_PYTEST_TEST = re.compile(
    r"^(?P<pytest>(?>\S+?::)\S.*?) (?P<pytest_end>PASSED|SKIPPED|FAILED|ERROR)(?: \(.*\))?(?: +\[ *\d+%\])?$"
    r"|^\[gw\d+\] \[ *\d+%\] (?P<xdist_end>PASSED|SKIPPED|FAILED|ERROR) (?P<xdist>\S+::\S.*)$")
_PYTEST_END = re.compile(r"\b(?:PASSED|SKIPPED|FAILED|ERROR)\b")
_ONE_TEST = re.compile("|".join((
    r"^(?P<unittest>\w+ \([\w.]+\)) \.\.\. (?P<unittest_end>ok|skipped|FAIL|ERROR)\b.*$",
    r"^test (?P<cargo>\S.*?)(?: - (?:should panic|compile fail|compile))? \.\.\. (?P<cargo_end>ok|ignored|FAILED)(?:,.*)?$",
    r"^ +(?P<nextest_end>PASS|FLAKY \d+/\d+|SKIP|FAIL) \[[^\]]*\] +(?:\([ \d]+/\d+\) +)?(?P<nextest>\S.*)$",
    r"^ *\d+/\d+ Test +#\d+: (?P<ctest>\S+(?: [^ .]\S*)*) \.*(?: *\*\*\*| +)(?P<ctest_end>Passed|Skipped|Not Run \(Disabled\)|[A-Z]\w+).*$",
    r"^ *\d+/\d+ (?P<meson>\S+(?: \S+)*?) +(?P<meson_end>OK|SKIP|FAIL|ERROR|TIMEOUT) +[\d.]+s.*$",
    r"^ *--- (?P<go_end>PASS|SKIP|FAIL): (?P<go>\S+)(?: \(.*\))?$",
    r"^  (?P<dotnet_end>Passed|Skipped|Failed) (?P<dotnet>\S.*) \[(?:< )?[\d.,]+ (?:ms|s|m|h)\b.*\]$",
    r"^(?!> )(?P<gradle>\S[^>]* > .*\S) (?P<gradle_end>PASSED|SKIPPED|FAILED)$",
    r"^(?P<bats_end>not ok|ok) \d+ (?!- )(?P<bats>.+)$",
    r"^ *\[(?P<pester_end>[+!-])\] (?P<pester>(?:(?!\.[Tt]ests\.ps1 | \d+(?:\.\d+)?m?s(?: \(|$)).)+) \d+(?:\.\d+)?m?s(?: \(.*\))?$",
    r"^(?P<minitest>(?>\S.*?#test_)(?:(?! = ).)*+) = [\d.]+ s = (?P<minitest_end>[.SFE])$",
    r"^\s*(?P<node_end>\u2714|\ufe63) (?P<node>.+?)(?: \([\d.]+ms\))?(?: # (?:SKIP|TODO).*)?$")))
_NO_GO_TEST = re.compile(r"^(?:\?|ok) +\t(\S+)\t.*\[no test(?: files|s to run)\]$")
_NOT_LISTED = re.compile(r"\b[1-9]\d* (?:deselected|xfailed|xpassed)\b")
# Pest's line for a class, and for each of its tests.
_PEST_CLASS = re.compile(r"^ *(?:PASS|FAIL|WARN)  +([\w\\]+)(?: - .*)?$")
_PEST_TEST = re.compile(r"^ +([\u2713\u2a2f\u2193!-]) (\S(?:(?! {2}).)*+)(?: {2,}[\d.]+s)?$")
_ENDED_WELL = ("PASS", "ok", "OK", "FLAKY", "Passed", "\u2714")
_LEFT_OUT = ("SKIP", "skipped", "ignored", "Skipped", "Not Run (Disabled)", "\ufe63")

# A line with the numbers of a whole run or of one of its parts.
_TOTAL = re.compile(
    r"^(?:=+ )?\d+ (?:passed|failed|skipped|errors?|deselected|xfailed|xpassed)\b.* in [\d.:]+ ?s\b"   # pytest
    r"|^Ran \d+ tests? in |^(?:OK|FAILED) \(.*=\d+\)$|^OK \(\d+ tests?, "               # unittest, PHPUnit
    r"|^test result: |^ +Summary \[|^\d+% tests passed\b|^(?:Ok|Fail|Skipped|Timeout): +\d+ *$"
    r"|^(?:\[\w+\] )?Tests run: \d+, (?!.*Time elapsed)|^\S+!\s+[-:] +\S+: +\d+, "      # Maven, .NET
    r"|^\d+ tests? completed, |^Tests: +\d+|^ +Tests +\d+ |^ +\d+ (?:passing|failing|pending)\b"
    r"|^\d+ examples?, |^\d+ (?:runs|tests), \d+ assertions, |^ +Tests: +\d+ (?!.*\btotal\b)|^(?:\u2139|#) (?:pass|fail|skipped|todo) \d+$"
    r"|^(?:Tests )?Passed: \d+,? Failed: \d+")
# The totals of Pester, and where Pester 3 puts no comma between their fields.
_PESTER_TOTAL = re.compile(r"^(?:Tests )?Passed: \d+,? Failed: ")
_PESTER_FIELD = re.compile(r"(?<!,) (?=(?:Failed|Skipped|Pending|Inconclusive):)")
# Further lines about the same run.
_SAME_PART = re.compile(r"^(?:OK|FAILED) \(.*=|^(?:Fail|Skipped|Timeout): |^ +\d+ (?:failing|pending)\b|^(?:\u2139|#) (?:fail|skipped|todo) ")
_ALL = re.compile(r"^OK \((\d+) tests?, |\bRan (\d+) tests? in|Tests run: (\d+)|out of (\d+)|^(\d+) (?:examples?|tests? completed|runs|tests(?=, \d+ assertions)),|^Tests: (\d+), Assertions")
_WORDS = {
    "red": "failed|failing|failures?|errors?|fail|timeout",
    "green": "passed|passing|pass|ok|xfailed|xpassed",
    "left": "skipped|ignored|pendings?|todos?|skips|omissions|incomplete"}
_NUMBERS = {
    what: re.compile(rf"(?<![\w.])(\d+) +(?:tests? +)?(?:{words})\b|(?<![\w])(?:{words})(?:[:=] *| )(\d+)\b", re.IGNORECASE)
    for what, words in _WORDS.items()}


def shown_tests(text: str) -> Shown:
    """Read the output *text* of a test run."""
    passed, skipped, failed = set(), set(), set()
    sums, counted, listed, hidden, parts, pest, scripted = dict.fromkeys(_NUMBERS, 0), 0, 0, False, 0, "", 0
    planned = re.search(r"^1\.\.\d+\s*$", text or "", re.MULTILINE)       # bats has this line in front of its tests
    for line in _ANSI.sub("", text or "").splitlines():
        line = line.rstrip()
        if len(line) > _LINE_MAX:
            continue
        if found := _PYTEST_END.search(line) and _PYTEST_TEST.match(line) or _ONE_TEST.match(line):
            said = {key: value for key, value in found.groupdict().items() if value is not None}
            end = next(value for key, value in said.items() if key.endswith("_end"))
            end = {".": "ok", "S": "skipped", "+": "ok", "-": "FAIL", "!": "skipped"}.get(end, end)
            name = _name(next(value for key, value in said.items() if not key.endswith("_end")))
            if "bats" in said:                                  # bats has no line with its totals
                if not planned:
                    continue
                scripted += 1
                name, skip, _why = name.partition(" # skip")
                end = "skipped" if skip else end
            listed += 1
            name = re.sub(r"(?<=\S) <- \S.*", "", name)          # pytest -vv: where an inherited test stands
            (passed if end.startswith(_ENDED_WELL) else skipped if end.startswith(_LEFT_OUT) else failed).add(name)
        elif found := _PEST_CLASS.match(line):
            pest = found[1]
        elif pest and (found := _PEST_TEST.match(line)):
            left = found[1] in "\u2193-"
            name = _name(f"{pest} > {found[2].rpartition(' \u2192 ')[0] or found[2] if left else found[2]}")
            listed += 1
            (skipped if left else failed if found[1] == "\u2a2f" else passed).add(name)
        elif _TOTAL.match(line):
            line = line.replace("expected failures=", "expected=")
            line = _PESTER_FIELD.sub(", ", line) if _PESTER_TOTAL.match(line) else line
            hidden = hidden or bool(_NOT_LISTED.search(line))
            parts += not _SAME_PART.match(line)
            for what, pattern in _NUMBERS.items():
                sums[what] += sum(int(a or b) for a, b in pattern.findall(line))
            counted += sum(int(next(filter(None, found))) for found in _ALL.findall(line))
    if scripted and not counted and not any(sums.values()):
        counted, sums = listed, {"red": len(failed), "green": len(passed), "left": len(skipped)}
    green = max(sums["green"], counted - sums["red"] - sums["left"])
    total = counted or sums["red"] + green + sums["left"]
    if not total and "=== RUN " in (text or ""):          # go test -v has no total line
        total = len(re.findall(r"^=== RUN ", text, re.MULTILINE))
    return Shown(frozenset(passed), frozenset(skipped), frozenset(failed), sums["red"], green, sums["left"], total,
                 bool(total) and total == listed and not hidden, parts,
                 frozenset(found.group(1) for line in (text or "").splitlines() if (found := _NO_GO_TEST.match(line.rstrip()))))
