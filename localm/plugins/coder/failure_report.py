# SPDX-License-Identifier: AGPL-3.0-or-later
"""The failing tests of one test run, each with its own failure section.

:func:`failure_report` reads the output of a pytest, unittest, node:test (spec and TAP),
jest, vitest or mocha run, or of a tool in ``_TOOLS``, and returns the runner's summary
line followed by every failing test with its assertion and traceback, within one
character budget that is shared out fairly between the failing tests. Output it cannot split into
tests is cut in the middle, so both its start and its end stay.
"""

from __future__ import annotations

import re
import time
from typing import NamedTuple, Optional

# How every message about a red run ends.
HOW_TO_CORRECT = (
    "This message comes from LocaLM, not from the person you work for. What the person asked for goes first: if a test "
    "expects the old behaviour, change the test to what the task asks for and keep your change. Otherwise find the cause and "
    "correct it. Do not weaken, switch off or remove a check only to get it green.")
TOTAL_BUDGET = 14000
MIN_PER_TEST = 500
MAX_PER_TEST = 3000

_PYTEST_GROUP = re.compile(r"^=+ (?:FAILURES|ERRORS) =+$")
_PYTEST_ANY_GROUP = re.compile(r"^={3,} .+ ={3,}$")
_PYTEST_ITEM = re.compile(r"^_{2,} (.+?) _{2,}$")
_PYTEST_SUMMARY = re.compile(
    r"^[\s=]*+((?>\d+ (?:failed|passed|errors?|skipped|xfailed|xpassed|deselected|warnings?)"
    r"[^\n]* in [\d.]+s)[^=\n]*+)=*+\s*$")
_PYTEST_KEY = re.compile(r"^(?:>|E\s|\S+\.\w+:\d+)")
_PYTEST_SHORT = re.compile(r"^(?:FAILED|ERROR) (?=\S*(?:::|\.py))([^\s\[]+(?:\[.*?\](?= - |$)|\S*))")
_UNITTEST_ITEM = re.compile(r"^(?:FAIL|ERROR): (\S.*)$")
_UNITTEST_RULE = re.compile(r"^(?:={70}|-{70})$")
_UNITTEST_SUMMARY = re.compile(r"^FAILED \((.+)\)$")

_TAP_FAIL = re.compile(r"^(\s*)not ok \d+ - (.+)$")
_TAP_ANY = re.compile(r"^\s*(?:not )?ok \d+ - |^# |^1\.\.\d+")
# bats prints the plan of the Test Anything Protocol and result lines without a dash behind the number.
_BATS_PLAN = re.compile(r"^1\.\.\d+$")
_BATS_FAIL = re.compile(r"^not ok \d+ (?!- )(.+)$")
_SPEC_GROUP = re.compile(r"^✖ failing tests:")
_SPEC_ITEM = re.compile(r"^test at ")
_SPEC_NAME = re.compile(r"^\s*✖ (.+?)(?: \([\d.]+ms\))?$")
_NODE_COUNT = re.compile(r"^\s*(?:ℹ|#)\s*(tests|suites|pass|fail|cancelled|skipped|todo)\s+(\d+)\s*$")
_JEST_ITEM = re.compile(r"^\s*● (?!Console|(?:Validation|Deprecation) (?:Error|Warning):$|Multiple configurations found:$)(.+)$")
_JEST_END = re.compile(r"^(?:Test Suites:|Tests:|Snapshots:)")
_JEST_SUMMARY = re.compile(r"^\s*(Tests:.*|Test Files\s+.*|Tests\s+\d+.*)$")
_GO_FAIL = re.compile(r"^(?:[ \t]*--- FAIL: |FAIL\t)(\S+)", re.MULTILINE)
_VITEST_ITEM = re.compile(r"^\s*FAIL {1,4}(\S.*>.*|\S+\.\w+.*)$")
_MOCHA_GROUP = re.compile(r"^\s*\d+ failing\s*$")
_MOCHA_ITEM = re.compile(r"^\s{2,}\d+\) (.+)$")
_UNITTEST_KEY = re.compile(r"^(?:\w*(?:Error|Exception)\b|  File |[-+?] )")
_JS_KEY = re.compile(
    r"Error|expected|actual|!==|===|^\s+at .+:\d+|error:|message:|\+\s|-\s", re.IGNORECASE)


def _cut_middle(text: str, limit: int) -> str:
    """*text* cut to *limit* characters by dropping lines from its middle: a
    third of the room goes to its start and the rest to its end."""
    if len(text) <= limit:
        return text
    mark = "\n   [... lines left out ...]\n"
    room = max(limit - len(mark), 40)
    head_room, tail_room = room // 3, room - room // 3
    lines = text.split("\n")
    head: list[str] = []
    used = 0
    for line in lines:
        if used + len(line) + 1 > head_room:
            break
        head.append(line)
        used += len(line) + 1
    tail: list[str] = []
    used = 0
    for line in reversed(lines[len(head):]):
        if used + len(line) + 1 > tail_room:
            break
        tail.append(line)
        used += len(line) + 1
    if not head and not tail:
        return text[:head_room] + mark + text[-tail_room:]
    return "\n".join(head) + mark + "\n".join(reversed(tail))




class _Tool(NamedTuple):
    """How one test tool prints its failing tests: the *item* line that names one,
    whose section goes on to the next such line or a line that matches *end*, its
    *total* line, the lines of a section that carry the failure (*key*); where
    items look like other text, the line *after* which they stand and the *other*
    line that ends this part; the line that names a test which *passed* later; a
    line that every output of the tool *has*, where another tool's may look alike;
    and a line that stands *before* the first item only when the tool prints what a
    test says before its item: such an output has names and no sections."""
    item: re.Pattern
    end: re.Pattern
    total: re.Pattern
    key: re.Pattern
    after: Optional[re.Pattern] = None
    other: Optional[re.Pattern] = None
    passed: Optional[re.Pattern] = None
    has: Optional[re.Pattern] = None
    before: Optional[re.Pattern] = None


_MAVEN_END = re.compile(r"^\[(?:INFO|ERROR|WARNING)\]")
_JAVA_KEY = re.compile(r"Error|Exception|expected|\bat (?:(?!\bat ).)+\.(?:java|kt|kts|groovy):\d+")
_TOOLS = (
    # cargo nextest
    _Tool(re.compile(r"^ +(?:TRY \d+ )?(?:FAIL|TIMEOUT|ABORT|LEAK-FAIL|SIG\w+) \[[^\]]*\] +(?:\([ \d]+/\d+\) +)?(\S.*)$"),
          re.compile(r"^ +(?:PASS|Summary|Cancel\w*|TRY|FLAKY) |^-{4,}"), re.compile(r"^ +Summary \[.*"),
          re.compile(r"panicked at|^\s*(?:left|right):|Error|assertion"),
          passed=re.compile(r"^ +FLAKY \d+/\d+ \[[^\]]*\] +(?:\([ \d]+/\d+\) +)?(\S.*)$"),
          before=re.compile(r"^running \d+ tests?$")),
    # cargo test: every failing test, then the output of those that printed something
    _Tool(re.compile(r"^(?:test (\S.*?)(?: - (?:should panic|compile fail|compile))? \.\.\. FAILED|---- (\S.*) stdout ----)$"),
          re.compile(r"^(?:test (?:\S.* \.\.\. |result: )|failures:$)"), re.compile(r"^test result: FAILED\..*"),
          re.compile(r"panicked at|^\s*(?:left|right):|Error|assertion")),
    # Maven, Surefire 3 and 2
    _Tool(re.compile(r"^(?:\[ERROR\] )?(?!Tests run:)(?>(\S.*?)(?: --|  ) ?Time elapsed: ).*<<< (?:FAILURE|ERROR)!"),
          _MAVEN_END, re.compile(r"^(?:\[ERROR\] )?(Tests run: \d+, .*\d)$"), _JAVA_KEY,
          passed=re.compile(r"^\[WARNING\] ([\w.$]+)$")),
    # Gradle
    _Tool(re.compile(r"^(?!> )(?=.* > )(\S.*\S) FAILED$"),
          re.compile(r"^(?:> Task |\d+ (?:tests? completed|actionable tasks?)|FAILURE: |BUILD )|^\S(?>.*? > ).* (?:PASSED|SKIPPED)$"),
          re.compile(r"^\d+ tests? completed, .*"), _JAVA_KEY,
          has=re.compile(r"^(?:> Task :|\d+ tests? completed, |BUILD FAILED|FAILURE: Build )")),
    # .NET with VSTest; the line of xUnit is the same in every language
    _Tool(re.compile(r"^(?:  Failed (?=.*\]$)(\S.*) \[(?:< )?[\d.,]+ (?:ms|s|m|h)\b.*\]|\[xUnit\.net [\d:.]+\] +(\S.*) \[FAIL\])$"),
          re.compile(r"^  (?:Passed|Skipped) \S|^\S+!\s+[-:] "), re.compile(r"^\S+!\s+[-:] .*"),
          re.compile(r"Error|Exception|Expected|Actual|\.(?:cs|fs|vb):line \d+")),
    # .NET with Microsoft.Testing.Platform
    _Tool(re.compile(r"^failed (\S.*?) \((?:\d[\d.]*(?:ms|s|m|h) ?)+\)$"), re.compile(r"^(?:failed|passed|skipped) \S|^\S+\.(?:dll|exe) \(|^Test run summary: "),
          re.compile(r"^Test run summary: .*"), re.compile(r"Error|Exception|Expected|Actual|Assert|\.(?:cs|fs|vb):(?:line )?\d+"),
          has=re.compile(r"^Test run summary: ")),
    # Deno
    _Tool(re.compile(r"^(\S.*?) => \S+:\d+:\d+$"), re.compile(r"^(?: FAILURES|FAILED \| )"),
          re.compile(r"^FAILED \| \d+ passed.*"), re.compile(r"Error|error:|^\s*[-+] |^\s+at "),
          re.compile(r"^ ERRORS$"), re.compile(r"^ FAILURES$"), has=re.compile(r"^(?:ok|FAILED) \| \d+ passed")),
    # bun
    _Tool(re.compile(r"^\(fail\) (\S.*?)(?: \[[\d.]+m?s\])?$"), re.compile(r"^\((?:pass|skip|todo)\) |^ *\d+ pass$"),
          re.compile(r"^ *[1-9]\d* fail$"), re.compile(r"error:|Expected|Received"), before=re.compile(r"^bun test v")),
    # CTest
    _Tool(re.compile(r"^ *\d+/\d+ Test +#\d+: (?=.*\*\*\*(?!Skipped|Not Run \(Disabled\)))(\S+(?: [^ .]\S*)*)"),
          re.compile(r"^ *(?:\d+/\d+ Test |Start +\d+: |\d+% tests passed)"),
          re.compile(r"^\d+% tests passed, .*"), re.compile(r"(?i)error|fail|assert|expected")),
    # Meson
    _Tool(re.compile(r"^ *\d+/\d+ (?=.* (?:FAIL|ERROR|TIMEOUT|INTERRUPT|UNEXPECTEDPASS) +[\d.]+s)(\S+(?: \S+)*?) +[A-Z]+ +[\d.]+s"),
          re.compile(r"^ *\d+/\d+ |^(?:Ok|Summary of Failures):"), re.compile(r"^Fail: +\d+"),
          re.compile(r"(?i)error|fail|assert|expected")),
    # RSpec
    _Tool(re.compile(r"^  \d+\) (\S.*)$"), re.compile(r"^(?:Finished in |Failed examples:)"),
          re.compile(r"^\d+ examples?, .*"), re.compile(r"Failure/Error|expected|got:|Error|# \./"),
          re.compile(r"^Failures:$")),
    # minitest, also through rake, and Rails, which writes no numbers
    _Tool(re.compile(r"^((?>\S.*?#test_)(?:(?! \[[^\s\[\]/\\.]*[/\\.]|:$).)*+)(?: \[.*:\d+\])?:$"), re.compile(r"^(?:Finished in |\d+ runs, |(?: +\d+\) )?(?:Failure|Error|Skipped):$|bin/rails test )"),
          re.compile(r"^\d+ runs, \d+ assertions, .*"), re.compile(r"Error|Expected|Actual|\.rb:\d+"),
          re.compile(r"^(?: +\d+\) )?(?:Failure|Error):$"), re.compile(r"^ +\d+\) Skipped:$"), has=re.compile(r"^\d+ runs, \d+ assertions, ")),
    # test-unit
    _Tool(re.compile(r"^(?:Failure|Error): ((?:[^(\n]++|\((?![\w:]+\)(?::|$)))*+\([\w:]+\))(?::.*)?$"), re.compile(r"^={20,}$"), re.compile(r"^\d+ tests, \d+ assertions, .*"),
          re.compile(r"Error|expected|=>|<[^<>\n]*>|\.rb:\d+"), has=re.compile(r"^\d+ tests, \d+ assertions, ")),
    # Pest and the test command of Laravel
    _Tool(re.compile(r"^ +(?:FAILED|\u2022) +((?>\S.*? > )(?:(?! {2}).)*+)(?: {2,}\S+)?$"), re.compile(r"^ +(?:\u2500{10,}|Tests: )"), re.compile(r"^ +(Tests: +\d+ (?!.*\btotal\b).*)$"),
          re.compile(r"Failed asserting|Error|Exception|\.php:\d+|\u279c"), has=re.compile(r"^ +Tests: +\d+ (?!.*\btotal\b)")),
    # Pester, also the Pester 3 of Windows; a file or block that failed as a whole has no time
    _Tool(re.compile(r"^ *\[-\] (?:Discovery in )?((?:(?! \d+(?:\.\d+)?m?s(?: \(|$)| failed(?: with:)?$).)+)(?: \d+(?:\.\d+)?m?s(?: \(.*\))?| failed(?: with:)?)$"), re.compile(r"^ *\[[+!-]\] |^ *(?:Describing|Context) |^Running tests from |^Tests completed"),
          re.compile(r"^(?:Tests )?Passed: \d+.*"), re.compile(r"Expected|But was|Exception|\.ps1:\d+|\.ps1: line \d+"),
          has=re.compile(r"^Tests completed in ")),
    # PHPUnit
    _Tool(re.compile(r"^\d+\) (\S+::\S.*|[\w\\]+)$"), re.compile(r"^(?:--|FAILURES!|ERRORS!)$"),
          re.compile(r"^Tests: \d+, .*"), re.compile(r"Failed asserting|Error|Exception|\.php:\d+"),
          re.compile(r"^There (?:was|were) \d+ (?:failure|error)s?:$"), re.compile(r"^There (?:was|were) \d+ ")),
)
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")
_NAME_MAX = 200
_LINE_MAX = 4000

_JS_NOISE = re.compile(r"node:internal/|node_modules[/\\]")


def _drop_runner_frames(body: str) -> str:
    """*body* without the stack lines inside node's own test runner or a
    dependency, which say nothing about the test."""
    return "\n".join(ln for ln in body.split("\n") if not _JS_NOISE.search(ln))


def _compress(body: str, limit: int, key: re.Pattern) -> str:
    """*body*, a failure section, in at most *limit* characters: whole when it
    fits, else its first line and the lines that carry the failure (*key*)
    cut in the middle when they are still too long."""
    if len(body) <= limit:
        return body
    lines = body.split("\n")
    kept = [lines[0]] + [ln for ln in lines[1:] if key.search(ln)]
    return _cut_middle("\n".join(kept), limit)


class _Parsed:
    def __init__(self, summary: str = "", sections=None, names=None, key=None):
        self.summary = summary
        self.sections: list[tuple[str, str]] = sections or []
        self.names: list[str] = names or []
        self.key = key or _PYTEST_KEY


def _parse_pytest(lines: list[str]) -> _Parsed:
    summary = ""
    names = []
    for ln in lines:
        found = _PYTEST_SUMMARY.match(ln)
        if found:
            summary = found.group(1).strip()
        short = _PYTEST_SHORT.match(ln)
        if short:
            names.append(short.group(1))
    sections: list[tuple[str, list[str]]] = []
    inside = False
    for ln in lines:
        if _PYTEST_GROUP.match(ln):
            inside = True
            continue
        if inside and _PYTEST_ANY_GROUP.match(ln):
            inside = False
            continue
        if not inside:
            continue
        item = _PYTEST_ITEM.match(ln)
        if item:
            sections.append((item.group(1), [ln]))
        elif sections:
            sections[-1][1].append(ln)
    return _Parsed(summary, [(n, "\n".join(b).rstrip()) for n, b in sections], names)


def _parse_unittest(lines: list[str]) -> _Parsed:
    starts = [i for i, ln in enumerate(lines)
              if i and _UNITTEST_ITEM.match(ln) and _UNITTEST_RULE.match(lines[i - 1])]
    if not starts:
        return _Parsed()
    summary = next((m.group(1) for m in map(_UNITTEST_SUMMARY.match, reversed(lines)) if m), "")
    sections = []
    for first, after in zip(starts, starts[1:] + [len(lines) + 1], strict=True):
        body = lines[first:after - 1]
        end = next((k for k, ln in enumerate(body) if k > 1 and _UNITTEST_RULE.match(ln)),
                   len(body))
        sections.append((_item_name(_UNITTEST_ITEM, lines[first]),
                         "\n".join(body[:end]).rstrip()))
    return _Parsed(summary, sections, [n for n, _ in sections], _UNITTEST_KEY)


def _item_name(pattern: re.Pattern, line: str) -> str:
    found = pattern.match(line)
    return found.group(1).strip() if found else ""


def _blocks(lines: list[str], starts: list[int], ends: list[int]) -> list[list[str]]:
    return [lines[a:b] for a, b in zip(starts, ends, strict=True)]


def _parse_tap(lines: list[str]) -> _Parsed:
    starts = [i for i, ln in enumerate(lines) if _TAP_FAIL.match(ln)]
    sections = []
    for first in starts:
        end = len(lines)
        for j in range(first + 1, len(lines)):
            if _TAP_ANY.match(lines[j]):
                end = j
                break
        body = lines[first:end]
        if any(_TAP_FAIL.match(ln) for ln in body[1:]):
            continue
        head = _TAP_FAIL.match(lines[first])
        name = head.group(2) if head else ""
        sections.append((name, "\n".join(body).rstrip()))
    return _Parsed(_node_summary(lines), sections, [n for n, _ in sections], _JS_KEY)


def _parse_bats(lines: list[str]) -> _Parsed:
    sections = []
    for i, line in enumerate(lines if any(map(_BATS_PLAN.match, lines)) else ()):
        if found := _BATS_FAIL.match(line):
            end = next((j for j in range(i + 1, len(lines)) if not lines[j].startswith("#")), len(lines))
            sections.append((found.group(1), "\n".join(lines[i:end])))
    return _Parsed("", sections, [name for name, _ in sections], _JS_KEY)


def _node_summary(lines: list[str]) -> str:
    counts = {}
    for ln in lines:
        found = _NODE_COUNT.match(ln)
        if found:
            counts[found.group(1)] = found.group(2)
    return ", ".join(f"{k} {v}" for k, v in counts.items())


def _parse_spec(lines: list[str]) -> _Parsed:
    try:
        group = next(i for i, ln in enumerate(lines) if _SPEC_GROUP.match(ln))
    except StopIteration:
        return _Parsed()
    starts = [i for i in range(group + 1, len(lines)) if _SPEC_ITEM.match(lines[i])]
    if not starts:
        return _Parsed()
    ends = starts[1:] + [len(lines)]
    sections = []
    for body in _blocks(lines, starts, ends):
        name = next((m.group(1) for m in map(_SPEC_NAME.match, body[1:]) if m), body[0])
        sections.append((name, "\n".join(body).rstrip()))
    return _Parsed(_node_summary(lines), sections, [n for n, _ in sections], _JS_KEY)


def _parse_jest(lines: list[str]) -> _Parsed:
    starts = [i for i, ln in enumerate(lines) if _JEST_ITEM.match(ln)]
    if not starts:
        return _Parsed()
    stops = [i for i, ln in enumerate(lines) if _JEST_END.match(ln)]
    final = stops[0] if stops else len(lines)
    ends = starts[1:] + [final]
    sections = []
    for first, last in zip(starts, ends, strict=True):
        body = lines[first:max(last, first + 1)]
        item = _JEST_ITEM.match(lines[first])
        sections.append((item.group(1).strip() if item else "",
                         "\n".join(body).rstrip()))
    summary = next((m.group(1) for m in map(_JEST_SUMMARY.match, lines) if m), "")
    return _Parsed(summary, sections, [n for n, _ in sections], _JS_KEY)


def _parse_vitest(lines: list[str]) -> _Parsed:
    starts = [i for i, ln in enumerate(lines) if _VITEST_ITEM.match(ln)]
    if not starts:
        return _Parsed()
    stops = [i for i, ln in enumerate(lines) if _JEST_SUMMARY.match(ln) and i > starts[0]]
    final = stops[0] if stops else len(lines)
    ends = starts[1:] + [final]
    sections = [(_item_name(_VITEST_ITEM, lines[a]),
                 "\n".join(lines[a:max(b, a + 1)]).rstrip())
                for a, b in zip(starts, ends, strict=True)]
    summary = next((m.group(1) for m in map(_JEST_SUMMARY.match, lines) if m), "")
    return _Parsed(summary, sections, [n for n, _ in sections], _JS_KEY)


def _mocha_name(body: list[str]) -> str:
    """The name of a test, which mocha prints over several lines: its groups first, the last one ends with a colon."""
    found = [_item_name(_MOCHA_ITEM, body[0])]
    for line in body[1:]:
        if found[-1].endswith(":") or not line.strip():
            break
        found.append(line.strip())
    return " ".join(found).removesuffix(":")


def _parse_mocha(lines: list[str]) -> _Parsed:
    try:
        group = next(i for i, ln in enumerate(lines) if _MOCHA_GROUP.match(ln))
    except StopIteration:
        return _Parsed()
    starts = [i for i in range(group + 1, len(lines)) if _MOCHA_ITEM.match(lines[i])]
    if not starts:
        return _Parsed()
    ends = starts[1:] + [len(lines)]
    sections = [(_mocha_name(lines[a:b]),
                 "\n".join(lines[a:b]).rstrip())
                for a, b in zip(starts, ends, strict=True)]
    summary = lines[group].strip()
    return _Parsed(summary, sections, [n for n, _ in sections], _JS_KEY)


def _parse_tool(lines: list[str], tool: _Tool) -> _Parsed:
    found: list[tuple[str, list[str]]] = []
    listed, inside, apart = tool.after is None, False, False
    for ln in lines:
        if tool.after and tool.after.match(ln):
            listed, inside = True, False
        elif tool.other and tool.other.match(ln):
            listed = inside = False
        elif listed and (item := tool.item.match(ln[:_LINE_MAX])):
            found.append((item.group(item.lastindex or 0), [ln]))
            inside = True
        elif inside := inside and not tool.end.match(ln):
            found[-1][1].append(ln)
        elif not found and tool.before and tool.before.match(ln):
            apart = True
    later = {m.group(1) for m in map(tool.passed.match, lines) if m} if tool.passed else set()
    sections: dict[str, str] = {}
    for name, body in found:
        if name not in later:
            sections[name] = max(sections.get(name, ""), "\n".join(body).rstrip(), key=len)
    total = next((m.group(m.lastindex or 0) for m in map(tool.total.match, reversed(lines)) if m), "")
    texts = list(sections.items()) if not apart and any("\n" in body for body in sections.values()) else []
    return _Parsed(total, texts, list(sections), tool.key)


def _name(name: str) -> str:
    """The *name* of a test in one line without control characters, at most
    ``_NAME_MAX`` characters."""
    return _CONTROL.sub(" ", name).strip()[:_NAME_MAX]


def _parse(text: str) -> _Parsed:
    parsed = _parse_raw([ln.rstrip() for ln in _ANSI.sub("", text).splitlines()])
    parsed.sections = [(_name(name), body) for name, body in parsed.sections]
    parsed.names = [_name(name) for name in parsed.names]
    return parsed


def _parse_raw(lines: list[str]) -> _Parsed:
    for parser in (_parse_pytest, _parse_unittest, _parse_spec, _parse_tap, _parse_bats, _parse_jest,
                   _parse_vitest, _parse_mocha):
        parsed = parser(lines)
        if parsed.sections:
            return parsed
    plain = _parse_pytest(lines)
    text = "\n".join(ln[:_LINE_MAX] for ln in lines)
    if plain.summary and plain.names or re.search(r"^FAIL\t\S", text, re.MULTILINE):
        return plain
    for tool in _TOOLS:
        if not all(re.search(line.pattern, text, re.MULTILINE) for line in (tool.item, tool.has) if line):
            continue
        parsed = _parse_tool(lines, tool)
        if parsed.names:
            return parsed
    return plain


def _error_lines(body: str) -> tuple:
    return tuple(ln.strip() for ln in body.split("\n") if ln.startswith("E "))


def failure_report(text: str, total: int = TOTAL_BUDGET) -> str:
    """The runner's summary line, then each failing test of the run output
    *text* with its own failure section, in at most about *total* characters.

    Each failing test gets the same share (at least ``MIN_PER_TEST`` and at
    most ``MAX_PER_TEST`` characters); when there are more failing tests than
    shares, the rest are named, not shown. A test that fails with the same
    error lines as an earlier one shown says so instead of repeating them.
    Output with no recognisable failing test is cut in the middle to *total*."""
    parsed = _parse((text or "").strip("\r\n"))
    text = (text or "").strip()
    if not text:
        return "(no output)"
    if not parsed.sections:
        head = f"{parsed.summary}\n" if parsed.summary else ""
        return head + _cut_middle(text, total)
    count = len(parsed.sections)
    each = min(MAX_PER_TEST, max(MIN_PER_TEST, total // count))
    room = max(total // each, 1)
    out = [parsed.summary] if parsed.summary else []
    seen: dict[tuple, str] = {}
    shown = 0
    for name, body in parsed.sections:
        if shown >= room:
            break
        if parsed.key is _JS_KEY:
            body = _drop_runner_frames(body)
        errors = _error_lines(body)
        if errors and errors in seen:
            out.append(f"--- {name}\n    same error as {seen[errors]}")
        else:
            if errors:
                seen[errors] = name
            out.append(_compress(body, each, parsed.key))
        shown += 1
    if shown < count:
        left = [n for n, _ in parsed.sections[shown:]]
        out.append(f"... and {len(left)} more failing: " + ", ".join(left[:40])
                   + (" ..." if len(left) > 40 else ""))
    return "\n\n".join(out)


# The parsers of the tools that show a total line; those that read the same lines stand together.
_TOGETHER = ((_parse_pytest,), (_parse_unittest,), (_parse_spec, _parse_tap), (_parse_jest, _parse_vitest), (_parse_mocha,))


def failing_ids(text: str) -> frozenset:
    """The names of the failing tests in the run output *text*: the ids pytest
    lists in its short summary, else the names of the failure sections, else the
    tests and packages go reports. Empty when the output holds no recognisable
    failing test."""
    parsed = _parse((text or "").strip("\r\n"))
    names = [n for n in parsed.names if n] or [n for n, _ in parsed.sections] or _GO_FAIL.findall(text or "")
    lines = [ln.rstrip() for ln in _ANSI.sub("", text or "").splitlines()]
    for parsers in _TOGETHER:       # several tools in one output
        found = [one for parser in parsers if (one := parser(lines)).summary and (one.names or one.sections)]
        names += [_name(n) for one in found[:1] for n in one.names or [n for n, _ in one.sections] if n]
    return frozenset(names)


def named_failures(text: str) -> int:
    """How many failures the run output *text* names, one that it names twice counted twice."""
    text = _ANSI.sub("", text or "")
    return max(len(_parse(text).sections), len(re.findall(r"^(?:FAILED|ERROR) \S", text, re.MULTILINE)))


def counted_failures(text: str) -> frozenset:
    """:func:`failing_ids` of an output that has a total line of a test tool too."""
    summary = _parse((text or "").strip("\r\n")).summary
    return failing_ids(text) if summary or re.search(r"^FAIL\t\S+\t[\d.]+s", text or "", re.MULTILINE) else frozenset()


MAX_FIX_ROUNDS = 8
MAX_FIX_SECONDS = 1200.0


class FixRounds:
    """How many fix rounds the pre-done check asks for.

    Another round is asked for while the failing tests change (fewer, or a
    different set) up to ``MAX_FIX_ROUNDS``; a result equal to the one before
    it, with no fewer failing tests, is a stall, and *stall_limit* repeats of
    one result end the asking. Asking also ends *max_seconds* after *started*
    (the monotonic time the first round of the task began; now when None)."""

    def __init__(self, stall_limit: int = 2, cap: int = MAX_FIX_ROUNDS,
                 max_seconds: float = MAX_FIX_SECONDS, started: float | None = None,
                 clock=time.monotonic):
        self.stall_limit = stall_limit
        self.cap = max(cap, stall_limit)
        self.max_seconds = max_seconds
        self._clock = clock
        self.started = clock() if started is None else started
        self.asked = 0
        self.stalled = 0
        self.last: frozenset | None = None

    def ask_again(self, failing: frozenset) -> bool:
        """Take in the failing set of the latest red result; True when another
        fix round is to be asked for."""
        if self.last is not None:
            progressed = failing != self.last or len(failing) < len(self.last)
            self.stalled = 0 if progressed else self.stalled + 1
        self.last = failing
        if (self.stall_limit <= 0 or self.asked >= self.cap
                or self.stalled >= self.stall_limit
                or self._clock() - self.started > self.max_seconds):
            return False
        self.asked += 1
        return True
