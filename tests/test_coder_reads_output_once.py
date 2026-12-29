"""What the coder reads of the output of programs, of a model's text and of commands is read once, and gives what it always gave.

``BEFORE`` keeps the earlier form of each pattern as the measure: both are tried on random mixtures of their own marks."""
from __future__ import annotations

import random
import re
from pathlib import Path

import pytest

from localm.plugins.coder import (compaction_claims, failure_report, languages, own_run, parser, predone_checks, privacy, requirements, run_end,
                                  schedule_rights, schedules, shown_tests, testcalls, testresults, toolchains)
from localm.plugins.coder.agent import execution, loop, rights
from localm.plugins.coder.languages import testpicks
from localm.plugins.coder.tools import files, references, shell
from tests.test_coder_reads_marks_once import LONG, many, quick


def _found(pattern: re.Pattern, text: str) -> list:
    return [(one[0], one.groups()) for one in pattern.finditer(text)]


def _first(pattern: re.Pattern, text: str):
    one = pattern.search(text)
    return one and one.groups()


def _start(pattern: re.Pattern, text: str):
    one = pattern.match(text)
    return one and one.groups()


def _is_there(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text))


def _tool(number: int, part: str) -> re.Pattern:
    return getattr(failure_report._TOOLS[number], part)


def _finding(name: str, number: int = 0) -> re.Pattern:
    return re.compile(predone_checks._BY_NAME[name].finding[number], re.MULTILINE)


def _probe(name: str) -> re.Pattern:
    return re.compile(toolchains._PROBES[name][1], re.MULTILINE | re.IGNORECASE)


BEFORE = [
    ("write kind", execution._KIND_PATH_RE, _found, r"\S*[/\\]\S*|\S+\.\w+\b", 0, "a|/|.|b.c| |)|,|\\"),
    ("fence", loop._RE_FENCE_WITH_LANG, _found, r"```[ \t]*([\w+.-]*)[^\n`]*\n(.*?)```", re.DOTALL, "```|`| |py|\n|a b|{"),
    ("looks on", rights._LOOKS_ON, _found, r" -exec (?:grep|cat|head|tail|wc) [^;&|<>`$\n]*?(?:\\;|';'|\+)(?=\s|$)"
     r"|\s*\|\s*xargs (?:-(?:0|r|n ?\d+) )*(?:grep|cat|head|tail|wc)(?: [^;&|<>`$\n]*)?$", 0, "find .| -exec cat {}| \\;| +| | -exec grep a| | xargs -0 grep x|;|a"),
    ("claim", compaction_claims._MARK, _found, r"\s*\[(?:claim|not confirmed:[^\]]*)\]\s*$", 0, "[claim]|[not confirmed: a]| |a|]|[|  |[no"),
    ("java", failure_report._JAVA_KEY, _is_there, r"Error|Exception|expected|\bat .+\.(?:java|kt|kts|groovy):\d+", 0, "at |a.java:1|b.kt:|x| |at"),
    ("maven", _tool(2, "item"), _start, r"^(?:\[ERROR\] )?(?!Tests run:)(\S.*?)(?: --|  ) ?Time elapsed: .*<<< (?:FAILURE|ERROR)!", 0,
     "[ERROR] |a.b| -- |  |Time elapsed: |0.1 s| <<< FAILURE!|Tests run: 1| <<< |x"),
    ("gradle", _tool(3, "end"), _is_there, r"^(?:> Task |\d+ (?:tests? completed|actionable tasks?)|FAILURE: |BUILD )|^\S.* > .* (?:PASSED|SKIPPED)$", 0,
     "A| > |b()| PASSED| SKIPPED| |x|>"),
    ("dotnet", _tool(4, "item"), _start, r"^(?:  Failed (\S.*) \[(?:< )?[\d.,]+ (?:ms|s|m|h)\b.*\]|\[xUnit\.net [\d:.]+\] +(\S.*) \[FAIL\])$", 0,
     "  Failed |a.b| [1 ms]| [2 ms|]| [|x| "),
    ("gcc", _probe("c"), _first, r"(?:gcc|clang|cc|GCC)[^\n]*?(\d+\.\d+(?:\.\d+)?)", re.MULTILINE | re.IGNORECASE, "gcc |(GCC) |clang |version |13.2.0|9.4|\n|1| |cc"),
    ("kotlin", _probe("kotlin"), _first, r"(?:kotlinc-jvm|Kotlin)\D*(\d+\.\d+(?:\.\d+)?)", re.MULTILINE | re.IGNORECASE,
     "kotlinc-jvm |Kotlin |version |2.0.1|9|\n|(JRE |17.0"),
    ("dotnet finding", _finding("dotnet format"), _found, r"^[ \t]*(?P<file>\S.*?)\((?P<line>\d+),\d+\): (?P<rest>(?:error|warning) .+?)(?: \[[^\]\n]*\])?$",
     re.MULTILINE, "a.cs|(1,2): |error |CS1: x| [p.csproj]|\n|]| |warning |(3,4)|b"),
    ("biome finding", _finding("biome"), _found, r"^(?P<file>\S.*?):(?P<line>\d+):\d+ (?P<rule>\S+) .*\u2501$\n[ \t]*\n[ \t]+\S (?P<rest>.+)$", re.MULTILINE,
     "a.js|:1:2 |lint/x |\u2501|\u2501\n\n  x bad\n|\n| |:3:4 "),
    ("placed", re.compile(languages.spec.PLACED[0], re.MULTILINE), _found,
     r"^[ \t]*(?P<file>(?:[A-Za-z]:)?[^\s:][^:\n]*\.\w+):(?P<line>\d+):\d+[: -]+(?!\W*note: )(?P<rest>\S.*)$", re.MULTILINE, "a.py|:1:2: |:1:2 - x|note: |E501 x|\n| |C:/b.py|x"),
    ("opener", parser._RE_ANY_OPENER, _found, r"<\|?tool_call(?:\s+name=['\"][^'\"]+['\"])?\|?>|\[tool_call\]|```[ \t]*(?:[\w+.-]+)?[ \t]*\r?\n", re.IGNORECASE,
     "```| |py|\n|\r\n|a b|\t|<tool_call>"),
    ("dangling", parser._RE_DANGLING_FENCE, _is_there, r"```[ \t]*(?:json|tool_call|tool_code)[ \t]*\s*\Z", 0, "```|json| |\n|a|\t"),
    ("heading", requirements._HEADING, _start, r"^#{1,6}\s*(.+?)\s*$", 0, "#|##| |a|b c|\t"),
    ("scheduler", schedules._SCHEDULER_NAMES, _is_there, r"(?i)regist\w+ (?:an? )?(?:new )?scheduled task", 0, "register |a |new |scheduled task|regist|ering |x"),
    ("pytest line", shown_tests._PYTEST_TEST, _start, r"^(?P<pytest>\S+::\S.*?) (?P<pytest_end>PASSED|SKIPPED|FAILED|ERROR)(?: \(.*\))?(?: +\[ *\d+%\])?$"
     r"|^\[gw\d+\] \[ *\d+%\] (?P<xdist_end>PASSED|SKIPPED|FAILED|ERROR) (?P<xdist>\S+::\S.*)$", 0, "a.py|::|b| |PASSED| PASSED| (x)| [ 5%]|:|FAILED"),
    ("variables", testcalls._SETS, _start, r"\s*(?:set|export)\s+\"?([A-Za-z_]\w*=[^&;|\"\r\n]*)\"?\s*&&\s*", 0, "set |A=|b| |\"| && |&&|;|\n|export "),
    ("maven step", testresults._MAVEN_STEP, _found, r"--- ([\w.-]+):[\w.-]+:([\w.-]+) \(([^)\n]*)\) @ ", 0, "--- a-b:1.0:test (default-test)| @ x|\n|--- |a:1:b |(c)| "),
    ("make failed", testresults._MAKE_FAILED, _is_there, r"^\S*make.*(?:Error 13[2-9]|core dumped|Segmentation fault|Aborted|Bus error|Illegal instruction|Floating point)"
     r".*\(ignored\)|^[ \t]*FAIL(?:ED)?\b", re.MULTILINE, "make|g|[1]: | Error 139| Aborted| (ignored)|\n|FAIL| |x"),
    ("not built", testresults._NOT_BUILT["dotnet"][0], _is_there, r": error (?:CS|FS|BC)\d+: [^\n]*\.\w*proj(?:::[^\]\n]*)?\][ \t]*$", re.MULTILINE,
     ": error CS1: |bad [|a.csproj|::x=1|]| |\n|.fsproj|::"),
    ("header", files._HEADER_LINE_RE, _start, r"^(\s*)(?:async\s+def|def|class)\s+\w+.*:\s*(?:#.*)?$", 0, " |def |a|(x)|:|#c|class |async "),
    ("merge", shell._RE_MERGE_STDERR, _found, r"\s+2>&1$", 0, " |2>&1|a|  "),
    ("starts", schedule_rights._STARTS, _is_there, schedule_rights._STARTS.pattern.replace("(?![.;!?])", ""), 0,
     "run |start |the |tests|. |.|...|\n|- |foo.py|../x.sh| ausf\u00fchren| starten|f\u00fchre |aus|and |a |!|?|; |every day |then "),
]


@pytest.mark.parametrize("now, look, before, flags, parts", [pytest.param(*one[1:], id=one[0].replace(" ", "_")) for one in BEFORE])
def test_a_pattern_finds_what_it_found(now, look, before, flags, parts):
    was, chance, seen = re.compile(before, flags), random.Random(parts), 0
    for _ in range(6000):
        text = "".join(chance.choices(parts.split("|") if "| xargs" not in parts else [*parts.split("|"), " | xargs grep a"], k=chance.randint(1, 12)))
        if text.count(" -exec ") > 1:
            continue
        found = look(was, text)
        assert look(now, text) == found, repr(text)
        seen += bool(found)
    assert seen > 20


def test_words_of_a_requirement_are_what_they_were():
    before = re.compile(r"[A-Za-z_]\w*(?:[._/-]\w+)+|[A-Za-z_]\w*_\w+|[a-z]+[A-Z]\w*|[A-Z][a-z0-9]+[A-Z]\w*|[A-Z][A-Z0-9_]{2,}")
    chance = random.Random(1)
    for _ in range(6000):
        text = "".join(chance.choices("a|B|1|_|.|-|/|HTTP|fooBar| |x_y|Q2|ab|\u00c4|\u00fc|\u4fee".split("|"), k=chance.randint(1, 9)))
        assert [word or part for word, part in requirements._IDENT.findall(text)] == before.findall(text), repr(text)
    assert requirements._key_tokens("Fix \u00fcbergr\u00f6\u00dfen_check() in Pr\u00fcf_datei.py") == ["bergr\u00f6\u00dfen_check", "pr\u00fcf_datei.py"]


def test_here_texts_are_taken_out_as_before():
    before = re.compile(r"(?<![<\d])<<-?[ \t]*[\\'\"]?([A-Za-z_]\w*+)['\"]?([^\n]*)\n(?:[^\n]*\n)*?[ \t]*\1[ \t]*(?=\n|$)|@(['\"])[ \t]*\n(?:[^\n]*\n)*?\3@")
    chance, taken = random.Random(2), 0
    for _ in range(20_000):
        text = "".join(chance.choices(["<<EOF", "<<-'A'", "EOF", "A", "\n", " ", "@'", "'@", '@"', '"@', "x", "<<", "EOFx", "'@y", ";"], k=chance.randint(1, 14)))
        was = before.sub(lambda one: one[2] or "", text)
        assert privacy._without_here_texts(text) == was, repr(text)
        taken += was != text
    assert taken > 100


@pytest.mark.parametrize("part, bare", [
    ("pytest > out.txt", "pytest"), ("pytest -k 'a > b' 2>&1", "pytest -k 'a > b'"), ('pytest "a\n> b" > c', 'pytest "a\n> b"'), ("pytest", "pytest"), ("a &> b", "a"), ("a > b 'x\ny'", "a > b 'x\ny'")])
def test_the_redirection_of_a_command_is_left_out(part, bare):
    assert testcalls._without_redirect(part) == bare


def test_the_lines_of_normal_output_are_read_as_before():
    report = failure_report._parse("a.py::b FAILED\n= FAILURES =\n== 1 failed, 2 passed in 0.12s (0:00:01) ==\n")
    assert report.summary == "1 failed, 2 passed in 0.12s (0:00:01)"
    assert testpicks.cargo(["src/a.rs - a::b (line 3)", "c::d - should panic", "e::f"])[-3:] == ["src/a.rs", "c::d", "e::f"]
    assert "FullyQualifiedName=A.B" in testpicks.dotnet(["A.B(x: 1, (2))"])[-1]
    assert testresults._asked_as("a.py::B::c[x[1]-2]") >= {"a.py::B::c", "c"}
    for symbol in ("export default class total", "def total", "shop.py:async def total", "cart.js:export  function total", "Cart::static function total"):
        assert references._name_of(symbol) == ("total", "Cart" if "::" in symbol else ""), symbol
    assert testcalls._part_call("( pytest )").runner == testcalls._part_call("{ pytest }").runner == "pytest"
    assert own_run._ENTERED.findall("make[1]: Entering directory '/a/b'\nx\n") == ["/a/b"]
    assert {one.group("name") for one in own_run._FAILED_AT.finditer("Assertion failed: x > 1, function main, file t/a.c, line 3.")} == {"t/a.c"}
    assert own_run.NOT_FETCHED.search("ERROR: Dependency \"zlib\" not found, tried pkgconfig") and testresults._NO_MATCH.search(
        "No tests matching pattern \"x\" with reporter were executed")


def _lines(part: str, length: int, before: str = "", end: str = "") -> str:
    line = before + (part * length)[:length - len(before) - len(end)] + end
    return "\n".join([line] * (LONG // length))


OUTPUTS = [many(part) for part in (
    "0 failed in 0s ", "0 failed in 0s =a", "at ", "aa --Time elapsed: ", "a > ", "FAIL a>", "a::a PASSED (", "0/0 Test #0: a aa  ***", "0/1 a a OK 0s ", " - ")] + [
    "  Failed " + many("aa [0 ms "), "  Passed " + many("a [0 ms "), _lines("a::aa PASSED (", 4000), _lines("a [0 ms ", 4000, "  Failed "), _lines("a > ", 4000),
    _lines("a -- Time elapsed: ", 4000), _lines(" ", 4000, end="x"), _lines("1 passed, ", 500), _lines("::", 4000, end=" PASSED x")]
BUILDS = [many(part) for part in ("--- a:a:a (", "make", "make Error 139 ", ": error CS0: ", ": error CS0: .proj::", "No tests matching pattern ", "ERROR: Dependency ",
                                  "Entering directory 'a", "Assertion failed: ", 'File "/a:a.a", line 0\n', "[")] + ["E" + many(" ")]
FINDINGS = [many("a:aa.a:0:0 "), "a.a:0:0" + many(" "), many("aa:0:0 "), many("aa(0,0): error a ["), many("aa(0,0): error CS0: a ["), many("aa(0): error C0: a [")]
READS = {
    "write_kind": (execution._write_failure_kind, [many("a"), many("a.b,"), many("/")]),
    "fence": (loop._has_file_code_block, ["```" + many("a"), "```" + many(" "), many("```a\n")]),
    "looks_on": (lambda text: rights._LOOKS_ON.sub("", text), [many(" "), many(" -exec cat ")]),
    "claims": (lambda text: compaction_claims._MARK.sub("", text), [many(" "), many("[not confirmed:")]),
    "report": (failure_report.failure_report, OUTPUTS), "shown": (shown_tests.shown_tests, [text for text in OUTPUTS if "\n" in text]),
    "verdict": (testcalls.verdict, [_lines("1 passed, ", 500), _lines("9 passed in 0s ", 500), _lines("1 failed ", 500)]),
    "maven": (lambda text: testresults.read_run("mvn test", text), BUILDS), "make": (lambda text: testresults.read_run("make test", text), BUILDS),
    "not_built": (lambda text: testresults.read_failed("dotnet test", text), BUILDS), "no_match": (lambda text: testresults.read_failed("gradle test", text), BUILDS),
    "broken": (lambda text: own_run._broken(text, Path("no-folder"), Path("no-folder"), [], []), BUILDS), "failing": (own_run._failing, BUILDS),
    "findings": (lambda text: [list(predone_checks._reported(one, text)) for one in languages.LINTERS if one.name in ("clang-tidy", "biome", "dotnet format", "CMake build")], FINDINGS),
    "versions": (lambda text: [_probe(one).search(text) for one in ("c", "cpp", "kotlin")], [many("gcc"), many("g++"), many("kotlinc-jvm"), many("gcc0"), "gcc" + many("0")]),
    "openers": (lambda text: (parser.ends_in_call_opener(text), parser.unfinished_call(text)), ["```json" + many(" ") + "x", "```" + many(" "), many("``` ")]),
    "here_texts": (privacy._without_here_texts, [many("<<aa"), many("<<aa\n"), many("@'\n"), "".join(f"<<a{n}\n" for n in range(50_000))]),
    "requirements": (lambda text: (requirements._sentences(text), requirements._key_tokens(text)), ["# " + many("a "), "#" + many(" "), many("a"), many("a1"), many("aB"), many("a_")]),
    "orders": (run_end._own_sentences, [many("a")]), "starts": (schedule_rights.starts, [many("."), many(".a"), many("a.py.")]),
    "scheduler": (schedules._SCHEDULER_NAMES.search, [many("regist")]),
    "picks": (lambda text: [one([text]) for one in (testpicks.cargo, testpicks.dotnet, testpicks.mocha)], [many(" - "), many("(a"), many("a(")]),
    "commands": (lambda text: (testcalls.runner_call(text), testcalls.speaks_of_tests(text)), [many(" "), many("( "), many(") "), "a '\n'" + many(">") + "'\n'"]),
    "variables": (testcalls._SETS.match, ["set aa=a" + many(" ")]), "symbol": (references._name_of, [many("export "), many("a")]),
    "merge": (shell._RE_MERGE_STDERR.search, [many(" ") + "x"]), "comment": (shell._cmd_strip_comment_tail, ["&" + many(" ")]),
    "header": (files._HEADER_LINE_RE.match, ["def " + many("a")]), "asked": (testresults._asked_as, ["a.py::" + many("[")]),
}


@pytest.mark.parametrize("read, text", [pytest.param(read, text, id=f"{name}-{n}") for name, (read, texts) in READS.items() for n, text in enumerate(texts)])
def test_prepared_output_is_read_in_a_moment(read, text):
    head = text[:12] if len(text) > LONG else ""
    for length, most in ((1_500, 0.3), (20_000, 1)):
        quick(lambda length=length: read(head + text[len(head):length] + text[-3:]), most)
    quick(lambda: read(text))


def test_other_prepared_lines_are_read_in_a_moment(monkeypatch, tmp_path):
    (tmp_path / "test_a.c").write_text("TEST(a)", encoding="utf-8")
    monkeypatch.setattr(toolchains.sys, "platform", "win32")
    monkeypatch.setattr(toolchains, "_which", lambda *_, **__: "py")
    for length, most in ((20_000, 0.5), (LONG, 1)):
        quick(lambda length=length: own_run.named_for(tmp_path, "test_a.c", [many("a")[:length] + "!"]), most)
        monkeypatch.setattr(toolchains, "_run", lambda argv, length=length: (0, "-V:3.1" + many(".0")[:length] + "x a\n -V:a a" + many(" ")[:length] + "\x00\n"))
        quick(toolchains._py_launcher, most)
