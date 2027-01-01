# SPDX-License-Identifier: AGPL-3.0-or-later
"""The language table (``localm/plugins/coder/languages``) is complete, every
other list of languages in the coder is named here with what it is for, and the
coder gives the answers written down in
``tests/fixtures/coder_language_answers.json``.

``python -m tests.plugins.coder.test_language_table`` writes today's answers
into that file, for a change that means to alter them."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from localm.plugins.coder import (indexer, langdetect, languages, outline, review_guard,
                                  session_tests, syntaxcheck, toolchains)
from localm.plugins.coder.tools import cutoff, shell

ROOT = Path(__file__).resolve().parents[3]
CODER = ROOT / "localm" / "plugins" / "coder"
ANSWERS = ROOT / "tests" / "fixtures" / "coder_language_answers.json"

_ODD = (".h", ".mts", ".cts", ".pyi", ".pyw", ".fsi", ".fsx", ".vb", ".zsh", ".ps1", ".PY", ".Kt",
        "", ".unknown")
_TEST_NAMES = ("a.py", "test_a.py", "a_test.py", "conftest.py", "a.test.js", "a.spec.ts",
               "a.test.tsx", "a.spec.mjs", "a.test.cjs", "a_test.go", "ATest.java", "a_spec.rb",
               "UserTests.cs", "tests/x.rs", "test/x.c", "src/a.kt")
_SPOKEN = ("PHP", "ruby", "swift", "scala", "lua", "sh", "bash", "C++", " Go ", "nope", "vb")


def _plain(value):
    if isinstance(value, re.Pattern):
        return [value.pattern, value.flags]
    if isinstance(value, cutoff._Lang):
        return {name: _plain(getattr(value, name)) for name in value.__dataclass_fields__}
    return list(value) if isinstance(value, (tuple, list)) else value


def _ending_answers(ending: str) -> dict:
    low = ending.lower()
    return {
        "counted": langdetect._EXTENSIONS.get(low),
        "file": langdetect.extension_language("x" + ending),
        "map": indexer._lang_for_ext(low), "in_map": indexer._is_indexable_ext(low),
        "outline": outline._EXT_LANG.get(low, "unknown"), "outlined": low in outline.supported_suffixes(),
        "grammar": _plain(syntaxcheck._GRAMMARS.get(low)),
        "checked": low in syntaxcheck.CHECKED_SUFFIXES,
        "cutoff": _plain(cutoff._LANGS.get(low)),
        "reminded": session_tests.is_code("x" + ending),
        "tests_by": session_tests._CODE_SUFFIXES.get(ending),
        "path_tests": shell._file_language("x" + ending),
    }


def answers() -> dict:
    """What every list of languages in the coder says, as plain data."""
    endings = sorted({*langdetect._EXTENSIONS, *indexer._SYMBOL_LANGS, *outline._EXT_LANG,
                      *syntaxcheck._GRAMMARS, *cutoff._LANGS, *_ODD})
    spoken = sorted({*langdetect.DISPLAY_NAMES, *langdetect._ALIASES, *_SPOKEN})
    return {
        "endings": {e: _ending_answers(e) for e in endings},
        "names": {n: [langdetect.canonical_name(n), langdetect.DISPLAY_NAMES.get(n)]
                  for n in spoken},
        "shown_in_notes": syntaxcheck._DISPLAY,
        "project_files": {n: n in langdetect._AUX_MANIFESTS for n in sorted(langdetect._MANIFESTS)},
        "project_file_endings": {n: True for n in sorted(langdetect._MANIFEST_SUFFIXES)},
        "module_of": {k: _plain(v) for k, v in sorted(langdetect._MEMBER_ROOTS.items())},
        "skipped": {"map": sorted(indexer._SKIP_DIRS),
                    "session_tests": sorted(session_tests._SKIPPED_DIRS),
                    "python_files": sorted(shell._PY_SCAN_SKIP)},
        "version_programs": {k: [list(args), rx] for k, (args, rx) in toolchains._PROBES.items()},
        "outline_patterns": {k: [[kind, *_plain(rx)] for kind, rx in v]
                             for k, v in sorted(outline._PATTERNS.items())},
        "test_files": {n: [session_tests.test_file_kind(n), review_guard._is_test_file(n)]
                       for n in _TEST_NAMES},
    }


def as_text(found: dict) -> str:
    """*found* as JSON with one line per entry."""
    parts = []
    for name, entries in found.items():
        lines = ",\n".join(f"  {json.dumps(k)}: {json.dumps(v, sort_keys=True)}" for k, v in sorted(entries.items()))
        parts.append(f" {json.dumps(name)}: {{\n{lines}\n }}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


WRITTEN = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.is_file() else {}


@pytest.mark.parametrize("part", sorted(WRITTEN))
def test_every_list_gives_the_answers_written_down(part):
    assert json.loads(json.dumps(answers()[part])) == WRITTEN[part]


def test_the_written_answers_hold_every_list():
    assert sorted(answers()) == sorted(WRITTEN)


_POINTS = ("grammar", "lexer", "project_files", "version_program", "outline",
           "test_tools")


@pytest.mark.parametrize("lang", languages.ALL, ids=lambda lang: lang.name)
def test_an_empty_point_has_a_reason(lang):
    empty = {p for p in _POINTS if not getattr(lang, p)}
    if lang.project_endings or lang.helping_files:
        empty.discard("project_files")
    assert empty == set(lang.without), "each empty point needs a reason, each reason an empty point"
    assert all(lang.without.values())


@pytest.mark.parametrize("lang", languages.ALL, ids=lambda lang: lang.name)
def test_an_entry_fits_together(lang):
    assert set(lang.not_in) <= set(languages.USES)
    for use, left_out in lang.not_in.items():
        assert set(left_out) <= set(lang.endings), use
    assert all(e.startswith(".") and e == e.lower() for e in lang.endings)
    assert {*lang.grammars, *lang.lexers} <= set(lang.endings)
    assert bool(lang.used_in("syntax")) <= bool(lang.grammar) and lang.outline
    for _kind, pattern in lang.outline:
        assert re.compile(pattern).groups >= 2
    if lang.partly:
        assert not lang.project_files and not lang.used_in("counted")


@pytest.mark.parametrize("use", languages.USES)
def test_an_ending_belongs_to_one_language(use):
    found = [e for lang in languages.ALL for e in lang.used_in(use)]
    assert len(found) == len(set(found)) and found


def test_names_and_aliases_are_never_shared():
    said = [n for lang in languages.ALL for n in (lang.name, *lang.aliases)]
    assert len(said) == len(set(said))
    with pytest.raises(ValueError, match="unknown use"):
        languages.by_ending("nothing")


def test_a_partly_known_language_is_no_language_of_a_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nrequires-python = "==3.12.*"\n')
    for name in ("run.sh", "a.lua", "b.lua", "c.swift"):
        (tmp_path / name).write_text("")
    assert [lang.label() for lang in langdetect.detect_languages(tmp_path)] == ["Python 3.12"]
    with pytest.raises(ValueError, match="unknown language 'lua'"):
        langdetect.parse_language_spec("lua")


def test_the_table_imports_nothing_that_reads_it():
    for file in (CODER / "languages").glob("*.py"):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level < 2 and not (node.module or "").startswith("localm"), file
            elif isinstance(node, ast.Import):
                assert not any(a.name.startswith("localm") for a in node.names), file


# Lists of languages or their endings outside the table, by file and name, and
# what each is for.
_OTHER_LISTS = {
    "agent/loop.py _SHELL_FENCE_LANGS": "names of a code block that holds shell commands",
    "change_tests.py _FOR_EVERY_TEST": "test settings and helper files every test may depend on",
    "compaction_claims.py _PATH": "how a file name looks in the model's text",
    "data_guard.py _SHELLS": "programs that run a command line given to them",
    "grammars.py _PACKAGES": "grammar to its package; test_the_packages_are_those_localm_installs keeps it whole",
    "mcp_launch.py _SCRIPTS": "files an interpreter runs, programs and scripts alike",
    "predone_checks.py _SCRATCH_SUFFIXES": "files a task may leave behind by mistake",
    "requirements.py _FILE_SUFFIXES": "how a file name looks in a request",
    "schedules.py _COMMAND": "how a command line looks, scripts by their ending",
    "session_tests.py _COUNTED": "files whose change outdates a test run",
    "session_tests.py _USES": "how a test file names the code it tests, by test family",
    "shell_guard.py _INTERPRETERS": "programs that run code they are given",
    "syntaxcheck.py other_syntax_note": "languages checked by release or standard",
    "testresults.py _READERS": "test tool to the reader of its output",
    "testcalls.py _PLAIN_RUNNER": "test commands, not languages",
    "testcalls.py _SHELLS": "programs that run a command line given to them",
    "tools/shell.py _SCRIPT_BIN_SUFFIXES": "what a program installed by npm can be",
    "uses.py _ARROWS": "grammars in which -> stands before the name of a member",
    "versioncheck.py version_note": "languages checked by release or standard",
    "tools/shell.py _TEST_LANGUAGES": "languages whose test files are handed to the test program by their path",
    "tools/shell.py shown": "how Cargo, Go, npm and Python show in a project",
    "failure_report.py _JAVA_KEY": "how a stack trace names a place in the code",
}

_WORDS = re.compile(r"\.?[A-Za-z#+]+")


def _lists_of_languages(source: str) -> list[str]:
    """The names given to the literals of *source* that hold three or more
    languages or endings of languages, with or without the dot (:func:`lists_of`)."""
    return lists_of(source, {said for lang in languages.ALL
                             for said in (lang.name, *lang.endings, *(e[1:] for e in lang.endings))})


def lists_of(source: str, known: set[str]) -> list[str]:
    """The names given to the literals of *source* that hold three or more of
    *known*: a collection of them, or one text that joins them with ``|`` or
    blanks."""
    found = []

    def words(node) -> set:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return {node.value}
        return set()

    def visit(node, name):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            name = target.id if isinstance(target, ast.Name) else name
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
        if isinstance(node, (ast.Set, ast.Tuple, ast.List, ast.Dict)):
            items = node.keys if isinstance(node, ast.Dict) else node.elts
            if len(set().union(*map(words, items)) & known) >= 3:
                found.append(name)
                return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parts = [p for run in re.findall(r"[^\s()]*\|[^\s()]*|(?:\.\w+ ){2,}\.\w+", node.value)
                     for p in _WORDS.findall(run)]
            if len(set(parts) & known) >= 3:
                found.append(name)
        for child in ast.iter_child_nodes(node):
            visit(child, name)
    visit(ast.parse(source), "")
    return sorted(set(found))


def test_no_second_list_of_languages():
    found = {f"{file.relative_to(CODER).as_posix()} {name}"
             for file in CODER.rglob("*.py") if file.parent.name != "languages"
             for name in _lists_of_languages(file.read_text(encoding="utf-8"))}
    assert found == set(_OTHER_LISTS)


@pytest.mark.parametrize("source, name", [
    ('_X = {".go": 1, ".rs": 2, ".cs": 3}', "_X"),
    ('def f():\n    return a in (".js", ".ts", ".py")', "f"),
    ('_X = frozenset(("py", "js", "go", "md"))', "_X"),
    ('_X = re.compile(r"\\.(?:py|js|ts)$")', "_X"),
    ('_X = {"java": 1, "kotlin": 2, "rust": 3}', "_X"),
    ('_X = {"a": ".java .kt .scala"}', "_X"),
    ('_X = (".js", ".md", ".txt")', None),
    ('_X = "go to the c file, then java"', None),
])
def test_the_search_for_a_second_list(source, name):
    assert _lists_of_languages(source) == ([name] if name else [])


if __name__ == "__main__":
    ANSWERS.write_text(as_text(answers()), encoding="utf-8", newline="\n")
