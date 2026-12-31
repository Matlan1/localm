# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tables of test tools and linters (``testtools.py`` and ``linters.py`` in
``localm/plugins/coder/languages``) are complete, and the coder gives the answers
written down in ``tests/fixtures/coder_test_tool_answers.json``.

``python -m tests.plugins.coder.test_test_tool_table`` writes today's answers
into that file, for a change that means to alter them."""

from __future__ import annotations

import dataclasses
import json
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder.languages import testpicks
from localm.plugins.coder import (languages, predone_checks, project_checks, review_guard,
                                  session_tests, testcalls, testresults, testrunners)
from tests.plugins.coder.test_language_table import as_text, lists_of

COMPILE_CHECKS = True

ROOT = Path(__file__).resolve().parents[3]
CODER = ROOT / "localm" / "plugins" / "coder"
ANSWERS = ROOT / "tests" / "fixtures" / "coder_test_tool_answers.json"

_LINES = (
    "go test", "go test ./...", "go build", "go -C sub test", "cargo test", "cargo +nightly test",
    "cargo build", "cargo nextest run", "dotnet test", "dotnet build", "meson test -C build",
    "meson compile", "ctest", "ctest -R a", "cmake --build build", "mvn test", "mvn -pl core test",
    "mvn package", "mvn surefire:test", "mvnw test", "gradle test", "gradle :app:test", "gradle build",
    "gradle -x test build", "gradlew testDebugUnitTest", "make test", "make check", "make", "make -n test",
    "make -j4 test", "gmake test", "mingw32-make test", "just test", "pytest", "python -m pytest -q",
    "python -m unittest", "tox", "nox", "nose2", "nosetests", "python manage.py test", "python tests.py",
    "python run_tests.py", "python test_a.py", "npm test", "npm t", "npm run test", "npm run test:unit",
    "npm run build", "npm install", "yarn test", "pnpm test", "bun test", "deno test", "npx jest",
    "npx vitest run", "npx mocha", "npx ava", "npx jasmine", "node --test", "rspec", "rspec a_spec.rb",
    "bundle exec rspec", "phpunit", "vendor/bin/phpunit", "php vendor/bin/phpunit", "composer test",
    "pip install pytest", "echo go test", "")
_FORMS = ("{}", "cd x && {}", "A=1 {}", "{} | tail -5")
_PROGRAMS = ("go", "cargo", "dotnet", "meson", "ctest", "mvn", "mvnw", "gradle", "gradlew", "make",
             "npm", "yarn", "pnpm", "rspec", "phpunit")
_PLACES = ("{}.exe", "{}.cmd", "{}.bat", "./{}", "C:/a/{}.exe", '"C:/a b/{}.exe"', "'/a b/{}'", ".\\{}.bat")
_WORDS = (["test"], ["build"], [], ["--color=never", "test"], ["-pl", "test", "package"], ["check"])
_OPTIONS = ("-run", "--run", "--test", "-Dtest", "-Dit.test", "--tests", "--filter", "--filter-class",
            "--suite", "-R", "-L", "--tests-regex", "--label-regex", "-p", "--package", "-j", "-C",
            "--features", "-k", "--name", "a_test", "-v")
_LABELS = ("pytest", "py.test", "unittest", "tox", "nox", "nose2", "nosetests", "manage.py test",
           "script tests.py", "script run_tests.py", "script test_a.py", "npm test", "npm test:unit",
           "yarn test", "pnpm test", "bun test", "deno test", "jest", "vitest", "mocha", "ava", "avalon",
           "jasmine", "node --test", "go", "go test", "gopher", "cargo", "cargo test", "maven", "mvn",
           "composer test", "rake test", "rails test:models", "artisan test", "sail test", "pest", "minitest",
           "gradle", "rspec", "dotnet", "phpunit", "ctest", "meson", "make", "make test", "gmake test",
           "mingw32-make test", "just test", "cmake", "playwright", "")
_COMMANDS = (["npm", "test"], ["C:/n/npm.CMD", "test"], ["yarn.cmd", "test"], ["pnpm", "test"],
             ["bun", "test"], ["cargo", "test"], ["go", "test", "./..."], ["dotnet.exe", "test"],
             ["mvn", "-B", "test"], ["./mvnw", "test"], ["./gradlew", "test"], ["gradle", "test"],
             ["meson", "test"], ["make", "test"], ["make", "check"], ["C:/m/mingw32-make.exe", "test"],
             ["ctest"], ["cmake", "--build", "b"], ["python", "-m", "pytest", "-q"],
             ["python", "-m", "unittest"], ["other"], "make check", "npm test")
_SETTINGS = {
    **{name: "" for name in (
        "ruff.toml", ".ruff.toml", ".flake8", "basedpyrightconfig.json", "pyrightconfig.json",
        *(f"eslint.config.{e}" for e in ("js", "mjs", "cjs", "ts", "mts", "cts")),
        *(f".eslintrc{e}" for e in ("", ".js", ".cjs", ".json", ".yml", ".yaml")),
        "setup.cfg", "tox.ini", "pyproject.toml", "package.json")},
    "setup.cfg [flake8]": "[flake8]\n", "tox.ini [flake8]": "[flake8]\n",
    "pyproject.toml [tool.ruff]": "[tool.ruff]\n",
    "pyproject.toml [tool.ruff.lint]": "[tool.ruff.lint]\n",
    "pyproject.toml [tool.ruffles]": "[tool.ruffles]\n",
    "pyproject.toml [tool.pyright]": "[tool.pyright]\n",
    "pyproject.toml [tool.basedpyright]": "[tool.basedpyright]\n",
    "pyproject.toml all": "[tool.pyright]\n[tool.basedpyright]\n[tool.ruff]\n[tool.eslint]\n",
    "package.json eslintConfig": '{"eslintConfig": {}}', "package.json list": "[]",
    "package.json broken": "{",
}


def _call(line: str):
    call = testcalls.runner_call(line)
    return None if call is None else [
        list(v) if isinstance(v, tuple) else v for v in dataclasses.astuple(call)]


def _chosen(language: str) -> list[str]:
    settings = SimpleNamespace(languages=[("", language, None)], config_languages=[])
    ctx = SimpleNamespace(_folder_of=lambda cwd: "", settings=settings)
    return testrunners.preferred_order(Path("."), ctx)


def _linters(case: str, text: str) -> list[str]:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / case.split(" ")[0]).write_text(text, encoding="utf-8")
        return predone_checks.configured_linters(Path(folder))


def _covered(label: str) -> list[str]:
    run = session_tests.TestRun("", {}, label, "passed", "", Path("."))
    return sorted(set(run.languages()))


def answers() -> dict:
    """What the coder says about test tools and linters, as plain data."""
    typed = [form.format(line) for line in _LINES for form in _FORMS]
    placed = [f"{place.format(name)} test" for name in _PROGRAMS for place in _PLACES]
    lists = [[place.format(name).strip("\"'"), *words]
             for name in _PROGRAMS for place in ("{}", *_PLACES) for words in _WORDS]
    options = [text for o in _OPTIONS for text in (o, f"{o}=x", f"{o} x", f"-v {o} x")]
    return {
        "typed": {line: [testresults.test_program(line), _call(line)] for line in (*typed, *placed)},
        "lists": {" ".join(argv): testresults.test_program(argv) for argv in lists},
        "narrows": {f"{program}: {text}": testresults.narrows(program, text)
                    for program in ("go", "cargo", "maven", "gradle", "dotnet", "meson", "ctest", "npm", "")
                    for text in options},
        "covered": {label: _covered(label) for label in _LABELS},
        "order": {name: _chosen(name) for name in (
            "python", "javascript", "typescript", "java", "kotlin", "csharp", "fsharp", "c", "cpp",
            "go", "rust", "none")},
        "module_files": {kind: list(files) for kind, files in testrunners.MODULE_KINDS.items()},
        "names": {str(command): project_checks.check_name(command) for command in _COMMANDS},
        "linters": {case: _linters(case, text) for case, text in _SETTINGS.items()},
        "named_settings": {case: review_guard._is_ci_config(case)
                           for case in _SETTINGS if " " not in case},
    }


WRITTEN = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.is_file() else {}


@pytest.mark.parametrize("part", sorted(WRITTEN))
def test_every_answer_is_the_one_written_down(part):
    assert json.loads(json.dumps(answers()[part])) == WRITTEN[part]


def test_the_written_answers_hold_every_part():
    assert sorted(answers()) == sorted(WRITTEN) and WRITTEN


_POINTS = ("programs", "asks", "project_files", "module_files", "by_name", "picks")
_TOOLS = pytest.mark.parametrize("tool", languages.TEST_TOOLS, ids=lambda tool: tool.name)


@_TOOLS
def test_an_empty_point_has_a_reason(tool):
    empty = {p for p in _POINTS if not getattr(tool, p)}
    assert empty == set(tool.without), "each empty point needs a reason, each reason an empty point"
    assert all(tool.without.values())


@_TOOLS
def test_an_entry_fits_together(tool):
    re.compile(tool.labels)
    re.compile(tool.picks)
    assert tool.covers and all(e.startswith(".") and e == e.lower() for e in tool.covers)
    assert tool.asks in ("", "name", "word", "own")
    assert not tool.asks or tool.called in testresults._READERS, "its output needs a reader"
    assert (tool.asks == "own") == (tool.name in testresults._OWN)


@_TOOLS
def test_an_entry_holds_no_function_but_the_forms_of_names(tool):
    assert not any(map(callable, (getattr(tool, f.name) for f in dataclasses.fields(tool))))
    assert all(form.__module__ == testpicks.__name__ for form in tool.by_name.values())


def test_names_are_never_shared():
    called = [tool.called for tool in languages.TEST_TOOLS]
    programs = [p for tool in languages.TEST_TOOLS for p in tool.programs]
    linters = [linter.name for linter in languages.LINTERS]
    for names in (called, programs, linters):
        assert len(names) == len(set(names))


@pytest.mark.parametrize("label", [name for name in _LABELS if _covered(name)])
def test_a_run_belongs_to_one_tool(label):
    assert len([t.name for t in languages.TEST_TOOLS if re.match(t.labels, label)]) == 1


def test_every_tool_belongs_to_a_language_and_each_language_names_tools_that_are_there():
    named = {name for lang in languages.ALL for name in lang.test_tools}
    assert named == {tool.name for tool in languages.TEST_TOOLS}
    started = {tool.name for tool in languages.STARTED}
    assert {name for lang in languages.KNOWN for name in lang.test_tools} == started
    assert {tool.name for tool in languages.STARTED if not tool.by_name} == {"make", "composer"}


# Lists of test tools or linters outside the tables, by file and name, and what
# each is for.
_OTHER_LISTS = {
    "change_tests.py _FOR_EVERY_TEST": "files of test settings and helpers that every test may depend on",
    "testrunners.py picked": "the build tools whose test files are picked by the names of their classes",
    "php_ruby.py PLANS": "test tool to the function that plans its run",
    "langdetect.py package_manager": "names a packageManager field may give",
    "orders.py _NAMED": "test tools a person names when they say whether to run the tests",
    "schedules.py _COMMAND": "how a command line looks",
    "session_tests.py _COUNTED": "endings of the files whose change outdates a test run",
    "shell_guard.py _INTERPRETERS": "programs that run code they are given",
    "testcalls.py _CHECKS": "programs of a package script that run no tests",
    "testcalls.py _BUILDS": "programs that build other things than tests",
    "testcalls.py _JS_MANAGERS": "how the words of a command are read",
    "testcalls.py _MAKES": "how the words of a command are read",
    "testcalls.py _NAMES_ONLY": "programs that install what stands after them",
    "testcalls.py _PACKAGE_TEST": "how the package managers start the test script",
    "testcalls.py _PICKS_SHORT": "options of one letter that pick tests, by program",
    "testcalls.py _PLAIN_RUNNER": "how the words of a command are read",
    "testcalls.py _RUNNERS": "how the words of a command are read",
    "testcalls.py _RUNNER_WORD": "how the words of a command are read",
    "testcalls.py _RUNS_NONE": "programs that look at a folder of tests and run none",
    "testcalls.py _STARTERS": "programs that start the one named after them",
    "testcalls.py _STARTS_IT": "words before a test run that name no place",
    "testcalls.py only_checks": "package managers in a script that start another script",
    "testresults.py _GRADLE_BUILDS": "tasks of Gradle that build and run no tests",
    "testresults.py _NOT_BUILT": "how a build tool says that the code does not compile",
    "testresults.py english_env": "programs that may start dotnet",
    "testcalls.py _TASKS": "programs whose first word names a task",
    "testresults.py found": "programs that a line of a composer script starts tests with",
    "testresults.py held": "files of a project that can hold options of a test tool",
    "testresults.py ANY_TOOL": "test tools that start others",
    "testresults.py _OWN": "test tool to the function that reads its command",
    "testresults.py _READERS": "test tool to the function that reads its output",
    "testrunners.py _PLANS": "test tool to the function that plans its run",
    "tools/shell.py _BUILD_RUNNERS": "name the model gives to the test tool",
    "tools/shell.py _run_tests": "name the model gives to the test tool",
    "tools/shell.py shown": "how Cargo, Go, npm and Python show in a project",
}


def test_no_second_list_of_test_tools():
    known = {name for tool in languages.TEST_TOOLS for name in (tool.name, tool.called, *tool.programs)}
    known |= {linter.name for linter in languages.LINTERS} | {"pytest", "jest", "vitest"}
    found = {f"{file.relative_to(CODER).as_posix()} {name}"
             for file in CODER.rglob("*.py") if file.parent.name != "languages"
             for name in lists_of(file.read_text(encoding="utf-8"), known)}
    assert found == set(_OTHER_LISTS)


if __name__ == "__main__":
    ANSWERS.write_text(as_text(answers()), encoding="utf-8", newline="\n")
