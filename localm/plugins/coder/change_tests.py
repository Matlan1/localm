# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tests of a change in a project with many test files.

:func:`of_the_change` picks them, or says with None that all tests are to run. :func:`run_chosen` runs them for a
call of ``run_tests``. Which of both a person wants stands in ``which_tests``.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import languages
from .which_tests import FEW_TEST_FILES

EVERYTHING = 'tests="all" runs every test.'
_NAMED = 5      # how many test files a line names

# Files that hold nothing but what every test may depend on.
_FOR_EVERY_TEST = re.compile(
    r"(?:^|/)(?:conftest\.py|\.?pytest\.ini|(?:jest|vitest|playwright|karma)\.(?:config|workspace|setup)\.[\w.]+|\.mocharc\.\w+|\.rspec"
    r"|phpunit(?:\.dist)?\.xml(?:\.dist)?|(?:spec|rails|test)_helper\.rb)$")
# Files that hold test settings among others, with the pattern of that part.
_TEST_PART = {
    "pyproject.toml": re.compile(r"^\[tool\.pytest\b[^\n]*\n(?:(?!\[)[^\n]*\n?)*", re.M),
    "setup.cfg": re.compile(r"^\[tool:pytest\][^\n]*\n(?:(?!\[)[^\n]*\n?)*", re.M),
    "tox.ini": re.compile(r"^\[pytest\][^\n]*\n(?:(?!\[)[^\n]*\n?)*", re.M),
}


@dataclass(frozen=True)
class Chosen:
    """The test *files* of a change among *every* test file of the project or folder. *without* are the changed code files no
    test was found for, *outside* those whose tests lie outside the folder, *cut* says for a changed file how many of how
    many of its tests were taken."""

    files: tuple[str, ...]
    every: int
    without: tuple[str, ...] = ()
    outside: tuple[str, ...] = ()
    cut: dict = field(default_factory=dict)

    @property
    def others(self) -> int:
        """How many test files are not among the chosen ones."""
        return max(0, self.every - len(self.files))


def names(files, most: int = _NAMED) -> str:
    """*files* in one line, the first *most* by name."""
    files = list(files)
    return ", ".join(files[:most]) + (f" and {len(files) - most} more" if len(files) > most else "")


def _test_part(rel: str, text: str) -> object:
    """What the file *rel* with the *text* says about tests."""
    if Path(rel).name != "package.json":
        return _TEST_PART[Path(rel).name].findall(text)
    with contextlib.suppress(ValueError, AttributeError, RecursionError):
        package = json.loads(text)
        return [package.get(key) for key in ("jest", "vitest", "mocha", "ava")] + [(package.get("scripts") or {}).get("test")]
    return text


def _for_every_test(tests, rel: str) -> bool:
    """Whether the changed file *rel* may matter to every test: one of test settings or helpers, or one whose part about tests
    changed. *tests* is the run's ``SessionTests``."""
    if _FOR_EVERY_TEST.search(rel):
        return True
    if Path(rel).name not in (*_TEST_PART, "package.json"):
        return False
    before = tests.text_before(rel)
    return before is None or _test_part(rel, before) != _test_part(rel, tests._text(rel))


def _all_or_none(cwd: Path, files: list[str]) -> bool:
    """Whether a test tool that has to run some of *files* can only run all tests."""
    from .session_tests import _BY_FILE, _by_tool, test_file_kind
    from .testrunners import NotRunnable, picked, tool_for
    for root, mine in _by_tool(cwd, [f for f in files if test_file_kind(f, cwd) not in _BY_FILE]):
        inside = [(cwd.resolve() / rel).relative_to(root).as_posix() for rel in mine]
        with contextlib.suppress(NotRunnable):      # they are named as not run
            tool, _plan = tool_for(root, inside[0])
            if any(path == "." and not picks for _files, path, picks in picked(tool, root, inside)):
                return True
    return False


def _runs(runner: str, file: str) -> bool:
    """Whether the *runner* that run_tests was given can run the test *file*."""
    lang = languages.of_file(file)
    if runner in ("pytest", "unittest"):
        runner = "python"
    return runner == "auto" or lang is not None and any(
        tool.name in lang.test_tools for tool in languages.TEST_TOOLS if runner in (tool.name, tool.called, *tool.programs))


def of_the_change(tests, folder: str = ".", runner: str = "auto") -> Optional[Chosen]:
    """The tests of what changed since the task began, among those in *folder* that *runner* runs. *tests* is the run's
    ``SessionTests`` after a ``look``. None when all tests are to run: no code changed, the project or folder has few test
    files, a file every test may depend on changed, or the tool cannot run single files."""
    from .session_tests import test_file_kind
    changed = tests.changed()
    if not any(tests.is_code(rel) for rel in changed):
        return None
    root = (tests.cwd / folder).resolve()

    def there(file: str) -> bool:
        return (tests.cwd / file).resolve().is_relative_to(root) and _runs(runner, file)
    every = [file for file in tests._own_tests() if there(file)]
    if len(every) <= FEW_TEST_FILES or any(_for_every_test(tests, rel) for rel in changed):
        return None
    needed, without, cut = tests._needed(changed), tuple(tests.uncovered), dict(tests.cut_tests)
    files = [file for file in needed if there(file)]
    if _all_or_none(tests.cwd, files):
        return None
    outside = tuple(rel for rel in changed if tests.is_code(rel) and not test_file_kind(rel) and rel not in without) if (
        needed and not files) else ()
    return Chosen(tuple(files), max(len(every), len(files)), without, outside, cut)


def picks_tests(cwd: Path, chosen: Chosen, extra_args: str) -> bool:
    """Whether the *extra_args* of a call in *cwd* pick some of the tests: a file or folder, or an option that does so in a
    test tool of the *chosen* files."""
    from .session_tests import _PICKS_BY_NAME
    from .testresults import narrows
    from .tools.shell import extra_words
    if any(_PICKS_BY_NAME.fullmatch(word) or word[0] != "-" and (cwd / word.split("::")[0]).exists() for word in extra_words(extra_args)):
        return True
    tools = {name for file in chosen.files if (lang := languages.of_file(file)) for name in lang.test_tools}
    return bool(extra_args) and any(narrows(tool.called, extra_args) for tool in languages.TEST_TOOLS if tool.name in tools)


def first_line(chosen: Chosen) -> str:
    """What a run of *chosen* took and what it left, for the model and the person."""
    line = f"Ran the tests of the changed files: {names(chosen.files)} ({len(chosen.files)} of {chosen.every} test files)."
    for rel, (taken, of) in chosen.cut.items():
        line += f" {taken} of the {of} test files for {rel}."
    if chosen.without:
        line += f" No test file belongs to {names(chosen.without)}."
    return line


def nothing_line(chosen: Chosen, folder: str) -> str:
    """Why no test ran for *chosen* without files."""
    if chosen.outside:
        return f"The tests of the changed files ({names(chosen.outside)}) lie outside {folder}. Nothing ran."
    return f"No test file belongs to the changed files ({names(chosen.without)}). Nothing ran."


def run_chosen(tests, chosen: Chosen, folder: str, extra_args: str, cancel: Optional[Callable[[], bool]], may_start: Callable[[], bool]):
    """Run *chosen* for a call of ``run_tests`` with *extra_args* and record it in *tests*. Returns the ToolResult and the state of the run
    (``SessionRun.state``), "" when nothing started."""
    from .session_tests import run_session_tests
    from .tools.base import NOTHING, ToolResult, because
    from .tools.shell import _test_facts, _truncate
    if not chosen.files:
        said = nothing_line(chosen, folder)
        return ToolResult(ok=True, summary="tests no tests found", outcome=NOTHING, why=because("no_tests"), shown=said,
                          output=f"<status>no tests found</status>\n<note>{said} {EVERYTHING}</note>"), ""
    began = tests.look()
    outcome = run_session_tests(tests.cwd, list(chosen.files), cancel=cancel, changed=tests.changed(), may_start=may_start,
                                asked=True, extra=extra_args)
    if cancel is not None and cancel():
        return ToolResult.error("Test run killed: the run was stopped or cancelled", why=because("stopped")), ""
    tests.settle(outcome, began)
    said = first_line(chosen)
    printed = "\n\n".join([*(text for _files, text in outcome.green_runs), *filter(None, [outcome.output])]).strip()
    whole = outcome.state == "passed" and not (outcome.unrun or chosen.without)
    status = {"passed": "passed", "failed": "failed (exit 1)", "unfinished": "did not finish"}.get(outcome.state, "no tests found")
    left = "".join(f"\n{file}: {why or 'did not run'}" for file, why in outcome.why.items())
    output, cut = _truncate(printed or "(no output)")
    facts = _test_facts(status, printed, 1) if outcome.state != "unfinished" else {"why": because("time_limit")}
    return ToolResult(
        ok=outcome.state == "passed", summary=f"tests {status}", tests_ran=whole, truncated=cut, test_output=printed,
        shown=f"{said}\n\n{printed}".strip(),
        output=f"<note>{said} {EVERYTHING}</note>\n<status>{status}</status>\n"
               + (f"<not_run>{left}\n</not_run>\n" if left else "") + f"<output>\n{output}\n</output>", **facts), outcome.state
