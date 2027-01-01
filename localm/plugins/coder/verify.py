# SPDX-License-Identifier: AGPL-3.0-or-later
"""The verification oracle: run a check command and read its exit code.

This is the un-gameable core of goal mode. The HARNESS runs the command in a
subprocess and judges success solely by its exit code, so the model cannot
declare a premature success no matter what it claims in prose.

The agent loop runs the same check at its pre-done boundary in interactive REPL
and GUI sessions (``agent/loop.py``). ``cli/goal.py`` imports and re-exports
these names, so ``cli._run_verify`` / ``cli._goal_feedback`` stay exactly where
the CLI and its tests expect them.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import sys
from contextlib import nullcontext as _nullcontext
from pathlib import Path
from typing import Callable, Optional, Union

from .run_end import reason
from .tools.base import _partial_on_timeout, run_subprocess

# A command is either a shell string (user-supplied: pipes, &&, redirects all
# work) or an argv list (auto-detected: no shell quoting to get wrong, which
# matters because the Python runner is the project's interpreter and that path can contain
# spaces).
VerifyCommand = Union[str, list]

# A check that prints nothing and uses no CPU this long (seconds) is ended.
CHECK_IDLE_TIMEOUT_S = 600
# How a check that localm ended was ended.
STOPPED = f"stopped after {CHECK_IDLE_TIMEOUT_S} s without output"


class FoundCommand(str):
    """A command line that localm found for the project itself."""


class VerifyOutcome(tuple):
    """``(exit_code, output)``, plus ``launch_failed``, ``stopped`` (the command was
    ended by localm for printing nothing and using no CPU) and ``cancelled`` (it was
    ended because the run was).

    Callers unpack it as a 2-tuple. ``launch_failed`` says the command never
    STARTED, which :func:`run_verify` knows directly (it caught the OSError) and
    which no exit code carries: npm returns 127 when a test script's binary is
    missing, a check that very much RAN and FAILED, and `npm test` is exactly
    what auto-detection produces.

    A plain tuple (a test double patching ``cli._run_verify``) has no such
    attribute, and :func:`launch_failed` reads it as False."""

    stopped: bool
    cancelled: bool
    why: str        # what was missing for a command that would have needed a download

    def __new__(cls, code: int, output: str, launch_failed: bool = False,
                stopped: bool = False, cancelled: bool = False, why: str = ""):
        outcome = super().__new__(cls, (code, output))
        outcome.why = why
        outcome.launch_failed = launch_failed
        outcome.stopped = stopped
        outcome.cancelled = cancelled
        return outcome


def launch_failed(outcome) -> bool:
    """Did *outcome*'s command fail to start? False for anything not saying so."""
    return bool(getattr(outcome, "launch_failed", False))


def stopped(outcome) -> bool:
    """Was *outcome*'s command ended by localm before it finished? It then says
    nothing about the code."""
    return bool(getattr(outcome, "stopped", False))


def cancelled(outcome) -> bool:
    """Was *outcome*'s command ended because the run was stopped?"""
    return bool(getattr(outcome, "cancelled", False))


_SHELL_BUILTINS = frozenset({
    ".", ":", "[", "alias", "assert", "break", "call", "cd", "chdir", "cls", "color",
    "continue", "copy", "date", "del", "dir", "echo", "eval", "exec", "exit", "export",
    "false", "for", "if", "md", "mkdir", "mklink", "move", "path", "popd", "pushd",
    "pwd", "rd", "read", "ren", "rename", "rmdir", "set", "setlocal", "shift", "source",
    "start", "test", "time", "title", "true", "type", "ulimit", "umask", "unset",
    "ver", "verify", "vol", "wait",
})

_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _missing_program(command: VerifyCommand, work_dir: Path) -> Optional[str]:
    """The first word of a shell-string *command* when it names a program that
    does not exist (not on PATH, not in *work_dir*, not a shell builtin), else
    None. A list command is executed directly and reports a missing program
    itself, so it is never looked up here. Any doubt (an assignment, a
    redirect, a path, an unparsable line) answers None."""
    if not isinstance(command, str):
        return None
    try:
        words = shlex.split(command, posix=sys.platform != "win32")
    except ValueError:
        return None
    if not words:
        return None
    first = words[0].strip("\"'")
    if (not first or first.lower() in _SHELL_BUILTINS or _ENV_ASSIGNMENT.match(first)
            or any(c in first for c in "/\\%$`()<>|&;*?~!{}")):
        return None
    try:
        if shutil.which(first) is not None:
            return None
        exts = [""] + (os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
                       if sys.platform == "win32" else [])
        if any((work_dir / (first + ext)).exists() for ext in exts):
            return None
    except OSError:
        return None
    return first


def run_verify(command: VerifyCommand, work_dir: Path,
               cancel: Optional[Callable[[], bool]] = None, fetching: Optional[list[str]] = None) -> VerifyOutcome:
    """Run the verification *command* in *work_dir*; return (exit_code, output).

    A STRING command is run through the platform shell wrapper (the same list
    form the run_shell tool uses), so a compound command like 'pytest -x && ruff
    check' works. A LIST command is executed directly as argv, which is how
    auto-detected commands arrive (see :func:`detect_verify_command`) - joining
    them into a shell string would break on an interpreter path containing
    spaces. Either way the harness - not the model - runs it, so its exit code is
    an un-gameable judge of success. A list or a :class:`FoundCommand` downloads nothing
    (``own_run``); when it would (*fetching*: changed build files that do), or lacks a package, it counts as not started.

    There is no time limit. A command that prints nothing and uses no CPU for
    ``CHECK_IDLE_TIMEOUT_S`` seconds is ended (:func:`stopped`), and so is one whose
    run is stopped (*cancel* answers True, :func:`cancelled`); the output it
    produced until then is preserved."""
    missing = _missing_program(command, work_dir)
    if missing is not None:
        return VerifyOutcome(125, "failed to run verification command: command "
                             "not found: %s" % missing, launch_failed=True)
    from . import own_run
    from .testresults import test_env, test_program
    own, variables, tool = isinstance(command, FoundCommand) or not isinstance(command, str) and bool(command), {}, ""
    if own:
        tool, words = test_program(command) or "", [str(part) for part in (command if isinstance(command, list) else (
            word.strip("\"'") for word in shlex.split(str(command).rpartition(" && ")[2], posix=sys.platform != "win32")))]
        if why := own_run.cannot_start(work_dir, tool, " ".join(words[1:]) if tool == "deno" else words[0], [work_dir / f for f in fetching or ()]):
            return VerifyOutcome(125, why, launch_failed=True, why=why)
        command, variables = own_run.offline(command if isinstance(command, str) else words, work_dir)
    with own_run.put_back(tool, work_dir) as stuck:
        result = run_subprocess(command, work_dir, timeout=None, cancel=cancel,
                                idle_timeout=CHECK_IDLE_TIMEOUT_S,
                                shell_wrap=isinstance(command, str), env=test_env(command, variables))
    if stuck:
        from localm.debuglog import logger
        logger.warning("verify: %s could not be put back as it was", ", ".join(stuck))
    if result.cancelled:
        return VerifyOutcome(124, "stopped with the run", cancelled=True)
    if result.timed_out:
        return VerifyOutcome(124, "verification command timed out: no output for %ds%s" % (
            CHECK_IDLE_TIMEOUT_S, _partial_on_timeout(result)), stopped=True)
    if result.not_found or result.error is not None:
        # The launch itself raised, so this is the ONE place that knows, first
        # hand, that nothing ran. It is recorded on the outcome; 125 remains a
        # display code, never the evidence.
        return VerifyOutcome(125, "failed to run verification command: %s" % (
            result.error or "command not found"), launch_failed=True)
    output = f"{result.stdout or ''}{result.stderr or ''}"
    if own and result.returncode and (own_run.NOT_FETCHED.search(output) or own_run.not_in_project(output, work_dir)) and not own_run.failed(tool, output, work_dir, work_dir, ()):
        return VerifyOutcome(125, output, launch_failed=True, why=own_run.telling_line(output))
    if result.returncode and tool in ("bats", "pester"):
        from .testresults import NONE, read_failed
        state, why = read_failed(command, output)
        if state == NONE:       # no test ran: no tool for them, or none found
            return VerifyOutcome(125, output, launch_failed=True, why=why)
    return VerifyOutcome(result.returncode, output)


def unproven(command: VerifyCommand, code: int, output: str, cwd: Optional[Path] = None) -> tuple[str, str]:
    """``(state, reason)`` for a check that ended with exit code 0 in the folder *cwd* and proves
    nothing: ``testresults.NONE`` when no test ran, ``testresults.FAILED`` when
    tests failed and the project's build lets that pass, ``testresults.UNSURE``
    when the output casts doubt on it. ``("", "")`` for any other result."""
    from .testcalls import all_skipped, runner_call
    from .testresults import FAILED, NONE, UNSURE, read_run
    if code != 0:
        return "", ""
    state, why = read_run(command, output, cwd)
    if all_skipped(output) and runner_call(command if isinstance(command, str) else shlex.join(command)):
        return NONE, reason("skipped")
    return (state, why) if state in (NONE, FAILED, UNSURE) else ("", "")


def command_text(command: VerifyCommand) -> str:
    """Render *command* for display in a prompt or a console message."""
    if isinstance(command, str):
        return command
    return " ".join(str(part) for part in command)


def verify_feedback(until_cmd: VerifyCommand, code: int, output: str) -> str:
    """The failure message fed back to the model for another fix attempt.

    Ends with ``failure_report.HOW_TO_CORRECT``."""
    from .failure_report import HOW_TO_CORRECT, failure_report
    report = failure_report(output)
    return (
        f"The verification command `{command_text(until_cmd)}` failed with exit "
        f"code {code}. Output:\n{report}\n\n"
        f"{HOW_TO_CORRECT}"
    )


def stopped_feedback(until_cmd: VerifyCommand, output: str) -> str:
    """The message that tells the model its check was ended before it finished."""
    tail = (output or "").strip()[-1500:]
    return (
        f"[check] The verification command `{command_text(until_cmd)}` was started and "
        f"localm stopped it before it finished:\n{tail}\n\n"
        "It gave no answer, so it says nothing about your change and is no failure. "
        "Only if your change can make the program wait for ever, correct that. "
        "Otherwise change nothing and give your final answer.")


def is_inconclusive(command: VerifyCommand, code: int,
                    did_not_start: bool = False) -> bool:
    """True when the check did not actually run anything.

    Two cases. The command never STARTED - which the caller must pass in as
    *did_not_start*, from :func:`launch_failed` on the outcome, because it is
    knowledge only :func:`run_verify` has and no exit code reliably carries. And
    the exit 5 of pytest and unittest (no tests collected).

    Neither is a failure the model can fix by editing code, and neither is a
    pass. The caller settles the gate, says plainly that nothing was verified,
    and records ``last_verify_state == "inconclusive"`` so a programmatic
    consumer (the GUI's final event) can tell this apart from a green run.
    ``tool_run_tests`` makes the same distinction.

    125/126/127 are NOT treated as inconclusive. A command that ran perfectly
    well can return them - npm exits 127 when a test script's binary is missing,
    and `npm test` is exactly what auto-detection produces - so such a check is
    reported as the failure it looks like and the model gets its retries."""
    return did_not_start or (code == 5 and bool(re.search(r"\b(?:pytest|unittest)\b", command_text(command))))


def inconclusive_reason(command: VerifyCommand, code: int,
                        did_not_start: bool = False) -> str:
    """Why :func:`is_inconclusive` held, phrased for the user and the log."""
    if did_not_start:
        return "could not run"
    return "collected no tests"


# ------------------------------------------------------------------ #
#  Auto-detection: is there an obvious project check to run?           #
# ------------------------------------------------------------------ #

def detect_verify_command(cwd: Path, ctx=None) -> Optional[VerifyCommand]:
    """The project's obvious check command, or None when there isn't one.

    Resolution order:

    1. An explicit ``verify`` key in ``.localcoder/config.toml`` - the user's own
       choice, used verbatim (as a shell string).
    2. An auto-detected test runner, but ONLY when the project shows positive
       evidence of having a test setup (see :func:`_has_project_check`).

    The command SHAPE is delegated to ``tools/shell.py``'s ``_detect_test_runner``
    so the oracle runs exactly what the ``run_tests`` tool would run. What is
    added here is the confidence gate: ``_detect_test_runner`` always returns
    something (it falls back to pytest), so without the gate a project with no
    tests at all would get pytest and exit 5 forever.

    The gate asks two things, and BOTH have to hold: does this project have a
    test setup, and can its runner actually be started here (see
    :func:`_has_project_check`).
    """
    from .data_guard import near_path
    from .toolchains import using_context
    with using_context(ctx) if ctx is not None else _nullcontext():
        return _detect_verify_command(near_path(cwd))


def _detect_verify_command(cwd: Path) -> Optional[VerifyCommand]:
    from .project_config import ProjectConfigUnreadable, load_project_config
    try:
        configured = load_project_config(cwd).get("verify")
    except ProjectConfigUnreadable as e:
        # Say so rather than quietly auto-detecting: the project may configure a
        # DIFFERENT verify command. A note, not a refusal - this runs mid
        # session.
        from localm.debuglog import logger
        logger.warning("verify: ignoring the project config (%s); falling back "
                       "to auto-detection", e)
        configured = None
    if configured:
        return str(configured)
    if not _has_project_check(cwd):
        return None
    from .tools.shell import _detect_test_runner
    found = _detect_test_runner(cwd)
    return FoundCommand(found) if isinstance(found, str) else found


def _has_project_check(cwd: Path) -> bool:
    """Positive evidence that *cwd* has a RUNNABLE test setup.

    Asks the same detection ``_detect_test_runner`` uses (``tools.shell._detect_test``),
    so whichever runner is accepted here is the one whose command is run.

    Runnable, not merely present: a project file proves the project's SHAPE, not
    that its runner is installed. A check that cannot run is not a check, so the
    answer is no oracle rather than one that returns 125 on every gated turn. A
    build-tool project whose run would first have to configure a new build
    folder is not a check either (the oracle runs every gated turn)."""
    from .tools.shell import _detect_test, _has_js_test_script, _package_manager
    kind, value = _detect_test(cwd)
    if kind in ("cargo", "go"):
        # `cargo test` and `go test ./...` also compile, so they are never vacuous.
        return _runner_available(kind, cwd)
    if kind in ("js", "deno"):
        from .session_tests import _test_files, test_file_kind
        manager = _package_manager(cwd) if kind == "js" else "deno"
        return (_has_js_test_script(cwd) or "task" in value or manager in ("bun", "deno") and any(
            test_file_kind(file) == "js" for file in _test_files(cwd))) and _runner_available(manager, cwd)
    if kind == "python":
        return _has_python_tests(cwd) and _project_pytest_available(cwd)
    if kind == "plan":
        if value.fresh:
            _log_no_oracle("%s needs a build folder configured first" % value.runner)
            return False
        from .session_tests import _test_files, test_file_kind
        from .script_tests import PLANS
        from .testrunners import BY_PATH
        return (value.runner not in BY_PATH or value.runner == "composer" or value.runner in PLANS     # those have a plan only with tests
                or any(test_file_kind(file) in ("php", "ruby") for file in _test_files(cwd)))
    _log_no_oracle(str(value))
    return False


def _runner_available(name: str, cwd: Path) -> bool:
    """True when *name* resolves to something argv-list execution can launch
    outside the project *cwd* and the current folder (``shell.resolve_tool``)."""
    from .tools.shell import resolve_tool
    if resolve_tool(name, cwd) is not None:
        return True
    _log_no_oracle("%s is not on PATH outside the project" % name)
    return False


def _project_pytest_available(cwd: Path) -> bool:
    """True when the PROJECT has a Python that can run pytest (see
    :func:`localm.plugins.coder.pyenv.find_project_python`).

    The detected command runs that interpreter, so it is the one asked: localm's
    own environment says nothing about the project's packages."""
    from .pyenv import find_project_python
    found = find_project_python(cwd)
    if found.python is None:
        _log_no_oracle(found.reason)
        return False
    return True


def no_check_reason(cwd: Path, ctx=None) -> Optional[str]:
    """Why a project that HAS a test setup gets no automatic check, or None
    when that is not the reason (no setup, or a check was found): a build tool
    that cannot run, a build folder not configured yet, or no Python that can
    run the project's pytest.

    Lets a "no check found" message say what to fix instead of implying the
    test setup itself is missing."""
    from .data_guard import near_path
    from .toolchains import using_context
    with using_context(ctx) if ctx is not None else _nullcontext():
        return _no_check_reason(near_path(cwd))


def _no_check_reason(cwd: Path) -> Optional[str]:
    from .tools.shell import _detect_test
    kind, value = _detect_test(cwd)
    if kind == "blocked":
        return str(value)
    if kind == "plan" and value.fresh:
        return (f"the {value.runner} project has no configured build folder yet; "
                "run_tests configures one into build/ on its first run")
    if kind != "python":
        return None
    if not _has_python_tests(cwd):
        return None
    from .pyenv import find_project_python
    return find_project_python(cwd).reason or None


def _log_no_oracle(why: str) -> None:
    """Record why detection declined, so an absent gate stays discoverable.

    Without it the user sees no verification line and cannot tell whether the
    project has no check or the runner is missing."""
    import logging
    logging.getLogger(__name__).debug(
        "no verification oracle: %s", why)


def _has_python_tests(cwd: Path) -> bool:
    """True when the project looks like it has a pytest suite: a pytest config
    section, or test files where pytest would look for them."""
    for name, marker in (("pytest.ini", None),
                         ("pyproject.toml", "[tool.pytest"),
                         ("tox.ini", "[pytest]"),
                         ("setup.cfg", "[tool:pytest]")):
        path = cwd / name
        if not path.is_file():
            continue
        if marker is None:
            return True
        try:
            if marker in path.read_text(encoding="utf-8", errors="replace"):
                return True
        except OSError:
            continue
    for directory in (cwd, cwd / "tests", cwd / "test"):
        if not directory.is_dir():
            continue
        try:
            for entry in directory.iterdir():
                if not entry.is_file():
                    continue
                if entry.name.startswith("test_") and entry.suffix == ".py":
                    return True
                if entry.name.endswith("_test.py"):
                    return True
        except OSError:
            continue
    return False
