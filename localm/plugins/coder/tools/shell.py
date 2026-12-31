# SPDX-License-Identifier: AGPL-3.0-or-later
"""Process-execution tools: ``run_shell`` (with the shell-vs-arglist routing and
privacy-env hook) and ``run_tests`` (test-runner autodetection)."""

from __future__ import annotations

import contextlib
import os
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from localm.pathsafe import is_unc_or_device_path
from .. import languages
from ..languages.getting import comes_from
from ..pyenv import find_any_python, find_project_python
from ..langdetect import package_manager as _package_manager
from .base import (
    DONE,
    FAILED as CALL_FAILED,
    NOTHING,
    ToolResult,
    _partial_on_timeout,
    _truncate,
    because,
    platform_shell,
    run_subprocess,
)

class CommandNotRunnable(ValueError):
    """A command line the platform shell cannot run as written."""


def _needs_shell(command: str) -> bool:
    """Return True when the command uses shell operators that require a real shell.

    A line break outside quotes counts: it separates two commands."""
    # Characters that only mean something inside a shell
    shell_chars = {"&", "|", ";", "<", ">", "$", "`", "~", "(", ")", "{", "}", "!", "\\", "*", "?",
                   "\n", "\r"}
    in_single = False
    in_double = False
    for ch in command:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double and ch in shell_chars:
            return True
    return False


def _split_command(command: str, escapes: Optional[bool] = None) -> list[str]:
    """Split *command* into an argument list, with the quote characters REMOVED.
    A backslash takes the meaning from the character behind it only with *escapes*, by default everywhere but on Windows.

    A quoted path is the normal way to pass a path containing spaces, and what
    must reach the process is the path, not the quotes around it. Posix mode is
    what does that removal; ``shlex.split(posix=False)`` leaves the quotes on
    the token, and it also gets the token BOUNDARIES wrong, honouring a quote
    only where one OPENS a token, so ``--message="a b"`` splits into
    ``['--message="a', 'b"']``.

    ``lex.escape = ""`` is the load-bearing Windows line: posix rules read a
    backslash as an escape, which turns ``dir sub\\dir\\f.txt`` into
    ``dir subdirf.txt`` and drops a separator from a UNC ``"\\\\host\\share"``.
    On Windows a backslash is a path separator and nothing else, so the escape
    character is cleared.

    ``lex.commenters`` is cleared for the same reason :func:`shlex.split` clears
    it: otherwise ``#`` opens a comment and truncates the rest, losing the
    message in ``git commit -m "fix #42"``.

    Malformed quoting raises ``ValueError``, which the caller turns into the
    shell fallback.
    """
    import shlex

    lex = shlex.shlex(command, posix=True)
    lex.whitespace_split = True
    lex.commenters = ""
    if not (sys.platform != "win32" if escapes is None else escapes):
        lex.escape = ""
    return list(lex)


def extra_words(extra_args: str) -> list[str]:
    """The arguments *extra_args* holds: what is in quotes is one of them, without
    the quotes; a backslash stays as it is. With a quote that is never closed, every
    space separates."""
    try:
        return _split_command(extra_args or "", escapes=False)
    except ValueError:
        return extra_args.split()


def join_words(words: Sequence[str]) -> str:
    """The text that :func:`extra_words` takes apart into *words*."""
    import shlex
    return " ".join(shlex.quote(word) if not word or re.search(r"[\s'\"]", word) else word for word in words)


def _shell_argv(command: str) -> list[str] | str:
    """Route *command* to an argument list, or to the platform shell.

    When the command contains no shell operators (pipes, redirects, globs,
    variable expansion, etc.) it is parsed with :func:`_split_command` and
    returned as a plain argument list - no shell injection possible. Otherwise
    it falls back to the system shell (cmd /S /C on Windows, /bin/sh -c elsewhere),
    whose launch form is a raw command-line STRING on Windows and a list on
    POSIX (see :func:`base.platform_shell`).

    This is the ONE place that decision is made, so the blocking ``run_shell``
    and the background ``run_shell_background`` cannot drift into different
    security postures.

    A command of several lines always goes through the shell, so every line
    runs; on Windows its lines are joined for cmd.exe (:func:`_cmd_join_lines`).
    Raises :class:`CommandNotRunnable` when cmd.exe cannot run it as written.
    """
    if _needs_shell(command.strip()):
        # Complex command - must go through a shell
        return _shell_form(command)
    try:
        argv = _split_command(command)
    except ValueError:
        # Malformed quoting - fall back to shell
        return _shell_form(command)
    # Shell builtins (echo, dir, type, …) have no executable on disk, so
    # argument-list mode would fail with "file not found". They are resolved via
    # resolve_runner() and unresolvable names are routed through the shell.
    # This lookup is why _split_command must remove quotes: a still-quoted token
    # resolves to None and falls through to the shell route.
    #
    # resolve_runner(), not a bare shutil.which() truthiness check: npm, yarn
    # and npx ship as .CMD shims on Windows, and this argv list is launched via
    # CreateProcess, which cannot start a bare "npm" even though which() finds
    # npm.CMD on PATH. Only the resolved path, with its extension, launches.
    if not argv:
        return _shell_form(command)
    resolved = resolve_runner(argv[0])
    if resolved is None:
        return _shell_form(command)
    if sys.platform == "win32" and resolved.lower().endswith((".cmd", ".bat")):
        return platform_shell(_batch_command_line(resolved, argv[1:]))
    return [resolved, *argv[1:]]


# Characters cmd.exe reads as syntax or as an argument separator outside quotes.
_CMD_SPECIAL = frozenset(" \t&|<>^(),;=!")


def _batch_command_line(program: str, args: list[str]) -> str:
    """The cmd.exe line that runs the ``.cmd``/``.bat`` *program* with *args*
    as literal arguments.

    Windows runs a batch file through cmd.exe, which reads ``&``, ``|``, ``<``,
    ``>`` and ``^`` in an unquoted argument as command syntax, so every argument
    holding one of :data:`_CMD_SPECIAL` (or nothing) is double-quoted, and the
    program path always is. Raises :class:`CommandNotRunnable` for an argument
    holding ``"``, ``%`` or a line break, which cmd.exe cannot be given
    literally."""
    parts = ['"' + program + '"']
    for arg in args:
        if any(c in arg for c in '"%\r\n'):
            raise CommandNotRunnable(
                f"This command runs {Path(program).name}, a batch program that "
                "Windows starts through cmd.exe, and one of its arguments holds "
                "a double quote, a % sign or a line break, which cmd.exe cannot "
                "pass on literally. Rewrite the arguments without them.")
        if not arg or any(c in _CMD_SPECIAL for c in arg):
            arg = '"' + arg + '"'
        parts.append(arg)
    return " ".join(parts)


def _launch_form(cmd: list[str]) -> Union[list, str]:
    """*cmd* as ``run_subprocess`` launches it: on Windows a ``.cmd``/``.bat``
    program becomes its cmd.exe line (:func:`_batch_command_line`), so cmd.exe
    reads every argument literally; any other *cmd* is returned unchanged.
    Raises :class:`CommandNotRunnable` as that function does."""
    if sys.platform == "win32" and cmd and cmd[0].lower().endswith((".cmd", ".bat")):
        return platform_shell(_batch_command_line(cmd[0], cmd[1:]))
    return cmd


def executed_forms(command: str) -> list[str]:
    """*command* and, when the platform shell runs a different text
    (:func:`_shell_text`), that text too. Every form must pass the shell and
    data guards. A command cmd.exe cannot run is returned alone (the tool
    refuses it)."""
    forms = [command]
    try:
        text = _shell_text(command)
    except CommandNotRunnable:
        return forms
    if text != command:
        forms.append(text)
    return forms


def _shell_text(command: str) -> str:
    """The text the platform shell runs for *command*: on Windows a command of
    several lines is joined for cmd.exe (:func:`_cmd_join_lines`); elsewhere a
    CRLF line break becomes LF, so ``sh`` does not keep the CR in a word.
    Raises :class:`CommandNotRunnable` when cmd cannot run it as written."""
    if sys.platform == "win32":
        if "\n" in command or "\r" in command:
            return _cmd_join_lines(command)
        return command
    return command.replace("\r\n", "\n")


def _shell_form(command: str) -> list[str] | str:
    """:func:`base.platform_shell` of :func:`_shell_text` of *command*.

    A multi-line ``python -c "..."`` that cmd cannot run as written is started
    as an argument list instead (:func:`_python_dash_c_argv`). Raises
    :class:`CommandNotRunnable` when neither route can run it."""
    try:
        return platform_shell(_shell_text(command))
    except CommandNotRunnable:
        argv = _python_dash_c_argv(command)
        if argv is None:
            raise
        return argv


# Characters that make an unquoted word shell syntax (cmd operators, variable
# expansion, globs); a command holding one outside quotes is not a plain
# ``python -c`` call.
_DASH_C_SYNTAX = frozenset('&|<>^()%!;*?{}$`')

_RE_MERGE_STDERR = re.compile(r"(?<!\s)\s+2>&1$")

_RE_PYTHON_NAME = re.compile(r"python(?:3(?:\.\d+)?)?(?:\.exe)?|py(?:\.exe)?",
                             re.IGNORECASE)


def _dash_c_words(command: str) -> list[tuple[str, bool]] | None:
    """*command* split into ``(word, quoted)`` pairs the way the Windows C
    runtime reads a command line: a ``"`` span keeps its spaces and line breaks,
    N backslashes before a ``"`` become N // 2 backslashes and an odd N makes
    the quote literal, and a ``'`` span is literal text up to the next ``'``.
    None when a quote is left open."""
    words: list[tuple[str, bool]] = []
    buf: list[str] = []
    quoted = False
    started = False
    in_double = in_single = False
    i, n = 0, len(command)
    while i < n:
        ch = command[i]
        if in_single:
            if ch == "'":
                in_single = False
            else:
                buf.append(ch)
        elif ch == "\\":
            run = 1
            while i + run < n and command[i + run] == "\\":
                run += 1
            if i + run < n and command[i + run] == '"':
                buf.append("\\" * (run // 2))
                if run % 2:
                    buf.append('"')
                    i += 1
                i += run
                started = True
                continue
            buf.append("\\" * run)
            started = True
            i += run
            continue
        elif ch == '"':
            in_double = not in_double
            quoted = started = True
        elif ch == "'" and not in_double and not started:
            in_single = quoted = started = True
        elif ch.isspace() and not in_double:
            if started:
                words.append(("".join(buf), quoted))
            buf, quoted, started = [], False, False
        else:
            if not in_double and ch in _DASH_C_SYNTAX:
                return None
            buf.append(ch)
            started = True
        i += 1
    if in_double or in_single:
        return None
    if started:
        words.append(("".join(buf), quoted))
    return words


def _python_dash_c_argv(command: str) -> list[str] | None:
    """The argument list that runs a multi-line ``python -c "..."`` as written,
    or None when *command* is not exactly that shape.

    cmd.exe ends a command at a line break, so a ``python -c`` whose code spans
    lines cannot be handed to it. Python itself takes the code as one argument,
    so the command is split here (:func:`_dash_c_words`) and started directly:
    ``[python, flags..., "-c", code, args...]``. The shape is a Python
    interpreter name, optional ``-flag`` words, ``-c``, the code word, then
    plain words; a trailing ``2>&1`` is dropped, because the result already
    carries both streams. Any other shell syntax outside quotes (pipes,
    redirects, ``&``) returns None, so the command is refused as before, and
    so does an interpreter that resolves to a ``.cmd`` or ``.bat`` shim, which
    Windows starts through cmd.exe and cmd.exe would parse the code.
    Windows only; ``sh`` runs these commands itself."""
    if sys.platform != "win32":
        return None
    words = _dash_c_words(_RE_MERGE_STDERR.sub("", command.strip()))
    if not words or not _RE_PYTHON_NAME.fullmatch(Path(words[0][0]).name):
        return None
    flags = 1
    while flags < len(words) and words[flags][0].startswith("-") \
            and words[flags][0] != "-c":
        flags += 1
    if flags + 1 >= len(words) or words[flags][0] != "-c":
        return None
    resolved = resolve_runner(words[0][0])
    if resolved is None or resolved.lower().endswith((".cmd", ".bat")):
        return None
    return [resolved, *(w for w, _ in words[1:])]


def _cmd_join_lines(command: str) -> str:
    """*command* as one ``cmd.exe`` line that runs every one of its lines.

    ``cmd /S /C`` ends the command at the first line break, so every later line
    would be dropped. Lines are joined with `` & ``, which runs each in turn
    whatever the previous one returned, as ``sh`` does with separate lines; the
    exit code is the last line's. A line that is only a ``rem`` comment or
    starts with ``:`` (a ``::`` comment or a label) is dropped, and so is an
    unquoted ``& rem ...`` or ``& :: ...`` tail of a line (a comment line right
    after a ``^`` continuation stays, as part of that command). A line ending in ``(``, ``&`` or
    ``|``, a line starting with ``)``, ``&`` or ``|``, and a line ending in a ``^``
    continuation are joined with a space instead (the caret is removed). Blank
    lines are dropped. When several statements result, each ``if`` or ``for``
    statement is wrapped in parentheses, so the statements after it run
    unconditionally. Quoting follows cmd: only ``"`` quotes, and ``^`` escapes
    the next character outside quotes.

    Raises :class:`CommandNotRunnable` when a line break sits inside double
    quotes (cmd cannot pass one on) or inside a ``'...'`` span (a POSIX-style
    quoted text, which cmd would run line by line as commands). A span opens
    only at a ``'`` that starts a word, so an apostrophe inside a word
    (``it's``) opens none."""
    lines: list[str] = []
    current: list[str] = []
    in_quotes = False
    in_single = False
    escaped = False
    text = command.replace("\r\n", "\n").replace("\r", "\n")
    for ch in text:
        if ch == "\n":
            if in_quotes or in_single:
                raise CommandNotRunnable(
                    "This command has a line break inside quotes. On Windows "
                    "the command runs through cmd.exe, which ends a command at "
                    "a line break and does not treat single quotes as quotes, "
                    "so it cannot run as written. Put the quoted text on one "
                    "line, write it to a file first, or run each line as its "
                    "own command.")
            lines.append("".join(current))
            current = []
            escaped = False
            continue
        current.append(ch)
        if escaped:
            escaped = False
        elif ch == "^" and not in_quotes:
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif ch == "'" and not in_quotes and (
                in_single or not current[:-1] or current[-2] in " \t=("):
            in_single = not in_single
    lines.append("".join(current))

    statements: list[str] = []
    glue = "&"
    continued = False
    for line in lines:
        piece = line.strip()
        if not piece:
            continue
        if not continued and _RE_CMD_COMMENT.match(piece):
            continue
        piece = _cmd_strip_comment_tail(piece)
        if not piece:
            continue
        if statements and (glue == " " or piece[0] in ")&|"):
            statements[-1] += " " + piece
        else:
            statements.append(piece)
        carets = len(piece) - len(piece.rstrip("^"))
        continued = carets % 2 == 1
        if continued:
            statements[-1] = statements[-1][:-1].rstrip()
            glue = " "
        elif piece[-1] in "(&|":
            glue = " "
        else:
            glue = "&"
    if len(statements) > 1:
        statements = [f"({s})" if _RE_CMD_COMPOUND.match(s) else s
                      for s in statements]
    return " & ".join(statements)


# A whole-line ``rem`` comment, ``::`` comment or ``:`` label; _cmd_join_lines
# drops it.
_RE_CMD_COMMENT = re.compile(r"@?\s*(?:rem(?:\s|$)|:)", re.IGNORECASE)

# What follows an ``&``, ``&&`` or ``||`` when the rest of the line is a comment.
_RE_CMD_COMMENT_TAIL = re.compile(r"[&|]*\s*(?:@\s*)?(?:rem(?:\s|$)|::)", re.IGNORECASE)


def _cmd_strip_comment_tail(line: str) -> str:
    """*line* without an unquoted, uncaret-escaped ``&``, ``&&`` or ``||``
    followed by a ``rem`` or ``::`` comment to its end."""
    in_quotes = False
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
        elif ch == "^" and not in_quotes:
            escaped = True
        elif ch == '"':
            in_quotes = not in_quotes
        elif not in_quotes and ch in "&|" and (i == 0 or line[i - 1] not in "&|"):
            if ch == "|" and line[i + 1:i + 2] != "|":
                continue
            if _RE_CMD_COMMENT_TAIL.match(line, i):
                return line[:i].rstrip()
    return line

# An ``if`` or ``for`` statement; _cmd_join_lines parenthesises it when other
# statements follow it.
_RE_CMD_COMPOUND = re.compile(r"@?\s*(?:if|for)\b", re.IGNORECASE)


def _privacy_env(_privacy: bool) -> dict | None:
    """Subprocess environment with shell-history variables zeroed, or None."""
    if not _privacy:
        return None
    from ..privacy import subprocess_privacy_env
    return subprocess_privacy_env()


DEFAULT_SHELL_TIMEOUT_S = 30


def _idle_cut_message(what: str, idle_s: int, way_out: str = "") -> str:
    """The result text of a test run stopped for printing nothing and using no CPU for *idle_s* seconds."""
    return (f"{what} timed out: no output for {idle_s}s. This is a limit of the tool, "
            "not a test failure: the run did not finish and says nothing about your "
            "change. localm stops a test run only when it prints nothing and uses no CPU for that long; "
            f"run a smaller selection{way_out}.")


def tool_run_shell(
    cwd: Path,
    command: str,
    timeout: int | None = None,
    _privacy: bool = False,
    _cancel=None,
    _offline_git: bool = False,
) -> ToolResult:
    """
    Execute a shell command and wait for it to finish.

    Argument-list vs shell routing is decided by :func:`_shell_argv`.

    *timeout* is the wall-clock limit in seconds. Left out, a command gets
    ``DEFAULT_SHELL_TIMEOUT_S``, except a test run (``testrunners.runs_tests``):
    that has no wall-clock limit and is stopped when it prints nothing and uses no CPU for
    ``TEST_IDLE_TIMEOUT_S`` seconds.

    In privacy mode (``_privacy=True``) the subprocess environment has
    shell-history variables zeroed. ``_cancel`` is the run's cancel check: once
    it answers True the command is killed and reported as cancelled. With
    ``_offline_git`` git downloads no missing objects of a partial clone.
    """
    try:
        shell_cmd = _shell_argv(command)
    except CommandNotRunnable as e:
        return ToolResult.error(str(e))
    env = _privacy_env(_privacy)

    from ..testresults import NONE, NOT_BUILT, UNSURE, english_env, judged_by, read_failed, read_run
    env = english_env(command, env)
    if _offline_git:
        from .git import NO_LAZY_FETCH
        env = {**(os.environ if env is None else env), **NO_LAZY_FETCH}
    from ..testcalls import entered_folder, is_test_command, runs_tests
    from ..testrunners import TEST_IDLE_TIMEOUT_S
    idle = None
    defaulted = timeout is None
    if defaulted:
        if runs_tests(command):
            idle = TEST_IDLE_TIMEOUT_S
        else:
            timeout = DEFAULT_SHELL_TIMEOUT_S
    from ..leftovers import written
    with written(command):
        result = run_subprocess(shell_cmd, cwd, timeout=timeout, env=env,
                                cancel=_cancel, idle_timeout=idle)

    if result.cancelled:
        return ToolResult.error(
            f"Command killed: the run was stopped or cancelled{_partial_on_timeout(result)}",
            why=because("stopped"))
    if result.timed_out:
        if result.idle_timed_out:
            return ToolResult.error(
                f"{_idle_cut_message('Command', idle or TEST_IDLE_TIMEOUT_S, ', or pass timeout=N to set a wall-clock limit')}{_partial_on_timeout(result)}",
                why=because("time_limit"))
        hint = (" (the default limit for a command; pass timeout=N for more)"
                if defaulted else "")
        return ToolResult.error(
            f"Command timed out after {timeout}s{hint}{_partial_on_timeout(result)}",
            why=because("time_limit"))
    if result.error is not None:
        return ToolResult.error(result.error)

    combined = ""
    if result.stdout:
        combined += result.stdout
    if result.stderr:
        combined += ("\n" if combined else "") + "STDERR:\n" + result.stderr

    shown = combined.strip()
    combined = shown or "(no output)"
    output, trunc = _truncate(combined)
    rc = result.returncode
    status = "ok" if rc == 0 else f"exit {rc}"
    state = why = ""
    if is_test_command(command) or judged_by(command) == "pester":
        folder = entered_folder(command, cwd)[0]
        state, why = read_failed(command, combined, project=folder) if rc else read_run(command, combined, folder)
    said = _said(state, why)
    facts: dict = {"why": because("exit", n=rc)} if rc else {}
    if said or (rc and runs_tests(command)):
        facts = _test_facts({NONE: "no tests found", UNSURE: _UNCLEAR, NOT_BUILT: NOT_BUILT}.get(
            state, "failed"), combined, rc)

    return ToolResult(
        ok=(rc == 0),
        output=(f"<exit_code>{rc}</exit_code>\n" + (f"<note>{said}{_LOOK_AGAIN if state == UNSURE else ''}</note>\n" if said else "")
                + f"<output>\n{output}\n</output>"),
        summary=f"$ {command[:60]}  [{status}]",
        truncated=trunc,
        tests_state=state if said else "",
        test_output=combined,
        shown=f"{said}\n\n{shown}".strip(),
        **facts,
    )


# --------------------------------------------------------------------------- #
#  Background execution                                                        #
# --------------------------------------------------------------------------- #
#  run_shell blocks; these three tools are the async half, for a dev server the
#  coder then talks to or a long build it works alongside. They reuse
#  _shell_argv above, so the background path makes the SAME shell-vs-argv
#  security decision as the blocking one; the job bookkeeping lives in the
#  kind-agnostic registry in ../background.py.

def _job_not_found(registry, job_id: str, owner=None, host=None) -> ToolResult:
    """Error naming the ids that DO exist for this run (*owner*; every id when
    None), so a wrong id is self-correcting. *registry* None is this process's."""
    if registry is None:
        from ..background import get_registry
        registry = get_registry()
    known = [i for i in registry.ids()
             if owner is None or getattr(registry.get(i), "owner", None) == owner]
    if host is not None and getattr(host, "remote", False):
        try:
            known += [i for i in host.ids(owner) if i not in known]
        except Exception as e:                              # noqa: BLE001
            from localm.debuglog import logger
            logger.debug("job ids of %s not listed: %r", host.where, e)   # The message then names the ids of this process only.
    listing = ", ".join(known) if known else "none"
    return ToolResult.error(
        f"No background job with id '{job_id}'. Known job ids: {listing}.")


def _find_job(job_id: str, owner, host, *,
              sample_ports: bool = False) -> tuple[Any, ToolResult | None]:
    """``(job, error)``: the job *job_id* of this run (*owner*; any job when
    None), or a kept job of another run that a start of the same command
    returned to this run (:func:`..jobctl.shared_with`), from this process's
    registry or, for a run whose jobs the localm server holds, from the
    server. *error* is the ToolResult to return when
    there is no such job or the server does not answer."""
    from ..background import get_registry
    from ..jobctl import local_jobs
    registry = get_registry()

    from ..jobctl import shared_with

    def _mine(job) -> bool:
        return job is not None and (owner is None or getattr(job, "owner", None) == owner
                                    or shared_with(owner, job_id))

    job = local_jobs.get(job_id, sample_ports=sample_ports)
    if _mine(job):
        return job, None
    if host is not None and getattr(host, "remote", False):
        from ..jobs_remote import JobsUnavailable
        try:
            job = host.get(job_id, sample_ports=sample_ports)
        except JobsUnavailable as e:
            return None, ToolResult.error(
                f"Could not reach background job '{job_id}': {e.reason}. If the "
                "localm server stopped, its jobs stopped with it. Go on without "
                "the job, or start it again.")
        if _mine(job):
            return job, None
    return None, _job_not_found(registry, job_id, owner, host)


def _job_text(out: str, err: str) -> str:
    """What a job printed, its error output last under a line of its own."""
    body = out.strip()
    if err.strip():
        body += ("\n" if body else "") + "STDERR:\n" + err.strip()
    return body


def _render_job(job) -> tuple[str, str, bool, dict]:
    """Render a job as ``(output, summary, truncated, status)`` for a ToolResult;
    ``status["shown"]`` is what a person sees of it.

    The status snapshot is RETURNED rather than left for the caller to re-read:
    a second ``job.status()`` is an independent read of state the watcher thread
    mutates, so a job finishing between the two calls would render a "running"
    body while the caller's ok/exit-code logic saw the finished one.
    """
    st = job.status()
    out, err, dropped = job.output()

    body = _job_text(out, err)
    st["shown"] = "\n".join([
        *([st["error"]] if st["error"] else []), *st["warnings"],
        *(re.sub(r"</?\w+>", "", line) for line in _job_lifetime_lines(st)),
        *([f"[... {dropped} characters not shown here ...]"] if dropped else []),
        *([body] if body else [])])
    if not body:
        body = "(no output yet)" if st["state"] == "running" else "(no output)"
    body, trunc = _truncate(body)

    exit_code = (st["result"] or {}).get("exit_code")
    lines = [
        f"<job>{st['id']}</job>",
        f"<state>{st['state']}</state>",
        f"<pid>{st.get('pid')}</pid>",
        f"<elapsed>{st['elapsed']:.1f}s</elapsed>",
    ]
    if st["state"] != "running":
        lines.append(f"<exit_code>{exit_code}</exit_code>")
    if st["error"]:
        lines.append(f"<error>{st['error']}</error>")
    if dropped:
        # Never present a trimmed tail as if it were the whole output.
        lines.append(
            f"<dropped_chars>{dropped}</dropped_chars>  "
            "(oldest output was discarded to bound memory)")
    for warning in st["warnings"]:
        lines.append(f"<warning>{warning}</warning>")
    lines.extend(_job_lifetime_lines(st))
    lines.append(f"<output>\n{body}\n</output>")

    if st["state"] == "running":
        status = f"running {st['elapsed']:.0f}s"
    elif st["state"] == "done":
        status = "ok" if exit_code == 0 else f"exit {exit_code}"
    else:
        status = st["state"]
    summary = f"{st['id']} $ {st['label'][:40]}  [{status}]"
    return "\n".join(lines), summary, trunc, st


BACKGROUND_LIFETIME_NOTE = (
    "A background job stops when this run ends unless the user chooses to keep "
    "it. If it opens a port, localm asks the user or follows their setting. "
    "Kept jobs still stop when the localm server stops. Never say a job keeps "
    "running unless a tool result says the user kept it."
)

# How the user stops a kept job; named in the record and in the model's notes.
KEPT_STOP_HINT = ("it runs until the localm server stops; stop it sooner with: "
                  "localm coder jobs stop {job_id}")


def kept_stop_hint(job_id) -> str:
    """:data:`KEPT_STOP_HINT` for the job *job_id*."""
    return KEPT_STOP_HINT.format(job_id=job_id)


_NO_SECOND_COPY = " Do not start a second copy."    # advice for the model


def _port_text(port: dict) -> str:
    proof = ("" if port.get("proven")
             else " (printed by the job and answering; not proven to be this job's)")
    return f"{port.get('url')}{proof}"


def _job_lifetime_lines(st: dict) -> list[str]:
    """The ``<ports>`` and ``<lifetime>`` lines of a shell job's status."""
    if st.get("kind", "shell") != "shell":
        return []
    lines = []
    ports = [p for p in st.get("ports") or [] if isinstance(p, dict)]
    if ports:
        lines.append("<ports>" + ", ".join(_port_text(p) for p in ports) + "</ports>")
    left = st.get("state") != "running" and st.get("left")
    if left:
        lines.append("<still_running>the command has ended, a program it started still runs; "
                     "kill_shell_job stops it</still_running>")
    if left or st.get("state") == "running":
        if st.get("disposition") == "keep":
            lines.append("<lifetime>kept: the user chose to keep it running until "
                         "the localm server stops</lifetime>")
        else:
            lines.append("<lifetime>stops when this run ends, unless the user "
                         "chooses to keep it</lifetime>")
    return lines


def tool_run_shell_background(
    cwd: Path,
    command: str,
    _privacy: bool = False,
    _owner: str | None = None,
    _jobs=None,
    _job_choice: str | None = None,
) -> ToolResult:
    """
    Start a shell command in the background and return a job id immediately.

    Use for anything long-running you need to keep talking to or working
    alongside: a dev server you then curl, a long build, a watcher. Poll it with
    ``check_shell_job`` and stop it with ``kill_shell_job``. For a command you
    just need the result of, use ``run_shell`` instead.

    Argument-list vs shell routing and privacy-mode env handling are identical
    to :func:`tool_run_shell`; only the waiting differs. *_jobs* is the run's
    job host (:func:`..jobctl.host_of`; this process when None) and
    *_job_choice* the run's own answer for its jobs (:mod:`..job_choices`): a
    job starts kept when the choice for this folder is ``keep``.
    """
    import os

    from ..background import JobCapacityError
    from ..job_choices import choice_for
    from ..jobctl import local_jobs

    try:
        argv = _shell_argv(command)
    except CommandNotRunnable as e:
        return ToolResult.error(str(e))
    env = _privacy_env(_privacy)
    host: Any = _jobs if _jobs is not None else local_jobs
    choice, level = choice_for(cwd, _job_choice)
    wanted = "keep" if choice == "keep" else "with_run"
    notes: list[str] = []
    run_bound = ("so this job runs in this coder process and stops when this "
                 "run ends; it cannot be kept")

    def _start(on, disposition):
        forwarded = env
        if getattr(on, "remote", False) and forwarded is None:
            forwarded = dict(os.environ)
        return on.start(argv, cwd, label=command, env=forwarded, owner=_owner,
                        disposition=disposition)

    if not getattr(host, "keeps", True):
        wanted = "with_run"
        if not host.noted:
            host.noted = True
            notes.append(f"{host.why or 'No localm server holds the jobs of this run'}"
                         ", so this job stops when this run ends; it cannot be kept.")
    try:
        if getattr(host, "remote", False) and host.unusable is None:
            from ..jobs_remote import JobsUnavailable
            try:
                job, how = _start(host, wanted)
            except JobsUnavailable as e:
                if e.uncertain:
                    return ToolResult.error(
                        f"Could not tell whether '{command}' started: {e.reason}. "
                        "Do not start it again now; if the server started it, it "
                        "stops when this run ends.")
                if e.route_missing or e.refused:
                    host.unusable = e.reason
                job, how = _start(local_jobs, "with_run")
                notes.append(f"{e.reason}, {run_bound}.")
        elif getattr(host, "remote", False):
            job, how = _start(local_jobs, "with_run")
            notes.append(f"{host.unusable}, {run_bound}.")
        else:
            job, how = _start(host, wanted)
    except JobCapacityError as e:
        return ToolResult.error(str(e))
    except FileNotFoundError as e:
        return ToolResult.error(
            f"Could not start '{command}': {e}. Check the executable is on PATH.")
    except OSError as e:
        return ToolResult.error(f"Could not start '{command}': {e}")

    if notes:
        from localm.debuglog import logger
        logger.warning("coder: background job %s: %s", job.id, notes[0])
    if how.get("duplicate"):
        kept = ""
        if job.disposition == "keep":
            from ..jobctl import share
            share(_owner, job.id)
            kept = f" The user kept it running: {kept_stop_hint(job.id)}."
        notes.insert(0, f"This command already runs in this folder as {job.id}; "
                        f"nothing new was started.{_NO_SECOND_COPY}{kept}")
    elif how.get("inherited_keep"):
        notes.insert(0, "The user kept an earlier copy of this command, so this "
                        f"one is kept too: {kept_stop_hint(job.id)}.")
    elif job.disposition == "keep":
        where = {"session": "for this session", "project": "for this project",
                 "setting": "in their settings"}[level]
        notes.insert(0, f"The user chose {where} to keep background jobs, so this "
                        f"one is kept: {kept_stop_hint(job.id)}.")
    extra = "".join(f"\n<note>{n}</note>" for n in notes)
    return ToolResult(
        ok=True,
        output=(
            f"<job>{job.id}</job>\n"
            f"<state>{job.state}</state>\n"
            f"<pid>{job.pid}</pid>\n"
            f"<note>Started in the background. Poll it with "
            f"check_shell_job(job_id=\"{job.id}\") and stop it with "
            f"kill_shell_job(job_id=\"{job.id}\"). {BACKGROUND_LIFETIME_NOTE}</note>"
            f"{extra}"
        ),
        summary=f"{job.id} started $ {command[:50]}",
        shown="\n".join(notes).replace(_NO_SECOND_COPY, "", 1),
        **({"outcome": NOTHING, "why": because("already_running")} if how.get("duplicate") else {}),
    )


def _job_facts(st: dict, tests: bool) -> dict:
    """The outcome and the reason of looking up a job with the status *st* of
    _render_job, whose command runs tests with *tests*. The lookup itself
    worked; the reason tells how the job stands."""
    code = (st["result"] or {}).get("exit_code")
    if st["state"] in ("running", "killed"):
        return {"why": because("job_running" if st["state"] == "running" else "stopped")}
    if st["state"] == "failed" or code is None:
        why = because("job_failed")
    elif code == 0:
        why = because("job_done")
    else:
        why = (_test_facts("failed", st["shown"], code)["why"] if tests
               else because("exit", n=code))
    return {"outcome": DONE, "why": why}


def tool_check_shell_job(cwd: Path, job_id: str, _owner: str | None = None,
                         _jobs=None) -> ToolResult:
    """
    Check a background job: its state, the ports it listens on, whether the
    user kept it, its exit code once finished, and the output buffered so far.
    Safe to call repeatedly; output accumulates until the job is pruned. Only
    the jobs of this run (*_owner*) are found.
    """
    job, error = _find_job(job_id, _owner, _jobs, sample_ports=True)
    if job is None:
        return error or _job_not_found(None, job_id, _owner, _jobs)

    # The SAME snapshot the body was rendered from: re-reading here would let a
    # job that finished in between be described as running while ok said it
    # failed, and that ok=False feeds the consecutive-failure breaker.
    output, summary, trunc, st = _render_job(job)
    # Mirror run_shell: a finished job that FAILED reports ok=False. A job the
    # model killed itself is not a failure and does not feed the
    # consecutive-failure circuit breaker.
    ok = (st["state"] in ("running", "killed")
          or (st["result"] or {}).get("exit_code") == 0)
    if not ok:
        from localm import sysprog
        hint = sysprog.folder_hint(sysprog.quoted_names(output), getattr(job, "cwd", cwd))
        if hint:
            output += f"\n<note>{hint}</note>"
    from ..testcalls import runs_tests
    command = str(st.get("label") or "")
    result = ToolResult(ok=ok, output=output, summary=summary, truncated=trunc,
                        shown=st["shown"], **_job_facts(st, runs_tests(command)))
    if (st["state"] not in ("running", "killed")
            and (st["result"] or {}).get("exit_code") is not None):
        out, err, _dropped = job.output()
        result.test_command, result.test_output = command, _job_text(out, err)
        from ..testcalls import runs_pester
        from ..testresults import read_run
        if st["result"]["exit_code"] == 0 and runs_pester(command):       # its exit code says nothing
            result.tests_state = read_run(command, result.test_output)[0]
        result.test_started = float(st.get("started_at") or 0)
        result.test_took = float(st.get("elapsed") or 0)
    return result


def tool_kill_shell_job(cwd: Path, job_id: str, _owner: str | None = None,
                        _jobs=None) -> ToolResult:
    """
    Stop a background job and its whole process tree, then report the final
    state and buffered output. Only the jobs of this run (*_owner*) are found.
    """
    job, error = _find_job(job_id, _owner, _jobs)
    if job is None:
        return error or _job_not_found(None, job_id, _owner, _jobs)

    remote_host = getattr(job, "_host", None)
    if remote_host is not None:
        from ..jobs_remote import JobsUnavailable
        try:
            outcome = job.kill()
            fresh = remote_host.get(job_id)
        except JobsUnavailable as e:
            return ToolResult.error(
                f"Could not stop background job '{job_id}': {e.reason}. If the "
                "localm server stopped, its jobs stopped with it.")
        if fresh is not None:
            job = fresh
    else:
        from .. import jobctl
        outcome = jobctl.stop(job)
    if getattr(job, "kind", "") == "agent":
        # A background sub-agent has no process output; its status is the
        # check_agent_job text.
        from .agents import tool_check_agent_job
        status = tool_check_agent_job(cwd, job_id)
        return ToolResult(ok=not outcome.startswith("kill FAILED"),
                          output=f"<kill_result>{outcome}</kill_result>\n" + status.output,
                          summary=f"{job_id} {outcome}", shown=status.output)
    output, summary, trunc, st = _render_job(job)
    output = f"<kill_result>{outcome}</kill_result>\n" + output
    # A kill that could not stop the process must never report success.
    ok = not outcome.startswith("kill FAILED")
    return ToolResult(ok=ok, output=output,
                      summary=f"{job_id} {outcome}", truncated=trunc, shown=st["shown"])


def resolve_runner(name: str) -> str | None:
    """The launchable path to *name*, or None when it is not installed.

    Returns the RESOLVED path rather than the bare name: these commands run as
    an argv list, and argv-list execution on Windows goes through CreateProcess,
    which only launches real executables. npm, yarn and npx ship as `.CMD`
    shims, so `['npm', ...]` raises WinError 2 even with npm installed and on
    PATH, while the full `...\\npm.CMD` path runs. A bare `shutil.which`
    truthiness check is therefore not enough.

    Absolutised, because which() on Windows searches the CURRENT directory first
    and returns what it joined, so the answer can be a relative `.\\npm.CMD`.
    The result is stored on the session and run later with cwd set to the
    PROJECT directory, where a relative answer would resolve somewhere else."""
    import os
    import shutil as _shutil
    found = _shutil.which(name)
    return os.path.abspath(found) if found else None


def _runner_path(name: str, cwd: Path) -> str:
    """The full path of the test runner *name* (:func:`resolve_tool`).
    Raises ``testrunners.NotRunnable`` naming it when it is not on PATH
    outside the project *cwd* and the current folder; a bare name is never
    returned."""
    found = resolve_tool(name, cwd)
    if found is None:
        from ..testrunners import NotRunnable
        raise NotRunnable(
            f"{name} is not installed: it is not on PATH outside the project folder, so "
            f"the tests were not run. A {name} inside the project folder is never run; "
            f"install {name} or put its folder on PATH." + comes_from(name))
    return found


def runner_for(cwd: Path, entry) -> str:
    """The test tool of the project in *cwd* for the language *entry*, by name. Raises ``testrunners.NotRunnable`` when
    none can run. Starts no program."""
    from ..testrunners import NotRunnable, tool_for
    if entry.test_family == "python":
        return "pytest or unittest of the project's Python"
    if entry.test_family == "js":
        if not _has_js_test_script(cwd):
            raise NotRunnable("package.json has no test script")
        _runner_path(manager := _package_manager(cwd), cwd)
        return f"{manager} test"
    tool, _plan = tool_for(cwd, f"x{entry.endings[0]}")
    if tool in ("cargo", "go"):
        _runner_path(tool, cwd)
    return tool


def resolve_tool(name: str, project: Optional[Path] = None) -> Optional[str]:
    """The full path of the build tool *name* from the absolute folders on PATH
    (never the current folder, which Windows ``shutil.which`` searches first),
    or None; None too when it lies in the current folder or inside *project*
    (``toolchains.find_tool``)."""
    from ..toolchains import find_tool
    return find_tool(name, project)


# Test runners that actually HAVE a --passWithNoTests flag. An allowlist:
# sending the flag to a runner that does not know it is at best inert and at
# worst fatal (`node --test --passWithNoTests` exits 9 with "bad option"), so an
# unlisted runner gets no flag.
_NO_TESTS_OK_RUNNERS = frozenset({"jest", "vitest"})

# How a package script may spell a runner's binary; stripped before matching, so
# `node_modules/.bin/jest.cmd` reads as jest while a script that merely mentions
# one (`node tools/jest-codemod.js`) does not.
_SCRIPT_BIN_SUFFIXES = (".js", ".cjs", ".mjs", ".cmd", ".bat", ".exe")


def _last_command_of(script: str) -> str:
    """The FINAL command in a package script line.

    A package manager appends forwarded arguments to the END of the script, so
    the last command is the only one that can receive them: in the script
    ``node a.js && node b.js`` a forwarded argument reaches ``b.js`` only, and
    in ``jest && eslint .`` an appended ``--passWithNoTests`` would land on
    eslint rather than jest.
    """
    import re
    return re.split(r"&&|\|\||[;|&]", script)[-1]


def _runner_basename(token: str) -> str:
    """*token*'s program name: directory dropped, launcher suffix stripped,
    lowercased.

    So a package script's ``node_modules/.bin/jest.cmd`` reads as ``jest``, and
    the absolute ``...\\nodejs\\npm.CMD`` that :func:`resolve_tool` hands back
    reads as ``npm``.
    """
    name = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in _SCRIPT_BIN_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _js_test_script(cwd: Path) -> Optional[str]:
    """The ``test`` script in *cwd*'s ``package.json``, "" when it names none or is
    the stub ``npm init`` writes, None when the file is missing or cannot be read."""
    import json
    try:
        data = json.loads((cwd / "package.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    scripts = data.get("scripts") if isinstance(data, dict) else None
    script = scripts.get("test") if isinstance(scripts, dict) else None
    if not isinstance(script, str) or script.strip() == 'echo "Error: no test specified" && exit 1':
        return ""
    return script.strip()


def _script_runner_takes_no_tests_flag(cwd: Path) -> bool:
    """True when this package's ``test`` script ends in a runner that has a
    ``--passWithNoTests`` flag (see :data:`_NO_TESTS_OK_RUNNERS`)."""
    return any(_runner_basename(token) in _NO_TESTS_OK_RUNNERS
               for token in _last_command_of(_js_test_script(cwd) or "").split())


def _js_test_command(cwd: Path, package_manager: str) -> list[str]:
    """The test command of the *package_manager* (``npm``, ``yarn``, ``pnpm``, ``bun``) for *cwd*.

    ONE definition, used by both :func:`_detect_test_runner` and ``run_tests``'s
    explicit branch for them, so the command the verify oracle runs and the
    command the model's own tool runs cannot drift apart.

    ``--passWithNoTests`` keeps a project whose suite is still empty from being
    billed a failed verification. HOW it has to be passed differs per package
    manager:

    * npm SWALLOWS the bare flag: it reads an unrecognised option as one of its
      own configs, so the script sees only ``npm_config_passwithnotests`` in the
      environment, and npm forwards just nopt's POSITIONAL remainder to the
      script (``npm/lib/npm.js``: ``this.argv = [...parsedArgv.remain]``). It
      must therefore go through npm's ``--`` separator.
    * yarn is the OPPOSITE and must NOT be given the separator. yarn classic
      forwards the bare flag correctly, and warns that a future yarn "will
      forward any explicit -- as-is to the scripts", which would hand the runner
      a literal ``--`` and demote the flag to a positional argument.
    * pnpm and bun hand on what follows the script; ``bun test`` is bun's own test runner, ``bun run test`` the script.

    Positional arguments need no separator on any (``npm test somepath``
    reaches the script), so ``run_tests`` can append its ``path`` after this
    command.

    The flag goes only to a runner that HAS it (see
    :data:`_NO_TESTS_OK_RUNNERS`); anything else gets a plain ``<pm> test``.

    Raises ``testrunners.NotRunnable`` when the package manager is not on PATH
    outside the project (:func:`_runner_path`).
    """
    cmd = [_runner_path(package_manager, cwd), *(["run"] if package_manager == "bun" and _has_js_test_script(cwd) else []), "test"]
    if _script_runner_takes_no_tests_flag(cwd):
        # npm forwards nothing flag-shaped without the separator; yarn forwards
        # it fine and warns that a future version will pass an explicit `--`
        # straight through to the runner.
        separator = ["--"] if package_manager == "npm" else []
        cmd += separator + ["--passWithNoTests"]
    return cmd


def _deno_command(cwd: Path) -> Optional[list[str]]:
    """``deno task test`` where the deno.json of *cwd* has that task, else ``deno test``; None without a deno.json."""
    from ..testrunners import _read
    settings = [_read(cwd / name) for name in languages.DENO_FILES if (cwd / name).is_file()]
    if not settings:
        return None
    task = re.search(r'"tasks"\s*:\s*\{(?:[^{}]|\{[^{}]*\})*?"test"\s*:', settings[0])
    return [_runner_path("deno", cwd), *(["task"] if task else []), "test"]


def _append_caller_args(cmd: list[str], args: list[str]) -> list[str]:
    """*cmd* with the caller's *args* appended so the RUNNER receives them.

    npm needs its ``--`` separator or anything flag-shaped never leaves npm: it
    reads an unrecognised option as one of its own configs and forwards only
    nopt's POSITIONAL remainder to the package script (``npm/lib/npm.js``:
    ``this.argv = [...parsedArgv.remain]``). ``npm test --watch`` hands the
    script ``ARGV=[]``, while ``npm test -- --watch`` hands it ``["--watch"]``.

    The separator also fronts the POSITIONAL ``path``, which needs none of its
    own: ``npm test -- somepath`` and ``npm test somepath`` both deliver
    ``["somepath"]``.

    npm only:

    * yarn is the opposite. yarn classic forwards a bare flag correctly and
      warns that a future yarn "will forward any explicit -- as-is to the
      scripts", which would hand the runner a literal ``--`` and demote the flag
      to a positional argument.
    * pytest, cargo and go parse their own argv, so their flags already arrive.

    One separator, never two: ``npm test -- -- --watch`` delivers a literal
    ``["--", "--watch"]`` to the script. A command that already carries one
    keeps it, and a caller who wrote their own leading ``--`` gets theirs
    honoured rather than doubled.
    """
    if not args:
        return cmd
    if _runner_basename(cmd[0]) == "npm" and "--" not in cmd and args[0] != "--":
        return cmd + ["--"] + args
    return cmd + args


_PYTHON_PROJECT_FILES = ("pyproject.toml", "setup.py", "setup.cfg", "tox.ini",
                         "pytest.ini", "conftest.py", "Pipfile")
_PY_SCAN_SKIP = languages.folders("python_files")


def _has_py_file(folder: Path, depth: int) -> bool:
    """True when *folder* or a folder up to *depth* levels below it holds a
    ``.py`` file, skipping hidden folders, virtual environments and build
    output."""
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False
    if any(e.suffix == ".py" and e.is_file() for e in entries):
        return True
    if depth <= 0:
        return False
    return any(_has_py_file(e, depth - 1) for e in entries
               if e.is_dir() and not e.name.startswith(".") and e.name not in _PY_SCAN_SKIP)


def _has_py_test(folder: Path, depth: int) -> bool:
    """True when *folder* or a folder up to *depth* levels below it holds a
    ``test_*.py`` or ``*_test.py`` file."""
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False
    if any(e.suffix == ".py" and (e.name.startswith("test_") or e.stem.endswith("_test"))
           and e.is_file() for e in entries):
        return True
    return depth > 0 and any(_has_py_test(e, depth - 1) for e in entries
                             if e.is_dir() and not e.name.startswith("."))


def _python_evidence(cwd: Path) -> str:
    """How sure *cwd* is a Python project: ``strong`` (a Python packaging or
    test configuration file, or pytest-style test files in a ``tests`` or
    ``test`` folder), ``weak`` (a ``requirements.txt`` or a ``.py`` file up to three
    folders down) or ``none``."""
    if any((cwd / name).is_file() for name in _PYTHON_PROJECT_FILES):
        return "strong"
    if any((cwd / sub).is_dir() and _has_py_test(cwd / sub, 2) for sub in ("tests", "test")):
        return "strong"
    if (cwd / "requirements.txt").is_file() or _has_py_file(cwd, 3):
        return "weak"
    return "none"


def _is_python_project(cwd: Path) -> bool:
    """True when *cwd* shows any sign of a Python project (see
    :func:`_python_evidence`)."""
    return _python_evidence(cwd) != "none"


def _has_js_test_script(cwd: Path) -> bool:
    """True when *cwd*'s ``package.json`` declares a ``test`` script other than
    the stub ``npm init`` writes (:func:`_js_test_script`)."""
    return bool(_js_test_script(cwd))


def _part_of(cwd: Path, path: str) -> Optional[tuple[Path, str]]:
    """``(part folder, path relative to it)`` when *path* lies in a part of
    the project below *cwd* with a build file of its own, else None."""
    if not path or path in (".", "./"):
        return None
    from ..langdetect import manifest_root
    base = cwd.resolve()
    target = (base / path).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    folder = target if target.is_dir() else target.parent
    root = manifest_root(folder, base)
    if root is None or root == base:
        return None
    rel = target.relative_to(root).as_posix()
    return root, ("." if rel in ("", ".") else rel)


def _no_runner_message(cwd: Path) -> str:
    from ..langdetect import find_subprojects
    parts = find_subprojects(cwd)
    if parts:
        return ("No test runner was recognised in the project folder itself. Its parts "
                "with their own build files: " + ", ".join(f"{p}/" for p in parts[:12])
                + ". Run one part's tests with run_tests path=<part>.")
    return ("No test runner was recognised for this project (looked for Cargo.toml, "
            "go.mod, package.json, deno.json, pom.xml, build.gradle, a .NET project, "
            "Pest, PHPUnit or a test script in composer.json, Ruby tests in spec/ or test/, CMakeLists.txt, meson.build, a Makefile test or check target, and "
            "Python files). Run the project's own test command with run_shell, or "
            "set `verify` in .localcoder/config.toml.")


def _detect_test(cwd: Path) -> tuple[str, Any]:
    """The project's test run as ``(kind, value)``.

    *kind* is ``cargo``, ``go``, ``js``, ``deno`` or ``python`` with an argv list,
    ``plan`` with a ``testrunners.TestPlan``, ``blocked`` with a message (a
    build tool is recognised but its tests cannot run as the project is, and
    no other runner fits), or ``none`` with a message (nothing recognised).

    First come the kinds that surely are the project's, in ``testrunners.preferred_order``: the user's
    language choice, then cargo, go, js, deno, maven, gradle, dotnet, pest, phpunit, composer, rspec, minitest,
    python, cmake, meson, make. One that cannot run falls through to the next, and when none can the first reason is
    told. Without any of them the first of the unsure ones counts (:func:`_test_kinds`)."""
    from ..data_guard import near_path
    from ..testrunners import NotRunnable
    cwd = near_path(cwd)
    sure, unsure = _test_kinds(cwd)
    blocked: Optional[str] = None
    for kind in sure or unsure[:1]:
        try:
            return _start_of_kind(cwd, kind)
        except NotRunnable as e:
            blocked = blocked or str(e)
    return ("none", _no_runner_message(cwd)) if blocked is None else ("blocked", blocked)


def _test_kinds(cwd: Path) -> tuple[list[str], list[str]]:
    """The kinds of test runs the project in *cwd* shows: those that surely are its own, and the unsure ones in the order of
    its languages. Unsure are a ``package.json`` without a ``test`` script, which comes last, Python seen only weakly
    (:func:`_python_evidence`) that the user did not choose, and, where the project is first of another language that the
    user did not overrule, the tests of PHP and Ruby, which then count only with a composer.json, a Gemfile or a gemspec."""
    from ..langdetect import languages_by_files
    from ..testrunners import BY_PATH, chosen_kinds, preferred_order, present_kinds
    build, python = present_kinds(cwd), _python_evidence(cwd)
    found = [languages.tools_of(lang.name) for lang in languages_by_files(cwd)]
    own = {*(found[0] if found else ()), *(chosen := chosen_kinds(cwd))}
    shown = {"cargo": (cwd / "Cargo.toml").exists(), "go": (cwd / "go.mod").exists(), "js": (cwd / "package.json").exists(), "python": python != "none"}
    firm = {"js": _has_js_test_script(cwd), "python": python == "strong" or "python" in chosen, **{kind: kind in own for kind in BY_PATH}}
    there = [kind for kind in preferred_order(cwd) if shown.get(kind, kind in build)]
    unsure = [kind for kind in there if not firm.get(kind, True) and (
        kind not in BY_PATH or kind in ("bats", "pester") or _has_project_file(cwd, kind))]      # scripts have no project file
    unsure.sort(key=lambda kind: (kind == "js", next((at for at, tools in enumerate(found) if kind in tools), len(found))))
    return [kind for kind in there if firm.get(kind, True)], unsure


def _start_of_kind(cwd: Path, kind: str) -> tuple[str, Any]:
    """What :func:`_detect_test` answers for the *kind*. Raises ``testrunners.NotRunnable`` when it cannot run."""
    from ..testrunners import build_plan
    if kind == "cargo":
        return kind, [_runner_path("cargo", cwd), "test", "--color=never"]
    if kind == "go":
        return kind, [_runner_path("go", cwd), "test", "./..."]
    if kind == "js":
        return kind, _js_test_command(cwd, _package_manager(cwd))
    if kind == "deno":
        return kind, _deno_command(cwd)
    if kind == "python":
        return kind, _python_test_command(cwd)
    return "plan", build_plan(kind, cwd)


def _has_project_file(cwd: Path, kind: str) -> bool:
    """Whether a file that makes *cwd* a project of the language of the test tool *kind* lies there."""
    lang = next(lang for lang in languages.KNOWN if kind in lang.test_tools)
    return any((cwd / name).is_file() for name in lang.project_files) or any(next(cwd.glob(f"*{end}"), None) for end in lang.project_endings)


# The test families whose files are started by name, and which show nothing else of a project.
_SCRIPT_FAMILIES = ("shell", "powershell")
_JS_TEST_SUFFIXES = languages.endings("reminded", "js")
_TEST_LANGUAGES = {ending: family for family in ("python", "php", "ruby") for ending in languages.endings("reminded", family)}


def _file_language(name: str) -> Optional[str]:
    """``python`` for a ``.py`` file name, ``js`` for a JavaScript or TypeScript
    one, ``php`` and ``ruby`` for theirs, ``shell`` and ``powershell`` for the test files of bats and Pester, else None."""
    if (family := languages.test_family(name)) in _SCRIPT_FAMILIES:
        return family
    suffix = Path(name).suffix
    if suffix in _TEST_LANGUAGES:
        return _TEST_LANGUAGES[suffix]
    return "js" if suffix in _JS_TEST_SUFFIXES else None


def _path_files_language(target: Path) -> Optional[str]:
    """The language of the tests *target* names: a ``.py`` or JavaScript/TypeScript
    file, one of PHP or Ruby, or a folder holding Python tests and no JavaScript ones, or tests of PHP or Ruby alone; else None."""
    if target.is_dir():
        from ..session_tests import _test_files
        if len(here := {languages.test_family(file) for file in _test_files(target)}) == 1 and here <= {"php", "ruby", *_SCRIPT_FAMILIES}:
            return here.pop()
        if not _has_py_test(target, 3) or any(
                f.suffix in _JS_TEST_SUFFIXES and (".test." in f.name or ".spec." in f.name)
                for f in target.rglob("*") if "node_modules" not in f.parts):
            return None
        return "python"
    return _file_language(target.name)


def _path_language(cwd: Path, path: str,
                   changed: list | None = None) -> Optional[tuple[str, Any]]:
    """``(kind, command)`` of the runner for the files *path* names when they
    are one language's tests (a ``.py`` file, a JavaScript, TypeScript, PHP or Ruby file, or
    a folder holding tests of one: :func:`_path_files_language`), else None: the
    project's own detection then decides. With no *path*, the files in *changed*
    decide when they are all of one language the project has tests for. A
    language whose runner cannot be built answers ``("blocked", reason)``."""
    if not path or path == ".":
        found = {_file_language(c) for c in changed or ()} - {None}
        if len(found) != 1:
            return None
        language = found.pop()
        if language in _SCRIPT_FAMILIES and not {*languages.tools_of(language)} & {*_test_kinds(cwd)[0]}:
            return None
        if language == "python" and not _is_python_project(cwd):
            return None
    else:
        language = _path_files_language((cwd / path).resolve())
        if language is None:
            return None
    from ..testrunners import NotRunnable, present_kinds, tool_for
    if language == "python":
        return "python", _python_test_command(cwd)
    if language in ("php", "ruby", *_SCRIPT_FAMILIES):
        if not {*languages.tools_of(language)} & {*present_kinds(cwd)}:
            return None
        named = [path] if path and path != "." else [str(c) for c in changed or () if _file_language(c) == language]
        if (cwd / named[0]).is_dir():
            from ..session_tests import _test_files
            named = _test_files((cwd / path).resolve())
        try:
            return "plan", tool_for(cwd, named[0])[1]
        except NotRunnable as e:
            return "blocked", str(e)
    if not (cwd / "package.json").exists() or not _has_js_test_script(cwd):
        return None
    try:
        return "js", _js_test_command(cwd, _package_manager(cwd))
    except NotRunnable as e:
        return "blocked", str(e)


def _python_test_command(cwd: Path) -> list[str]:
    runner = _python_runner_kind(cwd)
    pytest_python = find_project_python(cwd).python
    if runner == "unittest" or (runner == "either" and pytest_python is None):
        unittest_python = find_any_python(cwd).python
        if unittest_python is not None:
            return _unittest_command(unittest_python)
    return _pytest_command(pytest_python or sys.executable)


def _detect_test_runner(cwd: Path):
    """The command for the most appropriate test runner in *cwd*: an argv list,
    a command string for the platform shell (a build-tool plan of several steps,
    joined with ``&&``), or None when no runner is recognised or the
    recognised one cannot run (see :func:`_detect_test`).

    Callers that want positive evidence of a runnable check gate separately -
    the verify oracle does exactly that in ``verify._has_project_check``. A
    cargo, go, npm or yarn that is not on PATH outside the project gives None
    (``blocked`` in :func:`_detect_test`)."""
    kind, value = _detect_test(cwd)
    if kind == "plan":
        from ..testrunners import plan_as_command
        return plan_as_command(value)
    if kind in ("none", "blocked"):
        return None
    return value


def _pytest_command(python: str) -> list[str]:
    return [python, "-m", "pytest", "--tb=short", "-q", "--no-header"]


def _unittest_command(python: str) -> list[str]:
    return [python, "-m", "unittest"]


# Where a Python project keeps its test files, and what pytest and unittest
# each pick up there: pytest collects ``test_*.py`` and ``*_test.py``;
# unittest discovery collects ``test*.py``, which also matches ``tests.py``.
_TEST_DIRS = ("", "tests", "test")

_PYTEST_CONFIGS = (("pytest.ini", None), ("pyproject.toml", "[tool.pytest"),
                   ("tox.ini", "[pytest]"), ("setup.cfg", "[tool:pytest]"))

_RE_IMPORTS_PYTEST = re.compile(r"^\s*(?:import|from)\s+pytest\b", re.MULTILINE)


def _python_test_files(cwd: Path) -> list[Path]:
    """The Python test files of *cwd*: ``test*.py`` and ``*_test.py`` directly in
    the project folder or its ``tests`` / ``test`` folder."""
    found: list[Path] = []
    for sub in _TEST_DIRS:
        directory = cwd / sub if sub else cwd
        try:
            entries = sorted(directory.iterdir()) if directory.is_dir() else []
        except OSError:
            continue
        found.extend(e for e in entries if e.suffix == ".py" and e.is_file()
                     and (e.name.startswith("test") or e.name.endswith("_test.py")))
    return found


def _uses_pytest(cwd: Path, files: list[Path]) -> bool:
    """True when the project asks for pytest: a pytest config section, a
    ``conftest.py``, or a test file that imports pytest."""
    for name, marker in _PYTEST_CONFIGS:
        path = cwd / name
        try:
            if path.is_file() and (marker is None or marker in path.read_text(
                    encoding="utf-8", errors="replace")):
                return True
        except OSError:
            continue
    if any((cwd / sub / "conftest.py").is_file() for sub in _TEST_DIRS):
        return True
    for file in files:
        try:
            if _RE_IMPORTS_PYTEST.search(file.read_text(encoding="utf-8", errors="replace")):
                return True
        except OSError:
            continue
    return False


def _python_runner_kind(cwd: Path) -> str | None:
    """Which runner a Python project's tests are written for: ``pytest`` (it
    asks for it), ``either`` (``test_*.py`` files, which pytest and unittest
    both collect), ``unittest`` (only files pytest does not collect, such as
    ``tests.py``), or None when the project has no test files."""
    files = _python_test_files(cwd)
    if _uses_pytest(cwd, files):
        return "pytest"
    if any(f.name.startswith("test_") or f.name.endswith("_test.py") for f in files):
        return "either"
    return "unittest" if files else None


def _is_python_unittest(cmd: list[str]) -> bool:
    return len(cmd) >= 3 and cmd[1:3] == ["-m", "unittest"]


def _unittest_target(cwd: Path, path: str) -> list[str]:
    """The ``python -m unittest`` arguments that select *path*: discovery for the
    project or a folder, a dotted module name for a file. *path* is resolved
    against the project folder first; a path outside it raises ``ValueError``."""
    if not path or path == ".":
        return ["discover"]
    rel = Path(_project_path(cwd, path))
    target = cwd.resolve() / rel
    if rel == Path("."):
        return ["discover"]
    if target.is_file() and target.suffix == ".py":
        return [".".join(rel.with_suffix("").parts)]
    return ["discover", "-s", rel.as_posix()]


def _nothing_collected_note(cwd: Path, cmd: list[str], files: list[Path],
                            output: str) -> str:
    """The ``<note>`` for a Python run that ran no test although *files* exist,
    worded for what happened: a filter that deselected everything, pytest
    skipping files it does not collect, or unittest finding no TestCase while
    pytest is not installed."""
    names = ", ".join(f.name for f in files[:5])
    label = _runner_label(cmd)
    if "deselected" in output:
        text = (f"{label} found test files ({names}) but the -k / -m filter "
                "deselected every test, so none ran.")
    elif _is_python_unittest(cmd):
        text = (f"The project has test files ({names}) but unittest found no "
                "TestCase in them. unittest does not run plain test functions.")
        if _python_runner_kind(cwd) in ("pytest", "either"):
            reason = find_project_python(cwd).reason
            if reason:
                text += f" They look written for pytest, which is not available: {reason}"
    else:
        text = (f"The project has test files ({names}) but {label} collected none "
                "of them. pytest only collects test_*.py and *_test.py; a unittest "
                "suite is run with runner=unittest, or pass the file as path.")
    return f"\n<note>{text}</note>"


def _is_python_pytest(cmd: list[str]) -> bool:
    return len(cmd) >= 3 and cmd[1:3] == ["-m", "pytest"]


def _collected_nothing(cmd: list[str], returncode: int | None, output: str) -> bool:
    """True when the Python runner *cmd* ran no test: pytest exits 5; unittest
    exits 5 from Python 3.12 and 0 before it, and says ``NO TESTS RAN`` or
    ``Ran 0 tests`` either way."""
    if _is_python_pytest(cmd):
        return returncode == 5
    if _is_python_unittest(cmd):
        return returncode == 5 or (
            returncode == 0 and ("NO TESTS RAN" in output or "Ran 0 tests" in output))
    return False


def _runner_label(cmd: list[str]) -> str:
    """The test runner *cmd* starts, by name: ``pytest`` for ``<python> -m
    pytest ...``, else the program's file name and its subcommand."""
    if len(cmd) >= 3 and cmd[1] == "-m":
        return cmd[2]
    name = Path(cmd[0]).stem if cmd else ""
    words = [word for word in cmd[1:] if word not in ("run", "task")]
    return f"{name} {words[0]}" if words and not words[0].startswith("-") else name


_BUILD_RUNNERS = {"maven": "maven", "gradle": "gradle", "dotnet": "dotnet",
                  "ctest": "cmake", "cmake": "cmake", "meson": "meson", "make": "make", **{tool.name: tool.name for tool in languages.STARTED if tool.by_path}}


SWITCHED_OFF = "running was switched off"


def _switched_off() -> ToolResult:
    return replace(ToolResult.error(SWITCHED_OFF), tests_state="none", shown=SWITCHED_OFF)


def _run_plan(cwd: Path, plan, path: str, extra_args: str, cancel, variables: dict | None = None,
              may_start: Optional[Callable[[], bool]] = None, asked: str = "") -> ToolResult:
    """Run a build-tool ``TestPlan``: its steps in order, stopping at the first
    that fails, with *variables* in their environment; *extra_args* go to the last (test) step. No
    step starts once *may_start* says no. A *path* other than
    the whole project is refused. *asked* is what the plan itself is limited to."""
    from .. import own_run
    from ..testrunners import TEST_IDLE_TIMEOUT_S, run_env
    if path and path not in (".", "./"):
        return ToolResult.error(f"{plan.runner} does not take this path. " + (
            "To run part of the tests, give a target of the Makefile as extra_args." if plan.runner == "make" else
            "To run part of the tests, name them with tests= and leave path out."))
    from ..testresults import FAILED, NONE, NOT_BUILT, RAN, STOPPED, UNSURE, english_env, narrows, read_failed, read_run, test_program
    program = test_program(plan.steps[-1][1])
    env = english_env(plan.steps[-1][1], run_env(plan))
    env = {**(os.environ if env is None else env), **variables} if variables else env
    narrowed = " ".join(filter(None, (asked, extra_args if narrows(program, extra_args) else "")))
    state = why = ""
    outputs: list[str] = []
    status = "passed"
    ok = True
    last = len(plan.steps) - 1
    code: Optional[int] = None
    building: dict = {}    # a value of the reason while the tests themselves have not begun
    for index, (label, argv) in enumerate(plan.steps):
        building = {"building": True} if index != last else {}
        cmd = list(argv) + (extra_words(extra_args) if index == last else [])
        try:
            launch = _launch_form(cmd)
        except CommandNotRunnable as e:
            return ToolResult.error(str(e))
        if may_start is not None and not may_start():
            return _switched_off()
        with own_run.put_back(program, cwd) as stuck:
            result = run_subprocess(launch, cwd, timeout=plan.timeout, env=env, cancel=cancel,
                                    idle_timeout=TEST_IDLE_TIMEOUT_S if plan.timeout is None else None)
        plan = replace(plan, note=f"{plan.note} {', '.join(stuck)} could not be put back as it was.".strip()) if stuck else plan
        if result.not_found:
            return ToolResult.error(f"{label} step: {cmd[0]} was not found. Make sure "
                                    "it is installed and on PATH.")
        if result.cancelled:
            return ToolResult.error(f"Test run killed during the {label} step: the run "
                                    f"was stopped or cancelled{_partial_on_timeout(result)}",
                                    why=because("stopped", **building))
        if result.timed_out and plan.timeout is None:
            return ToolResult.error(f"{_idle_cut_message('Test run', TEST_IDLE_TIMEOUT_S)}{_partial_on_timeout(result)}",
                                    why=because("time_limit"))
        if result.timed_out:
            return ToolResult.error(
                f"The {label} step timed out after {plan.timeout:g}s"
                f"{_partial_on_timeout(result)}. Run the command with run_shell and a "
                "longer timeout if it needs more time.",
                why=because("time_limit", **building))
        if result.error is not None:
            return ToolResult.error(result.error)
        text = "\n".join(str(s) for s in (result.stdout, result.stderr) if s).strip()
        outputs.append(f"$ {' '.join(cmd)}\n{text or '(no output)'}")
        code = result.returncode
        if code and index == last:
            state, why = read_failed(cmd, text, cwd)
        if code and state != RAN:
            ok = False
            status = f"{label} failed (exit {code})" if index != last else _failed_status(state, why, code)
            break
        if index == last:
            state, why = (state, why) if code else read_run(cmd, text, cwd)
            if state == NONE:
                narrowed = "" if "skipped" in why else narrowed
                status, ok = "no tests found", not narrowed
            elif state == FAILED:
                status, ok = f"failed ({why})", False
            elif state == UNSURE:
                status = _UNCLEAR
    output, trunc = _truncate("\n\n".join(outputs))
    note = f"\n<note>{plan.note}</note>" if plan.note else ""
    if state == NONE:
        note += _no_test_ran_note(why, narrowed)
    elif state == UNSURE:
        note += f"\n<note>{_said(state, why)}{_LOOK_AGAIN}</note>"
    return ToolResult(
        ok=ok,
        output=f"<runner>{plan.runner}</runner>\n<status>{status}</status>{note}\n"
               f"<output>\n{output}\n</output>",
        summary=f"tests {status}",
        truncated=trunc,
        tests_ran=status == "passed",
        tests_state=state if state in (NONE, FAILED, UNSURE, NOT_BUILT, STOPPED) else "",
        test_output="\n\n".join(outputs),
        shown="\n\n".join([*([_said(state, why)] if state in (NONE, UNSURE, NOT_BUILT, STOPPED) else []), *outputs]),
        **({"outcome": CALL_FAILED, "why": because("build_failed")} if building
           else _test_facts(state if state == NOT_BUILT else status, "\n\n".join(outputs), code)),
    )


_UNCLEAR = "finished, result unclear"
_LOOK_AGAIN = " Read the output, and run the tests another way."


def _failed_status(state: str, why: str, code: Optional[int]) -> str:
    """The status of a test run that ended with the exit *code*, for what
    ``testresults.read_failed`` says about it."""
    from ..testresults import NONE, NOT_BUILT, STOPPED
    return {NONE: "no tests found", NOT_BUILT: f"failed ({why})", STOPPED: f"failed ({why})"}.get(state, f"failed (exit {code})")


def _said(state: str, why: str) -> str:
    """The sentence about a test run that *state* and its reason *why*
    (``testresults.read_run``, ``read_failed``) say more about than its exit
    code, "" for any other state."""
    from ..testresults import FAILED, NONE, NOT_BUILT, STOPPED, UNSURE
    return {NONE: f"No test ran: {why}.", STOPPED: f"{why[:1].upper()}{why[1:]}.", FAILED: f"Tests failed: {why}.",
            NOT_BUILT: f"{why[:1].upper()}{why[1:]}.",
            UNSURE: f"The exit code is 0, but that does not show that all tests passed: {why}."}.get(state, "")


def _test_facts(status: str, printed: str, code: Optional[int]) -> dict:
    """The outcome and the reason of a test run that ended with *status* and
    the exit *code* and *printed*: how many tests failed, when it names them."""
    if status == "passed":
        return {}
    if status == "no tests found":
        return {"outcome": NOTHING, "why": because("no_tests")}
    if status == _UNCLEAR:
        return {"why": because("tests_unclear")}
    from ..testresults import NOT_BUILT
    if status == NOT_BUILT:
        return {"outcome": CALL_FAILED, "why": because("build_failed")}
    from ..failure_report import failing_ids
    red = len(failing_ids(printed))
    return {"outcome": CALL_FAILED,
            "why": because("tests_failed", n=red) if red
            else because("exit", n=code) if code else because("tests_red")}


def _no_test_ran_note(why: str, narrowed: str) -> str:
    """The ``<note>`` of a run in which no test ran, for the reason *why*;
    *narrowed* is the path or the arguments the run was limited to, "" for
    none."""
    then = (f"Nothing matched {narrowed!r}. Correct it, or run all tests."
            if narrowed else "Check the change another way: run the program, or a short "
            "check of it, with run_shell.")
    return (f"\n<note>No test ran: {why}. This run checked nothing, so the code is not "
            f"verified. {then}</note>")


_RE_GO_TEST = re.compile(r"^func\s+((?!TestMain\b)(?:Test|Example|Fuzz)(?![a-z])\w*)\s*\(", re.MULTILINE)


def _project_path(cwd: Path, path: str, shown: str = "") -> str:
    """*path* relative to the project folder *cwd* with ``/``; a link that leads out of it is inside.
    Raises ``ValueError`` naming *shown* for a path outside it. A network path is not looked up."""
    base, top = cwd.resolve(), Path(os.path.abspath(cwd))
    spelled = Path(os.path.abspath(top / path))
    for target in ((spelled,) if is_unc_or_device_path(path) else ((base / path).resolve(), spelled)):
        for root in (base, top):
            if target.is_relative_to(root):
                return target.relative_to(root).as_posix()
    raise ValueError(f"The test path '{shown or path}' is outside the project folder. To run "
                     "those tests, use run_shell with the test command.")


# Options of test programs that name settings or a place for results.
_TEST_SETTINGS = re.compile(
    r"-[co]|-D.*|--?(?:rootdir|confcutdir|basetemp|config\S*|cov|cov-\S+|coverprofile|coverage[A-Z.]\S*"
    r"|junit-?xml|log-?file|outputFile|results-directory|settings|ignore\S*|deselect|exclude\S*)")


def _check_test_paths(cwd: Path, path: str, extra_args: str) -> None:
    """Raise ``ValueError`` when *path* or a word of *extra_args*, but none after a settings
    option, names a file or folder outside the project *cwd* or leads there with ``..``. Of an
    argument with spaces or ``=`` each piece counts as a word too."""
    def check(folder: Path, word: str) -> None:
        place = re.sub(r"[/\\]?\.\.\.$", "", word.split("::")[0]) or "."
        named = os.path.abspath(folder / place)
        if place.startswith("..") or is_unc_or_device_path(word) or os.path.exists(named):
            _project_path(cwd, named, word)

    check(cwd, path or ".")
    part, before = _part_of(cwd, path), ""
    for word in extra_words(extra_args):
        option = re.split(r"[=\s]", word, maxsplit=1)[0] if word.startswith("-") else ""
        value = word[len(option):].lstrip("= \t")
        pieces = [piece for piece in re.split(r"[=\s]+", value) if piece]
        for piece in pieces[1:] if _TEST_SETTINGS.fullmatch(option or before) else dict.fromkeys([value, *pieces]):
            if piece:
                check(part[0] if part else cwd, piece)
        before = option if option == word else ""


_JEST_FILTER = str(Path(__file__).with_name("jest_filter.cjs"))


def _jest_stays(cwd: Path, words: Sequence[str]) -> list[str]:
    """``--filter`` with ``jest_filter.cjs``, which keeps the tests in the project *cwd*, when the arguments *words* of jest
    name a configuration outside it: jest looks for tests from the folder of its configuration. Nothing beside a filter of
    the call, the test script or that configuration, or when Windows cannot pass the path of the file on: one with ``%``."""
    named = [cwd / place for place in re.findall(r"(?:^|\n)(?:-c|--config)(?:=|\n)(.+)", "\n".join(words))]
    outside = [file for file in named if not file.parent.resolve().is_relative_to(cwd.resolve())]
    own = "--filter" in " ".join([*words, _js_test_script(cwd) or ""])
    for file in outside:
        with contextlib.suppress(OSError):
            own = own or bool(re.search(r"\bfilter[\"']?\s*:", file.read_text(encoding="utf-8", errors="replace")))
    return [] if own or not outside or sys.platform == "win32" and "%" in _JEST_FILTER else [f"--filter={_JEST_FILTER}"]


def _go_path_args(cwd: Path, path: str, extra_args: str) -> list[str]:
    """The arguments of ``go test`` for *path*: the packages of a folder, or
    for a ``_test.go`` file its package and a ``-run`` naming its tests (left
    out when *extra_args* has a ``-run``). Raises ``ValueError`` for a file
    that holds no Go test."""
    rel = _project_path(cwd, re.sub(r"[/\\]?\.\.\.$", "", path) or ".")
    target = cwd / rel
    if not target.is_file():
        return [f"./{rel}/..." if rel != "." else "./..."]
    folder = target.relative_to(cwd).parent.as_posix()
    names = (_RE_GO_TEST.findall(target.read_text(encoding="utf-8", errors="replace"))
             if target.name.endswith("_test.go") else [])
    if not names:
        raise ValueError(f"{path} holds no Go test. Give a _test.go file or a folder.")
    package = [f"./{folder}" if folder != "." else "."]
    if re.search(r"(?:^|\s)--?run\b", extra_args or ""):
        return package
    return package + ["-run", f"^({'|'.join(names)})$"]


def _cargo_path_args(cwd: Path, path: str) -> list[str]:
    """The arguments of ``cargo test`` for *path*: ``--test <name>`` for a file
    in ``tests/``, all of them for ``tests`` itself; a *path* that does not
    exist is a test name. Raises ``ValueError`` for any other file or folder."""
    if not (cwd / path).exists():
        return [path]
    target = cwd / _project_path(cwd, path)
    parts = target.relative_to(cwd).parts
    if not parts:
        return []
    if parts == ("tests",):
        return ["--test", "*"]
    if parts[0] == "tests" and (
            (len(parts) == 2 and target.suffix == ".rs")
            or (len(parts) == 3 and parts[2] == "main.rs")):
        return ["--test", Path(parts[1]).stem]
    raise ValueError(f"cargo cannot run the tests of {path} by its path. Give a file in "
                     "tests/, or the name of a test or module as path.")


_PLAN_NAMES = {"cmake": "ctest"}


def _named(program: str, runner: str, names: Sequence[str]) -> list[str]:
    """The arguments with which the test tool *program*, started as *runner* ("" for its own name), runs the tests *names*
    (``TestTool.by_name``). Raises ``NotRunnable`` when it cannot pick single tests."""
    from ..testrunners import NotRunnable
    form = next((tool.by_name.get(runner or program) for tool in languages.TEST_TOOLS if tool.called == program), None)
    if not form or not (args := form(list(names))):
        raise NotRunnable(f"{runner or program} cannot be told to run {', '.join(names[:3])} alone. Run the file or folder "
                          "with path, or all tests.")
    return args


def _runner_of(cmd: list[str], cwd: Path) -> tuple[str, str]:
    """The test tool that *cmd* starts and the runner whose form of names it takes: pytest or unittest, that in which the
    ``test`` script of *cwd* ends, else "" for the tool's own."""
    from ..testresults import test_program
    if _is_python_pytest(cmd) or _is_python_unittest(cmd):
        return "python", cmd[2]
    program = test_program(cmd) or _runner_basename(cmd[0])
    if program != "js" or _runner_label(cmd) == "bun test" and "run" not in cmd:
        return program, "bun" if program == "js" else ""
    known = next(tool.by_name for tool in languages.TEST_TOOLS if tool.name == "js")
    script = _last_command_of(_js_test_script(cwd) or "")
    return program, next((name for name in map(_runner_basename, script.split()) if name in known and (
        name != "node" or "--test" in script.split())), script or "the test script")


# A name without blanks in every tool: with "::", of a Go test, or dotted with at least three parts.
_NAME_ALONE = re.compile(r"\w+(?:::\w+)+|(?:Test|Fuzz|Example)[A-Z\d_]\w*(?:/\S+)?|[^\W\d][\w$]*(?:\.[^\W\d][\w$]*){2,}")


def _test_names(tests: str, folders: Sequence[Path]) -> list[str]:
    """The names in *tests*, one on each line. A line is several names when each of its words is one by itself: a test file
    that is in one of the *folders*, also with ``::`` and a test behind it, or a ``_NAME_ALONE``."""
    def alone(word: str) -> bool:
        return bool(_NAME_ALONE.fullmatch(word)) or word.count("[") == word.count("]") and not is_unc_or_device_path(word) and any(
            (folder / word.partition("::")[0]).is_file() for folder in folders)
    lines = [(line, re.findall(r"[^\s,]+", line)) for line in map(str.strip, tests.splitlines()) if line]
    return list(dict.fromkeys(name for line, words in lines for name in (words if len(words) > 1 and all(map(alone, words)) else [line])))


def _run_named(cwd: Path, runner: str, path: str, extra_args: str, names: list[str], cancel, changed=None) -> ToolResult:
    """Run the tests *names*, each as its tool printed it. pytest and Meson run nothing when one of them is not there:
    the others then run without it. A green run that does not show which of them ran is repeated for each of
    up to ``_ALONE_MAX`` names; with more the result says so. It names those that are missing."""
    from ..languages import testpicks
    from ..session_tests import _ALONE_MAX
    from ..testresults import NONE, not_shown, not_there
    from ..shown_tests import shown_tests
    missing: list[str] = []
    while True:
        done = _run_tests(cwd, runner, path, extra_args, cancel, changed, names=names)
        gone = not_there(done.test_output, names)
        if not gone or len(gone) == len(names):
            break
        missing, names = missing + gone, [name for name in names if name not in gone]
    listed = shown_tests(done.test_output) if done.tests_ran else None
    if listed and 1 < len(names) <= _ALONE_MAX and not listed.passed:
        results = [_run_named(cwd, runner, path, extra_args, [name], cancel, changed)
                   for name in names if cancel is None or not cancel()]
        notes = [f"No test found with the name: {', '.join(missing)}."] if missing else []
        return _joined(results or [ToolResult.error("The run was stopped.")], notes, left=bool(missing) or len(results) < len(names))
    nothing = done.tests_state == NONE or done.summary == "tests no tests found" or bool(listed and listed.parts and not listed.all)
    missing += names if nothing else not_shown(done.test_output, names) if done.tests_ran else []
    ran = {"runner": runner, "path": path, "extra_args": extra_args, "tests": "\n".join(n for n in names if n not in missing or nothing)}
    said = f"No test found with the name: {', '.join(missing)}. Write a name as a run prints it, one name per line." if missing else ""
    as_class = [name for name in names if not (listed and name in listed.passed) and (re.search('["%]', name) or " > " in name and testpicks.gradle([name])[-1] == name.split(" > ")[0])]
    if not said and as_class and done.tests_ran and "<runner>gradle</runner>" in done.output:
        said = f"Gradle cannot pick a test by its display name, so its class ran. That does not show that {', '.join(as_class)} ran."
    if not said and listed and not listed.passed and len(names) > _ALONE_MAX and (listed.left or not all(".py::" in name for name in names)):
        if not 0 < listed.all < len(names):
            note = f"The run of these {len(names)} tests passed, but does not show which of them ran. Run all tests to see that each passes."
            return replace(done, summary="tests passed, not shown which", output=f"<note>{note}</note>\n{done.output}",
                           shown=f"{note}\n\n{done.shown or done.output}", runs=((ran, done),))
        said = f"Only {listed.all} of the {len(names)} named tests ran."
    if not said:
        return replace(done, runs=((ran, done),))
    return replace(done, ok=False, tests_ran=False, summary=f"{done.summary}, but not every named test" if done.tests_ran else done.summary,
                   output=f"<note>{said}</note>\n{done.output}",
                   shown=f"{said}\n\n{done.shown or done.output}", runs=((ran, done),),
                   **({"outcome": NOTHING, "why": because("no_tests")} if done.ok else {}))


def _joined(results: list[ToolResult], notes: list[str], left: bool) -> ToolResult:
    """*results* of several runs as one, the *notes* in front. *left* says that some of what was asked did not run."""
    worst = next((done for done in results if not done.ok), next((done for done in results if not done.tests_ran), results[-1]))
    notes = list(dict.fromkeys(notes))
    joined = replace(worst, output="\n\n".join([*(f"<note>{note}</note>" for note in notes), *(done.output for done in results)]),
                     runs=tuple(run for done in results for run in done.runs),
                     shown="\n\n".join([*notes, *(done.shown or done.output for done in results)]),
                     test_output="\n\n".join(done.test_output or "" for done in results))
    return replace(joined, ok=False, tests_ran=False, summary="tests run, but not every one asked for") if left and joined.ok else joined


def _run_failed(cwd: Path, groups: list[dict], cancel) -> ToolResult:
    """Run the failed tests of the task again, one run for each of *groups* (``SessionTests.failed_again``)."""
    if not groups:
        return ToolResult(ok=True, summary="no failed tests", outcome=NOTHING, why=because("no_tests"),
                          output="No test that failed in this task is still open. Leave tests out to run all of them.")
    results, notes = [], []
    for group in groups:
        if cancel is not None and cancel():
            break
        if command := group["command"]:
            notes.append(f"`{command}` failed too, and its tests cannot be picked here. Run that command again.")
            continue
        args = {key: group[key] for key in ("runner", "path", "extra_args")}
        if group["names"]:
            results.append(_run_named(cwd, args["runner"], args["path"], args["extra_args"], group["names"], cancel))
        else:
            done = _run_tests(cwd, args["runner"], args["path"], args["extra_args"], cancel)
            results.append(replace(done, runs=((args, done),)))
            notes.append("A failed run names no tests, so all of it ran again.")
    if not results:
        return ToolResult.error(" ".join(notes) or "The run was stopped.")
    return _joined(results, notes, left=any(group["command"] for group in groups))


def _run_build(cwd: Path, kind: str, path: str, extra_args: str, cancel,
               plan=None, variables: dict | None = None, may_start: Optional[Callable[[], bool]] = None,
               names: Sequence[str] = ()) -> ToolResult:
    """Run the build-tool *kind*'s tests in *cwd* (*plan* when already built), with *names* only these.
    A *path* inside a module folder of the build (``testrunners.module_of``)
    runs only that module's tests from the root build, the *path* of a test file those of its classes."""
    from ..session_tests import test_file_kind
    from ..testresults import narrows
    from ..testrunners import BY_PATH, NotRunnable, build_plan, module_of, picked, with_build_type
    sub = module_of(cwd, kind, path)
    try:
        if kind in BY_PATH:
            inside = "" if path in ("", ".", "./") else _project_path(cwd, path)
            chosen = _named(kind, "", names) if names else []
            plan = build_plan(kind, cwd, picks=[*chosen, *extra_words(extra_args)], path=inside)
            return _run_plan(cwd, plan, "", "", cancel, variables, may_start,
                             asked=" ".join(filter(None, (", ".join(names), inside, extra_args if narrows(kind, extra_args) else ""))))
        if not names and test_file_kind(path, cwd) and (cwd / path).is_file():
            [(_, _, picks)] = picked(kind, cwd, [_project_path(cwd, path)])
            path, extra_args = "." if picks else path, f"{extra_args} {picks}".strip()
        chosen = _named(_PLAN_NAMES.get(kind, kind), "", names) if names else []
        if sub or chosen:
            plan = build_plan(kind, cwd, subdir=sub or "", picks=chosen)
            path = "." if sub else path
        elif plan is None:
            plan = build_plan(kind, cwd)
    except NotRunnable as e:
        return ToolResult.error(str(e))
    return _run_plan(cwd, with_build_type(plan, extra_args), path, extra_args, cancel, variables, may_start)


def tool_run_tests(
    cwd: Path,
    runner: str = "auto",
    path: str = ".",
    extra_args: str = "",
    tests: str = "",
    _cancel=None,
    _changed: list | None = None,
    _failed: list | None = None,
) -> ToolResult:
    """
    Run the project's test suite and return the result.

    Parameters
    ----------
    runner:
        ``auto`` (default) detects from project files, the user's language
        choice first; or specify ``pytest``, ``unittest``, ``cargo``, ``go``,
        ``npm``, ``yarn``, ``pnpm``, ``bun``, ``deno``, ``maven``, ``gradle``, ``dotnet``, ``ctest``,
        ``meson``, ``pest``, ``phpunit``, ``composer``, ``rspec``, ``minitest`` or ``make`` explicitly.
    path:
        Subdirectory or file to limit the test run (default: whole project).
    extra_args:
        Additional arguments appended to the test command, split as a shell does
        it: a value of several words stands in quotes (for npm,
        past its ``--`` separator, or npm would swallow anything flag-shaped).
    tests:
        ``failed`` for the tests that failed in this task and did not pass since
        (*_failed*, ``SessionTests.failed_again``), or the names of tests, one on a
        line, as a run prints them. *path* then only says which part of the project
        they are in.

    With ``runner=auto`` and no *path*, a project of several languages runs the
    suite of the language of the files in *_changed* (the files this run wrote)
    when they are of one language, not the first language the project has.

    A *path* inside a part of the project with its own build file
    (``frontend/``) runs that part's runner in that folder. A *path* inside a
    module of a Maven, Gradle or CMake build (a folder with its own pom.xml,
    build.gradle or CMakeLists.txt under the root's) runs that module's tests
    from the root build.
    """
    if isinstance(tests, (list, tuple)):
        tests = "\n".join(map(str, tests))
    try:
        _check_test_paths(cwd, path, extra_args)
        names = _test_names(str(tests or ""), (cwd, cwd / path))
        for name in names:
            _check_test_paths(cwd, name.split("::")[0], "")
    except ValueError as e:
        return ToolResult.error(str(e))
    if names == ["failed"]:
        return _run_failed(cwd, _failed or [], _cancel)
    if any(name.startswith("-") for name in names):
        return ToolResult.error("tests takes names of tests. Give options with extra_args.")
    if names:
        return _run_named(cwd, runner, path, extra_args, names, _cancel, _changed)
    return _run_tests(cwd, runner, path, extra_args, _cancel, _changed)


def _run_tests(cwd: Path, runner: str, path: str, extra_args: str, _cancel, _changed=None,
               variables: dict | None = None, may_start: Optional[Callable[[], bool]] = None,
               names: Sequence[str] = ()) -> ToolResult:
    """:func:`tool_run_tests` for a *path* and *extra_args* that lie in the project, with *variables* in its environment,
    with *names* only for these tests. No program starts once *may_start* says no."""
    part = _part_of(cwd, path)
    if part is not None:
        root, rel = part
        inner = _run_tests(root, runner, rel, extra_args, _cancel, variables=variables, may_start=may_start, names=names)
        folder = root.relative_to(cwd.resolve()).as_posix()
        return replace(inner, output=f"<folder>{folder}/</folder>\n{inner.output}")
    if names and (cwd / path).is_file():        # the file only says what language the names are of
        from ..testrunners import NotRunnable, tool_for
        _changed, path = [path], "."
        if runner == "auto":
            with contextlib.suppress(NotRunnable):
                runner = tool_for(cwd, _changed[0])[0]
    if runner in _BUILD_RUNNERS:
        return _run_build(cwd, _BUILD_RUNNERS[runner], path, extra_args, _cancel, variables=variables, may_start=may_start, names=names)
    if runner == "auto":
        file = names[0].split("::")[0] if names and path in (".", "./") else ""
        own = _path_language(cwd, file if file and (cwd / file).is_file() else path, _changed)
        if own is not None:
            kind, value = own
        else:
            kind, value = _detect_test(cwd)
        if kind in ("none", "blocked"):
            return ToolResult.error(str(value))
        if kind == "plan":
            return _run_build(cwd, _BUILD_RUNNERS[value.runner], path, extra_args,
                              _cancel, plan=value, may_start=may_start, names=names)
        cmd = value
        if _is_python_pytest(cmd):
            python = find_project_python(cwd)
            if python.python is None:
                return ToolResult.error(python.reason)
    elif runner == "unittest":
        python = find_any_python(cwd)
        if python.python is None:
            return ToolResult.error(python.reason)
        cmd = _unittest_command(python.python)
    elif runner == "pytest":
        python = find_project_python(cwd)
        if python.python is None:
            return ToolResult.error(python.reason)
        cmd = _pytest_command(python.python)
    elif runner in ("cargo", "go", "npm", "yarn", "pnpm", "bun", "deno"):
        from ..testrunners import NotRunnable
        try:
            if runner == "cargo":
                cmd = [_runner_path("cargo", cwd), "test", "--color=never"]
            elif runner == "go":
                cmd = [_runner_path("go", cwd), "test", "./..."]
            elif runner == "deno":
                cmd = _deno_command(cwd) or [_runner_path("deno", cwd), "test"]
            else:
                cmd = _js_test_command(cwd, runner)
        except NotRunnable as e:
            return ToolResult.error(str(e))
    else:
        return ToolResult.error(
            f"Unknown runner '{runner}'. Use: auto, pytest, unittest, cargo, go, npm, "
            "yarn, pnpm, bun, deno, maven, gradle, dotnet, pest, phpunit, composer, rspec, minitest, ctest, meson, make")

    from ..testresults import (
        FAILED, NO_SCRIPT, NONE, NOT_BUILT, STOPPED, UNSURE, narrows, read_failed, read_run, test_env, test_program,
    )
    program = test_program(cmd)
    if program == "js" and _js_test_script(cwd) == "" and _runner_label(cmd) != "bun test":
        return ToolResult(ok=True, summary="tests no tests found", tests_state=NONE, shown=_said(NONE, NO_SCRIPT),
                          output=f"<runner>{_runner_label(cmd)}</runner>\n<status>no tests found</status>"
                                 f"{_no_test_ran_note(NO_SCRIPT, '')}", **_test_facts("no tests found", "", 0))
    caller_args: list[str] = []
    if _is_python_unittest(cmd):
        try:
            caller_args += _unittest_target(cwd, path)
        except ValueError as e:
            return ToolResult.error(str(e))
    elif path and path not in (".", "./") and program in ("go", "cargo"):
        try:
            if program == "go":
                cmd = [a for a in cmd if a != "./..."]
                caller_args += _go_path_args(cwd, path, "-run" if names else extra_args)
            else:
                caller_args += _cargo_path_args(cwd, path)
        except (OSError, ValueError) as e:
            return ToolResult.error(str(e))
    elif path and path != ".":
        caller_args.append(path)
    caller_args += extra_words(extra_args)
    if names:
        from ..testrunners import NotRunnable
        caller_args = [word for word in caller_args if word not in ("-q", "--quiet", "--exact")]      # the run names what ran
        try:
            picks = _named(*_runner_of(cmd, cwd), names)
        except NotRunnable as e:
            return ToolResult.error(str(e))
        if "--" in caller_args and "--" in picks:       # one "--": cargo's options before it, the test program's behind it
            at, split = caller_args.index("--"), picks.index("--")
            caller_args[at:at], picks = picks[:split], picks[split + 1:]
        caller_args += picks
    if program == "js" and _runner_of(cmd, cwd)[1] == "jest":
        caller_args = _jest_stays(cwd, caller_args) + caller_args
        variables = {**(variables or {}), "JEST_KEPT_TO_FOLDER": str(cwd.resolve())}
    # Appended through one place, because npm drops flag-shaped arguments that
    # do not follow its `--` separator (see _append_caller_args).
    cmd = _append_caller_args(cmd, caller_args)

    try:
        launch = _launch_form(cmd)
    except CommandNotRunnable as e:
        return ToolResult.error(str(e))
    from ..testrunners import TEST_IDLE_TIMEOUT_S
    if may_start is not None and not may_start():
        return _switched_off()
    result = run_subprocess(launch, cwd, timeout=None, cancel=_cancel,
                            idle_timeout=TEST_IDLE_TIMEOUT_S, env=test_env(cmd, variables))

    if result.not_found:
        return ToolResult.error(
            f"Test runner not found: {cmd[0]}. "
            "Make sure it is installed and on PATH."
        )
    if result.cancelled:
        return ToolResult.error(
            f"Test run killed: the run was stopped or cancelled{_partial_on_timeout(result)}",
            why=because("stopped"))
    if result.timed_out:
        return ToolResult.error(
            f"{_idle_cut_message('Test run', TEST_IDLE_TIMEOUT_S)}{_partial_on_timeout(result)}",
            why=because("time_limit"))
    if result.error is not None:
        return ToolResult.error(result.error)

    combined = ""
    if result.stdout:
        combined += result.stdout
    if result.stderr:
        combined += ("\n" if combined else "") + result.stderr
    shown = combined.strip()
    combined = shown or "(no output)"
    output, trunc = _truncate(combined)

    ok = result.returncode == 0
    note = state = why = ""
    if _collected_nothing(cmd, result.returncode, combined):
        # Nothing was collected. A project without test files has nothing to
        # run; one WITH test files the runner did not pick up has a test
        # command that did not work, and that is a failure the model must see.
        files = _python_test_files(cwd)
        ok = not files and not names
        status = "no tests found"
        if files:
            note = _nothing_collected_note(cwd, cmd, files, combined)
        else:
            note = ("\n<note>This project has no tests, so this run checked nothing "
                    "and the code is not verified. Check it another way: run the "
                    "program, or a short check of it, with run_shell.</note>")
    elif ok:
        status = "passed"
        state, why = read_run(cmd, combined, cwd)
        if state == NONE:
            narrowed = "" if "skipped" in why else " ".join([
                ", ".join(names),
                path if path not in (".", "./") else "",
                extra_args if narrows(program, extra_args) else ""]).strip()
            status, ok = "no tests found", not narrowed
            note = _no_test_ran_note(why, narrowed)
        elif state == FAILED:
            status, ok = f"failed ({why})", False
        elif state == UNSURE:
            status, note = _UNCLEAR, f"\n<note>{_said(state, why)}{_LOOK_AGAIN}</note>"
    else:
        state, why = read_failed(cmd, combined, project=cwd)
        status = _failed_status(state, why, result.returncode)
    return ToolResult(
        ok=ok,
        output=f"<runner>{_runner_label(cmd)}</runner>\n"
               f"<status>{status}</status>{note}\n"
               f"<output>\n{output}\n</output>",
        summary=f"tests {status}",
        truncated=trunc,
        tests_ran=status == "passed",
        tests_state=state if state in (NONE, FAILED, UNSURE, NOT_BUILT, STOPPED) else "",
        test_output=combined,
        shown=f"{_said(state, why)}\n\n{shown}".strip() if state in (NONE, UNSURE, NOT_BUILT, STOPPED) else shown,
        **_test_facts(state if state == NOT_BUILT else status, combined, result.returncode),
    )
