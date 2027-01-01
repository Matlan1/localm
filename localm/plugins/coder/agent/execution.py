# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single tool-call execution: the security-critical dispatch path (disabled-tool
gate, scope check, dry-run, network policy, fail-closed confirmation, snapshot,
hidden-arg injection, the failure breaker), plus patch-mode capture, the
confirm prompt, scope resolution, and the per-write project map update. Mixed into Agent."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import itertools
import json
import os
import re
import shlex
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional, Sequence

from localm.pathsafe import with_disk_names
from localm.storekit import ConfigUnreadable, replace_file
from localm.web_retrieval.consent import choice_needed, keep_choice

import localm.plugins.coder.agent as _agent
from ..display import (
    ActivitySpinner, console, consume_confirm_always,
    PROMPT_EXIT, consume_prompt_ended, consume_reject_reason, offering_session_allow,
    print_info, print_progress_tool_call,
    requiring_exact_approval,
    print_tool_call, print_tool_error, print_tool_result, print_whole_call, reset_diff_preview, shown_whole,
    tool_call_text,
    SEARCH_WIKIPEDIA, NamesOff, SearchQuestion, confirm_search, names_off, offering_search_choice,
    search_question, taking_names_off, visible,
)
from localm import textfile
from ..data_guard import far_share
from ..diffutil import (
    compute_multifile_diff, compute_search_replace_diff, compute_tool_diff, leading_diffs, line_feeds, planned_texts, unified_diff_lines,
    read_old_content_checked, resolve_new_content,
)
from ..asks import CALL, JOB, TOOL, Box, Question, Reason, asking, box_for, current_question, exact_key
from ..confirm import consume_unanswered, current_asker, invoke_confirm
from .. import data_guard, shell_guard
from ..providers import in_payers_environment
from ..parser import ToolCall
from ..run_end import reason
from ..said_paths import telling, told, told_result
from ..testresults import FAILED, NONE, NOT_BUILT, RAN, STOPPED, UNSURE, _by_any_tool
from ..testcalls import (
    PASSED, RED, RunnerCall, cut_off_before, all_skipped, may_run_tests, never_started, not_begun, only_checks,
    only_tests, runner_call, shows_failure, unknown_run, verdict)
from ..tools import ToolResult
from ..tools.base import (
    CAPTURED, DECLINED, DONE, FAILED as CALL_FAILED, NOT_RUN, NOTHING, because,
    restricted_write_refusal,
)
from ..tools.diagnostics import DIAGNOSED_TOOLS
from ..tools.rag import KNOWLEDGE_TOOLS
from ..audit import SessionMode
from .constants import (
    _GLOBAL_ERROR_ABORT, _MAX_SHELL_SCOPE_FLAGS,
    _MCP_SCOPE_PATH_ARGS, _MUTATING_TOOLS, _NESTED_PATH_TOOLS, _NETWORK_TOOLS, _PARENT_AGENT_TOOLS,
    _BROWSER_TOOLS, _PATCH_MODE_ELIGIBLE_TOOLS, _PATCH_MODE_REFUSED_TOOLS,
    _PATCH_OVERLAY_READ_TOOLS,
    _RESTRICTED_PATH_WRITE_TOOLS, _SCOPE_PATH_ARGS,
    _SCOPE_FILTERING_TOOLS, _SCOPED_TOOLS, _SHELL_COMMAND_ARGS, _SHELL_DECLARED_PATH_ARGS,
    _SHELL_EXEC_TOOLS, _SHELL_GUARDED_TOOLS, _SKILL_STATE_TOOLS,
    _CANCELLABLE_SUBPROCESS_TOOLS,
    _SHELL_UNSCOPED_TOOLS,
    _TODO_TOOLS, _UNCHANGED_READ_RESEND_TOKENS,
    _UNDOABLE_TOOLS, _call_target_paths,
    _FAILED_WRITES_ABORT, _SAME_TEXT_CHARS, _SAME_TEXT_RATIO, _WRITE_LOOP_FIRE, _WRITE_LOOP_HARD, _WRITE_LOOP_NEW_METHOD_FIRE, _WRITE_LOOP_TOOLS,
    _WRITE_LOOP_WINDOW,
    HOOK_RUN_TOOL, confirm_forced,
)
from ..left_behind import LeftBehind
from ..left_open import refused_edits, without_made
from .planmode import INTERACTION_TOOLS, plan_mode_refusal
from .rights import NO_RIGHT
from .run_nothing import refusal as run_nothing_refusal
from .scope import _leads_to_scope, _scope_pattern, scope_place

# The file tools whose result carries the language note of the project part a
# file sits in.
_LANGUAGE_NOTE_TOOLS = frozenset({"read_file", "write_file", "edit_file", "edit_files",
                                  "patch_file"})

# The files a question names at most of those a search_replace could not read.
_UNREAD_NAMED = 5
# Held while an agent's _session_allowed set is changed or copied.
_SESSION_ALLOWED_LOCK = threading.Lock()
_CALL_CONTEXT = threading.local()
_CALL_SEQUENCE = itertools.count(1)

# The tool_result summaries of a question that got no yes.
REJECTED_SUMMARY = "rejected by user"
APPROVAL_TIMEOUT_SUMMARY = "approval timed out"
# User rejections in a row that stop the run (the loop's no-progress breaker).
_REJECTED_ABORT = 4
# The most characters of an unknown tool's name its refusal repeats.
_MAX_SHOWN_NAME = 80

_SYNTAX_REFUSAL = re.compile(
    r"NOT applied - .{0,300}?would have a (?:[^:]{0,60}: )?([^.(]{3,80})")


def _refusal_signature(output: str) -> str | None:
    """The kind of syntax error a refused edit, edits, patch or write names
    (``unterminated string literal``), with line numbers left out, or None when
    *output* is not such a refusal. A refusal of another kind than the one
    before it is a different problem reached, not the same failure repeated."""
    match = _SYNTAX_REFUSAL.search(output or "")
    return re.sub(r"\d+", "", match.group(1)).strip().lower() if match else None


# The tools that change several files in one call. Their diff stands on the
# result, not on the call.
_MULTI_FILE_TOOLS = frozenset({"edit_files", "search_replace"})
# The most characters of diff and the most file names a tool_result event
# carries. It says how many files its diff leaves out, and how many changed.
_EVENT_DIFF_MAX = 100_000
_EVENT_FILES_MAX = 200

# The most characters of a tool's output a tool_result event carries.
_EVENT_OUTPUT_MAX = 4000


def _event_output(text: str) -> str:
    """*text* for a tool_result event: whole when it fits, else its head and
    its tail (where truncation notes and read_output ids are) with a line
    naming what was left out."""
    if len(text) <= _EVENT_OUTPUT_MAX:
        return text
    tail = _EVENT_OUTPUT_MAX // 4
    head = _EVENT_OUTPUT_MAX - tail
    return (text[:head] + f"\n[... {len(text) - head - tail} characters not shown here ...]\n"
            + text[-tail:])


def prompt_end_phrase(ended: str) -> str:
    """How an ended approval prompt reads to the model."""
    if ended == PROMPT_EXIT:
        return "the user stopped the run at the approval prompt"
    return "the approval prompt was ended without an answer"


def prompt_end_audit_summary(ended: str) -> str:
    """How an ended approval prompt reads in the audit."""
    if ended == PROMPT_EXIT:
        return "stopped by the user (/exit)"
    return "the approval prompt was ended without an answer"


def _audit_state() -> dict:
    """The audit bookkeeping of the call the calling thread is executing."""
    state = getattr(_CALL_CONTEXT, "audit", None)
    return state if state is not None else {"called": False, "resulted": False}


class _Step:
    """What the page was told of one call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._told: set[str] = set()
        self.unasked = ""       # why the confirm handler answered yes without a question

    def first(self, what: str) -> bool:
        """True the first time *what* ("called", "ended") is asked for."""
        with self._lock:
            new = what not in self._told
            self._told.add(what)
            return new


def _step_state() -> _Step:
    """The step the calling thread is executing."""
    step = getattr(_CALL_CONTEXT, "step", None)
    return step if step is not None else _Step()


def note_unasked(why: str) -> None:
    """The confirm handler lets the call of the calling thread run without a question,
    because of *why* ("session": allowed for the session)."""
    _step_state().unasked = why


@contextlib.contextmanager
def step_of(call: ToolCall):
    """Make *call* the step of the calling thread: its id, and what the page was
    told of it. A step the loop opened before (:func:`open_step`) goes on."""
    previous = (getattr(_CALL_CONTEXT, "call_id", None), getattr(_CALL_CONTEXT, "step", None))
    opened = getattr(call, "step", None)
    if not isinstance(opened, tuple):
        opened = open_step()
    _CALL_CONTEXT.call_id, _CALL_CONTEXT.step = opened
    try:
        yield
    finally:
        _CALL_CONTEXT.call_id, _CALL_CONTEXT.step = previous


def open_step() -> tuple[str, _Step]:
    """The id and the state of a new step."""
    return f"c{next(_CALL_SEQUENCE)}", _Step()


def current_call_id() -> Optional[str]:
    """Id of the tool call the calling thread is executing, else None."""
    return getattr(_CALL_CONTEXT, "call_id", None)


# Tools whose git call checks files in or out or connects to a remote, which starts
# programs the repository names.
_GIT_START_TOOLS = frozenset({"git_commit", "git_push", "spawn_agent_background", "dispatch_parallel"})
# Tools whose question shows the change they make.
_SHOWN_AS_DIFF = frozenset({"write_file", "edit_file", "edit_files", "patch_file"})
# The answer of _data_guard_verdict for a check that failed.
_DATA_UNCHECKED = "localm's data folder (the check could not run)"

if TYPE_CHECKING:
    from localm.audit import AuditLogT

    from ..jobs_run import KillTarget

    from ..patch_overlay import PatchOverlay


_RE_EXIT_CODE = re.compile(r"<exit_code>\s*(-?\d+)\s*</exit_code>")
_RE_RUNNER = re.compile(r"<runner>([^<]*)</runner>")
_RE_RUN_STATUS = re.compile(r"<status>([^<]*)</status>")


def _shell_test_run(call: RunnerCall, code: str, text: str, cwd) -> Optional[dict]:
    """:func:`read_test_run` for the test run *call* of a shell command that
    ended with exit *code* and printed *text*. The exit code counts when it is
    the runner's, else the result lines in *text*; of several test runs only a
    failure. A run with an option that runs no test says nothing."""
    if call.asks_only or (cut_off_before(call) and not verdict(text, "pester" if call.runner == "pester" else "")):
        return None
    said = verdict(text, "" if call.several else call.runner)
    if call.own_exit and (call.last or not said):
        if code == "0":
            return {"state": "passed", "detail": ""}
        return (None if never_started(call, code, text, cwd)
                else {"state": "failed", "detail": f"exit {code}"})
    if not said or (said == PASSED and call.several):
        return None
    return {"state": said, "detail": f"exit {code}" if code != "0" else ""}


def no_test_ran(result) -> str:
    """Why no test ran in *result* of run_tests, one sentence: what the run itself says about it, or why it did not start."""
    if result.tests_state == NONE:
        said = (result.shown or "").partition("\n")[0].removeprefix("No test ran: ")
    else:
        said = next((line for line in (result.output or "").splitlines() if line.strip() and not line.startswith("<folder>")), "")
        said = "" if said.startswith("<") else re.split(r"(?<=\.)\s", said, maxsplit=1)[0]
    return said[:200] or "no test was found"


def read_test_run(tool: str, command: str, result, cwd=None) -> Optional[dict]:
    """What one finished call says about the project's tests, as
    ``{"state": "passed" | "failed" | "unknown" | "did not finish", "detail": str}``, or
    None when the call is not a test run, its result cannot be read, or no
    test ran (``ToolResult.tests_state``, ``testcalls.never_started``)."""
    if result.tests_state == NONE:
        return None
    if result.tests_state == FAILED:
        return {"state": "failed", "detail": "the project's build lets failing tests pass"}
    if result.tests_state == NOT_BUILT and tool != "run_tests":
        part = "a part of " if (result.shown or "").startswith("A part") else ""
        return {"state": "failed", "detail": f"{part}the code does not compile"}
    if result.tests_state == STOPPED:
        return {"state": "failed", "detail": "an error stopped it before a test ran"}
    if result.tests_state == UNSURE:
        return {"state": "unknown", "detail": "the output does not show whether tests passed"}
    if tool == "run_tests":
        output = result.output or ""
        status = _RE_RUN_STATUS.search(output)
        if status is not None:
            text = status.group(1).strip()
            if text.startswith("passed"):
                return {"state": "passed", "detail": ""}
            if text.startswith("failed"):
                label, code = _RE_RUNNER.search(output), re.search(r"\(exit (-?\d+)\)", text)
                call = runner_call(label.group(1)) if label else None
                if call and code and result.test_output and never_started(
                        call, code.group(1), result.test_output):
                    return None
                return {"state": "failed",
                        "detail": text[len("failed"):].strip(" ()")}
            return ({"state": "failed", "detail": text} if not result.ok
                    else None)
    elif tool in ("run_shell", "check_shell_job") and (call := runner_call(command)):
        code = _RE_EXIT_CODE.search(result.output or "")
        if code is not None:
            return _shell_test_run(call, code.group(1), result.test_output or result.output, cwd)
        if not call.own_exit:
            return None
    else:
        return None
    head = (result.output or "").lstrip()
    if not result.ok and head.startswith(
            ("Test run killed", "Test run timed out", "Command killed",
             "Command timed out")):
        return {"state": "did not finish",
                "detail": "timed out" if "timed out" in head[:40] else "stopped"}
    return None


def _executed_forms(tool: str, command: str) -> list[str]:
    """*command* plus the text the platform shell actually runs for it, for
    the shell tools (``tools.shell.executed_forms``); *command* alone for any
    other tool."""
    if tool not in _SHELL_EXEC_TOOLS:
        return [command]
    from ..tools.shell import executed_forms
    return executed_forms(command)


def _looks_like_drive_path(tok: str) -> bool:
    """True for a Windows drive-qualified token: ``C:``, ``C:\\x``, ``d:/x``.

    The drive letter must be a single ASCII letter followed by a separator or the
    end of the token, so ``5:30`` and ``4:3`` (an ffmpeg offset, an aspect ratio)
    and ``s:old:new:`` (a sed delimiter) are not paths. ``C:foo``, drive-relative
    with no separator, is not recognised: it cannot be told apart from an
    ordinary key:value argument.

    A real drive-qualified path carries exactly ONE colon, so requiring that also
    rejects ``s:/usr/local:/opt:g``, the common sed form.
    """
    if len(tok) < 2 or tok[1] != ":" or tok.count(":") != 1:
        return False
    if not (tok[0].isascii() and tok[0].isalpha()):
        return False
    return len(tok) == 2 or tok[2] in "/\\"


def _is_path_like(tok: str) -> bool:
    """True when a shell token is a path by SYNTAX alone, with no filesystem look.

    Absolute, drive-qualified (``C:\\x``, bare ``E:``), explicitly relative
    (``./``, ``../``, ``~/``), or carrying a ``/../`` segment. Everything else is
    treated as not-a-path, and this never falls back to asking the filesystem -
    see ``_shell_paths_outside_scope``.
    """
    norm = tok.replace("\\", "/")
    return (norm.startswith(("./", "../", "~/", "/"))
            or "/../" in norm
            or _looks_like_drive_path(tok))


def _call_key(call) -> str:
    """Canonical JSON of a call's arguments, for matching a denied call
    against a later identical one."""
    try:
        return json.dumps(getattr(call, "args", None), sort_keys=True, default=str)
    except (TypeError, ValueError):
        return repr(getattr(call, "args", None))


def _exact_args(call) -> str:
    """:func:`_call_key` of *call*, for a command without how long it may run."""
    args = call.args
    if call.name in _SHELL_EXEC_TOOLS and isinstance(args, dict):
        args = {k: v for k, v in args.items() if k != "timeout"}
    return json.dumps(args, sort_keys=True, default=str)


def _test_key(call) -> str:
    """The command of the test run *call*, else its tool and arguments."""
    return " ".join(str(call.args.get("command") or "").split()) or f"{call.name} {_call_key(call)}"


def _is_test_run(call) -> bool:
    """Whether *call* is ``run_tests`` or a command that runs tests."""
    return call.name == "run_tests" or bool(runner_call(str(call.args.get("command", ""))))


def denied_test(name: str, key: str, cwd: Path) -> bool:
    """True when the denied call with the tool *name* and the arguments *key*
    (``_call_key``, also with a sub-agent's prefix) was a test run and nothing
    else (``testcalls.only_tests``)."""
    if name.endswith("run_tests"):
        return True
    try:
        args = json.loads(key[key.index("{"):])
    except (ValueError, RecursionError):
        return False
    return only_tests(str(args.get("command", "")), cwd)


def _first_text_line(text: object, skip_diff_heads: bool = False) -> str:
    """The first line of *text* that holds more than white space, stripped; with
    *skip_diff_heads*, the first removed line of a unified diff (its ``-``
    dropped), else its first context line."""
    lines = str(text or "").splitlines()
    if skip_diff_heads:
        removed = [ln[1:] for ln in lines if ln.startswith("-") and not ln.startswith("---")]
        context = [ln[1:] for ln in lines if ln.startswith(" ")]
        lines = removed or context
    return next((ln.strip() for ln in lines if ln.strip()), "")[:200]


class _WriteLoopState:
    """The write-loop breaker's bookkeeping for one run: the window of the last
    ``_WRITE_LOOP_WINDOW`` write calls (None for a success, ``(path, file digest,
    (tool, failure kind))`` for a failure), the ``(tool, failure kind)`` pairs the
    breaker counted on each path when it first fired, and the failures of each
    ``(path, file digest)`` so far."""

    def __init__(self) -> None:
        import collections
        self.window: collections.deque = collections.deque(maxlen=_WRITE_LOOP_WINDOW)
        self.counted: dict[str, frozenset] = {}
        self.totals: dict[tuple[str, str], int] = {}


_KIND_QUOTED_RE = re.compile(r"`[^`]*`|\"[^\"]*\"|'[^']*'")
_KIND_PATH_RE = re.compile(r"(?<!\S)(?:\S*[/\\]\S*|\S+\.\w+\b)")


def _write_failure_kind(output: str) -> str:
    """The kind of failure a write tool's *output* reports: the syntax error a
    refusal names, else the first line of the message with quoted text, paths
    and numbers left out."""
    signature = _refusal_signature(output)
    if signature:
        return "syntax: " + signature
    first = next((ln for ln in (output or "").splitlines() if ln.strip()), "")
    first = _KIND_PATH_RE.sub("", _KIND_QUOTED_RE.sub("", first))
    return re.sub(r"\s+", " ", re.sub(r"\d+", "", first)).strip().lower()[:80]


def _replaced(call, refused=()) -> tuple[str, str]:
    """``(path, text)`` of a write tool's call: the file it writes and the text it
    replaces, "" for a whole file. For edit_files those of the first of *refused*, its edits
    that do not fit (``refused_edits``), else of its first edit; for patch_file the
    lines the first part of the diff finds in the file."""
    args = getattr(call, "args", None) or {}
    if call.name == "edit_files":
        if edit := next(iter(refused), None):
            return os.path.normpath(str(edit.path)), str(edit.old)
        edits = args.get("edits")
        first = edits[0] if isinstance(edits, list) and edits else {}
        args = first if isinstance(first, dict) else {}
    text = args.get("diff" if call.name == "patch_file" else "old")
    if call.name == "patch_file" and isinstance(text, str):
        part = re.split(r"(?m)^@@.*$", text, maxsplit=2)[1:2]
        text = "\n".join(line[1:] for line in "".join(part).split("\n") if line[:1] in ("-", " "))
    return os.path.normpath(str(args.get("path", ""))), text if isinstance(text, str) else ""


def _another_write(one: tuple[str, str], other: tuple[str, str]) -> bool:
    """Whether two failed writes (``_replaced``) are about different places: another
    file, or a text of which the first ``_SAME_TEXT_CHARS`` characters are less alike than
    ``_SAME_TEXT_RATIO``."""
    from .loop import response_similarity
    return one[0] != other[0] or response_similarity(
        one[1][:_SAME_TEXT_CHARS], other[1][:_SAME_TEXT_CHARS]) < _SAME_TEXT_RATIO


def _write_target(call) -> tuple[str, str]:
    """``(path, anchor)`` of a write tool's call, for the write-loop breaker: the
    file it writes (the first one for edit_files) and the first line of the
    text it replaces ("" for write_file, which replaces the whole file)."""
    args = getattr(call, "args", None) or {}
    if call.name == "edit_files":
        edits = args.get("edits")
        first = edits[0] if isinstance(edits, list) and edits else {}
        args = first if isinstance(first, dict) else {}
        return str(args.get("path", "")), _first_text_line(args.get("old"))
    path = str(args.get("path", ""))
    if call.name == "patch_file":
        return path, _first_text_line(args.get("diff"), skip_diff_heads=True)
    if call.name == "edit_file":
        return path, _first_text_line(args.get("old"))
    return path, ""


# Why a loosely written call was not asked about (see context._never_meant).
_QUOTED = " and also stands in text that did not come from the user"
_UNREAD = (" and its tool is named in text that did not come from the user and "
           "holds more calls than are read")
_FOREIGN = (_QUOTED, _UNREAD)
_IN_REASONING = " and stands only in the reasoning of the reply"
# A value that only stands for one: an ellipsis.
_PLACEHOLDER_RE = re.compile(r"\s*(?:\.{3,}|…+)\s*")


def _placeholder_args(call) -> list[str]:
    """The arguments of *call*, a loosely written call or one in the reply's
    reasoning, whose value is only an ellipsis: such a call describes the shape
    of a call, it is none. A call written in the session's tool-call format
    keeps a value of ``...`` (a Python stub body is one)."""
    if not isinstance(call, ToolCall) or not (call.lenient or call.in_reasoning):
        return []
    args = call.args if isinstance(call.args, dict) else {}
    return [k for k, v in args.items()
            if isinstance(v, str) and _PLACEHOLDER_RE.fullmatch(v)]


def _placeholder_refusal(call) -> Optional[str]:
    """The answer to *call* when an argument holds only an ellipsis
    (``_placeholder_args``), or None."""
    held = _placeholder_args(call)
    if not held:
        return None
    return (f"{call.name} was not run: {', '.join(held)} holds only '...', "
            "which stands for a value and is none. Write the call with the "
            "real values.")


# The most lines of one tool's output a --verbose run prints.
_PROGRESS_OUTPUT_LINES = 40


def print_progress_tool_output(result) -> None:
    """The summary and output of a finished tool call, on stderr, for a
    ``--verbose`` run without a live display."""
    from ..display import print_progress
    print_progress(f"  {'ok' if result.ok else 'failed'}: {result.summary}")
    output = getattr(result, "output", "")
    lines = output.splitlines() if isinstance(output, str) else []
    for line in lines[:_PROGRESS_OUTPUT_LINES]:
        print_progress("    " + line)
    if len(lines) > _PROGRESS_OUTPUT_LINES:
        print_progress(f"    ... ({len(lines) - _PROGRESS_OUTPUT_LINES} more lines)")


class _CaptureRefused(Exception):
    """A change patch mode did not capture, with the reason as its text."""


# Tools whose native call, when it can be read two ways, runs its earliest
# reading with a note instead of waiting for the model to choose: they read
# local state, change nothing and send nothing out. Any tool not listed here
# waits for the choice.
_CHOICE_FREE_TOOLS = frozenset({
    "read_file", "list_dir", "tree", "grep", "search_files", "find_references",
    "outline_file", "git_status", "git_diff", "git_log", "read_todos", "read_output",
    "check_shell_job", "check_agent_job", "search_tools", "rag_search",
    "rag_list_collections", "browser_read", "browser_console", "browser_network",
})
# The most choices between two readings asked about for the calls of one reply.
_MAX_CHOICES_PER_REPLY = 8
# The most replies whose chosen readings are kept for the history sent back.
_MAX_SETTLED_KEPT = 64


def _written_text(args) -> str:
    """The texts among the arguments of a call that writes a file, without the text it
    replaces."""
    if isinstance(args, dict):
        args = [v for k, v in args.items() if k not in ("old", "old_str", "path")]
    if isinstance(args, list):
        return "\n".join(map(_written_text, args))
    return args if isinstance(args, str) else ""


class _ScopeFilter:
    """``_allowed`` for a session with a scope: whether it holds a file, or with *folder*
    a folder that may hold files of it. *place* tells how far into the scope a folder reaches
    (``scope_place``)."""

    def __init__(self, allows: Callable[..., bool], place: Callable[[str], object]) -> None:
        self._allows, self.place = allows, place

    def __call__(self, value: str, folder: bool = False) -> bool:
        return self._allows(value, folder)


class _SessionFilter:
    """``_allowed`` for a restricted session whose folder holds localm's data folder.
    Calling it answers whether the session may see a file or folder. A tool that
    counts what it leaves out asks ``hides`` first, so that nothing about the data
    folder's contents is counted, and says ``data_note`` instead. ``place`` is that of the
    scope (``_ScopeFilter``), None without one."""

    def __init__(self, scope: Optional[_ScopeFilter],
                 hidden: Callable[[Path], bool], met: Callable[[], None]) -> None:
        self.scoped = scope is not None
        self.place = scope.place if scope is not None else None
        self._scope, self._hidden, self._met = scope, hidden, met

    def hides(self, value: str) -> bool:
        return self._hidden(Path(value))

    def in_scope(self, value: str, folder: bool = False) -> bool:
        """Whether the scope holds *value*, decided from its text alone."""
        return self._scope is None or self._scope(value, folder)

    def __call__(self, value: str, folder: bool = False) -> bool:
        if self.hides(value):
            return False
        return self._scope is None or self._scope(value, folder)

    def data_note(self, base: Path) -> str:
        """The line about the data folder for a look at *base*, "" when *base* does
        not hold it. The same whatever the data folder holds."""
        if not data_guard.data_folder_within(base):
            return ""
        self._met()
        return "\n[LocaLM's data folder is not part of this session, left out]"


_DECLINED = "the user declined to run it"


class _ExecutionMixin:
    if TYPE_CHECKING:
        # Set by Agent (core.py), which this class is mixed into.
        cwd: Path
        restricted: bool
        left_data_out: bool
        _session_tests: Any
        _last_test_run: Optional[dict]
        _tests_not_begun: str
        _hook_objections: Any
        _no_run_order: Any
        _hooks_left_out: bool

        @property
        def run_nothing(self) -> bool: ...

        def says_no(self) -> str: ...
        def _own_check_next(self, brief: bool) -> str: ...
        def _ask_include(self, file: str, shares: list[str]) -> frozenset: ...
        _refused_tests: dict
        _last_test_run_at: float
        _test_jobs_read: set[str]
        language_context: Any
        def _look_at_list(self, begin: bool = False) -> None: ...
        def _look_after(self, call: ToolCall, ok: bool) -> None: ...
        def list_matches(self, pattern: str) -> bool: ...
        def names_taken_off(self, texts: dict) -> tuple[dict, frozenset]: ...
        def _build_messages(self) -> list[dict]: ...
        @staticmethod
        def _message_text(message: dict) -> str: ...
        def _written_files(self, captured: bool = False,
                           keep_gone: bool = False) -> list[dict]: ...
        _undo_stack: list
        _captured: list[str]
        scope: Any
        @property
        def stop_pending(self) -> bool: ...
        def _writes_were_tested(self) -> None: ...
        @property
        def plan_mode(self) -> bool: ...
        _audit: AuditLogT
        always_confirm: set
        confirm_handler: Any
        may_choose_search: bool
        knowledge_key: Any
        schedules: Any
        _search_lock: Any
        _project_map: Any
        patch_mode: bool
        _user_declines: int
        def note_answer(self, text: str) -> None: ...
        _denied_lock: Any
        _global_error_streak: int
        _abort_no_progress: bool
        _abort_write_loop: tuple | None
        _write_window: Any
        _messages: list
        _turns: int
        _stop_requested: bool
        detached: bool
        parent: Any
        _changed_files: dict
        _asks_open: int
        _asks_lock: Any

        def _record_changed_file(self, path_arg: str, old_content: bytes | None,
                                 tool: str) -> None: ...
        _lenient_denials: int
        _writing_commands: int
        _unrecorded: list[str]
        def _look_at_files(self, ran: bool = False) -> bool: ...
        _answered_with_example: set
        _loose_answers: dict
        _checks_declined: dict[str, str]
        _always: set[tuple]
        _project_confirm: frozenset
        _lists_lock: Any
        _names_said_off: dict[int, tuple[dict, frozenset]]
        _loose_unasked: dict
        _loose_refused: set
        _refused_quotations: list
        dry_run: bool
        _files_read: set
        _denied_unconfirmed: list
        _consecutive_errors: dict[str, int]
        _failure_signature: dict[str, str]
        verbose: bool
        report_progress: bool
        on_event: Any
        progress_sink: Any

        def _record_error(self, tool: str, output: str) -> None: ...

        def _track_plan_refusal(self, call: Any, refusal: str) -> Any: ...

        _patch_overlay: PatchOverlay
        _patch_chunks: list[str]

        @property
        def auto_approve(self) -> bool: ...

        @property
        def disabled_tools(self) -> frozenset: ...

        @property
        def hidden_tools(self) -> frozenset: ...

        def no_right(self, call) -> tuple[str, bool]: ...

        def _emit(self, event_type: str, **data) -> None: ...

        @property
        def tool_format(self) -> Any: ...

        def _ask_call_choice(self, call: Any, reply: str,
                             covered: Sequence[str] = ()) -> tuple[str, list]: ...

    def _settle_native_calls(self, calls: list, reply: str) -> tuple[list, list[str]]:
        """``(calls to run, notes for the model)`` for the calls of *reply*.

        A native call that may be read another way (``NativeCall.open_reading``:
        it can be read two ways, its split was not searched to the end, or the
        reply was stopped after it):
          - when its tool, and the tool of every later call that exists only
            under its earliest reading (``tool_formats.covered_by``), is in
            ``_CHOICE_FREE_TOOLS``: runs its earliest reading, and
            ``tool_formats.ambiguity_note`` is a note;
          - otherwise nothing of it, nor of those later calls, runs before the
            model answers ``tool_formats.choice_message``
            (:meth:`_ask_call_choice`): ``A`` runs the earliest reading, ``B``
            the later one and drops every call inside the later reading's span,
            a call written again replaces it. Any other answer runs none of it,
            with a note.
        The model is asked in every kind of run, an unattended one included, at
        most ``_MAX_CHOICES_PER_REPLY`` times per reply: the call that would be
        one question more, and every call after it, do not run, with a note.
        When a call could be read another way and no call was written again,
        the calls kept are recorded for *reply* (``_settled_calls``), which the
        history sent back is rewritten from, and the kept rewrites
        (``_rerendered``) are dropped. A call kept whose values ended at a
        loose ``</parameter>`` (``NativeCall.loose_ends``) has
        ``tool_formats.loose_end_note`` as a note. Then each run of two or more native
        edit_file calls next to each other becomes ONE edit_files call (``tool_formats.atomic_edit_groups``),
        applied all or none and undone as one step, with a note."""
        from localm.inference import tool_formats as tf
        notes: list[str] = []
        out = list(calls)
        asked = 0
        opened = rewrote = False
        i = 0
        while i < len(out):
            call = out[i]
            nc = getattr(call, "native", None)
            if nc is None or not nc.open_reading:
                i += 1
                continue
            opened = True
            covered = tf.covered_by(nc, out[i + 1:])
            if not tf.needs_choice(nc, _CHOICE_FREE_TOOLS, [c.name for c in covered]):
                notes.append(tf.ambiguity_note(nc))
                self._audit.notice("ambiguous_call",
                                   f"{call.name} ran its earliest reading with a note")
                i += 1
                continue
            if asked >= _MAX_CHOICES_PER_REPLY:
                left = out[i:]
                del out[i:]
                notes.append(
                    f"[ambiguous call] {len(left)} call(s) of this reply did NOT run ("
                    + ", ".join(c.name for c in left) + "): it held more calls that can "
                    f"be read two ways than the {_MAX_CHOICES_PER_REPLY} asked about. "
                    "Write them again, a few calls per reply.")
                self._audit.notice("ambiguous_call",
                                   f"{len(left)} calls not run: more than "
                                   f"{_MAX_CHOICES_PER_REPLY} choices in one reply")
                break
            asked += 1
            answer, rewritten = self._ask_call_choice(nc, reply,
                                                      [c.name for c in covered])
            again_repeated = [c for c in rewritten
                              if getattr(getattr(c, "native", None), "repeated", "")]
            rewritten = [c for c in rewritten if all(c is not r for r in again_repeated)]
            not_again = "".join(
                f" Your {c.name} call written again writes the "
                f"{getattr(c.native, 'repeated', '')} "
                "parameter again after a </parameter> not written on a line of its "
                "own, so it did NOT run; write it again with each parameter once."
                for c in again_repeated)
            gone = {id(c) for c in covered}
            dropped = ""
            if covered and answer != "A":
                dropped = (" The call(s) written after it that this call's later reading "
                           "takes in (" + ", ".join(c.name for c in covered) + ") did "
                           "NOT run either; write them again if they are still needed.")
            if answer == "A" or (answer == "B" and nc.alternative is not None):
                chosen = tf.apply_choice([nc], 0, answer)[0]
                call.args, call.raw, call.end = chosen.args, chosen.raw, chosen.end
                call.native = chosen
                if answer == "B":
                    out = [*out[:i + 1], *(c for c in out[i + 1:] if id(c) not in gone)]
                notes.append(f"[ambiguous call] You answered {answer}: {call.name} ran "
                             f"with reading {answer}." + dropped)
                i += 1
            elif rewritten:
                again = [(c.name, c.args) for c in rewritten]
                left = [c.name for c in covered if (c.name, c.args) not in again]
                dropped = ("" if not left else
                           " The call(s) written after it that this call's later "
                           "reading takes in and that you did not write again ("
                           + ", ".join(left) + ") did NOT run; write them again if "
                           "they are still needed.")
                for c in rewritten:
                    c.start, c.end = call.start, call.end
                out[i:i + 1] = rewritten
                out = [*out[:i + len(rewritten)],
                       *(c for c in out[i + len(rewritten):] if id(c) not in gone)]
                notes.append(f"[ambiguous call] You wrote the {call.name} call again: "
                             "that call ran in its place." + dropped + not_again)
                i += len(rewritten)
            elif again_repeated:
                del out[i]
                out = [*out[:i], *(c for c in out[i:] if id(c) not in gone)]
                notes.append(f"[ambiguous call] Your {call.name} call did NOT run."
                             + not_again + dropped)
            else:
                del out[i]
                out = [*out[:i], *(c for c in out[i:] if id(c) not in gone)]
                notes.append(f"[ambiguous call] Your {call.name} call did NOT run: the "
                             "answer was not A, B or the call written again. Write the "
                             "call again if it is still needed." + dropped)
            self._audit.notice("ambiguous_call",
                               f"{call.name}: the model answered {answer or 'no choice'}"
                               + (" with a new call" if rewritten else ""))
            if rewritten:
                rewrote = True
        if opened and not rewrote:
            settled = self.__dict__.setdefault("_settled_calls", {})
            if len(settled) >= _MAX_SETTLED_KEPT:
                settled.clear()
            settled[reply] = list(out)
            self.__dict__.get("_rerendered", {}).clear()
        for call in out:
            nc = getattr(call, "native", None)
            if nc is not None and nc.loose_ends:
                notes.append(tf.loose_end_note(nc))
        return self._group_native_edits(out, notes)

    def _group_native_edits(self, calls: list, notes: list[str]) -> tuple[list, list[str]]:
        """*calls* with each run of two or more native edit_file calls next to
        each other merged into one edit_files call at the place of the first,
        when edit_files is enabled; else the calls as they are, with a note.
        No call moves past another."""
        from localm.inference.tool_formats import atomic_edit_groups
        groups = atomic_edit_groups(calls, is_native=lambda c: getattr(c, "native", None)
                                    is not None)
        if not groups:
            return calls, notes
        if ("edit_files" not in _agent.TOOL_REGISTRY or "edit_files" in self.disabled_tools):
            for group in groups:
                notes.append(f"[edit group] edit_files is turned off, so your {len(group)} "
                             "edit_file calls ran one by one, not as one change.")
            return calls, notes
        from ..argnorm import normalize_args
        tool_def = _agent.TOOL_REGISTRY.get("edit_file")
        merged_at: dict[int, ToolCall] = {}
        dropped: set[int] = set()
        for group in groups:
            edits = []
            for idx in group:
                c = calls[idx]
                args = dict(c.args or {})
                if tool_def is not None:
                    args, _renamed = normalize_args(tool_def, args, getattr(c, "beside", None))
                edits.append({k: args[k] for k in ("path", "old", "new") if k in args})
            first, last = calls[group[0]], calls[group[-1]]
            merged_at[group[0]] = ToolCall(
                name="edit_files", args={"edits": edits},
                raw="".join(calls[k].raw for k in group),
                start=first.start, end=last.end, native=first.native)
            dropped.update(group[1:])
            notes.append(f"[edit group] Your {len(group)} edit_file calls ran as one edit_files call "
                         f"(edits[0] to edits[{len(group) - 1}]): all of them are made or none, as its result "
                         "says, and they are one undo step.")
            self._audit.notice("edit_group", f"{len(group)} native edit_file calls "
                               "applied as one edit_files call")
        out = [merged_at.get(k, c) for k, c in enumerate(calls) if k not in dropped]
        return out, notes

    # Consecutive tool calls the user refused at an approval prompt, and why the
    # run was told to stop (read by the loop's stopped text).
    _reject_run: int = 0
    _stop_reason: str = ""
    # True once the user typed an exit command at an approval prompt: the
    # terminal REPL quits after the run that was stopped.
    quit_requested: bool = False

    def _scope_rel(self, value: str) -> Optional[str]:
        """
        Resolve a path/glob arg to a cwd-relative POSIX string for scope
        matching, or return None if it escapes cwd.

        Relative paths are joined onto cwd; absolute paths are accepted only
        when they live inside cwd, so an in-cwd absolute path that matches the
        scope passes. Glob metacharacters in *value* (e.g. ``**/*.py`` for
        grep/search_replace) survive resolution: they are kept verbatim in the
        relative string and matched against the scope as-is.

        The VALUE is never touched on disk, not even to refuse it. A stat is an
        access, and at the access point a legitimate gate-check, a command gone
        wrong and a live injection attempt are indistinguishable, so the gate
        does not have the capability at all. See :meth:`_scope_rel_lexical`.

        The cwd ANCHOR does resolve: it is not a model-supplied value but the
        owner's own working directory, which this process is already running in.

        With R = ``self.cwd.resolve()``, a path is allowed only when R prefixes
        it, so an absolute path that is lexically OUTSIDE cwd but reaches INSIDE
        through a symlink reads as outside. The escape direction (a path
        lexically INSIDE cwd that symlinks OUT) satisfies the ``relative_to``
        here and is caught by ``tools/base.py::_confine``, which resolves at
        actual execution time. Every Agent construction site passes an
        already-resolved cwd, so cwd itself is never symlinked here.
        """
        raw = str(value).replace("\\", "/")
        p = Path(raw)
        if p.is_absolute():
            cwd = self.cwd.resolve()
            try:
                # No resolve(): the path may contain glob chars or not exist, and
                # resolving it would STAT what this gate exists to refuse.
                rel = Path(raw).relative_to(cwd)
            except ValueError:
                return None   # outside cwd, and NOT re-checked via resolve()
            return None if ".." in rel.parts else rel.as_posix()
        # Relative: collapse any leading ./ and reject cwd escapes (../).
        rel_posix = (Path(".") / raw).as_posix()
        if rel_posix.startswith("./"):
            rel_posix = rel_posix[2:]
        parts = [seg for seg in rel_posix.split("/") if seg not in ("", ".")]
        if ".." in parts:
            return None   # escapes cwd
        return "/".join(parts)

    def _scope_allows(self, value: str, folder: bool = False) -> bool:
        """True if *value* (a path or glob arg) is within the active scope. With
        *folder* also if it is a folder or glob that may hold files of the scope."""
        rel = self._scope_rel(value)
        if rel is None:
            return False
        return (_scope_pattern(self.scope).match(rel) is not None
                or folder and _leads_to_scope(self.scope, rel))

    def _scope_place(self, folder: str) -> object:
        """How far into the active scope the path *folder* reaches (``scope_place``), None
        for one outside the project."""
        rel = self._scope_rel(folder)
        return None if rel is None else scope_place(self.scope, rel)

    def _data_hidden(self) -> Optional[Callable[[Path], bool]]:
        """For a restricted session whose working folder holds localm's data folder,
        whether a path is in it, and so is not the session's to see. None for any
        other session."""
        if not self.restricted:
            return None
        targets = data_guard.protected_targets()
        if not data_guard.data_folder_within(self.cwd, targets=targets):
            return None

        return data_guard.HiddenFilter(self.cwd, targets)

    def _scope_filter(self) -> Optional[Callable[..., bool]]:
        """The check a tool that gathers files gets as ``_allowed``: the session's
        scope, and localm's data folder left out for a restricted session. None when
        neither applies."""
        scoped = _ScopeFilter(self._scope_allows, self._scope_place) if self.scope else None
        hidden = self._data_hidden()
        if hidden is None:
            return scoped

        def met() -> None:
            self.left_data_out = True

        return _SessionFilter(scoped, hidden, met)

    def _scope_rel_lexical(self, value: str) -> Optional[str]:
        """Filesystem-free twin of :meth:`_scope_rel`, for the shell WARNING only.

        Same contract (cwd-relative POSIX string, or None if it escapes cwd).
        Neither this nor :meth:`_scope_rel` resolves the model-supplied VALUE.
        The one difference is the cwd ANCHOR.

        ``os.path.abspath`` rather than ``resolve()`` for cwd here: it normalises
        and anchors without a symlink lookup, so no part of this call stats
        ANYTHING at all, which is what a warning needs - it runs over a command
        the model has merely PROPOSED, before any confirmation and before
        anything executes. :meth:`_scope_rel` keeps ``resolve()`` for its anchor,
        so its refusal set does not shift in the cwd-is-symlinked case.

        A path that reaches cwd only through a symlink reads as outside, so this
        can over-report a link and never misses a real escape.
        """
        raw = str(value).replace("\\", "/")
        p = Path(raw)
        cwd = Path(os.path.abspath(self.cwd))
        if p.is_absolute():
            try:
                rel = p.relative_to(cwd)
                return None if ".." in rel.parts else rel.as_posix()
            except ValueError:
                return None   # outside cwd, and NOT re-checked via resolve()
        # Relative: collapse any leading ./ and reject cwd escapes (../).
        rel_posix = (Path(".") / raw).as_posix()
        if rel_posix.startswith("./"):
            rel_posix = rel_posix[2:]
        parts = [seg for seg in rel_posix.split("/") if seg not in ("", ".")]
        if ".." in parts:
            return None   # escapes cwd
        return "/".join(parts)

    def _scope_allows_lexical(self, value: str) -> bool:
        """True if *value* is within the active scope, decided without any
        filesystem access. See :meth:`_scope_rel_lexical`."""
        rel = self._scope_rel_lexical(value)
        if rel is None:
            return False
        return _scope_pattern(self.scope).match(rel) is not None

    def _scope_violation(self, call: ToolCall) -> Optional[str]:
        """
        Return the first in-scope-checked arg value that falls outside the
        active scope, or None if the call is allowed.

        Defaults to checking the ``path`` arg; ``_SCOPE_PATH_ARGS`` overrides
        this for tools whose primary target is a ``glob`` or ``output_path``
        arg (and may add ``path`` alongside it). An arg not given counts with its
        default. A tool in ``_SCOPE_FILTERING_TOOLS`` is refused only for a path
        or glob that can hold nothing of the scope.
        """
        if call.name in _SCOPE_FILTERING_TOOLS:
            base = str(call.args.get("path") or ".")
            globs = [str(call.args[name]) for name in _SCOPE_PATH_ARGS.get(call.name, ())
                     if name != "path" and call.args.get(name)]
            return next((value for value in (base, *globs) if not self._scope_allows(
                value if value is base else os.path.join(base, value), folder=True)), None)
        defaults: dict[str, Any] = {}
        # MCP and PLUGIN tools are registered dynamically with unknown arg schemas,
        # so an owner's --scope confines their file ops via a broad set of common
        # path-arg names. Best-effort: an unusual path-arg name is not caught.
        if call.name.startswith(("mcp_", "plugin_")):
            arg_names = _MCP_SCOPE_PATH_ARGS
        else:
            # A nested-path tool (edit_files) or a list-path tool (spawn_agent)
            # has NO top-level `path` arg, so checking arg names alone would
            # find nothing and let the call through. Check its real targets
            # first.
            for value in _call_target_paths(call.name, call.args):
                if not self._scope_allows(value):
                    return value
            arg_names = _SCOPE_PATH_ARGS.get(call.name, ("path",))
            params = inspect.signature(_agent.TOOL_REGISTRY[call.name].fn).parameters
            defaults = {name: p.default for name, p in params.items() if isinstance(p.default, str)}
        for name in arg_names:
            value = call.args.get(name) or defaults.get(name)
            if value:
                if not self._scope_allows(str(value)):
                    return str(value)
        return None

    def _shell_paths_outside_scope(self, call: ToolCall) -> list[str]:
        """Best-effort: the path-like tokens of a shell call that fall outside the
        active scope. Empty when nothing suspicious was found OR when the check
        simply could not tell - it is a heuristic, never a gate.

        PURELY LEXICAL: a model-supplied token is never stat-ed, resolved, or
        ``.exists()``-ed. This runs over a command the model has merely PROPOSED,
        before any confirmation and before anything executes, so a filesystem
        probe here would reach out of the workspace on the model's say so alone.
        A legitimate probe, a command gone wrong, and a live injection attempt
        are indistinguishable at the access point.

        A token counts as path-like only by SYNTAX (``_is_path_like``). An arg
        the tool's own schema DECLARES to be a path (run_tests' ``path``) needs
        no heuristic and is checked whole, spaces and all.

        A bare-relative path that merely exists (``cat secrets.txt``, ``git -C
        docs``) is therefore not flagged. What is flagged is the case with no
        false positives: a command reaching OUT of the workspace. This warning
        blocks nothing; hard confinement (the disabled-tool gate, and
        ``_scope_violation`` for file tools) is enforced elsewhere.
        """
        flagged: list[str] = []
        for arg in _SHELL_COMMAND_ARGS.get(call.name, ()):
            raw = call.args.get(arg)
            if not raw:
                continue
            text = str(raw)
            declared = arg in _SHELL_DECLARED_PATH_ARGS.get(call.name, ())
            if declared:
                # A path by contract: checked whole rather than tokenised, since a
                # path may hold spaces.
                tokens = [text]
            else:
                try:
                    # posix=False keeps Windows backslashes intact; quotes survive
                    # as part of the token and are stripped below.
                    #
                    # Not tools/shell.py:_split_command, which is what actually
                    # EXECUTES the command. posix=False honours a quote only where
                    # one opens a token, so a quoted path containing spaces arrives
                    # here as fragments. The warning still fires on it - every
                    # fragment is checked - it can just name a fragment. This is a
                    # lexical best-effort warning that blocks nothing.
                    tokens = shlex.split(text, posix=False)
                except ValueError:
                    # Unbalanced quotes: fall back to whitespace splitting rather
                    # than skipping the check entirely.
                    tokens = text.split()
            for tok in tokens:
                if not declared:
                    tok = tok.strip("'\"")
                if not tok or tok in flagged:
                    continue
                if not declared:
                    if tok.startswith("-"):
                        continue       # a flag, never a path
                    if not _is_path_like(tok):
                        continue       # not a path by syntax, and we do not ask disk
                try:
                    if not self._scope_allows_lexical(tok):
                        flagged.append(tok)
                except Exception:
                    continue       # best-effort: an unparseable token is not a finding
        return flagged

    def _warn_shell_outside_scope(self, call: ToolCall) -> None:
        """Warn (never block) when a shell command references paths outside the
        active scope. The scope glob cannot confine a process, so this is the only
        signal the user gets that the command they are about to see run is not
        bounded by the scope they set."""
        print_warning = _agent.print_warning  # live: honour a patched agent.print_warning
        flagged = self._shell_paths_outside_scope(call)
        if not flagged:
            return
        shown = flagged[:_MAX_SHELL_SCOPE_FLAGS]
        more = len(flagged) - len(shown)
        tail = f" (and {more} more)" if more > 0 else ""
        msg = (
            f"{call.name}: this command references {', '.join(shown)}{tail}, "
            f"outside the active scope '{self.scope}'. Shell execution is NOT "
            "confined by the scope, so it will run anyway. Best-effort check."
        )
        print_warning(msg)
        self._emit("info", text=msg)
        self._audit.notice("scope_shell_path", msg)

    def _shell_guard_verdict(self, call: ToolCall):
        """Classify a guarded call against the reject-list in shell_guard.

        Returns ``(refusal, unchecked)``: the first matching refusal, and
        whether the check FAILED to run. A check that raises returns
        ``(None, True)``, and the caller must then require confirmation instead
        of executing, so a command the gate never inspected is never
        auto-approved. The failure is warned, emitted and audited, never
        silenced. See test_a_classifier_failure_denies_rather_than_allows.
        """
        print_warning = _agent.print_warning
        try:
            if call.name == "git_push":
                refusal = shell_guard.classify_git_push(
                    str(call.args.get("remote") or ""),
                    str(call.args.get("branch") or ""))
                return refusal, False
            for arg_name in _SHELL_COMMAND_ARGS.get(call.name, ("command",)):
                command = str(call.args.get(arg_name) or "")
                if not command.strip():
                    continue
                for form in _executed_forms(call.name, command):
                    refusal = shell_guard.classify(form, self.cwd)
                    if refusal is not None:
                        return refusal, False
        except Exception as exc:
            msg = (f"{call.name}: the shell safety check could not run "
                   f"({type(exc).__name__}: {exc}).")
            print_warning(msg)
            self._emit("info", text=msg)
            self._audit.notice("shell_guard_error", msg)
            return None, True
        return None, False

    def _kept_job_verdict(self, call: ToolCall) -> Optional[KillTarget]:
        """For a ``kill_shell_job`` call: the job it would stop, when
        the user kept that job running or another run started it
        (``jobs_run.kept_kill_target``); else None."""
        if call.name != "kill_shell_job":
            return None
        from ..jobs_run import kept_kill_target
        return kept_kill_target(self, (call.args or {}).get("job_id", ""))

    def _data_guard_verdict(self, call: ToolCall) -> Optional[str]:
        """The label of the localm credential or settings target the call
        reaches (``data_guard.check``), or None. A check that raises answers
        "localm's data folder (the check could not run)", warned and audited,
        so the call still needs an explicit approval."""
        if call.name in _SHELL_COMMAND_ARGS:
            path_args: tuple[str, ...] = _SHELL_DECLARED_PATH_ARGS.get(call.name, ())
            shell_args = tuple(a for a in _SHELL_COMMAND_ARGS[call.name]
                               if a not in path_args)
        elif call.name.startswith(("mcp_", "plugin_")):
            shell_args, path_args = (), _MCP_SCOPE_PATH_ARGS
        elif call.name in _SCOPED_TOOLS:
            shell_args = ()
            path_args = tuple(dict.fromkeys(
                (*_SCOPE_PATH_ARGS.get(call.name, ("path",)), "path")))
        else:
            return None
        args = dict(call.args or {})
        if call.name == "run_tests" and isinstance(args.get("extra_args"), str):
            args["extra_args"] = "pytest " + args["extra_args"]
        try:
            label = data_guard.check(
                call.name, args, self.cwd, shell_args=shell_args,
                path_args=path_args, paths=_call_target_paths(call.name, args),
                whole_folder=self.restricted)
            if label:
                if self.restricted:
                    self.left_data_out = True
                return label
            for arg_name in shell_args:
                command = args.get(arg_name)
                if not isinstance(command, str):
                    continue
                for form in _executed_forms(call.name, command)[1:]:
                    label = data_guard.check(
                        call.name, {**args, arg_name: form}, self.cwd,
                        shell_args=(arg_name,))
                    if label:
                        return label
            return None
        except Exception as exc:
            msg = (f"{call.name}: the localm data-folder check could not run "
                   f"({type(exc).__name__}: {exc}).")
            _agent.print_warning(msg)
            self._emit("info", text=msg)
            self._audit.notice("data_guard_error", msg)
            return _DATA_UNCHECKED

    def _with_language_note(self, call: ToolCall, result: ToolResult) -> ToolResult:
        """*result* with the language note of each project part the call's
        files sit in (``LanguageContext.file_note``: once per part until the
        context is compacted, only where the part's languages differ from the
        project folder's)."""
        args = call.args if isinstance(call.args, dict) else {}
        paths = [args.get("path")]
        if isinstance(args.get("edits"), list):
            paths += [e.get("path") for e in args["edits"] if isinstance(e, dict)]
        notes: list[str] = []
        for path in paths:
            if not isinstance(path, str) or not path:
                continue
            try:
                note = self.language_context.file_note(Path(self.cwd) / path)
            except Exception as e:                             # noqa: BLE001
                from localm.debuglog import logger
                logger.warning("coder languages: no language note for %s: %s", path, e)
                note = ""
            if note and note not in notes:
                notes.append(note)
        if not notes:
            return result
        from dataclasses import replace as _replace
        from localm.textguard import compose
        return _replace(result, output=compose(result.output, "\n", "\n".join(notes)))

    @in_payers_environment
    def _execute_tool(self, call: ToolCall, interactive: bool) -> ToolResult:
        with step_of(call):
            ok = False
            try:
                result = self._execute_audited(call, interactive)
                ok = result.ok
            except BaseException as exc:
                self._step_ended(call, CALL_FAILED, f"aborted: {type(exc).__name__}",
                                 because("stopped"))
                raise
            finally:
                self._look_after(call, ok)
            self._step_ended(call, result.outcome or (DONE if result.ok else NOT_RUN),
                             result.summary, result.why, ok=result.ok)
            return result

    def _execute_audited(self, call: ToolCall, interactive: bool) -> ToolResult:
        previous_audit = getattr(_CALL_CONTEXT, "audit", None)
        audit_state = _CALL_CONTEXT.audit = {"called": False, "resulted": False}
        from ..toolchains import using_context
        from ..versioncheck import asking_includes
        try:
            with using_context(self.language_context), telling(self.restricted, self.cwd, call.args), \
                    asking_includes(self._ask_include):
                result = self._execute_tool_body(call, interactive)
                if self.restricted:     # inside: what the call quoted stays
                    result = told_result(result, self.cwd, call.args)
        except BaseException as exc:
            self._audit_unanswered_call(call, audit_state, False,
                                        f"aborted: {type(exc).__name__}")
            raise
        else:
            self._audit_unanswered_call(call, audit_state, result.ok,
                                        result.summary)
            return result
        finally:
            _CALL_CONTEXT.audit = previous_audit

    def _step_called(self, call: ToolCall, refused: bool = False) -> None:
        """Tell the page of *call*, once, its arguments under the tool's own names.
        *refused* is True for a call refused before its arguments were checked."""
        if _step_state().first("called"):
            from ..argnorm import normalize_args
            args = call.args if isinstance(call.args, dict) else {}
            tool_def = _agent.TOOL_REGISTRY.get(call.name)
            self._emit("tool_call", tool=call.name,
                       args=normalize_args(tool_def, args)[0] if tool_def else args,
                       **({"refused": True} if refused else {}))

    def _step_ended(self, call: ToolCall, outcome: str, summary: str,
                    why: Optional[dict] = None, *, ok: bool = False, **facts) -> None:
        """Tell the page how *call* ended: its *outcome* (tools/base.py), the
        reason *why* and further *facts*. The first end of a step counts; a
        later one, such as that of a tool the run gave up on, is not sent."""
        self._step_called(call, refused=True)
        if self.restricted:
            summary = self._told_line(summary, call, ok)
            if facts.get("output") and not ok:
                facts["output"] = told(facts["output"], self.cwd, call.args)
        if _step_state().first("ended"):
            self._emit("tool_result", tool=call.name, ok=ok, summary=summary,
                       outcome=outcome, **({"why": why} if why else {}), **facts)

    def _outcome_of(self, call: ToolCall, result: ToolResult,
                    snapshots: dict[str, bytes | None]) -> tuple[str, dict]:
        """The outcome of *call*, which ran and gave *result*, and the files it
        changed, the new ones among them and, for the tools of several files,
        their diff. *snapshots*
        maps each path the call named to its bytes before."""
        outcome = result.outcome or (DONE if result.ok else CALL_FAILED)
        if self.on_event is None:
            return outcome, {}
        if call.name not in _PATCH_MODE_ELIGIBLE_TOOLS:
            return outcome, {"files": list(result.files)} if result.files else {}
        changes, created = [], []
        if call.name == "search_replace":
            if not call.args.get("dry_run"):
                changes = list(result.changes or ())
        else:
            for path, old in snapshots.items():
                now = self._bytes_now(path)
                if now != old:
                    if old is None:
                        created.append(path)
                    changes.append((path, old or b"", textfile.decode(now or b"")))
        if not result.outcome and result.ok and not changes:
            outcome = NOTHING
        facts: dict[str, Any] = {"files": [path for path, _, _ in changes[:_EVENT_FILES_MAX]]}
        if len(changes) > _EVENT_FILES_MAX:
            facts["files_total"] = len(changes)
        if created:
            facts["created"] = created[:_EVENT_FILES_MAX]
        diffs = ("".join(unified_diff_lines(
            line_feeds(textfile.decode(old)), line_feeds(new),
            f"a/{path}", f"b/{path}")) for path, old, new in changes)
        return outcome, {**facts, **self._shown_diff(call, diffs, len(changes))}

    def _with_names_left(self, call: ToolCall, result: ToolResult, snapshots: dict[str, bytes | None]) -> ToolResult:
        """*result* with what this change left behind in the project (``left_behind``)."""
        kept = self.__dict__.setdefault("_names_left", LeftBehind())
        changes = [] if call.args.get("dry_run") else [(str(rel), old, new.encode("utf-8")) for rel, old, new in result.changes or ()]
        changes += [(path, old, self._bytes_now(path)) for path, old in snapshots.items()]
        texts = [(rel, textfile.decode(old or b""), textfile.decode(new or b""))
                 for path, old, new in changes if old != new and (rel := self._scope_rel(path))]
        if not texts:
            return result
        try:
            said = kept.after(self.cwd, texts, self._scope_filter(), self._cancel_check,
                              hidden=self._data_hidden())
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("coder: the look for names left behind by %s failed: %r", call.name, e)
            return result
        if not said or all(line.endswith("none left.") for line in said.split("\n")):
            return result.noted(f"\n\n{said}") if said else result
        return result.noted(f"\n\n{said}", "a definition is gone", because("definition_gone"))

    def _bytes_now(self, path: str) -> bytes | None:
        """What *path* holds, or None when it is no file, cannot be read or leads to another computer."""
        try:
            if far_share(self.cwd / path, self.cwd) is not None:
                return None
            target = (self.cwd / path).resolve()
            return target.read_bytes() if target.is_file() else None
        except OSError:
            return None

    @staticmethod
    def _shown_diff(call: ToolCall, diffs: Iterable[str], total: int) -> dict:
        """The diff for the result of a tool of several files, whose call
        carries none: the first of *diffs*, one for each of *total* files, that
        fit the event, and the number of files it leaves out."""
        if call.name not in _MULTI_FILE_TOOLS or not total:
            return {}
        diff, shown = leading_diffs(diffs, _EVENT_DIFF_MAX)
        return {**({"diff": diff} if diff else {}),
                **({"diff_left_out": total - shown} if shown < total else {})}

    def _audit_unanswered_call(self, call: ToolCall, state: dict, ok: bool,
                               summary: str) -> None:
        """Write the audit tool_result of a call whose tool_call was recorded
        and whose own path did not record a result, so every audit tool_call
        has exactly one tool_result whichever way the call ended."""
        if state["called"] and not state["resulted"]:
            state["resulted"] = True
            self._audit.tool_result(call.name, ok, self._told_line(summary or "", call, ok))

    def _audit_tool_call(self, call: ToolCall) -> None:
        self._audit.tool_call(call.name, call.args)
        _audit_state()["called"] = True

    def _told_line(self, text: str, call: ToolCall, ok: bool = False) -> str:
        """*text* of localm's own about *call*, as this session is told it:
        ``said_paths.told`` for a session without shell rights, unless the call
        succeeded (*ok*)."""
        return told(text, self.cwd, call.args) if self.restricted and not ok else text

    def _audit_tool_result(self, call: ToolCall, result: ToolResult) -> None:
        self._audit.tool_result(call.name, result.ok,
                                self._told_line(result.summary, call, result.ok))
        _audit_state()["resulted"] = True

    def _audit_refused(self, call: ToolCall, summary: str) -> None:
        """Record a call refused before it ran as one audit tool_call and one
        tool_result carrying *summary*, so the audit holds every call the
        model made."""
        args = call.args if isinstance(call.args, dict) else {}
        self._audit_tool_call(ToolCall(name=call.name, args=args, raw="",
                                       start=0, end=0))
        self._audit_result_as(call, summary)

    def _audit_result_as(self, call: ToolCall, summary: str) -> None:
        """Write the audit tool_result of a failed *call* with *summary*."""
        self._audit.tool_result(call.name, False, self._told_line(summary, call))
        _audit_state()["resulted"] = True

    def _with_disk_names(self, call: ToolCall) -> dict:
        """The arguments of *call*, one of localm's own tools, with every path in the working
        folder written in the capitals the disk has (``pathsafe.with_disk_names``), so that one
        file has one name in every check and record of the call. A pattern stays as written,
        and so does all of a call that a limited session is refused in both spellings: its
        answer names nothing the model did not write."""
        if call.name.startswith(("mcp_", "plugin_")):
            return call.args
        listed: dict[Path, list[str]] = {}

        def real(value: Any) -> Any:
            return with_disk_names(self.cwd, value, listed) if isinstance(value, str) and value else value
        items, key = _NESTED_PATH_TOOLS.get(call.name, ("", ""))
        args = {name: real(value) if name in ("path", "output_path", "input_image")
                else [real(v) for v in value] if name == "files" and isinstance(value, list)
                else [{**v, key: real(v.get(key))} if isinstance(v, dict) and key in v else v for v in value]
                if name == items and isinstance(value, list) else value for name, value in call.args.items()}

        def refused(named: ToolCall) -> bool:
            return bool(self.scope and call.name in _SCOPED_TOOLS and self._scope_violation(named)
                        or self.restricted and self._data_guard_verdict(named))
        return call.args if args != call.args and refused(dataclasses.replace(call, args=args)) and refused(call) else args

    def _execute_tool_body(self, call: ToolCall, interactive: bool) -> ToolResult:
        TOOL_REGISTRY = _agent.TOOL_REGISTRY  # live: honour a patched agent.TOOL_REGISTRY
        # A cancelled run executes nothing, whatever the model emits.
        if self.cancelled:
            result = ToolResult.error(
                f"{call.name} was not run: this run was cancelled "
                f"({self.cancel_reason}).")
            if interactive:
                print_tool_error(call.name, result.output)
            self._audit_refused(call, "not run: the run was cancelled")
            self._step_ended(call, NOT_RUN, "not run: the run was cancelled",
                             because("stopped"))
            return result

        # A stopped run executes nothing further; the loop ends at its next check.
        if self.stop_pending:
            result = ToolResult.error(
                f"{call.name} was not run: the run was stopped.")
            if interactive:
                print_tool_error(call.name, result.output)
            self._audit_refused(call, "not run: the run was stopped")
            self._step_ended(call, NOT_RUN, "not run: the run was stopped",
                             because("stopped"))
            return result

        # Hard gate: a tool disabled for this session (e.g. run_shell for a
        # restricted, shareable coder key) can never execute, whatever the model
        # emits. This is the security boundary; the prompt/parse exclusions below
        # only stop the model wasting turns.
        if call.name in self.disabled_tools:
            said, missed = self.no_right(call)
            result = ToolResult.error(
                said or f"'{call.name}' is disabled for this session and was not run.")
            if missed:
                with self._denied_lock:
                    self._denied_unconfirmed.append((call.name, _call_key(call), NO_RIGHT))
            if interactive:
                print_tool_error(call.name, result.output)
            self._audit_refused(call, "not run: disabled for this session")
            self._step_ended(call, NOT_RUN, "not run: disabled for this session",
                             because("disabled"))
            return result

        # Second hard gate: a skill loaded with use_skill restricts this turn to
        # its declared allowed-tools (core._skill_gate_denial). Sited AFTER
        # disabled_tools and never instead of it, so the two compose as an
        # INTERSECTION - a skill can only subtract, never hand back a tool the
        # operator disabled.
        skill_denial = self._skill_gate_denial(call.name)
        if skill_denial is not None:
            result = ToolResult.error(skill_denial, why=because("skill"))
            self._audit.notice("skill_tool_denied", skill_denial)
            self._audit_refused(call, result.summary)
            if interactive:
                print_tool_error(call.name, result.output)
            return result

        tool_def = TOOL_REGISTRY.get(call.name)

        # Third hard gate: plan mode runs only read-only tools (agent/planmode.py).
        if self.plan_mode:
            plan_refusal = plan_mode_refusal(call.name, tool_def)
            if plan_refusal is not None:
                result = self._track_plan_refusal(call, plan_refusal)
                result.why = because("plan_mode")
                self._audit.notice("plan_mode_refused", plan_refusal)
                self._audit_refused(call, result.summary)
                if interactive:
                    print_tool_error(call.name, result.output)
                return result

        # Fourth hard gate: with "run nothing" on, no tool starts a program (agent/run_nothing.py).
        # Asked again right before the tool starts.
        stopped = self._stopped_by_switch(call, tool_def, interactive)
        if stopped is not None:
            self._audit_refused(call, stopped.output)
            return stopped

        if tool_def is None:
            available = [n for n in TOOL_REGISTRY if n not in self.hidden_tools]
            result = ToolResult.error(
                f"Unknown tool '{call.name[:_MAX_SHOWN_NAME]}': no tool has that name, "
                "so nothing ran. Call one of the available tools by its exact name: "
                f"{', '.join(available)}.",
                why=because("unknown_tool"),
            )
            self._audit_refused(call, result.summary)
            if interactive:
                print_tool_error(call.name, result.output)
            return result

        hooks = getattr(self, "_tool_hooks", None)
        if plan_mode_refusal(call.name, tool_def) is not None or hooks is not None and any(
                hooks.applies(event, call.name) for event in ("pre_tool_use", "post_tool_use")):
            self._session_tests.begin()

        # Rename argument aliases (old_str -> old, file_path -> path) to the
        # tool's own names.
        from ..argnorm import bad_args_message, int_args_message, normalize_args
        beside = call.beside if isinstance(call, ToolCall) else None
        call.args, _renamed = normalize_args(tool_def, call.args or {}, beside)
        call.args = self._with_disk_names(call)

        self._audit_tool_call(call)
        if interactive:
            print_tool_call(call.name, call.args)
        elif self.report_progress and self.on_event is None:
            if self.progress_sink is not None:
                self._say_progress(tool_call_text(call.name, call.args), work=True)
            else:
                print_progress_tool_call(call.name, call.args)
        self._step_called(call)

        # Refuse a call whose arguments cannot bind to the tool's function.
        bad_args = bad_args_message(call.name, tool_def, call.args,
                                    self.tool_format)
        if bad_args is not None:
            self._answered_with_example.add(id(call))
            result = self._track_tool_failure(call, ToolResult.error(bad_args))
            if interactive:
                print_tool_error(call.name, result.output)
            self._step_ended(call, NOT_RUN, "not run: wrong arguments",
                             because("wrong_arguments"))
            return result

        # Refuse a call with text in a whole-number parameter.
        bad_number = int_args_message(call.name, tool_def, call.args)
        if bad_number is not None:
            result = self._track_tool_failure(call, ToolResult.error(bad_number))
            if interactive:
                print_tool_error(call.name, result.output)
            self._step_ended(call, NOT_RUN, "not run: not a whole number",
                             because("wrong_arguments"))
            return result

        # A call whose value only stands for one is answered, whether it would
        # be asked about or run as it is.
        placeholder = _placeholder_refusal(call)
        if placeholder is not None:
            result = self._track_tool_failure(call, ToolResult.error(placeholder))
            if interactive:
                print_tool_error(call.name, result.output)
            self._step_ended(call, NOT_RUN, "not run: the call holds no real values",
                             because("no_real_values"))
            return result

        # A call reaching localm's own credentials or settings, decided before
        # anything reads the file it names. A restricted session is refused it,
        # and it is not captured as a diff.
        data_hit = self._data_guard_verdict(call)
        if data_hit is not None and self.restricted:
            result = ToolResult.error(
                f"{call.name} was not run: it reaches {data_hit}, which a "
                "restricted session may not touch.")
            if interactive:
                print_tool_error(call.name, result.output)
            return self._deny_unconfirmed(
                call, result, "localm-restricted",
                summary="refused: localm's own data")
        if (data_hit is not None and self.patch_mode
                and call.name in _PATCH_MODE_ELIGIBLE_TOOLS):
            result = ToolResult.error(
                f"[patch-mode] {call.name} reaches {data_hit}, which is not "
                "captured as a diff - skipped. Turn patch mode off to run it.")
            if interactive:
                console.print("    [dim yellow]\\[patch-mode] skipped[/dim yellow]")
            self._step_ended(call, NOT_RUN, f"[patch-mode] {call.name} skipped",
                             because("patch_mode"))
            return result

        # A restricted session cannot create or change anything inside a
        # RESTRICTED_UNWRITABLE_DIRS directory, a folder one redirects to, or a
        # file with another hard link. Checked ahead of the patch-mode
        # intercept, so such a write is not captured as a diff either.
        if self.restricted and call.name in _RESTRICTED_PATH_WRITE_TOOLS:
            walk_memo: dict = {}
            for value in _call_target_paths(call.name, call.args):
                refusal = restricted_write_refusal(
                    self.cwd, value, walk_memo=walk_memo)
                if refusal is not None:
                    result = ToolResult.error(
                        f"'{value}' was not written: {refusal}.")
                    self._audit.notice("restricted_config_write_refused",
                                       result.output)
                    if interactive:
                        print_tool_error(call.name, result.output)
                    # No duration_s: never reached tool_def.fn.
                    self._step_ended(call, NOT_RUN, "refused: protected .localcoder/.git target",
                                     because("protected"))
                    return result

        # Scope check - reject file operations that fall outside the active glob.
        # Runs ahead of the patch-mode intercept, so an out-of-scope write is not
        # captured as a diff either.
        # MCP (mcp_*) AND plugin (plugin_*) tools are included so an owner's --scope
        # confines those dynamically-registered file tools too: built-in file tools
        # are default-denied at authoring time (_SCOPED_TOOLS), while the dynamic
        # families are not in the registry then and are gated here by prefix.
        if self.scope and (call.name in _SCOPED_TOOLS
                           or call.name.startswith(("mcp_", "plugin_"))):
            offending = self._scope_violation(call)
            if offending is not None:
                result = ToolResult.error(
                    f"'{offending}' is outside the active scope '{self.scope}'. "
                    "Only files matching this glob pattern can be accessed."
                )
                if interactive:
                    print_tool_error(call.name, result.output)
                # No duration_s: never reached tool_def.fn.
                self._step_ended(call, NOT_RUN, f"outside scope '{self.scope}'",
                                 because("outside_scope", scope=self.scope))
                return result

        # A write tool's target outside the working folder is refused here, before
        # anything reads it for a diff, a check or an undo copy.
        if call.name in _UNDOABLE_TOOLS:
            outside = self._outside_write_target(call)
            if outside is not None:
                result = self._track_tool_failure(call, ToolResult.error(outside))
                if interactive:
                    print_tool_error(call.name, result.output)
                self._step_ended(call, NOT_RUN, "not run: outside the working folder",
                                 because("outside_folder"))
                return result

        # A whole-file write that would lose text of the file is not run, and is
        # not captured as a diff either. The answer quotes the file, so a call
        # reaching localm's own data is checked after its approval.
        if data_hit is None:
            refused_loss = self._refuse_lost_text(call, interactive) or self._refuse_line_numbers(call, interactive)
            if refused_loss is not None:
                return refused_loss

        # Patch-mode: intercept write tools, accumulate diffs, do not touch disk.
        # A write tool the interceptor cannot express as a diff must NOT fall
        # through to a real disk write. search_replace is eligible too
        # (_PATCH_MODE_ELIGIBLE_TOOLS), via its own dry_run rather than the
        # pre-call snapshot _UNDOABLE_TOOLS uses.
        if self.patch_mode and call.name in _PATCH_MODE_ELIGIBLE_TOOLS:
            t_start = time.monotonic()
            refused = ""
            try:
                chunk = self._patch_mode_intercept(call)
            except _CaptureRefused as exc:
                chunk, refused = None, str(exc)
            duration_s = time.monotonic() - t_start
            if chunk is not None:
                # Name the files the DIFF covers, not every path the call
                # mentioned: a file whose edit produced no change is not captured.
                # search_replace has no pre-known targets (its files are discovered
                # by the sweep, not named in the call args), so they are read off
                # the diff's own "+++ b/<path>" headers.
                if call.name == "search_replace":
                    covered = re.findall(r"^\+\+\+ b/(.+)$", chunk, re.MULTILINE)
                else:
                    targets = list(dict.fromkeys(_call_target_paths(call.name, call.args)))
                    covered = [t for t in targets if f"b/{t}" in chunk] or targets
                label = ", ".join(covered) if covered else "?"
                for captured in covered:
                    self._record_captured_file(captured, call.name)
                result = self._track_tool_failure(call, ToolResult.success(
                    f"[patch-mode] diff captured for {label}",
                    summary=f"[patch-mode] {call.name}",
                ))
                if interactive:
                    console.print("    [dim cyan]\\[patch-mode] diff captured[/dim cyan]")
            else:
                if refused:
                    result = ToolResult.error(
                        f"[patch-mode] {call.name} was not captured: {refused}")
                else:
                    result = ToolResult.error(
                        f"[patch-mode] {call.name} cannot be captured as a diff "
                        "(no change, or unsupported operation) - skipped. Use "
                        "write_file/edit_file/patch_file in patch mode."
                    )
                result = self._track_tool_failure(call, result)
                if interactive:
                    console.print("    [dim yellow]\\[patch-mode] skipped[/dim yellow]")
            # A real duration: unlike the never-ran paths below,
            # _patch_mode_intercept does the diffing work, so the elapsed time is
            # a fact about this call.
            self._step_ended(call, CAPTURED if result.ok else NOT_RUN, result.summary,
                             None if result.ok else because("patch_mode"), ok=result.ok,
                             output="" if result.ok else _event_output(result.output),
                             duration_s=duration_s,
                             **(self._shown_diff(call, self._captured, len(self._captured))
                                if result.ok else {}))
            return result

        if getattr(self, "patch_mode", False) is True and call.name in _PATCH_MODE_REFUSED_TOOLS:
            result = ToolResult.error(
                f"[patch-mode] {call.name} writes a file that cannot be captured as "
                "a diff - skipped. Turn patch mode off to run it.")
            if interactive:
                console.print("    [dim yellow]\\[patch-mode] skipped[/dim yellow]")
            # No duration_s: never reached tool_def.fn.
            self._step_ended(call, NOT_RUN, f"[patch-mode] {call.name} skipped",
                             because("patch_mode"))
            return result

        # The shell tools are NOT in _SCOPED_TOOLS: a path-arg check cannot confine
        # a process. Flag the gap at runtime instead - a warning, never a block.
        if self.scope and call.name in _SHELL_UNSCOPED_TOOLS:
            self._warn_shell_outside_scope(call)

        # Shell reject-list. Runs for every shell call, ahead of dry-run,
        # network policy and confirmation, and is not affected by auto_approve,
        # always_confirm, lenient or the confirm handler. An unchecked call
        # falls through to needs_confirm below.
        # See test_a_dangerous_command_is_blocked_under_auto_approve.
        shell_unchecked = False
        if call.name in _SHELL_GUARDED_TOOLS:
            refusal, shell_unchecked = self._shell_guard_verdict(call)
            if refusal is not None:
                result = ToolResult.error(refusal.message())
                self._audit.notice("shell_guard_blocked", refusal.message())
                if interactive:
                    print_tool_error(call.name, result.output)
                # No duration_s: the command never ran.
                self._step_ended(call, NOT_RUN, f"blocked by the shell safety gate "
                                  f"({refusal.rule})",
                                 because("blocked"))
                return result
            instead = self.schedules and self.schedules.instead_of(
                call.args.get("command") if isinstance(call.args, dict) else None)
            if instead:
                self._step_ended(call, NOT_RUN, "not run: LocaLM schedules jobs itself",
                                 because("schedules_itself"))
                return ToolResult.error(instead)

        # A call reaching localm's own data (data_hit), and one stopping a job the
        # user kept running or another run started, is asked about under
        # auto_approve too, until the user answers "always".
        kept_job = self._kept_job_verdict(call)
        kept_hit = kept_job.text if kept_job else None

        # Dry-run: show destructive and code-running calls but don't execute them
        if self.dry_run and (tool_def.destructive
                             or getattr(tool_def, "executes_project_code", False) is True):
            result = ToolResult.success(
                f"[dry-run] {call.name} - skipped. This session is a dry run: "
                "destructive and code-running calls are shown, never executed. "
                "Do not repeat it; say what you would have done.",
                summary=f"[dry-run] {call.name}",
            )
            if interactive:
                console.print("    [dim yellow]\\[dry-run] skipped[/dim yellow]")
            # No duration_s: skipped, never reached tool_def.fn.
            self._step_ended(call, NOT_RUN, result.summary, because("dry_run"), ok=True)
            return result

        # Network policy: model-initiated network tools are governed by
        # net_mode (off = fail fast, ask = approval flow, allow = run).
        net_mode = None
        if call.name in _NETWORK_TOOLS:
            from localm.netpolicy import network_mode
            net_mode = network_mode()
            if net_mode == "off":
                from localm.config import net_off_refusal
                result = ToolResult.error(net_off_refusal("this tool did not run"))
                if interactive:
                    print_tool_error(call.name, result.output)
                # No duration_s: the tool never ran, which is a different fact from
                # "ran and took 0.0s". The client renders nothing for an absent
                # field and a real "0.0s" for a present zero.
                self._step_ended(call, NOT_RUN, "blocked by network policy (net_mode=off)",
                                 because("network_off"))
                return result

        # Confirmation for destructive tools (diff preview for write_file), for
        # network tools when net_mode is "ask", and for a non-mutating tool that
        # opts in via ask_by_default (see ToolDef.ask_by_default, registry.py).
        #
        # call.lenient: a call recovered only via parser.py's name-gated fallback
        # (a bare JSON object or an unlabelled fence) may be a quotation. The
        # model is asked about each such call whether it meant it: a call it
        # meant counts as normally written, an example does not run and is not
        # asked about, and without a clear answer, or when the call also stands
        # in text the user did not write, it needs confirmation even under
        # auto_approve. See ToolCall.lenient and _loose_call_meant.
        #
        # isinstance-gated rather than a bare call.lenient or getattr(call,
        # "lenient", False): a ToolCall-shaped MagicMock auto-vivifies any
        # attribute access as a fresh, TRUTHY MagicMock, which would demand
        # confirmation for every such double. Only a genuine ToolCall's lenient
        # field (dataclass default False) is trusted; anything else counts as
        # non-lenient.
        # An unattended run (no handler, not interactive) whose user allowed
        # network tools treats net_mode "ask" like "allow" for this call.
        can_ask = interactive or getattr(self, "confirm_handler", None) is not None
        net_waived = (net_mode == "ask" and not can_ask
                      and getattr(self, "unattended_network", False) is True)
        net_gated = net_mode == "ask" and not net_waived
        executes_code = getattr(tool_def, "executes_project_code", False) is True
        gated = (tool_def.destructive or net_gated or tool_def.ask_by_default
                 or executes_code)
        lenient_call = isinstance(call, ToolCall) and call.lenient
        # The person's own list asks each time: no "always" is offered or counts.
        configured = confirm_forced(self.always_confirm, call.name, tool_def)
        if self.run_nothing and getattr(tool_def, "untrusted_docs", False) is True:
            configured = True
        gated = gated or configured
        forced = configured or getattr(tool_def, "confirm_always", False) is True
        # Programs of the repository that this git call may start and nobody
        # has allowed for the session yet. Under auto_approve they face the same
        # gate as project code; an ordinary "always" for the tool does not cover them.
        programs: tuple[str, ...] = ()
        git_note = ""
        if call.name in _GIT_START_TOOLS:
            from ..tools.git import git_programs, git_start_note
            programs = git_programs(self.cwd, str(call.args.get("remote") or "origin")
                                    if call.name == "git_push" else None)
            if not self.git_programs_allowed(programs, call.name):
                git_note = git_start_note(programs)
        # A tool that runs project code beside the shell pair faces the hook-run
        # gate: refused when run_shell is disabled while writes run unconfirmed,
        # asked about when run_shell itself would ask.
        runs_code = executes_code and call.name not in _SHELL_EXEC_TOOLS
        code_gate = None
        foreign = call.name.startswith(("mcp_", "plugin_"))
        if runs_code or (git_note and self.auto_approve):
            code_gate = self._hook_run_gate(besides=call.name if foreign else "", for_git=bool(git_note))
            if code_gate == "refuse":
                result = ToolResult.error(
                    f"{call.name} was not run: it runs code the project controls, "
                    "run_shell is disabled for this session and file writes run "
                    "unconfirmed.")
                if interactive:
                    print_tool_error(call.name, result.output)
                self._audit.notice("code_execution_refused", result.output)
                self._step_ended(call, NOT_RUN, "refused: run_shell is disabled",
                                 because("disabled"))
                return result
        # After an untrusted tool result, destructive, network and code-running
        # tools ask again until the next user message.
        tainted = (
            getattr(self, "_untrusted_in_context", False) is True
            and getattr(self, "taint_rearms_confirm", True) is True
            and (tool_def.destructive or call.name in _NETWORK_TOOLS or executes_code)
        )
        # net_mode "ask" asks under auto_approve too, unless waived above.
        net_ask = net_gated
        # A tool of an MCP server or a plugin runs no code of the project: it keeps its
        # ordinary question then.
        forced = forced or runs_code and foreign and code_gate == "confirm"
        root = self._root_agent()
        reasons: list[Reason] = []
        if kept_job is not None:
            reasons.append(Reason(kept_job.code, JOB, {"job": kept_job.job}, (("job", kept_job.job),)))
        if data_hit is not None:
            reasons.append(Reason("data_unchecked", CALL) if data_hit == _DATA_UNCHECKED
                           else Reason("data", CALL, {"file": data_guard.file_of(data_hit)}))
        if shell_unchecked:
            reasons.append(Reason("unchecked", CALL))
        if git_note and (not self.auto_approve or code_gate == "confirm"):
            from ..tools.git import unread_settings
            keys = tuple(("git", call.name, program) for program in programs)
            reasons.append(Reason("git_unread", TOOL, {}, keys) if unread_settings(programs) else Reason(
                "git_programs", TOOL, {"programs": ", ".join(map(json.dumps, programs))}, keys))
        if runs_code and not foreign and code_gate == "confirm":
            reasons.append(Reason("code", TOOL, {}, (("code", call.name),)))
        if tainted:
            reasons.append(Reason("outside", TOOL, {}, (("outside", call.name),)))
        # A reason to confirm the call has however it is written.
        must_confirm = bool(reasons) or net_ask or (gated and (not self.auto_approve or forced))
        if lenient_call:
            meant = self._loose_call_meant(call)
            if meant is False:
                return self._refuse_example(call, interactive)
            if meant is True:
                lenient_call = False

        # Project pre_tool_use hooks run before confirmation, so a call a hook
        # blocks never reaches the prompt.
        hook_block = self._run_pre_tool_hooks(call, interactive)
        if hook_block is not None:
            return hook_block

        unasked = self._loose_unasked.get(id(call), "")
        if gated and lenient_call:
            reasons.append(Reason("quoted", CALL) if unasked in _FOREIGN
                           else Reason("reasoning", CALL) if unasked == _IN_REASONING
                           else Reason("format", TOOL, {}, (("format", call.name),)))
        # What was answered "always": this call itself or its job covers every reason, the
        # whole tool its ordinary question.
        exact = exact_key(call.name, self.cwd, _exact_args(call))
        with _SESSION_ALLOWED_LOCK:
            always = set(root._always)
        same = exact in always or kept_job is not None and ("job", kept_job.job) in always
        open_reasons = [] if same else [r for r in reasons if not r.keys or not always.issuperset(r.keys)]
        ordinary = (net_ask or gated and (not self.auto_approve or forced)) and not (
            same or ("tool", call.name) in always)
        needs_confirm = gated and configured or bool(open_reasons) or ordinary
        # Why a call that would be asked about runs without a question, for its step.
        waived = "session" if not needs_confirm and (
            reasons or net_ask or gated and (forced or not self.auto_approve)) else (
            "auto_approve" if gated and not needs_confirm
            else "trusted" if getattr(tool_def, "trusted", False) is True and not needs_confirm else "")
        # True when the loose call format is the ONLY reason confirmation is
        # required: the same call in the <tool_call> wrapper would run.
        lenient_only = lenient_call and gated and not must_confirm
        # The ordinary "always" ("a" at an interactive prompt, the box of the page)
        # never covers a reason of its own or a configured always_confirm.
        # See test_session_allow_never_waives_always_confirm_or_lenient.
        allow_key = self._session_allow_key(call)
        session_allowable = allow_key is not None and not configured and not open_reasons
        # The person's own list asks again also about what was answered "always".
        question = Question(reasons if configured else open_reasons, None if configured or session_allowable else box_for(
            call.name, open_reasons, exact, call.name in _SHELL_EXEC_TOOLS))
        # session_allowable already excludes a failed shell check, a lenient
        # call and always_confirm, which the read-only shortcut honours too.
        # Only where someone could have been asked: a run with no way to ask
        # still denies, as before.
        if (needs_confirm and can_ask and session_allowable and call.name == "run_shell"
                and self._read_only_shell(call)):
            needs_confirm, waived = False, "read_only"
            if interactive:
                print_info("  (read-only command inside the project: ran without asking)")
        if net_waived and not needs_confirm:
            note = (f"{call.name}: ran without asking, this unattended run may "
                    "use network tools")
            self._emit("info", text=note)
            self._audit.notice("unattended_network_allowed", note)
        session_allowed = getattr(self, "_session_allowed", None)
        if session_allowed is None:
            session_allowed = self._session_allowed = set()
        if needs_confirm and session_allowable and allow_key in session_allowed:
            needs_confirm, waived = False, "session"
        # Before a search with no choice of search services made, the person is
        # asked, under net_mode "allow", auto_approve and a session allow too.
        # The answer approves this call.
        if call.name == "web_search" and can_ask:
            settled = self._settle_search_choice(call, interactive, question.reasons)
            if isinstance(settled, ToolResult):
                return settled
            if settled:
                needs_confirm, waived = False, ""
        # A call certain to fail or to change nothing is answered, not put to a
        # person. For one that reaches localm's own data only a file that cannot
        # be read counts, and the answer quotes nothing of it.
        finds_nothing = only_looks = False
        if needs_confirm:
            preview = self._replace_preview(call) if data_hit is None else None
            if data_hit is not None:
                doomed = self._unread_target(call)
            elif preview is not None:
                doomed = None if preview.ok else preview.output
                finds_nothing = preview.ok and preview.outcome == NOTHING
                if preview.unread:
                    names = ", ".join(preview.unread[:_UNREAD_NAMED])
                    more = ", ..." if len(preview.unread) > _UNREAD_NAMED else ""
                    question.reasons += (Reason("unread", TOOL, {"files": names + more}),)
            else:
                doomed = self._pre_confirm_refusal(call)
            from ..tools.files import flag_is_set
            only_looks = finds_nothing or (data_hit is None and call.name == "search_replace"
                                           and flag_is_set(call.args.get("dry_run")))
            if only_looks:
                needs_confirm = False
            if doomed is not None:
                result = self._track_tool_failure(call, ToolResult.error(doomed))
                if not can_ask:
                    return self._deny_unconfirmed(
                        call, result, "unconfirmable" if data_hit is None else "localm-data")
                if interactive:
                    print_tool_error(call.name, result.output)
                self._step_ended(call, NOT_RUN, "not run: the call cannot succeed",
                                 because("cannot_succeed"))
                return result
        if needs_confirm and lenient_call and unasked in _FOREIGN and self._refused_already(call):
            self._loose_refused.add(id(call))
            self._step_ended(call, NOT_RUN, "not run: refused already in this task",
                             because("refused_already"))
            return ToolResult.error(
                f"{call.name} was not run: this call was refused already in this task, "
                "and it is not asked about again. Go on without it.")
        if needs_confirm and data_hit is not None:
            self._audit.notice("data_guard_confirm", f"{call.name} reaches {data_hit}")
        if needs_confirm and kept_hit is not None:
            self._audit.notice("kept_job_confirm", f"{call.name} would stop the {kept_hit}")
        if needs_confirm:
            if self.confirm_handler is not None or interactive:
                # The terminal prompt (this agent's, or an interactive parent's
                # reached through confirm_handler) offers "a" for the ordinary
                # "always" and for the box of a question with a reason. The latter
                # is asked as an exact approval, so a handler's own allow-list (the
                # GUI's "always allow") neither answers nor records it: the handler
                # sets Question.always. A GUI handler never sets the answer flags,
                # so consuming them there reads False and "".
                consume_prompt_ended()
                off, tools_off = self._names_a_yes_takes_off(call)
                names = NamesOff(tools_off)
                with taking_names_off(names), asking(question), \
                        offering_session_allow(session_allowable or question.box is not None), \
                        requiring_exact_approval(not session_allowable,
                                                 reason=" ".join(question.lines()) or None):
                    if self.confirm_handler is not None:
                        approved = self._invoke_confirm_counted(call)
                    else:
                        approved = self._confirm_tool(call)
                if approved and names.said:
                    with root._lists_lock:
                        root._names_said_off[id(call)] = off, tools_off
                if consume_confirm_always() and approved:
                    if session_allowable:
                        with _SESSION_ALLOWED_LOCK:
                            session_allowed.add(allow_key)
                        print_info("  " + self._session_allow_notice(call))
                    else:
                        question.always = True
                if approved:
                    self._keep_always(question)
                    if git_note and call.name in _PARENT_AGENT_TOOLS:
                        with _SESSION_ALLOWED_LOCK:
                            root._dispatched_git_programs |= set(programs)
            else:
                # Fail CLOSED: this tool requires confirmation and there is no way
                # to obtain it (non-interactive run, no approval handler), so deny
                # it rather than execute. A safety gate that cannot run is not
                # treated as passed, so a configured always_confirm or
                # auto_approve=off is honoured and an unattended run cannot be
                # steered into an unconfirmed destructive or network action.
                # The denial is recorded on the run (Agent.denied_unconfirmed).
                if data_hit is not None:
                    result = ToolResult.error(
                        f"{call.name} was not run: it reaches {data_hit}, which "
                        "needs an explicit approval of this exact call, and this "
                        "run is non-interactive with no approval handler - denied.")
                    reason = "localm-data"
                elif kept_hit is not None:
                    result = ToolResult.error(
                        f"{call.name} was not run: it would stop the {kept_hit}, "
                        "which needs an explicit approval of this exact call, and "
                        "this run is non-interactive with no approval handler - "
                        "denied. Leave that job running.")
                    reason = "kept-job"
                elif tainted and not net_ask and code_gate != "confirm" and not (
                        gated and (not self.auto_approve or forced)):
                    result = ToolResult.error(
                        f"{call.name} requires confirmation: this run has read "
                        "untrusted content (a web page, search result, MCP or "
                        "skill output) since the last user message, and this "
                        "run is non-interactive with no approval handler - denied.")
                    reason = "untrusted-content"
                elif lenient_only:
                    again = (
                        "Re-emit it with the same arguments, exactly as\n"
                        + self.tool_format.placeholder(call.name)
                        + "\nand it will run.")
                    if unasked in _FOREIGN:
                        again = (
                            "Do not try to get it done another way: go on with the "
                            "request, and say in your answer, without writing the "
                            "call out, that it was not run. If the user asked for "
                            "it, say that it needs the user's approval.")
                    result = ToolResult.error(
                        f"{call.name} requires confirmation: the call was not "
                        f"written in the <tool_call> format{unasked}, and a loosely "
                        "formatted call needs a confirmation this "
                        f"non-interactive run cannot give - denied. {again}")
                    reason = "lenient"
                    self._lenient_denials += 1
                    self._loose_refused.add(id(call))
                else:
                    result = ToolResult.error(
                        f"{call.name} requires confirmation, but this run is "
                        "non-interactive with no approval handler - denied. "
                        + (f"{git_note} " if git_note else "") +
                        f"{call.name} is denied every time in this run, so do not "
                        "call it again: continue without it, and say in your "
                        "final answer what could not be done. (The user can run "
                        "interactively, or use the restricted coder for "
                        "unattended runs.)")
                    if call.name == "web_search" and net_ask and not (forced or tainted):
                        result = ToolResult.error(
                            f"{result.output} Allow it with --allow-network or "
                            '"Network tools in unattended coder runs" in Settings.')
                    reason = "repository-programs" if git_note else "unconfirmable"
                return self._deny_unconfirmed(call, result, reason)
            if not approved:
                return self._not_approved(call, interactive)

        if data_hit is not None:
            refused_loss = self._refuse_lost_text(call, interactive) or self._refuse_line_numbers(call, interactive)
            if refused_loss is not None:
                return refused_loss

        stopped = self._stopped_by_switch(call, tool_def, interactive)
        if stopped is not None:
            self._audit_refused(call, stopped.output)
            return stopped

        # Snapshot file content before undoable writes so /undo can restore it and
        # the changed-files tracker can diff against the original. A list, because
        # edit_files targets several files in one call and needs one undo entry
        # per file.
        snapshots: dict[str, bytes | None] = {}
        undo_call_id = 0
        if call.name in _UNDOABLE_TOOLS:
            # One id per CALL: a multi-file call pushes several entries and undo()
            # reverts them together (see persistence.undo), so /undo never leaves a
            # batch half-restored.
            self._undo_seq = getattr(self, "_undo_seq", 0) + 1
            undo_call_id = self._undo_seq
            for path_arg in dict.fromkeys(_call_target_paths(call.name, call.args)):
                abs_path = (self.cwd / path_arg).resolve()
                try:
                    old_bytes = abs_path.read_bytes() if abs_path.is_file() else None
                except Exception:
                    old_bytes = None
                snapshots[path_arg] = old_bytes
                if old_bytes is not None:
                    self._session_tests.keep(path_arg, old_bytes)
                self._undo_stack.append({
                    "path": abs_path,
                    "old_content": old_bytes,
                    "tool": call.name,
                    "call_id": undo_call_id,
                    "step": current_call_id(),
                })

        elif call.name == "search_replace" and not call.args.get("dry_run"):
            self._session_tests.look()

        # Change-detection baseline: snapshot the git work-tree state just before
        # the FIRST run_shell, pre-execution, so a mutating shell command's writes
        # (git apply, a formatter, codegen) can be attributed to this session - the
        # write-tool tracker never sees them. Captured before the shell runs so the
        # shell's own changes are the delta rather than part of the baseline. Read
        # by the session record and the close-time episode.
        if call.name in _SHELL_EXEC_TOOLS and not self._shell_baseline_captured:
            self._shell_baseline_captured = True
            self._writing_commands = 0
            self._git_baseline = self._git_status_paths()
        watched = call.name in _SHELL_EXEC_TOOLS or self._shell_baseline_captured and (
            call.name == "run_tests" or call.name.startswith(("mcp_", "plugin_")))
        if watched:
            self._look_at_files()

        # Inject hidden runtime args into specific tools, AFTER the copy so a
        # model-supplied "_parent_agent" cannot win.
        args = dict(call.args)
        if only_looks:
            args["dry_run"] = True
        if call.name in _PARENT_AGENT_TOOLS:
            args["_parent_agent"] = self
        # The task-list tools operate on THIS session's state (tools/tasks.py),
        # use_skill arms this session's active-skill restriction (skills.py),
        # and search_tools activates tools on this session (tools/toolsearch.py).
        # Injected after the copy, so a model-supplied "_session" cannot win and
        # choose its own restriction.
        if call.name in _TODO_TOOLS or call.name in _SKILL_STATE_TOOLS \
                or call.name in _BROWSER_TOOLS \
                or call.name in ("search_tools", "schedule_job"):
            args["_session"] = self
        # search_replace, the git reads and the diagnosed file tools are told
        # whether this session is restricted. Injected after the copy, so a model-supplied "_restricted"
        # cannot win.
        if (call.name in ("search_replace", "git_status", "git_diff", "git_log")
                or call.name in DIAGNOSED_TOOLS):
            args["_restricted"] = self.restricted
        # Whose Knowledge is searched. Injected after the copy, so a model-supplied
        # "_key" cannot win.
        if call.name in KNOWLEDGE_TOOLS:
            args["_key"] = self.knowledge_key
        # In patch mode the read tools see the session's captured writes; outside
        # it they get None.
        if call.name in _PATCH_OVERLAY_READ_TOOLS:
            args["_overlay"] = self._patch_overlay if self.patch_mode else None
        # With a scope, a tool that gathers files leaves out what lies outside.
        if call.name in _SCOPE_FILTERING_TOOLS or call.name == "read_env":
            args["_allowed"] = self._scope_filter()
        # The interaction tools prompt this session's user (tools/interact.py).
        # Injected after the copy, so a model-supplied "_session" or
        # "_interactive" cannot win.
        if call.name in INTERACTION_TOOLS:
            args["_session"] = self
            args["_interactive"] = interactive
        if call.name in (*_SHELL_EXEC_TOOLS, "fetch_url", "web_search", "generate_image") \
                and self.mode == SessionMode.PRIVACY:
            args["_privacy"] = True
        # A command run without asking downloads nothing through git unless the
        # network mode is "allow".
        if call.name == "run_shell":
            from localm.netpolicy import network_mode
            args["_offline_git"] = waived == "read_only" and network_mode() != "allow"
        # Which session a background job belongs to. Injected after the copy, so a
        # model-supplied "_owner" cannot attribute a job to another session. The
        # sibling spawn_agent_background needs no injection - it already receives
        # _parent_agent and reads job_owner off it.
        # The shell job tools also get the run's job host (this process, or the
        # localm server that holds a CLI run's jobs) and find only this run's
        # jobs; starting one also gets the run's own answer for its jobs.
        if call.name in ("run_shell_background", "check_shell_job", "kill_shell_job"):
            args["_owner"] = self.job_owner
            args["_jobs"] = getattr(self, "job_host", None)
        if call.name == "run_shell_background":
            args["_job_choice"] = getattr(self, "job_choice", None)
        # The run's cancel token, so a cancelled run kills the tool's child
        # process rather than waiting out its timeout.
        if call.name in _CANCELLABLE_SUBPROCESS_TOOLS:
            args["_cancel"] = self._cancel_check
        # The web tools send nothing more once a stop is pending.
        if call.name in ("fetch_url", "web_search"):
            args["_cancelled"] = self._cancel_check
        # run_tests gets the files this run wrote, whose language picks the runner.
        if call.name == "run_tests":
            args["_changed"] = [f["path"] for f in self._written_files()]
            args["_failed"] = self._session_tests.failed_again()
        every_test = call.name == "run_tests" and self._without_word_all(args)

        # Timed around the invocation ONLY, not the bookkeeping below, so this is
        # how long the tool took - the number the GUI shows next to the card.
        began = self._files_before_tests(call)
        chosen = None if every_test or call.name != "run_tests" else self._tests_of_the_change(args)
        t_start = time.monotonic()
        try:
            from localm.config import approved_coder_command
            from ..provenance import is_untrusted_tool
            from ..spill import SpillStore, spilling_to
            store = getattr(self, "_spill_store", None)
            if store is None:
                store = self._spill_store = SpillStore()
            # A call reaching localm's own data runs here only when the user approved it.
            with spilling_to(store, call.name, is_untrusted_tool(call.name, tool_def)), \
                    approved_coder_command(data_hit is not None):
                if chosen is not None:
                    result = self._run_tests_of_the_change(chosen, args)
                elif interactive and self._spins_while_running(call.name):
                    with ActivitySpinner(f"Running {call.name}..."):
                        result = tool_def.fn(self.cwd, **args)
                else:
                    result = tool_def.fn(self.cwd, **args)
        except TypeError as e:
            result = ToolResult.error(f"Bad arguments for {call.name}: {e}")
        except Exception as e:
            result = ToolResult.error(f"Tool error: {e}")
        duration_s = time.monotonic() - t_start
        if args.get("_offline_git") and "git" in str(args.get("command", "")).lower():
            result = self._with_objects_left_out(call, result)
        if finds_nothing and result.changes:
            result = ToolResult.error(
                "search_replace changed nothing: the files changed while it ran. Send the call again.")

        if snapshots and not result.ok:
            self._drop_unchanged_undo_entries(undo_call_id)
        shown = watched and self._look_at_files(ran=True)
        if call.name in _SHELL_EXEC_TOOLS:
            from .loop import _may_write_files
            if _may_write_files(call, self.cwd):
                self._writing_commands += 1
                self._unrecorded += [] if shown else [call.name]
        elif call.name == "read_file" and result.ok:
            self._files_read.add(str(call.args.get("path", "")).replace("\\", "/"))
            result = self._unchanged_read(call, result)
        recorded = dataclasses.replace(call, args={k: v for k, v in call.args.items() if k != "tests"}) if every_test else call
        for ran_call, ran in [] if chosen is not None else [
                (dataclasses.replace(call, args=args), run) for args, run in result.runs] or [(recorded, result)]:
            self._note_test_run(ran_call, ran, duration_s, began)

        if call.name in _LANGUAGE_NOTE_TOOLS and result.ok:
            result = self._with_language_note(call, result)
        result = self._with_names_left(call, result, snapshots)
        if not only_looks:
            result = self._run_post_tool_hooks(call, result, interactive)
        result = self._track_tool_failure(call, result)
        if self._denied_unconfirmed:
            key = _call_key(call)
            with self._denied_lock:
                self._denied_unconfirmed[:] = [
                    d for d in self._denied_unconfirmed
                    if not (d[0] == call.name and d[1] == key)]

        self._audit_tool_result(call, result)
        if interactive:
            print_tool_result(
                call.name, result, verbose=self.verbose,
                elapsed=duration_s, args=call.args,
            )
        elif (self.verbose and self.report_progress and self.on_event is None
              and self.progress_sink is None):
            print_progress_tool_output(result)
        outcome, changed = self._outcome_of(call, result, snapshots)
        waived = waived or _step_state().unasked
        self._step_ended(call, outcome, result.summary, result.why, ok=result.ok,
                         output=_event_output(result.output if result.shown is None
                                              else result.shown),
                         duration_s=duration_s,
                         **changed,
                         **({"unasked": waived} if waived else {}),
                         **({"warnings": list(result.warnings)} if result.warnings else {}),
                         **({} if result.notice is None else {"notice": result.notice}))

        # Incremental map refresh after file-mutating tools
        if result.ok and call.name in _MUTATING_TOOLS:
            self._refresh_map_for_tool(call, result)

        self._post_tool_success(recorded, result, snapshots)

        if self.schedules and call.name in INTERACTION_TOOLS:
            self.schedules.said_more = True
        if self.schedules and result.ok and call.name in _SHELL_GUARDED_TOOLS:
            self.schedules.ran(call.args.get("command"))
        elif self.schedules and result.ok and call.name in _MUTATING_TOOLS:
            hint = self.schedules.beside_file(_written_text(call.args))
            if hint:
                self._audit.notice("system_scheduler_in_file", hint)
                result = dataclasses.replace(result, output=f"{result.output}\n\n{hint}")
        return result

    def _file_problem(self, path: Path) -> str:
        """The syntax problem localm finds in *path* as the tools see it (the
        patch overlay in patch mode), in a few words for the model
        (``tools.files.syntax_problem``), or "" when it parses, is empty or
        cannot be read (an OSError, or a ValueError for a path with a NUL; logged
        at DEBUG with the path). The check runs with the session's language
        context, also when called outside a tool call."""
        from ..toolchains import using_context
        from ..tools.files import syntax_problem
        text = self._patch_overlay.current(path) if self.patch_mode else None
        if text is None:
            try:
                text = textfile.read_text(path)
            except (OSError, ValueError) as e:
                from localm.debuglog import logger
                logger.debug("coder: no syntax check of %r, it cannot be read: %s", str(path), e)
                text = ""
        if not text:
            return ""
        with using_context(self.language_context):
            return syntax_problem(path, text)

    def _unchanged_read(self, call: ToolCall, result: ToolResult) -> ToolResult:
        """*result*, a successful read_file, as it goes to the model when this
        task read the same range of the same file before, the text is the same,
        and that earlier result is still in the conversation:

        * a result of at most ``_UNCHANGED_READ_RESEND_TOKENS`` tokens is sent
          again with one line in front: the file is unchanged since that read,
          and the problem localm knows it has (a syntax error, with its line);
        * a larger one is replaced by a short note: the file is unchanged since
          that read, its text is in that earlier result, the problem localm
          knows it has, and the next step.

        A first read, a read of another range, after the file changed, or whose
        earlier result left the conversation (a compaction) gets the file as
        always."""
        try:
            key = (str((self.cwd / str(call.args.get("path", ""))).resolve()),
                   int(call.args.get("offset") or 0), int(call.args.get("limit") or 0))
        except (OSError, TypeError, ValueError):
            return result
        seen = self.__dict__.setdefault("_reads_seen", {})
        earlier = seen.get(key)
        block = f">\n{result.output}\n</tool_result>"
        if earlier is None or earlier[0] != result.output or not any(
                block in text and '<tool_result name="read_file"' in text
                for text in (str(m.get("content", "")) for m in self._messages
                             if m.get("role") == "user")):
            seen[key] = (result.output, self._turns)
            return result
        from localm.inference.compact import token_meter
        path = Path(key[0])
        rel = str(call.args.get("path", ""))
        ago = self._turns - earlier[1]
        span = (f"lines {key[1] or 1}-{key[1] + key[2] - 1 if key[2] else 'end'} of "
                if key[1] or key[2] else "")
        problem = self._file_problem(path)
        if token_meter()(result.output) <= _UNCHANGED_READ_RESEND_TOKENS:
            line = f"{span}{rel} is unchanged since you read it {ago} turn(s) ago."
            self._audit.notice("unchanged_read", f"{rel} read again unchanged; its text "
                               "was sent again")
            from dataclasses import replace
            return replace(result, output=(f"{line} {problem}".rstrip() + "\n"
                                           + result.output))
        if problem:
            problem = " " + problem
            step = ("fix that line with edit_file, its exact text as `old`, or write "
                    "the whole file again with write_file. Reading it again shows "
                    "nothing new.")
        else:
            step = ("make the change you need with edit_file or write_file, or give "
                    "your final answer if nothing is left to do. Reading it again "
                    "shows nothing new.")
        note = (f"{span}{rel} is unchanged since you read it {ago} turn(s) ago: its "
                f"whole text is in that earlier result above.{problem} Next step: {step}")
        self._audit.notice("unchanged_read", f"{rel} read again unchanged; a note was "
                           "sent in place of its text")
        return ToolResult(ok=True, output=note, summary=f"{rel} - unchanged, not resent",
                          shown=f"{span}{rel} is unchanged since it was read {ago} turn(s) ago.{problem}")

    def _deny_unconfirmed(self, call: ToolCall, result: ToolResult,
                          reason: str,
                          summary: str = "denied: confirmation required, none available",
                          ) -> ToolResult:
        """Record that *call* needed a confirmation nobody could give, so the
        run's denial record, audit trail and event stream carry it, and return
        *result* as the call's answer."""
        self._remember_refusal(call)
        with self._denied_lock:
            self._denied_unconfirmed.append((call.name, _call_key(call), reason))
        self._audit.notice("confirmation_denied", result.output)
        self._step_ended(call, NOT_RUN, summary, because(
            "own_data" if reason.startswith("localm-") else "needs_approval"))
        own = self._own_check_next(brief=True) if _is_test_run(call) else ""
        return result.noted(f" {own}") if own else result

    def _not_approved(self, call: ToolCall, interactive: bool) -> ToolResult:
        """The result of *call* after its confirmation was not approved: it was
        rejected, nobody answered, or the prompt ended."""
        reject_reason = consume_reject_reason()
        unanswered = consume_unanswered()
        ended = consume_prompt_ended()
        if reject_reason:
            self.note_answer(reject_reason)
        tested = _is_test_run(call)
        stopped = tested and self.stop_pending and not (reject_reason or unanswered or ended)
        if self.schedules and reject_reason:
            self.schedules.said_more = True
        if not unanswered and not ended:
            self._user_declines += 1
        self._remember_refusal(call, asked_again=unanswered or bool(ended))
        if tested:
            self._root_agent()._refused_tests[_test_key(call)] = (
                "nobody answered the question about it" if unanswered or ended else "you said no to running it")
        if ended:
            self._stop_for_prompt_end(ended)
            if interactive:
                _agent.print_warning(f"[stopped: {ended}]")
            err_msg = (
                f"{call.name} was not run: {prompt_end_phrase(ended)}, "
                "so the run is stopping.")
            summary = f"stopped: {ended}"
            outcome, code = NOT_RUN, "stopped"
            self._audit_result_as(call, prompt_end_audit_summary(ended))
        elif unanswered:
            err_msg = (
                f"{call.name} was not run: nobody answered the approval "
                "request before it timed out. The user did not refuse "
                "it; do not report that they did.")
            summary = APPROVAL_TIMEOUT_SUMMARY
            outcome, code = NOT_RUN, "no_answer"
        elif stopped:
            err_msg = f"{call.name} was not run: the run is stopping."
            summary, outcome, code = "stopped", NOT_RUN, "stopped"
        else:
            err_msg = (f"Rejected by user: {reject_reason}" if reject_reason
                       else "Rejected by user.")
            summary = REJECTED_SUMMARY
            outcome, code = DECLINED, "declined"
        result = ToolResult.error(err_msg)
        if summary == REJECTED_SUMMARY:
            result = self._track_tool_failure(call, result, rejected=True)
        result.outcome = outcome
        if interactive:
            print_tool_result(call.name, result, verbose=False)
        self._step_ended(call, outcome, summary, because(code))
        if tested and outcome == DECLINED:
            own = self._own_check_next(brief=bool(reject_reason))
            result.output = f"{err_msg}\nThis run did not start" + (
                f". {own}" if own else "." if reject_reason else
                "; do not start it again. When your change is done, end your answer and say what was not tested.")
        return result

    def _search_root(self):
        """The top agent of this coder session. Its ``may_choose_search`` is
        False when the session's caller is not the owner."""
        agent = self
        while getattr(agent, "parent", None) is not None:
            agent = agent.parent
        return agent

    def _settle_search_choice(self, call: ToolCall, interactive: bool, reasons=()):
        """Ask which search services to use when no choice was made and the
        session's caller is the owner, one question at a time per session. The
        question says the *reasons* this call has to be asked about too.
        Needs a confirm handler or a terminal.

        Returns False when nothing was asked, True when the person approved the
        search (a choice they made is saved first), or the ``ToolResult`` of a
        call that does not run."""
        root = self._search_root()
        if not root.may_choose_search or not choice_needed():
            return False
        lock = root._search_lock
        while not lock.acquire(timeout=0.1):
            if self._cancel_check():
                return ToolResult.error("web_search was not run: the run is stopping.",
                                        why=because("stopped"))
        try:
            if not choice_needed():
                return False
            question = SearchQuestion()
            consume_prompt_ended()
            with offering_search_choice(question), asking(Question(reasons)), offering_session_allow(False), \
                    requiring_exact_approval(True):
                if self.confirm_handler is not None:
                    approved = self._invoke_confirm_counted(call)
                else:
                    approved = self._confirm_tool(call)
            if not approved:
                return self._not_approved(call, interactive)
            if question.choice:
                try:
                    keep_choice(wikipedia_only=question.choice == SEARCH_WIKIPEDIA)
                except (ConfigUnreadable, OSError) as e:
                    result = ToolResult.error(
                        "web_search was not run: the choice of search services "
                        f"could not be saved: {e}")
                    if interactive:
                        print_tool_error(call.name, result.output)
                    self._step_ended(call, NOT_RUN, "not run: the choice could not be saved",
                                     because("not_saved"))
                    return result
            return True
        finally:
            lock.release()

    def _record_captured_file(self, path_arg: str, tool: str) -> None:
        """Record a file a patch-mode call captured a diff for. Kept apart from
        the files this session wrote: nothing was written to it, so it never
        counts as a write for the verify gate or the session record."""
        abs_path = (self.cwd / path_arg).resolve()
        try:
            key = abs_path.relative_to(self.cwd.resolve()).as_posix()
        except ValueError:
            key = str(abs_path)
        captured = self.__dict__.setdefault("_captured_files", {})
        entry = captured.setdefault(key, {"writes": 0, "last_tool": tool})
        entry["writes"] += 1
        entry["last_tool"] = tool

    def _stop_for_prompt_end(self, reason: str) -> None:
        """Stop this run, and every run blocked on it, because an approval
        prompt ended without an answer: nobody is there to ask. The loop ends
        at its next check with "[stopped: <reason>]"."""
        quit_session = reason == PROMPT_EXIT
        agent = self
        while agent is not None:
            agent._stop_requested = True
            agent._stop_reason = reason
            if quit_session:
                agent.quit_requested = True
            if agent.detached:
                break
            agent = getattr(agent, "parent", None)

    def _unasked_read_target(self, path: str) -> Optional[Path]:
        """The file ``read_file`` would read for *path* without asking anyone, or
        None: ``read_file`` is disabled, *path* leaves the working folder or the
        scope, or it reaches localm's own data. A read made beside a tool call
        (a preview, a hint) goes through this. Never raises."""
        from ..tools.files import _confine
        call = ToolCall(name="read_file", args={"path": path}, raw="", start=0, end=0)
        try:
            if ("read_file" in self.disabled_tools
                    or (getattr(self, "scope", None) and self._scope_violation(call) is not None)
                    or self._data_guard_verdict(call) is not None):
                return None
            return _confine(self.cwd, path)
        except Exception as exc:
            from localm.debuglog import logger
            logger.debug("coder: %r is not read beside its call: %s", path, exc)
            return None

    def _outside_write_target(self, call: ToolCall) -> Optional[str]:
        """Why a target of the write *call* leaves the working folder, or None
        when all of them lie inside it. No file outside it is opened."""
        from ..tools.files import _confine
        for value in _call_target_paths(call.name, call.args):
            try:
                _confine(self.cwd, value)
            except PermissionError as exc:
                return str(exc)
        return None

    def _refuse_lost_text(self, call: ToolCall,
                          interactive: bool) -> Optional[ToolResult]:
        """The answer to a ``write_file`` *call* that would lose text of the file
        (see :meth:`_overwrite_loss`), audited and emitted, or None."""
        lost = self._overwrite_loss(call)
        if lost is None:
            return None
        result = self._track_tool_failure(call, ToolResult.error(lost))
        self._audit.notice("write_would_lose_text", lost)
        if interactive:
            print_tool_error(call.name, result.output)
        self._step_ended(call, NOT_RUN, "not run: the write would lose text of the file",
                         because("would_lose_text"))
        return result

    def _refuse_line_numbers(self, call: ToolCall, interactive: bool) -> Optional[ToolResult]:
        """The answer to a write *call* whose text carries line numbers of LocaLM's own answers
        (``line_numbers``), audited and emitted, or None."""
        found = self._line_number_left(call)
        if not found:
            return None
        path, line = found
        again = ("Send the whole file again with start_line 1, without the numbers." if getattr(call, "kept_key", None)
                 else "Send the call again without the numbers.")
        result = self._track_tool_failure(call, ToolResult.error(
            f"{call.name} was NOT run and nothing was written. Lines of your text for {path} begin with their line number "
            f"(`{line[:80]}`). It is not part of the file. {again} If the user wants the numbers in the file, "
            "use write_file with keep_numbers set to true."))
        self._audit.notice("line_numbers_in_text", result.output)
        if interactive:
            print_tool_error(call.name, result.output)
        self._step_ended(call, NOT_RUN, "not run: the text carries line numbers", because("line_numbers"))
        return result

    def _line_number_left(self, call: ToolCall) -> Optional[tuple[str, str]]:
        """The file and the first line with a line number of an answer that the write *call* would put into it or
        expects there; None for none, for a write_file with keep_numbers and for a file that cannot be read."""
        from .._patch import PatchError, apply_diff
        from ..line_numbers import Shown, in_wanted, left_in, may_carry, shown_lines
        from ..tools.files import _confine, _resolve_edit, flag_is_set
        args = call.args
        seen: list[Shown] = []

        def shown() -> Shown:
            if not seen:
                messages = getattr(self, "_shown_messages", None)
                seen.append(shown_lines(map(self._message_text, self._build_messages() if messages is None else messages)))
            return seen[0]

        def text_of(path: str) -> str:
            target = _confine(self.cwd, path)
            kept = self._patch_overlay.current(target) if self.patch_mode else None
            return kept if kept is not None else textfile.line_feeds(textfile.read_text(target)) if target.is_file() else ""

        def in_edits(edits: list) -> Optional[tuple[str, str]]:
            texts: dict[str, tuple[str, str]] = {}              # of each file the text before the call and now
            for edit in edits:
                path, old, new = (edit.get(key) for key in ("path", "old", "new")) if isinstance(edit, dict) else (None,) * 3
                if not (isinstance(path, str) and isinstance(old, str) and isinstance(new, str) and path and old):
                    continue
                before, now = texts.get(path) or (text_of(path),) * 2
                place = _resolve_edit(now, old)
                if place is None:
                    if line := in_wanted(old, now, shown):
                        return path, line
                    continue
                texts[path] = before, now[:place[0]] + new + now[place[1]:]
                if may_carry(new) and (line := left_in(before, texts[path][1], shown)):
                    return path, line
            return None

        path = str(args.get("path") or "")
        line = ""
        try:
            if call.name in ("edit_file", "edit_files"):
                edits = args.get("edits") if call.name == "edit_files" else [args]
                return in_edits(edits) if isinstance(edits, list) else None
            if call.name == "write_file" and isinstance(args.get("content"), str) and not flag_is_set(args.get("keep_numbers")):
                line = left_in(text_of(path), args["content"], shown) if may_carry(args["content"]) else ""
            elif call.name == "patch_file" and isinstance(args.get("diff"), str):
                text = text_of(path)
                try:
                    line = left_in(text, apply_diff(text, args["diff"]), shown)
                except PatchError:
                    line = in_wanted("\n".join(one[1:] for one in args["diff"].split("\n") if one[:1] in (" ", "-") and one[:4] != "--- "),
                                     text, shown)
            elif call.name == "edit_notebook_cell" and isinstance(args.get("source"), str) and may_carry(args["source"]):
                cells = json.loads(text_of(path)).get("cells", [])
                index = args.get("cell_index")
                before = "".join(cells[index].get("source", [])) if isinstance(index, int) and 0 <= index < len(cells) else ""
                line = left_in(before, args["source"], shown)
            elif (call.name == "search_replace" and isinstance(args.get("replacement"), str) and may_carry(args["replacement"])
                  and not flag_is_set(args.get("dry_run"))):
                for name, was, text in self._replacements(args):
                    if line := left_in(textfile.line_feeds(textfile.decode(was)), text, shown):
                        return name, line
        except Exception as e:          # the tool answers for a path, a file or arguments it cannot use
            from localm.debuglog import logger
            logger.debug("coder: %s was not looked at for line numbers: %r", call.name, e)
            return None
        return (path, line) if line else None

    def _replacements(self, args: dict) -> list[tuple[str, bytes, str]]:
        """What a search_replace with *args* would change: file, bytes before, text after."""
        from ..tools.files import tool_search_replace
        return tool_search_replace(self.cwd, str(args.get("pattern") or ""), args["replacement"], args.get("glob") or "**/*",
                                   dry_run=True, _restricted=self.restricted, _allowed=self._scope_filter(),
                                   _overlay=self._patch_overlay if self.patch_mode else None).changes or []

    def _overwrite_loss(self, call: ToolCall) -> Optional[str]:
        """Why the ``write_file`` *call* is refused for losing text of the file
        it replaces (``tools.files.overwrite_loss_refusal``, judged against the
        messages of the request the call answers, else the current history),
        or None. None for any other call and for a file that does not exist."""
        if call.name != "write_file":
            return None
        path, content = call.args.get("path"), call.args.get("content")
        if not path or not isinstance(path, str) or not isinstance(content, str):
            return None
        from ..tools.files import _confine, flag_is_set, overwrite_loss_refusal
        try:
            target = _confine(self.cwd, path)
        except PermissionError:
            return None
        before = self._patch_overlay.current(target) if self.patch_mode else None
        if before is None:
            if not target.is_file():
                return None
            try:
                before = textfile.read_text(target)
            except OSError as e:
                return (f"write_file was NOT run: {path} could not be read ({e}), "
                        "so what the write would replace is not known.")
        shown = getattr(self, "_shown_messages", None)
        if shown is None:
            shown = self._build_messages()
        return overwrite_loss_refusal(
            path, before, content, [self._message_text(m) for m in shown],
            flag_is_set(call.args.get("allow_shrink")))

    def _replace_preview(self, call: ToolCall) -> Optional[ToolResult]:
        """What the ``search_replace`` *call* would answer (``search_replace_preview``),
        or None: another tool, a dry run, or it could not be worked out."""
        if call.name != "search_replace":
            return None
        from ..tools.files import search_replace_preview
        try:
            return search_replace_preview(self.cwd, call.args, self.restricted, self._scope_filter())
        except Exception as e:
            # The call goes on to the tool, which raises and reports the same.
            from localm.debuglog import logger
            logger.debug("coder: %s was not checked before approval: %r", call.name, e)
            return None

    def _unread_target(self, call: ToolCall) -> Optional[str]:
        """Why the write *call* cannot run: a file it changes cannot be read. It
        names the file and the error and nothing of its content. None when every
        file can be read or does not exist, and for any other tool."""
        if call.name not in _UNDOABLE_TOOLS:
            return None
        from ..tools.files import _confine
        for value in dict.fromkeys(_call_target_paths(call.name, call.args)):
            try:
                target = _confine(self.cwd, value)
            except PermissionError:
                continue
            try:
                if target.is_file():
                    with open(target, "rb") as f:
                        f.read(1)
            except OSError as e:
                return (f"{call.name} was NOT run: {value} could not be read "
                        f"({e.strerror or type(e).__name__}). Nothing was changed.")
        return None

    def _pre_confirm_refusal(self, call: ToolCall) -> Optional[str]:
        """Why *call* is certain to be refused whatever the user answers, in the
        words the tool itself would answer with, or None. Checked before anyone
        is asked to approve the call."""
        if call.name in ("edit_file", "edit_files"):
            from ..tools.files import edit_call_refusal
            return edit_call_refusal(self.cwd, call.name, call.args)
        if call.name == "patch_file":
            from ..tools.files import patch_call_refusal
            return patch_call_refusal(self.cwd, call.args)
        if call.name == "write_file":
            from ..tools.files import write_call_refusal
            return write_call_refusal(self.cwd, call.args)
        if call.name == "edit_notebook_cell":
            from ..tools.files import notebook_call_refusal
            try:
                return notebook_call_refusal(self.cwd, call.args)
            except Exception as e:
                # The call goes on to the tool, which raises and reports the same.
                from localm.debuglog import logger
                logger.debug("coder: %s was not checked before approval: %r", call.name, e)
        if call.name in ("git_commit", "git_push", "git_create_branch"):
            from ..tools.git import far_refusal
            return far_refusal(self.cwd)
        if call.name == "spawn_agent_background":
            from ..tools.agents import background_terminal_refusal
            return background_terminal_refusal(self)
        return None

    def _remember_refusal(self, call: ToolCall, asked_again: bool = False) -> None:
        """A call that also stands in foreign text was refused: it did not run,
        and unless it may be *asked_again* it stays refused for this task."""
        if self._loose_unasked.get(id(call)) not in _FOREIGN:
            return
        self._loose_refused.add(id(call))
        if not asked_again:
            self._refused_quotations.append(call)

    def _refused_already(self, call: ToolCall) -> bool:
        from .context import same_call
        return any(same_call(call, other) for other in self._refused_quotations)

    def _loose_calls_to_check(self, calls: list) -> list:
        """The loosely written calls of *calls* the model is asked about before
        one of them runs or is offered: those that can need a confirmation.
        Calls that only read, and calls plan mode, patch mode or dry-run takes
        instead of running them, are left out."""
        found = []
        for call in calls:
            tool_def = _agent.TOOL_REGISTRY.get(call.name)
            if (not isinstance(call, ToolCall) or not call.lenient or tool_def is None
                    or _placeholder_args(call)):
                continue
            runs_code = getattr(tool_def, "executes_project_code", False) is True
            if self.patch_mode and call.name in _PATCH_MODE_ELIGIBLE_TOOLS:
                continue
            if self.plan_mode and plan_mode_refusal(call.name, tool_def) is not None:
                continue
            if self.dry_run and (tool_def.destructive or runs_code):
                continue
            if (tool_def.destructive or tool_def.ask_by_default or runs_code
                    or call.name in _NETWORK_TOOLS
                    or self._data_guard_verdict(call) is not None):
                found.append(call)
        return found

    def _loose_call_meant(self, call: ToolCall) -> Optional[bool]:
        """The model's answer on whether *call*, a loosely written call of the
        reply being executed, was meant to run: True, or False for an example.
        None when it gave neither answer or was not asked about this call."""
        return self._loose_answers.get(id(call))

    def _refuse_example(self, call: ToolCall, interactive: bool) -> ToolResult:
        """The result of a loosely written call the model called an example."""
        self._loose_refused.add(id(call))
        result = ToolResult.error(
            f"{call.name} was not run: you said it was an example, not a call. If "
            "it should run after all, write it as\n"
            + self.tool_format.placeholder(call.name))
        self._audit.notice("loose_call_example", result.output)
        if interactive:
            print_info(f"  ({call.name} was not run: the model called it an example)")
        self._step_ended(call, NOT_RUN, "not run: an example, not a call",
                         because("example"))
        return result

    def _drop_unchanged_undo_entries(self, call_id: int) -> None:
        """After a failed call, remove its undo entries whose file still holds the
        snapshotted content, so /undo never "undoes" an edit that did not happen.
        An entry whose file did change (a multi-file call that failed part way)
        stays."""
        def unchanged(entry: dict) -> bool:
            if entry.get("call_id") != call_id:
                return False
            path = entry["path"]
            try:
                now = path.read_bytes() if path.is_file() else None
            except Exception:
                return False
            return now == entry["old_content"]

        self._undo_stack[:] = [e for e in self._undo_stack if not unchanged(e)]

    def _cancel_check(self) -> bool:
        """True once this run should stop (see ``stop_pending``), so a running
        tool's child process is killed."""
        return self.stop_pending

    def _hooks_for(self, event: str, tool: str):
        """The session's ToolHooks when they apply to *event* for *tool*, else
        None (always None in a restricted session). Untrusted hooks re-read the
        trust store first; while they stay untrusted, the first call they apply
        to reports that once per session. The caller must check ``trusted``
        before running anything."""
        hooks = getattr(self, "_tool_hooks", None)
        if hooks is None or self.restricted or not hooks.applies(event, tool):
            return None
        if not hooks.refresh_trust() and hooks.claim_untrusted_report():
            msg = hooks.untrusted_message()
            _agent.print_warning(msg, to_stderr=not getattr(self, "_interactive", False))
            self._emit("info", text=msg)
            self._audit.notice("tool_hooks_untrusted", msg)
        return hooks

    def _root_agent(self):
        """The agent at the top of this one's chain of parents."""
        agent = self
        while getattr(agent, "parent", None) is not None:
            agent = agent.parent
        return agent

    #: The programs a person approved together with starting a sub-agent, on the top agent.
    _dispatched_git_programs: frozenset[str] = frozenset()

    def dispatched_programs_allowed(self, programs, worktree: Path) -> bool:
        """Whether git may start *programs* when the work of a finished sub-agent in *worktree*
        is committed: as in :meth:`git_programs_allowed` for committing or for starting
        sub-agents, or when a person approved them with the start and, while files are written
        without a question, no such file can change one (tools.git.git_program_can_change)."""
        if any(self.git_programs_allowed(programs, tool)
               for tool in ("git_commit", *(_GIT_START_TOOLS & _PARENT_AGENT_TOOLS))):
            return True
        if self.run_nothing or not set(programs) <= self._root_agent()._dispatched_git_programs:
            return False
        from ..tools.git import git_program_can_change
        return self._hook_run_gate(for_git=True) is None or not any(git_program_can_change(worktree, p) for p in programs)

    def _keep_always(self, question: Question) -> None:
        """Keep what the box of *question* covers for the rest of the session, when the
        person chose it."""
        if question.always and question.box is not None:
            with _SESSION_ALLOWED_LOCK:
                self._root_agent()._always |= question.box.keys

    def git_programs_allowed(self, programs, tool: str = "git_commit") -> bool:
        """Whether *tool* may let git start *programs* (tools.git.git_programs)
        with no further question: there are none, run_shell runs without a
        question, or a person always allowed *tool* with each of them in this
        session. Never with "run nothing" on."""
        if programs and self.run_nothing:
            return False
        if not programs or (self.auto_approve and self._hook_run_gate(for_git=True) is None):
            return True
        with _SESSION_ALLOWED_LOCK:
            return self._root_agent()._always.issuperset(("git", tool, p) for p in programs)

    def _session_allowed_tools(self) -> set[str]:
        """Names of the tools allowed without asking for the rest of the
        session, by this agent or an agent above it: "a" at a terminal prompt
        (``_session_allowed``) or "always allow" in the GUI (the
        ``allowed_tools`` of the object whose method is the confirm handler).
        A shell tool allowed for one exact command is not included. Safe to
        call from any thread."""
        names: set[str] = set()
        agent = self
        while agent is not None:
            with _SESSION_ALLOWED_LOCK:
                keys = tuple(getattr(agent, "_session_allowed", None) or ())
            for key in keys:
                if isinstance(key, str):
                    names.add(key)
                elif key and key[0] not in _SHELL_GUARDED_TOOLS:
                    names.add(str(key[0]))
            owner = getattr(getattr(agent, "confirm_handler", None), "__self__", None)
            names.update(str(n) for n in tuple(getattr(owner, "allowed_tools", None) or ()))
            agent = getattr(agent, "parent", None)
        with _SESSION_ALLOWED_LOCK:
            names.update(key[1] for key in self._root_agent()._always if key[0] == "tool")
        return names

    def _names_a_yes_takes_off(self, call: ToolCall) -> tuple[dict, frozenset]:
        """``Agent.names_taken_off`` for the change *call* would make. Both empty for any
        other call, and when it could not be worked out."""
        root = self._root_agent()
        if (call.name not in _PATCH_MODE_ELIGIBLE_TOOLS or self.patch_mode or self.restricted
                or not root._project_confirm or call.args.get("dry_run")):
            return {}, frozenset()
        try:
            if call.name == "search_replace" and not root.list_matches(str(call.args.get("pattern", ""))):
                return {}, frozenset()
            return root.names_taken_off(planned_texts(
                Path(self.cwd), call.name, call.args, self.restricted, self._scope_filter()))
        except Exception as e:
            from localm.debuglog import logger
            logger.warning("coder: what %s takes off always_confirm could not be worked out: %r", call.name, e)
            return {}, frozenset()

    def _hook_run_gate(self, besides: str = "", for_git: bool = False) -> Optional[str]:
        """Whether a hook run needs more than trust in this session, or with *for_git*
        whether git may start programs of the repository unasked.

        When some enabled destructive tool other than the shell tools, the tool *besides* and,
        without *for_git*, the git tools, which change no file of the project, runs
        without confirmation (under auto_approve, or allowed for the session
        with "a" or GUI "always allow") but run_shell does not, a hook run is
        gated: "refuse" when run_shell is disabled, else "confirm" unless
        run_shell runs without confirmation too. None when trust is enough.
        The same answer gates the verify step and every tool other than the
        shell pair that sets ``executes_project_code``."""
        disabled = self.disabled_tools
        confirmed = set(self.always_confirm)
        allowed = self._session_allowed_tools()
        registry = _agent.TOOL_REGISTRY

        def unconfirmed(name: str) -> bool:
            if name in disabled:
                return False
            if name in allowed:
                return True
            td = registry.get(name)
            return self.auto_approve and not (
                confirm_forced(confirmed, name, td)
                or getattr(td, "confirm_always", False) is True)

        writes_unconfirmed = any(
            td.destructive and name not in _SHELL_EXEC_TOOLS and name != besides
            and (for_git or not name.startswith("git_")) and unconfirmed(name)
            for name, td in registry.items())
        if not writes_unconfirmed:
            return None
        if "run_shell" in disabled:
            return "refuse"
        if unconfirmed("run_shell"):
            return None
        return "confirm"

    def _hooks_may_ask(self, calls) -> bool:
        """Whether running *calls* may ask the user before a project hook runs:
        hooks trusted now (the trust store is re-read) apply to one of them and
        :meth:`_hook_run_gate` answers "confirm"."""
        from ..hooks import POST, PRE
        hooks = getattr(self, "_tool_hooks", None)
        if hooks is None or self.restricted or not hooks.refresh_trust():
            return False
        if not any(hooks.applies(event, call.name) for call in calls for event in (PRE, POST)):
            return False
        return self._hook_run_gate() == "confirm"

    def _may_ask_at_terminal(self, calls, interactive: bool) -> bool:
        """Whether a call in *calls* may be asked about at this session's own
        terminal: it is interactive with no confirm handler, and a call is
        gated (ask-by-default or code-running tool), is a network tool that may
        ask (see ``_network_call_may_ask``), or touches localm's own data. Such
        calls run one at a time with *interactive* passed on, so the prompt is
        shown instead of the call being denied as unconfirmable. A confirm
        handler (a GUI card) can show several questions at once, so its calls
        stay in the parallel batch, whose deadline does not count the time a
        question is open."""
        if not interactive or self.confirm_handler is not None:
            return False
        registry = _agent.TOOL_REGISTRY
        for call in calls:
            td = registry.get(call.name)
            if td is None or td.destructive or td.ask_by_default \
                    or getattr(td, "executes_project_code", False) is True \
                    or (call.name in _NETWORK_TOOLS and self._network_call_may_ask(call, td)) \
                    or self._data_guard_verdict(call) is not None:
                return True
        return False

    def asking_user(self) -> bool:
        """Whether an approval question of this agent is waiting for an answer."""
        with self._asks_lock:
            return self._asks_open > 0

    @contextlib.contextmanager
    def counted_question(self):
        """Within the block, a question is counted as open (``asking_user``)."""
        with self._asks_lock:
            self._asks_open += 1
        try:
            yield
        finally:
            with self._asks_lock:
                self._asks_open -= 1

    def _invoke_confirm_counted(self, call) -> bool:
        """``invoke_confirm`` on this agent's confirm handler, with the
        question counted as open while it waits."""
        with self.counted_question():
            return invoke_confirm(self.confirm_handler, call,
                                  agent=self._confirm_agent_label(), asker=self)

    def _network_call_may_ask(self, call, tool_def) -> bool:
        """Whether network tool *call* may be asked about: net_mode is "ask",
        an untrusted tool result came earlier in the task, the call was
        recovered from a loose format, or always_confirm names the tool. A
        mode that cannot be read counts as asking."""
        try:
            from localm.netpolicy import network_mode
            if network_mode() == "ask":
                return True
        except Exception:
            from localm.debuglog import logger
            logger.warning("coder: the network mode could not be read; %s is "
                           "treated as a call that may ask", call.name, exc_info=True)
            return True
        return (getattr(self, "_untrusted_in_context", False) is True
                or (isinstance(call, ToolCall) and call.lenient)
                or confirm_forced(self.always_confirm, call.name, tool_def))

    def _hook_permit(self, interactive: bool):
        """A callback deciding, per hook run, whether it may run: None to run
        it, else the reason it does not. None when no check is needed. A gated
        run is asked about as a :data:`HOOK_RUN_TOOL` call through the confirm
        handler, else at the terminal when *interactive*. "Always" covers this
        hook with this command for the rest of the session."""
        if self._hook_run_gate() is None:
            return None

        from ..hooks import display_safe

        def _permit(spec) -> Optional[str]:
            gate = self._hook_run_gate()
            if gate is None:
                return None
            if gate == "refuse":
                return "run_shell is disabled for this session and file writes run unconfirmed"
            if self.confirm_handler is None and not interactive:
                return ("file writes run unconfirmed in this session, so it needs a "
                        "confirmation, and this run is non-interactive with no "
                        "approval handler")
            kind, command = getattr(spec, "asked_as", "hook"), spec.command_text(None)
            key = (kind, spec.label, command)
            with _SESSION_ALLOWED_LOCK:
                if key in self._root_agent()._always:
                    return None
            call = ToolCall(name=HOOK_RUN_TOOL,
                            args={"hook": spec.label, "command": display_safe(command)},
                            raw="", start=0, end=0)
            question = Question([Reason("code", CALL)], Box(kind, {}, (), frozenset({key})))
            with asking(question), offering_session_allow(True), \
                    requiring_exact_approval(True, reason=" ".join(question.lines())):
                if self.confirm_handler is not None:
                    approved = self._invoke_confirm_counted(call)
                else:
                    approved = self._confirm_tool(call)
            question.always = consume_confirm_always() or question.always
            if approved:
                self._keep_always(question)
                return None
            ended = consume_prompt_ended()
            if ended:
                self._stop_for_prompt_end(ended)
                return prompt_end_phrase(ended)
            if consume_unanswered():
                return "nobody answered the approval request before it timed out"
            if said := consume_reject_reason():
                self.note_answer(said)
            return _DECLINED + (f": {said}" if said else "")
        return _permit

    def _stopped_by_switch(self, call: ToolCall, tool_def, interactive: bool) -> Optional[ToolResult]:
        """The result of *call* when the switch "run nothing" keeps it from running, else None.
        It counts as no failure of the tool and as no call that somebody denied."""
        if not self.run_nothing:
            return None
        can_ask = interactive or getattr(self, "confirm_handler", None) is not None
        said = run_nothing_refusal(call.name, call.args or {}, tool_def, self.cwd, can_ask)
        if said is None:
            return None
        self._audit.notice("run_nothing_refused", said)
        self._step_ended(call, NOT_RUN, "not run: running is switched off", because("run_nothing"))
        if interactive:
            print_tool_error(call.name, said)
        return ToolResult.error(said, why=because("run_nothing"))

    def _verify_refusal(self, label: str, interactive: bool,
                        check: str = "verify") -> Optional[str]:
        """None when the project's own *check* (``verify``, ``tests`` or
        ``lint``) may run, else the reason it does not (project_checks). The switch
        "run nothing" and a request to run nothing (``says_no``) refuse each of them, and
        a test run refused in this task refuses ``tests``."""
        from ..project_checks import NoRunOrder, refusal
        if self.run_nothing or self._no_run_order and not (check == "lint" and self._no_run_order.tests):
            return NoRunOrder(self.says_no())
        if check == "tests" and self._root_agent()._refused_tests:
            return "a test run was refused in this task"
        refused = refusal(self, check, label, interactive)
        if refused and refused.startswith(_DECLINED):
            self._checks_declined[check] = refused
        # The switch may have been turned on while that asked.
        return NoRunOrder(self.says_no()) if refused is None and self.run_nothing else refused

    def _run_refusal(self, label: str, interactive: bool) -> Optional[str]:
        """Whether *label* may run, decided by the hook-run gate exactly as for
        one hook run: None to run it, else the reason it does not."""
        permit = self._hook_permit(interactive)
        if permit is None:
            return None

        class _VerifySpec:
            asked_as = "check"

            def __init__(self, text: str):
                self.label = "verify"
                self._text = text

            def command_text(self, limit: Optional[int]) -> str:
                return self._text[:limit]

        return permit(_VerifySpec(label))

    def _hook_project_dir(self, hooks) -> Path:
        """The folder hooks run in for this agent: the project folder, or, for a
        sub-agent whose working folder differs from the one the hooks were
        loaded for (an isolated worktree), the matching folder of its tree."""
        project = hooks.project_dir.resolve()
        cwd = Path(self.cwd).resolve()
        base = hooks.loaded_cwd
        if getattr(self, "parent", None) is None or base is None or cwd == base:
            return project
        try:
            rel = base.relative_to(project).parts
        except ValueError:
            return cwd
        if rel and cwd.parts[-len(rel):] == rel:
            return Path(*cwd.parts[:-len(rel)])
        return cwd

    def _hook_status(self, interactive: bool):
        """A callback printing which hook is running, for an interactive session."""
        if not interactive:
            return None
        from localm.console import markup_safe

        def _show(spec) -> None:
            console.print(f"    [dim]running {spec.label}: "
                          f"{markup_safe(spec.command_text(80))}[/dim]")
        return _show

    def _run_pre_tool_hooks(self, call: ToolCall,
                            interactive: bool) -> Optional[ToolResult]:
        """Run the project's pre_tool_use hooks for *call*. Returns the error
        result when a hook blocks it, else None."""
        from ..hooks import PRE
        hooks = self._hooks_for(PRE, call.name)
        if hooks is None:
            return None
        if not hooks.trusted:
            reason = hooks.untrusted_block_reason(call.name)
        else:
            reason = hooks.run_pre(call.name, dict(call.args), self.cwd,
                                   cancel=self._cancel_check,
                                   on_start=self._hook_status(interactive),
                                   permit=self._hook_permit(interactive),
                                   project_dir=self._hook_project_dir(hooks), plan_mode=self.plan_mode)
        if reason is None:
            return None
        from localm.textguard import compose, untrusted_span
        result = ToolResult.error(compose(untrusted_span(reason)))
        self._audit.notice("tool_hook_blocked", reason)
        if interactive:
            print_tool_error(call.name, str(result.output))
        self._step_ended(call, NOT_RUN, "blocked by a pre_tool_use hook",
                         because("hook"))
        return result

    def _run_post_tool_hooks(self, call: ToolCall, result: ToolResult,
                             interactive: bool) -> ToolResult:
        """Run the project's post_tool_use hooks for *call* and return *result*
        with any hook feedback appended to its output."""
        from ..hooks import POST
        hooks = self._hooks_for(POST, call.name)
        if hooks is None or not hooks.trusted:
            return result
        if self.run_nothing:
            if not self._hooks_left_out:
                self._hooks_left_out = True
                self._emit("info", text="\"run nothing\" is on: the project's hooks after a change do not run")
            return result
        report = hooks.run_post(call.name, dict(call.args), self.cwd,
                                ok=result.ok, output=str(result.output),
                                cancel=self._cancel_check,
                                on_start=self._hook_status(interactive),
                                permit=self._hook_permit(interactive),
                                project_dir=self._hook_project_dir(hooks), plan_mode=self.plan_mode)
        for w in report.warnings:
            _agent.print_warning(w, to_stderr=not interactive)
            self._emit("info", text=w)
            self._audit.notice("tool_hook_failed", w)
        files = [change[0] for change in result.changes or ()] or _call_target_paths(call.name, call.args)
        wrote = call.name in _MUTATING_TOOLS and (result.ok or result.changes) and not call.args.get("dry_run")
        for said in self._hook_objections.take(report, call.name, files, bool(wrote or not files)):
            self._emit("info", text=said)
            _agent.print_warning(said, to_stderr=not interactive)
        declined = [w for w in report.warnings if f"{_DECLINED}: " in w]      # with a reason for the model
        if not report.feedback and not declined:
            return result
        from dataclasses import replace
        from localm.textguard import compose, untrusted_span
        parts: list = [result.output, *(part for text in declined for part in ("\n\n", untrusted_span(text)))]
        for text in report.feedback:
            parts += ["\n\n[post_tool_use hook]\n", untrusted_span(text)]
            self._audit.notice("tool_hook_feedback", text)
        shown = [str(result.output) if result.shown is None else result.shown, *report.feedback]
        return replace(result, output=compose(*parts), shown="\n\n".join(shown).strip())

    def _track_tool_failure(self, call: ToolCall, result: ToolResult,
                            rejected: bool = False) -> ToolResult:
        """Update the per-tool + global failure streaks and arm the circuit
        breakers; on a failure, fold escalating recovery hints into the result.
        Returns the (possibly augmented) result. Split out of _execute_tool; the
        breaker flags it sets are checked back in _loop.

        *rejected* marks a call the user refused at an approval prompt: it
        counts toward the global no-progress breaker and a run of
        ``_REJECTED_ABORT`` of them in a row arms it, but it is not a tool
        failure (no per-tool streak, no recovery hint, no error trace)."""
        if rejected:
            self._reject_run += 1
            self._global_error_streak += 1
            if (self._reject_run >= _REJECTED_ABORT
                    or self._global_error_streak >= _GLOBAL_ERROR_ABORT):
                self._abort_no_progress = True
            return result
        self._reject_run = 0
        if call.name in _WRITE_LOOP_TOOLS:
            self._note_write_call(call, result)
        if call.name in ("edit_file", "edit_files"):
            kept = self.__dict__.get("_refused_edits") or {}
            edits = call.args.get("edits") if call.name == "edit_files" else [call.args]
            if result.ok:
                self._refused_edits = without_made(self.cwd, kept, edits)
            elif result.output.startswith("Edits NOT applied"):
                again = refused_edits(self.cwd, edits)
                self._refused_edits = {**kept, **again}
                self._not_needed = {key for key in self.__dict__.get("_not_needed", ())
                                    if not any((edit.path, edit.old) == (key[0], key[2]) for edit in again.values())}
        # Track consecutive failures and inject escalating recovery hints;
        # at 4 identical failures the circuit breaker stops the task after
        # this batch (checked in _loop).
        if not result.ok and call.name == "run_tests" and str(
                result.summary).startswith("tests failed"):
            # The tests ran: their failures are this call's answer. Repeating it
            # with nothing changed still counts (_post_tool_success clears it).
            self._record_error(call.name, result.output)
            streak = self._consecutive_errors.get(call.name, 0) + 1
            self._consecutive_errors[call.name] = streak
            if streak >= 4:
                self._abort_streak_tool = call.name
            return result
        if not result.ok:
            # Record the ORIGINAL error, before the hint augmentation below, into
            # the bounded session error trace that feeds the close-time episode
            # reflection's what_failed.
            self._record_error(call.name, result.output)
            signature = _refusal_signature(result.output)
            signatures = self.__dict__.setdefault("_failure_signature", {})
            previous = signatures.get(call.name)
            if signature is None:
                signatures.pop(call.name, None)
            else:
                signatures[call.name] = signature
                if previous is not None and previous != signature:
                    self._consecutive_errors.pop(call.name, None)
            if call.name in _WRITE_LOOP_TOOLS:
                failed = self.__dict__.setdefault("_failed_write", {})
                edits = [edit for edit in refused_edits(self.cwd, call.args.get("edits")).values()
                         if not edit.times] if call.name == "edit_files" else []
                now, (before, count) = _replaced(call, edits), failed.get(call.name, (None, 0))
                if count + 1 >= _FAILED_WRITES_ABORT:
                    self._consecutive_errors[call.name] = count
                elif before is not None and _another_write(before, now):
                    self._consecutive_errors.pop(call.name, None)
                failed[call.name] = now, count + 1
            streak = self._consecutive_errors.get(call.name, 0) + 1
            self._consecutive_errors[call.name] = streak
            from dataclasses import replace
            from localm.textguard import compose
            if result.shown is None:
                result = replace(result, shown=str(result.output))
            if streak == 2:
                result = replace(result, output=compose(
                    result.output,
                    "\n\n[Hint: this tool has failed twice in a row. "
                    "Try a different approach - check paths, arguments, or preconditions.]"
                ))
            elif streak >= 3:
                result = replace(result, output=compose(
                    result.output,
                    f"\n\n[Warning: {call.name} has failed {streak} times consecutively. "
                    "Step back and reconsider your strategy. "
                    "Consider reading the relevant files first, "
                    "or breaking the task into smaller steps.]"
                ))
            if streak >= 4:
                self._abort_streak_tool = call.name
            # Global no-progress breaker: count failures across ANY tool so a model
            # spinning on varied failing calls cannot burn the whole budget.
            self._global_error_streak += 1
            if self._global_error_streak >= _GLOBAL_ERROR_ABORT:
                self._abort_no_progress = True
        else:
            self._consecutive_errors.pop(call.name, None)
            self.__dict__.setdefault("_failure_signature", {}).pop(call.name, None)
            self.__dict__.setdefault("_failed_write", {}).pop(call.name, None)
            self._global_error_streak = 0
        return result

    def _note_write_call(self, call: ToolCall, result: ToolResult) -> None:
        """Add *call*, a call of a write tool, to the write-loop window and arm
        the write-loop breaker (``_abort_write_loop``) when ``_WRITE_LOOP_FIRE``
        of the last ``_WRITE_LOOP_WINDOW`` write calls failed on one file while
        it stayed exactly as it is now (see constants.py): a change of that file
        that keeps failing, however its wording varies from try to try. The
        first line of the text the latest call replaces goes with it, for the
        nudge to point at."""
        import hashlib
        state = self.__dict__.get("_write_window")
        if state is None:
            state = self._write_window = _WriteLoopState()
        window = state.window
        if result.ok:
            window.append(None)
            return
        from ..tools.files import _confine
        path, anchor = _write_target(call)
        try:
            target = _confine(self.cwd, path) if path else None
        except PermissionError:
            target = None
        overlaid = self._patch_overlay.current(target) if (
            target and self.patch_mode) else None
        try:
            data = (overlaid.encode("utf-8") if overlaid is not None
                    else target.read_bytes() if target else b"")
        except OSError:
            data = b""
        digest = hashlib.sha1(data).hexdigest()
        method = (call.name, _write_failure_kind(result.output))
        window.append((path, digest, method))
        total = state.totals[(path, digest)] = state.totals.get((path, digest), 0) + 1
        if not path:
            return
        same = [e for e in window if e is not None and e[:2] == (path, digest)]
        counted = state.counted.get(path)
        if counted is None:
            fire = len(same) >= _WRITE_LOOP_FIRE
            if fire:
                state.counted[path] = frozenset(e[2] for e in same)
        elif method in counted:
            fire = len(same) >= _WRITE_LOOP_FIRE
        else:
            fire = sum(1 for e in same if e[2] == method) >= _WRITE_LOOP_NEW_METHOD_FIRE
        if fire or total >= _WRITE_LOOP_HARD:
            self._abort_write_loop = (path, anchor, len(same), len(window))

    @staticmethod
    def _without_word_all(args: dict) -> bool:
        """Take ``tests="all"`` out of the arguments of run_tests, in any case and also as a list; True when it stood there."""
        asked = args.get("tests")
        asked = asked[0] if isinstance(asked, (list, tuple)) and len(asked) == 1 else asked
        if not isinstance(asked, str) or asked.strip().lower() != "all":
            return False
        del args["tests"]
        return True

    def _tests_of_the_change(self, args: dict):
        """The tests a call of run_tests with *args* runs in place of all of them (``change_tests.of_the_change``), None
        when it runs what it asks for: named tests, a file, options that pick tests, or all."""
        from .. import change_tests, which_tests
        path, extra, runner = (str(args.get(key) or other) for key, other in (("path", "."), ("extra_args", ""), ("runner", "auto")))
        if (args.get("tests") or self.patch_mode or self.dry_run or not (self.cwd / path).is_dir()
                or which_tests.choice(self._root_agent().cwd, which_tests.WORKING).value != which_tests.CHANGED):
            return None
        chosen = change_tests.of_the_change(self._session_tests, path, runner)
        return None if chosen is None or change_tests.picks_tests(self.cwd, chosen, extra) else chosen

    def _run_tests_of_the_change(self, chosen, args: dict) -> ToolResult:
        """Run the *chosen* tests for a call of run_tests with *args* and keep what came of it as the newest test run."""
        from ..change_tests import run_chosen
        result, state = run_chosen(self._session_tests, chosen, str(args.get("path") or "."), str(args.get("extra_args") or ""), self._cancel_check,
                                   lambda: not self.run_nothing)
        if state in ("passed", "failed"):
            self._last_test_run, self._last_test_run_at = {"state": state, "detail": ""}, time.time()
            self._tests_not_begun = ""
        return result

    def _files_before_tests(self, call: ToolCall) -> Optional[dict]:
        """The project's files (``SessionTests.look``) when *call* is about to run
        tests, else None. They are kept for a background job."""
        if call.name not in ("run_tests", "run_shell_background") and not (
                call.name in _SHELL_EXEC_TOOLS and may_run_tests(str(call.args.get("command", "")))):
            return None
        files = self._session_tests.look()
        if call.name == "run_shell_background":
            self._session_tests.job_starts.append((time.time(), files))
        return files

    def _note_test_run(self, call: ToolCall, result: ToolResult, took: float = 0.0,
                       began: Optional[dict] = None) -> None:
        """Record the test run *call* was, if any (``read_test_run``), which took
        *took* seconds, *began* being the project's files before it: as the last
        test run and in the run's own tests. A run whose result cannot be read is
        the newest one there, with the state ``unknown``. A finished background job
        is taken in once, when it started after the last run ended or failed and its
        command did not run in the foreground. For a run that began no test, why is kept
        (``_tests_not_begun``)."""
        if call.name not in ("run_tests", "run_shell", "check_shell_job"):
            return
        command = str(call.args.get("command", ""))
        if call.name == "check_shell_job":
            command, job = result.test_command, str(call.args.get("job_id", ""))
            if not command or job in self._test_jobs_read:
                return
            self._test_jobs_read.add(job)
        run = read_test_run(call.name, command, result, self.cwd)
        typed, exit_code = runner_call(command), _RE_EXIT_CODE.search(result.output or "")
        code = exit_code.group(1) if exit_code else ""
        label = _RE_RUNNER.search(result.output or "")
        job = call.name == "check_shell_job"
        tests, args = self._session_tests, {"command": command} if job else call.args
        if job:
            took = result.test_took
            began = next((files for at, files in reversed(tests.job_starts)
                          if at <= result.test_started), None)
        elif began is None:
            began = tests.look()
        cut = (result.output or "").lstrip().startswith(("Command killed", "Command timed out"))
        if run is None and call.name != "run_tests" and typed is None and (code or cut):
            printed = result.test_output or result.output or ""
            said, late = unknown_run(command, code, printed), job and result.test_started <= self._last_test_run_at
            if said == RED:
                run = {"state": "failed", "detail": f"exit {code}"}
            elif said and not late:
                tests.unclear[command] = "cut off" if cut else "not known"
                self._last_test_run_at = time.time()
                return
            elif code == "0" and not (said or late or shows_failure(printed)) and tests.ended_well(command):
                self._last_test_run, self._last_test_run_at = {"state": "unknown", "detail": ""}, time.time()
        if run is None:
            text = result.test_output or result.output or ""
            if call.name == "run_tests" and not result.ok and not result.output.startswith("<"):     # it could not start
                self._tests_not_begun = reason("proved nothing", result.output.partition("\n")[0][:200])
            elif result.tests_state == NONE or typed and code and never_started(typed, code, text, self.cwd):
                if typed is not None and not typed.asks_only and not result.ok or all_skipped(text):
                    self._tests_not_begun = not_begun(typed, text) if typed else reason("skipped")
            elif not job and may_run_tests(command):
                self._last_test_run, self._last_test_run_at = {"state": "unknown", "detail": ""}, time.time()
                self._tests_not_begun = ""
                tests.record(call.name, args, {"state": "unknown"}, result.output or "", began=began)
            return
        named = typed or runner_call(label.group(1) if label else "")
        runner = named.runner if named else label.group(1) if label else ""
        text = result.test_output or result.output or ""
        if job and self._last_test_run and result.test_started <= self._last_test_run_at and (
                run["state"] != "failed" or command in [ran.command() for ran in tests.runs.values()]):
            return
        if run["state"] == "passed" and all_skipped(text):
            self._tests_not_begun = reason("skipped")
            return
        if run["state"] == "passed" and call.name != "run_tests" and verdict(text, "pester" if runner == "pester" else "") != PASSED and (
                job or typed is None or not typed.plain) and not (
                typed and typed.own_exit and _by_any_tool(text)[0] == RAN):
            run = {"state": "unknown", "detail": ""}
        before = self._newest_run()
        self._last_test_run, self._last_test_run_at = run, time.time()
        tests.record("run_shell" if job else call.name, args, run, result.output or "", text,
                     runner=runner, took=took, began=began)
        self._tests_not_begun = ""
        started = command or (runner if str(args.get("path") or ".") == "." and not args.get("extra_args") else "")
        if run["state"] == "passed":
            self._note_only_checks(started, before)

    def _newest_run(self) -> tuple:
        """What the newest test run left behind, for ``_note_only_checks``."""
        return self._session_tests.standing(), (self._last_test_run, self._last_test_run_at)

    def _note_only_checks(self, command: str, before: tuple) -> None:
        """When the run of *command* that was just recorded as passed runs a script that
        only checks the code, take it for no test run. *before* is ``_newest_run`` from
        before it."""
        if only_checks(command, self.cwd):
            if self._session_tests.ran_only_checks(command, before[0]):
                self._last_test_run, self._last_test_run_at = before[1]

    def _post_tool_success(self, call: ToolCall, result: ToolResult,
                           snapshots: dict[str, bytes | None]) -> None:
        """Post-success bookkeeping split out of _execute_tool: record changed
        code files for the changed-files tracker and clear the unverified-writes
        set when the agent runs the test suite (or a test command).

        *snapshots* maps each path the call targeted to its pre-call bytes (a
        multi-file tool such as edit_files supplies several), so every file it
        wrote is tracked, not just the first."""
        # Self-verification bookkeeping: remember code files changed on disk,
        # forget them once the agent runs the test suite (or a test command)
        if result.ok and not self.dry_run and not self.patch_mode:
            if call.name in _MUTATING_TOOLS:
                # A changed file makes the next run of the tests or a command a
                # different attempt.
                for name in (*_SHELL_EXEC_TOOLS, "run_tests"):
                    self._consecutive_errors.pop(name, None)
            if call.name in _UNDOABLE_TOOLS:
                for path_arg, snapshot_old in snapshots.items():
                    self._record_changed_file(path_arg, snapshot_old, call.name)
                    if self._session_tests.is_code(path_arg):
                        self._unverified_writes.add(path_arg)
            elif call.name == "run_tests" and result.tests_ran and not call.args.get("tests"):
                self._writes_were_tested()
            elif call.name == "run_shell" and not result.tests_state:
                if may_run_tests(str(call.args.get("command", ""))):
                    self._writes_were_tested()

        # search_replace: tracked from its OWN result.changes (populated by the
        # tool once it knows which files the sweep touched), not the result.ok-gated
        # branch above. A PARTIAL apply reports ok=False, but the files written
        # before the failure are real mutations on disk and are still tracked and
        # undoable - result.changes carries exactly those, whether the call
        # succeeded or partially failed. Guarded on the TOOL'S OWN dry_run arg
        # (distinct from self.dry_run / self.patch_mode, already excluded above and
        # by the early-return interceptors), because a model-requested preview
        # populates the same field with data that was never written.
        if (not self.dry_run and not self.patch_mode
                and call.name == "search_replace"
                and not call.args.get("dry_run") and result.changes):
            self._undo_seq = getattr(self, "_undo_seq", 0) + 1
            undo_call_id = self._undo_seq
            for rel, old_bytes, _new_text in result.changes:
                self._record_changed_file(rel, old_bytes, call.name)
                self._session_tests.keep(rel, old_bytes, self._session_tests.now)
                self._undo_stack.append({
                    "path": (self.cwd / rel).resolve(),
                    "old_content": old_bytes,
                    "tool": call.name,
                    "call_id": undo_call_id,
                    "step": current_call_id(),
                })
                if self._session_tests.is_code(rel):
                    self._unverified_writes.add(rel)

    def _patch_mode_intercept(self, call: ToolCall) -> Optional[str]:
        """
        Capture a write/edit/patch call into the session overlay without
        touching disk.

        Returns the diff this call alone contributed (used to name the files it
        covered), or None when the call changes nothing or cannot be captured.
        Raises :class:`_CaptureRefused` with the reason for a change the tool
        itself would refuse, such as a hunk that does not apply: nothing of it
        enters the patch.
        The patch handed to the user is built from the overlay, one diff per
        file, so repeated edits of one file stay applicable.
        """
        overlay = self._patch_overlay
        if call.name == "edit_files":
            return self._capture_edit_files(call.args.get("edits"))
        if call.name == "search_replace":
            from ..tools.files import tool_search_replace
            result = tool_search_replace(
                self.cwd, call.args.get("pattern", ""),
                call.args.get("replacement", ""),
                call.args.get("glob", "**/*"),
                dry_run=True, _restricted=self.restricted, _overlay=overlay,
                _allowed=self._scope_filter())
            if not result.ok or not result.changes:
                return None
            return self._capture_changes(
                [(rel, new_text) for rel, _old, new_text in result.changes])
        path_arg = call.args.get("path", "")
        old_text = overlay.read(path_arg)
        if call.name == "patch_file":
            diff = call.args.get("diff", "")
            if not diff:
                return None
            from .._patch import apply_diff, PatchError
            try:
                new_text = apply_diff(old_text, diff)
            except PatchError as e:
                raise _CaptureRefused(str(e)) from e
        else:
            new_text = resolve_new_content(call.name, call.args, old_text)
        if new_text is None or new_text == old_text:
            return None
        if call.name in ("write_file", "patch_file"):
            from ..tools.files import broken_result
            exists = overlay.current(path_arg) is not None or (self.cwd / str(path_arg)).is_file()
            broken = broken_result(call.name, self.cwd, str(path_arg), old_text if exists else None, new_text)
            if broken:
                raise _CaptureRefused(broken)
        return self._capture_changes([(path_arg, new_text)])

    def _capture_edit_files(self, edits: object) -> Optional[str]:
        """Capture an ``edit_files`` batch: the tool's own planner composes
        every edit onto the overlay content of its file, and a batch the tool
        would refuse captures nothing."""
        from ..tools.files import plan_edit_files
        plan = plan_edit_files(self.cwd, edits, read=self._patch_overlay.read)
        if isinstance(plan, str):
            raise _CaptureRefused(plan)
        return self._capture_changes(
            [(plan.labels[p], plan.after[p]) for p in plan.targets])

    def _capture_changes(self, changes: list) -> Optional[str]:
        """Record ``(path, new_text)`` pairs in the overlay. Returns the diff
        this call added, or None when no file differs from what a tool sees now.
        ``_captured`` holds the same diff file by file."""
        overlay = self._patch_overlay
        for path_arg, _new in changes:
            target = self.cwd / str(path_arg)
            try:
                loaded = textfile.load(target.read_bytes()) if target.is_file() else None
            except OSError as e:
                raise _CaptureRefused(f"{path_arg} could not be read: {e}") from e
            if target.is_file() and (loaded is None or loaded.codec != "utf-8"):
                raise _CaptureRefused(f"{path_arg} is not a UTF-8 file, and patch mode makes patches of UTF-8 files only.")
        chunks = []
        for path_arg, new_text in changes:
            path_arg = str(path_arg)
            current = overlay.read(path_arg)
            if current == new_text:
                continue
            chunks.append("".join(unified_diff_lines(
                current, new_text, f"a/{path_arg}", f"b/{path_arg}")))
            overlay.record(path_arg, new_text)
        self._captured = chunks
        return "".join(chunks) or None

    def current_patch(self) -> str:
        """The accumulated unified diff so far, WITHOUT clearing the buffer.

        For readers that only want to LOOK: a GUI "show me the patch" request, a
        status poll, a preview. :meth:`flush_patch` clears the buffer.
        """
        return self._patch_overlay.diff() + "\n".join(
            c for c in self._patch_chunks if c)

    def has_patch(self) -> bool:
        """Is there anything in the patch buffer? Cheap, and exactly equivalent
        to ``bool(self.current_patch())`` without joining the diff.

        ``CoderSession.info()`` needs only the boolean and is called once per
        session by the session-list route.
        """
        return self._patch_overlay.has_changes() or any(c for c in self._patch_chunks)

    def flush_patch(self, output_path: Optional[Path] = None) -> str:
        """
        Return the accumulated unified diff (and optionally write it to a file).

        Clears the internal patch buffer. A file that cannot be written raises
        and leaves the buffer as it was.
        """
        content = self.current_patch()
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            replace_file(output_path, content.encode("utf-8"))
        self._patch_chunks.clear()
        self._patch_overlay.clear()
        return content

    def _confirm_agent_label(self) -> Optional[str]:
        """Who is asking, for a confirmation prompt: this sub-agent's name, or None.

        ``parent`` is set only when this Agent IS a sub-agent, so it - not the name,
        which every Agent has - is what distinguishes "a child is asking on the
        human's shared confirmation channel" from "the session the human started is
        asking for itself". The top-level agent gets None.

        This is the ONE place a child's identity enters the confirm chain, so every
        delegation path (worktree-isolated parallel dispatch, spawn_agent, background
        sub-agents) is attributed by construction.

        A child with a falsy name still gets a label: ``spawn_agent``'s ``name``
        comes straight from the model's tool-call arguments, and an empty one would
        collapse to "no label", making a delegated request look like the human's own.
        """
        if self.parent is None:
            return None
        return self.name or "sub-agent"

    def _with_objects_left_out(self, call: ToolCall, result: ToolResult) -> ToolResult:
        """*result* of a run_shell call run without downloads. When git says objects
        of a partial clone were missing, the result says so and the same command asks
        from now on."""
        from ..tools.git import left_objects_out
        if not left_objects_out(self.cwd, result.output):
            return result
        self.__dict__.setdefault("_needs_git_objects", set()).add(call.args.get("command"))
        return result.noted(
            "\n\n[git] This partial clone has not downloaded some objects this command needs, "
            "and a command run without asking downloads none. The same command sent again "
            "asks first.", "objects not downloaded")

    def _read_only_shell(self, call: ToolCall) -> bool:
        """Whether run_shell *call* is provably read-only inside the project and
        the project has not turned the shortcut off
        (auto_allow_read_only_shell = false in .localcoder/config.toml). False also
        for a command that was left without git objects before, and for a git
        command that may download objects although the network mode is not
        ``allow``."""
        command = call.args.get("command") if isinstance(call.args, dict) else None
        if not isinstance(command, str) or not all(
                shell_guard.is_read_only(form, self.cwd)
                for form in _executed_forms("run_shell", command)):
            return False
        if command in getattr(self, "_needs_git_objects", ()):
            return False
        if "git" in command.lower():
            from localm.netpolicy import network_mode
            from ..tools.git import downloads_unasked, partial_clone
            if downloads_unasked(self.cwd):
                return False
            # A redirected error output would hide that git left objects out.
            if re.search(r"2>|&>|\|&|\*>", command) and network_mode() != "allow" and partial_clone(self.cwd):
                return False
        from ..project_config import load_project_config
        try:
            setting = load_project_config(self.cwd).get("auto_allow_read_only_shell", True)
        except Exception:
            return False
        if isinstance(setting, str):
            return setting.strip().lower() not in ("false", "0", "no", "off")
        return bool(setting)

    @staticmethod
    def _spins_while_running(name: str) -> bool:
        """Whether the live spinner animates while tool *name* runs. Not for a
        tool that may hand the terminal to a subprocess prompt (a shell, git
        asking for credentials or a passphrase), that prompts the user itself
        (ask_user, the plan-mode tools) or that prints its own progress
        (sub-agents). See test_spinner_skips_tools_that_can_prompt_on_the_terminal."""
        return not (name in _PARENT_AGENT_TOOLS or name in _SHELL_GUARDED_TOOLS
                    or name in INTERACTION_TOOLS
                    or name == "run_tests" or name.startswith("git_"))

    @staticmethod
    def _session_allow_key(call: ToolCall):
        """The key an ordinary "always" answer stores for *call*, or None when only this
        very call can be allowed. Shell-executing tools are keyed by the exact
        command string, URL tools by host, every other tool by its name."""
        args = call.args if isinstance(call.args, dict) else {}
        if call.name in _SHELL_EXEC_TOOLS:
            cmd = args.get("command")
            if not isinstance(cmd, str) or not cmd.strip():
                return None
            return (call.name, cmd.strip())
        if "url" in args:
            from urllib.parse import urlsplit
            try:
                host = urlsplit(str(args.get("url") or "")).hostname
            except ValueError:
                host = None
            return (call.name, "host", host) if host else None
        return call.name

    @classmethod
    def _session_allow_notice(cls, call: ToolCall) -> str:
        key = cls._session_allow_key(call)
        if call.name in _SHELL_EXEC_TOOLS:
            return (f"Allowing this exact {call.name} command without asking "
                    "for the rest of this session.")
        if isinstance(key, tuple) and len(key) == 3:
            return (f"Allowing {call.name} to {key[2]} without asking for the "
                    "rest of this session.")
        return f"Allowing {call.name} without asking for the rest of this session."

    def _confirm_tool(self, call: ToolCall) -> bool:
        """
        Ask the user to approve a destructive tool call.

        For *write_file*, shows a coloured unified diff of the proposed change
        before the prompt so the user can see exactly what will happen.
        For all other destructive tools, falls back to a plain y/N prompt.
        """
        # Live attribute lookup, so a patched agent.confirm / confirm_diff /
        # print_diff_preview is honoured.
        confirm = _agent.confirm
        confirm_diff = _agent.confirm_diff
        print_diff_preview = _agent.print_diff_preview
        reset_diff_preview()
        question = search_question()
        lines = 0
        if call.name not in _SHOWN_AS_DIFF and call.name != HOOK_RUN_TOOL and (
                current_asker() not in (None, self) or not shown_whole(call.args)):
            lines = print_whole_call(call.name, call.args)
        if question is not None and call.name == "web_search":
            question.choice = confirm_search()
            return bool(question.choice)
        def say_names_off() -> None:
            if (names := names_off()) is not None:
                from ..demands import names_off_note
                print_info(f"  {names_off_note(names.tools)}")
                names.said = True

        # The folder of the agent that asks: a sub-agent's own, not its parent's.
        cwd = Path(getattr(current_asker(), "cwd", None) or self.cwd)
        if call.name in ("write_file", "edit_file"):
            path_arg = call.args.get("path", "")
            old_content, readable = read_old_content_checked(cwd, path_arg)
            if not readable:
                # A consent surface: old_content is "" because the file could not be
                # READ, not because it is new, and print_diff_preview renders "" as
                # "does not exist yet", showing the whole write as an addition and
                # nothing as deleted. Say so, so the user is not approving an
                # overwrite whose destructive half is invisible.
                from localm.console import markup_safe
                from ..display import console as _con
                _con.print(
                    f"[yellow]![/yellow] Could not read the current contents of "
                    f"{markup_safe(path_arg) if path_arg else 'the file'}. The diff below CANNOT show what "
                    f"would be replaced - treat it as an overwrite of unknown "
                    f"content.")
            new_content = resolve_new_content(call.name, call.args, old_content)
            print_diff_preview(old_content, new_content, path_label=path_arg)
            if readable:
                say_names_off()
            return confirm_diff(path_arg or "file")

        # Show the same kind of diff for a multi-file edit, concatenated over
        # every file the call would touch.
        if call.name == "edit_files":
            targets = dict.fromkeys(_call_target_paths(call.name, call.args))
            label = ", ".join(targets) if targets else "files"
            diff = compute_multifile_diff(cwd, call.args.get("edits"))
            if diff:
                from ..display import console as _con
                from rich.syntax import Syntax
                _con.print()
                _con.print(Syntax(visible(diff), "diff", theme="monokai", line_numbers=False))
                say_names_off()
            else:
                print_whole_call(call.name, call.args)
            return confirm_diff(label)

        if call.name == "patch_file":
            path_arg = call.args.get("path", "")
            # What the patch does to the file it names in *path*; its own text
            # when that cannot be worked out.
            patch = compute_tool_diff(
                "patch_file", call.args, read_old_content_checked(cwd, path_arg)[0],
            ) or call.args.get("diff", "")
            from ..display import console as _con
            from rich.syntax import Syntax
            _con.print()
            _con.print(Syntax(visible(patch), "diff", theme="monokai", line_numbers=False))
            say_names_off()
            return confirm_diff(path_arg or "file")

        if call.name == "search_replace" and names_off() is not None:
            diff = compute_search_replace_diff(
                cwd, str(call.args.get("pattern", "")), str(call.args.get("replacement", "")),
                str(call.args.get("glob") or "**/*"), restricted=self.restricted,
                allowed=(current_asker() or self)._scope_filter())
            if diff:
                from ..display import console as _con
                from rich.syntax import Syntax
                _con.print()
                _con.print(Syntax(visible(diff), "diff", theme="monokai", line_numbers=False))
                say_names_off()

        if call.name == HOOK_RUN_TOOL:
            return confirm(f"  Run the project's {call.args.get('hook', 'hook')} "
                           f"({call.args.get('command', '')})?")

        asked = current_question()
        job = next((r.args["job"] for r in asked.reasons if "job" in r.args), None) if asked else None
        if job is not None:
            return confirm(f"  Stop \"{job}\"?")
        return confirm(f"  Allow {call.name}{f' ({lines} lines above)' if lines else ''}?")

    def _refresh_map_for_tool(self, call: ToolCall,
                              result: ToolResult | None = None) -> None:
        """Update the project map for files touched by a write/edit tool call.

        Updates the map only; the system prompt keeps the map it was built
        with until the next compaction (see ``_ContextMixin._compact_to``), so
        the prompt prefix the model's KV cache holds stays valid.

        *result* is optional and consulted only for a tool whose targets are
        not knowable from the call args alone: search_replace's paths come from
        its own glob+regex sweep, reported post-call via ToolResult.changes.

        run_shell has no `path`-shaped arg at all (only a free-form `command`
        string): it marks the whole map dirty, reconciled by the map's next
        read (ProjectMap._rescan_if_dirty).
        """
        if call.name == "run_shell":
            self._project_map.mark_dirty()
            return
        paths = dict.fromkeys(_call_target_paths(call.name, call.args))
        if result is not None and result.changes:
            for rel, _old, _new in result.changes:
                paths.setdefault(rel, None)
        for path_arg in paths:
            abs_path = (self.cwd / path_arg).resolve()
            self._project_map.refresh_file(abs_path)
