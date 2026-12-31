# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared tool primitives: the ``ToolResult`` value type, the cwd-confinement
and output-truncation helpers every tool builds on, and the canonical
subprocess-execution primitive (``run_subprocess``, CODER-2)."""

from __future__ import annotations

import codecs
import logging
import os
import re
import shlex
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Callable, Iterable, Optional, Union

from localm import pathsafe
from localm.textguard import written_out
from ..spill import MAX_TOTAL_CHARS

log = logging.getLogger(__name__)

# What became of a tool call, as the ``tool_result`` event names it.
DONE = "done"
FAILED = "failed"
NOT_RUN = "not_run"        # refused, blocked, a dry run, stopped before it began
DECLINED = "declined"      # the user said no
CAPTURED = "captured"      # patch mode: kept as a patch, nothing written
NOTHING = "nothing"        # it ran and found, or changed, nothing
INCOMPLETE = "incomplete"  # a sub-agent that did not finish its task

_NOT_FOUND = re.compile(r"(?:Edits NOT applied - no file was changed: )?(?:\S+: )?(?:File|Path) not found: ")


def because(code: str, **values) -> dict:
    """The reason of an outcome: a *code* the page words in the user's language,
    and the *values* that belong in it."""
    return {"code": code, **values}


@dataclass
class ToolResult:
    ok:      bool
    output:  str
    summary: str = ""       # one-line display shown in the console
    truncated: bool = False
    # True when this output is external content even though the tool that
    # returned it is not an untrusted tool (read_output reading back a spilled
    # fetch_url page). provenance frames it as untrusted either way.
    untrusted_output: bool = False
    # For a tool whose target files are discovered at RUNTIME rather than
    # named in its call args (search_replace's glob+regex sweep has no
    # `path` arg to read ahead of time), the (relative_path, old_bytes,
    # new_text) of every file it touched - or would touch, when called with
    # its own dry_run=True. None for every other tool, and None here too
    # when nothing matched. Both a caller that must NOT touch disk (patch
    # mode, previewing via dry_run) and a caller recording what a REAL write
    # just changed (the changed-files/undo tracker) read this one field, fed
    # by the same matching pass.
    changes: list[tuple[str, bytes, str]] | None = None
    # run_tests only: True when tests ran and passed, False when the run found
    # no test (it then checked nothing) or for any other tool.
    tests_ran: bool = False
    # run_tests and a test command of run_shell whose program ended well:
    # testresults.NONE when no test ran, testresults.FAILED when tests failed
    # all the same, testresults.UNSURE when the output casts doubt on it; one
    # that failed: testresults.NOT_BUILT when the code does not compile, STOPPED when an error ended it before a test ran. ""
    # otherwise.
    tests_state: str = ""
    # run_tests, run_shell and check_shell_job for a finished job: all it
    # printed, also when output holds only its head and tail. "" for any other result.
    test_output: str = field(default="", repr=False, compare=False)
    # check_shell_job only: the command of a finished job.
    test_command: str = ""
    # Its start (time.time()) and how many seconds it ran, 0 for any other result.
    test_started: float = 0.0
    test_took: float = 0.0
    # web_search only: who answered and who got the search words
    # (SearchNotice.to_dict), for the session's window.
    notice: dict | None = None
    # What became of the call where ``ok`` alone does not say it (the names
    # above). "" is DONE when ok, else FAILED.
    outcome: str = ""
    # The reason of the outcome (:func:`because`), None when only the output says it.
    why: dict | None = None
    # A warning per code (:func:`because`) about a change that was made all the same.
    warnings: tuple[dict, ...] = ()
    # run_tests with ``tests`` only: the arguments and the result of each run it made.
    runs: tuple[tuple[dict, ToolResult], ...] = ()
    # The files this call made, for a tool that is not tracked for undo.
    files: tuple[str, ...] = ()
    # search_replace only: the files its sweep could not read.
    unread: tuple[str, ...] = ()
    # What a person sees of ``output``: without the tags and the notes written
    # for the model, and not cut. None when both see the same.
    shown: str | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.output, self.summary = written_out(self.output), written_out(self.summary)

    @classmethod
    def success(cls, output: str, summary: str = "",
                changes: list[tuple[str, bytes, str]] | None = None,
                **facts) -> ToolResult:
        """A result that is ok; *facts* are further fields of it."""
        return cls(ok=True, output=output, summary=summary, changes=changes, **facts)

    @classmethod
    def error(cls, message: str,
              changes: list[tuple[str, bytes, str]] | None = None,
              why: dict | None = None) -> ToolResult:
        # summary is a ONE-LINE console display (see field comment). Keep the
        # full message in output and only a capped first line here, so a long
        # diagnostic (a timeout's partial output, git stderr) cannot flood the
        # interactive console or the audit/event summary field.
        head = message.splitlines()[0] if message else ""
        if len(head) > 200:
            head = head[:200] + "..."
        # changes: a PARTIAL apply (some files written before a mid-batch
        # failure) still tracks those files as changed/undoable - they really
        # did change on disk, and reporting the call as an error must not make
        # that mutation invisible.
        if why is None and _NOT_FOUND.match(message):
            why = because("not_found")
        return cls(ok=False, output=message, summary=f"ERROR: {head}", changes=changes,
                   why=why)

    def noted(self, text: str, mark: str = "", warning: dict | None = None) -> ToolResult:
        """This result with *text* appended to its output, *mark* to its summary
        and *warning* to its warnings. A person sees *text* too."""
        return replace(self, output=self.output + text,
                       shown=(None if self.shown is None
                              else f"{self.shown}\n\n{text.strip()}".strip()),
                       summary=self.summary + (f" \u26a0 {mark}" if mark else ""),
                       warnings=self.warnings + ((warning,) if warning else ()))

    def to_xml(self, tool_name: str):
        """The ``<tool_result>`` frame for this result.

        The output is content for the model, in which ``<think>`` or
        ``<|im_end|>`` is a word like any other (``textguard.as_text``). When it
        has such ranges, its own or those, the frame is built with ``compose()``
        so they survive into the returned text, shifted past the opening tag.
        Output without any returns a plain string.
        """
        status = "ok" if self.ok else "error"
        trunc  = ' truncated="true"' if self.truncated else ""
        head = f'<tool_result name="{tool_name}" status="{status}"{trunc}>\n'
        tail = "\n</tool_result>"
        from localm.textguard import as_text, compose, untrusted_spans_of
        output = as_text(self.output)
        if untrusted_spans_of(output):
            return compose(head, output, tail)
        return f"{head}{output}{tail}"


_WRITTEN_BYTE = re.compile(r"\\x([89a-f][0-9a-f])")


def _refuse_name_in_old_encoding(root: Path, found: Path) -> None:
    """Raise ``PermissionError`` when a part of *found*, a path inside *root*, is a name
    as ``written_out`` shows it (``caf\\xe9.py``), nothing has that name, and the name
    with those bytes in it exists. The message holds a command that renames it to a name
    that is free. Never raises on Windows, where a backslash separates folders."""
    if os.name == "nt" or not _WRITTEN_BYTE.search(str(found)):
        return
    folder = root
    for part in found.relative_to(root).parts:
        raw = _WRITTEN_BYTE.sub(lambda m: chr(0xDC00 + int(m[1], 16)), part)
        if raw != part and not os.path.lexists(folder / part) and os.path.lexists(folder / raw):
            stem, dot, ending = _WRITTEN_BYTE.sub("_", part).rpartition(".")
            stem, ending = (stem, dot + ending) if stem else (ending, "")
            new, n = stem + ending, 2
            while os.path.lexists(folder / new):
                new, n = f"{stem}{n}{ending}", n + 1
            inside = folder.relative_to(root)
            octal = "".join(chr(b) if chr(b).isalnum() and b < 128 or b in b"/._ " else f"\\{b:03o}"
                            for b in os.fsencode(inside / raw))
            raise PermissionError(
                f"The name '{inside / part}' is not valid Unicode (it is in an old encoding), so no tool "
                "can open it by that name. Rename it first, for example with run_shell:\n"
                f"old=$(printf '{octal}'); mv -n -- \"$old\" {shlex.quote(str(inside / new))}\n"
                "Then use the new name.")
        folder = folder / part


_MAX_OUTPUT = 8_000   # chars - truncate large outputs to spare context


def _read_budget() -> int:
    """Characters read_file shows before it cuts a file to head and tail: a
    quarter of the running agent's context window (a token is about four
    characters, so the window's token count), never below _MAX_OUTPUT. The
    default when the window is not known."""
    from ..spill import active_ctx_window
    window = active_ctx_window()
    return _MAX_OUTPUT if window is None else max(_MAX_OUTPUT, window)


def _truncate(text: str, max_chars: int = _MAX_OUTPUT) -> tuple[str, bool]:
    """Head and tail of *text* within *max_chars*. Inside a running tool call
    the whole text is also kept in memory (see ..spill) and the marker names
    the id read_output reads it back by."""
    if len(text) <= max_chars:
        return text, False
    half = max_chars // 2
    from ..spill import spill
    sid = spill(text)
    if sid is None:
        marker = f"\n\n... [{len(text) - max_chars} chars truncated] ...\n\n"
    else:
        lines = text.count("\n") + 1
        marker = (
            f"\n\n... [{len(text) - max_chars} chars not shown. The full output "
            f"({lines} lines) is kept as {sid}: read it with "
            f'read_output(id="{sid}", offset=N, limit=N) or search it with '
            f'read_output(id="{sid}", pattern="...")] ...\n\n')
    return text[:half] + marker + text[-half:], True


def _partial_on_timeout(exc) -> str:
    """Format any output a timed-out subprocess produced before it was killed.

    ``subprocess.TimeoutExpired`` carries the stdout/stderr captured up to the
    kill - the test progress or last log line before the hang. On POSIX the
    attributes can be bytes even in text mode (a CPython quirk), so they are
    decoded defensively. Returns '' when nothing was captured.
    """
    parts = []
    for label, data in (("", getattr(exc, "stdout", None)),
                        ("STDERR:\n", getattr(exc, "stderr", None))):
        if not data:
            continue
        if isinstance(data, (bytes, bytearray)):
            data = decode_command_output(data)
        data = data.strip()
        if data:
            parts.append(label + data)
    if not parts:
        return ""
    text, _ = _truncate("\n".join(parts))
    return "\n[partial output captured before the timeout]\n" + text


def _confine(cwd: Path, path: str) -> Path:
    """
    Resolve *path* against *cwd* and verify it stays inside *cwd*.

    Raises ``PermissionError`` with a clear message if the resolved path
    escapes the working directory (path traversal attempt or accidental
    absolute path outside the project root).

    Delegates to ``pathsafe.confined_absolute_or_under``, the shared
    absolute-or-relative confinement primitive. That refuses a UNC/device
    *path* before it can reach ``Path(path).resolve()`` (the syscall dials SMB
    and can hang for minutes), and rejects an NTFS Alternate Data Stream or
    short-name alias in *path* on a character and identity check.

    ``"."``/``""`` naming *cwd* itself is a supported contract here (a tool
    listing "the project root" is a legitimate request). The shared primitive
    treats a self-referential result as invalid, matching its delete-oriented
    callers, so that one case is handled in this function rather than by
    relaxing the primitive for every caller.

    A path that leads through a link of *cwd* to another computer the person did
    not say yes to is refused before anything resolves it (``data_guard.far_share``).
    Unless a link on the way leads to another computer, *cwd* is taken as a plain
    path, so that every local link is followed.
    """
    if path in (".", ""):
        return cwd.resolve()
    from ..data_guard import allowed_shares, far_share, follow_links
    # The links are read on the text that is opened below, without the blanks around it.
    named = path.strip()
    full = os.path.join(str(cwd), named)
    share = None if pathsafe.is_unc_or_device_path(named) else far_share(full, cwd)
    if share is not None:
        raise PermissionError(f"'{path}' leads to another computer and is not followed." if share
                              else f"'{path}' goes through more links than are followed.")
    try:
        local = follow_links(full, str(cwd), allowed_shares(full))[1] is None
    except (OSError, ValueError):
        local = False
    if local:
        cwd = Path(cwd)
    try:
        found = pathsafe.confined_absolute_or_under(cwd, path)
    except pathsafe.OtherName as e:
        raise PermissionError(
            f"'{path}' leads to something in the working directory under another name than its "
            f"own, such as a link or a short name. Write its own path, as list_dir shows it. ({e})") from e
    except ValueError as e:
        raise PermissionError(
            f"'{path}' resolves outside the working directory '{cwd.resolve()}'. "
            f"All file operations must stay within the project root. ({e})"
        ) from e
    _refuse_name_in_old_encoding(cwd.resolve(), found)
    return found


# Directory names a restricted (scoped-key) coder session may not create, or
# create or change anything inside, at any depth of the project.
RESTRICTED_UNWRITABLE_DIRS: frozenset[str] = frozenset({".localcoder", ".git"})

RESTRICTED_UNWRITABLE_MESSAGE = (
    "a .localcoder or .git directory holds this project's coder or repository "
    "configuration, and a restricted session cannot create or change anything "
    "inside one, through a link to one, or through a hard link to any file")

# File names a restricted session may not create or change at any depth of the
# project: the project memory later coder sessions inject.
RESTRICTED_UNWRITABLE_FILES: frozenset[str] = frozenset({"localcoder.md"})

RESTRICTED_UNWRITABLE_FILE_MESSAGE = (
    "LOCALCODER.md is the project memory later coder sessions read, and a "
    "restricted session cannot create or change it")


RESTRICTED_CONFIGURED_MEMORY_MESSAGE = (
    "this file is the project memory named by memory_file in the project "
    "config, which later coder sessions read, and a restricted session cannot "
    "create or change it")


def _is_configured_memory(cwd: Path, resolved: Path,
                          walk_memo: Optional[dict]) -> bool:
    """Whether *resolved* is the project config's ``memory_file`` (configured,
    trusted or not; a refused value names no file)."""
    if walk_memo is not None and "memory" in walk_memo:
        configured = walk_memo["memory"]
    else:
        from ..memory import configured_memory_path
        configured, _ = configured_memory_path(cwd)
        if walk_memo is not None:
            walk_memo["memory"] = configured
    if configured is None:
        return False
    if os.path.normcase(str(resolved)) == os.path.normcase(str(configured)):
        return True
    try:
        return os.path.samefile(resolved, configured)
    except OSError:
        return False


def unwritable_file_name(name: str) -> bool:
    """Whether the file name *name* folds onto a ``RESTRICTED_UNWRITABLE_FILES``
    entry (case-insensitively, ignoring trailing dots and spaces)."""
    return str(name).rstrip(" .").casefold() in RESTRICTED_UNWRITABLE_FILES


# Largest .git or commondir file followed; git accepts the same size.
_GIT_POINTER_MAX_BYTES = 1 << 20


def unwritable_component(parts) -> Optional[str]:
    """The first of *parts* naming a ``RESTRICTED_UNWRITABLE_DIRS`` entry, or None.

    Matches case-insensitively and ignoring trailing dots and spaces, the
    spellings Windows folds onto the same directory name."""
    for part in parts:
        if str(part).rstrip(" .").casefold() in RESTRICTED_UNWRITABLE_DIRS:
            return str(part)
    return None


def _is_link(path) -> bool:
    """Whether *path* is a symlink or an NTFS junction (not followed)."""
    if os.path.islink(path):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction and isjunction(path))


def _local_target(base: Path, named: str) -> Optional[Path]:
    """*named* joined onto *base* when relative, then resolved.

    None when *named* is empty or a UNC, device or mapped network drive path;
    such a path is never resolved. A ``\\\\?\\X:`` prefix is read as the plain
    drive path ``X:``."""
    if named[:4] in ("\\\\?\\", "//?/") and named[5:6] == ":":
        named = named[4:]
    if (not named or pathsafe.is_unc_or_device_path(named)
            or pathsafe.is_mapped_network_drive(named)):
        return None
    return (base / named).resolve()


def _read_pointer(pointer_file: Path, prefix: str) -> Optional[str]:
    """The path *pointer_file* names after *prefix* (``"gitdir:"`` for a
    ``.git`` file, ``""`` for a ``commondir`` file), read the way git reads it:
    the whole file, trailing whitespace removed.

    None when *pointer_file* is not a regular file, is larger than
    ``_GIT_POINTER_MAX_BYTES`` or does not start with *prefix*. Raises
    ``OSError`` when it is a file that cannot be read."""
    if not pointer_file.is_file():
        return None
    with open(pointer_file, "rb") as fh:
        data = fh.read(_GIT_POINTER_MAX_BYTES + 1)
    if len(data) > _GIT_POINTER_MAX_BYTES:
        return None
    text = data.decode("utf-8", errors="replace").rstrip()
    if not text.startswith(prefix):
        return None
    return text[len(prefix):].strip()


def _protected_entry_targets(entry: Path) -> list[Path]:
    """The folders *entry*, a path named like a ``RESTRICTED_UNWRITABLE_DIRS``
    entry, redirects to.

    For a link: what it points at. For a ``.git`` file: the folder its
    ``gitdir:`` line names. Then the folder named by the ``commondir`` file of
    that folder, or of *entry* itself when it is a directory. UNC, device and
    mapped network drive targets are left out (see :func:`_local_target`).
    Raises ``OSError`` when *entry* cannot be inspected."""
    found: list[Path] = []
    gitdir: Optional[Path] = None
    if _is_link(entry):
        gitdir = _local_target(entry.parent, os.readlink(entry))
        if gitdir is not None:
            found.append(gitdir)
    elif entry.is_file():
        named = _read_pointer(entry, "gitdir:")
        gitdir = _local_target(entry.parent, named) if named else None
        if gitdir is not None:
            found.append(gitdir)
    elif entry.is_dir():
        gitdir = entry
    if gitdir is not None:
        named = _read_pointer(gitdir / "commondir", "")
        common = _local_target(gitdir, named) if named else None
        if common is not None:
            found.append(common)
    return found


def _reachable_by_name(directory: Path) -> bool:
    """Whether an entry of *directory* can be looked up by name (the directory
    can be traversed even when it cannot be listed)."""
    for name in sorted(RESTRICTED_UNWRITABLE_DIRS):
        try:
            os.lstat(directory / name)
        except FileNotFoundError:
            continue
        except OSError:
            return False
        return True
    return True


def unwritable_redirects(cwd_resolved: Path) -> tuple[Path, ...]:
    """Every folder a ``RESTRICTED_UNWRITABLE_DIRS`` entry of the project at
    *cwd_resolved* redirects to, at any depth.

    Walks the project without following links and without entering a matching
    entry, collecting :func:`_protected_entry_targets` of each matching entry.
    A subdirectory that cannot be listed is skipped, and logged at debug
    level, only when its entries cannot be looked up by name either.

    Raises ``OSError`` when the project root cannot be listed, a matching entry
    cannot be inspected, or a subdirectory cannot be listed but its entries can
    still be looked up by name.
    """
    isjunction = getattr(os.path, "isjunction", None)
    found: list[Path] = []
    stack = [cwd_resolved]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                entries = list(it)
        except OSError as e:
            if current == cwd_resolved or _reachable_by_name(current):
                raise
            log.debug("restricted write check skipped unreachable %s: %s", current, e)
            continue
        for entry in entries:
            if entry.name.rstrip(" .").casefold() in RESTRICTED_UNWRITABLE_DIRS:
                found.extend(_protected_entry_targets(Path(entry.path)))
            elif (entry.is_dir(follow_symlinks=False) and not entry.is_symlink()
                    and not (isjunction and isjunction(entry.path))):
                stack.append(Path(entry.path))
    return tuple(found)


def inside_unwritable_dir(cwd_resolved: Path, resolved: Path,
                          redirects: Optional[tuple[Path, ...]] = None) -> bool:
    """Whether the already-resolved *resolved* lies inside a
    ``RESTRICTED_UNWRITABLE_DIRS`` directory of the project at *cwd_resolved*.

    True when a component below the project root names one, or when *resolved*
    lies inside a folder such an entry anywhere in the project redirects to
    (:func:`unwritable_redirects`; pass *redirects* to reuse one walk across
    many checks). An ``OSError`` from the walk counts as inside. False for a
    path outside the project.
    """
    try:
        rel = resolved.relative_to(cwd_resolved).parts
    except ValueError:
        return False
    if unwritable_component(rel) is not None:
        return True
    if redirects is None:
        try:
            redirects = unwritable_redirects(cwd_resolved)
        except OSError:
            return True
    return any(resolved.is_relative_to(target) for target in redirects)


def has_other_hard_link(resolved: Path) -> bool:
    """Whether *resolved* is an existing file that has another name (a hard
    link). False when it does not exist; an ``OSError`` while checking counts
    as True."""
    try:
        st = os.stat(resolved, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return stat.S_ISREG(st.st_mode) and st.st_nlink > 1


def restricted_write_refusal(cwd: Path, path: str, *,
                             walk_memo: Optional[dict] = None) -> Optional[str]:
    """Why a restricted session must refuse to write the model-named *path*,
    or None when it may.

    Refused: a path whose own components relative to *cwd* name a
    ``RESTRICTED_UNWRITABLE_DIRS`` entry (checked before anything collapses
    ``a/../.localcoder/x`` or a backslash-separated spelling); a file named, or
    resolving to a file named, a ``RESTRICTED_UNWRITABLE_FILES`` entry; a location
    :func:`_confine` resolves inside one, or inside a folder such an entry
    anywhere in the project redirects to; an existing file with another hard
    link; the file the project config's ``memory_file`` names; and any path when
    the project walk itself fails. A path ``_confine``
    refuses is not reported here: the write tool refuses it on its own.

    *walk_memo*, when given, holds the outcome of the project walk, so the
    paths of one tool call share a single walk.
    """
    raw = Path(str(path).replace("\\", "/"))
    lexical: tuple = raw.parts
    if raw.is_absolute():
        lexical = ()
        for anchor in (cwd, cwd.resolve()):
            try:
                lexical = raw.relative_to(anchor).parts
                break
            except ValueError:
                continue
    if unwritable_component(lexical) is not None:
        return RESTRICTED_UNWRITABLE_MESSAGE
    if raw.parts and unwritable_file_name(raw.parts[-1]):
        return RESTRICTED_UNWRITABLE_FILE_MESSAGE
    try:
        resolved = _confine(cwd, str(path))
    except PermissionError:
        return None
    if unwritable_file_name(resolved.name):
        return RESTRICTED_UNWRITABLE_FILE_MESSAGE
    if _is_configured_memory(cwd, resolved, walk_memo):
        return RESTRICTED_CONFIGURED_MEMORY_MESSAGE
    cwd_resolved = cwd.resolve()
    if walk_memo is not None and "outcome" in walk_memo:
        outcome = walk_memo["outcome"]
    else:
        try:
            outcome = unwritable_redirects(cwd_resolved)
        except OSError as e:
            outcome = e
        if walk_memo is not None:
            walk_memo["outcome"] = outcome
    if isinstance(outcome, OSError):
        return ("the project could not be checked for .localcoder or .git links "
                f"({outcome}), and a restricted session cannot write until it can")
    redirects = outcome
    if (inside_unwritable_dir(cwd_resolved, resolved, redirects)
            or has_other_hard_link(resolved)):
        return RESTRICTED_UNWRITABLE_MESSAGE
    return None


def restricted_unwritable(cwd: Path, path: str) -> bool:
    """Whether a restricted session must refuse to write the model-named *path*
    (:func:`restricted_write_refusal` returns a reason)."""
    return restricted_write_refusal(cwd, path) is not None


@dataclass
class SubprocessResult:
    """Outcome of one :func:`run_subprocess` call.

    A completed process sets *returncode*/*stdout*/*stderr* (``ok`` is
    ``returncode == 0``). A timeout sets *timed_out* and carries whatever the
    process produced before the kill in *stdout*/*stderr* - possibly bytes even
    in text mode (a CPython ``TimeoutExpired`` quirk) - pass the result straight
    to :func:`_partial_on_timeout` to format it. A launch failure sets
    *not_found* (missing executable) or *error* (any other exception); *ok* is
    always False for either. A run stopped for printing nothing for its
    *idle_timeout* sets *timed_out* and *idle_timed_out*.
    """
    ok: bool
    returncode: Optional[int] = None
    stdout: object = ""
    stderr: object = ""
    timed_out: bool = False
    not_found: bool = False
    error: Optional[str] = None
    cancelled: bool = False
    idle_timed_out: bool = False


def platform_shell(command: str) -> Union[list, str]:
    """The launchable form of *command* run through the platform shell.

    Returns a STRING on Windows and an argument LIST on POSIX, because that is
    what each platform needs to receive the command line UNCHANGED - and this is
    the one definition of that, so no caller has to rediscover it.

    On POSIX an argv list is handed to ``execv`` verbatim, so ``/bin/sh -c`` plus
    the command as one element already arrives intact.

    On Windows it must NOT be ``["cmd", "/C", command]``. ``subprocess`` renders
    an argv list with :func:`subprocess.list2cmdline`, which escapes every
    embedded quote MSVCRT-style as ``\\"`` - syntax ``cmd.exe`` does not speak -
    so a quoted path, the normal way to pass a path containing spaces, reaches
    cmd mangled and cannot be opened. Pre-compensating is not possible:
    list2cmdline turns EVERY quote into ``\\"``, so no list element can put a
    bare quote on the command line. A command STRING is passed to
    ``CreateProcess`` verbatim instead, so cmd applies its own quoting rules to
    exactly what was written.

    The string is ``cmd /S /C "<command>"``. Without ``/S``, ``cmd /C`` strips
    the first and last quote of the line whenever it starts with a quote and
    holds more than two, so a command beginning with a quoted program path
    reaches cmd with its quotes eaten. With ``/S`` cmd removes exactly the one
    outer pair added here, and *command* reaches cmd byte for byte.
    """
    if sys.platform == "win32":
        return 'cmd /S /C "' + command + '"'
    return ["/bin/sh", "-c", command]


def shell_name() -> str:
    """The shell :func:`platform_shell` starts: ``cmd.exe`` on Windows, else the
    program ``/bin/sh`` is, by its resolved name when it is a link
    (``/bin/sh (dash)``)."""
    form = platform_shell("")
    if isinstance(form, str):
        return form.split()[0] + ".exe"
    shell = form[0]
    real = os.path.basename(os.path.realpath(shell))
    return shell if real == os.path.basename(shell) else f"{shell} ({real})"


def system_name() -> str:
    """The operating system commands run on: ``Windows``, ``Linux``, ``macOS``,
    or what ``platform.system()`` reports."""
    import platform
    name = platform.system() or sys.platform
    return {"Darwin": "macOS"}.get(name, name)


def shell_facts(file_tools: Iterable[str] = ()) -> str:
    """The text that tells the model the system its commands run on and the
    shell that runs them; then, when *file_tools* (names of the coder's own
    tools for finding, listing and reading files) is not empty, to use those
    instead of a command; and on Windows which commands to use there."""
    text = (f"Commands run on {system_name()}, through {shell_name()} unless a "
            f"plain command names a program found on the PATH.")
    tools = list(file_tools)
    if tools:
        named = tools[0] if len(tools) == 1 else ", ".join(tools[:-1]) + " and " + tools[-1]
        text += f" To find, list or read files, use {named}, not a command."
    if sys.platform == "win32":
        text += (" Use Windows commands (dir, type, findstr, where, copy, del) and "
                 "cmd.exe syntax: Unix commands such as ls, cat, grep, head or "
                 "rm -rf are missing unless installed, and find is a different "
                 "Windows program.")
    return text


COMMAND_OUTPUT_FALLBACK = "oem" if sys.platform == "win32" else "utf-8"


def command_env(env: Optional[dict] = None) -> dict:
    """The environment of a command the coder runs: ``user_command_env(env)``,
    the mark of ``config.coder_command_mark``, and ``PYTHONIOENCODING=utf-8`` on
    Windows when neither ``PYTHONIOENCODING`` nor ``PYTHONUTF8`` is set in it, so
    a Python program writes its standard streams into localm's pipes as UTF-8.
    ``open()`` and every other default of the program are left as they are."""
    from localm.config import approved_command_home, coder_command_mark, user_command_env
    env = {**user_command_env(env), **approved_command_home(), **coder_command_mark()}
    if sys.platform == "win32" and not {"PYTHONIOENCODING", "PYTHONUTF8"} & {
            k.upper() for k in env}:
        env["PYTHONIOENCODING"] = "utf-8"
    return env


def _decode_piece(data: bytes, final: bool) -> tuple[str, bytes]:
    """*data* as text, and the bytes of an unfinished UTF-8 character at its end
    (empty when *final*). UTF-8 when the bytes are valid UTF-8, else the
    whole piece in ``COMMAND_OUTPUT_FALLBACK`` (the OEM code page on Windows,
    which cmd.exe and console programs write into a pipe) with any byte that
    has no character there replaced."""
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    try:
        text = decoder.decode(data, final)
    except UnicodeDecodeError:
        return data.decode(COMMAND_OUTPUT_FALLBACK, "replace"), b""
    return text, decoder.getstate()[0]


def _decode_line(line: bytes) -> str:
    """A whole line *line* as UTF-8 when it is valid UTF-8, else in
    ``COMMAND_OUTPUT_FALLBACK`` with any byte that has no character there
    replaced."""
    try:
        return line.decode("utf-8")
    except UnicodeDecodeError:
        return line.decode(COMMAND_OUTPUT_FALLBACK, "replace")


class CommandOutputDecoder:
    """Incremental decoder of a command's output pipe: each line is UTF-8 when
    it is valid UTF-8, else ``COMMAND_OUTPUT_FALLBACK``. Text up to the last
    complete character is returned at once; only an unfinished UTF-8 character
    waits for the next chunk."""

    def __init__(self) -> None:
        self._pending = b""

    def decode(self, chunk: bytes, final: bool = False) -> str:
        data = self._pending + chunk
        whole = codecs.getincrementaldecoder("utf-8")("strict")
        try:
            text = whole.decode(data, final)
        except UnicodeDecodeError:
            pass
        else:
            self._pending = whole.getstate()[0]
            return text
        parts = data.split(b"\n")
        out = [_decode_line(line + b"\n") for line in parts[:-1]]
        tail, self._pending = _decode_piece(parts[-1], final)
        out.append(tail)
        return "".join(out)


def decode_command_output(raw: bytes | bytearray) -> str:
    """*raw*, a command's whole output, decoded as :class:`CommandOutputDecoder`
    does."""
    return CommandOutputDecoder().decode(bytes(raw), final=True)


# How often a running subprocess is checked against its cancel token.
_CANCEL_POLL_SECONDS = 0.25

# Longest a finished or killed process's output pipes are waited on.
_DRAIN_SECONDS = 1.0


def _kill_tree(proc) -> None:
    """Kill *proc* and every process it started, so a shell-routed command's
    real process dies with its shell instead of running on and holding the
    output pipes open. Best-effort at every step; never raises."""
    children = []
    try:
        import psutil
        children = psutil.Process(proc.pid).children(recursive=True)
    except Exception:
        pass
    if sys.platform == "win32":
        from localm import sysprog as _sysprog
        try:
            subprocess.run([_sysprog.require("taskkill"), "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=10)
        except Exception:
            pass
    for child in children:
        try:
            child.kill()
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def run_subprocess(
    argv_or_cmd: Union[list, str],
    cwd: Path,
    *,
    timeout: Optional[float],
    shell_wrap: bool = False,
    env: Optional[dict] = None,
    cancel: Optional[Callable[[], bool]] = None,
    idle_timeout: Optional[float] = None,
    stdin: Optional[IO[bytes]] = None,
) -> SubprocessResult:
    """
    Run a subprocess, capturing stdout+stderr as text with a timeout.

    *timeout* is the wall-clock limit in seconds, or None for none. With
    *idle_timeout* the process is also killed once it has written nothing to
    stdout or stderr and its process tree has used no CPU time for that many
    seconds; the result then has *timed_out* and *idle_timed_out* set. *stdin* is
    an open file the process reads as its input, or None for no input.

    *argv_or_cmd* is an argument list, run directly, unless *shell_wrap* is
    true - then it must be a command STRING, routed through the platform
    shell by :func:`platform_shell` so shell operators (pipes, redirects,
    ``&&``) work. An already-routed caller (``tools/shell.py:_shell_argv``) may
    also pass the string that function returns for the Windows shell route; a
    bare string is a raw Windows command line, never a POSIX one.

    On a timeout, the process's captured stdout/stderr up to the kill is
    preserved on the result, not dropped - format it for display with
    :func:`_partial_on_timeout`. *cancel*, when given, is polled while the
    process runs; once it answers True the process is killed and the result
    carries ``cancelled=True`` plus the output captured so far. This is the
    canonical subprocess-execution primitive for the coder's tools/shell.py,
    tools/git.py, and cli/goal.py.

    Output collection never outlives the process by more than
    :data:`_DRAIN_SECONDS`: a descendant that left the process tree and kept
    the output pipes open cannot stretch a timeout, a cancel or a normal exit;
    the result then carries the output read so far.
    """
    argv = platform_shell(argv_or_cmd) if shell_wrap else argv_or_cmd
    from ..leftovers import Command
    env = command_env(env)
    command = Command(env, argv, cwd)
    try:
        result = _run_cancellable(argv, cwd, timeout=timeout, env=env, cancel=cancel,
                                  idle_timeout=idle_timeout, stdin=stdin,
                                  started=command.started)
        command.code = result.returncode
    finally:
        command.ended()
    said = result.stderr
    if result.returncode not in (None, 0) and isinstance(said, str):
        from localm import sysprog
        hint = sysprog.folder_hint(sysprog.quoted_names(said), cwd)
        if hint:
            result.stderr = f"{said}\n{hint}"
    return result


def _read_pipe(stream, sink: _PipeSink, last_output: Optional[list] = None) -> None:
    """Give everything *stream* yields to *sink* until EOF or a read error;
    each chunk stamps ``last_output[0]`` with the time it arrived."""
    try:
        while True:
            chunk = stream.read1(65536)
            if not chunk:
                return
            sink.add(chunk)
            if last_output is not None:
                last_output[0] = time.monotonic()
    except (OSError, ValueError):
        return


def _decode_output(raw: bytearray) -> str:
    """Decode captured pipe bytes (:func:`decode_command_output`) with
    universal newlines."""
    return decode_command_output(raw).replace(
        "\r\n", "\n").replace("\r", "\n")


class _PipeSink:
    """What is kept of one pipe: its first and its last *half* bytes. After
    :meth:`take`, which returns them decoded, nothing more is kept."""

    def __init__(self, half: int = MAX_TOTAL_CHARS // 2) -> None:
        self._half, self._cut, self._taken = half, 0, False
        self._head, self._tail = bytearray(), bytearray()
        self._lock = threading.Lock()

    def add(self, chunk: bytes) -> None:
        with self._lock:
            if self._taken:
                return
            room = max(self._half - len(self._head), 0)
            self._head += chunk[:room]
            self._tail += chunk[room:]
            extra = len(self._tail) - self._half
            if extra > 0:
                del self._tail[:extra]
                self._cut += extra

    def take(self) -> str:
        with self._lock:
            head, tail, cut = self._head, self._tail, self._cut
            self._head, self._tail, self._taken = bytearray(), bytearray(), True
        if not cut:
            head += tail
            return _decode_output(head)
        return f"{_decode_output(head)}\n... [{cut} bytes not kept] ...\n{_decode_output(tail)}"


def _drain(proc, readers, sinks) -> tuple[str, str]:
    """Collect the output of an exited or killed *proc* within _DRAIN_SECONDS.

    Each pipe is closed only once its reader thread has finished; a reader
    still blocked on a pipe held open by an escaped descendant is left to end
    on its own (it is a daemon thread) and the output read so far is returned.
    """
    deadline = time.monotonic() + _DRAIN_SECONDS
    for t in readers:
        t.join(max(0.0, deadline - time.monotonic()))
    for stream, t in zip((proc.stdout, proc.stderr), readers, strict=True):
        if not t.is_alive():
            try:
                stream.close()
            except Exception:
                pass
    return sinks[0].take(), sinks[1].take()


def _reap(proc) -> None:
    """Wait for a killed *proc* to be collected, bounded by _DRAIN_SECONDS."""
    try:
        proc.wait(timeout=_DRAIN_SECONDS)
    except Exception:
        pass


# Seconds between two samples of a run's process-tree CPU time while an idle
# limit is set.
_CPU_SAMPLE_SECONDS = 1.0


def _tree_cpu_seconds(pid: int) -> Optional[float]:
    """The CPU time (user plus system, seconds) the process *pid* and all its
    descendants have used so far, or None when it cannot be read (and for pid 0,
    which is the system itself, never a child)."""
    if pid <= 0:
        return None
    try:
        import psutil
        root = psutil.Process(pid)
        total = 0.0
        for proc in [root, *root.children(recursive=True)]:
            try:
                times = proc.cpu_times()
                total += times.user + times.system
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total
    except Exception:
        return None


def _run_cancellable(argv, cwd: Path, *, timeout: Optional[float], env: Optional[dict],
                     cancel: Optional[Callable[[], bool]],
                     idle_timeout: Optional[float] = None,
                     stdin: Optional[IO[bytes]] = None,
                     started: Callable[[int], None] = lambda pid: None) -> SubprocessResult:
    """The body of :func:`run_subprocess`: the process is polled every
    _CANCEL_POLL_SECONDS against *cancel* (when given) and killed the moment it
    answers True, at *timeout* (None: no wall-clock limit), or after
    *idle_timeout* seconds without output and without the process tree using CPU
    time, keeping the output captured so far.

    stdout and stderr are read by daemon threads, so the wait on the process
    never depends on the pipes reaching EOF. Without *stdin* it
    is the null device: the process never reads the coder's terminal. *started* is
    called with the pid."""
    try:
        proc = subprocess.Popen(
            argv, cwd=str(cwd), stdin=subprocess.DEVNULL if stdin is None else stdin,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
        )
    except FileNotFoundError as e:
        return SubprocessResult(ok=False, not_found=True, error=str(e))
    except Exception as e:
        return SubprocessResult(ok=False, error=str(e))
    started(proc.pid)

    sinks = (_PipeSink(), _PipeSink())
    last_output = [time.monotonic()]
    readers = [
        threading.Thread(target=_read_pipe, args=(stream, sink, last_output), daemon=True)
        for stream, sink in zip((proc.stdout, proc.stderr), sinks, strict=True)
    ]
    for t in readers:
        t.start()

    deadline = None if timeout is None else time.monotonic() + timeout
    cpu_seen = _tree_cpu_seconds(proc.pid) if idle_timeout is not None else None
    next_cpu_sample = time.monotonic() + _CPU_SAMPLE_SECONDS
    try:
        while True:
            now = time.monotonic()
            if idle_timeout is not None and now >= next_cpu_sample:
                next_cpu_sample = now + _CPU_SAMPLE_SECONDS
                cpu_now = _tree_cpu_seconds(proc.pid)
                if cpu_now is not None and cpu_seen is not None and cpu_now > cpu_seen + 0.05:
                    last_output[0] = now
                if cpu_now is not None:
                    cpu_seen = cpu_now
            remaining = _CANCEL_POLL_SECONDS if deadline is None else deadline - now
            idle = idle_timeout is not None and now - last_output[0] >= idle_timeout
            if remaining <= 0 or idle:
                _kill_tree(proc)
                _reap(proc)
                stdout, stderr = _drain(proc, readers, sinks)
                return SubprocessResult(
                    ok=False, timed_out=True, idle_timed_out=idle and remaining > 0,
                    stdout=stdout, stderr=stderr)
            if cancel is not None and cancel():
                _kill_tree(proc)
                _reap(proc)
                stdout, stderr = _drain(proc, readers, sinks)
                return SubprocessResult(
                    ok=False, cancelled=True, stdout=stdout, stderr=stderr)
            try:
                proc.wait(timeout=min(remaining, _CANCEL_POLL_SECONDS))
            except subprocess.TimeoutExpired:
                continue
            break
    except Exception as e:
        _kill_tree(proc)
        _reap(proc)
        _drain(proc, readers, sinks)
        return SubprocessResult(ok=False, error=str(e))
    except BaseException:
        _kill_tree(proc)
        _reap(proc)
        _drain(proc, readers, sinks)
        raise

    stdout, stderr = _drain(proc, readers, sinks)
    return SubprocessResult(
        ok=(proc.returncode == 0), returncode=proc.returncode,
        stdout=stdout, stderr=stderr,
    )
