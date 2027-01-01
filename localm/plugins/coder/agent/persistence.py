# SPDX-License-Identifier: AGPL-3.0-or-later
"""Durable + in-session state: project-map build, the resume checkpoint
(save/load/clear/resume + path resolution), the changed-files tracker, the
cumulative session diff, and undo. Mixed into Agent."""

from __future__ import annotations

import base64
import dataclasses
import datetime
import difflib
import json
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

import localm.plugins.coder.agent as _agent
from localm.debuglog import logger
from localm.storekit import atomic_write, replace_file
from localm import textfile
from ..indexer import ProjectMap
from ..audit import SessionMode
from ..data_guard import YES_IN_TERMINAL, YES_ON_PAGE, far_share
from ..backends.record import ProviderRecord
from ..diffutil import unified_diff_lines
from ..run_end import FINISHED, TESTS_FAIL, end_in, verdict
from ..said import ours_to_save, restore, restore_ours, sent, to_save
from ..said_paths import told
from ..tools.base import because
from .checkpoint import (
    _checkpoint_path_for, _derive_title, _index_deadline,
    _legacy_home_checkpoint_path_for,
    _project_map_path_for, _read_checkpoint, list_checkpoints,
    migrate_legacy_checkpoint, pick_resume_entry, prune_finished_checkpoints,
    STATE_FINISHED,
    STATE_INTERRUPTED, checkpoint_state,
)


def _spawned_by(agent, job) -> bool:
    """True for a background job whose child agent *agent* spawned; a job with
    no child agent counts as anyone's."""
    child = getattr(job, "child", None)
    if child is None:
        return True
    return getattr(child, "parent", None) is agent


def _restore_durable_notes(raw) -> list[str]:
    """The durable-notes list from a checkpoint's ``durable_notes`` value:
    string entries only, each defanged and cut to the note length cap, the
    newest ``_MAX_DURABLE_NOTES`` kept. Anything else restores as ``[]``."""
    from .context import _MAX_DURABLE_NOTES, _clean_note
    if not isinstance(raw, list):
        return []
    notes = [n for n in (_clean_note(item, strip_marker=False)
                         for item in raw if isinstance(item, str)) if n]
    return notes[-_MAX_DURABLE_NOTES:]


def _restore_pinned_requests(raw) -> list[str]:
    """The pinned user requests from a checkpoint's ``pinned_requests`` value:
    non-empty string entries, each cut to the request length cap, the newest
    ``_MAX_PINNED_REQUESTS`` kept. Anything else restores as ``[]``."""
    from .context import _MAX_PINNED_REQUEST_CHARS, _MAX_PINNED_REQUESTS
    if not isinstance(raw, list):
        return []
    items = [r.strip()[:_MAX_PINNED_REQUEST_CHARS] for r in raw if isinstance(r, str)]
    return [r for r in items if r][-_MAX_PINNED_REQUESTS:]


def is_created_and_deleted(entry: dict) -> bool:
    """True for a :meth:`_PersistenceMixin.changed_files` entry of a file this
    session created and that is gone again. An entry without an ``exists``
    key counts as existing."""
    return bool(entry.get("created")) and entry.get("exists") is False


def drop_created_and_deleted(entries: list[dict]) -> list[dict]:
    """*entries* without the files this session created and deleted again:
    nothing is left of them to review."""
    return [f for f in entries if not is_created_and_deleted(f)]


def with_both(base: bytes, first: bytes, second: bytes, whole: bool = False) -> bytes:
    """*base* with the changes of *first*, and with those of *second* that touch none of these lines, with the line
    endings of *first*; *first* itself where it has two kinds of them. With *whole* no change of *second* that leaves
    fewer lines counts."""
    ending = b"\r\n" if b"\r\n" in first else b"\n"
    if first.replace(b"\r\n", b"\n").replace(b"\n", ending) != first:
        return first
    lines = base.replace(b"\r\n", b"\n").split(b"\n")

    def changes(text: bytes) -> list[tuple[int, int, list[bytes]]]:
        new = text.replace(b"\r\n", b"\n").split(b"\n")
        return [(start, end, new[a:b]) for tag, start, end, a, b in
                difflib.SequenceMatcher(None, lines, new).get_opcodes() if tag != "equal"]
    ours = changes(first)
    theirs = [(start, end, new) for start, end, new in changes(second)
              if not any(start <= last and begin <= end for begin, last, _ in ours) and not (whole and len(new) < end - start)]
    for start, end, new in sorted([*ours, *theirs], key=lambda change: change[0], reverse=True):
        lines[start:end] = new
    return ending.join(lines)


class _PersistenceMixin:
    if TYPE_CHECKING:
        # Set by Agent (core.py), which this class is mixed into.
        cwd: Path
        mode: Any
        restricted: bool
        _audit: Any
        _session_tests: Any
        _changed_by_checks: list[tuple[str, bool, tuple[str, ...]]]
        def _bytes_now(self, path: str) -> bytes | None: ...
        def _data_hidden(self) -> Optional[Callable[[Path], bool]]: ...

        def _writes_were_tested(self) -> None: ...
        def _emit(self, event_type: str, **data) -> None: ...
        def _instruction_inputs(self) -> str: ...
        def _keeps_something(self) -> bool: ...
        def _provider_record(self) -> Optional[ProviderRecord]: ...

        @property
        def disabled_tools(self) -> frozenset: ...

        _nothing_to_learn: bool
        _by_commands: dict[str, object]
        _files_seen: dict[str, object] | None
        def _cancel_check(self) -> bool: ...
        def _has_shell_jobs(self) -> bool: ...
        _jobs_over: set
        _looks: int
        job_owner: Any
        _unrecorded: list[str]

    _activated_tools: frozenset
    _activated_lock: threading.Lock

    def _created_files(self) -> list[str]:
        """The paths of the files this session created that are still there."""
        return [f["path"] for f in self.changed_files() if f.get("created") and f.get("exists")]

    def changed_files(self) -> list[dict]:
        """
        Files this session has written, with change counts.

        Each entry: ``{path, writes, created, exists, last_tool}`` where
        *created* means the file did not exist before this session touched it
        and *exists* is its current on-disk state (False = since deleted).

        The files patch mode captured a diff for are listed after them, each
        with ``captured: True``: nothing was written to those, so ``created``
        is False. Logic that depends on what is on disk (the verify gate, the
        session record) leaves them out.
        """
        # Snapshot first - the GUI reads this from another thread while the
        # agent loop may be inserting entries.
        written = dict(self._changed_files)
        out = self._changed_files_of(written)
        for key, entry in sorted(dict(getattr(self, "_captured_files", {})).items()):
            if key in written:
                continue
            out.append({
                "path": key, "writes": entry["writes"], "created": False,
                "exists": far_share(self.cwd / key, self.cwd) is not None or (self.cwd / key).is_file(),
                "last_tool": entry["last_tool"], "captured": True,
            })
        return out

    def net_changed_files(self) -> list[dict]:
        """:meth:`changed_files` without the files this session created and
        deleted again. A file that existed before the run and is now deleted
        stays: that is a change to review."""
        return drop_created_and_deleted(self.changed_files())

    def created_and_deleted_files(self) -> list[str]:
        """Paths this session created and that are gone again."""
        return sorted(f["path"] for f in self.changed_files()
                      if is_created_and_deleted(f))

    def _changed_files_of(self, snapshot: dict) -> list[dict]:
        """:meth:`changed_files` entries for *snapshot*, a copy of
        ``_changed_files``."""
        out = []
        for key in sorted(snapshot):
            e = snapshot[key]
            abs_path = (self.cwd / key)
            out.append({
                "path": key,
                "writes": e["writes"],
                "created": e["original"] is None,
                # A link to another computer is there and is not looked behind.
                "exists": far_share(abs_path, self.cwd) is not None or abs_path.is_file(),
                "last_tool": e["last_tool"],
            })
        return out

    # A side larger than this is not diffed: its line counts are reported as None.
    _STATS_MAX_BYTES = 2_000_000

    def changed_file_stats(self, limit: Optional[int] = None) -> list[dict]:
        """:meth:`changed_files` entries with line counts against each file's
        first-seen original.

        Each entry adds ``added`` and ``removed`` (ints: lines a cumulative
        unified diff adds and removes; a created file counts every line as
        added, a deleted one every original line as removed), or None for both
        when either side is over ``_STATS_MAX_BYTES``, the current file cannot
        be read or leads to another computer, or the entry comes after the first *limit* entries (None: no
        limit). Never raises."""
        snapshot = dict(self._changed_files)   # cross-thread read safety
        out = []
        for n, entry in enumerate(self._changed_files_of(snapshot)):
            raw = snapshot[entry["path"]]
            added = removed = None
            if (limit is not None and n >= limit) or far_share(self.cwd / entry["path"], self.cwd) is not None:
                out.append({**entry, "added": None, "removed": None})
                continue
            try:
                original = raw["original"]
                abs_path = self.cwd / entry["path"]
                if entry["exists"]:
                    size = abs_path.stat().st_size
                    new_text = (textfile.decode(abs_path.read_bytes())
                                if size <= self._STATS_MAX_BYTES else None)
                else:
                    new_text = ""
                if new_text is not None and (
                        original is None or len(original) <= self._STATS_MAX_BYTES):
                    old_text = (textfile.decode(original)
                                if original is not None else "")
                    added = removed = 0
                    matcher = difflib.SequenceMatcher(
                        None, textfile.lines(old_text, keepends=True),
                        textfile.lines(new_text, keepends=True))
                    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                        if tag in ("replace", "delete"):
                            removed += i2 - i1
                        if tag in ("replace", "insert"):
                            added += j2 - j1
            except Exception:
                added = removed = None
            out.append({**entry, "added": added, "removed": removed})
        return out

    def session_diff(self, path: Optional[str] = None) -> str:
        """
        Cumulative unified diff of everything this session changed.

        Compares each tracked file's first-seen original content against its
        current on-disk state - so three successive edits to one file show as
        one combined diff. Pass *path* for a single file, None for all.
        Returns "" when nothing was changed (or the path is untracked).
        """
        snapshot = dict(self._changed_files)   # cross-thread read safety
        keys = [path] if path else sorted(snapshot)
        parts: list[str] = []
        for key in keys:
            entry = snapshot.get(key)
            if entry is None:
                continue
            original = entry["original"]
            old_text = (textfile.decode(original)
                        if original is not None else "")
            abs_path = (self.cwd / key)
            if far_share(abs_path, self.cwd) is not None:
                parts.append(f"{key}: not compared, it is behind a link that is not followed.\n")
                continue
            try:
                new_text = (textfile.decode(abs_path.read_bytes())
                            if abs_path.is_file() else "")
            except Exception:
                new_text = ""
            diff = "".join(unified_diff_lines(
                old_text, new_text,
                f"a/{key}" if original is not None else "/dev/null",
                f"b/{key}" if new_text else "/dev/null",
            ))
            if diff:
                parts.append(diff)
        return "\n".join(parts)

    def _record_changed_file(self, path_arg: str, old_content: bytes | None,
                             tool: str) -> None:
        """Track a successful file write in the changed-files map."""
        abs_path = (self.cwd / path_arg).resolve()
        try:
            key = abs_path.relative_to(self.cwd.resolve()).as_posix()
        except ValueError:
            key = str(abs_path)
        entry = self._changed_files.get(key)
        if entry is None:
            self._changed_files[key] = {
                "original": old_content, "writes": 1, "last_tool": tool,
            }
        else:
            entry["writes"] += 1
            entry["last_tool"] = tool

    def _in_this_folder(self) -> list:
        """This agent and those that started it, as far as they work in the same folder."""
        found: list = []
        agent = self
        while agent is not None:
            found += [agent] if agent.cwd == self.cwd else []
            agent = getattr(agent, "parent", None)
        return found

    def _bytes_of_own_files(self) -> dict[str, bytes]:
        """``{path: content}`` of the files these agents changed, without those that cannot be read."""
        return {key: held for agent in self._in_this_folder()
                for key in agent._changed_files if (held := self._bytes_now(key)) is not None}

    def _keep_apart(self, check: str, build: bool, files: list[str], held: dict[str, bytes]) -> None:
        """Take in that *files* (relative to the folder) changed while the *check* of the project ran, with *build*
        through its build. The change is no change of the agent: for a file the agent had changed before, with the content in *held*, the text
        that an undo brings back and the one the list of changes compares with get it too, except where it touches lines
        the agent changed; an undo brings back every line that the check left out. *held* is brought up to date."""
        for agent in self._in_this_folder():
            agent._changed_by_checks.append((check, build, tuple(files)))
        for file in files:
            path = (self.cwd / file).resolve()
            if file not in held or (now := self._bytes_now(file)) is None:
                continue
            before, held[file] = held[file], now
            for agent in self._in_this_folder():
                kept = [(entry, "old_content") for entry in agent._undo_stack if entry["path"] == path]
                kept += [(agent._changed_files[file], "original")] if file in agent._changed_files else []
                for entry, name in kept:
                    if entry[name] is not None:
                        entry[name] = with_both(before, entry[name], held[file], whole=name == "old_content")

    def _absorb_child_state(self, child, label: str = "") -> None:
        """Fold a spawned child agent's changed-files, error trace, test runs and
        confirmation denials into this parent.

        A child from ``spawn_agent`` shares this cwd but is never ``close()``d, so
        without this its delegated file changes and failures would never reach an
        episode. Merging them here lets the parent's single close-time episode
        cover the delegated work too. Best-effort: called guarded, so bookkeeping
        never breaks the tool."""
        from .constants import _MAX_ERROR_TRACE
        for key, centry in getattr(child, "_changed_files", {}).items():
            pentry = self._changed_files.get(key)
            if pentry is None:
                # Keep the child's first-seen original so session_diff() shows the
                # full change; copy so later parent edits do not mutate the child.
                self._changed_files[key] = dict(centry)
            else:
                pentry["writes"] = pentry.get("writes", 0) + centry.get("writes", 0)
                if centry.get("last_tool"):
                    pentry["last_tool"] = centry["last_tool"]
        self._by_commands = {**getattr(child, "_by_commands", {}), **self._by_commands}
        self._unrecorded += getattr(child, "_unrecorded", [])
        child_errors = getattr(child, "_error_trace", None)
        if child_errors:
            self._error_trace.extend(child_errors)
            if len(self._error_trace) > _MAX_ERROR_TRACE:
                self._error_trace = self._error_trace[-_MAX_ERROR_TRACE:]
        if tests := getattr(child, "_session_tests", None):
            self._session_tests.take_over(tests)
            if getattr(child, "_last_test_run_at", 0) > self._last_test_run_at:
                self._last_test_run, self._last_test_run_at = child._last_test_run, child._last_test_run_at
                if self._session_tests.last_run and self._session_tests.last_run[0] == "passed" and not (
                        self._session_tests.moved(self._session_tests.last_began, code=True)):
                    self._writes_were_tested()
        self._absorb_child_denials(child, label)

    def _absorb_child_denials(self, child, label: str = "") -> None:
        """Fold a child's confirmation denials (``_denied_unconfirmed``) into
        this run's record; see ``_absorb_denials``. Parent thread only."""
        self._absorb_denials(
            list(getattr(child, "_denied_unconfirmed", None) or []), label)

    def _absorb_denials(self, denied: list, label: str = "") -> None:
        """Fold *denied* entries (``(tool name, key, reason)`` as recorded on
        a child) into this run's record, each tool name prefixed
        ``sub-agent:``, so the parent's outcome reports them. The keys are
        prefixed too, so a parent call never clears a child's denial. Parent
        thread only."""
        if not denied:
            return
        prefix = f"sub-agent {label}:" if label else "sub-agent:"
        with self._denied_lock:
            self._denied_unconfirmed.extend(
                (f"{prefix}{name}", f"{prefix}{key}", reason)
                for name, key, reason in denied)

    def _drain_background_agents(self) -> list:
        """Fold finished background sub-agents into this parent and describe them.

        Called at the TOP of the parent's turn, on the PARENT's own thread: the
        worker thread never touches parent state, so ``_changed_files`` /
        ``_error_trace`` keep the single-threaded invariant every other writer
        relies on, and absorption happens at a deterministic point rather than
        whenever a thread happened to finish. A lock would make the mutation
        atomic but NOT ordered - it could still interleave with the parent's own
        ``_track_write`` mid-turn, so ``session_diff()`` and the close-time
        episode could observe a half-absorbed view.

        Returns one note per finished job for the caller to put in front of the
        model. Best-effort: bookkeeping must never break the turn.
        """
        from .constants import _MAX_ERROR_TRACE
        try:
            from ..background import get_registry
            registry = get_registry()
            owner = getattr(self, "job_owner", None)
            # Only the jobs THIS agent spawned: a background child shares its
            # parent's owner id and must not consume its siblings' completions.
            finished = registry.drain_finished(
                kind="agent", owner=owner, select=lambda job: _spawned_by(self, job))
        except Exception:
            return []

        # Completions the registry had to evict ahead of this drain.
        # Reported, because absorption is drain-only: an evicted child's summary,
        # branch and diff are unrecoverable.
        #
        # Its OWN try, AFTER the drain: drain_finished CONSUMES (it marks the batch
        # drained), so a failure inside the same try would discard completions that
        # were already handed over.
        try:
            lost = registry.take_dropped_undrained("agent", owner=owner)
        except Exception:
            lost = 0

        notes: list[str] = []
        if lost:
            notes.append(
                f"WARNING: {lost} background sub-agent completion(s) were "
                "discarded before this turn could collect them, so their "
                "results are lost. Re-run that work if you still need it.")
        for st in finished:
            try:
                job_id = st.get("id", "?")
                label = st.get("label", "sub-agent")
                result = st.get("result") or {}
                state = st.get("state", "done")
                job = registry.get(job_id)

                # ERROR TRACE ONLY. The child ran in its OWN worktree, so its
                # _changed_files keys are relative to a tree this parent does not
                # have; merging them would make session_diff() resolve them against
                # the PARENT's cwd. Errors carry no path, so that half stays valid.
                child = getattr(job, "child", None) if job is not None else None
                child_errors = getattr(child, "_error_trace", None)
                if child_errors:
                    self._error_trace.extend(child_errors)
                    if len(self._error_trace) > _MAX_ERROR_TRACE:
                        self._error_trace = self._error_trace[-_MAX_ERROR_TRACE:]
                if child is not None:
                    self._absorb_child_denials(child, label)

                # Did the child actually succeed? A job reaches state done
                # whenever its thread returned, and run_task RETURNS a failure
                # message rather than raising, so done alone covers a child that
                # hit max_turns or tripped its circuit breaker. The child records
                # its own verdict in the payload (background.py); the live child
                # object is the fallback when the payload carries no verdict.
                end = end_in(result, child)
                if state == "failed" and not st.get("error"):
                    status = "error"
                elif state != "done":
                    status = state
                else:
                    status = {FINISHED: "ok", TESTS_FAIL: TESTS_FAIL}.get(end, "error")

                # A POINTER to the child's work, never a merge into the parent's
                # own change map, for the same reason.
                branch = result.get("branch")
                if branch:
                    from .. import delegated as _delegated
                    _delegated.record(self, _delegated.DelegatedChangeSet(
                        label=label,
                        branch=branch,
                        file_count=result.get("file_count", 0),
                        source="background",
                        status=status,
                        base=result.get("base", ""),
                        diff=result.get("diff", ""),
                    ))

                if st.get("error"):
                    notes.append(
                        f"Background sub-agent '{label}' ({job_id}) FAILED: "
                        f"{st['error']}")
                else:
                    body = result.get("summary") or "(no output)"
                    where = (f" Its changes are committed on branch '{branch}' "
                             f"({result.get('file_count', 0)} file(s)) and are NOT "
                             "in your working tree.") if branch else ""
                    # Say plainly how it ended. The summary text states it.
                    from localm.textguard import compose, untrusted_span
                    notes.append(compose(
                        "Background sub-agent '", untrusted_span(label),
                        f"' ({job_id}) {verdict(end)} "
                        f"{result.get('turns', 0)} turn(s).{where}\n\n", body))

                for w in (st.get("warnings") or []):
                    notes.append(f"  (warning from {job_id}: {w})")
                if result.get("cleanup_warning"):
                    notes.append(
                        f"  (cleanup warning from {job_id}: "
                        f"{result['cleanup_warning']})")
            except Exception:
                # One malformed job must not cost the others their absorption.
                continue
        return notes

    def _look_at_files(self, ran: bool = False) -> bool:
        """Look at the files of the project, and keep in ``_by_commands`` those that changed since
        the last look: with *ran*, right after a command ended, or when a background job or what
        a command left running ran since then, or may have. A file that is again as it was before
        them is dropped. Whether any changed; False too when it cannot be
        told: after a stop, or in a folder with too many files, which is not looked at again."""
        if not self._looks:
            return False
        from .. import leftovers
        from ..jobs_run import run_jobs, runs
        from ..predone_checks import Watch, _Stopped
        watch = self._in_this_folder()[-1].__dict__.setdefault("_lint_watch", Watch())
        last, unsettled = self._files_seen, leftovers.pending(self.job_owner)
        found, problem = run_jobs(self) if self._has_shell_jobs() else ([], "")
        jobs = unsettled or bool(problem) or any(rec.get("id") not in self._jobs_over for rec in found)
        self._jobs_over = {rec.get("id") for rec in found if not runs(rec)}
        try:
            now = self._files_seen = watch.look(self.cwd, self._cancel_check if last is None and not ran else None)
            self._looks -= now is None
        except _Stopped:
            now = self._files_seen = None
        if last is None or now is None or not (ran or jobs):
            if last is not None and now is None and found and "run_shell_background" not in self._unrecorded:
                self._unrecorded.append("run_shell_background")
            return False
        changed = [file for file in last.keys() | now.keys() if last.get(file) != now.get(file)]
        for file in changed:
            if self._by_commands.setdefault(file, last.get(file)) == now.get(file):
                del self._by_commands[file]
        if changed and not ran and self._unrecorded.count("run_shell_background") == 1:
            self._unrecorded.remove("run_shell_background")
        return bool(changed)

    def _git_status_map(self) -> dict[str, str] | None:
        """Map of dirty path -> 2-char ``git status --porcelain`` code in cwd, or
        None when cwd is not a git work tree or git is unavailable. Best-effort
        helper for episodic change detection - never raises. The code lets the
        caller tell an untracked new file (``??``) from a tracked edit so the diff
        can be built correctly."""
        from ..tools.git import repo_runs_programs, run_git
        try:
            if repo_runs_programs(self.cwd):
                return None
            r = run_git(("status", "--porcelain", "-z", "--", "."), self.cwd, timeout=10)
            above = run_git(("rev-parse", "--show-prefix"), self.cwd, timeout=10)
        except Exception:
            return None
        if any(done.not_found or done.error is not None or done.returncode != 0 for done in (r, above)):
            return None      # not a git work tree, or git unavailable
        out: dict[str, str] = {}
        entries = iter(str(r.stdout or "").split("\0"))
        for entry in entries:
            if len(entry) < 4:
                continue
            code, p = entry[:2], entry[3:].removeprefix(str(above.stdout or "").strip("\r\n"))
            if "R" in code or "C" in code:       # the old name follows as an entry of its own
                next(entries, None)
            if p:
                out[p] = code
        return out

    def _git_status_paths(self) -> frozenset[str] | None:
        """The set of dirty (changed/untracked) paths at cwd, or None when cwd is
        not a git work tree. The pre-shell baseline for episodic change detection."""
        m = self._git_status_map()
        return None if m is None else frozenset(m)

    def _git_delta_diff(self, paths: list, status: dict) -> str:
        """A unified diff SCOPED to *paths* (this session's detected delta), so a
        pre-existing dirty file OUTSIDE the delta never leaks into the work log.

        Tracked edits among the delta come from ``git diff HEAD -- <paths>`` (a
        pathspec, not the whole tree); untracked new files (``??``, which
        ``git diff`` omits entirely) get a capped content snapshot appended so the
        session's actual output still appears. Best-effort - '' on any failure."""
        from ..tools.git import repo_runs_programs, run_git
        parts: list[str] = []
        tracked = [p for p in paths if status.get(p, "") != "??"]
        if tracked:
            for argv in (("diff", "HEAD", "--", *tracked),
                         ("diff", "--", *tracked)):
                try:
                    r = None if repo_runs_programs(self.cwd) else run_git(argv, self.cwd, timeout=15)
                except Exception:
                    r = None
                if r is not None and r.returncode == 0 and r.error is None:
                    if r.stdout:
                        parts.append(str(r.stdout))
                    break
        for p in paths:
            if status.get(p, "") != "??":
                continue
            fp = self.cwd / p
            try:
                if fp.is_file():
                    text = textfile.read_text(fp)[:4000]
                    body = "".join("+" + ln + "\n" for ln in textfile.lines(text))
                    parts.append(f"--- /dev/null\n+++ b/{p}\n{body}")
            except Exception:
                pass          # unreadable/binary new file: skip its snapshot
        return "\n".join(p for p in parts if p)

    def _detect_shell_changes(self) -> tuple[list[dict], str]:
        """Best-effort detection of files changed via run_shell (git apply, a
        formatter, codegen) that the write-tool tracker never recorded.

        Returns ``(changed_files_list, unified_diff)``, or ``([], "")`` when no
        run_shell ran, cwd is not a git work tree, or nothing new changed since the
        pre-shell baseline. BOTH the file list and the diff are scoped to THIS
        session by subtracting the baseline captured before the first run_shell, so
        a pre-existing dirty tree is not misattributed."""
        if not self._shell_baseline_captured or self._git_baseline is None:
            return [], ""
        current = self._git_status_map()
        if current is None:
            return [], ""
        delta = sorted(set(current) - self._git_baseline - (
            {file for *_, files in self._changed_by_checks for file in files} - {*self._changed_files}))
        if not delta:
            return [], ""
        # Only `path` is consumed by the reflection; the other fields match the
        # changed_files() dict shape (created is True for an untracked new file,
        # "??").
        changed = [{
            "path": p,
            "writes": 1,
            "created": current.get(p, "") == "??",
            "exists": (self.cwd / p).is_file(),
            "last_tool": "run_shell",
        } for p in delta]
        from localm.debuglog import logger
        logger.debug("episodic memory: %d file(s) detected via git after a "
                     "shell-driven session", len(delta))
        return changed, self._git_delta_diff(delta, current)

    def undo_list(self) -> list[dict]:
        """The undo stack, most recent first: ``[{tool, path}, ...]``."""
        return [{"tool": e["tool"], "path": str(e["path"])}
                for e in reversed(self._undo_stack)]

    def _build_project_map(self, cwd: Path) -> ProjectMap:
        """Index the project with a config-driven deadline, and surface a one-line
        note when a large tree is slow or truncated so a session started on a huge
        root shows progress instead of appearing to hang.

        Tries the cross-session cache first, falling back to a full walk when
        there is nothing usable to reconcile. Either way, the RESULT is persisted
        for the next session: a fresh build() leaves a cache the next session can
        reconcile from, and a reconciled-from-cache map is re-saved too, so this
        session's own edits (captured in-memory via refresh_file()/mark_dirty())
        are what the NEXT session reconciles against, not a stale earlier
        snapshot.

        Makes exactly ONE call into ProjectMap: the cache lookup is folded inside
        build() rather than being a second classmethod call here.

        No-op cache in privacy mode - the cache records this project's file paths
        and extracted symbol names, the same promise save_checkpoint() below makes
        about the conversation. cache_path=None makes build() do a fresh in-memory
        walk with no cache read or write.

        A restricted session whose folder holds localm's data folder builds the
        map without it, with no cache read or write."""
        # Live attribute lookup, so a patched agent.ProjectMap is honoured.
        ProjectMap = _agent.ProjectMap
        import time
        hidden = self._data_hidden()
        cache_path = (None if self.mode == SessionMode.PRIVACY or hidden is not None
                      else _project_map_path_for(cwd))
        t0 = time.monotonic()
        if hidden is None:
            pm = ProjectMap.build(cwd, deadline_s=_index_deadline(), cache_path=cache_path)
        else:
            pm = ProjectMap.build(cwd, deadline_s=_index_deadline(), cache_path=cache_path,
                                  hidden=hidden)
        took = time.monotonic() - t0
        if pm.truncated or took > 2.0:
            unindexed = getattr(pm, "unindexed_paths", None)
            extra = len(unindexed) if isinstance(unindexed, set) else 0
            counted = f"; {extra} more counted by directory" if extra else ""
            suffix = (f" (large project - index truncated{counted}; the agent can "
                      "still tree / outline_file / search_files)" if pm.truncated else "")
            source = "from cache" if getattr(pm, "from_cache", False) else "scanned"
            self._emit("info",
                       text=f"Indexed {pm.file_count()} files ({source}) "
                            f"in {took:.1f}s{suffix}")
        return pm

    @property
    def _checkpoint_path(self) -> Path:
        # Session data lives under HOME, not in the project tree. Keyed on THIS
        # agent's own stable checkpoint id, not the project alone - see
        # _checkpoint_path_for.
        return _checkpoint_path_for(self.cwd, self._checkpoint_id)

    @property
    def _legacy_home_checkpoint_path(self) -> Path:
        return _legacy_home_checkpoint_path_for(self.cwd)

    def _checkpoint_writable(self) -> bool:
        """Whether this session may write a checkpoint: not in privacy mode, not
        with a shared key, not as a sub-agent."""
        return (self.mode != SessionMode.PRIVACY
                and not getattr(self, "restricted", False)
                and getattr(self, "parent", None) is None)

    def save_checkpoint(self) -> bool:
        """Persist current conversation state so it can be resumed later.

        No-op (returns True) with a shared key, for a sub-agent and in privacy
        mode - the checkpoint contains the
        full conversation, which privacy mode promises never to write to
        disk. The task list rides along in the same file and is therefore
        covered by the same promise: in privacy mode it stays in memory
        only.

        Never raises. Returns False when the write itself failed (already
        logged at WARNING); a caller that needs to surface that condition
        checks the return value, and every other caller can keep ignoring
        it exactly as before."""
        if not self._checkpoint_writable():
            return True
        data = {
            "version": 1,
            # "finished" once the last run ended normally, "interrupted" while a
            # run is cut short or has not ended (finish_checkpoint sets it).
            "state": STATE_FINISHED if self.__dict__.get("_run_finished") else STATE_INTERRUPTED,
            # When this file was written, whichever state it holds (the key
            # name predates finished checkpoints).
            "interrupted_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "turns": self._turns,
            "total_tokens": self._total_tokens,
            # A short display title for a resume listing - captured once, from the
            # RAW first task/message text before any episodic-memory preamble is
            # prepended (see _session_title's capture sites in loop.py). Re-derived
            # from the same stored source on every save rather than only at
            # first-save, so an older checkpoint missing this field still gets a
            # real title the next time it is saved.
            "title": _derive_title(self._session_title),
            "messages": [sent(m) for m in self._messages],
            # What the person typed of them (said.py). An older build ignores it.
            "said": to_save(self._messages),
            # LocaLM's own lines in the model's messages (said.py). An older build ignores it.
            "ours": ours_to_save(self._messages),
            # The model's own task list (tools/tasks.py). An older build ignores
            # the extra key, and an older checkpoint restores as no todos.
            "todos": self.get_todos(),
            # Plan mode, so a resumed session is still read-only until its plan
            # is approved. An older checkpoint restores as plan mode off.
            "plan_mode": bool(self._plan_mode),
            # The switch "run nothing". An older checkpoint restores as off.
            "run_nothing": self._run_nothing,
            "nothing_to_learn": self._nothing_to_learn,
            # Outside content was read. An older checkpoint restores as "yes".
            "read_outside": self._read_outside,
            # The tools search_tools activated, so a resumed native-tools session
            # declares the schemas its restored conversation already relies on.
            "activated_tools": sorted(getattr(self, "_activated_tools", ())),
            # Pointers to work delegated children COMMITTED on their own branches.
            # The branches are durable; this keeps the pointer to them durable too,
            # so a resumed session still shows the footer. The change-sets are
            # small, frozen and JSON-shaped so they can ride along here.
            "delegated": [
                dataclasses.asdict(cs)
                for cs in (getattr(self, "_delegated", None) or [])
            ],
            # The changed-files tracker (GUI "files changed" / session_diff), so a
            # server restart or GUI reconnect mid-session keeps every prior write's
            # record. Each entry's "original" is the pre-change snapshot (bytes, or
            # None for a newly-created file), base64-encoded because JSON has no
            # bytes type.
            "changed_files": {
                key: {
                    "original": (base64.b64encode(entry["original"]).decode("ascii")
                                 if entry.get("original") is not None else None),
                    "writes": entry.get("writes", 1),
                    "last_tool": entry.get("last_tool", "unknown"),
                }
                for key, entry in self._changed_files.items()
            },
            "pending_undo_notes": list(self.__dict__.get("_pending_undo_notes", [])),
            "durable_notes": list(getattr(self, "_durable_notes", [])),
            "pinned_requests": list(getattr(self, "_pinned_requests", [])),
            "pinned_requests_dropped": int(getattr(self, "_pinned_requests_dropped", 0) or 0),
        }
        if page := self.__dict__.get("page"):
            # What the page showed (kept_page.kept). An older build ignores it.
            try:
                data["page"] = page.kept_events()
            except Exception:
                logger.warning("the steps the page showed are not saved with "
                               "this conversation", exc_info=True)
        record = self.__dict__.get("_provider_rec")
        if record is not None and record.items and not record._stale:
            data["provider_record"] = {"inputs": self._instruction_inputs(),
                                       "record": record.to_dict()}
        p = self._checkpoint_path
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            # ASCII: a file name that is not valid Unicode is kept as it is.
            atomic_write(p, json.dumps(data, indent=2))
        except Exception:
            logger.warning("save_checkpoint: failed to persist %s", p, exc_info=True)
            return False
        return True

    def finish_checkpoint(self) -> None:
        """A run ended normally: keep the conversation as a FINISHED
        checkpoint, so ``--resume`` and the GUI's "Continue last session"
        continue it, and prune the project's oldest finished ones beyond the
        newest few (never one that is live).

        Privacy mode, a restricted (scoped-key) session and a sub-agent write
        nothing and delete nothing: a file this agent resumed from disk stays as
        it was. A save that fails removes this agent's file, so the interrupted
        state left from earlier in this run is never resumed as if it were
        current."""
        self.__dict__["_run_finished"] = True
        if not (self._checkpoint_writable() and self._messages):
            return
        try:
            saved = self.save_checkpoint()
        except Exception:
            logger.warning("finish_checkpoint: saving the finished session "
                           "raised", exc_info=True)
            saved = False
        if saved:
            prune_finished_checkpoints(self.cwd, self._checkpoint_id)
            return
        self.clear_checkpoint()

    def clear_checkpoint(self) -> None:
        """Remove THIS agent's own saved checkpoint - its own per-session id under
        HOME, plus the legacy single file (a project can only ever have ONE). It
        does NOT reach any OTHER session's per-id checkpoint - see
        _checkpoint_path_for. A restricted session removes only its own per-id
        file, never the legacy one.

        Best-effort per path: a delete that fails is LOGGED at warning and does
        not raise, so this returning is not by itself proof the checkpoint is
        gone."""
        paths = [self._checkpoint_path]
        if not getattr(self, "restricted", False):
            paths.append(self._legacy_home_checkpoint_path)
        for p in paths:
            try:
                p.unlink(missing_ok=True)
            except Exception as e:
                # Non-fatal: this is cleanup riding on OTHER work, so raising would
                # misreport that work.
                #
                # Not silent either: a checkpoint that outlives a clear can be
                # adopted by a later session the user believes is gone. WARNING,
                # not debug, so it reaches the always-on recent-activity ring a bug
                # report dumps (that ring is INFO+).
                from localm.debuglog import logger
                logger.warning(
                    "coder: could not clear checkpoint %s: %s; it remains on "
                    "disk and a later session may resume from it", p, e)

    def load_checkpoint(self, checkpoint_id: Optional[str] = None) -> dict | None:
        """
        Read a saved checkpoint for this cwd, or None if none is found.

        *checkpoint_id* is None (the default) to load the MOST RECENT checkpoint,
        the zero-argument continue-where-I-left-off behaviour, unaffected by
        several sessions being able to coexist in the same project. Pass a
        specific id (from list_checkpoints()) to resume a particular one instead
        of the newest.

        On success this sets self._checkpoint_id, so a LATER save_checkpoint()
        writes back to the SAME file the resumed conversation came from, rather
        than minting a fresh one on every save - including when the checkpoint
        came from the legacy single file, which is migrated into the per-session
        layout as part of this same load (see migrate_legacy_checkpoint). Explicit-id
        lookups never fall back to it.
        """
        if checkpoint_id is not None:
            data = _read_checkpoint(_checkpoint_path_for(self.cwd, checkpoint_id))
            if data is not None:
                self._checkpoint_id = checkpoint_id
            return data
        picked = pick_resume_entry(list_checkpoints(self.cwd))
        if picked is not None:
            data = _read_checkpoint(_checkpoint_path_for(self.cwd, picked["id"]))
            if data is not None:
                self._checkpoint_id = picked["id"]
                return data
        data = _read_checkpoint(self._legacy_home_checkpoint_path)
        if data is not None:
            self._checkpoint_id = migrate_legacy_checkpoint(
                self.cwd, self._legacy_home_checkpoint_path, data)
        return data

    def resume_session(self, checkpoint_id: Optional[str] = None) -> dict | None:
        """Load a saved session (the newest, or *checkpoint_id*) and restore it
        into this agent. The one entry point the CLI ``--resume``, the REPL
        ``/resume`` and the GUI's "Continue last session" all use. Returns the
        checkpoint data, or None when there is nothing to resume."""
        data = self.load_checkpoint(checkpoint_id)
        if data is not None:
            self.resume_checkpoint(data)
        return data

    def resume_checkpoint(self, data: dict) -> None:
        """Restore agent state from a checkpoint dict.

        This is the restore step of :meth:`resume_session` (the REPL /resume,
        the CLI resume flag and the GUI session all go through it), so
        restoring the task list here is what makes it survive a pause/resume
        everywhere. The file is plain user-writable JSON, so the todos go back
        through normalize_todos rather than being trusted as-is.

        A finished session stays finished until its next run starts; the audit
        log records that the conversation continues a finished run."""
        from ..tools.tasks import normalize_todos
        from .checkpoint import _first_user_text
        self.__dict__["_run_finished"] = checkpoint_state(data) == STATE_FINISHED
        self.__dict__["_continues_finished"] = self.__dict__["_run_finished"]
        if self.__dict__["_run_finished"]:
            self._audit.notice(
                "resumed_finished_run",
                "continues a finished run: " + str(data.get("title") or "(untitled session)"))
        from .context import _MAX_PINNED_REQUEST_CHARS
        self._messages, self._answers = data["messages"], []
        restore(self._messages, data.get("said"), data.get("pinned_requests"),
                data.get("pinned_requests_dropped"), _MAX_PINNED_REQUEST_CHARS)
        restore_ours(self._messages, data.get("ours"))
        self._turns        = data.get("turns", len(self._messages))
        self._total_tokens = data.get("total_tokens", 0)
        # Keep the restored session's own title stable across resume plus a later
        # save: the guard in loop.py's run_task/chat only sets this once per Agent,
        # so a fresh Agent being resumed into needs it seeded here or its NEXT
        # instruction would retitle the whole session. Falls back to re-deriving
        # from the messages for a checkpoint with no title field;
        # load_checkpoint()'s migration path already backfills it.
        self._session_title = data.get("title") or _first_user_text(self._messages)
        self.set_todos(normalize_todos(data.get("todos")))
        if data.get("plan_mode") is True and "exit_plan_mode" not in self.disabled_tools:
            self._plan_mode = True
        self._run_nothing = self._run_nothing or data.get("run_nothing") is True
        self._nothing_to_learn = self._nothing_to_learn or data.get("nothing_to_learn") is True
        self._read_outside = data.get("read_outside") is not False or (
            self._read_outside and self._keeps_something())
        self._restore_activated_tools(data.get("activated_tools"))
        self._restore_record(data.get("provider_record"))
        self._restore_delegated(data.get("delegated"))
        self._restore_changed_files(data.get("changed_files"))
        raw_notes = data.get("pending_undo_notes")
        self.__dict__["_pending_undo_notes"] = (
            [n for n in raw_notes if isinstance(n, str)]
            if isinstance(raw_notes, list) else [])
        self._durable_notes = _restore_durable_notes(data.get("durable_notes"))
        self._pinned_requests = _restore_pinned_requests(data.get("pinned_requests"))
        dropped = data.get("pinned_requests_dropped")
        self._pinned_requests_dropped = (dropped if isinstance(dropped, int)
                                         and not isinstance(dropped, bool) and dropped > 0
                                         else 0)
        self._pinned_requests_dropped = min(10**6, self._pinned_requests_dropped)
        self._compact_futile = False
        self._server_compacted = False
        self._usage_base = None

    def _restore_record(self, raw) -> None:
        """Restore the provider's record from a checkpoint. A record of another
        provider, or none, leaves a new one to start from the restored history; a
        change of the instructions since the save starts it again."""
        self.__dict__.pop("_provider_rec", None)
        new = self._provider_record()
        if new is None or not isinstance(raw, dict):
            return
        record = ProviderRecord.from_dict(raw.get("record"), new.api)
        if record is None:
            return
        if raw.get("inputs") != self._instruction_inputs():
            record.invalidate()
        self.__dict__["_provider_rec"] = record

    def _restore_activated_tools(self, raw) -> None:
        """Restore the search_tools activations from a checkpoint: only string
        names of tools registered now are kept; anything else (a missing key,
        a non-list, an unknown name) restores as no activation."""
        registry = _agent.TOOL_REGISTRY
        names = raw if isinstance(raw, list) else []
        with self._activated_lock:
            self._activated_tools = frozenset(
                n for n in names if isinstance(n, str) and n in registry)

    def _restore_changed_files(self, raw) -> None:
        """Rebuild the changed-files tracker from a checkpoint.

        The file is plain user-writable JSON (same posture as _restore_delegated):
        each entry is filtered to the expected shape and skipped if it does not
        fit, rather than trusted as-is. A checkpoint with no "changed_files" key
        at all passes *raw* as None, and this leaves the tracker empty.
        """
        restored: dict[str, dict] = {}
        if isinstance(raw, dict):
            for key, entry in raw.items():
                if not isinstance(key, str) or not isinstance(entry, dict):
                    continue
                original_b64 = entry.get("original")
                try:
                    original = (base64.b64decode(original_b64)
                                if original_b64 is not None else None)
                except Exception:
                    continue   # corrupt encoding: drop this entry, not the resume
                writes = entry.get("writes", 1)
                if not isinstance(writes, int):
                    writes = 1
                last_tool = entry.get("last_tool", "unknown")
                if not isinstance(last_tool, str):
                    last_tool = "unknown"
                restored[key] = {"original": original, "writes": writes,
                                 "last_tool": last_tool}
        self._changed_files = restored

    def _restore_delegated(self, raw) -> None:
        """Rebuild the delegated-work pointers from a checkpoint.

        The file is plain user-writable JSON, so each entry is filtered to the
        dataclass's own fields and skipped if it does not fit, rather than
        splatted in and trusted - the same posture normalize_todos takes.

        NOTE ON IN-FLIGHT JOBS: a background sub-agent itself does NOT survive
        here, and nothing pretends it does. Its thread dies with the
        process, so a resumed session records no job id for it - there is no
        orphaned reference that silently resolves to nothing. What survives is
        what is genuinely durable: the branch its committed work sits on.
        """
        from ..delegated import DelegatedChangeSet
        if not isinstance(raw, list):
            return
        fields = {f.name for f in dataclasses.fields(DelegatedChangeSet)}
        restored = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                restored.append(DelegatedChangeSet(
                    **{k: v for k, v in item.items() if k in fields}))
            except Exception:
                continue          # a malformed entry must not break the resume
        if restored:
            self._delegated = restored

    def _undo_one(self, entry: dict) -> tuple[str, bool]:
        """Revert a single undo-stack entry. Returns (description, ok)."""
        path: Path = entry["path"]
        old: bytes | None = entry["old_content"]
        try:
            share = far_share(path, self.cwd)
            if share is not None:
                # A yes covers the computers the question about links names, and no other.
                from ..hook_trust import link_shares
                yes_at = YES_ON_PAGE if self.__dict__.get("page") else YES_IN_TERMINAL
                where = f"; {yes_at}" if share.lower() in link_shares(self.cwd) else ""
                what = "is now a link to another computer" if share else "goes through more links than are followed"
                return (f"not restored: {path} {what}{where}", False)
            if old is None:
                # File didn't exist before - delete it
                if path.exists():
                    path.unlink()
                return f"deleted {path} (file was new)", True
            path.parent.mkdir(parents=True, exist_ok=True)
            note = replace_file(path, old)
            lines = len(textfile.lines(textfile.decode(old)))
            return (f"restored {path} ({lines} lines)" + (f" [not atomic] {note}" if note else ""),
                    True)
        except Exception as e:
            return f"FAILED to restore {path}: {e}", False

    def undo(self) -> str | None:
        """
        Revert the last undoable file operation (write_file, edit_file,
        edit_files, patch_file, edit_notebook_cell).

        A multi-file call (edit_files) pushes one stack entry PER FILE but is a
        single operation, so all entries sharing its call id are reverted
        together.

        Returns a human-readable summary of what was restored, or None if the
        undo stack is empty.
        """
        if not self._undo_stack:
            return None
        entry = self._undo_stack.pop()
        tool: str = entry["tool"]
        call_id = entry.get("call_id")
        group = [entry]
        # An entry with no call id is never grouped (single-file tools, and any
        # entry that never recorded one).
        if call_id is not None:
            while self._undo_stack and self._undo_stack[-1].get("call_id") == call_id:
                group.append(self._undo_stack.pop())

        parts, failures = [], []
        for item in group:
            desc, ok = self._undo_one(item)
            if self.restricted:
                desc = told(desc, self.cwd)
            (parts if ok else failures).append(desc)

        if len(group) == 1 and not failures:
            summary = f"Undid {tool}: {parts[0]}"
        else:
            summary = (f"Undid {tool}: {len(parts)} of {len(group)} file(s) - "
                       + "; ".join(parts))
            if failures:
                # A partial undo must never read as a complete one.
                summary += ("\nWARNING: the undo did NOT fully succeed: "
                            + "; ".join(failures)
                            + " - these files still hold the change.")
        self._emit("undone", call_id=entry.get("step"), text=summary,
                   why=because("undone_partly") if failures else because("undone"))
        self._tell_agent_of_undo(tool, parts, failures)
        return summary

    def _tell_agent_of_undo(self, tool: str, parts: list[str],
                            failures: list[str]) -> None:
        """Add a note to the conversation saying the user undid *tool*, so the
        model does not go on from the undone state."""
        lines = [f"[undo] The user undid your {tool} call: " + "; ".join(parts + failures)
                 + "."]
        if failures:
            lines.append("The files named FAILED still hold your change.")
        lines.append("What you changed there is no longer in place unless it says "
                     "FAILED. Read the file again before you rely on its content or "
                     "report it as done.")
        pending = self.__dict__.setdefault("_pending_undo_notes", [])
        pending.append(" ".join(lines))
        self.save_checkpoint()

    def _with_pending_undo_notes(self, content):
        """*content* with the notes of undos made since the last user message in
        front of it, which are then cleared. The notes ride inside the next
        user message so the conversation never holds two user messages in a row."""
        pending = self.__dict__.get("_pending_undo_notes")
        if not pending:
            return content
        from localm.textguard import compose
        notes = "\n".join(pending)
        pending.clear()
        return compose(notes, "\n\n", content)
