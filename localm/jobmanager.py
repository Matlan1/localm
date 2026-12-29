# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Background jobs for the GUI: model pulls and image generation.

A job wraps a ``localm`` CLI subprocess. Its stdout/stderr lines are pushed
onto a queue that the web layer streams to the browser as SSE. Subprocesses
run without a TTY, so interactive prompts fall back to their non-interactive
defaults.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from localm import livefeed as _livefeed
from localm.cancellation import Cancelled
from localm import selfcmd
from localm.model_manager import PROGRESS_SENTINEL

# Bound on the replay backlog; a subscriber's queue holds it plus the latest frame.
_HISTORY_MAX = 10_000

# The width (COLUMNS) a job's subprocess lays its output out for: wider than any sentence of
# localm, so none is wrapped, while a frame or a rule, drawn at this width, stays small.
UNWRAPPED_COLUMNS = "2000"

#: Event type carrying one live-view frame. Only the most recent is kept.
FRAME_EVENT = "frame"

def frame_event(preview: dict) -> dict:
    """The ``frame`` event for one media-job preview (``{"step", "steps",
    "png"}``, PNG bytes). The job keeps only the latest frame and never
    persists it, so a preview exists in memory and on the wire to the page that
    is watching, in every session mode."""
    import base64
    return {"type": FRAME_EVENT, "mime": "image/png", "step": preview.get("step"),
            "steps": preview.get("steps"),
            "data": base64.b64encode(preview["png"]).decode("ascii")}


# Every status a job can hold. "interrupted" means the server stopped while the
# operation was in flight, so its outcome is unknown; "failed" means the work
# itself failed; "cancelled" means someone stopped it.
_JOB_STATUSES = ("running", "done", "failed", "cancelled", "interrupted")


def _safe_put(q: asyncio.Queue, event: dict) -> None:
    """Push onto a subscriber's queue, evicting the oldest entry on overflow
    instead of blocking or raising. Runs on the event loop via
    call_soon_threadsafe, so it must not block."""
    try:
        q.put_nowait(event)
    except asyncio.QueueFull:
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
        try:
            q.put_nowait(event)
        except asyncio.QueueFull:
            pass


class JobCancelled(Cancelled):
    """Raised by ``Job.raise_if_cancelled`` inside a cancelled job's own work."""


@dataclass
class Job:
    id: str
    kind: str                      # "pull" | "imagine" | ...
    argv: list
    status: str = "running"        # one of _JOB_STATUSES - see that tuple
    returncode: Optional[int] = None
    result: Optional[str] = None   # kind-specific payload (e.g. output image path)
    created_at: float = field(default_factory=time.time)
    # When the worker thread left. None while the job is still running. The TTL
    # sweep keys on this field.
    finished_at: Optional[float] = None
    # Human-readable name for this operation (start_cli's host_label).
    label: Optional[str] = None
    # Stable id (keystore hash) of the key that created this job, or None when no
    # key is configured at all or no token was presented. The events/cancel routes
    # accept the creator or an admin/owner only. In the default configuration
    # principal_id() is None, so jobs are unowned and job_owner_ok() admits any
    # authenticated caller; ownership discriminates in keyed mode only.
    owner: Optional[str] = None
    _proc: Optional[subprocess.Popen] = None
    # Set by cancel(); in-thread jobs (start_fn) poll this to stop cooperatively,
    # having no subprocess to terminate.
    cancel_event: threading.Event = field(default_factory=threading.Event)
    # Every event ever pushed (bounded, oldest evicted first). Each SSE connection
    # gets its OWN asyncio.Queue in _subscribers, fed live by push().
    _history: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=_HISTORY_MAX))
    # (queue, loop, numbered): a numbered subscriber receives (seq, event) pairs.
    _subscribers: list = field(default_factory=list)
    _sub_lock: threading.Lock = field(default_factory=threading.Lock)
    # Number of the last non-frame event pushed; events are numbered from 1.
    # Written under _sub_lock in push().
    _seq: int = 0
    # True for a job rebuilt from a persisted row: its events are numbered from
    # 1 again, so a number a client got before the restart does not apply.
    renumbered: bool = False
    # The most recent {"type": "progress", ...} event. Written under _sub_lock in
    # push(), alongside the history append it is derived from.
    _last_progress: Optional[dict] = None
    # The most recent live-view frame. Frames do NOT enter _history: they are
    # large and frequent, and a new subscriber wants the current one.
    _last_frame: Optional[dict] = None
    # Set by mark_outcome(). None (never marked) and "failed" both fall through to
    # start_fn's except-branch behavior; only "done" overrides it. Read and written
    # from the single worker thread running this job's callback, so it needs no
    # lock, unlike _history and _subscribers.
    _outcome: Optional[str] = None
    # Called (best-effort, never allowed to raise into the job) whenever this
    # job's DURABLE state changes: a cancel, and the one-time finished stamp. Set
    # by JobManager when it registers the job. Progress does NOT notify.
    _notify: Optional[Callable[[], None]] = None
    # For a job REBUILT from a persisted row (see from_record): the pid its child
    # process had in the previous run, or None. Only ever reported, never
    # signalled. Absent on a live job, which has _proc.
    restored_child_pid: Optional[int] = None
    # True when the job was started inside an ``audit.request_privacy`` block:
    # its work runs inside one, and the activity record keeps no finished row of
    # it unless diagnostics are kept on purpose.
    private: bool = False
    # What to call once the app has shown a row that only tells its reader something
    # (JobManager.add_note), until then.
    note: Optional[Callable[[], None]] = None
    # What cancel() calls for a run this manager lists but did not start
    # (JobManager.track).
    on_cancel: Optional[Callable[[], None]] = None
    # The sha256 of the key that created this job, or None for a job the owner key
    # or open mode started and for a restored record. Set when the job is
    # registered.
    key_hash: Optional[str] = None
    # auth.cuts_at_start of that key when the job was registered.
    key_cuts: Optional[int] = None
    # True once this job's key was revoked, expired or lost a right while the job ran.
    key_revoked: bool = False

    # ---- durable record -------------------------------------------------- #
    # A row carries only what a listing and an ownership check need: no argv and
    # no progress, so a recovered row reports an unknown percentage.

    def to_record(self) -> dict:
        """This job as a persistable row. Reads plain fields only, never the
        _sub_lock-guarded history/subscribers, so it is safe to call under the
        manager's own lock."""
        pid = self.restored_child_pid
        proc = self._proc
        if proc is not None:
            try:
                pid = int(proc.pid)
            except Exception:
                pass
        row = {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "result": self.result,
            "owner": self.owner,
            "child_pid": pid,
        }
        if self.private:
            row["private"] = True
        return row

    @classmethod
    def from_record(cls, data: dict) -> Job:
        """Rebuild a job from a persisted row, or raise ValueError on a row this
        build cannot make sense of.

        The result is a RECORD, not a live job: argv is empty and _proc is None.
        created_at is required and must be a real number."""
        jid = data.get("id")
        if not isinstance(jid, str) or not jid.strip():
            raise ValueError("row has no id")
        status = data.get("status")
        if status not in _JOB_STATUSES:
            raise ValueError(f"unknown status {status!r}")
        created = data.get("created_at")
        if not isinstance(created, (int, float)):
            raise ValueError(f"created_at must be a number, got {created!r}")
        finished = data.get("finished_at")
        if finished is not None and not isinstance(finished, (int, float)):
            raise ValueError(f"finished_at must be a number or null, got {finished!r}")
        rc = data.get("returncode")
        if rc is not None and not isinstance(rc, int):
            rc = None
        pid = data.get("child_pid")
        if not isinstance(pid, int) or pid <= 0:
            pid = None
        label = data.get("label")
        result = data.get("result")
        owner = data.get("owner")
        job = cls(
            id=jid,
            kind=str(data.get("kind") or "unknown"),
            argv=[],
            status=status,
            returncode=rc,
            result=result if isinstance(result, str) else None,
            created_at=float(created),
            finished_at=(float(finished) if finished is not None else None),
            label=label if isinstance(label, str) else None,
            owner=owner if isinstance(owner, str) else None,
        )
        job.restored_child_pid = pid
        job.private = data.get("private") is True
        return job

    def self_request_headers(self) -> dict:
        """Headers for a request this job makes to the server's own API:
        ``audit.privacy_headers(self.private)``."""
        from localm.audit import privacy_headers
        return privacy_headers(self.private)

    @property
    def cancel_requested(self) -> bool:
        return self.cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        """Raise ``JobCancelled`` once this job was cancelled. For a ``start_fn``
        callback to call where its work can stop; the job then ends cancelled."""
        if self.cancel_event.is_set():
            raise JobCancelled(f"job {self.id} was cancelled")

    @property
    def process_alive(self) -> bool:
        """Whether this job has a child process that still runs."""
        proc = self._proc
        return proc is not None and proc.poll() is None

    @property
    def subscriber_count(self) -> int:
        with self._sub_lock:
            return len(self._subscribers)

    def push(self, event: dict) -> None:
        """Record *event* and hand it to every subscriber. A subscriber whose event
        loop is closed is dropped."""
        with self._sub_lock:
            seq: Optional[int] = None
            if event.get("type") == FRAME_EVENT:
                # A live-view frame replaces the last one and is not numbered.
                self._last_frame = event
            else:
                self._seq += 1
                seq = self._seq
                self._history.append(event)
                if event.get("type") == "progress":
                    self._last_progress = event
            closed = []
            # Handed over under the lock, so every subscriber gets events in seq order.
            for q, loop, numbered in self._subscribers:
                try:
                    loop.call_soon_threadsafe(_safe_put, q,
                                              (seq, event) if numbered else event)
                except RuntimeError:
                    closed.append(q)
        for q in closed:
            self.unsubscribe(q)

    def progress(self, *, phase: Optional[str] = None,
                 done: Optional[int] = None, total: Optional[int] = None,
                 unit: Optional[str] = None, **extra) -> None:
        """Report structured progress from an IN-PROCESS (``start_fn``) job.

        ``pct`` is derived here, computed exactly as
        ``model_manager.pull._emit_progress`` does, and is **null whenever there
        is no total**. Pass ``done`` without ``total`` for an indeterminate
        count.

        ``unit`` names what ``done``/``total`` are counted in ("bytes",
        "files", "chunks"). ``done``, ``total`` and ``unit`` are OMITTED when
        unknown, never sent as zero.
        """
        pct = None
        if total and done is not None:
            pct = round(done * 100 / total, 1)
            if done > total:
                # Not clamped: an over-100% value is logged and left visible
                # upstream.
                try:
                    from localm.debuglog import logger
                    logger.debug("job %s reported %s of %s %s (over 100%%)",
                                 self.id, done, total, unit or "units")
                except Exception:
                    pass
        event: dict = {"type": "progress", "pct": pct}
        if phase:
            event["phase"] = phase
        if done is not None:
            event["done"] = done
        if total:
            event["total"] = total
        if unit:
            event["unit"] = unit
        event.update(extra)
        self.push(event)

    def subscribe(self) -> asyncio.Queue:
        """Register an independent event stream for one SSE connection: an
        asyncio.Queue pre-loaded with every event pushed so far, plus every
        event push() fans out from here on. Call unsubscribe() when the
        connection closes, or the subscriber leaks for the job's lifetime."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=_HISTORY_MAX + 1)
        with self._sub_lock:
            backlog = list(self._history)
            if self._last_frame is not None:
                backlog.append(self._last_frame)
            self._subscribers.append((q, loop, False))
        for event in backlog:
            q.put_nowait(event)
        return q

    def subscribe_numbered(self, after: int = 0) -> asyncio.Queue:
        """Like ``subscribe``, for a stream that resumes: the queue holds
        ``(seq, event)`` pairs. ``seq`` numbers the job's non-frame events from
        1 in push order and is None for a frame. The preload holds the kept
        events numbered above *after*, then the latest frame. A rebuilt job
        (``renumbered``), or an *after* above the last number pushed, preloads
        every kept event.

        Events older than the kept history are not in the preload, and a
        subscriber that falls ``_HISTORY_MAX`` events behind loses the oldest
        queued ones: a gap in ``seq`` is how a reader sees either loss."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=_HISTORY_MAX + 1)
        with self._sub_lock:
            if self.renumbered or after > self._seq:
                after = 0
            first = self._seq - len(self._history) + 1
            backlog: list[tuple[Optional[int], dict]] = [
                (first + i, e) for i, e in enumerate(self._history) if first + i > after]
            if self._last_frame is not None:
                backlog.append((None, self._last_frame))
            self._subscribers.append((q, loop, True))
        for item in backlog:
            q.put_nowait(item)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._sub_lock:
            self._subscribers[:] = [sub for sub in self._subscribers if sub[0] is not q]

    def cancel(self) -> None:
        """Request cancellation. Sets the cooperative flag (polled by in-thread
        jobs like media generation) and terminates the subprocess when there is
        one (CLI jobs like model pulls)."""
        if self.status == "running":
            self.status = "cancelled"
        self.cancel_event.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()
        if self.on_cancel is not None:
            self.on_cancel()
        self._fire_notify()

    def mark_finished(self) -> None:
        """Stamp finished_at once, when the worker thread leaves. Idempotent: a
        second call cannot move the timestamp forward."""
        if self.finished_at is None:
            self.finished_at = time.time()
            # Inside the idempotence guard: the notify persists the terminal state
            # once.
            self._fire_notify()

    def _fire_notify(self) -> None:
        """Tell the owning manager this job's durable state moved. Best-effort: a
        store problem never propagates into the job's own control flow, and the
        failure is logged."""
        cb = self._notify
        if cb is None:
            return
        try:
            cb()
        except Exception:
            try:
                from localm.debuglog import logger
                logger.debug("job %s state notify failed", self.id, exc_info=True)
            except Exception:
                pass

    def mark_outcome(self, status: str) -> None:
        """Record that THIS job's own real work has verifiably finished with
        *status*, for a ``start_fn`` (in-process) callback to call once its
        actual deliverable is complete and BEFORE any risky tail cleanup (a
        VRAM handover, a bookkeeping call) that could still raise.

        start_fn's worker trusts this over inferring the outcome from an
        exception, but ONLY for an exception raised AFTER this was called. A
        callback that never calls it keeps the default rule: an exception
        anywhere in ``fn`` means failed.

        Raises ValueError unless *status* is "done" or "failed"."""
        if status not in ("done", "failed"):
            raise ValueError(
                f"mark_outcome status must be 'done' or 'failed', got {status!r}")
        self._outcome = status

    def summary(self) -> dict:
        """This job as a listing row: enough for a client to render and then
        attach to it. Does not carry argv or the owner id.

        pct/phase/detail come from the last progress event. All are absent, not zero,
        when the job has not reported progress. phase is the last one reported
        and stays on the row after the job ends; status is authoritative."""
        with self._sub_lock:
            progress = self._last_progress
        out = {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "status": self.status,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
            "cancellable": self.status == "running",
            **({"note": True} if self.note else {}),
        }
        if progress:
            pct = progress.get("pct")
            if isinstance(pct, (int, float)):
                out["pct"] = pct
            phase = progress.get("phase")
            if phase:
                out["phase"] = phase
            detail = progress.get("detail")
            if isinstance(detail, str) and detail:
                out["detail"] = detail
        return out


# Longest failure cause log_job_end writes, in characters.
_END_CAUSE_MAX = 500


def _job_failure_cause(job: Job, err: Optional[BaseException]) -> str:
    """The cause of a failed in-thread job: the exception *err* when the job
    failed by raising, else the text of its last line marked ``outcome``, else
    the text of its last line, else ``"no cause reported"``. Clipped to
    ``_END_CAUSE_MAX`` characters."""
    if err is not None and job._outcome != "done":
        cause = f"{type(err).__name__}: {err}"
    else:
        with job._sub_lock:
            lines = [e for e in job._history if e.get("type") == "line"]
        marked = [e for e in lines if e.get("outcome")]
        last = (marked or lines or [{}])[-1]
        text = last.get("text") or last.get("line")
        cause = text if isinstance(text, str) and text.strip() else "no cause reported"
    cause = " ".join(cause.split())
    if len(cause) > _END_CAUSE_MAX:
        cause = cause[:_END_CAUSE_MAX - 3] + "..."
    return cause


# The folder of the localm package.
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def _localm_frame(err: BaseException) -> str:
    """``localm/<file>:<line> in <function>`` of the innermost frame of *err*'s
    traceback that is localm's own code, or ""."""
    place = ""
    inside = os.path.normcase(_PACKAGE_DIR) + os.sep
    for frame, line in traceback.walk_tb(err.__traceback__):
        path = os.path.abspath(frame.f_code.co_filename)
        if os.path.normcase(path).startswith(inside):
            name = os.path.relpath(path, os.path.dirname(_PACKAGE_DIR)).replace(os.sep, "/")
            place = f"{name}:{line} in {frame.f_code.co_qualname}"
    return place


def _failure_place(err: BaseException) -> str:
    """Where *err* was raised, with no message text: "at <frame>" for *err*, and
    ", caused by <type> at <frame>" for each exception of its cause chain. A
    part with no localm frame has no "at"."""
    place = _localm_frame(err)
    parts = [f"at {place}"] if place else []
    seen = {id(err)}
    link = err
    while True:
        cause = link.__cause__ or (None if link.__suppress_context__ else link.__context__)
        if cause is None or id(cause) in seen:
            return ", ".join(parts)
        seen.add(id(cause))
        link = cause
        place = _localm_frame(link)
        parts.append(f"caused by {type(link).__name__}" + (f" at {place}" if place else ""))


def log_job_end(job: Job, err: Optional[BaseException] = None) -> None:
    """Log the end of an in-thread (``start_fn``) job to the ``localm`` logger.
    *err* is the exception the job's callback raised, or None.

    Any status but ``failed``: a DEBUG line with the job id, kind and status.

    ``failed``: a WARNING with the job id and kind. Its cause
    (``_job_failure_cause``) is the exception message or a line the job
    pushed, and can hold content: a prompt or reply echoed in a line, a file,
    folder, model or collection name, a URL or page title, a server's error
    text. So the WARNING carries only what holds none: when the job raised, the
    exception's type name and where it was raised (``_failure_place``), else the
    phase the job last reported, if that is a bare word. The cause is a second WARNING written as debug-log content
    (``debuglog.log_content``). When content may not be written there is no
    second line and the WARNING says the cause was withheld: "in privacy mode"
    with the debug log on, "without a debug log" with it off."""
    from localm import debuglog
    logger = debuglog.logger
    if job.status != "failed":
        logger.debug("job %s (%s) %s", job.id, job.kind, job.status)
        return
    line, args = "job %s (%s) failed", [job.id, job.kind]
    if err is not None and job._outcome != "done":
        line += ": %s"
        args.append(type(err).__name__)
        place = _failure_place(err)
        if place:
            line += " %s"
            args.append(place)
    else:
        with job._sub_lock:
            phase = (job._last_progress or {}).get("phase")
        # A phase that is one bare word; a phase that is a sentence can name a model.
        if phase and re.fullmatch(r"[a-z_]+", phase):
            line += " in phase %s"
            args.append(phase)
    if not debuglog.log_content("job %s (%s) failure cause: %s", job.id, job.kind,
                                _job_failure_cause(job, err), level=logging.WARNING):
        line += " (%s)"
        args.append("cause withheld in privacy mode" if debuglog.debug_enabled()
                    else "cause withheld without a debug log")
    logger.warning(line, *args)


class _HostAnnouncer:
    """Mirror a background job's lifecycle to the HOST - the person running
    ``localm gui`` - not only to the requesting client.

    The host sees a start line, throttled progress (10% steps) and the end
    status. Output is ephemeral: host stdout plus the debug log, never a
    privacy-mode disk trace. ``line()`` is pure."""

    # How many raw output lines to keep, so a failure can log its tail.
    _TAIL_LINES = 20

    def __init__(self, label: str) -> None:
        self.label = label
        self._last_bucket = -1
        self._recent_lines: collections.deque = collections.deque(maxlen=self._TAIL_LINES)

    def line(self, event: dict) -> Optional[str]:
        """The host message for a job event, or None to stay quiet (non-progress
        lines, or a progress tick still inside the last 10% bucket)."""
        et = event.get("type")
        if et == "progress":
            pct = event.get("pct")
            if not isinstance(pct, (int, float)):
                return None
            bucket = int(pct // 10) * 10
            if bucket <= self._last_bucket:
                return None
            self._last_bucket = bucket
            return f"{self.label}: {bucket}%"
        if et == "end":
            return f"{self.label} {event.get('status', 'finished')}"
        return None

    def _say(self, msg: str) -> None:
        try:
            from localm.debuglog import logger
            logger.info(msg)
        except Exception:
            pass
        try:
            # The GUI server's stdout is the host terminal.
            print(msg, flush=True)
        except Exception:
            pass

    def announce_start(self) -> None:
        self._say(f"{self.label} started (requested from a connected client)")

    def record_line(self, text: str) -> None:
        """Buffer a raw output line (not a progress/end event) for a later
        failure to log."""
        self._recent_lines.append(text)

    def announce_failure_detail(self) -> None:
        """Log the job's last few buffered output lines at ERROR level. No-op if
        nothing was buffered."""
        if not self._recent_lines:
            return
        try:
            from localm.debuglog import logger
            logger.error("%s failed - last output:\n%s", self.label,
                        "\n".join(self._recent_lines))
        except Exception:
            pass

    def emit(self, event: dict) -> None:
        msg = self.line(event)
        if msg is not None:
            self._say(msg)


# --------------------------------------------------------------------------- #
#  Durable record of in-flight operations                                     #
# --------------------------------------------------------------------------- #
# ONE FILE PER WRITER, named <pid>-<run>.json under <data dir>/activity/. The pid
# half is what a later run reads to decide whether the writer is GONE; the run
# half is a nonce minted per store instance, so two managers alive in one process
# never write the same path. Liveness is checked against the PID, not the
# instance_id; pid reuse is handled by the run nonce plus the in-process
# registry, see _ActivityStore.reap.
#
# Posture: atomic temp+replace, owner-restricted, corrupt-file quarantine, and a
# per-row skip on a bad entry. This process only ever WRITES its own file, so
# several localm servers can share one data dir.
#
# The row holds no session content, no prompts and no argv, and the TTL sweep
# drops it an hour after the operation finishes. When automatic diagnostic
# traces are off (privacy mode without keep_diagnostics, see
# audit.diagnostics_allowed) only RUNNING rows are written, without their
# result, so a finished operation leaves no record on disk.
_ACTIVITY_VERSION = 1

# Serialises every activity-store operation IN THIS PROCESS. Lock order in this
# module is always JobManager._lock OUTER, _STORE_LOCK INNER; nothing here ever
# reaches back for the manager's lock.
_STORE_LOCK = threading.RLock()

# How many corrupt-copies to keep across the whole activity DIRECTORY, not per
# file name.
_QUARANTINE_KEEP = 3

# Matches the `owner` field's sha256 digest SHAPE (64 hex) in raw text, so a
# mangled value is left alone.
_OWNER_DIGEST_RE = re.compile(r'("owner"\s*:\s*)"[0-9a-fA-F]{64}"')

# What the digest is replaced WITH: a non-null, non-hex sentinel. The field is
# neither dropped nor nulled, because owner=None means unowned and therefore
# unrestricted. It can never equal a principal_id(), so a recovered row resolves
# to NOBODY and fails CLOSED: unreachable to a scoped key, still reachable to an
# admin/owner key.
_REDACTED_OWNER = "redacted-on-quarantine"


def _keeps_finished_records() -> bool:
    """Whether the activity record may keep finished operations and their
    results: ``audit.diagnostics_allowed()``. False when that check raises."""
    try:
        from localm.audit import diagnostics_allowed
        return diagnostics_allowed()
    except Exception:
        return False


def _keeps_private_finished_records() -> bool:
    """Whether the activity record may keep a private job's finished row and
    result: ``audit.diagnostics_allowed(private_request=True)``. False when that
    check raises."""
    try:
        from localm.audit import diagnostics_allowed
        return diagnostics_allowed(private_request=True)
    except Exception:
        return False


def _in_private_request() -> bool:
    """``audit.request_is_privacy()``; True when that check raises."""
    try:
        from localm.audit import request_is_privacy
        return request_is_privacy()
    except Exception:
        return True


def activity_dir() -> Path:
    """The in-flight operation record dir (``<data dir>/activity``), resolved at
    CALL time so a repointed LOCALM_HOME is honoured. Not ``<data dir>/run``,
    where the instance reaper globs ``*.json`` and would try to parse these as
    instance entries."""
    from localm.config import home_dir
    return (home_dir() / "activity").resolve()


def _redact_owner_digests(raw: str) -> str:
    """Strip owner key digests out of a corrupt record file before it is copied
    aside, keeping everything else.

    Warns when a digest-shaped value survives the substitution."""
    if not raw:
        return raw
    out, n = _OWNER_DIGEST_RE.subn(rf'\1"{_REDACTED_OWNER}"', raw)
    if re.search(r"\b[0-9a-fA-F]{64}\b", out):
        try:
            from localm.debuglog import logger
            logger.warning(
                "activity store: quarantine copy still holds a digest-shaped "
                "value after redacting %d owner field(s); the file is corrupt, "
                "so it may carry one in a form this cannot match", n)
        except Exception:
            pass
    return out


class _ActivityStore:
    """Reads and writes this process's in-flight operation record.

    Every method is BEST-EFFORT: ``write`` returns False instead of raising, and
    ``reap`` returns whatever it could read. Each failure logs."""

    def __init__(self, root: Optional[Path] = None, *,
                 pid: Optional[int] = None, run: Optional[str] = None) -> None:
        self._root_override = Path(root).resolve() if root is not None else None
        self._pid = int(pid) if pid is not None else os.getpid()
        self._run = str(run) if run else uuid.uuid4().hex[:12]

    @property
    def root(self) -> Path:
        return self._root_override if self._root_override is not None else activity_dir()

    @property
    def path(self) -> Path:
        return self.root / f"{self._pid}-{self._run}.json"

    @property
    def pid(self) -> int:
        return self._pid

    # ---- write ----------------------------------------------------------- #
    def write(self, rows: list) -> bool:
        """Persist *rows* atomically, owner-restricted. Returns success."""
        with _STORE_LOCK:
            return self._write(rows)

    def _write(self, rows: list) -> bool:
        try:
            d = self.root
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass          # POSIX only; the file ACL is set below
            payload = {"version": _ACTIVITY_VERSION, "pid": self._pid,
                       "operations": rows}
            # Writes owner-only from the moment the bytes first exist. Only this
            # process writes its own record path, and _STORE_LOCK serialises
            # those writes, so the replace rides out a reader's open handle.
            from localm.config import atomic_write_private
            atomic_write_private(
                self.path, json.dumps(payload, indent=2, ensure_ascii=False),
                retrying=True)
            return True
        except Exception as e:
            try:
                from localm.debuglog import logger
                logger.warning(
                    "activity store: could not persist the in-flight operation "
                    "record to %s (%s); a restart will not be able to report "
                    "what was running", self.path, e)
            except Exception:
                pass
            return False

    def clear(self) -> None:
        """Remove this process's record file, for when there is nothing left to
        record."""
        with _STORE_LOCK:
            self._clear()

    def _clear(self) -> None:
        # Broad, like write(): no caller's control flow changes because of a store
        # problem, and even computing the path can fail (home_dir() is lazy).
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except Exception as e:
            try:
                from localm.debuglog import logger
                logger.debug("activity store: could not remove the record file (%s)", e)
            except Exception:
                pass

    # ---- read + reconcile ------------------------------------------------- #
    def reap(self, *, skip=None) -> list:
        """Adopt every record file left by a writer that is GONE, and return their
        rows. An adopted file is deleted, so its rows end up in exactly one live
        process's record.

        *skip* is the set of paths owned by managers alive IN THIS PROCESS
        (including the caller's own). Pid liveness cannot answer the same-process
        question, so only the in-process registry tells our own live record apart
        from a leftover of a process that held this pid before us.

        A live foreign writer's file is left completely alone: not read, not
        adopted, not deleted."""
        with _STORE_LOCK:
            return self._reap(skip=skip)

    def _reap(self, *, skip=None) -> list:
        skipped = {Path(s) for s in (skip or ())}
        try:
            files = sorted(self.root.glob("*.json"))
        except OSError as e:
            try:
                from localm.debuglog import logger
                logger.debug("activity store: could not list %s (%s)",
                             self.root, e)
            except Exception:
                pass
            return []
        out: list = []
        for f in files:
            if f in skipped:
                continue
            pid = self._pid_of(f)
            if pid is not None and pid != self._pid:
                from localm.instances import pid_alive
                if pid_alive(pid):
                    continue      # another live server owns it
            rows = self._read(f)
            if rows is None:
                continue          # unreadable/corrupt: already reported by _read
            out.extend(rows)
            try:
                f.unlink()
            except OSError as e:
                # A file left behind can be adopted again by a third process, so
                # its rows may be reported twice.
                try:
                    from localm.debuglog import logger
                    logger.warning(
                        "activity store: adopted the operation records in %s but "
                        "could not remove it (%s); they may be reported twice",
                        f.name, e)
                except Exception:
                    pass
        return out

    @staticmethod
    def _pid_of(path: Path) -> Optional[int]:
        """The writer pid a record filename encodes, or None when the name does
        not follow the scheme.

        Only the pid half is parsed. The run nonce after it is never compared to
        anything; _live_store_paths identifies our own live files."""
        try:
            return int(path.stem.split("-", 1)[0])
        except (TypeError, ValueError, IndexError):
            return None

    def _read(self, path: Path) -> Optional[list]:
        """The rows in *path*, or None when it could not be read at all."""
        raw = None
        try:
            raw = path.read_text(encoding="utf-8")
            data = json.loads(raw)
        except OSError as e:
            # Reported, then left in place for a later run.
            try:
                from localm.debuglog import logger
                logger.warning("activity store: %s is unreadable (%s); the "
                               "operations it records cannot be recovered",
                               path.name, e)
            except Exception:
                pass
            return None
        except UnicodeDecodeError:
            raise
        except (ValueError, RecursionError) as e:
            self._quarantine(path, raw, e)
            return None
        ops = data.get("operations") if isinstance(data, dict) else None
        if not isinstance(ops, list):
            self._quarantine(path, raw, "no operations list")
            return None
        return [r for r in ops if isinstance(r, dict)]

    def _quarantine(self, path: Path, raw, err) -> None:
        """Copy a corrupt record file aside before anything removes it, and warn.
        The copy is redacted (_redact_owner_digests) and the set of copies is
        pruned (_prune_quarantine)."""
        try:
            from localm.debuglog import logger
        except Exception:
            logger = None
        try:
            backup = path.with_name(f"{path.name}.corrupt-{int(time.time())}")
            if raw is not None:
                backup.write_text(_redact_owner_digests(raw), encoding="utf-8")
                # Restricted the way the live file is, check-and-retry like
                # atomic_write_private.
                from localm.config import restrict_file_perms
                if not restrict_file_perms(backup):
                    restrict_file_perms(backup)
            if logger is not None:
                logger.warning(
                    "activity store: %s is corrupt (%s); backed up to %s. The "
                    "operations it recorded cannot be reported, but the file is "
                    "preserved rather than lost", path.name, err, backup.name)
            self._prune_quarantine()
        except OSError as e:
            if logger is not None:
                logger.warning("activity store: corrupt record file %s could not "
                               "be backed up (%s); its content may be lost",
                               path.name, e)

    def _prune_quarantine(self) -> None:
        """Keep only the newest _QUARANTINE_KEEP corrupt-copies in the dir.

        Bounded across the whole DIRECTORY, not per file name. Sorted by the
        timestamp SUFFIX, not lexically.

        Best-effort: failing to delete an old backup never breaks the recovery
        path that just wrote a new one."""
        try:
            from localm.debuglog import logger
        except Exception:
            logger = None
        try:
            backups = list(self.root.glob("*.json.corrupt-*"))
        except OSError as e:
            if logger is not None:
                logger.debug(
                    "activity store: could not list quarantine copies (%s)", e)
            return

        def _stamp(pth: Path) -> int:
            try:
                return int(pth.name.rsplit("-", 1)[1])
            except (IndexError, ValueError):
                return 0

        backups.sort(key=lambda b: (_stamp(b), b.name))
        for old in (backups[:-_QUARANTINE_KEEP] if _QUARANTINE_KEEP else backups):
            try:
                old.unlink()
            except OSError as e:
                if logger is not None:
                    logger.debug("activity store: could not prune %s (%s)",
                                 old.name, e)


# --------------------------------------------------------------------------- #
#  Child-process termination on process exit                                  #
# --------------------------------------------------------------------------- #
# Every live JobManager in this process, reachable at module scope. A WeakSet, so
# a manager built by a test (or by an app that is torn down) is not kept alive
# here.
_MANAGERS: weakref.WeakSet = weakref.WeakSet()

# Seconds between re-checks of the keys of running key-created jobs.
_KEY_WATCH_SECONDS = 5.0

# Kinds of job a revoked key does not stop once their command runs.
_FINISHES_AFTER_REVOKE = frozenset({"comfy-update", "runtime-update", "setup-card", "remove"})

# The sha256 hashes of the keystore keys revoked in this process.
_revoked_hashes: set[str] = set()


def _cancel_jobs_of_revoked_key(key_hash: Optional[str]) -> None:
    """Revoke listener (``auth.add_revoke_listener``): cancel, in every live
    JobManager, the running jobs created by the revoked key (*key_hash*), or by
    any keystore key when *key_hash* is None."""
    if key_hash is not None:
        _revoked_hashes.add(key_hash)
    for manager in list(_MANAGERS):
        manager.cancel_jobs_of_key(key_hash)


def _live_store_paths() -> set:
    """The record-file paths owned by managers that are ALIVE in this process,
    which is what reconciliation needs (see _ActivityStore.reap). Reads the
    private _store attribute of sibling managers."""
    out = set()
    for manager in list(_MANAGERS):
        try:
            out.add(manager._store.path)
        except Exception:
            continue
    return out


# How long a child gets to exit after a graceful signal before it is killed.
_CHILD_GRACE_S = 3.0

# The longest taskkill may take to end one child's tree.
_TASKKILL_TIMEOUT_S = 10.0


def exit_budget_s() -> float:
    """The seconds ending the job children running now can take at exit."""
    live = 0
    for manager in list(_MANAGERS):
        with manager._lock:
            procs = [j._proc for j in manager._jobs.values()
                     if j.status == "running" and j._proc is not None]
        live += sum(1 for p in procs if p.poll() is None)
    return live * max(_CHILD_GRACE_S, _TASKKILL_TIMEOUT_S)


def _terminate_process_tree(proc, *, grace: float = _CHILD_GRACE_S) -> None:
    """Terminate *proc* and, where the platform allows it, its descendants.

    A start_cli child is ``python -m localm <cmd>``, and several of those commands
    spawn their OWN children (comfy setup runs git and pip).

    The tree half is BEST-EFFORT:

    * Windows uses ``taskkill /F /T``, which walks the child tree.
    * POSIX walks the tree with psutil. Without it (a broken install) only the
      direct child is reached, and that limit is LOGGED.

    Sets no start_new_session/creationflags on the Popen itself, so signal
    delivery for existing jobs is unchanged."""
    try:
        from localm.debuglog import logger
    except Exception:
        logger = None
    try:
        pid = int(proc.pid)
    except Exception:
        return
    if sys.platform == "win32":
        from localm import sysprog as _sysprog
        try:
            done = subprocess.run([_sysprog.require("taskkill"), "/F", "/T", "/PID", str(pid)],
                                  capture_output=True, timeout=_TASKKILL_TIMEOUT_S)
            if done.returncode == 0:
                return
            if logger is not None:
                # taskkill reports its ordinary failures by exit code, not by
                # raising. Falls through to the handle fallback below.
                logger.debug("taskkill exited %s for job child %s; falling back "
                             "to the process handle", done.returncode, pid)
        except (OSError, subprocess.SubprocessError) as e:
            if logger is not None:
                logger.debug("taskkill unavailable for job child %s (%s); "
                             "falling back to the process handle", pid, e)
        _kill_handle(proc)
        return

    kids = []
    try:
        import psutil
        target = psutil.Process(pid)
        # Walk the tree only for a process THIS one spawned.
        # See test_tree_walk_refuses_a_pid_we_did_not_spawn.
        owner = target.ppid()
        if owner == os.getpid():
            kids = target.children(recursive=True)
        elif logger is not None:
            logger.debug("job pid %s is not a child of this process (its parent "
                         "is %s); not walking its tree, signalling the recorded "
                         "handle only", pid, owner)
    except ImportError:
        if logger is not None:
            logger.debug("psutil is not installed, so only the direct child of "
                         "job pid %s is signalled; any grandchildren it spawned "
                         "are left running", pid)
    except Exception as e:
        if logger is not None:
            logger.debug("could not walk the child tree of job pid %s (%s); "
                         "signalling the direct child only", pid, e)
    for kid in kids:
        try:
            kid.terminate()
        except Exception:
            pass
    try:
        proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=grace)
    except Exception:
        _kill_handle(proc)
    for kid in kids:
        try:
            if kid.is_running():
                kid.kill()
        except Exception:
            pass


def _kill_handle(proc) -> None:
    """Force-kill via the Popen handle, which is bound to the launched object and
    can never hit a recycled pid."""
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=2)
    except Exception:
        pass


def terminate_children_for_exit(*, grace: float = _CHILD_GRACE_S) -> int:
    """Terminate every in-flight job child process in this process, and return how
    many were signalled.

    Called from http_server._do_shutdown and _do_restart. Both end in a call that
    bypasses atexit (debuglog.end_process / os.execv), the job worker threads are daemons so
    their ``finally`` may never run, and the Popen carries no creationflags.

    Termination is unconditional, so every child ends in one known state, which
    the next start reports as "interrupted"."""
    total = 0
    for manager in list(_MANAGERS):
        try:
            total += manager.terminate_children_for_exit(grace=grace)
        except Exception:
            try:
                from localm.debuglog import logger
                logger.debug("terminating job children failed for one manager",
                             exc_info=True)
            except Exception:
                pass
    return total


from localm import instances as _instances  # noqa: E402

_instances.register_extra_wait("terminate_children_for_exit", exit_budget_s)


class JobManager:
    """Registry of background jobs. Finished jobs stay queryable for an hour.

    The registry is the in-memory dict below - what SSE subscribers, progress and
    cancellation all attach to - with a small record of each operation's LIFECYCLE
    mirrored to ``<data dir>/activity/<pid>-<run>.json``. Progress is not
    mirrored.

    On construction it RECONCILES: records left by a writer process that is gone
    are adopted, and any of them still marked ``running`` become ``interrupted``
    (see _JOB_STATUSES)."""

    _TTL_S = 3600

    def __init__(self, *, store: Optional[_ActivityStore] = None,
                 reconcile: bool = True) -> None:
        self._jobs: dict[str, Job] = {}
        # An RLock: persisting happens while holding it, and the persist path is
        # reached both directly and through Job._notify. Lock order in this module
        # is _lock OUTER, Job._sub_lock INNER. _persist_locked reads the config
        # (config._io_lock, a leaf lock) while holding _lock.
        self._lock = threading.RLock()
        self._store = store if store is not None else _ActivityStore()
        self._watching_keys = False
        _MANAGERS.add(self)
        from localm import auth
        auth.add_revoke_listener(_cancel_jobs_of_revoked_key)
        if reconcile:
            self._reconcile_from_disk()

    # ---- durability ------------------------------------------------------- #
    def _register(self, job: Job, *, revocable: bool = True) -> None:
        """Track *job*, sweep expired records, and persist - the shared tail of
        start_cli and start_fn. A job registered inside an
        ``audit.request_privacy`` block is marked private. A job created by a
        keystore key is cancelled when that key is revoked, expires or loses a right."""
        job._notify = self._persist
        job.private = _in_private_request()
        job.key_hash = self._revocable_key(job.owner) if revocable else None
        if job.key_hash is not None:
            from localm.auth import cuts_at_start
            job.key_cuts = cuts_at_start(job.key_hash)
        with self._lock:
            # _gc() runs here and nowhere else, so this one write also carries any
            # eviction it just made.
            self._gc()
            self._jobs[job.id] = job
            self._persist_locked()
        if job.key_hash is not None:
            if job.key_hash in _revoked_hashes:
                self._end_for_key(job)
            self._start_key_watch()
        _livefeed.kick("job registered")

    # ---- the creating key ------------------------------------------------- #
    @staticmethod
    def _revocable_key(owner: Optional[str]) -> Optional[str]:
        """*owner*, unless it is proven to be the owner's: no key (open mode), the
        owner key's identity, or that of an owner session from before the owner
        key was rolled."""
        if owner is None:
            return None
        from localm import auth, sessions
        if auth.is_owner_identity(owner) or sessions.minted_by_owner_key(owner):
            return None
        return owner

    def _end_for_key(self, job: Job) -> bool:
        """End running *job* because its key is gone or lost a right: cancel it, or let it finish
        when its command runs and its kind is in ``_FINISHES_AFTER_REVOKE``.
        Returns whether it was cancelled."""
        job.key_revoked = True
        if job.kind in _FINISHES_AFTER_REVOKE and job._proc is not None:
            job.push({"type": "line", "text": "The API key that started this was "
                      "revoked, has expired or lost a right. It runs to its end, because stopping "
                      "it half way would leave the install broken."})
            return False
        job.cancel()
        job.push({"type": "line", "text": "Stopped: the API key that started "
                  "this was revoked, has expired or lost a right."})
        return True

    def cancel_jobs_of_key(self, key_hash: Optional[str]) -> list:
        """End every running job created by the key with sha256 *key_hash*, or by
        any key but the owner's when *key_hash* is None (``_end_for_key``). Returns
        the jobs cancelled."""
        with self._lock:
            jobs = [j for j in self._jobs.values()
                    if j.status == "running" and j.key_hash and not j.key_revoked
                    and (key_hash is None or j.key_hash == key_hash)]
        return self._cancel_for_key(jobs)

    def _cancel_for_key(self, jobs: list) -> list:
        cancelled = [j for j in jobs if self._end_for_key(j)]
        if cancelled:
            from localm.debuglog import logger
            logger.info("cancelled %d job(s) whose key was revoked, expired or lost a right",
                        len(cancelled))
        return cancelled

    def jobs_of_revoked_key(self, key_hash: str, *, wait_s: float = 0.0) -> list:
        """The jobs that ran when the key with sha256 *key_hash* was revoked or
        expired, as ``{"id", "kind", "label", "cancelled", "ended"}``.
        ``cancelled`` is False for one that runs to its end
        (``_FINISHES_AFTER_REVOKE``); ``ended`` is False while the job's work has
        not stopped yet, and up to *wait_s* seconds are spent waiting for the
        cancelled ones."""
        with self._lock:
            jobs = [j for j in self._jobs.values()
                    if j.key_revoked and j.key_hash == key_hash]
        deadline = time.monotonic() + wait_s
        while (any(j.finished_at is None and j.cancel_requested for j in jobs)
               and time.monotonic() < deadline):
            time.sleep(0.05)
        return [{"id": j.id, "kind": j.kind, "label": j.label,
                 "cancelled": j.cancel_requested,
                 "ended": j.finished_at is not None} for j in jobs]

    def _watched_jobs(self) -> list:
        """The jobs the key watch still has work with: running ones whose key was
        not found revoked yet, and cancelled ones whose process still lives."""
        with self._lock:
            return [j for j in self._jobs.values() if j.key_hash
                    and (j.process_alive if j.cancel_requested
                         else j.status == "running" and not j.key_revoked)]

    def _check_keys_of_jobs(self) -> None:
        """Cancel every running job whose key is not live in the keystore or lost a
        right it had (``auth.key_hash_live_checked``; a keystore that cannot be read cancels
        nothing), and stop again the process of a job already cancelled."""
        from localm import auth
        watched = self._watched_jobs()
        for job in watched:
            if job.cancel_requested:
                job.cancel()
        self._cancel_for_key([j for j in watched if not j.cancel_requested and
                              auth.key_hash_live_checked(j.key_hash, j.key_cuts) is False])

    def _start_key_watch(self) -> None:
        """Start the daemon thread that runs :meth:`_check_keys_of_jobs` every
        ``_KEY_WATCH_SECONDS`` while there are ``_watched_jobs``; it exits when
        there are none. Does nothing when it already runs."""
        with self._lock:
            if self._watching_keys:
                return
            self._watching_keys = True

        def _watch() -> None:
            from localm.debuglog import logger
            while True:
                time.sleep(_KEY_WATCH_SECONDS)
                try:
                    self._check_keys_of_jobs()
                except Exception:
                    logger.warning("checking the keys of running jobs failed",
                                   exc_info=True)
                with self._lock:
                    if not self._watched_jobs():
                        self._watching_keys = False
                        return

        from localm.config import home_bound
        try:
            threading.Thread(target=home_bound(_watch, name="job key watch",
                                               track=False),
                             name="job-key-watch", daemon=True).start()
        except RuntimeError:
            with self._lock:
                self._watching_keys = False
            from localm.debuglog import logger
            logger.warning("could not start the job key watch; a revoked key's "
                           "jobs stop only on an in-process revoke", exc_info=True)

    def _persist(self) -> None:
        with self._lock:
            self._persist_locked()
        _livefeed.kick("job changed")

    def _persist_locked(self) -> None:
        """Mirror the registry to disk. Caller holds _lock.

        When ``audit.diagnostics_allowed()`` is False only running jobs are
        written, each with ``result`` set to None; a private job's row gets the
        same treatment unless ``audit.diagnostics_allowed(private_request=True)``
        is True. Both are decided outside any ``audit.request_privacy`` block the
        calling thread is in, so a private job's own write keeps the other jobs'
        rows. Best-effort:
        _ActivityStore.write reports its own failures and returns False instead
        of raising. An EMPTY set of rows removes the file instead of writing an
        empty one."""
        rows = [j.to_record() for j in self._jobs.values() if j.note is None]
        keep_open = contextvars.Context().run(_keeps_finished_records)
        keep_private = contextvars.Context().run(_keeps_private_finished_records)
        kept = []
        for r in rows:
            if keep_private if r.get("private") else keep_open:
                kept.append(r)
            elif r["status"] == "running":
                kept.append({**r, "result": None})
        rows = kept
        if rows:
            self._store.write(rows)
        else:
            self._store.clear()

    def _reconcile_from_disk(self) -> None:
        """Adopt the operation records of writer processes that are gone.

        A row still marked ``running`` is reported as ``interrupted``: this server
        stopped while it was in flight, so its outcome is unknown. It is never
        reported as ``failed``.

        ``finished_at`` is stamped at DETECTION, never derived from the file's
        mtime: _gc() sweeps on finished_at, and a pre-crash timestamp would put
        the row past the TTL cutoff the instant it was recovered."""
        try:
            rows = self._store.reap(skip=_live_store_paths())
        except Exception:
            try:
                from localm.debuglog import logger
                logger.warning("activity store: reconciliation failed; this "
                               "server cannot report what a previous run was "
                               "doing", exc_info=True)
            except Exception:
                pass
            return
        if not rows:
            return
        now = time.time()
        recovered = []
        interrupted = 0
        skipped = 0
        orphan_pids = []
        for row in rows:
            try:
                job = Job.from_record(row)
            except (ValueError, TypeError):
                skipped += 1      # skip a corrupt row rather than fail the load
                continue
            if job.status == "running":
                job.status = "interrupted"
                job.finished_at = now
                interrupted += 1
                if job.restored_child_pid is not None:
                    try:
                        from localm.instances import pid_alive
                        if pid_alive(job.restored_child_pid):
                            orphan_pids.append(job.restored_child_pid)
                    except Exception:
                        pass
            elif job.finished_at is None:
                # A terminal row with no stamp cannot be swept: give it the same
                # detection stamp.
                job.finished_at = now
            job.renumbered = True
            self._seed_recovered_history(job)
            recovered.append(job)
        with self._lock:
            for job in recovered:
                job._notify = self._persist
                self._jobs[job.id] = job
            self._gc()
            self._persist_locked()
        try:
            from localm.debuglog import logger
            logger.info(
                "recovered %d operation record(s) from a previous run "
                "(%d interrupted)", len(recovered), interrupted)
            if skipped:
                logger.warning("activity store: skipped %d unreadable operation "
                               "record(s)", skipped)
            if orphan_pids:
                # An orphan is neither adopted nor killed, only reported.
                logger.warning(
                    "a previous run left child process(es) %s still running; they "
                    "are no longer tracked and their output goes nowhere",
                    ", ".join(str(p) for p in orphan_pids))
        except Exception:
            pass

    @staticmethod
    def _seed_recovered_history(job: Job) -> None:
        """Give a recovered job a terminal event stream, so a client that
        reattaches over ``GET /api/jobs/{id}/events`` gets a history and an
        ``end`` frame instead of keepalives forever."""
        if job.status == "interrupted":
            job.push({"type": "line",
                      "text": "The server stopped while this operation was in "
                              "flight, so its outcome is unknown. Its output was "
                              "not kept."})
        else:
            job.push({"type": "line",
                      "text": "Recovered after a server restart. The live output "
                              "of this operation was not kept."})
        job.push({"type": "end", "status": job.status,
                  "returncode": job.returncode, "result": job.result})

    # ---- exit ------------------------------------------------------------- #
    def terminate_children_for_exit(self, *, grace: float = _CHILD_GRACE_S) -> int:
        """Terminate the child process of every still-running start_cli job, and
        return how many were signalled.

        Enumerates under the lock and kills OUTSIDE it.

        Does NOT go through Job.cancel(). The registry is left saying ``running``,
        which is what makes the next start reconcile these rows to
        ``interrupted``."""
        with self._lock:
            live = [(j.id, j._proc) for j in self._jobs.values()
                    if j.status == "running" and j._proc is not None]
        count = 0
        for job_id, proc in live:
            try:
                if proc.poll() is not None:
                    continue          # already exited on its own
            except Exception:
                continue
            try:
                from localm.debuglog import logger
                logger.debug("terminating job %s child pid %s on exit",
                             job_id, getattr(proc, "pid", "?"))
            except Exception:
                pass
            _terminate_process_tree(proc, grace=grace)
            count += 1
        return count

    def start_cli(self, kind: str, cli_args: list, *,
                  result_path: str | None = None,
                  extra_env: dict | None = None,
                  host_label: str | None = None,
                  owner: str | None = None,
                  ready: Optional[Callable[[Job], None]] = None,
                  after: Optional[Callable[[Job, bool], bool]] = None) -> Job:
        """
        Run ``python -m localm <cli_args>`` as a job.

        *ready* is called in the job's thread when the command sends a ``ready`` frame; the
        command then reads "go", or the end of its input when *ready* raised. *after* is called
        once the command has ended or could not run, with whether it succeeded, and returns
        whether the job did.

        result_path, when given, is stored on the job as the expected output
        artifact (e.g. the image file an imagine job writes). extra_env adds
        environment variables for the subprocess (e.g. progress reporting).
        The subprocess prints each of its lines unwrapped.
        host_label, when given, mirrors the job's start/progress/end to the host
        console + debug log. owner, when given, is the creating key's principal
        id - only that key (or an admin/owner) may later stream or cancel the job.
        """
        job = Job(
            id=uuid.uuid4().hex[:12],
            kind=kind,
            argv=selfcmd.argv(*cli_args, flags=("-X", "utf8")),
            result=result_path,
            owner=owner,
            label=host_label,
        )
        self._register(job)

        def _run():
            announcer = _HostAnnouncer(host_label) if host_label else None
            if announcer:
                announcer.announce_start()
            # An explicit {"type": "outcome"} sentinel frame overrides the
            # exit-code guess below. None means no such frame arrived, and the
            # exit-code rule then applies.
            reported_outcome = None
            try:
                env = {**os.environ, "COLUMNS": UNWRAPPED_COLUMNS, **(extra_env or {})}
                job.raise_if_cancelled()
                job._proc = subprocess.Popen(
                    job.argv,
                    # No inherited TTY, so interactive
                    # dedup/overwrite prompts take their non-interactive default.
                    stdin=subprocess.PIPE if ready else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                if job.cancel_requested:
                    job._proc.terminate()
                # Re-persist now that the child EXISTS, so the record carries its
                # pid; the create-time write ran ahead of the Popen.
                self._persist()
                for line in job._proc.stdout:
                    line = line.rstrip()
                    if not line:
                        continue
                    # Structured download-progress lines → progress events;
                    # everything else streams verbatim as a log line.
                    if PROGRESS_SENTINEL in line:
                        _, _, payload = line.partition(PROGRESS_SENTINEL)
                        try:
                            data = json.loads(payload)
                        except (ValueError, RecursionError):
                            continue
                        if not isinstance(data, dict):
                            continue
                        # Popped, not merely read: **data below must never carry
                        # its own "type" key.
                        etype = data.pop("type", "progress")
                        if etype == "outcome":
                            # An internal producer -> job-runner signal, never
                            # forwarded to subscribers; it only corrects the
                            # status decision below.
                            status = data.get("status")
                            if status in ("done", "failed"):
                                reported_outcome = status
                            continue
                        if etype == "ready" and ready and job._proc.stdin:
                            with contextlib.closing(job._proc.stdin):
                                try:
                                    ready(job)
                                    job._proc.stdin.write("go\n")
                                except JobCancelled:
                                    pass
                                except Exception as e:
                                    job.push({"type": "line", "text": f"job error: {e}"})
                            continue
                        job.push({"type": "progress", **data})
                        if announcer:
                            announcer.emit({"type": "progress", **data})
                        continue
                    job.push({"type": "line", "text": line})
                    if announcer:
                        announcer.record_line(line)
                job._proc.wait()
                job.returncode = job._proc.returncode
                if job.status != "cancelled":
                    if reported_outcome is not None:
                        job.status = reported_outcome
                    else:
                        job.status = "done" if job.returncode == 0 else "failed"
            except JobCancelled:
                job.status = "cancelled"
            except Exception as e:
                job.status = "failed"
                job.push({"type": "line", "text": f"job error: {e}"})
                if announcer:
                    announcer.record_line(f"job error: {e}")
            finally:
                if after:
                    # The job counts as running until *after* returned.
                    outcome, job.status = job.status, "running"
                    try:
                        if not after(job, outcome == "done") and outcome == "done":
                            outcome = "failed"
                    except Exception as e:
                        outcome = "failed"
                        job.push({"type": "line", "text": f"job error: {e}"})
                    job.status = outcome
                # Stamp BEFORE the end event goes out, so a subscriber that lists
                # jobs on "end" never sees this one still in flight.
                job.mark_finished()
                if job.status != "done":
                    job.result = None
                if announcer:
                    if job.status == "failed":
                        announcer.announce_failure_detail()
                    announcer.emit({"type": "end", "status": job.status})
                job.push({
                    "type": "end",
                    "status": job.status,
                    "returncode": job.returncode,
                    "result": job.result,
                })

        from localm.config import home_bound
        threading.Thread(target=home_bound(_run, name=f"job {kind}"),
                         daemon=True).start()
        return job

    def start_fn(self, kind: str, fn, *, result_path: str | None = None,
                 owner: str | None = None, label: str | None = None) -> Job:
        """
        Run a Python callable as a job in a worker thread.

        ``fn`` receives the job and should return True on success. It may call
        ``job.push({"type": "line", ...})`` for log output, ``job.progress(...)``
        for a structured percentage or count that a listing can render without
        replaying the stream, and may update ``job.result``. A fraction
        formatted into a line is invisible to ``/api/activity``, to the CLI and
        to MCP. If ``fn``'s own real work is done but it still runs risky tail
        cleanup afterward (a VRAM handover, a bookkeeping call), call
        ``job.mark_outcome("done")`` first, so a later exception in the tail
        cannot misreport a completed operation as failed. owner, when given,
        binds the job to the creating key's principal id so only that key (or an
        admin/owner) may stream/cancel it. label, when given, is the
        human-readable operation name a listing shows; there is no console
        mirroring for in-thread jobs, and the job's end is logged by
        ``log_job_end``. Called inside an ``audit.request_privacy``
        block, ``fn`` and the job's terminal bookkeeping run inside one too.
        """
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, argv=[], result=result_path,
                  owner=owner, label=label)
        self._register(job)

        def _run():
            from localm.audit import request_privacy
            with request_privacy(job.private):
                _work()

        def _work():
            err: Optional[BaseException] = None
            try:
                ok = fn(job)
                if job.status != "cancelled":
                    job.status = "done" if ok else "failed"
            except JobCancelled:
                job.status = "cancelled"
                job.push({"type": "line", "text": "Stopped before it was finished."})
            except Exception as e:
                err = e
                if job._outcome == "done":
                    # mark_outcome("done") was called ahead of the exception, so
                    # the mark wins. None and "failed" both fall through to the
                    # else branch below.
                    job.status = "done"
                    job.push({"type": "line",
                              "text": f"(cleanup after success failed: {e})"})
                else:
                    job.status = "failed"
                    job.push({"type": "line", "text": f"job error: {e}"})
            finally:
                # Stamp before "end" is emitted, as in start_cli.
                job.mark_finished()
                if job.status != "done":
                    job.result = None
                job.push({
                    "type": "end",
                    "status": job.status,
                    "returncode": job.returncode,
                    "result": job.result,
                })
                log_job_end(job, err)

        from localm.config import home_bound
        threading.Thread(target=home_bound(_run, name=f"job {kind}"),
                         daemon=True).start()
        return job

    def track(self, kind: str, *, owner: str | None, label: str | None,
              on_cancel: Callable[[], None]) -> Job:
        """List a run that somebody else executes as a running operation.
        ``Job.cancel`` on it calls *on_cancel*. *owner* and *label* are as for
        ``start_fn``. The caller ends it with :meth:`end_tracked`."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, argv=[], owner=owner,
                  label=label)
        job.on_cancel = on_cancel
        # A revoked key is handled by whoever executes the run.
        self._register(job, revocable=False)
        return job

    def end_tracked(self, job: Job, status: str) -> None:
        """End an operation from :meth:`track` with *status* (``done``,
        ``failed`` or ``cancelled``)."""
        job.status = status
        job.mark_finished()
        job.push({"type": "end", "status": job.status, "returncode": None,
                  "result": None})

    def add_note(self, kind: str, text: str, owner: str | None,
                 shown: Callable[[], None]) -> None:
        """List *text* as an interrupted operation of *owner*, for as long as this
        manager lives or until an hour after :meth:`note_shown`, which calls *shown*.
        Not persisted until then."""
        job = Job(id=uuid.uuid4().hex[:12], kind=kind, argv=[], status="interrupted",
                  label=text, owner=owner, finished_at=time.time(), note=shown)
        job.push({"type": "line", "text": text})
        job.push({"type": "end", "status": job.status, "returncode": None, "result": None})
        with self._lock:
            self._jobs[job.id] = job
        _livefeed.kick("job registered")

    def note_shown(self, job: Job) -> bool:
        """Record that the app has shown the note *job*. False when it is none."""
        with self._lock:
            shown, job.note = job.note, None
        if shown is None:
            return False
        job.finished_at = time.time()
        shown()
        return True

    def snapshot(self, visible=None) -> list:
        """Every tracked job as a listing row, newest first.

        *visible*, when given, is called with each job's ``owner`` and decides
        whether that job appears. It takes a PREDICATE, not a principal id, so
        the owner never leaves this class and ``summary()`` never carries it.

        This is the ONLY way to learn a job exists without already holding its
        id.

        Returns summaries, never Job objects: callers must not reach into the
        live object's history/subscribers outside the lock. Ownership is NOT
        filtered here - that is the caller's job, because it needs the request
        to answer it (see job_owner_ok), and in open mode there are no owners to
        filter on at all.
        """
        with self._lock:
            jobs = list(self._jobs.values())
        if visible is not None:
            jobs = [j for j in jobs if visible(j.owner)]
        return sorted((j.summary() for j in jobs),
                      key=lambda s: s["created_at"], reverse=True)

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def has_running(self, kind: str) -> bool:
        """Whether a job of *kind* is currently running, so a caller can tell
        "still actively installing" apart from "abandoned mid-install" without
        its own job-tracking state."""
        return bool(self.running(kind))

    def running(self, kind: str) -> list[Job]:
        """The jobs of *kind* that are currently running."""
        with self._lock:
            return [j for j in self._jobs.values() if j.kind == kind and j.status == "running"]

    def _gc(self) -> None:
        """Drop jobs that finished more than _TTL_S ago.

        Keyed on finished_at, NOT created_at: a job that RAN for longer than the
        TTL would otherwise be past the cutoff the moment it finished.

        A still-running job is never swept at any age. created_at travels in the
        summary, so a client can tell a six-second job from a six-hour one.
        """
        cutoff = time.time() - self._TTL_S
        stale = [
            jid for jid, j in self._jobs.items()
            if j.status != "running" and j.note is None
            and (j.finished_at if j.finished_at is not None else j.created_at) < cutoff
        ]
        for jid in stale:
            del self._jobs[jid]
