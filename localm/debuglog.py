# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Debug mode for localm.

Enabled with ``--debug`` on ``localm gui`` / ``serve`` / ``run`` or by
setting ``LOCALM_DEBUG=1``. When active:

- A timestamped log file is created under ``<data dir>/logs/``.
- Python logging (logger ``localm``) writes DEBUG records to it.
- The native llama.cpp stderr stream - normally suppressed to keep chat
  output clean - is redirected INTO the log file instead of discarded.
  Native aborts (e.g. batch-size violations) print their reason there,
  which is exactly the information needed to analyse a hard crash.
- The raw, pre-scrub model output (including internal markers such as
  thinking-channel tags) is written to the log after each generation.
  Chat output itself stays scrubbed - tags never reach the user.

The env var is the single source of truth so child processes (jobs,
managed servers) inherit debug mode automatically. LOCALM_DEBUG holds the
log file path so every process in the tree appends to the same file.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import itertools
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

_ENV_VAR = "LOCALM_DEBUG"

logger = logging.getLogger("localm")


_debug_console_only = False


def debug_enabled() -> bool:
    return bool(os.environ.get(_ENV_VAR))


def no_native_trace_detail(privacy_skipped: bool) -> str:
    """The sentence a crash report carries when no native-fault trace was
    captured. With *privacy_skipped* (no trace was armed because
    ``audit.diagnostics_allowed`` was False: privacy mode, or a session mode
    that could not be read) it says so and how to keep one."""
    if privacy_skipped:
        return (" No native fault trace was captured: crash traces are off in this "
                "session (privacy mode keeps none). Turn on keep diagnostics "
                "(Settings > Privacy & data > Keep diagnostics for bug reports, or "
                "localm config keep_diagnostics true) to "
                "capture one if it happens again.")
    return " No native fault trace was captured for this exit."


def native_fault_hint() -> str:
    """Trailing parenthetical for a native-fault message that already logged
    the full trace via ``logger.error``: names the debug log file when one
    exists, or how to get one next time when it does not."""
    if debug_enabled():
        return "full trace in the debug log"
    return "rerun with --debug to save the full trace to a log file"


def debug_content_enabled() -> bool:
    """Whether the debug log may include raw CHAT CONTENT (a user prompt or a model
    reply). True only when the debug log is on AND no relevant session mode is
    privacy, no coder session is in privacy and no request that carries privacy
    mode is being answered (``audit.request_privacy``) - so privacy mode NEVER
    persists chat content to the debug log, even
    when ``--debug`` or ``keep_diagnostics`` enabled the log file for OPERATIONAL
    diagnostics. Fail-safe: no content when the mode cannot be resolved.

    This is the gate for any raw prompt/response logging (e.g. the GGUF backend's
    "raw model output" line). Operational lines (requests, timings, errors) stay
    on ``debug_enabled()``; only chat CONTENT is held to this stricter bar."""
    if not debug_enabled():
        return False
    try:
        from localm.audit import (SessionMode, any_coder_session_is_privacy,
                                  effective_mode, request_is_privacy)
        # A request that carries privacy mode to a server in another mode.
        if request_is_privacy():
            return False
        # Suppress content if ANY of these surfaces is privacy: the backend that
        # produces the content (llamacpp/llama.py) is surface-agnostic and serves
        # coder sessions through the same generation path as chat/server, so a
        # coder-only privacy override (coder_mode / .localcoder/config.toml) must
        # suppress it too, even when chat/server are not privacy.
        for surface in ("server", "chat", "coder"):
            if effective_mode(surface) == SessionMode.PRIVACY:
                return False
        # effective_mode("coder") above is called with no cwd, so it can never
        # see a project's own .localcoder/config.toml privacy pin. A coder
        # session that resolved privacy that way publishes it here instead.
        if any_coder_session_is_privacy():
            return False
        return True
    except Exception:
        return False   # fail-safe: no chat content on disk


def log_content(msg: str, *args, level: int = logging.DEBUG) -> bool:
    """Write chat content to the debug log when :func:`debug_content_enabled`
    says so, and return whether it did. The record goes to the content logger
    with every further line prefixed, which is what keeps it out of a bug
    report. Every log line that holds chat content is written with this."""
    if not debug_content_enabled():
        return False
    _write_content(level, msg, args)
    return True


def _content_names() -> tuple[str, str]:
    """``(CONTENT_LOGGER, CONTENT_LINE_PREFIX)`` of ``_log_digest``."""
    from localm._log_digest import CONTENT_LINE_PREFIX, CONTENT_LOGGER
    return CONTENT_LOGGER, CONTENT_LINE_PREFIX


def _write_content(level: int, msg: str, args: tuple) -> None:
    name, prefix = _content_names()
    text = msg % args if args else msg
    logging.getLogger(name).log(level, "%s", ("\n" + prefix).join(text.splitlines()))


def native_content_allowed() -> bool:
    """Whether a native runtime message carrying generated text may be kept in
    the debug log. While a :func:`dedup_native_stderr` scope is open its
    redaction state decides (a scope redacts for a privacy request queued
    beside others); with none open :func:`debug_content_enabled` does."""
    if not debug_enabled():
        return False
    with _dedup_scopes_lock:
        scopes = list(_dedup_scopes)
    if scopes:
        return not any(scope.redact for scope in scopes)
    return debug_content_enabled()


def honor_env_debug() -> None:
    """Open the debug log file when debug was requested via the LOCALM_DEBUG env
    var (e.g. ``LOCALM_DEBUG=1 localm run ...``), not only via the ``--debug``
    flag. A truthy-but-non-path value ("1"/"true"/"yes") is the user's request
    and gets a new log file; a real path was inherited from a parent process
    (a re-executed server) and is opened in append mode, so this process writes
    to the same file."""
    if debug_enabled():
        enable_debug()


_deferred_records: list[tuple[int, str, tuple]] = []


def defer_log(level: int, msg: str, *args) -> None:
    """Queue a diagnostic raised BEFORE any log handler exists, for replay once
    one does. Use this instead of ``logger.<level>()`` at MODULE-IMPORT scope.

    Import-time code in ``localm/cli/**`` runs before Click invokes ``main()``
    (which calls install_ring_buffer) and before any ``enable_debug()``, so at
    that moment the localm logger has no handler and still inherits the root's
    WARNING threshold. A plain ``logger.debug()`` there is therefore dropped AT
    THE CALL and no later handler can recover it. Queued records are replayed by
    enable_debug(), so they reach the debug log whichever way debug is turned on
    (LOCALM_DEBUG via honor_env_debug, or a per-command --debug flag later in the
    run).

    Bounded: a runaway producer can never grow this without limit."""
    if len(_deferred_records) < 100:
        _deferred_records.append((level, msg, args))


def _flush_deferred() -> None:
    """Emit and clear anything defer_log() queued. Idempotent: the queue is
    drained, so a second enable_debug() call replays nothing twice."""
    global _deferred_records
    pending, _deferred_records = _deferred_records, []
    for level, msg, args in pending:
        logger.log(level, msg, *args)


def uvicorn_log_level() -> str:
    """The uvicorn log level for a server launch: verbose ``info`` in debug mode
    so the console window shows requests / connections / errors live, otherwise
    the quiet ``warning`` default."""
    return "info" if debug_enabled() else "warning"


# --------------------------------------------------------------------------- #
#  Always-on in-memory recent-activity buffer                                  #
#                                                                              #
#  A bounded, in-memory ring buffer that captures recent INFO+ log records     #
#  ALWAYS, so the bug reporter can show the last breadcrumbs (model loads,     #
#  backend pick, swaps, warnings, errors) regardless of debug mode - the       #
#  on-disk debug log only exists under --debug.                                #
#                                                                              #
#  Privacy: INFO and above ONLY. The raw, pre-scrub model output (chat content)#
#  is logged at DEBUG (inference/backends/llamacpp/llama.py), so it never lands #
#  in this buffer even when --debug is on. Nothing here is written to disk on   #
#  its own; it only leaves the machine if the user files AND sends a report,    #
#  which they review and edit first.                                           #
#                                                                              #
#  PROCESS-LOCAL, NOT WHOLE-APP. install_ring_buffer() (below) is called once,  #
#  at CLI startup, in the SERVER/parent process only. An isolated worker child  #
#  (multiprocessing "spawn" - llamacpp/_runner.py, _hf_runner.py, etc.) is a    #
#  fresh interpreter that never runs that call, so this buffer does not exist   #
#  there: an INFO-level logger.info(...) inside a child is a genuine NO-OP      #
#  unless the child has ALSO run attach_child_logging() (which requires --debug #
#  already on - see that function below) - it never reaches THIS buffer either  #
#  way, since a spawned child cannot share this module's in-memory state with   #
#  its parent. INFO alone does not guarantee "reaches a bug report"; it only    #
#  does so for code that executes in the process that called install_ring_     #
#  buffer(). A child-side breadcrumb needs an explicit relay over its own IPC   #
#  (an extra envelope back to the parent, which then logs it itself) to land    #
#  here: llamacpp/_runner.py's ModelRunner.chat_stream logs its own             #
#  parent-side markers rather than relying on the child's INFO calls.           #
# --------------------------------------------------------------------------- #

_RING_CAPACITY = 400
_RING_MAX_RECORD_CHARS = 2000
_RING_MAX_TAIL_CHARS = 500


class _CleanFormatter(logging.Formatter):
    """A formatter whose message and traceback hold no text a person typed or a
    model produced (``typedtext.clean``). Records of the content logger, which
    are that text, are formatted as they are."""

    def format(self, record: logging.LogRecord) -> str:
        if record.name == _content_names()[0]:
            return super().format(record)
        from localm import typedtext
        cleaned = logging.makeLogRecord(record.__dict__)
        message = record.getMessage()
        cleaned.msg, cleaned.args = typedtext.clean(message), None
        trace = record.exc_text or (
            self.formatException(record.exc_info) if record.exc_info else "")
        cleaned.exc_info, cleaned.exc_text = None, typedtext.clean_trace(trace) or None
        typedtext.note_written(cleaned.msg)
        if cleaned.exc_text:
            typedtext.note_written(cleaned.exc_text)
        return super().format(cleaned)


def _clip_record(text: str, exc_text: Optional[str] = None) -> str:
    """Return text cut to _RING_MAX_RECORD_CHARS with a visible truncation suffix.
    A clipped record that carries a traceback (*exc_text*) keeps the traceback's
    final ``ExceptionType: message`` line after the suffix, cut to
    _RING_MAX_TAIL_CHARS."""
    if len(text) <= _RING_MAX_RECORD_CHARS:
        return text
    clipped = f"{text[:_RING_MAX_RECORD_CHARS]}...(truncated, {len(text)} chars)"
    lines = [ln for ln in (exc_text or "").splitlines() if ln.strip()]
    if lines:
        clipped += "\n" + lines[-1][:_RING_MAX_TAIL_CHARS]
    return clipped


class _RingBufferHandler(logging.Handler):
    """A logging handler that keeps the last N rendered records in memory."""

    def __init__(self, capacity: int = _RING_CAPACITY) -> None:
        super().__init__(level=logging.INFO)
        self._buf: collections.deque[str] = collections.deque(maxlen=capacity)
        self.setFormatter(_CleanFormatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            from localm import typedtext
            render = self.format          # bound logging.Handler renderer
            exc_text = typedtext.clean_trace(record.exc_text) if record.exc_text else None
            if record.exc_info:
                formatter = self.formatter or logging.Formatter()
                exc_text = typedtext.clean_trace(
                    formatter.formatException(record.exc_info))
            self.keep(_clip_record(render(record), exc_text))
        except Exception:
            # A logging handler must never raise into the code that logged.
            self.handleError(record)

    def keep(self, entry: str) -> None:
        """Append *entry* and hand it to the sink of ``set_activity_sink``."""
        with _activity_lock:
            self._buf.append(entry)
            if _activity_sink is not None:
                _activity_sink(entry)

    def snapshot(self) -> list:
        return list(self._buf)


# Most records one log writer holds before it drops new ones.
# See test_a_blocked_stream_holds_at_most_the_bound.
_MAX_QUEUED_RECORDS = 10_000


class _LogWriter:
    """The thread that writes one handler's log records to its stream.

    A handler built on ``_OffThreadEmit`` formats a record on the thread that
    logged it and queues the text on its own writer, so a slow or blocked stream
    (a disk saturated by a model load, a paused console) never blocks the
    logging thread, the server's event loop included, nor another handler's
    stream. Records are written in the order they were queued. ``drain`` waits
    until everything queued before it is written.

    At most ``_MAX_QUEUED_RECORDS`` records wait at once; a record logged
    beyond that is dropped and counted, and once every queued record is written
    one line says how many were dropped."""

    def __init__(self, handler: _OffThreadEmit) -> None:
        import queue
        self.handler = handler
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        # Reentrant, like every lock a log call takes: the garbage collector can run a
        # ``__del__`` that logs on the thread that holds it.
        # See test_a_log_call_inside_a_log_call_does_not_lock.
        self._count_lock = threading.RLock()
        self._queued = 0
        self._dropped = 0
        self._thread: Optional[threading.Thread] = None
        self._start_lock = threading.RLock()
        self._starting = False

    def _ensure_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        with self._start_lock:
            if self._starting or (self._thread is not None and self._thread.is_alive()):
                return
            self._starting = True
            try:
                self._thread = threading.Thread(target=self._run, name="localm-log-writer",
                                                daemon=True)
                self._thread.start()
            finally:
                self._starting = False

    def on_writer_thread(self) -> bool:
        return threading.current_thread() is self._thread

    def put(self, text: str, record: logging.LogRecord) -> None:
        if self.on_writer_thread():
            self.handler._write(text, record)
            return
        self.queue(text, record)

    def queue(self, text: str, record) -> None:
        """``put``, but never writes on the calling thread, not even on the writer
        thread itself."""
        self._ensure_thread()
        with self._count_lock:
            if self._queued >= _MAX_QUEUED_RECORDS:
                self._dropped += 1
                return
            self._queued += 1
        self._queue.put((text, record))

    def pending(self) -> int:
        """How many records are queued and not yet written."""
        with self._count_lock:
            return self._queued

    def dropped(self) -> int:
        """How many records were dropped since the last drop line."""
        with self._count_lock:
            return self._dropped

    def drain(self, timeout: float = 5.0) -> bool:
        """Wait until every record queued before this call is written, up to
        *timeout* seconds. True when it was; True at once on the writer thread
        itself or when nothing was ever queued."""
        done = self.mark()
        return done is None or done.wait(timeout)

    def mark(self) -> Optional[threading.Event]:
        """An event set once every record queued before this call is written;
        None when there is nothing to wait for (on the writer thread itself, or
        nothing was ever queued)."""
        if self.on_writer_thread() or self._thread is None:
            return None
        self._ensure_thread()
        done = threading.Event()
        self._queue.put(done)
        return done

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if isinstance(item, threading.Event):
                item.set()
                continue
            text, record = item
            with self._count_lock:
                self._queued -= 1
            self._write(text, record)
            with self._count_lock:
                dropped = self._dropped if self._queued == 0 else 0
                self._dropped -= dropped
            if dropped:
                self._write_drop_line(dropped)

    def _write(self, text: str, record: logging.LogRecord) -> None:
        try:
            self.handler._write(text, record)
        except RecursionError:
            self.handler.handleError(record)

    def _write_drop_line(self, dropped: int) -> None:
        record = logger.makeRecord(
            logger.name, logging.WARNING, __file__, 0,
            "debug log: %d records were dropped while %s did not accept writes",
            (dropped, _describe_handler(self.handler)), None)
        try:
            text = self.handler.format(record) + self.handler.terminator
        except Exception:
            self.handler.handleError(record)
            return
        self._write(text, record)


class _Writers:
    """Every ``_LogWriter`` in this process."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._all: list[_LogWriter] = []

    def add(self, writer: _LogWriter) -> None:
        with self._lock:
            self._all.append(writer)

    def all(self) -> list[_LogWriter]:
        with self._lock:
            return list(self._all)

    def drain(self, timeout: float = 5.0) -> bool:
        """``_LogWriter.drain`` on every writer, sharing one *timeout*; True
        when all of them were drained."""
        return not self.stuck(timeout)

    def stuck(self, timeout: float = 5.0, *, files_only: bool = False) -> list[_LogWriter]:
        """The writers that did not drain within *timeout* seconds; every
        writer (with *files_only*, every debug log file writer) is drained at
        once against the same deadline."""
        deadline = time.monotonic() + timeout
        marks = [(writer, writer.mark()) for writer in self.all()
                 if not files_only or isinstance(writer.handler, logging.FileHandler)]
        return [writer for writer, done in marks
                if done is not None
                and not done.wait(max(0.0, deadline - time.monotonic()))]


_log_writer = _Writers()
_writer_create_lock = threading.RLock()


class _OffThreadEmit(logging.StreamHandler):
    """A ``logging.StreamHandler`` whose ``emit`` formats the record on the
    calling thread and hands the text to the handler's own ``_LogWriter``; the
    stream write and flush run on that writer's thread. A write that fails is
    reported through ``handleError`` there, as a synchronous handler would.
    The handler's own lock, which ``Handler.handle`` holds around ``emit``, is
    never held during a write. ``flush`` waits up to two seconds for the queued
    records to be written. See test_a_blocked_log_stream_does_not_stall_a_request."""

    _writer: Optional[_LogWriter] = None

    def writer(self) -> _LogWriter:
        writer = self._writer
        if writer is None:
            with _writer_create_lock:
                new = _LogWriter(self)
                writer = self._writer
                if writer is None:
                    writer = self._writer = new
                    _log_writer.add(writer)
        return writer

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = self.format(record) + self.terminator
            self.writer().put(text, record)
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)

    def flush(self) -> None:
        writer = self._writer
        if writer is not None:
            writer.drain(2.0)

    def _write(self, text: str, record: logging.LogRecord) -> None:
        try:
            stream = self.stream
            if stream is None and isinstance(self, logging.FileHandler):
                # As FileHandler.emit: a closed file handler reopens its file.
                # See test_a_closed_file_handler_reopens_its_file.
                self.stream = stream = self._open()
            if stream is None:
                raise ValueError("log handler has no stream")
            stream.write(text)
            stream.flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)


class _OffThreadFileHandler(_OffThreadEmit, logging.FileHandler):
    """The debug log file handler; writes on its log writer thread."""


class _OffThreadStreamHandler(_OffThreadEmit, logging.StreamHandler):
    """The console mirror; writes on its log writer thread."""


def drain_debug_log(timeout: float = 1.0) -> bool:
    """Wait up to *timeout* seconds until every record queued for a debug log
    FILE in this process is written, so a reader of the file sees them. True
    when they all were; a file writer that was not is named in a WARNING
    written to the other handlers (``_report_stuck``). Call before reading,
    copying or appending to the debug log file. Never raises."""
    try:
        stuck = _log_writer.stuck(timeout, files_only=True)
    except Exception:
        return False
    _report_stuck(stuck, "before the debug log file was read")
    return not stuck


def _report_stuck(stuck: list, when: str) -> None:
    """A WARNING, written to every handler other than the stuck one, naming
    each writer in *stuck* with its pending and dropped record counts and
    *when* it was found stuck. Never raises."""
    for writer in stuck:
        try:
            record = logger.makeRecord(
                logger.name, logging.WARNING, __file__, 0,
                "debug log: %d records for %s were not written %s, and %d were "
                "dropped (its stream did not accept writes)",
                (writer.pending(), _describe_handler(writer.handler), when,
                 writer.dropped()),
                None)
            for h in list(logger.handlers):
                if h is not writer.handler and record.levelno >= h.level:
                    h.handle(record)
        except Exception:
            pass


def _describe_handler(handler: logging.Handler) -> str:
    name = getattr(handler, "baseFilename", None)
    return f"the debug log file {name}" if name else "the console"


def _drain_at_exit() -> None:
    _log_writer.drain(2.0)


atexit.register(_drain_at_exit)


def flush_log_handlers(timeout: float = 5.0) -> None:
    """Write every queued log record, then flush all handlers on the localm
    logger. A handler whose records could not all be written within *timeout*
    seconds (its stream blocks) is named in a WARNING written to the other
    handlers, and is not flushed.

    Call immediately before os.execv() or os._exit() so no log line is lost
    when the process image is replaced or ends. Never raises."""
    try:
        stuck = _log_writer.stuck(timeout)
    except Exception:
        stuck = []
    _report_stuck(stuck, "before this process restarted or stopped")
    stuck_handlers = {id(writer.handler) for writer in stuck}
    for h in list(logger.handlers):
        if id(h) in stuck_handlers:
            continue
        try:
            h.flush()
        except Exception:
            pass


def _exit_past_dotnet(code: int) -> None:
    """On Windows with the .NET runtime loaded in this process, end it through
    ExitProcess, which does not run the runtime's managed shutdown. Otherwise
    do nothing."""
    if sys.platform == "win32" and "clr" in sys.modules:
        import _winapi

        _winapi.ExitProcess(code)


def end_process(code: int) -> None:
    """Write out the log (flush_log_handlers), then end this process with exit
    status *code* (_exit_past_dotnet, else os._exit). No atexit handler runs and
    no thread is joined. A plugin load it ends is not blamed (procs.ended). Never
    returns."""
    procs = sys.modules.get("localm.procs")
    if procs is not None:
        procs.ended(os.getpid())
    flush_log_handlers()
    _exit_past_dotnet(code)
    os._exit(code)


def dump_ring_buffer() -> None:
    """Save the in-memory ring buffer to disk to survive os.execv."""
    if _ring_handler:
        try:
            import json
            from localm.config import HOME_DIR
            path = HOME_DIR / "run" / "ring_buffer.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(list(_ring_handler._buf)), encoding="utf-8")
        except Exception:
            pass

def load_ring_buffer() -> None:
    """Load the saved ring buffer from disk after os.execv."""
    if _ring_handler:
        try:
            from localm.config import HOME_DIR
            import json
            path = HOME_DIR / "run" / "ring_buffer.json"
            if path.exists():
                items = json.loads(path.read_text(encoding="utf-8"))
                _ring_handler._buf.extend(items)
                path.unlink(missing_ok=True)
        except Exception:
            pass

_ring_handler: Optional[_RingBufferHandler] = None


def install_ring_buffer(capacity: int = _RING_CAPACITY) -> bool:
    """Attach the always-on in-memory recent-activity buffer to the localm logger.

    Idempotent. Captures INFO and above (never DEBUG, so no raw model output /
    chat content) into a bounded ring the bug reporter can dump. Returns True if
    it installed on this call.

    Also ensures a WARNING+ console mirror exists (via ``_add_console_handler``)
    so a WARNING or above still reaches stderr on an ordinary, non-debug run:
    this is the only handler this logger gets outside debug mode, and without
    it the record is captured here but never shown live. INFO stays
    console-silent, matching the previous behaviour. A later ``enable_debug()``
    or ``attach_child_logging()`` lowers that same handler's level further
    (never raises it), so the debug-mode mirror still shows everything.
    """
    global _ring_handler
    if _ring_handler is not None:
        return False
    handler = _RingBufferHandler(capacity)
    logger.addHandler(handler)
    _add_console_handler(logging.WARNING)
    # The localm logger otherwise inherits the root's WARNING threshold, which
    # would drop the INFO breadcrumbs we want. Lower it to INFO. The ring
    # handler and the WARNING console handler each apply their own level on
    # top of this, so lowering the logger here does not add console output.
    # A later enable_debug() drops the level further to DEBUG; the ring
    # handler's own INFO level still keeps DEBUG (chat content) out of the buffer.
    if logger.level == logging.NOTSET or logger.level > logging.INFO:
        logger.setLevel(logging.INFO)
    _ring_handler = handler
    load_ring_buffer()
    return True


_activity_lock = threading.RLock()
_activity_sink: Optional[Callable[[str], None]] = None


def set_activity_sink(sink: Optional[Callable[[str], None]]) -> None:
    """Give *sink* the recent-activity entries there are, then every later one as it is
    added; None ends it. *sink* must not wait or log: it is called on the logging
    thread."""
    global _activity_sink
    with _activity_lock:
        entries = recent_activity()
        _activity_sink = sink
        if sink is not None:
            for entry in entries:
                sink(entry)


def recent_activity() -> list:
    """The buffered recent log lines (oldest first), or [] when not installed."""
    return _ring_handler.snapshot() if _ring_handler is not None else []


def _stable_console_stream():
    """A private duplicate of the current stderr, taken once, so the console
    mirror is immune to the OS-level fd-2 redirection the llama.cpp backend uses
    to silence native model output (``_quiet_stderr`` / ``_capture_stderr`` in
    inference/backends/llamacpp/llama.py dup2 a file over fd 2 around every model
    load and every generation).

    The mirror writes through stderr. Without this isolation it writes through
    fd 2 *while that fd is being juggled*, which on Windows raises
    "OSError: [WinError 6] The handle is invalid" on nearly every log line during
    those windows - flooding the console and burying real errors.
    Duplicating the fd once keeps the mirror pointed at the original console no
    matter what later happens to fd 2.

    This only changes WHERE the mirror writes; it never drops a record. Every
    record is ALSO written by the file handler unconditionally, so no log line,
    and in particular no error, is silenced by this path. Returns None when
    stderr has no duplicable fd (e.g. a fully detached process); the caller then
    falls back to the live stream rather than losing the mirror.
    """
    stream = sys.stderr
    try:
        fd = stream.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    try:
        dup_fd = os.dup(fd)
    except OSError:
        return None
    try:
        return os.fdopen(
            dup_fd, "w", buffering=1,
            encoding=getattr(stream, "encoding", None) or "utf-8",
            errors="backslashreplace", closefd=True)
    except OSError:
        # Cleanup of OUR OWN just-created descriptor on a construction failure -
        # this suppresses nothing of the application's; it only avoids leaking
        # the dup when fdopen itself fails. The caller falls back to live stderr.
        with contextlib.suppress(OSError):
            os.close(dup_fd)
        return None


def _add_console_handler(level: int = logging.NOTSET) -> None:
    """Mirror logs to the server console (stderr) at *level* and above.
    Idempotent: a real (non-file) StreamHandler is added at most once. A
    FileHandler is a StreamHandler subclass, so it is explicitly excluded.
    If one already exists, its level is LOWERED to *level* when that is more
    permissive, and never raised - so a later, stricter caller can never
    silence a broader mirror an earlier caller already installed.

    The stream is a private duplicate of stderr (see ``_stable_console_stream``)
    so the mirror is NOT disrupted by the fd-2 redirection that silences native
    llama.cpp output. The mirror never swallows a record either way: the file
    handler always carries every line, so nothing is hidden if a console write
    ever does fail (logging then reports that failure loudly)."""
    for h in logger.handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            if level < h.level:
                h.setLevel(level)
            return
    stream = _stable_console_stream()
    if stream is None:
        # No duplicable stderr fd (e.g. a detached process): fall back to the
        # live stream. No worse than before, and the file handler still carries
        # every record - this fallback never silences anything.
        stream = sys.stderr
    handler = _OffThreadStreamHandler(stream)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("%(levelname)-7s %(name)s: %(message)s"))
    logger.addHandler(handler)


@contextlib.contextmanager
def suppress_console_mirror():
    """Temporarily detach the debug-mode console-mirroring handler (see
    ``_add_console_handler`` above) so a log record emitted during this block
    reaches only the FILE handler (when debug mode is on), never the shared
    terminal - nothing is lost, only the LIVE view is paused, same
    "never drop a record" contract as ``dedup_native_stderr``.

    The console mirror's stream is ``_stable_console_stream()``, a private
    duplicate of stderr, so it does not write through fd 2 at all: an fd-2
    redirect (``_quiet_stderr``/``_capture_stderr``/``dedup_native_stderr`` in
    ``inference/backends/llamacpp/llama.py``) does not reach it, and this
    context manager is what pauses it.

    The case this covers: an isolated child process (the GGUF chat backend's
    model-load worker) calling ``logger.info(...)`` in debug mode writes
    straight to the shared terminal from a DIFFERENT process than the one
    rendering a parent-owned Rich ``Progress``/``Live`` display - the parent
    has zero visibility into that write, so its cursor-position bookkeeping
    desyncs and a stale frame is stranded on screen (see
    ``llamacpp/llama.py``'s ``LlamaCpp.__init__``, which pairs this with its
    merged native-call redirect scope).

    A no-op only when no console mirror exists at all (before
    ``install_ring_buffer()`` has ever run). In an ordinary non-debug run the
    paused handler is the WARNING-and-above mirror ``install_ring_buffer()``
    installs, not a debug-only one; a record emitted inside this block still
    reaches the ring buffer (a different handler) either way, and reaches the
    file handler too when debug mode is on - only the live console view is
    paused."""
    mirror = None
    for h in logger.handlers:
        if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler):
            mirror = h
            break
    if mirror is None:
        yield
        return
    if isinstance(mirror, _OffThreadEmit):
        mirror.writer().drain(1.0)
    logger.removeHandler(mirror)
    try:
        yield
    finally:
        logger.addHandler(mirror)


def log_file_path() -> Optional[Path]:
    """The active debug log file, or None when debug mode is off."""
    value = os.environ.get(_ENV_VAR, "")
    if value and value not in ("1", "true", "yes"):
        return Path(value)
    return None


def logs_dir() -> Path:
    from localm.config import HOME_DIR
    return HOME_DIR / "logs"


# --- Hang watchdog (event-loop stall capture) ------------------------------ #
# The server runs on a single asyncio event loop; if any callback blocks it (a
# synchronous driver/subprocess/IO call), the WHOLE server freezes while the box
# looks idle. The watchdog (wired in http_server.lifespan) runs a plain thread
# OFF the loop that dumps every thread's stack to a file when the loop stops
# ticking, so an intermittent freeze is captured instead of lost.
#
# It is ON BY DEFAULT: a non-technical tester never has to set anything, and its
# steady-state cost is ~one wakeup/second on a background thread (the trace file
# is opened LAZILY, only if a real stall happens, so a healthy run leaves nothing
# behind). LOCALM_HANG_WATCHDOG=0/false/off turns it off; =1/true/on ALSO enables
# the verbose extras (asyncio debug + slow-callback logging).
_HANG_ENV = "LOCALM_HANG_WATCHDOG"
_HANG_SECS_ENV = "LOCALM_HANG_WATCHDOG_SECS"
_HANG_OFF = frozenset({"0", "false", "off", "no"})
_HANG_ON = frozenset({"1", "true", "on", "yes"})


def hang_watchdog_active() -> bool:
    """Whether the event-loop stall watchdog runs. ON unless explicitly disabled
    (LOCALM_HANG_WATCHDOG=0/false/off), so a tester's freeze is captured with no
    setup on their part."""
    return os.environ.get(_HANG_ENV, "").strip().lower() not in _HANG_OFF


def hang_watchdog_verbose() -> bool:
    """Whether the extra, noisier diagnostics (asyncio debug mode + slow-callback
    logging) are on. Explicit opt-in only (LOCALM_HANG_WATCHDOG=1/true/on)."""
    return os.environ.get(_HANG_ENV, "").strip().lower() in _HANG_ON


def hang_watchdog_threshold() -> float:
    """Seconds the event loop may go without a heartbeat before it is declared
    stalled and stacks are dumped. Floored at 2s so a normal slow callback does
    not trip it; default 10s."""
    try:
        return max(2.0, float(os.environ.get(_HANG_SECS_ENV, "10")))
    except ValueError:
        return 10.0


def hang_trace_path() -> Path:
    """One hang-trace file per run under the logs dir (appended to on each
    stall). Kept next to the debug log so a bug report picks it up."""
    d = logs_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"hang_{time.strftime('%Y-%m-%d_%H%M%S')}_{os.getpid()}.log"


def freeze_snapshot_path() -> Path:
    """The file the freeze helper of this process writes to, in the logs dir. It is
    another file than ``hang_trace_path``'s and matches the same ``hang_*_<pid>.log``."""
    path = hang_trace_path()
    head, _, pid = path.stem.rpartition("_")
    return path.with_name(f"{head}-snapshot_{pid}.log")


# --- Native-fault trace for an isolated CHILD process ---------------------- #
# A child that dies from a native SIGNAL (SIGILL/SIGSEGV/SIGABRT/SIGBUS/SIGFPE)
# never regains control in Python, so no `except` clause and no logging call in
# that child can record why - see llamacpp/_runner.py's _runner_entry. Only a
# signal-safe writer armed BEFORE the fault can, which is what faulthandler is.
# The parent arms nothing itself: it picks the path, hands it to the child, and
# relays whatever the child left there into the shared debug log.
_crash_trace_counter = itertools.count()


def fault_trace_all_threads() -> bool:
    """The ``all_threads`` value for every ``faulthandler.enable`` localm makes:
    False on Windows (the trace holds only the faulting thread), True
    elsewhere. See test_windows_fault_trace_survives_handled_exceptions."""
    return sys.platform != "win32"


def child_crash_trace_path(tag: str) -> Path:
    """A fresh per-child native-fault trace file under the logs dir.
    *tag* names the kind of child (e.g. "gguf-worker") so a leftover file says
    what died.

    CALLED BY THE PARENT, ONCE, and the resulting path is passed to the child
    explicitly rather than recomputed there: `logs_dir()` reads
    `config.HOME_DIR`, which is frozen at IMPORT time, so a spawned child that
    inherited a different LOCALM_HOME would resolve a DIFFERENT directory and
    the two sides would disagree about where the trace went."""
    d = logs_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"crash_{tag}_{os.getpid()}_{next(_crash_trace_counter)}.txt"


_child_crash_trace_fh = None


def arm_child_crash_trace(path, worker: str) -> None:
    """Child side: point faulthandler at *path*, so a death by a native fault leaves a
    trace the parent takes with :func:`take_child_crash_trace`. None arms nothing. A
    failure is logged with *worker*, the kind of child, and never raised."""
    global _child_crash_trace_fh
    if path is None:
        return
    import faulthandler
    try:
        _child_crash_trace_fh = open(path, "w", encoding="utf-8")
        faulthandler.enable(file=_child_crash_trace_fh, all_threads=fault_trace_all_threads())
    except Exception as e:
        logger.warning("%s: could not arm the native-fault trace (%s: %s); a native fault "
                       "in this worker will produce no stack trace", worker,
                       type(e).__name__, e)


def take_child_crash_trace(path, worker: str) -> str:
    """Parent side: the trace a dead child left at *path* (None: none was asked for),
    logged with *worker* and deleted. "" when there is none. Never raises."""
    if path is None:
        return ""
    try:
        trace = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        trace = ""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as e:
        logger.debug("%s: the trace file could not be deleted: %s", worker, e)
    if trace:
        logger.error("%s native fault trace:\n%s", worker, trace)
    return trace


def enable_debug() -> Optional[Path]:
    """
    Turn on debug mode for this process and its children.

    Idempotent: a second call returns the existing log file. When LOCALM_DEBUG
    already names a log file that this process has no handler for (inherited
    from a parent, e.g. across a server restart), that file is opened in append
    mode. Returns None when the log file cannot be created (its folder is not
    writable): debug output then goes to the console only, with one WARNING
    naming the path and the error. Never raises OSError for that.
    """
    global _debug_console_only
    existing = log_file_path()
    if existing is not None:
        attach_child_logging(off_thread=True)
        _flush_deferred()
        return existing
    if _debug_console_only:
        return None

    path = logs_dir() / f"localm_{time.strftime('%Y-%m-%d_%H%M%S')}_{os.getpid()}.log"
    try:
        logs_dir().mkdir(parents=True, exist_ok=True)
        # buffering=1 = line-buffered: each log record is flushed to disk
        # immediately so no lines are lost if the process is killed or os.execv'd.
        stream = open_log_stream(path)
    except OSError as exc:
        _debug_console_only = True
        os.environ[_ENV_VAR] = "1"
        logger.setLevel(logging.DEBUG)
        _add_console_handler()
        install_ring_buffer()
        _install_thread_hook()
        logger.warning("debug log %s could not be created (%s); logging to the "
                       "console only", path, exc)
        _flush_deferred()
        return None
    os.environ[_ENV_VAR] = str(path)

    # delay=True prevents FileHandler from opening the file internally; we then
    # set stream to the line-buffered handle opened above so baseFilename is
    # preserved (used by attach_child_logging to deduplicate) while the fd is
    # opened exactly once with the correct buffer mode.
    handler = _OffThreadFileHandler(path, mode="a", encoding="utf-8", delay=True)
    handler.stream = stream
    handler.setFormatter(_CleanFormatter(
        "%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    _add_console_handler()   # also show debug activity in the console
    install_ring_buffer()    # keep the in-memory breadcrumb buffer for reports

    _install_thread_hook()
    logger.debug("debug mode enabled (pid %d)", os.getpid())
    _flush_deferred()   # replay import-time diagnostics now the log file exists
    return path


def _install_thread_hook() -> None:
    """
    Mirror uncaught thread exceptions into the debug log.

    Worker threads (generation, jobs, agent sessions) otherwise print their
    tracebacks only to the console, where they scroll away - the log file
    must carry them too.
    """
    import threading

    previous = threading.excepthook

    def _hook(args):
        try:
            logger.error(
                "uncaught exception in thread %s",
                getattr(args.thread, "name", "?"),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
        except Exception:
            pass
        previous(args)

    # Idempotent: don't stack hooks on repeated enable calls
    if getattr(threading.excepthook, "_localm_hook", False):
        return
    _hook._localm_hook = True
    threading.excepthook = _hook


_unopenable_child_logs: set[str] = set()


def attach_child_logging(*, off_thread: bool = False) -> None:
    """
    In a child process that inherited LOCALM_DEBUG: attach the file handler
    so this process's logger writes to the shared log file too. The handler
    writes each record before the logging call returns, unless *off_thread*
    (a server process that inherited the log file), where it writes on its log
    writer thread.

    Never raises OSError: when the log file cannot be opened (its folder is
    gone, or it is not writable), the console mirror and the ring buffer are
    still installed and one WARNING per path per process names the path and
    the error; a later call for the same path does nothing. See
    test_a_debug_log_the_worker_cannot_open_does_not_crash_it.
    """
    path = log_file_path()
    if path is None or str(path) in _unopenable_child_logs or any(
        isinstance(h, logging.FileHandler)
        and getattr(h, "baseFilename", "") == str(path)
        for h in logger.handlers
    ):
        return
    open_error = None
    try:
        # buffering=1 = line-buffered: same guarantee as enable_debug() above.
        stream = open_log_stream(path)
    except OSError as exc:
        stream, open_error = None, exc
    if stream is not None:
        # delay=True + manual stream avoids opening the file twice.
        handler_cls = _OffThreadFileHandler if off_thread else logging.FileHandler
        handler = handler_cls(path, mode="a", encoding="utf-8", delay=True)
        handler.stream = stream
        handler.setFormatter(_CleanFormatter(
            "%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    _add_console_handler()   # a managed/child server is verbose too
    install_ring_buffer()    # buffer breadcrumbs for a bug report in this child too
    _install_thread_hook()
    if open_error is not None:
        _unopenable_child_logs.add(str(path))
        logger.warning("debug log %s could not be opened in this process (%s); "
                       "logging to the console only", path, open_error)


def open_log_append(path) -> int:
    """A file descriptor on *path*, created when absent, whose every write lands
    at the file's end, whatever other writers of the file do. The caller closes
    it. Raises OSError when the file cannot be opened."""
    if sys.platform != "win32":
        return os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o666)
    import ctypes
    import msvcrt
    from ctypes import wintypes

    create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    # FILE_APPEND_DATA | SYNCHRONIZE, shared for read and write, OPEN_ALWAYS.
    handle = create(str(path), 0x0004 | 0x00100000, 0x1 | 0x2, None, 4, 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return msvcrt.open_osfhandle(handle, os.O_APPEND)


def open_shared(path, write: bool = False):
    """*path* opened so that it can be renamed and deleted while it is open: as an
    unbuffered binary stream to read or, with *write*, created or emptied, as a UTF-8 text
    stream to write. Raises OSError when it cannot be opened."""
    fd = str(path)
    if os.name == "nt":
        import ctypes
        import msvcrt
        from ctypes import wintypes
        create = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                           wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        # GENERIC_WRITE and CREATE_ALWAYS or GENERIC_READ and OPEN_EXISTING, shared for all.
        handle = create(str(path), 0x40000000 if write else 0x80000000, 0x1 | 0x2 | 0x4, None,
                        2 if write else 3, 0x80, None)
        if handle == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY if write else os.O_RDONLY)
    return (open(fd, "w", encoding="utf-8", errors="replace") if write
            else open(fd, "rb", buffering=0))


def open_log_stream(path):
    """A line-buffered UTF-8 text stream appending to *path* through
    ``open_log_append``. Raises OSError when the file cannot be opened."""
    return open(open_log_append(path), "a", buffering=1, encoding="utf-8",
                errors="backslashreplace")


def native_stderr_target() -> Optional[int]:
    """
    File descriptor that native (llama.cpp) stderr should be redirected to
    during suppression windows: the debug log in debug mode, else None
    (caller falls back to devnull). Records already queued for the file are
    written first (``drain_debug_log``).

    The caller owns the descriptor and must close it after dup2.
    """
    path = log_file_path()
    if path is None:
        return None
    drain_debug_log()
    try:
        return open_log_append(path)
    except OSError:
        return None


# Words in native output, an exit reason or a fault trace that name a GPU
# memory fault, and those that name one or a device fault.
_GPU_MEMORY_WORDS = (
    r"out of (?:device |gpu |video )?memory|outof(?:device)?memory|insufficient (?:gpu|video|device) memory"
    r"|errormemoryallocation|error_out_of_device_memory")
GPU_MEMORY_RE = re.compile(_GPU_MEMORY_WORDS, re.IGNORECASE)
GPU_FAULT_RE = re.compile(
    _GPU_MEMORY_WORDS + r"|device[ _]?lost|device[ _]removed"
    r"|device[ _]hung|device[ _]reset|driver reset|\btdr\b", re.IGNORECASE)

# File the native lines matching GPU_FAULT_RE are appended to
# (set_native_fault_sink), or None.
_native_fault_sink: Optional[str] = None

# Shared integer the native lines matching GPU_MEMORY_RE are counted in
# (set_gpu_memory_counter), or None.
_gpu_memory_counter: Any = None


def set_native_fault_sink(path: Optional[str]) -> None:
    """Append every later native line :func:`note_native_line` gets that
    matches :data:`GPU_FAULT_RE` to the file *path* (at most 400 characters a
    line); None stops it."""
    global _native_fault_sink
    _native_fault_sink = path


def set_gpu_memory_counter(counter) -> None:
    """Add 1 to ``counter.value``, a ``multiprocessing`` integer without a lock,
    for every later native line :func:`note_native_line` gets that matches
    :data:`GPU_MEMORY_RE`; None stops it."""
    global _gpu_memory_counter
    _gpu_memory_counter = counter


def note_native_line(text: str) -> None:
    """Count and keep a native line that names a GPU fault, as
    :func:`set_gpu_memory_counter` and :func:`set_native_fault_sink` say.
    Called with each line before it is grouped, and never with one that holds
    chat or generated text (:class:`_GrammarTraceFolder`). A failed write is
    logged at DEBUG."""
    counter, sink = _gpu_memory_counter, _native_fault_sink
    if counter is None and sink is None or not GPU_FAULT_RE.search(text):
        return
    if counter is not None and GPU_MEMORY_RE.search(text):
        counter.value += 1
    if sink is not None:
        try:
            with open_log_stream(sink) as fh:
                fh.write(str(text)[:400].encode("utf-8", errors="replace").decode("utf-8")
                         .rstrip("\r\n") + "\n")
        except OSError as exc:
            logger.debug("native fault sink %s not written (%s)", sink, exc)


def record_native_line(text: str) -> None:
    """Append a (possibly already-grouped) native log line straight into the
    recent-activity ring buffer, so the GUI status window's live log tail
    shows it too - see appface.py, which polls recent_activity() on a timer.

    Bypasses the logging.Handler chain (does not call logger.info()): a
    debug-mode run already has its own console StreamHandler mirroring
    *structured* localm log calls to the terminal (_add_console_handler), and
    routing native text through the same logger would print it a second time
    there. dedup_native_stderr() below writes the terminal copy itself
    directly, so this function's only job is the ring buffer / GUI side.
    """
    if _ring_handler is None:
        return
    from localm import typedtext
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    _ring_handler.keep(
        _clip_record(f"{stamp} INFO    localm.native: {typedtext.clean(text)}"))


class _LineGrouper:
    """Collapses a stream of lines into repeat-count groups, tolerating a small
    REPEATING SET of up to _MAX_PENDING distinct lines - not just a line
    repeated immediately after itself.

    Native ggml/llama.cpp stderr often alternates between a handful of
    DISTINCT lines rather than repeating one line twice in a row (e.g.
    ggml-cuda's "CUDA graph warmup complete" / "...warmup reset", toggled
    every call), and the same stream also carries "CUDA Graph id N reused",
    where N varies.

    Grouping is therefore keyed on a DIGIT-NORMALISED template, not the raw
    line. A template seen with ONE variant renders as the bare line or
    "line(N)"; a template collapsed across variants renders as
    "<template> (xCOUNT, N distinct)".

    Up to _MAX_PENDING distinct lines are held open at once as an LRU set,
    each with its own running count: a line that matches one already pending
    increments it in place and marks it most-recently-used; a genuinely new
    distinct line, once the set is full, evicts and emits the LEAST-recently-
    used slot to make room. LRU (not first-seen order) matters here because a
    one-off line that never repeats (the "id N" line above) must cycle
    straight through the set without evicting a slot that IS actively
    repeating - otherwise every unrelated one-off line between repeats would
    reset the count on the very thing this class exists to collapse.
    _MAX_PENDING=1 reduces to a single-line lookback exactly. Nothing is
    dropped: every distinct line is eventually emitted exactly once, either
    bare (a run of 1) or with its repeat count.

    Generic - no CUDA-specific string appears in this class - so another
    backend's own repeating cycle collapses too."""

    # Small and bounded: enough to hold a short repeating cycle open across
    # one-off lines interleaved with it, while keeping a genuinely
    # non-repeating stream's reordering latency (at most _MAX_PENDING lines)
    # small.
    _MAX_PENDING = 8

    # Grouping key: the line with every run of digits replaced, so lines that
    # differ ONLY in an embedded number share one pending slot.
    _DIGITS_RE = re.compile(r"\d+")
    _PLACEHOLDER = "<N>"

    # Cap on how many distinct raw variants of one template are retained, purely
    # so a stream that never repeats cannot turn this into unbounded memory.
    # Past the cap the variants are no longer individually recoverable and the
    # count is reported as "N+".
    _MAX_VARIANTS = 256

    # Template collapse is a FALLBACK for what exact matching cannot serve, not
    # a replacement for it. Two conditions, BOTH required:
    #
    #   1. more distinct variants than _MAX_PENDING. At or below that, every
    #      variant fits in its own slot and exact matching already groups each
    #      one with its own count, which is more informative than a
    #      placeholder.
    #   2. genuine repetition - the average variant seen at least
    #      _COLLAPSE_MIN_REPEATS times. Without this, "load_tensors: layer 0
    #      assigned to device ROCm0" through "layer 27 ..." would compress 28
    #      informative lines into one, losing every layer number. That is a
    #      LIST of distinct messages, not a flood.
    _COLLAPSE_MIN_REPEATS = 2

    def __init__(self, emit) -> None:
        self._emit = emit
        # key -> [count, {variant: count}, overflowed]. The inner dict is
        # insertion-ordered, so variants can be replayed in arrival order.
        self._pending: collections.OrderedDict[str, list] = collections.OrderedDict()

    @classmethod
    def _key(cls, line: str) -> str:
        return cls._DIGITS_RE.sub(cls._PLACEHOLDER, line)

    def feed(self, line: str) -> None:
        key = self._key(line)
        entry = self._pending.get(key)
        if entry is not None:
            self._pending.move_to_end(key)
            entry[0] += 1
            if line in entry[1]:
                entry[1][line] += 1
            elif len(entry[1]) < self._MAX_VARIANTS:
                entry[1][line] = 1
            else:
                entry[2] = True
            return
        if len(self._pending) >= self._MAX_PENDING:
            _oldest_key, oldest = self._pending.popitem(last=False)
            self._emit_one(*oldest)
        self._pending[key] = [1, {line: 1}, False]

    def _emit_one(self, count: int, variants: dict, overflowed: bool) -> None:
        # ONE variant -> the bare line, or the line with its repeat count.
        if len(variants) == 1 and not overflowed:
            line, n = next(iter(variants.items()))
            self._emit(line if n <= 1 else f"{line}({n})")
            return
        # Anything exact matching could have handled, or that is a list rather
        # than a flood, is emitted per-variant with its own count. See
        # _COLLAPSE_MIN_REPEATS for both conditions.
        if not overflowed and (len(variants) <= self._MAX_PENDING
                               or count < self._COLLAPSE_MIN_REPEATS * len(variants)):
            for line, n in variants.items():
                self._emit(line if n <= 1 else f"{line}({n})")
            return
        # A genuine flood. The varying part becomes a placeholder rather than one
        # arbitrary value, and the distinct count is KEPT, so the line is
        # counted rather than silenced.
        n_distinct = f"{len(variants)}+" if overflowed else str(len(variants))
        template = self._key(next(iter(variants)))
        self._emit(f"{template} (x{count}, {n_distinct} distinct)")

    def flush(self) -> None:
        for entry in self._pending.values():
            self._emit_one(*entry)
        self._pending.clear()


class _GrammarTraceFolder:
    """Takes llama.cpp's lazy-grammar trace out of a native stderr line stream
    and records it as counted lines that carry no generated text.

    While a lazy grammar waits for its trigger, llama.cpp logs
    ``Grammar still awaiting trigger after token <id> (`<piece>`)`` for every
    sampled token, and ``Grammar triggered on regex: '<text>'`` or
    ``Grammar triggered on token <id> (`<piece>`)`` once the trigger matches.
    ``<piece>`` and ``<text>`` are generated text and may contain newlines, so
    one record can span several lines.

    :meth:`feed` consumes the lines of such records, continuation lines
    included, and passes every other line to *forward* in arrival order. The
    awaiting records are counted and passed to *record* once, as
    ``Grammar still awaiting trigger after N token(s)``, when a triggered record
    arrives or at :meth:`flush`. A triggered record is passed to *record* as
    ``Grammar triggered on regex`` or ``Grammar triggered on token``.

    A token-triggered record ends at the first "`)" on its line; llama.cpp
    prints it without a line break, so the text after that "`)" is passed to
    *forward* as a line of its own. A token-triggered record with no "`)" on its
    line, and an awaiting record, end at a line ending in "`)", and a
    regex-triggered record at a line ending in "'", but the generated text can
    itself contain that
    delimiter before a newline. So after such a line the following lines are
    held: a line of at most _MAX_TAIL characters that ends in the same
    delimiter and does not start with "Grammar " is taken, together with the
    held lines, as the rest of the record; a line starting with "Grammar ", a
    longer line, :meth:`flush`, or _MAX_CONTINUATION_LINES held lines release
    the held lines to *forward*. A record whose closing delimiter has not
    arrived after _MAX_CONTINUATION_LINES further lines is treated as ended.

    *redacted*, when given, receives the first line of every record with its
    payload removed (``Grammar still awaiting trigger after token <id>``,
    ``Grammar triggered on token <id>`` or ``Grammar triggered on regex``,
    followed by the line's own trailing "\\r"), at the moment the record is
    recognised and in order with *forward*.

    A line marked as chat content (``_log_digest.CONTENT_LINE_PREFIX``) is
    consumed, so it never reaches a live view.

    A record already written without its payload (the same three first lines,
    nothing after them) is counted and passed to *redacted* the same way."""

    _TRACE_PREFIX = "Grammar "
    _STRIPPED = re.compile(
        r"Grammar (?:still awaiting trigger after token -?\d+"
        r"|(triggered on) (?:token -?\d+|regex))$")
    _AWAITING = "Grammar still awaiting trigger after token "
    _AWAITING_ID = re.compile(r"(-?\d+) \(`")
    _AWAITING_CLOSER = "`)"
    _TRIGGERED_TOKEN = "Grammar triggered on token "
    _TRIGGERED = "Grammar triggered on regex: '"
    _TRIGGERED_CLOSER = "'"
    _MAX_CONTINUATION_LINES = 64
    _MAX_TAIL = 256

    def __init__(self, record, forward, redacted=None) -> None:
        self._record = record
        self._forward = forward
        self._redacted = redacted
        self._awaiting = 0
        self._closer: Optional[str] = None
        self._continuations = 0
        self._settling: Optional[str] = None
        self._held: list = []

    def feed(self, line: str) -> None:
        if line.startswith(_content_names()[1]):
            return
        text = line.rstrip("\r")
        if self._closer is not None:
            self._continuations += 1
            if text.endswith(self._closer):
                self._close()
            elif self._continuations >= self._MAX_CONTINUATION_LINES:
                self._closer = None
            return
        if self._settling:
            if (text.startswith(self._TRACE_PREFIX)
                    or len(text) > self._MAX_TAIL):
                self._release()
            elif text.endswith(self._settling):
                self._held.clear()
                return
            else:
                self._held.append(line)
                if len(self._held) >= self._MAX_CONTINUATION_LINES:
                    self._release()
                return
        if not self._start(text, line):
            self._forward(line)

    def _start(self, text: str, line: str) -> bool:
        stripped = self._STRIPPED.match(text)
        if stripped:
            if stripped.group(1):
                self._record_awaiting()
                self._record("Grammar triggered on "
                             + ("regex" if text.endswith("regex") else "token"))
            else:
                self._awaiting += 1
            if self._redacted is not None:
                self._redacted(line)
            return True
        if text.startswith(self._AWAITING):
            opening = self._AWAITING_ID.match(text, len(self._AWAITING))
            if opening is None:
                return False
            self._awaiting += 1
            if self._redacted is not None:
                self._redacted(self._AWAITING + opening.group(1) + line[len(text):])
            self._open(text[opening.end():], self._AWAITING_CLOSER)
            return True
        if text.startswith(self._TRIGGERED_TOKEN):
            opening = self._AWAITING_ID.match(text, len(self._TRIGGERED_TOKEN))
            if opening is None:
                return False
            self._record_awaiting()
            self._record("Grammar triggered on token")
            stub = self._TRIGGERED_TOKEN + opening.group(1)
            close = text.find(self._AWAITING_CLOSER, opening.end())
            if close < 0:
                if self._redacted is not None:
                    self._redacted(stub + line[len(text):])
                self._open(text[opening.end():], self._AWAITING_CLOSER)
                return True
            rest = line[close + len(self._AWAITING_CLOSER):]
            if self._redacted is not None:
                self._redacted(stub if rest.rstrip("\r") else stub + rest)
            if rest.rstrip("\r"):
                self._forward(line.__class__(rest))
            return True
        if text.startswith(self._TRIGGERED):
            self._record_awaiting()
            self._record("Grammar triggered on regex")
            if self._redacted is not None:
                self._redacted("Grammar triggered on regex" + line[len(text):])
            self._open(text[len(self._TRIGGERED):], self._TRIGGERED_CLOSER)
            return True
        return False

    def _open(self, payload: str, closer: str) -> None:
        self._closer = closer
        self._continuations = 0
        if payload.endswith(closer):
            self._close()

    def _close(self) -> None:
        self._settling = self._closer
        self._closer = None

    def _release(self) -> None:
        self._settling = None
        held, self._held = self._held, []
        for line in held:
            self._forward(line)

    def _record_awaiting(self) -> None:
        if self._awaiting:
            self._record(
                f"Grammar still awaiting trigger after {self._awaiting} token(s)")
            self._awaiting = 0

    def flush(self) -> None:
        self._release()
        self._closer = None
        self._record_awaiting()


_READER_JOIN_TIMEOUT = 30.0


class _DedupScope:
    """The descriptors of one open :func:`dedup_native_stderr` scope that refer
    to what fd 2 was when it opened: *saved_fd*, and *console_fd* when its
    console copy was taken from fd 2. *redact* is True while generated text
    must be kept out of the debug log copy of its lines; once True it stays
    True. Guarded by ``_dedup_scopes_lock``."""

    __slots__ = ("saved_fd", "console_fd", "redact")

    def __init__(self, saved_fd: int, console_fd: Optional[int],
                 redact: bool = False) -> None:
        self.saved_fd = saved_fd
        self.console_fd = console_fd
        self.redact = redact


# Open dedup scopes, outermost first.
_dedup_scopes: list[_DedupScope] = []
_dedup_scopes_lock = threading.Lock()


def refresh_native_content_gate() -> None:
    """Ask :func:`debug_content_enabled` again for the
    :func:`dedup_native_stderr` scopes open in this process. When it is False,
    every open scope keeps generated text out of the debug log from now until
    it closes. Call when new work starts that may run inside a scope opened for
    other work, such as a reply queued beside running ones. Never raises."""
    with _dedup_scopes_lock:
        if not _dedup_scopes:
            return
    if debug_content_enabled():
        return
    with _dedup_scopes_lock:
        for scope in _dedup_scopes:
            scope.redact = True


def _register_dedup_scope(scope: _DedupScope) -> None:
    """Add *scope* to the open scopes. A scope that redacts makes every open
    scope redact, and a scope opened while any open scope redacts redacts
    too."""
    with _dedup_scopes_lock:
        if scope.redact:
            for other in _dedup_scopes:
                other.redact = True
        elif any(other.redact for other in _dedup_scopes):
            scope.redact = True
        _dedup_scopes.append(scope)


def _stderr_fileno() -> Optional[int]:
    try:
        return sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _close_dedup_scope(scope: _DedupScope) -> None:
    """Restore fd 2 for *scope* on exit. The innermost scope points fd 2 back at
    its saved descriptor. A scope that exits while a later one is still open
    instead points that later scope's saved and console descriptors at its
    own saved descriptor, so fd 2 stays on the later scope's pipe and its own
    pipe loses every writer."""
    with _dedup_scopes_lock:
        idx = _dedup_scopes.index(scope)
        above = _dedup_scopes[idx + 1] if idx + 1 < len(_dedup_scopes) else None
        del _dedup_scopes[idx]
    if above is None:
        os.dup2(scope.saved_fd, 2)
        return
    os.dup2(scope.saved_fd, above.saved_fd)
    if above.console_fd is not None:
        os.dup2(scope.saved_fd, above.console_fd)


_native_console_pauses = 0
_native_console_pauses_lock = threading.Lock()


@contextlib.contextmanager
def native_console_paused():
    """While active, :func:`dedup_native_stderr` scopes entered keep their lines
    off the terminal: they still reach the recent-activity ring buffer and, in
    debug mode, the debug log. For a caller that streams text to the terminal
    itself and must not have native log lines printed into it. A scope already
    open when this starts keeps its console. Re-entrant and thread-safe."""
    global _native_console_pauses
    with _native_console_pauses_lock:
        _native_console_pauses += 1
    try:
        yield
    finally:
        with _native_console_pauses_lock:
            _native_console_pauses -= 1


def native_console_is_paused() -> bool:
    with _native_console_pauses_lock:
        return _native_console_pauses > 0


@contextlib.contextmanager
def dedup_native_stderr(swap_lock=None):
    """
    Redirect native (llama.cpp/ggml) stderr through a background reader that
    collapses consecutive IDENTICAL lines into "line(N)" before re-emitting -
    fixes console/GUI spam from a tight native logging loop (e.g. ggml-cuda's
    "CUDA Graph id N reused", printed once per token during generation)
    without silently discarding the information the way _quiet_stderr's
    devnull suppression does.

    The grouped line is:
      - written to a stable duplicate of the REAL stderr, so a terminal
        still shows it live, grouped instead of spammed;
      - appended to the always-on recent-activity ring buffer via
        record_native_line(), so the GUI status window's log tail (which
        already polls that same buffer) shows the identical grouped view.

    llama.cpp's lazy-grammar trace (one record per sampled token while a lazy
    grammar awaits its trigger, carrying the generated text) is taken out of
    both live views by _GrammarTraceFolder and recorded in the ring buffer as
    counted lines without that text.

    Nothing is SILENTLY lost from the persisted record: in debug mode, every
    RAW (ungrouped) line is ALSO appended to the debug log file
    (native_stderr_target()), exactly as _quiet_stderr already does for the
    windows it covers - only the two LIVE views are grouped, never the file.
    While the scope redacts, the file copy of a grammar trace record keeps
    only its first line without the generated text, and every other line
    stays byte-identical and in order. The scope redacts from the moment
    debug_content_enabled() is False before or right after it is registered,
    when another open scope redacts, or at a refresh_native_content_gate()
    call, until it closes; each line follows the setting in force when the
    reader takes it.
    If a persisted-log write itself fails (disk full, a closed fd), the line
    still reaches the console and the ring buffer and a single warning is
    emitted (see the _write_debug latch below) - degraded, never a silent drop.

    Draining a pipe requires an active reader (the writer blocks once it
    fills), so this spins up a background thread - entering/exiting this
    context is NOT cheap. Callers must wrap a whole generation loop in ONE
    call, never re-enter it per native call / per token, or both the
    dedup grouping (state resets on every entry) and the per-entry thread
    overhead break.

    *swap_lock*, when given, is held while fd 2 is redirected on entry and
    while it is restored on exit, and is not held in between. Scopes may exit
    in any order: once every open scope has exited, fd 2 is what it was before
    the first one opened, and each scope's reader ends when its scope exits.
    """
    # _stable_console_stream() MUST run before fd 2 is redirected below: it
    # duplicates sys.stderr.fileno() (= fd 2) to get a handle that survives
    # the redirect. Calling it AFTER the dup2 would duplicate the PIPE's
    # write end instead of the real stderr - every "print to the terminal"
    # would then loop straight back into the same pipe the reader thread is
    # draining, which reads it again and re-emits it forever: a silent,
    # CPU-spinning infinite loop with no forward progress.
    content_allowed = debug_content_enabled()
    guard = swap_lock if swap_lock is not None else contextlib.nullcontext()
    with guard:
        console = None if native_console_is_paused() else _stable_console_stream()
        console_fd = (console.fileno()
                      if console is not None and _stderr_fileno() == 2 else None)

        saved_fd = os.dup(2)
        read_fd, write_fd = os.pipe()
        os.dup2(write_fd, 2)
        os.close(write_fd)
        scope = _DedupScope(saved_fd, console_fd, redact=not content_allowed)
        _register_dedup_scope(scope)
    if content_allowed:
        refresh_native_content_gate()

    debug_fd = native_stderr_target()

    # Latch: warn ONCE if a native line cannot be written to the persisted debug
    # log, then stay silent. A persistently-failing fd must not spam the log, and
    # the warning is itself drained back through this same reader - the latch caps
    # that at one line.
    _debug_write_failed = False

    def _write_debug(data: bytes) -> None:
        nonlocal _debug_write_failed
        if debug_fd is None:
            return
        try:
            os.write(debug_fd, data)
        except OSError as e:
            if not _debug_write_failed:
                _debug_write_failed = True
                # The line still reaches the console and the ring buffer (via
                # _emit / grouper below), so this is degraded, not a silent drop.
                logger.warning("debuglog: native stderr line could not be written "
                               "to the persisted debug log (%s); further such "
                               "failures this session are suppressed", e)

    def _emit(text: str) -> None:
        if console is not None:
            from localm.console import strip_controls
            with contextlib.suppress(OSError, ValueError):
                console.write(strip_controls(text) + "\n")
                console.flush()
        record_native_line(text)

    class _Unterminated(str):
        """The last native line when the stream ended without a newline."""

    class _Written(str):
        """A native line already copied raw into the debug log."""

    feeding_written = False

    def _debug_line(line: str) -> None:
        data = line.encode("utf-8", errors="surrogateescape")
        _write_debug(data if isinstance(line, _Unterminated) else data + b"\n")

    def _forward(line: str) -> None:
        note_native_line(line)
        if not isinstance(line, _Written):
            _debug_line(line)
        grouper.feed(
            line.encode("utf-8", errors="surrogateescape").decode("utf-8", errors="replace"))

    def _redacted(text: str) -> None:
        if not feeding_written:
            _debug_line(text)

    grouper = _LineGrouper(_emit)
    grammar_trace = _GrammarTraceFolder(
        lambda text: record_native_line(text), _forward, _redacted)

    def _take(raw: bytes, end: bytes) -> None:
        nonlocal feeding_written
        text = raw.decode("utf-8", errors="surrogateescape")
        with _dedup_scopes_lock:
            redact = scope.redact
        feeding_written = not redact
        if redact:
            grammar_trace.feed(text if end else _Unterminated(text))
        else:
            _write_debug(raw + end)
            grammar_trace.feed(_Written(text))

    def _reader() -> None:
        buf = b""
        try:
            while True:
                try:
                    chunk = os.read(read_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    raw, buf = buf.split(b"\n", 1)
                    _take(raw, b"\n")
        finally:
            with contextlib.suppress(OSError):
                os.close(read_fd)
        if buf:
            _take(buf, b"")
        grammar_trace.flush()
        grouper.flush()

    thread = threading.Thread(target=_reader, name="native-stderr-dedup", daemon=True)
    thread.start()
    try:
        yield
    finally:
        with guard:
            _close_dedup_scope(scope)
        thread.join(timeout=_READER_JOIN_TIMEOUT)
        os.close(saved_fd)
        if thread.is_alive():
            # The reader is still draining. It owns debug_fd/console until it
            # finishes on its own (daemon thread, never killed) - closing
            # either here while it may still write to them would let the OS
            # recycle the fd number for something unrelated mid-write.
            logger.warning("debuglog: native-stderr-dedup reader did not finish "
                            "within %.0fs of teardown; recent_activity() may be "
                            "missing the tail of this run's native output until "
                            "the abandoned reader catches up",
                            _READER_JOIN_TIMEOUT)
        else:
            if debug_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(debug_fd)
            if console is not None:
                with contextlib.suppress(OSError):
                    console.close()
