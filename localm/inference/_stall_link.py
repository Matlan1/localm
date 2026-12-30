# SPDX-License-Identifier: AGPL-3.0-or-later
"""The server's side of the freeze helper (``_stall_helper.py``): starts it,
gives it the server's sign of life and takes what it read.

Every method is called by the stall watch's keeper thread and none of them
waits for the helper longer than its own *timeout*, or ``_ANSWER_S`` when it
starts one. When there is no working
helper ``ready`` is False and ``reason`` says why.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

from localm.debuglog import logger
from localm.inference._stall_helper import ALIVE_EVERY

#: Beats sent without any answer after which the helper counts as not responding.
_SILENT_BEATS = 2 * ALIVE_EVERY

#: Seconds before a helper that ended or did not answer is started again.
_RESTART_AFTER_S = 600.0

#: Seconds of the server's own rounds the helper gets for its start check.
_START_S = 20.0

#: Seconds the keeper waits for a new helper to say its process id and to take its answer.
_ANSWER_S = 1.0

_PR_SET_PTRACER = 0x59616D61


def _interpreter() -> str:
    """The plain Python the helper runs on: the base interpreter on Windows."""
    if sys.platform == "win32":
        from localm._mp_spawn import real_base_python
        base = real_base_python()
        if base is not None:
            return str(base)
        other = getattr(sys, "_base_executable", None)
        if other and os.path.isfile(other):
            return other
    return sys.executable


def _interpreter_state() -> int:
    """The address of this process's main ``PyInterpreterState``."""
    api = ctypes.PyDLL("python", handle=ctypes.pythonapi._handle)
    api.PyInterpreterState_Main.restype = ctypes.c_void_p
    return api.PyInterpreterState_Main() or 0


def _let_read(pid: int) -> None:
    """Allow process *pid* to read this one where Linux asks for it (Yama)."""
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(_PR_SET_PTRACER, ctypes.c_ulong(pid), 0, 0, 0) != 0:
            logger.debug("freeze helper: PR_SET_PTRACER is not available here (errno %s)",
                         ctypes.get_errno())


def _end(pid: int, entry) -> None:
    """End the helper *pid*, which is no child of this process, unless its process
    record *entry* says that this pid is another process by now."""
    from localm import procs
    if entry is not None and not procs.alive(entry):
        return
    try:
        os.kill(pid, signal.SIGKILL)  # type: ignore[attr-defined]
    except ProcessLookupError:
        return  # it has ended
    except OSError as e:
        logger.debug("freeze helper: pid %s could not be ended: %s", pid, e)


def _gone(pid: int, wait_s: float) -> bool:
    """Whether process *pid* has ended, waiting up to *wait_s* for it."""
    from localm.instances import pid_alive
    end = time.monotonic() + wait_s
    while pid_alive(pid):
        if time.monotonic() >= end:
            return False
        time.sleep(0.02)
    return True


class _Canary:
    """A thread parked in a known place while the helper checks that it reads
    this Python correctly."""

    def __init__(self) -> None:
        self._gate = threading.Lock()
        self._gate.acquire()
        self._thread = threading.Thread(target=self._outer, daemon=True,
                                        name="localm-freeze-check")

    def _outer(self) -> None:
        self._inner()

    def _inner(self) -> None:
        self._gate.acquire()

    def start(self) -> dict:
        """Start and return ``{"ident", "frames"}`` once the thread is on the line it
        waits on."""
        from localm.inference._stall_watch import live_frames
        self._thread.start()
        first = self._inner.__code__.co_firstlineno
        frames: list = []
        for _ in range(200):
            frames = [list(f) for f in live_frames().get(self._thread.ident, [])]
            if frames and frames[0][2] == "_inner" and frames[0][1] > first:
                break
            time.sleep(0.01)
        return {"ident": self._thread.ident, "frames": frames}

    def stop(self) -> None:
        self._gate.release()


class HelperLink:
    """One freeze helper at a time. *threshold* and *poll* are the stall watch's
    seconds, *loop_thread* the event loop thread's ident, *file* returns the path
    the helper writes its snapshots to and is None when nothing may be written."""

    def __init__(self, *, threshold: float, poll: float, loop_thread: Optional[int],
                 file: Optional[Callable[[], object]] = None,
                 may_write: Optional[Callable[[], bool]] = None) -> None:
        self.ready = False
        self.reason = "the freeze helper has not started yet"
        self._threshold, self._poll = threshold, poll
        self._loop, self._file_of = loop_thread, file
        self._may_write = may_write
        self._file: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None
        self._canary: Optional[_Canary] = None
        self._to = self._from = -1   # the pipes' file descriptors, valid while _proc is set
        self._out = b""
        self._in = b""
        self._silent = 0
        self._started = 0.0
        self._names: Optional[list] = None
        self._warned = ""
        self._asked = 0
        self._entry = None
        #: The helper's process id, None when none runs or, on Linux, it has not said it yet.
        self.pid: Optional[int] = None

    @property
    def running(self) -> bool:
        """Whether a helper was started and has not ended or been given up."""
        return self._proc is not None

    # -- lifetime ------------------------------------------------------------ #

    def start(self, names: dict) -> None:
        """Start a helper, *names* being ``{native id: (name, daemon)}`` of the running
        threads, and send it what its start check needs (``_answer``). ``receive``
        takes the result. Never raises."""
        self._started = time.monotonic()
        self._out, self._in, self._silent, self.ready = b"", b"", 0, False
        if sys.platform != "win32" and not sys.platform.startswith("linux"):
            self.reason = "the server's threads cannot be read from outside on this system"
            if self._warned != self.reason:
                self._warned = self.reason
                logger.info("stall watch: a server freeze is recorded only after it ends: %s",
                            self.reason)
            return
        try:
            if self._file_of is not None and self._file is None:
                self._file = str(self._file_of())
            python = _interpreter()
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "_stall_helper.py")
            options: dict = {
                "stdin": subprocess.PIPE, "stdout": subprocess.PIPE,
                "stderr": subprocess.DEVNULL, "bufsize": 0,
                "cwd": os.path.dirname(os.path.abspath(python))}
            if sys.platform == "win32":
                from localm import procs
                self._proc = procs.start([python, "-I", "-S", script], purpose="freeze helper",
                                         creationflags=subprocess.CREATE_NO_WINDOW, **options)
            else:
                self._proc = subprocess.Popen([python, "-I", "-S", script, "--detach"],
                                              **options)
            if self._proc.stdin is None or self._proc.stdout is None:
                raise OSError("the freeze helper has no pipes")
            self._to, self._from = self._proc.stdin.fileno(), self._proc.stdout.fileno()
            os.set_blocking(self._to, False)
            os.set_blocking(self._from, False)
            self._names = _name_rows(names)
            self.reason = "the freeze helper is still starting"
            if sys.platform == "win32":
                self._greet(self._proc.pid)
            self._answer()
        except Exception as e:
            logger.debug("freeze helper: start failed", exc_info=True)
            self._drop(f"the freeze helper could not be started ({type(e).__name__})")

    def _answer(self) -> None:
        """Wait, at most ``_ANSWER_S``, until the helper has said its process id and the
        pipe has taken what ``_greet`` sent. ``receive`` and ``beat`` go on with a rest."""
        end = time.monotonic() + _ANSWER_S
        while (self._proc is not None and (self.pid is None or self._out)
               and time.monotonic() < end):
            if self.pid is None:
                self.receive()
            else:
                self._flush()
            time.sleep(0.01)

    def _greet(self, pid: int) -> None:
        """The helper runs as process *pid*: record it, let it read this process and
        send it what its start check needs."""
        if self._proc is None:
            return
        try:
            if sys.platform != "win32":
                from localm import procs
                self._proc.wait(5.0)   # the process that started it ends at once
                self._entry = procs.record(pid, purpose="freeze helper")
            self.pid = pid
            _let_read(pid)
            self._canary = _Canary()
            canary = self._canary.start()
            self._send({"t": "hello", "pid": os.getpid(), "interp": _interpreter_state(),
                        "interval_us": round(sys.getswitchinterval() * 1e6),
                        "version": list(sys.version_info[:2]), "threshold": self._threshold,
                        "poll": self._poll, "file": self._file, "loop": self._loop,
                        "names": self._names, "canary": canary})
        except Exception as e:
            logger.debug("freeze helper: start failed", exc_info=True)
            self._drop(f"the freeze helper could not be started ({type(e).__name__})")

    def _drop(self, reason: str) -> None:
        """End the helper and keep *reason*; logged at WARNING when it is another one
        than the last time."""
        if self._warned != reason:
            self._warned = reason
            logger.warning("stall watch: a server freeze is recorded only after it ends: %s",
                           reason)
        self.ready, self.reason = False, reason
        if self._canary is not None:
            self._canary.stop()
            self._canary = None
        proc, self._proc = self._proc, None
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                logger.debug("freeze helper: a pipe did not close", exc_info=True)
        pid, entry = self.pid, self._entry
        self.pid = self._entry = None
        if sys.platform != "win32" and pid is not None:
            if not _gone(pid, 1.0):
                _end(pid, entry)
            return
        try:
            proc.wait(1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(1.0)
            except subprocess.TimeoutExpired:
                logger.debug("freeze helper: pid %s has not ended yet", proc.pid)

    def close(self) -> None:
        """Tell the helper that the server stops as intended, and end it."""
        self._send({"t": "stop"})
        self._warned = "the stall watch was stopped"
        self._drop(self._warned)

    # -- messages ------------------------------------------------------------ #

    def _send(self, message: dict) -> None:
        """Queue *message* and write what the pipe takes; the rest follows with
        the next message."""
        if self._proc is None:
            return
        self._out += json.dumps(message).encode("ascii") + b"\n"
        self._flush()

    def _flush(self) -> None:
        """Write what the pipe takes of the queued messages."""
        try:
            while self._out:
                n = os.write(self._to, self._out[:2048])
                self._out = self._out[n:]
        except BlockingIOError:
            if len(self._out) > 1 << 20:
                self._drop("the freeze helper does not respond")
        except OSError:
            self._drop("the freeze helper ended unexpectedly")

    def beat(self, names: dict) -> None:
        """Give the sign of life, starting the helper again when it is due and
        noticing one that does not answer."""
        if self._proc is None:
            if time.monotonic() - self._started >= _RESTART_AFTER_S:
                self.start(names)
            return
        if not self.ready:
            self._flush()
            self._silent += 1
            if self._silent > max(_SILENT_BEATS, _START_S / self._poll):
                self._drop("the freeze helper did not finish its start check")
            return
        rows = _name_rows(names)
        if rows != self._names:
            self._names = rows
            self._send({"t": "names", "names": rows})
        self._silent += 1
        if self._silent > _SILENT_BEATS:
            self._drop("the freeze helper does not respond")
            return
        message: dict = {"t": "beat"}
        if self._file and self._may_write is not None and not self._may_write():
            message["write"] = False
        self._send(message)

    def busy(self) -> None:
        """No sign of life is due until the next ``beat``."""
        self._send({"t": "busy"})

    def receive(self) -> list:
        """The ``snapshot`` and ``end`` messages that have arrived."""
        out: list = []
        while self._proc is not None:
            try:
                data = os.read(self._from, 1 << 16)
            except BlockingIOError:
                break
            except OSError:
                data = b""
            if not data:
                self._drop("the freeze helper ended unexpectedly")
                break
            self._in += data
            *lines, self._in = self._in.split(b"\n")
            for line in lines:
                try:
                    message = json.loads(line)
                except (ValueError, RecursionError):
                    self._drop("the freeze helper sent something that cannot be read")
                    return out
                self._take(message, out)
        return out

    def _take(self, message: dict, out: list) -> None:
        self._silent = 0
        kind = message.get("t")
        if kind == "pid" and self.pid is None:
            self._greet(message["pid"])
        elif kind == "pid":
            self.pid = message["pid"]
        elif kind == "ready":
            self.ready, self.reason, self._warned = True, "", ""
            if self._canary is not None:
                self._canary.stop()
                self._canary = None
            logger.debug("freeze helper: ready (pid %s)", self.pid)
        elif kind == "unavailable":
            self._drop(message["reason"])
        elif kind == "note":
            logger.warning("freeze helper: %s", message["text"])
        elif kind in ("snapshot", "end"):
            out.append(message)

    def ask(self, timeout: float) -> list:
        """The ``snapshot`` and ``end`` messages up to the helper's answer to a question
        sent now, waiting at most *timeout* seconds for it; [] when no helper works.
        Like ``busy`` otherwise."""
        if not self.ready:
            return []
        self._asked += 1
        self._send({"t": "resumed", "n": self._asked})
        deadline = time.monotonic() + timeout
        out: list = []
        while True:
            out += self.receive()
            if (self._proc is None or time.monotonic() >= deadline
                    or any(m.get("n") == self._asked for m in out)):
                return out
            time.sleep(0.01)


def _name_rows(names: dict) -> list:
    return [[native, name, daemon] for native, (name, daemon) in names.items()]
