# SPDX-License-Identifier: AGPL-3.0-or-later
"""Parse Python source with another Python than localm's own, and look for mistakes in it
(:func:`mistakes_in`).

One long-lived checker process per interpreter, started on first use with
``-I -S`` (``-E -S`` for Python 2): no ``site``, no ``.pth`` files, nothing
imported from the current folder, which is the interpreter's own folder. It
reads one JSON request per line on stdin and answers one JSON line per request;
it only compiles the text in memory and writes nothing.

A checker that does not answer within ``REQUEST_TIMEOUT_S`` is killed and the
next request starts a new one. Checkers idle for ``IDLE_STOP_S`` are stopped,
and every checker is stopped at process exit. A checker exits on its own when
its stdin closes.
"""

from __future__ import annotations

import atexit
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from localm.config import user_command_env
from localm.debuglog import logger

REQUEST_TIMEOUT_S = 10.0
IDLE_STOP_S = 600.0
_REAP_INTERVAL_S = 60.0

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Runs inside the checked interpreter: Python 2.7 and every Python 3.
CHECKER_SOURCE = r"""
import sys, json
def _answer(req):
    src = req["src"]
    if sys.version_info[0] < 3:
        src = src.encode("utf-8")
    try:
        compile(src, req.get("name") or "<syntax check>", "exec", 0, True)
        return {"ok": True}
    except SyntaxError as e:
        return {"ok": False, "kind": type(e).__name__, "msg": e.msg or "",
                "lineno": e.lineno, "offset": e.offset,
                "text": e.text if isinstance(e.text, str) or e.text is None
                else e.text.decode("utf-8", "replace")}
    except Exception as e:
        return {"ok": False, "kind": "error", "msg": "%s: %s" % (type(e).__name__, e)}
def main():
    read, write = sys.stdin.readline, sys.stdout.write
    while True:
        line = read()
        if not line:
            return
        try:
            res = _answer(json.loads(line))
        except Exception as e:
            res = {"ok": False, "kind": "error", "msg": "%s: %s" % (type(e).__name__, e)}
        write(json.dumps(res) + "\n")
        sys.stdout.flush()
main()
"""


class CheckUnavailable(ValueError):
    """The checker could not give an answer (it would not start, died, or
    timed out). The message says what happened. A ``ValueError``, so a caller
    that treats an uncompilable text as "no answer" treats this the same."""


class PyflakesMissing(CheckUnavailable):
    """pyflakes is not installed."""


class _Checker:
    """One checker process for one interpreter: the syntax checker, or the
    *program* with its arguments. It has *timeout* seconds for an answer, by
    default ``REQUEST_TIMEOUT_S``. Not shared across threads without :attr:`lock`."""

    def __init__(self, exe: str, major: int, program: Optional[list[str]] = None,
                 timeout: Optional[float] = None) -> None:
        self.exe = exe
        self.major = major
        self.program = program
        self.timeout = timeout
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None
        self.lines: queue.Queue[Optional[str]] = queue.Queue()
        self.last_use = time.monotonic()

    def _start(self) -> None:
        flags = ["-E", "-S"] if self.major < 3 else ["-I", "-S"]
        program = ["-c", CHECKER_SOURCE] if self.program is None else ["-B", *self.program]
        from localm import procs
        try:
            self.proc = procs.start(
                [self.exe, *flags, "-u", *program], purpose="python syntax checker",
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                cwd=os.path.dirname(self.exe) or None, creationflags=_NO_WINDOW,
                env=user_command_env())
        except OSError as e:
            raise CheckUnavailable(f"could not start {self.exe} ({e.strerror or e})") from None
        self.lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc, self.lines),
                         name="pycheck-reader", daemon=True).start()
        logger.debug("pycheck: started checker pid %s for %s", self.proc.pid, self.exe)

    @staticmethod
    def _pump(proc: subprocess.Popen, lines: queue.Queue[Optional[str]]) -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                lines.put(raw.decode("utf-8", "replace"))
        finally:
            lines.put(None)
            proc.stdout.close()

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError as e:
            logger.debug("pycheck: closing the checker's input failed (%s); it is "
                         "stopped below", e)
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                logger.warning("pycheck: checker pid %s for %s did not exit after kill",
                               proc.pid, self.exe)

    def ask(self, src: str, name: str, **more) -> dict:
        """The checker's answer for *src*, with *more* in the request. Raises
        :class:`CheckUnavailable`."""
        limit = REQUEST_TIMEOUT_S if self.timeout is None else self.timeout
        self.last_use = time.monotonic()
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        assert self.proc is not None and self.proc.stdin is not None
        line = json.dumps({"src": src, "name": name, **more}) + "\n"
        try:
            self.proc.stdin.write(line.encode("ascii"))
            self.proc.stdin.flush()
        except OSError as e:
            self.stop()
            raise CheckUnavailable(f"the checker for {self.exe} stopped ({e})") from None
        try:
            reply = self.lines.get(timeout=limit)
        except queue.Empty:
            self.stop()
            raise CheckUnavailable(f"{self.exe} did not answer within "
                                   f"{limit:g}s") from None
        if reply is None:
            self.stop()
            raise CheckUnavailable(f"the checker for {self.exe} exited")
        try:
            answer = json.loads(reply)
        except (ValueError, RecursionError):
            self.stop()
            raise CheckUnavailable(f"the checker for {self.exe} gave an unreadable "
                                   "answer") from None
        if not isinstance(answer, dict):
            raise CheckUnavailable(f"the checker for {self.exe} gave an unreadable answer")
        return answer


_checkers: dict[str, _Checker] = {}
_registry_lock = threading.Lock()
_reaper_started = False


def _reap_idle() -> None:
    while True:
        time.sleep(_REAP_INTERVAL_S)
        now = time.monotonic()
        with _registry_lock:
            idle = [c for c in _checkers.values()
                    if c.proc is not None and now - c.last_use > IDLE_STOP_S]
        for checker in idle:
            if checker.lock.acquire(blocking=False):
                try:
                    if time.monotonic() - checker.last_use > IDLE_STOP_S:
                        checker.stop()
                finally:
                    checker.lock.release()


def stop_all() -> None:
    """Stop every checker process. Safe to call more than once."""
    with _registry_lock:
        checkers = list(_checkers.values())
    for checker in checkers:
        with checker.lock:
            checker.stop()


atexit.register(stop_all)


def _checker_for(exe: str, major: int, program: Optional[list[str]] = None,
                 timeout: Optional[float] = None) -> _Checker:
    global _reaper_started
    key = "\0".join([os.path.normcase(os.path.abspath(exe)), *(program or ())])
    with _registry_lock:
        checker = _checkers.get(key)
        if checker is None:
            checker = _checkers[key] = _Checker(exe, major, program, timeout)
        if not _reaper_started:
            _reaper_started = True
            threading.Thread(target=_reap_idle, name="pycheck-reaper", daemon=True).start()
    return checker


def mistakes_in(src: str, name: str, version: Optional[tuple[int, int]] = None,
                exe: Optional[str] = None, timeout: float = REQUEST_TIMEOUT_S) -> list[tuple[int, str, str]]:
    """``mistakes.mistakes`` of *src* in a checker of its own, run by *exe* (Python 3.11 or
    later; localm's own by default). Empty for a text that Python cannot read. Raises
    :class:`CheckUnavailable` when no answer was had, :class:`PyflakesMissing` where that is why."""
    found = importlib.util.find_spec("pyflakes")
    if found is None or not found.origin:
        raise PyflakesMissing("pyflakes is not installed")
    program = [str(Path(__file__).with_name("mistakes.py")), str(Path(found.origin).parent.parent)]
    checker = _checker_for(exe or sys.executable, 3, program, timeout)
    with checker.lock:
        answer = checker.ask(src, name, version=version)
    if not answer.get("ok"):
        logger.debug("pycheck: no mistakes looked for in %s: %s", name, answer.get("msg"))
        return []
    return [(int(line), str(rule), str(said)) for line, rule, said in answer.get("found") or ()]


def compile_with(exe: str, major: int, src: str, name: str = "<syntax check>") -> None:
    """Compile *src* with the interpreter *exe* (major version *major*).

    Returns when it compiles; raises ``SyntaxError`` (``IndentationError`` or
    ``TabError`` when the interpreter said so) carrying its message, line,
    offset and text; raises ``ValueError`` for any other compile failure (a
    null byte); raises :class:`CheckUnavailable` when no answer was had."""
    checker = _checker_for(exe, major)
    with checker.lock:
        answer = checker.ask(src, name)
    if answer.get("ok"):
        return
    kind = answer.get("kind")
    if kind in ("SyntaxError", "IndentationError", "TabError"):
        cls = {"IndentationError": IndentationError, "TabError": TabError}.get(kind, SyntaxError)
        lineno = answer.get("lineno") if isinstance(answer.get("lineno"), int) else None
        offset = answer.get("offset") if isinstance(answer.get("offset"), int) else None
        text = answer.get("text") if isinstance(answer.get("text"), str) else None
        raise cls(str(answer.get("msg") or "invalid syntax"), (name, lineno, offset, text))
    raise ValueError(str(answer.get("msg") or "the source could not be compiled"))
