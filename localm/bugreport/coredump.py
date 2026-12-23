# SPDX-License-Identifier: AGPL-3.0-or-later
"""What systemd recorded about a crashed process on Linux: the stack of the thread that
crashed, read with ``coredumpctl``. Nothing else of the record is taken: no command line,
user or computer name."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Optional

#: Most levels of the stack that are taken.
_LEVELS = 40

#: Levels in one log record.
_LEVELS_PER_RECORD = 15

#: The signals that end a process with a crash record.
_CRASH_SIGNALS = frozenset(
    int(getattr(signal, name)) for name in
    ("SIGSEGV", "SIGABRT", "SIGBUS", "SIGFPE", "SIGILL", "SIGTRAP", "SIGSYS")
    if hasattr(signal, name))

#: Seconds after which the system is asked again for a worker that died.
_ASK_AGAIN_S = (0.0, 5.0, 25.0)

_LEVEL_RE = re.compile(r"^\s*#(\d+)\s+0x[0-9a-fA-F]+\s+(.+?)\s+\((\S.*?) \+ (0x[0-9a-fA-F]+)\)\s*$")

_NOT_YET = "the system has no crash record of it"


def parse_info(text: str) -> tuple[list, str]:
    """``(levels, reason)`` from the output of ``coredumpctl info``: the crashed thread's
    stack, innermost first, as "#0 function (library + offset)", at most ``_LEVELS``;
    or [] and why there is none."""
    levels: list = []
    inside = False
    for line in text.splitlines():
        if "Stack trace of thread" in line:
            if inside:
                break
            inside = True
            continue
        found = _LEVEL_RE.match(line) if inside else None
        if found:
            number, function, library, offset = found.groups()
            levels.append(f"#{number} {function} ({library.rsplit('/', 1)[-1]} + {offset})")
        elif levels:
            break
    if levels:
        return levels[:_LEVELS], ""
    if "without generating a coredump" in text:
        return [], ("the system kept no crash file, most often because of a size limit, so its "
                    "record holds no stack")
    if re.search(r"^\s*Signal:", text, re.M):
        return [], "the system's crash record holds no stack"
    if os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv"):
        return [], "localm runs in a container; the system outside of it keeps the crash record"
    return [], _NOT_YET


def crashed_thread(pid: int, since: float, until: Optional[float] = None, *,
                   timeout: float = 3.0) -> tuple[list, str]:
    """``parse_info`` of the newest crash of process *pid* between the epoch seconds
    *since* and *until* (None: now), asked once, for at most *timeout* seconds.
    ``([], "")`` on Windows. Never raises."""
    if sys.platform == "win32":
        return [], ""
    if sys.platform == "darwin":
        return [], "macOS keeps a crash report of its own, which localm does not read"
    command = shutil.which("coredumpctl")
    if command is None:
        return [], "the system has no coredumpctl, so it keeps no crash record localm can read"
    args = [command, "info", "-1", str(int(pid)), "--no-pager", "-q", "--since", f"@{int(since)}"]
    if until is not None:
        args += ["--until", f"@{int(until) + 1}"]
    try:
        done = subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout,
                              env=dict(os.environ, LC_ALL="C", SYSTEMD_COLORS="0"))
        return parse_info(done.stdout.decode("utf-8", "replace"))
    except subprocess.TimeoutExpired:
        return [], f"coredumpctl did not answer within {timeout:.0f} s"
    except Exception as e:
        return [], f"coredumpctl could not be asked ({type(e).__name__})"


def worker_crash_trace_path(tag: str):
    """``debuglog.child_crash_trace_path`` for a new worker of the kind *tag*, None when
    diagnostics are not allowed or the folder cannot be made. Never raises."""
    from localm import bugreport
    from localm.debuglog import child_crash_trace_path, logger
    if not bugreport._diagnostics_allowed():
        return None
    try:
        return child_crash_trace_path(tag)
    except OSError as e:
        logger.warning("could not allocate a native-fault trace file (%s); a native fault in "
                       "the %s will not be traced", e, tag.replace("-", " "))
        return None


def log_worker_crash(name: str, proc) -> None:
    """When the worker process *proc* (``multiprocessing.Process``) died from a crash on
    Linux (``_CRASH_SIGNALS``) and diagnostics are allowed, write what the system recorded about it, or why
    nothing, into the log as *name*. Asks in a thread of its own, up to three times
    while there is no record yet, and returns at once. Never raises."""
    from localm import bugreport
    try:
        pid, code = proc.pid, proc.exitcode
        if (not sys.platform.startswith("linux") or pid is None or code is None
                or -code not in _CRASH_SIGNALS or not bugreport._diagnostics_allowed()):
            return
        threading.Thread(target=_ask_and_log, args=(name, pid), daemon=True,
                         name="localm-crash-record").start()
    except Exception:
        from localm.debuglog import logger
        logger.debug("bugreport: the system's crash record was not asked for", exc_info=True)


def _ask_and_log(name: str, pid: int) -> None:
    from localm.debuglog import logger
    from localm.procs import started_at
    since = started_at(os.getpid()) or time.time() - 3600.0
    levels: list = []
    reason = ""
    for wait in _ASK_AGAIN_S:
        time.sleep(wait)
        levels, reason = crashed_thread(pid, since, timeout=10.0)
        if levels or reason != _NOT_YET:
            break
    if not levels:
        logger.info("%s: where it crashed is not known from the system: %s", name, reason)
    for at in range(0, len(levels), _LEVELS_PER_RECORD):
        logger.error("%s: the crashed thread, recorded by the system:\n%s", name,
                     "\n".join(levels[at:at + _LEVELS_PER_RECORD]))
