# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the new version starts: the probe of an update where no server of it will
be started.

``localm _update-probe`` serves the real app on a loopback port without a model,
without its background services and without anything it would write on its own, prints
``{"port": N}`` and serves until its input ends.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from collections.abc import Mapping
from http.client import HTTPConnection, HTTPException
from typing import Optional

from . import shared, steps_update

LIMIT_S = 180.0
_REASON_CHARS = 600


def probe(python, root, *, version: str, home, env: Mapping, update_id: str = "",
          limit_s: float = LIMIT_S, older: bool = False) -> Optional[str]:
    """Start the app of the install at *root* with *python* and ask it which version it
    is. None when it answers *version* within *limit_s* seconds, else why not, for the
    user. *older*: the release has no ``_update-probe`` (``steps_update.prepare``);
    its command line is started instead (``localm --version``) and must name
    *version*."""
    flags: dict = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    child_env = steps_update.child_env(env, root, home, update_id)
    if older:
        return _version_of(python, root, version=version, env=child_env, flags=flags,
                           limit_s=limit_s)
    try:
        proc = subprocess.Popen(shared.selfcmd.argv("_update-probe", python=str(python)),
                                cwd=str(root),
                                env=child_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", **flags)
    except OSError as e:
        return f"localm {version} could not be started: {e}"
    lines: list = []
    ports: queue.SimpleQueue = queue.SimpleQueue()

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith('{"port"'):
                ports.put(line)
            elif line.strip():
                lines.append(line.rstrip())
                del lines[:-40]
        ports.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    deadline = time.monotonic() + limit_s
    try:
        try:
            first = ports.get(timeout=limit_s)
        except queue.Empty:
            return f"localm {version} did not start within {limit_s:.0f} seconds{_tail(lines)}"
        if first is None:
            proc.wait(timeout=10)
            return f"localm {version} does not start{_tail(lines)}"
        answer = _ask(int(json.loads(first)["port"]), deadline)
        if answer is None:
            return f"localm {version} started and does not answer{_tail(lines)}"
        if answer != version:
            return f"localm {answer} answered instead of {version}"
        return None
    except (ValueError, KeyError, TypeError, RecursionError, subprocess.TimeoutExpired) as e:
        return f"localm {version} could not be checked: {e}{_tail(lines)}"
    finally:
        _end(proc)
        reader.join(timeout=5)


def _version_of(python, root, *, version: str, env: Mapping, flags: dict,
                limit_s: float) -> Optional[str]:
    """:func:`probe` of a release without ``_update-probe``."""
    try:
        done = subprocess.run(shared.selfcmd.argv("--version", python=str(python)), cwd=str(root),
                              env=dict(env), stdin=subprocess.DEVNULL, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=limit_s, **flags)
    except OSError as e:
        return f"localm {version} could not be started: {e}"
    except subprocess.TimeoutExpired:
        return f"localm {version} did not start within {limit_s:.0f} seconds"
    lines = [line.rstrip() for line in (done.stdout + done.stderr).splitlines() if line.strip()]
    if done.returncode != 0:
        return f"localm {version} does not start{_tail(lines[-40:])}"
    # The version line click's version option prints on standard output.
    said = [m[1] for m in map(_VERSION_LINE.search, done.stdout.splitlines()) if m]
    if said != [version]:
        shown = said[0] if said else (lines[-1] if lines else "")
        return f"localm {version} could not be checked: it said {shown[:200]!r}"
    return None


#: The line ``localm --version`` prints: ``localm, version <version>``.
_VERSION_LINE = re.compile(r"^localm, version (\S+)\s*$")


def _ask(port: int, deadline: float) -> Optional[str]:
    """The version ``GET /whoami`` on the loopback *port* answers, None when it does not
    answer until *deadline*."""
    while True:
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/whoami")
            response = conn.getresponse()
            body = json.loads(response.read(64 * 1024).decode("utf-8"))
            if response.status == 200 and isinstance(body, dict):
                return str(body.get("version"))
        except (OSError, HTTPException, ValueError, RecursionError):
            pass
        finally:
            conn.close()
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.2)


def _end(proc: subprocess.Popen) -> None:
    try:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait(timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        proc.kill()
        proc.wait()


#: The line of a traceback that names the exception, ``Name: text`` or ``Name``.
_EXCEPTION = re.compile(r"[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Warning)(?::.*)?")


def _tail(lines: list) -> str:
    """``": <reason>"`` from what the new version said: the last line that names an
    exception when it printed a traceback, else its last line; empty for nothing."""
    said = [line.strip() for line in lines if line.strip()]
    if any(line.startswith("Traceback (most recent call last)") for line in said):
        said = [line for line in said if _EXCEPTION.fullmatch(line)] or said
    text = said[-1][-_REASON_CHARS:] if said else ""
    return f": {text}" if text else ""
