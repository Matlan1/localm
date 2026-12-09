# SPDX-License-Identifier: AGPL-3.0-or-later
"""The bash a test runs a shell script with.

On Windows the first ``bash`` on PATH is often ``<Windows>/System32/bash.exe``,
the WSL launcher, which runs the script in a Linux file system with its own
PATH. Git for Windows ships two more: ``<git>/bin/bash.exe``, a shim that puts
its own folders ahead of the PATH it is given, and ``<git>/usr/bin/bash.exe``,
the MSYS bash that shares this process's file system and keeps the PATH it is
given. ``find_bash`` returns the last one.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def _windows_roots() -> tuple:
    return tuple(os.path.normcase(os.environ[v]).rstrip("\\") + "\\"
                 for v in ("SystemRoot", "windir") if os.environ.get(v))


def find_bash() -> str | None:
    """A bash that shares this process's file system and keeps the PATH it is
    given, or None when there is none.

    Off Windows: the ``bash`` on PATH. On Windows: Git for Windows' MSYS bash
    (``<git>/usr/bin/bash.exe`` beside ``msys-2.0.dll``), looked for next to the
    ``bash`` on PATH and next to ``git``. A program under the Windows folder (the
    WSL launcher) is never used, and nothing under it is looked at."""
    found = shutil.which("bash")
    if os.name != "nt":
        return found
    roots = _windows_roots()
    candidates = []
    for exe in (found, shutil.which("git")):
        if exe and not os.path.normcase(exe).startswith(roots):
            exe = Path(exe)
            candidates += [exe.parent.parent / "usr" / "bin" / "bash.exe",
                           exe.parent.parent.parent / "usr" / "bin" / "bash.exe",
                           exe.with_name("bash.exe")]
    for bash in candidates:
        if bash.is_file() and (bash.parent / "msys-2.0.dll").is_file():
            return str(bash)
    return None


def bash_tools_dir() -> str | None:
    """The folder holding :func:`find_bash`'s bash and its POSIX tools
    (``chmod``, ``sed``, ``mktemp``), or None when there is no such bash."""
    bash = find_bash()
    return str(Path(bash).parent) if bash else None


def bash_env(env: dict | None = None) -> dict:
    """*env* (default: this process's environment) with :func:`bash_tools_dir`
    on PATH ahead of the first folder under the Windows folder, so a script run
    by :func:`find_bash` finds the POSIX tools beside it (``sort``, ``find``,
    ``timeout``) before the Windows programs of the same name, while folders a
    test put first (its stubs) still come first. Unchanged off Windows, when
    there is no such bash, or when the folder is already on PATH."""
    env = dict(os.environ if env is None else env)
    tools = bash_tools_dir()
    if os.name != "nt" or not tools:
        return env
    parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
    if any(os.path.normcase(p).rstrip("\\") == os.path.normcase(tools) for p in parts):
        return env
    roots = _windows_roots()
    at = next((i for i, p in enumerate(parts)
               if (os.path.normcase(p).rstrip("\\") + "\\").startswith(roots)), len(parts))
    env["PATH"] = os.pathsep.join(parts[:at] + [tools] + parts[at:])
    return env


def bash_has(*tools: str) -> bool:
    """True when every program in *tools* is on :func:`bash_env`'s PATH."""
    path = bash_env().get("PATH", "")
    return all(shutil.which(tool, path=path) for tool in tools)
