# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a server start knows about itself: whether a person typed it, and what it went
without because a setting or file was broken. Standard library only."""

from __future__ import annotations

import logging
import os
import re
import sys

#: Set by a launcher for the start it makes: nobody typed that command.
NOT_TYPED_ENV = "LOCALM_NOT_TYPED"
#: Set in the process a restart re-executes, which keeps the terminal of the one before.
_RESTART_ENV = "LOCALM_RESTART_IN_PROGRESS"
#: Set in a process the crash watchdog or the update program started.
_UNATTENDED_ENVS = ("LOCALM_CRASH_WATCHDOG_HISTORY", "LOCALM_UPDATE_STARTED")
#: The update whose program has had its server come up once.
_UPDATE_SERVED_ENV = "LOCALM_UPDATE_SERVED"
#: Programs that alone on a console mean a shortcut or a double click opened it.
_OWN_PROGRAMS = ("localm.exe", "python.exe", "pythonw.exe")
#: The command files of localm a shortcut can name.
_OWN_FILES = ("localm.bat", "localm.cmd")

#: The name of the input pipe of an msys or cygwin terminal window (Git Bash).
_TERMINAL_PIPE = re.compile(r"\\(msys|cygwin)-[0-9a-f]+-pty\d+-from-master")

_typed = True
_replayed = False
_from_update = False
_notes: list = []
_log = logging.getLogger("localm")


def read_typed() -> None:
    """Decide what :func:`typed` answers for this start. Call once, before anything
    removes the restart variable from the environment; it removes NOT_TYPED_ENV."""
    global _typed, _replayed, _from_update
    update = os.environ.get("LOCALM_UPDATE_STARTED")
    _from_update = bool(update) and os.environ.get(_UPDATE_SERVED_ENV) != update
    _replayed = _from_update or any(
        os.environ.get(name) for name in (_RESTART_ENV, "LOCALM_CRASH_WATCHDOG_HISTORY"))
    launched = os.environ.pop(NOT_TYPED_ENV, None) is not None
    unattended = any(os.environ.get(name) for name in (_RESTART_ENV, *_UNATTENDED_ENVS))
    _typed = (not launched and not unattended and (can_ask() or _at_a_terminal_window())
              and not _console_of_its_own())


def typed() -> bool:
    """Whether a person typed this start: it has a terminal, and no launcher, restart,
    watchdog, update, shortcut or double click made it. True before :func:`read_typed`."""
    return _typed


def replayed() -> bool:
    """Whether this start repeats an earlier one: a restart, the crash watchdog or the
    update program made it."""
    return _replayed


def from_update() -> bool:
    """Whether the update program made this start and no server of this update has
    come up yet (:func:`came_up`)."""
    return _from_update


def came_up() -> None:
    """Record that this update's server has its port."""
    update = os.environ.get("LOCALM_UPDATE_STARTED")
    if update:
        os.environ[_UPDATE_SERVED_ENV] = update


def note(kind: str, console_text: str, **params) -> None:
    """Record that the start went without something. *kind* names the sentence the page
    shows, *params* fill it, *console_text* is logged as a warning."""
    entry = {"kind": kind, "params": params}
    if entry not in _notes:
        _notes.append(entry)
    _log.warning("%s", console_text)


def drop(kind: str, **params) -> None:
    """Forget the note recorded with this *kind* and these *params*, if any."""
    _notes[:] = [e for e in _notes if (e["kind"], e["params"]) != (kind, params)]


def notes() -> list:
    """Every ``{"kind", "params"}`` recorded by :func:`note`, in the order recorded."""
    return [dict(entry) for entry in _notes]


def can_ask() -> bool:
    """Whether standard input is a terminal a question can be answered at. On Windows
    this is a console: the NUL device does not count, although isatty() says it does."""
    try:
        if sys.platform != "win32":
            return sys.stdin.isatty()
        import ctypes
        import msvcrt
        from ctypes import wintypes
        console_mode = ctypes.windll.kernel32.GetConsoleMode
        console_mode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        return bool(console_mode(handle, ctypes.byref(wintypes.DWORD())))
    except (OSError, ValueError, AttributeError):
        return False


def _at_a_terminal_window() -> bool:
    """On Windows, whether standard input is the pipe of an msys or cygwin terminal
    window. False elsewhere."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes
        information = ctypes.windll.kernel32.GetFileInformationByHandleEx
        information.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        buffer = ctypes.create_string_buffer(2052)
        file_name_info = 2
        if not information(msvcrt.get_osfhandle(sys.stdin.fileno()), file_name_info,
                           buffer, len(buffer)):
            return False
        size = int.from_bytes(buffer.raw[:4], "little")
        name = buffer.raw[4:4 + size].decode("utf-16-le", "replace")
    except (OSError, ValueError, AttributeError):
        return False
    return bool(_TERMINAL_PIPE.search(name))


def _runs_a_localm_file(pid: int) -> bool:
    """Whether process *pid*, a cmd.exe, was started to run one of _OWN_FILES (``/c``)
    and not to take commands. False when unknown."""
    try:
        import psutil
        line = " ".join(psutil.Process(pid).cmdline()).lower()
    except Exception:  # a broken install or a process that cannot be read: not known
        return False
    return "/c" in line.split() and any(name in line for name in _OWN_FILES)


def _console_of_its_own() -> bool:
    """On Windows, whether every program on this console is one of localm's own, or a
    cmd.exe started to run one of localm's command files, so no shell that a person
    types into shares it. False elsewhere and when unknown."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        pids = (wintypes.DWORD * 64)()
        count = kernel32.GetConsoleProcessList(pids, len(pids))
        if not 0 < count <= len(pids):
            return False
        for pid in pids[:count]:
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if not handle:
                return False
            try:
                size = wintypes.DWORD(1024)
                name = ctypes.create_unicode_buffer(size.value)
                if not kernel32.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(size)):
                    return False
            finally:
                kernel32.CloseHandle(handle)
            program = os.path.basename(name.value).lower()
            if program not in _OWN_PROGRAMS and not (program == "cmd.exe" and _runs_a_localm_file(pid)):
                return False
        return True
    except (OSError, AttributeError):
        return False
