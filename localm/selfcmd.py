# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command lines of the Python child processes localm starts.

None of them takes a module from the folder it starts in: ``-P`` leaves the working folder
off the import path, so the child imports what its interpreter has installed, also when it
starts in a folder that holds a package of the same name (a checkout of localm, a ``pip``
folder). Imports only the standard library, so the update programs that run without
``localm`` on their path load this file from beside themselves."""

import subprocess
import sys

#: Seconds another interpreter has to say which version it is.
_PROBE_S = 60


def argv(*args: str, python: str = "", flags: tuple = ()) -> list:
    """``[python, "-P", *flags, "-m", "localm", *args]``; *python* defaults to ``sys.executable``."""
    return module_argv("localm", *args, python=python, flags=flags)


def module_argv(module: str, *args: str, python: str = "", flags: tuple = ()) -> list:
    """``[python, "-P", *flags, "-m", module, *args]``; *python* defaults to ``sys.executable``
    and is Python 3.11 or newer (:func:`foreign_argv` for any other)."""
    return [python or sys.executable, "-P", *flags, "-m", module, *args]


def code_argv(code: str, *args: str, python: str = "", flags: tuple = ()) -> list:
    """``[python, "-P", *flags, "-c", code, *args]``; *python* as in :func:`module_argv`."""
    return [python or sys.executable, "-P", *flags, "-c", code, *args]


def foreign_argv(python: str, module: str, *args: str) -> list:
    """:func:`module_argv` for an interpreter that may be older than Python 3.11, such as
    the one of a ComfyUI the user installed. Asks *python* for its version; one older than
    3.11, or one that does not answer, gets ``-I``, which also leaves the working folder off
    the import path and additionally ignores the ``PYTHON*`` variables and the user's
    site-packages."""
    return [str(python), _path_flag(str(python)), "-m", module, *args]


def _path_flag(python: str) -> str:
    try:
        done = subprocess.run(
            [python, "-I", "-c", "import sys; print(sys.version_info >= (3, 11))"],
            capture_output=True, text=True, timeout=_PROBE_S, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return "-I"
    return "-P" if done.returncode == 0 and done.stdout.strip() == "True" else "-I"
