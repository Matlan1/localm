# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command lines of the Python child processes localm starts, and the certificates its uv uses.

None of them takes a module from the folder it starts in: ``-P`` leaves the working folder
off the import path, so the child imports what its interpreter has installed, also when it
starts in a folder that holds a package of the same name (a checkout of localm, a ``pip``
folder). Imports only the standard library, so the update programs that run without
``localm`` on their path load this file from beside themselves."""

import sys

#: The variables that name the certificates uv checks a server with.
UV_CERTIFICATES = ("UV_TLS_CA_STORE", "UV_SYSTEM_CERTS")

#: ``-c`` code that runs the module named by its first argument. ``sys`` is built in, so no
#: file of the working folder is imported before that folder leaves the path.
_RUN_MODULE = ("import sys; sys.path[:1] == [''] and sys.path.pop(0); import runpy; "
               "runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")


#: Starts a structured line a localm command prints for the program that runs it.
PROGRESS_SENTINEL = "\x1flocalm-progress\x1f"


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
    """The command line that runs *module* as ``-m`` would, for an interpreter that may be older
    than Python 3.11 (no ``-P``), such as the one of a ComfyUI the user installed. Its code
    takes the working folder off the import path before it imports anything; the
    ``PYTHON*`` variables and the user's site-packages apply as they do for ``-m``."""
    return [str(python), "-c", _RUN_MODULE, module, *args]


def uv_certificates(env: dict) -> dict:
    """*env* with uv told to accept a server that the system's certificates or uv's own list
    vouch for. What *env* already says (:data:`UV_CERTIFICATES`) is kept; an empty value counts
    as not set."""
    env = {k: v for k, v in env.items() if v or k.upper() not in UV_CERTIFICATES}
    if not any(k.upper() in UV_CERTIFICATES for k in env):
        env["UV_TLS_CA_STORE"] = "system,bundled"
    return env
