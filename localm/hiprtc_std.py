# SPDX-License-Identifier: AGPL-3.0-or-later
"""C++ library headers for the AMD HIP runtime compiler (hipRTC) on Windows.

MIOpen, the library torch uses on AMD GPUs for convolutions, batch norm, dropout
and RNNs, compiles some of its kernels at run time with hipRTC. Those kernel
sources include ``<type_traits>``, ``<utility>``, ``<limits>`` and
``<initializer_list>``. On Windows the compiler finds a C++ library only in a
Visual Studio installation; without one the compile fails with "'type_traits'
file not found" and torch raises ``miopenStatusUnknownError``.

:data:`HEADER_DIR` holds those four headers. Each one includes the compiler's
own header of that name when one can be reached (``#include_next``) and
otherwise defines the parts device kernels use. :func:`contain` appends the
folder to ``CPLUS_INCLUDE_PATH`` of this process, so every process localm
starts (the torch workers, ComfyUI) inherits it; :func:`without` takes it out
again for a command the user runs. Other platforms are left unchanged."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

HEADER_DIR = Path(__file__).resolve().with_name("hiprtc_include")
HEADERS = ("type_traits", "utility", "limits", "initializer_list")
ENV_VAR = "CPLUS_INCLUDE_PATH"
MARKER = "LOCALM_PINNED_CPLUS_INCLUDE_PATH"
_SEP = ";"

_warned: set = set()


def _same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.normpath(a)) == os.path.normcase(os.path.normpath(b))


def _entries(value: str) -> list:
    return [e for e in value.split(_SEP) if e]


def _warn(message: str) -> None:
    if message not in _warned:
        _warned.add(message)
        print(f"[localm] WARNING: {message}", file=sys.stderr)


def header_dir_problem(folder: Optional[Path] = None) -> Optional[str]:
    """Why *folder* (default :data:`HEADER_DIR`) cannot be put on the search
    path, or None when it can: a header is missing, or the path holds the list
    separator ``;``."""
    folder = HEADER_DIR if folder is None else folder
    if _SEP in str(folder):
        return f"the folder {str(folder)!r} has a ';' in its path"
    missing = [h for h in HEADERS if not (folder / h).is_file()]
    if missing:
        return f"{', '.join(missing)} missing in {str(folder)!r}"
    return None


def contained_env(base: Optional[dict] = None, platform: Optional[str] = None,
                  folder: Optional[Path] = None) -> dict:
    """*base* (default: a copy of the process environment) with *folder*
    (default :data:`HEADER_DIR`) appended to ``CPLUS_INCLUDE_PATH`` and recorded
    in :data:`MARKER`.

    Entries already in ``CPLUS_INCLUDE_PATH`` keep their place in front; an
    entry another localm install recorded in :data:`MARKER` is replaced. The
    result equals *base* when *platform* (default ``sys.platform``) is not
    ``win32`` or the folder is already listed; when :func:`header_dir_problem`
    names a problem it also equals *base*, and the problem is printed once as a
    warning on stderr."""
    env = dict(os.environ if base is None else base)
    if (sys.platform if platform is None else platform) != "win32":
        return env
    folder = HEADER_DIR if folder is None else folder
    problem = header_dir_problem(folder)
    if problem is not None:
        _warn(f"MIOpen kernels that compile at run time may fail on AMD GPUs: {problem}.")
        return env
    path = str(folder)
    if env.get(MARKER) is not None and not _same(env[MARKER], path):
        without(env)
    current = env.get(ENV_VAR, "")
    if any(_same(e, path) for e in _entries(current)):
        return env
    env[ENV_VAR] = f"{current}{path}" if not current or current.endswith(_SEP) else f"{current}{_SEP}{path}"
    env[MARKER] = path
    return env


def contain() -> None:
    """Apply :func:`contained_env` to THIS process. Runs when ``localm.config``
    is imported."""
    env = contained_env()
    for key in (ENV_VAR, MARKER):
        if key in env and os.environ.get(key) != env[key]:
            os.environ[key] = env[key]


def without(env: dict) -> dict:
    """*env* (changed in place and returned) without the entry localm added to
    ``CPLUS_INCLUDE_PATH`` and without :data:`MARKER`. Removes the variable when
    nothing else is left in it; an entry the user set is kept."""
    pin = env.pop(MARKER, None)
    if pin is None or ENV_VAR not in env:
        return env
    kept = [e for e in env[ENV_VAR].split(_SEP) if not (e and _same(e, pin))]
    if any(kept):
        env[ENV_VAR] = _SEP.join(kept)
    else:
        del env[ENV_VAR]
    return env
