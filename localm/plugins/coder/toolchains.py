# SPDX-License-Identifier: AGPL-3.0-or-later
"""The interpreters and compilers the coder uses to check a project's code,
and the session's language settings.

Toolchains come from the machine: the Windows ``py`` launcher, PATH, the
interpreters uv manages, and localm's own ``<home>/toolchains`` folder. A
search looks only in the absolute folders on PATH, never in the current folder,
and never returns or runs an executable inside the project folder. A path the user gives (``--toolchain``, the
GUI, MCP) is used as given; a ``[toolchains]`` path in the project's
``.localcoder/config.toml`` only when the project is trusted.

Every version is read from the binary itself and cached by (path, mtime).
Every process is started without a console window and with a timeout.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Optional

from localm.config import user_command_env

from .data_guard import near_path
from . import languages
from .langdetect import (DISPLAY_NAMES, PROJECT_VENV_NAMES, ProjectLanguage,
                         canonical_name, detect_languages, parse_language_spec)

PROBE_TIMEOUT_S = 10.0
LIST_TTL_S = 600.0

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The executable each language's toolchain path is expected to be, and the
# pattern its version output must match.
_PROBES: dict[str, tuple[tuple[str, ...], str]] = {
    lang.name: lang.version_program for lang in languages.KNOWN if lang.version_program}

_MSVC_RE = r"Microsoft \(R\) C/C\+\+ Optimizing Compiler Version (\d+\.\d+(?:\.\d+)?)"


class ToolchainError(Exception):
    """A toolchain path cannot be used; the message says why, naming the path."""


@dataclass(frozen=True)
class Toolchain:
    """An interpreter or compiler: its language, absolute path, version as the
    binary reports it, and where it was found (``py launcher``, ``PATH``,
    ``uv``, ``localm home``, ``set by the user``, ``project [toolchains]``)."""
    language: str
    path: str
    version: str
    origin: str

    def minor(self) -> tuple[int, int]:
        """``(major, minor)`` of :attr:`version`, ``(0, 0)`` when unreadable."""
        return _version_tuple(self.version)


def _version_tuple(version: str) -> tuple[int, int]:
    m = re.match(r"(\d+)(?:\.(\d+))?", version or "")
    return (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)


def _run(argv: list[str], timeout: float = PROBE_TIMEOUT_S,
         path: Optional[str] = None) -> tuple[int, str]:
    """``(exit code, stdout + stderr)`` of *argv*, run without a console window
    from the executable's own folder, with *path* as its PATH when given. A Python install manager started this way installs
    no Python. Raises OSError or ``subprocess.TimeoutExpired``."""
    cwd = os.path.dirname(argv[0]) or None
    env = user_command_env()
    env["PYTHON_MANAGER_AUTOMATIC_INSTALL"] = "false"
    if path is not None:
        env["PATH"] = path
    done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, creationflags=_NO_WINDOW, cwd=cwd,
                          check=False, env=env)
    out = (done.stdout or b"") + b"\n" + (done.stderr or b"")
    return done.returncode, out.decode("utf-8", "replace")


def _inside(path: str, root: Optional[Path]) -> bool:
    if root is None:
        return False
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(root))
    except ValueError:
        return False
    return True


def _text(path) -> str:
    """*path* absolute, normalised and case-folded on Windows."""
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def _short_name(path: str) -> Optional[str]:
    """The Windows 8.3 short form of the existing folder *path*, or None."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        size = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
    except (OSError, AttributeError):
        return None
    return buf.value if 0 < size < len(buf) else None


def _spellings(folder) -> set[str]:
    """The text forms of *folder* a PATH entry may use: as given, with links
    and junctions resolved, and the 8.3 short form of each, all through
    :func:`_text`. Only *folder* itself is resolved."""
    forms = {_text(folder)}
    try:
        forms.add(_text(os.path.realpath(folder)))
    except (OSError, ValueError):
        pass
    for form in list(forms):
        short = _short_name(form)
        if short:
            forms.add(_text(short))
    return forms


def _under_any(path: str, spellings: set[str]) -> bool:
    """True when *path* (as text, never resolved) is one of *spellings* or
    below one of them."""
    here = _text(path)
    return any(here == top or here.startswith(top.rstrip(os.sep) + os.sep)
               for top in spellings)


def _environment_of(folder: str) -> Optional[str]:
    """The Python environment whose programs lie in *folder*: *folder* itself or one of
    the two folders above it, when it holds ``pyvenv.cfg`` or ``conda-meta``."""
    for _ in range(3):
        if any(os.path.lexists(os.path.join(folder, mark)) for mark in ("pyvenv.cfg", "conda-meta")):
            return folder
        folder = os.path.dirname(folder)
    return None


# The git worktrees this process made, each with the folder of its repository.
_copies: dict[str, Path] = {}


def copy_made(copy: Path, repo: Path) -> None:
    """Note that the folder *copy* is a worktree of the repository whose files lie in *repo*."""
    _copies[_text(copy)] = Path(repo)


def _places_of(cwd: Path) -> list[Path]:
    """*cwd*, and when it lies in a git worktree also the same folder of the repository
    the worktree belongs to: one of :func:`copy_made`, else one that ``.git`` names."""
    from .tools.base import _protected_entry_targets
    here = near_path(os.path.abspath(cwd))
    for folder in (here, *here.parents):
        if repo := _copies.get(_text(folder)):
            return [here, repo / here.relative_to(folder)]
    top = next((folder for folder in (here, *here.parents) if os.path.lexists(folder / ".git")), None)
    if top is None:
        return [here]
    try:
        shared = _protected_entry_targets(top / ".git")[1:]
    except OSError as e:
        _log().debug("toolchains: %s could not be read (%s)", top / ".git", e)
        shared = []
    return [here, *(folder.parent / here.relative_to(top) for folder in shared if folder.name == ".git")]


def of_project(path: str, cwd: Path) -> bool:
    """True when the program *path* belongs to the project that is open in *cwd*: it lies in
    *cwd*, or in a Python environment that lies directly in *cwd* or in a folder above it. For a
    git worktree the same folder of its repository counts too. An environment directly in the
    home folder or in the root of a drive is no project's.

    *path* counts as given, with the links of its folder resolved, and with its own link
    resolved; one that cannot be resolved belongs to the project. Outside *cwd*, a program in a
    folder of the system belongs to none and is not resolved."""
    given = os.path.abspath(path)
    try:
        open_in = {form for place in _places_of(cwd) for form in _spellings(place)}
        if not _under_any(given, open_in) and _system_folder(given):
            return False
        folders = {os.path.dirname(given), os.path.realpath(os.path.dirname(given)),
                   os.path.dirname(os.path.realpath(given))}
        if any(_under_any(folder, open_in) for folder in folders):
            return True
        holders = {os.path.dirname(env) for env in map(_environment_of, folders) if env}
        home = _spellings(os.path.expanduser("~"))
        return any(_text(holder) not in home and os.path.dirname(holder) != holder
                   and any(_under_any(here, _spellings(holder)) for here in open_in)
                   for holder in holders)
    except (OSError, ValueError) as e:
        _log().debug("toolchains: %s counts as the project's: it could not be resolved (%s)", given, e)
        return True


def _app_link(data: bytes) -> list[str]:
    """The texts of the *data* of a Windows app execution alias (the package it belongs to, the application, the program it
    starts, the kind), [] for the data of any other reparse point."""
    # The data: the tag, its length and two bytes more, then a version and the texts, each ended by a zero.
    if int.from_bytes(data[:4], "little") != 0x8000001B:      # IO_REPARSE_TAG_APPEXECLINK
        return []
    return [part for part in data[12:].decode("utf-16-le", "replace").split("\0") if part]


def _reparse_data(path: str) -> bytes:
    """What the reparse point *path* holds; b"" for a file that is none, and on other systems than Windows. Raises OSError
    when it cannot be read."""
    if sys.platform != "win32":
        return b""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                   wintypes.DWORD, wintypes.HANDLE]
    kernel.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                                       wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # No access to the content, every sharing, an existing file, the reparse point itself.
    handle = kernel.CreateFileW(path, 0, 7, None, 3, 0x02200000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        data, size = ctypes.create_string_buffer(16384), wintypes.DWORD()
        if not kernel.DeviceIoControl(handle, 0x000900A8, None, 0, data, len(data), ctypes.byref(size), None):
            if ctypes.get_last_error() == 4390:      # not a reparse point
                return b""
            raise ctypes.WinError(ctypes.get_last_error())
        return data.raw[:size.value]
    finally:
        kernel.CloseHandle(handle)


def _store_alias(path: str) -> bool:
    """True for a stand-in in a ``WindowsApps`` folder that opens the Microsoft Store in place of a program that is not
    installed: on Windows an app execution alias that leads to the App Installer's Python redirector (``python.exe`` before Python
    is installed). A program installed from the Store is not one. Also True for a file there that cannot be read, and on
    other systems for every program in such a folder."""
    if "windowsapps" not in path.lower().replace("/", "\\").split("\\"):
        return False
    if sys.platform != "win32":
        return True
    try:
        texts = _app_link(_reparse_data(path))
    except OSError as e:
        _log().debug("toolchains: %s could not be read and is left out (%s)", path, e)
        return True
    return any(text.lower().endswith("\\appinstallerpythonredirector.exe") for text in texts)


# --------------------------------------------------------------------------- #
#  Version probes                                                               #
# --------------------------------------------------------------------------- #

_probe_cache: dict[tuple[str, str, int], str] = {}
_probe_lock = threading.Lock()


def probe_version(language: str, path: str) -> str:
    """The version the toolchain at *path* reports for *language*.

    Raises :class:`ToolchainError` when the file does not exist, does not run,
    times out, or reports something that is not *language*. Cached by (path,
    mtime)."""
    lang = canonical_name(language) or language
    if lang not in _PROBES:
        raise ToolchainError(f"no toolchain check is known for {language!r}")
    exe = os.path.abspath(os.path.expanduser(path))
    try:
        mtime = os.stat(exe).st_mtime_ns
    except OSError:
        raise ToolchainError(f"{path}: no such file") from None
    if not os.path.isfile(exe):
        raise ToolchainError(f"{path}: not a file")
    key = (lang, os.path.normcase(exe), mtime)
    with _probe_lock:
        if key in _probe_cache:
            return _probe_cache[key]
    args, pattern = _PROBES[lang]
    is_msvc = lang in ("c", "cpp") and os.path.basename(exe).lower() in ("cl", "cl.exe")
    argv = [exe] if is_msvc else [exe, *args]
    try:
        _code, out = _run(argv)
    except subprocess.TimeoutExpired:
        raise ToolchainError(f"{path}: did not answer {' '.join(argv[1:]) or 'a start'} "
                             f"within {PROBE_TIMEOUT_S:g}s") from None
    except OSError as e:
        raise ToolchainError(f"{path}: could not be run ({e.strerror or e})") from None
    m = re.search(_MSVC_RE if is_msvc else pattern, out, re.M | re.I)
    if not m:
        first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "no output")
        raise ToolchainError(f"{path}: it ran but reported {first[:80]!r}, which is not "
                             f"{DISPLAY_NAMES.get(lang, lang)}")
    version = m.group(1)
    with _probe_lock:
        _probe_cache[key] = version
    return version


# --------------------------------------------------------------------------- #
#  Installed Pythons                                                            #
# --------------------------------------------------------------------------- #

_list_lock = threading.Lock()
# Scan results by excluded project folder ("" for none): (time, Pythons).
_python_lists: dict[str, tuple[float, tuple[Toolchain, ...]]] = {}


def _log():
    from localm.debuglog import logger
    return logger


def toolchains_home() -> Optional[Path]:
    """``<localm home>/toolchains``, or None when the home cannot be resolved."""
    try:
        from localm.config import home_dir
        return Path(home_dir()) / "toolchains"
    except Exception as e:                                     # noqa: BLE001
        _log().debug("toolchains: localm's home folder is unknown (%s)", e)
        return None


def _system_folder(path: str) -> bool:
    """True when the program *path* (as text) lies in the Windows system folder
    (``%SystemRoot%``) or below it, or elsewhere directly in a system folder
    (``sysprog.posix_system_dirs``)."""
    if sys.platform != "win32":
        from localm.sysprog import posix_system_dirs
        return os.path.dirname(path) in posix_system_dirs()
    root = os.environ.get("SystemRoot")
    return bool(root) and _under_any(path, {_text(root)})


def _which(name: str, exclude: Optional[Path] = None, unasked: bool = False) -> Optional[str]:
    """The full path of the program *name* in an absolute PATH folder
    (``sysprog.find_on_path``, which never looks in the current folder), or
    None; never a program in the current folder itself, even when that folder
    is on PATH, nor one inside the folder *exclude*.

    Each candidate is compared as text (case, slashes and a trailing separator
    normalised) against every spelling of those two folders
    (:func:`_spellings`). A candidate that passes and is an existing file then
    has its own folder resolved (links and junctions) and compared again, so a
    PATH entry that is a link into the project is caught too; only the folder
    of such a file is resolved, never a PATH entry without one, and never a
    folder of the system (:func:`_system_folder`). A program
    whose folder cannot be resolved counts as inside the project (logged at
    DEBUG). With *unasked* every program of the project open in *exclude* is left
    out (:func:`of_project`). A skipped program is passed over and the next PATH
    folder is searched."""
    from localm import sysprog
    here = _spellings(os.getcwd())
    project = _spellings(exclude) if exclude is not None else set()

    def inside(path: str) -> bool:
        return _text(os.path.dirname(path)) in here or _under_any(path, project)

    def skip(candidate: str) -> bool:
        path = os.path.abspath(candidate)
        if inside(path):
            return True
        if not os.path.isfile(path) or _system_folder(path):
            return False
        try:
            real = os.path.join(os.path.realpath(os.path.dirname(path)),
                                os.path.basename(path))
        except (OSError, ValueError) as e:
            _log().debug("toolchains: %s passed over: its folder could not be resolved "
                         "to check it is outside the project (%s)", path, e)
            return True
        return _text(real) != _text(path) and inside(real) or (
            unasked and exclude is not None and of_project(path, exclude))

    return sysprog.find_on_path(name, skip=skip)


def _py_launcher(exclude: Optional[Path] = None) -> list[tuple[str, str]]:
    """``(version, path)`` pairs the Windows ``py`` launcher lists; a launcher
    of the project open in *exclude* is not run."""
    if sys.platform != "win32":
        return []
    exe = _which("py", exclude, unasked=True)
    if not exe:
        return []
    try:
        _code, out = _run([exe, "-0p"])
    except (OSError, subprocess.TimeoutExpired) as e:
        _log().debug("toolchains: py -0p failed (%s); its Pythons are not listed", e)
        return []
    found = []
    for line in out.splitlines():
        m = re.match(r"\s*-V:(\S+)\s+(?:\*\s*)?(\S(?:.*\S)?)\s*$", line)
        if not m:
            continue
        vm = re.search(r"(?<!\d)(\d+\.\d+(?:\.\d+)?)(t?)$", m.group(1))
        if vm and not vm.group(2):
            found.append((vm.group(1), m.group(2)))
    return found


def _path_without(project: Path) -> str:
    """PATH without the folders whose programs belong to *project* (:func:`of_project`)."""
    return os.pathsep.join(entry for entry in os.environ.get("PATH", "").split(os.pathsep)
                           if not os.path.isabs(entry) or not of_project(os.path.join(entry, "python"), project))


def _uv_pythons(exclude: Optional[Path] = None) -> list[tuple[str, str]]:
    """``(version, path)`` pairs that localm's own uv lists as installed. uv starts each
    Python it finds on PATH, so it gets a PATH without the programs of the project open
    in *exclude*. It runs without its configuration
    files and with its cache in localm's home folder (:func:`uv_list_argv`); with no
    home folder it is not run."""
    try:
        from localm import uv_tool
        uv = uv_tool.own_uv(uv_tool.install_root())
    except Exception as e:                                     # noqa: BLE001
        _log().debug("toolchains: uv lookup failed (%s)", e)
        uv = None
    if not uv:
        return []
    argv = uv_list_argv(uv)
    if argv is None:
        _log().debug("toolchains: localm's home folder is unknown; uv's Pythons are "
                     "not listed")
        return []
    try:
        _code, out = _run(argv, timeout=PROBE_TIMEOUT_S,
                          path=None if exclude is None else _path_without(exclude))
    except (OSError, subprocess.TimeoutExpired) as e:
        _log().debug("toolchains: uv python list failed (%s); its Pythons are not listed", e)
        return []
    start = out.find("[")
    try:
        entries = json.loads(out[start:out.rfind("]") + 1]) if start >= 0 else []
    except (ValueError, RecursionError) as e:
        _log().debug("toolchains: uv python list gave no JSON (%s)", type(e).__name__)
        return []
    found = []
    for e in entries if isinstance(entries, list) else []:
        if (isinstance(e, dict) and e.get("implementation") == "cpython"
                and e.get("variant", "default") == "default"
                and isinstance(e.get("path"), str) and isinstance(e.get("version"), str)):
            found.append((e["version"], e["path"]))
    return found


def uv_list_argv(uv: str) -> Optional[list[str]]:
    """The ``uv python list`` command for the installed Pythons: without uv's
    configuration files and with its cache in ``<home>/toolchains/uv-cache``,
    as :func:`install_python` runs uv. None when localm's home folder is
    unknown."""
    base = toolchains_home()
    if base is None:
        return None
    return [uv, "python", "list", "--only-installed", "--output-format", "json",
            "--no-config", "--cache-dir", str(base / "uv-cache")]


def _home_pythons() -> list[tuple[str, str]]:
    """Interpreters installed into ``<localm home>/toolchains/python``; their
    version is read from the binary."""
    base = toolchains_home()
    if base is None or not (base / "python").is_dir():
        return []
    found = []
    pattern = "*/python.exe" if sys.platform == "win32" else "*/bin/python3"
    for exe in sorted((base / "python").glob(pattern)):
        try:
            found.append((probe_version("python", str(exe)), str(exe)))
        except ToolchainError as e:
            _log().warning("toolchains: the Python localm installed at %s does not run "
                           "(%s); it is left out. Install it again from the coder setup.",
                           exe, e)
            continue
    return found


def _path_pythons(exclude: Optional[Path] = None) -> list[tuple[str, str]]:
    """``(version, path)`` pairs of the Pythons on PATH, each version read from
    the binary; one of the project open in *exclude* is never run."""
    names = ["python3", "python"] + [f"python3.{n}" for n in range(6, 21)]
    if sys.platform != "win32":
        names.append("python2")
    found, seen = [], set()
    for name in names:
        exe = _which(name, exclude, unasked=True)
        if not exe or _store_alias(exe) or os.path.normcase(exe) in seen:
            continue
        seen.add(os.path.normcase(exe))
        try:
            found.append((probe_version("python", exe), exe))
        except ToolchainError as e:
            _log().debug("toolchains: %s on PATH is left out (%s)", exe, e)
            continue
    return found


def installed_pythons(refresh: bool = False,
                      exclude: Optional[Path] = None) -> tuple[Toolchain, ...]:
    """Every CPython found on the machine, newest first: the py launcher, uv,
    localm's toolchains folder and PATH. A program of the project open in the folder
    *exclude* (:func:`of_project`) is never run and never listed. Cached for ``LIST_TTL_S``
    seconds per *exclude*; *refresh* forces a new scan. Never raises."""
    key_ex = os.path.normcase(os.path.realpath(exclude)) if exclude is not None else ""
    with _list_lock:
        stamp, cached = _python_lists.get(key_ex, (0.0, ()))
        if not refresh and cached and time.monotonic() - stamp < LIST_TTL_S:
            return cached
        found: dict[str, Toolchain] = {}
        for origin, pairs in (("localm home", _home_pythons()),
                              ("py launcher", _py_launcher(exclude)),
                              ("uv-managed", _uv_pythons(exclude)),
                              ("PATH", _path_pythons(exclude))):
            for version, path in pairs:
                if (not os.path.isfile(path) or _store_alias(path)
                        or exclude is not None and of_project(path, exclude)):
                    continue
                key = os.path.normcase(os.path.dirname(os.path.realpath(path)))
                found.setdefault(key, Toolchain("python", path, version, origin))
        result = tuple(sorted(found.values(), key=lambda t: t.minor(), reverse=True))
        _python_lists[key_ex] = (time.monotonic(), result)
        return result


def find_tool(name: str, cwd: Optional[Path] = None, unasked: bool = False) -> Optional[str]:
    """The absolute path of *name* in an absolute PATH folder, or None. An
    executable inside *cwd* or the current folder is never returned; the next
    PATH folder is searched instead. With *unasked*, for a program that starts
    without a question, no program of the project is returned (:func:`of_project`)."""
    exe = _which(name, cwd, unasked)
    if not exe or _store_alias(exe):
        return None
    return os.path.abspath(exe)


# --------------------------------------------------------------------------- #
#  Session settings                                                             #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LanguageSettings:
    """What the user chose for a session.

    ``languages``: ``(folder, name, version)`` triples from ``--language``, the
    GUI or MCP; *folder* is "" for the whole project, else a folder relative
    to the project (``frontend``), and *version* "" for none. ``toolchains``:
    ``(folder, name, path)`` triples from ``--toolchain``, the GUI or MCP.
    ``config_languages`` and ``config_toolchains`` are the same from
    ``.localcoder/config.toml``. For one language in one folder the user's
    value wins over the config's; a folder's value wins over the project-wide
    one; both win over detection."""
    languages: tuple = ()
    toolchains: tuple = ()
    config_languages: tuple = ()
    config_toolchains: tuple = ()

    @property
    def empty(self) -> bool:
        return not (self.languages or self.toolchains or self.config_languages
                    or self.config_toolchains)


def normalize_folder(folder: str) -> str:
    """*folder* as a project-relative POSIX path without ``./`` or a trailing
    slash ("" for the project itself). Raises ``ValueError`` for an absolute
    path or one that leaves the project."""
    text = (folder or "").strip().replace("\\", "/").strip("/")
    if text in ("", "."):
        return ""
    if re.match(r"^[A-Za-z]:", text) or (folder or "").strip().startswith(("/", "\\")):
        raise ValueError(f"the folder {folder!r} must be relative to the project")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise ValueError(f"the folder {folder!r} must stay inside the project")
    return "/".join(parts)


def parse_language_entry(spec: str) -> tuple[str, str, str]:
    """``(folder, name, version)`` from ``name@version`` or
    ``folder/=name@version`` (``frontend/=typescript@5.6``). Raises
    ``ValueError``."""
    text = (spec or "").strip()
    folder = ""
    if "=" in text:
        folder, _, text = text.partition("=")
        folder = normalize_folder(folder)
    name, version = parse_language_spec(text)
    return folder, name, version


def takes_toolchain(language: str) -> bool:
    """Whether the program of *language* can be named (``--toolchain``)."""
    return language in _PROBES


def parse_toolchain_spec(spec: str) -> tuple[str, str, str]:
    """``(folder, language, path)`` from ``language=path`` or
    ``folder/language=path`` (``frontend/node=C:\\\\node\\\\node.exe``). Raises
    ``ValueError``."""
    left, sep, path = (spec or "").partition("=")
    left = left.strip().replace("\\", "/")
    folder, _, name = left.rpartition("/")
    canon = canonical_name(name) if sep else None
    if canon is None or not path.strip():
        raise ValueError(f"--toolchain takes language=path or folder/language=path "
                         f"(for example python=/usr/bin/python3.13), got {spec!r}")
    return normalize_folder(folder), canon, path.strip()


def settings_from_values(languages=(), toolchains=None) -> LanguageSettings:
    """:class:`LanguageSettings` from user values: *languages* a string
    (``"python@3.13"``, ``"frontend/=typescript@5.6"``, comma separated for
    several, ``"auto"`` or "" for none) or a list of such strings;
    *toolchains* a ``{"language" or "folder/language": path}`` dict or
    ``[folder/]language=path`` strings. Raises ``ValueError`` with a message
    for the user."""
    if isinstance(languages, str):
        languages = languages.split(",")
    triples = []
    for spec in languages or ():
        spec = str(spec).strip()
        if spec and spec.lower() != "auto":
            triples.append(parse_language_entry(spec))
    chains = []
    if isinstance(toolchains, dict):
        for name, path in toolchains.items():
            if path:
                chains.append(parse_toolchain_spec(f"{name}={path}"))
    else:
        for spec in toolchains or ():
            if str(spec).strip():
                chains.append(parse_toolchain_spec(str(spec)))
    return LanguageSettings(languages=tuple(triples), toolchains=tuple(chains))


def settings_from_config(cfg: dict) -> tuple[tuple, tuple]:
    """``(languages, toolchains)`` triples from a project config dict.

    ``language`` is a string or list for the whole project, or a table keyed
    by folder (``"."`` for the whole project) whose values are such strings or
    lists. ``[toolchains]`` maps a language to a path for the whole project,
    and a folder to a table of them (``[toolchains.frontend] node = "..."``).
    Raises ``ValueError`` naming the bad entry."""
    langs: list = []
    raw = cfg.get("language")
    if isinstance(raw, (str, list)):
        langs += settings_from_values(raw).languages
    elif isinstance(raw, dict):
        for folder, value in raw.items():
            if not isinstance(value, (str, list)):
                raise ValueError(f"language.{folder} must be a string such as "
                                 "\"python@3.13\" or a list of them")
            where = normalize_folder(folder)
            langs += [(where, n, v) for _, n, v in settings_from_values(value).languages]
    elif raw is not None:
        raise ValueError("language must be a string such as \"python@3.13\", a list "
                         "of them, or a table of them keyed by folder")
    chains: list = []
    table = cfg.get("toolchains")
    if table is not None:
        if not isinstance(table, dict):
            raise ValueError("[toolchains] must map a language to a path, such as "
                             "python = \"/usr/bin/python3.13\"")
        for key, value in table.items():
            if isinstance(value, str):
                chains.append(parse_toolchain_spec(f"{key}={value}"))
            elif isinstance(value, dict) and all(isinstance(v, str) for v in value.values()):
                where = normalize_folder(key)
                for name, path in value.items():
                    _, canon, clean = parse_toolchain_spec(f"{name}={path}")
                    chains.append((where, canon, clean))
            else:
                raise ValueError(f"[toolchains] {key} must be a path or a table of "
                                 "language = path")
    return tuple(langs), tuple(chains)


# --------------------------------------------------------------------------- #
#  The resolved per-session context                                             #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PythonJudge:
    """How a ``.py`` file is checked.

    ``kind``: ``"exact"`` (an interpreter of the project's version; its errors
    may refuse an edit), ``"supported"`` (an interpreter of a version the
    project supports, for a lower-bound declaration; its errors may refuse an
    edit), or ``"fallback"`` (no such interpreter: tree-sitter, then localm's
    own Python, whose results are notes only). ``interpreter`` is None for
    localm's own (checked in-process). ``target`` is the project's version as
    shown to the user ("" when unknown). ``reason`` says why there is no exact
    judge (empty otherwise)."""
    kind: str
    interpreter: Optional[Toolchain] = None
    target: str = ""
    reason: str = ""

    @property
    def refuses(self) -> bool:
        return self.kind in ("exact", "supported")


@dataclass(frozen=True)
class Scope:
    """The part of the project a file belongs to: ``folder`` relative to the
    project ("" for the project itself), and its languages, primary first."""
    folder: str
    languages: tuple


_OWN = (sys.version_info[0], sys.version_info[1])


def _within(folder: str, rel: str) -> bool:
    """True when the project-relative *rel* is *folder* or inside it."""
    return folder == "" or rel == folder or rel.startswith(folder + "/")


@dataclass
class LanguageContext:
    """A session's languages and toolchains. Languages are resolved per file:
    from the nearest build file above it (``frontend/package.json``), with the
    user's folder and project-wide choices over what is detected. Build with
    :func:`resolve_context`."""
    cwd: Path
    settings: LanguageSettings = field(default_factory=LanguageSettings)
    trusted: bool = False
    restricted: bool = False
    # (folder, language) -> Toolchain
    user_toolchains: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    _announced: set = field(default_factory=set)

    # ---- where a path sits ---------------------------------------------- #

    def _rel(self, path) -> Optional[str]:
        """*path* relative to the project as a POSIX string ("" for the project
        folder), or None when it is outside the project."""
        p = Path(path)
        if not p.is_absolute():
            p = self.cwd / p
        try:
            rel = Path(os.path.abspath(p)).relative_to(os.path.abspath(self.cwd))
        except ValueError:
            return None
        text = rel.as_posix()
        return "" if text == "." else text

    def _folder_of(self, path) -> Optional[str]:
        """The project-relative folder of the file or folder *path*."""
        rel = self._rel(path)
        if rel is None:
            return None
        p = self.cwd / rel if rel else self.cwd
        if rel and not p.is_dir():
            rel = rel.rpartition("/")[0]
        return rel

    def _chosen(self, folder: str) -> list[tuple[str, str, str, str]]:
        """The user's language choices that apply in *folder*, most specific
        first: ``(scope folder, name, version, source)``."""
        entries = [(f, n, v, "set by the user") for f, n, v in self.settings.languages]
        entries += [(f, n, v, "set in .localcoder/config.toml")
                    for f, n, v in self.settings.config_languages]
        apply = [e for e in entries if _within(e[0], folder)]
        apply.sort(key=lambda e: -len(e[0]))
        return apply

    def toolchain_for(self, path_or_folder, language: str) -> Optional[Toolchain]:
        """The user's toolchain for *language* at *path_or_folder* (a path, or
        a project-relative folder string): the deepest folder entry, then the
        project-wide one."""
        folder = (path_or_folder if isinstance(path_or_folder, str)
                  else self._folder_of(path_or_folder)) or ""
        best = None
        for (where, name), tool in self.user_toolchains.items():
            if name == language and _within(where, folder):
                if best is None or len(where) > len(best[0]):
                    best = (where, tool)
        return best[1] if best else None

    def scope(self, path) -> Scope:
        """The :class:`Scope` of the file or folder *path*: the nearest folder
        at or above it, inside the project, that holds a build file or that a
        user choice names, and the languages there. The session folder without a
        build file has those of its source files; a folder below it with neither above
        it has none. Never raises."""
        folder = self._folder_of(path)
        if folder is None:
            return Scope("", ())
        start = self.cwd / folder if folder else self.cwd
        root = langdetect_root(start, self.cwd)
        root_rel = self._rel(root) if root is not None else None
        chosen = self._chosen(folder)
        candidates = ([root_rel] if root_rel is not None else []) + [e[0] for e in chosen]
        scope_folder = max(candidates, key=len) if candidates else ""
        if root is not None:
            detected = self._inherit(root, detect_languages(root))
        elif folder == "":
            detected = detect_languages(self.cwd)
        else:
            detected = ()
        return Scope(scope_folder, self._merge(scope_folder, detected, chosen))

    def _inherit(self, root: Path, detected: tuple) -> tuple[ProjectLanguage, ...]:
        """*detected* (the languages of the project folder *root*) completed
        from the projects above it, up to the session folder: a language
        detected there without a version takes the nearest enclosing
        project's version, and the enclosing projects' other languages follow
        *root*'s own."""
        result = list(detected)
        top = near_path(os.path.abspath(self.cwd))
        current = near_path(os.path.abspath(root))
        while current != top and current.parent != current:
            above = langdetect_root(current.parent, top)
            if above is None:
                break
            for lang in detect_languages(above):
                at = next((i for i, own in enumerate(result) if own.name == lang.name), None)
                if at is None:
                    result.append(lang)
                elif not result[at].version and lang.version:
                    result[at] = lang
            current = near_path(os.path.abspath(above))
        return tuple(result)

    def _merge(self, scope_folder: str, detected: tuple,
               chosen: list) -> tuple[ProjectLanguage, ...]:
        result: list[ProjectLanguage] = []
        names: set[str] = set()
        for where, name, version, source in chosen:
            if name in names:
                continue
            adds_here = where == scope_folder
            if not adds_here and not any(lang.name == name for lang in detected):
                continue
            tool = self.toolchain_for(scope_folder, name)
            if tool is not None and not version and name == "python":
                version = _short_version(name, tool.version)
            label = source + (f" for {where}/" if where else "")
            found = next((lang for lang in detected if lang.name == name), None)
            if found is not None:
                entry = replace(found, version=version or found.version, source=label,
                                at_least=False if version else found.at_least,
                                below="" if version else found.below)
            else:
                entry = ProjectLanguage(name, version, label)
            result.append(_with_toolchain(entry, tool))
            names.add(name)
        for lang in detected:
            if lang.name in names:
                continue
            tool = self.toolchain_for(scope_folder, lang.name)
            if tool is not None and lang.name == "python":
                lang = replace(lang, version=_short_version(lang.name, tool.version),
                               source=_tool_source(tool), at_least=False, below="")
            result.append(_with_toolchain(lang, tool))
            names.add(lang.name)
        for (where, name), tool in self.user_toolchains.items():
            if name not in names and where == scope_folder:
                version = _short_version(name, tool.version) if name == "python" else ""
                result.append(_with_toolchain(
                    ProjectLanguage(name, version, _tool_source(tool)), tool))
                names.add(name)
        return tuple(result)

    # ---- the project as a whole ----------------------------------------- #

    def languages(self, path=None) -> tuple[ProjectLanguage, ...]:
        """The languages at *path* (the project folder when None), primary
        first. Never raises."""
        return self.scope(self.cwd if path is None else path).languages

    def language(self, name: str, path=None) -> Optional[ProjectLanguage]:
        """The language *name* at *path* (the project folder when None)."""
        return next((lang for lang in self.languages(path) if lang.name == name), None)

    def file_language(self, path) -> Optional[ProjectLanguage]:
        """The language of the file *path* by its extension, as resolved where
        it sits; None when the extension is not a known source type or that
        language is not known there."""
        name = langdetect_extension(path)
        if name is None:
            return None
        langs = self.languages(path)
        if name == "c" and str(path).lower().endswith(".h"):
            return next((lang for lang in langs if lang.name in ("c", "cpp")), None)
        return next((lang for lang in langs if lang.name == name), None)

    def context_line(self) -> str:
        """The line the model is given: ``Project language: Python 3.14
        (pyproject.toml ...); also JavaScript (package.json). Write code this
        version accepts.`` (a language that only the source files show stands without
        a source), followed by the project's parts with languages of
        their own when there are any. "" when nothing is known."""
        langs = self.languages()
        line = ""
        if langs:
            parts = [f"{lang.label()} ({lang.source})" if lang.source and lang.files is None else lang.label()
                     for lang in langs]
            line = "Project language: " + parts[0]
            if len(parts) > 1:
                line += "; also " + ", ".join(parts[1:])
            line += "." + (" Write code this version accepts." if langs[0].version else "")
            places = {lang.name: lang.shown for lang in languages.KNOWN if lang.tests_in}
            tests = [f"{places[one.name]} in {next(e.tests_in for e in languages.KNOWN if e.name == one.name)}"
                     for one in langs if one.name in places]
            line += f"\nTests: {'; '.join(tests)}." if tests else ""
        parts_line = self.parts_line()
        return (line + ("\n" if line and parts_line else "") + parts_line)

    def parts(self) -> list[Scope]:
        """The project's parts with build files of their own (``frontend``,
        ``backend``) and the folders a user choice names, each with its
        languages; the project folder itself is not listed."""
        folders = set(find_subprojects(self.cwd))
        folders |= {f for f, *_ in self.settings.languages if f}
        folders |= {f for f, *_ in self.settings.config_languages if f}
        if self.restricted:
            from . import data_guard
            targets = data_guard.protected_targets()
            folders = {f for f in folders
                       if not data_guard.in_data_folder(self.cwd / f, targets=targets)}
        return [self.scope(self.cwd / f) for f in sorted(folders)]

    def parts_line(self) -> str:
        """``Project parts: frontend/ TypeScript (target ES2022, Node 22);
        backend/ Python 3.12.``, each part naming only the languages that
        differ from the project folder's; "" when no part differs."""
        top = self._top_keys()
        shown = []
        for sc in self.parts():
            own = [lang for lang in sc.languages if (lang.name, lang.version) not in top]
            if sc.folder and own:
                shown.append(f"{sc.folder}/ " + ", ".join(lang.label() for lang in own))
        if not shown:
            return ""
        return "Project parts: " + "; ".join(shown) + "."

    def file_note(self, path) -> str:
        """``[frontend/: TypeScript (target ES2022, Node 22)]`` for a file in a
        part of the project whose languages differ from the project folder's,
        naming only the ones that differ, once per part until
        :meth:`forget_notes`; "" otherwise."""
        sc = self.scope(path)
        if not sc.folder or not sc.languages or sc.folder in self._announced:
            return ""
        top = self._top_keys()
        own = [lang for lang in sc.languages if (lang.name, lang.version) not in top]
        if not own:
            return ""
        self._announced.add(sc.folder)
        return f"[{sc.folder}/: " + ", ".join(lang.label() for lang in own) + "]"

    def _top_keys(self) -> set:
        return {(lang.name, lang.version) for lang in self.languages()}

    def forget_notes(self) -> None:
        """Let every part's note be given again (after the context was compacted)."""
        self._announced.clear()

    # ---- checks ---------------------------------------------------------- #

    def python_judge(self, path=None) -> PythonJudge:
        """How a ``.py`` file at *path* (the project folder when None) is
        checked (see :class:`PythonJudge`)."""
        lang = self.language("python", path)
        user = self.toolchain_for(self.cwd if path is None else path, "python")
        if user is not None:
            if self.restricted and _version_tuple(user.version) != _OWN:
                return PythonJudge("fallback", None, user.version,
                                   "a restricted session cannot start a process")
            inproc = _version_tuple(user.version) == _OWN
            return PythonJudge("exact", None if inproc else user, user.version)
        if lang is None or not lang.version:
            return PythonJudge("supported", None, "")
        want = _version_tuple(lang.version)
        below = _version_tuple(lang.below) if lang.below else None

        def ok(v: tuple[int, int]) -> bool:
            if lang.at_least:
                return v >= want and (below is None or v < below)
            return v == want

        shown = lang.version + (" or newer" if lang.at_least else "")
        if want == _OWN:
            return PythonJudge("exact", None, shown)
        if not self.restricted:
            for tool in installed_pythons(exclude=self.cwd):
                if tool.minor() == want:
                    return PythonJudge("exact", tool, shown)
        if lang.at_least:
            if ok(_OWN):
                return PythonJudge("supported", None, shown)
            if not self.restricted:
                supported = sorted((t for t in installed_pythons(exclude=self.cwd)
                                    if ok(t.minor())),
                                   key=lambda t: t.minor())
                if supported:
                    return PythonJudge("supported", supported[0], shown)
        if self.restricted:
            return PythonJudge("fallback", None, shown,
                               "a restricted session cannot start a process")
        return PythonJudge("fallback", None, shown,
                           f"Python {lang.version}{' or newer' if lang.at_least else ''} "
                           "is not installed here")

    def tool(self, language: str, name: str, path=None) -> Optional[str]:
        """The executable *name* for *language* at *path*: next to the user's
        toolchain path when there is one (``gofmt`` beside ``go``), else on
        PATH outside the project (:func:`of_project`). None in a restricted session
        or when nothing is found."""
        if self.restricted:
            return None
        user = self.toolchain_for(self.cwd if path is None else path, language)
        if user is not None:
            folder = os.path.dirname(user.path)
            for candidate in (name, name + ".exe"):
                candidate_path = os.path.join(folder, candidate)
                if os.path.isfile(candidate_path):
                    return candidate_path
            if os.path.splitext(os.path.basename(user.path))[0].lower() == name:
                return user.path
        return find_tool(name, self.cwd, unasked=True)


def langdetect_root(folder: Path, top: Path) -> Optional[Path]:
    from .langdetect import manifest_root
    return manifest_root(folder, top)


def langdetect_extension(path) -> Optional[str]:
    from .langdetect import extension_language
    return extension_language(path)


def find_subprojects(cwd: Path) -> list[str]:
    from .langdetect import find_subprojects as _find
    return _find(cwd)


def _tool_source(tool: Toolchain) -> str:
    """Where a language's version came from when a toolchain path set it,
    without the path (the line is shown to the model)."""
    if tool.origin == "project [toolchains]":
        return "read from the project's [toolchains] toolchain"
    return "read from the toolchain the user set"


def for_child(ctx: LanguageContext, cwd: Path, restricted: bool) -> LanguageContext:
    """The context of a sub-agent of the session *ctx* working in *cwd*: the
    same settings and toolchains, its own folder and restriction."""
    return LanguageContext(cwd=near_path(cwd), settings=ctx.settings, trusted=ctx.trusted,
                           restricted=restricted or ctx.restricted,
                           user_toolchains=dict(ctx.user_toolchains))


def _with_toolchain(lang: ProjectLanguage, tool: Optional[Toolchain]) -> ProjectLanguage:
    """*lang* with the compiler or runtime *tool* named in ``toolchain``
    (``compiler g++ 13.2.0``); *lang* itself for Python, whose interpreter
    version is the language version, and when *tool* is None."""
    if tool is None or lang.name == "python":
        return lang
    kind = next((one.program_is for one in languages.KNOWN if one.name == lang.name), "compiler")
    program = Path(tool.path).stem or tool.language
    return replace(lang, toolchain=f"{kind} {program} {tool.version}".strip())


def _short_version(language: str, version: str) -> str:
    if language == "python":
        m = re.match(r"(\d+\.\d+)", version)
        return m.group(1) if m else version
    return version


def program_path(base: Path, path: str) -> str:
    """The program *path* names: ``~`` expanded, a relative one below *base*."""
    return os.path.abspath(os.path.join(base, os.path.expanduser(path)))


def _probe_entry(cwd: Path, folder: str, name: str, path: str, origin: str) -> Toolchain:
    full = program_path(cwd, path)
    return Toolchain(name, full, probe_version(name, full), origin)


def resolve_context(cwd: Path, settings: Optional[LanguageSettings] = None, *,
                    trusted: Optional[bool] = None,
                    restricted: bool = False,
                    announce: bool = False) -> LanguageContext:
    """The session's :class:`LanguageContext` for *cwd*.

    Every toolchain path the user gave is probed now; a path that cannot be
    used raises :class:`ToolchainError` (the session must not start with it).
    A ``[toolchains]`` path from the project config is looked at and probed only when
    the user said yes to that table (*trusted*, else ``hook_trust.own_allowed``);
    otherwise it is left out and a note says so. A relative one counts from the project
    folder that holds the config. A *restricted* session runs
    no toolchain program: a user path raises :class:`ToolchainError` and a
    ``[toolchains]`` path is left out with a note. A Python version the user
    typed that differs from what the interpreter reports is noted; the
    interpreter's wins. With
    *announce* (a session start the user watches) the installed Pythons are
    scanned now and a project Python version that is not installed is noted."""
    settings = settings or LanguageSettings()
    ctx = LanguageContext(cwd=near_path(cwd), settings=settings, restricted=restricted)
    user: dict[tuple[str, str], Toolchain] = {}
    if restricted and settings.toolchains:
        raise ToolchainError("a restricted session runs no program, so it cannot use "
                             "a toolchain path")
    for folder, name, path in settings.toolchains:
        try:
            user[(folder, name)] = _probe_entry(near_path(cwd), folder, name, path, "set by the user")
        except ToolchainError as e:
            where = f"{folder}/" if folder else ""
            raise ToolchainError(f"--toolchain {where}{name}: {e}") from None
    project_chains = [(f, n, p) for f, n, p in settings.config_toolchains if (f, n) not in user]
    if project_chains and restricted:
        names = ", ".join((f"{f}/" if f else "") + n for f, n, _ in project_chains)
        ctx.notes.append(
            f"The project's [toolchains] entry ({names}) in .localcoder/config.toml is "
            "not used: a restricted session runs no program.")
    elif project_chains:
        if trusted is None:
            from .hook_trust import TOOLCHAINS, own_allowed
            trusted = own_allowed(near_path(cwd), TOOLCHAINS)
        ctx.trusted = bool(trusted)
        if not trusted:
            names = ", ".join((f"{f}/" if f else "") + n for f, n, _ in project_chains)
            ctx.notes.append(
                f"The project's [toolchains] entry ({names}) in .localcoder/config.toml "
                "is ignored until you trust this project (localm coder --trust-hooks).")
        else:
            from .project_config import find_project_config
            config = find_project_config(near_path(cwd))
            base = config.resolve().parent.parent if config is not None else near_path(cwd)
            for folder, name, path in project_chains:
                try:
                    user[(folder, name)] = _probe_entry(base, folder, name, path,
                                                        "project [toolchains]")
                except ToolchainError as e:
                    raise ToolchainError(
                        f".localcoder/config.toml [toolchains] {name}: {e}") from None
    ctx.user_toolchains = user
    typed = {(f, n): v for f, n, v in settings.languages}
    for (folder, name), tool in user.items():
        want = typed.get((folder, name), "")
        if name == "python" and want and not tool.version.startswith(want):
            ctx.notes.append(
                f"--language {name}@{want} was given, but {tool.path} reports "
                f"{tool.version}; the coder uses {tool.version}, read from the binary.")
    if announce and not restricted:
        for sc in [Scope("", ctx.languages())] + ctx.parts():
            lang = next((lang for lang in sc.languages if lang.name == "python"), None)
            if lang is None or not lang.version or _own_fits(lang):
                continue
            judge = ctx.python_judge(ctx.cwd / sc.folder if sc.folder else None)
            if judge.kind == "fallback" and judge.reason:
                where = f" in {sc.folder}/" if sc.folder else ""
                ctx.notes.append(
                    f"{judge.reason}: .py files{where} are not checked against Python "
                    f"{judge.target}; the tree-sitter parser and localm's own Python "
                    f"{_OWN[0]}.{_OWN[1]} are used instead and only give notes.")
    return ctx


def _own_fits(lang: ProjectLanguage) -> bool:
    """True when localm's own Python is a version *lang* accepts, so a
    fallback judge (and its note) is impossible for it."""
    want = _version_tuple(lang.version)
    if want == _OWN:
        return True
    below = _version_tuple(lang.below) if lang.below else None
    return lang.at_least and _OWN >= want and (below is None or _OWN < below)


def with_restricted(ctx: LanguageContext, restricted: bool) -> LanguageContext:
    """*ctx* for a session with the given restriction (a sub-agent)."""
    return ctx if ctx.restricted == restricted else replace(ctx, restricted=restricted)


# --------------------------------------------------------------------------- #
#  The context of the tool call running in this thread                          #
# --------------------------------------------------------------------------- #

_ACTIVE: contextvars.ContextVar[Optional[LanguageContext]] = contextvars.ContextVar(
    "coder_language_context", default=None)


def active_context() -> Optional[LanguageContext]:
    """The :class:`LanguageContext` of the tool call running in this thread, or
    None outside a session."""
    return _ACTIVE.get()


@contextlib.contextmanager
def using_context(ctx: Optional[LanguageContext]) -> Iterator[None]:
    """Make *ctx* the active context for the duration of the block."""
    token = _ACTIVE.set(ctx)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def project_venv_python_version(cwd: Path) -> str:
    """The Python version of the project's virtual environment from its
    ``pyvenv.cfg`` ("" when none); the environment is never run."""
    from .langdetect import _venv_version
    return _venv_version(near_path(cwd))[0]


__all__ = [
    "LanguageContext", "LanguageSettings", "PROJECT_VENV_NAMES", "PythonJudge",
    "Toolchain", "ToolchainError", "active_context", "find_tool", "for_child", "installed_pythons",
    "parse_toolchain_spec", "probe_version", "resolve_context", "settings_from_config",
    "settings_from_values", "toolchains_home", "using_context", "with_restricted",
]


# --------------------------------------------------------------------------- #
#  Session start                                                                #
# --------------------------------------------------------------------------- #

def session_context(cwd: Path, languages=(), toolchains=None, *,
                    restricted: bool = False,
                    trusted: Optional[bool] = None) -> LanguageContext:
    """The :class:`LanguageContext` a session starts with: the user's
    *languages* and *toolchains* (as :func:`settings_from_values` takes them)
    over the project config's ``language`` and ``[toolchains]``, resolved with
    the installed Pythons scanned (``announce``).

    Raises ``ValueError`` for a malformed value (the message names it) and
    :class:`ToolchainError` for a toolchain path that cannot be used; the
    session must not start with either. Raises
    ``project_config.ProjectConfigUnreadable`` when the config exists but cannot
    be read."""
    from .project_config import load_project_config
    user = settings_from_values(languages, toolchains)
    cfg_langs, cfg_chains = settings_from_config(load_project_config(near_path(cwd)))
    settings = replace(user, config_languages=cfg_langs, config_toolchains=cfg_chains)
    return resolve_context(near_path(cwd), settings, trusted=trusted, restricted=restricted,
                           announce=True)


# --------------------------------------------------------------------------- #
#  Installing a missing Python                                                  #
# --------------------------------------------------------------------------- #

INSTALL_TIMEOUT_S = 600.0
_PYTHON_DOWNLOAD_URL = "https://github.com/astral-sh/python-build-standalone/releases/"


def missing_python(ctx: LanguageContext) -> Optional[str]:
    """The project's Python version (``3.11``) when no interpreter of it is
    installed and uv could install it, else None."""
    if ctx.restricted or ctx.toolchain_for("", "python") is not None:
        return None
    lang = ctx.language("python")
    if lang is None or not re.fullmatch(r"\d+\.\d+", lang.version or ""):
        return None
    judge = ctx.python_judge()
    if judge.kind != "fallback" or not judge.reason.endswith("is not installed here"):
        return None
    return lang.version


def python_install_refusal() -> Optional[str]:
    """Why localm may not download a Python now (the network policy), or None
    when it may. A user-started download, like a model pull."""
    from localm.netpolicy import NetworkPolicyError, check_url
    try:
        check_url(_PYTHON_DOWNLOAD_URL, allow_when_off=True)
    except NetworkPolicyError as e:
        return f"downloads are not allowed by the network setting ({e})"
    return None


_install_lock = threading.Lock()


def install_python(version: str) -> Toolchain:
    """Install CPython *version* (``3.11``) with uv into
    ``<localm home>/toolchains/python`` and return it. Only call after the user
    agreed. uv runs in that folder with ``--no-config`` (no project or user uv
    configuration is read), ``--no-bin``, ``--no-registry`` and its cache in
    ``<localm home>/toolchains/uv-cache``, so nothing is written outside
    ``<localm home>/toolchains``. One install runs at a time; a second call waits.
    After a successful install every cached scan (:func:`installed_pythons`, for
    every project folder) is dropped, so each project sees the new interpreter.
    Raises :class:`ToolchainError` with the reason (network policy, no uv,
    uv's own error)."""
    if not re.fullmatch(r"\d+\.\d+", version):
        raise ToolchainError(f"not a Python version: {version!r}")
    refusal = python_install_refusal()
    if refusal:
        raise ToolchainError(f"Python {version} was not installed: {refusal}")
    from localm import selfcmd, uv_tool
    uv = uv_tool.own_uv(uv_tool.install_root())
    if not uv:
        raise ToolchainError(f"Python {version} was not installed: uv was not found "
                             f"({uv_tool.describe_search(uv_tool.install_root())})")
    base = toolchains_home()
    if base is None:
        raise ToolchainError("Python was not installed: localm's home folder is unknown")
    target = base / "python"
    target.mkdir(parents=True, exist_ok=True)
    env = selfcmd.uv_certificates(user_command_env())
    env["UV_PYTHON_INSTALL_DIR"] = str(target)
    env.pop("UV_PYTHON_DOWNLOADS", None)
    from localm.debuglog import logger
    argv = [uv, "python", "install", "--no-config", "--no-bin", "--no-registry",
            "--cache-dir", str(base / "uv-cache"), "--install-dir", str(target), version]
    try:
        with _install_lock:
            done = subprocess.run(argv, stdin=subprocess.DEVNULL, cwd=str(target),
                                  capture_output=True, timeout=INSTALL_TIMEOUT_S, env=env,
                                  creationflags=_NO_WINDOW, check=False)
    except subprocess.TimeoutExpired:
        raise ToolchainError(f"Python {version} was not installed: uv did not finish "
                             f"within {INSTALL_TIMEOUT_S:g}s") from None
    except OSError as e:
        raise ToolchainError(f"Python {version} was not installed: uv could not be "
                             f"run ({e})") from None
    out = ((done.stdout or b"") + (done.stderr or b"")).decode("utf-8", "replace")
    logger.debug("uv python install %s (exit %s):\n%s", version, done.returncode, out)
    if done.returncode != 0:
        last = next((ln.strip() for ln in reversed(out.splitlines()) if ln.strip()),
                    f"exit {done.returncode}")
        raise ToolchainError(f"Python {version} was not installed: {last}")
    with _list_lock:
        _python_lists.clear()
    for found, path in _home_pythons():
        if _version_tuple(found) == _version_tuple(version):
            return Toolchain("python", path, found, "localm home")
    raise ToolchainError(f"uv reported Python {version} installed, but no interpreter "
                         f"of that version was found in {target}")
