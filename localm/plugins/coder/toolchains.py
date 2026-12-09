# SPDX-License-Identifier: AGPL-3.0-or-later
"""The interpreters and compilers the coder uses to check a project's code,
and the session's language settings.

Toolchains come from the machine: the Windows ``py`` launcher, PATH, the
interpreters uv manages, and localm's own ``<home>/toolchains`` folder. An
executable inside the project folder is never picked up by a search, because a
cloned repository can plant one. A path the user gives (``--toolchain``, the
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
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Optional

from .langdetect import (DISPLAY_NAMES, PROJECT_VENV_NAMES, ProjectLanguage,
                         canonical_name, detect_languages, parse_language_spec)

PROBE_TIMEOUT_S = 10.0
LIST_TTL_S = 600.0

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The executable each language's toolchain path is expected to be, and the
# pattern its version output must match.
_PROBES: dict[str, tuple[tuple[str, ...], str]] = {
    "python": (("--version",), r"Python\s+(\d+\.\d+(?:\.\d+)?)"),
    "java": (("-version",), r"(?:javac|version)\s+\"?(\d+(?:\.\d+)*)"),
    "kotlin": (("-version",), r"(?:kotlinc-jvm|Kotlin)\D*(\d+\.\d+(?:\.\d+)?)"),
    "c": (("--version",), r"(?:gcc|clang|cc|GCC)[^\n]*?(\d+\.\d+(?:\.\d+)?)"),
    "cpp": (("--version",), r"(?:g\+\+|clang|c\+\+|GCC)[^\n]*?(\d+\.\d+(?:\.\d+)?)"),
    "csharp": (("--version",), r"^(\d+\.\d+\.\d+)"),
    "fsharp": (("--version",), r"^(\d+\.\d+\.\d+)"),
    "javascript": (("--version",), r"^v(\d+\.\d+\.\d+)"),
    "typescript": (("--version",), r"^v(\d+\.\d+\.\d+)"),
    "go": (("version",), r"go version go(\d+\.\d+(?:\.\d+)?)"),
    "rust": (("--version",), r"^(?:rustc|rustfmt|cargo)\s+(\d+\.\d+\.\d+)"),
}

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


def _run(argv: list[str], timeout: float = PROBE_TIMEOUT_S) -> tuple[int, str]:
    """``(exit code, stdout + stderr)`` of *argv*, run without a console window
    from the executable's own folder. Raises OSError or
    ``subprocess.TimeoutExpired``."""
    cwd = os.path.dirname(argv[0]) or None
    done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,
                          timeout=timeout, creationflags=_NO_WINDOW, cwd=cwd,
                          check=False)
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


def _store_alias(path: str) -> bool:
    """True for the Windows Store's ``python.exe`` alias, which opens the
    Store instead of running Python."""
    return "windowsapps" in path.lower().replace("/", "\\").split("\\")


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
_python_list: tuple[float, tuple[Toolchain, ...]] = (0.0, ())


def toolchains_home() -> Optional[Path]:
    """``<localm home>/toolchains``, or None when the home cannot be resolved."""
    try:
        from localm.config import home_dir
        return Path(home_dir()) / "toolchains"
    except Exception:                                          # noqa: BLE001
        return None


def _py_launcher() -> list[tuple[str, str]]:
    """``(version, path)`` pairs the Windows ``py`` launcher lists."""
    if sys.platform != "win32":
        return []
    exe = shutil.which("py")
    if not exe:
        return []
    try:
        _code, out = _run([exe, "-0p"])
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in out.splitlines():
        m = re.match(r"\s*-V:(\S+)\s+\*?\s*(.+?)\s*$", line)
        if not m:
            continue
        vm = re.search(r"(\d+\.\d+(?:\.\d+)?)(t?)$", m.group(1))
        if vm and not vm.group(2):
            found.append((vm.group(1), m.group(2)))
    return found


def _uv_pythons() -> list[tuple[str, str]]:
    """``(version, path)`` pairs uv lists as installed, via localm's own uv lookup."""
    try:
        from localm import uv_tool
        uv = uv_tool.find_uv(uv_tool.install_root())
    except Exception:                                          # noqa: BLE001
        uv = None
    if not uv:
        return []
    try:
        _code, out = _run([uv, "python", "list", "--only-installed",
                           "--output-format", "json"], timeout=PROBE_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return []
    start = out.find("[")
    try:
        entries = json.loads(out[start:out.rfind("]") + 1]) if start >= 0 else []
    except ValueError:
        return []
    found = []
    for e in entries if isinstance(entries, list) else []:
        if (isinstance(e, dict) and e.get("implementation") == "cpython"
                and e.get("variant", "default") == "default"
                and isinstance(e.get("path"), str) and isinstance(e.get("version"), str)):
            found.append((e["version"], e["path"]))
    return found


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
        except ToolchainError:
            continue
    return found


def _path_pythons() -> list[tuple[str, str]]:
    names = ["python3", "python"] + [f"python3.{n}" for n in range(6, 21)]
    if sys.platform != "win32":
        names.append("python2")
    found, seen = [], set()
    for name in names:
        exe = shutil.which(name)
        if not exe or _store_alias(exe) or os.path.normcase(exe) in seen:
            continue
        seen.add(os.path.normcase(exe))
        try:
            found.append((probe_version("python", exe), exe))
        except ToolchainError:
            continue
    return found


def installed_pythons(refresh: bool = False) -> tuple[Toolchain, ...]:
    """Every CPython found on the machine, newest first: the py launcher, uv,
    localm's toolchains folder and PATH. Cached for ``LIST_TTL_S`` seconds;
    *refresh* forces a new scan. Never raises."""
    global _python_list
    with _list_lock:
        stamp, cached = _python_list
        if not refresh and cached and time.monotonic() - stamp < LIST_TTL_S:
            return cached
        found: dict[str, Toolchain] = {}
        for origin, pairs in (("localm home", _home_pythons()), ("py launcher", _py_launcher()),
                              ("uv", _uv_pythons()), ("PATH", _path_pythons())):
            for version, path in pairs:
                if not os.path.isfile(path) or _store_alias(path):
                    continue
                key = os.path.normcase(os.path.dirname(os.path.realpath(path)))
                found.setdefault(key, Toolchain("python", path, version, origin))
        result = tuple(sorted(found.values(), key=lambda t: t.minor(), reverse=True))
        _python_list = (time.monotonic(), result)
        return result


def find_tool(name: str, cwd: Optional[Path] = None) -> Optional[str]:
    """The absolute path of *name* on PATH, or None. An executable inside
    *cwd* is never returned."""
    exe = shutil.which(name)
    if not exe or _inside(exe, cwd) or _store_alias(exe):
        return None
    return os.path.abspath(exe)


# --------------------------------------------------------------------------- #
#  Session settings                                                             #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LanguageSettings:
    """What the user chose for a session.

    ``languages``: ``(name, version)`` pairs from ``--language``, the GUI or
    MCP (version "" for none). ``toolchains``: ``(name, path)`` pairs from
    ``--toolchain``, the GUI or MCP. ``config_languages`` and
    ``config_toolchains`` are the same from ``.localcoder/config.toml``; the
    command line wins over the config for the same language."""
    languages: tuple = ()
    toolchains: tuple = ()
    config_languages: tuple = ()
    config_toolchains: tuple = ()

    @property
    def empty(self) -> bool:
        return not (self.languages or self.toolchains or self.config_languages
                    or self.config_toolchains)


def parse_toolchain_spec(spec: str) -> tuple[str, str]:
    """``(language, path)`` from ``language=path``. Raises ``ValueError``."""
    name, sep, path = (spec or "").partition("=")
    canon = canonical_name(name) if sep else None
    if canon is None or not path.strip():
        raise ValueError(f"--toolchain takes language=path (for example "
                         f"python=/usr/bin/python3.13), got {spec!r}")
    return canon, path.strip()


def settings_from_values(languages=(), toolchains=None) -> LanguageSettings:
    """:class:`LanguageSettings` from user values: *languages* a string
    (``"python@3.13"``, comma separated for several, ``"auto"`` or "" for
    none) or a list of such strings; *toolchains* a ``{language: path}`` dict
    or ``language=path`` strings. Raises ``ValueError`` with a message for the
    user."""
    if isinstance(languages, str):
        languages = [part for part in languages.split(",")]
    pairs = []
    for spec in languages or ():
        spec = str(spec).strip()
        if spec and spec.lower() != "auto":
            pairs.append(parse_language_spec(spec))
    chains = []
    if isinstance(toolchains, dict):
        for name, path in toolchains.items():
            if path:
                chains.append(parse_toolchain_spec(f"{name}={path}"))
    else:
        for spec in toolchains or ():
            if str(spec).strip():
                chains.append(parse_toolchain_spec(str(spec)))
    return LanguageSettings(languages=tuple(pairs), toolchains=tuple(chains))


def settings_from_config(cfg: dict) -> tuple[tuple, tuple]:
    """``(languages, toolchains)`` pairs from a project config dict's
    ``language`` (string or list) and ``[toolchains]`` keys. Raises
    ``ValueError`` naming the bad entry."""
    raw = cfg.get("language")
    if raw is None:
        langs = ()
    elif isinstance(raw, (str, list)):
        langs = settings_from_values(raw).languages
    else:
        raise ValueError("language must be a string such as \"python@3.13\" or a list of them")
    table = cfg.get("toolchains")
    chains: tuple = ()
    if table is not None:
        if not isinstance(table, dict) or not all(isinstance(v, str) for v in table.values()):
            raise ValueError("[toolchains] must map a language to a path, such as "
                             "python = \"/usr/bin/python3.13\"")
        chains = settings_from_values((), table).toolchains
    return langs, chains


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


_OWN = (sys.version_info[0], sys.version_info[1])


@dataclass
class LanguageContext:
    """A session's languages and toolchains, re-resolved when the project's
    files change. Build with :func:`resolve_context`."""
    cwd: Path
    settings: LanguageSettings = field(default_factory=LanguageSettings)
    trusted: bool = False
    restricted: bool = False
    user_toolchains: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    _detected_key: tuple = ()
    _languages: tuple = ()

    def languages(self) -> tuple[ProjectLanguage, ...]:
        """The project's languages, primary first: the user's choices, then the
        detected ones. Never raises."""
        detected = detect_languages(self.cwd)
        if detected is self._detected_key and self._languages:
            return self._languages
        chosen = list(self.settings.languages)
        chosen += [p for p in self.settings.config_languages
                   if p[0] not in {n for n, _ in chosen}]
        result: list[ProjectLanguage] = []
        for name, version in chosen:
            tool = self.user_toolchains.get(name)
            if tool is not None and not version:
                version = _short_version(name, tool.version)
            result.append(ProjectLanguage(name, version, "set by the user"))
        names = {lang.name for lang in result}
        for lang in detected:
            if lang.name in names:
                continue
            tool = self.user_toolchains.get(lang.name)
            if tool is not None:
                lang = ProjectLanguage(lang.name, _short_version(lang.name, tool.version),
                                       _tool_source(tool))
            result.append(lang)
            names.add(lang.name)
        for name, tool in self.user_toolchains.items():
            if name not in names:
                result.append(ProjectLanguage(name, _short_version(name, tool.version),
                                              _tool_source(tool)))
        self._detected_key, self._languages = detected, tuple(result)
        return self._languages

    def language(self, name: str) -> Optional[ProjectLanguage]:
        return next((lang for lang in self.languages() if lang.name == name), None)

    def context_line(self) -> str:
        """The line the model is given: ``Project language: Python 3.14
        (pyproject.toml ...); also JavaScript (package.json). Write code this
        version accepts.`` "" when no language is known."""
        langs = self.languages()
        if not langs:
            return ""
        parts = [f"{lang.label()} ({lang.source})" if lang.source else lang.label()
                 for lang in langs]
        tail = " Write code this version accepts." if langs[0].version else ""
        line = "Project language: " + parts[0]
        if len(parts) > 1:
            line += "; also " + ", ".join(parts[1:])
        return line + "." + tail

    def python_judge(self) -> PythonJudge:
        """How ``.py`` files of this project are checked (see :class:`PythonJudge`)."""
        lang = self.language("python")
        user = self.user_toolchains.get("python")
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
            for tool in installed_pythons():
                if tool.minor() == want and not _inside(tool.path, self.cwd):
                    return PythonJudge("exact", tool, shown)
        if lang.at_least:
            if ok(_OWN):
                return PythonJudge("supported", None, shown)
            if not self.restricted:
                supported = sorted((t for t in installed_pythons()
                                    if ok(t.minor()) and not _inside(t.path, self.cwd)),
                                   key=lambda t: t.minor())
                if supported:
                    return PythonJudge("supported", supported[0], shown)
        if self.restricted:
            return PythonJudge("fallback", None, shown,
                               "a restricted session cannot start a process")
        return PythonJudge("fallback", None, shown,
                           f"Python {lang.version}{' or newer' if lang.at_least else ''} "
                           "is not installed here")

    def tool(self, language: str, name: str) -> Optional[str]:
        """The executable *name* for *language*: next to the user's toolchain
        path when there is one (``gofmt`` beside ``go``), else on PATH outside
        the project. None when a restricted session or nothing is found."""
        if self.restricted:
            return None
        user = self.user_toolchains.get(language)
        if user is not None:
            folder = os.path.dirname(user.path)
            for candidate in (name, name + ".exe"):
                path = os.path.join(folder, candidate)
                if os.path.isfile(path):
                    return path
            if os.path.splitext(os.path.basename(user.path))[0].lower() == name:
                return user.path
        return find_tool(name, self.cwd)


def _tool_source(tool: Toolchain) -> str:
    """Where a language's version came from when a toolchain path set it,
    without the path (the line is shown to the model)."""
    if tool.origin == "project [toolchains]":
        return "read from the project's [toolchains] toolchain"
    return "read from the toolchain the user set"


def for_child(ctx: LanguageContext, cwd: Path, restricted: bool) -> LanguageContext:
    """The context of a sub-agent of the session *ctx* working in *cwd*: the
    same settings and toolchains, its own folder and restriction."""
    return LanguageContext(cwd=Path(cwd), settings=ctx.settings, trusted=ctx.trusted,
                           restricted=restricted or ctx.restricted,
                           user_toolchains=dict(ctx.user_toolchains))


def _short_version(language: str, version: str) -> str:
    if language == "python":
        m = re.match(r"(\d+\.\d+)", version)
        return m.group(1) if m else version
    return version


def resolve_context(cwd: Path, settings: Optional[LanguageSettings] = None, *,
                    trusted: Optional[bool] = None,
                    restricted: bool = False,
                    announce: bool = False) -> LanguageContext:
    """The session's :class:`LanguageContext` for *cwd*.

    Every toolchain path the user gave is probed now; a path that cannot be
    used raises :class:`ToolchainError` (the session must not start with it).
    A ``[toolchains]`` path from the project config is probed only when the
    project is trusted (*trusted*, else ``hook_trust.project_trusted``);
    otherwise it is left out and a note says so. A version the user typed that
    differs from what the binary reports is noted; the binary's wins. With
    *announce* (a session start the user watches) the installed Pythons are
    scanned now and a project Python version that is not installed is noted."""
    settings = settings or LanguageSettings()
    ctx = LanguageContext(cwd=Path(cwd), settings=settings, restricted=restricted)
    user: dict[str, Toolchain] = {}
    for name, path in settings.toolchains:
        user[name] = Toolchain(name, os.path.abspath(os.path.expanduser(path)),
                               probe_version(name, path), "set by the user")
    project_chains = [(n, p) for n, p in settings.config_toolchains if n not in user]
    if project_chains:
        if trusted is None:
            from .hook_trust import project_trusted
            trusted = project_trusted(Path(cwd))
        ctx.trusted = bool(trusted)
        if not trusted:
            names = ", ".join(n for n, _ in project_chains)
            ctx.notes.append(
                f"The project's [toolchains] entry ({names}) in .localcoder/config.toml "
                "is ignored until you trust this project (localm coder --trust-hooks).")
        else:
            for name, path in project_chains:
                full = path if os.path.isabs(path) else str(Path(cwd) / path)
                try:
                    user[name] = Toolchain(name, os.path.abspath(full),
                                           probe_version(name, full), "project [toolchains]")
                except ToolchainError as e:
                    raise ToolchainError(f".localcoder/config.toml [toolchains] {name}: {e}") from None
    ctx.user_toolchains = user
    typed = dict(settings.languages)
    for name, tool in user.items():
        want = typed.get(name, "")
        if want and not tool.version.startswith(want):
            ctx.notes.append(
                f"--language {name}@{want} was given, but {tool.path} reports "
                f"{tool.version}; the coder uses {tool.version}, read from the binary.")
    judge_lang = ctx.language("python") if announce else None
    if judge_lang is not None and judge_lang.version and not restricted:
        judge = ctx.python_judge()
        if judge.kind == "fallback" and judge.reason:
            ctx.notes.append(
                f"{judge.reason}: .py files are not checked against Python "
                f"{judge.target}; the tree-sitter parser and localm's own Python "
                f"{_OWN[0]}.{_OWN[1]} are used instead and only give notes.")
    return ctx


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
    return _venv_version(Path(cwd))[0]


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
    cfg_langs, cfg_chains = settings_from_config(load_project_config(Path(cwd)))
    settings = replace(user, config_languages=cfg_langs, config_toolchains=cfg_chains)
    return resolve_context(Path(cwd), settings, trusted=trusted, restricted=restricted,
                           announce=True)


# --------------------------------------------------------------------------- #
#  Installing a missing Python                                                  #
# --------------------------------------------------------------------------- #

INSTALL_TIMEOUT_S = 600.0
_PYTHON_DOWNLOAD_URL = "https://github.com/astral-sh/python-build-standalone/releases/"


def missing_python(ctx: LanguageContext) -> Optional[str]:
    """The project's Python version (``3.11``) when no interpreter of it is
    installed and uv could install it, else None."""
    if ctx.restricted or "python" in ctx.user_toolchains:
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


def install_python(version: str) -> Toolchain:
    """Install CPython *version* (``3.11``) with uv into
    ``<localm home>/toolchains/python`` and return it. Only call after the user
    agreed. Raises :class:`ToolchainError` with the reason (network policy, no
    uv, uv's own error)."""
    if not re.fullmatch(r"\d+\.\d+", version):
        raise ToolchainError(f"not a Python version: {version!r}")
    refusal = python_install_refusal()
    if refusal:
        raise ToolchainError(f"Python {version} was not installed: {refusal}")
    from localm import uv_tool
    uv = uv_tool.find_uv(uv_tool.install_root())
    if not uv:
        raise ToolchainError(f"Python {version} was not installed: uv was not found "
                             f"({uv_tool.describe_search(uv_tool.install_root())})")
    base = toolchains_home()
    if base is None:
        raise ToolchainError("Python was not installed: localm's home folder is unknown")
    target = base / "python"
    target.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["UV_PYTHON_INSTALL_DIR"] = str(target)
    env.pop("UV_PYTHON_DOWNLOADS", None)
    from localm.debuglog import logger
    try:
        done = subprocess.run([uv, "python", "install", version], stdin=subprocess.DEVNULL,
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
    for tool in installed_pythons(refresh=True):
        if tool.minor() == _version_tuple(version):
            return tool
    raise ToolchainError(f"uv reported Python {version} installed, but no interpreter "
                         f"of that version was found in {target}")
