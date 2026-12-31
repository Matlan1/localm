# SPDX-License-Identifier: AGPL-3.0-or-later
"""A plugin's own Python packages, in a folder of their own.

A plugin whose manifest has an ``[environment]`` table needs package versions that must
not replace LocaLM's: its hash-locked requirements file is installed into
``<data dir>/envs/<plugin>/<key>`` (``uv pip install --target``), and the plugin's worker
process puts that folder first on ``sys.path``. Nothing outside that folder changes, and
an update of LocaLM leaves it alone. A folder is usable while its ``abi`` number (what the
plugin's code needs from it), system and Python version match, so a changed requirements file
does not disable a working install; installing again builds the newer one and removes the old
ones of the same system.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from localm import config, pyinstall, uv_tool
from localm.plugins import deps

STAMP = "localm-env.json"
_STAGING = ".staging"
_CACHE = ".cache"
#: The longest path a Windows program opens unless long paths are switched on.
_WINDOWS_PATH_MAX = 259
#: How long the last rename is tried again on Windows while another program holds a file.
_RENAME_SECONDS = 20.0


@dataclass(frozen=True)
class EnvSpec:
    """The ``[environment]`` table of a plugin manifest. ``requirements`` is the
    hash-locked file beside it; ``download_bytes`` and ``disk_bytes`` are what installing
    it fetches and occupies, ``longest_path`` the characters of the longest path below the
    folder that a program opens (0: not stated). ``system`` is ``sys.platform`` when the values come from the table
    for this system."""
    requirements: str
    abi: int
    download_bytes: int
    disk_bytes: int
    platform: str = "linux"
    machine: str = "x64"
    python: str = "3.12"
    finish: str = ""
    download_name: str = ""
    longest_path: int = 0
    system: str = ""


def parse(table, manifest) -> Optional[EnvSpec]:
    """The :class:`EnvSpec` of a manifest's ``[environment]`` table for this system, None without
    one. A table in it named like ``sys.platform`` (``[environment.win32]``) replaces its values
    there. Raises ValueError naming *manifest* for a table that is not whole."""
    if table is None:
        return None
    if not isinstance(table, dict):
        raise ValueError(f"{manifest}: [environment] must be a table")
    here, system = table.get(sys.platform), ""
    if here is not None:
        if not isinstance(here, dict):
            raise ValueError(f"{manifest}: [environment.{sys.platform}] must be a table")
        table, system = {**table, **here, "platform": sys.platform}, sys.platform
    names = {"requirements": str, "abi": int, "download_bytes": int, "disk_bytes": int}
    for key, kind in names.items():
        if not isinstance(table.get(key), kind):
            raise ValueError(f"{manifest}: [environment] needs {key}")
    for key in ("requirements", "finish"):
        value = table.get(key, "")
        if value and (not isinstance(value, str) or Path(value).name != value):
            raise ValueError(f"{manifest}: [environment] {key} must be a file name in the plugin's folder")
    return EnvSpec(table["requirements"], table["abi"], table["download_bytes"], table["disk_bytes"],
                   platform=str(table.get("platform", "linux")), machine=str(table.get("machine", "x64")),
                   python=str(table.get("python", "3.12")), finish=str(table.get("finish", "")),
                   download_name=str(table.get("download_name", "")),
                   longest_path=int(table.get("longest_path", 0)), system=system)


def supported(spec: EnvSpec) -> bool:
    """Whether *spec* names this system, processor and Python."""
    from localm.hwdetect import machine_arch
    return (sys.platform.startswith(spec.platform) and machine_arch() == spec.machine
            and _python_tag() == spec.python)


def load_module(path: Path):
    """The module file *path*: its ``finish(folder, say)`` and, where it has one, ``refusal(root)``."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"_localm_env_{path.parent.name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gigabytes(size: int) -> str:
    """*size* bytes as ``4.7 GB``."""
    return f"{size / 1e9:.1f} GB"


def env_root(name: str) -> Path:
    """The folder holding the environments of plugin *name*."""
    return config.home_dir() / "envs" / name


def _python_tag() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _digest(requirements: Path) -> str:
    return hashlib.sha256(requirements.read_bytes()).hexdigest()


def _key(spec: EnvSpec, digest: str) -> str:
    if spec.system:
        return f"{spec.system}-{spec.abi}-{_python_tag()}-{digest[:8]}"
    return f"abi{spec.abi}-py{_python_tag()}-{digest[:12]}"


def _stamp(folder: Path) -> dict:
    try:
        stamp = json.loads((folder / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return stamp if isinstance(stamp, dict) else {}


def usable(name: str, spec: EnvSpec, requirements: Optional[Path] = None) -> Optional[Path]:
    """The environment folder of plugin *name* its code can run on: one whose stamp names
    *spec*'s abi and ``system`` and this Python, the one built from *requirements* first. None when
    there is none. Reads stamps only."""
    root = env_root(name)
    try:
        folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:
        return None
    fits = [p for p in folders if not p.name.endswith(_STAGING)
            and _stamp(p).get("abi") == spec.abi and _stamp(p).get("python") == _python_tag()
            and _stamp(p).get("system", "") == spec.system]
    if not fits:
        return None
    if requirements is not None and requirements.is_file():
        current = root / _key(spec, _digest(requirements))
        if current in fits:
            return current
    return fits[-1]


def current(name: str, spec: EnvSpec, requirements: Path) -> bool:
    """Whether the environment built from *requirements* as it is now is installed."""
    folder = usable(name, spec, requirements)
    return (folder is not None and requirements.is_file()
            and _stamp(folder).get("requirements") == _digest(requirements))


def busy(name: str) -> bool:
    """Whether an install of plugin *name*'s environment is running, in this process
    or another."""
    from filelock import FileLock, Timeout
    if not env_root(name).is_dir():
        return False
    try:
        with FileLock(str(env_root(name) / ".lock"), timeout=0):
            return False
    except Timeout:
        return True


def _can_link(root: Path) -> bool:
    """Whether two files under *root* can share their content (a hard link)."""
    first, second = root / ".link-a", root / ".link-b"
    try:
        first.write_bytes(b"")
        os.link(first, second)
        return True
    except OSError:
        return False
    finally:
        first.unlink(missing_ok=True)
        second.unlink(missing_ok=True)


def room_refusal(spec: EnvSpec, root: Path) -> str:
    """The sentence refusing an install for lack of disk space at *root*, or "". An
    install needs ``disk_bytes``, and as much again where the download cannot share its
    files with the installed folder."""
    root.mkdir(parents=True, exist_ok=True)
    need = spec.disk_bytes + (0 if _can_link(root) else spec.disk_bytes)
    free = shutil.disk_usage(root).free
    if free >= need:
        return ""
    return (f"The disk of localm's data folder needs {gigabytes(need)} of free space and has "
            f"{gigabytes(free)}. Nothing was downloaded.")


def _long_paths() -> bool:
    """Whether this process opens paths over 259 characters. True off Windows."""
    if sys.platform != "win32":
        return True
    import ctypes
    try:
        return bool(ctypes.windll.ntdll.RtlAreLongPathsEnabled())
    except (AttributeError, OSError):
        return False


def path_refusal(spec: EnvSpec, folder: Path) -> str:
    """The sentence refusing an install into *folder* because Windows could not open its longest
    path there, or ""."""
    if not spec.longest_path or len(str(folder)) + 1 + spec.longest_path <= _WINDOWS_PATH_MAX or _long_paths():
        return ""
    return f"The path of LocaLM's data folder is too long for the files of this download on this Windows: {config.home_dir()}"


def _delete(folder: Path) -> None:
    """Delete *folder* with everything in it, on Windows files deeper than 260 characters too.
    What cannot be deleted stays."""
    from localm.media.source_archive import long_path
    shutil.rmtree(long_path(folder), ignore_errors=True)


def _put_in_place(staging: Path, target: Path) -> None:
    """Rename *staging* to *target*. On Windows a rename that is refused is tried again for
    ``_RENAME_SECONDS``: another program can still hold one of the new files."""
    end = time.monotonic() + _RENAME_SECONDS
    while True:
        try:
            staging.rename(target)
            return
        except PermissionError:
            if sys.platform != "win32" or time.monotonic() >= end:
                raise
            time.sleep(0.5)


def install(name: str, spec: EnvSpec, requirements: Path, *,
            finish: Optional[Callable[[Path, Callable[[str], None]], None]] = None,
            refusal: Optional[Callable[[Path], str]] = None,
            on_progress: deps.ProgressCb = None) -> deps.InstallResult:
    """Build the environment of plugin *name* from *requirements* and drop the older ones of
    this system.
    *finish* (the folder, a line sink) adapts and checks the built folder before it is put
    in place; what it raises fails the install. *refusal* (the folder of the environments)
    gives a sentence that refuses the install before the download, or "". A failed install leaves the environments
    that were there. One install per plugin runs at a time."""
    from filelock import FileLock, Timeout

    def say(line: str) -> None:
        deps._emit(on_progress, line)

    def failed(message: str, log: str = "") -> deps.InstallResult:
        say(message)
        return deps.InstallResult(ok=False, failed=[name], error=message, log=log)

    if current(name, spec, requirements):
        say("Already installed.")
        return deps.InstallResult(ok=True, skipped=[name])
    root = env_root(name)
    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(root / ".lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        say("Waiting for another install to finish...")
        lock.acquire()
    with lock:
        lock.release()
        if current(name, spec, requirements):
            return deps.InstallResult(ok=True, skipped=[name])
        install_root = uv_tool.install_root()
        uv = uv_tool.own_uv(install_root)
        if not uv:
            return failed(deps.NO_INSTALLER)
        digest = _digest(requirements)
        target = root / _key(spec, digest)
        staging = root / (target.name + _STAGING)
        cache = root / _CACHE
        _delete(staging)
        _delete(cache)
        refused = path_refusal(spec, staging) or (refusal(root) if refusal else "") or room_refusal(spec, root)
        if refused:
            return failed(refused)
        say(f"Downloading {gigabytes(spec.download_bytes)} and installing "
            f"{gigabytes(spec.disk_bytes)} into {root}...")
        env = config.contained_pip_env()
        env["UV_CACHE_DIR"] = str(cache)
        command = [uv, "pip", "install", "--link-mode=hardlink", "--python", sys.executable,
                   "--target", str(staging), "--require-hashes", "--no-deps", "-r", str(requirements)]
        try:
            pyinstall.check_command(command)
        except pyinstall.InstallRefused as e:
            return failed(str(e))
        try:
            ok, output = deps._run_attempts([command], env, on_progress)
            if not ok:
                return failed(f"The install failed: {deps._tail(output)}", output)
            if finish is not None:
                finish(staging, say)
            stamp = {"abi": spec.abi, "python": _python_tag(), "requirements": digest}
            if spec.system:
                stamp["system"] = spec.system
            (staging / STAMP).write_text(json.dumps(stamp), encoding="utf-8")
            _delete(target)
            _put_in_place(staging, target)
        except Exception as e:  # noqa: BLE001 - reported as the failed install, never as success.
            return failed(f"The install failed: {e}")
        finally:
            _delete(staging)
            _delete(cache)
        for old in root.iterdir():
            other_system = (old / STAMP).is_file() and _stamp(old).get("system", "") != spec.system
            if old.is_dir() and old != target and not other_system:
                _delete(old)
        say("Done.")
        return deps.InstallResult(ok=True, installed=[name])


def remove(name: str) -> bool:
    """Delete every environment of plugin *name*. Returns whether none is left."""
    root = env_root(name)
    _delete(root)
    return not root.exists()
