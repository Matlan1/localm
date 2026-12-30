# SPDX-License-Identifier: AGPL-3.0-or-later
"""Wait at a server start for a data folder whose drive is not there, instead of creating
an empty one somewhere else. Standard library only, and imported before
``localm.config``.

A folder whose drive is missing (Windows) is waited for. The install also lists, in
``.localm-data-seen`` in its root, the data folders a server has run with that lie on
another drive or mount point than the install, each with that mount point; such a folder
is waited for while the mount point is not mounted, whatever lies at its path then. A
folder deleted, moved or emptied on a mounted drive is not waited for, nor is one
whose link now leads off that mount point. In the container image nothing is listed.
Nothing is written into the data folder."""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path

from localm import _home_cfg

#: In the install root: {data folder: mount point} of the folders that are waited for.
SEEN = _home_cfg.SEEN_NAME
#: Files that show a data folder is in use.
_DATA = (".localm-data", "config.json", "registry.json", "registry.json.bak")
_KEEP = 20
_STEP_S = 2.0

ROOT = Path(__file__).resolve().parents[1]


def configured_folder(root: Path | None = None) -> Path | None:
    """The data folder this start is set up to use, in the order localm.config takes
    it: LOCALM_HOME, the folder named in ``localm-home.cfg``, else ``<root>/home``
    when the install lists it. None when none of these applies."""
    root = root or ROOT
    env = os.environ.get("LOCALM_HOME", "").strip()
    if env:
        return Path(os.path.abspath(os.path.expanduser(env)))
    cfg = root / _home_cfg.NAME
    if cfg.is_file():
        try:
            line = _home_cfg.read_line(cfg)
        except (OSError, ValueError, LookupError):
            return None
        return Path(os.path.abspath(_home_cfg.data_dir(line, root))) if line else None
    home = root / "home"
    return home if _listed(home, root) or home.is_dir() else None


def is_missing(folder: Path, root: Path | None = None) -> bool:
    """Whether *folder* has to be waited for: its drive is not there; or the install
    lists it, its listed mount point is not mounted and the folder, links followed, lies
    under that mount point."""
    root = root or ROOT
    if _drive_is_gone(folder):
        return True
    mount = _listed_mount(folder, root)
    if mount is None or _mounted(mount):
        return False
    return _under(os.path.realpath(folder), mount)


def wait(root: Path | None = None) -> None:
    """Return once the configured data folder can be used, saying on the console what
    is waited for. Returns at once when none is configured. Ctrl+C ends the process
    with exit code 130."""
    root = root or ROOT
    folder = configured_folder(root)
    if folder is None or not is_missing(folder, root):
        return
    if _drive_is_gone(folder):
        why = "its drive is not there."
    else:
        why = (f"LocaLM ran with it before and it is not there now. It is listed in "
               f"{root / SEEN}; without that file a start makes a new, empty folder.")
    print(f"[localm] Waiting for the data folder {folder}: {why}", file=sys.stderr, flush=True)
    try:
        while is_missing(folder, root):
            time.sleep(_STEP_S)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    print("[localm] The data folder is there.", file=sys.stderr, flush=True)


def record(folder: Path, root: Path | None = None) -> None:
    """Note where the data folder a server runs with lies, when it holds a file of
    _DATA: it is listed when its drive or mount point is another one than the install's,
    and taken off the list otherwise. The list file is written only when the list changes
    and removed when it becomes empty. An install root that cannot be written keeps no
    list, and neither does the container image."""
    root = root or ROOT
    if os.environ.get("LOCALM_CONTAINER_IMAGE") or not _holds_data(folder):
        return
    listed = _seen(root)
    seen = {p: m for p, m in listed.items() if _key(p) != _key(folder)}
    mount = _mount_of(folder)
    if mount != _mount_of(root):
        seen[os.path.abspath(folder)] = mount
    if seen == listed:
        return
    tmp = root / f"{SEEN}.tmp"
    try:
        if seen:
            text = json.dumps(dict(list(seen.items())[-_KEEP:]), indent=1)
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            # On Windows the swap is refused while another process reads the list.
            for attempt in range(20):
                try:
                    os.replace(tmp, root / SEEN)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.05)
        else:
            (root / SEEN).unlink(missing_ok=True)
    except OSError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def _holds_data(folder: Path) -> bool:
    """Whether *folder* holds a file of _DATA; False when it cannot be looked into."""
    try:
        return any((folder / name).is_file() for name in _DATA)
    except OSError:
        return False


def _under(path: str, folder: str) -> bool:
    """Whether *path* is *folder* or lies in it, in the case the system compares."""
    path, folder = os.path.normcase(path), os.path.normcase(folder)
    return path == folder or path.startswith(os.path.join(folder, ""))


def _key(path) -> str:
    """*path* as one spelling: absolute, without ``..``, in the case the system compares."""
    return os.path.normcase(os.path.abspath(path))


def _mount_of(path) -> str:
    """The drive (Windows) or the nearest mount point *path* lies on, following links."""
    real = os.path.realpath(path)
    if os.name == "nt":
        return os.path.normcase(os.path.splitdrive(real)[0] + os.sep)
    while not os.path.ismount(real) and os.path.dirname(real) != real:
        real = os.path.dirname(real)
    return real


def _mounted(mount: str) -> bool:
    """Whether a mount point that :func:`_mount_of` gave is there now."""
    # ntpath.ismount answers True for any drive root, mounted or not.
    return os.path.exists(mount) if os.name == "nt" else os.path.ismount(mount)


def _drive_is_gone(folder) -> bool:
    drive = os.path.splitdrive(str(folder))[0]
    return bool(drive) and not os.path.exists(drive + os.sep)


def _listed_mount(folder, root: Path) -> str | None:
    return {_key(p): m for p, m in _seen(root).items()}.get(_key(folder))


def _listed(folder, root: Path) -> bool:
    return _listed_mount(folder, root) is not None


def _seen(root: Path) -> dict:
    try:
        value = json.loads((root / SEEN).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(value, dict):
        return {}
    return {p: m for p, m in value.items() if isinstance(m, str)}
