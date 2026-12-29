# SPDX-License-Identifier: AGPL-3.0-or-later
"""Wait at a server start for a data folder that is not there, instead of creating an
empty one somewhere else. Standard library only, and imported before ``localm.config``.

The install lists the data folders a server has run with in ``.localm-data-seen`` in its
root. A listed folder that holds no file showing it is in use (a drive or a share that is
not mounted can look like an empty folder) is waited for, as is a folder whose drive is
missing. Nothing is written into the data folder."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from localm import _home_cfg

#: In the install root: the data folders a server has run with.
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
    """Whether *folder* has to be waited for: its drive is not there, or the install
    lists it and it holds no file of _DATA."""
    root = root or ROOT
    drive = os.path.splitdrive(str(folder))[0]
    if drive and not os.path.exists(drive + os.sep):
        return True
    if not _listed(folder, root):
        return False
    return not _holds_data(folder)


def wait(root: Path | None = None) -> None:
    """Return once the configured data folder can be used, saying on the console what
    is waited for. Returns at once when none is configured. Ctrl+C ends the process
    with exit code 130."""
    root = root or ROOT
    folder = configured_folder(root)
    if folder is None or not is_missing(folder, root):
        return
    if _listed(folder, root):
        why = (f"LocaLM ran with it before and it is not there now. It is listed in "
               f"{root / SEEN}; without that file a start makes a new, empty folder.")
    else:
        why = "its drive is not there."
    print(f"[localm] Waiting for the data folder {folder}: {why}", file=sys.stderr, flush=True)
    try:
        while is_missing(folder, root):
            time.sleep(_STEP_S)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    print("[localm] The data folder is there.", file=sys.stderr, flush=True)


def record(folder: Path, root: Path | None = None) -> None:
    """List *folder* as a data folder a server runs with, when it holds a file of
    _DATA. An install root that cannot be written keeps no list."""
    root = root or ROOT
    if not _holds_data(folder):
        return
    seen = [p for p in _seen(root) if _key(p) != _key(folder)]
    seen.append(os.path.abspath(folder))
    try:
        (root / SEEN).write_text(json.dumps(seen[-_KEEP:], indent=1), encoding="utf-8")
    except OSError:
        pass


def _holds_data(folder: Path) -> bool:
    return any((folder / name).is_file() for name in _DATA)


def _key(path) -> str:
    """*path* as one spelling: absolute, without ``..``, in the case the system compares."""
    return os.path.normcase(os.path.abspath(path))


def _listed(folder, root: Path) -> bool:
    return _key(folder) in {_key(p) for p in _seen(root)}


def _seen(root: Path) -> list:
    try:
        value = json.loads((root / SEEN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [p for p in value if isinstance(p, str)] if isinstance(value, list) else []
