# SPDX-License-Identifier: AGPL-3.0-or-later
"""Finding, and if need be installing, the uv an install runs.

An install uses one of three uv setups: a contained copy in ``<root>/.uv``, the
user's own uv somewhere else, or none at all (uv was only ever needed by setup).
The updater's dependency step and the graphical installer both need the uv the
install actually uses, so the lookup lives here once.

Stdlib only: ``installer/gui.py`` imports this module before any virtual
environment exists.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

IS_WINDOWS = sys.platform == "win32"
UV_NAME = "uv.exe" if IS_WINDOWS else "uv"
CONTAINED_DIR = ".uv"

_PIN_SCRIPTS = ("setup.bat", "setup-gui.bat") if IS_WINDOWS else ("setup.sh", "setup-gui.sh")
_VERSION_RE = re.compile(r'^(?:set ")?UV_INSTALLER_VERSION=(?:")?([0-9][^"\r\n]*?)"?\s*$', re.M)
_SHA_RE = re.compile(r'^(?:set ")?UV_INSTALLER_SHA256=(?:")?([0-9a-fA-F]{64})"?\s*$', re.M)
_INSTALLER_NAME = "uv-installer.ps1" if IS_WINDOWS else "uv-installer.sh"


class UvBootstrapError(Exception):
    """The pinned uv could not be installed; the message says why."""


def install_root() -> Path:
    """The folder this localm runs from (one level above the package)."""
    return Path(__file__).resolve().parents[1]


def usable(path) -> bool:
    """Whether *path* is a file that can be run as uv (executable on POSIX)."""
    p = Path(path)
    return p.is_file() and (IS_WINDOWS or os.access(p, os.X_OK))


def _recorded(root: Path) -> tuple[Optional[Path], Optional[Path]]:
    """(contained uv, shared uv) as the install record names them. A recorded
    contained folder outside *root* (the install was copied or moved) is ignored."""
    try:
        from localm import install_manifest
        m = install_manifest.load(root) or {}
    except Exception:
        return None, None
    contained = None
    if m.get("uv_dir") and is_inside(m["uv_dir"], root):
        contained = Path(str(m["uv_dir"])) / UV_NAME
    shared = Path(str(m["uv_exe"])) if m.get("uv_exe") else None
    return contained, shared


def search_places(root) -> tuple[list[Path], list[Path]]:
    """The places a uv is looked for, as (before PATH, after PATH). PATH itself
    is searched between the two lists. A contained copy in the folder comes
    first, then the shared uv the install record names."""
    root = Path(root)
    home = Path.home()
    contained, shared = _recorded(root)
    before = [p for p in (contained,) if p]
    before += [root / CONTAINED_DIR / UV_NAME, root / CONTAINED_DIR / "bin" / UV_NAME]
    before += [p for p in (shared,) if p]
    return before, [home / ".local" / "bin" / UV_NAME, home / ".cargo" / "bin" / UV_NAME]


def find_uv(root, skip: Optional[Callable[[str], bool]] = None) -> Optional[str]:
    """Full path of the uv this install runs, or None. One on PATH for which *skip*
    returns True is passed over.

    Order: the contained ``.uv`` copy, the shared uv the install record names, a
    uv in an absolute folder on PATH (never the current folder), then Astral's
    default install directories (a shell started before the installer ran does
    not have those on PATH yet)."""
    from localm import sysprog
    before, after = search_places(root)
    for candidate in before:
        if usable(candidate):
            return str(candidate)
    on_path = sysprog.find_on_path("uv", skip)
    if on_path:
        return on_path
    for candidate in after:
        if usable(candidate):
            return str(candidate)
    return None


def bundled_uv() -> Optional[str]:
    """Full path of the uv the ``uv`` Python package installed into the running
    interpreter's environment, or None when that package or its binary is absent.
    Found by the package's own lookup, which never searches PATH."""
    try:
        from uv import find_uv_bin
        path = find_uv_bin()
    except (ImportError, OSError):
        return None
    return path if os.path.isabs(path) and usable(path) else None


def own_uv(root) -> Optional[str]:
    """Full path of the uv to run for the install at *root* from inside its own
    environment: :func:`bundled_uv`, else :func:`find_uv`."""
    return bundled_uv() or find_uv(root)


def describe_search(root) -> str:
    """What the updater and find_uv looked at, for an error message."""
    before, after = search_places(root)
    places = (["the uv Python package in this environment"] + [str(p) for p in before]
              + ["every folder on PATH"] + [str(p) for p in after])
    return "; ".join(places)


def _uv_in(folder) -> Optional[Path]:
    """The uv in *folder* (directly or in its ``bin``), or None."""
    for rel in (Path(UV_NAME), Path("bin") / UV_NAME):
        if usable(Path(folder) / rel):
            return Path(folder) / rel
    return None


def contained_uv(root) -> Optional[Path]:
    """The uv copy inside *root* (``.uv``), or None."""
    return _uv_in(Path(root) / CONTAINED_DIR)


def per_user_dirs() -> list[Path]:
    """The folders Astral's installer puts uv in when it is not told where:
    ``$XDG_BIN_HOME`` when set, then ``~/.local/bin`` and ``~/.cargo/bin``."""
    home = Path.home()
    dirs = [Path(os.environ["XDG_BIN_HOME"])] if os.environ.get("XDG_BIN_HOME") else []
    return dirs + [home / ".local" / "bin", home / ".cargo" / "bin"]


def per_user_uv(root) -> Optional[str]:
    """Full path of a uv that is not inside *root*: the first in an absolute
    folder on PATH, else the first in :func:`per_user_dirs`; None when there is
    none. A copy inside *root* (``.uv``, also when it is on PATH) is never
    returned."""
    places = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if entry and os.path.isabs(entry):
            places.append(Path(entry) / UV_NAME)
    places += [d / UV_NAME for d in per_user_dirs()]
    for candidate in places:
        if usable(candidate) and not is_inside(candidate, root):
            return str(candidate)
    return None


def uv_version(path) -> Optional[str]:
    """The version the uv at *path* reports (``uv --version``), or None when it
    cannot be run or prints no version."""
    try:
        out = subprocess.run([str(path), "--version"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30,
                             stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"^uv\s+([0-9][^\s]*)", out or "", re.M)
    return m.group(1) if m else None


def is_inside(path, root) -> bool:
    """Whether *path* lies inside *root* (symlinks resolved)."""
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(root))
    except ValueError:
        return False
    return True


def read_pin(root) -> tuple[str, str]:
    """(uv version, installer sha256) pinned by the setup script shipped in
    *root*. The pin lives in the setup scripts only; nothing here carries its
    own copy, so a pin bump needs no change to this module."""
    problems = []
    for name in _PIN_SCRIPTS:
        path = Path(root) / name
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError) as e:
            problems.append(f"{name}: {e}")
            continue
        version, sha = _VERSION_RE.search(text), _SHA_RE.search(text)
        if version and sha:
            return version.group(1), sha.group(1).lower()
        problems.append(f"{name}: no uv installer pin found")
    raise UvBootstrapError("the uv version this install pins could not be read ("
                           + "; ".join(problems) + ")")


def _download(url: str, dest: Path, timeout: float = 120.0) -> None:
    import urllib.request
    from localm.http_ssl import read_bounded, verified_urlopen
    req = urllib.request.Request(url, headers={"User-Agent": "localm"}, method="GET")
    with verified_urlopen(req, timeout=timeout) as resp:
        if not 200 <= int(resp.status) < 300:
            raise OSError(f"HTTP {resp.status}")
        dest.write_bytes(read_bounded(resp))


def _run_installer(script: Path, env: dict) -> int:
    from localm import sysprog
    shell = sysprog.find("powershell" if IS_WINDOWS else "sh")
    if not shell:
        raise FileNotFoundError(
            f"{'powershell' if IS_WINDOWS else 'sh'} was not found in the system folders or on PATH")
    if IS_WINDOWS:
        env = {k: v for k, v in env.items() if k.upper() != "PSMODULEPATH"}
        argv = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    else:
        argv = [shell, str(script)]
    return subprocess.run(argv, env=env, stdin=subprocess.DEVNULL).returncode


def bootstrap_uv(root, *, download: Optional[Callable[[str, Path], None]] = None,
                 run_installer: Optional[Callable[[Path, dict], int]] = None,
                 emit: Callable[[str], None] = lambda s: None,
                 dest=None, shared: bool = False) -> Path:
    """Install the uv pinned by the setup scripts in *root* into ``<root>/.uv``
    (or into the folder *dest* when given) and return its path.

    The installer script is downloaded from the pinned release and runs only if
    its sha256 equals the pin in the setup script; it is told to keep uv in
    ``.uv`` and to leave PATH and the user profile alone. With *shared* (and no
    *dest*) it is given no install folder instead, so it installs uv at its
    normal per-user location and adds that to the user PATH, as setup.bat's and
    setup.sh's Shared choice does; the path returned is then the first uv in
    :func:`per_user_dirs`, else :func:`per_user_uv`. The installer script
    and every temporary file the installer writes (TEMP, TMP and TMPDIR point
    there) stay in a scratch folder under ``<root>/.localm-setup-tmp``, which
    is removed afterwards, together with ``.localm-setup-tmp`` when this call
    created it and it is empty. On Windows, when that scratch path contains
    ``[`` or ``]``, the installer's temporary files go to a fresh folder in the
    system temp folder instead, also removed afterwards: Astral's PowerShell
    installer cannot unpack under a path holding wildcard characters (see
    test_bootstrap_uv_avoids_a_bracketed_temp_folder_on_windows). Raises
    UvBootstrapError, naming the step that failed, and installs nothing on a
    failed download or a checksum mismatch."""
    from localm.install_manifest import SETUP_TMP_NAME
    root = Path(root)
    version, expected = read_pin(root)
    per_user = shared and dest is None
    target = Path(dest) if dest is not None else root / CONTAINED_DIR
    url = f"https://github.com/astral-sh/uv/releases/download/{version}/{_INSTALLER_NAME}"
    parent = root / SETUP_TMP_NAME
    made_parent = not parent.exists()
    try:
        parent.mkdir(exist_ok=True)
        scratch = Path(tempfile.mkdtemp(prefix="uv-installer-", dir=parent))
        installer_tmp = scratch / "tmp"
        if IS_WINDOWS and ("[" in str(installer_tmp) or "]" in str(installer_tmp)):
            installer_tmp = Path(tempfile.mkdtemp(prefix="localm-uv-tmp-"))
        else:
            installer_tmp.mkdir()
    except OSError as e:
        raise UvBootstrapError(f"could not create a temporary folder in {parent}: {e}") from None
    try:
        script = scratch / _INSTALLER_NAME
        emit(f"Downloading the uv {version} installer ...")
        try:
            (download or _download)(url, script)
        except Exception as e:
            raise UvBootstrapError(f"could not download the uv {version} installer: {e}") from None
        import hashlib
        got = hashlib.sha256(script.read_bytes()).hexdigest()
        if got != expected:
            raise UvBootstrapError(
                f"the downloaded uv {version} installer did not match its expected "
                "checksum and was not run")
        env = dict(os.environ, TEMP=str(installer_tmp), TMP=str(installer_tmp),
                   TMPDIR=str(installer_tmp))
        if per_user:
            env.pop("UV_INSTALL_DIR", None)
            env.pop("UV_UNMANAGED_INSTALL", None)
            emit(f"Installing uv {version} at its per-user location ...")
        else:
            env.update(UV_INSTALL_DIR=str(target), UV_UNMANAGED_INSTALL=str(target))
            emit(f"Installing uv {version} into {target} ...")
        try:
            rc = (run_installer or _run_installer)(script, env)
        except OSError as e:
            raise UvBootstrapError(f"could not run the uv installer: {e}") from None
        if rc != 0:
            raise UvBootstrapError(f"the uv installer exited {rc}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(installer_tmp, ignore_errors=True)
        if made_parent and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    if per_user:
        installed = next((d / UV_NAME for d in per_user_dirs()
                          if usable(d / UV_NAME) and not is_inside(d / UV_NAME, root)), None)
        if installed is not None:
            return installed
        other = per_user_uv(root)
        if other is not None:
            return Path(other)
        raise UvBootstrapError(
            f"the uv installer finished but no {UV_NAME} appeared at its per-user location ("
            + "; ".join(str(d) for d in per_user_dirs()) + ")")
    found = _uv_in(target)
    if found is None:
        raise UvBootstrapError(f"the uv installer finished but no {UV_NAME} appeared in {target}")
    return found
