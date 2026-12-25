# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provision the Chromium build the automated browser drives.

The ``browser`` pip extra (``pip install "localm[browser]"``) installs the
playwright DRIVER only. The Chromium build it drives is a separate download,
one exact build per playwright version (see pyproject.toml's ``browser``
extra), and previously only ``python -m playwright install chromium`` could
fetch it - this wraps that step as a localm-native command, the same shape as
``setup-llama`` and ``setup-embeddings``: it goes through the network policy
like every other explicit download, and it never reports success it has not
verified.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from localm import selfcmd

logger = logging.getLogger(__name__)

#: How long a Chromium+ffmpeg+headless-shell download may run before it is
#: treated as hung and killed. Generous rather than tight: these assets
#: together are well under a GB (~300 MB measured), but a slow connection
#: must still finish rather than being cut off mid-transfer.
_INSTALL_TIMEOUT_S = 1200

PIP_INSTALL_HINT = 'pip install "localm[browser]"'

#: Terminal colour and style sequences the installer prints.
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

#: A caller-supplied progress sink for one output line at a time. Mirrors
#: managed_comfy_provision's on_progress shape.
ProgressCb = Optional[Callable[[str], None]]


@dataclass
class ProvisionResult:
    ok: bool
    message: str
    #: True when nothing was downloaded because Chromium was already present
    #: (only meaningful when ok is True).
    already_installed: bool = False


def chromium_executable_path() -> Optional[Path]:
    """The Chromium executable this playwright version drives, resolved
    WITHOUT installing or launching anything - or None when the playwright
    package is not importable, or its driver could not be started.

    Goes through playwright's OWN resolution rather than reconstructing the
    ``~/AppData/.../ms-playwright/chromium-<rev>/...`` layout by hand (a
    playwright implementation detail that differs by platform and by
    version), so this can never disagree with what playwright itself will
    try to launch."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    try:
        with sync_playwright() as p:
            return Path(p.chromium.executable_path)
    except Exception as e:                            # noqa: BLE001
        logger.debug("could not resolve the chromium executable path: %s", e)
        return None


_MISSING_EXECUTABLE = re.compile(r"Executable doesn't exist at (.+)")

#: Executables a launch reported missing that have not appeared since.
_missing_executables: set = set()
_missing_lock = threading.Lock()


def note_missing_executable(raw: object) -> None:
    """Remember the executable a launch failure names as missing (playwright's
    ``Executable doesn't exist at <path>``); ``is_chromium_installed`` is False
    until that file exists."""
    for line in str(raw).splitlines():
        found = _MISSING_EXECUTABLE.search(line)
        if found:
            with _missing_lock:
                _missing_executables.add(found.group(1).strip())


#: The playwright registry entries a Chromium launch uses: the full build for
#: a visible window, the headless shell for a hidden one.
_LAUNCH_BUILDS = ("chromium", "chromium-headless-shell")

#: The file playwright writes into a build's directory once its install has
#: finished.
_INSTALL_MARKER = "INSTALLATION_COMPLETE"

_DRY_RUN_HEADER = re.compile(r"\(playwright (?P<name>[a-z0-9-]+) v\d+\)")
_DRY_RUN_LOCATION = re.compile(r"^\s+Install location:\s+(?P<path>\S.*?)\s*$")


def parse_install_locations(text: str) -> dict:
    """Map each registry entry named in ``playwright install --dry-run``
    output to its install location."""
    out: dict = {}
    current = None
    for line in text.splitlines():
        header = _DRY_RUN_HEADER.search(line)
        if header and not line[:1].isspace():
            current = header.group("name")
            continue
        location = _DRY_RUN_LOCATION.match(line)
        if location and current:
            out[current] = Path(location.group("path"))
            current = None
    return out


def launch_build_locations(python: str = "") -> Optional[dict]:
    """The install location of each Chromium build a launch uses, as the
    playwright of the interpreter *python* (this one by default) in its own ``install --dry-run chromium`` reports it, keyed by
    registry name. None, with a warning logged, when the dry run fails or
    lists none of them."""
    try:
        run = subprocess.run(
            selfcmd.module_argv("playwright", "install", "--dry-run", "chromium", python=python),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("could not list the browser builds playwright installs: %s", e)
        return None
    if run.returncode != 0:
        tail = (run.stderr or run.stdout or "").strip()[-300:]
        logger.warning("playwright install --dry-run exited with %s: %s",
                       run.returncode, tail)
        return None
    found = {name: path for name, path in parse_install_locations(run.stdout).items()
             if name in _LAUNCH_BUILDS}
    if not found:
        logger.warning("playwright install --dry-run listed no Chromium build")
        return None
    return found


def _all_finished(locations: dict) -> bool:
    return all((folder / _INSTALL_MARKER).is_file() for folder in locations.values())


def is_chromium_installed() -> bool:
    """Whether the Chromium builds this playwright version launches are on
    disk and finished installing, and no executable a launch reported missing
    is still absent.

    Both the full build and the headless shell must carry playwright's
    install-complete marker. When the builds cannot be listed (see
    ``launch_build_locations``), only the full build's executable is checked.
    False (never raises) when playwright itself is not installed or its driver
    could not answer."""
    path = chromium_executable_path()
    if path is None or not path.exists():
        return False
    locations = launch_build_locations()
    if locations is not None and not _all_finished(locations):
        return False
    with _missing_lock:
        for reported in list(_missing_executables):
            if Path(reported).exists():
                _missing_executables.discard(reported)
        return not _missing_executables


def download_allowed() -> bool:
    """Whether the network policy lets an explicit download start now: always
    outside ``net_mode=off``, and under it only when
    ``net_allow_model_downloads`` exempts explicit downloads."""
    from localm.netpolicy import downloads_allowed_when_off, network_mode
    return network_mode() != "off" or downloads_allowed_when_off()


def _stream_install(cmd: list, *, on_progress: ProgressCb, timeout: int,
                    should_cancel: Optional[Callable[[], bool]] = None,
                    kill: Callable[[subprocess.Popen], None] = subprocess.Popen.kill,
                    env: Optional[dict] = None) -> tuple[Optional[int], list]:
    """Run *cmd* in the environment *env*, streaming its combined output to *on_progress* as each line
    arrives. Returns ``(returncode, lines)``; returncode is None only when the
    process was killed, with *kill*, after *timeout* or because *should_cancel*
    returned True (the reason is then the last entry in *lines*).

    Same shape as managed_comfy_provision._run: a background reader thread
    does the line I/O while this thread enforces the timeout via
    ``proc.wait(timeout=...)``, so a hung child is killed rather than left to
    block forever."""
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)

    lines: list = []

    def _read_stdout() -> None:
        try:
            for raw_line in proc.stdout:
                line = _ANSI.sub("", raw_line.rstrip("\r\n"))
                lines.append(line)
                if on_progress is not None:
                    try:
                        on_progress(line)
                    except Exception:                  # noqa: BLE001
                        pass
        except ValueError:
            pass  # the pipe was closed under us (process killed on timeout)

    reader = threading.Thread(target=_read_stdout, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        stop = ""
        if should_cancel is not None and should_cancel():
            stop = "(the download was cancelled)"
        elif time.monotonic() >= deadline:
            stop = f"(installer timed out after {timeout}s and was killed)"
        if stop:
            kill(proc)
            proc.wait()
            reader.join(timeout=5)
            lines.append(stop)
            return None, lines
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            pass
    reader.join(timeout=5)
    return proc.returncode, lines


_INSTALL = ("playwright", "install", "chromium")


def _keeping_others() -> dict:
    """The environment in which playwright's installer removes no other build."""
    return {**os.environ, "PLAYWRIGHT_SKIP_BROWSER_GC": "1"}


def _remove_unused(python: str, kill: Callable[[subprocess.Popen], None]) -> None:
    """Let the playwright of *python*, whose browser is there, remove the builds that no
    playwright on this machine drives any more."""
    _stream_install(selfcmd.module_argv(*_INSTALL, python=python), on_progress=None, timeout=60, kill=kill)


def install_chromium(*, force: bool = False,
                     on_progress: ProgressCb = None,
                     should_cancel: Optional[Callable[[], bool]] = None,
                     kill: Callable[[subprocess.Popen], None] = subprocess.Popen.kill,
                     ) -> ProvisionResult:
    """Download the Chromium build via ``python -m playwright install
    chromium``, in THIS interpreter's venv, honestly reporting whether it
    actually worked.

    Nothing to do, and no network touched, when Chromium is already present
    and *force* is False - mirrors ``voice.stt_available``'s "already cached
    skips the policy gate" shape, since there is no request for the policy to
    govern.

    Network policy: this is an explicit user action (the CLI command below,
    and any future first-use provisioning of the coder's browser tool), so it
    is refused outright under ``net_mode=off`` unless
    ``net_allow_model_downloads`` exempts it - the same off-floor every other
    explicit download in this project uses (see ``localm.voice``,
    ``localm.inference.embedder``, ``localm.model_manager.pull``) - rather
    than letting playwright's own downloader attempt the fetch and surface a
    raw Node stack trace for what is, from here, a policy refusal.

    The installer is killed, with *kill*, once *should_cancel* returns True.
    Builds no playwright drives any more are removed once the new one is there.

    *force* is passed through as playwright's own ``--force``. NOTE this
    makes playwright remove the existing build BEFORE it redownloads, so a
    failed ``--force`` run can leave NO Chromium installed even though one
    was present before the call; the returned message says so when that
    happens.

    Never returns ``ok=True`` on the strength of the subprocess exit code
    alone: the Chromium executable is re-resolved from disk afterward and
    must actually be there (a provisioning step that fails must never
    report success)."""
    try:
        import playwright  # noqa: F401
    except ImportError:
        return ProvisionResult(
            ok=False,
            message="The browser automation extra is not installed. Install "
                    f"it with:  {PIP_INSTALL_HINT}")

    was_installed = is_chromium_installed()
    if was_installed and not force:
        return ProvisionResult(
            ok=True, already_installed=True,
            message=f"Chromium is already installed at "
                    f"{chromium_executable_path()}.")

    if not download_allowed():
        from localm.config import net_off_download_refusal
        return ProvisionResult(
            ok=False,
            message=net_off_download_refusal("the browser was not downloaded"))

    cmd = selfcmd.module_argv(*_INSTALL)
    if force:
        cmd.append("--force")
    try:
        returncode, lines = _stream_install(
            cmd, on_progress=on_progress, timeout=_INSTALL_TIMEOUT_S,
            should_cancel=should_cancel, kill=kill, env=_keeping_others())
    except OSError as e:
        return ProvisionResult(
            ok=False, message=f"Could not start the playwright installer: {e}")

    now_installed = is_chromium_installed()
    if returncode != 0 or not now_installed:
        if returncode is None and should_cancel is not None and should_cancel():
            reason = "the download was cancelled"
        elif returncode is None:
            reason = f"the installer did not finish within {_INSTALL_TIMEOUT_S}s"
        elif returncode != 0:
            reason = f"the installer exited with code {returncode}"
        else:
            reason = ("the installer reported success but the Chromium "
                      "executable is still not on disk")
        tail = "\n".join(lines[-15:])
        detail = f"\n{tail}" if tail else ""
        warning = ""
        if force and was_installed and not now_installed:
            warning = ("\nThe previous Chromium build was removed before this "
                       "attempt (--force) and the reinstall did not complete, "
                       "so no Chromium build is installed right now.")
        return ProvisionResult(
            ok=False, message=f"Could not install Chromium: {reason}.{warning}{detail}")

    if not force:
        _remove_unused("", kill)
    return ProvisionResult(
        ok=True, message=f"Chromium installed at {chromium_executable_path()}.")

def _failure(code: Optional[int], lines: list) -> str:
    """Why the installer that printed *lines* and ended with *code* fetched nothing."""
    causes = [found.group(1) for line in lines if (found := re.match(r"\s*\w*Error: (.+)", line))
              and not found.group(1).startswith(("Failed to download", "Download failure"))]
    if code is None or not causes:
        return lines[-1] if code is None and lines else f"the installer ended with code {code}"
    return causes[-1]


def bring_along(installed_python: str, *, time_left: float, say: Callable[[str], None],
                kill: Callable[[subprocess.Popen], None] = subprocess.Popen.kill) -> str:
    """For an update, run by the new version's interpreter: when the browser that the
    playwright of *installed_python* drives is there, fetch the one this interpreter's
    playwright drives, beside it, in at most *time_left* seconds (*kill* ends an installer that
    takes longer). The installed one stays. Returns why the new one is not there, "" when it
    is or none is wanted."""
    installed = launch_build_locations(installed_python)
    if not installed or not _all_finished(installed):
        return ""
    if os.environ.get("PLAYWRIGHT_BROWSERS_PATH") == "0":
        return "PLAYWRIGHT_BROWSERS_PATH=0 keeps it inside the packages, which the update replaces"
    wanted = launch_build_locations()
    if wanted is None:
        return "the new version could not name the browser it needs"
    if _all_finished(wanted):
        return ""
    if not download_allowed():
        from localm.config import net_off_lead
        return net_off_lead()
    if time_left < 120:
        return "the update had no time left for the download"
    from localm.install_manifest import _tree_size, human_size
    size = sum(_tree_size(folder)[0] for folder in installed.values())
    try:
        free = shutil.disk_usage(next(iter(installed.values())).parent).free
        if free < size * 1.5:
            return f"it needs about {human_size(int(size * 1.5))} and {human_size(free)} are free"
        say(f"Fetching the browser that belongs to the new version (about {human_size(size)} on the disk)...")
        code, lines = _stream_install(selfcmd.module_argv(*_INSTALL), timeout=int(min(time_left - 60, _INSTALL_TIMEOUT_S)),
                                      on_progress=lambda line: say(line) if line.strip() else None, kill=kill,
                                      env=_keeping_others())
        if code == 0 and _all_finished(wanted):
            _remove_unused(installed_python, kill)
            return ""
    except OSError as e:
        return str(e)
    logger.warning("the browser for the new version was not fetched: %s", "\n".join(lines[-15:]))
    return _failure(code, lines)
