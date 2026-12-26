# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host-side installer for a plugin's declared pip extras (``requires_extras``).

This module ONLY ever installs localm's own declared extra requirements,
resolved from the installed distribution's metadata - never an arbitrary
package name handed in by a caller. A caller passes an extra NAME (e.g.
``"voice"``); we look up what that extra maps to in localm's ``Requires-Dist``
and install exactly those specifiers.

It runs on the HOST only: the CLI, or a loopback GUI request. A remote client
must never reach the install path (enforced at the route). Failures surface the
real pip/uv output instead of being swallowed.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional

from localm import config, pyinstall, selfcmd, uv_tool
from localm.debuglog import logger

#: Progress sink: called with one human-readable line at a time (a pip output
#: line, or a status note). Best-effort; a raising sink never breaks an install.
ProgressCb = Optional[Callable[[str], None]]

#: The installed distribution whose extras are resolved. A module constant, so
#: it can be repointed at another distribution.
DIST_NAME = "localm"


@dataclass
class InstallResult:
    """Outcome of an install attempt. ``ok`` is True only when every required
    package ended up satisfied."""
    ok: bool = True
    installed: list = field(default_factory=list)   # specifiers we installed
    skipped: list = field(default_factory=list)     # already satisfied, untouched
    failed: list = field(default_factory=list)      # specifiers still missing
    error: str = ""                                 # trimmed failure tail
    log: str = ""                                   # full combined pip output

    def as_dict(self) -> dict:
        return {
            "ok": self.ok, "installed": self.installed, "skipped": self.skipped,
            "failed": self.failed, "error": self.error,
        }


def _emit(cb: ProgressCb, line: str) -> None:
    if cb is None:
        return
    try:
        cb(line)
    except Exception:  # a broken progress sink must never abort an install
        logger.debug("progress sink raised (ignored)", exc_info=True)


def _marker_names_extra(marker: str, extra: str) -> bool:
    """True when an environment marker selects ``extra == '<extra>'``."""
    return bool(re.search(r"extra\s*==\s*['\"]%s['\"]" % re.escape(extra), marker))


#: The shape of an extra name (PEP 685): letters and digits, with single
#: ``-``, ``_`` or ``.`` between them.
_EXTRA_NAME_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*")


def is_valid_extra_name(extra: object) -> bool:
    """Whether *extra* has the shape of a pip extra name (``_EXTRA_NAME_RE``)."""
    return isinstance(extra, str) and _EXTRA_NAME_RE.fullmatch(extra) is not None


def extra_requirements(extra: str) -> list:
    """Concrete requirement strings for one pip extra, read from the installed
    ``localm`` metadata, leaving out each one whose environment marker does not
    hold on this machine (an empty list when none does). Falls back to the
    ``localm[extra]`` specifier when the metadata cannot be read or does not
    declare the extra, so the install is still attempted.

    Raises ValueError when *extra* is not an extra name
    (:func:`is_valid_extra_name`), so no other text reaches a requirement."""
    if not is_valid_extra_name(extra):
        raise ValueError(f"not a pip extra name: {extra!r}")
    import importlib.metadata as md
    try:
        reqs = md.metadata(DIST_NAME).get_all("Requires-Dist") or []
    except Exception:
        logger.debug("could not read %s metadata for extra %r", DIST_NAME, extra,
                     exc_info=True)
        return [f"{DIST_NAME}[{extra}]"]
    out = []
    declared = False
    for r in reqs:
        # e.g. "faster-whisper>=1.0; extra == 'voice'"
        head, _, marker = r.partition(";")
        if marker and _marker_names_extra(marker, extra):
            declared = True
            if _marker_applies(marker, extra):
                out.append(head.strip())
    if declared:
        return out
    return [f"{DIST_NAME}[{extra}]"]


def _marker_applies(marker: str, extra: str) -> bool:
    """Whether *marker* holds on this machine with ``extra`` set to *extra*
    (``sys_platform == 'linux' and extra == 'x'`` is False on Windows). True
    when ``packaging`` is not importable or the marker cannot be parsed."""
    try:
        from packaging.markers import Marker
        return bool(Marker(marker.strip()).evaluate({"extra": extra}))
    except Exception:
        logger.debug("could not evaluate the marker %r of extra %r", marker, extra,
                     exc_info=True)
        return True


def plugin_requirements(extras: Iterable[str]) -> list:
    """Flattened, de-duplicated requirement strings for a set of extras."""
    seen, out = set(), []
    for e in extras or ():
        for r in extra_requirements(e):
            if r not in seen:
                seen.add(r)
                out.append(r)
    return out


def _req_name(req: str) -> str:
    """The distribution name from a requirement string (drops version/marker)."""
    return re.split(r"[<>=!~ \[;@]", req.strip(), maxsplit=1)[0].strip()


def is_satisfied(req: str) -> bool:
    """True when *req* is already installed. Version-aware when ``packaging`` is
    importable, otherwise name-presence only. An ``extra`` specifier form
    (``localm[voice]``) is never treated as satisfied - it means we could not
    resolve concrete packages, so the install should still run."""
    if "[" in req:                       # unresolved localm[extra] fallback form
        return False
    name = _req_name(req)
    if not name:
        return False
    import importlib.metadata as md
    try:
        installed = md.version(name)
    except Exception:
        return False
    try:
        from packaging.requirements import Requirement
        spec = Requirement(req).specifier
        return spec.contains(installed, prereleases=True) if str(spec) else True
    except Exception:
        # packaging missing or an odd specifier: fall back to present-by-name.
        return True


def missing_requirements(reqs: Iterable[str]) -> list:
    """The subset of *reqs* not already satisfied, order preserved."""
    return [r for r in reqs if not is_satisfied(r)]


def _tail(text: str, limit: int = 600) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def _locked_selection(uv: str, root: Path, extras: list) -> list:
    """The entries of the ``uv.lock`` at *root* for localm's dependencies plus
    *extras* (:func:`localm.pyinstall.locked_requirements`) that apply on this
    machine and are not installed at the locked version or newer. Raises what
    ``locked_requirements`` raises."""
    import importlib.metadata as md

    from packaging.version import InvalidVersion, Version
    out = []
    for entry in pyinstall.locked_requirements(uv, root, extras,
                                               env=config.contained_pip_env()):
        if not entry.applies():
            continue
        try:
            installed = md.version(entry.name)
        except md.PackageNotFoundError:
            out.append(entry)
            continue
        try:
            if Version(installed) < Version(entry.version):
                out.append(entry)
        except InvalidVersion:
            out.append(entry)
    return out


def _unmet_dependencies(names: Iterable[str]) -> list:
    """The requirements of the installed distributions *names* (each one's
    ``Requires-Dist`` whose marker holds with no extra) that are not satisfied."""
    import importlib.metadata as md
    unmet = []
    for name in names:
        try:
            reqs = md.requires(name) or []
        except md.PackageNotFoundError:
            continue
        for r in reqs:
            head, _, marker = r.partition(";")
            if marker and not _marker_applies(marker, ""):
                continue
            if not is_satisfied(head.strip()):
                unmet.append(f"{name} needs {head.strip()}")
    return unmet


#: Said when there is neither uv nor pip to install with.
NO_INSTALLER = ("Nothing was installed: uv, the installer localm uses, was not found. "
                "Start setup-gui in LocaLM's folder and choose \"Repair or reinstall\".")


def _has_pip() -> bool:
    """Whether pip can be imported by this interpreter."""
    return importlib.util.find_spec("pip") is not None


def _run_pip(reqs: list, *, on_progress: ProgressCb = None,
             extras: Optional[list] = None):
    """Install *reqs* into the CURRENT interpreter's environment. Tries ``uv pip
    install`` (the uv :func:`localm.uv_tool.own_uv` finds, run by full path) first,
    then ``pip`` where this interpreter has it, streaming output to
    *on_progress*. Returns ``(ok, combined_output)``; with neither, nothing runs
    and the output is :data:`NO_INSTALLER`. ``--python sys.executable`` pins uv
    to this venv regardless of the ambient VIRTUAL_ENV.

    Refuses, before anything runs, when the network policy refuses the package
    index (:func:`localm.pyinstall.check_network`). When *extras* are given, uv
    is found and the install root has a ``uv.lock``, installs the locked
    versions of what those extras need with ``--require-hashes --no-deps``
    (:func:`_locked_selection`) instead of *reqs*, and fails when a package it
    installed then has an unmet dependency; a lock that cannot be read is a
    failure. Otherwise installs *reqs* from the index without hash checking and
    says so on *on_progress*.

    ``env`` pins uv's AND pip's caches inside the data dir. Both are set: the uv
    attempt runs first and pip second, and each caches to a per-user location
    OUTSIDE the data dir when left to its default. See
    ``config.contained_pip_env``."""
    try:
        pyinstall.check_network()
    except pyinstall.InstallRefused as e:
        _emit(on_progress, str(e))
        return False, str(e)
    env = config.contained_pip_env()
    root = uv_tool.install_root()
    uv = uv_tool.own_uv(root)
    has_pip = _has_pip()
    if not uv and not has_pip:
        _emit(on_progress, NO_INSTALLER)
        return False, NO_INSTALLER
    if extras and uv and pyinstall.lock_file(root) is not None:
        try:
            chosen = _locked_selection(uv, root, list(extras))
        except (pyinstall.InstallRefused, RuntimeError) as e:
            _emit(on_progress, str(e))
            return False, str(e)
        if not chosen:
            return True, ""
        _emit(on_progress, f"Installing the versions in {pyinstall.LOCK_NAME}, "
                           "each file checked against its sha256...")
        with tempfile.TemporaryDirectory(prefix="localm-deps-") as tmp:
            req_file = Path(tmp) / "requirements.txt"
            req_file.write_text("".join(e.line() + "\n" for e in chosen), encoding="utf-8")
            hashed = ["--require-hashes", "--no-deps", "-r", str(req_file)]
            attempts = [[uv, "pip", "install", "--python", sys.executable, *hashed]]
            if has_pip:
                attempts.append(selfcmd.module_argv("pip", "install", *hashed))
            ok, out = _run_attempts(attempts, env, on_progress)
        if ok:
            unmet = _unmet_dependencies(e.name for e in chosen)
            if unmet:
                msg = "the installed packages have unmet dependencies: " + "; ".join(unmet)
                _emit(on_progress, msg)
                return False, out + "\n" + msg
        return ok, out
    _emit(on_progress, f"No {pyinstall.LOCK_NAME} covers this install, so the package "
                       "files are not checked against known hashes.")
    attempts = [selfcmd.module_argv("pip", "install", *reqs)] if has_pip else []
    if uv:
        attempts.insert(0, [uv, "pip", "install", "--python", sys.executable, *reqs])
    else:
        _emit(on_progress, "uv not found, using pip...")
    return _run_attempts(attempts, env, on_progress)


def _run_attempts(attempts: list, env: dict, on_progress: ProgressCb):
    """Run each argv of *attempts* in turn until one exits 0, streaming its
    output to *on_progress*. Returns ``(ok, output)``: of the attempt that
    worked, or of the one that failed; when two failed, the last lines of both,
    each named ``uv:`` or ``pip:``. A program that is not found moves on to the
    next. Each starts where :func:`localm.pyinstall.placed` says; when that folder
    cannot be written, nothing runs and the output is the sentence that says so."""
    failed: list = []
    for cmd in attempts:
        try:
            cmd, placed_env, folder = pyinstall.placed(cmd, env)
        except pyinstall.InstallRefused as e:
            _emit(on_progress, str(e))
            return False, str(e)
        _emit(on_progress, "$ " + " ".join(cmd))
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", bufsize=1, env=placed_env, cwd=folder)
        except FileNotFoundError:
            _emit(on_progress, f"{cmd[0]} not found, trying next installer...")
            continue
        lines = []
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            _emit(on_progress, line.rstrip())
        proc.wait()
        out = "".join(lines)
        if proc.returncode == 0:
            return True, out
        failed.append(("pip" if "-m" in cmd else "uv", out))
        # Keep the real failure for the caller instead of discarding it.
        logger.debug("%s install failed (rc=%s): %s", cmd[0], proc.returncode,
                     out[-2000:])
    if len(failed) > 1:
        return False, "\n".join(f"{name}: {_tail(out)}" for name, out in failed)
    return False, failed[0][1] if failed else ""


def install_requirements(reqs: Iterable[str], *,
                         on_progress: ProgressCb = None,
                         extras: Optional[Iterable[str]] = None) -> InstallResult:
    """Install any of *reqs* that are not already satisfied; *extras* are the
    localm extras *reqs* came from, which lets the install take their locked,
    hashed versions (:func:`_run_pip`). Re-checks after the install so a pip
    that exits 0 but did not actually provide a package is still reported as
    failed."""
    reqs = list(reqs)
    todo = missing_requirements(reqs)
    res = InstallResult(ok=True, skipped=[r for r in reqs if r not in todo])
    if not todo:
        _emit(on_progress, "All dependencies already satisfied.")
        return res
    _emit(on_progress, "Installing: " + ", ".join(todo))
    ok, out = _run_pip(todo, on_progress=on_progress,
                       extras=list(extras) if extras is not None else None)
    res.log = out
    if not ok:
        res.ok = False
        res.failed = todo
        # Room for the last lines of both installers.
        res.error = _tail(out, 1300) or "installer not available (need uv or pip)"
        _emit(on_progress, "Install failed: " + res.error)
        return res
    still = missing_requirements(todo)
    res.installed = [r for r in todo if r not in still]
    if still:
        res.ok = False
        res.failed = still
        res.error = "installer reported success but still missing: " + ", ".join(still)
        _emit(on_progress, res.error)
    else:
        _emit(on_progress, "Done.")
    return res


def install_plugin_extras(extras: Iterable[str], *,
                          on_progress: ProgressCb = None) -> InstallResult:
    """Resolve *extras* to requirements and install the missing ones. A plugin
    with no extras is a no-op success."""
    reqs = plugin_requirements(extras)
    if not reqs:
        _emit(on_progress, "No pip extras declared for this plugin.")
        return InstallResult(ok=True)
    return install_requirements(reqs, on_progress=on_progress, extras=list(extras))
