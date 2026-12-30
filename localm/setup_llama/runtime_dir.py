# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime lib dir: where it is, the backend marker it carries, installing
the runtime wheel, clearing it for a re-provision, and the cross-process
provisioning lock.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from localm import config, hwdetect, pyinstall, runtime_location, selfcmd, uv_tool
from localm.debuglog import logger
from localm.setup_llama._common import _net_allowed, console
from localm.setup_llama.library_files import RUNTIME_SUBDIRS
import localm.setup_llama as _sl

def _platform_key() -> str:
    if sys.platform == "win32":
        return "win32"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def _machine_arch() -> str:
    """This process's CPU architecture as llama.cpp asset names spell it; see
    ``hwdetect.machine_arch``."""
    return hwdetect.machine_arch()


def _lib_name() -> str:
    """The loadable llama library filename for this platform."""
    if sys.platform == "win32":
        return "llama.dll"
    if sys.platform == "darwin":
        return "libllama.dylib"
    return "libllama.so"


# A tiny marker file recording WHICH backend currently occupies the runtime lib
# dir. It exists so the "already provisioned" guard can be backend-aware: a later
# `setup-llama --backend cuda` on a box that already has a vulkan/cpu build must
# still fetch CUDA, instead of short-circuiting on the mere presence of a
# library. A dotfile, like the venv's .localm-venv marker; never loaded as code.
_BACKEND_MARKER = runtime_location.BACKEND_MARKER

# The backend the user explicitly chose, written only while a DIFFERENT backend
# is installed (the chosen one could not be used here), with the reason. JSON:
# {"requested": "<backend>", "reason": "<text>"}. Kept across _clear_target, so a
# re-provision of the installed fallback does not erase the user's choice.
_CHOICE_MARKER = runtime_location.CHOICE_MARKER

# Prefix of the marker token that records the card family a build was chosen for.
_FAMILY_KEY = "for="

# Backend names a choice record may carry: every explicit --backend value.
_CHOOSABLE_BACKENDS = frozenset({"vulkan", "cuda", "sycl", "hip", "cpu", "metal",
                                 "amd-rocm"})

# Upper bound on the stored reason, in characters.
_CHOICE_REASON_MAX = 600


def _record_provisioned_backend(target: Path, backend: str,
                                build: Optional[str] = None,
                                family: Optional[str] = None) -> None:
    """Record *backend* as the one now provisioned in *target*, optionally with
    the *build* tag it came from. Best-effort: the marker only optimises the
    guard, so a write failure is non-fatal (the guard then conservatively
    re-provisions an explicit pick rather than skipping it). Written AFTER
    provisioning because _clear_target wipes the dir's files.

    Format is ``<backend>``, ``<backend> <build>`` and either one followed by
    ``for=<family>``, whitespace-separated. The build is OPTIONAL by design and
    is omitted whenever the tag is not known for free - see the call sites. A
    marker with no build reads back identically for the guard's purposes (see
    _provisioned_backend), so adding the tag needs no migration and no version
    detection. ``for=<family>`` names the card family the build was chosen for
    (the AMD family, or the CUDA line); *family* None keeps the family already
    recorded for the same backend, "" records none."""
    line = (backend or "").strip()
    if build:
        line = f"{line} {str(build).strip()}"
    if family is None and (_sl._provisioned_backend(target) or None) == (backend or "").strip():
        family = _sl._provisioned_family(target)
    if family:
        line = f"{line} {_FAMILY_KEY}{family.strip()}"
    try:
        (target / _BACKEND_MARKER).write_text(line + "\n", encoding="utf-8")
    except OSError:
        pass
    from localm import runtime_files
    try:
        runtime_files.write(target)
    except OSError as e:
        logger.warning("could not write the list of the runtime files in %s, so the "
                       "integrity check cannot compare them: %s", target, e)


def _read_marker(target: Path) -> Optional[list]:
    """The marker's whitespace-separated tokens, or None when there is no
    readable marker. One reader for both accessors below, so the two can never
    disagree about how the file is split."""
    try:
        raw = (target / _BACKEND_MARKER).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return raw.split() or None


def _provisioned_backend(target: Path) -> Optional[str]:
    """The backend last provisioned into *target*, or None if unknown (no marker
    - e.g. an install predating the marker, or a hand-placed build). 'Unknown'
    is treated conservatively by the guard: an explicit pick is re-provisioned.

    THE FIRST WHITESPACE TOKEN, never the whole file. That is what makes the
    optional build tag safe to add: "amd-rocm" and "amd-rocm b1307" both answer
    "amd-rocm", so the provision guard's ``have == want`` comparison is byte for
    byte the decision it always made. A bare .strip() of the whole file would
    have returned "amd-rocm b1307", matched no backend name, and re-provisioned
    on EVERY invocation - which on a shared box is precisely the destructive
    path the runtime-in-use refusal exists to stop. Backward and forward
    compatible by construction rather than by a version check, which is what a
    file written by releases you cannot revise needs."""
    parts = _read_marker(target)
    return parts[0] if parts else None


def _provisioned_build(target: Path) -> Optional[str]:
    """The build tag recorded alongside the backend, or None when the marker
    predates the two-token format or the tag was not knowable at provision time.

    ABSENCE IS NORMAL, never corruption: _record_provisioned_backend is
    best-effort and omits the tag whenever it is not free to obtain, so every
    reader must treat None as "not recorded" and say something honest rather
    than guess a version."""
    parts = _read_marker(target)
    tokens = [t for t in parts[1:] if not t.startswith(_FAMILY_KEY)] if parts else []
    return tokens[0] if tokens else None


def _provisioned_family(target: Path) -> Optional[str]:
    """The card family recorded with the marker (``for=<family>``), or None
    when the marker predates it or the backend does not depend on the card."""
    for token in (_read_marker(target) or [])[1:]:
        if token.startswith(_FAMILY_KEY) and len(token) > len(_FAMILY_KEY):
            return token[len(_FAMILY_KEY):]
    return None


def installed_backend() -> Optional[str]:
    """The backend actually provisioned on this box right now, or None when
    nothing is provisioned yet (a fresh install, or one that predates the
    marker).

    Public, read-only convenience for callers OUTSIDE this package that need
    "what is installed" rather than "what would be recommended fresh" -
    updater.py's own backend-preservation (an update must never silently swap
    a user to a different backend just because the hardware-recommendation
    policy changed) and the Settings page's backend display. Resolves the
    target directory the same way the provisioning code does
    (_repo_runtime_lib), so it always reads the marker the real install
    actually wrote."""
    return _sl._provisioned_backend(_sl._repo_runtime_lib())


def installed_build() -> Optional[str]:
    """The llama.cpp release tag actually provisioned on this box right now, or
    None when nothing is provisioned or the marker predates tag recording.

    Public, read-only, and the exact shape of installed_backend() above rather
    than a second mechanism: doctor and the bug reporter need "which build is on
    disk", and inferring it from library filenames is a guess, not a lookup.

    None is NORMAL and every caller must render it as "not recorded" rather than
    guessing a version. See _provisioned_build."""
    return _sl._provisioned_build(_sl._repo_runtime_lib())


def installed_runtime_identity() -> list:
    """What is provisioned in the runtime lib dir right now, as a list that
    differs whenever a provision ran there: the recorded backend and build
    (None when not recorded), then the size and modification time of the
    backend marker and of the runtime library (None for a file that cannot be
    read). Replacing one ``--from`` or ``--url`` build with another records the
    same backend and build, so the file entries are what tell them apart."""
    target = _sl._repo_runtime_lib()
    identity = [_sl._provisioned_backend(target), _sl._provisioned_build(target)]
    for path in (target / _BACKEND_MARKER, target / _sl._lib_name()):
        try:
            st = path.stat()
            identity += [st.st_size, st.st_mtime_ns]
        except OSError:
            identity += [None, None]
    return identity


def runtime_in_use_identity() -> Optional[list]:
    """What identifies the llama.cpp runtime localm loads right now (:func:`runtime_in_use`): the
    backend and build recorded in its folder (None when not recorded), then the size and
    modification time of its library. None when no runtime resolves. Raises OSError when the
    library file of the resolved runtime cannot be read, so an identity that could not be read is
    never taken for an unchanged one."""
    folder = _sl.runtime_in_use()["dir"]
    if folder is None:
        return None
    folder = Path(folder)
    st = (folder / _sl._lib_name()).stat()
    return [_sl._provisioned_backend(folder), _sl._provisioned_build(folder), st.st_size, st.st_mtime_ns]


def _record_backend_choice(target: Path, requested: Optional[str],
                           reason: Optional[str] = None) -> bool:
    """Record that the user chose *requested* and a different backend is
    installed in *target* because of *reason*. *requested* None removes the
    record (the installed backend is the user's choice, or no explicit choice
    was made). Returns False when the file could not be written or removed
    (logged at debug; the previous state is left as it was)."""
    path = target / _CHOICE_MARKER
    try:
        if not requested:
            path.unlink(missing_ok=True)
            return True
        why = " ".join(str(reason or "").split())[:_CHOICE_REASON_MAX] or None
        from localm.storekit import replace_file
        replace_file(path, json.dumps({"requested": requested, "reason": why}).encode("utf-8"))
        return True
    except OSError as e:
        logger.debug("could not update %s: %s", path, e)
        return False


def _read_backend_choice(target: Path) -> Optional[dict]:
    """The choice record in *target* as ``{"requested", "reason"}``, or None when
    there is none or it is unreadable, not JSON, or names no known backend."""
    try:
        data = json.loads((target / _CHOICE_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    requested = data.get("requested")
    if not isinstance(requested, str) or requested not in _CHOOSABLE_BACKENDS:
        return None
    reason = data.get("reason")
    reason = " ".join(reason.split())[:_CHOICE_REASON_MAX] if isinstance(reason, str) else None
    return {"requested": requested, "reason": reason or None}


def backend_choice() -> Optional[dict]:
    """The user's explicit backend choice when it is NOT the backend installed on
    this box, as ``{"requested", "reason", "installed"}``; None when the installed
    backend is the user's choice, no explicit choice is recorded, or nothing is
    installed. *reason* says why the choice is not in use, or is None when it
    was not recorded."""
    target = _sl._repo_runtime_lib()
    rec = _read_backend_choice(target)
    if rec is None:
        return None
    installed = _sl._provisioned_backend(target)
    if not installed or installed == rec["requested"]:
        return None
    return {**rec, "installed": installed}


# ggml backend library name fragments, in the order a build is identified by.
_GGML_BACKEND_FRAGMENTS = (("ggml-cuda", "cuda"), ("ggml-hip", "hip"),
                           ("ggml-sycl", "sycl"), ("ggml-vulkan", "vulkan"),
                           ("ggml-metal", "metal"))


def _backend_from_files(d: Path) -> Optional[str]:
    """The GPU backend a runtime dir ships, read from its ggml library names:
    a GPU backend name, ``cpu`` when only CPU libraries are present, or None
    when the dir cannot be read or holds no ggml library."""
    try:
        names = [p.name.lower() for p in d.iterdir() if p.is_file()]
    except OSError:
        return None
    for fragment, backend in _GGML_BACKEND_FRAGMENTS:
        if any(fragment in n for n in names):
            return backend
    return "cpu" if any("ggml" in n for n in names) else None


def runtime_in_use() -> dict:
    """The llama.cpp runtime localm loads right now, which can differ from the
    provisioned one: ``{"dir", "source", "backend"}``.

    *source* is ``"LLAMA_CPP_LIB"`` or ``"binary_dir"`` when that override
    supplies the library, ``"provisioned"`` for the runtime setup-llama
    installed, or None when no runtime resolves (then *dir* and *backend* are
    None). *backend* is the provisioned marker for a provisioned or marked dir,
    else read from the ggml library names (None when not identifiable). Never
    raises."""
    try:
        from localm.inference.backends.llamacpp._loader import explicit_lib_dir, runtime_binary_dir
        d = runtime_binary_dir()
        explicit = os.environ.get("LLAMA_CPP_LIB")
        explicit_dir = explicit_lib_dir(explicit) if explicit else None
    except Exception as e:
        logger.debug("runtime_in_use: could not resolve the runtime dir: %s", e)
        d = explicit_dir = None
    if d is None:
        return {"dir": None, "source": None, "backend": None}
    source = "provisioned"
    try:
        target = _sl._repo_runtime_lib()
        same_as_target = d.resolve() == target.resolve()
    except OSError:
        same_as_target = False
    if not same_as_target:
        source = "LLAMA_CPP_LIB" if explicit_dir is not None and explicit_dir == d else "binary_dir"
    marker = _sl._provisioned_backend(d)
    backend = marker if marker not in (None, "custom") else (_backend_from_files(d) or marker)
    return {"dir": str(d), "source": source, "backend": backend}


def _repo_runtime_lib() -> Path:
    """The runtime folder of this install (``runtime_location.runtime_lib_dir``)."""
    try:
        return runtime_location.runtime_lib_dir()
    except Exception as e:
        # The wheel is legitimately ABSENT before `setup-llama` installs it, so
        # the repo-relative fallback is correct then - do NOT hard-fail. But a
        # BROKEN install (import error other than not-found) would otherwise be
        # invisible and lead to loading stale binaries, so surface it at debug
        # level, without breaking the not-yet-installed path. Mirrors the
        # visible-fallback pattern in assets._auto_backend.
        logger.debug("localm_llama_runtime import failed (%s); "
                     "using the repo-relative runtime lib dir", e)
        return runtime_location.install_root() / "runtime" / "localm_llama_runtime" / "lib"


def _runtime_pkg_dir() -> Path:
    """The runtime wheel project dir (for `pip install -e`)."""
    return _sl._repo_runtime_lib().parent.parent


def _install_runtime_wheel(pkg_dir: Path) -> bool:
    """Install the runtime wheel editable into the active venv. Tries uv, then
    pip. Returns True on success.

    ``env`` pins uv's AND pip's caches inside the data dir (rule 4: self-contained),
    same as the plugin-extra installer (plugins/deps.py). An editable install of a
    local dir is a smaller leak than a full torch download, but build isolation still
    pulls the build backend (setuptools/wheel) into the tool's cache, and either tool
    would otherwise put it in a per-user location OUTSIDE the data dir. See
    ``config.contained_pip_env``. ``--python`` names the environment uv installs
    into, whatever folder it starts in (:func:`localm.pyinstall.placed`)."""
    # Already importable means the package ships in this install (a wheel built
    # with runtime/localm_llama_runtime in it), so its lib/ is provisioned in
    # place and there is nothing to install. Running the editable install here
    # would target site-packages itself, and `-m pip` is absent from a
    # uv-created venv. See test_runtime_wheel_install_skipped_when_importable.
    try:
        import localm_llama_runtime  # noqa: F401
        return True
    except Exception:
        pass
    env = config.contained_pip_env()
    if not _net_allowed():
        env = {**env, "UV_OFFLINE": "1", "PIP_NO_INDEX": "1"}
    last_err = ""
    uv = uv_tool.own_uv(uv_tool.install_root())
    commands = [selfcmd.module_argv("pip", "install", "-e", str(pkg_dir))]
    if uv:
        commands.insert(0, [uv, "pip", "install", "--python", sys.executable, "-e", str(pkg_dir)])
    for cmd in commands:
        try:
            cmd, placed_env, folder = pyinstall.placed(cmd, env)
        except pyinstall.InstallRefused as e:
            last_err = str(e)
            break
        try:
            r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                               env=placed_env, cwd=folder)
            if r.returncode == 0:
                return True
            # Keep the real pip/uv failure instead of discarding it, so the user
            # can see the actual cause (missing build tools, conflicting deps).
            last_err = (r.stderr or r.stdout or "").strip()
        except FileNotFoundError:
            continue
    # Surface the last failed attempt's output: full to the debug log, a trimmed
    # tail to stderr so the caller's "did not load" path has the real reason.
    if last_err:
        logger.debug("runtime wheel install failed: %s", last_err)
        tail = "\n".join(last_err.splitlines()[-8:])
        console.print(f"[yellow]Runtime wheel install failed:[/yellow]\n{tail}")
    return False


# Tracked git sentinel files living in the runtime lib dir (see
# runtime/localm_llama_runtime/lib/.gitignore, which keeps the downloaded
# native binaries out of version control). Unlike _BACKEND_MARKER, which
# _clear_target wipes and _record_provisioned_backend rewrites after every
# provision, these two are never regenerated by setup-llama: deleting them
# empties the .gitignore, so a later `git add -A`/`git add .` touching this
# directory would stage the freshly-downloaded DLLs straight into git.
_PRESERVED_TARGET_FILES = (".gitignore", ".gitkeep")

# Files _clear_target never deletes: the git sentinels and the records of the user's choice.
_KEPT_RECORDS = (_CHOICE_MARKER, runtime_location.CARDS_RECORD)
_KEPT_ON_CLEAR = frozenset((*_PRESERVED_TARGET_FILES, *_KEPT_RECORDS))


class RuntimeInUseError(Exception):
    """Something has the installed runtime open, so it cannot be replaced.

    NOT an ArtifactError and not a load failure. Those two mean a build is bad;
    this one means both builds are fine and a process is merely holding the
    files, so the response differs: a build that will not load earns the Vulkan
    fallback, this earns "close it and retry" with the existing install left
    completely intact."""

    def __init__(self, locked: list[Path], partial: bool = False):
        self.locked = list(locked)
        # True only when files were already deleted before the lock was hit (the
        # probe-to-unlink race). The install is then half cleared, and saying
        # "nothing was changed" would be a lie - so the two cases are tracked
        # apart and reported apart.
        self.partial = partial
        shown = ", ".join(sorted(p.name for p in self.locked[:6]))
        more = f" (+{len(self.locked) - 6} more)" if len(self.locked) > 6 else ""
        super().__init__(f"{len(self.locked)} runtime file(s) in use: {shown}{more}")


def _file_or_link(p: Path) -> bool:
    """Whether *p* is a file or a link that leads to no folder, also one whose file is gone."""
    return p.is_file() or (p.is_symlink() and not p.is_dir())


def _clearable_files(target: Path) -> list[Path]:
    """The files and links to files _clear_target WOULD delete, in deletion order."""
    out: list[Path] = []
    try:
        for f in target.iterdir():
            if _file_or_link(f):
                if f.name in _KEPT_ON_CLEAR:
                    continue
                out.append(f)
            elif f.is_dir() and f.name in RUNTIME_SUBDIRS:
                out.extend(p for p in f.rglob("*") if p.is_file())
    except OSError:
        pass
    return out


def _files_in_use(target: Path) -> list[Path]:
    """Of the files a provision would delete, those that cannot be replaced now.

    Probed with ``open(..., "r+b")``: it writes no bytes and creates nothing, and
    it asks the OS the exact question deletion asks. A DLL reports WRITABLE
    before ``ctypes.CDLL`` and PermissionError errno 13 after, the IDENTICAL
    error ``unlink()`` raises on the same handle, so the probe predicts the
    deletion rather than merely correlating with it.

    Naturally platform-correct with no platform test. Windows maps a loaded DLL
    without FILE_SHARE_WRITE/DELETE, so the probe refuses exactly when deletion
    would. POSIX has no mandatory locking and unlinking an open file SUCCEEDS
    (the directory entry goes, the inode lives until the last close), so there is
    no half-state to prevent there and the probe correctly finds nothing.

    An unprobeable file counts as NOT in use. This gate exists to prevent a
    destructive half-state, so an inconclusive answer must not become a new way
    to block a legitimate install."""
    locked: list[Path] = []
    for f in _clearable_files(target):
        try:
            with open(f, "r+b"):
                pass
        except PermissionError:
            locked.append(f)
        except OSError:
            # Not a "someone holds it" answer (gone, unreadable, a device). Let
            # the delete itself deal with it; _clear_target reports what remains.
            pass
    return locked


def _clear_target(target: Path) -> list[Path]:
    """Remove library files and links left by an earlier provision so a re-provision (or
    a fallback to a different backend) never mixes DLLs from two builds. Only
    touches files in the dir, plus the RUNTIME_SUBDIRS subdirectories
    _copy_blas_library_dirs and the hip library supply may have created (never
    any OTHER subdirectory) -
    and never _KEPT_ON_CLEAR (the tracked git sentinels and the choice
    record).

    RETURNS THE FILES IT COULD NOT REMOVE, and the return value is load-bearing:
    every caller must treat a non-empty result as a failed provision. Swallowing
    the OSError instead would report success on a half-cleared directory, and
    the caller would then copy a new build over the survivors and produce the
    mixed-build state this function exists to prevent."""
    left: list[Path] = []
    try:
        for f in target.iterdir():
            if _file_or_link(f):
                if f.name in _KEPT_ON_CLEAR:
                    continue
                try:
                    f.unlink()
                except OSError:
                    left.append(f)
            elif f.is_dir() and f.name in RUNTIME_SUBDIRS:
                # ignore_errors keeps rmtree from raising part-way and stranding
                # the rest of the sweep; whatever survives is reported instead.
                shutil.rmtree(f, ignore_errors=True)
                if f.exists():
                    left.extend(p for p in f.rglob("*") if p.is_file())
    except OSError:
        pass
    return left


# Seconds a replace keeps stopping this install's runtime probe daemon, which a
# running localm starts again on its next query.
_OWN_PROBE_RETRY_S = 15.0


def _updater_runtime():
    """``localm.updater_runtime``, imported when first needed."""
    from localm import updater_runtime
    return updater_runtime


def _stop_own_probes(target: Path) -> Optional[int]:
    """Stop the runtime probe daemons of this install that hold *target*
    (``updater_runtime.stop_own_probe_daemons``). None when *target* is not this
    install's runtime or a holder is anything else."""
    from localm import updater
    updater_runtime = _updater_runtime()
    root = updater.repo_root()
    try:
        if updater_runtime.runtime_lib(root).resolve() != Path(target).resolve():
            return None
    except OSError:
        return None
    return updater_runtime.stop_own_probe_daemons(target, root)


def _locked_after_stopping_own_probes(target: Path, check) -> list[Path]:
    """Call *check*, which returns the files that are in the way, until it
    returns none. While this install's own runtime probe daemon is what holds
    them it is stopped and *check* called again, for up to
    :data:`_OWN_PROBE_RETRY_S` seconds. Returns what *check* last returned; a
    holder that is anything else ends the retries at once, with nothing stopped."""
    deadline = time.monotonic() + _OWN_PROBE_RETRY_S
    stopped = False
    while True:
        locked = check()
        if not locked or time.monotonic() >= deadline:
            return locked
        n = _stop_own_probes(target)
        if n is None or (n == 0 and not stopped):
            return locked
        if n > 0:
            stopped = True
        else:
            time.sleep(0.1)


def _clear_target_or_refuse(target: Path) -> None:
    """Clear *target*, but REFUSE BEFORE DELETING ANYTHING if the runtime is in
    use. Raises RuntimeInUseError with the existing install untouched.

    Checking first is what makes the half-state unreachable rather than merely
    reported. Reporting alone (returning what could not be removed) is a real
    improvement over silence, but by the time it can report, it has already
    deleted everything it could - an honest error plus a runtime missing half its
    files. Probing first turns that into "could not update, something is using
    the runtime" with nothing lost.

    The post-clear check is not redundant: a process can open a file in the
    window between the probe and the unlink. That race leaves a half-state, which
    is why it raises the same error rather than continuing - it cannot be
    prevented here, but it must never be silent.

    This install's own runtime probe daemon is not a reason to refuse: it is
    stopped and the check or the clear repeated
    (:func:`_locked_after_stopping_own_probes`)."""
    in_use = _locked_after_stopping_own_probes(target, lambda: _sl._files_in_use(target))
    if in_use:
        raise RuntimeInUseError(in_use, partial=False)
    left = _locked_after_stopping_own_probes(target, lambda: _sl._clear_target(target))
    if left:
        raise RuntimeInUseError(left, partial=True)


def _staging_path(target: Path) -> Path:
    """Where a new build is assembled before it replaces *target*: a sibling
    ``<target>.incoming``, on the same volume so the swap is a rename."""
    from localm.update_mechanism.job import INCOMING
    return target.parent / (target.name + INCOMING)


def _replace_target(target: Path, fill):
    """Replace the runtime in *target* with what *fill* puts into an empty
    staging directory, and return what *fill* returns.

    Order: refuse when the runtime is in use, this install's own probe daemon
    aside (RuntimeInUseError, nothing touched); call ``fill(staging)``; only when
    it returns, clear *target*
    (:func:`_clear_target_or_refuse`, which keeps the choice record and the git
    sentinels) and move the staged files in. Between the two,
    ``_bundle_missing_native_deps(staging)`` adds the native dependencies the
    staged libraries need and the archive lacks, so every way of placing a
    runtime gets them. When *fill* raises (a failed or
    refused download, an archive that does not verify), the exception
    propagates and *target* is exactly as it was. The staging directory is
    removed in every case."""
    in_use = _locked_after_stopping_own_probes(target, lambda: _sl._files_in_use(target))
    if in_use:
        raise RuntimeInUseError(in_use, partial=False)
    staging = _staging_path(target)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        result = fill(staging)
        _sl._bundle_missing_native_deps(staging)
        _sl._clear_target_or_refuse(target)
        target.mkdir(parents=True, exist_ok=True)
        for entry in sorted(staging.iterdir()):
            dest = target / entry.name
            if dest.is_dir() and entry.is_dir():
                shutil.rmtree(dest)
            os.replace(entry, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return result


@contextlib.contextmanager
def staged_runtime(live: Path, into: Optional[Path] = None):
    """Provision into a folder of its own, with the runtime in *live* in use: yields
    that folder, *into* or ``<live>.incoming``, and makes this process and its children
    load the runtime in it (``LLAMA_CPP_LIB``). It starts empty but for the user's
    choice records of *live* and is removed at the end; *into* stays when the block
    succeeds, and must not exist before (FileExistsError). The caller must hold the
    provisioning lock of *live*."""
    folder = (Path(into) if into is not None
              else _staging_path(Path(os.path.realpath(live))))
    if folder.exists() and into is None:
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name in _KEPT_RECORDS:
        if (live / name).is_file():
            shutil.copy2(live / name, folder / name)
    before = os.environ.get("LLAMA_CPP_LIB")
    os.environ["LLAMA_CPP_LIB"] = str(folder / _sl._lib_name())
    done = False
    try:
        yield folder
        done = True
    except SystemExit as e:
        done = e.code in (0, None)
        raise
    finally:
        if before is None:
            os.environ.pop("LLAMA_CPP_LIB", None)
        else:
            os.environ["LLAMA_CPP_LIB"] = before
        if folder.exists() and not (done and into is not None):
            shutil.rmtree(folder, ignore_errors=True)


def engine_workers(folder: Path) -> list:
    """The pids of the model workers and card readers of this install that have a file of the
    runtime in *folder* loaded. Raises OSError."""
    from localm import procs
    held = {h["pid"] for h in _updater_runtime().holders(folder)}
    return [e.pid for e in procs.list() if e.pid in held and (
        e.purpose == "worker" or e.purpose.endswith("._vram_probe"))] if held else []


def end_engine_workers(folder: Path) -> None:
    """End the model workers and card readers of this install that have a file of the runtime
    in *folder* loaded, for up to :data:`_OWN_PROBE_RETRY_S` seconds. The localm that started
    one goes on and starts another when it needs it. Any other program is left alone."""
    from localm import install_manifest
    deadline = time.monotonic() + _OWN_PROBE_RETRY_S
    while time.monotonic() < deadline:
        try:
            own = engine_workers(folder)
        except OSError as e:
            logger.warning("could not tell which workers use the runtime in %s: %s", folder, e)
            return
        if not own:
            return
        logger.info("ending the workers %s, which have the old runtime loaded", own)
        starts = {row[0]: row[3] for row in install_manifest.list_processes() or ()}
        install_manifest.stop_tree(own, deadline, starts)


def _files_to_replace(live: Path) -> list[Path]:
    """The files of the runtime in *live* a new one replaces: :func:`_clearable_files`
    and the records kept with it."""
    return _clearable_files(live) + [live / n for n in _KEPT_RECORDS if (live / n).is_file()]


def put_in_place(live: Path, staged: Path) -> None:
    """Make the runtime provisioned in the folder *staged* the one in *live*, with the
    files moved under a record (``update_mechanism.steps``): when it fails, or this
    process ends at any moment, the runtime that was there is complete again (after
    ``steps.settle``, in the second case). *staged* is on the volume of *live*
    and is gone afterwards. A loaded file is moved aside like any other: workers of this
    install that have one end, also those that began meanwhile, and any other program goes
    on with the old one. Raises ``steps.Failed``."""
    from localm.update_mechanism import disk, mover, steps
    live = Path(os.path.realpath(live))
    live.mkdir(parents=True, exist_ok=True)
    removed = [f"{live.name}/{f.relative_to(live).as_posix()}" for f in _files_to_replace(live)]
    with steps.Work(live.parent) as work:
        disk.move(Path(staged), work.new(mover.WHOLE) / live.name, disk.Wait())
        steps.change(work, [
            lambda: end_engine_workers(live),
            lambda: steps.move_in(live.parent, work.id, mover.WHOLE, remove=removed),
            lambda: [end_engine_workers(old.parent) for old in work.path.rglob(_sl._lib_name())],
        ], whole=True)


def _exit_runtime_in_use(e: RuntimeInUseError) -> None:
    """Report a refused provision and exit non-zero. Never falls back to another
    backend: the user's chosen backend is not the problem, so silently installing
    a different one would be exactly the never-override-the-user's-choice
    mistake, dressed as a recovery."""
    console.print(f"[red]Cannot replace the installed runtime: it is in use.[/red] {e}")
    if e.partial:
        console.print("[yellow]Some files were already removed before the lock "
                      "appeared, so this install is now incomplete - re-run the "
                      "same command once nothing is using it.[/yellow]")
    else:
        console.print("[green]Your existing install was left untouched.[/green]")
    console.print("[dim]Close anything using the runtime (a running `localm serve` "
                  "or `localm gui`, a Python session that imported localm, another "
                  "setup-llama) and run the same command again.[/dim]")
    sys.exit(1)


# --------------------------------------------------------------------------- #
#  Single-flight: only ONE process may PROVISION the runtime lib dir at once   #
# --------------------------------------------------------------------------- #
# Provisioning CLEARS then REFILLS `target` (_clear_target_or_refuse + a
# download/copy). Until the GUI grew its own standalone runtime-update button,
# this ran from effectively one caller at a time: a user's own CLI invocation,
# or `localm update`'s runtime-class post-swap step (itself serialized against
# OTHER `localm update` calls by updater.py's own _apply_lock, but that lock
# knows nothing about a bare `setup-llama` run in a terminal or a second,
# independent caller like the GUI route below). Two provisions racing on the
# SAME directory is not merely slow, it is a corrupted install: both clear and
# refill it, so one process's half-written file can be read - or deleted - by
# the other's _clear_target/_copy_binaries. Same hazard, same fix shape, as
# managed_comfy_update.py's update lock: do NOT copy
# managed_comfy._remove_lock (a threading.Lock) here either - the
# GUI route spawns `setup-llama` as a CHILD PROCESS, so the contenders are
# separate interpreters and a threading.Lock would guard nothing. mkdir is
# atomic; stat-then-create is not.
_PROVISION_LOCK_OWNER = "owner.json"


class ProvisioningBusyError(Exception):
    """Another process already holds the provisioning lock."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _provision_lock_path(target: Path) -> Path:
    """Where the provisioning lock lives: a SIBLING of the runtime lib dir,
    never inside it, so this command's own directory clear can never disturb
    the lock protecting it (same reasoning as managed_comfy_update.py's
    _update_lock_path)."""
    return target.parent / (target.name + ".setup.lock")


def _provision_lock_holder_pid(lock: Path) -> Optional[int]:
    try:
        data = json.loads((lock / _PROVISION_LOCK_OWNER).read_text(encoding="utf-8"))
        pid = data.get("pid") if isinstance(data, dict) else None
        return pid if isinstance(pid, int) else None
    except (OSError, ValueError, RecursionError):
        return None


@contextlib.contextmanager
def _provisioning_lock(target: Path):
    """Cross-process, fail-fast single-flight guard around a run that mutates
    *target*. FAILS FAST rather than blocking: a provision can legitimately run
    for minutes (a download over a slow link), and a caller blocked that long
    is indistinguishable from a hang - a GUI button would spin forever with no
    way to tell the user why.

    Staleness is judged by PID LIVENESS, never elapsed time, for the same
    reason managed_comfy_update.py's lock is: the operation is unbounded, so
    any fixed timeout would eventually reclaim a LIVE holder's lock and
    recreate the exact race this exists to prevent. ``pid_alive`` is
    conservative - when it genuinely cannot tell, it returns True - so an
    uncertain answer keeps the lock rather than stealing it.

    Raises :class:`ProvisioningBusyError` with an honest reason when the lock
    cannot be acquired. Always released in ``finally``."""
    from localm.instances import pid_alive
    lock = _provision_lock_path(target)
    acquired = False
    for attempt in (1, 2):
        try:
            lock.parent.mkdir(parents=True, exist_ok=True)
            os.mkdir(str(lock))              # ATOMIC: creates or raises
            acquired = True
            break
        except FileExistsError as exc:
            pid = _provision_lock_holder_pid(lock)
            if pid is not None and not pid_alive(pid):
                # The holder is provably gone. Reclaim once, then retry the
                # atomic create - never assume the retry wins, another caller
                # may have taken it in the meantime.
                with contextlib.suppress(OSError):
                    shutil.rmtree(str(lock))
                if attempt == 1:
                    continue
                raise ProvisioningBusyError(
                    "Another setup-llama run is already provisioning the "
                    "runtime. Wait for it to finish, then try again.") from exc
            if pid is None:
                # Cannot tell who holds it: do NOT steal (that is how two
                # provisions end up interleaved). Say how to clear it by hand.
                raise ProvisioningBusyError(
                    f"A provisioning lock exists at {lock} but its owner could "
                    "not be read. If no setup-llama run is in progress, remove "
                    "that folder and try again.") from exc
            raise ProvisioningBusyError(
                f"Another setup-llama run is already provisioning the runtime "
                f"(process {pid}). Wait for it to finish, then try again.") from exc
        except OSError as e:
            raise ProvisioningBusyError(
                f"Could not take the provisioning lock at {lock}: {e}") from e
    if not acquired:
        raise ProvisioningBusyError(
            "Another setup-llama run is already provisioning the runtime. "
            "Wait for it to finish, then try again.")
    # Record who holds it, so a future caller's staleness check can ask
    # instances.pid_alive() instead of guessing from elapsed time.
    try:
        (lock / _PROVISION_LOCK_OWNER).write_text(
            json.dumps({"pid": os.getpid()}), encoding="utf-8")
    except OSError:
        pass
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(str(lock))


def _exit_provisioning_busy(e: ProvisioningBusyError) -> None:
    """Report a refused provision and exit non-zero, mirroring
    _exit_runtime_in_use: the existing install is left completely untouched
    (the lock is taken before anything is cleared), so this is honest, not
    alarming."""
    console.print(f"[red]Cannot provision the runtime right now:[/red] {e.reason}")
    sys.exit(1)
