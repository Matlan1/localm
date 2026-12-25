# SPDX-License-Identifier: AGPL-3.0-or-later
"""NVIDIA detection, the CUDA asset line a GPU needs, the CUDA runtime libraries
fetched from PyPI on Linux, and the interactive CUDA dialogue.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional

from localm.debuglog import logger
from localm.setup_llama._common import console
from localm.setup_llama.download import _extract_archive, _validate_archive, ArtifactError
import localm.setup_llama as _sl
from localm.http_ssl import read_bounded
from localm.setup_llama.pins import (
    _CUDA_BUILDS, _CUDA_LINUX_GLIBC, _CUDA_LINUX_GLIBC_ADAPTED, _CUDA_TOOLKIT, _CUDA_UPSTREAM)

# --------------------------------------------------------------------------- #
#  NVIDIA / CUDA preflight + self-assembly                                     #
#                                                                              #
#  CUDA is the visible "peak NVIDIA performance" option, so picking it has to  #
#  LAND. The CUDA llama build needs the CUDA *runtime* libraries (cudart /     #
#  cublas) at load time. Upstream ships a self-contained                       #
#  ``cudart-llama-bin-win-cuda-<ver>`` bundle in the SAME release, so we make  #
#  CUDA work WITHOUT the user installing the full CUDA Toolkit: fetch the      #
#  build + the matching cudart bundle into the same lib dir. The one thing we  #
#  cannot self-assemble is the GPU DRIVER (a system component needing admin +  #
#  a reboot); a too-old driver is the single "you must do this part" branch.   #
# --------------------------------------------------------------------------- #

# The CUDA line used when nothing is known about the GPU. Which line a GPU gets is decided
# by pick_cuda_build from pins._CUDA_BUILDS.
_CUDA_LINE = "cuda-12"

# The CUDA lines upstream publishes an ARM64 build for, on Windows and Linux.
_ARM64_CUDA_LINES = ("cuda-13",)


# Compute-capability floor for "needs the 13.x line" (nvidia-smi's
# ``compute_cap`` query, e.g. "8.9", "12.0" - the GPU's sm/arch level, NOT the
# driver's max CUDA version). Per NVIDIA's published architecture numbers,
# Blackwell datacenter parts (B100/B200/GB100) report compute capability 10.0
# (sm_100) and Blackwell consumer/workstation parts (RTX 5090/5080/5070
# Ti/5070/5060) report 12.0 (sm_120); CUDA 12.8 was the first toolkit release
# to add Blackwell kernels. This is NOT verified against real Blackwell
# hardware (none is available here) - only the offline selection logic below
# is. >= 10.0 catches both variants and any later architecture
# without a new special case each time.
_BLACKWELL_MIN_CAP = (10, 0)


# Minimum driver-reported CUDA version ("cuda_capability") to trust each
# line's build: the X.Y of that line's pinned Windows build (pins._CUDA_TOOLKIT),
# not only its major. See test_blackwell_card_with_13x_driver_below_pinned_patch_is_not_yet_ok.
_MIN_DRIVER_CUDA = {line: tuple(int(p) for p in version.split("."))
                    for line, version in _CUDA_TOOLKIT["win"].items()}


def _ver_tuple(v: str) -> Optional[tuple]:
    # Return None (not (0,0)) on an unparseable version so an unmeasurable
    # capability reads as "unknown", never as a too-old driver we falsely block.
    try:
        return tuple(int(x) for x in str(v).split(".")[:2])
    except Exception:
        return None


def _ver(v: str) -> tuple:
    """The version *v* of localm's own tables ("12.4") as a tuple."""
    return tuple(int(x) for x in v.split("."))


def _ver_at_least(parsed: tuple, minimum: tuple) -> bool:
    """*parsed* >= *minimum*, treating a bare-major version (no minor
    component, e.g. "10" -> (10,)) as ".0". Plain tuple comparison would
    otherwise get this wrong: Python considers a tuple that is a strict
    PREFIX of another to be the smaller one regardless of the missing
    component's value, so (10,) >= (10, 0) is False even though 10 == 10.
    _ver_tuple's own contract (a bare major parses to a 1-element tuple, not
    padded) is intentional and unchanged - this is where the padding belongs,
    at the comparison, not the parse."""
    padded = parsed + (0,) * (len(minimum) - len(parsed))
    return padded >= minimum


class CudaPick(NamedTuple):
    """A CUDA build for the cards of a machine: its *line*, the CUDA version the driver must
    support for it there (empty: no build has code for the cards), and the chips of the
    cards, newest first, for which the driver *compiles* it on this machine at first use."""
    line: str
    needs: tuple
    compiles: tuple = ()


def cuda_build_on(line: str, caps: list) -> Optional[CudaPick]:
    """How the build *line* runs on cards of the compute capabilities *caps*, None when it
    has no code for one of them or is not in ``pins._CUDA_BUILDS`` for this machine.
    Machine code runs with any driver of the toolkit's CUDA major version or a newer one,
    PTX only with a driver as new as the toolkit."""
    build = _CUDA_BUILDS.get((_sl._platform_key(), _sl._machine_arch()), {}).get(line)
    if build is None:
        return None
    toolkit, code, ptx = _ver(build[0]), *([_ver(c) for c in part.split()]
                                           for part in build[1:])
    rest = [cap for cap in caps if cap not in code]
    if rest and min(rest) < min(ptx):
        return None
    return CudaPick(line, toolkit if rest else (toolkit[0], 0), tuple(sorted(rest, reverse=True)))


def pypi_libraries(target: Path) -> bool:
    """Whether the CUDA libraries of the Linux build in *target* come from PyPI and not
    from upstream's own bundle."""
    return _sl._provisioned_family(target) != _CUDA_UPSTREAM


def driver_compiles(folder: Path) -> bool:
    """Whether the NVIDIA driver compiles the CUDA build in *folder* for a card of this machine
    at the first use, and again after a driver update."""
    line = _sl._provisioned_family(folder)
    pick = cuda_build_on(line, served_caps(_sl.nvidia_preflight().caps)) if line else None
    return bool(pick and pick.compiles)


def served_caps(caps: list) -> list:
    """Those of the compute capabilities *caps* that any build of this machine has code for."""
    lines = _CUDA_BUILDS.get((_sl._platform_key(), _sl._machine_arch()), {})
    return [cap for cap in caps if any(cuda_build_on(line, [cap]) for line in lines)]


def pick_cuda_build(caps: list, driver: Optional[tuple]) -> CudaPick:
    """The build for cards of the compute capabilities *caps* with a driver that supports
    CUDA *driver* (None: not known), leaving out a card no build has code for beside another
    one: of those that run, one with machine code for every card, else for the newest ones,
    else the first; when none runs with the driver, the one that needs the oldest."""
    lines = _CUDA_BUILDS[_sl._platform_key(), _sl._machine_arch()]
    caps = served_caps(caps) or caps
    fits = [p for line in lines if (p := cuda_build_on(line, caps))]
    now = [p for p in fits if driver is None or _ver_at_least(driver, p.needs)]
    if now:
        return min(now, key=lambda p: p.compiles)
    return min(fits, key=lambda p: p.needs, default=CudaPick(_CUDA_LINE, ()))


@dataclass
class NvidiaInfo:
    """What nvidia-smi told us. Advisory only; every field may be empty."""
    present: bool = False           # an NVIDIA GPU + usable driver was found
    gpu_name: str = ""
    driver_version: str = ""
    cuda_capability: str = ""       # max CUDA the driver supports, e.g. "12.4"
    # The newest sm/arch level among the host's GPUs, e.g. "12.0" (Blackwell/sm_120).
    compute_capability: str = ""
    capabilities: list = field(default_factory=list)   # that of every GPU, as printed
    # Every GPU nvidia-smi lists, in nvidia-smi's own order:
    # [{"index", "name", "total_mib", "free_mib"}, ...].
    gpus: list = field(default_factory=list)

    @property
    def caps(self) -> list:
        """The compute capability of every GPU as (major, minor), those that parse."""
        parsed = [_ver_tuple(c) for c in self.capabilities or [self.compute_capability]]
        return [c + (0,) * (2 - len(c)) for c in parsed if c]

    @property
    def image_line(self) -> str:
        """The line of the container image for this GPU: 'cuda-13' for Blackwell and newer
        (_BLACKWELL_MIN_CAP), 'cuda-12' for the others and when the capability is unknown."""
        cap = _ver_tuple(self.compute_capability)
        if cap is not None and _ver_at_least(cap, _BLACKWELL_MIN_CAP):
            return "cuda-13"
        return "cuda-12"

    @property
    def pick(self) -> CudaPick:
        """The CUDA build for the cards and the driver of this machine: one for all cards,
        else, with a driver new enough for the :attr:`image_line`, one for the newest card. A
        card or a system that ``pins._CUDA_BUILDS`` cannot judge gets its image line."""
        line, driver = self.image_line, _ver_tuple(self.cuda_capability)
        if not self.caps or (_sl._platform_key(), _sl._machine_arch()) not in _CUDA_BUILDS:
            return CudaPick(line, _MIN_DRIVER_CUDA[line])
        pick = pick_cuda_build(self.caps, driver)
        if not self.driver_runs(pick.needs) and self.driver_runs(_MIN_DRIVER_CUDA[line]):
            newest = pick_cuda_build([max(self.caps)], driver)
            return newest if self.driver_runs(newest.needs) else pick
        return pick

    @property
    def cuda_line(self) -> str:
        """The line of :attr:`pick`."""
        return self.pick.line

    @property
    def driver_ok(self) -> bool:
        """Whether the driver is new enough for :attr:`pick`. A driver whose CUDA version is
        not known or does not parse is not held to be too old."""
        return self.driver_runs(self.pick.needs)

    def driver_runs(self, needs: tuple) -> bool:
        """Whether the driver supports CUDA *needs* (empty: no version is enough)."""
        parsed = _ver_tuple(self.cuda_capability)
        return bool(needs) and (parsed is None or _ver_at_least(parsed, needs))


def new_to_cuda(info: NvidiaInfo) -> list:
    """The names of the cards that :attr:`NvidiaInfo.pick` runs on, when the rule before
    ``pins._CUDA_BUILDS`` installed Vulkan for them: with a driver below CUDA 12.4, below 13.5
    for a newest card of :data:`_BLACKWELL_MIN_CAP` or newer, and on Linux x64 with a newest
    card below compute capability 7.5. [] for all others, and when a figure is not known."""
    cap, driver, pick = _ver_tuple(info.compute_capability), _ver_tuple(info.cuda_capability), info.pick
    if not (info.present and cap and driver and info.driver_ok) or _old_glibc():
        return []
    needed = (13, 5) if _ver_at_least(cap, _BLACKWELL_MIN_CAP) else (12, 4)
    linux = (_sl._platform_key(), _sl._machine_arch()) == ("linux", "x64")
    if _ver_at_least(driver, needed) and not (linux and not _ver_at_least(cap, (7, 5))):
        return []
    if len(info.caps) != len(info.gpus):
        return [info.gpu_name]
    runs = [(gpu["name"], cuda_build_on(pick.line, [c]))
            for gpu, c in zip(info.gpus, info.caps, strict=True)]
    return [name for name, on in runs if on and info.driver_runs(on.needs)] or [info.gpu_name]


def _nvidia_smi(*args: str) -> str:
    """Combined nvidia-smi output, or "" if it is not present/usable."""
    from localm import sysprog
    exe = sysprog.find("nvidia-smi")
    if not exe:
        return ""
    try:
        r = subprocess.run([exe, *args], capture_output=True, text=True, timeout=8)
        return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""


def _newest_capability(lines: list) -> str:
    """The highest compute capability among nvidia-smi's per-GPU *lines* (the
    first line when none parses), so one Blackwell GPU in a mixed-generation
    host selects the CUDA line that has kernels for it."""
    values = [ln.strip() for ln in lines if ln.strip()]
    known = [(v, _ver_tuple(v)) for v in values]
    known = [(v, t) for v, t in known if t is not None]
    if not known:
        return values[0] if values else ""
    return max(known, key=lambda pair: pair[1] + (0,) * (2 - len(pair[1])))[0]


def nvidia_preflight() -> NvidiaInfo:
    """Detect the NVIDIA GPU + driver, the max CUDA version the DRIVER
    supports, and the GPU's own compute capability (its architecture - e.g.
    "12.0" for Blackwell/sm_120). These are two different questions: the
    driver's version says what it CAN run; the compute capability says what
    the CARD IS, which is what decides whether the 12.x build's fatbin even
    has kernels for it (see NvidiaInfo.cuda_line).

    Never raises. Asks explicitly for the driver version, the (untruncated)
    GPU name, the compute capability and every GPU's memory. The max CUDA
    version has no query field, so it comes from the banner ("CUDA Version:
    Y"), or from ``nvidia-smi -q`` when the banner does not carry it; the
    driver version falls back to the banner the same way. A field that still
    cannot be parsed stays empty and the start of the raw output is logged at
    debug."""
    out = _sl._nvidia_smi()
    if not out.strip():
        return NvidiaInfo(present=False)
    info = NvidiaInfo(present=True)
    info.driver_version = _first_version_line(
        _sl._nvidia_smi("--query-gpu=driver_version", "--format=csv,noheader"))
    long_out = ""
    for text in (out, None):
        if text is None:
            if info.driver_version and info.cuda_capability:
                break
            long_out = _sl._nvidia_smi("-q")
            text = long_out
        if not info.driver_version:
            m = _DRIVER_VERSION_RE.search(text)
            if m:
                info.driver_version = m.group(1)
        if not info.cuda_capability:
            m = _CUDA_VERSION_RE.search(text)
            if m:
                info.cuda_capability = m.group(1)
    name = _sl._nvidia_smi("--query-gpu=name", "--format=csv,noheader").strip().splitlines()
    if name:
        info.gpu_name = name[0].strip()
    cap = _sl._nvidia_smi("--query-gpu=compute_cap", "--format=csv,noheader").strip().splitlines()
    if cap:
        info.compute_capability = _newest_capability(cap)
        info.capabilities = cap
    info.gpus = _parse_gpu_memory(_sl._nvidia_smi(
        "--query-gpu=index,name,memory.total,memory.free",
        "--format=csv,noheader,nounits"))
    missing = [label for label, value in (("driver version", info.driver_version),
                                          ("CUDA version", info.cuda_capability),
                                          ("GPU name", info.gpu_name))
               if not value]
    if missing:
        logger.debug("nvidia-smi: could not parse %s; start of its output: %r; "
                     "start of 'nvidia-smi -q': %r", ", ".join(missing),
                     out[:_RAW_LOG_CHARS], long_out[:_RAW_LOG_CHARS])
    return info


# How much raw nvidia-smi output nvidia_preflight logs when a field is missing.
_RAW_LOG_CHARS = 800

# "Driver Version: 552.22" in the banner, "Driver Version    : 552.22" in -q.
_DRIVER_VERSION_RE = re.compile(r"Driver Version[ \t]*:[ \t]*([0-9]+(?:\.[0-9]+)+)")
_CUDA_VERSION_RE = re.compile(r"CUDA Version[ \t]*:[ \t]*([0-9]+\.[0-9]+)")
_VERSION_LINE_RE = re.compile(r"[0-9]+(?:\.[0-9]+)+")


def _first_version_line(text: str) -> str:
    """The first line of *text* when it is a dotted version number, else ""
    (an error sentence from an nvidia-smi that rejects the query field)."""
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line if _VERSION_LINE_RE.fullmatch(line) else ""
    return ""


def _parse_gpu_memory(text: str) -> list:
    """``[{"index", "name", "total_mib", "free_mib"}, ...]`` from nvidia-smi's
    ``--query-gpu=index,name,memory.total,memory.free
    --format=csv,noheader,nounits`` output. A line that does not parse is
    skipped; an error sentence parses to ``[]``."""
    out = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            out.append({"index": int(parts[0]), "name": parts[1],
                        "total_mib": int(parts[2]), "free_mib": int(parts[3])})
        except ValueError:
            continue
    return out


# NVIDIA publishes its own CUDA runtime libraries (cudart, cuBLAS) as plain
# PyPI wheels - the SAME channel localm's own HF/torch backend already
# depends on for the identical libraries (recommended_torch_variant's cu126
# index, hwdetect.py). NVIDIA renamed the CUDA-13-line packages to be
# UNSUFFIXED (nvidia-cublas-cu13 etc. are now deprecated stubs pointing at
# bare nvidia-cublas) - both lines are listed explicitly so neither naming
# scheme is guessed at.
#
# NCCL is NOT included: the binary this fetches alongside
# (hybridgroup/llama-cpp-builder's Linux CUDA build, see _CUDA_LINUX_REPO) does
# not link against it - none of its shared libraries reference "libnccl". A
# different CUDA build may, so re-check the binary actually in use before
# adding nccl back.
_CUDA_RUNTIME_PYPI_PACKAGES = {
    "cuda-12": ("nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12"),
    "cuda-13": ("nvidia-cuda-runtime", "nvidia-cublas"),
}

# package -> (version, sha256 of its Linux x86_64 wheel). The wheel fetched is
# exactly this version, verified against this digest.
_CUDA_RUNTIME_PIN = {
    "nvidia-cuda-runtime-cu12": ("12.9.79",
        "25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3"),
    "nvidia-cublas-cu12": ("12.9.3.13",
        "d7d51055f161b317c7105ddaae90e71eda059026074ffef93cf7cde2886bfe72"),
    "nvidia-cuda-runtime": ("13.5.76",
        "9b23c3a1cfd00e47ab730c5f74c5ae75521feb803bf4e65b7870e8b6bbff5f13"),
    "nvidia-cublas": ("13.11.0.59",
        "f174229685d908a1c98313d1ac6c9acb7e5072d6c8c3830c237deb8ea3789ad8"),
}


def _pypi_wheel_url_and_sha(package: str) -> tuple:
    """The (url, sha256) of *package*'s pinned Linux x86_64 wheel from PyPI's
    JSON API, or (None, None) when *package* has no entry in _CUDA_RUNTIME_PIN
    or the lookup fails. The digest returned is the pin's own, so the download
    is verified against the pin and not against whatever PyPI reports. Never
    raises (mirrors _release_assets' contract: a best-effort lookup whose
    caller always has a fallback path, so a network hiccup here must not crash
    setup)."""
    pinned = _sl._CUDA_RUNTIME_PIN.get(package)
    if pinned is None:
        return None, None
    version, sha = pinned
    api = f"https://pypi.org/pypi/{package}/{version}/json"
    try:
        req = urllib.request.Request(api, headers={"Accept": "application/json",
                                                    "User-Agent": "localm-setup-llama"})
        with _sl.verified_urlopen(req, timeout=10) as r:
            data = json.loads(read_bounded(r).decode("utf-8"))
        for f in data["urls"]:
            name = str(f.get("filename", ""))
            if name.endswith(".whl") and "x86_64" in name and "linux" in name.lower():
                url = f.get("url")
                if url:
                    return url, sha
    except Exception as e:
        logger.debug("PyPI wheel lookup failed for %s (%s)", package, e)
    return None, None


def _fetch_pypi_runtime_lib(package: str, target: Path) -> int:
    """Download *package*'s Linux wheel from PyPI, verify it, and copy every
    ``.so*`` file it contains into *target* (flat - matches how the llama.cpp
    runtime dir is already laid out), with the wheel's license file beside them
    (:func:`_copy_wheel_license`). Returns the number of library files copied.
    Raises :class:`ArtifactError` on a download or validation failure, same
    contract as :func:`_fetch_and_place`, so callers decide fatal-vs-fallback
    identically for either artifact source.

    NEVER reads from any OTHER environment already on the user's machine: this
    always fetches and places a PRIVATE copy into *target*, exactly like the
    Windows cudart bundle, which is never "detected" on the user's system, only
    ever fetched fresh."""
    url, sha = _sl._pypi_wheel_url_and_sha(package)
    if url is None:
        raise ArtifactError(f"could not resolve a PyPI Linux wheel for {package!r}")
    with tempfile.TemporaryDirectory() as tmp:
        wheel = Path(tmp) / f"{package}.whl"
        dl = _sl._download(url, wheel)
        _validate_archive(wheel, expected_sha256=sha, dl=dl)   # a wheel is a zip
        ex = Path(tmp) / "x"
        _extract_archive(wheel, ex)
        n = 0
        for f in sorted(ex.rglob("*.so*")):
            if f.is_file() and not f.is_symlink():
                shutil.copy2(f, target / f.name)
                n += 1
        _copy_wheel_license(ex, package, target)
        return n


# The notice written beside NVIDIA's CUDA runtime libraries when the archive
# they came from carries no license file of its own.
NVIDIA_CUDA_LICENSE_NOTICE = """\
The NVIDIA CUDA runtime libraries in this folder (cudart, cuBLAS, cuBLASLt)
are proprietary NVIDIA software, not open source. They are covered by the
NVIDIA CUDA Toolkit End User License Agreement:
https://docs.nvidia.com/cuda/eula/index.html
"""

# The file name of that notice in a runtime folder.
NVIDIA_CUDA_LICENSE = "LICENSE.nvidia-cuda"


def _wheel_license_files(extracted: Path) -> list:
    """The license files in the ``*.dist-info`` folder of an extracted wheel,
    sorted by path."""
    return sorted(f for f in extracted.glob("*.dist-info/**/*")
                  if f.is_file() and not f.is_symlink()
                  and f.name.lower().startswith(("license", "licence")))


def _copy_wheel_license(extracted: Path, package: str, target: Path) -> list:
    """Copy the license files of the wheel extracted at *extracted* into
    *target* as ``LICENSE.<package>`` (then ``.1``, ``.2`` for more than
    one). A wheel with no license file gets :data:`NVIDIA_CUDA_LICENSE_NOTICE`
    under that name and a warning. Returns the paths written. Raises
    ``OSError``."""
    found = _wheel_license_files(extracted)
    base = f"LICENSE.{package}"
    if not found:
        logger.warning("the %s wheel carries no license file; writing a notice "
                       "naming NVIDIA's CUDA license instead", package)
        console.print(f"[yellow]Note:[/yellow] {package} carries no license file; "
                      f"{base} names NVIDIA's CUDA license instead.")
        dest = target / base
        dest.write_text(NVIDIA_CUDA_LICENSE_NOTICE, encoding="utf-8")
        return [dest]
    written = []
    for i, f in enumerate(found):
        dest = target / (base if i == 0 else f"{base}.{i}")
        shutil.copy2(f, dest)
        written.append(dest)
    return written


def write_nvidia_cuda_notice(target: Path) -> bool:
    """Write :data:`NVIDIA_CUDA_LICENSE_NOTICE` into *target* as
    :data:`NVIDIA_CUDA_LICENSE`, for an upstream cudart bundle, which carries
    no license file. Returns False, with a warning, when it cannot be
    written."""
    try:
        (target / NVIDIA_CUDA_LICENSE).write_text(NVIDIA_CUDA_LICENSE_NOTICE,
                                                  encoding="utf-8")
    except OSError as e:
        logger.warning("could not write %s into %s: %s", NVIDIA_CUDA_LICENSE, target, e)
        console.print(f"[yellow]Warning:[/yellow] could not write {NVIDIA_CUDA_LICENSE} "
                      f"beside the CUDA runtime libraries: {e}")
        return False
    return True


# The record, in a runtime dir, of the PyPI CUDA libraries fetched into it.
CUDA_RUNTIME_RECORD = ".localm-cuda-runtime.json"


def record_cuda_runtime(target: Path, cuda_line: str) -> None:
    """Record in *target* the CUDA line and the version of each PyPI CUDA library
    :func:`_fetch_cuda_runtime_libs` fetched into it. Raises ``OSError``."""
    pin = _sl._CUDA_RUNTIME_PIN
    packages = {p: pin[p][0] for p in _CUDA_RUNTIME_PYPI_PACKAGES.get(cuda_line, ())
                if p in pin}
    (target / CUDA_RUNTIME_RECORD).write_text(
        json.dumps({"line": cuda_line, "packages": packages}), encoding="utf-8")


def read_cuda_runtime(target: Path) -> Optional[dict]:
    """``{"line", "packages"}`` recorded by :func:`record_cuda_runtime` in
    *target*, or None when there is no readable record."""
    try:
        data = json.loads((target / CUDA_RUNTIME_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("packages"), dict):
        return None
    return data


def _fetch_cuda_runtime_libs(cuda_line: str, target: Path) -> int:
    """Fetch every PyPI-hosted CUDA runtime library for *cuda_line* ('cuda-12'
    or 'cuda-13') into *target*. Returns the total files copied. Raises
    ArtifactError (from the first failing package) on any failure - a
    partially-assembled CUDA runtime is worse than none, so this does not
    swallow a single package's failure and continue with the rest."""
    packages = _CUDA_RUNTIME_PYPI_PACKAGES.get(cuda_line, ())
    total = 0
    for pkg in packages:
        console.print(f"[dim]Fetching CUDA runtime library:[/dim] {pkg}")
        total += _sl._fetch_pypi_runtime_lib(pkg, target)
    try:
        record_cuda_runtime(target, cuda_line)
    except OSError as e:
        logger.warning("could not record the CUDA runtime libraries fetched into %s: %s",
                       target, e)
    return total


def _keep_choice_and_use_vulkan(reason: str, assume_yes: bool, explicit: bool = True) -> tuple:
    """CUDA cannot be used here for *reason*: say so, then install Vulkan. For an
    *explicit* cuda choice, only when the user agrees (or with *assume_yes*), and
    the CUDA choice stays recorded; exits 1 with nothing changed when the user
    declines. When auto picked cuda, Vulkan is used without asking."""
    console.print(f"  [yellow]CUDA cannot be used here:[/yellow] {reason}")
    if not explicit:
        console.print("  [green]Using Vulkan now[/green].")
        return "vulkan", False, reason
    if not assume_yes:
        _sl._flush_stdin()
        if not _sl._confirm("  Install the Vulkan build now so localm works? Your CUDA "
                             "choice is kept and shown until it can be used. "
                             "(No = stop, nothing is changed)", default=True):
            console.print("[yellow]Stopped. Nothing was changed.[/yellow] Fix the cause, "
                          "then run: localm setup-llama --backend cuda --force")
            sys.exit(1)
    console.print("  [green]Using Vulkan for now[/green]; your CUDA choice is kept. "
                  "Retry later: localm setup-llama --backend cuda --force")
    return "vulkan", False, reason


def _glibc_below(limit: tuple) -> str:
    """The glibc version of this Linux when it is older than *limit*, else ""."""
    name, version = platform.libc_ver() if _sl._platform_key() == "linux" else ("", "")
    have = _ver_tuple(version) if name == "glibc" else None
    return version if have and not _ver_at_least(have, limit) else ""


def _oldest_glibc() -> tuple:
    """The oldest glibc the CUDA builds can be made to load with on this processor."""
    return _CUDA_LINUX_GLIBC_ADAPTED if _sl._machine_arch() == "x64" else _CUDA_LINUX_GLIBC


def _old_glibc() -> str:
    """The glibc version of this Linux when the CUDA builds do not load with it, else ""."""
    return _glibc_below(_oldest_glibc())


def glibc_to_adapt_to() -> str:
    """The glibc version of this Linux when the CUDA builds have to be adapted to it, else ""."""
    return "" if _old_glibc() else _glibc_below(_CUDA_LINUX_GLIBC)


def _cuda_setup_dialogue(info: NvidiaInfo, assume_yes: bool, det=None,
                         explicit: bool = True, same_major_ok: bool = False) -> tuple:
    """Given the preflight, walk the user through making CUDA land. Returns
    ``(backend_to_provision, fetch_cudart_bundle, reason)``. *reason* is None
    when the user's CUDA choice is followed or the user switched to another
    backend themselves; otherwise it says why CUDA is not being installed, and
    the CUDA choice is kept on record.

    Branches:
      * driver new enough  -> offer the self-contained build+runtime fetch
        (default yes); declining installs vulkan and keeps the CUDA choice.
      * driver too old, or no build of the GPU's line for this CPU -> say why
        and install vulkan only when the user agrees (always with --yes); the
        CUDA choice is kept. Declining exits 1 with nothing changed. When
        *explicit* is False (auto picked cuda), vulkan is used without asking.
      * driver too old but of the line's own CUDA major, for a GPU whose chip is not
        known or has no entry in ``pins._CUDA_BUILDS``, with *same_major_ok* (re-provisioning an install that keeps its choice, as an update does)
        -> CUDA is installed and the load test decides.
      * no NVIDIA detected, hardware unknown -> confirm-continue (No switches
        to vulkan). With --yes, CUDA is attempted and the load test decides.
      * no NVIDIA detected, but *det* (the SAME hwdetect.Detection
        _warn_off_profile already computed) shows a DIFFERENT vendor is
        actually present -> name it, recommend the real policy-backed match
        for it (hwdetect.recommended_install_backend), and offer
        continue / switch to the recommendation / quit. With --yes, CUDA is
        attempted and the load test decides.
    """
    console.print("[bold]CUDA selected[/bold] (peak NVIDIA performance). "
                  "Checking your system...")
    need = info.pick.needs
    other_vendors = [v for v in (det.vendors if det else []) if v != "nvidia"]
    if info.present:
        console.print(f"  [green]OK[/green] NVIDIA GPU: {info.gpu_name or 'detected'}")
        if info.compute_capability:
            line_note = " (Blackwell)" if info.image_line == "cuda-13" else ""
            console.print(f"  [dim]Compute capability {info.compute_capability}{line_note} "
                          f"-> {info.cuda_line} line[/dim]")
        if info.cuda_capability and need:
            colour = "green" if info.driver_ok else "red"
            mark = "OK " if info.driver_ok else "no "
            console.print(f"  [{colour}]{mark}[/{colour}] Driver {info.driver_version} "
                          f"supports CUDA {info.cuda_capability} "
                          f"(need >= {need[0]}.{need[1]} for the {info.cuda_line} line)")
    elif det and "nvidia" in det.driverless:
        from localm import hwdetect
        console.print(f"  [yellow]![/yellow] {hwdetect.driver_missing(det)}")
    elif other_vendors:
        seen = "/".join(v.upper() for v in other_vendors)
        console.print(f"  [yellow]?[/yellow] Could not run nvidia-smi - this machine "
                      f"looks like [bold]{seen}[/bold], not NVIDIA.")
    else:
        console.print("  [yellow]?[/yellow] Could not run nvidia-smi - no NVIDIA driver "
                      "detected here (or it is not on PATH).")

    # A GPU whose line has no build for this CPU architecture: nothing to fetch.
    if (info.present and _sl._machine_arch() == "arm64"
            and info.cuda_line not in _ARM64_CUDA_LINES):
        return _keep_choice_and_use_vulkan(
            f"this GPU needs the {info.cuda_line} CUDA line, which has no ARM64 build "
            "(only Blackwell-class and newer GPUs do)", assume_yes, explicit)

    if info.present and not need:
        return _keep_choice_and_use_vulkan("no CUDA build has code for this card", assume_yes,
                                           explicit)

    glibc = _old_glibc()
    if glibc:
        return _keep_choice_and_use_vulkan(
            f"the CUDA builds need a Linux with glibc {'.'.join(map(str, _oldest_glibc()))} or "
            f"newer, and this one has {glibc}",
            assume_yes, explicit)

    # Driver too old: the one thing we cannot fetch for the user.
    if info.present and info.cuda_capability and not info.driver_ok:
        have = _ver_tuple(info.cuda_capability)
        if same_major_ok and have and have[0] == need[0] and not info.pick.compiles:
            console.print(f"  [yellow]![/yellow] NVIDIA driver {info.driver_version} supports "
                          f"CUDA {info.cuda_capability}; the {info.cuda_line} build targets CUDA "
                          f"{need[0]}.{need[1]}. Installing it; the load test decides whether "
                          "it runs on this driver.")
            return "cuda", True, None
        return _keep_choice_and_use_vulkan(
            f"NVIDIA driver {info.driver_version} supports CUDA {info.cuda_capability}, "
            f"but the {info.cuda_line} build needs CUDA {need[0]}.{need[1]} or newer. "
            "Update the GPU driver and reboot", assume_yes, explicit)

    # No NVIDIA detected, but the user explicitly asked for cuda: their call.
    if not info.present:
        if assume_yes:
            console.print("  [dim]--yes: installing CUDA as chosen; the load test "
                          "decides whether it can run here.[/dim]")
            return "cuda", True, None
        if not other_vendors:
            _sl._flush_stdin()
            if _sl._confirm("  Continue with CUDA anyway? (No = use Vulkan)", default=False):
                return "cuda", True, None
            return "vulkan", False, None

        # We KNOW what IS actually here - recommend the real match for it
        # rather than a hardcoded vulkan, via the SAME policy setup.bat/sh use.
        from localm import hwdetect as _hwdetect
        recommended = _hwdetect.recommended_install_backend(det)
        _sl._flush_stdin()
        console.print("    [1] Continue with CUDA anyway")
        console.print(f"    [2] Switch to {recommended} (recommended for your hardware)")
        console.print("    [3] Quit")
        pick = _sl._choose("  Pick 1-3", [("1", "Continue with CUDA anyway"),
                                         ("2", f"Switch to {recommended}"),
                                         ("3", "Quit")], "2")
        if pick == "1":
            return "cuda", True, None
        if pick == "3":
            sys.exit(1)
        return recommended, False, None

    # Driver OK (or capability unknown but a GPU is present): offer the fetch.
    console.print("  [yellow]i[/yellow] Fetching self-contained CUDA runtime bundle. [bold]No Toolkit needed[/bold].")
    if info.pick.compiles:
        console.print("  [yellow]i[/yellow] The first start with this card takes longer: the NVIDIA "
                      "driver prepares the engine for it, and once more after a driver update.")
    _sl._flush_stdin()
    if assume_yes or _sl._confirm("  Download the CUDA build + runtime now?", default=True):
        return "cuda", True, None
    kept = "; your CUDA choice is kept" if explicit else ""
    console.print(f"  [dim]Using Vulkan for now (works on your driver){kept}. Retry "
                  "later: localm setup-llama --backend cuda --force[/dim]")
    return "vulkan", False, "you declined the CUDA download"


# --------------------------------------------------------------------------- #
#  Staged CUDA runtimes (container images built on a host without a GPU)       #
# --------------------------------------------------------------------------- #

STAGED_NOTE = ".localm-cuda-staged"

# Container image tag that carries each CUDA asset line.
IMAGE_TAG_FOR_LINE = {"cuda-12": "cuda", "cuda-13": "cuda13"}

# Exit status of cuda_container_check when the staged runtime cannot be used.
CUDA_CHECK_FAILED = 3


def record_staged_cuda(target: Path, cuda_line: str) -> None:
    """Record in *target* that its CUDA runtime was fetched for *cuda_line*
    without a GPU, so its load has not been tested. Raises ``OSError`` when the
    note cannot be written: the container start check depends on it."""
    (target / STAGED_NOTE).write_text(cuda_line + "\n", encoding="utf-8")


def staged_cuda_line(target: Path) -> Optional[str]:
    """The CUDA line recorded by :func:`record_staged_cuda`, or None when
    *target* holds no staged runtime (no note, or one naming an unknown line)."""
    try:
        line = (target / STAGED_NOTE).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return line if line in _MIN_DRIVER_CUDA else None


def check_staged_cuda_runtime(target: Path, allow_no_gpu: bool = False) -> tuple:
    """Whether the staged CUDA runtime in *target* can be used on this machine.
    Returns ``(ok, lines)``: the lines to show the user either way. ``(True,
    [])`` when *target* holds no staged runtime.

    Fails when no NVIDIA GPU is visible (unless *allow_no_gpu*, which reports
    that the GPU is not in use and passes), when the GPU needs the other CUDA
    line, when the driver is too old for the staged line, and when the runtime
    does not load and register a GPU device. Never raises."""
    line = staged_cuda_line(target)
    if line is None:
        return True, []
    try:
        info = _sl.nvidia_preflight()
    except Exception as e:
        return False, [f"could not query the NVIDIA GPU: {e}"]
    if not info.present:
        if allow_no_gpu:
            return True, [f"no NVIDIA GPU is visible; the {line} runtime is not in use "
                          "(LOCALM_ALLOW_NO_GPU is set)"]
        return False, [
            "no NVIDIA GPU is visible to this container.",
            "Start it with the NVIDIA Container Toolkit installed and --gpus all "
            "(docker run --gpus all ...), or set LOCALM_ALLOW_NO_GPU=1 to start "
            "without GPU acceleration.",
        ]
    gpu = info.gpu_name or "NVIDIA GPU"
    if info.image_line != line:
        want = IMAGE_TAG_FOR_LINE[info.image_line]
        have = IMAGE_TAG_FOR_LINE[line]
        return False, [
            f"this image carries the {line} runtime ({have} tag), but {gpu} "
            f"(compute capability {info.compute_capability or 'unknown'}) needs the "
            f"{info.image_line} runtime.",
            f"Use the {want} image tag instead.",
        ]
    need = _MIN_DRIVER_CUDA[line]
    if not info.driver_runs(need):
        return False, [
            f"the host driver {info.driver_version or 'version unknown'} supports CUDA "
            f"{info.cuda_capability}, and the {line} runtime needs {need[0]}.{need[1]} "
            "or newer. Update the host NVIDIA driver."]
    try:
        ok, detail = _sl._native_gpu_loads_ok()
    except _sl.LoadTestNotRun as e:
        return False, [str(e)]
    if not ok:
        return False, [f"the {line} runtime did not load for {gpu}: {detail}"]
    return True, [f"CUDA runtime ({line}) loaded for {gpu}"]


def _check_image_record(target: Path) -> tuple:
    """When LOCALM_IMAGE_BACKEND names a CUDA image, require *target* to hold the
    staged-runtime record for that image's line. Returns ``(ok, lines)``; ``(True,
    [])`` outside a CUDA image."""
    tag = os.environ.get("LOCALM_IMAGE_BACKEND", "")
    expected = next((line for line, name in IMAGE_TAG_FOR_LINE.items() if name == tag), None)
    if expected is None:
        return True, []
    found = staged_cuda_line(target)
    if found == expected:
        return True, []
    return False, [
        f"the {tag} image's CUDA runtime record in {target} is "
        f"{'missing or unreadable' if found is None else 'for ' + found}, "
        f"expected {expected}. The image is damaged; pull it again."]


def cuda_container_check() -> int:
    """Entrypoint hook: run :func:`check_staged_cuda_runtime` for this install's
    runtime directory, print the outcome to stderr, and return 0 when the
    container may start or :data:`CUDA_CHECK_FAILED`. LOCALM_ALLOW_NO_GPU=1
    lets a container without a GPU start."""
    target = _sl._repo_runtime_lib()
    allow = os.environ.get("LOCALM_ALLOW_NO_GPU", "") == "1"
    ok, lines = _check_image_record(target)
    if ok:
        ok, lines = check_staged_cuda_runtime(target, allow_no_gpu=allow)
    for index, text in enumerate(lines):
        refusal = "refusing to start: " if index == 0 and not ok else ""
        print(f"localm: {refusal}{text}", file=sys.stderr)
    return 0 if ok else CUDA_CHECK_FAILED
