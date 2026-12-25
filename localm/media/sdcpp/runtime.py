# SPDX-License-Identifier: AGPL-3.0-or-later
"""Installing and locating the stable-diffusion.cpp runtime.

Runtimes live under ``<LOCALM_HOME>/runtimes/sdcpp/<tag>-<backend>/``. A
directory counts as installed once it carries ``MARKER`` (written after the
runtime loaded and passed the ABI check in a worker); a backend whose load-test
failed carries ``FAILED_MARKER`` instead and is skipped by ``auto``.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
import threading
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from localm import card_code
from . import pins

MARKER = "localm-sdcpp.json"
FAILED_MARKER = "localm-sdcpp-failed.json"

BACKENDS = ("cpu", "vulkan", "cuda", "rocm", "metal")

_DOWNLOAD_STALL_TIMEOUT = 60

_VENDOR_LABEL = {"nvidia": "NVIDIA", "amd": "AMD", "intel": "Intel"}

Progress = Callable[[str], None]
Ask = Callable[[str], bool]


class ProvisionError(RuntimeError):
    """The runtime could not be installed or did not pass its load-test."""


class DownloadError(ProvisionError):
    """A download was refused, failed, or did not verify."""


#: Written in :func:`runtimes_root` when an install found Visual C++ runtime
#: DLLs absent: ``{"absent": [dll names]}``.
VC_MISSING_MARKER = ".vc-runtime-missing"


class LoadTestError(ProvisionError):
    """The runtime was fetched and does not work on this machine."""


class VcRuntimeMissingError(ProvisionError):
    """Windows lacks the Microsoft Visual C++ Redistributable the runtime needs,
    so no backend of it loads; nothing was installed."""


class SystemTooOldError(LoadTestError):
    """No build starts on this system; nothing was downloaded."""


@dataclass
class Runtime:
    """An installed runtime: its directory, backend, and the extra library
    directories its loader needs."""
    backend: str
    path: Path
    extra_dirs: list = field(default_factory=list)
    devices: list = field(default_factory=list)


def platform_key() -> Optional[str]:
    """``"windows"``, ``"linux"``, ``"macos-arm64"``, or None where upstream
    publishes no build."""
    import platform as _platform
    machine = _platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        return "windows"
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        return "linux"
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        return "macos-arm64"
    return None


_BACKEND_VENDOR = {"cuda": "nvidia", "sycl": "intel"}


def _gap_sentence(plat: Optional[str], backend: str) -> str:
    """`` <what upstream does not publish>; the Vulkan build runs on the GPU.`` for
    a vendor build upstream publishes nowhere for *plat*, else ""."""
    why = pins.UPSTREAM_GAPS.get((plat or "", _BACKEND_VENDOR.get(backend, "")))
    if not why or (plat, "vulkan") not in pins.ASSETS:
        return ""
    return f" {why}; the Vulkan build (--backend vulkan) runs on that GPU."


def available_backends(plat: Optional[str] = None) -> list[str]:
    """Backends upstream ships for *plat* (default: this machine)."""
    plat = plat if plat is not None else platform_key()
    return [b for b in BACKENDS if (plat, b) in pins.ASSETS]


def runtimes_root() -> Path:
    from localm.config import home_dir
    return home_dir() / "runtimes" / "sdcpp"


def runtime_dir(backend: str) -> Path:
    return runtimes_root() / f"{pins.TAG}-{backend}"


def _hipblas_name() -> str:
    return "hipblas.dll" if sys.platform == "win32" else "libhipblas.so"


def rocm_library_dirs() -> list[Path]:
    """Directories holding hipBLAS (and rocBLAS beside it) for the ROCm build, of
    :func:`localm.rocm_paths.rocm_runtime_dirs`. Empty when none is installed."""
    from localm.rocm_paths import rocm_runtime_dirs
    name = _hipblas_name()
    return [d for d in rocm_runtime_dirs() if any(d.glob(name + "*"))]


_detection_cache: list = []


def _detected():
    """``hwdetect.detect()``, run once per process."""
    if not _detection_cache:
        from localm import hwdetect
        _detection_cache.append(hwdetect.detect())
    return _detection_cache[0]


class Route(NamedTuple):
    """The backend ``auto`` installs and, when it is not the GPU vendor's own
    build, the sentence saying why ("" when it is)."""
    backend: str
    note: str


def _nvidia_route(plat: str, det) -> tuple[Optional[str], str]:
    if (plat, "cuda") not in pins.ASSETS:
        return None, (pins.UPSTREAM_GAPS.get((plat, "nvidia"))
                      or "stable-diffusion.cpp publishes no CUDA build for this platform")
    from localm import cuda_fit, hwdetect
    caps = det.cuda_caps or hwdetect._cuda_compute_capabilities()
    why = cuda_fit.one_build_runs(pins.CUDA_MIN_CAPABILITY, pins.CUDA_MAJOR, caps, det.cuda_driver)
    return (None, why) if why else ("cuda", "")


def _amd_route(plat: str, det) -> tuple[Optional[str], str]:
    if (plat, "rocm") not in pins.ASSETS:
        return None, "stable-diffusion.cpp publishes no ROCm build for this platform"
    from localm import hwdetect
    archs = list(det.gpu_archs)
    ordered = ([a for a in archs if a not in hwdetect.AMD_INTEGRATED_ARCHS]
               + [a for a in archs if a in hwdetect.AMD_INTEGRATED_ARCHS])
    if ordered and ordered[0] not in pins.ROCM_ARCHS.get(plat, ()):
        return None, (f"the GPU ({ordered[0]}) is not one the ROCm build has kernels for "
                      f"({', '.join(pins.ROCM_ARCHS.get(plat, ()))})")
    if det.rocm == "old":
        return None, (f"the ROCm build needs ROCm 7 or newer, and {det.rocm_version or 'an older one'} "
                      "is installed")
    if not rocm_library_dirs():
        return None, ("the ROCm build needs hipBLAS, which was not found (the ROCm libraries "
                      "in localm's environment, or a system ROCm)")
    return "rocm", ""


def route(det=None) -> Route:
    """The backend ``auto`` installs on this machine, with the reason when it is
    not the vendor's own build: metal on Apple Silicon; per GPU vendor in order,
    cuda for an NVIDIA card of compute capability 6.1 or newer where upstream
    ships a CUDA build, rocm for an AMD card the ROCm build has kernels for when
    hipBLAS is resolvable; cpu when no GPU was found; otherwise vulkan with the
    note naming what upstream does not publish or what this machine lacks."""
    plat = platform_key()
    if plat is None:
        return Route("cpu", "")
    if plat == "macos-arm64":
        return Route("metal", "")
    d = det if det is not None else _detected()
    from localm.hwdetect import driver_missing, on_nouveau
    if d.gpu_state == "none" and not on_nouveau(d):
        return Route("cpu", driver_missing(d))
    fallback = "vulkan" if (plat, "vulkan") in pins.ASSETS else "cpu"
    reasons = []
    for vendor in d.vendors:
        if vendor == "nvidia":
            backend, why = _nvidia_route(plat, d)
        elif vendor == "amd":
            backend, why = _amd_route(plat, d)
        else:
            backend, why = None, pins.UPSTREAM_GAPS.get((plat, vendor), "")
        if backend is not None:
            return Route(backend, "")
        if why:
            reasons.append(f"{_VENDOR_LABEL.get(vendor, vendor)}: {why}")
    if d.gpu_state == "unknown":
        reasons.append("the GPU list could not be read")
    note = (f"This machine's GPU runs on the {fallback.capitalize()} build. "
            + "; ".join(reasons) + ".") if reasons else ""
    return Route(fallback, note)


def recommended_backend(det=None) -> str:
    """The backend ``auto`` installs on this machine (see :func:`route`)."""
    return route(det).backend


def backend_note(det=None) -> str:
    """Why ``auto`` does not install the GPU vendor's own build here, or ""."""
    return route(det).note


def other_gpu_runtimes(det=None) -> list[str]:
    """The names of the GPU runtimes besides Vulkan this machine's GPUs can
    use where upstream ships them: ``"CUDA"`` for an NVIDIA GPU, ``"ROCm"`` for
    an AMD GPU."""
    plat = platform_key()
    d = det if det is not None else _detected()
    out = []
    if "nvidia" in d.vendors and (plat, "cuda") in pins.ASSETS:
        out.append("CUDA")
    if "amd" in d.vendors and (plat, "rocm") in pins.ASSETS:
        out.append("ROCm")
    return out


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def extra_dirs_for(backend: str) -> list[Path]:
    return rocm_library_dirs() if backend == "rocm" else []


def card_engine(folder: Path) -> Optional[card_code.Engine]:
    """What the runtime installed in *folder* can compute on; None for a backend that is not
    made for the cards of one maker, and in a folder where it is not installed yet."""
    maker = {"cuda": "nvidia", "rocm": "amd"}.get(folder.name.rpartition("-")[2])
    if maker is None or not (folder / MARKER).is_file():
        return None

    def lacks(chips: list, _driver: tuple) -> list:
        amd = pins.ROCM_ARCHS.get(platform_key() or "", ())
        return ["" if (c in amd if maker == "amd" else tuple(map(int, c.split(".")))
                       >= pins.CUDA_MIN_CAPABILITY) else "code" for c in chips]
    return card_code.Engine("pictures", maker, str(folder), lacks, (folder, *rocm_library_dirs()))


def _has_backend_device(backend: str, devices: list) -> bool:
    """Whether *devices* (``[name, description]`` pairs) include one the
    *backend* runs on: any device for ``cpu``, a device other than the CPU for
    a GPU backend."""
    if backend == "cpu":
        return bool(devices)
    return any(isinstance(d, (list, tuple)) and d and str(d[0]).strip().upper() != "CPU"
               for d in devices)


#: How much of the beginning and of the end of a file is compared to tell a damaged one from another.
_END = 4096
_ZEROS = "zeros"
_LIBRARY = re.compile(r"\.(?:dll|dylib|so)(?:\.|$)")


def _look(path: Path) -> list:
    """``[size, beginning, end]`` of a file: the sha256 of _END bytes each, or _ZEROS when
    they are nothing else."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        first = f.read(_END)
        f.seek(max(0, size - _END))
        ends = first, f.read(_END)
    return [size, *(_ZEROS if e and not e.strip(b"\0") else hashlib.sha256(e).hexdigest() for e in ends)]


def _files(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): _look(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name not in (MARKER, FAILED_MARKER)}


def _harmed(have: list, was: list) -> bool:
    """True when *have* is the installed file *was* cut short, or with only zeros at its beginning or end."""
    if have[0] < was[0]:
        return have[0] < _END or have[1] in (was[1], _ZEROS)
    return have[1] == _ZEROS != was[1] or have[1] == was[1] and have[2] == _ZEROS != was[2]


def damaged(backend: str) -> tuple[str, ...]:
    """The libraries of the runtime for *backend* that are missing or :func:`_harmed` since localm
    installed it. () when none is, when the install recorded no list, while files are being
    moved, or when one is another file than the installed one (one of the user's own)."""
    from localm.update_mechanism import steps
    d = runtime_dir(backend)
    meta = _read_json(d / MARKER) or {}
    if meta.get("tag") != pins.TAG or not isinstance(meta.get("files"), dict) or steps.unsettled(runtimes_root()):
        return ()
    lost = []
    try:
        for name, was in meta["files"].items():
            if not _LIBRARY.search(name):
                continue
            have = _look(d / name) if (d / name).is_file() else None
            if have is None or _harmed(have, was):
                lost.append(name)
            elif have != was:
                return ()
    except (OSError, TypeError, IndexError):
        return ()
    return tuple(lost)


def _carry_over(old: Path, new: Path, *, clean: bool) -> None:
    """Copy what is not of localm's making in the runtime folder *old* into *new*: a file localm
    did not install under its name, one that took the place of an installed file as ``<name>.own``,
    and with *clean* every library so. Raises :class:`ProvisionError` when one cannot be copied."""
    listed = (_read_json(old / MARKER) or {}).get("files")
    if not isinstance(listed, dict):
        return
    try:
        for name, have in _files(old).items():
            was = listed.get(name)
            if have == was or was and _harmed(have, was) and (_LIBRARY.search(name) or _ZEROS in have):
                continue
            target = new / (name if was is None and not (clean and _LIBRARY.search(name)) else f"{name}.own")
            while target.exists():
                target = target.with_name(f"{target.name}.own")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old / name, target)
    except OSError as e:
        raise ProvisionError(f"a file of yours in {old} could not be copied, so nothing was replaced: {e}") from e


def installed(backend: str) -> Optional[Runtime]:
    """The installed, load-tested runtime for *backend* at the pinned tag, or
    None, also while the files in :func:`runtimes_root` are incomplete or some are
    :func:`damaged`. A GPU runtime whose load test found only the CPU is not installed."""
    from localm.update_mechanism import steps
    if steps.unsettled(runtimes_root()):
        return None
    d = runtime_dir(backend)
    meta = _read_json(d / MARKER)
    if not meta or meta.get("tag") != pins.TAG or meta.get("backend") != backend:
        return None
    try:
        from ._binding import lib_filename
        if not (d / lib_filename()).is_file() or damaged(backend):
            return None
    except OSError:
        return None
    devices = list(meta.get("devices") or [])
    if not _has_backend_device(backend, devices):
        return None
    return Runtime(backend=backend, path=d, extra_dirs=extra_dirs_for(backend),
                   devices=devices)


# The libraries NVIDIA's Vulkan driver opens on Linux, and their packages on Debian and its
# kind and on Fedora and its kind.
_DRIVER_LIBRARIES = {"libvulkan.so.1": ("libvulkan1", "vulkan-loader"), "libGL.so.1": ("libgl1", "libglvnd-glx"),
                     "libEGL.so.1": ("libegl1", "libglvnd-egl"), "libXext.so.6": ("libxext6", "libXext")}


def missing_driver_libraries(det) -> list[str]:
    """Those of :data:`_DRIVER_LIBRARIES` that do not open on this Linux with an NVIDIA card."""
    import ctypes
    missing = []
    for name in _DRIVER_LIBRARIES if platform_key() == "linux" and "nvidia" in det.vendors else ():
        try:
            ctypes.CDLL(name)
        except OSError:
            missing.append(name)
    return missing


def _driver_packages(missing: list[str]) -> str:
    """The sentence naming the packages of the libraries *missing*, "" for none."""
    import platform
    if not missing:
        return ""
    try:
        system = platform.freedesktop_os_release()
    except OSError:
        system = {}
    kinds = f"{system.get('ID', '')} {system.get('ID_LIKE', '')}".split()
    kind = 0 if {"debian", "ubuntu"} & set(kinds) else 1 if {"fedora", "rhel", "centos"} & set(kinds) else None
    names = ", ".join(lib if kind is None else _DRIVER_LIBRARIES[lib][kind] for lib in missing)
    return (f"NVIDIA's Vulkan driver needs system packages that are not installed: {names}. Install "
            "them with your system's package manager; LocaLM then uses the card.")


def machine_now() -> list[str]:
    """The cards, the drivers, the system, the driver's missing libraries and the packages with AMD's
    libraries of this machine, as a failed load test records them; "" for what was not read."""
    import platform
    d = _detected()
    return ["\n".join(sorted(d.gpu_names.splitlines())), d.cuda_driver, d.rocm_version,
            platform.libc_ver()[1], " ".join(missing_driver_libraries(d)) or "none",
            " ".join(sorted({p.parent.name for p in rocm_library_dirs()})) or "none"]


def load_test_failed(backend: str) -> Optional[str]:
    """The recorded load-test failure for *backend* at the pinned tag (:func:`failed_before`), or None."""
    return failed_before(runtime_dir(backend), pins.TAG)


def failed_before(folder: Path, tag: str) -> Optional[str]:
    """The load-test failure of the build *tag* recorded in *folder*, or None; None also once
    the cards, a driver, its libraries or the system are others than at the test, or when it did not record them."""
    meta = _read_json(folder / FAILED_MARKER)
    if not meta or meta.get("tag") != tag or not isinstance(meta.get("machine"), list):
        return None
    now, was = machine_now(), meta["machine"]
    if len(now) == len(was) and all(n in ("", w) for n, w in zip(now, was, strict=True)):
        return str(meta.get("reason") or "load-test failed")
    return None


def resolve(choice: str = "auto") -> Optional[Runtime]:
    """The runtime to use for *choice* (``auto`` or a backend name), if installed.

    ``auto`` prefers the recommended backend, then any other installed one in
    the order vulkan, cpu."""
    choice = (choice or "auto").strip().lower()
    if choice != "auto":
        return installed(choice)
    order = [recommended_backend(), "vulkan", "cpu"]
    for b in dict.fromkeys(order):
        rt = installed(b)
        if rt is not None:
            return rt
    for b in BACKENDS:
        rt = installed(b)
        if rt is not None:
            return rt
    return None


def _download(url: str, dest: Path, on_progress: Progress, label: str) -> None:
    from localm.http_ssl import verified_urlopen
    from localm.model_manager.pull import _ssrf_resolve_final_url
    import socket
    final = _ssrf_resolve_final_url(url)
    req = urllib.request.Request(final, headers={"User-Agent": "localm-setup-sdcpp"})
    prev = socket.getdefaulttimeout()
    socket.setdefaulttimeout(_DOWNLOAD_STALL_TIMEOUT)
    last_pct = -1
    nread = 0
    try:
        with verified_urlopen(req, timeout=_DOWNLOAD_STALL_TIMEOUT) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            while True:
                chunk = r.read(256 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                nread += len(chunk)
                if total > 0:
                    pct = nread * 100 // total
                    if pct >= last_pct + 10 or pct == 100 and last_pct != 100:
                        last_pct = pct
                        on_progress(f"Downloading {label}: {pct}% of "
                                    f"{total / 1024 ** 2:.0f} MB")
    except TimeoutError as e:
        raise DownloadError(
            f"the download of {label} stalled after {nread} bytes; retry on a stable "
            "network") from e
    except OSError as e:
        raise DownloadError(f"the download of {label} failed after {nread} bytes: {e}") from e
    finally:
        socket.setdefaulttimeout(prev)


# The notice written beside the NVIDIA CUDA runtime libraries of a cudart
# bundle, which carries no license file of its own. Same text as
# localm.setup_llama.cuda.NVIDIA_CUDA_LICENSE_NOTICE (see
# test_sdcpp_nvidia_notice_matches_setup_llama).
NVIDIA_CUDA_LICENSE_NOTICE = """\
The NVIDIA CUDA runtime libraries in this folder (cudart, cuBLAS, cuBLASLt)
are proprietary NVIDIA software, not open source. They are covered by the
NVIDIA CUDA Toolkit End User License Agreement:
https://docs.nvidia.com/cuda/eula/index.html
"""

NVIDIA_CUDA_LICENSE = "LICENSE.nvidia-cuda"


def _setup():
    """The setup of the text engine, whose steps for archives and for an older Linux are used
    here too."""
    from localm import setup_llama
    return setup_llama


def _fetch_into(name: str, sha256: str, staging: Path, tmp: Path,
                on_progress: Progress) -> None:
    setup = _setup()
    arc = tmp / name
    _download(pins.asset_url(name), arc, on_progress, name)
    try:
        setup._validate_archive(arc, expected_sha256=sha256)
        setup._extract_archive(arc, staging)
    except setup.ArtifactError as e:
        raise DownloadError(f"{name}: {e}") from e
    finally:
        try:
            arc.unlink()
        except OSError:
            pass


def _flatten(staging: Path) -> None:
    """Move the files of a single top-level directory up into *staging*, for an
    archive that wraps its contents in one folder."""
    from ._binding import lib_filename
    if (staging / lib_filename()).exists():
        return
    hits = list(staging.rglob(lib_filename()))
    if len(hits) != 1:
        return
    src = hits[0].parent
    for item in list(src.iterdir()):
        shutil.move(str(item), str(staging / item.name))


def _fit_to_linux(staging: Path, say: Progress) -> None:
    """Linux: adapt the build in *staging* to a system with an older glibc and add the libraries
    this system lacks (libgomp, a newer libstdc++). Raises :class:`LoadTestError` when it cannot
    be adapted and :class:`DownloadError` when a library cannot be fetched."""
    if not sys.platform.startswith("linux"):
        return
    setup = _setup()
    try:
        setup.adapt_to_this_linux(staging, say)
        setup._bundle_missing_native_deps(staging)
    except setup.NotAdaptable as e:
        raise LoadTestError(f"the {RUNTIME_LABEL} cannot run here: {e}") from e
    except setup.ArtifactError as e:
        raise DownloadError(f"the {RUNTIME_LABEL} cannot be installed: {e}") from e


def _require_vc_runtime(staging: Path, say: Progress, ask: Optional[Ask]) -> None:
    """Windows: make sure the Microsoft Visual C++ runtime the build in
    *staging* imports is present, offering to install it through *ask* (None:
    not offered) with :func:`localm.vc_runtime.ensure`. Raises
    :class:`VcRuntimeMissingError` when a DLL of it is still absent from the
    system folder; *say* has then had the message that names it and the remedy.
    Returns when only an older version is present, and the load test decides."""
    from localm import netpolicy, vc_runtime
    marker = runtimes_root() / VC_MISSING_MARKER
    if vc_runtime.ensure(
            staging, ask=ask, say=say, refusal=netpolicy.download_refusal,
            download=lambda url, dest: _download(url, dest, say,
                                                 "the Visual C++ Redistributable")):
        _forget_vc_missing(marker)
        return
    absent = vc_runtime.absent_from_system(staging)
    if not absent:
        return
    try:
        marker.write_text(json.dumps({"absent": absent}), encoding="utf-8")
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("sdcpp runtime: could not record the missing Visual C++ runtime: %s", e)
    raise _vc_missing_error()


def _vc_missing_error() -> VcRuntimeMissingError:
    from localm import vc_runtime
    return VcRuntimeMissingError(
        f"the {RUNTIME_LABEL} needs the Microsoft Visual C++ Redistributable, which this "
        f"Windows lacks. {vc_runtime.install_hint()}")


def _vc_known_missing() -> bool:
    """Windows: whether an earlier install recorded (:data:`VC_MISSING_MARKER`)
    Visual C++ runtime DLLs that the system folder still lacks. Removes the
    record once they are present. False when there is no readable record."""
    from localm import vc_runtime
    marker = runtimes_root() / VC_MISSING_MARKER
    try:
        names = json.loads(marker.read_text(encoding="utf-8"))["absent"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return False
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        return False
    if vc_runtime.absent_names(names):
        return True
    _forget_vc_missing(marker)
    return False


def _forget_vc_missing(marker: Path) -> None:
    try:
        marker.unlink(missing_ok=True)
    except OSError as e:
        from localm.debuglog import logger
        logger.warning("sdcpp runtime: could not remove %s: %s", marker, e)


RUNTIME_LABEL = "native image and video runtime"

#: backend: the files its last repair was for, and why it is not repaired again for the
#: same files while this process runs.
_repaired: dict[str, tuple[tuple[str, ...], str]] = {}
_repair_lock = threading.Lock()


def install(backend: str, *, force: bool = False,
            on_progress: Optional[Progress] = None,
            probe: Optional[Callable[[Runtime], dict]] = None,
            ask: Optional[Ask] = None, into: Optional[Path] = None) -> Runtime:
    """Download, verify, extract and load-test the runtime for *backend*.

    Network access goes through ``netpolicy`` as an explicit download. The runtime
    is tested in a folder of its own and then moved in under a record
    (``update_mechanism.steps``); an installed one of the same build stays, also
    when the new one fails or this process ends. On a failed load-test
    ``FAILED_MARKER`` is written, unless the same build is installed and works, and
    :class:`LoadTestError` is raised. With *into* (a folder on the volume of
    :func:`runtimes_root`) the tested runtime is left there as ``<tag>-<backend>``
    and nothing of the installed ones changes. On
    Windows without the Microsoft Visual C++ Redistributable it is offered
    through *ask* (None: not offered), and :class:`VcRuntimeMissingError` is
    raised, with nothing installed, when it stays missing; with *ask* None it
    is raised before any download while the DLLs an earlier install recorded as
    absent (:data:`VC_MISSING_MARKER`) are still absent. Every progress
    message, and the failure, is also written to the debug log.
    *probe* replaces the real worker load-test (tests only)."""
    from localm.debuglog import logger
    from localm.media.runtime_files import logged
    say = logged(on_progress, "sdcpp runtime")
    try:
        return _install(backend, force=force, say=say, probe=probe, ask=ask, into=into)
    except ProvisionError as e:
        logger.info("sdcpp runtime: installing the %s runtime failed: %s", backend, e)
        raise


def _install(backend: str, *, force: bool, say: Progress,
             probe: Optional[Callable[[Runtime], dict]],
             ask: Optional[Ask] = None, into: Optional[Path] = None) -> Runtime:
    plat = platform_key()
    if plat is None or (plat, backend) not in pins.ASSETS:
        raise ProvisionError(
            f"stable-diffusion.cpp publishes no '{backend}' build for this platform "
            f"(available: {', '.join(available_backends(plat)) or 'none'})."
            f"{_gap_sentence(plat, backend)}")
    from localm.hwdetect import system_too_old
    from localm.media.runtime_files import (
        put_runtime, refused_download_message, settle_runtimes, twice)
    if into is None:
        force = settle_runtimes(runtimes_root(), ProvisionError) or force
    if not force and into is None:
        rt = installed(backend)
        if rt is not None:
            return rt
    if old := system_too_old():
        raise SystemTooOldError(f"{old} Pictures and video can still be made with ComfyUI.")
    if ask is None and sys.platform == "win32" and _vc_known_missing():
        raise _vc_missing_error()
    from localm import netpolicy
    root = runtimes_root()
    root.mkdir(parents=True, exist_ok=True)
    dest = runtime_dir(backend)
    assets = [pins.ASSETS[(plat, backend)]] + list(pins.EXTRA_ASSETS.get((plat, backend), []))
    with tempfile.TemporaryDirectory(prefix=".sdcpp-", dir=root) as tmp_s:
        tmp = Path(tmp_s)
        staging = tmp / "staging"
        staging.mkdir()
        try:
            for name, sha in assets:
                say(f"Installing the {RUNTIME_LABEL} (stable-diffusion.cpp "
                    f"{pins.TAG}, {backend}): {name}")
                _fetch_into(name, sha, staging, tmp, say)
        except netpolicy.NetworkPolicyError as e:
            raise DownloadError(refused_download_message(e)) from e
        _flatten(staging)
        _require_vc_runtime(staging, say, ask)
        if any(name.startswith("cudart-")
               for name, _sha in pins.EXTRA_ASSETS.get((plat, backend), [])):
            (staging / NVIDIA_CUDA_LICENSE).write_text(NVIDIA_CUDA_LICENSE_NOTICE,
                                                       encoding="utf-8")
        new = Runtime(backend=backend, path=staging, extra_dirs=extra_dirs_for(backend))
        try:
            _fit_to_linux(staging, say)
            say(f"Testing the {RUNTIME_LABEL} ({backend})...")
            devices = twice(lambda: _tested_devices(new, probe or _probe), LoadTestError)
        except LoadTestError as e:
            if into is None and installed(backend) is None and not damaged(backend):
                dest.mkdir(exist_ok=True)
                (dest / FAILED_MARKER).write_text(json.dumps(
                    {"tag": pins.TAG, "backend": backend, "reason": str(e.__cause__ or e),
                     "machine": machine_now()}),
                    encoding="utf-8")
            raise
        (staging / MARKER).write_text(json.dumps(
            {"tag": pins.TAG, "commit": pins.COMMIT, "backend": backend,
             "devices": devices, "files": _files(staging)}, indent=2), encoding="utf-8")
        if into is None:
            _carry_over(dest, staging, clean=force)
        put_runtime(into if into is not None else root, dest.name, staging,
                    record=into is None, error=ProvisionError,
                    busy="stop any image or video generation that is using it and retry")
    if into is not None:
        dest = Path(into) / dest.name
    rt = Runtime(backend=backend, path=dest, extra_dirs=extra_dirs_for(backend),
                 devices=devices)
    names = ", ".join(f"{n} ({desc})" for n, desc in devices)
    say(f"The {RUNTIME_LABEL} is ready ({backend}): {names}")
    return rt


def _tested_devices(rt: Runtime, probe: Callable[[Runtime], dict]) -> list:
    """The compute devices the runtime *rt* registers in a worker. Raises
    :class:`LoadTestError` when it does not load or has none of its backend's."""
    try:
        info = probe(rt)
    except Exception as e:  # noqa: BLE001
        raise LoadTestError(f"the {rt.backend} runtime did not load: {e}") from e
    devices = [list(d) for d in info.get("devices") or []]
    if not devices:
        raise LoadTestError(f"the {rt.backend} runtime loaded but found no compute device")
    if not _has_backend_device(rt.backend, devices):
        packages = _driver_packages(missing_driver_libraries(_detected())) if rt.backend == "vulkan" else ""
        raise LoadTestError(f"the {rt.backend} runtime loaded but found no {rt.backend} device, "
                            "only the CPU" + (f"\n{packages}" if packages else ""))
    return devices


def _probe(rt: Runtime) -> dict:
    from .runner import SdRunner
    return SdRunner().probe(rt.path, rt.extra_dirs)


def _say_next(backend: str, error: Exception, say: Progress, then: str = "trying the next one") -> None:
    """Say that *backend* did not work and what happens *then*; what the user can do about it,
    the second line of *error*, is a line of its own."""
    reason, _, advice = str(error).partition("\n")
    say(f"The {backend} runtime did not work here ({reason}); {then}.")
    if advice:
        say(advice)


def provision(choice: str = "auto", *, force: bool = False,
              on_progress: Optional[Progress] = None,
              probe: Optional[Callable[[Runtime], dict]] = None,
              ask: Optional[Ask] = None) -> Runtime:
    """Install (if needed) and return the runtime for *choice*.

    An explicit backend is installed or the call fails with the reason.
    ``auto`` tries the recommended backend, then vulkan, then cpu, skipping a
    backend whose load-test already failed at this tag, and reports each
    fallback through *on_progress*. A network failure, and a missing Microsoft
    Visual C++ Redistributable (offered through *ask*, see :func:`install`),
    stop the attempt."""
    say = on_progress or (lambda _m: None)
    choice = (choice or "auto").strip().lower()
    if choice != "auto":
        if choice not in BACKENDS:
            raise ProvisionError(f"unknown runtime backend {choice!r} "
                                 f"(choose from: auto, {', '.join(BACKENDS)})")
        return install(choice, force=force, on_progress=say, probe=probe, ask=ask)
    if not force:
        rt = resolve("auto")
        if rt is not None and rt.backend == recommended_backend():
            return rt
    plat = platform_key()
    order = [b for b in dict.fromkeys([recommended_backend(), "vulkan", "cpu"])
             if (plat, b) in pins.ASSETS]
    if not order:
        raise ProvisionError("stable-diffusion.cpp publishes no build for this platform.")
    if note := backend_note():
        say(note)
    errors = []
    for b in order:
        if not force and (rt := installed(b)) is not None:
            return rt
        failed = load_test_failed(b)
        if failed and not force:
            errors.append(f"{b}: {failed}")
            continue
        try:
            return install(b, force=force, on_progress=say, probe=probe, ask=ask)
        except (DownloadError, SystemTooOldError, VcRuntimeMissingError):
            raise
        except ProvisionError as e:
            errors.append(f"{b}: {e}")
            _say_next(b, e, say)
    raise ProvisionError("no stable-diffusion.cpp runtime works on this machine: "
                         + "; ".join(errors))


def _repair(choice: str, say: Progress, probe) -> Optional[Runtime]:
    """Fetch the runtime *choice* uses again when it is :func:`damaged`, once for the same files
    while this process runs. When that cannot be done, ``auto`` gets another installed runtime
    to use instead, returned; without one, and for a backend chosen by name, :class:`ProvisionError`
    says why. None in every other case. Caller must hold ``_repair_lock``."""
    order = [choice] if choice != "auto" else [recommended_backend(), "vulkan", "cpu"]
    backend = next((b for b in dict.fromkeys(order) if installed(b) or damaged(b)), None)
    if backend is None or not (lost := damaged(backend)):
        return None
    from . import shared
    names = ", ".join(lost)
    before = _repaired.get(backend)
    if before is not None and before[0] == lost:
        why = before[1]
    elif shared.free_if_idle() is None:   # its files cannot be replaced while a job uses them
        raise ProvisionError(f"The native image and video runtime is damaged (missing or incomplete: {names}) and in use, so "
                             "localm cannot replace it now. Start this job again when the other one has ended.")
    else:
        say(f"The native image and video runtime is damaged (missing or incomplete: {names}); localm downloads it again.")
        try:
            install(backend, on_progress=say, probe=probe)
        except Exception as e:  # noqa: BLE001
            why = str(e)
            if not isinstance(e, (DownloadError, VcRuntimeMissingError)):
                why = f"{why.rstrip('.')}. After a restart localm tries once more."
                _repaired[backend] = (lost, why)
        else:
            _repaired[backend] = (lost, f"The native image and video runtime is damaged again (missing or incomplete: {names}), "
                                  "although localm had downloaded it again. A virus scanner may have removed the "
                                  "files. After a restart localm tries once more.")
            return None
    other = resolve("auto") if choice == "auto" else None
    if other is None:
        raise ProvisionError(why)
    say(f"{why.rstrip('.')}. Until then localm uses the installed {other.backend} runtime.")
    return other


#: The backends of an earlier version this process tried to install again.
_tried_again: set = set()


def _had(backend: str) -> bool:
    """Whether a runtime for *backend* of another version of LocaLM is still there."""
    return any((_read_json(d / MARKER) or {}).get("backend") == backend
               for d in runtimes_root().glob(f"*-{backend}") if d != runtime_dir(backend))


def ensure(choice: str = "auto", *, on_progress: Optional[Progress] = None,
           probe: Optional[Callable[[Runtime], dict]] = None) -> Runtime:
    """The runtime a generation uses for *choice*, installing one when needed, and a
    damaged one again (:func:`_repair`).

    An explicit backend returns its installed runtime, else :func:`provision`
    installs it. ``auto`` with nothing installed calls :func:`provision`.
    ``auto`` with an installed GPU runtime returns it, unless the recommended
    backend was installed by an earlier version (:func:`_had`): that one is then
    installed, tried once while this process runs. ``auto`` with only the cpu runtime installed, on a machine whose
    recommended backend is a GPU one, installs the recommended backend (then vulkan).
    A backend whose load test failed at this tag is skipped; when the download fails or
    is refused, or none of them loads, it returns the installed runtime and reports why
    through *on_progress*. Raises :class:`ProvisionError` only when no runtime can be
    used."""
    say = on_progress or (lambda _m: None)
    choice = (choice or "auto").strip().lower()
    with _repair_lock:
        other = _repair(choice, say, probe)
    if other is not None:
        return other
    rt = resolve(choice)
    if choice != "auto":
        return rt if rt is not None else provision(choice, on_progress=say, probe=probe)
    if rt is None:
        return provision("auto", on_progress=say, probe=probe)
    best = recommended_backend()
    if best in ("cpu", rt.backend) or (rt.backend != "cpu" and not _had(best)):
        return rt
    plat = platform_key()
    order = list(dict.fromkeys([best, "vulkan"])) if rt.backend == "cpu" else [best]
    if rt.backend != "cpu":
        if best in _tried_again:
            return rt
        _tried_again.add(best)
    for b in order:
        if (plat, b) not in pins.ASSETS or load_test_failed(b):
            continue
        try:
            return install(b, on_progress=say, probe=probe)
        except DownloadError as e:
            say(f"The {b} runtime could not be downloaded ({e}); using the installed "
                f"{rt.backend} runtime.")
            return rt
        except ProvisionError as e:
            _say_next(b, e, say, "trying the next one" if b != order[-1] else
                      f"using the installed {rt.backend} runtime")
    return rt
