# SPDX-License-Identifier: AGPL-3.0-or-later
"""Best-effort accelerator detection for install-time and run-time backend choice.

Pure stdlib, and NEVER raises: detection is advisory, so a probe that fails just
contributes nothing. ``detect()`` reports which GPU vendors are present and the
recommended llama.cpp backend.

Backend-selection policy - the best-performing backend this hardware actually
has, checked against what can genuinely be provisioned or is already present (a
self-contained bundle, an already-installed vendor toolkit, or a real prebuilt
binary this machine can run), before falling back to vulkan:
  * NVIDIA, any OS -> ``cuda``: llama.cpp ships a self-contained cudart bundle
    for both Windows and Linux (setup-llama fetches the CUDA runtime libraries
    itself, no Toolkit needed - see ``_provision_backend``'s cuda branch and
    ``NvidiaInfo.cuda_line`` for the architecture-aware build-line pick), so
    CUDA is out-of-the-box and the fastest path on NVIDIA regardless of
    platform. setup-llama's load-test plus vulkan fallback
    (``_provision_with_fallback``) covers a bad guess on any platform.
  * AMD, any OS -> ``hip`` when a working system ROCm/HIP toolkit is DETECTED
    present (``_rocm_toolkit_present`` - the same ``rocminfo``/``rocm-smi``/
    ``/opt/rocm`` signal ``detect()`` probes for vendor identification), else
    ``vulkan``. ``hip`` is a real downloadable prebuilt binary on both platforms
    (``setup_llama._BACKEND_ASSETS``). On Windows a card of a family in
    ``AMD_ROCM_FAMILIES`` (RX 6000 / 7000 / 9000) takes the self-contained
    ``amd-rocm`` bundle regardless, since it needs no system toolkit at all and
    so beats ``hip`` even when both are viable.
  * Intel, Windows -> ``sycl``: the Windows SYCL build is self-contained
    (bundles the whole oneAPI/Level-Zero runtime, only the GPU driver is
    needed). Intel, Linux -> ``vulkan``: the Linux SYCL build needs a separate
    system oneAPI install.
    "Intel" here includes integrated graphics (Iris Xe, UHD, built-in Arc), not
    only discrete Arc/Battlemage cards - see ``detect()``'s vendor matching.
  * ``vulkan`` is the ONE catch-all for a GPU with no better path detected as
    actually runnable here (AMD with no ROCm/HIP toolkit found; any
    mixed/unrecognised box).
  * ``cpu`` when no GPU is detected.

Detection is conservative: a missing tool or an unparseable name means
"unknown", never a crash and never a wrong-vendor claim.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass, field
from pathlib import Path

from localm import sysprog

VENDORS = ("nvidia", "amd", "intel")

# CPU architectures, as machine_arch() names them, that setup-llama can fetch a
# prebuilt llama.cpp build of each backend for, per platform key ("win32",
# "linux", "darwin"). A backend missing for an architecture has no build there:
# setup-llama refuses it and recommended_install_backend() never picks it.
PREBUILT_ARCHES: dict[str, dict[str, tuple[str, ...]]] = {
    "win32": {
        "cpu": ("x64", "arm64"),
        "vulkan": ("x64", "arm64"),
        "cuda": ("x64", "arm64"),
        "sycl": ("x64",),
        "hip": ("x64",),
        "amd-rocm": ("x64",),
    },
    "linux": {
        "cpu": ("x64", "arm64", "s390x"),
        "vulkan": ("x64", "arm64"),
        "cuda": ("x64", "arm64"),
        "sycl": ("x64",),
        "hip": ("x64",),
    },
    "darwin": {
        "cpu": ("arm64", "x64"),
        "metal": ("arm64",),
    },
}


def platform_key() -> str:
    """``"win32"``, ``"darwin"``, or ``"linux"`` for every other platform."""
    if sys.platform == "win32":
        return "win32"
    if sys.platform == "darwin":
        return "darwin"
    return "linux"


def machine_arch() -> str:
    """The CPU architecture of THIS Python process, named the way llama.cpp
    release asset names spell it: ``"x64"``, ``"arm64"``, ``"s390x"``, ``"x86"``
    or ``"arm"`` for a 32-bit interpreter, else the lowercased machine name.

    Reads the machine part of the interpreter's own build tag
    (``sysconfig.get_platform()``, e.g. ``win-amd64``, ``linux-aarch64``,
    ``macosx-11.0-arm64``), so an x64 Python emulated on an ARM64 Windows
    machine is ``"x64"``. A universal macOS build reads ``platform.machine()``
    instead, which reports the emulated architecture under Rosetta 2. A 32-bit
    interpreter maps to its 32-bit name."""
    plat = sysconfig.get_platform().lower()
    machine = "x86" if plat == "win32" else plat.rsplit("-", 1)[-1]
    if machine in ("universal2", "universal", "intel", "fat", "fat3", "fat64"):
        machine = platform.machine().lower()
    arch = {"x86_64": "x64", "amd64": "x64", "x64": "x64",
            "aarch64": "arm64", "arm64": "arm64",
            "i386": "x86", "i686": "x86",
            "armv7l": "arm", "armv8l": "arm", "armv6l": "arm"}.get(machine, machine)
    if sys.maxsize <= 2**32:
        arch = {"x64": "x86", "arm64": "arm"}.get(arch, arch)
    return arch


def has_prebuilt(backend: str, plat: str | None = None, arch: str | None = None) -> bool:
    """Whether setup-llama can fetch a prebuilt *backend* build for *plat* and
    *arch* (default: this machine, per platform_key() and machine_arch())."""
    plat = plat if plat is not None else platform_key()
    arch = arch if arch is not None else machine_arch()
    return arch in PREBUILT_ARCHES.get(plat, {}).get(backend, ())


def prebuilt_backends(plat: str | None = None, arch: str | None = None) -> list[str]:
    """Every backend has_prebuilt() accepts for *plat* and *arch*, in
    PREBUILT_ARCHES order."""
    plat = plat if plat is not None else platform_key()
    arch = arch if arch is not None else machine_arch()
    return [b for b, arches in PREBUILT_ARCHES.get(plat, {}).items() if arch in arches]


@dataclass
class Detection:
    """What was found, and a LEGACY backend guess (see ``recommended``)."""
    vendors: list = field(default_factory=list)   # subset of VENDORS, in priority order
    # LEGACY. Holds only "vulkan" or "cpu" and cannot express "cuda",
    # "amd-rocm" or "metal". Call recommended_install_backend() instead.
    recommended: str = "cpu"
    source: str = ""                               # how we decided (for messaging)
    gpu_names: str = ""                            # raw adapter name(s), lowercased

    # Whether the adapter enumeration ran. False means the question was never
    # answered, which is not the same as "it answered and found no GPU".
    probe_ok: bool = True
    probe_error: str = ""                          # short reason when probe_ok is False

    @property
    def has_gpu(self) -> bool:
        return bool(self.vendors)

    @property
    def gpu_state(self) -> str:
        """``"found"`` | ``"none"`` | ``"unknown"`` - the three outcomes this
        module can genuinely distinguish, kept apart because they need different
        responses.

        ``has_gpu`` is a BOOLEAN and cannot express the third: it reads False
        both for a box with no GPU and for a box that could not be asked, so a
        caller branching on it treats an unanswered probe as proof of absent
        hardware. Prefer this property over ``has_gpu`` anywhere the answer is
        shown to a user or recorded in a diagnostic.

        A vendor found by a tool that DID answer (nvidia-smi / rocm-smi /
        rocminfo on PATH) is positive proof and stays ``"found"`` even when the
        adapter-name enumeration failed.

        NOT the same vocabulary as ``discover.GPU_PROBE_OK`` / ``_TIMEOUT`` /
        ``_BUSY`` / ``_INCONCLUSIVE``, and not shared with it: that one describes
        the RUNTIME torch/nvidia-smi device enumeration (an outcome per probe
        attempt), this one the INSTALL-TIME adapter-name detection (a conclusion
        about the machine). They cannot be unified: this module is pure stdlib,
        because ``setup.sh`` and ``setup.bat`` invoke it via
        ``python -m localm.hwdetect``, while ``discover`` imports ``localm.vram``
        and ``model_manager``."""
        if self.vendors:
            return "found"
        return "none" if self.probe_ok else "unknown"


def _run_ok(cmd: list) -> tuple[str, bool]:
    """Run *cmd*; return (combined stdout+stderr, ran_to_completion).

    The flag reports exactly one thing: the process STARTED, did not time out,
    and exited 0. It is not a claim that the OUTPUT is trustworthy - powershell
    in particular can exit 0 having written a cmdlet error to stderr, which this
    function still returns as text, and ``detect``'s substring matching
    tolerates that. A *cmd* whose program is None (not installed) did not run."""
    if not cmd or not cmd[0]:
        return "", False
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
    except Exception:
        return "", False
    return (r.stdout or "") + (r.stderr or ""), r.returncode == 0


def _run(cmd: list) -> str:
    """Run *cmd* and return combined stdout+stderr, or "" on any failure.

    A thin wrapper over ``_run_ok``, so both share one subprocess result."""
    return _run_ok(cmd)[0]


def _win_gpu_names() -> tuple[str, bool]:
    """Names of the Windows display adapters (lowercased), best-effort, plus
    whether either enumeration tool actually answered.

    ``ok`` is True when EITHER tool ran to completion: powershell exiting 0 with
    no adapters is a real answer ("this box has none"), so a subsequent wmic
    failure must not downgrade it."""
    out, ok = _run_ok([
        sysprog.find("powershell"), "-NoProfile", "-Command",
        "Get-CimInstance Win32_VideoController | "
        "Select-Object -ExpandProperty Name",
    ])
    if not out.strip():
        out, wmic_ok = _run_ok([sysprog.find("wmic"), "path", "win32_VideoController", "get", "name"])
        ok = ok or wmic_ok
    return out.lower(), ok


def _linux_gpu_names() -> tuple[str, bool]:
    """Names of Linux PCI display controllers (lowercased), best-effort, plus
    whether ``lspci`` actually answered (it is absent on plenty of minimal
    installs and containers, where "no display controllers" would be a fabricated
    answer rather than a measured one)."""
    out, ok = _run_ok([sysprog.find("lspci")])
    return "\n".join(
        ln for ln in out.lower().splitlines()
        if "vga" in ln or "3d controller" in ln or "display" in ln
    ), ok


def detect() -> Detection:
    """Detect GPU vendors present and recommend a default llama.cpp backend.

    Never raises. Vendor order in the result is priority order (nvidia, amd,
    intel) for picking a vendor-optimized backend if the user opts in.

    An enumeration that could not RUN is reported as such (``probe_ok`` False,
    ``gpu_state`` "unknown") instead of being rendered as "no GPU found". The
    recommendation is unchanged in that case - ``cpu`` remains the only safe
    default when nothing is known - but the caller can now tell a measured
    absence from an unanswered question, which is the difference between "this
    box has no GPU" and "we never got to look"."""
    found: list = []

    if sys.platform == "win32":
        names, probe_ok = _win_gpu_names()
        if "nvidia" in names or shutil.which("nvidia-smi"):
            found.append("nvidia")
        if "radeon" in names or "amd " in names or " amd" in names or shutil.which("rocm-smi"):
            found.append("amd")
        if ("intel(r) arc" in names or "intel arc" in names or "arc graphic" in names
                or ("intel" in names and "graphics" in names)):
            found.append("intel")
        src = "win32 video controllers"
    elif sys.platform == "darwin":
        # Apple Silicon: the GPU is integrated and driven via Metal, which the
        # official llama.cpp macos-arm64 build targets directly.
        machine, uname_ok = _run_ok([sysprog.find("uname"), "-m"])
        machine = machine.strip().lower()
        if "arm64" in machine:
            return Detection(vendors=["apple"], recommended="metal", source="apple silicon")
        if not uname_ok:
            # uname could not answer, so the architecture is unknown rather than
            # Intel. Same cpu default, honest label.
            return Detection(vendors=[], recommended="cpu", source="macos, arch unknown",
                             probe_ok=False, probe_error="uname did not run")
        return Detection(vendors=[], recommended="cpu", source="macos intel")
    else:
        names, probe_ok = _linux_gpu_names()
        if shutil.which("nvidia-smi") or "nvidia" in names:
            found.append("nvidia")
        rocm_dir = Path("/opt/rocm").is_dir()    # hygiene-ok: generic ROCm system path
        if (shutil.which("rocminfo") or shutil.which("rocm-smi")
                or rocm_dir or "amd/ati" in names or "radeon" in names):
            found.append("amd")
        if "intel" in names:
            found.append("intel")
        src = "lspci / driver tools"

    # Priority order, de-duplicated.
    ordered = [v for v in VENDORS if v in found]
    recommended = "vulkan" if ordered else "cpu"
    # probe_ok/probe_error describe the enumeration, not the conclusion, and are
    # recorded even when shutil.which identified a vendor anyway. gpu_state
    # resolves the two into an answer.
    return Detection(vendors=ordered, recommended=recommended, source=src,
                     gpu_names=names, probe_ok=probe_ok,
                     probe_error=("" if probe_ok
                                  else "the display-adapter enumeration did not run"))


def _rocm_toolkit_present() -> bool:
    """Whether a working system ROCm/HIP toolkit is installed on THIS machine,
    independent of GPU-name matching - the SAME signal ``detect()`` probes
    (``rocminfo``/``rocm-smi`` on both platforms, ``/opt/rocm`` on Linux) to
    decide "is amd present", factored out so ``recommended_install_backend()``
    can act on it directly. The ``hip`` llama.cpp backend is a real downloadable
    prebuilt binary on both platforms (see ``setup_llama._BACKEND_ASSETS``) that
    NEEDS this toolkit present to load. Best-effort like the rest of this module
    - False on any failure, never raises."""
    try:
        if shutil.which("rocminfo") or shutil.which("rocm-smi"):
            return True
        if sys.platform != "win32" and Path("/opt/rocm").is_dir():  # hygiene-ok: generic ROCm system path
            return True
    except Exception:
        return False
    return False


#: The AMD GPU families the self-contained ``amd-rocm`` build covers: the
#: ``amd_gfx_family()`` name -> (adapter-name marker, RX series number, lemonade-sdk
#: asset tag). Most recent family first, so "rx 9" and "rx 7" win over "rx 6".
#: ``setup_llama.pins._AMD_ROCM_ASSET_TAG`` is derived from it, the install
#: recommendation and the ``amd-rocm`` menu label read it, and
#: tests/test_setup_amd_rocm_families.py fails when a family is missing from any.
AMD_ROCM_FAMILIES: dict[str, tuple[str, str, str]] = {
    "gfx120x": ("rx 9", "9000", "gfx120X"),
    "gfx110x": ("rx 7", "7000", "gfx110X"),
    "gfx103x": ("rx 6", "6000", "gfx103X"),
}


def amd_gfx_family(names: str) -> str:
    """Best-effort AMD GPU family from the adapter name, used to pick the
    amd-rocm build and a Windows PyTorch ROCm wheel source. Coarse and
    conservative - an unrecognised AMD card returns "". The families are
    ``AMD_ROCM_FAMILIES``: "gfx120x" (RDNA4, RX 9000), "gfx110x" (RDNA3, RX 7000)
    and "gfx103x" (RDNA2, RX 6000), checked most-recent first.
    RDNA1 (RX 5000) and older return "" - no current prebuilt Windows ROCm wheel.
    """
    n = names or ""
    for family, (marker, _series, _tag) in AMD_ROCM_FAMILIES.items():
        if marker in n:
            return family
    return ""


def amd_rocm_label(family: str = "") -> str:
    """The menu label of the ``amd-rocm`` backend for *family*, or for every
    family in ``AMD_ROCM_FAMILIES`` when *family* is not one of them."""
    fam = AMD_ROCM_FAMILIES.get(family)
    if fam is not None:
        return f"AMD RX {fam[1]} ({fam[2]}), self-contained"
    rows = sorted(AMD_ROCM_FAMILIES.values(), key=lambda v: v[1])
    series = "/".join(v[1] for v in rows)
    tags = "/".join(v[2].removeprefix("gfx") for v in rows)
    return f"AMD RX {series} (gfx{tags}), self-contained"


def recommended_install_backend(det: Detection | None = None) -> str:
    """The backend the INSTALLER should provision by default - the ONE policy both
    setup.bat and setup.sh call:
      * Apple Silicon                         -> metal
      * no GPU                                -> cpu
      * NVIDIA, any OS                        -> cuda      (llama.cpp ships a
        self-contained cudart bundle on both Windows and Linux, so it is
        out-of-the-box with no CUDA Toolkit on either, and setup-llama's driver
        preflight + load-test fall back to vulkan if the driver is too old or the
        build fails to load)
      * AMD, Windows, a family in AMD_ROCM_FAMILIES (RX 6000 / 7000 / 9000)
                                              -> amd-rocm  (self-contained build of
        that family; needs no system toolkit at all, so it wins even when a system
        ROCm install is ALSO present)
      * AMD, any OS, elsewhere, WITH a working system ROCm/HIP toolkit detected
        (see ``_rocm_toolkit_present``)       -> hip       (a real downloadable
        prebuilt binary on both platforms - see ``setup_llama._BACKEND_ASSETS`` -
        that needs this toolkit to load on Linux; covers Linux AMD and a Windows
        AMD card of a family outside AMD_ROCM_FAMILIES)
      * AMD, any OS, elsewhere, WITHOUT a detected toolkit -> vulkan (the vendor
        path cannot run here)
      * Intel, Windows                        -> sycl      (self-contained -
        bundles the whole oneAPI/Level-Zero runtime, only the GPU driver is
        needed. Works on integrated GPUs as well as discrete Arc/Battlemage)
      * Intel, Linux                          -> vulkan    (the Linux sycl
        build needs a separate system oneAPI install, so it stays an explicit
        opt-in menu pick)
    The self-contained ROCm bundle is Windows only; self-contained CUDA is
    both-OS, so only the AMD case is narrowed to Windows.

    A pick with no prebuilt build for this machine's CPU architecture (see
    ``has_prebuilt``) becomes vulkan when that has one, else cpu: an Intel Mac
    stays on cpu, and an s390x box with an NVIDIA card gets cpu. On an architecture with
    no build at all (riscv64, a 32-bit interpreter) the answer is cpu, which
    setup-llama then refuses, naming ``--from``."""
    d = det or detect()
    choice = _hardware_install_backend(d)
    if choice == "cuda" and machine_arch() == "arm64" and _arm64_cuda_build_excluded():
        choice = "vulkan"
    if has_prebuilt(choice):
        return choice
    return "vulkan" if has_prebuilt("vulkan") else "cpu"


def _hardware_install_backend(d: Detection) -> str:
    """recommended_install_backend()'s pick for *d* before the CPU-architecture
    check."""
    if "apple" in d.vendors:
        return "metal"
    if not d.has_gpu:
        return "cpu"
    if "nvidia" in d.vendors:
        return "cuda"
    if d.vendors == ["amd"]:
        if sys.platform == "win32" and amd_gfx_family(d.gpu_names) in AMD_ROCM_FAMILIES:
            return "amd-rocm"
        if _rocm_toolkit_present():
            return "hip"
    if d.vendors == ["intel"] and sys.platform == "win32":
        return "sycl"
    return "vulkan"


def recommended_torch_variant(backend: str, det: Detection | None = None) -> str:
    """The PyTorch variant the INSTALLER should provision for the HuggingFace /
    transformers backend, given the user's chosen llama.cpp *backend* and the
    detected hardware. Returns "cuda" | "rocm" | "xpu" | "none". Both setup.bat and
    setup.sh call this (via ``python -m localm.hwdetect torch <backend>``) AFTER the
    backend pick, so the GGUF runtime choice and the HF torch choice stay coherent.

    The chosen BACKEND drives this, not the detected vendor alone: a user who
    picks the vendor-neutral ``vulkan`` runtime on an AMD box has stepped OFF the
    ROCm path, so ROCm torch is never forced on them. Policy:

      * ``cuda`` backend           -> cuda   (the user asked for the NVIDIA path)
      * ``amd-rocm`` / ``hip``     -> rocm   (the user asked for the AMD path)
      * ``sycl`` backend           -> xpu    (explicit Intel GGUF pick -> Intel HF torch)
      * ``cpu`` backend            -> none   (no GPU; HF torch is opt-in, see installer)
      * ``vulkan`` / ``own`` / other -> cuda when an NVIDIA GPU is present, xpu when an
                                       Intel GPU is present (both clean pip wheels that
                                       self-provision their runtime; the xpu wheels carry
                                       the oneAPI runtime), else none. NEVER rocm on a
                                       vendor-neutral pick.

    "none" means the installer SKIPS the heavy torch stack and tells the user how to add
    CPU / CUDA / ROCm / Intel-XPU torch themselves."""
    b = (backend or "").strip().lower()
    if b == "cuda":
        return "cuda"
    if b in ("amd-rocm", "rocm", "hip"):
        return "rocm"
    if b == "sycl":
        return "xpu"          # explicit Intel GGUF pick -> Intel HF torch (xpu)
    if b == "cpu":
        return "none"
    # Vendor-neutral runtime choice: route the HF torch by the detected GPU.
    # NVIDIA -> cuda, Intel -> xpu, never rocm. No GPU signal -> none.
    d = det or detect()
    if "nvidia" in d.vendors:
        return "cuda"
    if "intel" in d.vendors:
        return "xpu"
    return "none"


# PyTorch wheel index URLs by variant, shared by setup.bat and setup.sh.
# cu126 is the broadly-compatible CUDA line; cuda-blackwell is needed for
# Blackwell-and-newer architectures; xpu is Intel; rocm-linux is upstream.
# AMD-on-Windows (both gfx103X and gfx110X/gfx120X) resolves per gfx family in
# torch_pip_args, NOT through this table - see _AMD_ROCM_WIN_* below.
_TORCH_INDEX = {
    "cuda": "https://download.pytorch.org/whl/cu126",
    "cuda-blackwell": "https://download.pytorch.org/whl/cu130",
    "xpu": "https://download.pytorch.org/whl/xpu",
    "rocm-linux": "https://download.pytorch.org/whl/rocm6.2",
    "cpu": "https://download.pytorch.org/whl/cpu",
}

_FLA_CORE_LINUX_CUDA = "fla-core==0.6.0"
# uv's `--torch-backend` values for the same variants. See
# test_torch_backend_avoids_the_setuptools_conflict_index_url_hits.
_TORCH_BACKEND = {
    "cuda": "cu126",
    "cuda-blackwell": "cu130",
    "xpu": "xpu",
    "rocm-linux": "rocm6.2",
    "cpu": "cpu",
}

# AMD's Windows ROCm wheels: one PEP 503 index per GPU family, each publishing the
# same torch release with its family's rocm-sdk-libraries package and torch's
# dependencies, so an install of them uses that index alone. The `gpu` extra
# in pyproject.toml pins the same three versions for gfx103X;
# scripts/bump_amd_wheels_pin.py moves both. See
# test_every_amd_windows_torch_pin_matches_hwdetect.
_AMD_ROCM_WIN_INDEX = {"gfx103x": "https://repo.amd.com/rocm/whl/gfx103X-all/",
                       "gfx110x": "https://repo.amd.com/rocm/whl/gfx110X-all/",
                       "gfx120x": "https://repo.amd.com/rocm/whl/gfx120X-all/"}
_AMD_ROCM_WIN_TORCH = "torch==2.11.0+rocm7.13.0"
_AMD_ROCM_WIN_TORCHVISION = "torchvision==0.26.0+rocm7.13.0"
_AMD_ROCM_WIN_TORCHAUDIO = "torchaudio==2.11.0+rocm7.13.0"
_AMD_ROCM_WIN_SDK = "7.13.0"

# Mirrors setup_llama._BLACKWELL_MIN_CAP. Data-center Blackwell is compute
# capability 10.x and consumer/workstation Blackwell is 12.x, so (10, 0) is the
# lower bound covering both.
_CUDA_BLACKWELL_MIN_CAP = (10, 0)


def _cuda_compute_capabilities() -> list:
    """Every NVIDIA GPU's compute capability on this machine, as comparable
    tuples (one per card; multi-GPU boxes report one line per device).
    Best-effort like the rest of this module - [] on any failure, never raises.
    A small local probe (mirroring setup_llama.nvidia_preflight's own nvidia-smi
    query) rather than an import from setup_llama: this module runs standalone
    via ``python -m localm.hwdetect torch-args <backend>``, a SEPARATE process
    from ``localm setup-llama``, and stays dependency-free."""
    out = _run([sysprog.find("nvidia-smi"), "--query-gpu=compute_cap", "--format=csv,noheader"])
    caps = []
    for line in out.strip().splitlines():
        line = line.strip()
        try:
            caps.append(tuple(int(p) for p in line.split(".")))
        except ValueError:
            continue
    return caps


def _arm64_cuda_build_excluded() -> bool:
    """Whether the newest NVIDIA GPU is read as older than Blackwell, which the
    ARM64 CUDA build does not serve (setup-llama picks the build line from the
    newest card). False when no compute capability can be read."""
    caps = _cuda_compute_capabilities()
    return bool(caps) and max(caps) < _CUDA_BLACKWELL_MIN_CAP


def _cuda_is_blackwell() -> bool:
    """Whether any installed NVIDIA GPU needs the Blackwell-and-newer wheel
    line. Shared by pytorch_index_url and torch_pip_args so ComfyUI's torch
    install and the HF backend's always agree."""
    caps = _cuda_compute_capabilities()
    return any(cap >= _CUDA_BLACKWELL_MIN_CAP for cap in caps)


def pytorch_index_url(variant: str) -> str | None:
    """The PyTorch wheel index URL for a torch *variant* key ("cuda" | "xpu" |
    "rocm-linux" | "cpu"), or None if unknown. Public accessor, so other
    callers (the managed-ComfyUI fresh install picks the ComfyUI torch here)
    share this ONE index table. AMD-on-Windows is NOT among these variants -
    see amd_rocm_win_torch_packages/amd_rocm_win_index.

    For "cuda" specifically, this ALSO detects whether any installed NVIDIA GPU
    needs the Blackwell-and-newer wheel line and returns that instead of the
    cu126 default; a flat cu126 on Blackwell loads but has no matching kernels
    and runs CPU-only."""
    if variant == "cuda" and _cuda_is_blackwell():
        return _TORCH_INDEX["cuda-blackwell"]
    return _TORCH_INDEX.get(variant)


def amd_rocm_win_torch_packages() -> tuple[str, str, str]:
    """(torch, torchvision, torchaudio) pinned requirement strings for AMD's
    Windows ROCm wheels, the same for every family amd_rocm_win_index() names."""
    return (_AMD_ROCM_WIN_TORCH, _AMD_ROCM_WIN_TORCHVISION, _AMD_ROCM_WIN_TORCHAUDIO)


def amd_rocm_win_index(family: str) -> str:
    """The PEP 503 index URL of AMD's Windows ROCm wheels for *family*
    (``"gfx103x"``, ``"gfx110x"`` or ``"gfx120x"``, as amd_gfx_family() names it).
    Raises KeyError for any other family."""
    return _AMD_ROCM_WIN_INDEX[family]


def amd_rocm_win_sdk_packages(family: str) -> tuple[str, str, str]:
    """(rocm, rocm-sdk-core, rocm-sdk-libraries-<family>-all) pinned at the
    rocm-sdk release the gfx103X lock records. Raises KeyError for a family
    amd_rocm_win_index() does not name."""
    amd_rocm_win_index(family)
    return (f"rocm=={_AMD_ROCM_WIN_SDK}", f"rocm-sdk-core=={_AMD_ROCM_WIN_SDK}",
            f"rocm-sdk-libraries-{family}-all=={_AMD_ROCM_WIN_SDK}")


def torch_pip_args(backend: str, det: Detection | None = None) -> str:
    """The exact ``uv pip install -p .venv <ARGS>`` arguments to provision the HF
    PyTorch stack for *backend* on THIS machine - or "" when no verified prebuilt
    exists and the installer should skip and guide the user. SINGLE source of truth
    for the torch wheel SOURCE (setup.bat and setup.sh both consult it via
    ``python -m localm.hwdetect torch-args <backend>``), so the gfx-specific
    AMD-on-Windows routing lives in one place.

      * cuda            -> CUDA wheels (cu126, or the Blackwell-and-newer line
                           when this machine has one - see pytorch_index_url);
                           any OS with NVIDIA. On Linux also fla-core, the Triton
                           kernels of linear-attention models; the Linux CUDA wheels
                           bring Triton
      * xpu             -> Intel wheels (self-provision the oneAPI runtime)
      * rocm, Linux     -> upstream ROCm wheels (broad gfx support)
      * rocm, Windows, gfx103X (RX 6000 / RDNA2) -> localm's bundled self-contained
                           build, the ``[gpu]`` extra (no upstream Windows wheel for it)
      * rocm, Windows, gfx110X / gfx120X (RX 7000 / 9000) -> AMD's Windows ROCm
                           wheels and their dependencies from that family's index
                           alone (amd_rocm_win_index), never PyPI
      * rocm, Windows, other / unknown AMD       -> "" (no verified prebuilt; the
                           installer skips and prints how to add torch by hand)
      * none            -> ""
    """
    variant = recommended_torch_variant(backend, det)
    if variant == "cuda":
        key = "cuda-blackwell" if _cuda_is_blackwell() else "cuda"
        kernels = f" {_FLA_CORE_LINUX_CUDA}" if sys.platform.startswith("linux") else ""
        return f"torch torchvision{kernels} --torch-backend={_TORCH_BACKEND[key]}"
    if variant == "xpu":
        return f"torch torchvision --torch-backend={_TORCH_BACKEND['xpu']}"
    if variant == "rocm":
        if sys.platform != "win32":
            return f"torch torchvision --torch-backend={_TORCH_BACKEND['rocm-linux']}"
        fam = amd_gfx_family((det or detect()).gpu_names)
        if fam == "gfx103x":
            return "-e .[gpu]"          # bundled gfx1030 self-contained build
        if fam in ("gfx110x", "gfx120x"):
            torch, torchvision, _ = amd_rocm_win_torch_packages()
            sdk = " ".join(amd_rocm_win_sdk_packages(fam))
            # uv reads no project configuration here: the project's setuptools
            # override cannot be met from AMD's index. See
            # test_the_amd_torch_args_resolve_without_the_project_configuration.
            return (f"{torch} {torchvision} {sdk} --index-url {amd_rocm_win_index(fam)} "
                    "--no-config")
        return ""                        # unknown AMD on Windows: no verified prebuilt
    return ""


# The PyTorch packages the step after the PyTorch install must not replace, and
# the constraints file (relative to the install root) every setup variant and the
# updater write their installed versions to before that step.
TORCH_PIN_PACKAGES = ("torch", "torchvision", "torchaudio")
TORCH_PINS_FILE = ".venv/localm-torch-pins.txt"


def torch_pins(installed: dict | None = None) -> list:
    """``name==version`` for each of :data:`TORCH_PIN_PACKAGES` installed, in that
    order: from *installed* (canonical name -> version) when given, else from
    this interpreter's distributions, where a package that is not installed is
    left out and a distribution that cannot be read raises what
    ``importlib.metadata`` raises."""
    if installed is None:
        from importlib import metadata
        installed = {}
        for name in TORCH_PIN_PACKAGES:
            try:
                installed[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                continue
    return [f"{name}=={installed[name]}" for name in TORCH_PIN_PACKAGES
            if isinstance(installed.get(name), str) and installed[name]]


def main(argv=None) -> int:
    """``python -m localm.hwdetect`` -> prints '<primary-vendor-or-none> <install-backend>'
    on one line, for the shell installers (setup.bat / setup.sh).

    ``python -m localm.hwdetect torch <backend>`` -> prints the HF torch variant
    ("cuda" | "rocm" | "xpu" | "none") for that backend on this machine.

    ``python -m localm.hwdetect torch-args <backend>`` -> prints the exact
    ``uv pip install`` arguments for the torch wheel SOURCE on this machine
    (resolving AMD-on-Windows per gfx family), or "" to skip.

    ``python -m localm.hwdetect backends`` -> prints the backends with a
    prebuilt build for this machine (``prebuilt_backends``), space-separated,
    or "none".

    ``python -m localm.hwdetect torch-pins [--out FILE]`` -> :func:`torch_pins`
    for this interpreter, one per line (nothing when none is installed): the
    constraints of the install step after the PyTorch install. With ``--out``
    they are written to FILE (empty when none) instead of printed; exit 1 with
    the reason on stderr when FILE cannot be written."""
    args = [] if argv is None else list(argv)
    if args and args[0] == "torch-pins":
        text = "".join(f"{line}\n" for line in torch_pins())
        if "--out" not in args[1:]:
            sys.stdout.write(text)
            return 0
        i = args.index("--out", 1)
        if i + 1 >= len(args):
            print("torch-pins: --out needs a file", file=sys.stderr)
            return 2
        try:
            Path(args[i + 1]).write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"torch-pins: could not write {args[i + 1]}: {e}", file=sys.stderr)
            return 1
        return 0
    if args and args[0] == "backends":
        print(" ".join(prebuilt_backends()) or "none")
        return 0
    if args and args[0] == "torch-args":
        backend = args[1] if len(args) > 1 else ""
        print(torch_pip_args(backend))
        return 0
    if args and args[0] == "torch":
        backend = args[1] if len(args) > 1 else ""
        print(recommended_torch_variant(backend))
        return 0
    d = detect()
    vendor = d.vendors[0] if d.vendors else "none"
    print(f"{vendor} {recommended_install_backend(d)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
