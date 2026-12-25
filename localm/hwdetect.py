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
    ``vulkan``. On Linux the toolkit has to be ROCm 7 or newer and the build has
    to carry code for the chip. ``hip`` is a real downloadable prebuilt binary on both platforms
    (``setup_llama._BACKEND_ASSETS``). On Windows a card of a family in
    ``AMD_ROCM_FAMILIES`` (read from the chip, ``amd_rocm_family``) takes the self-contained
    ``amd-rocm`` bundle regardless, since it needs no system toolkit at all and
    so beats ``hip`` even when both are viable.
  * Intel, Windows -> ``sycl``: the Windows SYCL build is self-contained
    (bundles the whole oneAPI/Level-Zero runtime, only the GPU driver is
    needed), for the generations llama.cpp's SYCL build lists. Intel, Linux ->
    ``vulkan``: the Linux SYCL build needs a separate
    system oneAPI install.
    "Intel" here includes integrated graphics (Iris Xe, UHD, built-in Arc), not
    only discrete Arc/Battlemage cards - see ``detect()``'s vendor matching.
  * ``vulkan`` is the ONE catch-all for a GPU with no better path detected as
    actually runnable here (AMD with no ROCm/HIP toolkit found; an AMD
    integrated GPU beside Intel graphics; any unrecognised box), and for a
    machine whose graphics card could not be read.
  * ``cpu`` when no GPU is present.

Detection is conservative: a missing tool or an unparseable name means
"unknown", never a crash and never a wrong-vendor claim.
"""

from __future__ import annotations

import logging
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Optional

from localm import cuda_fit, rocm_paths, sysprog

_log = logging.getLogger(__name__)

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
    gpu_archs: list = field(default_factory=list)  # AMD chip names (amd_gpu_archs), default device first

    # Whether the adapter enumeration ran. False means the question was never
    # answered, which is not the same as "it answered and found no GPU".
    probe_ok: bool = True
    probe_error: str = ""                          # short reason when probe_ok is False

    # Display names of the adapters of the vendors above ("AMD Radeon RX 9070 XT").
    gpu_labels: list = field(default_factory=list)
    # Display names of graphics chips no build but vulkan and cpu could serve
    # (Qualcomm Adreno, an NVIDIA card on Linux' own driver nouveau), whose maker is
    # not in ``vendors``.
    other_gpus: list = field(default_factory=list)
    # Linux with an AMD GPU: "ready" when the hip build's ROCm libraries load, "old"
    # when a ROCm is installed and they do not, "absent" without one. "" elsewhere.
    rocm: str = ""
    # With an NVIDIA card: the compute capability of each, as tuples, and the CUDA version its
    # driver supports ("12.4"); [] and "" when nvidia-smi did not say.
    cuda_caps: list = field(default_factory=list)
    cuda_driver: str = ""
    rocm_version: str = ""                         # the installed ROCm, "6.4", or ""
    # The makers of cards that have no working driver, and whether Windows waits for a
    # restart with one of them. They are not in ``vendors``, on Linux unless another card
    # of theirs has one.
    driverless: list = field(default_factory=list)
    driver_restart: bool = False
    driverless_chips: list = field(default_factory=list)   # the same cards as "nvidia:2786"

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
    """Names of the Windows display adapters, one per line, best-effort, plus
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
    return out, ok


_PCI_MAKERS = {"10DE": "nvidia", "1002": "amd", "8086": "intel"}
# One line per graphics adapter on the PCI bus: maker and chip|service|error code|restart needed.
_CARD_STATE = ("Get-CimInstance Win32_PnPEntity -Filter \"PNPDeviceID LIKE 'PCI\\\\VEN[_]%'\" | "
               "Where-Object { $_.CompatibleID -match '^PCI\\\\CC_03' } | ForEach-Object { "
               "$r = Invoke-CimMethod -InputObject $_ -MethodName GetDeviceProperties -Arguments "
               "@{devicePropertyKeys = [string[]]'DEVPKEY_Device_IsRebootRequired'}; "
               "'{0}|{1}|{2}|{3}' -f $_.PNPDeviceID.Substring(4, 17), $_.Service, "
               "$_.ConfigManagerErrorCode, $r.deviceProperties[0].Data }")
#: Seconds an answer of Windows about the drivers is good for, by list of adapters.
_CARD_STATE_S = 60.0
_card_states: dict = {}


def _win_driverless(listed: str) -> tuple[list, bool]:
    """``(chips, restart)``: the graphics cards that run on Windows' own display driver or on
    none (codes 28 and 14), as ``"nvidia:2786"``, and whether Windows waits for a restart
    with one of them. ``([], False)`` when Windows gives no answer. *listed* are the
    adapters now."""
    at, answer = _card_states.get(listed, (None, None))
    if at is not None and time.monotonic() - at < _CARD_STATE_S:
        return answer
    out, ok = _run_ok([sysprog.find("powershell"), "-NoProfile", "-Command", _CARD_STATE])
    rows = re.findall(r"^VEN_([0-9A-F]{4})&DEV_([0-9A-F]{4})\|(\w*)[^|\n]*\|(\d+)\|(\w*)\s*$", out, re.M | re.I)
    bare = [(f"{_PCI_MAKERS[v.upper()]}:{chip.lower()}", code == "14" or restart == "True")
            for v, chip, service, code, restart in rows
            if v.upper() in _PCI_MAKERS and (service.lower() == "basicdisplay" or code in ("28", "14"))]
    answer = sorted({c for c, _r in bare}), any(r for _c, r in bare)
    if ok:
        _card_states[listed] = (time.monotonic(), answer)
    else:
        _log.debug("Windows did not say which graphics cards have a driver")
    return answer


def _linux_cards(root: Path = Path("/sys/bus/pci/devices")) -> list:
    """``(maker, "nvidia:2786", kernel driver)`` of each graphics card on the PCI bus, ""
    for one without a driver. [] where Linux does not say."""
    cards = []
    for device in sorted(root.glob("*")):
        try:
            kind, maker, chip = (int((device / n).read_text("ascii"), 16) for n in ("class", "vendor", "device"))
            driver = re.search(r"^DRIVER=(\S+)", (device / "uevent").read_text("ascii"), re.M)
        except (OSError, ValueError):
            continue
        name = _PCI_MAKERS.get(f"{maker:04X}")
        if name and kind >> 16 == 3:
            cards.append((name, f"{name}:{chip:04x}", driver[1] if driver else ""))
    return cards


def waits_for_driver(det: Detection) -> bool:
    """Whether a card without its driver is all that stands between this PC and a graphics
    card of its own: none that works is here."""
    return bool(det.driverless) and not separate_card_vendors(det)


def driver_missing(det: Detection) -> str:
    """What to tell about the first card of ``det.driverless``, "" without one."""
    if not det.driverless:
        return ""
    maker = vendor_label(det.driverless[0])
    if det.driver_restart:
        return (f"There is an {maker} card in this PC, but Windows uses its driver only after a "
                "restart. Restart the PC, then LocaLM can use the card.")
    system = "Windows" if sys.platform == "win32" else "Linux"
    return (f"There is an {maker} card in this PC, but {system} has no working driver for it. "
            "Install its driver and start LocaLM again, then LocaLM can use the card.")


def _linux_gpu_names() -> tuple[str, bool]:
    """The ``lspci`` lines of the PCI display controllers, best-effort, plus
    whether ``lspci`` actually answered (it is absent on plenty of minimal
    installs and containers, where "no display controllers" would be a fabricated
    answer rather than a measured one)."""
    out, ok = _run_ok([sysprog.find("lspci")])
    return "\n".join(
        ln for ln in out.splitlines()
        if any(kind in ln.lower() for kind in ("vga", "3d controller", "display"))
    ), ok


# What nvidia-smi prints when it ran and there is no NVIDIA GPU to report.
_NVIDIA_SMI_NO_CARD = ("no devices were found", "couldn't communicate with the nvidia driver")
_NVIDIA_SMI_LIMIT_S = 5
_NVIDIA_SMI_DRAIN_S = 2


def _nvidia_smi_cards() -> Optional[list]:
    """The GPU names ``nvidia-smi -L`` lists. [] when it says that there is none
    or the program is not installed; None when it gave no usable answer (it did
    not start, ran into its time limit, or printed something else)."""
    exe = sysprog.find("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.Popen([exe, "-L"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace",
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError:
        return None
    try:
        out, _ = proc.communicate(timeout=_NVIDIA_SMI_LIMIT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.communicate(timeout=_NVIDIA_SMI_DRAIN_S)
        except subprocess.TimeoutExpired:
            _log.info("nvidia-smi did not end after it was stopped")
        return None
    names = re.findall(r"^GPU \d+: (.+?)(?: \(UUID:.*)?$", out or "", re.M)
    if names:
        return [n.strip() for n in names]
    return [] if any(t in (out or "").lower() for t in _NVIDIA_SMI_NO_CARD) else None


_VENDOR_MARKS = {"nvidia": ("nvidia", "geforce", "quadro"), "amd": ("amd", "radeon"),
                 "intel": ("intel",)}
_VENDOR_LABELS = {"nvidia": "NVIDIA", "amd": "AMD", "intel": "Intel", "apple": "Apple"}


def vendor_label(vendor: str) -> str:
    """The way *vendor* ("amd") writes its name ("AMD")."""
    return _VENDOR_LABELS.get(vendor, vendor)


def _adapter_label(line: str) -> str:
    """The display name in one adapter line, or "" when it carries none: the line
    itself on Windows, the last square brackets of an ``lspci`` line that are not
    the vendor's own ("[AMD/ATI]"), with the vendor in front. Only letters, digits,
    spaces and ``.+/()-`` are kept."""
    text = line.strip()
    if re.match(r"[0-9a-f:.]+ .*?: ", text, re.I):
        names = [n for n in re.findall(r"\[([^\]]+)\]", text) if n.upper() != "AMD/ATI"]
        low = text.lower()
        vendor = next((v for v in VENDORS if _VENDOR_MARKS[v][0] in low), "")
        if not names or not vendor:
            return ""
        text = names[-1]
        if vendor not in text.lower():
            text = f"{_VENDOR_LABELS[vendor]} {text}"
    text = re.sub(r"\((?:tm|r|c)\)", " ", text, flags=re.I)
    return " ".join(re.sub(r"[^A-Za-z0-9 .+/()-]", " ", text).split())


# Adapter names of graphics chips by makers outside VENDORS.
_OTHER_GPU = re.compile(r"\badreno\b", re.I)


def label_vendor(label: str) -> str:
    """The vendor (one of VENDORS) an adapter's display name belongs to, or ""."""
    low = label.lower()
    return next((v for v in VENDORS if any(m in low for m in _VENDOR_MARKS[v])), "")


def _rocm_left_over(names: str, probe_ok: bool) -> bool:
    """Whether an installed ROCm says nothing about an AMD card on this Linux machine:
    the adapters were listed (*names*, lowercased, and *probe_ok*), another maker's is
    among them, the kernel driver knows no AMD chip, and it is not WSL, which lists no
    adapter of the PC."""
    return (probe_ok and any(m in names for m in ("nvidia", "intel")) and not amd_gpu_archs()
            and not Path("/dev/dxg").exists())    # hygiene-ok: WSL's GPU device


def named_vendors(det: Detection) -> list:
    """The makers of ``det.vendors`` a graphics chip of this machine is known from: by an
    adapter's name or line, or for AMD by the chip the driver reports. One that only an
    installed tool (``rocm-smi``) or an unanswered ``nvidia-smi`` stands for is left out."""
    text = "\n".join([det.gpu_names or "", *det.gpu_labels]).lower()
    return [v for v in det.vendors if any(m in text for m in _VENDOR_MARKS.get(v, ()))
            or (v == "amd" and det.gpu_archs)]


def separate_card_vendors(det: Detection) -> list:
    """The makers of :func:`named_vendors` that have a graphics card of their own here,
    not only graphics inside the processor. An adapter without a name counts for NVIDIA,
    and for AMD when the driver reports its chip."""
    cards = {label_vendor(n) for n in det.gpu_labels if not in_processor(n)}
    if det.gpu_archs or amd_card_is_discrete(det):
        (cards.add if amd_card_is_discrete(det) else cards.discard)("amd")
    return [v for v in named_vendors(det) if v in cards or v == "nvidia"]


# Intel cards by adapter name ("Arc A770", "Arc Pro B60", "Iris Xe MAX"; "Arc B370" and
# "Arc B390" are graphics inside a processor), and AMD
# graphics inside a processor whose name carries no marker of AMD_ROCM_FAMILIES.
_INTEL_CARD = re.compile(r"\barc\b.*\b(?!b3[79]0\b)[ab]\d{2,3}m?\b|\bxe max\b")
_AMD_IN_PROCESSOR = re.compile(r"\bvega (?:\d|1[01])\b|\bvega (?:mobile )?series\b"
                               r"|\bradeon(?: r[2-7](?:/r\d)*)? graphics\b"
                               r"|\bhd [6-8]\d{3}[dg]\b|\bcustom gpu 0(?:405|932)\b")


def in_processor(label: str) -> bool:
    """Whether an adapter's display name is one of graphics inside a processor and not
    of a card: Intel graphics other than an Arc or Iris Xe MAX card, and AMD names such
    as "Radeon 780M", "Radeon Vega 8" or "Radeon Graphics"."""
    low = label.lower()
    vendor = label_vendor(label)
    if vendor == "intel":
        return _INTEL_CARD.search(low) is None
    return vendor == "amd" and (_AMD_IN_PROCESSOR.search(low) is not None or any(
        _marked(m, low) for fam in AMD_ROCM_FAMILIES.values() for m in fam.igpu_markers))


def separate_cards(det: Detection) -> list:
    """The graphics cards of their own of *det*, by display name, or by maker
    (:func:`separate_card_vendors`) when none has a name. When the driver reports only AMD
    chips inside a processor, an AMD name counts where it is the name of a card."""
    inside_only = bool(det.gpu_archs) and all(a in AMD_INTEGRATED_ARCHS for a in det.gpu_archs)
    named = [label for label in det.gpu_labels if not in_processor(label) and not (
        inside_only and label_vendor(label) == "amd" and not _names_amd_card(label))]
    return named or [maker.upper() for maker in separate_card_vendors(det)]


def _names_amd_card(label: str) -> bool:
    return (amd_card_is_discrete(Detection(gpu_names=label))
            or _AMD_OLDER.search(label.lower()) is not None)


def _linux_probe_error() -> str:
    """Why the Linux display-adapter enumeration did not answer: ``lspci``
    is not installed, or it ran and failed."""
    if not sysprog.find("lspci"):
        return ("lspci is not installed (it comes with the pciutils package), "
                "so the display adapters were not enumerated")
    return "lspci did not list the display adapters (it failed or timed out)"


def detect(venv: Optional[Path] = None) -> Detection:
    """Detect GPU vendors present and recommend a default llama.cpp backend.

    Never raises. Vendor order in the result is priority order (nvidia, amd,
    intel) for picking a vendor-optimized backend if the user opts in.

    An enumeration that could not RUN is reported as such (``probe_ok`` False,
    ``gpu_state`` "unknown") instead of being rendered as "no GPU found", so the
    caller can tell a measured absence from an unanswered question.

    An NVIDIA GPU counts as present when an adapter name says so, or when
    ``nvidia-smi`` lists one or gives no usable answer; an ``nvidia-smi`` that says
    there is no card does not count. On Linux an installed ROCm counts as an AMD GPU
    unless ``_rocm_left_over``.

    *venv* is the venv whose ROCm wheels count for ``Detection.rocm`` (default: this
    interpreter's)."""
    found: list = []
    probe_error = "the display-adapter enumeration did not run"
    bare, nouveau = [], False

    if sys.platform == "win32":
        listed, probe_ok = _win_gpu_names()
        names = listed.lower()
        smi_cards = [] if "nvidia" in names else _nvidia_smi_cards()
        if "nvidia" in names or smi_cards != []:
            found.append("nvidia")
        if "radeon" in names or "amd " in names or " amd" in names or shutil.which("rocm-smi"):
            found.append("amd")
        if ("intel(r) arc" in names or "intel arc" in names or "arc graphic" in names
                or ("intel" in names and "graphics" in names)):
            found.append("intel")
        src = "win32 video controllers"
        if not probe_ok:
            probe_error = ("neither PowerShell nor wmic listed the display adapters "
                           "(missing, failed or timed out)")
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
        listed, probe_ok = _linux_gpu_names()
        names = listed.lower()
        smi_cards = [] if "nvidia" in names else _nvidia_smi_cards()
        if "nvidia" in names or smi_cards != []:
            found.append("nvidia")
        rocm_dir = Path("/opt/rocm").is_dir()    # hygiene-ok: generic ROCm system path
        rocm = shutil.which("rocminfo") or shutil.which("rocm-smi") or rocm_dir
        if ("amd/ati" in names or "radeon" in names
                or (rocm and not _rocm_left_over(names, probe_ok))):
            found.append("amd")
        if "intel" in names:
            found.append("intel")
        src = "lspci / driver tools"
        if not probe_ok:
            probe_error = _linux_probe_error()
        cards = _linux_cards()
        bare = sorted({chip for _maker, chip, driver in cards if not driver})
        drivers = {maker: {d for m, _c, d in cards if m == maker} - {""} for maker, _c, _d in cards}
        nouveau = drivers.get("nvidia") == {"nouveau"}
        found = [v for v in found if drivers.get(v, True) and not (nouveau and v == "nvidia")]

    # Priority order, de-duplicated.
    ordered = [v for v in VENDORS if v in found]
    recommended = "vulkan" if ordered else "cpu"
    labels = [_adapter_label(line) for line in listed.splitlines()]
    labels += [n if "nvidia" in n.lower() else f"NVIDIA {n}"
               for n in map(_adapter_label, smi_cards or []) if n]
    rocm, rocm_version = (linux_rocm_state(venv) if "amd" in ordered and sys.platform != "win32"
                          else ("", ""))
    chips, restart = _win_driverless(listed) if sys.platform == "win32" else (bare, False)
    # probe_ok/probe_error describe the enumeration, not the conclusion, and are
    # recorded even when shutil.which identified a vendor anyway. gpu_state
    # resolves the two into an answer.
    return Detection(vendors=ordered, recommended=recommended, source=src,
                     gpu_names=names, probe_ok=probe_ok,
                     gpu_archs=amd_gpu_archs() if "amd" in ordered else [],
                     probe_error=("" if probe_ok else probe_error),
                     gpu_labels=[n for n in labels if label_vendor(n) in ordered],
                     other_gpus=[n for n in labels if (nouveau if label_vendor(n) == "nvidia" else
                                                       _OTHER_GPU.search(n) and not label_vendor(n))],
                     rocm=rocm, rocm_version=rocm_version,
                     cuda_caps=_cuda_compute_capabilities() if "nvidia" in ordered else [],
                     cuda_driver=_cuda_of_driver() if "nvidia" in ordered else "",
                     driverless=[v for v in VENDORS if any(c.startswith(f"{v}:") for c in chips)],
                     driver_restart=restart, driverless_chips=chips)


def linux_rocm_state(venv: Optional[Path] = None) -> tuple:
    """``(state, version)`` of the system ROCm for the Linux hip build: "ready",
    "old" or "absent" (see ``Detection.rocm``), and the installed version ("6.4"),
    "" when it is not known. *venv* as in :func:`detect`."""
    if not _rocm_toolkit_present():
        return "absent", ""
    state = "ready" if rocm_paths.hip_libraries_load(venv) else "old"
    return state, rocm_paths.installed_rocm_version()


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


class AmdFamily(NamedTuple):
    """One AMD GPU family localm provisions per family: lowercased adapter-name
    markers of its discrete cards that identify it when no chip name can be
    read ("rx 9" stands for a four-digit model number, see ``_marked``), the product line shown in menus, the lemonade-sdk ``amd-rocm`` asset
    tag, the chip names it covers (as the HIP runtime and the Linux kernel
    report them), the folder of AMD's PyTorch wheel index for it on Windows and
    on Linux (None where AMD publishes no PyTorch for it), the adapter-name
    markers of its integrated GPUs, and the chips of the family its ``amd-rocm``
    build has no kernels for (``amd_rocm_family``; when set, that covers every
    integrated-GPU marker of the family)."""
    markers: tuple
    series: str
    tag: str
    archs: tuple
    win_torch: Optional[str]
    linux_torch: Optional[str]
    igpu_markers: tuple = ()
    rocm_gaps: tuple = ()


#: The AMD GPU families localm provisions per family, most recent first. The one
#: table the install recommendation, the ``amd-rocm`` asset
#: (``setup_llama.pins._AMD_ROCM_ASSET_TAG``) and menu label, the PyTorch wheels
#: (``torch_pip_args``) and the managed ComfyUI's PyTorch read.
#: See test_every_amd_family_is_served_by_every_feature.
AMD_ROCM_FAMILIES: dict[str, AmdFamily] = {
    "gfx120x": AmdFamily(("rx 9", "ai pro r9"), "RX 9000", "gfx120X",
                         ("gfx1200", "gfx1201"), "gfx120X-all", "gfx120X-all"),
    "gfx117x": AmdFamily((), "gfx117X", "gfx117X", ("gfx1170", "gfx1171"), None, None),
    "gfx1151": AmdFamily((), "Radeon 8060S", "gfx1151", ("gfx1151",), "gfx1151", "gfx1151",
                         ("8060s", "8050s", "8040s")),
    "gfx1150": AmdFamily((), "Radeon 890M", "gfx1150", ("gfx1150",), "gfx1150", "gfx1150",
                         ("890m", "880m")),
    "gfx1152": AmdFamily((), "Radeon 860M", "gfx1152", ("gfx1152",), "gfx1152", "gfx1152",
                         ("860m", "840m")),
    "gfx1153": AmdFamily((), "gfx1153", "gfx1153", ("gfx1153",), None, None),
    "gfx110x": AmdFamily(("rx 7", "radeon pro w7"), "RX 7000", "gfx110X",
                         ("gfx1100", "gfx1101", "gfx1102", "gfx1103"), "gfx110X-all",
                         "gfx110X-all", ("780m", "760m", "740m")),
    "gfx103x": AmdFamily(("rx 6", "radeon pro w6"), "RX 6000", "gfx103X",
                         ("gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035",
                          "gfx1036"), "gfx103X-all", "gfx103X-all", ("680m", "660m", "610m"),
                         ("gfx1033", "gfx1035", "gfx1036")),
    "gfx90a": AmdFamily((), "Instinct MI200", "gfx90a", ("gfx90a",), None, "gfx90a"),
    "gfx908": AmdFamily((), "Instinct MI100", "gfx908", ("gfx908",), None, "gfx908"),
}

#: The AMD chips that are integrated GPUs: a discrete GPU beside one is preferred.
AMD_INTEGRATED_ARCHS = ("gfx902", "gfx909", "gfx90c", "gfx1033", "gfx1035", "gfx1036", "gfx1103",
                        "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1170", "gfx1171")

_KFD_NODES = "/sys/class/kfd/kfd/topology/nodes"  # hygiene-ok: the Linux kernel's GPU topology
_HIP_PROBE = Path(__file__).resolve().parent / "setup_llama" / "_hip_probe.py"
_HIP_PROBE_LIMIT_S = 30


def _arch_from_kfd_version(value: int) -> str:
    """The chip name of a Linux ``gfx_target_version`` (120001 -> "gfx1201",
    90010 -> "gfx90a"), or "" for 0, which a CPU node reports."""
    if value <= 0:
        return ""
    major, minor, step = value // 10000, (value // 100) % 100, value % 100
    return f"gfx{major}{minor:x}{step:x}"


def _node_number(p: Path) -> int:
    return int(p.name) if p.name.isdigit() else -1


def _linux_amd_archs(nodes: str = _KFD_NODES) -> list:
    """The chip name of every AMD GPU the Linux kernel driver reports, in node
    order, from the KFD topology. [] when it cannot be read."""
    out: list = []
    try:
        for node in sorted(Path(nodes).iterdir(), key=_node_number):
            text = (node / "properties").read_text(encoding="ascii", errors="replace")
            for line in text.splitlines():
                key, _, val = line.partition(" ")
                if key == "gfx_target_version" and val.strip().isdigit():
                    arch = _arch_from_kfd_version(int(val))
                    if arch and arch not in out:
                        out.append(arch)
    except OSError:
        return []
    return out


def _windows_amd_archs() -> list:
    """The chip name of every AMD GPU the display driver's own HIP runtime
    reports, device 0 first, read in a child interpreter. [] when the driver
    ships no HIP runtime or it does not answer, with the reason logged."""
    try:
        r = subprocess.run([sys.executable, "-I", str(_HIP_PROBE), "--driver"],
                           capture_output=True, text=True, timeout=_HIP_PROBE_LIMIT_S,
                           stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:
        _log.info("AMD chip probe did not run: %s", e)
        return []
    if r.returncode != 0:
        _log.info("AMD chip probe: %s", (r.stderr or "").strip()[-300:])
        return []
    out: list = []
    for line in r.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] not in out:
            out.append(fields[0])
    return out


_ARCHS_CACHE: dict = {}
_WARNED: set = set()


def amd_gpu_archs() -> list:
    """The chip names (``gfx1201``) of this machine's AMD GPUs, the default
    device first: from the display driver's HIP runtime on Windows, from the
    kernel driver's topology on Linux. [] when they cannot be read. Asked once
    per process."""
    if "archs" not in _ARCHS_CACHE:
        if sys.platform == "win32":
            _ARCHS_CACHE["archs"] = _windows_amd_archs()
        elif sys.platform.startswith("linux"):
            _ARCHS_CACHE["archs"] = _linux_amd_archs()
        else:
            _ARCHS_CACHE["archs"] = []
    return list(_ARCHS_CACHE["archs"])


def family_of_arch(arch: str) -> str:
    """The ``AMD_ROCM_FAMILIES`` key covering chip *arch* (``gfx1201`` ->
    ``gfx120x``), or ""."""
    a = (arch or "").strip().lower()
    for family, fam in AMD_ROCM_FAMILIES.items():
        if a in fam.archs:
            return family
    return ""


def _marked(marker: str, names: str) -> bool:
    """Whether the lowercased adapter *names* carry *marker*; one that ends in a
    digit after "rx " stands for a four-digit model number ("rx 6" fits
    "rx 6800", not "rx 640"), and one that starts with a digit is a whole word
    ("610m" does not fit "7610m")."""
    if re.fullmatch(r"rx \d", marker):
        return re.search(re.escape(marker) + r"\d{3}", names) is not None
    if marker[0].isdigit():
        return re.search(rf"\b{re.escape(marker)}\b", names) is not None
    return marker in names


def _amd_names(names: str) -> str:
    """The adapter *names* lowercased, without the lines that name another maker only."""
    return "\n".join(ln for ln in (names or "").lower().splitlines()
                     if label_vendor(ln) == "" or any(m in ln for m in _VENDOR_MARKS["amd"]))


# Adapter names of AMD cards older than AMD_ROCM_FAMILIES: the RX 5000 series,
# whose chips the hip build has, and the ones no ROCm build here has (RX 400 to
# RX 600, Radeon 520 to 630, Vega, Radeon Pro WX, R5 to R9, HD).
_AMD_RX5000 = re.compile(r"\brx 5\d{3}")
_AMD_OLDER = re.compile(r"\brx [456]\d{2}(?!\d)|\bradeon(?:\(tm\))?(?: pro)? [56]\d{2}x?\b"
                        r"|\bvega\b|\bradeon vii\b|\bpro wx\b|\br[579] |\bhd [5-8]\d{3}")


def amd_gfx_family(names: str) -> str:
    """The AMD GPU family adapter name(s) *names* show: the first
    ``AMD_ROCM_FAMILIES`` entry (most recent first) one of whose discrete-card
    markers occurs in them, else the first one of whose integrated-GPU markers
    does, or "" when none does (RX 5000 and older, a name without a model, a
    family recognised only by its chip name)."""
    n = _amd_names(names)
    for kind in ("markers", "igpu_markers"):
        for family, fam in AMD_ROCM_FAMILIES.items():
            if any(_marked(marker, n) for marker in getattr(fam, kind)):
                return family
    return ""


def _discrete_first(archs) -> list:
    """*archs* with the integrated chips moved after the discrete ones."""
    return ([a for a in archs if a not in AMD_INTEGRATED_ARCHS]
            + [a for a in archs if a in AMD_INTEGRATED_ARCHS])


def amd_family(det: Detection | None = None) -> str:
    """The AMD GPU family of this machine: the family of the first AMD chip the
    drivers report (``amd_gpu_archs``) that ``AMD_ROCM_FAMILIES`` covers, else
    the family the adapter names show (``amd_gfx_family``), else "". A chip
    the table does not cover is logged with the name-based answer."""
    d = det or detect()
    if "amd" not in d.vendors:
        return ""
    archs = list(d.gpu_archs)
    for arch in _discrete_first(archs):
        family = family_of_arch(arch)
        if family:
            return family
    by_name = amd_gfx_family(d.gpu_names)
    if archs and tuple(archs) not in _WARNED:
        _WARNED.add(tuple(archs))
        _log.warning("AMD GPU %s is not in a family localm provisions per family; "
                     "by its name: %s", ", ".join(archs), by_name or "none")
    return by_name


def amd_rocm_family(det: Detection | None = None) -> str:
    """The family whose ``amd-rocm`` build serves this machine: ``amd_family``,
    or "" when the chip that picks it, or with no such chip read the integrated
    adapter name alone, is one that build has no kernels for."""
    d = det or detect()
    family = amd_family(d)
    fam = AMD_ROCM_FAMILIES.get(family)
    if fam is None or not fam.rocm_gaps:
        return family
    for arch in _discrete_first(d.gpu_archs):
        if family_of_arch(arch) == family:
            return "" if arch in fam.rocm_gaps else family
    names = _amd_names(d.gpu_names)
    if any(_marked(marker, names) for marker in fam.markers):
        return family
    return "" if any(_marked(marker, names) for marker in fam.igpu_markers) else family


def amd_torch_family(det: Detection | None = None) -> str:
    """The family whose PyTorch this machine takes: ``amd_family``, or "" when a
    discrete chip of no family sits beside the chip that names one."""
    d = det or detect()
    archs = _discrete_first(d.gpu_archs)
    if len(archs) > 1 and archs[0] not in AMD_INTEGRATED_ARCHS and not family_of_arch(archs[0]):
        return ""
    return amd_family(d)


def amd_torch_built_for(site: Path) -> str:
    """The family of AMD cards ("gfx120x") the PyTorch in *site* was built for, "" when it
    does not say. Packages of two families have the same version; the package ``rocm`` names
    its family in ``Requires-Dist: rocm-sdk-libraries-gfx120X-all==...; extra == "libraries"``."""
    folders = {f.lower(): family for family, fam in AMD_ROCM_FAMILIES.items()
               for f in (fam.win_torch, fam.linux_torch) if f}
    for info in Path(site).glob("rocm-*.dist-info"):
        try:
            text = (info / "METADATA").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        named = re.search(r"(?mi)^Requires-Dist: rocm-sdk-libraries-([\w-]+)", text)
        if named:
            return folders.get(named[1].lower(), "")
    return ""


def hip_kernel_chips() -> frozenset:
    """The chips AMD's ROCm kernels are pinned for in the newest ROCm release of
    ``hip_sdk._HIP_SDK_WHEELS``, the one the pinned Windows ``hip`` build uses."""
    from localm.hip_sdk import _HIP_SDK_WHEELS
    release = max(_HIP_SDK_WHEELS, key=lambda r: tuple(int(p) for p in r.split(".")))
    return frozenset(_HIP_SDK_WHEELS[release]["devices"])


def hip_linux_chips() -> frozenset:
    """The chips the pinned Linux ``hip`` build carries code for."""
    from localm.hip_sdk import HIP_LINUX_CHIPS
    (chips,) = HIP_LINUX_CHIPS.values()
    return chips


def hip_covers(det: Detection) -> Optional[bool]:
    """Whether this platform's ``hip`` build has code for an AMD GPU of *det*: read
    from the chips, else from the adapter names; None when neither says."""
    chips = hip_kernel_chips() if sys.platform == "win32" else hip_linux_chips()
    if det.gpu_archs:
        return any(a in chips for a in det.gpu_archs)
    names = _amd_names(det.gpu_names)
    if amd_gfx_family(names) or _AMD_RX5000.search(names):
        return True
    return False if _AMD_OLDER.search(names) else None


def amd_rocm_covers(det: Detection) -> Optional[bool]:
    """Whether an ``amd-rocm`` build has code for an AMD GPU of *det*: read from
    the chips, else from the adapter names; None when neither says."""
    if det.gpu_archs:
        return any(amd_backend_for_chips([a]) == "amd-rocm" for a in det.gpu_archs)
    if amd_rocm_family(det):
        return True
    names = _amd_names(det.gpu_names)
    known = amd_gfx_family(names) or _AMD_RX5000.search(names) or _AMD_OLDER.search(names)
    return False if known else None


def amd_card_is_discrete(det: Detection) -> bool:
    """Whether *det* has an AMD graphics card of its own, not only one inside the
    processor: by the chips, else by the adapter names."""
    if det.gpu_archs:
        return any(a not in AMD_INTEGRATED_ARCHS for a in det.gpu_archs)
    names = _amd_names(det.gpu_names)
    return (any(_marked(m, names) for fam in AMD_ROCM_FAMILIES.values() for m in fam.markers)
            or _AMD_RX5000.search(names) is not None)


# Intel graphics older than the 11th processor generation, by adapter name.
_INTEL_OLDER = re.compile(r"\bhd graphics\b|\buhd graphics p?6\d\d\b|\biris (?:pro|plus|graphics)\b")


def intel_sycl_covers(det: Detection) -> bool:
    """Whether an Intel GPU of *det* can be one llama.cpp's SYCL build supports
    (Arc, and the graphics of the 11th processor generation and newer). True when
    the adapter names do not tell the generation."""
    lines = [re.sub(r"\((?:r|tm)\)", "", ln) for ln in (det.gpu_names or "").lower().splitlines()]
    intel = [" ".join(ln.split()) for ln in lines if "intel" in ln]
    return not intel or any(not _INTEL_OLDER.search(ln) for ln in intel)


def amd_backend_for_chips(archs) -> str:
    """The backend whose Windows build serves every chip of *archs*:
    "amd-rocm" when each has its family's build, else "hip" when the ``hip``
    build's kernels cover each, else "vulkan"."""
    chips = [(a or "").strip().lower() for a in archs]
    families = [AMD_ROCM_FAMILIES.get(family_of_arch(a)) for a in chips]
    if chips and all(f is not None and a not in f.rocm_gaps for a, f in zip(chips, families, strict=True)):
        return "amd-rocm"
    if chips and all(a in hip_kernel_chips() for a in chips):
        return "hip"
    return "vulkan"


def amd_windows_backend(det: Detection | None = None) -> str:
    """The backend localm picks for this machine's AMD GPU on Windows: "hip" when
    the first chip (discrete before integrated) has no amd-rocm build and the hip
    build serves it, else "amd-rocm" when ``amd_rocm_family`` names a build, else
    "vulkan"."""
    d = det or detect()
    archs = _discrete_first(d.gpu_archs)
    if archs and amd_backend_for_chips(archs[:1]) == "hip":
        return "hip"
    return "amd-rocm" if amd_rocm_family(d) in AMD_ROCM_FAMILIES else "vulkan"


def recommended_install_backend(det: Detection | None = None) -> str:
    """The backend the INSTALLER should provision by default - the ONE policy both
    setup.bat and setup.sh call:
      * Apple Silicon                         -> metal
      * no GPU                                -> cpu
      * the graphics card could not be read (``gpu_state`` "unknown") -> vulkan,
        which uses a card when there is one and the processor otherwise
      * NVIDIA, any OS                        -> cuda      (llama.cpp ships a
        self-contained cudart bundle on both Windows and Linux, so it is
        out-of-the-box with no CUDA Toolkit on either, and setup-llama's driver
        preflight + load-test fall back to vulkan if the build fails to load);
        vulkan when no CUDA build has code for the card, or the driver or the Linux
        is too old for them (``cuda_obstacle``)
      * AMD, Windows (``amd_windows_backend``)  -> amd-rocm for a card with its
        own self-contained build; hip for a chip no amd-rocm build contains and
        the hip build's kernels cover (setup fetches the ROCm libraries, no
        toolkit); vulkan for a chip in neither. When no chip name can be read
        and no amd-rocm build is named -> hip with a toolkit, unless the name is
        one of a card the hip build does not have; else vulkan
      * AMD, Linux, with a system ROCm whose libraries the hip build can load
        (``Detection.rocm`` "ready": ROCm 7 or newer) and a first chip (discrete
        before integrated) that build has, or none that could be read -> hip
      * AMD, Linux, otherwise                 -> vulkan
      * an AMD card of its own beside Intel graphics -> as for AMD alone; an AMD
        integrated GPU beside Intel graphics  -> vulkan
      * Intel, Windows                        -> sycl      (self-contained -
        bundles the whole oneAPI/Level-Zero runtime, only the GPU driver is
        needed. Works on integrated GPUs as well as discrete Arc/Battlemage);
        vulkan for graphics older than the 11th generation (``intel_sycl_covers``)
      * Intel, Linux                          -> vulkan    (the Linux sycl
        build needs a separate system oneAPI install, so it stays an explicit
        opt-in menu pick)
    The self-contained ROCm builds are Windows only; self-contained CUDA is
    both-OS.

    A pick with no prebuilt build for this machine's CPU architecture (see
    ``has_prebuilt``) becomes vulkan when that has one, else cpu: an Intel Mac
    stays on cpu, and an s390x box with an NVIDIA card gets cpu. On an architecture with
    no build at all (riscv64, a 32-bit interpreter) the answer is cpu, which
    setup-llama then refuses, naming ``--from``."""
    d = det or detect()
    choice = _hardware_install_backend(d)
    if choice == "cuda" and cuda_obstacle(d):
        choice = "vulkan"
    if has_prebuilt(choice):
        return choice
    return "vulkan" if has_prebuilt("vulkan") else "cpu"


def _hardware_install_backend(d: Detection) -> str:
    """recommended_install_backend()'s pick for *d* before the CPU-architecture
    check."""
    if "apple" in d.vendors:
        return "metal"
    if d.gpu_state == "unknown":
        return "vulkan"
    if not d.has_gpu:
        return "vulkan" if on_nouveau(d) else "cpu"
    if "nvidia" in d.vendors:
        return "cuda"
    if d.vendors == ["amd"] or ("amd" in d.vendors and amd_card_is_discrete(d)):
        if sys.platform == "win32":
            pick = amd_windows_backend(d)
            if pick != "vulkan" or d.gpu_archs:
                return pick
            if _rocm_toolkit_present() and hip_covers(d) is not False:
                return "hip"
        else:
            chips = _discrete_first(d.gpu_archs)[:1]
            fits = chips[0] in hip_linux_chips() if chips else hip_covers(d) is not False
            if fits and (d.rocm or linux_rocm_state()[0]) == "ready":
                return "hip"
        return "vulkan"
    if d.vendors == ["intel"] and sys.platform == "win32" and intel_sycl_covers(d):
        return "sycl"
    return "vulkan"


def on_nouveau(d: Detection) -> str:
    """The maker of a card of *d* that only Vulkan can use, an NVIDIA card on Linux' own
    driver nouveau, else ""."""
    return next(filter(None, map(label_vendor, d.other_gpus)), "")


def on_apple_silicon() -> bool:
    """Whether this interpreter runs natively on an Apple Silicon Mac, the one
    macOS PyPI publishes current PyTorch builds for."""
    return sys.platform == "darwin" and machine_arch() == "arm64"


def recommended_torch_variant(backend: str, det: Detection | None = None) -> str:
    """The PyTorch variant the INSTALLER should provision for the HuggingFace /
    transformers backend, given the user's chosen llama.cpp *backend* and the
    detected hardware. Returns "cuda" | "rocm" | "xpu" | "mps" | "none". Both setup.bat and
    setup.sh call this (via ``python -m localm.hwdetect torch <backend>``) AFTER the
    backend pick, so the GGUF runtime choice and the HF torch choice stay coherent.

    The chosen BACKEND drives this, not the detected vendor alone: a user who
    picks the vendor-neutral ``vulkan`` runtime on an AMD box has stepped OFF the
    ROCm path, so ROCm torch is never forced on them. Policy:

      * ``cuda`` backend           -> cuda   (the user asked for the NVIDIA path)
      * ``amd-rocm`` / ``hip``     -> rocm   (the user asked for the AMD path)
      * ``sycl`` backend           -> xpu    (explicit Intel GGUF pick -> Intel HF torch)
      * ``metal`` backend          -> mps    on Apple Silicon (an arm64 interpreter on
                                             macOS), the PyPI build that runs on the Apple GPU
      * ``cpu`` backend            -> none   (no GPU; HF torch is opt-in, see installer)
      * ``vulkan`` / ``own`` / other -> cuda when an NVIDIA GPU is present, xpu when an
                                       Intel GPU is present (both clean pip wheels that
                                       self-provision their runtime; the xpu wheels carry
                                       the oneAPI runtime), mps on Apple Silicon, else
                                       none. NEVER rocm on a vendor-neutral pick.

    An Intel Mac gets none: the newest macOS x86_64 PyTorch on PyPI is 2.2.2, and
    the transformers the ``hf`` extra installs needs 2.6 or newer.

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
    if b == "metal" and on_apple_silicon():
        return "mps"
    # Vendor-neutral runtime choice: route the HF torch by the detected GPU.
    # NVIDIA -> cuda, Intel -> xpu, Apple Silicon -> mps, never rocm. No GPU signal -> none.
    d = det or detect()
    if "nvidia" in d.vendors:
        return "cuda"
    if "intel" in d.vendors:
        return "xpu"
    if "apple" in d.vendors and on_apple_silicon():
        return "mps"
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
    "rocm-linux": "https://download.pytorch.org/whl/rocm7.2",
    "cpu": "https://download.pytorch.org/whl/cpu",
}

_FLA_CORE_LINUX_CUDA = "fla-core==0.6.0"
# uv's `--torch-backend` values for the same variants. See
# test_torch_backend_avoids_the_setuptools_conflict_index_url_hits.
_TORCH_BACKEND = {
    "cuda": "cu126",
    "cuda-blackwell": "cu130",
    "xpu": "xpu",
    "rocm-linux": "rocm7.2",
    "cpu": "cpu",
}

# The PyTorch a new install on an Intel card or a Mac gets, and the oldest macOS it has
# files for. scripts/check_pins.py compares it with PyPI's newest.
_TORCH_RELEASE = {"torch": "2.14.1", "torchvision": "0.29.1"}
_TORCH_RELEASE_MACOS = 14


def torch_release(variant: str) -> tuple:
    """The requirements of a new PyTorch for *variant* (:func:`recommended_torch_variant`):
    exactly ``_TORCH_RELEASE`` for "xpu" and for "mps", without a version for every other
    and for a macOS that release has no files for, where uv and pip take the newest that fits."""
    major = platform.mac_ver()[0].partition(".")[0] if variant == "mps" else ""
    exact = variant == "xpu" or major.isdigit() and int(major) >= _TORCH_RELEASE_MACOS
    return tuple(f"{name}=={version}" if exact else name for name, version in _TORCH_RELEASE.items())


# AMD's Windows ROCm wheels: one PEP 503 index per GPU family, each publishing the
# same torch release with its family's rocm-sdk-libraries package and torch's
# dependencies, so an install of them uses that index alone. The `gpu` extra
# in pyproject.toml pins the same three versions for gfx103X;
# scripts/bump_amd_wheels_pin.py moves both. See
# test_every_amd_windows_torch_pin_matches_hwdetect.
_AMD_WHEELS = "https://repo.amd.com/rocm/whl/"
_AMD_ROCM_WIN_INDEX = {family: f"{_AMD_WHEELS}{fam.win_torch}/"
                       for family, fam in AMD_ROCM_FAMILIES.items() if fam.win_torch}
_AMD_ROCM_WIN_TORCH = "torch==2.11.0+rocm7.13.0"
_AMD_ROCM_WIN_TORCHVISION = "torchvision==0.26.0+rocm7.13.0"
_AMD_ROCM_WIN_TORCHAUDIO = "torchaudio==2.11.0+rocm7.13.0"
_AMD_ROCM_WIN_SDK = "7.13.0"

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


def _cuda_of_driver() -> str:
    """The CUDA version the NVIDIA driver supports ("12.4"), "" when nvidia-smi names none."""
    smi = sysprog.find("nvidia-smi")
    for args in ([smi], [smi, "-q"]):
        found = cuda_fit.DRIVER_CUDA_RE.search(_run(args))
        if found:
            return found[1]
    return ""


def nvidia_driver_version() -> str:
    """The version of the NVIDIA driver ("595.112.13"), "" when nvidia-smi names none."""
    said = _run([sysprog.find("nvidia-smi"), "--query-gpu=driver_version", "--format=csv,noheader"]).split()
    return said[0] if said and re.fullmatch(r"[0-9]+(\.[0-9]+)*", said[0]) else ""


def system_too_old() -> str:
    """The sentence for a Linux on which none of the engines LocaLM installs starts, "" for
    every other system and for one whose version was not read."""
    have = cuda_fit.glibc_below(*platform.libc_ver(), cuda_fit.LINUX_GLIBC_ADAPTED) if (
        sys.platform.startswith("linux")) else ""
    return have and ("LocaLM's engines need a Linux with glibc 2.34 or newer, such as Ubuntu 22.04, "
                     f"Debian 12 or Red Hat 9. This one has glibc {have}.")


def cuda_obstacle(d: Detection) -> cuda_fit.Obstacle | None:
    """What keeps llama.cpp's CUDA builds off the machine *d* describes, None when they run,
    when it has no NVIDIA card, and for what could not be read."""
    if "nvidia" not in d.vendors:
        return None
    return cuda_fit.obstacle("win32" if sys.platform == "win32" else "linux", machine_arch(),
                             d.cuda_caps, d.cuda_driver, platform.libc_ver())


def _cuda_is_blackwell() -> bool:
    """Whether any installed NVIDIA GPU needs the Blackwell-and-newer wheel
    line. Shared by pytorch_index_url and torch_pip_args so ComfyUI's torch
    install and the HF backend's always agree."""
    caps = _cuda_compute_capabilities()
    return any(cap >= cuda_fit.BLACKWELL for cap in caps)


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
    """The PEP 503 index URL of AMD's Windows ROCm wheels for *family* (an
    ``AMD_ROCM_FAMILIES`` key). Raises KeyError for a family AMD publishes no
    Windows PyTorch for."""
    return _AMD_ROCM_WIN_INDEX[family]


def amd_rocm_index(family: str, plat: str | None = None) -> str:
    """The PEP 503 index URL of AMD's ROCm wheels for *family* on *plat*
    (``sys.platform`` by default; Windows and Linux), or "" when AMD publishes
    no PyTorch for that family there."""
    fam = AMD_ROCM_FAMILIES.get(family)
    p = plat or sys.platform
    folder = None if fam is None else (fam.win_torch if p == "win32"
                                       else fam.linux_torch if p.startswith("linux") else None)
    return f"{_AMD_WHEELS}{folder}/" if folder else ""


def amd_rocm_win_sdk_packages(family: str) -> tuple[str, str, str]:
    """(rocm, rocm-sdk-core, rocm-sdk-libraries-<family>) pinned at the
    rocm-sdk release the gfx103X lock records. Raises KeyError for a family
    AMD publishes no PyTorch for on either platform."""
    fam = AMD_ROCM_FAMILIES[family]
    folder = fam.win_torch or fam.linux_torch
    if not folder:
        raise KeyError(family)
    return (f"rocm=={_AMD_ROCM_WIN_SDK}", f"rocm-sdk-core=={_AMD_ROCM_WIN_SDK}",
            f"rocm-sdk-libraries-{folder.lower()}=={_AMD_ROCM_WIN_SDK}")


#: The installed packages whose build differs between AMD's family indexes
#: under one version: an install for another family replaces them.
AMD_FAMILY_BUILT = ("torch", "torchvision", "rocm", "rocm-sdk-core")


def amd_rocm_torch_args(family: str, plat: str | None = None) -> str:
    """The ``uv pip install`` arguments of AMD's PyTorch for *family* on *plat*
    from that family's index alone, or "" when AMD publishes none there.
    ``--reinstall-package`` replaces a build of another family installed under
    the same version."""
    index = amd_rocm_index(family, plat)
    if not index:
        return ""
    torch, torchvision, _ = amd_rocm_win_torch_packages()
    sdk = " ".join(amd_rocm_win_sdk_packages(family))
    again = " ".join(f"--reinstall-package={p}" for p in AMD_FAMILY_BUILT)
    # uv reads no project configuration here: the project's setuptools
    # override cannot be met from AMD's index. See
    # test_the_amd_torch_args_resolve_without_the_project_configuration.
    return f"{torch} {torchvision} {sdk} --index-url {index} --no-config {again}"


def installed_torch(venv: Optional[Path] = None) -> dict:
    """``{"torch": "cu126", "torchaudio": ...}``: the build label ("" without one) of each
    of :data:`TORCH_PIN_PACKAGES` installed in the environment *venv* (default: the
    ``.venv`` beside this package, else this interpreter's own)."""
    if venv is None:
        own = Path(__file__).resolve().parents[1] / ".venv"
        venv = own if own.is_dir() else Path(sys.prefix)
    out: dict = {}
    for site in (Path(venv) / "Lib" / "site-packages",
                 *sorted(Path(venv).glob("lib/python3*/site-packages"))):
        for name in TORCH_PIN_PACKAGES:
            for info in site.glob(f"{name}-*.dist-info"):
                out[name] = info.name[:-len(".dist-info")].partition("+")[2]
    return out


# The maker of the cards the PyTorch builds with a label of these letters run on.
_TORCH_MAKERS = {"cu": "nvidia", "rocm": "amd", "xpu": "intel"}
_CUDA_BLACKWELL_FIRST_LINE = 128
# The oldest compute capability the CUDA 13 builds have code for.
_TURING = (7, 5)


def torch_maker(version: str, cards: list) -> str:
    """The maker the PyTorch *version* ("2.11.0+rocm7.13.0") was made for when none of the
    makers *cards* is it, else ""."""
    label = version.partition("+")[2]
    maker = next((m for k, m in _TORCH_MAKERS.items() if label.startswith(k)), "")
    return maker if maker and maker not in cards else ""


def cuda_line_unfit(have: int, wanted: int) -> bool:
    """Whether a PyTorch of the CUDA line *have* (126 for cu126) has no code for the cards
    of this machine, whose line is *wanted*."""
    if have < _CUDA_BLACKWELL_FIRST_LINE <= wanted:
        return True
    caps = _cuda_compute_capabilities() if wanted < _CUDA_BLACKWELL_FIRST_LINE <= have else []
    return bool(caps) and max(caps) < _TURING


def _torch_line_args(line: str, installed: Optional[dict], backend: str,
                     det: Detection | None, extra: str = "") -> str:
    """The arguments that install the PyTorch build *line* (a ``_TORCH_BACKEND`` value),
    with *extra* requirements, where *installed* (:func:`installed_torch`) is there.

    uv takes any installed torch for the one asked for, also a newer one than a new install
    gets (:func:`torch_release`), which stays. One that does not run on the cards of this
    machine is named for replacement:
      * a build for a maker without a card here; graphics inside the processor count as
        one only when there is no separate card
      * a CUDA line older than cu128 where the Blackwell line is wanted, or a newer one
        when every card is from before Turing
      * the processor build when *backend* names a maker."""
    have = (installed or {}).get("torch") or ""
    letters = re.sub(r"[^a-z].*", "", have)
    if letters == "cpu":
        other = backend in ("cuda", "sycl", "amd-rocm", "rocm", "hip")
    elif letters == "cu" and line.startswith("cu"):
        digits = re.sub(r"\D", "", have)
        other = digits != "" and cuda_line_unfit(int(digits), int(line[2:]))
    else:
        d = det or detect()
        other = (letters in _TORCH_MAKERS and not line.startswith(letters)
                 and _TORCH_MAKERS[letters] not in (separate_card_vendors(d) or named_vendors(d)))
    audio = " torchaudio" if other and "torchaudio" in (installed or {}) else ""
    again = "".join(f" --reinstall-package={p}" for p in TORCH_PIN_PACKAGES
                    if p != "torchaudio" or audio) if other else ""
    names = torch_release(line) if other or "torch" not in (installed or {}) else ("torch", "torchvision")
    return f"{' '.join(names)}{audio}{extra} --torch-backend={line}{again}"


def torch_pip_args(backend: str, det: Detection | None = None,
                   installed: Optional[dict] = None) -> str:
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
      * rocm, Windows, gfx103X (RX 6000 / RDNA2) -> localm's bundled self-contained
                           build, the ``[gpu]`` extra
      * rocm, a family of ``AMD_ROCM_FAMILIES`` AMD publishes PyTorch for on this
                           platform -> AMD's wheels and their dependencies from that
                           family's index alone (amd_rocm_torch_args), never PyPI
      * rocm, Linux, any other AMD -> upstream ROCm wheels
      * rocm, Windows, any other AMD -> "" (no prebuilt; the installer skips and
                           prints how to add torch by hand)
      * mps             -> PyPI's torch, whose macOS arm64 build runs on the Apple
                           GPU (MPS)
      * none            -> ""

    *installed* is the PyTorch they meet (:func:`installed_torch`).
    """
    variant = recommended_torch_variant(backend, det)
    named = (backend or "").strip().lower()
    if variant == "cuda":
        key = "cuda-blackwell" if _cuda_is_blackwell() else "cuda"
        kernels = f" {_FLA_CORE_LINUX_CUDA}" if sys.platform.startswith("linux") else ""
        return _torch_line_args(_TORCH_BACKEND[key], installed, named, det, kernels)
    if variant == "xpu":
        return _torch_line_args(_TORCH_BACKEND["xpu"], installed, named, det)
    if variant == "rocm":
        fam = amd_torch_family(det)
        if sys.platform == "win32" and fam == "gfx103x":
            return "-e .[gpu]"
        if amd_rocm_index(fam):
            return amd_rocm_torch_args(fam)
        if sys.platform != "win32":
            return _torch_line_args(_TORCH_BACKEND["rocm-linux"], installed, named, det)
        return ""
    if variant == "mps":
        return " ".join(("torch", "torchvision") if "torch" in (installed or {}) else torch_release("mps"))
    return ""


# The PyTorch packages the step after the PyTorch install must not replace, and
# the constraints file (relative to the install root) every setup variant and the
# updater write their installed versions to before that step.
TORCH_PIN_PACKAGES = ("torch", "torchvision", "torchaudio")
TORCH_PINS_FILE = ".venv/localm-torch-pins.txt"

# The packages whose binary parts must match the installed torch, installed after any
# PyTorch install (every setup variant and the updater) held to TORCH_PINS_FILE, so
# they never replace the torch build. The one list of them; the [gpu] extra's
# timm and open_clip_torch entries carry the same names and floors.
# The requirements are pip requirement lines: markers are evaluated by uv.
TORCH_COUPLED_REQUIREMENTS = (
    "timm>=1.0.30",
    "open_clip_torch>=3.3.0; sys_platform != 'win32' or platform_machine != 'ARM64'",
)
TORCH_COUPLED_FILE = ".venv/localm-torch-coupled.txt"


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
    """``python -m localm.hwdetect`` -> prints '<primary-vendor> <install-backend>'
    on one line, for the shell installers (setup.bat / setup.sh). The vendor is
    "none" without a graphics card and "unknown" when it could not be read.

    ``python -m localm.hwdetect torch <backend>`` -> prints the HF torch variant
    ("cuda" | "rocm" | "xpu" | "mps" | "none") for that backend on this machine.

    ``python -m localm.hwdetect torch-args <backend> [<venv>]`` -> prints the exact
    ``uv pip install`` arguments for the torch wheel SOURCE on this machine
    (resolving AMD-on-Windows per gfx family), or "" to skip, for the environment
    <venv> (default as in :func:`installed_torch`).

    ``python -m localm.hwdetect backends`` -> prints the backends with a
    prebuilt build for this machine (``prebuilt_backends``), space-separated,
    or "none".

    ``python -m localm.hwdetect torch-pins [--out FILE]`` -> :func:`torch_pins`
    for this interpreter, one per line (nothing when none is installed): the
    constraints of the install step after the PyTorch install. With ``--out``
    they are written to FILE (empty when none) instead of printed; exit 1 with
    the reason on stderr when FILE cannot be written.

    ``python -m localm.hwdetect torch-coupled [--out FILE]`` -> the same for
    :data:`TORCH_COUPLED_REQUIREMENTS`, as a requirements file."""
    args = [] if argv is None else list(argv)
    if args and args[0] == "torch-coupled":
        text = "".join(f"{line}\n" for line in TORCH_COUPLED_REQUIREMENTS)
        if "--out" not in args[1:]:
            sys.stdout.write(text)
            return 0
        i = args.index("--out", 1)
        if i + 1 >= len(args):
            print("torch-coupled: --out needs a file", file=sys.stderr)
            return 2
        try:
            Path(args[i + 1]).write_text(text, encoding="utf-8")
        except OSError as e:
            print(f"torch-coupled: could not write {args[i + 1]}: {e}", file=sys.stderr)
            return 1
        return 0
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
        have = installed_torch(Path(args[2]) if len(args) > 2 else None)
        print(torch_pip_args(backend, installed=have))
        return 0
    if args and args[0] == "torch":
        backend = args[1] if len(args) > 1 else ""
        print(recommended_torch_variant(backend))
        return 0
    d = detect()
    vendor = d.vendors[0] if d.vendors else on_nouveau(d) or d.gpu_state
    print(f"{vendor} {recommended_install_backend(d)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
