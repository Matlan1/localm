# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which llama.cpp builds run on this machine, and which one fits it best.

:func:`judge_builds` gives every build setup-llama can fetch for this system one
:class:`Build` row: a verdict, a reason code and the graphics card it is about. It
carries no sentences; ``localm.setup_spec`` words them. Standard library only.
"""

from __future__ import annotations

import re
import sys
from typing import NamedTuple

from localm import hwdetect

BEST = "best"        # the build recommended_install_backend() picks
RUNS = "runs"        # has code or a driver path for a card of this machine
NEEDS = "needs"      # would run once something the user installs is there
OTHER = "other"      # made for other hardware
UNKNOWN = "unknown"  # the machine's card could not be judged for it

#: The order builds are listed in within one verdict.
ORDER = ("amd-rocm", "hip", "cuda", "sycl", "metal", "vulkan", "cpu")

#: Reasons for which a build cannot use a card of this machine: no card of its maker
#: is here, it has no code for the card, or the libraries it links do not load.
CANNOT_RUN = frozenset({"needs-amd-rx6000", "needs-amd", "needs-nvidia", "needs-intel",
                        "amd-no-build", "hip-no-support", "hip-needs-rocm", "nvidia-arm",
                        "nvidia-no-code", "nvidia-driver", "nvidia-old-linux", "nvidia-nouveau",
                        "needs-card", "needs-driver"})


class Build(NamedTuple):
    """One build for this machine. ``reason`` is a code, ``card`` the short name of
    the graphics card the row is about ("RX 9070 XT", "" when it has none to show),
    ``params`` further values: ``found``, the installed version of what is too old,
    ``needs``, the oldest one that would do, and ``maker``, the maker ("AMD") of a card that
    has no name to show."""
    key: str
    verdict: str
    reason: str
    card: str = ""
    params: dict = {}


def short_card(label: str) -> str:
    """An adapter's display name without its maker and product line: "RX 9070 XT"
    for "AMD Radeon RX 9070 XT", "Radeon 780M" for "AMD Radeon 780M Graphics". A name
    that would leave only "Graphics" is kept whole ("Intel Graphics")."""
    text = re.sub(r"^(?:AMD|NVIDIA|Intel)\s+", "", label.strip(), flags=re.I)
    if text.lower() == "graphics":
        return label.strip()
    text = re.sub(r"^Radeon\s+(?=RX\s)|^GeForce\s+(?=[RG]TX?\s)", "", text, flags=re.I)
    return re.sub(r"\s+Graphics$", "", text) if re.search(r"\d", text) else text


def _card_first(labels: list) -> str:
    """The adapter of *labels* to speak about: the first card, else the first graphics
    inside a processor, else ""."""
    return min(labels, key=hwdetect.in_processor, default="")


def _amd_card(det: hwdetect.Detection, covers) -> str:
    """The display name of the AMD card a build is judged for: with several AMD
    adapters or chips, one whose own name *covers* (``hwdetect.amd_rocm_covers`` or
    ``hip_covers``) accepts, else one it cannot tell, else "" when every name is of a
    card the build has no code for."""
    labels = [n for n in det.gpu_labels if hwdetect.label_vendor(n) == "amd"]
    if max(len(labels), len(det.gpu_archs)) < 2 or not covers(det):
        return _card_first(labels)
    told = {n: covers(hwdetect.Detection(vendors=["amd"], gpu_names=n.lower())) for n in labels}
    for answer in (True, None):
        fitting = [n for n in labels if told[n] is answer]
        if fitting:
            return _card_first(fitting)
    return ""


def main_vendor(det: hwdetect.Detection) -> str:
    """The maker of the card the recommendation is based on, or "" without one."""
    if not det.vendors:
        return ""
    if det.vendors[0] == "amd" and "intel" in det.vendors and not hwdetect.amd_card_is_discrete(det):
        return "intel" if re.search(r"\barc\b", det.gpu_names or "") else "amd"
    return det.vendors[0]


def card_label(det: hwdetect.Detection, vendor: str) -> str:
    """The display name of *vendor*'s card in *det*, or "" when none was read."""
    labels = [n for n in det.gpu_labels if hwdetect.label_vendor(n) == vendor]
    return _card_first(labels)


def _amd_rocm(det, best: str) -> tuple:
    if "amd" not in det.vendors:
        return OTHER, "needs-amd-rx6000"
    covers = hwdetect.amd_rocm_covers(det)
    if covers or best == "amd-rocm":
        return RUNS, "amd-build"
    return (UNKNOWN, "amd-if-rx6000") if covers is None else (OTHER, "amd-no-build")


def _hip(det, best: str) -> tuple:
    if "amd" not in det.vendors:
        return OTHER, "needs-amd"
    covers = hwdetect.hip_covers(det)
    if covers is False and best != "hip":
        return OTHER, "hip-no-support"
    if sys.platform != "win32":
        if (det.rocm or hwdetect.linux_rocm_state()[0]) != "ready":
            old = det.rocm_version.split(".")[0]
            found = {"found": det.rocm_version} if old.isdigit() and int(old) < 7 else {}
            return NEEDS, "hip-needs-rocm", found
        return RUNS, "hip-installed-rocm"
    if covers is None and best != "hip":
        return UNKNOWN, "amd-if-rx5000"
    return RUNS, "hip-beside-amd-rocm" if best == "amd-rocm" else "hip-downloads"


#: What to say of each ``cuda_fit.Obstacle``.
_CUDA_OFF = {"arm": (OTHER, "nvidia-arm"), "code": (OTHER, "nvidia-no-code"),
             "driver": (NEEDS, "nvidia-driver"), "system": (NEEDS, "nvidia-old-linux")}


def _cuda(det, best: str) -> tuple:
    if "nvidia" not in det.vendors:
        return OTHER, "nvidia-nouveau" if hwdetect.on_nouveau(det) == "nvidia" else "needs-nvidia"
    off = hwdetect.cuda_obstacle(det)
    return (*_CUDA_OFF[off.reason], {"needs": off.needs, "found": off.has}) if off else (
        RUNS, "nvidia-build")


def _sycl(det, best: str) -> tuple:
    if "intel" not in det.vendors:
        return OTHER, "needs-intel"
    if not hwdetect.intel_sycl_covers(det):
        return OTHER, "intel-older"
    return (RUNS, "intel-build") if sys.platform == "win32" else (NEEDS, "intel-needs-oneapi")


def _vulkan(det, best: str) -> tuple:
    if not det.vendors:
        return (UNKNOWN, "any-card") if det.other_gpus else (OTHER, "needs-card")
    linux = "-linux" if sys.platform != "win32" else ""
    return RUNS, ("driver-only" if best == "vulkan" else "driver-only-beside") + linux


def _cpu(det, best: str) -> tuple:
    no_card = (det.gpu_state == "none" and not det.other_gpus and not det.driverless
               and sys.platform != "darwin")
    return RUNS, "no-card" if no_card else "processor"


_JUDGES = {
    "amd-rocm": (_amd_rocm, "amd"), "hip": (_hip, "amd"), "cuda": (_cuda, "nvidia"),
    "sycl": (_sycl, "intel"), "metal": (lambda det, best: (RUNS, "apple"), "apple"),
    "vulkan": (_vulkan, ""), "cpu": (_cpu, ""),
}

_AMD_COVERS = {"amd-rocm": hwdetect.amd_rocm_covers, "hip": hwdetect.hip_covers}

_UNREAD = {"amd-rocm": "for-amd-rx6000", "hip": "for-amd", "cuda": "for-nvidia",
           "sycl": "for-intel", "metal": "apple", "vulkan": "any-card", "cpu": "processor"}


def judge_builds(det: hwdetect.Detection) -> list:
    """One :class:`Build` for every build setup-llama can fetch for this system,
    judged for the machine *det* describes: the best one first, then the ones that
    run, need something, are not known to run, and are for other hardware, each in
    ORDER. Exactly one row is BEST, the one ``recommended_install_backend(det)``
    names; no row at all when this system has no build. When the card could not be
    read (``gpu_state`` "unknown") every other row is UNKNOWN, except cpu."""
    best = hwdetect.recommended_install_backend(det)
    unread = det.gpu_state == "unknown"
    rows = []
    for key in ORDER:
        if not hwdetect.has_prebuilt(key):
            continue
        judge, vendor = _JUDGES[key]
        if unread:
            verdict, reason, extra = (RUNS if key == "cpu" else UNKNOWN), _UNREAD[key], {}
        else:
            verdict, reason, *rest = judge(det, best)
            extra = rest[0] if rest else {}
            if reason == "needs-card" and det.driverless or (
                    vendor in det.driverless and vendor not in det.vendors):
                verdict, reason = OTHER, "needs-driver"
        covers = _AMD_COVERS.get(key)
        maker = vendor or main_vendor(det)
        card = short_card(_amd_card(det, covers) if covers else card_label(det, maker))
        if not card and maker in det.vendors:
            extra = {**extra, "maker": hwdetect.vendor_label(maker)}
        rows.append(Build(key, BEST if key == best else verdict, reason, card, extra))
    rank = {BEST: 0, RUNS: 1, UNKNOWN: 2 if not unread else 1, NEEDS: 3, OTHER: 4}
    return sorted(rows, key=lambda b: rank[b.verdict])
