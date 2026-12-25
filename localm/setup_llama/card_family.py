# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the provisioned runtime was built for the card now in this machine.

Two backends differ by card: the AMD ROCm builds (``amd-rocm``, ``hip``) carry
device code for one GPU family, and the CUDA build comes in a CUDA 12 and a
CUDA 13 line (Blackwell needs 13). The marker (``runtime_dir``) records the
family a build was chosen for. This module is the one place that compares it
with the card in the machine, so the command line, the updater and the GUI
decide the same way.
"""

from __future__ import annotations

import glob
import json
import re
import sys
from functools import partial
from pathlib import Path
from typing import Optional

from localm import card_code
from localm.debuglog import logger
from localm.runtime_location import CARDS_RECORD as _CARDS_RECORD

CARD_BACKENDS = frozenset({"amd-rocm", "hip", "cuda"})

_TARGET_RE = re.compile(rb"gfx[0-9a-f]{3,4}")
#: Bytes read at once, and the length of the longest name _TARGET_RE matches.
_BLOCK, _LONGEST = 4 << 20, 7
_HIP_LIBRARIES = ("ggml-hip.dll", "libggml-hip.so")


def _targets_in(fh) -> set[str]:
    """The architecture names in the open file *fh*, read block by block."""
    found: set[str] = set()
    kept = b""
    while True:
        block = fh.read(_BLOCK)
        data = kept + block
        for m in _TARGET_RE.finditer(data):
            if m.end() < len(data) or not block:
                found.add(m.group().decode("ascii"))
        if not block:
            return found
        kept = data[-_LONGEST:]


def runtime_kernel_targets(binary_dir: Path) -> Optional[set[str]]:
    """The GPU architecture names the ggml-hip library in *binary_dir* carries
    device code for, or None when the folder holds no ggml-hip library or it
    cannot be read."""
    for name in _HIP_LIBRARIES:
        lib = Path(binary_dir) / name
        try:
            if not lib.is_file():
                continue
            if not lib.stat().st_size:
                raise OSError("the file is empty")
            with open(lib, "rb") as fh:
                return _targets_in(fh)
        except OSError as e:
            logger.warning("gpu targets: could not read %s: %s", lib, e)
            return None
    return None


def current_family(backend: str) -> str:
    """The family the build of *backend* should be for on this machine: the AMD
    family of the card (``gfx120x``) for ``amd-rocm`` and ``hip``, the CUDA
    line (``cuda-13``) for ``cuda``; "" when *backend* does not depend on the
    card or the card cannot be read."""
    try:
        if backend in ("amd-rocm", "hip"):
            from localm import hwdetect
            return hwdetect.amd_family()
        if backend == "cuda":
            from localm import setup_llama as sl
            info = sl.nvidia_preflight()
            return info.cuda_line if info.present and info.caps else ""
    except Exception as e:  # noqa: BLE001 - a failed card read keeps the install
        logger.warning("could not read the %s card family: %s: %s", backend,
                       type(e).__name__, e)
    return ""


def replacement_backend(backend: Optional[str]) -> str:
    """"hip" when *backend* is "amd-rocm" and, on Windows, this machine's GPU has
    no amd-rocm build while the hip build serves it
    (``hwdetect.amd_windows_backend``), else "". The chips are asked only when
    :func:`current_family` reads the card; no other adapter query is made."""
    if backend != "amd-rocm" or sys.platform != "win32" or not current_family(backend):
        return ""
    try:
        from localm import hwdetect
        card = hwdetect.Detection(vendors=["amd"], gpu_archs=hwdetect.amd_gpu_archs())
        return "hip" if hwdetect.amd_windows_backend(card) == "hip" else ""
    except Exception as e:  # noqa: BLE001 - a failed card read keeps the install
        logger.warning("could not read the AMD card: %s: %s", type(e).__name__, e)
        return ""


#: The maker whose cards the build of a backend runs on.
_BACKEND_MAKER = {"cuda": "nvidia", "amd-rocm": "amd", "hip": "amd", "sycl": "intel"}

#: Answers of :func:`foreign_build`: no card of the build's maker is here, and no other
#: graphics card either.
CARD_AWAY = "away"


# The words an ``lspci`` line has for a device its list of names does not know.
_UNNAMED_CARD = re.compile(r"\bdevice [0-9a-f]{4}\b")


def foreign_build(backend: Optional[str], det=None) -> str:
    """Whether the *backend* build has code for no graphics chip of this machine: the
    backend to install instead when a separate card is there, :data:`CARD_AWAY` when there
    is none (only graphics inside a processor, or nothing), else "". "" also when the
    adapters could not be listed or one has no name to judge it by. Detects the hardware
    when *det* (``hwdetect.detect``) is not given."""
    maker = _BACKEND_MAKER.get(backend or "")
    if not maker:
        return ""
    try:
        import dataclasses

        from localm import hwdetect
        det = det or hwdetect.detect()
        if not det.probe_ok:
            return ""
        det = dataclasses.replace(det, vendors=hwdetect.named_vendors(det))
        covers = {"amd-rocm": hwdetect.amd_rocm_covers, "hip": hwdetect.hip_covers,
                  "sycl": hwdetect.intel_sycl_covers}.get(backend or "")
        cards = hwdetect.separate_card_vendors(det)
        fits = covers(det) if covers else True
        if maker in det.vendors and (fits or (fits is None and (maker in cards or not cards))):
            return ""
        if not cards:
            return "" if _UNNAMED_CARD.search(det.gpu_names) else CARD_AWAY
        best = hwdetect.recommended_install_backend(det)
        return best if best != backend else ""
    except Exception as e:  # noqa: BLE001 - a failed card read keeps the install
        logger.warning("could not compare the %s build with the graphics cards: %s: %s",
                       backend, type(e).__name__, e)
        return ""


def lacks_kernels(backend: str, det=None) -> bool:
    """Whether the *backend* build surely has no code for the AMD graphics of this machine,
    which it finds all the same."""
    from localm import hwdetect
    covers = {"amd-rocm": hwdetect.amd_rocm_covers, "hip": hwdetect.hip_covers}.get(backend)
    if covers is None:
        return False
    det = det or hwdetect.detect()
    return "amd" in hwdetect.named_vendors(det) and covers(det) is False


def _family_from_files(target: Path, backend: str, now: str) -> str:
    """The family the runtime files in *target* serve, for a marker that records
    none: the families of the gfx targets in the ggml-hip library (*now* when it
    carries one for the card), or the CUDA line of the bundled cudart library;
    "" when the files do not say."""
    if backend in ("amd-rocm", "hip"):
        from localm import hwdetect
        targets = runtime_kernel_targets(target) or set()
        families = sorted({hwdetect.family_of_arch(t) for t in targets} - {""})
        if not families:
            return ""
        return now if now in families else families[0]
    if backend == "cuda":
        for line, number in (("cuda-13", "13"), ("cuda-12", "12")):
            for pattern in (f"cudart64_{number}*", f"libcudart.so.{number}*"):
                if glob.glob(str(Path(target) / pattern)):
                    return line
    return ""


def moved_card(target: Path, backend: Optional[str]) -> Optional[tuple]:
    """``(built_for, now)`` when the *backend* runtime in *target* was built for
    another card family than the one in this machine, else None. The family is
    the one the marker records; a marker that records none is answered from the
    runtime files (:func:`_family_from_files`). None also when *backend* does
    not depend on the card, the card cannot be read, or the files do not say."""
    if backend not in CARD_BACKENDS:
        return None
    now = current_family(backend)
    if not now:
        return None
    import localm.setup_llama as _sl
    built = _sl._provisioned_family(target) or _family_from_files(target, backend, now)
    if not built or built == now or (backend == "cuda" and _runs_here(built)) or (
            backend == "hip" and _has_kernels(target)):
        return None
    return built, now


def _has_kernels(target: Path) -> bool:
    """Whether the hip build in *target* has code for the card of this machine. The Linux
    build has code for every family; the Windows one needs the ROCm libraries of the family."""
    from localm import hwdetect
    archs = hwdetect.amd_gpu_archs()
    return sys.platform != "win32" and bool(archs) and (
        hwdetect._discrete_first(archs)[0] in (runtime_kernel_targets(target) or ()))


def _runs_here(line: str) -> bool:
    """Whether the CUDA build *line* has code that runs with the driver for every NVIDIA card
    of this machine that any build has code for; False also when the compute capability of the
    cards cannot be read."""
    import localm.setup_llama as _sl
    from localm.setup_llama.cuda import cuda_build_on, served_caps
    info = _sl.nvidia_preflight()
    caps = served_caps(info.caps)
    build = cuda_build_on(line, caps) if caps else None
    return build is not None and info.driver_runs(build.needs)


def engine(folder) -> Optional[card_code.Engine]:
    """What the llama.cpp build in *folder* can compute on; None for a build the user supplied
    and for one that is not made for the cards of one maker."""
    import localm.setup_llama as _sl
    from localm import rocm_paths
    from localm.setup_llama.runtime_dir import _read_marker
    folder = Path(folder)
    backend = _sl._provisioned_backend(folder)
    if backend not in CARD_BACKENDS:
        return None
    maker, marker = _BACKEND_MAKER[backend], _read_marker(folder) or []
    return card_code.Engine(
        "GGUF models", maker, " ".join([str(folder), *marker]),
        partial(_lacks, folder), (folder, *rocm_paths.rocm_runtime_dirs()) if maker == "amd" else ())


def _lacks(folder: Path, chips: list, driver: tuple) -> Optional[list]:
    """``Engine.lacks`` of the build in *folder*: by the code in its ROCm library, else by
    ``pins._CUDA_BUILDS``, which says nothing about the builds of another release."""
    if have := runtime_kernel_targets(folder):
        return ["" if chip in have else "code" for chip in chips]
    import localm.setup_llama as _sl
    from localm.cuda_fit import ver as _ver, ver_at_least as _ver_at_least
    from localm.setup_llama.cuda import cuda_build_on
    from localm.setup_llama.pins import _PINNED_TAG
    line = _sl._provisioned_family(folder) or ""
    if _sl._provisioned_build(folder) != _PINNED_TAG or not cuda_build_on(line, [(99, 0)]):
        return None
    builds = (cuda_build_on(line, [_ver(chip)]) for chip in chips)
    return ["code" if b is None else "" if _ver_at_least(driver, b.needs) else "driver" for b in builds]


# ------------------------------------------------------------------ the record of the cards

def read_cards(lib: Path) -> dict:
    """``{"cards", "later", "idle", "table"}`` of the runtime in *lib*. *cards*: the makers of the
    separate graphics cards there when its build was chosen (None: not known); *later*: the
    notices answered with "Not now"; *idle*: the parts and cards with which it was tried
    and found no device; *table*: whether its build was chosen by ``cuda_fit.BUILDS``; *waits*:
    whether an NVIDIA card had to wait for another driver or a newer Linux then to use CUDA."""
    data = None
    try:
        data = json.loads((lib / _CARDS_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        pass
    data = data if isinstance(data, dict) else {}
    cards, later = data.get("cards"), data.get("later")
    return {"cards": cards if isinstance(cards, list) else None,
            "later": later if isinstance(later, list) else [], "idle": data.get("idle"),
            "table": data.get("table") is True, "waits": data.get("waits") is True}


def write_cards(lib: Path, record: dict) -> None:
    """Write what :func:`read_cards` reads. A failure is logged."""
    from localm.update_mechanism import disk
    try:
        disk.write_json(lib / _CARDS_RECORD, record)
    except (OSError, disk.Held) as e:
        logger.warning("could not record the graphics cards of this install: %s", e)


def idle(backend: str, cards: list) -> bool:
    """Whether the *backend* build runs on no card of the makers *cards*."""
    return backend == "cpu" or (backend in _BACKEND_MAKER and _BACKEND_MAKER[backend] not in cards)


def note_cards(lib: Path, backend: str, *, chosen: bool) -> None:
    """Record for the *backend* runtime in *lib* which separate graphics cards are there
    now. *chosen*: somebody installs or picks the build; else what is recorded stays, and
    nothing is recorded while a separate card is idle. A failure is logged."""
    from localm import hwdetect
    try:
        was = {"later": [], "idle": None, "table": True} if chosen else read_cards(lib)
        if was.get("cards") is not None:
            return
        det = hwdetect.detect()
        cards = hwdetect.separate_card_vendors(det)
        off = hwdetect.cuda_obstacle(det)
        if chosen and (off and off.reason in ("driver", "system") or hwdetect.on_nouveau(det) == "nvidia"):
            was["waits"] = True
        if chosen or (det.probe_ok and not (cards and idle(backend, cards))):
            write_cards(lib, {**was, "cards": cards if det.probe_ok else None})
    except Exception as e:  # noqa: BLE001 - an install never fails over this record
        logger.warning("could not record the graphics cards of this install: %s", e)


def moved_card_note(backend: str, moved: tuple) -> str:
    """The sentence naming a moved card, for the command line and the updater."""
    from localm import hwdetect

    def cards(family: str) -> str:
        fam = hwdetect.AMD_ROCM_FAMILIES.get(family)
        return f"{fam.series} cards" if fam else family
    built, now = moved
    return (f"the installed {backend} build was made for {cards(built)}, and this machine's "
            f"card needs the one for {cards(now)}")
