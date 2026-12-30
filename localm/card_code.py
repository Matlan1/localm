# SPDX-License-Identifier: AGPL-3.0-or-later
"""The graphics cards an installed engine cannot compute on.

Only a card proven to be without code is named (:func:`unfit_cards`) and hidden from the
engine (:func:`hide_unfit_cards`): none is when a card or the build cannot be read, when two
cards share a PCI bus, and when no card would be left. The answer stands in the environment,
so the processes this one starts go by it, until the build or a visibility variable changes.
"""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from localm import card_use, gpu_usage, hwdetect, linux_gpus, runtime_choice
from localm.debuglog import logger

# What the runtime of each maker reads; the first one hides the cards.
_VISIBLE = {"nvidia": ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"),
            "amd": ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
_HIP_PROBE = Path(__file__).with_name("setup_llama") / "_hip_probe.py"
_NVML_LIMIT_S, _PROBE_LIMIT_S, _AMD_VENDOR_ID = 5.0, 30, 0x1002
_WHY = {"code": "the installed engine does not support it",
        "driver": "the installed engine needs a newer NVIDIA driver for it"}


class Engine(NamedTuple):
    """An installed engine. *lacks* takes the chips of cards and the CUDA version of the driver:
    "" for each chip it computes on, else a key of ``_WHY``; None when that is not known."""
    use: str
    maker: str
    build: str
    lacks: Callable[[list, tuple], Optional[list]]
    folders: tuple = ()


class Card(NamedTuple):
    """A card: its name, chip ("8.9", "gfx1201"), PCI bus, how the visibility variable of
    its maker names it, and whether it is not graphics inside the processor."""
    name: str
    chip: str
    bus: int
    id: str
    separate: bool = True


class Unfit(NamedTuple):
    """A card the engine cannot compute on; *why* is a key of ``_WHY``."""
    name: str
    chip: str
    bus: int
    why: str
    use: str

    def sentence(self) -> str:
        return f"{self.name} is not used for {self.use}: {_WHY[self.why]}."


def _nvidia_cards() -> tuple[list, tuple]:
    """Every NVIDIA card in the order of the PCI bus, and the CUDA version of the driver.
    Raises FileNotFoundError without NVML, OSError or AttributeError when it does not answer."""
    try:
        lib = ctypes.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
    except OSError as e:
        raise FileNotFoundError(str(e)) from e

    def ask(function: str, *args) -> None:
        if rc := getattr(lib, function)(*args):
            raise OSError(f"{function} returned {rc}")
    version, count = ctypes.c_int(), ctypes.c_uint()
    ask("nvmlInit_v2")
    ask("nvmlSystemGetCudaDriverVersion", ctypes.byref(version))
    ask("nvmlDeviceGetCount_v2", ctypes.byref(count))
    cards = []
    for i in range(count.value):
        card, major, minor = ctypes.c_void_p(), ctypes.c_int(), ctypes.c_int()
        name, uuid, pci = (ctypes.create_string_buffer(256) for _ in range(3))
        ask("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(i), ctypes.byref(card))
        ask("nvmlDeviceGetName", card, name, ctypes.c_uint(96))
        ask("nvmlDeviceGetUUID", card, uuid, ctypes.c_uint(96))
        ask("nvmlDeviceGetCudaComputeCapability", card, ctypes.byref(major), ctypes.byref(minor))
        ask("nvmlDeviceGetPciInfo_v3", card, pci)    # 16 characters, the domain, the bus, the device
        place = [int.from_bytes(pci.raw[at:at + 4], "little") for at in (16, 20, 24)]
        cards.append((place, Card(name.value.decode("utf-8", "replace"), f"{major.value}.{minor.value}",
                                  place[1], uuid.value.decode("ascii"))))
    cards.sort(key=lambda c: c[0])
    return [c for _place, c in cards], (version.value // 1000, version.value % 1000 // 10)


def nvidia_ids() -> dict:
    """``{PCI bus number: UUID}`` of the NVIDIA cards, without those that share a bus number;
    {} when the driver does not answer. Opens no card. Never raises."""
    try:
        cards, _driver = _nvidia_cards()
    except (OSError, AttributeError) as e:
        logger.debug("the ids of the NVIDIA cards were not read (%s: %s)", type(e).__name__, e)
        return {}
    buses = [c.bus for c in cards]
    return {c.bus: c.id for c in cards if buses.count(c.bus) == 1}


def _entries(value: Optional[str]) -> list:
    return [e.strip() for e in (value or "").split(",") if e.strip()]


def _shown_nvidia(cards: list) -> Optional[list]:
    """Those of *cards* CUDA_VISIBLE_DEVICES shows, in its order; None when it numbers them
    in an order that is not known here. [] when it shows one card at most."""
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        return cards
    entries = _entries(os.environ["CUDA_VISIBLE_DEVICES"])
    if len(entries) < 2:
        return []
    by_bus = os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    shown = []
    for entry in entries:
        found = (cards[int(entry):int(entry) + 1] if by_bus and entry.isdigit() else
                 [c for c in cards if entry.startswith("GPU-") and c.id.startswith(entry)])
        if len(found) != 1:
            return None
        shown += found
    return shown


def _separate_amd_cards() -> list:
    """What tells the AMD cards of this machine apart, without graphics inside the processor."""
    if sys.platform == "win32":
        names = [(hwdetect._adapter_label(a[3]), a[4]) for a in gpu_usage._dxgi_adapters(
            gpu_usage._DXGI_MEMORY_SEGMENT_GROUP_LOCAL, with_luid=True)]
        return [f"{n} {luid}" for n, luid in names
                if hwdetect.label_vendor(n) == "amd" and not hwdetect.in_processor(n)]
    return [f"{c.address} {c.device_id}" for c in linux_gpus.read_cards(nvml=False, load=False)
            if c.vendor == _AMD_VENDOR_ID and not c.integrated]


def _amd_cards(folders: tuple) -> list:
    """The AMD cards the HIP runtime in *folders* shows, in its order, read in a child. Raises
    OSError or ValueError when one cannot be read."""
    r = subprocess.run([sys.executable, "-I", str(_HIP_PROBE), "--cards", *map(str, folders)],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       timeout=_PROBE_LIMIT_S, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise OSError(r.stderr.strip() or f"the GPU check ended with exit code {r.returncode}")
    chosen = _entries(os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES"))
    cards = []
    for line in r.stdout.splitlines():
        number, bus, integrated, chip, name = line.split(" ", 4)
        if chip == "?":
            raise ValueError(f"card {number} did not name its chip")
        inside = integrated == "1" or (integrated == "?" and chip in hwdetect.AMD_INTEGRATED_ARCHS)
        cards.append(Card(name, chip, int(bus, 16), chosen[int(number)] if chosen else number, not inside))
    return cards


def _read(engine: Engine, amd: list) -> dict:
    """Read the cards (*amd*: :func:`_separate_amd_cards`) and judge them for *engine*:
    ``{"unfit", "show" (for the first visibility variable), "note" (for the person)}``."""
    if engine.maker == "nvidia":
        cards, driver = linux_gpus._bounded(_nvidia_cards, _NVML_LIMIT_S) or ([], ())
        shown = _shown_nvidia(cards)
    else:
        shown = cards = _amd_cards(engine.folders) if len(amd) > 1 else []
        driver = ()
    judged = [c for c in (cards if shown is None else shown) if c.separate]
    lacks = engine.lacks([c.chip for c in judged], driver) if len(judged) > 1 else []
    note, out = "", {c.id: Unfit(runtime_choice.short_card(c.name), c.chip, c.bus, why, engine.use)
                     for c, why in zip(judged, lacks or [], strict=False) if why}
    if lacks is None or len(out) == len(judged) or len({c.bus for c in cards}) != len(cards):
        out = {}
    elif out and shown is None:
        note = (f"The installed engine cannot use {', '.join(c.name for c in out.values())}. It may be in "
                "use: CUDA_VISIBLE_DEVICES numbers the cards in an order LocaLM does not know.")
        out = {}
    (logger.info if len(judged) > 1 else logger.debug)(
        "cards for %s: %s, not used: %s %s", engine.use, [c.chip for c in judged],
        [c.sentence() for c in out.values()], note)
    return {"unfit": [list(c) for c in out.values()], "note": note,
            "show": ",".join(c.id for c in shown or [] if c.id not in out)}


def answer(engine: Optional[Engine], *, ask: bool = False, kept: bool = True) -> dict:
    """What :func:`_read` answers for *engine*: the *kept* answer, else with *ask* (blocks) a new
    one. {} without either, where every card is hidden ("-1"), and, kept as well, when the cards
    cannot be read. For AMD the last one serves while :func:`_separate_amd_cards` is the same."""
    if engine is None:
        return {}
    seen = [os.environ.get(name) for name in _VISIBLE[engine.maker]]
    if "-1" in seen:
        return {}
    place, key, amd = f"LOCALM_CARDS_FOR_{engine.use.split()[0].upper()}", [engine.build, *seen], []
    try:
        last = json.loads(os.environ.get(place) or "[0, {}, 0]")
        if kept and last[0] == key:
            return last[1]
        if not ask:
            return {}
        amd = _separate_amd_cards() if engine.maker == "amd" else []
        if amd and last[1] and last[::2] == [key, amd]:
            return last[1]
        found = _read(engine, amd)
    except Exception as e:  # noqa: BLE001 - the engine then runs with every card
        (logger.debug if isinstance(e, FileNotFoundError) else logger.warning)(
            "the cards for %s could not be read, none is left out: %s: %s", engine.use,
            type(e).__name__, e)
        found = {}
    os.environ[place] = json.dumps([key, found, amd])
    return found


def unfit_cards(engine: Optional[Engine], *, ask: bool = False) -> list:
    """The cards :class:`Unfit` for *engine* in the last :func:`answer`, or with *ask* a new one."""
    return [Unfit(*c) for c in answer(engine, ask=ask, kept=not ask).get("unfit", [])]


def hide_unfit_cards(engine: Optional[Engine]) -> None:
    """Hide the :func:`unfit_cards` from this process, before it loads a library of the engine. It
    goes by the same :func:`answer` as the plan of the load. A process that sees only the cards of its load
    (:func:`localm.card_use.enter`) is left as it is."""
    if card_use.entered():
        return
    found = answer(engine, ask=True)
    if engine is not None and found.get("unfit"):
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)    # HIP reads it as well
        os.environ[_VISIBLE[engine.maker][0]] = found["show"]
