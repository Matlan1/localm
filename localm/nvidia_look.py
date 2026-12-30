# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the NVIDIA cards of this computer are and have free, asked without opening one.

The memory query of CUDA (``cudaMemGetInfo``, in PyTorch ``torch.cuda.mem_get_info``) first opens
the card, which takes some hundred megabytes of it for as long as the asking process holds it. Here the
driver only lists the cards, in the order and with the choice every CUDA program of this process has,
and NVML says what each has free, nvidia-smi where NVML does not."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import subprocess
import sys
import time
import uuid
from typing import Callable, Optional

_INTEGRATED = 18        # CU_DEVICE_ATTRIBUTE_INTEGRATED
#: Shorter than what ``discover`` gives a read in this process (``_TORCH_RESIDENT_READ_TIMEOUT``).
_SMI_TIMEOUT_S = 2
#: Seconds nvidia-smi is not asked again after it did not answer in time.
_SMI_PAUSE_S = 60
_smi_paused_until = 0.0
_log = logging.getLogger("localm")


def may_be_opened(index: int, card: Optional[str], may_open: Optional[dict]) -> bool:
    """Whether the card number *index* with the UUID *card* (None: not known) is one of *may_open*,
    ``{number: UUID or None}``: by the UUID where both are known, else by the number. None names each card."""
    if may_open is None:
        return True
    if card is not None and card in may_open.values():
        return True
    return index in may_open and (card is None or may_open[index] is None)


def as_text(may_open: dict) -> str:
    """*may_open* of :func:`may_be_opened` as one word, for :func:`from_text`."""
    return ",".join(f"{n}={card}" if card else str(n) for n, card in sorted(may_open.items()))


def from_text(text: str) -> dict:
    """What :func:`as_text` made *text* of."""
    pairs = [part.partition("=") for part in text.split(",") if part]
    return {int(n): card or None for n, _, card in pairs}


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _library(windows: str, linux: str) -> ctypes.CDLL:
    if sys.platform != "win32":
        return ctypes.CDLL(linux)
    try:
        return ctypes.WinDLL(windows)       # type: ignore[attr-defined]
    except OSError:
        # Older drivers have NVML only in their own folder.
        folder = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles") or ""
        return ctypes.WinDLL(os.path.join(folder, "NVIDIA Corporation", "NVSMI", windows))  # type: ignore[attr-defined]


def _asker(lib) -> Callable:
    def ask(function: str, *args) -> None:
        if rc := getattr(lib, function)(*args):
            raise OSError(f"{function} returned {rc}")
    return ask


def cards() -> Optional[list]:
    """``[{"index", "name", "total", "free", "pci_bus_id", "device_id", "integrated", "uuid"}, ...]`` of the
    cards CUDA shows this process, by CUDA's own number: ``total`` and ``free`` in bytes, ``free`` that of
    the whole card, None where neither NVML nor nvidia-smi says it, ``device_id`` as ``0000:41:00.0``. None when the
    driver does not answer for each of them, and when one is a part of a card (MIG). Opens no card. Never
    raises. May block on a hanging driver."""
    try:
        cuda = _asker(_library("nvcuda.dll", "libcuda.so.1"))
        cuda("cuInit", ctypes.c_uint(0))
        count = ctypes.c_int()
        cuda("cuDeviceGetCount", ctypes.byref(count))
        found = [_card(cuda, i) for i in range(count.value)]
        memory = _by_nvml([c["uuid"] for c in found])
        if any(c["uuid"] not in memory for c in found):
            memory = {**_by_nvidia_smi(), **memory}
        for card in found:
            whole, free = memory.get(card["uuid"], (0, None))
            if whole > card["total"] * 1.2:
                raise ValueError(f"card {card['index']} is a part of a larger one")
            card["free"] = None if free is None else min(free, card["total"])
        return found
    except (OSError, AttributeError, ValueError) as e:
        _log.debug("the NVIDIA cards were not read without opening them (%s: %s)", type(e).__name__, e)
        return None


def _card(cuda: Callable, index: int) -> dict:
    device, total, integrated = ctypes.c_int(), ctypes.c_size_t(), ctypes.c_int()
    name, place = ctypes.create_string_buffer(256), ctypes.create_string_buffer(32)
    ident = (ctypes.c_ubyte * 16)()
    cuda("cuDeviceGet", ctypes.byref(device), ctypes.c_int(index))
    cuda("cuDeviceGetName", name, ctypes.c_int(len(name)), device)
    cuda("cuDeviceTotalMem_v2", ctypes.byref(total), device)
    cuda("cuDeviceGetUuid", ctypes.byref(ident), device)
    cuda("cuDeviceGetPCIBusId", place, ctypes.c_int(len(place)), device)
    cuda("cuDeviceGetAttribute", ctypes.byref(integrated), ctypes.c_int(_INTEGRATED), device)
    address = place.value.decode("ascii").lower()
    return {"index": index, "name": name.value.decode("utf-8", "replace"), "total": total.value, "free": None,
            "pci_bus_id": int(address.split(":")[1], 16), "device_id": address,
            "integrated": bool(integrated.value), "uuid": f"GPU-{uuid.UUID(bytes=bytes(ident))}"}


def _by_nvml(ids: list) -> dict:
    """``{UUID: (total, free)}`` in bytes of the whole cards *ids*, without those NVML does not answer for."""
    found: dict = {}
    try:
        nvml = _asker(_library("nvml.dll", "libnvidia-ml.so.1"))
        nvml("nvmlInit_v2")
    except (OSError, AttributeError) as e:
        _log.debug("NVML does not answer (%s: %s)", type(e).__name__, e)
        return found
    for card in ids:
        handle, memory = ctypes.c_void_p(), _Memory()
        try:
            nvml("nvmlDeviceGetHandleByUUID", card.encode("ascii"), ctypes.byref(handle))
            nvml("nvmlDeviceGetMemoryInfo", handle, ctypes.byref(memory))
        except (OSError, AttributeError) as e:
            _log.debug("NVML does not answer for %s (%s: %s)", card, type(e).__name__, e)
            continue
        found[card] = (memory.total, memory.free)
    return found


def _by_nvidia_smi() -> dict:
    """:func:`_by_nvml` of every card nvidia-smi lists; {} when it does not answer. After a time without an
    answer it is left alone for ``_SMI_PAUSE_S`` seconds."""
    global _smi_paused_until
    from localm import sysprog
    program = sysprog.find("nvidia-smi")
    if not program or time.monotonic() < _smi_paused_until:
        return {}
    try:
        said = subprocess.run(
            [program, "--query-gpu=uuid,memory.total,memory.free",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=_SMI_TIMEOUT_S,
            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as e:
        _log.debug("nvidia-smi does not answer (%s: %s)", type(e).__name__, e)
        if isinstance(e, subprocess.TimeoutExpired):
            _smi_paused_until = time.monotonic() + _SMI_PAUSE_S
        return {}
    found: dict = {}
    for line in said.stdout.splitlines() if said.returncode == 0 else ():
        with contextlib.suppress(ValueError):
            card, total, free = (part.strip() for part in line.split(","))
            found[card] = (int(total) << 20, int(free) << 20)
    return found
