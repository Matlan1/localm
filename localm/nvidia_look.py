# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the NVIDIA cards of this computer are and have free, asked without opening one.

The memory query of CUDA (``cudaMemGetInfo``, in PyTorch ``torch.cuda.mem_get_info``) first opens
the card, which takes some hundred megabytes of it for as long as the asking process holds it. Here the
driver only lists the cards, in the order and with the choice every CUDA program of this process has,
and NVML says what each has free."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import uuid
from typing import Callable, Optional

_INTEGRATED = 18        # CU_DEVICE_ATTRIBUTE_INTEGRATED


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
    the whole card, ``device_id`` as ``0000:41:00.0``. None when the driver or NVML does not answer for each
    of them, and when one is a part of a card (MIG). Opens no card. Never raises. May block on a hanging driver."""
    try:
        cuda = _asker(_library("nvcuda.dll", "libcuda.so.1"))
        nvml = _asker(_library("nvml.dll", "libnvidia-ml.so.1"))
        cuda("cuInit", ctypes.c_uint(0))
        nvml("nvmlInit_v2")
        count = ctypes.c_int()
        cuda("cuDeviceGetCount", ctypes.byref(count))
        return [_card(cuda, nvml, i) for i in range(count.value)]
    except (OSError, AttributeError, ValueError) as e:
        logging.getLogger("localm").debug("the NVIDIA cards were not read without opening them (%s: %s)", type(e).__name__, e)
        return None


def _card(cuda: Callable, nvml: Callable, index: int) -> dict:
    device, total, integrated = ctypes.c_int(), ctypes.c_size_t(), ctypes.c_int()
    name, place = ctypes.create_string_buffer(256), ctypes.create_string_buffer(32)
    ident = (ctypes.c_ubyte * 16)()
    cuda("cuDeviceGet", ctypes.byref(device), ctypes.c_int(index))
    cuda("cuDeviceGetName", name, ctypes.c_int(len(name)), device)
    cuda("cuDeviceTotalMem_v2", ctypes.byref(total), device)
    cuda("cuDeviceGetUuid", ctypes.byref(ident), device)
    cuda("cuDeviceGetPCIBusId", place, ctypes.c_int(len(place)), device)
    cuda("cuDeviceGetAttribute", ctypes.byref(integrated), ctypes.c_int(_INTEGRATED), device)
    card = f"GPU-{uuid.UUID(bytes=bytes(ident))}"
    handle, memory = ctypes.c_void_p(), _Memory()
    nvml("nvmlDeviceGetHandleByUUID", card.encode("ascii"), ctypes.byref(handle))
    nvml("nvmlDeviceGetMemoryInfo", handle, ctypes.byref(memory))
    if memory.total > total.value * 1.2:
        raise ValueError(f"card {index} is a part of a larger one")
    address = place.value.decode("ascii").lower()
    return {"index": index, "name": name.value.decode("utf-8", "replace"), "total": total.value,
            "free": min(memory.free, total.value), "pci_bus_id": int(address.split(":")[1], 16),
            "device_id": address, "integrated": bool(integrated.value), "uuid": card}
