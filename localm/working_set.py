# SPDX-License-Identifier: AGPL-3.0-or-later
"""This process's working set on Windows, and the available-RAM floors a model
load keeps.

A load that memory-maps the model file reads every page of it through the
mapping, and Windows keeps those pages in the loading process's working set,
the pages of tensors already copied to VRAM included. :func:`trim_own_working_set`
moves them to the standby list, where they count as available RAM again and a
page read later comes back without a disk read. :class:`LowRamTrimmer` does
that during a load whenever available RAM falls under
:data:`LOW_RAM_TRIM_BYTES`. Off Windows the trims do nothing. :class:`RamWatch`
stops a load whose available RAM falls under :data:`LOW_RAM_CANCEL_BYTES`
(:class:`LoadOutOfRamError`), on every platform.
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Optional

logger = logging.getLogger("localm")

GIB = 1024 ** 3

# Available RAM under which a load trims its own working set.
LOW_RAM_TRIM_BYTES = 4 * GIB
# Available RAM under which a reload of a loaded model is cancelled; below
# LOW_RAM_TRIM_BYTES and above 2 GiB.
LOW_RAM_CANCEL_BYTES = 2 * GIB + 256 * 1024 ** 2


def trim_own_working_set() -> Optional[int]:
    """Remove as many pages as Windows allows from this process's working
    set (``SetProcessWorkingSetSize`` with -1, -1). Returns the bytes the
    working set shrank by, or None off Windows or when the call failed (logged
    at DEBUG). Never raises."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        import psutil
        me = psutil.Process()
        before = me.memory_info().rss
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                                 ctypes.c_size_t]
        size = ctypes.c_size_t(-1).value
        if not k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), size, size):
            logger.debug("working set: trim failed (error %s)", ctypes.get_last_error())
            return None
        return max(0, before - me.memory_info().rss)
    except Exception as exc:   # noqa: BLE001 - a failed trim leaves the working set as it was
        logger.debug("working set: trim failed (%s: %s)", type(exc).__name__, exc)
        return None


def available_ram() -> Optional[int]:
    """Available system RAM in bytes, or None when it cannot be read."""
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:   # noqa: BLE001 - an unreadable reading is reported as None
        return None


class LowRamTrimmer:
    """Context manager: while the block runs, a thread reads available RAM
    every *interval* seconds and trims this process's working set
    (:func:`trim_own_working_set`) when it is under *floor* bytes, at most
    once per *spacing* seconds. ``trims`` counts the trims and ``freed`` the
    bytes they freed. Does nothing off Windows."""

    def __init__(self, floor: int = LOW_RAM_TRIM_BYTES, interval: float = 0.25,
                 spacing: float = 1.0) -> None:
        self.floor = floor
        self.interval = interval
        self.spacing = spacing
        self.trims = 0
        self.freed = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        import time
        last = 0.0
        while not self._stop.wait(self.interval):
            available = available_ram()
            now = time.monotonic()
            if available is None or available >= self.floor or now - last < self.spacing:
                continue
            last = now
            freed = trim_own_working_set()
            if freed is not None:
                self.trims += 1
                self.freed += freed

    def __enter__(self) -> LowRamTrimmer:
        if sys.platform == "win32":
            self._thread = threading.Thread(target=self._run, name="localm-low-ram-trim",
                                            daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


class LoadOutOfRamError(RuntimeError):
    """A model load stopped because available system RAM fell under
    :data:`LOW_RAM_CANCEL_BYTES` while it ran (:class:`RamWatch`). ``name`` is
    the model and ``available`` that reading in bytes."""

    def __init__(self, name: str, available: int) -> None:
        self.name = name
        self.available = available
        super().__init__(
            f"'{name}' was not loaded: available system RAM fell to {available / GIB:.1f} GB "
            f"while it loaded, under the {LOW_RAM_CANCEL_BYTES / GIB:.2f} GB localm keeps "
            "free, so the load was stopped. Close other programs to free RAM, or use a "
            "smaller model or quant.")


class RamWatch:
    """Context manager: while the block runs, a thread reads available system
    RAM (:func:`available_ram`) every *interval* seconds and, the first time
    it is under :data:`LOW_RAM_CANCEL_BYTES`, keeps that reading as ``low``
    and sets *cancel* (a ``threading.Event``)."""

    def __init__(self, cancel: threading.Event, interval: float = 0.25) -> None:
        self.cancel = cancel
        self.interval = interval
        self.low: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            available = available_ram()
            if available is not None and available < LOW_RAM_CANCEL_BYTES:
                self.low = available
                self.cancel.set()
                return

    def __enter__(self) -> RamWatch:
        self._thread = threading.Thread(target=self._run, name="localm-load-ram-watch",
                                        daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
