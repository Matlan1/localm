# SPDX-License-Identifier: AGPL-3.0-or-later
"""How many threads llama.cpp gets for the part of a model the processor computes.

:func:`automatic` is one thread for each fast real core this process may use, at
least 4 where it may use 4 real cores, and never more than :func:`limit`. The
``cpu_threads`` setting replaces it with a number of the user's own (0 is automatic).

A worker process calls :func:`configure` with that setting before it loads a model.
From then on every llama.cpp context it makes gets :func:`context_threads`, and its
picture encoder and speech get :func:`encoder_threads`. A process that never calls
it keeps llama.cpp's own default for its contexts.
"""

from __future__ import annotations

import ctypes
import functools
import os
import platform
import struct
import sys
from pathlib import Path
from typing import NamedTuple, Optional

from localm import cgroup
from localm.debuglog import logger

SETTING = "cpu_threads"
MOST = 512   # GGML_MAX_N_THREADS
LEAST_WITH_CORES = 4

_CPU_DIR = Path("/sys/devices/system/cpu")
_INTEL_FAST = Path("/sys/devices/cpu_core/cpus")

_setting: Optional[int] = None


class Cores(NamedTuple):
    """Real cores this process may use: the fast ones, and all of them."""

    fast: int
    real: int


def from_config(cfg: dict) -> int:
    """The ``cpu_threads`` setting in *cfg* as 0 (automatic) to :data:`MOST`; 0 for
    a missing, negative or unreadable value (an unreadable one is logged)."""
    raw = cfg.get(SETTING, 0)
    try:
        return min(MOST, max(0, int(raw or 0)))
    except (TypeError, ValueError):
        logger.warning("%s is set but not a valid number (%r); the number of processor "
                       "cores for models is automatic", SETTING, raw)
        return 0


def configure(setting: int) -> int:
    """Use *setting* (0 is automatic) for the contexts of this process and return
    the number they get."""
    global _setting
    _setting = min(MOST, max(0, int(setting or 0)))
    n = context_threads() or 0
    logger.info("processor cores for models: %d (%s)", n,
                "set by the user" if _setting else "automatic")
    return n


def context_threads() -> Optional[int]:
    """Threads for a llama.cpp context of this process, or None when
    :func:`configure` was never called in it."""
    if _setting is None:
        return None
    return _setting or automatic()


def encoder_threads() -> int:
    """Threads for the picture encoder and for speech: the user's number, else all
    logical processors but one, at most :func:`limit`."""
    if _setting:
        return _setting
    return max(1, min((os.cpu_count() or 4) - 1, limit()))


def automatic() -> int:
    """The number used without a setting. Cores that cannot be told apart count as
    half of the processors this process may use, at least 4."""
    cores, most = usable_cores(), limit()
    if cores is None:
        _say_unreadable(allowed_processors())
        return min(most, max(LEAST_WITH_CORES, allowed_processors() // 2))
    return max(1, min(most, max(cores.fast, min(LEAST_WITH_CORES, cores.real))))


@functools.lru_cache(maxsize=1)
def _say_unreadable(processors: int) -> None:
    """Log, once in a process, that the cores could not be read."""
    logger.warning("the processor's real cores could not be read; models get half of "
                   "its %d logical processors", processors)


def limit() -> int:
    """The most threads that can run at once: the logical processors this process may
    use, and a container's processor allowance rounded down, at least 1."""
    most = min(MOST, allowed_processors())
    allowance = processor_allowance()
    if allowance is not None:
        most = min(most, int(allowance))
    return max(1, most)


def processor_allowance() -> Optional[float]:
    """How many processors a container lets this process use, or None for no limit."""
    if not sys.platform.startswith("linux"):
        return None
    return cgroup.processors()


def usable_cores() -> Optional[Cores]:
    """The real cores this process may use, or None when the system does not say."""
    try:
        if sys.platform == "win32":
            return _windows_cores()
        if sys.platform == "darwin":
            return _mac_cores(_sysctl)
        return _linux_cores(_CPU_DIR, _INTEL_FAST, _affinity(), platform.machine())
    except (OSError, AttributeError, ValueError, struct.error) as e:
        logger.debug("reading the processor's cores failed: %s: %s", type(e).__name__, e)
        return None


def _affinity() -> Optional[set]:
    """The numbers of the logical processors this process may use (Linux), or None
    when the system does not say."""
    get = getattr(os, "sched_getaffinity", None)
    try:
        return set(get(0)) if get is not None else None
    except OSError as e:
        logger.debug("reading the processors of this process failed: %s", e)
        return None


def allowed_processors() -> int:
    """The logical processors this process may use; all of them when the system does
    not say."""
    everything = os.cpu_count() or LEAST_WITH_CORES
    if sys.platform == "win32":
        try:
            mask = _windows_mask()
        except (OSError, AttributeError) as e:
            logger.debug("reading the processors of this process failed: %s", e)
            mask = None
        return mask.bit_count() if mask else everything
    allowed = _affinity()
    return len(allowed) if allowed else everything


# ---- Linux ----

def _number_list(text: str) -> set:
    """The numbers of a kernel list such as ``0-7,16``."""
    out: set = set()
    for part in text.strip().split(","):
        first, _, last = part.partition("-")
        if first:
            out.update(range(int(first), int(last or first) + 1))
    return out


def _read(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="ascii").strip()
    except OSError:
        return None


def _linux_cores(cpus: Path, intel_fast: Path, allowed: Optional[set],
                 machine: str) -> Optional[Cores]:
    """Cores from the topology under *cpus*, counting the processors in *allowed*
    (None for all there are). With two kinds of cores the fast ones are those of
    *intel_fast* (Intel), or on ARM those with at least three quarters of the
    highest ``cpu_capacity``."""
    core_of: dict = {}
    for d in cpus.glob("cpu[0-9]*"):
        n = int(d.name[3:])
        siblings = _read(d / "topology" / "thread_siblings_list")
        if siblings is not None and (allowed is None or n in allowed):
            core_of[n] = siblings
    if not core_of:
        return None
    fast = set(core_of)
    named = _read(intel_fast)
    if named:
        fast &= _number_list(named)
    elif machine.lower().startswith(("aarch64", "arm")):
        capacity = {n: int(_read(cpus / f"cpu{n}" / "cpu_capacity") or 0) for n in core_of}
        fast = {n for n, c in capacity.items() if c * 4 >= max(capacity.values()) * 3}
    return Cores(len({core_of[n] for n in fast or core_of}), len(set(core_of.values())))


# ---- Windows ----

_RELATION_PROCESSOR_CORE = 0
_CORE_HEAD = struct.Struct("<IIBB20xH")   # relationship, size, flags, speed class, groups
_GROUP_MASK = struct.Struct("<QH6x")


def _core_records(raw: bytes) -> list:
    """``(speed class, [(group, mask), ...])`` for each real core in the records of
    ``GetLogicalProcessorInformationEx``."""
    out, at = [], 0
    while at < len(raw):
        kind, size, _flags, speed, groups = _CORE_HEAD.unpack_from(raw, at)
        if size <= 0:
            raise ValueError("a processor record without a size")
        if kind == _RELATION_PROCESSOR_CORE:
            masks = [_GROUP_MASK.unpack_from(raw, at + _CORE_HEAD.size + i * _GROUP_MASK.size)
                     for i in range(groups)]
            out.append((speed, [(group, mask) for mask, group in masks]))
        at += size
    return out


def _count_windows_cores(raw: bytes, mask: Optional[int], maker: str) -> Optional[Cores]:
    """Cores of the records *raw* that meet the affinity *mask* (None for all). The
    highest speed class is the fast one, except on AMD, whose cores all count."""
    speeds = [speed for speed, places in _core_records(raw)
              if mask is None or any(m & mask for _group, m in places)]
    if not speeds:
        return None
    if "AuthenticAMD" in maker:
        return Cores(len(speeds), len(speeds))
    return Cores(speeds.count(max(speeds)), len(speeds))


def _windows_mask() -> Optional[int]:
    """The affinity mask of this process, or None when it cannot be read or the PC
    has more than one group of 64 processors, which one mask cannot name."""
    if sys.platform != "win32":
        return None
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetActiveProcessorGroupCount.restype = ctypes.c_ushort
    if k.GetActiveProcessorGroupCount() != 1:
        return None
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                                         ctypes.POINTER(ctypes.c_size_t)]
    mine, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not k.GetProcessAffinityMask(k.GetCurrentProcess(), ctypes.byref(mine),
                                    ctypes.byref(system)):
        return None
    return mine.value or None


def _windows_cores() -> Optional[Cores]:
    if sys.platform != "win32":
        return None
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    ask = k.GetLogicalProcessorInformationEx
    ask.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    size = ctypes.c_ulong(0)
    ask(_RELATION_PROCESSOR_CORE, None, ctypes.byref(size))
    buf = ctypes.create_string_buffer(size.value)
    if not size.value or not ask(_RELATION_PROCESSOR_CORE, buf, ctypes.byref(size)):
        return None
    return _count_windows_cores(buf.raw[:size.value], _windows_mask(),
                                os.environ.get("PROCESSOR_IDENTIFIER", ""))


# ---- Mac ----

def _sysctl(name: str) -> Optional[int]:
    """The integer *name* of ``sysctl``, or None when this Mac has none."""
    libc = ctypes.CDLL(None)
    value, size = ctypes.c_int64(0), ctypes.c_size_t(8)
    if libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None,
                         ctypes.c_size_t(0)):
        return None
    return value.value


def _mac_cores(ask) -> Optional[Cores]:
    real = ask("hw.physicalcpu")
    if not real:
        return None
    return Cores(ask("hw.perflevel0.physicalcpu") or real, real)
