# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device-global VRAM usage on Windows: how much VRAM is in use ACROSS EVERY
PROCESS, which the GPU driver's own free-memory query does not report here.

On Windows with an AMD ROCm/HIP build, ``torch.cuda.mem_get_info()`` and
llama.cpp's ``ggml_backend_dev_memory`` both report

    free == total - (the CALLING HIP runtime instance's own allocations)

i.e. they are blind to every other process's VRAM. On Linux and on NVIDIA the
driver query is device-global, so this module is Windows-only and additive: it
corrects the reading here and returns nothing everywhere else.

SOURCES, in preference order:

1. AMD ADL (``atiadlxx.dll``, installed in System32 by the AMD driver itself -
   no new dependency, no admin). ``ADL2_Adapter_DedicatedVRAMUsage_Get`` is
   device-global. ADL also reports each adapter's PCI BUS NUMBER, which maps
   unambiguously onto torch's own ``get_device_properties(i).pci_bus_id``, so a
   multi-GPU box gets the right number per device.
2. PDH (the ``GPU Adapter Memory(*)`` object's ``Dedicated Usage`` counter, the
   vendor-neutral WDDM counter Task Manager itself uses), via ``win32pdh``, a
   Windows-gated dependency. Covers non-AMD Windows GPUs, where ADL does not
   exist. Its instance name is a LUID and carries NO PCI bus, so it CANNOT be
   mapped to a device index on a multi-GPU box - it is used ONLY when the
   mapping is unambiguous (exactly one GPU and one adapter instance).

The ADL context and the PDH query handle are opened ONCE and kept open. Every
entry point here is non-raising and returns "unmeasurable" rather than
propagating a driver failure into a caller that only wanted a number.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
from typing import NamedTuple, Optional

from localm.debuglog import logger

_ADL_MAX_PATH = 256
_ADL_OK = 0
_ADL_VENDOR_AMD = 1002        # decimal, NOT 0x1002 - ADL reports it in base 10

# ADL's PMLog sensor array is a fixed 256 slots, each a (supported, value) pair.
_ADL_PMLOG_MAX_SENSORS = 256
# ADL_PMLOG_INFO_ACTIVITY_GFX.
_ADL_PMLOG_ACTIVITY_GFX = 19

_lock = threading.Lock()
_adl_state: Optional[dict] = None      # None = not tried yet; {} = tried and unusable
_pdh_state: Optional[dict] = None
_pdh_util_state: Optional[dict] = None
_pdh_proc_state: Optional[dict] = None
_pdh_mem_state: Optional[dict] = None

# Source-selection notices already written this process, as {site: {key, ...}}.
#
# _notice_lock is a LEAF and must not be replaced by _lock: _lock is HELD across
# the pairing notice in device_global_used_bytes and across the process-scoped
# notice reached from it, and _lock is not reentrant.
_notice_lock = threading.Lock()
_notices_said: dict[str, set] = {}
# Distinct keys a single site may announce before it stops. Reaching it is
# announced rather than going silent.
_NOTICE_KEY_CAP = 8
_notice_capped: set = set()


def _notice_once(site: str, key) -> bool:
    """Whether *site* should write its notice for *key* now: True the first time
    this exact key is seen this process, False on a repeat.

    A notice announces a SOURCE SELECTION, whose inputs do not change while the
    process runs, so a repeat says exactly what the log already says. The key is
    whatever part of the message varies (a reason, a device index, a bus number),
    so a DIFFERENT selection still gets announced instead of being swallowed by
    an earlier one.

    The cap bounds a site whose key varies without limit; crossing it writes one
    line saying so rather than silently going blind."""
    with _notice_lock:
        seen = _notices_said.setdefault(site, set())
        if key in seen:
            return False
        if len(seen) >= _NOTICE_KEY_CAP:
            if site in _notice_capped:
                return False
            _notice_capped.add(site)
            logger.debug(
                "gpu_usage: %s has announced %d distinct source selections this "
                "process; further distinct ones are suppressed", site,
                _NOTICE_KEY_CAP)
            return False
        seen.add(key)
        return True


def _reset_source_selection_notices() -> None:
    """Test hook: forget which source-selection notices have been written, so a
    notice one test provoked does not stay suppressed for every later test in the
    worker. Called by :func:`discover._reset_gpu_probe_cache`, which the test
    suite already runs around every test."""
    with _notice_lock:
        _notices_said.clear()
        _notice_capped.clear()


class _AdapterInfo(ctypes.Structure):
    """ADL's AdapterInfo. The field order and the ADL_MAX_PATH-sized char arrays are
    the ABI: a wrong layout silently marshals garbage."""
    _fields_ = [
        ("iSize", ctypes.c_int),
        ("iAdapterIndex", ctypes.c_int),
        ("strUDID", ctypes.c_char * _ADL_MAX_PATH),
        ("iBusNumber", ctypes.c_int),
        ("iDeviceNumber", ctypes.c_int),
        ("iFunctionNumber", ctypes.c_int),
        ("iVendorID", ctypes.c_int),
        ("strAdapterName", ctypes.c_char * _ADL_MAX_PATH),
        ("strDisplayName", ctypes.c_char * _ADL_MAX_PATH),
        ("iPresent", ctypes.c_int),
        ("iExist", ctypes.c_int),
        ("strDriverPath", ctypes.c_char * _ADL_MAX_PATH),
        ("strDriverPathExt", ctypes.c_char * _ADL_MAX_PATH),
        ("strPNPString", ctypes.c_char * _ADL_MAX_PATH),
        ("iOSDisplayIndex", ctypes.c_int),
    ]


class _ADLSingleSensorData(ctypes.Structure):
    """One PMLog sensor slot. ``supported`` is a flag, not a status code: a zero
    there means the board does not publish that sensor, and ``value`` is then
    meaningless rather than zero-valued."""
    _fields_ = [("supported", ctypes.c_int), ("value", ctypes.c_int)]


class _ADLPMLogDataOutput(ctypes.Structure):
    """ADL's PMLogDataOutput. The sensor array is a FIXED 256 entries; a short
    array silently marshals garbage."""
    _fields_ = [("size", ctypes.c_int),
                ("sensors", _ADLSingleSensorData * _ADL_PMLOG_MAX_SENSORS)]


class _ADLPMActivity(ctypes.Structure):
    """ADL's ADLPMActivity, filled by ``ADL2_Overdrive5_CurrentActivity_Get``.

    Ten ints; ``iActivityPercent`` is the whole-GPU busy percent. ``iSize`` must
    be set to the struct size before the call. A wrong layout silently marshals
    garbage."""
    _fields_ = [("iSize", ctypes.c_int),
                ("iEngineClock", ctypes.c_int),
                ("iMemoryClock", ctypes.c_int),
                ("iVddc", ctypes.c_int),
                ("iActivityPercent", ctypes.c_int),
                ("iCurrentPerformanceLevel", ctypes.c_int),
                ("iCurrentBusSpeed", ctypes.c_int),
                ("iCurrentBusLanes", ctypes.c_int),
                ("iMaximumBusLanes", ctypes.c_int),
                ("iReserved", ctypes.c_int)]


class _ADLOD6CurrentStatus(ctypes.Structure):
    """ADL's ADLOD6CurrentStatus, filled by ``ADL2_Overdrive6_CurrentStatus_Get``.

    Nine ints; ``iActivityPercent`` is the whole-GPU busy percent. A wrong layout
    silently marshals garbage."""
    _fields_ = [("iEngineClock", ctypes.c_int),
                ("iMemoryClock", ctypes.c_int),
                ("iActivityPercent", ctypes.c_int),
                ("iCurrentPerformanceLevel", ctypes.c_int),
                ("iCurrentBusSpeed", ctypes.c_int),
                ("iCurrentBusLanes", ctypes.c_int),
                ("iMaximumBusLanes", ctypes.c_int),
                ("iExtValue", ctypes.c_int),
                ("iExtMask", ctypes.c_int)]


class _ADLODNPerformanceStatus(ctypes.Structure):
    """ADL's ADLODNPerformanceStatus, filled by
    ``ADL2_OverdriveN_PerformanceStatus_Get``.

    Eighteen ints; ``iGPUActivityPercent`` is the whole-GPU busy percent. A wrong
    layout silently marshals garbage."""
    _fields_ = [("iCoreClock", ctypes.c_int),
                ("iMemoryClock", ctypes.c_int),
                ("iDCEFClock", ctypes.c_int),
                ("iGFXClock", ctypes.c_int),
                ("iUVDClock", ctypes.c_int),
                ("iVCEClock", ctypes.c_int),
                ("iGPUActivityPercent", ctypes.c_int),
                ("iCurrentCorePerformanceLevel", ctypes.c_int),
                ("iCurrentMemoryPerformanceLevel", ctypes.c_int),
                ("iCurrentDCEFPerformanceLevel", ctypes.c_int),
                ("iCurrentGFXPerformanceLevel", ctypes.c_int),
                ("iUVDPerformanceLevel", ctypes.c_int),
                ("iVCEPerformanceLevel", ctypes.c_int),
                ("iCurrentBusSpeed", ctypes.c_int),
                ("iCurrentBusLanes", ctypes.c_int),
                ("iMaximumBusLanes", ctypes.c_int),
                ("iVDDC", ctypes.c_int),
                ("iVDDCI", ctypes.c_int)]


# Whole-GPU activity entry points predating PMLog, newest first, as
# (export, struct, activity field, whether iSize must be set before the call).
_ADL_LEGACY_ACTIVITY_SOURCES = (
    ("ADL2_OverdriveN_PerformanceStatus_Get", _ADLODNPerformanceStatus,
     "iGPUActivityPercent", False),
    ("ADL2_Overdrive6_CurrentStatus_Get", _ADLOD6CurrentStatus,
     "iActivityPercent", False),
    ("ADL2_Overdrive5_CurrentActivity_Get", _ADLPMActivity,
     "iActivityPercent", True),
)

_ADL_PMLOG_SOURCE = "ADL2_New_QueryPMLogData_Get"


_ADL_ALLOC = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_int)


def _adl_open() -> dict:
    """Open ADL once and cache the context. Returns the cached state, or {} when ADL
    is not usable this call. Never raises.

    Distinguishes PERMANENT from TRANSIENT unusability: a missing ``atiadlxx.dll``
    (any non-AMD box) is permanent and latched to a sticky {}, so the throwing load
    is never re-attempted; an ``ADL2_Main_Control_Create`` failure (the driver
    momentarily not answering) is NOT latched - it returns {} for this call but
    leaves ``_adl_state`` None so the next call retries."""
    global _adl_state
    if _adl_state is not None:
        return _adl_state
    if sys.platform != "win32":
        # ADL is the Windows AMD driver library; no other platform has it.
        _adl_state = {}
        return _adl_state
    try:
        dll = ctypes.WinDLL("atiadlxx.dll")
    except Exception as e:
        # A missing atiadlxx.dll is permanent: latch off and never retry.
        logger.debug("gpu_usage: ADL unavailable: %s", e)
        _adl_state = {}
        return _adl_state
    try:
        # ADL calls this back to allocate the AdapterInfo array. The buffers must
        # outlive the call, so they are parked on the cached state.
        keepalive: list = []

        @_ADL_ALLOC
        def _alloc(size: int):
            buf = ctypes.create_string_buffer(size)
            keepalive.append(buf)
            return ctypes.cast(buf, ctypes.c_void_p).value

        ctx = ctypes.c_void_p()
        # 1 = "connect to a running driver only", so this never spins one up.
        if dll.ADL2_Main_Control_Create(_alloc, 1, ctypes.byref(ctx)) != _ADL_OK:
            # TRANSIENT-possible (driver busy): do NOT latch - retry next call.
            logger.debug("gpu_usage: ADL2_Main_Control_Create failed; will retry")
            return {}
        _adl_state = {"dll": dll, "ctx": ctx, "alloc": _alloc, "keepalive": keepalive}
        return _adl_state
    except Exception as e:
        # An unexpected init error is retryable: not latched.
        logger.debug("gpu_usage: ADL init failed; will retry: %s", e)
        return {}


def _adl_used_by_bus() -> dict[int, int]:
    """``{pci_bus_number: device_global_used_bytes}`` for every present AMD adapter,
    or ``{}`` when ADL cannot answer.

    ADL reports several logical adapters per physical GPU, so entries are deduped
    on (bus, device, function) - the first that answers wins."""
    state = _adl_open()
    if not state:
        return {}
    dll, ctx = state["dll"], state["ctx"]
    try:
        n = ctypes.c_int(0)
        if dll.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(n)) != _ADL_OK:
            return {}
        if n.value <= 0:
            return {}
        arr = (_AdapterInfo * n.value)()
        size = ctypes.sizeof(_AdapterInfo) * n.value
        if dll.ADL2_Adapter_AdapterInfo_Get(ctx, ctypes.byref(arr), size) != _ADL_OK:
            return {}
        out: dict[int, int] = {}
        seen = set()
        for info in arr:
            if not info.iPresent or info.iVendorID != _ADL_VENDOR_AMD:
                continue
            key = (info.iBusNumber, info.iDeviceNumber, info.iFunctionNumber)
            if key in seen:
                continue
            used_mb = ctypes.c_int(0)
            rc = dll.ADL2_Adapter_DedicatedVRAMUsage_Get(
                ctx, info.iAdapterIndex, ctypes.byref(used_mb))
            if rc != _ADL_OK:
                continue   # one adapter failing never hides the rest
            seen.add(key)
            out[int(info.iBusNumber)] = int(used_mb.value) * 1024 * 1024
        return out
    except Exception as e:
        logger.debug("gpu_usage: ADL query failed: %s", e)
        return {}


def _adl_usable_pct(raw: float, source: str) -> Optional[float]:
    """*raw* when it is a percentage ADL could really have meant, else None.

    A value outside 0-100 means the field being read is not the one intended - a
    wrong sensor index or a struct-layout drift, both of which marshal garbage
    silently instead of raising. None yields no entry, never a fabricated 0%."""
    if 0.0 <= raw <= 100.0:
        return raw
    logger.debug("gpu_usage: %s returned %s, outside 0-100; ignoring", source, raw)
    return None


def _adl_pmlog_activity(dll, ctx, adapter_index: int) -> Optional[float]:
    """Whole-GPU busy percent for one adapter from ADL's PMLog sensor array, or
    None when this adapter cannot answer through it.

    Needs no ``PMLog_Start`` and no shared-memory session: called cold it answers
    immediately. None covers all three ways it declines - the call failing, the
    board not publishing the sensor, and a value outside 0-100."""
    data = _ADLPMLogDataOutput()
    if dll.ADL2_New_QueryPMLogData_Get(ctx, adapter_index, ctypes.byref(data)) != _ADL_OK:
        return None
    sensor = data.sensors[_ADL_PMLOG_ACTIVITY_GFX]
    if not sensor.supported:
        return None
    return _adl_usable_pct(float(sensor.value), _ADL_PMLOG_SOURCE)


def _adl_legacy_activity(dll, ctx, adapter_index: int):
    """``(percent, export_name)`` from the Overdrive activity APIs that predate
    PMLog, or None when none of them answers for this adapter.

    Tried newest first, and the first that returns a usable percentage wins.
    Reached only when :func:`_adl_pmlog_activity` declined, which is what an
    older driver, a pre-Overdrive-8 board, or a refused PMLog query looks like.

    An export the installed ``atiadlxx.dll`` does not have is skipped rather than
    raising, so an older driver missing one of these still gets the others."""
    for export, struct, field, needs_size in _ADL_LEGACY_ACTIVITY_SOURCES:
        fn = getattr(dll, export, None)
        if fn is None:
            continue
        data = struct()
        if needs_size:
            data.iSize = ctypes.sizeof(struct)
        try:
            rc = fn(ctx, adapter_index, ctypes.byref(data))
        except Exception as e:
            logger.debug("gpu_usage: %s raised: %s", export, e)
            continue
        if rc != _ADL_OK:
            continue
        pct = _adl_usable_pct(float(getattr(data, field)), export)
        if pct is not None:
            return pct, export
    return None


def _adl_activity_by_bus() -> dict[int, float]:
    """``{pci_bus_number: whole_gpu_busy_percent}`` per present AMD adapter, or ``{}``.

    THE WHOLE-GPU FIGURE, whoever is causing the load - which is the one thing the
    WDDM ``GPU Engine`` counter behind :func:`adapter_utilisation` cannot give on
    this vendor.

    Each adapter is read through PMLog first and, when that declines, through the
    pre-PMLog Overdrive activity APIs. Both are whole-GPU sensors, so an adapter
    answering through either is reported the same way; which one answered is
    written to the debug log once per adapter and source.

    An adapter no source can answer for yields NO ENTRY rather than a fabricated
    0%, and one adapter failing never hides the rest.
    """
    state = _adl_open()
    if not state:
        return {}
    dll, ctx = state["dll"], state["ctx"]
    try:
        n = ctypes.c_int(0)
        if dll.ADL2_Adapter_NumberOfAdapters_Get(ctx, ctypes.byref(n)) != _ADL_OK:
            return {}
        if n.value <= 0:
            return {}
        arr = (_AdapterInfo * n.value)()
        size = ctypes.sizeof(_AdapterInfo) * n.value
        if dll.ADL2_Adapter_AdapterInfo_Get(ctx, ctypes.byref(arr), size) != _ADL_OK:
            return {}
        out: dict[int, float] = {}
        seen = set()
        for info in arr:
            if not info.iPresent or info.iVendorID != _ADL_VENDOR_AMD:
                continue
            # ADL reports several logical adapters per physical card, so dedupe on
            # the PCI triple as _adl_used_by_bus does.
            key = (info.iBusNumber, info.iDeviceNumber, info.iFunctionNumber)
            if key in seen:
                continue
            pct = _adl_pmlog_activity(dll, ctx, info.iAdapterIndex)
            source = _ADL_PMLOG_SOURCE
            if pct is None:
                legacy = _adl_legacy_activity(dll, ctx, info.iAdapterIndex)
                if legacy is None:
                    continue
                pct, source = legacy
            seen.add(key)
            out[int(info.iBusNumber)] = pct
            if _notice_once("amd_activity", (int(info.iBusNumber), source)):
                logger.debug("gpu_usage: whole-GPU activity for AMD bus %d reads "
                             "through %s", int(info.iBusNumber), source)
        return out
    except Exception as e:
        logger.debug("gpu_usage: ADL activity query failed: %s", e)
        return {}


def amd_whole_gpu_activity() -> Optional[float]:
    """Whole-GPU busy percent on AMD, or None when this box cannot answer.

    None means "not measured", never "idle" - the caller must omit the field
    rather than render a 0%.

    The number is the fraction of TIME the graphics engine had work, which is what
    "GPU utilisation" means in AMD's control panel, GPU-Z and nvidia-smi alike. It
    is NOT how hard the card is working: it saturates, so it distinguishes BUSY
    from IDLE and never BUSY from FLAT OUT. Anything wanting "how much headroom is
    left" needs power or clock, not this.

    MULTI-CARD: the busiest AMD adapter wins, since localm's stats payload carries
    ONE system-wide ``gpu.percent``. A per-card breakdown belongs with the per-card
    VRAM rows, which key off the device list rather than a bus.
    """
    by_bus = _adl_activity_by_bus()
    if not by_bus:
        return None
    return round(max(by_bus.values()), 1)


def _import_win32pdh():
    """Import and return ``win32pdh`` after importing ``pywin32_bootstrap``,
    which registers pywin32's DLL directory, also in a process whose
    site-packages are on ``sys.path`` without ``pywin32.pth`` having run (a
    worker started as the base interpreter). Raises what ``import win32pdh``
    raises."""
    try:
        import pywin32_bootstrap  # noqa: F401
    except ImportError:
        pass   # the win32pdh import below reports the failure. See test_win32pdh_imports_without_site
    import win32pdh
    return win32pdh


def _pdh_adapter_used() -> list:
    """Device-global used bytes per WDDM adapter instance, via the vendor-neutral
    PDH counter, or [] when unavailable.

    The query handle is opened ONCE and reused; reopening one per call costs
    orders of magnitude more, which is the difference between a probe that can sit
    on a request path and one that cannot.

    Returns one value per adapter-LUID instance: the ``GPU Adapter Memory``
    instance name IS the adapter LUID, so each appears once and there is no
    cross-instance summing."""
    global _pdh_state
    if _pdh_state is not None and not _pdh_state:
        return []
    if sys.platform != "win32":
        _pdh_state = {}
        return []
    try:
        win32pdh = _import_win32pdh()
    except Exception as e:
        logger.debug("gpu_usage: win32pdh unavailable: %s", e)
        _pdh_state = {}
        return []
    try:
        if _pdh_state is None:
            query = win32pdh.OpenQuery()
            _pdh_state = {"query": query, "counters": {}, "pdh": win32pdh}
        win32pdh_mod = _pdh_state["pdh"]
        query = _pdh_state["query"]
        counters = _pdh_state["counters"]

        # Re-enumerate instances each call: an adapter can appear or disappear.
        _objs, instances = win32pdh_mod.EnumObjectItems(
            None, None, "GPU Adapter Memory", win32pdh.PERF_DETAIL_WIZARD)
        totals: dict[str, int] = {}
        for inst in set(instances):
            key = inst
            if key not in counters:
                path = win32pdh_mod.MakeCounterPath(
                    (None, "GPU Adapter Memory", inst, None, -1, "Dedicated Usage"))
                # AddEnglishCounter: the counter path above is English, which a
                # localized Windows rejects through AddCounter.
                counters[key] = win32pdh_mod.AddEnglishCounter(query, path)
        win32pdh_mod.CollectQueryData(query)
        for key, handle in list(counters.items()):
            try:
                _typ, val = win32pdh_mod.GetFormattedCounterValue(
                    handle, win32pdh.PDH_FMT_LARGE)
            except Exception:
                continue   # a vanished instance never hides the rest
            totals[key] = int(val)
        return [v for v in totals.values()]
    except Exception as e:
        # The open query is kept and the next call retries. Only the win32pdh
        # ImportError above sets the sticky {}.
        logger.debug("gpu_usage: PDH query failed (will retry next call): %s", e)
        return []


class GpuReadingBusy(Exception):
    """Another GPU query held the module lock for the whole wait of a reader
    that was not willing to wait longer."""


@contextlib.contextmanager
def _held(wait_s: Optional[float]):
    """Hold ``_lock``: for as long as it takes when *wait_s* is None, else at
    most *wait_s* seconds, raising ``GpuReadingBusy`` past it."""
    if wait_s is None:
        with _lock:
            yield
        return
    if not _lock.acquire(timeout=wait_s):
        raise GpuReadingBusy(f"another GPU query held the lock for {wait_s:g} s")
    try:
        yield
    finally:
        _lock.release()


def adapter_memory_usage(wait_s: Optional[float] = None) -> Optional[list]:
    """``[{"dedicated": bytes, "shared": bytes, "luid": str or None}, ...]``,
    one entry per WDDM adapter, from the ``GPU Adapter Memory`` counters
    ``Dedicated Usage`` (VRAM in use across every process) and ``Shared
    Usage`` (system memory the adapter's allocations use); *luid* is the
    adapter LUID as :func:`_luid_key` writes it, None when the instance name
    carries none. None when the counters or ``win32pdh`` are
    unavailable. The query is opened once and kept open. *wait_s* bounds the
    wait for the module lock (None waits as long as it takes); it raises
    ``GpuReadingBusy`` when the lock stayed held. Otherwise never raises."""
    global _pdh_mem_state
    if sys.platform != "win32":
        return None
    with _held(wait_s):
        if _pdh_mem_state is not None and not _pdh_mem_state:
            return None
        try:
            win32pdh = _import_win32pdh()
        except Exception as e:
            logger.debug("gpu_usage: win32pdh unavailable for adapter memory: %s", e)
            _pdh_mem_state = {}
            return None
        try:
            if _pdh_mem_state is None:
                _pdh_mem_state = {"query": win32pdh.OpenQuery(), "counters": {}}
            query, counters = _pdh_mem_state["query"], _pdh_mem_state["counters"]
            _objs, instances = win32pdh.EnumObjectItems(
                None, None, "GPU Adapter Memory", win32pdh.PERF_DETAIL_WIZARD)
            for inst in set(instances):
                for name in ("Dedicated Usage", "Shared Usage"):
                    if (inst, name) not in counters:
                        path = win32pdh.MakeCounterPath(
                            (None, "GPU Adapter Memory", inst, None, -1, name))
                        counters[(inst, name)] = win32pdh.AddEnglishCounter(query, path)
            win32pdh.CollectQueryData(query)
            by_inst: dict = {}
            for (inst, name), handle in list(counters.items()):
                try:
                    _typ, val = win32pdh.GetFormattedCounterValue(
                        handle, win32pdh.PDH_FMT_LARGE)
                except Exception:
                    continue   # a vanished instance never hides the rest
                by_inst.setdefault(inst, {})[name] = int(val)
            return [{"dedicated": v.get("Dedicated Usage", 0),
                     "shared": v.get("Shared Usage", 0),
                     "luid": (_luid_of(inst) or "").lower() or None}
                    for inst, v in by_inst.items()]
        except Exception as e:
            logger.debug("gpu_usage: adapter memory query failed (will retry next call): %s", e)
            return None


def adapter_utilisation() -> dict[str, float]:
    """GPU busy percentage per WDDM adapter LUID, or ``{}`` when unavailable.

    Vendor-neutral: Windows exposes the figure for every vendor through the same
    WDDM counters Task Manager reads.

    NOT THE RIGHT SOURCE ON AMD - USE :func:`amd_whole_gpu_activity` THERE FIRST.
    On AMD this number does not track the card's state: the fold below reports
    whichever engine type leads, which can be an unrelated engine (a video codec)
    while the graphics core is parked, and it equally misses work that does not
    land squarely on one countable engine. It is unreliable there rather than
    uniformly blind - pure compute does read through it.

    Kept because it is still the only vendor-neutral device-global source on
    Windows, and the ONLY one on Intel, where localm has no equivalent of ADL.

    Counter: ``GPU Engine`` / ``Utilization Percentage``, aggregated the way Task
    Manager aggregates it. Instances are per PROCESS and per ENGINE (3D, Copy,
    Video Codec, Compute, ...), so per-process values are summed WITHIN an engine
    type and the adapter's figure is then the BUSIEST engine type, not the sum
    across them. Summing across types double-counts work that ran concurrently on
    separate engines and routinely exceeds 100%.

    Keyed by adapter LUID, read from the instance name, so a multi-GPU board
    reports each card separately rather than one blended figure.

    UTILISATION IS A RATE, so it needs two collections separated in time. The
    query handle is kept open between calls, which makes the interval the gap
    between successive calls - on the stats poll, seconds. The FIRST call after
    the query opens has no previous sample to rate against and returns ``{}``
    rather than a fabricated 0%.
    """
    global _pdh_util_state
    if _pdh_util_state is not None and not _pdh_util_state:
        return {}
    if sys.platform != "win32":
        _pdh_util_state = {}
        return {}
    try:
        win32pdh = _import_win32pdh()
    except Exception as e:
        logger.debug("gpu_usage: win32pdh unavailable for utilisation: %s", e)
        _pdh_util_state = {}
        return {}
    try:
        first = _pdh_util_state is None
        if first:
            _pdh_util_state = {"query": win32pdh.OpenQuery(), "counters": {},
                               "pdh": win32pdh}
        pdh = _pdh_util_state["pdh"]
        query = _pdh_util_state["query"]
        counters = _pdh_util_state["counters"]

        _objs, instances = pdh.EnumObjectItems(
            None, None, "GPU Engine", win32pdh.PERF_DETAIL_WIZARD)
        for inst in set(instances):
            if inst in counters:
                continue
            try:
                counters[inst] = pdh.AddEnglishCounter(query, pdh.MakeCounterPath(
                    (None, "GPU Engine", inst, None, -1, "Utilization Percentage")))
            except Exception:
                continue   # a vanished instance never hides the rest
        pdh.CollectQueryData(query)
        if first:
            # No previous sample: a rate counter cannot be read yet. Say nothing.
            return {}

        by_engine: dict[tuple, float] = {}
        for inst, handle in list(counters.items()):
            try:
                _typ, val = pdh.GetFormattedCounterValue(handle, win32pdh.PDH_FMT_DOUBLE)
            except Exception:
                continue
            luid = _luid_of(inst)
            if luid is None:
                continue
            eng = inst.split("engtype_")[-1] if "engtype_" in inst else "?"
            by_engine[(luid, eng)] = by_engine.get((luid, eng), 0.0) + float(val)

        out: dict[str, float] = {}
        for (luid, _eng), pct in by_engine.items():
            out[luid] = max(out.get(luid, 0.0), pct)
        return {k: min(100.0, round(v, 1)) for k, v in out.items()}
    except Exception as e:
        # Keep the open query; the next call retries.
        logger.debug("gpu_usage: PDH utilisation query failed (will retry): %s", e)
        return {}


# Adapters on which a process holds less dedicated VRAM than this are left out
# of process_gpu_memory.
_PROC_ADAPTER_MIN_DEDICATED = 256 * 1024 ** 2


def process_gpu_memory(pid: Optional[int] = None,
                       wait_s: Optional[float] = None) -> Optional[tuple[int, int]]:
    """``(dedicated, shared)`` bytes of GPU memory that process *pid* (default:
    this process) holds, from the WDDM ``GPU Process Memory`` counters
    ``Dedicated Usage`` and ``Shared Usage``, or None when unavailable.

    Windows only: None on every other platform, without win32pdh, when the
    process has no counter instance, or when the query fails (logged at DEBUG).
    Sums the adapters on which the process holds at least
    ``_PROC_ADAPTER_MIN_DEDICATED`` of dedicated VRAM; None when there is no
    such adapter. ``Shared Usage`` counts the process's video memory Windows
    placed in system memory, including what it moved out of VRAM, and also
    its pinned host memory (:func:`process_paged_vram` leaves that out).

    The query is opened once per *pid* and kept open. *wait_s* bounds the wait
    for the module lock (None waits as long as it takes); it raises
    ``GpuReadingBusy`` when the lock stayed held. Otherwise never raises."""
    arrays = _pdh_process_arrays(pid, wait_s)
    if arrays is None:
        return None
    dedicated = shared = 0
    found = False
    shared_by_inst = arrays.get("Shared Usage") or {}
    for inst, ded in (arrays.get("Dedicated Usage") or {}).items():
        if int(ded) < _PROC_ADAPTER_MIN_DEDICATED:
            continue
        found = True
        dedicated += int(ded)
        shared += int(shared_by_inst.get(inst, 0))
    return (dedicated, shared) if found else None


def process_gpu_memory_by_adapter(pid: Optional[int] = None
                                  ) -> Optional[dict[str, tuple[int, int]]]:
    """``{luid: (dedicated, shared)}`` bytes of GPU memory that process *pid*
    (default: this process) holds on each adapter, from the same WDDM
    ``GPU Process Memory`` counters as :func:`process_gpu_memory`, for every
    adapter it has a counter instance on, whatever the amount. *luid* is the
    adapter LUID as :func:`_luid_key` writes it. An empty dict when the
    process has no instance; None when the counters cannot be read (every
    platform but Windows, no win32pdh, a failed query). Never raises."""
    arrays = _pdh_process_arrays(pid)
    if arrays is None:
        return None
    out: dict[str, tuple[int, int]] = {}
    shared_by_inst = arrays.get("Shared Usage") or {}
    for inst, ded in (arrays.get("Dedicated Usage") or {}).items():
        luid = _luid_of(inst)
        if luid is None:
            continue
        luid = luid.lower()
        before = out.get(luid, (0, 0))
        out[luid] = (before[0] + int(ded), before[1] + int(shared_by_inst.get(inst, 0)))
    return out


def _pdh_process_arrays(pid: Optional[int],
                        wait_s: Optional[float] = None) -> Optional[dict]:
    """``{"Dedicated Usage": {instance: bytes}, "Shared Usage": {...}}`` for
    process *pid* (default: this process) from the WDDM ``GPU Process Memory``
    counters, or None on every platform but Windows, without win32pdh, or when
    the query fails (logged at DEBUG). The query is opened once per *pid* and
    kept open. *wait_s* bounds the wait for the module lock (None waits as long
    as it takes); it raises ``GpuReadingBusy`` when the lock stayed held.
    Otherwise never raises."""
    global _pdh_proc_state
    if sys.platform != "win32":
        return None
    if pid is None:
        import os
        pid = os.getpid()
    with _held(wait_s):
        if _pdh_proc_state is not None and not _pdh_proc_state:
            return None
        try:
            win32pdh = _import_win32pdh()
        except Exception as e:
            logger.debug("gpu_usage: win32pdh unavailable for process GPU memory: %s", e)
            _pdh_proc_state = {}
            return None
        state = _pdh_proc_state
        try:
            if state is None or state.get("pid") != pid:
                if state:
                    try:
                        win32pdh.CloseQuery(state["query"])
                    except Exception:
                        pass   # a stale handle is replaced below
                query = win32pdh.OpenQuery()
                state = _pdh_proc_state = {"pid": pid, "query": query, "pdh": win32pdh,
                                           "counters": {}}
                for name in ("Dedicated Usage", "Shared Usage"):
                    state["counters"][name] = win32pdh.AddEnglishCounter(
                        query, f"\\GPU Process Memory(pid_{pid}_*)\\{name}")
            pdh = state["pdh"]
            pdh.CollectQueryData(state["query"])
            arrays = {name: pdh.GetFormattedCounterArray(h, pdh.PDH_FMT_LARGE)
                      for name, h in state["counters"].items()}
        except Exception as e:
            logger.debug("gpu_usage: GPU Process Memory query for pid %s failed "
                         "(will retry next call): %s", pid, e)
            if state:
                try:
                    state["pdh"].CloseQuery(state["query"])
                except Exception:
                    pass   # the query is reopened next call
            _pdh_proc_state = None
            return None
    return arrays


def _luid_of(instance: str) -> Optional[str]:
    """The adapter LUID inside a ``GPU Engine`` instance name, or None.

    Instances look like
    ``pid_1234_luid_0x00000000_0x0000C3F1_phys_0_eng_0_engtype_3D``. The LUID pair
    identifies the ADAPTER; the pid and engine index do not.
    """
    if "luid_" not in instance:
        return None
    parts = instance.split("luid_", 1)[1].split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else None


def source_is_warm() -> bool:
    """True once the source that would actually answer is open, so a further reading
    is effectively free.

    The FIRST open of a source costs orders of magnitude more than every later read
    (opening ADL is a driver init; a cold PDH query is comparable), so a caller
    running under a short deadline uses this to skip a COLD correction while still
    taking a warm one.

    Gates on EITHER usable source being open, not ADL alone: on a non-AMD box ADL is
    proven-unusable ({}, falsy) after the first try while PDH is the source that will
    answer and may still be cold. A truthy _adl_state (ADL open and usable) OR a
    truthy _pdh_state (PDH query open) means the next device_global_used_bytes() is
    cheap; both None or falsy means a cold open is still pending."""
    return bool(_adl_state) or bool(_pdh_state)


def _known_blind_without_torch(reason: str) -> bool:
    """The answer for :func:`raw_reading_is_process_scoped` when torch does not
    supply the reading: True when the raw free-VRAM reading this process takes
    comes from the bundled HIP llama.cpp runtime, the blind source this module
    corrects. With the native runtime loaded in this process that is
    ``discover.native_hip_runtime_resident()``; with it not loaded the reading
    comes from the isolated VRAM probe daemon, which loads the resolved runtime
    directory, so it is ``discover.native_backend_has_hip()``. False for a
    loaded non-HIP runtime (including when torch could not be consulted for a
    SYCL-related reason, which this module does not correct for) and for an
    unloaded runtime that ships no HIP backend.

    *reason* says why torch does not supply the reading, and is surfaced at
    debug either way, so a bug report shows the decision that was made even
    when it resolves to False."""
    from localm import discover as _discover
    from localm.inference.backends.llamacpp import _loader
    if _loader.native_lib_loaded():
        blind = _discover.native_hip_runtime_resident()
        where = "is resident"
    else:
        blind = _discover.native_backend_has_hip()
        where = "is what the isolated VRAM probe loads"
    if blind:
        if _notice_once("process-scoped", reason):
            logger.debug(
                "gpu_usage: raw VRAM readings in this process are process-scoped: "
                "torch does not supply them (%s) and the bundled HIP llama.cpp "
                "runtime %s, which is itself the measured-blind source",
                reason, where)
    elif _notice_once("not-process-scoped", reason):
        logger.debug(
            "gpu_usage: torch does not supply the raw VRAM reading (%s) and the "
            "llama.cpp runtime that does is not HIP, so the reading is not "
            "treated as process-scoped", reason)
    return blind


def torch_fully_imported() -> bool:
    """True when torch is in ``sys.modules`` AND its import has finished.

    A module is inserted into ``sys.modules`` before its body runs, so a plain
    membership test is also True while another thread is still deep inside
    torch's DLL-loading ``__init__``; touching it then blocks on the per-module
    import lock until that import ends. ``spec._initializing`` is True for
    exactly that window. Never imports and never takes a lock."""
    mod = sys.modules.get("torch")
    if mod is None:
        return False
    return getattr(getattr(mod, "__spec__", None), "_initializing", False) is not True


_torch_build_hip_cache: tuple[Optional[bool]] | None = None


def torch_build_is_hip() -> Optional[bool]:
    """Whether the installed torch is a ROCm/HIP build, read from the
    ``hip`` assignment in the ``version.py`` that ships inside the torch
    package, WITHOUT importing torch. True for a HIP build, False for a build
    whose ``hip`` is ``None``, and ``None`` when torch is not installed or the
    file cannot be read or parsed. Cached for the life of the process.

    A cold ``import torch`` in this process takes the Windows OS loader lock
    for as long as torch's ROCm preload runs, and no thread can be created
    meanwhile; this answers the same question from the file. The package is
    located on ``sys.path`` directly, never through ``sys.modules``, so a torch
    another thread is still importing cannot interfere."""
    global _torch_build_hip_cache
    cached = _torch_build_hip_cache
    if cached is not None:
        return cached[0]
    answer: Optional[bool] = None
    try:
        import importlib.machinery
        import os
        import re
        spec = importlib.machinery.PathFinder.find_spec("torch")
        dirs = list(getattr(spec, "submodule_search_locations", None) or [])
        if dirs:
            with open(os.path.join(dirs[0], "version.py"), encoding="utf-8") as fh:
                text = fh.read()
            m = re.search(r"^hip\s*(?::[^=\n]+)?=\s*(None|['\"]([^'\"]*)['\"])",
                          text, re.MULTILINE)
            if m:
                answer = bool(m.group(2))
    except Exception as e:
        logger.debug("gpu_usage: could not read torch's build flavour from its "
                     "version.py: %s", e)
    _torch_build_hip_cache = (answer,)
    return answer


def raw_reading_is_process_scoped() -> bool:
    """True when this platform's RAW driver free-VRAM query (torch.cuda.mem_get_info)
    counts only the calling process's own allocations - blind to every other
    process - so an uncorrected reading here must be tagged FREE_SCOPE_PROCESS
    rather than trusted or passed off as device-global.

    True only on Windows with an AMD ROCm/HIP runtime. On Windows with a CUDA
    (NVIDIA) build, and on every non-Windows platform, cudaMemGetInfo is
    device-global by documentation, so the answer there is False.

    Detected via ``torch.version.hip`` (set on ROCm builds, None on CUDA builds)
    when torch is fully imported in this process, else True when
    :func:`torch_build_is_hip` (the same flag read from the installed torch's
    ``version.py`` without importing it) says HIP. Otherwise - torch not
    installed, not a HIP build, or a resident native runtime making the answer
    certain first - the answer comes from :func:`_known_blind_without_torch`:
    True when the native llama.cpp runtime that supplies the reading is HIP,
    either resident in this process (``discover.native_hip_runtime_resident()``,
    the GGUF worker deciding a context grow) or, when it is not loaded here, the
    one the isolated VRAM probe daemon loads (``discover.native_backend_has_hip()``,
    the parent process sizing a GGUF load). False for a vulkan, cpu or
    CUDA runtime.

    NEVER imports torch: a cold ROCm import holds the Windows OS loader lock,
    which blocks thread creation process-wide. While a fresh import is the
    known-doomed native-runtime DLL conflict
    (``discover._torch_gpu_probe_known_doomed``), or in a process that has
    loaded the native llama.cpp runtime (``_loader.native_lib_loaded``), the
    resident-HIP-runtime signal answers. The answer is the same while a GPU
    probe is in flight. Never raises."""
    import sys
    if sys.platform != "win32":
        return False
    try:
        if torch_fully_imported():
            return bool(getattr(sys.modules["torch"].version, "hip", None))
        from localm import discover as _discover
        if _discover._torch_gpu_probe_known_doomed():
            return _known_blind_without_torch(
                "a fresh torch import here is the known-doomed DLL conflict")
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded():
            return _known_blind_without_torch(
                "the native llama.cpp runtime is loaded in this process")
        hip = torch_build_is_hip()
        if hip is None:
            return _known_blind_without_torch(
                "torch is not installed or its build flavour is unreadable")
        if hip:
            return True
        return _known_blind_without_torch(
            "torch is not imported in this process and is not a HIP build")
    except Exception:
        return False


def _gpu_is_amd(gpu: dict) -> bool:
    """Whether a GPU entry is an AMD card, by its human name.

    The name is whatever the caller put on the entry: ``torch.cuda.get_device_name``
    or nvidia-smi for :func:`discover._list_gpus_probe` entries, and the adapter's
    registry ``DriverDesc`` for :func:`discover.vram_info`'s registry tier, all of
    which read like "AMD Radeon RX 6900 XT" or "NVIDIA GeForce ...", so a substring
    test never false-positives NVIDIA or Intel. A missing or blank name answers
    False. Used only to authorise the single-adapter ADL fallback in
    :func:`device_global_used_bytes`."""
    name = str(gpu.get("name") or "").lower()
    return "amd" in name or "radeon" in name


def gpu_may_be_nvidia(gpu: dict) -> bool:
    """Whether a GPU entry can be an NVIDIA card: its human name (see :func:`_gpu_is_amd`) is of
    no other maker. A driver also names one without its maker, like "A100-SXM4-80GB"."""
    name = str(gpu.get("name") or "").lower()
    return bool(name) and not _gpu_is_amd(gpu) and "intel" not in name


def device_global_used_bytes(gpus: list) -> dict[int, int]:
    """``{gpu_index: device_global_used_bytes}`` for as many of *gpus* as can be
    mapped to a real adapter, or ``{}`` when this platform has no better source than
    the driver's own (already-correct, or unmeasurable) reading.

    *gpus* are ``discover.list_gpus()`` entries (each with an ``index``). Only
    Windows is corrected: everywhere else the driver query is device-global by
    documentation and this returns {} so the caller keeps its existing reading.

    Mapping rules, in order:
    - ADL: match each adapter's PCI bus number to torch's own ``pci_bus_id``. Exact,
      so it is safe on a multi-GPU box.
    - ADL, torch-less: when torch cannot supply a bus id for ANY requested
      device (the GGUF worker) but ADL reports EXACTLY one AMD adapter and
      exactly one GPU was asked about, the pairing is unambiguous without one.
      Gated on :func:`raw_reading_is_process_scoped` so it never fires on a
      box whose single detected GPU is NOT the blind-HIP one. Strictly
      no-bus-AVAILABLE, never bus-CONTRADICTS: when torch DID answer a bus and
      it matched no ADL adapter, the reading stays uncorrected.
    - PDH: used ONLY when there is exactly one GPU and exactly one adapter instance
      reporting. Its LUID instance name carries no PCI bus, so on a multi-GPU box the
      mapping would be a guess; this reports nothing instead, and the caller then
      surfaces the reading as process-scoped."""
    if sys.platform != "win32" or not gpus:
        return {}
    with _lock:
        by_bus = _adl_used_by_bus()
        if by_bus:
            mapped = {}
            any_bus_answered = False
            for g in gpus:
                bus = g.get("pci_bus_id")
                if not isinstance(bus, int) or isinstance(bus, bool):
                    bus = _torch_pci_bus(g.get("index"))
                if bus is not None:
                    any_bus_answered = True
                    if bus in by_bus:
                        mapped[g["index"]] = by_bus[bus]
            if mapped:
                return mapped
            if (not any_bus_answered and len(by_bus) == 1 and len(gpus) == 1
                    and (raw_reading_is_process_scoped() or _gpu_is_amd(gpus[0]))):
                # Pair the single AMD adapter with the single detected GPU when
                # either the raw reading is the process-scoped HIP source or the
                # detected GPU is itself an AMD card.
                only_bus, only_used = next(iter(by_bus.items()))
                if _notice_once("adapter-pairing", only_bus):
                    logger.debug(
                        "gpu_usage: pairing the single AMD adapter (bus %d) with "
                        "the single requested GPU without a torch pci_bus_id - "
                        "unambiguous, same only-one-candidate rule as the PDH path",
                        only_bus)
                return {gpus[0]["index"]: only_used}
            logger.debug(
                "gpu_usage: ADL reported buses %s but none matched the detected "
                "GPUs' PCI bus ids; leaving the reading process-scoped rather than "
                "pairing them by position", sorted(by_bus))

        used = _pdh_adapter_used()
        if len(used) == 1 and len(gpus) == 1:
            return {gpus[0]["index"]: used[0]}
        if used:
            logger.debug(
                "gpu_usage: PDH reported %d adapter instances for %d detected GPUs; "
                "its LUID instance names carry no PCI bus, so the device mapping "
                "would be a guess - reporting unmeasurable instead", len(used), len(gpus))
        return {}


def _torch_pci_bus(index) -> Optional[int]:
    """The PCI bus number torch reports for device *index*, or None.

    ``pci_bus_id`` is the physical bus, the same quantity ADL reports, so the
    pairing with an ADL adapter is exact rather than positional.

    Reads torch only when it is already fully imported; never triggers an
    ``import torch`` (see :func:`raw_reading_is_process_scoped`), returning None
    otherwise. The isolated GPU probe carries ``pci_bus_id`` on each device
    entry, which :func:`device_global_used_bytes` reads first. Never raises.
    """
    if index is None:
        return None
    try:
        if not torch_fully_imported():
            if _notice_once("no-pci-bus-id", index):
                logger.debug("gpu_usage: no pci_bus_id for device %s: torch "
                             "is not imported in this process", index)
            return None
        import torch
        props = torch.cuda.get_device_properties(int(index))
        bus = getattr(props, "pci_bus_id", None)
        return int(bus) if bus is not None else None
    except Exception as e:
        logger.debug("gpu_usage: no pci_bus_id for device %s: %s", index, e)
        return None


# Adapters on which this process holds less local video memory than this are
# not candidates for process_vram_budget.
_BUDGET_ADAPTER_MIN_USAGE = 256 * 1024 ** 2
_DXGI_ADAPTER_FLAG_SOFTWARE = 2
_DXGI_MEMORY_SEGMENT_GROUP_LOCAL = 0
# Vtable slots: IUnknown::QueryInterface, IUnknown::Release,
# IDXGIFactory1::EnumAdapters1, IDXGIAdapter1::GetDesc1,
# IDXGIAdapter3::QueryVideoMemoryInfo.
_VT_QUERY_INTERFACE = 0
_VT_RELEASE = 2
_VT_ENUM_ADAPTERS1 = 12
_VT_GET_DESC1 = 10
_VT_QUERY_VIDEO_MEMORY_INFO = 14
_VT_REGISTER_BUDGET_CHANGE = 16
_VT_UNREGISTER_BUDGET_CHANGE = 17


class _Guid(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _guid(d1: int, d2: int, d3: int, d4: bytes) -> _Guid:
    g = _Guid(d1, d2, d3)
    g.Data4[:] = list(d4)
    return g


class _Luid(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]


class _DxgiAdapterDesc1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint),
                ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint),
                ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("AdapterLuid", _Luid),
                ("Flags", ctypes.c_uint)]


class _DxgiQueryVideoMemoryInfo(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64),
                ("AvailableForReservation", ctypes.c_uint64),
                ("CurrentReservation", ctypes.c_uint64)]


def _com_method(obj, slot: int, *argtypes):
    """Vtable entry *slot* of COM object *obj* as a callable taking *obj* first
    and returning an HRESULT (or a ULONG for Release). Windows only: raises
    OSError elsewhere."""
    if sys.platform != "win32":
        raise OSError("COM is Windows-only")
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)(vtbl[slot])


def _dxgi_local_memory() -> list[tuple[int, int]]:
    """``(budget, current_usage)`` bytes of the LOCAL (dedicated VRAM) segment
    group for THIS process, one entry per hardware DXGI adapter
    (:func:`_dxgi_memory`). Raises as it does."""
    return _dxgi_memory(_DXGI_MEMORY_SEGMENT_GROUP_LOCAL)


def _dxgi_memory(group: int) -> list[tuple[int, int]]:
    """``(budget, current_usage)`` bytes of segment group *group* (``_DXGI_MEMORY_SEGMENT_GROUP_LOCAL``)
    for THIS process, one entry per hardware DXGI adapter
    (:func:`_dxgi_adapters`). Raises as it does."""
    return [(r[0], r[1]) for r in _dxgi_adapters(group)]


def _luid_key(high: int, low: int) -> str:
    """An adapter LUID written as the WDDM counter instance names carry it,
    lower case: ``0x<high>_0x<low>``, each part 8 hex digits."""
    return f"0x{high & 0xFFFFFFFF:08x}_0x{low & 0xFFFFFFFF:08x}"


def _dxgi_local_by_adapter() -> dict[str, tuple[int, int]]:
    """``{luid: (budget, current_usage)}`` bytes of the LOCAL segment group for
    THIS process on each hardware DXGI adapter (:func:`_dxgi_adapters`),
    keyed by :func:`_luid_key`. Raises as :func:`_dxgi_adapters` does."""
    return {r[4]: (r[0], r[1])
            for r in _dxgi_adapters(_DXGI_MEMORY_SEGMENT_GROUP_LOCAL, with_luid=True)}


def _dxgi_adapters(group: int, with_luid: bool = False) -> list[tuple]:
    """``(budget, current_usage, dedicated, name)`` for THIS process, one
    entry per hardware DXGI adapter, with the adapter's :func:`_luid_key` as a
    fifth item when *with_luid*: the budget and usage in bytes of segment
    group *group* from
    ``IDXGIAdapter3::QueryVideoMemoryInfo``, and the adapter's dedicated video
    memory in bytes and its description (``DXGI_ADAPTER_DESC1``).
    Software adapters are skipped. Raises OSError when DXGI cannot be opened,
    when a call on an adapter fails, and on every platform other than
    Windows."""
    if sys.platform != "win32":
        raise OSError("DXGI is Windows-only")
    iid_factory1 = _guid(0x770AAE78, 0xF26F, 0x4DBA,
                         b"\xa8\x29\x25\x3c\x83\xd1\xb3\x87")
    iid_adapter3 = _guid(0x645967A4, 0x1392, 0x4310,
                         b"\xa7\x98\x80\x53\xce\x3e\x93\xfd")
    dxgi = ctypes.WinDLL("dxgi")
    factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(factory))
    if hr != 0 or not factory:
        raise OSError(f"CreateDXGIFactory1 failed (0x{hr & 0xFFFFFFFF:08x})")
    out: list[tuple[int, int, int, str]] = []
    try:
        enum = _com_method(factory, _VT_ENUM_ADAPTERS1, ctypes.c_uint,
                           ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if enum(factory, index, ctypes.byref(adapter)) != 0 or not adapter:
                break
            index += 1
            try:
                desc = _DxgiAdapterDesc1()
                hr = _com_method(adapter, _VT_GET_DESC1, ctypes.POINTER(_DxgiAdapterDesc1))(
                    adapter, ctypes.byref(desc))
                if hr != 0:
                    raise OSError(f"IDXGIAdapter1::GetDesc1 failed (0x{hr & 0xFFFFFFFF:08x})")
                if desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE:
                    continue
                adapter3 = ctypes.c_void_p()
                hr = _com_method(adapter, _VT_QUERY_INTERFACE, ctypes.POINTER(_Guid),
                                 ctypes.POINTER(ctypes.c_void_p))(
                    adapter, ctypes.byref(iid_adapter3), ctypes.byref(adapter3))
                if hr != 0 or not adapter3:
                    raise OSError(f"IDXGIAdapter3 unavailable (0x{hr & 0xFFFFFFFF:08x})")
                try:
                    info = _DxgiQueryVideoMemoryInfo()
                    hr = _com_method(adapter3, _VT_QUERY_VIDEO_MEMORY_INFO, ctypes.c_uint,
                                     ctypes.c_int,
                                     ctypes.POINTER(_DxgiQueryVideoMemoryInfo))(
                        adapter3, 0, group, ctypes.byref(info))
                    if hr != 0:
                        raise OSError("IDXGIAdapter3::QueryVideoMemoryInfo failed "
                                      f"(0x{hr & 0xFFFFFFFF:08x})")
                    entry = (int(info.Budget), int(info.CurrentUsage),
                             int(desc.DedicatedVideoMemory), str(desc.Description))
                    if with_luid:
                        entry += (_luid_key(desc.AdapterLuid.HighPart,
                                            desc.AdapterLuid.LowPart),)
                    out.append(entry)
                finally:
                    _com_method(adapter3, _VT_RELEASE)(adapter3)
            finally:
                _com_method(adapter, _VT_RELEASE)(adapter)
    finally:
        _com_method(factory, _VT_RELEASE)(factory)
    return out



class BudgetWatch:
    """Calls *on_change* on its own thread each time Windows signals that this
    process's video memory budget changed on a hardware adapter
    (``IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent``, one
    auto-reset event registered on every hardware adapter). *on_change*
    takes no arguments; an exception it raises is logged at DEBUG.

    :meth:`start` returns True when the watch runs, False when it cannot
    register on any adapter (off Windows, or a DXGI failure logged at DEBUG).
    :meth:`stop` ends the thread, unregisters every adapter and releases the
    COM objects and the event; it is safe to call more than once. Not
    thread-safe between start and stop."""

    def __init__(self, on_change, poll_seconds: float = 0.5):
        self._on_change = on_change
        self._poll_ms = max(1, int(poll_seconds * 1000))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._event = None
        self._factory = None
        self._adapters: list = []

    def start(self) -> bool:
        if sys.platform != "win32":
            return False
        try:
            self._open()
        except Exception as exc:
            logger.debug("gpu_usage: video memory budget notifications unavailable: %s", exc)
            self._close()
            return False
        if not self._adapters:
            self._close()
            return False
        self._thread = threading.Thread(target=self._run, name="vram-budget-watch",
                                        daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Stop the watch thread, then unregister and release the DXGI adapters
        and close the event. When the thread has not ended within 5 s they are
        left open, logged at DEBUG."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=5)
            if thread.is_alive():
                from localm.debuglog import logger
                logger.debug("gpu_usage: budget watch thread still running after 5 s; its "
                             "DXGI registrations and event are left open")
                return
        self._close()

    def _kernel32(self):
        if sys.platform != "win32":
            raise OSError("kernel32 is Windows-only")
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateEventW.restype = ctypes.c_void_p
        k.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        k.WaitForSingleObject.restype = ctypes.c_uint32
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        return k

    def _open(self) -> None:
        if sys.platform != "win32":
            raise OSError("DXGI is Windows-only")
        k = self._kernel32()
        self._event = k.CreateEventW(None, 0, 0, None)
        if not self._event:
            raise OSError(f"CreateEventW failed ({ctypes.get_last_error()})")
        iid_factory1 = _guid(0x770AAE78, 0xF26F, 0x4DBA,
                             b"\xa8\x29\x25\x3c\x83\xd1\xb3\x87")
        iid_adapter3 = _guid(0x645967A4, 0x1392, 0x4310,
                             b"\xa7\x98\x80\x53\xce\x3e\x93\xfd")
        factory = ctypes.c_void_p()
        hr = ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(iid_factory1),
                                                      ctypes.byref(factory))
        if hr != 0 or not factory:
            raise OSError(f"CreateDXGIFactory1 failed (0x{hr & 0xFFFFFFFF:08x})")
        self._factory = factory
        enum = _com_method(factory, _VT_ENUM_ADAPTERS1, ctypes.c_uint,
                           ctypes.POINTER(ctypes.c_void_p))
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if enum(factory, index, ctypes.byref(adapter)) != 0 or not adapter:
                break
            index += 1
            try:
                desc = _DxgiAdapterDesc1()
                hr = _com_method(adapter, _VT_GET_DESC1, ctypes.POINTER(_DxgiAdapterDesc1))(
                    adapter, ctypes.byref(desc))
                if hr != 0 or desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE:
                    continue
                adapter3 = ctypes.c_void_p()
                hr = _com_method(adapter, _VT_QUERY_INTERFACE, ctypes.POINTER(_Guid),
                                 ctypes.POINTER(ctypes.c_void_p))(
                    adapter, ctypes.byref(iid_adapter3), ctypes.byref(adapter3))
                if hr != 0 or not adapter3:
                    continue
                cookie = ctypes.c_uint32()
                hr = _com_method(adapter3, _VT_REGISTER_BUDGET_CHANGE, ctypes.c_void_p,
                                 ctypes.POINTER(ctypes.c_uint32))(
                    adapter3, self._event, ctypes.byref(cookie))
                if hr != 0:
                    _com_method(adapter3, _VT_RELEASE)(adapter3)
                    logger.debug("gpu_usage: budget notification refused by an adapter "
                                 "(0x%08x)", hr & 0xFFFFFFFF)
                    continue
                self._adapters.append((adapter3, cookie.value))
            finally:
                _com_method(adapter, _VT_RELEASE)(adapter)

    def _run(self) -> None:
        k = self._kernel32()
        while not self._stop.is_set():
            if k.WaitForSingleObject(self._event, self._poll_ms) != 0:
                continue
            if self._stop.is_set():
                break
            try:
                self._on_change()
            except Exception as exc:
                logger.debug("gpu_usage: video memory budget change handler failed: %s", exc)

    def _close(self) -> None:
        for adapter3, cookie in self._adapters:
            try:
                _com_method(adapter3, _VT_UNREGISTER_BUDGET_CHANGE, ctypes.c_uint32)(
                    adapter3, cookie)
            finally:
                _com_method(adapter3, _VT_RELEASE)(adapter3)
        self._adapters = []
        if self._factory is not None:
            _com_method(self._factory, _VT_RELEASE)(self._factory)
            self._factory = None
        if self._event:
            self._kernel32().CloseHandle(self._event)
            self._event = None


# Share of a device's total VRAM an adapter's dedicated video memory may differ
# by and still be taken for that device.
_ADAPTER_MATCH_SHARE = 0.10


def _match_adapters(readings: list, total: Optional[int]) -> list:
    """The *readings* (:func:`_dxgi_adapters` tuples) of the adapters a load
    may run on: the only one, or with *total* (the load device's total VRAM in
    bytes) the ones whose dedicated video memory is within
    ``_ADAPTER_MATCH_SHARE`` of it. Empty when none matches, or with several
    and no *total* (logged at DEBUG)."""
    if isinstance(total, int) and total > 0:
        readings = [r for r in readings
                    if abs(r[2] - total) <= total * _ADAPTER_MATCH_SHARE]
    elif len(readings) > 1:
        readings = []
    if not readings:
        logger.debug("gpu_usage: no adapter matches a device of %s bytes", total)
    return readings


def _load_adapters(total: Optional[int]) -> list[tuple[int, int, int, str]]:
    """The hardware DXGI adapters (:func:`_dxgi_adapters`, LOCAL segment
    group) a load may run on (:func:`_match_adapters`). Empty on every
    platform other than Windows and when DXGI cannot be queried. Never
    raises."""
    if sys.platform != "win32":
        return []
    try:
        readings = _dxgi_adapters(_DXGI_MEMORY_SEGMENT_GROUP_LOCAL)
    except Exception as e:
        logger.debug("gpu_usage: DXGI video memory budget unavailable: %s", e)
        return []
    return _match_adapters(readings, total)


def adapter_vram_budget(total: Optional[int] = None) -> Optional[int]:
    """The dedicated video memory budget in bytes Windows gives THIS process
    (``IDXGIAdapter3::QueryVideoMemoryInfo``, LOCAL segment group), whatever
    the process holds there, on the adapter a load runs on
    (:func:`_load_adapters` for *total*), the lowest budget when several
    match; None when none does. Never raises."""
    readings = _load_adapters(total)
    return min(int(r[0]) for r in readings) if readings else None


# Most dedicated video memory a reader may hold on an adapter for the budget it
# reads to count as the adapter's idle budget.
IDLE_READER_MAX_USAGE = 512 * 1024 ** 2

# Highest idle budget read in this process, by adapter (:func:`_luid_key`).
_idle_budget_seen: dict[str, int] = {}


class IdleBudget(NamedTuple):
    """One reading of :func:`adapter_idle_budget`: *budget* in bytes, where it
    was read (*source*: "this process" or "probe daemon"), and *raised*, True
    when it is a higher budget read earlier in this process rather than the
    one read now."""
    budget: int
    source: str
    raised: bool


def adapter_idle_budget(total: Optional[int] = None,
                        remote=None) -> Optional[IdleBudget]:
    """The dedicated video memory budget in bytes of the adapter a load runs on
    (:func:`_match_adapters` for *total*, the lowest when several match) as read
    by a process that holds almost nothing on it: this process when its own
    usage there is at most :data:`IDLE_READER_MAX_USAGE`, else the process
    *remote* reads it in (a callable returning :func:`_dxgi_adapters`-shaped
    tuples with the adapter's LUID, or None) under the same limit. A budget
    Windows offered earlier in this process is kept for the adapter it was
    read on, by LUID, and the higher figure stands; the figure of an adapter no
    longer present is dropped. None off
    Windows, when DXGI or the reader cannot answer, when no adapter matches, and
    when no reader holds little enough (each logged at DEBUG). Never raises."""
    if sys.platform != "win32":
        return None
    try:
        every = _dxgi_adapters(_DXGI_MEMORY_SEGMENT_GROUP_LOCAL, True)
    except Exception as e:
        logger.debug("gpu_usage: DXGI video memory budget unavailable: %s", e)
        return None
    for gone in [k for k in _idle_budget_seen if k not in {r[4] for r in every}]:
        del _idle_budget_seen[gone]
    here = _match_adapters(every, total)
    reading, source = here, "this process"
    if here and any(r[1] > IDLE_READER_MAX_USAGE for r in here):
        reading, source = [], "probe daemon"
        if remote is not None:
            try:
                reading = _match_adapters(list(remote() or []), total)
            except Exception as e:
                logger.debug("gpu_usage: the remote DXGI reader failed: %s", e)
        if any(r[1] > IDLE_READER_MAX_USAGE for r in reading):
            reading = []
    if not reading:
        logger.debug("gpu_usage: no process holding little video memory read the "
                     "adapter budget")
        return None
    best = None
    for r in reading:
        budget = int(r[0])
        kept = max(_idle_budget_seen.get(r[4], 0), budget)
        _idle_budget_seen[r[4]] = kept
        if best is None or kept < best[0]:
            best = (kept, budget)
    return IdleBudget(best[0], source, best[0] > best[1])


def adapter_name(total: Optional[int] = None) -> Optional[str]:
    """The description of the adapter a load runs on (:func:`_load_adapters`
    for *total*), or None when not exactly one name matches. Never raises."""
    names = {r[3] for r in _load_adapters(total) if r[3]}
    return names.pop() if len(names) == 1 else None


def process_vram_budget() -> Optional[tuple[int, int]]:
    """``(budget, usage)`` bytes of dedicated video memory for THIS process on
    the one adapter where it holds at least ``_BUDGET_ADAPTER_MIN_USAGE``, or
    None when unavailable.

    *budget* is how much dedicated VRAM Windows currently lets this process
    keep resident; allocations past it are moved to shared system memory.
    *usage* is how much video memory the process's allocations on that adapter
    take, also the part Windows placed in or moved to shared system memory;
    pinned host memory is not in it. Both come from
    ``IDXGIAdapter3::QueryVideoMemoryInfo`` (LOCAL segment group) and change
    as other processes take or release VRAM.

    Windows only: None on every other platform, when DXGI cannot be queried,
    and when no adapter or more than one adapter qualifies (logged at DEBUG).
    Never raises."""
    if sys.platform != "win32":
        return None
    try:
        readings = _dxgi_local_memory()
    except Exception as e:
        logger.debug("gpu_usage: DXGI video memory budget unavailable: %s", e)
        return None
    held = [r for r in readings if r[1] >= _BUDGET_ADAPTER_MIN_USAGE]
    if len(held) != 1:
        logger.debug("gpu_usage: no DXGI video memory budget: this process holds "
                     "VRAM on %d adapters", len(held))
        return None
    return held[0]


def other_processes_vram() -> Optional[int]:
    """Bytes of VRAM every OTHER process holds on the adapters where THIS
    process has DXGI LOCAL usage: the WDDM ``GPU Adapter Memory`` dedicated
    usage of those adapters (:func:`adapter_memory_usage`, matched by LUID)
    less this process's WDDM dedicated usage on them
    (:func:`process_gpu_memory_by_adapter`), at least 0. None on every
    platform but Windows and when any of the three readings cannot be taken
    or an adapter cannot be matched. Never raises."""
    if sys.platform != "win32":
        return None
    try:
        held = [luid for luid, r in _dxgi_local_by_adapter().items() if r[1] > 0]
    except Exception as e:
        logger.debug("gpu_usage: DXGI video memory usage unavailable: %s", e)
        return None
    own = process_gpu_memory_by_adapter()
    try:
        adapters = adapter_memory_usage()
    except GpuReadingBusy:
        return None
    if not held or own is None or adapters is None:
        return None
    total = {a.get("luid"): int(a.get("dedicated", 0)) for a in adapters if a.get("luid")}
    if any(luid not in total or luid not in own for luid in held):
        return None
    return sum(max(0, total[luid] - own[luid][0]) for luid in held)


class PagedVram(NamedTuple):
    """One reading of :func:`process_paged_vram`. *paged* is None when the
    reading could not be taken, and *why* then says why ("" otherwise); the
    other fields are 0 then."""
    paged: Optional[int]
    dedicated: int
    usage: int
    budget: int
    why: str
    by_adapter: Optional[dict] = None


def process_paged_vram() -> PagedVram:
    """How much of THIS process's video memory Windows holds in shared system
    memory instead of VRAM, summed over every adapter on which DXGI shows the
    process any LOCAL usage: on each, the DXGI usage less the WDDM dedicated
    usage of the same adapter (matched by LUID, :func:`_luid_key`), at least
    0. *usage* and *budget* are the DXGI sums and *dedicated* the WDDM sum
    over those adapters.

    Unlike the WDDM ``Shared Usage`` counter it leaves out pinned host
    memory. *by_adapter* is ``{luid: paged bytes}`` of those adapters.
    0 for a process with no DXGI usage. *paged* is None, with what
    was missing in *why*, on every platform but Windows, when the DXGI query
    fails, when the WDDM counters cannot be read, and when an adapter with
    DXGI usage has no WDDM counter instance. Never raises."""
    if sys.platform != "win32":
        return PagedVram(None, 0, 0, 0, "Windows video memory counters exist on Windows only")
    try:
        readings = _dxgi_local_by_adapter()
    except Exception as e:
        logger.debug("gpu_usage: DXGI video memory usage unavailable: %s", e)
        return PagedVram(None, 0, 0, 0,
                         f"the DXGI video memory query failed ({type(e).__name__})")
    held = {luid: r for luid, r in readings.items() if r[1] > 0}
    wddm = process_gpu_memory_by_adapter()
    if wddm is None:
        return PagedVram(None, 0, 0, 0,
                         "the WDDM GPU Process Memory counters could not be read")
    missing = sorted(luid for luid in held if luid not in wddm)
    if missing:
        return PagedVram(None, 0, 0, 0,
                         "no WDDM GPU Process Memory counter for adapter "
                         + ", ".join(missing))
    by_adapter = {luid: max(0, r[1] - wddm[luid][0]) for luid, r in held.items()}
    return PagedVram(sum(by_adapter.values()), sum(wddm[luid][0] for luid in held),
                     sum(r[1] for r in held.values()), sum(r[0] for r in held.values()), "",
                     by_adapter)
