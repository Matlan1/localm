# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whole-card GPU figures on Linux, read from the kernel drivers' own files.

Needs no torch, no root and no child process, and answers in milliseconds. Every
figure is the card's own, counting every process, and is paired with its card by
the PCI address the driver is bound to.

Sources, per driver (the files are documented by the kernel in
``Documentation/gpu/amdgpu`` and implemented in ``drivers/gpu/drm``):

* ``amdgpu``: ``device/mem_info_vram_total`` and ``device/mem_info_vram_used``
  (bytes), ``device/gpu_busy_percent`` (the SMU firmware's load of the whole
  card). A card that is runtime-suspended refuses the load file with EPERM
  without waking; that reads as 0 %.
* ``xe`` and ``i915``: the memory-region query of the render node
  (``DRM_IOCTL_XE_DEVICE_QUERY``, ``DRM_IOCTL_I915_QUERY``) for VRAM, and the
  idle residency counter (xe ``gtidle/idle_residency_ms``, i915
  ``gt/gt0/rc6_residency_ms``) for load: the share of time the GT was not idle.
  i915 reports used VRAM only to a caller with CAP_PERFMON or CAP_SYS_ADMIN.
  A card with no VRAM region is an integrated one: it has no dedicated VRAM.
  Every Intel read that can wake the card (the residency counters, opening the
  render node) happens only while ``power/runtime_status`` says ``active``; a card
  that was never read is woken once to learn its memory.
* ``nvidia`` without nvidia-smi: NVML (``libnvidia-ml.so.1``, shipped with the
  driver) for name, memory and load, read like the Intel counters.

A read of a card that is active marks it busy again, which delays its runtime
suspend by the autosuspend delay. On a card with runtime power management
(``power/control`` is ``auto``, the laptop case) the reads that do this are made no
more often than that delay plus a second, and the last figure stands in between.

A figure the driver does not offer is ``None``, never a guess. Every path root and
every system call is a field of :class:`Sources`, so a test can read a made-up tree.
"""

from __future__ import annotations

import ctypes
import dataclasses
import errno
import os
import re
import struct
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from localm.debuglog import logger

PCI_VENDOR_AMD = 0x1002
PCI_VENDOR_INTEL = 0x8086
PCI_VENDOR_NVIDIA = 0x10DE

DRIVER_AMDGPU = "amdgpu"
DRIVER_XE = "xe"
DRIVER_I915 = "i915"
DRIVER_NVIDIA = "nvidia"

ENTRY_SOURCE = "linux-drm"

_CARD_RE = re.compile(r"card(\d+)$")
_PCI_ADDRESS_RE = re.compile(r"([0-9a-f]{4,8}):([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])$", re.I)

# Kernel interface constants, compiled from include/uapi/drm/{xe,i915}_drm.h.
_XE_QUERY_MEM_REGIONS = 1
_XE_CLASS_VRAM = 1
_XE_DEVICE_QUERY_IOCTL = 0xC0286440
_XE_DEVICE_QUERY_FMT = "<QIIQQQ"            # extensions, query, size, data, reserved[2]
_XE_QUERY_HEADER = 8                        # num_mem_regions, pad
_XE_REGION_SIZE = 88
_XE_REGION_FMT = "<HHIQQ"                   # mem_class, instance, min_page_size, total_size, used

_I915_QUERY_MEMORY_REGIONS = 4
_I915_CLASS_DEVICE = 1
_I915_QUERY_IOCTL = 0xC0106479
_I915_QUERY_FMT = "<IIQ"                    # num_items, flags, items_ptr
_I915_ITEM_FMT = "<QiIQ"                    # query_id, length, flags, data_ptr
_I915_QUERY_HEADER = 16                     # num_regions, rsvd[3]
_I915_REGION_SIZE = 88
_I915_REGION_FMT = "<HHIQQ"                 # class, instance, rsvd0, probed_size, unallocated_size

_CAP_SYS_ADMIN = 21
_CAP_PERFMON = 38

# AMDGPU_INFO_DEV_INFO through DRM_IOCTL_AMDGPU_INFO: struct drm_amdgpu_info is
# {u64 return_pointer; u32 return_size; u32 query; 16 bytes of union} (32 bytes);
# struct drm_amdgpu_info_device is 440 bytes with u64 ids_flags at offset 136.
_AMD_INFO_IOCTL = 0x40206445
_AMD_INFO_FMT = "<QII16x"
_AMD_INFO_DEV_INFO = 0x16
_AMD_DEV_INFO_SIZE = 440
_AMD_IDS_FLAGS_OFFSET = 136
_AMD_IDS_FLAGS_FUSION = 0x01

# Residency counters wrap or reset when the card is powered down; a window longer
# than this is not trusted.
_MAX_RESIDENCY_WINDOW_S = 120.0
# The counters tick in milliseconds; a shorter window than this is noise, so the
# baseline stays and the last figure is answered.
_MIN_RESIDENCY_WINDOW_S = 1.0

# Autosuspend delay assumed when a card does not say (amdgpu's own is 5 s).
_DEFAULT_AUTOSUSPEND_MS = 5000
# NVML is asked again this long after it failed to load, and left alone this long
# after a call into it did not return.
_NVML_RETRY_S = 60.0
_NVML_CALL_TIMEOUT_S = 5.0


@dataclasses.dataclass
class Sources:
    """Where the readings come from. The defaults are the running system."""
    drm_root: Path = Path("/sys/class/drm")
    dev_dri: Path = Path("/dev/dri")
    proc_status: Path = Path("/proc/self/status")
    pci_ids: tuple = (Path("/usr/share/hwdata/pci.ids"), Path("/usr/share/misc/pci.ids"),
                      Path("/var/lib/pciutils/pci.ids"))
    ioctl: Optional[Callable] = None
    open_node: Optional[Callable] = None
    close_node: Optional[Callable] = None
    nvml_loader: Optional[Callable] = None
    clock: Callable = time.monotonic


@dataclasses.dataclass(frozen=True)
class Card:
    """One graphics card the kernel lists under ``/sys/class/drm``.

    ``total`` and ``used`` are bytes of dedicated video memory, ``busy`` the whole
    card's load in percent; each is None when the driver offers no such figure or
    it could not be read now. ``integrated`` is True or False only when the driver
    proves it (an Intel card without a VRAM region, an AMD card's FUSION flag), else
    None. An AMD APU's ``total`` and ``used`` count its dedicated carve-out plus the
    system memory the GPU maps (GTT), the memory the Vulkan runtime counts."""
    address: str
    bus: int
    vendor: int
    device_id: int
    driver: str
    name: str
    total: Optional[int] = None
    used: Optional[int] = None
    busy: Optional[float] = None
    integrated: Optional[bool] = None
    asleep: bool = False


_lock = threading.Lock()
_noted: set = set()
_memory_cache: dict = {}        # address -> {"total", "used", "integrated"}
_apu_cache: dict = {}           # address -> True when the amdgpu card is an APU
_residency: dict = {}           # (address, counter file) -> (monotonic seconds, residency ms, last load)
_throttled: dict = {}           # (address, figure) -> (monotonic seconds, value)
_nvml_cache: dict = {}          # address -> the last NVML answer for it
_nvml_state: dict = {}          # "lib": the loaded wrapper or None, "failed_at", "wedged_until"
_nvml_load_lock = threading.Lock()
_pci_name_cache: dict = {}


def reset_state() -> None:
    """Forget everything remembered between readings (test hook)."""
    with _lock:
        _noted.clear()
        _memory_cache.clear()
        _apu_cache.clear()
        _residency.clear()
        _throttled.clear()
        _nvml_cache.clear()
        _nvml_state.clear()
        _pci_name_cache.clear()


def _note_once(key: tuple, message: str, *args) -> None:
    """Write *message* to the debug log the first time *key* is seen."""
    with _lock:
        if key in _noted:
            return
        _noted.add(key)
    logger.debug(message, *args)


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return None


def _read_uint(path: Path) -> Optional[int]:
    """The non-negative integer (decimal, or 0x hex) in the file at *path*, or
    None when it is missing, unreadable or not one."""
    text = _read_text(path)
    if not text:
        return None
    try:
        value = int(text, 0)
    except ValueError:
        return None
    return value if value >= 0 else None


def _uevent_fields(device: Path) -> dict:
    text = _read_text(device / "uevent") or ""
    fields = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key:
            fields[key.strip()] = value.strip()
    return fields


def runtime_status(device: Path) -> Optional[str]:
    """``active``, ``suspended``, ... from ``power/runtime_status`` of the PCI
    device at *device*, or None when it is not there."""
    return _read_text(device / "power" / "runtime_status")


def _is_asleep(status: Optional[str]) -> bool:
    return status in ("suspended", "suspending")


def _pm_interval(device: Path) -> float:
    """Seconds between the reads of the card at *device* that mark it busy: its
    autosuspend delay plus a second when runtime power management is on
    (``power/control`` is ``auto``), else 0 (read every time)."""
    if _read_text(device / "power" / "control") != "auto":
        return 0.0
    text = _read_text(device / "power" / "autosuspend_delay_ms")
    try:
        ms = int(text) if text else _DEFAULT_AUTOSUSPEND_MS
    except ValueError:
        ms = _DEFAULT_AUTOSUSPEND_MS
    if ms <= 0:
        ms = _DEFAULT_AUTOSUSPEND_MS
    return ms / 1000.0 + 1.0


def _throttled_call(src: Sources, address: str, figure: str, interval: float,
                    fn: Callable):
    """``fn()``, or the value it gave less than *interval* seconds ago for the same
    card and *figure*."""
    if interval <= 0:
        return fn()
    now = src.clock()
    with _lock:
        hit = _throttled.get((address, figure))
    if hit is not None and now - hit[0] < interval:
        return hit[1]
    value = fn()
    with _lock:
        _throttled[(address, figure)] = (src.clock(), value)
    return value


def maker(vendor: int) -> Optional[str]:
    """The short name of the maker with PCI vendor number *vendor*, or None when it is not known."""
    return {PCI_VENDOR_AMD: "AMD", PCI_VENDOR_INTEL: "Intel", PCI_VENDOR_NVIDIA: "NVIDIA"}.get(vendor)


def _vendor_name(vendor: int) -> str:
    return maker(vendor) or f"PCI vendor {vendor:#06x}"


def pci_ids_name(src: Sources, vendor: int, device_id: int) -> Optional[str]:
    """The device name pci.ids lists for *vendor* and *device_id*, or None."""
    key = (vendor, device_id)
    with _lock:
        if key in _pci_name_cache:
            return _pci_name_cache[key]
    found = None
    want_vendor = f"{vendor:04x}"
    want_device = f"{device_id:04x}"
    for path in src.pci_ids:
        try:
            handle = open(path, encoding="utf-8", errors="replace")
        except OSError:
            continue
        with handle:
            in_vendor = False
            for line in handle:
                if line.startswith("#") or not line.strip():
                    continue
                if not line.startswith("\t"):
                    if in_vendor:
                        break
                    in_vendor = line[:4].lower() == want_vendor
                elif in_vendor and not line.startswith("\t\t"):
                    if line[1:5].lower() == want_device:
                        found = line[5:].strip()
                        break
        if found:
            break
    with _lock:
        _pci_name_cache[key] = found
    return found


def _card_name(src: Sources, device: Path, vendor: int, device_id: int, address: str) -> str:
    product = _read_text(device / "product_name")
    if product:
        return product
    listed = pci_ids_name(src, vendor, device_id)
    if listed:
        return f"{_vendor_name(vendor)} {listed}"
    return f"{_vendor_name(vendor)} GPU {address}"


def _drm_cards(drm_root: Path) -> list:
    """``(number, card directory)`` for each ``cardN`` entry of *drm_root*."""
    try:
        entries = list(drm_root.iterdir())
    except OSError as e:
        _note_once(("drm-root", str(drm_root)), "linux GPU stats: cannot list %s: %s", drm_root, e)
        return []
    out = []
    for entry in entries:
        m = _CARD_RE.match(entry.name)
        if m:
            out.append((int(m.group(1)), entry))
    return sorted(out)


def read_cards(src: Optional[Sources] = None, *, nvml: bool = True, memory: bool = True,
               load: bool = True, kind: bool = False) -> list:
    """Every card under ``src.drm_root``, each with the figures its driver offers
    now, in card order. *nvml* False leaves NVIDIA cards without figures (nvidia-smi
    answers for them). *memory* False leaves out the VRAM figures and *load* False the
    load, so a caller that wants one does not make the reads of the other. *kind* fills
    ``integrated`` without the VRAM figures; the driver is asked for it once. Never raises; a figure that cannot be read is None and the
    reason is written to the debug log once."""
    src = src or Sources()
    cards = []
    seen = set()
    for _number, card_dir in _drm_cards(src.drm_root):
        device = card_dir / "device"
        fields = _uevent_fields(device)
        slot = fields.get("PCI_SLOT_NAME") or ""
        m = _PCI_ADDRESS_RE.match(slot)
        if not m or slot in seen:
            continue
        seen.add(slot)
        vendor = _read_uint(device / "vendor")
        device_id = _read_uint(device / "device")
        if vendor is None or device_id is None:
            _note_once(("ids", slot), "linux GPU stats: %s has no readable vendor/device id", slot)
            continue
        try:
            card = _read_one(src, card_dir, device, slot, int(m.group(2), 16), vendor, device_id,
                             fields.get("DRIVER", ""), nvml, memory, load, kind)
        except Exception as e:
            _note_once(("read", slot, type(e).__name__),
                       "linux GPU stats: reading %s failed (%s: %s)", slot, type(e).__name__, e)
            continue
        cards.append(card)
    return cards


def _read_one(src: Sources, card_dir: Path, device: Path, address: str, bus: int,
              vendor: int, device_id: int, driver: str, nvml: bool = True,
              memory: bool = True, load: bool = True, kind: bool = False) -> Card:
    name = _card_name(src, device, vendor, device_id, address)
    status = runtime_status(device)
    asleep = _is_asleep(status)
    interval = 0.0 if asleep else _pm_interval(device)
    total = used = busy = None
    integrated: Optional[bool] = None
    if driver == DRIVER_AMDGPU:
        if memory:
            total, used, integrated = _amd_memory(src, device, address)
        elif kind:
            integrated = _amd_is_apu(src, device, address)
        if load:
            busy = _throttled_call(src, address, "busy", interval,
                                   lambda: _amdgpu_busy(device, address, status))
    elif driver in (DRIVER_XE, DRIVER_I915):
        if memory:
            mem = _throttled_call(
                src, address, "memory", interval,
                lambda: _intel_memory(src, card_dir, device, address, driver, asleep))
            total, used, integrated = mem["total"], mem["used"], mem["integrated"]
        elif kind:
            with _lock:
                known = _memory_cache.get(address)
            integrated = (known or _intel_memory(src, card_dir, device, address, driver, asleep))["integrated"]
        if load:
            busy = _throttled_call(
                src, address, "busy", interval,
                lambda: _intel_busy(src, card_dir, device, address, driver, status))
    elif driver == DRIVER_NVIDIA:
        nv = None
        if nvml and (memory or load):
            nv = _throttled_call(src, address, "nvml", interval,
                                 lambda: _nvidia_read(src, address, asleep))
        if nv is not None:
            name = nv.get("name") or name
            if memory:
                total, used = nv["total"], nv["used"]
            if load:
                busy = nv["busy"]
    else:
        _note_once(("driver", address, driver),
                   "linux GPU stats: %s is bound to %r, a driver that offers no VRAM or load "
                   "file; no figures for it", address, driver or "no driver")
    if total is not None and used is not None:
        used = min(used, total)
    return Card(address=address, bus=bus, vendor=vendor, device_id=device_id, driver=driver,
                name=name, total=total or None, used=used if total else None, busy=busy,
                integrated=integrated, asleep=asleep)


# --- AMD ---------------------------------------------------------------------

def _amdgpu_busy(device: Path, address: str, status: Optional[str]) -> Optional[float]:
    """``gpu_busy_percent`` of the amdgpu card at *device*, 0.0 while the card is
    runtime-suspended (the driver refuses the read with EPERM without waking it),
    else None with the reason logged once."""
    path = device / "gpu_busy_percent"
    try:
        text = path.read_text(encoding="ascii", errors="replace").strip()
    except FileNotFoundError:
        _note_once(("amd-busy-missing", address),
                   "linux GPU stats: %s has no gpu_busy_percent file; no load figure", address)
        return None
    except OSError as e:
        if e.errno == errno.EPERM and _is_asleep(status):
            return 0.0
        _note_once(("amd-busy", address, e.errno),
                   "linux GPU stats: reading gpu_busy_percent of %s failed (%s)", address, e)
        return None
    if not text.isdigit() or int(text) > 100:
        _note_once(("amd-busy-garbage", address),
                   "linux GPU stats: gpu_busy_percent of %s holds %r, not a percentage",
                   address, text[:40])
        return None
    return float(int(text))


# --- Intel -------------------------------------------------------------------

def _capabilities(src: Sources) -> Optional[int]:
    text = _read_text(src.proc_status)
    if not text:
        return None
    for line in text.splitlines():
        if line.startswith("CapEff:"):
            try:
                return int(line.split(":", 1)[1].strip(), 16)
            except ValueError:
                return None
    return None


def _can_see_i915_used(src: Sources) -> bool:
    caps = _capabilities(src)
    if caps is None:
        return False
    return bool(caps >> _CAP_PERFMON & 1 or caps >> _CAP_SYS_ADMIN & 1)


def _render_node(src: Sources, device: Path) -> Optional[Path]:
    """The ``/dev/dri/renderD*`` node of the card at *device*."""
    try:
        names = sorted(p.name for p in (device / "drm").iterdir() if p.name.startswith("renderD"))
    except OSError:
        return None
    return src.dev_dri / names[0] if names else None


def _parse_xe_regions(data: bytes) -> tuple:
    """``(total, used)`` over the VRAM regions of a ``drm_xe_query_mem_regions``
    answer; ``(None, None)`` when it has none."""
    (count,) = struct.unpack_from("<I", data, 0)
    total = used = 0
    found = False
    for i in range(count):
        off = _XE_QUERY_HEADER + i * _XE_REGION_SIZE
        if off + _XE_REGION_SIZE > len(data):
            raise ValueError("the memory-region answer is shorter than its own count")
        mem_class, _instance, _page, size, in_use = struct.unpack_from(_XE_REGION_FMT, data, off)
        if mem_class == _XE_CLASS_VRAM:
            found = True
            total += size
            used += in_use
    return (total, used) if found else (None, None)


def _parse_i915_regions(data: bytes, with_used: bool) -> tuple:
    """``(total, used)`` over the DEVICE regions of a ``drm_i915_query_memory_regions``
    answer; ``(None, None)`` when it has none; used is None unless *with_used*."""
    (count,) = struct.unpack_from("<I", data, 0)
    total = used = 0
    found = False
    for i in range(count):
        off = _I915_QUERY_HEADER + i * _I915_REGION_SIZE
        if off + _I915_REGION_SIZE > len(data):
            raise ValueError("the memory-region answer is shorter than its own count")
        mem_class, _instance, _rsvd, probed, unallocated = struct.unpack_from(
            _I915_REGION_FMT, data, off)
        if mem_class == _I915_CLASS_DEVICE:
            found = True
            total += probed
            used += max(0, probed - unallocated)
    if not found:
        return None, None
    return total, (used if with_used else None)


def _ioctl_call(src: Sources, fd: int, request: int, buf):
    if src.ioctl is not None:
        return src.ioctl(fd, request, buf)
    import fcntl
    return fcntl.ioctl(fd, request, buf)


def _query_xe(src: Sources, fd: int) -> bytes:
    """The raw ``DRM_XE_DEVICE_QUERY_MEM_REGIONS`` answer."""
    sized = bytearray(struct.pack(_XE_DEVICE_QUERY_FMT, 0, _XE_QUERY_MEM_REGIONS, 0, 0, 0, 0))
    _ioctl_call(src, fd, _XE_DEVICE_QUERY_IOCTL, sized)
    size = struct.unpack_from("<I", sized, 12)[0]
    if size < _XE_QUERY_HEADER:
        raise ValueError(f"the kernel announced {size} bytes of memory regions")
    data = ctypes.create_string_buffer(size)
    request = bytearray(struct.pack(_XE_DEVICE_QUERY_FMT, 0, _XE_QUERY_MEM_REGIONS, size,
                                    ctypes.addressof(data), 0, 0))
    _ioctl_call(src, fd, _XE_DEVICE_QUERY_IOCTL, request)
    return data.raw[:size]


def _query_i915(src: Sources, fd: int) -> bytes:
    """The raw ``DRM_I915_QUERY_MEMORY_REGIONS`` answer."""
    item = bytearray(struct.pack(_I915_ITEM_FMT, _I915_QUERY_MEMORY_REGIONS, 0, 0, 0))
    item_buf = ctypes.create_string_buffer(bytes(item), len(item))
    query = bytearray(struct.pack(_I915_QUERY_FMT, 1, 0, ctypes.addressof(item_buf)))
    _ioctl_call(src, fd, _I915_QUERY_IOCTL, query)
    length = struct.unpack_from("<i", item_buf.raw, 8)[0]
    if length < _I915_QUERY_HEADER:
        raise ValueError(f"the kernel announced {length} bytes of memory regions")
    data = ctypes.create_string_buffer(length)
    struct.pack_into(_I915_ITEM_FMT, item_buf, 0, _I915_QUERY_MEMORY_REGIONS, length, 0,
                     ctypes.addressof(data))
    _ioctl_call(src, fd, _I915_QUERY_IOCTL, query)
    return data.raw[:length]


def _open_node(src: Sources, path: Path) -> int:
    if src.open_node is not None:
        return src.open_node(path)
    return os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))


def _close_node(src: Sources, fd: int) -> None:
    if src.close_node is not None:
        src.close_node(fd)
    else:
        os.close(fd)


def _intel_memory(src: Sources, card_dir: Path, device: Path, address: str, driver: str,
                  asleep: bool) -> dict:
    """``{"total", "used", "integrated"}`` of an xe or i915 card. The query wakes a
    sleeping card, so while it sleeps the last answer stands (nothing can change
    the card's memory use while it sleeps). A card that has never been read is
    woken once to learn its memory."""
    with _lock:
        cached = _memory_cache.get(address)
    if cached is not None and asleep:
        return cached
    node = _render_node(src, device)
    if node is None:
        _note_once(("intel-node", address),
                   "linux GPU stats: %s has no render node under %s/drm; no VRAM figure",
                   address, device)
        return cached or {"total": None, "used": None, "integrated": None}
    try:
        fd = _open_node(src, node)
    except OSError as e:
        _note_once(("intel-open", address, e.errno),
                   "linux GPU stats: cannot open %s for %s (%s); no VRAM figure. The login "
                   "user needs access to the render node (the 'render' group).", node, address, e)
        return cached or {"total": None, "used": None, "integrated": None}
    try:
        if driver == DRIVER_XE:
            total, used = _parse_xe_regions(_query_xe(src, fd))
        else:
            with_used = _can_see_i915_used(src)
            total, used = _parse_i915_regions(_query_i915(src, fd), with_used)
            if total is not None and not with_used:
                _note_once(("i915-used", address),
                           "linux GPU stats: the i915 driver reports used VRAM only to a "
                           "process with CAP_PERFMON; %s shows its total only", address)
    except (OSError, ValueError, struct.error) as e:
        _note_once(("intel-query", address, type(e).__name__),
                   "linux GPU stats: the memory-region query of %s failed (%s: %s)",
                   address, type(e).__name__, e)
        return cached or {"total": None, "used": None, "integrated": None}
    finally:
        _close_node(src, fd)
    out = {"total": total, "used": used, "integrated": total is None}
    with _lock:
        _memory_cache[address] = out
    return out


def _amd_is_apu(src: Sources, device: Path, address: str) -> Optional[bool]:
    """Whether the amdgpu card at *device* is an APU, from the FUSION flag of the
    driver's ``AMDGPU_INFO_DEV_INFO`` answer on its render node. The answer is kept
    for the life of the process. None when the render node cannot be opened or the
    query fails (said once). Opening the node wakes a sleeping card, once."""
    with _lock:
        known = _apu_cache.get(address)
    if known is not None:
        return known
    node = _render_node(src, device)
    if node is None:
        _note_once(("amd-node", address),
                   "linux GPU stats: %s has no render node under %s/drm; whether it is an APU "
                   "is not known", address, device)
        return None
    try:
        fd = _open_node(src, node)
    except OSError as e:
        _note_once(("amd-open", address, e.errno),
                   "linux GPU stats: cannot open %s for %s (%s); whether it is an APU is not "
                   "known. The login user needs access to the render node (the 'render' "
                   "group).", node, address, e)
        return None
    try:
        out = ctypes.create_string_buffer(_AMD_DEV_INFO_SIZE)
        request = bytearray(struct.pack(_AMD_INFO_FMT, ctypes.addressof(out),
                                        _AMD_DEV_INFO_SIZE, _AMD_INFO_DEV_INFO))
        _ioctl_call(src, fd, _AMD_INFO_IOCTL, request)
        (flags,) = struct.unpack_from("<Q", out.raw, _AMD_IDS_FLAGS_OFFSET)
    except (OSError, ValueError, struct.error) as e:
        _note_once(("amd-query", address, type(e).__name__),
                   "linux GPU stats: the device-info query of %s failed (%s: %s); whether it "
                   "is an APU is not known", address, type(e).__name__, e)
        return None
    finally:
        _close_node(src, fd)
    apu = bool(flags & _AMD_IDS_FLAGS_FUSION)
    with _lock:
        _apu_cache[address] = apu
    return apu


def _amd_memory(src: Sources, device: Path, address: str) -> tuple:
    """``(total, used, integrated)`` of an amdgpu card. A discrete card gives its
    VRAM. An APU gives its carve-out plus its GTT, what the runtimes can use. A card
    whose kind is not known (no render node access) and that has no
    ``mem_busy_percent`` (the kernel hides it on an APU) gives no memory figure: its
    VRAM file would be the small carve-out of an APU."""
    total = _read_uint(device / "mem_info_vram_total")
    used = _read_uint(device / "mem_info_vram_used")
    if total is None:
        _note_once(("amd-total", address),
                   "linux GPU stats: %s has no readable mem_info_vram_total", address)
        return None, None, None
    apu = _amd_is_apu(src, device, address)
    if apu is None and not (device / "mem_busy_percent").exists():
        _note_once(("amd-unknown-kind", address),
                   "linux GPU stats: %s may be an APU (no mem_busy_percent) and the render node "
                   "cannot tell; its VRAM file would be only the carve-out, so no memory "
                   "figure for it", address)
        return None, None, None
    if not apu:
        return total, used, apu
    gtt_total = _read_uint(device / "mem_info_gtt_total")
    gtt_used = _read_uint(device / "mem_info_gtt_used")
    if gtt_total is None:
        _note_once(("amd-gtt", address),
                   "linux GPU stats: the APU %s has no readable mem_info_gtt_total; no memory "
                   "figure for it", address)
        return None, None, True
    whole_used = None if used is None or gtt_used is None else used + gtt_used
    return total + gtt_total, whole_used, True


def _residency_files(card_dir: Path, device: Path, driver: str) -> list:
    """The idle-residency counter of every GT of the Intel card: xe
    ``tile*/gt*/gtidle/idle_residency_ms`` under *device*; i915
    ``gt/gt*/rc6_residency_ms`` under *card_dir*, else its ``power/rc6_residency_ms``."""
    if driver == DRIVER_XE:
        return sorted(p for p in device.glob("tile*/gt*/gtidle/idle_residency_ms") if p.is_file())
    found = sorted(p for p in card_dir.glob("gt/gt*/rc6_residency_ms") if p.is_file())
    if found:
        return found
    legacy = card_dir / "power" / "rc6_residency_ms"
    return [legacy] if legacy.is_file() else []


def _intel_busy(src: Sources, card_dir: Path, device: Path, address: str, driver: str,
                status: Optional[str]) -> Optional[float]:
    """The share of the time since the baseline that the busiest GT of the card was
    not idle, in percent. The baseline moves only when at least
    :data:`_MIN_RESIDENCY_WINDOW_S` has passed; a call before that answers the last
    figure. The first call, and the first after the card woke up, only take the
    baseline and return None. A sleeping card is 0.0 and is not read
    (reading the counter would wake it)."""
    if _is_asleep(status):
        with _lock:
            for key in [k for k in _residency if k[0] == address]:
                del _residency[key]
        return 0.0
    paths = _residency_files(card_dir, device, driver)
    if not paths:
        _note_once(("intel-busy-missing", address),
                   "linux GPU stats: %s has no idle residency counter; no load figure", address)
        return None
    best: Optional[float] = None
    for path in paths:
        ms = _read_uint(path)
        if ms is None:
            _note_once(("intel-busy-read", address, path.name),
                       "linux GPU stats: the idle residency counter %s is unreadable; no load "
                       "figure from it", path)
            continue
        now = src.clock()
        key = (address, str(path))
        with _lock:
            previous = _residency.get(key)
            busy = None
            if previous is None:
                _residency[key] = (now, ms, None)
            else:
                window = now - previous[0]
                if 0 <= window < _MIN_RESIDENCY_WINDOW_S:
                    busy = previous[2]
                else:
                    if window <= _MAX_RESIDENCY_WINDOW_S and ms >= previous[1]:
                        idle = (ms - previous[1]) / (window * 1000.0)
                        busy = round(max(0.0, min(100.0, (1.0 - idle) * 100.0)), 1)
                    _residency[key] = (now, ms, busy)
        if busy is not None:
            best = busy if best is None else max(best, busy)
    return best


# --- NVIDIA without nvidia-smi ------------------------------------------------

class _NvmlMemory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong)]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Nvml:
    """The few NVML calls this module needs, over *lib* (a ``ctypes.CDLL`` of
    ``libnvidia-ml.so.1``). :meth:`read` answers for one PCI address."""

    def __init__(self, lib) -> None:
        self._lib = lib
        lib.nvmlInit_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetHandleByPciBusId_v2.argtypes = [ctypes.c_char_p,
                                                         ctypes.POINTER(ctypes.c_void_p)]
        lib.nvmlDeviceGetHandleByPciBusId_v2.restype = ctypes.c_int
        lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemory)]
        lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p,
                                                      ctypes.POINTER(_NvmlUtilization)]
        lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        lib.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        lib.nvmlDeviceGetName.restype = ctypes.c_int
        rc = lib.nvmlInit_v2()
        if rc != 0:
            raise OSError(f"nvmlInit_v2 returned {rc}")

    def read(self, address: str) -> Optional[dict]:
        """``{"name", "total", "used", "busy"}`` of the card at PCI *address*, or None."""
        lib = self._lib
        handle = ctypes.c_void_p()
        if lib.nvmlDeviceGetHandleByPciBusId_v2(address.encode("ascii"), ctypes.byref(handle)) != 0:
            return None
        mem = _NvmlMemory()
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
            return None
        out = {"name": None, "total": int(mem.total), "used": int(mem.used), "busy": None}
        util = _NvmlUtilization()
        if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0 and util.gpu <= 100:
            out["busy"] = float(util.gpu)
        name = ctypes.create_string_buffer(96)
        if lib.nvmlDeviceGetName(handle, name, len(name)) == 0:
            out["name"] = name.value.decode("utf-8", "replace") or None
        return out


def _bounded(fn: Callable, seconds: float):
    """``fn()`` run on its own daemon thread and waited for at most *seconds*; raises
    TimeoutError when it has not returned by then (the thread is left to finish)
    and re-raises what *fn* raised."""
    box: dict = {}

    def run() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:
            box["error"] = e
    thread = threading.Thread(target=run, name="localm-nvml", daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"no answer within {seconds:.0f} s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _load_nvml(src: Sources) -> Optional[Nvml]:
    """The loaded NVML wrapper, or None while it cannot be used. A load that failed
    is tried again after :data:`_NVML_RETRY_S`; callers wait for a load in progress."""
    with _nvml_load_lock:
        with _lock:
            lib = _nvml_state.get("lib")
            failed_at = _nvml_state.get("failed_at")
            wedged_until = _nvml_state.get("wedged_until")
        now = src.clock()
        if lib is not None:
            return lib
        if wedged_until is not None and now < wedged_until:
            return None
        if failed_at is not None and now - failed_at < _NVML_RETRY_S:
            return None
        try:
            def load():
                raw = src.nvml_loader() if src.nvml_loader is not None \
                    else ctypes.CDLL("libnvidia-ml.so.1")
                return Nvml(raw)
            lib = _bounded(load, _NVML_CALL_TIMEOUT_S)
        except Exception as e:
            _note_once(("nvml-load",),
                       "linux GPU stats: NVML (libnvidia-ml.so.1) is not usable (%s: %s); an "
                       "NVIDIA card then has no VRAM or load figure without nvidia-smi; it is "
                       "tried again every %.0f s", type(e).__name__, e, _NVML_RETRY_S)
            with _lock:
                _nvml_state["failed_at"] = now
                if isinstance(e, TimeoutError):
                    _nvml_state["wedged_until"] = now + _NVML_RETRY_S
            return None
        with _lock:
            _nvml_state["lib"] = lib
            _nvml_state.pop("failed_at", None)
        return lib


def _nvidia_read(src: Sources, address: str, asleep: bool) -> Optional[dict]:
    """The NVML reading of the card at *address*. While the card sleeps (NVML would
    wake it) the last answer stands with a load of 0; a card never read is read once.
    None when NVML cannot answer for it."""
    with _lock:
        cached = _nvml_cache.get(address)
    if asleep and cached is not None:
        return dict(cached, busy=0.0)
    lib = _load_nvml(src)
    if lib is None:
        return dict(cached, busy=None) if cached is not None else None
    with _lock:
        wedged = _nvml_state.get("wedged_until")
    if wedged is not None and src.clock() < wedged:
        return dict(cached, busy=None) if cached is not None else None
    try:
        got = _bounded(lambda: lib.read(address), _NVML_CALL_TIMEOUT_S)
    except Exception as e:
        if isinstance(e, TimeoutError):
            with _lock:
                _nvml_state["wedged_until"] = src.clock() + _NVML_RETRY_S
        _note_once(("nvml-read", address, type(e).__name__),
                   "linux GPU stats: NVML read of %s failed (%s: %s)", address,
                   type(e).__name__, e)
        return dict(cached, busy=None) if cached is not None else None
    if got is None:
        _note_once(("nvml-none", address),
                   "linux GPU stats: NVML has no answer for %s", address)
        return dict(cached, busy=None) if cached is not None else None
    with _lock:
        _nvml_cache[address] = dict(got)
    return got


# --- what the callers use -----------------------------------------------------

def unique_bus_cards(cards: list) -> dict:
    """``{bus number: Card}`` for the cards whose PCI bus number no other card
    shares. torch and nvidia-smi name a card by its bus number only, so a card
    whose number is shared cannot be paired with their entry."""
    count: dict = {}
    for c in cards:
        count[c.bus] = count.get(c.bus, 0) + 1
    return {c.bus: c for c in cards if count[c.bus] == 1}


NUMBERING = "driver"


def gpu_entries(cards: list) -> list:
    """The cards that have a VRAM total as ``discover.list_gpus`` entries:
    ``index`` (position: cards that are not integrated first, each group by total
    memory, largest first, then PCI address),
    ``name``, ``total``, ``free``, ``pci_bus_id``. The index is this module's own
    numbering: ``numbering`` is ``"driver"``, never a torch or runtime device
    number."""
    have = sorted((c for c in cards if c.total),
                  key=lambda c: (c.integrated is True, -c.total, c.address))
    out = []
    for pos, c in enumerate(have):
        entry = {"index": pos, "name": c.name, "total": int(c.total),
                 "source": ENTRY_SOURCE, "numbering": NUMBERING, "pci_bus_id": c.bus}
        if c.used is not None:
            entry["free"] = max(0, int(c.total) - int(c.used))
            entry["free_scope"] = "device"
        if c.integrated is not None:
            entry["integrated"] = c.integrated
        out.append(entry)
    return out


def card_loads(cards: list) -> dict:
    """``{bus number: busy percent}`` for the cards with a unique bus number that
    report a load."""
    return {bus: c.busy for bus, c in unique_bus_cards(cards).items() if c.busy is not None}


def whole_machine_load(cards: list, *, inside: bool = True) -> Optional[float]:
    """The load of the busiest card that reports one, or None. With *inside* False only
    the cards that are proven not to be inside the processor count."""
    loads = [c.busy for c in cards if c.busy is not None and (inside or c.integrated is False)]
    return max(loads) if loads else None
