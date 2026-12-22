# SPDX-License-Identifier: AGPL-3.0-or-later
"""How much of each card every process holds, and the Vulkan readings on Windows
corrected with it.

A Vulkan driver on Windows answers a card's free memory as the asking process's
own budget less its own allocations. :func:`count_every_process` lowers such a
reading to what Windows' adapter memory counters leave of the card."""

from __future__ import annotations

import ctypes
import os
import re
import sys
from typing import NamedTuple, Optional

# A device whose runtime total is more than this many times its adapter's
# dedicated memory computes in memory it shares with the system.
SHARED_MEMORY_RATIO = 2

# The machine's Vulkan devices as last listed, and the adapter LUIDs the
# counters named at that listing.
_devices: list = []
_listed: Optional[frozenset] = None

_VK_DEVICE_INTEGRATED = 1
_VK_DEVICE_DISCRETE = 2
_VK_STRUCT_INSTANCE_CREATE_INFO = 1
_VK_STRUCT_APPLICATION_INFO = 0
_VK_STRUCT_PROPERTIES_2 = 1000059001
_VK_STRUCT_ID_PROPERTIES = 1000071004


class VulkanDevice(NamedTuple):
    """One ``VkPhysicalDevice``: its name, its ``VkPhysicalDeviceType`` and the
    Windows adapter LUID as ``gpu_usage._luid_key`` writes it, None when the
    driver reports none."""
    name: str
    kind: int
    luid: Optional[str]


def pci_address(device_id: str) -> Optional[tuple[int, int, int]]:
    """``(bus, device, function)`` of the PCI id *device_id*
    (``[domain:]bus:device.function``, hexadecimal), or None."""
    parts = re.split(r"[:.]", device_id)
    if len(parts) < 3:
        return None
    try:
        bus, device, function = (int(p, 16) for p in parts[-3:])
    except ValueError:
        return None
    return bus, device, function


def adapter_pci_addresses() -> dict:
    """``{adapter LUID: (bus, device, function)}`` of the Windows graphics
    adapters that have a PCI address; {} when they cannot be listed."""
    from localm.media.sdcpp import gpureset
    try:
        adapters = gpureset.Host().adapters()
    except OSError:
        return {}
    return {a.luid: (a.bus, a.device, a.function) for a in adapters
            if a.luid and a.bus is not None}


def _dedicated_by_adapter() -> dict:
    """``{adapter LUID: dedicated video memory bytes}`` from DXGI; {} when it
    cannot be read."""
    from localm import gpu_usage
    try:
        rows = gpu_usage._dxgi_adapters(gpu_usage._DXGI_MEMORY_SEGMENT_GROUP_LOCAL, True)
    except OSError:
        return {}
    return {r[4]: int(r[2]) for r in rows}


class _App(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("name", ctypes.c_char_p), ("version", ctypes.c_uint32),
                ("engine", ctypes.c_char_p), ("engine_version", ctypes.c_uint32),
                ("api", ctypes.c_uint32)]

class _Create(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("flags", ctypes.c_uint32), ("app", ctypes.POINTER(_App)),
                ("layer_count", ctypes.c_uint32), ("layers", ctypes.c_void_p),
                ("extension_count", ctypes.c_uint32), ("extensions", ctypes.c_void_p)]

class _Id(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("device_uuid", ctypes.c_ubyte * 16), ("driver_uuid", ctypes.c_ubyte * 16),
                ("luid", ctypes.c_ubyte * 8), ("node_mask", ctypes.c_uint32),
                ("luid_valid", ctypes.c_uint32)]

class _Properties(ctypes.Structure):
    _fields_ = [("sType", ctypes.c_int), ("pNext", ctypes.c_void_p),
                ("api", ctypes.c_uint32), ("driver", ctypes.c_uint32),
                ("vendor", ctypes.c_uint32), ("device", ctypes.c_uint32),
                ("kind", ctypes.c_int), ("name", ctypes.c_char * 256),
                ("_rest", ctypes.c_ubyte * 2048)]


def _vulkan_physical_devices() -> list:
    """The :class:`VulkanDevice` entries of the Vulkan loader, in its own
    enumeration order; [] off Windows, without ``vulkan-1.dll`` or when a call
    fails."""
    if sys.platform != "win32":
        return []

    try:
        vk = ctypes.WinDLL("vulkan-1")
        create = vk.vkCreateInstance
        create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        destroy = vk.vkDestroyInstance
        destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        destroy.restype = None
        enumerate_devices = vk.vkEnumeratePhysicalDevices
        enumerate_devices.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        properties = vk.vkGetPhysicalDeviceProperties2
        properties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        properties.restype = None
        app = _App(_VK_STRUCT_APPLICATION_INFO, None, b"localm", 1, b"localm", 1,
                   (1 << 22) | (1 << 12))
        info = _Create(_VK_STRUCT_INSTANCE_CREATE_INFO, None, 0, ctypes.pointer(app),
                       0, None, 0, None)
        instance = ctypes.c_void_p()
        if create(ctypes.byref(info), None, ctypes.byref(instance)) != 0:
            return []
        try:
            count = ctypes.c_uint32(0)
            enumerate_devices(instance, ctypes.byref(count), None)
            handles = (ctypes.c_void_p * count.value)()
            if enumerate_devices(instance, ctypes.byref(count), handles) != 0:
                return []
            out = []
            for handle in handles[:count.value]:
                ident = _Id(_VK_STRUCT_ID_PROPERTIES)
                props = _Properties(_VK_STRUCT_PROPERTIES_2,
                                    ctypes.cast(ctypes.pointer(ident), ctypes.c_void_p))
                properties(handle, ctypes.byref(props))
                luid = None
                if ident.luid_valid:
                    low = int.from_bytes(bytes(ident.luid[:4]), "little")
                    high = int.from_bytes(bytes(ident.luid[4:]), "little")
                    luid = f"0x{high:08x}_0x{low:08x}"
                out.append(VulkanDevice(props.name.decode("utf-8", "replace"),
                                        props.kind, luid))
            return out
        finally:
            destroy(instance, None)
    except (OSError, AttributeError):
        return []


def adapter_of(devices: list, ordinal: int, description: str) -> Optional[str]:
    """The adapter LUID of the ggml Vulkan device that is number *ordinal*
    (from 0) among those named *description*, from *devices*
    (:func:`_vulkan_physical_devices`): the GPUs ggml-vulkan takes, being the
    ``GGML_VK_VISIBLE_DEVICES`` list when set, else every discrete and
    integrated device in enumeration order, one per adapter. None when there is
    no such device or its driver reports no LUID."""
    listed = os.environ.get("GGML_VK_VISIBLE_DEVICES")
    if listed is not None:
        picks = [int(p) for p in listed.replace(",", " ").split() if p.isdigit()]
        taken = [devices[p] for p in picks if p < len(devices)]
    else:
        taken, seen = [], set()
        for d in devices:
            if d.kind in (_VK_DEVICE_DISCRETE, _VK_DEVICE_INTEGRATED) and (
                    d.luid is None or d.luid not in seen):
                seen.add(d.luid)
                taken.append(d)
    named = [d.luid for d in taken if d.name == description]
    return named[ordinal] if ordinal < len(named) else None


def used_by_every_process(cards: dict) -> dict:
    """``{key: (adapter LUID, bytes)}``: the memory every process holds on each card of
    *cards* (``{key: (number among the devices of that description,
    description, runtime total)}``), from
    Windows' adapter memory counters of the card's adapter (:func:`adapter_of`):
    its dedicated usage, plus its shared usage for a card that computes in
    shared memory (:data:`SHARED_MEMORY_RATIO`). A card with no such adapter or
    counter, or whose adapter's dedicated memory cannot be read, is left out.
    {} off Windows or when the counters cannot be read."""
    global _devices, _listed
    from localm import gpu_usage
    rows = gpu_usage.adapter_memory_usage()
    if not rows:
        return {}
    counted = frozenset(r.get("luid") for r in rows)
    if counted != _listed:
        _devices, _listed = _vulkan_physical_devices(), counted
    found = {key: adapter_of(_devices, ordinal, description)
             for key, (ordinal, description, _total) in cards.items()}
    dedicated = None
    used: dict = {}
    for key, (_ordinal, _description, total) in cards.items():
        mine = [r for r in rows if found[key] is not None and r.get("luid") == found[key]]
        if not mine:
            continue
        if dedicated is None:
            dedicated = _dedicated_by_adapter()
        if found[key] not in dedicated:
            continue
        shared = total > SHARED_MEMORY_RATIO * dedicated[found[key]]
        used[key] = (found[key], sum(int(r.get("dedicated", 0))
                                     + (int(r.get("shared", 0)) if shared else 0)
                                     for r in mine))
    return used


def is_vulkan(device: dict) -> bool:
    """Whether the runtime device entry *device* is ggml-vulkan's."""
    return str(device.get("name") or "").startswith("Vulkan")


def count_every_process(devices: list) -> list:
    """*devices* (``_loader.native_device_inventory`` entries) with, on Windows,
    each Vulkan device's ``free`` no more than its ``total`` less what every
    process holds on it (at least 1 byte, so a full card stays a measured one),
    ``counted`` True and ``luid`` its adapter's LUID; ``counted`` is False, and ``free`` the runtime's own
    figure, when that usage cannot be read. Every other entry, and every
    platform but Windows, is returned unchanged. Never raises."""
    if sys.platform != "win32":
        return devices
    wanted, seen = {}, {}
    for i, d in enumerate(devices):
        if not is_vulkan(d):
            continue
        description = str(d.get("description") or "")
        ordinal = seen.get(description, 0)
        seen[description] = ordinal + 1
        if d.get("total"):
            wanted[i] = (ordinal, description, int(d["total"]))
    if not wanted:
        return devices
    try:
        used = used_by_every_process(wanted)
    except Exception:
        used = {}
    out = [dict(d) for d in devices]
    for i, (_ordinal, _description, total) in wanted.items():
        out[i]["counted"] = i in used
        if i in used:
            out[i]["luid"], held = used[i]
            out[i]["free"] = max(1, min(int(out[i].get("free") or 0), total - held))
    return out
