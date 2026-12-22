# SPDX-License-Identifier: AGPL-3.0-or-later
"""How much of each card every process holds, and the Vulkan readings on Windows
corrected with it.

A Vulkan driver on Windows answers a card's free memory as the asking process's
own budget less its own allocations. :func:`count_every_process` lowers such a
reading to what Windows' adapter memory counters leave of the card."""

from __future__ import annotations

import re
import sys
from typing import Optional

# A device whose runtime total is more than this many times its adapter's
# dedicated memory computes in memory it shares with the system.
SHARED_MEMORY_RATIO = 2

# ``{adapter LUID: (bus, device, function)}`` as last listed, and the LUIDs the
# counters named at that listing.
_addresses: dict = {}
_listed: frozenset = frozenset()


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


def used_by_every_process(devices: dict) -> dict:
    """``{key: bytes}`` of the memory every process holds on each card of
    *devices* (``{key: (PCI id, runtime total)}``), from Windows' adapter memory
    counters of the adapter at that PCI address: its dedicated usage, plus its
    shared usage for a card that computes in shared memory
    (:data:`SHARED_MEMORY_RATIO`). A card with no such adapter or counter, or
    whose adapter's dedicated memory cannot be read, is left out. {} off Windows
    or when the counters cannot be read."""
    global _addresses, _listed
    from localm import gpu_usage
    rows = gpu_usage.adapter_memory_usage()
    if not rows:
        return {}
    if any(r.get("luid") not in _listed for r in rows):
        _addresses = adapter_pci_addresses()
        _listed = frozenset(r.get("luid") for r in rows) if _addresses else frozenset()
    dedicated = None
    used: dict = {}
    for key, (device_id, total) in devices.items():
        address = pci_address(device_id)
        mine = [r for r in rows
                if address is not None and _addresses.get(r.get("luid")) == address]
        if not mine:
            continue
        if dedicated is None:
            dedicated = _dedicated_by_adapter()
        if any(r.get("luid") not in dedicated for r in mine):
            continue
        shared = total > SHARED_MEMORY_RATIO * sum(dedicated[r.get("luid")] for r in mine)
        used[key] = sum(int(r.get("dedicated", 0))
                        + (int(r.get("shared", 0)) if shared else 0) for r in mine)
    return used


def is_vulkan(device: dict) -> bool:
    """Whether the runtime device entry *device* is ggml-vulkan's."""
    return str(device.get("name") or "").startswith("Vulkan")


def count_every_process(devices: list) -> list:
    """*devices* (``_loader.native_device_inventory`` entries) with, on Windows,
    each Vulkan device's ``free`` no more than its ``total`` less what every
    process holds on it (at least 1 byte, so a full card stays a measured one),
    and ``counted`` True; ``counted`` is False, and
    ``free`` the runtime's own figure, when that usage cannot be read. Every
    other entry, and every platform but Windows, is returned unchanged. Never
    raises."""
    if sys.platform != "win32":
        return devices
    wanted = {i: (str(d.get("device_id") or ""), int(d.get("total") or 0))
              for i, d in enumerate(devices) if is_vulkan(d) and d.get("total")}
    if not wanted:
        return devices
    try:
        used = used_by_every_process(wanted)
    except Exception:
        used = {}
    out = [dict(d) for d in devices]
    for i, (_device_id, total) in wanted.items():
        out[i]["counted"] = i in used
        if i in used:
            out[i]["free"] = max(1, min(int(out[i].get("free") or 0), total - used[i]))
    return out
