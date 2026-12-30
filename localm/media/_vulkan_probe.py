# SPDX-License-Identifier: AGPL-3.0-or-later
"""List the Vulkan devices of this computer, in a process of its own.

Run as a script. Prints one line of JSON: ``[{"number", "name", "kind", "driver", "bus", "domain", "device", "luid"},
...]`` in the order ``vkEnumeratePhysicalDevices`` gives, the one ``GGML_VK_VISIBLE_DEVICES``
counts in. ``kind`` is the VkPhysicalDeviceType, ``driver`` the VkDriverId; ``bus``, ``domain`` and
``device`` are the numbers of its PCI address and ``luid`` is the Windows adapter LUID (16 hexadecimal
digits, high part first), null when the driver does not give them. Creates no logical device. Exits 1 with the reason on
stderr when Vulkan does not answer. Uses the standard library only."""

import ctypes
import json
import sys

_INSTANCE, _PROPERTIES2, _ID, _DRIVER, _PCI = 1, 1000059001, 1000071004, 1000196000, 1000212000
_VULKAN_1_2 = (1 << 22) | (2 << 12)


class _Head(ctypes.Structure):
    _fields_ = [("type", ctypes.c_uint32), ("next", ctypes.c_void_p)]


class _AppInfo(ctypes.Structure):
    _fields_ = [("head", _Head), ("app", ctypes.c_char_p), ("app_version", ctypes.c_uint32),
                ("engine", ctypes.c_char_p), ("engine_version", ctypes.c_uint32), ("api", ctypes.c_uint32)]


class _InstanceInfo(ctypes.Structure):
    _fields_ = [("head", _Head), ("flags", ctypes.c_uint32), ("app", ctypes.POINTER(_AppInfo)),
                ("layer_count", ctypes.c_uint32), ("layers", ctypes.c_void_p),
                ("extension_count", ctypes.c_uint32), ("extensions", ctypes.c_void_p)]


class _Ids(ctypes.Structure):
    _fields_ = [("head", _Head), ("device_uuid", ctypes.c_ubyte * 16), ("driver_uuid", ctypes.c_ubyte * 16),
                ("luid", ctypes.c_ubyte * 8), ("node_mask", ctypes.c_uint32), ("luid_valid", ctypes.c_uint32)]


class _Driver(ctypes.Structure):
    _fields_ = [("head", _Head), ("id", ctypes.c_uint32), ("name", ctypes.c_char * 256),
                ("info", ctypes.c_char * 256), ("conformance", ctypes.c_ubyte * 4)]


class _Pci(ctypes.Structure):
    _fields_ = [("head", _Head), ("domain", ctypes.c_uint32), ("bus", ctypes.c_uint32),
                ("device", ctypes.c_uint32), ("function", ctypes.c_uint32)]


class _Properties2(ctypes.Structure):
    # The start of VkPhysicalDeviceProperties, then room for the rest of it.
    _fields_ = [("head", _Head), ("api", ctypes.c_uint32), ("driver_version", ctypes.c_uint32),
                ("vendor", ctypes.c_uint32), ("device", ctypes.c_uint32), ("kind", ctypes.c_uint32),
                ("name", ctypes.c_char * 256), ("rest", ctypes.c_ubyte * 1024)]


class _Extension(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * 256), ("version", ctypes.c_uint32)]


def _ask(rc: int, what: str) -> None:
    if rc != 0:
        raise OSError(f"{what} returned {rc}")


def _has_pci(lib, device) -> bool:
    count = ctypes.c_uint32()
    ask = lib.vkEnumerateDeviceExtensionProperties
    _ask(ask(device, None, ctypes.byref(count), None), "vkEnumerateDeviceExtensionProperties")
    found = (_Extension * count.value)()
    _ask(ask(device, None, ctypes.byref(count), found), "vkEnumerateDeviceExtensionProperties")
    return any(e.name == b"VK_EXT_pci_bus_info" for e in found)


def devices() -> list:
    lib = (ctypes.WinDLL("vulkan-1.dll") if sys.platform == "win32"     # type: ignore[attr-defined]
           else ctypes.CDLL("libvulkan.so.1"))
    app = _AppInfo(_Head(0, None), b"localm", 0, None, 0, _VULKAN_1_2)
    info = _InstanceInfo(_Head(_INSTANCE, None), 0, ctypes.pointer(app), 0, None, 0, None)
    instance = ctypes.c_void_p()
    _ask(lib.vkCreateInstance(ctypes.byref(info), None, ctypes.byref(instance)), "vkCreateInstance")
    try:
        count = ctypes.c_uint32()
        _ask(lib.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None), "vkEnumeratePhysicalDevices")
        found = (ctypes.c_void_p * count.value)()
        _ask(lib.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), found), "vkEnumeratePhysicalDevices")
        read = lib.vkGetPhysicalDeviceProperties2
        read.restype = None
        out = []
        for number, handle in enumerate(found[:count.value]):
            device = ctypes.c_void_p(handle)
            pci = _Pci(_Head(_PCI, None)) if _has_pci(lib, device) else None
            ids = _Ids(_Head(_ID, None if pci is None else ctypes.addressof(pci)))
            driver = _Driver(_Head(_DRIVER, ctypes.addressof(ids)))
            props = _Properties2(_Head(_PROPERTIES2, ctypes.addressof(driver)))
            read(device, ctypes.byref(props))
            out.append({"number": number, "name": props.name.decode("utf-8", "replace"), "kind": props.kind,
                        "driver": driver.id, "bus": None if pci is None else pci.bus,
                        "domain": None if pci is None else pci.domain,
                        "device": None if pci is None else pci.device,
                        "luid": bytes(ids.luid)[::-1].hex() if ids.luid_valid else None})
        return out
    finally:
        lib.vkDestroyInstance.restype = None
        lib.vkDestroyInstance(instance, None)


if __name__ == "__main__":
    try:
        found = devices()
    except (OSError, AttributeError) as e:
        sys.exit(f"{type(e).__name__}: {e}")
    print(json.dumps(found))
