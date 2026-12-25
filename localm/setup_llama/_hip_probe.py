# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prints the architecture name (``gfx1030``) of every GPU the HIP runtime in a
folder reports and whether it is an integrated GPU, one GPU per line:
``gfx1201 0``, ``gfx1036 1``, or ``gfx1036 ?`` when the runtime does not answer
the integrated question. Run in a child interpreter by
:func:`localm.setup_llama.hip_libraries.hip_gpus`:

    python -I _hip_probe.py <folder holding amdhip64_*.dll or libamdhip64.so*>
    python -I _hip_probe.py --driver      (the display driver's runtime, Windows)
    python -I _hip_probe.py --cards <folder>...   (the first folder with a runtime)
        prints ``<device number> <PCI bus, hex> <integrated> <architecture> <card name>``

Exit 0 with the names (none when the runtime finds no GPU), 2 when the runtime
does not load or the device count fails, with the reason on stderr. Imports
nothing of localm, so it runs with ``-I``.
"""

from __future__ import annotations

import ctypes
import os
import re
import sys
from pathlib import Path
from typing import Optional

# hipGetDeviceProperties writes a hipDeviceProp_t, whose first field is the
# 256-byte marketing name and which carries gcnArchName ("gfx1030", optionally
# with feature flags such as "gfx90a:sramecc+:xnack-") further in. The buffer is
# larger than any revision of the struct.
_PROPS_BYTES = 16384
_NAME_BYTES = 256
_ARCH_RE = re.compile(rb"(gfx[0-9a-f]+)(?=[:\x00])")

# hipErrorNoDevice: the runtime loaded and found no GPU.
_HIP_ERROR_NO_DEVICE = 100

# hipDeviceAttributeIntegrated in hipDeviceAttribute_t (hip_runtime_api.h).
_ATTR_INTEGRATED = 16


def arch_from_properties(props: bytes) -> Optional[str]:
    """The architecture name in the hipDeviceProp_t bytes *props*: the first
    ``gfx<hex>`` string after the name field, without feature flags. None when
    there is none."""
    m = _ARCH_RE.search(props, _NAME_BYTES)
    return m.group(1).decode("ascii") if m else None


def integrated_flag(hip, device: int) -> str:
    """"1" when the HIP runtime *hip* reports GPU *device* as integrated, "0"
    when it reports it as discrete, "?" when the runtime has no
    ``hipDeviceGetAttribute`` or it returns an error or a value other than 0
    or 1."""
    get = getattr(hip, "hipDeviceGetAttribute", None)
    if get is None:
        return "?"
    value = ctypes.c_int(-1)
    rc = get(ctypes.byref(value), ctypes.c_int(_ATTR_INTEGRATED), ctypes.c_int(device))
    if rc != 0 or value.value not in (0, 1):
        return "?"
    return str(value.value)


def pci_bus(hip, device: int) -> str:
    """The PCI bus number of GPU *device* in hex ("03"), "?" when *hip* does not say."""
    get = getattr(hip, "hipDeviceGetPCIBusId", None)
    address = ctypes.create_string_buffer(64)    # "0000:03:00.0"
    if get is None or get(address, ctypes.c_int(64), ctypes.c_int(device)) != 0:
        return "?"
    return address.value.decode("ascii").split(":")[1]


def runtime_in(folder: Path) -> Optional[Path]:
    """The HIP runtime library in *folder*: the highest-numbered
    ``amdhip64_*.dll`` (Windows) or ``libamdhip64.so*`` (Linux), None when
    there is none."""
    found = sorted(folder.glob("amdhip64_*.dll")) or sorted(folder.glob("libamdhip64.so*"))
    return found[-1] if found else None


#: The HIP runtime library names the AMD display driver installs on the
#: system library path, newest first. ``--driver`` loads the first that loads.
DRIVER_RUNTIMES = ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll")


def _load_driver_runtime():
    """The AMD display driver's own HIP runtime, loaded by name from the system
    library path, or None with the reason on stderr when none loads."""
    errors = []
    for name in DRIVER_RUNTIMES:
        try:
            return ctypes.CDLL(name)
        except OSError as e:
            errors.append(f"{name}: {e}")
    sys.stderr.write("no HIP runtime of the display driver loaded (" + "; ".join(errors) + ")")
    return None


def main(argv: list) -> int:
    cards = argv[1] == "--cards"
    if argv[1] == "--driver":
        hip = _load_driver_runtime()
        if hip is None:
            return 2
    else:
        folder = next((Path(d) for d in argv[1 + cards:] if runtime_in(Path(d))), Path(argv[-1]))
        runtime = runtime_in(folder)
        if runtime is None:
            sys.stderr.write(f"no HIP runtime library in {folder}")
            return 2
        try:
            add_dll_directory = getattr(os, "add_dll_directory", None)
            if add_dll_directory is not None:
                add_dll_directory(str(folder))
            hip = ctypes.CDLL(str(runtime))
        except OSError as e:
            sys.stderr.write(f"{runtime.name} did not load: {e}")
            return 2
    count = ctypes.c_int(0)
    rc = hip.hipGetDeviceCount(ctypes.byref(count))
    if rc == _HIP_ERROR_NO_DEVICE:
        return 0
    if rc != 0:
        sys.stderr.write(f"hipGetDeviceCount returned error {rc}")
        return 2
    get = getattr(hip, "hipGetDevicePropertiesR0600", None) or hip.hipGetDeviceProperties
    for i in range(count.value):
        props = ctypes.create_string_buffer(_PROPS_BYTES)
        rc = get(props, ctypes.c_int(i))
        arch = arch_from_properties(props.raw) if rc == 0 else None
        if cards:
            name = props.raw[:_NAME_BYTES].split(b"\0")[0].decode("ascii", "ignore")
            sys.stdout.write(f"{i} {pci_bus(hip, i)} {integrated_flag(hip, i)} {arch or '?'} {name}\n")
            continue
        if arch is None:
            sys.stderr.write(f"device {i}: no architecture name (error {rc})\n")
            continue
        sys.stdout.write(f"{arch} {integrated_flag(hip, i)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
