"""Enumerate CUDA/HIP devices via torch, in a CHILD process, and print JSON.

Run as ``python -m localm._torch_gpu_probe``. Prints ONE line of JSON to stdout:
a list of ``{"index", "name", "total", "free"}`` entries, ``[]`` when torch
reports no usable device. Nothing else ever goes to stdout, so the parent can
read exactly one line.

NOT DONE IN-PROCESS: ``import torch`` on Windows runs ``_load_dll_libraries``, a
loop of ``LoadLibraryExW`` calls. ``LoadLibrary`` holds the OS loader lock, and
creating a thread needs that same lock so ``DLL_THREAD_ATTACH`` can run for every
loaded module. So while any thread cold-imports torch, NO thread anywhere in that
process can be created, including the asyncio event loop's worker pool. No caller
timeout can bound a lock the OS holds on behalf of another thread; the loader lock
is per process, so the cold import runs in a child.

The parent keeps the in-process path when torch is ALREADY resident: that import
is a plain ``sys.modules`` cache hit, takes no loader lock, and enumerating there
avoids a process spawn. Only the cold case comes here.

Index space is preserved because the child inherits the parent's environment, so
``CUDA_VISIBLE_DEVICES`` and friends select and order devices identically.
``discover.list_gpus`` returns a TORCH index space by contract (see
``resolve_media_default_device``).
"""
from __future__ import annotations

import json
import sys
from typing import Optional


def integrated_flag(torch, index: int):
    """Whether torch reports device *index* as an integrated GPU (the driver's
    ``integrated`` device property), or ``None`` when it does not say."""
    try:
        value = torch.cuda.get_device_properties(index).is_integrated
    except Exception:
        return None
    return bool(value) if isinstance(value, int) else None


def pci_bus_flag(torch, index: int):
    """The PCI bus number torch reports for device *index* (the physical bus,
    the same quantity ADL reports), or ``None`` when it does not say."""
    try:
        value = torch.cuda.get_device_properties(index).pci_bus_id
    except Exception:
        return None
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def unopened(torch) -> Optional[list]:
    """The entries of a CUDA build of *torch* from ``nvidia_look.cards``, which opens no card; None on
    another build, or when that does not answer for every device torch counts."""
    if not getattr(getattr(torch, "version", None), "cuda", None):
        return None
    from localm import nvidia_look
    found = nvidia_look.cards()
    if found is None or len(found) != torch.cuda.device_count():
        return None
    return [{k: c[k] for k in ("index", "name", "total", "free", "integrated", "pci_bus_id")} for c in found]


def _enumerate() -> list:
    """torch's CUDA/HIP device list, or [] when torch cannot answer.

    Mirrors the in-process branch of ``discover._list_gpus_probe`` field for
    field, so a caller cannot tell which path produced a reading. An entry
    carries ``integrated`` only when torch reports it (:func:`integrated_flag`)
    and ``pci_bus_id`` only when torch reports it (:func:`pci_bus_flag`)."""
    import torch
    if not torch.cuda.is_available():
        return []
    found = unopened(torch)
    if found is not None:
        return found
    out = []
    for i in range(torch.cuda.device_count()):
        try:
            free, total = torch.cuda.mem_get_info(i)
        except Exception:
            continue   # one device failing to report never hides the rest
        try:
            name = torch.cuda.get_device_name(i)
        except Exception:
            name = f"GPU {i}"
        entry = {"index": i, "name": name, "total": int(total), "free": int(free)}
        integrated = integrated_flag(torch, i)
        if integrated is not None:
            entry["integrated"] = integrated
        bus = pci_bus_flag(torch, i)
        if bus is not None:
            entry["pci_bus_id"] = bus
        out.append(entry)
    return out


def main() -> int:
    """Print the device list as one JSON line. Exit 0 with ``[]`` when torch
    is not installed or sees no device; exit 1 with ``[]`` when torch failed.
    A failure, torch not installed included, is described on stderr."""
    from localm import comgr_temp
    comgr_temp.register()
    try:
        devices = _enumerate()
    except BaseException as e:
        # BaseException, not Exception: a torch import can fault hard enough to
        # raise something outside the Exception tree, and a child that dies
        # without printing is indistinguishable to the parent from a hang. The
        # cause goes to stderr for the parent's debug log.
        print(f"torch GPU probe failed: {type(e).__name__}: {e}", file=sys.stderr)
        print("[]", flush=True)
        return 0 if isinstance(e, ModuleNotFoundError) and e.name == "torch" else 1
    print(json.dumps(devices), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
