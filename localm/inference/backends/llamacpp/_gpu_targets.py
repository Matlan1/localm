# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the provisioned ROCm runtime carries GPU kernels for the card.

A ggml-hip library holds device code only for the GPU targets (``gfx1030``,
``gfx1201``) it was built for. Run on a card outside that set, the first kernel
launch fails with "device kernel image is invalid" and ggml aborts the worker.
The abort leaves no message of its own in the parent, so a dead worker is
checked here against the files on disk: the architecture names the HIP runtime
reports for the installed cards against the names present in the ggml-hip
library.

:func:`unsupported_gpu_detail` is the one entry point; the runners append its
sentence to every native-fault report, so every surface (coder CLI, coder GUI,
chat, server) shows the same words.
"""

from __future__ import annotations

import mmap
import re
import sys
from pathlib import Path
from typing import Optional

from localm.debuglog import logger

# The command that replaces the installed runtime with the build for the card.
SETUP_COMMAND = (
    "localm setup-llama --backend amd-rocm --force" if sys.platform == "win32"
    else "localm setup-llama --backend hip --force")

_TARGET_RE = re.compile(rb"gfx[0-9a-f]{3,4}")
_HIP_LIBRARIES = ("ggml-hip.dll", "libggml-hip.so")


def runtime_kernel_targets(binary_dir: Path) -> Optional[set[str]]:
    """The GPU architecture names the ggml-hip library in *binary_dir* carries
    device code for, or None when the folder holds no ggml-hip library or it
    cannot be read."""
    for name in _HIP_LIBRARIES:
        lib = Path(binary_dir) / name
        try:
            if not lib.is_file():
                continue
            with open(lib, "rb") as fh, mmap.mmap(
                    fh.fileno(), 0, access=mmap.ACCESS_READ) as view:
                return {m.decode("ascii") for m in _TARGET_RE.findall(view)}
        except (OSError, ValueError) as e:
            logger.warning("gpu targets: could not read %s: %s", lib, e)
            return None
    return None


def _card_archs(binary_dir: Path) -> list[str]:
    """The architecture names of the GPUs the runtime's HIP library reports;
    empty when it cannot be asked (no HIP runtime library beside the ggml-hip
    library or in its HIP libraries folder)."""
    from localm.inference.backends.llamacpp._loader import hip_library_dirs
    from localm.setup_llama import HipLibrariesError, hip_gpu_archs
    from localm.setup_llama._hip_probe import runtime_in
    for folder in [Path(binary_dir), *hip_library_dirs(binary_dir)]:
        if runtime_in(folder) is None:
            continue
        try:
            return hip_gpu_archs(folder)
        except HipLibrariesError as e:
            logger.warning("gpu targets: the GPU check failed: %s", e)
            return []
    return []


def unsupported_gpu_detail(binary_dir: Optional[Path] = None) -> str:
    """A sentence naming the card whose gfx target the installed runtime has no
    kernels for, and the command that fixes it; "" when every card the HIP
    runtime reports is covered or the question cannot be answered. Starts with
    a space so it can be appended to a crash report."""
    try:
        if binary_dir is None:
            from localm.inference.backends.llamacpp._loader import runtime_binary_dir
            binary_dir = runtime_binary_dir()
        if binary_dir is None:
            return ""
        have = runtime_kernel_targets(binary_dir)
        if not have:
            return ""
        missing = [a for a in _card_archs(binary_dir) if a not in have]
    except Exception as e:  # noqa: BLE001 - a diagnostic must never replace the crash report
        logger.warning("gpu targets: the runtime check failed (%s: %s)",
                       type(e).__name__, e)
        return ""
    if not missing:
        return ""
    return (f" Your GPU ({', '.join(missing)}) is not supported by the installed "
            f"runtime, which only has kernels for {', '.join(sorted(have))}. "
            f"Install the runtime for your card with: {SETUP_COMMAND}.")
