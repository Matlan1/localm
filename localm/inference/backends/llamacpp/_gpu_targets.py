# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the provisioned ROCm runtime carries GPU kernels for the card.

A ggml-hip library holds device code only for the GPU targets (``gfx1030``,
``gfx1201``) it was built for. Run on a card outside that set, the first kernel
launch fails with "device kernel image is invalid" and ggml aborts the worker.
The abort leaves no message of its own in the parent, so a dead worker is
checked here against the files on disk: the architecture names the HIP runtime
reports for the installed cards against the names present in the ggml-hip
library.

:func:`unsupported_gpu_detail` is the entry point of the runners, which append
its sentence to every native-fault report, so every surface (coder CLI, coder
GUI, chat, server) shows the same words. ``localm doctor`` asks
:func:`cards_and_kernels` before anything fails.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from localm.debuglog import logger
from localm.setup_llama.card_family import runtime_kernel_targets

# The command that replaces the installed runtime with the build for the card.
SETUP_COMMAND = (
    "localm setup-llama --backend amd-rocm --force" if sys.platform == "win32"
    else "localm setup-llama --backend hip --force")

def _card_archs(binary_dir: Path) -> list[str]:
    """The architecture names of the GPUs the runtime's HIP library reports;
    empty when there is no HIP runtime library to ask (none beside the ggml-hip
    library or in its HIP libraries folder). Raises
    :class:`localm.setup_llama.HipLibrariesError` when it could not be asked."""
    from localm.inference.backends.llamacpp._loader import hip_library_dirs
    from localm.setup_llama import hip_gpu_archs
    from localm.setup_llama._hip_probe import runtime_in
    for folder in [Path(binary_dir), *hip_library_dirs(binary_dir)]:
        if runtime_in(folder) is not None:
            return hip_gpu_archs(folder)
    return []


def used_cards(cards: list[str]) -> list[str]:
    """The cards of *cards* (architecture names) llama.cpp loads models on:
    every card that is not an integrated GPU (``hwdetect.AMD_INTEGRATED_ARCHS``),
    or every card when all are integrated."""
    from localm.hwdetect import AMD_INTEGRATED_ARCHS
    return [a for a in cards if a not in AMD_INTEGRATED_ARCHS] or list(cards)


def cards_and_kernels(binary_dir: Path) -> Optional[tuple[list[str], set[str]]]:
    """``(cards, targets)``: the architecture names of this machine's GPUs as the
    runtime's HIP library reports them (empty when there is none to ask), and the
    targets the ggml-hip library in *binary_dir* has kernels for. None when
    *binary_dir* holds no readable ggml-hip library. Raises
    :class:`localm.setup_llama.HipLibrariesError` when the GPUs could not be read."""
    have = runtime_kernel_targets(binary_dir)
    if not have:
        return None
    return _card_archs(binary_dir), have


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
        found = cards_and_kernels(binary_dir)
        if found is None:
            return ""
        cards, have = found
        missing = [a for a in used_cards(cards) if a not in have]
    except Exception as e:  # noqa: BLE001 - a diagnostic must never replace the crash report
        logger.warning("gpu targets: the runtime check failed (%s: %s)",
                       type(e).__name__, e)
        return ""
    if not missing:
        return ""
    return (f" Your GPU ({', '.join(missing)}) is not supported by the installed "
            f"runtime, which only has kernels for {', '.join(sorted(have))}. "
            f"Install the runtime for your card with: {SETUP_COMMAND}.")
