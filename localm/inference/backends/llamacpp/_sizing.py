# SPDX-License-Identifier: AGPL-3.0-or-later
"""VRAM measurement and load-sizing logic shared by ``GgufBackend`` (the
parent-facing proxy) and ``GgufWorker`` (the child process that owns the real
native model).

- ``GgufBackend`` uses the whole mixin: preflight VRAM checks and
  GPU-layer/context-size sizing all happen BEFORE a model process is spawned.
- ``GgufWorker`` uses only ``_check_context_fit`` (and its transitive
  dependencies), as the ``vram_check`` callback
  ``LlamaCpp._prefill_fresh_context`` calls during a mid-generation context
  grow. It runs wherever the loaded model itself lives.

None of these methods call ``llama_model_load_from_file``/
``llama_init_from_model``/``llama_decode``; they only call
``torch.cuda.mem_get_info`` or the subprocess-isolated
``loader.gpu_memory_isolated()`` (see ``_loader.py``).

Every entry into torch from here is both latch-guarded and deadline-bounded;
see ``_free_total_vram_bytes``.
"""

from __future__ import annotations

import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple, Optional

from localm.console import console
from localm.inference.backends.base import NotEnoughMemoryError
from localm.vram import VRAM_OVERHEAD_BYTES

from . import _vulkan_copy


def embedder_ctx_reservation_bytes() -> int:
    """VRAM to hold back from the auto-sized context budget for the CONFIGURED
    embedding model, so the chat model's window does not claim the room the
    embedder will need when it loads later (first memory/RAG use).

    Returns the embedder's expected footprint (file size + 20% KV/compute
    slop), or 0 when the embedder is ALREADY loaded (the free reading already
    pays for it), no embedding model resolves, or anything fails. Never
    raises; a failure is surfaced at debug.
    """
    try:
        from localm.inference import embedder as _emb
        if _emb.loaded_path() is not None:
            return 0
        path = _emb.resolve_embedding_model_path(allow_download=False)
        if not path:
            return 0
        return int(Path(path).stat().st_size * 1.2)
    except Exception as e:
        from localm.debuglog import logger as _dbg
        _dbg.debug("embedder ctx reservation unavailable (%s); reserving "
                   "nothing", type(e).__name__)
        return 0


# Free system RAM an auto full-offload load must have beyond its host-resident
# weights for them to be read into memory instead of memory-mapped.
HOST_RAM_HEADROOM_BYTES = 2 * 1024 ** 3

# Free system RAM a growing context, and a host copy of KV state, leave beyond
# what they take.
CTX_RAM_MARGIN_BYTES = 256 * 1024 ** 2

# Free VRAM a growing context leaves on Linux for what llama.cpp takes itself
# while it decodes, which no figure of it names: kernels and compute graphs, and a
# scratch buffer of 36/32 bytes per value of the widest batch (2048 tokens times
# the experts used per token times the embedding width). It does not grow with the
# context. An allocation of these that fails ends the process.
ENGINE_DECODE_BYTES = 192 * 1024 ** 2

# Compute buffer bytes released below their reserved size from which the growth
# check logs a WARNING; below it the log line is DEBUG.
COMPUTE_RELEASED_WARN_BYTES = 64 * 1024 ** 2

# Bytes per vocabulary entry per batch row of the MTP draft context: its
# logits (4) and the buffers of its backend draft sampler (8).
MTP_DRAFT_BYTES_PER_VOCAB_ROW = 12

# Bytes per attention head, batch row and context token of the MTP draft
# context's attention scores.
MTP_DRAFT_SCORE_BYTES = 4

# VRAM the MTP draft context takes beyond its KV cache and per-row buffers.
MTP_DRAFT_COMPUTE_MARGIN_BYTES = 384 * 1024 * 1024
# Compute buffer beside the logits of one micro batch, in the estimate used when
# the runtime's reading fails.
COMPUTE_GRAPH_BYTES = 256 * 1024 * 1024

# How far the bytes the video memory guard refused may differ from the MoE expert
# cache for the refused buffer to be that cache.
_REFUSED_CACHE_SLACK_BYTES = 64 * 1024 * 1024


def _sysstats():
    """The ``localm.sysstats`` module."""
    from localm import sysstats
    return sysstats


def _discover_module():
    """The ``localm.discover`` module."""
    from localm import discover
    return discover


def ram_reading() -> tuple[Optional[int], Optional[int]]:
    """``(total, available)`` system RAM bytes (``sysstats.system_ram``), each
    None when it cannot be read."""
    return _sysstats().system_ram()


def commit_charge_reading() -> tuple[Optional[int], Optional[int]]:
    """``(charge, limit)`` bytes (``sysstats.commit_charge``): the commit
    charge and the commit limit without page files, each None when it cannot
    be read."""
    return _sysstats().commit_charge()


def commit_reading() -> Optional[int]:
    """Bytes the machine can still commit (``sysstats.commit_available``): on
    Windows the commit limit less the commit charge, on Linux ``MemAvailable``
    plus free swap. None on macOS and other platforms (swap grows on demand, no
    fixed limit) and when it cannot be read."""
    if sys.platform != "win32" and not sys.platform.startswith("linux"):
        return None
    return _sysstats().commit_available()


def oom_kill_reading() -> Optional[int]:
    """How many processes the kernel's out-of-memory killer has killed in this
    process's cgroup (``sysstats.oom_kill_count``); None off Linux and when it
    cannot be read."""
    return _sysstats().oom_kill_count()


def loaded_runtime_build() -> Optional[str]:
    """The build recorded in the marker of the directory the llama library loads
    from (``LLAMA_CPP_LIB``, the ``binary_dir`` setting or the provisioned
    runtime), or None when that directory has none. Never loads the library."""
    from localm.inference.backends.llamacpp import _loader
    from localm import setup_llama
    target = _loader.runtime_binary_dir()
    return setup_llama._provisioned_build(target) if target else None


_unchecked_builds_noted: set = set()


def _note_unchecked_runtime_build() -> None:
    """Log once per build, at INFO, that the loaded runtime's build is not one
    whose lazy-tensor rule was read, so a model's on-demand table is counted as
    weights a plain load reads into memory."""
    build = loaded_runtime_build() or "unrecorded"
    if build in _unchecked_builds_noted:
        return
    _unchecked_builds_noted.add(build)
    from localm.debuglog import logger as _dbg
    _dbg.info("mmap: the runtime build %s is not one whose on-demand tensor rule was checked, "
              "so the model's on-demand table is counted as weights read into memory", build)


def runtime_maps_lazy_tensors(build: Optional[str] = None) -> bool:
    """True when the runtime's build (*build*, default
    :func:`loaded_runtime_build`) is one of
    :data:`localm.model_manager.gguf.LAZY_CHECKED_BUILDS`, the builds whose
    lazy rule and architecture list are known. False for any other build, one
    with no recorded build and a self-built runtime."""
    from localm.model_manager.gguf import LAZY_CHECKED_BUILDS
    if build is None:
        build = loaded_runtime_build()
    return isinstance(build, str) and build.strip() in LAZY_CHECKED_BUILDS



# The settings behind the command-line options of the VRAM advice, as the GUI
# names them.
_GUI_PLACES_NOTE = (
    "In the app these are in Settings > Model: 'Context window (initial)' (-c), "
    "'GPU layers (next load)' (-g), 'MoE expert layers on CPU' (n_cpu_moe), "
    "'Auto-size GPU layers from VRAM' and 'Auto-size context from VRAM'.")

class MmapDecision(NamedTuple):
    """How a load memory-maps the model file (:func:`decide_use_mmap`).

    ``use_mmap`` is True to force mmap, False to force it off, None to keep the
    runtime's own default (mmap on every device that supports it). ``reason``
    is one of ``"user_on"``, ``"user_off"``, ``"partial_offload"``,
    ``"no_gpu"``, ``"cpu_exceeds_ram"``, ``"fits_ram"``, ``"fits_commit"``,
    ``"exceeds_ram"``, ``"ram_unknown"`` or ``"host_unknown"``. ``host_bytes`` is the weight bytes the load keeps in
    system RAM and ``ram_total``/``ram_available`` the RAM reading, each None
    when not known or not needed. ``cpu_read_bytes`` is the part of
    ``host_bytes`` the CPU reads while generating (without the row-lookup
    embedding tables, of which a token reads one row), None when not counted
    separately. ``commit_available`` is the commit room the decision read
    (:func:`commit_reading`), None when it read none. ``plain_bytes`` is the part
    of ``host_bytes`` a load that reads the model into memory really allocates
    (``host_bytes`` less the tensors the runtime keeps file-mapped whatever the
    load mode, :func:`localm.model_manager.gguf.gguf_lazy_mapped_bytes`); None
    when the decision did not count it, in which case ``host_bytes`` is the
    figure."""
    use_mmap: Optional[bool]
    reason: str
    host_bytes: Optional[int] = None
    ram_total: Optional[int] = None
    ram_available: Optional[int] = None
    cpu_read_bytes: Optional[int] = None
    commit_available: Optional[int] = None
    plain_bytes: Optional[int] = None


def decide_use_mmap(setting, full_offload: bool, host_bytes: Optional[int],
                    ram_total: Optional[int], ram_available: Optional[int],
                    cpu_read_bytes: Optional[int] = None,
                    commit_available: Optional[int] = None,
                    plain_bytes: Optional[int] = None) -> MmapDecision:
    """The mmap mode for one load.

    *setting* is the configured ``use_mmap``: ``"on"`` or ``"off"`` (any case)
    forces that mode; anything else is ``auto``. Under auto:

    - a load that does not put every layer on the GPU (*full_offload* False)
      keeps the runtime default, with reason ``cpu_exceeds_ram`` when
      *cpu_read_bytes* (*host_bytes* when None) plus
      :data:`HOST_RAM_HEADROOM_BYTES` exceeds *ram_available* and
      ``partial_offload`` otherwise;
    - a full-offload load reads its host-resident weights into memory (mmap
      off) when *plain_bytes* (*host_bytes* when None) plus
      :data:`HOST_RAM_HEADROOM_BYTES` fits *ram_available* (``fits_ram``), or
      else fits *commit_available*, the RAM plus page file room the machine can
      still commit, and also fits *ram_total* when that is known
      (``fits_commit``); it keeps the runtime default when neither fits, when
      *ram_available* is None, or when *host_bytes* is None.

    ``"off"`` keeps *host_bytes*, *cpu_read_bytes*, *plain_bytes* and the RAM
    reading in the decision.
    """
    mode = setting.strip().lower() if isinstance(setting, str) else ""
    if mode == "on":
        return MmapDecision(True, "user_on")
    reading = (host_bytes, ram_total, ram_available, cpu_read_bytes)
    if mode == "off":
        return MmapDecision(False, "user_off", *reading, None, plain_bytes)
    if not full_offload:
        read = cpu_read_bytes if cpu_read_bytes is not None else host_bytes
        if (read is not None and ram_available is not None
                and read + HOST_RAM_HEADROOM_BYTES > ram_available):
            return MmapDecision(None, "cpu_exceeds_ram", *reading, None, plain_bytes)
        return MmapDecision(None, "partial_offload", *reading, None, plain_bytes)
    if host_bytes is None:
        return MmapDecision(None, "host_unknown", None, ram_total, ram_available)
    if ram_available is None:
        return MmapDecision(None, "ram_unknown", host_bytes, ram_total, None, cpu_read_bytes,
                            None, plain_bytes)
    need = (plain_bytes if plain_bytes is not None else host_bytes) + HOST_RAM_HEADROOM_BYTES
    if need <= ram_available:
        return MmapDecision(False, "fits_ram", *reading, None, plain_bytes)
    if (commit_available is not None and need <= commit_available
            and (ram_total is None or need <= ram_total)):
        return MmapDecision(False, "fits_commit", *reading, commit_available, plain_bytes)
    return MmapDecision(None, "exceeds_ram", *reading, commit_available, plain_bytes)


# Bytes a load keeps free below the commit limit without page files when it
# decides whether its host-held weights may stay pinned.
PIN_COMMIT_BUFFER_BYTES = 250 * 1024 ** 2


def pin_host_weights(host_bytes: Optional[int], charge: Optional[int],
                     limit: Optional[int]) -> tuple[Optional[bool], str]:
    """Whether a load that keeps *host_bytes* of weights in system RAM may
    leave them in the GPU's pinned host buffer, on a machine whose commit
    charge is *charge* bytes and whose commit limit without page files is
    *limit* bytes: True when *charge* + *host_bytes* stays under *limit* less
    :data:`PIN_COMMIT_BUFFER_BYTES`, False when it does not, None when a figure
    is unknown. The second item is a ``pinning:`` line naming the outcome and
    the figures."""
    gib = 1024 ** 3
    if host_bytes is None or charge is None or limit is None:
        missing = ", ".join(name for name, value in (
            ("the weights held in system RAM", host_bytes), ("the commit charge", charge),
            ("the commit limit without page files", limit)) if value is None)
        return None, (f"pinning: cannot read {missing}; the weights held in system RAM "
                      f"stay in normal memory")
    figures = (f"{host_bytes / gib:.1f} GB of weights held in system RAM, commit charge "
               f"{charge / gib:.1f} GB, commit limit without page files {limit / gib:.1f} GB, "
               f"{PIN_COMMIT_BUFFER_BYTES >> 20} MB buffer")
    if charge + host_bytes <= limit - PIN_COMMIT_BUFFER_BYTES:
        return True, f"pinning: pinned ({figures})"
    return False, f"pinning: normal memory, not pinned ({figures})"


# Dedicated video memory a context must leave free below the lowest Windows
# video memory budget its process has read, until a context creation that
# pushed memory out of VRAM raises it (VramSizingMixin._vram_margin).
VRAM_MARGIN_BYTES = 0

# Added to the gap between the budget and the usage read right after a context
# creation that pushed memory out of VRAM, to give the learned margin.
VRAM_MARGIN_STEP_BYTES = 256 * 1024 ** 2

# Largest share of a GPU's total video memory a learned margin may take.
VRAM_MARGIN_MAX_SHARE = 0.25


# The idle video memory budget the parent read for this load, handed to the
# worker (:func:`set_idle_cap_handoff`); None reads it where the sizing runs.
_idle_cap_handoff: Optional[int] = None


def set_idle_cap_handoff(cap: Optional[int]) -> None:
    """Make *cap* bytes (the idle video memory budget the parent read for the
    GPU this process loads on) the cap every sizing in this process uses; None
    (or anything but a positive int) reads it again where the sizing runs."""
    global _idle_cap_handoff
    _idle_cap_handoff = cap if isinstance(cap, int) and not isinstance(cap, bool) and cap > 0 else None


# The ``discover.list_gpus`` entries of the GPUs this model process loads on, in the
# order it counts them, handed over by the parent (:func:`set_driver_cards_handoff`);
# [] reads free video memory through torch or the probe daemon.
_driver_cards: list = []


def set_driver_cards_handoff(cards: Optional[list]) -> None:
    """Make every free-memory reading in this process the drivers' figures for
    *cards*; None or [] reads it as the sizing otherwise does."""
    global _driver_cards
    _driver_cards = [dict(c) for c in cards or []]


def _driver_cards_now() -> list:
    """The handed-over cards with what each has free now, as its driver counts
    every process; [] with none handed over or when the drivers do not answer."""
    return (_discover_module().fresh_device_readings(_driver_cards) or []) if _driver_cards else []


def _driver_card_reading() -> Optional[tuple[int, int]]:
    """``(free, total)`` bytes of the one handed-over card (:func:`_driver_cards_now`);
    None with none or several handed over, or no answer from the driver."""
    now = _driver_cards_now() if len(_driver_cards) == 1 else []
    return (int(now[0]["free"]), int(now[0]["total"])) if now else None


def vram_margin_cap(total: Optional[int]) -> Optional[int]:
    """The largest learned margin for a GPU with *total* bytes of video
    memory: ``VRAM_MARGIN_MAX_SHARE`` of it; None when *total* is not a
    positive int."""
    if not isinstance(total, int) or total <= 0:
        return None
    return int(total * VRAM_MARGIN_MAX_SHARE)


def capped_vram_margin(margin: int, cap: Optional[int]) -> tuple[int, bool]:
    """``(margin, capped)``: *margin* lowered to *cap* (:func:`vram_margin_cap`)
    when it is larger, and whether it was. *margin* unchanged when *cap* is
    None."""
    if not isinstance(cap, int):
        return int(margin), False
    return (cap, True) if margin > cap else (int(margin), False)





def describe_mmap_decision(setting, decision: MmapDecision) -> str:
    """One plain line saying what *decision* does with memory-mapping and why,
    for the debug log. Sizes are in GB of 1024**3 bytes."""
    gib = 1024 ** 3

    def gb(n: Optional[int]) -> str:
        return "unknown" if n is None else f"{n / gib:.1f} GB"

    ram = f"{gb(decision.ram_available)} of {gb(decision.ram_total)} RAM available"
    host = f"{gb(decision.host_bytes)} of weights kept in system RAM"
    fit_host = host
    if decision.plain_bytes is not None and decision.plain_bytes != decision.host_bytes:
        fit_host = (f"{gb(decision.plain_bytes)} of weights read into memory "
                    f"({host}; the rest stays mapped whatever the load mode)")
    read = decision.cpu_read_bytes
    if read is None:
        read = decision.host_bytes
    cpu = f"{gb(read)} of weights the CPU reads"
    if read is not None and read != decision.host_bytes:
        cpu += f" ({host})"
    cpu_fit = (f"the {cpu} fit {ram}"
               if read is not None and decision.ram_available is not None
               else f"the weights the CPU reads were not compared with RAM ({cpu}, {ram})")
    mode = {True: "on", False: "off", None: "on (llama.cpp default)"}[decision.use_mmap]
    why = {
        "user_on": "use_mmap is on",
        "user_off": f"use_mmap is off; {host} are read into memory, {ram}",
        "fits_ram": f"every layer is on the GPU and the {fit_host} fit {ram}, "
                    f"so they are read into memory",
        "fits_commit": f"every layer is on the GPU and the {fit_host} do not fit {ram} "
                       f"but fit the {gb(decision.commit_available)} the machine can still "
                       f"commit, so they are read into plain memory instead of mapping "
                       f"the model file",
        "read_failed": f"reading the {fit_host} into memory failed, so the model file is "
                       f"mapped instead",
        "exceeds_ram": f"every layer is on the GPU but the {fit_host} do not fit {ram}, "
                       f"so they stay mapped from the model file",
        "cpu_exceeds_ram": f"the {cpu} do not fit {ram}, so it reads them from the "
                           f"model file on disk while generating",
        "partial_offload": f"not every layer is on the GPU; {cpu_fit}",
        "no_gpu": f"no GPU takes the layers; {cpu_fit}",
        "host_unknown": "the weight bytes kept in system RAM could not be counted",
        "ram_unknown": f"available RAM could not be read ({host})",
    }.get(decision.reason, decision.reason)
    return f"mmap: use_mmap={setting} -> {mode}: {why} [{decision.reason}]"


class _AutoLayerBudget(NamedTuple):
    """The sizing inputs behind one ``_auto_gpu_layers()`` decision - the same
    numbers ``_effective_gpu_layers()`` needs to explain WHY a partial offload
    happened, kept so the VRAM budget is computed once and read twice rather
    than probed again for the notice."""
    layers: int
    free: int
    total: Optional[int]
    model: int
    kv: int
    overhead: int
    split_devices: int
    # Layers whose routed-expert weights the decision keeps in system RAM
    # (an automatic n_cpu_moe), 0 when it keeps none.
    moe_cpu_layers: int = 0
    # The context's n_ubatch, 0 for one as large as n_batch.
    n_ubatch: int = 0


def grow_margin(vulkan: bool = False) -> int:
    """Bytes of free VRAM a growing context leaves on each GPU:
    :data:`ENGINE_DECODE_BYTES` on Linux, or ``_vulkan_copy.MARGIN_BYTES`` with
    the Vulkan runtime (*vulkan*); 0 on Windows and macOS."""
    if not sys.platform.startswith("linux"):
        return 0
    return _vulkan_copy.MARGIN_BYTES if vulkan else ENGINE_DECODE_BYTES


def grow_fits(charge: int, free: int, vulkan: bool = False) -> bool:
    """True when growing a context by *charge* bytes of VRAM fits *free* bytes
    of free VRAM and leaves :func:`grow_margin` of them: the one rule the
    context-growth gate, each GPU of a split and the context window of a model
    on one GPU share. A *charge* of zero or less always fits."""
    return charge <= 0 or charge + grow_margin(vulkan) <= free


def _need_words(charge: int, free: int, vulkan: bool = False) -> str:
    """What a growth that does not fit needs against *free*, in GB, naming the
    margin when the growth alone would fit."""
    kept = " + %.2f GB kept free for the engine" % (grow_margin(vulkan) / 1024**3) if charge <= free else ""
    return "need %.2f GB%s > %.2f GB free" % (charge / 1024**3, kept, free / 1024**3)


class VramSizingMixin:
    """VRAM measurement, preflight checks, and GPU-layer/context auto-sizing.

    Mixed into both ``GgufBackend`` (parent) and ``GgufWorker`` (child); the
    module docstring lists which methods each side calls.

    Expects the host class to provide: ``model_path`` (str), ``n_ctx`` (int),
    ``n_gpu_layers`` (int, the configured/raw value), ``effective_gpu_layers``
    (Optional[int], the resolved value once known), ``n_cpu_moe`` (int, the
    configured value) and ``effective_n_cpu_moe`` (Optional[int], the resolved
    value once known; both read via getattr), ``ctx_auto`` (bool),
    ``n_ctx_max`` (Optional[int]), ``mtp_enabled`` (bool, read defensively via
    getattr so a test double may omit it), ``_llm`` (the loaded native model,
    or None - only read by ``_check_context_fit`` for
    ``kv_bytes_per_token``/``_offload_kqv``), and ``_ram_kv_hint_shown`` (bool,
    mutable one-time-hint guard).
    """

    model_path: str
    n_ctx: int
    n_gpu_layers: int
    n_ctx_max: Optional[int]

    # Rough VRAM headroom for KV cache + compute buffers beyond model weights,
    # single-sourced from localm.vram.
    _VRAM_OVERHEAD_BYTES = VRAM_OVERHEAD_BYTES

    # Latched once a torch import has hit the DLL entry-point conflict in this
    # process, so it is never retried. A class attribute, shared across every
    # instance in this process.
    _torch_rocm_init_broken: bool = False

    # Latched once a torch VRAM read has blown its deadline in this process.
    # Separate from _torch_rocm_init_broken above, which names an import that
    # RAISES; this one is a wait that never returns. Both stop torch being asked.
    _torch_vram_read_wedged: bool = False

    @staticmethod
    def _torch_vram_read_deadline() -> float:
        """How long a torch VRAM read may block its caller, in seconds.

        Derived from ``discover._GPU_PROBE_DEADLINE``, re-read on every call
        rather than captured at import time."""
        from localm import discover
        return float(discover._GPU_PROBE_DEADLINE)

    @staticmethod
    def _free_total_vram_bytes() -> tuple[Optional[int], Optional[int]]:
        """(free, total) bytes on the device a load's single-device readings
        come from (``discover.resolve_load_gpu_index``: the one device a 1-entry
        gpu_split_indices names, else main_gpu_index, device 0 when unset), or
        (None, None) when not measurable or the load spreads over 2+ GPUs
        (:meth:`_torch_free_total_uncapped`). Shared by _free_vram_bytes() and
        _total_vram_bytes() so both read the same device in one call.

        NEVER BLOCKS ITS CALLER WITHOUT A BOUND. Two guards sit in front of the
        read:

        - **The discover latch.** When ``discover.isolated_torch_unavailable()``
          reports that the out-of-process probe did not finish enumerating in
          time and no later child has answered, no attempt is made at all. The latch
          is only consulted when torch is NOT already resident: once it is in
          ``sys.modules`` the reads below are ordinary calls on an imported
          module.
        - **No cold import on Windows.** Unless torch is already fully imported
          in this process, the answer is (None, None) at once, so the caller
          reads through the isolated native probe.
        - **A deadline.** Everything else runs on a helper thread with
          :meth:`_torch_vram_read_deadline`, and on overrun the caller is
          released with (None, None) - this method's "unmeasurable" answer,
          which every caller already handles: ``_free_vram_bytes`` falls through
          to the crash-isolated native probe, and if that cannot answer either,
          sizing degrades to the configured n_gpu_layers.

        A thread abandoned on overrun is never stopped and its result is
        discarded. That costs one thread once, because the overrun latches.

        Skips the attempt entirely once ``import torch`` has been confirmed
        broken in this process: with llama.cpp's bundled HIP/ROCm runtime
        already loaded here (via ``_loader.load_lib()``), a later ``import
        torch`` makes torch's ``rocm_sdk`` package ``ctypes.CDLL()`` its own
        ROCm library, which resolves to an incompatible DLL already in this
        process's address space (``OSError: [WinError 127]``). Python evicts a
        module that faults during import from ``sys.modules``, so an uncached
        failure re-attempts and re-faults on every subsequent VRAM check for
        the life of the process."""
        import sys
        import threading

        from localm.debuglog import logger as _dbg
        if VramSizingMixin._torch_rocm_init_broken:
            return None, None
        if VramSizingMixin._torch_vram_read_wedged:
            return None, None
        # A torch import hits the DLL-identity conflict whenever llama.cpp's own
        # native runtime is already loaded here; the caller falls back to
        # gpu_memory_isolated(), which answers without touching torch.
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded():
            return None, None
        # Only when torch is not already resident: an imported torch makes the
        # reads below ordinary calls.
        if sys.platform == "win32":
            from localm.gpu_usage import torch_fully_imported
            if not torch_fully_imported():
                # A cold torch import takes the OS loader lock and blocks thread
                # creation process-wide, which no deadline here can bound.
                _dbg.debug(
                    "free-vram: torch is not imported in this process; reading "
                    "through the isolated native probe instead of importing it")
                return None, None
        if "torch" not in sys.modules:
            from localm import discover
            if discover.isolated_torch_unavailable():
                _dbg.debug(
                    "free-vram: skipping the in-process torch read - the "
                    "isolated torch probe did not answer in time; using the "
                    "isolated native probe instead")
                return None, None
        # Bounded: neither the import nor a torch.cuda call has a timeout of its
        # own. The thread is abandoned on overrun.
        result: dict = {}
        done = threading.Event()

        def _read() -> None:
            try:
                result["value"] = VramSizingMixin._torch_free_total_uncapped()
            except BaseException as e:      # noqa: BLE001 - re-reported below
                result["error"] = e
            finally:
                done.set()

        try:
            threading.Thread(target=_read, name="localm-torch-vram-read",
                             daemon=True).start()
        except Exception as e:
            # Could not spawn a thread: degrade to unmeasurable rather than run
            # the read unbounded on the caller's own thread.
            _dbg.warning("free-vram: could not start the bounded torch read "
                         "(%s); treating VRAM as unmeasurable for this call",
                         type(e).__name__)
            return None, None
        deadline = VramSizingMixin._torch_vram_read_deadline()
        if not done.wait(deadline):
            VramSizingMixin._torch_vram_read_wedged = True
            # Once per process - the latch above guarantees that.
            _dbg.warning(
                "free-vram: torch did not answer within %.1fs; it is being "
                "skipped for the rest of this process and VRAM will be read "
                "via the isolated native probe. The GPU driver may be busy or "
                "wedged.", deadline)
            return None, None
        if "error" in result:
            raise result["error"]
        return result["value"]

    @staticmethod
    def _torch_free_total_uncapped() -> tuple[Optional[int], Optional[int]]:
        """The actual torch read, with NO bound - call
        :meth:`_free_total_vram_bytes`, not this. (None, None) for a load that
        spreads over 2+ GPUs (``discover.load_spans_several_gpus``)."""
        try:
            import torch
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("torch import failed (%s); VRAM reads will use the "
                       "isolated native probe fallback for the rest of this "
                       "process", type(e).__name__)
            VramSizingMixin._torch_rocm_init_broken = True
            return None, None
        try:
            if torch.cuda.is_available():
                from localm.config import load_config
                from localm.discover import load_spans_several_gpus, resolve_load_gpu_index
                cfg = load_config()
                if load_spans_several_gpus(cfg, int(torch.cuda.device_count())):
                    from localm.debuglog import logger as _dbg
                    _dbg.debug("free-vram: the load spreads over 2+ GPUs; the "
                               "torch read of one device does not answer for it")
                    return None, None
                idx = resolve_load_gpu_index(cfg)
                free, total = torch.cuda.mem_get_info(idx)
                return int(free), int(total)
        except Exception as e:
            # Degrades to (None, None), which sends _free_vram_bytes to the
            # isolated-probe fallback.
            from localm.debuglog import logger as _dbg
            _dbg.debug("torch.cuda.mem_get_info read failed (%s); falling back to "
                       "the isolated native VRAM probe", type(e).__name__)
        return None, None

    @classmethod
    def _free_vram_bytes(cls) -> Optional[int]:
        """Free VRAM in bytes on the GPU the model runs on, or None when not
        measurable.

        Asks the driver of the card first (``_card_reading``, in the model process
        ``_driver_card_reading``), which opens no card and counts every process.
        Without its answer: torch.cuda on the configured main GPU (honours main_gpu_index
        for a multi-GPU split) when torch is available, bounded by
        _free_total_vram_bytes. Falls back to loader.gpu_memory_isolated() when
        torch cannot answer, which includes "did not answer in time", and on a
        runtime with 2+ GPU devices, where that probe declines, to
        discover.load_device_memory_isolated() for the load's device when the
        load runs on that one device (None otherwise). The first probe is not asked
        where the runtime of this process lists several devices itself, and with
        several cards handed to this process (:func:`set_driver_cards_handoff`)
        neither is: what torch does not tell is then None. Never
        calls loader.gpu_memory() directly in this process: that call's
        ggml_backend_dev_memory -> hipMemGetInfo path can abort the whole
        process from C on a transient driver condition, which no Python
        try/except can catch. The isolated probe runs the identical query
        against a long-lived daemon subprocess.

        A classmethod, so a subclass or test that monkeypatches
        ``_free_total_vram_bytes`` on itself is honoured here too: the internal
        cross-reference dispatches through ``cls``.

        The last two reads report ``total - THIS process's own allocations`` on
        Windows plus an AMD ROCm/HIP build and are blind to every other process,
        so the free reading is corrected to a device-global figure where the raw
        one is known blind (see _device_global_free_bytes); on every other
        platform it is returned unchanged. A known-blind reading taken from
        discover.load_device_memory_isolated() that cannot be corrected
        answers None."""
        # One debug line per read, stating raw/source/corrected.
        from localm.debuglog import logger as _dbg
        cls._no_room_thread.seen = False
        card = cls._card_reading()
        told = (card["free"], card["total"]) if card is not None else _driver_card_reading()
        if told is not None:
            _dbg.debug("free-vram read: free=%d total=%d source=driver", *told)
            return cls._within_idle_cap(*told)
        free_raw, total = cls._free_total_vram_bytes()
        src = "torch"
        if free_raw is None and len(_driver_cards) > 1:
            _dbg.debug("free-vram read: unmeasurable (several cards have no one figure)")
            return None
        if free_raw is None:
            from localm.inference.backends.llamacpp import _loader
            mem = None if _loader.several_devices() else _loader.gpu_memory_isolated()
            src = "isolated-probe"
            if mem == _loader.NO_ROOM:
                cls._no_room_thread.seen = True
                _dbg.debug("free-vram read: the runtime answers 0 of 0 bytes, "
                           "counted as no free video memory")
            if mem is None:
                from localm.discover import load_device_memory_isolated
                mem = load_device_memory_isolated()
                src = "isolated-probe-device"
            if mem is not None:
                free_raw, total = int(mem[0]), int(mem[1])
        if free_raw is None:
            _dbg.debug("free-vram read: unmeasurable (neither torch nor the "
                       "isolated probe answered)")
            return None
        corrected = cls._device_global_free_bytes(total)
        _dbg.debug("free-vram read: raw=%d total=%s source=%s "
                   "device-global-corrected=%s", free_raw, total, src, corrected)
        if (corrected is None and src == "isolated-probe-device"
                and cls._free_reading_may_be_blind()):
            _dbg.debug("free-vram read: unmeasurable (the per-device reading "
                       "counts only the probe's own process and could not be "
                       "corrected)")
            return None
        return cls._within_idle_cap(corrected if corrected is not None else free_raw, total)

    # ``seen`` is True on a thread whose last :meth:`_free_vram_bytes` got
    # ``_loader.NO_ROOM`` from the runtime.
    _no_room_thread = threading.local()

    # ``(cap, held, source)`` of the last :meth:`_within_idle_cap` reading that
    # lowered a free figure, None when the last one did not.
    _idle_cap_note: Optional[tuple] = None
    # The note of the last :meth:`_within_idle_cap` of the calling thread.
    _idle_cap_thread = threading.local()

    @classmethod
    def _idle_vram_cap(cls, total: Optional[int]) -> Optional[tuple[int, str]]:
        """``(cap, source)``: the most dedicated video memory Windows lets a
        process keep resident on the adapter a load runs on (*total* its
        device's VRAM in bytes), at most *total*, and where it was read; the
        parent's handed-over figure when this process was given one. None off
        Windows and when no reader holding little video memory can read the
        adapter's budget (``gpu_usage.adapter_idle_budget``, through the probe
        daemon when this process holds more than that). Never raises."""
        if not isinstance(total, int) or total <= 0:
            return None
        handed = _idle_cap_handoff
        if isinstance(handed, int) and handed > 0:
            return min(total, handed), "handed over by the parent"
        try:
            from localm.gpu_usage import adapter_idle_budget
            from localm.inference.backends.llamacpp import _loader
            reading = adapter_idle_budget(total, remote=_loader.adapter_budgets_isolated)
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("idle video memory budget unavailable (%s)", type(e).__name__)
            return None
        if reading is None:
            return None
        source = reading.source + (" (a higher budget read earlier)" if reading.raised else "")
        return min(total, reading.budget), source

    @classmethod
    def fit_ceiling(cls, total: Optional[int]) -> Optional[int]:
        """*total*, the video memory of the GPU a load runs on, lowered to the
        most of it Windows lets a process keep resident on that adapter
        (:meth:`_idle_vram_cap`, the figure a load is planned against), for a
        badge that grades a file against the card. *total* unchanged where that
        budget is not readable, off Windows, and for a combined total of
        several GPUs. Never raises."""
        if not isinstance(total, int):
            return total
        found = cls._idle_vram_cap(total)
        return min(total, found[0]) if found is not None else total

    def _idle_cap_for_worker(self, gpu_layers: int,
                             total: Optional[int] = None) -> Optional[int]:
        """The idle video memory budget (:meth:`_idle_vram_cap`) in bytes of the
        GPU a load with *gpu_layers* layers on it runs on, read while this
        process holds none, for the worker's context gate; None for a CPU-only
        load and where it is not readable. *total* is that device's VRAM in
        bytes when the caller already holds it; without it the device is
        probed."""
        if gpu_layers == 0:
            return None
        if not total:
            total = self._total_vram_bytes()
        found = self._idle_vram_cap(total)
        return found[0] if found is not None else None

    @classmethod
    def _within_idle_cap(cls, free: int, total: Optional[int]) -> int:
        """*free* bytes less what the card holds beyond the idle video memory
        budget (:meth:`_idle_vram_cap`): ``total - cap``, as a buffer past the
        budget lands in shared system memory whatever the driver still reports
        free. *free* unchanged, and the reason logged at DEBUG, where the cap is
        not readable or is at least *total*; never below 0. The bytes it takes
        off are kept in ``_idle_cap_note`` and, for the calling thread, in
        ``_idle_cap_thread.note``."""
        from localm.debuglog import logger as _dbg
        cls._idle_cap_note = None
        cls._idle_cap_thread.note = None
        found = cls._idle_vram_cap(total)
        if found is None or total is None:
            _dbg.debug("free-vram read: no idle video memory budget, sized against the "
                       "driver's free figure")
            return free
        cap, source = found
        held = int(total) - cap
        if held <= 0:
            return free
        cls._idle_cap_note = (cap, held, source)
        cls._idle_cap_thread.note = cls._idle_cap_note
        _dbg.debug("free-vram read: %d bytes free less %d bytes the idle video memory "
                   "budget (%d of %d bytes, %s) takes off", free, held, cap, total, source)
        return max(0, free - held)

    @staticmethod
    def _device_global_free_bytes(total: Optional[int]) -> Optional[int]:
        """``total`` minus ALL-process VRAM usage on the configured main GPU, or
        None when no device-global correction applies - the raw reading is not
        known-blind on this platform, or the correction source cannot map/answer.

        Never raises: a correction that cannot be made degrades to None, so the
        caller uses the uncorrected reading. Only acts where
        ``gpu_usage.raw_reading_is_process_scoped()`` is True - Windows plus a
        ROCm/HIP torch build, and the processes whose readings come from the
        bundled HIP runtime: resident in the process (the GGUF worker deciding a
        context grow) or loaded by the isolated VRAM probe daemon (the parent
        sizing a load). NVIDIA / Linux / Vulkan reads are left unchanged.

        The device entry carries the PCI bus id from the last completed GPU
        probe (``discover.last_known_gpus``, no new probe), which is what pairs
        the card with its ADL adapter exactly on a box with more than one
        adapter; without a completed probe the single-adapter rule applies."""
        if total is None:
            return None
        try:
            from localm.gpu_usage import (device_global_used_bytes,
                                          raw_reading_is_process_scoped)
            if not raw_reading_is_process_scoped():
                return None
            from localm.discover import last_known_gpus, resolve_load_gpu_index
            idx = resolve_load_gpu_index()
            entry = {"index": idx, "total": total}
            known = next((g for g in last_known_gpus() if g.get("index") == idx), None)
            if known and known.get("pci_bus_id") is not None:
                entry["pci_bus_id"] = known["pci_bus_id"]
            used = device_global_used_bytes([entry])
            u = used.get(idx)
            if u is None:
                return None
            return max(0, total - int(u))
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("cross-process VRAM correction unavailable (%s); using the "
                       "uncorrected free reading for sizing", type(e).__name__)
            return None

    @staticmethod
    def _free_reading_may_be_blind() -> bool:
        """Whether the free-VRAM figure a caller is about to PRINT could still be
        the raw, cross-process-blind reading rather than _device_global_free_bytes's
        correction of it.

        _free_vram_bytes() tries that correction and silently falls back to the
        raw value when it fails or declines, with no signal a caller can check
        to know which value it got back. This re-checks the same platform
        heuristic _device_global_free_bytes gates its own correction attempt on,
        without another probe. True here can mean the correction actually
        succeeded, so this errs toward an occasional unneeded caveat rather than
        ever omitting a needed one."""
        from localm.gpu_usage import raw_reading_is_process_scoped
        return raw_reading_is_process_scoped()

    @staticmethod
    def _card_reading() -> Optional[dict]:
        """``discover.load_card_reading``: the one card of the load as its driver
        reports it, the same answer for a whole ``_loader.measuring`` block."""
        from localm.inference.backends.llamacpp import _loader
        return _loader.reading_of_block(_discover_module().load_card_reading)

    @classmethod
    def _start_probe_helper(cls) -> None:
        """Take the free memory this load is sized with now. Where only the runtime
        itself can tell it, that is the runtime probe daemon, which then holds its
        context on the card, so every free figure read afterwards already counts it; it
        has no answer for several cards. Does nothing in a process that has loaded the
        native runtime. Never raises."""
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded() or cls._card_reading() is not None:
            return
        discover = _discover_module()
        if not discover.reads_from_driver() or len(discover.last_gpu_reading() or []) < 2:
            _loader.gpu_memory_isolated()

    @classmethod
    def _total_vram_bytes(cls) -> Optional[int]:
        """Total VRAM in bytes on the configured main GPU device, or None when
        not measurable by ANY path - same driver-then-torch-then-isolated-probe
        order as _free_vram_bytes, so a caller that already has a real free reading
        via the isolated probe (torch unavailable/broken/wedged) is not left
        holding a None total purely because torch specifically could not
        answer. The hard physical ceiling: nothing can be freed to raise it,
        so a load that needs more than this can never fit on this device.
        None without asking the probe with several cards handed to this process, and
        the runtime probe is not asked where this process's runtime lists several."""
        card = cls._card_reading()
        if card is not None:
            return card["total"]
        total = cls._free_total_vram_bytes()[1]
        if total is not None:
            return total
        if len(_driver_cards) > 1:
            return None
        from localm.inference.backends.llamacpp import _loader
        mem = None if _loader.several_devices() else _loader.gpu_memory_isolated()
        if mem is None or mem == _loader.NO_ROOM:
            from localm.discover import list_gpus, load_device_memory_isolated, load_gpu_total
            if mem == _loader.NO_ROOM:
                # The card's size as the driver reports it.
                return load_gpu_total(list_gpus())
            mem = load_device_memory_isolated()
        return int(mem[1]) if mem is not None else None

    @classmethod
    def _split_free_total_bytes(cls) -> tuple[Optional[int], Optional[int], int]:
        """``(free, total, devices)`` summed across the 2+ devices this load
        will actually spread over, or ``(None, None, 0)`` when no combined
        budget applies and the caller must fall back to the single-device
        readings above. ``devices`` is 1 when
        ``discover.implicit_split_capacity`` answers for the one discrete GPU
        left beside integrated ones, or for the one chosen GPU.

        BOTH SPLITS COUNT. A CONFIGURED ``gpu_split_indices`` writes an
        explicit ``tensor_split`` (``discover.apply_gpu_split``). An UNSET one
        does NOT produce a single-GPU load: it leaves llama.cpp's own defaults,
        ``LLAMA_SPLIT_MODE_LAYER`` with ``tensor_split = NULL``, which is an
        IMPLICIT layer split across every registered GPU weighted by each
        device's free memory. ``discover.implicit_split_capacity`` owns that
        second case.

        For a split load, weights and KV both draw on the split's combined
        capacity: ``discover.apply_gpu_split`` tensor-splits the weights across
        the configured devices, and llama.cpp places each layer's KV cache on
        the device that holds the layer.

        Answers ``(None, None, 0)`` - "no combined budget, use the
        single-device reading" - in these cases:

        - The native llama/ggml runtime is loaded IN THIS PROCESS (the
          GgufWorker or an isolated child, where ``_check_context_fit`` runs
          mid-generation): no probe is attempted at all, because
          ``discover.list_gpus``'s probe does ``import torch``, the
          DLL-identity conflict ``_free_total_vram_bytes`` guards against.
        - Fewer than 2 GPU devices are detected, whether or not a split is
          configured (``discover.implicit_split_capacity``); it costs one
          ``list_gpus`` call.
        - The probe did not complete fresh this call (non-``GPU_PROBE_OK``),
          so the served figure may be a frozen last-known-good value.
          ``wait_for_inflight=True`` is passed with the default
          cold-init-tolerant deadline; this path always runs off the event loop
          (model loads run in an executor or CLI thread).
        - Fewer than 2 split devices are detected (``vram_capacity``'s
          ``combined_only`` contract returns ``{}``).
        - A test double patched ``vram_capacity`` without the opt-in kwargs
          (TypeError) or with a plain dict lacking the ``"devices"`` key.

        The single-device readings the caller falls back to answer only for a
        load that runs on one device: the isolated native probe declines on a
        runtime with 2+ GPU devices (``_loader._resolve_gpu_memory``), and
        ``discover.load_device_memory_isolated`` then answers only for a
        1-entry ``gpu_split_indices``, or for no split on a runtime that lists
        exactly one GPU-type device, and the torch read answers only for a load
        that does not spread over 2+ GPUs (``discover.load_spans_several_gpus``).
        A 2+-GPU load with no combined reading is therefore unmeasurable rather
        than sized against one of its devices.

        With ``devices`` 1 (the one chosen GPU, or the one discrete GPU beside integrated ones) *free*
        is lowered by the idle video memory budget (:meth:`_within_idle_cap`);
        on 2+ devices it is the summed driver reading.

        Never raises: a failure to fetch a combined reading is surfaced at
        debug and answered as "no combined reading"."""
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded():
            return None, None, 0
        try:
            from localm.config import load_config
            cfg = load_config()
            from localm.discover import implicit_split_capacity
            info = implicit_split_capacity(cfg, wait_for_inflight=True)
            free, total = info.get("free"), info.get("total")
            devices = info.get("devices") or 0
            if devices >= 1 and free is not None and total is not None:
                if devices == 1:
                    free = cls._within_idle_cap(int(free), int(total))
                return int(free), int(total), int(devices)
            if not cfg.get("gpu_split_indices"):
                return None, None, 0
            from localm.discover import GPU_PROBE_OK, vram_capacity
            try:
                result = vram_capacity(cfg, return_status=True,
                                       wait_for_inflight=True,
                                       combined_only=True)
            except TypeError:
                # A test double without the opt-in kwargs cannot answer
                # "combined or nothing" - so there is no combined reading.
                return None, None, 0
            if isinstance(result, tuple) and len(result) == 2:
                info, status = result
            else:
                # A plain-dict double (no return_status support) is treated as a
                # completed probe.
                info, status = result, GPU_PROBE_OK
            if status != GPU_PROBE_OK or not isinstance(info, dict):
                return None, None, 0
            devices = info.get("devices") or 0
            free, total = info.get("free"), info.get("total")
            if devices < 2 or free is None or total is None:
                return None, None, 0
            return int(free), int(total), int(devices)
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("combined split VRAM reading unavailable (%s); sizing "
                       "against the single main GPU instead", type(e).__name__)
            return None, None, 0

    # VRAM the MoE expert cache takes (moe_cache_mib), 0 when it is off.
    _MOE_CACHE_BYTES = 0
    # VRAM charged for a projector's compute buffer beyond its weights. See
    # test_the_projector_charge_covers_the_measured_buffers.
    _PROJECTOR_COMPUTE_BYTES = 400 * 1024 ** 2

    def _moe_cache_charge(self) -> int:
        """``_MOE_CACHE_BYTES`` for a model with routed experts, else 0."""
        if self._MOE_CACHE_BYTES <= 0:
            return 0
        return self._MOE_CACHE_BYTES if self._moe_expert_bytes_by_layer() else 0

    def _split_overhead_bytes(self, devices: int) -> int:
        """``_VRAM_OVERHEAD_BYTES`` scaled by how many devices the load spreads
        over - the flat constant when it spreads over one, or when the count is
        not known - plus ``_moe_cache_charge()`` once (the cache is split among
        the devices).

        The constant covers "KV cache + compute buffers beyond model weights",
        and COMPUTE BUFFERS ARE PER DEVICE: llama.cpp reserves a compute buffer
        on each device that holds layers, so an N-device split reserves N of
        them. It also absorbs the two residuals a free-proportional split leaves
        behind: layers are integral, so a device can receive at most one layer
        more than its exact share, and the free reading is a snapshot another
        process can invalidate between the probe and the load.

        On one device, after a memory reading of this load has failed, the
        constant is raised to :meth:`_logits_overhead_bytes` when that is
        larger."""
        overhead = self._VRAM_OVERHEAD_BYTES * max(1, int(devices or 1))
        if int(devices or 1) <= 1 and self._reading_failed:
            overhead = max(overhead, self._logits_overhead_bytes())
        return overhead + self._moe_cache_charge()

    # True once a memory reading of the current load has failed.
    _reading_failed = False

    def _logits_overhead_bytes(self) -> int:
        """Video memory of a context beside its KV cache, from the file's
        header: the logits of one micro batch (``min(n_ctx, _MAX_BATCH)`` rows
        of the vocabulary), ``COMPUTE_GRAPH_BYTES`` for the rest of the compute
        buffer and ``_measured.runtime_context_bytes``. 0 when the header gives
        no vocabulary size. Never raises."""
        try:
            from localm.inference.backends.llamacpp._split_fit import logits_buffer_bytes
            from localm.model_manager.gguf import _gguf_split_layout_meta
            from . import _measured
            meta = _gguf_split_layout_meta(Path(self.model_path))
            if not meta or not meta[1]:
                return 0
            return (logits_buffer_bytes(meta[1], self.n_ctx, max_batch=self._MAX_BATCH)
                    + COMPUTE_GRAPH_BYTES + _measured.runtime_context_bytes())
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("logits overhead not read (%s)", type(exc).__name__)
            return 0

    def _repair_for_reading(self, why: str) -> bool:
        """Whether the file a memory reading failed on with *why* was repaired,
        so the reading is to be made again. False here; the GGUF backend
        overrides it."""
        return False

    # Largest n_batch/n_ubatch llama.py gives a context: n_batch = min(n_ctx,
    # this), n_ubatch = n_batch or _SMALL_UBATCH (_ubatch_layer_fit).
    _MAX_BATCH = 2048
    _SMALL_UBATCH = 512
    # n_ubatch of this load, 0 for one as large as n_batch.
    effective_n_ubatch = 0

    def _may_shrink_ubatch(self) -> bool:
        """Whether automatic sizing may give this load ``_SMALL_UBATCH``: a
        causal model without routed experts whose projector, if any, allows it
        (``gguf_projector_splits_media``). Reads GGUF headers."""
        if (not getattr(self, "n_gpu_layers_auto", False)
                or self.n_gpu_layers != self._DEFAULT_GPU_LAYERS or self._reading_failed
                or int(self.n_ctx) <= self._SMALL_UBATCH or self._keeps_no_kv_cache()
                or self._moe_expert_bytes_by_layer()):
            return False
        from localm.model_manager.gguf import (
            _GGUF_ENCODER_DECODER_ARCHITECTURES, gguf_architecture, gguf_projector_splits_media)
        if gguf_architecture(Path(self.model_path)) in _GGUF_ENCODER_DECODER_ARCHITECTURES:
            return False
        projector = getattr(self, "mmproj_path", None)
        return not projector or gguf_projector_splits_media(Path(projector))

    def _implicit_split_fit(self, gpu_layers: int, n_cpu_moe: Optional[int] = None):
        """Per-device fit of llama.cpp's IMPLICIT layer split for this load, as
        a :class:`~localm.inference.backends.llamacpp._split_fit.SplitFitPlan`,
        or ``None`` when it does not apply or cannot be measured.

        Applies only to a GPU load (``gpu_layers != 0``) with no configured
        ``gpu_split_indices``, on 2+ devices whose
        readings :func:`localm.discover.implicit_split_devices` returns, for a
        model whose GGUF header :func:`localm.model_manager.gguf.gguf_split_layout`
        reads. Each device that receives a layer or the output layer is charged
        its layers' weights (less the routed experts of the blocks below
        *n_cpu_moe*, default this load's :meth:`_load_n_cpu_moe`, which stay in
        system RAM) and KV cache and ``_VRAM_OVERHEAD_BYTES``; the device
        that receives the output layer is
        also charged the output weights and the logits buffer (twice when an
        MTP draft context will be created). The weights of MTP / nextn layers
        are charged only when MTP is enabled, since llama.cpp skips loading
        them otherwise; with MTP enabled the MTP draft context
        (:meth:`_mtp_draft_context_vram_bytes`) is charged as the KV cache of
        those layers. The recurrent state (:meth:`_recurrent_state_vram_bytes`)
        is charged in equal parts to the layers that keep one. A draft model on
        the GPU (:meth:`_draft_model_vram_bytes`) is split over the same devices
        as the target, so it is charged to them in proportion to their shares.
        The projector (:meth:`_projector_vram_bytes`) goes on one device, which
        the plan cannot know, so every device that receives a layer or the
        output layer is charged all of it, beside ``_VRAM_OVERHEAD_BYTES``.
        A plan that writes a split or reports a shortfall is
        returned only when :func:`localm.discover.runtime_split_devices_match`
        confirms the device numbering; when the runtime instead keeps the
        integrated GPUs (:func:`localm.discover.runtime_identity_split_devices`),
        the plan is made over every GPU in torch's numbering. ``_fit_source_index`` maps each
        planned device to its torch index. Must run off the event loop (it
        probes). Never raises."""
        if gpu_layers == 0:
            return None
        inputs = self._implicit_split_inputs(gpu_layers)
        if inputs is None:
            return None
        return self._implicit_split_plan(
            inputs, self._load_n_cpu_moe() if n_cpu_moe is None else int(n_cpu_moe))

    def _implicit_split_inputs(self, gpu_layers: int) -> Optional[dict]:
        """What :meth:`_implicit_split_plan` needs that does not depend on
        n_cpu_moe, read from the GGUF header and probed once: the device
        readings, every tensor's size, the layer counts and the per-layer KV,
        output and logits charges for *gpu_layers*. None when the fit does not
        apply (see :meth:`_implicit_split_fit`). Must run off the event loop.
        Never raises."""
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded():
            return None
        try:
            from localm.config import load_config
            from localm.discover import implicit_split_devices
            from localm.inference.backends.llamacpp._split_fit import (
                logits_buffer_bytes)
            from localm.model_manager.gguf import (
                gguf_nextn_predict_layers, gguf_split_layout)
            cfg = load_config()
            if cfg.get("gpu_split_indices"):
                return None
            path = Path(self.model_path)
            layout = gguf_split_layout(path)
            if layout is None:
                return None
            devices = implicit_split_devices(cfg, wait_for_inflight=True,
                                             check_runtime=False,
                                             with_source_index=True)
            if not devices:
                return None
            n_layer_all = int(layout["block_count"])
            sizes = layout["tensor_bytes"]
            arch, nextn = gguf_nextn_predict_layers(path)
            nextn = max(0, min(int(nextn), n_layer_all))
            mtp_on = bool(getattr(self, "mtp_enabled", False)) and nextn > 0
            if mtp_on:
                from localm.inference.backends.llamacpp._api import has_mtp_graph
                mtp_on = has_mtp_graph(arch, nextn)
            output_bytes = (sizes.get("output.weight")
                            or sizes.get("token_embd.weight") or 0)
            output_bytes += sizes.get("output_norm.weight", 0)
            repeating = max(1, n_layer_all - nextn)
            kv_per_layer = (self._plan_kv_tokens() * self._kv_bytes_per_token()) // repeating
            draft_per_layer = (-(-self._mtp_draft_context_vram_bytes() // nextn)
                               if mtp_on else 0)
            from localm.model_manager.gguf import _RECURRENT_LAYER_TENSOR_RE
            recurrent = {int(m.group(1)) for name in sizes
                         if (m := _RECURRENT_LAYER_TENSOR_RE.match(name))}
            state_per_layer = (-(-self._recurrent_state_vram_bytes() // len(recurrent))
                               if recurrent else 0)
            layer_kv = [(kv_per_layer if il < n_layer_all - nextn else draft_per_layer)
                        + (state_per_layer if il in recurrent else 0)
                        for il in range(n_layer_all)]
            logits = logits_buffer_bytes(layout["n_vocab"], self.n_ctx,
                                         max_batch=self._MAX_BATCH,
                                         contexts=2 if mtp_on else 1)
            return {
                "devices": devices, "sizes": sizes, "n_layer_all": n_layer_all,
                "nextn": nextn, "mtp_on": mtp_on, "runtime_match": None,
                "identity_devices": None,
                "fit_kw": dict(output_bytes=int(output_bytes),
                               layer_kv_bytes=layer_kv, n_gpu_layers=int(gpu_layers),
                               logits_bytes=logits,
                               reserve_bytes=int(self._VRAM_OVERHEAD_BYTES
                                                 + self._projector_vram_bytes()
                                                 + self._planned_copy_bytes()),
                               spread_bytes=int(self._draft_model_vram_bytes())),
            }
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("implicit split fit unavailable (%s: %s); keeping "
                       "llama.cpp's default split", type(e).__name__, e)
            return None

    def _implicit_split_plan(self, inputs: dict, n_cpu_moe: int):
        """The :class:`~localm.inference.backends.llamacpp._split_fit.SplitFitPlan`
        for *inputs* (:meth:`_implicit_split_inputs`) with the routed experts of
        the blocks below *n_cpu_moe* charged to no device, and
        ``_fit_source_index`` set for its devices. The device-numbering checks
        of :meth:`_implicit_split_fit` run once per *inputs* and are kept in it.
        None when the runtime's numbering cannot be matched. Never raises."""
        try:
            from localm.discover import (runtime_identity_split_devices,
                                         runtime_split_devices_match)
            from localm.inference.backends.llamacpp._split_fit import plan_split
            from localm.model_manager.gguf import _MOE_EXPERT_TENSOR_RE
            n_layer_all = inputs["n_layer_all"]
            layer_bytes = [0] * n_layer_all
            for name, size in inputs["sizes"].items():
                # An encoder-decoder model's enc.blk.<i> and dec.blk.<i> both
                # belong to layer i.
                if name.startswith(("enc.blk.", "dec.blk.")):
                    name = name[4:]
                if not name.startswith("blk."):
                    continue
                head, _, _rest = name[4:].partition(".")
                if not head.isdigit() or int(head) >= n_layer_all:
                    continue
                expert = _MOE_EXPERT_TENSOR_RE.search(name)
                if expert is not None and int(expert.group(1)) < n_cpu_moe:
                    continue
                layer_bytes[int(head)] += int(size)
            if not inputs["mtp_on"]:
                for il in range(n_layer_all - inputs["nextn"], n_layer_all):
                    layer_bytes[il] = 0
            devices = inputs["devices"]
            plan = plan_split(devices, layer_bytes=layer_bytes, **inputs["fit_kw"])
            if plan.tensor_split or not plan.default_fits:
                if inputs["runtime_match"] is None:
                    inputs["runtime_match"] = bool(runtime_split_devices_match(devices))
                if not inputs["runtime_match"]:
                    if inputs["identity_devices"] is None:
                        inputs["identity_devices"] = runtime_identity_split_devices() or []
                    devices = inputs["identity_devices"]
                    if not devices:
                        return None
                    plan = plan_split(devices, layer_bytes=layer_bytes, **inputs["fit_kw"])
            self._fit_source_index = {d["index"]: d.get("source_index", d["index"])
                                      for d in devices}
            return plan
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("implicit split fit unavailable (%s: %s); keeping "
                       "llama.cpp's default split", type(e).__name__, e)
            return None

    def _split_fitting_n_cpu_moe(self, free: int, kv: int,
                                 overhead: int) -> tuple[bool, Optional[int]]:
        """For a load llama.cpp's implicit split spreads over 2+ GPUs: ``(True,
        n)`` with the smallest n_cpu_moe, 0 included, whose per-device fit
        (:meth:`_implicit_split_plan`, every layer on a GPU) fits every device
        or leaves out a device that does not, and whose combined need
        (``_vram_model_bytes(n) + kv + overhead``, the one ``_check_vram``
        charges) fits the combined *free*; ``(True, None)`` when none does, and
        ``(False, None)`` when no per-device fit can be made (a configured
        ``gpu_split_indices``, an unreadable layout, no device readings, or a
        device numbering the runtime cannot be matched to).
        Must run off the event loop. Never raises."""
        inputs = self._implicit_split_inputs(self._DEFAULT_GPU_LAYERS)
        if inputs is None:
            return False, None
        for n in [0] + [layer + 1 for layer in sorted(self._moe_expert_bytes_by_layer())]:
            plan = self._implicit_split_plan(inputs, n)
            if plan is None:
                return False, None
            if ((plan.default_fits or plan.tensor_split)
                    and self._vram_model_bytes(n) + kv + overhead <= free):
                return True, n
        return True, None

    def _placement_units(self, kv_tokens: Optional[int] = None):
        """The :class:`~localm.inference.backends.llamacpp._gpu_plan.ModelUnits`
        of this load, read from the GGUF header: each block's weights and
        routed-expert bytes, its KV cache for *kv_tokens* tokens (default
        ``_plan_kv_tokens()``) and per
        token, the recurrent state of the blocks that keep one, the output
        layer and the logits of one batch, ``_VRAM_OVERHEAD_BYTES`` per device,
        the projector (:meth:`_projector_vram_bytes`), which goes on one device,
        and a draft model or MoE cache shared among the devices. MTP / nextn
        blocks are charged only with MTP enabled, as their draft context. None
        when the header cannot be read. Never raises."""
        try:
            from localm.inference.backends.llamacpp._gpu_plan import ModelUnits
            from localm.inference.backends.llamacpp._split_fit import logits_buffer_bytes
            from localm.model_manager.gguf import (
                _MOE_EXPERT_TENSOR_RE, _RECURRENT_LAYER_TENSOR_RE,
                gguf_nextn_predict_layers, gguf_split_layout)
            path = Path(self.model_path)
            layout = gguf_split_layout(path)
            if layout is None:
                return None
            n_layer = int(layout["block_count"])
            if n_layer <= 0:
                return None
            sizes = layout["tensor_bytes"]
            arch, nextn = gguf_nextn_predict_layers(path)
            nextn = max(0, min(int(nextn), n_layer))
            mtp_on = bool(getattr(self, "mtp_enabled", False)) and nextn > 0
            if mtp_on:
                from localm.inference.backends.llamacpp._api import has_mtp_graph
                mtp_on = has_mtp_graph(arch, nextn)
            layer_bytes = [0] * n_layer
            expert_bytes = [0] * n_layer
            recurrent = set()
            for name, size in sizes.items():
                if (m := _RECURRENT_LAYER_TENSOR_RE.match(name)) is not None:
                    recurrent.add(int(m.group(1)))
                key = name[4:] if name.startswith(("enc.blk.", "dec.blk.")) else name
                if not key.startswith("blk."):
                    continue
                head = key[4:].partition(".")[0]
                if not head.isdigit() or int(head) >= n_layer:
                    continue
                il = int(head)
                layer_bytes[il] += int(size)
                if _MOE_EXPERT_TENSOR_RE.search(key) is not None:
                    expert_bytes[il] += int(size)
            repeating = max(1, n_layer - nextn)
            per_token = self._kv_bytes_per_token() // repeating
            plan_tokens = self._plan_kv_tokens() if kv_tokens is None else int(kv_tokens)
            state = (-(-self._recurrent_state_vram_bytes() // len(recurrent))
                     if recurrent else 0)
            draft = (-(-self._mtp_draft_context_vram_bytes() // nextn) if mtp_on else 0)
            layer_kv, kv_per_token = [], []
            for il in range(n_layer):
                trunk = il < n_layer - nextn
                if not trunk and not mtp_on:
                    layer_bytes[il] = expert_bytes[il] = 0
                layer_kv.append((plan_tokens * per_token if trunk else draft)
                                + (state if il in recurrent else 0))
                kv_per_token.append(per_token if trunk else 0)
            output = (sizes.get("output.weight") or sizes.get("token_embd.weight") or 0)
            output += sizes.get("output_norm.weight", 0)
            logits = logits_buffer_bytes(layout["n_vocab"], self.n_ctx,
                                         max_batch=self._MAX_BATCH,
                                         contexts=2 if mtp_on else 1)
            return ModelUnits(
                layer_bytes=layer_bytes, expert_bytes=expert_bytes,
                layer_kv=layer_kv, kv_per_token=kv_per_token,
                output_bytes=int(output), logits_bytes=int(logits),
                reserve_bytes=int(self._VRAM_OVERHEAD_BYTES) + self._planned_copy_bytes(),
                projector_bytes=self._projector_vram_bytes(),
                spread_bytes=int(self._draft_model_vram_bytes()) + self._moe_cache_charge())
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("GPU placement: model layout unreadable (%s: %s)",
                       type(e).__name__, e)
            return None

    # gguf_split_devices reasons that mean a load on one GPU, not a failure.
    _ONE_GPU_REASONS = frozenset({"one GPU is chosen", "fewer than two discrete GPUs",
                                  "no discrete GPU was read",
                                  "fewer than two of the chosen GPUs are present"})

    def _plan_gpu_placement(self):
        """Plan this load over two or more GPUs, as a
        :class:`~localm.inference.backends.llamacpp._gpu_plan.Placement`
        stored in ``self._gpu_placement`` (with the GPU list in
        ``self._gpu_placement_devices``), or None when the load does not spread
        over 2+ GPUs (one GPU, a CPU-only load, no fresh reading, devices that
        cannot be matched to llama.cpp's, an unreadable model header) or this is
        the worker process. ``self._gpu_placement_unmatched`` is True when the
        GPUs or the layer sizes could not be matched and the load keeps
        llama.cpp's default split, over the cards of gpu_split_indices when they
        are matched (``discover.chosen_cards``), else False.

        The GPUs are :func:`localm.discover.gguf_split_devices`, read from
        ``self._sizing_gpus`` when the caller already holds a fresh reading. With
        ``n_gpu_layers_auto`` on and ``n_gpu_layers`` left at 99 the planner
        chooses how many layers go on the GPUs and, unless ``n_cpu_moe`` is
        set, how many blocks keep their routed experts in system RAM;
        otherwise both are the configured values. The KV cache is charged for
        :meth:`_plan_kv_tokens`; when that plan leaves a layer off the GPUs or
        does not fit, a plan with the KV cache for ``n_ctx`` tokens is used
        when it fits or puts more layers on the GPUs. Must run off the event loop
        (it probes). Raises :class:`localm.discover.GpuSplitConfigError` for a
        configured split naming an integrated GPU llama.cpp leaves out."""
        self._gpu_placement = None
        self._gpu_placement_devices = []
        self._gpu_placement_unmatched = False
        if self.n_gpu_layers == 0:
            return None
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded():
            return None
        from localm.debuglog import logger as _dbg
        from localm.discover import gguf_split_devices, llama_settings
        devices, reason = gguf_split_devices(
            gpus=getattr(self, "_sizing_gpus", None) or None, wait_for_inflight=True)
        from localm.discover import listed_gpu_order
        order = listed_gpu_order()
        unordered = (f", not in the listed order {order}" if order else "")
        if not devices:
            if reason in self._ONE_GPU_REASONS or (
                    reason.startswith("no fresh GPU reading") and not order):
                _dbg.debug("GPU placement: not spread over GPUs (%s)", reason)
            else:
                _dbg.warning("GPU placement: the GPUs could not be matched to "
                             "llama.cpp's device list (%s); llama.cpp places the "
                             "layers by its own default%s", reason, unordered)
                self._gpu_placement_unmatched = True
            return None
        units = self._placement_units()
        if units is None:
            _dbg.warning("GPU placement: the layer sizes of %s could not be read; "
                         "llama.cpp splits it by free memory%s",
                         Path(self.model_path).name, unordered)
            self._gpu_placement_unmatched = True
            return None
        from localm.inference.backends.llamacpp._gpu_plan import PlanDevice, plan_placement
        plan_devices = [PlanDevice(slot=d["slot"], index=d["index"], name=d["name"],
                                   free=d["free"], total=d["total"],
                                   device_id=d.get("device_id"), ratio=d.get("ratio"),
                                   own_number=bool(d.get("own_number")))
                        for d in devices]
        auto = (bool(getattr(self, "n_gpu_layers_auto", False))
                and self.n_gpu_layers == self._DEFAULT_GPU_LAYERS)
        if auto:
            want_layers = None
        elif self.n_gpu_layers < 0 or self.n_gpu_layers >= self._DEFAULT_GPU_LAYERS:
            want_layers = units.n_layer + 1
        else:
            want_layers = int(self.n_gpu_layers)
        configured_moe = int(getattr(self, "n_cpu_moe", 0) or 0)
        want_moe = configured_moe if (configured_moe > 0 or not auto) else None
        projector_on = llama_settings(gpus=getattr(self, "_sizing_gpus", None)).get("main_gpu_index")
        placement = plan_placement(plan_devices, units, n_gpu_layers=want_layers,
                                   n_cpu_moe=want_moe, projector_on=projector_on)
        if ((not placement.full_offload or not placement.fits)
                and self._plan_kv_tokens() > int(self.n_ctx)):
            small = self._placement_units(kv_tokens=int(self.n_ctx))
            if small is not None:
                fallback = plan_placement(plan_devices, small, n_gpu_layers=want_layers,
                                          n_cpu_moe=want_moe, projector_on=projector_on)
                if ((fallback.fits, fallback.n_gpu_layers)
                        > (placement.fits, placement.n_gpu_layers)):
                    _dbg.info("GPU placement for %s: the reserved %s-token window does "
                              "not fit beside every layer; sizing the KV cache for "
                              "%s tokens", Path(self.model_path).name,
                              self._plan_kv_tokens(), self.n_ctx)
                    placement = fallback
        self._gpu_placement = placement
        self._gpu_placement_devices = plan_devices
        _dbg.info("GPU placement for %s: %s", Path(self.model_path).name,
                  self._placement_summary(placement))
        return placement

    def _placement_gpu_layers(self, placement) -> int:
        """The n_gpu_layers for *placement* (99, or the model's unit count when
        larger, for every layer; else its unit count), with
        ``effective_n_cpu_moe`` set to its n_cpu_moe. Records the decision in
        ``last_gpu_sizing`` and prints the plan, with a notice when weights
        stay off the GPUs."""
        self.effective_n_cpu_moe = int(placement.n_cpu_moe)
        auto = (bool(getattr(self, "n_gpu_layers_auto", False))
                and self.n_gpu_layers == self._DEFAULT_GPU_LAYERS)
        layers = (max(self._DEFAULT_GPU_LAYERS, placement.n_layer + 1)
                  if placement.full_offload else int(placement.n_gpu_layers))
        free = sum(d.device.free for d in placement.loads)
        total = sum(d.device.total for d in placement.loads)
        record = {"mode": "auto" if auto else "configured", "layers": layers,
                  "n_ctx": self.n_ctx, "n_cpu_moe": int(placement.n_cpu_moe),
                  "n_cpu_moe_auto": bool(auto and placement.n_cpu_moe > 0
                                         and not int(getattr(self, "n_cpu_moe", 0) or 0)),
                  "free_bytes": free, "total_bytes": total,
                  "devices": [{"index": d.device.index, "name": d.device.name,
                               "layers": len(d.layers),
                               "output": d.output, "need_bytes": d.need,
                               "free_bytes": d.device.free}
                              for d in placement.loads]}
        from rich.markup import escape
        summary = self._placement_summary(placement)
        if not placement.fits:
            short = [d for d in placement.loads if not d.fits]
            cause = "; ".join(
                f"GPU {d.device.index} needs {d.need / 1024 ** 3:.1f} GB but has "
                f"{d.device.free / 1024 ** 3:.1f} GB free" for d in short)
            record["cause"] = cause
            console.print(f"[yellow]  gpu split:[/yellow] {escape(summary)} - "
                          f"[yellow]does not fit: {escape(cause)}[/yellow]")
        elif placement.full_offload and placement.n_cpu_moe == 0:
            console.print(f"[dim]  gpu split: {escape(summary)}[/dim]")
        elif placement.full_offload and auto:
            console.print(f"[dim]  gpu split: {escape(summary)}[/dim]")
            from localm.debuglog import logger as _dbg
            _dbg.info("GPU placement for %s: every layer on the GPUs, the routed "
                      "experts of %s blocks in system RAM", Path(self.model_path).name,
                      placement.n_cpu_moe)
        else:
            cause = ("the model does not fit the free memory of the GPUs it uses"
                     if auto else "set by n_gpu_layers / n_cpu_moe")
            record["cause"] = cause
            console.print(f"[yellow]  gpu split:[/yellow] {escape(summary)} - "
                          f"{escape(cause)}. Set n_gpu_layers or n_cpu_moe to override.")
        self.last_gpu_sizing = record
        return layers

    def _placement_full_offload_need(self, n_cpu_moe: Optional[int] = None,
                                     kv_tokens: Optional[int] = None) -> Optional[int]:
        """The summed per-GPU charge of every layer on the GPUs, with the
        routed experts of the first *n_cpu_moe* blocks in system RAM (default
        the configured n_cpu_moe) and the KV cache for *kv_tokens* tokens
        (default :meth:`_plan_kv_tokens`), for a load that spreads over two or
        more GPUs, or None when it does not (see :meth:`_plan_gpu_placement`)
        or this is the worker process. Must run off the event loop. Never
        raises."""
        try:
            from localm.inference.backends.llamacpp import _loader
            if _loader.native_lib_loaded():
                return None
            from localm.discover import gguf_split_devices
            devices, _reason = gguf_split_devices(wait_for_inflight=True)
            if not devices:
                return None
            units = self._placement_units(kv_tokens=kv_tokens)
            if units is None:
                return None
            from localm.inference.backends.llamacpp._gpu_plan import (
                PlanDevice, plan_placement)
            plan = plan_placement(
                [PlanDevice(slot=d["slot"], index=d["index"], name=d["name"],
                            free=d["free"], total=d["total"],
                            device_id=d.get("device_id"), ratio=d.get("ratio"),
                            own_number=bool(d.get("own_number")))
                 for d in devices],
                units, n_gpu_layers=units.n_layer + 1,
                n_cpu_moe=(int(getattr(self, "n_cpu_moe", 0) or 0)
                           if n_cpu_moe is None else int(n_cpu_moe)))
            return int(plan.need)
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("full-offload need over the GPUs unavailable (%s: %s)",
                       type(e).__name__, e)
            return None

    def _placement_ctx_max(self, placement) -> Optional[int]:
        """The context ceiling of a load placed by *placement*: with ctx_auto,
        the largest window every device still holds once the configured
        embedder's expected footprint is shared among them
        (``Placement.max_ctx``), rounded down to whole KiB of tokens and
        floored at ``_AUTO_CTX_MIN`` and :meth:`_ctx_reserve_tokens`; without
        ctx_auto, n_ctx_max as configured. A placement that leaves layers on
        the CPU is also held to the window whose KV cache for those layers fits
        free system RAM (:meth:`_ram_ctx_tokens`), the reserved window
        included. The ceiling is then the larger of that window and the window
        whose whole KV cache fits free system RAM (:meth:`_ceiling_past_vram`).
        None for a model that keeps no KV cache."""
        if self._keeps_no_kv_cache():
            return None
        n_ctx_max = getattr(self, "n_ctx_max", None)
        if not getattr(self, "ctx_auto", False):
            return n_ctx_max
        share = -(-embedder_ctx_reservation_bytes() // max(1, sum(d.units > 0 for d in placement.loads)))
        tokens = placement.max_ctx(self.n_ctx, reserve_each=share,
                                   extra_per_token=self._engine_copy_per_token())
        if tokens is None:
            tokens = self._AUTO_CTX_FALLBACK
        source = "from the free VRAM of each GPU"
        floor = self._ctx_reserve_tokens()
        if not placement.full_offload:
            units = self._placement_units()
            if units is not None:
                start = max(0, min(units.n_layer,
                                   placement.n_layer + 1 - placement.n_gpu_layers))
                cpu_per_token = sum(int(t) for t in units.kv_per_token[:start])
            else:
                cpu_per_token = (self._kv_bytes_per_token()
                                 - sum(d.kv_per_token for d in placement.loads))
            if cpu_per_token > 0:
                ram = self._ram_ctx_tokens(placement.n_gpu_layers, cpu_per_token)
                if ram is None:
                    source += "; free RAM not measurable"
                else:
                    tokens = min(tokens, ram)
                    floor = min(floor, (ram // 1024) * 1024)
                    source += " and free RAM"
        tokens = (tokens // 1024) * 1024
        tokens = int(max(self._AUTO_CTX_MIN, floor, tokens))
        tokens, self._ctx_source = self._ceiling_past_vram(
            tokens, placement.n_gpu_layers, source)
        return tokens

    @staticmethod
    def _placement_summary(placement) -> str:
        """One line naming each GPU of *placement*, its layers and its charge
        against its free memory, and the output layer's GPU."""
        gb = 1024 ** 3
        parts = []
        for d in placement.loads:
            extra = (" + output" if d.output else "") + (" + projector" if d.device.held else "")
            parts.append(f"GPU {d.device.index} ({d.device.name}): "
                         f"{len(d.layers)} layers{extra}, {d.need / gb:.1f} of "
                         f"{d.device.free / gb:.1f} GB free")
        if not parts:
            return "every layer on the CPU"
        cpu = placement.n_layer + 1 - placement.n_gpu_layers
        tail = f"; {cpu} layers on the CPU" if cpu > 0 else ""
        moe = (f"; routed experts of {placement.n_cpu_moe} blocks in system RAM"
               if placement.n_cpu_moe > 0 else "")
        return "; ".join(parts) + tail + moe

    @staticmethod
    def _gpu_split_configured() -> bool:
        """Whether ``gpu_split_indices`` names two or more GPUs in the config. False
        when the config cannot be read. Never raises."""
        try:
            from localm.config import load_config
            return len(load_config().get("gpu_split_indices") or ()) >= 2
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("config unreadable for the GPU split check (%s)", type(e).__name__)
            return False

    def _mtp_draft_context_vram_bytes(self) -> int:
        """Extra VRAM llama.py's MTP draft context (cp_mtp) will need beyond
        the shared model weights, for THIS load - 0 when ``mtp_enabled`` is
        off or this GGUF is not eligible for one.

        Two charges: the draft context's own KV cache, sized to the main
        ``self.n_ctx`` (the draft context is created at the main context's size)
        and its own nextn/draft layer count rather than the whole stack; and its
        compute buffers (:meth:`_mtp_draft_compute_bytes`).

        Eligibility is the SAME two-part gate llama_model_mtp_support checks
        on an already-loaded model (declared nextn metadata AND an
        architecture whose llama.cpp class actually builds an MTP graph -
        ``_api.has_mtp_graph``), read from the GGUF header directly so this
        can answer before any load exists. Never raises: a probe failure
        charges 0, the same as "not eligible". Memoised per instance - the
        file read happens once per load."""
        if not getattr(self, "mtp_enabled", False):
            return 0
        cached = getattr(self, "_mtp_draft_vram_bytes_cached", None)
        if cached is not None:
            return cached
        charge = 0
        self._mtp_draft_score_per_token_cached = 0
        try:
            from localm.inference.backends.llamacpp._api import has_mtp_graph
            from localm.model_manager.gguf import (
                gguf_mtp_draft_kv_bytes_per_token, gguf_nextn_predict_layers)
            path = Path(self.model_path)
            arch, nextn_layers = gguf_nextn_predict_layers(path)
            if has_mtp_graph(arch, nextn_layers):
                kv_per_token = gguf_mtp_draft_kv_bytes_per_token(
                    path, nextn_layers, getattr(self, "kv_cache_type", None))
                self._mtp_draft_kv_per_token_cached = int(kv_per_token)
                charge = self.n_ctx * kv_per_token + self._mtp_draft_compute_bytes(path)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("mtp draft-context VRAM probe failed (%s); charging "
                       "nothing extra for it", type(exc).__name__)
            charge = 0
            self._mtp_draft_kv_per_token_cached = 0
            self._mtp_draft_score_per_token_cached = 0
        self._mtp_draft_vram_bytes_cached = charge
        return charge

    def _mtp_draft_compute_bytes(self, path: Path) -> int:
        """VRAM of the MTP draft context beyond its KV cache, for the model at
        *path*, for each of its ``min(n_ctx, llama._MTP_DRAFT_BATCH)`` batch
        rows: ``MTP_DRAFT_BYTES_PER_VOCAB_ROW`` per vocabulary entry and
        ``MTP_DRAFT_SCORE_BYTES`` per attention head per token of ``n_ctx``;
        plus ``MTP_DRAFT_COMPUTE_MARGIN_BYTES``. ``_VRAM_OVERHEAD_BYTES`` when
        the GGUF header gives no vocabulary size; the attention term is 0 when
        it gives no head count. Stores the attention term's bytes per token of
        ``n_ctx`` in ``_mtp_draft_score_per_token_cached`` (0 when there is
        none)."""
        from localm.model_manager.gguf import _gguf_split_layout_meta, gguf_attention_head_count
        from .llama import _MTP_DRAFT_BATCH
        meta = _gguf_split_layout_meta(path)
        n_vocab = meta[1] if meta else 0
        if not n_vocab:
            self._mtp_draft_score_per_token_cached = 0
            return self._VRAM_OVERHEAD_BYTES
        rows = max(1, min(int(self.n_ctx), _MTP_DRAFT_BATCH))
        n_head = gguf_attention_head_count(path)
        score_per_token = rows * n_head * MTP_DRAFT_SCORE_BYTES
        self._mtp_draft_score_per_token_cached = score_per_token
        return (rows * int(n_vocab) * MTP_DRAFT_BYTES_PER_VOCAB_ROW
                + score_per_token * int(self.n_ctx)
                + MTP_DRAFT_COMPUTE_MARGIN_BYTES)

    def _recurrent_state_vram_bytes(self) -> int:
        """VRAM the main context's recurrent state takes for THIS load - 0 for a
        model with no recurrent layers.

        A hybrid (linear-attention / state-space) stack keeps a fixed-size state
        per recurrent layer that does not grow with the context.
        ``gguf_recurrent_state_bytes`` is one copy of it; the context allocates
        ``parallel_copies + n_rs_seq`` copies (one per parallel slot, 1 when the
        attribute is absent). ``n_rs_seq`` is 0 without speculation; with
        MTP enabled it is ``llama.mtp_rs_seq`` of the draft-token count, and
        with the ngram or draft source ``_ngram.ngram_rs_seq`` of that source's
        draft cap for a recurrent model (the same calls LlamaCpp makes when it
        creates the context). Never raises: a probe failure charges 0.
        Memoised per instance."""
        cached = getattr(self, "_recurrent_state_vram_bytes_cached", None)
        if cached is not None:
            return cached
        charge = 0
        try:
            from localm.model_manager.gguf import gguf_recurrent_state_bytes
            per_copy = gguf_recurrent_state_bytes(
                Path(self.model_path), _parsed=self._gguf_parsed_tensor_entries())
            if per_copy:
                n_rs_seq = 0
                source = getattr(self, "spec_source", None)
                if source in ("ngram", "draft"):
                    from localm.inference.backends.llamacpp._draftmodel import (
                        DRAFT_MODEL_DRAFT_TOKENS_DEFAULT)
                    from localm.inference.backends.llamacpp._ngram import (
                        NGRAM_DRAFT_TOKENS_DEFAULT, ngram_draft_cap, ngram_rs_seq)
                    n_rs_seq = ngram_rs_seq(0, ngram_draft_cap(
                        getattr(self, "spec_draft_tokens", None), True,
                        default=(NGRAM_DRAFT_TOKENS_DEFAULT if source == "ngram"
                                 else DRAFT_MODEL_DRAFT_TOKENS_DEFAULT)))
                elif getattr(self, "mtp_enabled", False):
                    from localm.inference.backends.llamacpp.llama import (
                        MTP_DRAFT_TOKENS_DEFAULT, mtp_rs_seq)
                    draft = getattr(self, "mtp_draft_tokens", None)
                    n_rs_seq = mtp_rs_seq(
                        0, MTP_DRAFT_TOKENS_DEFAULT if draft is None else draft)
                copies = max(1, int(getattr(self, "parallel_copies", 1) or 1))
                charge = per_copy * (copies + n_rs_seq)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("recurrent-state VRAM probe failed (%s); charging "
                       "nothing extra for it", type(exc).__name__)
            charge = 0
        self._recurrent_state_vram_bytes_cached = charge
        return charge

    def _draft_model_charge_bytes(self) -> int:
        """VRAM the draft source's second model needs on the GPU for THIS load,
        0 unless ``spec_source`` is "draft", this model is neither an
        encoder-decoder nor a diffusion model (neither drafts), and
        ``spec_draft_model`` is a readable GGUF that
        ``_draft_model_rejected_by_metadata`` does not reject.

        The draft model's file size (its weights), its KV cache for
        ``self.n_ctx`` tokens, the logits buffer of a context whose batch is
        ``DRAFT_CONTEXT_BATCH``, and ``DRAFT_COMPUTE_MARGIN_BYTES``; the draft
        context is created at the main context's size. Never raises: a probe
        failure charges 0. Memoised per instance."""
        if getattr(self, "spec_source", None) != "draft" or self._keeps_no_kv_cache():
            return 0
        cached = getattr(self, "_draft_model_charge_bytes_cached", None)
        if cached is not None:
            return cached
        charge = 0
        try:
            from localm.inference.backends.llamacpp._draftmodel import (
                DRAFT_COMPUTE_MARGIN_BYTES, DRAFT_CONTEXT_BATCH)
            from localm.inference.backends.llamacpp._split_fit import logits_buffer_bytes
            from localm.model_manager.gguf import (
                _GGUF_ENCODER_DECODER_ARCHITECTURES, _gguf_split_layout_meta, gguf_architecture,
                gguf_file_bytes, gguf_kv_bytes_per_token)
            raw = getattr(self, "spec_draft_model", None)
            path = Path(raw) if raw else None
            encoder_decoder = (gguf_architecture(Path(self.model_path))
                               in _GGUF_ENCODER_DECODER_ARCHITECTURES)
            if (path is not None and path.is_file() and not encoder_decoder
                    and not self._draft_model_rejected_by_metadata(path)):
                kv_per_token = int(gguf_kv_bytes_per_token(
                    path, getattr(self, "kv_cache_type", None)))
                meta = _gguf_split_layout_meta(path)
                n_vocab = meta[1] if meta else 0
                self._draft_kv_per_token_cached = kv_per_token
                charge = (gguf_file_bytes(path) + self.n_ctx * kv_per_token
                          + logits_buffer_bytes(n_vocab, self.n_ctx,
                                                max_batch=DRAFT_CONTEXT_BATCH)
                          + DRAFT_COMPUTE_MARGIN_BYTES)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("draft-model VRAM probe failed (%s); charging nothing "
                       "extra for it", type(exc).__name__)
            charge = 0
        self._draft_model_charge_bytes_cached = charge
        return charge

    def _draft_model_rejected_by_metadata(self, path: Path) -> bool:
        """Whether *path*'s GGUF metadata already shows the load would reject it
        as this model's draft model (``draft_metadata_refusal``). False when the
        metadata cannot be read. Never raises."""
        from localm.inference.backends.llamacpp._draftmodel import draft_metadata_refusal
        return draft_metadata_refusal(self.model_path, path) is not None

    def _draft_model_vram_bytes(self) -> int:
        """VRAM the draft model takes for THIS load: ``_draft_model_charge_bytes``
        while ``draft_model_on_gpu`` is True (the default until
        ``_decide_draft_placement`` runs), else 0."""
        if not getattr(self, "draft_model_on_gpu", True):
            return 0
        return self._draft_model_charge_bytes()

    def _decide_draft_placement(self) -> bool:
        """Whether the draft model goes on the GPU, recorded in
        ``draft_model_on_gpu`` and returned.

        True when the draft source is not configured, its charge is 0, or free
        VRAM cannot be read. False when the target runs on the CPU
        (``n_gpu_layers`` 0). Under llama.cpp's implicit split over 2+ devices
        (:meth:`_implicit_split_fit` applies), True exactly when the per-device
        plan with the draft split over the target's devices keeps the
        target's split and fits every device. Otherwise True exactly when free
        VRAM covers the target's GPU weights (every layer, or ``n_gpu_layers``
        of them when fewer are configured), its KV cache for ``self.n_ctx``
        tokens, the compute overhead, any MTP draft context, the recurrent
        state, the projector and the draft charge. A draft model that does not fit runs on the
        CPU, so it never takes GPU layers or devices from the target. Reads
        free VRAM, so it must not run on an event loop thread."""
        on_gpu = True
        charge = self._draft_model_charge_bytes()
        if getattr(self, "spec_source", None) == "draft" and charge > 0:
            self.draft_model_on_gpu = True
            with_draft = (self._implicit_split_fit(self.n_gpu_layers)
                          if self.n_gpu_layers > 0 else None)
            if self.n_gpu_layers <= 0:
                on_gpu = False
            elif with_draft is not None:
                self.draft_model_on_gpu = False
                without = self._implicit_split_fit(self.n_gpu_layers)
                charges = with_draft.chosen or with_draft.default
                on_gpu = (without is not None
                          and with_draft.tensor_split == without.tensor_split
                          and all(c.fits for c in charges))
            else:
                free, _total, split_devices = self._split_free_total_bytes()
                if free is None:
                    free, split_devices = self._free_vram_bytes(), 1
                if free is not None:
                    model = self._vram_model_bytes(int(getattr(self, "n_cpu_moe", 0) or 0))
                    if self.n_gpu_layers < self._DEFAULT_GPU_LAYERS:
                        layers = self._cached_layer_count() or self._ASSUMED_LAYERS
                        model = model * min(self.n_gpu_layers, layers) // layers
                    need = (model + self.n_ctx * self._kv_bytes_per_token()
                            + self._split_overhead_bytes(split_devices or 1)
                            + self._mtp_draft_context_vram_bytes()
                            + self._recurrent_state_vram_bytes()
                            + self._projector_vram_bytes() + charge)
                    on_gpu = free >= need
        self.draft_model_on_gpu = on_gpu
        return on_gpu

    def _draft_moved_after_failed_reading(self) -> bool:
        """Place a draft model that is on the GPU again after a memory reading
        of this load has failed. True when it moved to the CPU, which is logged
        at WARNING. Reads free VRAM, like :meth:`_decide_draft_placement`."""
        if not (self._reading_failed and getattr(self, "spec_source", None) == "draft"
                and getattr(self, "draft_model_on_gpu", False)):
            return False
        if self._decide_draft_placement():
            return False
        from localm.debuglog import logger as _dbg
        _dbg.warning("draft model %s does not fit in VRAM beside %s; it runs on the CPU",
                     Path(str(getattr(self, "spec_draft_model", None))).name,
                     Path(self.model_path).name)
        return True

    def _spec_extra_vram_bytes(self) -> int:
        """VRAM the configured draft source needs beyond the main model and
        context: the MTP draft context or the draft model."""
        return self._mtp_draft_context_vram_bytes() + self._draft_model_vram_bytes()

    def _spec_kv_per_token(self) -> int:
        """Bytes per token of context a draft source adds on the GPU: the MTP
        draft context's KV cache and attention scores
        (:meth:`_mtp_draft_score_per_token`), or the draft model's KV cache
        while it is on the GPU, all of which grow with the main context."""
        draft = 0
        if self._draft_model_vram_bytes():
            draft = int(getattr(self, "_draft_kv_per_token_cached", 0) or 0)
        return (self._mtp_draft_kv_per_token() + self._mtp_draft_score_per_token()
                + draft)

    def _spec_kv_ram_per_token(self) -> int:
        """Bytes per token of context the draft model's KV cache takes in system
        RAM: its KV bytes per token while a draft model is configured, not on
        the GPU (``draft_model_on_gpu`` False) and, once the model is loaded,
        still held by its draft source (``_llm._source.loaded``), else 0."""
        if getattr(self, "draft_model_on_gpu", True):
            return 0
        source = getattr(getattr(self, "_llm", None), "_source", None)
        if source is not None and not getattr(source, "loaded", True):
            return 0
        if not self._draft_model_charge_bytes():
            return 0
        return int(getattr(self, "_draft_kv_per_token_cached", 0) or 0)

    def _mtp_draft_score_per_token(self) -> int:
        """The MTP draft context's attention-score bytes per token of context
        (part of :meth:`_mtp_draft_compute_bytes`), 0 when this load has no
        MTP draft context or the GGUF header gives no vocabulary size."""
        self._mtp_draft_context_vram_bytes()
        return int(getattr(self, "_mtp_draft_score_per_token_cached", 0) or 0)

    def _mtp_draft_kv_per_token(self) -> int:
        """Draft-context KV bytes per token of context, 0 when this load has no
        MTP draft context. The draft context grows with the main one, so a
        context-growth decision charges this on top of the main KV per token."""
        self._mtp_draft_context_vram_bytes()
        return int(getattr(self, "_mtp_draft_kv_per_token_cached", 0) or 0)

    @staticmethod
    def _vram_levels() -> list:
        """(free, total) bytes per device, [] when not measurable.

        Driver-level numbers (mem_get_info), NOT torch allocator counters:
        llama.dll allocates through HIP/CUDA directly, so
        torch.cuda.memory_allocated() reads zero for GGUF loads no matter
        how much VRAM the model actually occupies.

        Skips the torch attempt entirely once ``_loader.native_lib_loaded()``
        is True - the same precondition ``_free_total_vram_bytes`` guards for
        the identical DLL-identity conflict. With llama.cpp's own native
        runtime loaded in this process, a later ``import torch`` on a Windows
        plus AMD ROCm build hits STATUS_ENTRYPOINT_NOT_FOUND, Python evicts the
        faulted module, and an unguarded caller re-triggers it on every call.

        Nothing in ``localm/`` calls this method; only tests do. This method's
        ``import torch`` is UNBOUNDED, unlike ``_free_total_vram_bytes``'s, so
        anything that gives it a caller again needs the same deadline."""
        from localm.inference.backends.llamacpp import _loader
        if _loader.native_lib_loaded():
            from localm.debuglog import logger as _dbg
            _dbg.debug(
                "_vram_levels: skipping the torch VRAM read - llama.cpp's "
                "native runtime is already loaded in this process, so `import "
                "torch` here is the known-doomed DLL-identity conflict (see "
                "VramSizingMixin._free_total_vram_bytes's docstring); "
                "returning [] (display-only, no load decision reads this)")
            return []
        try:
            import torch
            if torch.cuda.is_available():
                return [tuple(torch.cuda.mem_get_info(i))
                        for i in range(torch.cuda.device_count())]
        except Exception:
            pass
        return []

    def _model_bytes(self) -> int:
        """Total size of the model on disk (all parts of a split GGUF)."""
        from localm.model_manager.gguf import gguf_file_bytes
        return gguf_file_bytes(Path(self.model_path))

    def _gguf_parsed_tensor_entries(self):
        """This load's own ``_gguf_tensor_offset_entries(model_path)`` result
        (or its ``None`` failure), read at most once per instance and shared
        by every excluded-tensor-byte probe in
        ``_effective_model_bytes_for_vram``. Degrades to ``None`` - the same
        outcome as a parse the function's own contract already reports as a
        failure - on any exception, so a violation of that contract cannot
        crash the caller."""
        if not hasattr(self, "_gguf_parsed_entries_cache"):
            from localm.model_manager.gguf import _gguf_tensor_offset_entries
            try:
                parsed = _gguf_tensor_offset_entries(Path(self.model_path))
            except Exception as exc:  # contracted not to raise - surface if it does
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf tensor-offset parse failed (%s); VRAM sizing "
                           "will charge the affected tensors' bytes",
                           type(exc).__name__)
                parsed = None
            self._gguf_parsed_entries_cache = parsed
        return self._gguf_parsed_entries_cache

    def _gguf_excluded_bytes(self, attr: str, probe, desc: str) -> int:
        """Probe/memoize/degrade one VRAM-excluded-tensor-byte subtraction:
        call *probe* (no arguments) at most once per instance, cache the
        result under *attr*, and degrade to 0 - charging those bytes as
        still VRAM-resident - on any exception from *probe*, logged at debug
        with *desc*. Shared by the input-layer and MoE-pinned-expert
        subtractions in ``_effective_model_bytes_for_vram``, which differ
        only in *probe* and *attr*."""
        cached = getattr(self, attr, None)
        if cached is not None:
            return cached
        try:
            value = probe()
        except Exception as exc:  # contracted not to raise - surface if it does
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf %s probe failed (%s); charging those bytes for "
                       "VRAM sizing", desc, type(exc).__name__)
            value = None
        result = value if value is not None else 0
        setattr(self, attr, result)
        return result

    def _load_n_cpu_moe(self) -> int:
        """The n_cpu_moe THIS load uses: ``effective_n_cpu_moe`` once
        ``_effective_gpu_layers()`` resolved it (an automatic choice or the
        configured value), else the configured ``n_cpu_moe``."""
        effective = getattr(self, "effective_n_cpu_moe", None)
        if effective is not None:
            return int(effective)
        return int(getattr(self, "n_cpu_moe", 0) or 0)

    def _block_bytes(self) -> dict[int, tuple[int, int]]:
        """``gguf_block_bytes`` for this model (``{block: (all bytes, routed
        expert bytes)}``), read at most once per instance. ``{}`` on a probe
        failure, which charges every expert byte to VRAM."""
        cached = getattr(self, "_block_bytes_cache", None)
        if cached is not None:
            return cached
        from localm.model_manager.gguf import gguf_block_bytes
        try:
            blocks = gguf_block_bytes(
                Path(self.model_path), _parsed=self._gguf_parsed_tensor_entries())
        except Exception as exc:  # contracted not to raise - surface if it does
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf block-byte probe failed (%s); charging every "
                       "expert byte for VRAM sizing", type(exc).__name__)
            blocks = None
        if blocks is None:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf block-byte probe could not read %s; charging "
                       "every expert byte for VRAM sizing",
                       Path(self.model_path).name)
            blocks = {}
        self._block_bytes_cache = blocks
        return blocks

    def _moe_expert_bytes_by_layer(self) -> dict[int, int]:
        """Routed-expert bytes of each block that has any (``_block_bytes``).
        ``{}`` for a dense model and on a probe failure."""
        return {layer: experts for layer, (_total, experts) in self._block_bytes().items()
                if experts > 0}

    def _moe_pinned_bytes(self, n_cpu_moe: int) -> int:
        """Bytes of routed-expert weights the first *n_cpu_moe* layers keep in
        system RAM (0 for a dense model or *n_cpu_moe* <= 0)."""
        if n_cpu_moe <= 0:
            return 0
        return sum(size for layer, size in self._moe_expert_bytes_by_layer().items()
                   if layer < n_cpu_moe)

    def _adapter_bytes(self) -> int:
        """Bytes on disk of the LoRA adapters attached to this load; a missing
        or unreadable adapter file counts as 0."""
        total = 0
        for adapter in getattr(self, "adapters", None) or ():
            try:
                total += os.path.getsize(adapter[0])
            except OSError:
                continue
        return total

    def _projector_file_bytes(self) -> int:
        """Bytes on disk of the vision or audio projector (``mmproj_path``)
        this load opens (``gguf_file_bytes``, as :meth:`_model_bytes` reads the
        model's). 0 with no projector, for a model llama.py opens no projector
        for (an encoder-decoder or a diffusion model), and when the file cannot
        be read (logged at debug). Memoised per instance."""
        cached = getattr(self, "_projector_file_bytes_cached", None)
        if cached is not None:
            return cached
        size = 0
        raw = getattr(self, "mmproj_path", None)
        if raw:
            from localm.model_manager.gguf import (
                _GGUF_ENCODER_DECODER_ARCHITECTURES, gguf_architecture, gguf_file_bytes)
            size = gguf_file_bytes(Path(raw))
            if size <= 0:
                from localm.debuglog import logger as _dbg
                _dbg.debug("projector %s could not be read; sizing charges "
                           "nothing for it", Path(raw).name)
                size = 0
            elif (self._keeps_no_kv_cache()
                  or gguf_architecture(Path(self.model_path))
                  in _GGUF_ENCODER_DECODER_ARCHITECTURES):
                size = 0
        self._projector_file_bytes_cached = size
        return size

    @staticmethod
    def _projector_forced_to_cpu() -> bool:
        """True when ``LOCALM_MTMD_CPU`` keeps the projector on the CPU."""
        from localm.inference.backends.llamacpp._abi import env_on
        return env_on("LOCALM_MTMD_CPU")

    def _projector_vram_bytes(self) -> int:
        """VRAM the projector of this load takes on the GPU:
        :meth:`_projector_file_bytes` plus ``_PROJECTOR_COMPUTE_BYTES`` for its
        compute buffer, or 0 when there is none to open or ``LOCALM_MTMD_CPU``
        keeps it on the CPU."""
        size = self._projector_file_bytes()
        if size <= 0 or self._projector_forced_to_cpu():
            return 0
        return size + self._PROJECTOR_COMPUTE_BYTES

    def _cpu_projector_bytes(self, layers_on_gpu: bool = True) -> int:
        """System RAM the projector of this load takes when it opens on the
        CPU (no layer on a GPU when *layers_on_gpu* is False, or
        ``LOCALM_MTMD_CPU``): :meth:`_projector_file_bytes`; else 0."""
        if layers_on_gpu and not self._projector_forced_to_cpu():
            return 0
        return self._projector_file_bytes()

    def _gpu_fixed_bytes(self, split_devices: int) -> int:
        """VRAM a load with any layer on the GPU takes beside its weights and
        main KV cache, whatever its layer count: the compute overhead for
        *split_devices* devices (``_split_overhead_bytes``), the draft source
        (``_spec_extra_vram_bytes``), the recurrent state, the projector
        (:meth:`_projector_vram_bytes`) and, on each device, the Vulkan
        runtime's copy (:meth:`_planned_copy_bytes`)."""
        return (self._split_overhead_bytes(split_devices)
                + self._planned_copy_bytes() * max(1, int(split_devices or 1))
                + self._spec_extra_vram_bytes()
                + self._recurrent_state_vram_bytes()
                + self._projector_vram_bytes())

    def _vram_model_bytes(self, n_cpu_moe: int) -> int:
        """VRAM-resident weight bytes for a load that keeps the routed experts
        of the first *n_cpu_moe* layers in system RAM: the base model's
        (:meth:`_base_vram_model_bytes`) plus the attached LoRA adapters'
        (:meth:`_adapter_bytes`). See :meth:`_effective_model_bytes_for_vram`."""
        return self._base_vram_model_bytes(n_cpu_moe) + self._adapter_bytes()

    def _base_vram_model_bytes(self, n_cpu_moe: int) -> int:
        """The model file's VRAM-resident weight bytes for a load that keeps the
        routed experts of the first *n_cpu_moe* layers in system RAM:
        ``_model_bytes()`` minus the input-layer tensors (every load) and those
        experts."""
        model_bytes = self._model_bytes()
        parsed = self._gguf_parsed_tensor_entries()

        from localm.model_manager.gguf import gguf_input_layer_bytes
        input_bytes = self._gguf_excluded_bytes(
            "_gguf_input_layer_bytes",
            lambda: gguf_input_layer_bytes(Path(self.model_path), _parsed=parsed),
            "input-layer byte")
        model_bytes = max(0, model_bytes - input_bytes)
        return max(0, model_bytes - self._moe_pinned_bytes(n_cpu_moe))

    def _effective_model_bytes_for_vram(self) -> int:
        """VRAM-resident weight bytes for THIS load: ``_model_bytes()``, minus
        every tensor llama.cpp never places in VRAM for it.

        Two independent, always-additive subtractions:

        - The INPUT-LAYER tensors (``token_embd`` and its siblings - see
          ``gguf_input_layer_bytes``/``_INPUT_LAYER_TENSOR_NAMES``). Applies
          to every load, dense or MoE, n_cpu_moe set or not.
        - Whatever this load's n_cpu_moe (:meth:`_load_n_cpu_moe`, configured
          or chosen automatically) pins to SYSTEM RAM (see llama.py's
          ``_apply_cpu_moe`` - the routed-expert tensors of the first
          n_cpu_moe layers never touch VRAM at all either).

        Both are computed from each excluded tensor's EXACT size via its
        file's tensor-info offsets (never a per-quantization-type size
        table), and both degrade to charging the tensor's bytes anyway on a
        probe failure or an unparseable header. The input-layer result and the
        per-layer expert bytes are memoised per instance."""
        return self._vram_model_bytes(self._load_n_cpu_moe())

    # ``{"port", "model"}`` of the other LocaLM that pushed the last automatic
    # placement off the card, else None.
    held_by: Optional[dict] = None
    # The same of the other LocaLM the last :meth:`_vram_holder_hint` named.
    _named_peer: Optional[dict] = None

    def _vram_holder_hint(self) -> str:
        """Best-effort: name a concrete live sibling localm instance holding
        VRAM on this same GPU device (port, model), found by asking the running
        instances directly (``localm.gpu_registry``) - instead of the generic
        "another GPU app" text. Falls back to the generic text when no peer is
        found or the lookup itself fails; purely a diagnostic, never
        load-blocking. A named other instance is kept in ``_named_peer``.

        ``gpu_registry.list_gpu_peers()`` always excludes THIS process
        (matched by pid), so ``holder`` below is always a genuinely different
        instance. When no external holder is found,
        :func:`gpu_registry.own_status` reports whether THIS process's own live
        status explains it (e.g. this server has another model resident while
        loading a second one). A native media runtime this process holds loaded
        (``localm.vram.loaded_native_media_runtimes``) is named before either, one
        that lies on a card this load does not use never."""
        self._named_peer = None
        try:
            from localm.vram import load_card_numbers, loaded_native_media_runtimes
            media = loaded_native_media_runtimes(cards=load_card_numbers())
            if media:
                return (f"this localm server's own {' and '.join(media)} "
                        f"{'is' if len(media) == 1 else 'are'} holding it - "
                        "Unload all on the Models page stops "
                        f"{'it' if len(media) == 1 else 'them'} once no job is running.")
        except Exception:
            pass  # advisory only - fall through to the other holders
        try:
            from localm.config import load_config
            from localm.discover import last_gpu_reading, resolve_load_gpu_index
            from localm import gpu_registry
            idx = resolve_load_gpu_index(load_config(), gpus=last_gpu_reading() or [],
                                         quiet=True)
            peers = gpu_registry.list_gpu_peers()
            holder = next(
                (p for p in peers
                 if p.get("model") and gpu_registry.lies_on(p, {idx})),
                None,
            )
            if holder is not None:
                self._named_peer = {"port": holder.get("port"), "model": holder.get("model")}
                return (f"another LocaLM on this computer (port {holder.get('port')}, "
                        f"'{holder.get('model')}') holds the graphics card.")
            self_entry = gpu_registry.own_status()
            if (self_entry is not None and self_entry.get("model")
                    and gpu_registry.lies_on(self_entry, {idx})):
                return (
                    f"this server's own currently-loaded model "
                    f"'{self_entry.get('model')}' is holding it."
                )
        except Exception:
            pass  # advisory only - fall through to the generic hint
        return "another GPU app is holding memory (ComfyUI, a browser, another model)."

    @staticmethod
    def _bytes_per_token(model_bytes: int) -> int:
        """KV bytes per token, estimated from the model's size class (larger
        models have more layers and wider KV heads; sliding-window models need
        less, so the estimate stays conservative). Shared by _check_vram()'s
        preflight KV-cache estimate and _auto_ctx_max()'s VRAM-derived
        ceiling."""
        return min(max(model_bytes // 100_000, 16_000), 512_000)

    def _kv_bytes_per_token(self) -> int:
        """Per-token KV cost for a sizing decision, best source first.

        1. the LOADED model's own attention accessors
           (``LlamaCpp.kv_bytes_per_token``) - exact, but only exists AFTER a
           load;
        2. this file's own GGUF header (``gguf_kv_bytes_per_token``) - equally
           exact and available BEFORE the load;
        3. ``_bytes_per_token(file size)`` - the size-class heuristic, used
           only for a file whose header cannot be read.

        Steps 2 and 3 are in the instance's ``kv_cache_type`` (f16 when unset);
        step 1 already is. Step 2 is memoised per instance: it reads a bounded
        prefix of the file. Returns 0 for a model that keeps no KV cache at all (a diffusion
        language model, see :meth:`_keeps_no_kv_cache`); never 0 otherwise -
        step 3's floor is 16 KB."""
        if self._keeps_no_kv_cache():
            return 0
        accurate = getattr(getattr(self, "_llm", None), "kv_bytes_per_token", 0)
        if accurate:
            return int(accurate)
        kv_cache_type = getattr(self, "kv_cache_type", None)
        cached = getattr(self, "_gguf_kv_bpt", None)
        if cached is None:
            from localm.model_manager.gguf import gguf_kv_bytes_per_token
            try:
                cached = int(gguf_kv_bytes_per_token(Path(self.model_path), kv_cache_type))
            except Exception as exc:  # contracted not to raise - surface if it does
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf KV-shape probe failed (%s); falling back to the "
                           "size-class estimate", type(exc).__name__)
                cached = 0
            self._gguf_kv_bpt = cached
        if cached:
            return cached
        from localm.kv_cache import kv_bytes_for_type
        return kv_bytes_for_type(self._bytes_per_token(self._model_bytes()), kv_cache_type)

    def _keeps_no_kv_cache(self) -> bool:
        """True for a model llama.cpp creates no KV cache for: a diffusion
        language model, which re-reads its whole canvas every step. True once a
        load reported one (``_diffusion_loaded``); otherwise read from the
        loaded model when there is one, else from the file's
        ``general.architecture`` (memoised per instance)."""
        if getattr(self, "_diffusion_loaded", False) is True:
            return True
        loaded = getattr(getattr(self, "_llm", None), "is_diffusion", None)
        if isinstance(loaded, bool):
            return loaded
        cached = getattr(self, "_no_kv_cache", None)
        if cached is None:
            from localm.model_manager.gguf import (gguf_architecture,
                                                   gguf_is_diffusion_architecture)
            path = getattr(self, "model_path", None)
            cached = bool(path) and gguf_is_diffusion_architecture(
                gguf_architecture(Path(path)))
            self._no_kv_cache = cached
        return cached

    def _check_vram(self) -> None:
        """
        Warn - loudly and with options - when the model is unlikely to fit in
        currently free VRAM, and refuse outright when even a clean, otherwise-
        empty card could not hold weights plus the requested context's KV
        cache (a "can never fit" case, distinct from "something else is using
        the GPU" - freeing VRAM elsewhere would not help).

        ``need`` includes the KV cache for ``self.n_ctx`` - the base context
        size _load_native() actually passes to context creation, regardless of
        ctx_auto (which only governs the growth ceiling, not this initial
        size).

        On a box with an applied multi-GPU split, ``free``/``total`` here are
        the split's COMBINED figures (see _split_free_total_bytes) and the
        refusal wording names the split, not "this GPU".
        """
        # The resolved offload count when load() already picked it, else the
        # configured value.
        gpu_layers = (self.effective_gpu_layers
                      if self.effective_gpu_layers is not None
                      else self.n_gpu_layers)
        if gpu_layers == 0:
            return  # CPU-only run, VRAM is irrelevant
        if getattr(self, "_gpu_placement", None) is not None:
            return  # checked per GPU by the placement (_placement_gpu_layers)
        planned = self._planned_vram(gpu_layers)
        if planned is None:
            return  # can't measure (no torch / no GPU) - nothing useful to say
        need, free, total, split_devices, kv_cache, overhead = planned
        ctx_hint = f"weights + a {self.n_ctx:,}-token KV cache + buffers"
        if total is not None and need > total:
            # On a split box the ceiling exceeded is the split's combined one.
            ceiling = (
                f"the {split_devices} GPUs in the configured split only have "
                f"{total / 1024**3:.1f} GB combined - freeing other VRAM will "
                f"not help, it cannot fit across this split"
                if split_devices >= 2 else
                f"this GPU only has {total / 1024**3:.1f} GB total - freeing "
                f"other VRAM will not help, it cannot fit regardless"
            )
            options = "".join(
                f"    - {label}:  {command}\n"
                for label, command in self._vram_fit_options(
                    total, need, kv_cache, overhead, gpu_layers))
            raise NotEnoughMemoryError(
                f"Context too large for available VRAM: this load needs "
                f"roughly {need / 1024**3:.1f} GB ({ctx_hint}) but "
                f"{ceiling}.\n"
                f"  Options:\n"
                f"{options}"
                f"    - Let localm auto-size GPU offload:  "
                f"localm config n_gpu_layers_auto true\n"
                f"    - Let localm auto-size the context:  "
                f"localm config ctx_auto true\n"
                f"  {_GUI_PLACES_NOTE}",
                detail=f"needs about {need / 1024**3:.1f} GB, the GPU has "
                       f"{total / 1024**3:.1f} GB"
            )
        if free >= need:
            return
        where = (f" across the {split_devices} GPUs in the configured split"
                 if split_devices >= 2 else "")
        # The quoted GB figure can still be the raw, cross-process-blind reading
        # when the device-global correction declined.
        blind_note = ("  [yellow](this reading may not see other processes' "
                      "VRAM use)[/yellow]" if self._free_reading_may_be_blind() else "")
        options = "".join(
            f"    • {label}:  [bold]{command}[/bold]\n"
            for label, command in self._vram_fit_options(
                free, need, kv_cache, overhead, gpu_layers))
        from rich.markup import escape
        console.print(
            f"[yellow]⚠ Low VRAM:[/yellow] this model needs roughly "
            f"[bold]{need / 1024**3:.1f} GB[/bold] ({ctx_hint}) but only "
            f"[bold]{free / 1024**3:.1f} GB[/bold] is free{where}.{blind_note}\n"
            f"  [dim]Likely cause: {escape(self._vram_holder_hint())}[/dim]\n"
            f"  Options:\n"
            f"    • Free VRAM first (close the other app, or POST "
            f"/v1/models/unload on its server)\n"
            f"{options}"
            f"  {_GUI_PLACES_NOTE}\n"
            f"  Continuing anyway - load may be slow or fail."
        )

    def _planned_vram(self, gpu_layers: int) -> Optional[tuple]:
        """``(need, free, total, split_devices, kv_cache, overhead)`` for a load
        that puts *gpu_layers* layers on the GPU, or None when free VRAM cannot
        be read.

        ``free``/``total`` are the COMBINED figures of an applied multi-GPU
        split (``_split_free_total_bytes``, ``split_devices`` its device
        count), else the single-device readings (``split_devices`` 1).
        ``need`` is the VRAM-resident weights (``_effective_model_bytes_for_vram``,
        so without the input-layer tensors and the routed experts this load's
        n_cpu_moe pins; only the offloaded fraction of them below 99 layers),
        plus the KV cache for ``self.n_ctx`` tokens, plus ``overhead``
        (:meth:`_gpu_fixed_bytes`). On one GPU they are the runtime's figures for
        the load (:meth:`_measured_read`) where it answers: ``need`` the device
        bytes of weights, KV cache and compute buffers plus what no breakdown
        shows, ``kv_cache`` the context's, ``overhead`` the rest."""
        free, total, split_devices = self._split_free_total_bytes()
        if free is None:
            free = self._free_vram_bytes()
            if free is None:
                return None
            total = self._total_vram_bytes()
            split_devices = 1   # single-device reading - the flat overhead
        if split_devices == 1 and gpu_layers > 0:
            figures = self._measured_read(gpu_layers, self._load_n_cpu_moe(), int(self.n_ctx),
                                          self.effective_n_ubatch)
            if figures is not None:
                extra = self._measured_extra_bytes(figures.compute)
                return (figures.device + extra, free, total, split_devices,
                        figures.context, figures.compute + extra)
        model_bytes = self._effective_model_bytes_for_vram()
        kv_cache = self.n_ctx * self._kv_bytes_per_token()
        if gpu_layers >= self._DEFAULT_GPU_LAYERS:
            weights = model_bytes
        else:
            layers = self._cached_layer_count() or self._ASSUMED_LAYERS
            weights = int(model_bytes * min(1.0, gpu_layers / layers))
        overhead = self._gpu_fixed_bytes(split_devices)
        return (weights + kv_cache + overhead, free, total, split_devices,
                kv_cache, overhead)

    # Smallest context a "lower the context" suggestion names.
    _FIT_HINT_MIN_CTX = 1024

    def _vram_fit_options(self, budget: int, need: int, kv_cache: int,
                          overhead: int, gpu_layers: int) -> list[tuple[str, str]]:
        """``(label, command)`` suggestions for a load needing *need* bytes of
        a *budget* it exceeds, given its *kv_cache* and *overhead* charges:

        - a context that fits *budget*, rounded down to whole KiB of tokens
          and below the current n_ctx, when one of at least
          ``_FIT_HINT_MIN_CTX`` tokens fits;
        - for a Mixture-of-Experts model loaded with every layer on the GPU,
          the smallest n_cpu_moe that fits *budget*, when one does and it is
          above this load's;
        - the most GPU layers that fit *budget* (``_gpu_layers_fitting``) when
          that is fewer than *gpu_layers* and at least one, else the CPU."""
        options = []
        per_token = self._kv_bytes_per_token() + self._spec_kv_per_token()
        fixed = need - kv_cache - self.n_ctx * self._spec_kv_per_token()
        if per_token > 0 and budget > fixed:
            ctx = ((budget - fixed) // per_token // 1024) * 1024
            ctx = min(ctx, ((self.n_ctx - 1) // 1024) * 1024)
            if ctx >= self._FIT_HINT_MIN_CTX:
                options.append(("Lower the context", f"-c {ctx}"))
        if gpu_layers >= self._DEFAULT_GPU_LAYERS:
            n = self._smallest_fitting_n_cpu_moe(budget, kv_cache, overhead)
            if n is not None and n > self._load_n_cpu_moe():
                options.append(("Keep MoE experts in system RAM",
                                f"localm config n_cpu_moe {n}"))
        layers = self._gpu_layers_fitting(budget, kv_cache, overhead)
        if 0 < layers < gpu_layers:
            options.append(("Offload fewer layers", f"-g {layers}  (or -g 0 for CPU-only)"))
        else:
            options.append(("Run on the CPU", "-g 0"))
        return options

    def _gpu_layers_fitting(self, budget: int, kv_cache: int, overhead: int) -> int:
        """The most layers whose share of the VRAM-resident weights
        (``_effective_model_bytes_for_vram``) fits *budget* beside *kv_cache*
        and *overhead*, over the layer count ``_cached_layer_count`` reads (or
        ``_ASSUMED_LAYERS``). 0 when not even one layer fits."""
        weights = self._effective_model_bytes_for_vram()
        room = budget - kv_cache - overhead
        if room <= 0 or weights <= 0:
            return 0
        layer_count = self._cached_layer_count() or self._ASSUMED_LAYERS
        return max(0, min(layer_count, int(room / weights * layer_count)))

    def _smallest_fitting_n_cpu_moe(self, budget: int, kv: int,
                                    overhead: int) -> Optional[int]:
        """The smallest n_cpu_moe for which every layer on the GPU fits
        *budget* alongside *kv* and *overhead*, or None when no n_cpu_moe makes
        it fit (or the model has no routed experts). Pinning layer i's experts
        frees exactly their bytes (``_moe_expert_bytes_by_layer``)."""
        by_layer = self._moe_expert_bytes_by_layer()
        if not by_layer:
            return None
        weights = self._vram_model_bytes(0)
        for n in range(1, max(by_layer) + 2):
            weights -= by_layer.get(n - 1, 0)
            if weights + kv + overhead <= budget:
                return n
        return None

    def _vram_margin(self) -> int:
        """The dedicated video memory a context must leave free below the
        Windows video memory budget: the ``vram_margin`` this load was given or
        learned since from a crash, at least
        :data:`VRAM_MARGIN_BYTES`. 0 means none was learned: the budget is not
        checked."""
        given = getattr(self, "vram_margin", None)
        return max(VRAM_MARGIN_BYTES, given if isinstance(given, int) else 0)

    def _free_within_budget(self, free: int, total: Optional[int] = None) -> int:
        """*free* bytes, lowered to the Windows video memory budget of the
        adapter whose dedicated memory matches the device's *total* VRAM
        (``gpu_usage.adapter_vram_budget``, read now) less :meth:`_vram_margin`,
        so a load leaves a learned margin free. *free* unchanged when no margin
        was learned or the budget is unknown; never below 0. The bytes it
        lowers *free* by are kept as ``_sizing_margin_held``. Logs a lowering
        at INFO."""
        margin = self._vram_margin()
        if margin <= 0:
            return free
        from localm.gpu_usage import adapter_vram_budget
        budget = adapter_vram_budget(total)
        if not isinstance(budget, int):
            return free
        allowed = max(0, budget - margin)
        if allowed >= free:
            return free
        self._sizing_margin_held = free - allowed
        from localm.debuglog import logger as _dbg
        _dbg.info("gpu sizing: %.2f GB of video memory free, sized against %.2f GB: localm "
                  "keeps %.2f GB free below the %.2f GB Windows video memory budget, learned "
                  "when a context pushed this model out of VRAM", free / 1024 ** 3,
                  allowed / 1024 ** 3, margin / 1024 ** 3, budget / 1024 ** 3)
        return allowed

    def _vulkan_grows(self) -> bool:
        """Whether contexts grow by the rules of the Vulkan runtime on Linux:
        the margin and the copy of :mod:`._vulkan_copy`. Never raises."""
        if not sys.platform.startswith("linux"):
            return False
        from localm.setup_llama.runtime_dir import runtime_in_use
        return runtime_in_use()["backend"] == "vulkan"

    # (share, indexed) of gguf_kv_largest_layer for this model, None until read.
    _largest_kv_layer: Optional[tuple[float, bool]] = None

    def _engine_copy_per_token(self) -> int:
        """Bytes per token of the copy the Vulkan runtime makes of the layer
        with the largest KV cache (:mod:`._vulkan_copy`), on each GPU: twice
        that with a quantised KV cache and a draft source on the GPU, whose
        context makes its own. 0 where no copy is made. Never raises."""
        per_token = self._kv_bytes_per_token() if self._vulkan_grows() else 0
        if per_token <= 0:
            return 0
        from localm.kv_cache import KV_CACHE_F16, f16_bytes_of
        kind = getattr(self, "kv_cache_type", None) or KV_CACHE_F16
        if self._largest_kv_layer is None:
            from localm.model_manager.gguf import gguf_kv_largest_layer
            self._largest_kv_layer = gguf_kv_largest_layer(Path(self.model_path))
        share, indexed = self._largest_kv_layer
        llm = getattr(self, "_llm", None)
        slots = getattr(llm, "n_parallel", None) or getattr(self, "parallel_copies", 1)
        gpus: list = []
        if slots <= 1 and kind == KV_CACHE_F16 and not indexed:
            from . import _loader
            gpus = [str(d.get("description") or "") for d in _loader.gpu_devices_isolated() or []]
        if not _vulkan_copy.makes_copy(slots, kind, indexed, gpus):
            return 0
        copies = 2 if kind != KV_CACHE_F16 and self._spec_kv_per_token() > 0 else 1
        whole = f16_bytes_of(per_token, kind)
        return copies * math.ceil(whole * (share or _vulkan_copy.UNREAD_SHARE))

    def _engine_copy_growth(self, n_ctx: int, live_in_vram: bool = True) -> int:
        """Bytes the Vulkan runtime's copy (:meth:`_engine_copy_per_token`) takes
        on each GPU once a context of *n_ctx* tokens is full, less the one the
        live context made so far (``LlamaCpp.copied_cells``, none unless
        *live_in_vram*), which is freed with it. Never below 0."""
        per_token = self._engine_copy_per_token()
        held = getattr(getattr(self, "_llm", None), "copied_cells", 0) if live_in_vram else 0
        return max(0, _vulkan_copy.copy_bytes(per_token, n_ctx)
                   - _vulkan_copy.copy_bytes(per_token, held if isinstance(held, int) else 0))

    def _check_context_fit(self, n_ctx: int, current_ctx: int = 0,
                           hint: bool = True) -> Optional[bool]:
        """Decide WHERE the KV cache for a context of *n_ctx* tokens must live -
        wired as LlamaCpp's ``vram_check`` hook, consulted by
        ``_prefill_fresh_context()`` before it (re)creates a bigger context.

        Returns True to keep the KV cache in VRAM (``offload_kqv`` - full speed),
        False to place it in SYSTEM RAM (slower, but keeps the FULL context window),
        or None when VRAM is unmeasurable / irrelevant (caller keeps the default,
        VRAM). It NEVER shrinks the window and NEVER raises: when the KV cache does
        not fit free VRAM it moves to RAM and generation runs slower. A genuine
        can't-fit-even-in-RAM case is still surfaced by
        ``_prefill_fresh_context``'s NULL-pointer check on the native context.

        A charge of zero or less (a shrink, or a same-size recreate with the KV
        cache in VRAM and no larger compute buffer) answers True. The only limit
        is the free VRAM read now less what Windows moved of this model out of
        VRAM and less the margin for the engine on Linux
        (:meth:`_free_vram_to_grow`, :func:`grow_fits`); this process's
        Windows video memory budget is not consulted.

        The charge depends on WHERE the currently-resident KV lives. When it is
        in VRAM, only the NET growth is charged: recreation frees that KV back to
        VRAM, and ``free`` was measured with it still resident. When a prior grow
        already moved the KV to system RAM, the GPU holds none, so the FULL target
        is charged. Either way the charge adds the growth of the compute buffer,
        measured for the target before the context is created
        (:meth:`_compute_growth_bytes`); the weights are resident and are not
        charged.

        With *hint* False the once-per-session system-RAM warning is not
        emitted; the answer is the same.
        """
        # Gate on the RESOLVED offload count, not the raw configured
        # n_gpu_layers: a CPU-only auto load (effective 0) still carries
        # n_gpu_layers==99.
        gpu_layers = (self.effective_gpu_layers
                      if self.effective_gpu_layers is not None
                      else self.n_gpu_layers)
        if gpu_layers == 0:
            return None  # CPU-only run: KV already lives in RAM, nothing to decide
        cards = self._split_grow_by_card(n_ctx, current_ctx)
        if cards is not None:
            self._check_compute_held()
            return self._split_grow_fits(n_ctx, cards, hint)
        names = self._split_load_cards()
        if names:
            self._warn_split_unchecked(
                n_ctx, "the memory each of the GPUs this model is split over (%s) needs for "
                "it could not be read from llama.cpp" % ", ".join(names))
            return None
        # Combined split budget first (per-layer KV spreads across the split
        # devices with the weights - see _check_vram). Inside the worker the
        # helper answers (None, None, 0) without probing.
        free = self._free_vram_to_grow(settle=True)
        if free is None:
            return None  # can't measure (no torch / no GPU) - keep the default (VRAM)
        self._check_compute_held()
        parts = self._ctx_grow_charge(n_ctx, current_ctx, gpu_layers)
        if parts is None:
            return None
        kv_charge, per_token, kv_in_ram = parts
        self._compute_target = None
        grows = kv_in_ram or n_ctx > max(int(current_ctx), self.n_ctx)
        compute = self._compute_growth_bytes(n_ctx) if grows else 0
        copy = self._engine_copy_growth(n_ctx, not kv_in_ram) if grows else 0
        charge = kv_charge + compute + copy
        from localm.debuglog import logger as _dbg
        vulkan = self._vulkan_grows()
        in_vram = grow_fits(charge, free, vulkan)
        self._grow_prediction = (int(n_ctx), int(free), int(charge), bool(in_vram))
        if _dbg.isEnabledFor(logging.DEBUG):
            measured = self._compute_target[1] if self._compute_target else None
            from localm.gpu_usage import process_vram_budget
            reading = process_vram_budget()
            _dbg.debug("ctx-grow fit: target=%d free=%d per_token=%d kv=%d compute=%d "
                       "(measured %s) copy=%d charge=%d margin=%d kv_in_ram=%s budget=%s usage=%s "
                       "-> KV in %s",
                       n_ctx, free, per_token, kv_charge, compute, measured, copy, charge,
                       grow_margin(vulkan), kv_in_ram,
                       reading[0] if reading else None, reading[1] if reading else None,
                       "VRAM" if in_vram else "system RAM")
        if in_vram:
            return True
        # The FULL window is kept with the KV cache in system RAM. The hint is
        # emitted once per loaded-model session.
        if hint and not self._ram_kv_hint_shown:
            self._ram_kv_hint_shown = True
            # The quoted GB figure can still be the raw, cross-process-blind
            # reading when the device-global correction declined.
            blind_note = (" (this reading may not see other processes' VRAM use)"
                          if self._free_reading_may_be_blind() else "")
            _dbg.warning(
                "large context (%s tokens): the KV cache does not fit free VRAM "
                "(%s)%s, so it is kept in system RAM and "
                "generation will be slower. Free VRAM or lower n_ctx_max for "
                "full-speed GPU KV cache.",
                f"{n_ctx:,}", _need_words(charge, free, vulkan), blind_note)
        return False

    def _split_load_cards(self) -> list[str]:
        """The GPUs of this load, when there are two or more: the device buffer
        names of llama.cpp's load report (``weight_placement``), or the placement
        this load was given (``gpu_devices``) where that names more, as with a GPU
        that holds the projector alone. [] for a load on one GPU or none."""
        llm = getattr(self, "_llm", None)
        placed = getattr(llm, "weight_placement", None) or []
        names = sorted({str(b.get("backend")) for b in placed
                        if not b.get("is_ram") and b.get("mib", 0) > 0})
        devices = getattr(self, "gpu_devices", None) or []
        if not placed or len(devices) > len(names):
            names = ["llama.cpp device %s" % d.get("slot") for d in devices]
        return names if len(names) >= 2 else []

    _split_unchecked_warned = False
    _split_draft_unread_warned = False
    _split_pushed_unplaced_warned = False

    def _warn_pushed_out_unplaced(self, moved: int, names: list) -> None:
        """One WARNING per load that *moved* bytes Windows holds outside VRAM
        are counted on every GPU of *names*, as the GPU they left is not
        known."""
        if self._split_pushed_unplaced_warned:
            return
        self._split_pushed_unplaced_warned = True
        from localm.debuglog import logger as _dbg
        _dbg.warning(
            "Windows moved %.2f GB of this model out of video memory and the GPU it left "
            "could not be told, so the whole amount is counted on each of %s when a "
            "context grows.", moved / 1024 ** 3, ", ".join(names))

    def _warn_split_unchecked(self, n_ctx: int, why: str) -> None:
        """One WARNING per load that a context growth of a split model was not
        checked against its GPUs' free VRAM, *why* being the reason."""
        if self._split_unchecked_warned:
            return
        self._split_unchecked_warned = True
        from localm.debuglog import logger as _dbg
        _dbg.warning(
            "large context (%s tokens): the context growth was not checked against the "
            "free VRAM of each GPU, because %s. The KV cache stays in VRAM.",
            f"{n_ctx:,}", why)

    def _split_grow_by_card(self, n_ctx: int, current_ctx: int) -> Optional[dict[str, int]]:
        """``{device buffer name: bytes}`` that growing the live context to
        *n_ctx* tokens adds on each GPU, for a load on two or more GPUs; None for any other load or when the runtime's memory
        breakdown (``LlamaCpp.measure_breakdown``) of the target cannot be read.

        Each card is charged its KV cache, recurrent state and compute buffer of
        the target context and of the draft contexts at that size
        (``LlamaCpp.draft_breakdown``), less what it holds now: with the live KV
        cache in VRAM (*current_ctx*, the base n_ctx when larger or not told)
        the same figures for the live context, else the compute buffers of the
        live contexts (``LlamaCpp.live_compute_by_buffer``). A figure that cannot
        be read is taken as holding nothing. When the draft contexts cannot be
        read, their KV bytes per token (:meth:`_spec_kv_per_token`) are charged
        to every card, with one WARNING per load. Never raises."""
        llm = getattr(self, "_llm", None)
        read: Any = getattr(llm, "measure_breakdown", None)
        if not callable(read):
            return None
        from ._measured import is_host_buffer
        from .llama import LlamaCpp
        try:
            got: Any = read(int(n_ctx))
            target = got.figures
            if not target:
                return None
            cards = [name for name, figures in target.items()
                     if not is_host_buffer(name) and any(figures)]
            if not cards or max(len(cards), len(getattr(self, "gpu_devices", None) or [])) < 2:
                return None
            kv_in_ram = getattr(llm, "_offload_kqv", True) is False
            current = max(int(current_ctx), self.n_ctx)
            draft_read: Any = getattr(llm, "draft_breakdown", None)
            draft: Any = draft_read(int(n_ctx)) if callable(draft_read) else {}
            held: dict[str, int] = {}
            live = None
            draft_live: Any = {}
            if kv_in_ram:
                now_read: Any = getattr(llm, "live_compute_by_buffer", None)
                now_held: Any = now_read() if callable(now_read) else None
                held = now_held or {}
            else:
                live_got: Any = read(current)
                live = live_got.figures
                for name, (_lm, ctx_bytes, compute) in (live or {}).items():
                    held[name] = int(ctx_bytes) + int(compute)
                draft_live = draft_read(current) if callable(draft_read) else {}
            unread = draft is None or draft_live is None
            spec = 0
            if unread:
                cells = LlamaCpp.padded_cells(n_ctx) - (
                    0 if live is None else LlamaCpp.padded_cells(current))
                spec = self._spec_kv_per_token() * max(0, cells)
                draft, draft_live = {}, {}
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("per-card context growth not read from the runtime (%s)",
                       type(exc).__name__)
            return None
        if unread and not self._split_draft_unread_warned:
            self._split_draft_unread_warned = True
            from localm.debuglog import logger as _dbg
            _dbg.warning("the memory the draft context needs on each GPU could not be read "
                         "from llama.cpp, so its whole KV cache is counted on every GPU.")
        charges: dict[str, int] = {}
        for name in cards:
            _m, ctx_bytes, compute = target[name]
            need = int(ctx_bytes) + int(compute) + sum((draft or {}).get(name, (0, 0)))
            has = held.get(name, 0) + sum((draft_live or {}).get(name, (0, 0)))
            charges[name] = max(0, need - has) + spec
        return charges

    @classmethod
    def _split_card_reading(cls, names: list
                            ) -> Optional[tuple[dict[str, int], dict[str, str], list]]:
        """``({device name: free bytes}, {device name: PCI id}, [names])`` of the GPUs
        named *names* (llama.cpp's device names, which are also their buffer
        type names), read through the crash-isolated probe daemon
        (``_loader.gpu_devices_isolated``). Where that reading counts only the
        reading process's allocations, each card's free bytes are no more than
        its total less the usage of every process: on Windows from the adapter
        memory counters at the card's PCI address for a Vulkan device
        (:meth:`_wddm_used_by_card`), and from
        ``gpu_usage.device_global_used_bytes`` for a HIP one. Each is lowered by
        what the card's idle video memory budget keeps from a process
        (:meth:`_split_budget_held`). The list names the cards whose usage by
        every process could not be read: their free bytes are the reading
        process's own figure, at most too high. None when any named card is
        missing from the reading or cannot be read. Never raises."""
        try:
            told = cls._driver_split_reading(names)
            if told is not None:
                return told
            from localm.inference.backends.llamacpp import _loader
            inventory = _loader.gpu_devices_isolated()
            if not inventory:
                return None
            by_name = {d.get("name"): d for d in inventory if isinstance(d, dict)}
            found: dict[str, dict] = {}
            for name in names:
                d = by_name.get(name)
                if d is None or not isinstance(d.get("total"), int) or d["total"] <= 0:
                    return None
                if name.startswith("CUDA") and not d.get("free"):
                    return None
                found[name] = d
            pci = {n: str(d.get("device_id") or "") for n, d in found.items()}
            free = {n: max(0, int(d["free"])) for n, d in found.items()}
            from localm.gpu_usage import device_global_used_bytes, raw_reading_is_process_scoped
            used: Optional[dict[str, int]] = {}
            uncounted: list = []
            if sys.platform == "win32" and any(n.startswith("Vulkan") for n in names):
                used = cls._wddm_used_by_card(pci)
                if used is not None:
                    uncounted = [n for n in found if n not in used]
            elif raw_reading_is_process_scoped():
                entries = []
                for d in found.values():
                    address = cls._pci_address(str(d.get("device_id") or ""))
                    if address is not None:
                        entries.append({"index": d["index"], "total": d["total"],
                                        "pci_bus_id": address[0]})
                by_index = device_global_used_bytes(entries)
                used = {n: int(by_index[d["index"]]) for n, d in found.items()
                        if d["index"] in by_index}
                if len(used) < len(found):
                    uncounted = [n for n in found if n not in used]
            if used is None:
                used, uncounted = {}, list(found)
            for n, d in found.items():
                if n in used:
                    free[n] = max(0, min(free[n], int(d["total"]) - used[n]))
                free[n] = max(0, free[n] - cls._split_budget_held(int(d["total"])))
            return free, pci, uncounted
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("per-card free video memory not read (%s)", type(exc).__name__)
            return None

    @classmethod
    def _driver_split_reading(cls, names: list) -> Optional[tuple[dict[str, int], dict[str, str], list]]:
        """:meth:`_split_card_reading` of the CUDA or HIP devices *names* from the drivers of the
        handed-over cards (:func:`_driver_cards_now`), which opens none of them; None when
        they were not handed over with their PCI ids or do not answer."""
        places = [re.fullmatch(r"(?:CUDA|ROCm|HIP)(\d+)", n) for n in names]
        if len(_driver_cards) < 2 or not all(p and int(p[1]) < len(_driver_cards) for p in places):
            return None
        now = _driver_cards_now()
        cards = {n: now[int(p[1])] for n, p in zip(names, places, strict=True) if p} if now else {}
        if not cards or not all(c.get("device_id") for c in cards.values()):
            return None
        return ({n: max(0, int(c["free"]) - cls._split_budget_held(int(c["total"]))) for n, c in cards.items()},
                {n: str(c["device_id"]) for n, c in cards.items()}, [])

    @staticmethod
    def _pci_address(device_id: str) -> Optional[tuple[int, int, int]]:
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

    @classmethod
    def _wddm_used_by_card(cls, pci: dict) -> Optional[dict[str, int]]:
        """``{device name: bytes}`` of video memory every process holds on each
        card of *pci* (``{device name: PCI id}``), from Windows' adapter memory
        counters of the adapter at that PCI address. A card with no such adapter
        or counter is left out; None when the counters cannot be read at all."""
        from localm.gpu_usage import adapter_memory_usage
        rows = adapter_memory_usage()
        if not rows:
            return None
        addresses = cls._adapter_pci_addresses()
        used: dict[str, int] = {}
        for name, device_id in pci.items():
            address = cls._pci_address(device_id)
            mine = [int(r.get("dedicated", 0)) for r in rows
                    if address is not None and addresses.get(r.get("luid")) == address]
            if mine:
                used[name] = sum(mine)
        return used

    @staticmethod
    def _split_budget_held(total: int) -> int:
        """The bytes of a card of *total* video memory that Windows' idle video
        memory budget keeps from one process (``gpu_usage.adapter_idle_budget``);
        0 off Windows or when that budget cannot be read."""
        from localm.gpu_usage import adapter_idle_budget
        from localm.inference.backends.llamacpp import _loader
        reading = adapter_idle_budget(total, remote=_loader.adapter_budgets_isolated)
        return 0 if reading is None else max(0, total - reading.budget)

    # Seconds one per-card reading answers further checks of the same live context.
    _SPLIT_READING_TTL_S = 2.0
    _split_reading_kept: Optional[tuple] = None

    def _split_cards_now(self, names: list) -> Optional[tuple]:
        """:meth:`_split_card_reading` of *names*, kept for
        :data:`_SPLIT_READING_TTL_S` seconds while the live context is the same
        one. A failed reading is kept the same way."""
        llm = getattr(self, "_llm", None)
        key = (tuple(names), getattr(llm, "_ctx_ptr", None),
               getattr(llm, "_ctx_capacity", None), getattr(llm, "_offload_kqv", None))
        kept = self._split_reading_kept
        if (kept is not None and kept[0] == key
                and time.monotonic() - kept[1] < self._SPLIT_READING_TTL_S):
            return kept[2]
        reading = self._split_card_reading(names)
        self._split_reading_kept = (key, time.monotonic(), reading)
        return reading

    def _vram_pushed_out_by_adapter(self, settle: bool = False) -> dict:
        """``{adapter LUID: bytes}`` of :meth:`_vram_pushed_out` on each adapter.
        {} here; the GGUF worker answers it from its own readings."""
        return {}

    @staticmethod
    def _adapter_pci_addresses() -> dict:
        """``{adapter LUID: (bus, device, function)}`` of the Windows graphics
        adapters that have a PCI address; {} when they cannot be listed."""
        from localm.media.sdcpp import gpureset
        try:
            adapters = gpureset.Host().adapters()
        except OSError:
            return {}
        return {a.luid: (a.bus, a.device, a.function) for a in adapters
                if a.luid and a.bus is not None}

    def _split_pushed_out(self, names: list, pci: dict) -> dict[str, int]:
        """The bytes of :meth:`_vram_pushed_out` on each of the cards *names*
        (*pci* their PCI ids). What Windows moved out of an adapter is counted
        on the card at that adapter's PCI address, on no card when the address
        is another one, and on every card when the adapter's address is not
        known."""
        by_adapter = self._vram_pushed_out_by_adapter(True)
        if not by_adapter:
            total = int(self._vram_pushed_out(True) or 0)
            if total > 0:
                self._warn_pushed_out_unplaced(total, names)
            return {n: total for n in names}
        out = {n: 0 for n in names}
        if not any(by_adapter.values()):
            return out
        addresses = self._adapter_pci_addresses()
        cards = {n: a for n in names
                 if (a := self._pci_address(pci.get(n, ""))) is not None}
        for luid, moved in by_adapter.items():
            address = addresses.get(luid)
            on = [n for n in names if address is not None and cards.get(n) == address]
            if not on and (address is None or len(cards) < len(names)):
                on = list(names)
                if moved > 0:
                    self._warn_pushed_out_unplaced(int(moved), names)
            for name in on:
                out[name] += int(moved)
        return out

    def _split_grow_fits(self, n_ctx: int, charges: dict[str, int],
                         hint: bool = True) -> Optional[bool]:
        """:meth:`_check_context_fit` for a load spread over several GPUs:
        True when every card's growth (*charges*, :meth:`_split_grow_by_card`,
        plus the Vulkan runtime's copy, :meth:`_engine_copy_growth`) fits that card's free VRAM (:meth:`_split_cards_now`) less what Windows
        moved of this model out of that card (:meth:`_split_pushed_out`) by
        :func:`grow_fits`, False
        when any card's does not, with the once-per-session system-RAM warning
        naming that card unless *hint* is False. None, with one WARNING per
        load, when a card's free VRAM cannot be read, or when every card fits
        but what other programs hold on one of them cannot be read."""
        from localm.debuglog import logger as _dbg
        names = sorted(charges)
        reading = self._split_cards_now(names)
        if reading is None:
            self._warn_split_unchecked(
                n_ctx, "the free VRAM of each GPU this model is split over (%s) could not "
                "be read" % ", ".join(names))
            return None
        free, pci, uncounted = reading
        out = self._split_pushed_out(names, pci)
        room = {n: max(0, free[n] - out[n]) for n in names}
        vulkan = self._vulkan_grows()
        copy = self._engine_copy_growth(
            n_ctx, getattr(getattr(self, "_llm", None), "_offload_kqv", True) is not False)
        charges = {n: c + copy if c > 0 else c for n, c in charges.items()}
        short = [n for n in names if not grow_fits(charges[n], room[n], vulkan)]
        in_vram = not short
        self._grow_prediction = (int(n_ctx), int(sum(room.values())),
                                 int(sum(charges.values())), bool(in_vram))
        _dbg.debug("ctx-grow fit per card: target=%d margin=%d copy=%d %s -> KV in %s", n_ctx,
                   grow_margin(vulkan), copy,
                   " ".join(f"{n}:charge={charges[n]},free={free[n]},pushed_out={out[n]}"
                            for n in names),
                   "VRAM" if in_vram else "system RAM")
        if in_vram:
            if uncounted:
                self._warn_split_unchecked(
                    n_ctx, "what other programs hold on %s could not be read"
                    % ", ".join(uncounted))
                return None
            return True
        if hint and not self._ram_kv_hint_shown:
            self._ram_kv_hint_shown = True
            first = short[0]
            _dbg.warning(
                "large context (%s tokens): the KV cache does not fit free VRAM on %s "
                "(%s on that GPU), so it is kept in system RAM "
                "and generation will be slower. Free VRAM or lower n_ctx_max for "
                "full-speed GPU KV cache.",
                f"{n_ctx:,}", first, _need_words(charges[first], room[first], vulkan))
        return False

    def log_grow_outcome(self, n_ctx: int) -> None:
        """At DEBUG, log the free VRAM read now beside what the last
        :meth:`_check_context_fit` predicted for a context of *n_ctx* tokens:
        ``ctx-grow outcome: target free_before charge predicted_free_after
        free_after`` (``free_after`` is -1 when it cannot be measured). Does
        nothing when no prediction for *n_ctx* is kept. The free reading runs
        the isolated probe; never raises."""
        prediction = getattr(self, "_grow_prediction", None)
        if not prediction or prediction[0] != int(n_ctx):
            return
        from localm.debuglog import logger as _dbg
        _target, free, charge, in_vram = prediction
        after = self._free_vram_bytes()
        logged = getattr(getattr(self, "_llm", None), "compute_buffer_bytes", lambda: None)()
        _dbg.debug("ctx-grow outcome: target=%d kv_in_vram=%s free_before=%d charge=%d "
                   "predicted_free_after=%d free_after=%d compute_logged=%s", n_ctx, in_vram,
                   free, charge, free - charge, after if after is not None else -1, logged)

    def _ctx_grow_charge(self, n_ctx: int, current_ctx: int,
                         gpu_layers: int, measure: bool = True
                         ) -> Optional[tuple[int, int, bool]]:
        """``(kv_charge, per_token, kv_in_ram)`` for growing the live context to
        *n_ctx* tokens with *gpu_layers* layers on the GPU: the bytes of KV
        cache that must newly land in VRAM (the compute buffer is
        :meth:`_compute_growth_bytes`), the KV bytes per token charged, and
        whether the live KV cache is in system RAM. None when the model keeps
        no per-token KV on the GPU.

        The charge depends on WHERE the live KV lives (the recreate frees it
        first): in VRAM, only the NET growth over *current_ctx* is charged; in
        system RAM, the FULL target is. *current_ctx* 0 means not told, and the
        base n_ctx stands in.

        The figures are the runtime's own for the contexts involved
        (:meth:`_ctx_grow_measured`) where the loaded model can read them; else
        the estimate: the KV bytes per token of the layers on the GPU. With
        *measure* False no context is created to read them."""
        measured = self._ctx_grow_measured(n_ctx, current_ctx, measure)
        if measured is not None:
            return measured
        # Only the offloaded layers keep their KV in VRAM, so a partial load is
        # charged only its GPU share.
        per_token = self._kv_bytes_per_token()
        if gpu_layers < self._DEFAULT_GPU_LAYERS:
            layers = self._cached_layer_count() or self._ASSUMED_LAYERS
            per_token = int(per_token * min(1.0, gpu_layers / layers))
        per_token += self._spec_kv_per_token()
        if per_token <= 0:
            return None
        kv_in_ram = getattr(self._llm, "_offload_kqv", True) is False
        current = max(int(current_ctx), self.n_ctx)
        charge = n_ctx * per_token if kv_in_ram else (n_ctx - current) * per_token
        return charge, per_token, kv_in_ram

    def _ctx_grow_measured(self, n_ctx: int, current_ctx: int,
                           measure: bool = True
                           ) -> Optional[tuple[int, int, bool]]:
        """:meth:`_ctx_grow_charge` from the runtime's memory breakdown of a
        context of *n_ctx* cells and of the live one (``LlamaCpp.measure_breakdown``:
        KV cache and recurrent state on the device, of the layers that are on
        it), plus the draft context's KV cache per token. With *measure* False
        the figures come from the breakdowns already read
        (``LlamaCpp.context_bytes_estimate``). Cell counts are llama.cpp's
        padded ones (``LlamaCpp.padded_cells``). None when the loaded model
        cannot be asked, a read fails, fewer than two sizes were read for an
        estimate, or the model keeps no KV cache on the device; the caller
        then charges its estimate. Never raises."""
        llm = getattr(self, "_llm", None)
        read: Any = getattr(llm, "measure_breakdown" if measure
                            else "context_bytes_estimate", None)
        if not callable(read):
            return None
        from . import _measured
        from .llama import LlamaCpp
        kv_in_ram = getattr(llm, "_offload_kqv", True) is False
        current = max(int(current_ctx), self.n_ctx)
        def context_bytes(cells: int) -> Optional[int]:
            got: Any = read(cells)
            if not measure:
                return got
            if got.figures is None:
                return None
            return _measured.device_figures(got.figures).context
        try:
            target_bytes = context_bytes(int(n_ctx))
            live_bytes = 0 if kv_in_ram else context_bytes(current)
            if target_bytes is None or live_bytes is None:
                return None
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("context growth not read from the runtime (%s)", type(exc).__name__)
            return None
        cells = (LlamaCpp.padded_cells(n_ctx)
                 - (0 if kv_in_ram else LlamaCpp.padded_cells(current)))
        charge = max(0, target_bytes - live_bytes)
        if charge <= 0 or cells <= 0:
            return None
        spec = self._spec_kv_per_token()
        return charge + spec * cells, charge // cells + spec, kv_in_ram

    def _compute_growth_bytes(self, n_ctx: int, measure: bool = True) -> int:
        """Bytes the compute buffer of a context of *n_ctx* tokens adds to the
        live context's: the buffer llama.cpp reserves for *n_ctx* cells,
        measured before the context is created (``LlamaCpp.measure_compute_buffer``),
        less the one measured the same way for the live context's cells while its
        KV cache is in VRAM, else less the live context's logged one (all of the
        target when that was not logged). What the video memory guard let be
        created outside video memory, and the free figure does not already leave
        out, is no part of the live one (the MoE expert cache is not counted).
        Never below 0. With *measure* False it creates no measuring context when
        the sizes measured so far give an estimate
        (``LlamaCpp.compute_buffer_estimate``). 0 when the target cannot be
        measured, with one WARNING per load: the charge is then the KV cache
        alone. Never raises."""
        llm = getattr(self, "_llm", None)
        measure_fn = getattr(llm, "measure_compute_buffer", None)
        if not callable(measure_fn):
            return 0
        target: Optional[int]
        live: Optional[int]
        try:
            estimate = getattr(llm, "compute_buffer_estimate", None)

            def size(cells: int):
                found = estimate(cells) if not measure and callable(estimate) else None
                return measure_fn(cells) if found is None else found

            found = size(int(n_ctx))
            target = found if isinstance(found, int) else None
            cells = getattr(llm, "_ctx_capacity", None)
            now = (size(cells) if target is not None and isinstance(cells, int) and cells > 0
                   and getattr(llm, "_offload_kqv", True) is not False else None)
            if not isinstance(now, int):
                now = getattr(llm, "compute_buffer_bytes", lambda: None)()
            live = now if isinstance(now, int) else None
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("compute buffer of the %d-token context not measured (%s)",
                       n_ctx, type(exc).__name__)
            target, live = None, None
        moe = getattr(llm, "moe_cache_bytes", 0)

        def compute_outside(name: str) -> Optional[int]:
            refused = getattr(llm, name, None)
            if not isinstance(refused, int):
                return None
            # A refused buffer of the MoE expert cache's size is that cache.
            is_cache = (isinstance(moe, int) and moe > 0
                        and abs(refused - moe) <= _REFUSED_CACHE_SLACK_BYTES)
            return 0 if is_cache else refused

        outside = compute_outside("_born_outside") or 0
        at_load = compute_outside("_born_outside_at_baseline")
        if at_load is not None:
            # What was born outside after the load's shared memory reading is
            # already taken off the free figure (_vram_pushed_out).
            outside = min(outside, at_load)
        if live is not None:
            live = max(0, live - outside)
        if target is None:
            if not self._compute_unmeasured_warned:
                self._compute_unmeasured_warned = True
                from localm.debuglog import logger as _dbg
                _dbg.warning(
                    "The compute buffer of a larger context could not be measured before "
                    "it is created (llama.cpp reported none for a metadata-only handle "
                    "of this model), so a context growth is charged its KV cache alone.")
            return 0
        self._compute_target = (int(n_ctx), int(target))
        return max(0, int(target) - int(live or 0))

    _compute_unmeasured_warned = False
    _compute_target: Optional[tuple[int, int]] = None

    # Bounds for VRAM-derived context ceilings
    _AUTO_CTX_MIN = 4096
    _AUTO_CTX_MAX = 65536
    _AUTO_CTX_FALLBACK = 16384   # no GPU visibility - match common practice

    def _auto_ctx_max(self, capped: bool = True,
                      split_budget: Optional[tuple[int, int]] = None) -> int:
        """
        Derive a context ceiling from available resources.

        Budget = free VRAM - model weights - fixed overhead - the projector
        (:meth:`_projector_vram_bytes`) - the configured embedder's expected
        footprint (see embedder_ctx_reservation_bytes).
        The KV cost per token is estimated from the model's size class
        (larger models have more layers and wider KV heads; sliding-window
        models need less, so the estimate stays conservative). A draft source
        whose KV cache is sized to the main context (the MTP draft context, a
        draft model on the GPU) adds its KV bytes per token to that cost. The
        result is clamped to a sane range and rounded to whole KiB of tokens,
        and is never below :meth:`_ctx_reserve_tokens` (a window past what fits
        VRAM keeps its KV cache in system RAM, see ``_check_context_fit``).

        The reservation applies HERE only, not in _auto_gpu_layers: chat
        weights keep VRAM priority and the context window is the flexible
        resource.

        ``capped`` applies the _AUTO_CTX_MAX safety clamp on top of the crude
        KV estimate. It is lifted only when the user explicitly asked for an
        unlimited ceiling (n_ctx_max=0): then "auto" means the full VRAM-derived
        budget. The floor (_AUTO_CTX_MIN, the reserved window) always applies.

        On an applied multi-GPU split the budget starts from the split's
        COMBINED free VRAM (see _split_free_total_bytes), and the embedder
        reservation is deducted from that combined budget - a GPU-placed
        embedder is itself tensor-split across the same devices, so its
        footprint draws on the combined pool.

        ``split_budget`` = ``(free, devices)``, when given, replaces that
        reading: the free VRAM summed over the devices the load uses and how
        many there are (the implicit split fit's kept devices).

        The budget follows where llama.cpp puts the KV cache
        (:meth:`_kv_vram_share`): a load with every layer on the GPU is sized
        from free VRAM alone as above; a load with no layer on the GPU (or with
        ``runtime_has_no_gpu`` set: the native runtime ships no GPU backend)
        from free system RAM alone, without reading VRAM; a partial offload from both, each
        share against its own memory, and the smaller window wins. See
        :meth:`_auto_ctx_sized`.
        """
        return self._auto_ctx_sized(capped=capped, split_budget=split_budget)[0]

    def _ctx_gpu_layers(self) -> int:
        """The n_gpu_layers this load uses: ``effective_gpu_layers`` once
        resolved, else the configured ``n_gpu_layers`` (99 when absent)."""
        gpu_layers = getattr(self, "effective_gpu_layers", None)
        if gpu_layers is None:
            gpu_layers = getattr(self, "n_gpu_layers", None)
        return self._DEFAULT_GPU_LAYERS if gpu_layers is None else int(gpu_layers)

    def _kv_shares(self, gpu_layers: int) -> tuple[float, float]:
        """``(vram, ram)``: the shares of this load's KV cache llama.cpp places
        in VRAM and in system RAM with *gpu_layers* on the GPU. ``(1, 0)`` when
        every layer is offloaded (99 or more, or negative), ``(0, 1)`` for 0,
        else the repeating blocks at or above ``n_layer + 1 - gpu_layers`` over
        the block count for VRAM and the rest for RAM. When the block count is
        unknown (:meth:`_cached_layer_count` None) the VRAM share is estimated
        from ``_ASSUMED_LAYERS`` and the RAM share is 1."""
        if gpu_layers < 0 or gpu_layers >= self._DEFAULT_GPU_LAYERS:
            return 1.0, 0.0
        if gpu_layers == 0:
            return 0.0, 1.0
        layers = self._cached_layer_count()
        if not layers:
            return min(1.0, (gpu_layers - 1) / self._ASSUMED_LAYERS), 1.0
        vram = min(layers, gpu_layers - 1) / layers
        return vram, 1.0 - vram

    def _ram_ctx_tokens(self, gpu_layers: int, ram_per_token: int) -> Optional[int]:
        """Tokens of context whose system-RAM share (*ram_per_token* bytes each)
        fits available system RAM (``sysstats.system_ram``) beside the weights a
        load with *gpu_layers* on the GPU keeps there
        (:meth:`_cpu_held_weight_bytes`, the whole file when that count fails,
        plus :meth:`_cpu_draft_weight_bytes` and :meth:`_cpu_projector_bytes`;
        with no block on the GPU also the
        recurrent state) and :data:`CTX_RAM_MARGIN_BYTES`, and never fewer
        than fit beside the weights without the headroom, up to
        ``_AUTO_CTX_FALLBACK``, so the answer never falls as available RAM
        rises. 0 when the weights alone leave no room; None when available RAM
        cannot be read."""
        from localm.sysstats import system_ram
        _total, available = system_ram()
        if available is None:
            return None
        held = self._cpu_held_weight_bytes(gpu_layers)
        if held is None:
            held = self._model_bytes()
        held += self._cpu_draft_weight_bytes(gpu_layers > 0)
        held += self._cpu_projector_bytes(gpu_layers > 0)
        if gpu_layers <= 1:
            held += self._recurrent_state_vram_bytes()
        per_token = max(1, ram_per_token)
        spare = max(0, available - held)
        return max((spare - CTX_RAM_MARGIN_BYTES) // per_token,
                   min(spare // per_token, self._AUTO_CTX_FALLBACK))

    def _spill_ctx_tokens(self, gpu_layers: int) -> Optional[int]:
        """Tokens of context whose WHOLE KV cache, the draft source's KV bytes
        per token included, fits available system RAM beside the weights a load
        with *gpu_layers* on the GPU keeps there (:meth:`_ram_ctx_tokens`): the
        window a context reaches with its KV cache in system RAM. None when
        available RAM cannot be read or the model keeps no KV per token."""
        per_token = self._kv_bytes_per_token() + self._spec_kv_per_token()
        if per_token <= 0:
            return None
        return self._ram_ctx_tokens(gpu_layers, per_token)

    def _host_kv_bytes(self, n_ctx: int, offload_kqv: bool) -> int:
        """Bytes of system RAM the KV cache of an *n_ctx*-token context takes:
        the whole KV cache and the draft source's KV when *offload_kqv* is
        False, no layer is on the GPU or the runtime has no GPU backend
        (``runtime_has_no_gpu``), else the share of the layers left on the CPU
        (:meth:`_kv_shares`); and in every case the KV cache of a draft model
        kept in system RAM (:meth:`_spec_kv_ram_per_token`)."""
        if n_ctx <= 0:
            return 0
        per_token = self._kv_bytes_per_token()
        draft_ram = int(n_ctx) * self._spec_kv_ram_per_token()
        gpu_layers = self._ctx_gpu_layers()
        if not offload_kqv or gpu_layers == 0 or getattr(self, "runtime_has_no_gpu", False):
            return int(n_ctx) * (per_token + self._spec_kv_per_token()) + draft_ram
        vram, _ram = self._kv_shares(gpu_layers)
        return int(n_ctx) * (per_token - int(per_token * vram)) + draft_ram

    def _weights_to_bring_in(self) -> int:
        """Bytes of memory-mapped weights computed in system RAM that are not
        resident yet and take RAM once they are read: as the worker last
        reported them (``live_context`` ``weights_to_load``), 0 when it did
        not. The worker measures them (``GgufWorker._weights_to_bring_in``)."""
        context = getattr(self, "live_context", None)
        value = context.get("weights_to_load") if isinstance(context, dict) else None
        return int(value) if isinstance(value, int) and value > 0 else 0

    def ram_holds_context(self, n_ctx: int, offload_kqv: bool, carried_tokens: int,
                          current_ctx: int, current_offload_kqv: bool) -> str:
        """Whether available system RAM holds a new context of *n_ctx* tokens
        whose KV cache is placed by *offload_kqv*, replacing a live context of
        *current_ctx* tokens placed by *current_offload_kqv* (0 when there is
        none; its RAM share is freed by the replacement), with a host copy of
        *carried_tokens* tokens of KV state taken before the free and released
        after it. Charged: the copy plus the growth of the RAM share
        (:meth:`_host_kv_bytes`), against available RAM
        (:func:`ram_reading`) less the memory-mapped weights still to be read
        (:meth:`_weights_to_bring_in`) and :data:`CTX_RAM_MARGIN_BYTES`,
        never below 0: a recreate that charges nothing always fits.

        Returns ``"fits"``, ``"fits_without_carry"`` (only the copy does not
        fit) or ``"no"``. ``"fits"`` when available RAM cannot be read. Never
        raises."""
        try:
            _total, available = ram_reading()
        except Exception as exc:  # contracted not to raise - surface if it does
            from localm.debuglog import logger as _dbg
            _dbg.warning("ctx RAM check: reading system RAM raised %s", type(exc).__name__)
            return "fits"
        if available is None:
            return "fits"
        room = max(0, int(available) - self._weights_to_bring_in() - CTX_RAM_MARGIN_BYTES)
        growth = max(0, self._host_kv_bytes(n_ctx, offload_kqv)
                     - self._host_kv_bytes(current_ctx, current_offload_kqv))
        copy = max(0, int(carried_tokens)) * (self._kv_bytes_per_token()
                                              + self._spec_kv_per_token()
                                              + self._spec_kv_ram_per_token())
        if growth + copy <= room:
            return "fits"
        if growth <= room:
            return "fits_without_carry"
        return "no"

    def _check_compute_held(self) -> int:
        """Bytes of the live context's compute buffer that llama.cpp released
        below the size its creation logged (``LlamaCpp.compute_buffer_released``),
        logged at WARNING from ``COMPUTE_RELEASED_WARN_BYTES`` and at DEBUG below
        it: the growth checks count the logged size
        as held, so released bytes read as free VRAM until the next larger batch
        takes them back. 0 without a model or a reading. Never raises."""
        llm = getattr(self, "_llm", None)
        try:
            fn = getattr(llm, "compute_buffer_released", None)
            got = fn() if callable(fn) else 0
        except Exception:
            return 0
        if not isinstance(got, int) or got <= 0:
            return 0
        from localm.debuglog import logger
        if got < COMPUTE_RELEASED_WARN_BYTES:
            logger.debug("context: the compute buffer holds %d bytes less than llama.cpp "
                         "reserved for it at creation", got)
            return got
        logger.warning("context: the compute buffer holds %d MiB less than llama.cpp "
                       "reserved for it at creation; free video memory reads that much "
                       "too high until the next prompt batch takes it back", got >> 20)
        return got

    def _vram_pushed_out(self, settle: bool = False) -> int:
        """Bytes of the loaded model's video memory Windows holds in shared
        system memory now instead of VRAM, read settled with *settle*. 0
        here; the GGUF worker answers it from its own readings."""
        return 0

    # GPUs the last _free_vram_to_grow reading is summed over.
    _grow_devices = 1

    def _free_vram_to_grow(self, settle: bool = False) -> Optional[int]:
        """Free VRAM a live context may grow into: the split budget first,
        else :meth:`_free_vram_bytes`, less :meth:`_vram_pushed_out` (read
        settled with *settle*; at least 0). None when free VRAM cannot be
        read. Logs the subtraction at DEBUG when something is pushed out."""
        free, _total, devices = self._split_free_total_bytes()
        self._grow_devices = max(1, int(devices or 1)) if free is not None else 1
        if free is None:
            free = self._free_vram_bytes()
        if free is None:
            return None
        out = int(self._vram_pushed_out(settle) or 0)
        if out > 0:
            from localm.debuglog import logger as _dbg
            _dbg.debug("free-vram to grow: %d free less %d of this model pushed out of "
                       "VRAM = %d", int(free), out, max(0, int(free) - out))
        return max(0, int(free) - out)

    def _vram_window_now(self, live_n_ctx: int, live_offload_kqv: bool) -> Optional[int]:
        """The largest context, in whole KiB of tokens, that the context-growth
        gate (:meth:`_check_context_fit`) would place with its KV cache in VRAM
        now, grown from a live context of *live_n_ctx* tokens placed by
        *live_offload_kqv*: the charge of growing to it
        (:meth:`_ctx_grow_charge` for that window; the whole KV cache when the
        live one is in system RAM) plus the compute buffer growth measured for
        it (:meth:`_compute_growth_bytes`) and the growth of the Vulkan runtime's
        copy (:meth:`_engine_copy_growth`), that and the margin once for each GPU
        the free figure is summed over, within the free VRAM read now less
        what Windows moved of this model out of VRAM (:meth:`_free_vram_to_grow`,
        :func:`grow_fits`). The first window tried is the free VRAM less
        :func:`grow_margin` over the bytes per token; one that does not fit is lowered by
        its excess over those bytes, at most four times, and *live_n_ctx* is
        answered when none fits. None with no layer on a GPU, when free VRAM
        cannot be read or when the model keeps no per-token KV on the GPU."""
        gpu_layers = self._ctx_gpu_layers()
        if gpu_layers == 0:
            return None
        free = self._free_vram_to_grow()
        if free is None:
            return None
        parts = self._ctx_grow_charge(int(live_n_ctx), int(live_n_ctx), gpu_layers,
                                      measure=False)
        if parts is None:
            return None
        per_token = parts[1]
        live = int(live_n_ctx)
        base = live if live_offload_kqv else 0
        vulkan = self._vulkan_grows()
        gpus = self._grow_devices
        free = max(0, int(free) - (gpus - 1) * grow_margin(vulkan))
        room = max(0, free - grow_margin(vulkan))
        per_token += self._engine_copy_per_token() * gpus
        window = ((base + room // per_token) // 1024) * 1024
        for _ in range(4):
            if window <= live:
                return max(0, window)
            grown = self._ctx_grow_charge(window, live, gpu_layers, measure=False)
            if grown is None:
                return None
            kv_charge, _per_token, charged_whole = grown
            if not live_offload_kqv and not charged_whole:
                kv_charge += live * parts[1]
            charge = (kv_charge + self._compute_growth_bytes(window, measure=False)
                      + self._engine_copy_growth(window, live_offload_kqv) * gpus)
            if grow_fits(charge, int(free), vulkan):
                return window
            over = charge - room
            window = ((window - (over + per_token - 1) // per_token) // 1024) * 1024
        return live

    def live_ctx_ceiling(self, live_n_ctx: int, live_offload_kqv: bool) -> Optional[int]:
        """The automatic context ceiling of a loaded model now, with a live
        context of *live_n_ctx* tokens placed by *live_offload_kqv*: with a
        layer on a GPU, the larger of the window VRAM holds now
        (:meth:`_vram_window_now`; :attr:`ctx_vram_window` when free VRAM
        cannot be read) and the window
        whose whole KV cache, the
        draft source's included, fits the available system RAM plus the RAM the
        live context's KV cache already takes (:meth:`_host_kv_bytes`), less
        the memory-mapped weights still to be read (:meth:`_weights_to_bring_in`)
        and :data:`CTX_RAM_MARGIN_BYTES`, rounded down to whole KiB of tokens, at
        most the model's trained window and never below *live_n_ctx*; with no
        layer on a GPU (or ``runtime_has_no_gpu``), that system-RAM window
        alone. None without ``ctx_auto``,
        without :attr:`ctx_vram_window`, when available RAM cannot be read, or
        when the model keeps no KV per token. Sets :attr:`ctx_vram_now` to the
        VRAM window, None with no layer on a GPU."""
        if not getattr(self, "ctx_auto", False) or self.ctx_vram_window is None:
            return None
        per_token = (self._kv_bytes_per_token() + self._spec_kv_per_token()
                     + self._spec_kv_ram_per_token())
        if per_token <= 0:
            return None
        _total, available = ram_reading()
        if available is None:
            return None
        room = (int(available) + self._host_kv_bytes(live_n_ctx, live_offload_kqv)
                - self._weights_to_bring_in() - CTX_RAM_MARGIN_BYTES)
        spill = (max(0, room) // per_token // 1024) * 1024
        on_gpu = (self._ctx_gpu_layers() != 0
                  and not getattr(self, "runtime_has_no_gpu", False))
        if on_gpu:
            vram = self._vram_window_now(live_n_ctx, live_offload_kqv)
            if vram is None:
                vram = int(self.ctx_vram_window)
            self.ctx_vram_now = vram
            ceiling = max(vram, spill)
        else:
            self.ctx_vram_now = None
            ceiling = spill
        trained = self._trained_ctx()
        if trained:
            ceiling = min(ceiling, trained)
        return max(int(live_n_ctx), ceiling)

    # The window the last automatic ceiling found for the KV cache where the
    # load places it, before the system-RAM window was compared
    # (_ceiling_past_vram); None before any.
    ctx_vram_window: Optional[int] = None
    # The window VRAM holds, as live_ctx_ceiling last worked it out.
    ctx_vram_now: Optional[int] = None
    # Where the automatic ceiling of this load came from, for _say_ctx_window.
    _ctx_source: Optional[str] = None

    def _say_ctx_window(self, tokens: Optional[int]) -> None:
        """Print the automatic context ceiling *tokens* of the loaded model and
        which memory it comes from. With a VRAM window reported by the worker
        (``live_context`` ``ctx_in_vram``) that is the window the growth gate
        grants in VRAM; without one, the source of the ceiling sized before the
        load. Prints nothing with ctx_auto off or no ceiling."""
        source = self._ctx_source if getattr(self, "ctx_auto", False) else None
        if not source or not tokens:
            return
        context = getattr(self, "live_context", None)
        vram = context.get("ctx_in_vram") if isinstance(context, dict) else None
        if isinstance(vram, int):
            source = source.removesuffix(", past it in free RAM")
            if tokens > vram:
                source += f" up to {vram:,}, past it in free RAM"
        console.print(f"[dim]  ctx auto : window may grow to {tokens:,} tokens "
                      f"({source})[/dim]")

    def _ceiling_past_vram(self, window: int, gpu_layers: int,
                           source: str) -> tuple[int, str]:
        """``(ceiling, source)`` for an automatic ceiling whose KV cache, where
        the load places it, holds *window* tokens: the larger of *window* and
        the window whose whole KV cache fits free system RAM
        (:meth:`_spill_ctx_tokens` for *gpu_layers*, rounded down to whole KiB
        of tokens; compared only when *gpu_layers* puts a layer on the GPU),
        at most the model's trained window (:meth:`_trained_ctx`) and never
        below ``n_ctx``. *source* gets ``", past it in free RAM"`` when the
        system-RAM window is the larger. Sets :attr:`ctx_vram_window` to
        *window*."""
        self.ctx_vram_window = int(window)
        ceiling = int(window)
        on_gpu = gpu_layers != 0 and not getattr(self, "runtime_has_no_gpu", False)
        spill = self._spill_ctx_tokens(gpu_layers) if on_gpu else None
        if spill is not None and (spill // 1024) * 1024 > ceiling:
            ceiling = (spill // 1024) * 1024
            source += ", past it in free RAM"
        trained = self._trained_ctx()
        if trained:
            ceiling = max(int(self.n_ctx), min(ceiling, trained))
        return ceiling, source

    def _auto_ctx_sized(self, capped: bool = True,
                        split_budget: Optional[tuple[int, int]] = None
                        ) -> tuple[int, str]:
        """``(ceiling, source)``: the ctx_auto ceiling (see :meth:`_auto_ctx_max`)
        and a phrase naming where it came from: ``"from free VRAM"``,
        ``"from free RAM"`` or ``"from free VRAM and RAM"``, with
        ``"; free <memory> not measurable"`` appended when one share could not
        be read, or ``"free <memory> not measurable, default"`` when the
        ceiling is ``_AUTO_CTX_FALLBACK`` because no budget could be read.

        The shares come from :meth:`_kv_shares`; ``runtime_has_no_gpu`` True
        counts every layer as on the CPU. RAM side: :meth:`_ram_ctx_tokens` for
        the KV bytes per token of the blocks on the CPU; with no layer on the GPU the draft source's KV per
        token is charged there too, and VRAM is not read. VRAM side of a
        partial offload: as for a full offload, but charged only the weights
        not kept in system RAM and the KV bytes per token of the blocks on the
        GPU. Each share is divided by its own bytes per token; the smaller
        window wins. The ceiling is never below :meth:`_ctx_reserve_tokens`,
        except that a RAM share holds that floor to what fits free RAM."""
        gpu_layers = self._ctx_gpu_layers()
        if getattr(self, "runtime_has_no_gpu", False):
            gpu_layers = 0
        share, ram_share = self._kv_shares(gpu_layers)
        free = None
        split_devices = 1
        if share > 0:
            if split_budget is not None:
                free, split_devices = split_budget
            else:
                free, _split_total, split_devices = self._split_free_total_bytes()
            if free is None:
                free = self._free_vram_bytes()
                split_devices = 1   # single-device reading - the flat overhead
            if free is None and share >= 1.0:
                return self._AUTO_CTX_FALLBACK, "free VRAM not measurable, default"
        per_token = self._kv_bytes_per_token()
        floor = max(self._AUTO_CTX_MIN, self._ctx_reserve_tokens())
        if per_token <= 0:
            return max(self.n_ctx, floor), (
                "from free RAM" if share <= 0 else "from free VRAM")
        spec_per_token = self._spec_kv_per_token()
        limits = []
        read = []
        unread = []
        if free is None:
            if share > 0:
                unread.append("VRAM")
        else:
            read.append("VRAM")
            # An n_cpu_moe load's pinned expert weights never draw on this budget.
            model = self._effective_model_bytes_for_vram()
            if ram_share > 0:
                held = self._cpu_held_weight_bytes(gpu_layers)
                if held is not None:
                    model = max(0, self._model_bytes() - held)
            # The draft source's KV per token joins the main one; only its fixed
            # part (weights, compute buffers) comes off the budget.
            spec_fixed = max(0, self._spec_extra_vram_bytes() - self.n_ctx * spec_per_token)
            budget = (free - model - self._split_overhead_bytes(split_devices)
                      - embedder_ctx_reservation_bytes()
                      - spec_fixed
                      - self._recurrent_state_vram_bytes()
                      - self._projector_vram_bytes())
            gpu_per_token = max(1, int(per_token * share) + spec_per_token
                                + self._engine_copy_per_token() * max(1, split_devices))
            limits.append(max(0, budget) // gpu_per_token)
        if ram_share > 0:
            ram_per_token = (per_token if ram_share >= 1.0
                             else per_token - int(per_token * share))
            if share <= 0:
                ram_per_token += spec_per_token
            tokens = self._ram_ctx_tokens(gpu_layers, ram_per_token)
            if tokens is None:
                unread.append("RAM")
            else:
                read.append("RAM")
                limits.append(tokens)
                floor = max(self._AUTO_CTX_MIN, min(floor, (tokens // 1024) * 1024))
        if not limits:
            return (self._AUTO_CTX_FALLBACK,
                    f"free {' and '.join(unread)} not measurable, default")
        source = "from free " + " and ".join(read)
        if unread:
            source += f"; free {' and '.join(unread)} not measurable"
        auto = min(limits)
        if auto <= 0:
            return max(self.n_ctx, floor), source
        auto = (auto // 1024) * 1024
        hi = auto if not capped else min(self._AUTO_CTX_MAX, auto)
        return int(max(floor, hi)), source

    def _effective_ctx_max(self, split_budget: Optional[tuple[int, int]] = None
                           ) -> Optional[int]:
        """The context ceiling to use for this load (auto or configured).

        ctx_auto sizes the ceiling from the free memory the KV cache can use:
        the window where the load places the KV cache (:meth:`_auto_ctx_sized`,
        without its _AUTO_CTX_MAX clamp) or, when larger, the window whose whole
        KV cache fits free system RAM (:meth:`_ceiling_past_vram`), and keeps
        where it came from for :meth:`_say_ctx_window`; n_ctx_max is not read then. When ctx_auto is off,
        n_ctx_max is used verbatim (0/None already mean unlimited downstream).
        ``split_budget`` is passed to :meth:`_auto_ctx_sized`. A model that
        keeps no KV cache (a diffusion model) gets None: its fixed window is
        reported by the worker at load."""
        if self._keeps_no_kv_cache():
            return None
        if self.ctx_auto:
            window, source = self._auto_ctx_sized(capped=False, split_budget=split_budget)
            auto, self._ctx_source = self._ceiling_past_vram(
                window, self._ctx_gpu_layers(), source)
            return self._within_window(auto)
        return self._within_window(self.n_ctx_max)

    def _within_window(self, ceiling: Optional[int]) -> Optional[int]:
        """*ceiling* held to the window the model is correct in
        (:meth:`_window_limit`), which also bounds an unlimited (0 or None) one."""
        limit = self._window_limit()
        window = limit[0] if limit else None
        if not window:
            return ceiling
        return min(ceiling, window) if ceiling else window

    def _window_limit(self) -> Optional[tuple]:
        """``(tokens or None, plain-words reason)`` from
        ``gguf_window_limit`` for this model, memoised per instance, or None
        when the model is correct over its whole declared context."""
        if not hasattr(self, "_window_limit_cache"):
            from localm.model_manager.gguf import gguf_window_limit
            path = getattr(self, "model_path", None)
            self._window_limit_cache = gguf_window_limit(Path(path)) if path else None
        return self._window_limit_cache

    # The "offload everything" sentinel: n_gpu_layers left at this value means
    # the user did NOT pin a specific layer count, so auto may size it.
    _DEFAULT_GPU_LAYERS = 99
    # Layer count assumed for a model that has never been loaded (true count not
    # cached yet). The true count is cached after the first load (model_meta)
    # and used from then on.
    _ASSUMED_LAYERS = 32

    def _cached_layer_count(self) -> Optional[int]:
        """The model's transformer layer count: the count a prior load cached,
        else the ``block_count`` of its GGUF header (memoised per instance), else
        None (the caller falls back to _ASSUMED_LAYERS)."""
        from localm.model_meta import cached_n_layers
        cached = cached_n_layers(self.model_path)
        if cached:
            return cached
        if not hasattr(self, "_header_layer_count"):
            from localm.model_manager.gguf import _gguf_split_layout_meta
            try:
                meta = _gguf_split_layout_meta(Path(self.model_path))
            except Exception as exc:  # contracted not to raise - surface if it does
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf block_count probe failed (%s)", type(exc).__name__)
                meta = None
            self._header_layer_count = int(meta[0]) if meta and meta[0] > 0 else None
        return self._header_layer_count

    # Context window a load keeps room for when the ctx_reserve setting is not
    # given to the backend.
    ctx_reserve = 0

    def _trained_ctx(self) -> Optional[int]:
        """The model's trained context window (its GGUF ``context_length``),
        memoised per instance, or None when the header does not declare it."""
        if not hasattr(self, "_trained_ctx_cache"):
            from localm.model_manager.gguf import gguf_context_length
            try:
                value = gguf_context_length(Path(self.model_path))
            except Exception as exc:  # contracted not to raise - surface if it does
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf context_length probe failed (%s)", type(exc).__name__)
                value = None
            self._trained_ctx_cache = (int(value) if isinstance(value, int)
                                       and value > 0 else None)
            limit = self._window_limit()
            if limit and limit[0]:
                self._trained_ctx_cache = min(self._trained_ctx_cache or limit[0], limit[0])
        return self._trained_ctx_cache

    def ctx_reserve_limit(self) -> tuple[Optional[int], Optional[str]]:
        """``(tokens, reason)``: the largest context window a load of this
        model may keep usable, and what sets it: "trained" (the model's
        trained window, :meth:`_trained_ctx`), "n_ctx_max" (ctx_auto off with
        ``n_ctx_max`` set) or "auto_cap" (ctx_auto on, ``_AUTO_CTX_MAX``), the
        smallest of those that apply; ``(None, None)`` when none does. It bounds
        the window a load is planned for, not the context ceiling."""
        limits = []
        trained = self._trained_ctx()
        if trained:
            limits.append((trained, "trained"))
        n_ctx_max = getattr(self, "n_ctx_max", None)
        if getattr(self, "ctx_auto", False):
            limits.append((self._AUTO_CTX_MAX, "auto_cap"))
        elif n_ctx_max:
            limits.append((int(n_ctx_max), "n_ctx_max"))
        if not limits:
            return None, None
        return min(limits, key=lambda item: item[0])

    def _ctx_reserve_tokens(self) -> int:
        """The context window this load keeps usable: the larger of ``n_ctx``
        and ``ctx_reserve``, at most :meth:`ctx_reserve_limit`. Never below
        ``n_ctx``."""
        n_ctx = int(self.n_ctx)
        want = max(n_ctx, int(getattr(self, "ctx_reserve", 0) or 0))
        limit, _reason = self.ctx_reserve_limit()
        if limit:
            want = min(want, limit)
        return max(n_ctx, want)

    def _trades_experts_for_context(self) -> bool:
        """True when this load chooses its n_cpu_moe itself for a model with
        routed experts: ``n_gpu_layers_auto`` on with ``n_gpu_layers`` left at
        99, ``n_cpu_moe`` 0 and no configured ``gpu_split_indices``. Such a
        load keeps the KV cache of :meth:`_ctx_reserve_tokens` tokens in VRAM
        and moves routed experts to system RAM to make room for it."""
        if not (getattr(self, "n_gpu_layers_auto", False)
                and self.n_gpu_layers == self._DEFAULT_GPU_LAYERS
                and int(getattr(self, "n_cpu_moe", 0) or 0) <= 0):
            return False
        if self._gpu_split_configured():
            return False
        return bool(self._moe_expert_bytes_by_layer())

    def _plan_kv_tokens(self) -> int:
        """Tokens of KV cache the GPU placement of this load is sized for:
        :meth:`_ctx_reserve_tokens` when the load trades routed experts for
        context (:meth:`_trades_experts_for_context`), else ``n_ctx``."""
        if self._trades_experts_for_context():
            return self._ctx_reserve_tokens()
        return int(self.n_ctx)

    # Why the runtime's memory breakdown was not used, per reason, once each.
    _measured_refusals: set = set()

    def _measured_read(self, gpu_layers: int, n_cpu_moe: int, n_ctx: int,
                       n_ubatch: int = 0):
        """The video memory a load of this model with *gpu_layers* layers on the
        GPU, *n_cpu_moe* layers' routed experts in system RAM and a context of
        *n_ctx* cells and *n_ubatch* (0: as large as n_batch) holds, as the
        runtime reports it
        (``_measured.Measured``), or None when it cannot be read: the host class
        has no ``_measure_params``, the load is not on one GPU, or the runtime
        gave no answer. A refusal is logged once per reason at WARNING and the
        caller sizes from its estimate. Blocks for a model handle load unless
        the figures are kept, so not for an event loop thread."""
        build = getattr(self, "_measure_params", None)
        if build is None:
            return None
        batch = {"n_ubatch": n_ubatch} if n_ubatch else {}
        params = build(int(gpu_layers), int(n_cpu_moe), int(n_ctx), **batch)
        if params is None:
            return None
        from . import _measured
        figures, why = _measured.read(params, int(n_ctx))
        if why == _measured.LOAD_RUNS:
            return None
        if figures is None and self._repair_for_reading(why):
            params = build(int(gpu_layers), int(n_cpu_moe), int(n_ctx), **batch)
            figures, why = _measured.read(params, int(n_ctx))
        if figures is None:
            self._reading_failed = True
        if figures is None and why not in VramSizingMixin._measured_refusals:
            VramSizingMixin._measured_refusals.add(why)
            from localm.debuglog import logger as _dbg
            from localm.inference.backends.weight_scale import weight_scale_refusal
            report = _dbg.info if weight_scale_refusal(why) is not None else _dbg.warning
            report("gpu sizing: the memory this load needs is not read from the "
                   "runtime, so it is sized from estimates: %s", why)
        return figures

    def _measured_extra_bytes(self, compute: int) -> int:
        """Video memory a load on one GPU is charged beside the weights, KV
        cache and compute buffers of its breakdown, whose compute buffers are
        *compute* bytes: the draft source (:meth:`_spec_extra_vram_bytes`), the
        projector (:meth:`_projector_vram_bytes`), LoRA adapters and the
        reserve for the GPU runtime. The reserve is
        ``_measured.runtime_context_bytes`` where that is not 0, else whatever
        brings *compute* up to ``_VRAM_OVERHEAD_BYTES``, and at least
        ``_measured.opened_card_bytes``; with the Vulkan runtime on Linux at
        least its margin, and its copy (:meth:`_planned_copy_bytes`) on top."""
        from . import _measured
        least = _measured.opened_card_bytes()
        if self._vulkan_grows():
            least = max(least, grow_margin(True))
        own = _measured.runtime_context_bytes()
        reserve = max(own, least) if own else max(int(self._VRAM_OVERHEAD_BYTES) - int(compute), least)
        return (self._spec_extra_vram_bytes() + self._projector_vram_bytes()
                + self._adapter_bytes() + reserve + self._planned_copy_bytes())

    def _planned_copy_bytes(self) -> int:
        """The Vulkan runtime's copy (:meth:`_engine_copy_per_token`) for the
        context this load is planned for (:meth:`_plan_kv_tokens`)."""
        per_token = self._engine_copy_per_token()
        return _vulkan_copy.copy_bytes(per_token, self._plan_kv_tokens()) if per_token else 0

    def _full_offload_parts(self, split_devices: int,
                            free: Optional[int] = None) -> tuple[int, int, int]:
        """``(model, kv, overhead)`` bytes a full GPU offload of this load
        charges, for the CONFIGURED n_cpu_moe (never an automatic choice of an
        earlier load) and :meth:`_plan_kv_tokens` tokens of context.

        On one GPU they are the runtime's own figures for that load
        (:meth:`_measured_read`): the weights on the device, the KV cache and
        recurrent state, and the compute buffers plus what no breakdown shows
        (:meth:`_measured_extra_bytes`). Where the runtime cannot answer, and on
        a split, they are the estimate: ``_vram_model_bytes``, the KV cache for
        every layer, and :meth:`_gpu_fixed_bytes` for *split_devices* devices
        (the flat compute overhead, the draft source, the recurrent state and
        the projector). With *free*, the runtime is not asked when the weights
        on the device alone are more than it: the estimate answers."""
        n_cpu_moe = int(getattr(self, "n_cpu_moe", 0) or 0)
        tokens = self._plan_kv_tokens()
        if split_devices <= 1 and (free is None or self._vram_model_bytes(n_cpu_moe) <= free):
            figures = self._measured_read(self._DEFAULT_GPU_LAYERS, n_cpu_moe, tokens)
            if figures is not None:
                return (figures.model, figures.context,
                        figures.compute + self._measured_extra_bytes(figures.compute))
        model = self._vram_model_bytes(n_cpu_moe)
        kv = tokens * self._kv_bytes_per_token()
        return model, kv, self._gpu_fixed_bytes(split_devices)

    def full_offload_vram_bytes(self) -> Optional[int]:
        """Free VRAM this load needs for every layer to go on the GPU: the
        ``model + kv + overhead`` that ``_auto_gpu_layers_budget`` compares
        free VRAM with, for the devices the load spreads over
        (``_split_free_total_bytes``, one when no combined reading applies).

        None when ``n_gpu_layers`` asks for fewer than all layers or the model
        file's size cannot be read. Reads the GGUF header and may take a GPU
        reading, so it must not run on an event loop thread."""
        needs = self.gpu_offload_needs()
        return needs[0] if needs is not None else None

    def gpu_offload_needs(self) -> Optional[tuple[int, int]]:
        """``(full, minimum)``: the free VRAM this load needs for every layer
        to go on the GPU (:meth:`full_offload_vram_bytes`), and the free VRAM
        the least demanding placement that still keeps every layer on the GPU
        needs. For a load that trades routed experts for context
        (:meth:`_trades_experts_for_context`) the minimum keeps every block's
        routed experts in system RAM and charges the KV cache for ``n_ctx``
        tokens; for any other load it equals the full figure, which is the one
        with ``_SMALL_UBATCH`` where the load may use it
        (:meth:`_may_shrink_ubatch`) and the runtime gives its figures.

        None as for :meth:`full_offload_vram_bytes`. Must not run on an event
        loop thread."""
        if self.n_gpu_layers < self._DEFAULT_GPU_LAYERS or self._model_bytes() <= 0:
            return None
        from localm.inference.backends.llamacpp import _loader
        with _loader.measuring():
            return self._gpu_offload_needs()

    def _gpu_offload_needs(self) -> Optional[tuple[int, int]]:
        """:meth:`gpu_offload_needs` of a load on the GPU, inside its measuring block."""
        self._start_probe_helper()
        trades = self._trades_experts_for_context()
        all_layers = (max(self._moe_expert_bytes_by_layer()) + 1) if trades else 0
        spread = self._placement_full_offload_need()
        if spread is not None:
            low = (self._placement_full_offload_need(all_layers, kv_tokens=int(self.n_ctx))
                   if trades else None)
            return spread, min(spread, low) if low is not None else spread
        _free, _total, split_devices = self._split_free_total_bytes()
        if (split_devices or 1) == 1 and self._may_shrink_ubatch():
            figures = self._measured_read(
                self._DEFAULT_GPU_LAYERS, int(getattr(self, "n_cpu_moe", 0) or 0),
                self._plan_kv_tokens(), self._SMALL_UBATCH)
            if figures is not None:
                need = figures.device + self._measured_extra_bytes(figures.compute)
                return need, need
        model, kv, overhead = self._full_offload_parts(split_devices or 1)
        full = model + kv + overhead
        if not trades:
            return full, full
        low = (self._vram_model_bytes(all_layers)
               + int(self.n_ctx) * self._kv_bytes_per_token() + overhead)
        return full, min(full, low)

    def _auto_gpu_layers_budget(self, reading: Optional[tuple[int, Optional[int]]] = None
                                ) -> Optional[_AutoLayerBudget]:
        """:meth:`_layers_budget` with the room of :meth:`_apply_context_room`:
        the placement an auto load uses."""
        return self._apply_context_room(self._layers_budget(reading))

    # Tokens of context the expert placement keeps room for when the context
    # window is not one the user set.
    _CONTEXT_ROOM_TOKENS = 32768
    # True when the user set the context window of this load: a load argument,
    # or n_ctx or ctx_reserve stored in the config.
    context_set_by_user = False
    # Tokens the last placement kept room for beyond its planned window, else None.
    context_room_tokens_kept: Optional[int] = None

    def _context_room_tokens(self) -> int:
        """Tokens of context the expert placement of this load keeps room for:
        :meth:`_plan_kv_tokens`, and for a load that chooses its own n_cpu_moe
        and whose window the user did not set, at least
        ``_CONTEXT_ROOM_TOKENS``, at most :meth:`ctx_reserve_limit`."""
        planned = self._plan_kv_tokens()
        if self.context_set_by_user or not self._trades_experts_for_context():
            return planned
        room = self._CONTEXT_ROOM_TOKENS
        limit, _reason = self.ctx_reserve_limit()
        if limit:
            room = min(room, limit)
        return max(planned, room)

    def _room_charge(self, n_cpu_moe: int, tokens: int,
                     overhead: int) -> tuple[int, int, int]:
        """``(model, kv, overhead)`` of every layer on the GPU with the routed
        experts of *n_cpu_moe* layers in system RAM and *tokens* of context:
        the runtime's figures, else the weights of the file, *tokens* at the KV
        bytes per token and *overhead*."""
        figures = self._measured_read(self._DEFAULT_GPU_LAYERS, n_cpu_moe, tokens)
        if figures is not None:
            return (figures.model, figures.context,
                    figures.compute + self._measured_extra_bytes(figures.compute))
        return (self._vram_model_bytes(n_cpu_moe), tokens * self._kv_bytes_per_token(),
                overhead)

    def _ram_holds_experts(self, n_cpu_moe: int) -> bool:
        """Whether system RAM holds the weights a full offload with the experts
        of *n_cpu_moe* layers in it keeps there (the ``decide_use_mmap`` answer
        for an automatic load reads them into memory). True when a figure it
        needs cannot be read. Never raises."""
        try:
            host, read, per_token = self._mmap_byte_counts(
                self._DEFAULT_GPU_LAYERS, True, n_cpu_moe)
            if host is None:
                return True
            total, available = self._ram_reading()
            if available is None:
                return True
            decision = self._mmap_decision_for(
                "auto", self._DEFAULT_GPU_LAYERS, True, host, read, per_token, total,
                available, self._commit_reading(), self._mmap_plain_bytes(host, True))
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("context room: RAM check failed (%s)", type(exc).__name__)
            return True
        return decision.use_mmap is False

    def _apply_context_room(self, budget: Optional[_AutoLayerBudget]
                            ) -> Optional[_AutoLayerBudget]:
        """*budget* with more layers' routed experts in system RAM, so that
        :meth:`_context_room_tokens` tokens of context fit video memory beside
        the weights and the compute buffers for that window. When that window
        does not fit with every layer's experts in RAM, the largest window that
        does; when system RAM does not hold the further experts, as many as it
        holds, logged once at INFO. *budget* unchanged for a load on several
        GPUs or with layers on the CPU, when no further room is asked for, or
        when no larger window than the planned one can be kept. Sets
        ``context_room_tokens_kept``."""
        self.context_room_tokens_kept = None
        if (budget is None or budget.split_devices != 1 or budget.model <= 0
                or budget.layers < self._DEFAULT_GPU_LAYERS):
            return budget
        tokens = self._context_room_tokens()
        planned = self._plan_kv_tokens()
        if tokens <= planned:
            return budget
        by_layer = self._moe_expert_bytes_by_layer()
        all_layers = max(by_layer) + 1
        per_layer = max(1, sum(by_layer.values()) // len(by_layer))
        base = budget.moe_cpu_layers
        n = base
        model, kv, overhead = self._room_charge(n, tokens, budget.overhead)
        for _ in range(all_layers):
            short = model + kv + overhead - budget.free
            if short <= 0 or n >= all_layers:
                break
            n = min(all_layers, n + max(1, -(-short // per_layer)))
            model, kv, overhead = self._room_charge(n, tokens, budget.overhead)
        held = n
        while held > base and not self._ram_holds_experts(held):
            held -= 1
        if held < n:
            from localm.debuglog import logger as _dbg
            _dbg.info("context room: %s: the routed experts of %d layers stay in system "
                      "RAM, not %d, as RAM holds no more", Path(self.model_path).name,
                      held, n)
            n = held
            model, kv, overhead = self._room_charge(n, tokens, budget.overhead)
        if model + kv + overhead > budget.free:
            per_token = max(1, kv // tokens)
            fitting = (budget.free - model - overhead) // per_token // 1024 * 1024
            tokens = min(tokens, int(fitting))
            if tokens <= planned:
                return budget
            model, kv, overhead = self._room_charge(n, tokens, budget.overhead)
        self.context_room_tokens_kept = tokens
        return budget._replace(moe_cpu_layers=n, model=model, kv=kv, overhead=overhead)

    def _layers_budget(self, reading: Optional[tuple[int, Optional[int]]] = None
                       ) -> Optional[_AutoLayerBudget]:
        """The full computation behind ``_auto_gpu_layers()``: the same
        layer-count decision, plus the free/total/model/kv/overhead breakdown
        a partial-offload notice needs to name the actual cause. None under
        the exact same "VRAM unmeasurable" condition ``_auto_gpu_layers()``
        returns None for.

        "Free VRAM" is the COMBINED free across every device the load will
        actually spread over when that is measurable (see
        _split_free_total_bytes) - a CONFIGURED split, and equally the IMPLICIT
        one llama.cpp performs by default on any multi-GPU box.

        For a Mixture-of-Experts model with no configured ``n_cpu_moe``, the
        routed experts move to system RAM before any layer does:
        ``moe_cpu_layers`` is the smallest n_cpu_moe that fits every layer on
        the GPU (``layers`` 99).

        - On one GPU it is fitted against the free reading, and only when the
          whole model does not fit.
        - On 2+ GPUs under llama.cpp's implicit split it is fitted against every
          device's own charge and the combined reading
          (:meth:`_split_fitting_n_cpu_moe`), also when the combined reading
          fits the whole model. When no n_cpu_moe fits every
          device and the combined reading fits, nothing is pinned. When that
          per-device fit cannot be made, the experts of every layer are pinned
          if that fits the combined reading.
        - On a configured ``gpu_split_indices`` split nothing is pinned
          automatically.

        Otherwise, when the model does not fit, the experts of every layer stay
        in system RAM and ``layers`` is sized over the remaining weights
        (``moe_cpu_layers`` 0 when ``layers`` is 0). ``model`` is always the
        VRAM-resident weight bytes WITHOUT the automatic choice.

        The KV cache is charged for :meth:`_plan_kv_tokens` tokens, so a load
        that trades routed experts for context keeps room for its reserved
        window first; when that window does not fit even with every block's
        routed experts in system RAM, ``kv`` is charged for ``n_ctx`` tokens
        instead.

        *reading*, ``(free, total)`` bytes of one GPU, replaces the VRAM reading
        (a single-device load sized against that much free VRAM)."""
        if reading is not None:
            free, total, split_devices = reading[0], reading[1], 1
        else:
            free, total, split_devices = self._split_free_total_bytes()
        if free is None:
            free = self._free_vram_bytes()
            if free is None:
                return None                   # unmeasurable - honest fallback (A0)
            total = self._total_vram_bytes()
            split_devices = 1                 # single-device reading - the flat overhead
        self._sizing_margin_held = 0
        self._sizing_cap_held = 0
        if reading is None and split_devices == 1:
            note = getattr(type(self)._idle_cap_thread, "note", None)
            if note is not None:
                self._sizing_cap_held = int(note[1])
        if split_devices == 1 and reading is None:
            free = self._free_within_budget(free, total)
        if self._model_bytes() <= 0:
            # Can't size - attempt full offload. model/kv/overhead are left 0:
            # nothing that reaches this needs them (auto >= 99 skips the notice).
            return _AutoLayerBudget(self._DEFAULT_GPU_LAYERS, free, total, 0, 0, 0,
                                     split_devices)
        failed_before = self._reading_failed
        # Only the EXISTENCE check above needs the raw file size; an n_cpu_moe
        # load's pinned expert weights never draw on this budget.
        auto_moe = int(getattr(self, "n_cpu_moe", 0) or 0) <= 0
        model, kv, overhead = self._full_offload_parts(split_devices, free)
        split_checked = False
        if auto_moe and split_devices >= 2 and self._moe_expert_bytes_by_layer():
            split_checked, fitting = self._split_fitting_n_cpu_moe(free, kv, overhead)
            if fitting is not None:
                return _AutoLayerBudget(self._DEFAULT_GPU_LAYERS, free, total,
                                        model, kv, overhead, split_devices,
                                        moe_cpu_layers=fitting)
            if not split_checked and self._gpu_split_configured():
                auto_moe = False
        if model <= 0 or free >= model + kv + overhead:
            return _AutoLayerBudget(self._DEFAULT_GPU_LAYERS, free, total, model,
                                    kv, overhead, split_devices)
        moe_cpu_layers = 0
        weights = model
        by_layer = self._moe_expert_bytes_by_layer() if auto_moe else {}
        if by_layer:
            all_layers = max(by_layer) + 1
            if split_devices < 2:
                fitting = self._smallest_fitting_n_cpu_moe(free, kv, overhead)
                if fitting is not None:
                    fitting, figures = self._measured_moe_fit(free, fitting, all_layers)
                    if figures is None and self._reading_failed and not failed_before:
                        # The placement above was made before the reading failed.
                        return self._layers_budget(reading)
                    if figures is not None:
                        model, kv = figures.model, figures.context
                        overhead = figures.compute + self._measured_extra_bytes(figures.compute)
            elif (not split_checked
                  and free >= self._vram_model_bytes(all_layers) + kv + overhead):
                fitting = all_layers
            else:
                fitting = None
            # The reserved window does not fit even with every expert in system
            # RAM: keep them all there and size the KV cache for n_ctx.
            kv_n_ctx = int(self.n_ctx) * self._kv_bytes_per_token()
            if fitting is None and kv > kv_n_ctx:
                kv = kv_n_ctx
                if (not split_checked
                        and free >= self._vram_model_bytes(all_layers) + kv + overhead):
                    fitting = all_layers
            if fitting is not None:
                return _AutoLayerBudget(self._DEFAULT_GPU_LAYERS, free, total,
                                        model, kv, overhead, split_devices,
                                        moe_cpu_layers=fitting)
            moe_cpu_layers = all_layers
            weights = self._vram_model_bytes(moe_cpu_layers)
        weight_budget = free - kv - overhead
        if weight_budget <= 0 or weights <= 0:
            layers = 0                     # no room even for one layer's share
        else:
            fraction = min(max(weight_budget / weights, 0.0), 1.0)
            layer_count = self._cached_layer_count() or self._ASSUMED_LAYERS
            layers = max(0, min(self._DEFAULT_GPU_LAYERS, int(fraction * layer_count)))
        n_ubatch = 0
        if split_devices == 1:
            found, n_ubatch = self._ubatch_layer_fit(free, max(layers, 1), moe_cpu_layers)
            if found is None and self._reading_failed and not failed_before:
                # The estimate above was made before the reading failed.
                return self._layers_budget(reading)
            if found is not None:
                layers, figures = found
                if figures is not None:
                    model, kv = figures.model, figures.context
                    overhead = figures.compute + self._measured_extra_bytes(figures.compute)
        if layers == 0:
            moe_cpu_layers = 0
        return _AutoLayerBudget(layers, free, total, model, kv, overhead, split_devices,
                                moe_cpu_layers=moe_cpu_layers, n_ubatch=n_ubatch)

    def _ubatch_layer_fit(self, free: int, guess: int, n_cpu_moe: int) -> tuple:
        """:meth:`_measured_layer_fit` and its n_ubatch: ``_SMALL_UBATCH`` where
        the load may use it and more layers then go on the GPU, else 0."""
        if self._may_shrink_ubatch():
            found = self._measured_layer_fit(free, guess, n_cpu_moe, self._SMALL_UBATCH)
            if found is not None and found[0] > 0:
                large = self._measured_read(found[0], n_cpu_moe, self._plan_kv_tokens())
                if (large is not None
                        and large.device + self._measured_extra_bytes(large.compute) <= free):
                    return (found[0], large), 0
                return found, self._SMALL_UBATCH
            if found is not None:
                return found, 0
        return self._measured_layer_fit(free, guess, n_cpu_moe), 0

    def _measured_moe_fit(self, free: int, n_cpu_moe: int, all_layers: int):
        """``(n_cpu_moe, figures)``: *n_cpu_moe*, the estimate of the fewest
        layers whose routed experts stay in system RAM for every layer to fit
        *free*, checked against the runtime's figures for it
        (:meth:`_measured_read`) and raised by the experts of as many layers as
        the shortfall takes while they do not fit, within
        ``_measured.MAX_PROBES`` reads. ``(None, figures)`` when even every
        layer's experts in system RAM do not fit; ``(n_cpu_moe, None)``, the
        count last reached, when the runtime cannot be read or the reads end
        before a count fits."""
        from . import _measured
        by_layer = self._moe_expert_bytes_by_layer()
        per_layer = max(1, sum(by_layer.values()) // max(1, len(by_layer)))
        tokens = self._plan_kv_tokens()
        figures = None
        for _ in range(_measured.MAX_PROBES):
            figures = self._measured_read(self._DEFAULT_GPU_LAYERS, n_cpu_moe, tokens)
            if figures is None:
                return n_cpu_moe, None
            short = figures.device + self._measured_extra_bytes(figures.compute) - free
            if short <= 0:
                return n_cpu_moe, figures
            if n_cpu_moe >= all_layers:
                return None, figures
            n_cpu_moe = min(all_layers, n_cpu_moe + max(1, -(-short // per_layer)))
        return n_cpu_moe, None

    def _measured_layer_fit(self, free: int, guess: int, n_cpu_moe: int, n_ubatch: int = 0):
        """``(layers, figures)``: the most layers whose figures read from the
        runtime (:meth:`_measured_read`, at the :meth:`_plan_kv_tokens` window,
        *n_ubatch* and *n_cpu_moe* layers' routed experts in system RAM) fit *free*,
        starting from the estimate *guess*; ``(0, None)`` when none fits. None
        when the runtime cannot be read or the model's layer count is unknown,
        and the caller keeps its estimate. A count of every layer is read as the
        full offload (``_DEFAULT_GPU_LAYERS``), and answered as it."""
        total_layers = self._cached_layer_count()
        if not total_layers:
            return None
        from . import _measured
        tokens = self._plan_kv_tokens()

        def probe(layers: int):
            count = self._DEFAULT_GPU_LAYERS if layers >= total_layers else layers
            return self._measured_read(count, n_cpu_moe, tokens, n_ubatch)

        def adds(layers: int) -> int:
            held = self._cpu_held_weight_bytes(layers, n_cpu_moe)
            after = self._cpu_held_weight_bytes(layers + 1, n_cpu_moe)
            return 0 if held is None or after is None else max(0, held - after)
        found = _measured.fit_layers(free, total_layers, probe, guess,
                                     extra=lambda figures: self._measured_extra_bytes(
                                         figures.compute),
                                     adds=adds)
        if found is not None and found[0] >= total_layers:
            return self._DEFAULT_GPU_LAYERS, found[1]
        return found

    def _auto_gpu_layers(self) -> Optional[int]:
        """Pick how many layers to offload to the GPU from free VRAM, or None when
        VRAM is not measurable by ANY path - neither torch.cuda nor the isolated
        native probe (_free_vram_bytes' loader.gpu_memory_isolated() fallback,
        which answers independently of torch.cuda) can answer, e.g. no GPU is
        present at all or its backend/daemon is unreachable. The caller then
        falls back to the configured value.

        Returns 99 ("all") when the whole model plus its KV cache and overhead fit
        in free VRAM; otherwise the largest layer count whose weight share fits the
        GPU budget left after reserving the KV cache + overhead (conservative: the
        KV cache is charged wholly to the GPU). 0 means even that budget is gone -
        run entirely on CPU."""
        budget = self._auto_gpu_layers_budget()
        return budget.layers if budget is not None else None

    def _auto_gpu_layers_cause(self, budget: _AutoLayerBudget) -> tuple[str, bool]:
        """One-line explanation for why ``_effective_gpu_layers()`` sized a
        PARTIAL offload (``0 <= budget.layers < 99``), and whether the
        free-VRAM-blind caveat applies to it. Checked in priority order:

        (a) the model's weights alone already exceed this GPU's TOTAL capacity
            - no amount of freed VRAM or a smaller context would help;
        (b) weights + this context's KV cache WOULD fit a clean card (total),
            but not the VRAM actually free right now - something else is
            holding it;
        (c) on 2+ GPUs whose combined free reading holds the whole model: one
            GPU cannot hold its own share of it;
        (d) none of the above: the KV cache for the configured context is
            what tips an otherwise-fitting model over the free budget.

        Before all of them: a placement with routed experts in system RAM that
        keeps room for a context window (``context_room_tokens_kept``) names
        that window's KV cache and the settings that choose another window.

        Before (b): when the Windows video memory budget, less the learned
        margin, lowered the free reading (``_sizing_margin_held``) and the model
        with its KV cache would fit without that, the learned margin is named
        as the cause, with the file that keeps it.

        Mirrors the same total-vs-free distinction ``_check_vram()`` already
        draws between "can never fit" and "something else is using the GPU",
        extended with the KV-specific case _check_vram has no need to separate
        (it already has a fixed n_ctx to charge in full). TOTAL is not subject
        to the cross-process blindness that only affects a FREE reading, so
        the caveat is reported False for case (a)."""
        total = budget.total
        if budget.free == 0 and getattr(self._no_room_thread, "seen", False):
            hint = self._vram_holder_hint().rstrip(".")
            self.held_by = self._named_peer
            return (f"the graphics runtime reads no free video memory on this card "
                    f"(0 of 0 bytes: it is full, or its driver does not answer; it is read "
                    f"again at the next load) - {hint}"), False
        kept = self.context_room_tokens_kept
        if kept and budget.moe_cpu_layers > 0:
            return (f"the KV cache for that context takes {budget.kv / 1024**3:.1f} of "
                    f"the {budget.free / 1024**3:.1f} GB of video memory used; set n_ctx "
                    f"or ctx_reserve to choose the window yourself"), False
        if total is not None and budget.model + budget.overhead > total:
            where = (
                f"the {budget.split_devices} GPUs in the configured split only "
                f"have {total / 1024**3:.1f} GB combined"
                if budget.split_devices >= 2 else
                f"this GPU only has {total / 1024**3:.1f} GB total"
            )
            need = (f"{where} - every layer on the GPU needs "
                    f"{budget.model / 1024**3:.1f} GB of VRAM for its weights at any "
                    f"context size")
            configured_moe = int(getattr(self, "n_cpu_moe", 0) or 0)
            if self._moe_expert_bytes_by_layer():
                if configured_moe > 0:
                    need += (f" with n_cpu_moe {configured_moe}; a higher n_cpu_moe, or 0 "
                             f"to size it automatically, keeps more experts in system RAM")
                else:
                    need += " with every expert on the GPU"
            return need, False
        cap_held = int(getattr(self, "_sizing_cap_held", 0) or 0)
        if (cap_held > 0 and total is not None
                and budget.model + budget.kv <= budget.free + cap_held):
            return (f"Windows lets this GPU keep {(total - cap_held) / 1024**3:.1f} of "
                    f"{total / 1024**3:.1f} GB of video memory resident (its video memory "
                    f"budget); a buffer past that is moved to shared system memory, so "
                    f"{budget.free / 1024**3:.1f} GB are used for it"), False
        held = int(getattr(self, "_sizing_margin_held", 0) or 0)
        if (held > 0 and total is not None
                and budget.model + budget.kv <= budget.free + held):
            from localm.inference.vram_margins import FILE_NAME
            return (f"localm keeps {self._vram_margin() / 1024**3:.1f} GB free below the "
                    f"Windows video memory budget for this model, learned when a context "
                    f"pushed it out of VRAM, so {budget.free / 1024**3:.1f} of "
                    f"{total / 1024**3:.1f} GB are used for it (deleting {FILE_NAME} in "
                    f"the data folder resets it from the next load)"), False
        if (total is not None and budget.free < total
                and budget.model + budget.kv > budget.free):
            hint = self._vram_holder_hint().rstrip(".")
            self.held_by = self._named_peer
            return (f"only {budget.free / 1024**3:.1f} of {total / 1024**3:.1f} "
                    f"GB free - {hint}"), True
        if (budget.split_devices >= 2
                and budget.free >= budget.model + budget.kv + budget.overhead):
            return (f"the {budget.split_devices} GPUs have {budget.free / 1024**3:.1f} "
                    f"GB free combined, but one of them cannot hold its own "
                    f"share of the model"), True
        return (f"the KV cache for a {self.n_ctx:,}-token context takes "
                f"{budget.kv / 1024**3:.1f} GB - lower n_ctx to fit more of "
                f"the model on the GPU"), True

    def _record_gpu_sizing(self, mode: str, layers: int,
                           budget: Optional[_AutoLayerBudget] = None, *,
                           cause: Optional[str] = None) -> None:
        """Store how ``_effective_gpu_layers()`` chose *layers* as
        ``self.last_gpu_sizing``, a dict with ``mode`` ("configured": auto off
        or an explicit n_gpu_layers; "unmeasurable": auto on, no VRAM reading;
        "auto": sized from free VRAM), ``layers``, ``n_ctx`` and ``n_cpu_moe``
        (the load's resolved value) with ``n_cpu_moe_auto`` (True when the
        automatic sizing chose it). An "auto" record also carries
        ``free_bytes``, ``total_bytes``, ``model_bytes``, ``kv_bytes`` and
        ``overhead_bytes`` from *budget*, ``projector_bytes`` (the part of
        ``overhead_bytes`` that is the projector, :meth:`_projector_vram_bytes`),
        and ``cause`` for a placement that left weights off the GPU.
        ``n_ubatch`` is present when it is smaller than n_batch."""
        record = {"mode": mode, "layers": layers, "n_ctx": self.n_ctx,
                  "n_cpu_moe": self._load_n_cpu_moe(),
                  "n_cpu_moe_auto": bool(budget is not None
                                         and budget.moe_cpu_layers > 0)}
        if self.context_room_tokens_kept:
            record["room_ctx"] = self.context_room_tokens_kept
        if budget is not None:
            record.update(free_bytes=budget.free, total_bytes=budget.total,
                          model_bytes=budget.model, kv_bytes=budget.kv,
                          overhead_bytes=budget.overhead,
                          projector_bytes=self._projector_vram_bytes())
        if self.effective_n_ubatch:
            record["n_ubatch"] = self.effective_n_ubatch
        if cause is not None:
            record["cause"] = cause
        self.last_gpu_sizing = record

    def _moe_ram_bytes_per_token(self, n_cpu_moe: int) -> int:
        """Expert-weight bytes one generated token reads from system RAM when
        the experts of the first *n_cpu_moe* layers live there: their bytes
        times the share of experts the router selects per token
        (``expert_used_count / expert_count``). 0 for a dense model, for
        *n_cpu_moe* <= 0, or when the header does not declare both counts."""
        pinned = self._moe_pinned_bytes(n_cpu_moe)
        if pinned <= 0:
            return 0
        from localm.model_manager.gguf import gguf_expert_counts
        n_expert, n_used = gguf_expert_counts(Path(self.model_path))
        if n_expert <= 0 or n_used <= 0:
            return 0
        return pinned * min(n_used, n_expert) // n_expert

    def _host_resident_bytes(self, n_cpu_moe: Optional[int] = None) -> Optional[int]:
        """Weight bytes a load with every layer on the GPU keeps in system RAM:
        the model file's bytes minus :meth:`_vram_model_bytes` for this load's
        n_cpu_moe, so the input layer and any pinned routed experts. None when
        the file size cannot be read, or when n_cpu_moe is
        above 0 and the per-block byte probe failed. An input-layer probe
        failure counts the input layer as 0 bytes here. *n_cpu_moe* replaces
        the load's own (``_load_n_cpu_moe``)."""
        try:
            model_bytes = self._model_bytes()
        except OSError:
            return None
        if model_bytes <= 0:
            return None
        if n_cpu_moe is None:
            n_cpu_moe = self._load_n_cpu_moe()
        if n_cpu_moe > 0 and not self._block_bytes():
            return None
        return max(0, model_bytes - self._base_vram_model_bytes(n_cpu_moe))

    def _cpu_held_weight_bytes(self, gpu_layers: int,
                               n_cpu_moe: Optional[int] = None) -> Optional[int]:
        """Weight bytes a load with *gpu_layers* below 99 keeps in system RAM:
        the whole file for 0, else the input layer, every repeating block
        llama.cpp leaves on the CPU (blocks below ``n_layer + 1 - gpu_layers``)
        and the routed experts this load's n_cpu_moe pins in the blocks on
        the GPU. None when the file size or the per-block byte probe cannot
        be read. An input-layer probe failure counts the input layer as 0
        bytes here. *n_cpu_moe* replaces the load's own (``_load_n_cpu_moe``)."""
        try:
            model_bytes = self._model_bytes()
        except OSError:
            return None
        if model_bytes <= 0:
            return None
        if gpu_layers <= 0:
            return model_bytes
        blocks = self._block_bytes()
        if not blocks:
            return None
        gpu_start = max(max(blocks) + 2 - gpu_layers, 0)
        if n_cpu_moe is None:
            n_cpu_moe = self._load_n_cpu_moe()
        outside_blocks = max(0, model_bytes - sum(total for total, _ in blocks.values()))
        input_bytes = max(0, model_bytes - self._base_vram_model_bytes(0))
        held = min(outside_blocks, input_bytes)
        for block, (total, experts) in blocks.items():
            if block < gpu_start:
                held += total
            elif block < n_cpu_moe:
                held += experts
        return min(held, model_bytes)

    def _cpu_row_lookup_bytes(self, gpu_layers: int) -> Optional[int]:
        """Bytes of the row-lookup embedding tables a load with *gpu_layers* on
        a GPU keeps in system RAM (``gguf_row_lookup_bytes``; the output layer
        is on the CPU when *gpu_layers* is 0 or less). None when the probe
        cannot read the model. Never raises."""
        from localm.model_manager.gguf import gguf_row_lookup_bytes
        try:
            return gguf_row_lookup_bytes(
                Path(self.model_path), gpu_layers <= 0,
                _parsed=self._gguf_parsed_tensor_entries())
        except Exception as exc:  # contracted not to raise - surface if it does
            from localm.debuglog import logger as _dbg
            _dbg.debug("mmap: row-lookup byte count failed (%s)", type(exc).__name__)
            return None

    def _cpu_draft_weight_bytes(self, layers_on_gpu: bool = True) -> int:
        """The draft model's file bytes when this load runs it on the CPU
        (``spec_source`` "draft" with a readable ``spec_draft_model``, and
        ``draft_model_on_gpu`` False or *layers_on_gpu* False), else 0.
        Never raises."""
        if (getattr(self, "spec_source", None) != "draft"
                or (layers_on_gpu and getattr(self, "draft_model_on_gpu", True))):
            return 0
        raw = getattr(self, "spec_draft_model", None)
        if not raw:
            return 0
        try:
            from localm.model_manager.gguf import gguf_file_bytes
            return max(0, int(gguf_file_bytes(Path(raw))))
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("mmap: draft model byte count failed (%s)", type(exc).__name__)
            return 0

    @staticmethod
    def _layers_reach_a_gpu(gpu_readings) -> bool:
        """Whether a load's GPU layers can land on a GPU: False when the native
        runtime ships no GPU backend library
        (``discover.native_backend_has_gpu``); else, on a build whose GPU index
        space list_gpus cannot see (Vulkan, SYCL), whether the native device
        registry lists a device; else whether *gpu_readings* (this load's
        list_gpus reading) is non-empty."""
        discover = _discover_module()
        if discover.native_backend_has_gpu() is False:
            return False
        if discover._native_gpu_index_space_is_opaque():
            return bool(discover.native_gpu_devices())
        return bool(gpu_readings)

    @staticmethod
    def _ram_reading() -> tuple[Optional[int], Optional[int]]:
        """``(total, available)`` system RAM bytes (:func:`ram_reading`)."""
        return ram_reading()

    @staticmethod
    def _commit_reading() -> Optional[int]:
        """Bytes the machine can still commit (:func:`commit_reading`)."""
        return commit_reading()


    @staticmethod
    def _devices_read_lazily() -> bool:
        """Whether every device llama.cpp will place layers on keeps its
        file-mapped tensors mapped: the runtime's own registry
        (``discover.runtime_devices``, crash-isolated) lists at least one
        discrete GPU (``GGML_DEV_TYPE_GPU``; integrated GPUs are dropped beside
        a discrete one) and each is a CUDA, ROCm, Vulkan or SYCL device, the
        backends whose discrete devices report mmap support. False when the
        registry cannot answer, lists no such device, or lists another kind.
        Never raises."""
        try:
            from localm.inference.backends.llamacpp import _loader
            visible = [d for d in _discover_module().runtime_devices()
                       if d.get("type") == _loader.GGML_DEV_TYPE_GPU]
            return bool(visible) and all(
                re.fullmatch(r"(CUDA|ROCm|HIP|Vulkan|SYCL)\d*", str(d.get("name", "")))
                for d in visible)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("mmap: device registry read failed (%s)", type(exc).__name__)
            return False

    def _lazy_mapped_bytes(self) -> int:
        """Bytes of this model's weights the runtime keeps file-mapped even when
        the load reads the model into memory: 0 unless the provisioned runtime
        reads marked tensors on demand (:func:`runtime_maps_lazy_tensors`),
        every device it places layers on supports that
        (:meth:`_devices_read_lazily`), and the header names the tensors
        (:func:`localm.model_manager.gguf.gguf_lazy_mapped_bytes`). Never
        raises; a count that fails is 0."""
        try:
            from localm.model_manager.gguf import gguf_lazy_mapped_bytes
            lazy = gguf_lazy_mapped_bytes(
                Path(self.model_path), _parsed=self._gguf_parsed_tensor_entries()) or 0
            if lazy <= 0:
                return 0
            if not runtime_maps_lazy_tensors():
                _note_unchecked_runtime_build()
                return 0
            return lazy if self._devices_read_lazily() else 0
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("mmap: lazy-mapped byte count failed (%s)", type(exc).__name__)
            return 0

    def _mmap_byte_counts(self, gpu_layers: int, on_gpu: bool, n_cpu_moe: int
                          ) -> tuple[Optional[int], Optional[int], bool]:
        """``(host, read, per_token)`` for a load with *gpu_layers*
        (reaching a GPU when *on_gpu*) and *n_cpu_moe*: the weight bytes it
        keeps in system RAM (with a projector on the CPU,
        :meth:`_cpu_projector_bytes`), the part of them the CPU reads while
        generating, and whether those are read on every token (pinned routed
        experts or a draft model on the CPU). ``(None, None, False)`` when a
        byte count fails. Changes nothing."""
        full = gpu_layers >= self._DEFAULT_GPU_LAYERS
        per_token = False
        try:
            if full and on_gpu:
                host = self._host_resident_bytes(n_cpu_moe)
                per_token = n_cpu_moe > 0
            else:
                host = self._cpu_held_weight_bytes(gpu_layers if on_gpu else 0, n_cpu_moe)
            if host is None:
                return None, None, False
            lookup = self._cpu_row_lookup_bytes(gpu_layers if on_gpu else 0)
            read = host if lookup is None else max(0, host - lookup)
            draft = self._cpu_draft_weight_bytes(on_gpu)
            projector = self._cpu_projector_bytes(on_gpu)
            return host + draft + projector, read + draft, per_token or draft > 0
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("mmap: host-resident byte count failed (%s)", type(exc).__name__)
            return None, None, False

    def _mmap_plain_bytes(self, host: Optional[int], on_gpu: bool) -> Optional[int]:
        """The part of *host* a load that reads the model into memory really
        allocates: *host* less :meth:`_lazy_mapped_bytes`. None when *host* is
        unknown, nothing is subtracted, or the mapped part is not smaller than
        *host* (a header that disagrees with the file). Never raises."""
        if host is None or not on_gpu:
            return None
        try:
            lazy = self._lazy_mapped_bytes()
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("mmap: lazy-mapped byte count failed (%s)", type(exc).__name__)
            return None
        return host - lazy if 0 < lazy < host else None

    def _mmap_decision_for(self, setting, gpu_layers: int, on_gpu: bool,
                           host: Optional[int], read: Optional[int], per_token: bool,
                           total: Optional[int], available: Optional[int],
                           commit: Optional[int] = None,
                           plain: Optional[int] = None) -> MmapDecision:
        """The :class:`MmapDecision` for the byte counts of
        :meth:`_mmap_byte_counts`, a RAM reading and a commit reading. Changes
        nothing."""
        full = gpu_layers >= self._DEFAULT_GPU_LAYERS
        decision = decide_use_mmap(setting, full and on_gpu, host, total, available, read,
                                   commit, plain)
        if not on_gpu and gpu_layers > 0 and decision.reason == "partial_offload":
            decision = decision._replace(reason="no_gpu")
        if (per_token and decision.reason == "exceeds_ram" and read is not None
                and available is not None
                and read + HOST_RAM_HEADROOM_BYTES > available):
            decision = decision._replace(reason="cpu_exceeds_ram")
        return decision

    def configured_gpu_layers(self) -> Optional[int]:
        """The n_gpu_layers a load uses as configured: the configured value
        when auto sizing is off or n_gpu_layers is set to anything but the
        "everything" default; None when auto sizing decides it."""
        if (not getattr(self, "n_gpu_layers_auto", False)
                or self.n_gpu_layers != self._DEFAULT_GPU_LAYERS):
            return int(self.n_gpu_layers)
        return None

    def predict_placement(self, free_vram: Optional[int] = None,
                          total_vram: Optional[int] = None,
                          ram_available: Optional[int] = None,
                          ram_total: Optional[int] = None) -> Optional[dict]:
        """What a load of this model would do, without loading it or changing
        any attribute a load reads. *free_vram*/*total_vram* replace the GPU
        reading (one GPU), *ram_available*/*ram_total* the RAM reading; None
        takes the live reading.

        Returns ``{"layers", "full", "n_cpu_moe", "mmap", "host_bytes",
        "cpu_read_bytes", "ram_available", "reads_from_disk"}`` sized as
        :meth:`_effective_gpu_layers` and :meth:`_resolve_use_mmap` size a load
        (``mmap`` is the :class:`MmapDecision` reason). ``reads_from_disk`` is
        True when weights the CPU reads on every token (layers on the CPU, or
        routed experts or a draft model in system RAM) do not fit available RAM
        with :data:`HOST_RAM_HEADROOM_BYTES` to spare, whatever ``use_mmap`` is,
        so generating reads them from the model file; False for a load that reads
        them into memory because they fit the commit room (``fits_commit``). None when the load would
        spread over two or more GPUs, a GPU split is configured, VRAM cannot be
        read, or the model's bytes cannot be counted. Reads the GGUF header and
        may take a GPU and a RAM reading; must not run on an event loop thread."""
        from localm.inference.backends.llamacpp import _loader
        with _loader.measuring():
            return self._predict_placement(free_vram, total_vram, ram_available, ram_total)

    def _predict_placement(self, free_vram: Optional[int], total_vram: Optional[int],
                           ram_available: Optional[int], ram_total: Optional[int]) -> Optional[dict]:
        """:meth:`predict_placement` inside its measuring block."""
        if self._gpu_split_configured():
            return None
        if free_vram is None:
            split_free, split_total, devices = self._split_free_total_bytes()
            if devices >= 2:
                return None
            free_vram = split_free if split_free is not None else self._free_vram_bytes()
            total_vram = split_total if split_total is not None else self._total_vram_bytes()
        if free_vram is None or self._model_bytes() <= 0:
            return None
        configured_moe = int(getattr(self, "n_cpu_moe", 0) or 0)
        configured_layers = self.configured_gpu_layers()
        if configured_layers is not None:
            layers, n_cpu_moe = configured_layers, configured_moe
        else:
            unset = object()
            kept = vars(self).get("context_room_tokens_kept", unset)
            try:
                budget = self._auto_gpu_layers_budget(reading=(int(free_vram), total_vram))
            finally:
                if kept is unset:
                    vars(self).pop("context_room_tokens_kept", None)
                else:
                    self.context_room_tokens_kept = kept
            if budget is None:
                return None
            layers = budget.layers
            n_cpu_moe = budget.moe_cpu_layers if budget.moe_cpu_layers > 0 else configured_moe
        on_gpu = layers > 0
        host, read, per_token = self._mmap_byte_counts(layers, on_gpu, n_cpu_moe)
        plain = self._mmap_plain_bytes(host, on_gpu)
        if host is None:
            return None
        if ram_available is None:
            ram_total, ram_available = self._ram_reading()
        decision = self._mmap_decision_for(getattr(self, "use_mmap", "auto"), layers, on_gpu,
                                           host, read, per_token, ram_total, ram_available,
                                           self._commit_reading(), plain)
        full = layers >= self._DEFAULT_GPU_LAYERS
        from_disk = ((not full or per_token) and read is not None and read > 0
                     and ram_available is not None
                     and read + HOST_RAM_HEADROOM_BYTES > ram_available
                     and decision.reason != "fits_commit")
        return {"layers": layers, "full": full, "n_cpu_moe": n_cpu_moe,
                "mmap": decision.reason, "host_bytes": host, "cpu_read_bytes": read,
                "ram_available": ram_available, "reads_from_disk": bool(from_disk)}

    def _resolve_use_mmap(self, gpu_layers: int, gpu_readings) -> MmapDecision:
        """This load's :class:`MmapDecision` for *gpu_layers* and the configured
        ``use_mmap`` (read via getattr, ``auto`` when absent), stored as
        ``last_mmap_decision`` and logged at debug.

        System RAM is read once for every load except ``on``, against the
        weights the load keeps in system RAM: :meth:`_host_resident_bytes`
        with every layer on a GPU, else :meth:`_cpu_held_weight_bytes` (the
        whole file when the layers cannot reach a GPU, see
        :meth:`_layers_reach_a_gpu` on *gpu_readings*), plus
        :meth:`_cpu_draft_weight_bytes`. The decision's ``cpu_read_bytes`` is
        those weights minus :meth:`_cpu_row_lookup_bytes` (all of them when
        that probe fails). An auto load whose layers cannot reach a GPU keeps
        the runtime default with reason ``no_gpu``, or ``cpu_exceeds_ram``
        when the weights the CPU reads do not fit available RAM. A full
        offload that does not fit is ``cpu_exceeds_ram`` instead of
        ``exceeds_ram`` when those weights include routed experts pinned by
        n_cpu_moe or a draft model on the CPU and the weights the CPU reads do
        not fit either. Logs :func:`describe_mmap_decision` at debug. Never
        raises: a failing GPU check counts as no GPU, and a failing byte count
        is unknown (``host_unknown`` for a full offload)."""
        setting = getattr(self, "use_mmap", "auto")
        full = gpu_layers >= self._DEFAULT_GPU_LAYERS
        mode = setting.strip().lower() if isinstance(setting, str) else ""
        from localm.debuglog import logger as _dbg
        if mode == "on":
            decision = decide_use_mmap(setting, full, None, None, None)
        else:
            on_gpu = gpu_layers > 0
            if on_gpu:
                try:
                    on_gpu = self._layers_reach_a_gpu(gpu_readings)
                except Exception as exc:
                    _dbg.debug("mmap: GPU presence check failed (%s)", type(exc).__name__)
                    on_gpu = False
            host, read, per_token = self._mmap_byte_counts(
                gpu_layers, on_gpu, self._load_n_cpu_moe())
            plain = self._mmap_plain_bytes(host, on_gpu)
            total = available = commit = None
            if host is not None:
                total, available = self._ram_reading()
                commit = self._commit_reading()
            decision = self._mmap_decision_for(setting, gpu_layers, on_gpu, host, read,
                                               per_token, total, available, commit, plain)
        self.last_mmap_decision = decision
        _dbg.debug("%s (host %s bytes, plain %s bytes, CPU read %s bytes, RAM available %s of "
                   "%s bytes, commit available %s bytes)",
                   describe_mmap_decision(setting, decision), decision.host_bytes,
                   decision.plain_bytes, decision.cpu_read_bytes, decision.ram_available,
                   decision.ram_total, decision.commit_available)
        return decision

    def _effective_gpu_layers(self) -> int:
        """The n_gpu_layers this load will actually use, and the n_cpu_moe it
        uses (``effective_n_cpu_moe``).

        Auto only acts when it is ON and the user left n_gpu_layers at the
        "everything" default (99): an explicit value (e.g. -g 24) is honoured
        verbatim, and so is a configured n_cpu_moe above 0. For a
        Mixture-of-Experts model that does not fit, auto keeps routed experts
        in system RAM before it moves whole layers to the CPU (see
        :meth:`_auto_gpu_layers_budget`). Whenever auto leaves layers off the
        GPU it prints a one-line notice naming the actual cause and logs it at
        WARNING; a placement that keeps every layer on the GPU with routed
        experts in system RAM is printed as a dim line and logged at INFO.
        When VRAM is unmeasurable it says so and attempts the configured
        value.

        A load that spreads over two or more GPUs is sized by its placement
        (:meth:`_plan_gpu_placement`), which decides both counts per device.

        Records the decision in ``last_gpu_sizing`` (see
        :meth:`_record_gpu_sizing`)."""
        self.effective_n_cpu_moe = int(getattr(self, "n_cpu_moe", 0) or 0)
        self.effective_n_ubatch = 0
        self.held_by = None
        placement = self._plan_gpu_placement()
        if placement is not None:
            return self._placement_gpu_layers(placement)
        if not self.n_gpu_layers_auto or self.n_gpu_layers != self._DEFAULT_GPU_LAYERS:
            # Auto off, or an explicit choice: respected as-is.
            self._record_gpu_sizing("configured", self.n_gpu_layers)
            return self.n_gpu_layers
        budget = self._auto_gpu_layers_budget()
        if budget is not None and self._draft_moved_after_failed_reading():
            budget = self._auto_gpu_layers_budget()
        if budget is None:
            # Unmeasurable VRAM still needs a working default: attempt the
            # configured value. A debug line rather than a per-load console
            # notice; a full offload that then does not fit fails loudly in
            # load()'s except handler.
            from localm.debuglog import logger as _dbg
            _dbg.debug("gpu layers auto: VRAM not measurable; using configured "
                       "n_gpu_layers=%s", self.n_gpu_layers)
            self._record_gpu_sizing("unmeasurable", self.n_gpu_layers)
            return self.n_gpu_layers
        if budget.moe_cpu_layers > 0:
            self.effective_n_cpu_moe = budget.moe_cpu_layers
        self.effective_n_ubatch = budget.n_ubatch
        auto = budget.layers
        if auto >= self._DEFAULT_GPU_LAYERS and budget.moe_cpu_layers == 0:
            self._record_gpu_sizing("auto", auto, budget)
            return auto                        # full offload fits - no scary notice
        count = self._cached_layer_count()
        of = f"{count}" if count else f"~{self._ASSUMED_LAYERS} (estimated)"
        cause, maybe_blind = self._auto_gpu_layers_cause(budget)
        self._record_gpu_sizing("auto", auto, budget, cause=cause)
        blind = maybe_blind and self._free_reading_may_be_blind()
        blind_note = ("  [yellow](this reading may not see other processes' "
                      "VRAM use)[/yellow]" if blind else "")
        by_layer = self._moe_expert_bytes_by_layer()
        moe_layers = len(by_layer)
        pinned_layers = sum(1 for layer in by_layer if layer < budget.moe_cpu_layers)
        from rich.markup import escape
        from localm.debuglog import logger as _dbg
        if auto >= self._DEFAULT_GPU_LAYERS:
            window = (self.context_room_tokens_kept
                      or budget.kv // max(1, self._kv_bytes_per_token()))
            room = (f", keeping room for a {window:,}-token context"
                    if window > self.n_ctx else "")
            what = (f"every layer on the GPU; the routed experts of "
                    f"{pinned_layers} of {moe_layers} layers stay in system RAM"
                    f"{room} (Mixture-of-Experts)")
            console.print(f"[dim]  moe placement: {escape(what)} - {escape(cause)}."
                          f"{blind_note}[/dim]")
            _dbg.info("gpu layers auto: %s: %s - %s", Path(self.model_path).name,
                      what, cause)
            return auto
        if budget.moe_cpu_layers > 0:
            what = (f"offloading {auto}/{of} layers to the GPU, the rest on CPU "
                    f"(slower), with every layer's routed experts in system RAM "
                    f"(Mixture-of-Experts)")
            override = "Set n_cpu_moe or n_gpu_layers to override"
        else:
            what = (f"offloading {auto}/{of} layers to the GPU, the rest on CPU "
                    f"(slower)")
            override = "Set n_gpu_layers to override"
        console.print(
            f"[yellow]  gpu layers auto:[/yellow] {what} - {escape(cause)}.{blind_note} "
            f"{override}, or n_gpu_layers_auto false."
        )
        _dbg.warning("gpu layers auto: %s: %s - %s%s", Path(self.model_path).name,
                     what, cause, " (the free reading may not see other processes' "
                     "VRAM use)" if blind else "")
        return auto
