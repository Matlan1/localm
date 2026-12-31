# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF backend - drives our native ctypes wrapper around llama.dll through an
isolated worker PROCESS (see llamacpp/_runner.py and llamacpp/_worker.py).

The model's whole lifecycle (load, generate, tokenize, grammar-check, unload)
runs in a disposable child process, not here: llama_model_load_from_file (and
every later context-grow, which hits the same native call class) can
hard-abort the WHOLE PROCESS on a native CUDA/HIP driver failure, and no Python
try/except can catch that. The isolation boundary wraps the model's ENTIRE
lifecycle, not just the load call: a model goes on to serve many later
requests, context growth is as abort-prone as the initial load, and a
ctypes.c_void_p model/context pointer is meaningless outside the process that
created it. A crash in the child kills only the child; this process reports it
as a clean, catchable error and the backend reloads fresh on the next request.

This class itself (GgufBackend) stays a thin, parent-side proxy: preflight
VRAM sizing (VramSizingMixin, shared with the child) still runs here, before
a child is even spawned, so a load that can never fit still fails fast
without paying a process-spawn cost.
"""

from __future__ import annotations

import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Sequence

from rich.markup import escape

from localm.console import console

from .base import (AdapterLoadError, BaseBackend, ModelFileDamagedError,
                   ModelFileNeedsReconversionError,
                   ModelFileUnreadableError, ModelLoadCancelled,
                   LoadFailedError, ModelNeedsConversionError,
                   ModelNeedsNewerRuntimeError,
                   ModelRefusedError, NotEnoughMemoryError, PerThread,
                   RuntimeBrokenError, RuntimeCrashError, RuntimeMissingError,
                   SplitModelIncompleteError,
                   PretokenizerUnsafeInputError, PretokenizerUnusableModelError,
                   UnsupportedModelRoleError, WorkerDiedError)
from .llamacpp._runner import RunnerBusy
from localm.model_manager.gguf import newer_runtime_need as _newer_runtime_need
from .weight_scale import refusal_message, weight_scale_refusal

if TYPE_CHECKING:
    from localm.inference.parallel_setting import ParallelSetting
from .llamacpp._sizing import VramSizingMixin, oom_kill_reading

# Process-wide latch: the count_messages_tokens RPC warning prints once per process.
_count_messages_tokens_rpc_warned = False


# Statuses the child reports once speculation has stopped for the rest of a
# model's life. A per-call status outside this set says nothing about whether
# the model can still speculate: an image turn does not speculate, and that does
# not mean the next text turn will not.
_MTP_STOPPED = frozenset({
    "rewind-unsupported", "draft-context-full", "hidden-state-refused",
    "context-refused", "no-ctx-type-field", "draft-prefill-failed",
    "draft-prefill-error", "draft-trim-error", "no-mtp-graph",
})


def _mtp_status_kind(status) -> str:
    """The part of an MTP status before its ``:`` detail suffix."""
    return str(status or "").split(":", 1)[0]


def _driver_cards_for_worker(gpu_layers: int, gpus: list, chosen: Optional[list],
                             card: Optional[dict], shown: bool = True) -> list:
    """The ``discover.list_gpus`` entries of the cards the model process loads on, in the order
    it counts them, whose free memory it reads from their drivers, so that it starts no
    probe daemon of its own: the *chosen* ones (``gpu_devices`` entries, whose PCI id each
    takes along) of the reading *gpus*, else the one card *card* (``discover.load_card_reading``)
    of the load. *shown*: whether the process sees only the chosen ones, counted from 0. [] for a load without layers on a GPU, where the runtime bounds its cards
    itself, for several cards that are not *shown* alone, and when one of them is not in the reading or
    does not report its memory."""
    from .llamacpp._sizing import _discover_module
    if gpu_layers == 0 or not _discover_module().reads_from_driver():
        return []
    if not chosen:
        return [card["card"]] if card is not None else []
    if len(chosen) > 1 and not shown:
        return []
    by_index = {g.get("index"): g for g in gpus}
    cards = [dict(by_index.get(d.get("index")) or {}, device_id=d.get("device_id")) for d in chosen]
    return cards if all(isinstance(c.get("free"), int) and not c.get("integrated") for c in cards) else []


def _count(value) -> int:
    """A non-negative int from an envelope field, 0 when absent or not a number."""
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


class _CardsNotFreeAgain(Exception):
    """The cards have less free than the load was sized with, after its measuring ended."""


class _MemoryTaken(Exception):
    """The load failed for lack of graphics memory, and a card has clearly less free than it was
    planned with. ``failure`` is what the load raised."""

    def __init__(self, failure: BaseException) -> None:
        super().__init__(str(failure))
        self.failure = failure


# The worker's message when llama_init_from_model returned NULL: the runtime
# loaded the weights, then could not create the context.
_CONTEXT_FAILED_MSG = "Failed to create llama context"


def load_again_text(model: str) -> str:
    """What the person is told when *model* is loaded once more because another program took memory."""
    return (f"Another program took graphics memory while {model} was loading. "
            "LocaLM loads it again with what is free now.")


# Parameters of a load that change nothing of what it puts on the cards: readings, and how far the
# context may grow later.
_READINGS = frozenset({"driver_cards", "pin_check", "pin_host_bytes", "vram_idle_cap", "n_ctx_max", "ctx_vram_window"})


def _same_plan(one: dict, other: Optional[dict]) -> bool:
    """Whether two loads put the same on the same cards."""
    return other is not None and all(one.get(k) == other.get(k) for k in (one.keys() | other.keys()) - _READINGS)


def _is_newer_runtime_refusal(exc: BaseException) -> bool:
    """True when the load error *exc* is the runtime refusing a model newer
    than itself: a plain load error whose text :func:`_newer_runtime_need`
    names, never a runner crash or an error in localm."""
    from .llamacpp._runner import NativeLoadCrashError, UnexpectedLoadError
    if isinstance(exc, (NativeLoadCrashError, UnexpectedLoadError)):
        return False
    return _newer_runtime_need(str(exc)) is not None


# llama.cpp's error when system RAM cannot hold the weights it reads into a plain
# buffer (llama-model.cpp: "unable to allocate %s buffer" with the buffer type
# name, which is "CPU" for plain memory; "CPU_Mapped", a GPU or a pinned host
# buffer name a different thing).
_CPU_BUFFER_FAILURE_RE = re.compile(r"unable to allocate CPU buffer(?![\w])")
# The same failure for any buffer type.
_BUFFER_FAILURE_RE = re.compile(r"unable to allocate \S{1,40} buffer|out of memory", re.IGNORECASE)
# The opening of the binding's error for a model llama.cpp itself refused to load.
_MODEL_REFUSED_MSG = "Failed to load model: "
# The opening of the runner's error for a load that passed its time limit.
_TIMED_OUT_MSG = "Model load timed out"


def _read_failed_for_memory(exc: BaseException, oom_killed: bool = False) -> bool:
    """True when the load error *exc* shows that system RAM ran out while the
    weights were read into memory: llama.cpp's own error for the plain CPU
    buffer, or (*oom_killed*, the kernel's out-of-memory killer ended the
    worker) a native crash outside context creation and the draft-model load.
    False for everything else: a timeout, a cancelled load, a failure in the
    context, in VRAM or in localm, a crash with another cause and the model
    refusals."""
    from .llamacpp._runner import NativeLoadCrashError
    if type(exc) is NativeLoadCrashError:
        return bool(oom_killed) and exc.phase not in ("context", "draft")
    if type(exc) is not RuntimeError:
        return False
    text = str(exc)
    return (not text.startswith("Model load timed out") and _CONTEXT_FAILED_MSG not in text
            and bool(_CPU_BUFFER_FAILURE_RE.search(text)))


# llama.cpp's own reasons for refusing to read a GGUF file: the gguf reader's
# "gguf_init_from_*" lines and the loader's corrupt/incomplete-file lines.
_DAMAGED_FILE_RE = re.compile(
    r"(gguf_init_from_\w+: [^\r\n]{1,300}"
    r"|[^\r\n]{0,200}(?:model is corrupted|corrupted or incomplete|"
    r"data is not within the file bounds)[^\r\n]{0,100})")


# The gguf reader's line when it cannot open the file, ending in the C
# library's reason in parentheses. The quoted path is bounded so a match stays
# linear in the text's length. See test_unopenable_file_reason_reads_the_system_reason.
_OPEN_FAILED_RE = re.compile(
    r"gguf_init_from_\w+: failed to open GGUF file '[^\r\n]{0,1024}' \(([^\r\n()]{1,200})\)")


def _damaged_file_reason(exc: BaseException) -> Optional[str]:
    """The native reader's one-line reason when *exc*'s text shows llama.cpp
    refused to read the model file because its contents are malformed or
    incomplete, else None. A file that needs something this runtime does not
    know (:func:`_newer_runtime_need`, a tensor type among them) is a file newer
    than the runtime, and a file the reader could not open
    (``_unopenable_file_reason``) is not known to be damaged."""
    match = _DAMAGED_FILE_RE.search(str(exc))
    if (match is None or "ggml type" in match.group(1)
            or _newer_runtime_need(match.group(1)) is not None
            or "failed to open" in match.group(1)):
        return None
    return match.group(1).strip()


def _unopenable_file_reason(exc: BaseException) -> Optional[str]:
    """The operating system's reason (for example "Permission denied") when
    *exc*'s text shows llama.cpp's gguf reader could not open the model file,
    else None."""
    match = _OPEN_FAILED_RE.search(str(exc))
    return match.group(1).strip() if match is not None else None


def _unreadable_message(name: str, reason: str, *, reporter: str = "the system") -> str:
    """The refusal text for a model file that cannot be opened, with the *reason*
    *reporter* gave."""
    return (f"{name} could not be opened: {reporter} reported \"{reason}\". Check that "
            f"the file exists, that this account may read it and that no other program "
            f"holds it open, then try again.")


def _damaged_message(name: str, reason: str, *, reader: str = "localm") -> str:
    """The refusal text for a model file that is damaged or incomplete, with the
    *reason* *reader* found."""
    return (f"{name} is damaged or not a valid model file: {reader} could not read it "
            f"({reason}). Download it again, or remove it from your models.")


def _damaged_error(name: str, reason: str, *, reader: str = "localm") -> ModelFileDamagedError:
    """The :class:`ModelFileDamagedError` of :func:`_damaged_message`."""
    return ModelFileDamagedError(_damaged_message(name, reason, reader=reader), detail=reason)


_REPAIRED_COPY_REFUSED = (
    "localm added the missing scale tensors in a repaired copy, but llama.cpp still "
    "refuses that copy")


def _runtime_label() -> str:
    """A phrase naming the llama.cpp runtime localm loads (``runtime_in_use``):
    the ``LLAMA_CPP_LIB`` library, the ``binary_dir`` setting's runtime, or the
    build ``setup-llama`` recorded (``installed_build``); "the llama.cpp
    runtime" when none can be named. An amd-rocm build
    (``<rocm tag>-cpu-<llama.cpp tag>``) is named by the llama.cpp release it is
    built from, with the ROCm build tag after it."""
    from localm.setup_llama.runtime_dir import installed_build, runtime_in_use
    in_use = runtime_in_use()
    source = in_use.get("source")
    if source == "LLAMA_CPP_LIB":
        return "the llama.cpp library LLAMA_CPP_LIB names"
    if source == "binary_dir":
        return "the llama.cpp runtime the binary_dir setting names"
    build = installed_build() if source == "provisioned" else None
    if not build:
        return "the llama.cpp runtime"
    rocm_tag, sep, upstream_tag = build.partition("-cpu-")
    if sep and rocm_tag and upstream_tag and in_use.get("backend") == "amd-rocm":
        return f"llama.cpp {upstream_tag} (AMD ROCm build {rocm_tag})"
    return f"llama.cpp {build}"


def _runtime_in_use() -> str:
    """A sentence naming the llama.cpp runtime in use (:func:`_runtime_label`)
    and the release this localm ships."""
    from localm.setup_llama.runtime_dir import runtime_in_use
    from localm.setup_llama.versions import machine_release_tag
    return (f"The runtime in use is {_runtime_label()}; this localm ships llama.cpp "
            f"{machine_release_tag(runtime_in_use().get('backend'))}")


def _load_failure_message(exc: BaseException, hint: str = "") -> str:
    """The user-facing text for a failed native load, from the worker's error
    *exc*, plus *hint* (extra sentences, may be empty).

    Advice to install or repair the runtime is added only when nothing shows
    the runtime works: not for a crash the runner placed in context creation or
    in the draft-model load, for a context the runtime created as NULL after
    loading the weights, or for a model llama.cpp itself refused to load. A
    crash report from the runner already carries its own advice, so none is
    appended to it."""
    from .llamacpp._loader import runtime_failure_kind
    from .llamacpp._runner import NativeLoadCrashError, UnexpectedLoadError
    reason = str(exc).strip() or type(exc).__name__
    kind = runtime_failure_kind(reason)
    if reason and reason[-1] not in ".!?":
        reason += "."
    if isinstance(exc, UnexpectedLoadError) and kind is None:
        return (f"The model failed to load because of an unexpected error in "
                f"localm: {reason}{hint}\n"
                f"This is not a problem with the llama.cpp runtime; "
                f"localm bug-report  sends the details to the maintainer.")
    if isinstance(exc, NativeLoadCrashError):
        prefix = ("The model failed to load" if exc.phase in ("context", "draft")
                  else "Native llama runtime failed to load")
        return f"{prefix}: {reason}{hint}"
    if kind == "missing":
        return ("The llama.cpp runtime is not installed, so no model can run."
                f"{hint}\nInstall it with:  localm setup-llama")
    if kind == "broken":
        # load_lib's own text already gives the command for a wrong or partial build.
        repair = ("" if "setup-llama" in reason
                  else "\nRepair it with:  localm setup-llama --force")
        return f"The llama.cpp runtime could not be started: {reason}{hint}{repair}"
    need = _newer_runtime_need(reason)
    if need:
        return (f"The model failed to load: this llama.cpp runtime does not know "
                f"{need} - the model is newer than the runtime, which works.{hint}\n"
                f"{_runtime_in_use()}; update localm for a newer "
                f"runtime, or try upstream's newest release with  "
                f"localm setup-llama --tag latest  (which localm has not tested).")
    if reason.startswith(_CONTEXT_FAILED_MSG):
        return (f"The model failed to load: {reason} The weights loaded, so the "
                f"runtime itself works; the context did not fit - try a smaller "
                f"context (n_ctx), fewer GPUs (gpu_split_indices) or fewer GPU "
                f"layers (n_gpu_layers).{hint}")
    if reason.startswith(_TIMED_OUT_MSG):
        return f"The model failed to load: {reason}{hint}"
    if reason.startswith(_MODEL_REFUSED_MSG):
        return f"llama.cpp could not load this model. {reason}{hint}"
    return (f"Native llama runtime failed to load: {reason}{hint}\n"
            f"Repair it with:  localm setup-llama --force")


def _load_failure_error(exc: BaseException, hint: str = "") -> RuntimeError:
    """:func:`_load_failure_message` of a failed native load as the error class
    that names its reason. *hint*, when given, is the VRAM sentence, and makes
    a load llama.cpp refused a lack of memory."""
    from .llamacpp._loader import runtime_failure_kind, vc_runtime_line
    from .llamacpp._runner import NativeLoadCrashError, UnexpectedLoadError
    message = _load_failure_message(exc, hint)
    reason = str(exc).strip()
    first = reason.splitlines()[0] if reason else type(exc).__name__
    # A load notice shows the reason alone, without the commands of the message.
    other = LoadFailedError(message, detail=first)
    kind = runtime_failure_kind(reason)
    if isinstance(exc, UnexpectedLoadError) and kind is None:
        return other
    if isinstance(exc, NativeLoadCrashError):
        return RuntimeCrashError(message, detail=first)
    if kind == "missing":
        return RuntimeMissingError(message)
    if kind == "broken":
        return RuntimeBrokenError(message, detail=vc_runtime_line(reason))
    if (hint.strip() or reason.startswith(_CONTEXT_FAILED_MSG)
            or _CPU_BUFFER_FAILURE_RE.search(reason) or _BUFFER_FAILURE_RE.search(reason)):
        return NotEnoughMemoryError(message, detail=hint.strip())
    return other


# Whether a load on this thread prints its after-load VRAM line from a thread
# of its own (see vram_report_after_return).
_vram_report_deferral = threading.local()


@contextmanager
def vram_report_after_return():
    """Within it, a GgufBackend load on this thread prints its after-load VRAM
    line from a daemon thread of its own (kept as ``_vram_report_thread`` on
    the backend) and returns without waiting for that reading."""
    previous = getattr(_vram_report_deferral, "on", False)
    _vram_report_deferral.on = True
    try:
        yield
    finally:
        _vram_report_deferral.on = previous



_no_adapter_said = False


def _say_no_adapter_name(total) -> None:
    """Log at INFO, once per process, that no single Windows graphics adapter
    matches the GPU a load runs on (*total* bytes of VRAM, None when
    unreadable), so a margin learned below its video memory budget is neither
    kept in vram_margins.json nor recalled at a later load."""
    global _no_adapter_said
    if _no_adapter_said:
        return
    _no_adapter_said = True
    from localm.debuglog import logger as _dbg
    reason = ("its total video memory could not be read" if total is None else
              f"no single Windows graphics adapter matches its {total / 1024 ** 3:.1f} GB "
              "of video memory")
    _dbg.info("gguf: the GPU this model runs on could not be named (%s), so a margin "
              "learned below its Windows video memory budget is not kept across restarts "
              "and none is recalled", reason)

class GgufBackend(VramSizingMixin, BaseBackend):
    """
    Inference backend for GGUF model files.

    Drives our own ctypes binding to llama.dll inside an isolated worker
    process (see the module docstring) - this class never imports LlamaCpp or
    touches a native pointer itself. If the native runtime cannot be loaded,
    load() raises; there is no degraded fallback path.
    """

    # GGUF LoRA adapters to apply to the model: (path, scale) pairs, in order.
    adapters: Sequence[tuple[str, float]] = ()
    # The {"path", "scale"} of each adapter the last load applied.
    applied_adapters: Sequence[dict] = ()

    # The last reply's results. With parallel slots each thread reads those of
    # the reply that last ran on it.
    last_finish_reason = PerThread("stop", when=lambda b: b.parallel_slots > 1)
    last_grammar_dropped = PerThread(False, when=lambda b: b.parallel_slots > 1)
    last_mtp_active = PerThread(False, when=lambda b: b.parallel_slots > 1)
    last_mtp_call_status = PerThread("", when=lambda b: b.parallel_slots > 1)
    last_mtp_drafted = PerThread(0, when=lambda b: b.parallel_slots > 1)
    last_mtp_accepted = PerThread(0, when=lambda b: b.parallel_slots > 1)
    last_mtp_steps = PerThread(0, when=lambda b: b.parallel_slots > 1)
    last_mtp_paused_steps = PerThread(0, when=lambda b: b.parallel_slots > 1)
    last_mtp_skipped = PerThread("", when=lambda b: b.parallel_slots > 1)
    _mtp_stopped_this_call = PerThread(False, when=lambda b: b.parallel_slots > 1)
    last_speculation = PerThread(None, when=lambda b: b.parallel_slots > 1)

    # Parallel slots: the setting ("auto" or a count), the count the last load
    # asked the worker for, and what it reported back.
    parallel_slots_setting: ParallelSetting = 1
    parallel_copies = 1
    parallel_slots = 1
    parallel_note = ""
    draft_status = ""

    # The file the worker loads when it is not model_path (its scale-repaired
    # copy), and why a refusal for a missing weight scale still stands.
    _load_path: Optional[str] = None
    _scale_repair_note: Optional[str] = None

    def __init__(
        self,
        model_path: str,
        mmproj_path: Optional[str] = None,
        n_ctx: int = 4096,
        n_gpu_layers: int = 99,
        n_ctx_max: Optional[int] = None,
        n_ctx_grow: int = 4096,
        ctx_auto: bool = False,
        n_gpu_layers_auto: bool = False,
        vram_overhead_bytes: Optional[int] = None,
        moe_cache_mib: int = 0,
        cpu_threads: int = 0,
        n_cpu_moe: int = 0,
        mtp_enabled: bool = False,
        mtp_draft_tokens: Optional[int] = None,
        spec_source: Optional[str] = None,
        spec_draft_tokens: Optional[int] = None,
        spec_draft_model: Optional[str] = None,
        use_mmap: str = "auto",
        adapters: Optional[list] = None,
        parallel_slots: ParallelSetting = 1,
        kv_cache_type: str = "f16",
        ctx_reserve: int = 0,
        vram_margin: Optional[int] = None,
    ) -> None:
        self.model_path = str(Path(model_path).resolve())
        self.mmproj_path = mmproj_path   # multimodal projection GGUF
        self.adapters = [(os.path.abspath(p), float(s)) for p, s in (adapters or [])]
        self.applied_adapters = []
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        # Opt-in MoE expert placement: keep the expert weights of the first N
        # layers in system RAM (llama.cpp's --n-cpu-moe). 0 = off, the default.
        self.n_cpu_moe = n_cpu_moe
        # The use_mmap mode (auto, on, off). effective_use_mmap,
        # mmap_forced_by_ram, mmap_cpu_from_disk, mmap_ram_short_note and
        # mmap_disk_note are what the last load did with it: None / False / ""
        # until a load reports them.
        from localm.inference.mmap_setting import coerce_use_mmap
        mode = coerce_use_mmap(use_mmap)
        if mode is None:
            raise ValueError("use_mmap must be one of auto, on, off, got %r" % (use_mmap,))
        self.use_mmap = mode
        self.effective_use_mmap: Optional[bool] = None
        self.mmap_forced_by_ram = False
        self.mmap_cpu_from_disk = False
        self.mmap_ram_short_note = ""
        self.mmap_read_failed = False
        self.mmap_disk_note = ""
        self.window_limit_note = ""
        # Element type of the KV cache (localm.kv_cache.KV_CACHE_TYPES).
        from localm.kv_cache import KV_CACHE_TYPES, coerce_kv_cache_type
        kv_type = coerce_kv_cache_type(kv_cache_type)
        if kv_type is None:
            raise ValueError("kv_cache_type must be one of %s, got %r"
                             % (", ".join(KV_CACHE_TYPES), kv_cache_type))
        self.kv_cache_type = kv_type
        # The draft source (off, mtp, ngram); None follows mtp_enabled. MTP is
        # enabled exactly when the source is mtp.
        from .llamacpp._drafting import SPEC_MTP, resolve_spec_source
        self.spec_source = resolve_spec_source(spec_source, mtp_enabled)
        self.mtp_enabled = self.spec_source == SPEC_MTP
        self.mtp_draft_tokens = mtp_draft_tokens   # None = the native default
        self.spec_draft_tokens = spec_draft_tokens  # None = the source's default
        self.spec_draft_model = spec_draft_model    # draft GGUF path for the draft source
        self.n_ctx_max = n_ctx_max       # ceiling for dynamic growth (0/None = unlimited)
        self.n_ctx_grow = n_ctx_grow
        self.ctx_auto = ctx_auto         # derive n_ctx_max from free VRAM/RAM at load
        # Context window the load keeps usable (VramSizingMixin._ctx_reserve_tokens).
        self.ctx_reserve = max(0, int(ctx_reserve or 0))
        # Auto-size how many layers go on the GPU from free VRAM at load, only
        # when n_gpu_layers is left at its everything default. An explicit -g is
        # never overridden.
        self.n_gpu_layers_auto = n_gpu_layers_auto
        # Per-instance override of VramSizingMixin's class-level VRAM overhead.
        # None leaves the inherited class attribute untouched.
        if vram_overhead_bytes is not None:
            self._VRAM_OVERHEAD_BYTES = vram_overhead_bytes
        self._MOE_CACHE_BYTES = max(0, int(moe_cache_mib or 0)) * 1024 ** 2
        self.cpu_threads = int(cpu_threads or 0)
        self.effective_ctx_max: Optional[int] = None   # resolved ceiling of the last load
        self.effective_gpu_layers: Optional[int] = None  # resolved gpu layers of the last load
        # {"n_ctx", "kv_in_vram"} of the worker's live context, from the load
        # report and each reply's done envelope. None before a load reports it.
        self.live_context: Optional[dict] = None
        # The margin kept below the video memory budget, learned from a model
        # process that died of a video memory fault; passed to every load.
        self.vram_margin: Optional[int] = vram_margin if isinstance(vram_margin, int) else None
        # Replies this backend finished with a done envelope.
        self.replies_done = 0
        # A margin handed in by a reload because the old backend could not
        # keep it in vram_margins.
        self._vram_margin_carried = isinstance(vram_margin, int)
        # Whether vram_margins holds the current learned margin.
        self._vram_margin_saved = True
        # The GPU named for the learned margin (vram_margins), set at load.
        self._vram_gpu_name: Optional[str] = None
        # A quarter of the load GPU's total video memory, the most a learned
        # margin may take; set at load, None when unknown.
        self._vram_margin_cap: Optional[int] = None
        # The n_cpu_moe the last load used: the configured value, or the one
        # automatic GPU sizing chose. None before the first sizing.
        self.effective_n_cpu_moe: Optional[int] = None
        # Layers whose routed experts the last load actually kept in system RAM
        # (0 when none, or when the override did not apply).
        self.moe_cpu_layers = 0
        # The multi-GPU split distribution the last load applied
        # ({"source": "auto"|"pinned"|"equal", "devices": [{"index", "share"}, ...]}),
        # or None when no split applied; each index is the GPU number
        # ``localm gpus`` and the GUI show. Set in _load_native.
        self.applied_gpu_split: Optional[dict] = None
        # The GPU (list_gpus numbering) the last load ran on alone, or None when
        # it did not run on one GPU chosen by a 1-entry gpu_split_indices or the
        # implicit split fit. Set in _load_native.
        self.load_gpu_index: Optional[int] = None
        # How many of the model's transformer layers ended up on the GPU, and the
        # model's true total. None until a load has completed, or when the true
        # layer count is unknowable for this load.
        self.gpu_layers_offloaded: Optional[int] = None
        self.gpu_layers_total: Optional[int] = None
        # True when the last load's native runtime ships no GPU backend, so
        # ctx_auto sizes every layer's KV cache from system RAM.
        self.runtime_has_no_gpu = False
        # How the last load chose its n_gpu_layers (see
        # VramSizingMixin._record_gpu_sizing), or None before the first sizing.
        self.last_gpu_sizing: Optional[dict] = None
        # Free VRAM the last load took, or None when it could not be measured.
        self.vram_load_bytes: Optional[int] = None
        # The last load's placement over 2+ GPUs (_gpu_plan.Placement) and its
        # GPU list, or None and [] for a load on one GPU or the CPU.
        self._gpu_placement = None
        self._gpu_placement_devices: list = []
        # The isolated worker process holding the real model. None until load()
        # succeeds.
        self._runner = None
        # True once loaded, from the child's load response.
        self._supports_images = False
        self._supports_audio = False
        self._supports_mtp = False
        # The optional sampler families the runtime can run; None until a load says.
        self._samplers: Optional[frozenset] = None
        # True once loaded with an encoder-decoder model (T5), from the child's
        # load response.
        self.encoder_decoder = False
        self.last_mtp_status = None    # why speculation is or is not running
        from localm.inference.parallel_setting import coerce_parallel_slots
        setting = coerce_parallel_slots(parallel_slots)
        if setting is None:
            raise ValueError("parallel_slots must be auto or 1-16, got %r" % (parallel_slots,))
        self.parallel_slots_setting = setting
        # Always None in production; the real LlamaCpp instance lives in the
        # child process.
        self._llm = None
        self._loaded = False
        self._grammar_unsupported = False
        # Latches True the first time this model needs the ChatML fallback, and is
        # not reset by a later load() on this same instance.
        self._chatml_fallback = False
        self._load_cancel = None         # threading.Event to abort a load mid-flight
        # One-time guard for the RAM-offload notice in _check_context_fit.
        # load() clears it, so the hint fires once per loaded-model session.
        self._ram_kv_hint_shown = False
        # The implicit split's unresolved per-device shortfall for the current
        # load, appended to a load-failure message. Set in _load_native.
        self._split_fit_note = ""
        # The chosen cards the last load could not match and may have gone beyond (discover.untold_spread).
        self.untold_cards: list = []

    def _report_split_fit(self, plan) -> None:
        """Tell the user what the implicit split's per-device fit decided:
        which devices were left out (and, for a single kept device, that the
        load runs on it alone), that the layers were shared out by size over
        every device when none was left out, or which device is short of
        memory when no plan fits. Devices are named by their torch index
        (``_fit_source_index``), the number ``localm gpus`` and the GUI show.
        Sets ``_split_fit_note`` for the unresolved case."""
        from localm.debuglog import logger as _dbg
        gb = 1024 ** 3
        short = [c for c in plan.default if not c.fits]
        source = getattr(self, "_fit_source_index", None) or {}

        def gpu(i) -> int:
            return source.get(i, i)

        def _what(c) -> str:
            parts = []
            if c.layers:
                parts.append(f"{c.layers} layer{'s' if c.layers != 1 else ''}")
            if c.holds_output:
                parts.append(f"the output layer and a {c.logits / gb:.1f} GB "
                             f"logits buffer")
            return " plus ".join(parts) or "no layers"

        _dbg.info(
            "implicit GPU split fit: %s",
            "; ".join(f"device {gpu(c.index)}: {c.free / gb:.1f} GB free, needs "
                      f"{c.need / gb:.1f} GB ({c.layers} layers "
                      f"{c.weights / gb:.1f}, output {c.output / gb:.2f}, kv "
                      f"{c.kv / gb:.2f}, logits {c.logits / gb:.2f}, reserve "
                      f"{c.reserve / gb:.1f})" for c in plan.default))
        if plan.tensor_split:
            left_out = ", ".join(str(gpu(i)) for i in plan.excluded)
            kept = ", ".join(str(gpu(i)) for i in plan.tensor_split)
            short_ids = {c.index for c in short}
            parts = [f"device {gpu(c.index)} has {c.free / gb:.1f} GB free but would "
                     f"hold about {c.need / gb:.1f} GB ({_what(c)})"
                     for c in short if c.index in plan.excluded]
            parts += [f"device {gpu(i)} would then be short of memory as well"
                      for i in plan.excluded if i not in short_ids]
            detail = "; ".join(parts)
            if not plan.excluded:
                short_detail = "; ".join(
                    f"device {gpu(c.index)} would hold about {c.need / gb:.1f} GB "
                    f"({_what(c)}) with {c.free / gb:.1f} GB free" for c in short)
                _dbg.info("implicit GPU split fit: re-sharing the layers by size "
                          "over device(s) %s", kept)
                console.print(
                    f"[yellow]  gpu split:[/yellow] sharing the layers out by size "
                    f"over devices {kept} - with the default split by free memory "
                    f"{short_detail}. Set gpu_split_indices to choose the devices "
                    f"yourself.")
                return
            if len(plan.tensor_split) == 1:
                _dbg.info("implicit GPU split fit: leaving out device(s) %s, "
                          "loading on device %s only", left_out, kept)
                console.print(
                    f"[yellow]  gpu split:[/yellow] loading on device {kept} "
                    f"only - {detail}. Set gpu_split_indices to choose the "
                    f"devices yourself.")
                return
            _dbg.info("implicit GPU split fit: leaving out device(s) %s, "
                      "splitting over %s", left_out, kept)
            console.print(
                f"[yellow]  gpu split:[/yellow] leaving device {left_out} out "
                f"of the split - {detail}. Splitting over devices {kept} "
                f"instead. Set gpu_split_indices to choose the devices yourself.")
            return
        detail = "; ".join(
            f"device {gpu(c.index)} has {c.free / gb:.1f} GB free but the split "
            f"would place about {c.need / gb:.1f} GB on it ({_what(c)})"
            for c in short)
        self._split_fit_note = (
            f"{detail[0].upper()}{detail[1:]}. Set gpu_split_indices to leave "
            f"it out, or lower n_ctx or n_gpu_layers.")
        _dbg.warning("implicit GPU split fit: no split fits every device: %s",
                     detail)
        console.print(
            f"[yellow]⚠ gpu split:[/yellow] {detail}; creating the context may "
            f"fail. Set gpu_split_indices to leave it out, or lower n_ctx or "
            f"n_gpu_layers.")

    def set_load_cancel(self, event) -> None:
        """Install (or clear with None) the cancel event honoured by load() via
        llama.cpp's native load-progress callback, so a superseded switch aborts
        the load instead of running it to completion."""
        self._load_cancel = event

    @property
    def can_be_multimodal(self) -> bool:
        """A vision or audio GGUF needs an mmproj; only then is it worth loading
        the model to discover whether its projector actually works (the HTTP route
        uses this to load before deciding to reject an image or audio clip)."""
        return bool(self.mmproj_path)

    @property
    def supports_images(self) -> bool:
        """True once loaded with a working mmproj (mtmd vision, C1).

        Cached from the child's load response (self._supports_images) rather
        than read live off a real LlamaCpp instance - that instance now lives
        in the isolated worker process, not here."""
        return bool(self.loaded and self._supports_images)   # a dead worker has no vision

    @property
    def supports_audio(self) -> bool:
        """True once loaded with an mmproj whose projector has an audio encoder,
        cached from the child's load response like :attr:`supports_images`."""
        return bool(self.loaded and self._supports_audio)

    def _reset_mtp_call(self) -> None:
        """Clear the per-call MTP figures before a call, so a call that ends
        without a done envelope reports none of the previous call's."""
        self.last_mtp_active = False
        self.last_mtp_call_status = ""
        self.last_mtp_drafted = 0
        self.last_mtp_accepted = 0
        self.last_mtp_steps = 0
        self.last_mtp_paused_steps = 0
        self.last_mtp_skipped = ""
        self._mtp_stopped_this_call = False
        self.last_speculation = None

    def _record_mtp(self, done: dict) -> None:
        """Take the speculation state from one call's done envelope.

        The child can turn speculation off after the load that reported it, so
        the load response goes stale on its own. This is the same latch shape
        grammar_unsupported uses: the child reports this call's outcome, the
        parent owns the state that has to survive across calls.

        A status whose kind (the part before ':') is outside _MTP_STOPPED never re-enables anything - a model that
        stopped speculating does not start again on the next reply.
        """
        spec = done.get("speculation")
        self.last_speculation = spec if isinstance(spec, dict) else None
        if "mtp_status" not in done:
            return          # an older child, or a path that does not report it
        self.last_mtp_status = done.get("mtp_status")
        self.last_mtp_active = bool(done.get("mtp_active"))
        self.last_mtp_call_status = str(done.get("mtp_call_status") or "")
        self.last_mtp_drafted = _count(done.get("mtp_drafted"))
        self.last_mtp_accepted = _count(done.get("mtp_accepted"))
        self.last_mtp_steps = _count(done.get("mtp_steps"))
        self.last_mtp_paused_steps = _count(done.get("mtp_paused_steps"))
        self.last_mtp_skipped = str(done.get("mtp_skipped") or "")
        if _mtp_status_kind(self.last_mtp_status) in _MTP_STOPPED:
            self._mtp_stopped_this_call = self._supports_mtp
            self._supports_mtp = False

    @property
    def last_mtp_usage(self) -> Optional[dict]:
        """MTP figures for the reply that just finished, or None when MTP is
        not enabled for this model.

        ``state`` is "stopped" when the reply stopped speculating partway (the
        reason is the per-call status, or the model status when this reply
        turned speculation off for the model), "paused" when drafting was measured
        slower than one-token decoding for at least as many steps as it ran,
        "on" when it speculated, "unavailable" when the model cannot speculate
        (the reason is the model status), "off" when this reply could not
        draft at all (reason "image" for a turn with an image), and "idle"
        otherwise. ``drafted`` and
        ``accepted`` count draft tokens sent to verification and kept;
        ``paused_steps`` counts the steps run without drafting because it was
        slower.
        """
        if not self.mtp_enabled or not self.loaded:
            return None
        paused = self.last_mtp_paused_steps
        if self.last_mtp_call_status:
            state, reason = "stopped", self.last_mtp_call_status
        elif self._mtp_stopped_this_call:
            state, reason = "stopped", self.last_mtp_status
        elif paused and paused >= self.last_mtp_steps:
            state, reason = "paused", "slower-than-plain"
        elif self.last_mtp_active:
            state, reason = "on", None
        elif not self._supports_mtp:
            state, reason = "unavailable", self.last_mtp_status or None
        elif self.last_mtp_skipped:
            state, reason = "off", self.last_mtp_skipped
        else:
            state, reason = "idle", None
        return {"state": state, "drafted": self.last_mtp_drafted,
                "accepted": self.last_mtp_accepted, "paused_steps": paused,
                "reason": reason}

    @property
    def last_speculation_usage(self) -> Optional[dict]:
        """Speculative-drafting figures for the reply that just finished, for
        any draft source, or None when the source is off or no model is loaded.

        ``source`` is the draft source. For ``mtp`` the other fields are those
        of ``last_mtp_usage``. For ``ngram``, ``state`` is "stopped" when the
        reply stopped drafting partway or turned drafting off for the model
        (``reason`` names why), "unavailable" when the model cannot speculate
        (``reason`` is the model status, e.g. "rewind-unsupported"), "paused" when drafting was measured slower than
        one-token decoding for at least as many steps as it ran, "on" when it
        speculated (``reason`` "draft-on-cpu" when the draft model runs on the
        CPU), "off" when this reply could not draft (``reason`` "image"),
        and "idle" when it drafted nothing (``reason`` "not-paying" when the
        measured step costs held drafting back on at least one step, else
        None). ``drafted``, ``accepted`` and ``paused_steps`` count as in
        ``last_mtp_usage``.
        """
        source = getattr(self, "spec_source",
                         "mtp" if getattr(self, "mtp_enabled", False) else "off")
        if not self.loaded or source not in ("mtp", "ngram", "draft"):
            return None
        if source == "mtp":
            usage = self.last_mtp_usage
            return {"source": "mtp", **usage} if usage is not None else None
        rep = getattr(self, "last_speculation", None) or {}
        status = str(rep.get("status") or "")
        call_status = str(rep.get("call_status") or "")
        paused = _count(rep.get("paused_steps"))
        steps = _count(rep.get("steps"))
        if call_status:
            state, reason = "stopped", call_status
        elif status and not status.startswith("ok"):
            state = "stopped" if rep.get("active") else "unavailable"
            reason = status
        elif paused and paused >= steps:
            state, reason = "paused", "slower-than-plain"
        elif rep.get("active"):
            state, reason = "on", ("draft-on-cpu" if status == "ok-cpu" else None)
        elif rep.get("skipped"):
            state, reason = "off", str(rep.get("skipped"))
        else:
            state = "idle"
            reason = "not-paying" if _count(rep.get("held_steps")) else None
        return {"source": source, "state": state,
                "drafted": _count(rep.get("drafted")),
                "accepted": _count(rep.get("accepted")),
                "paused_steps": paused, "reason": reason}

    @property
    def supports_mtp(self) -> bool:
        """True once loaded with active Multi-Token Prediction heads (MTP).

        A MODEL capability, not a statement about any one request: a turn
        carrying an image never speculates, because the multimodal path has no
        draft context and upstream's own driver skips vision batches for the
        same reason, yet this still reads True there, because the same model
        speculates normally on its text turns. ``last_mtp_active`` is the
        per-call answer.

        It starts from the child's load response and is corrected by every call
        after that, so a session whose speculation has stopped reads False from
        the next reply onward. ``last_mtp_status`` carries the reason, and
        ``last_mtp_active`` says whether the call that just finished actually
        speculated - False on a turn carrying an image even when this is True."""
        return bool(self.loaded and self._supports_mtp)

    # ------------------------------------------------------------------ #
    #  Load / unload                                                       #
    # ------------------------------------------------------------------ #
    # VRAM measurement, preflight checks, and GPU-layer/context auto-sizing
    # (_check_vram, _check_context_fit, _effective_gpu_layers, _effective_ctx_max)
    # are inherited from VramSizingMixin.

    def preflight(self) -> None:
        """The refusals decided from the file and its header, before any VRAM probe or
        worker spawn: a split GGUF missing a part (FileNotFoundError), a file llama.cpp
        cannot read or that is not a model, a file that is not a chat model, a vision
        projector, an unusable attached LoRA adapter, a pre-tokenizer that cannot
        hold a conversation, an existing file that cannot be opened, a file cut short and
        weight types llama.cpp cannot read (in the attached draft model too)."""
        # Split GGUF pre-flight: all sibling parts must be present.
        from localm.model_manager import missing_split_parts
        missing = missing_split_parts(Path(self.model_path))
        if missing:
            names = ", ".join(p.name for p in missing)
            raise SplitModelIncompleteError(
                f"Split GGUF is incomplete - missing part(s): {names}. "
                f"Re-run 'localm pull' to download all parts.",
                detail=f"missing: {names}"
            )
        # A GGUF the loader cannot read (unsupported version, byte-swapped file)
        # or that is not a model (importance matrix) is refused here, before any
        # VRAM probe or worker spawn.
        from localm.model_manager import gguf_unusable_reason
        unusable = gguf_unusable_reason(Path(self.model_path))
        if unusable is not None:
            raise UnsupportedModelRoleError(unusable)
        # A file that is not a chat model (draft head, codec, TTS, image
        # checkpoint) is refused here, before any VRAM probe or worker spawn.
        from localm.model_manager import gguf_architecture, gguf_chat_refusal
        role_refusal = gguf_chat_refusal(gguf_architecture(Path(self.model_path)))
        if role_refusal is not None:
            raise UnsupportedModelRoleError(role_refusal)
        from localm.model_manager import gguf_is_mmproj
        if gguf_is_mmproj(Path(self.model_path)):
            raise UnsupportedModelRoleError(
                f"{Path(self.model_path).name} is a vision projector (mmproj), "
                f"not a model, so localm cannot chat with it. Load the model it "
                f"belongs to; a projector is not loaded by itself.")
        from localm.model_manager import gguf_adapter_chat_refusal
        adapter_refusal = gguf_adapter_chat_refusal(Path(self.model_path))
        if adapter_refusal is not None:
            raise UnsupportedModelRoleError(adapter_refusal)
        self._check_adapters()
        # A model whose declared pre-tokenizer cannot hold a conversation is
        # refused here, before any VRAM probe or worker spawn. The worker's own
        # metadata read refuses it again when the header read reports None.
        from localm.inference import pretokenizer_guard
        from localm.model_manager import gguf_pretokenizer
        refusal = pretokenizer_guard.load_refusal(
            gguf_pretokenizer(Path(self.model_path)))
        if refusal is not None:
            raise PretokenizerUnusableModelError(refusal)
        try:
            with open(self.model_path, "rb"):
                pass
        except FileNotFoundError:
            pass
        except OSError as exc:
            why = exc.strerror or type(exc).__name__
            raise ModelFileUnreadableError(
                _unreadable_message(Path(self.model_path).name, why), detail=why) from exc
        from localm.model_manager.gguf import gguf_damaged_reason
        damaged = gguf_damaged_reason(Path(self.model_path))
        if damaged is not None:
            raise _damaged_error(Path(self.model_path).name, damaged)
        # Weight types llama.cpp cannot read are refused; converting is the
        # user's choice.
        from localm.model_manager import gguf_repack
        read = [self.model_path]
        if getattr(self, "spec_source", None) == "draft" and self.spec_draft_model:
            read.append(str(self.spec_draft_model))
        for path in read:
            reason = gguf_repack.unconvertible_message(path)
            if reason:
                raise UnsupportedModelRoleError(reason)
            if gguf_repack.needs_conversion(Path(path)):
                message = gguf_repack.needs_conversion_message(path)
                # A conversion of the draft model is not one of this model.
                if path == self.model_path:
                    raise ModelNeedsConversionError(message)
                raise ModelRefusedError(message)

    def load(self) -> None:
        # Fresh loaded-model session: re-arm the RAM-offload notice.
        self._ram_kv_hint_shown = False
        self.preflight()
        self._reading_failed = False
        self._use_repaired_copy()
        if self.n_gpu_layers == 0:
            self._sized_load()
            return
        from .llamacpp._sizing import _discover_module
        if note := _discover_module().left_out_note():
            console.print(f"[yellow]  gpu:[/yellow] {note}", highlight=False)
        from localm.inference.backends.llamacpp import _loader
        with _loader.measuring(load=True):
            self._sized_load()

    def _size(self, again: bool = False) -> None:
        """Size this load from one reading of the GPUs: the draft model's place, the GPU
        layers and the checks before the model process starts. The GPUs are read once for
        all of it, before anything measures the model (``start_shared_gpu_reading``, which
        _load_native ends before it starts the model process); with *again* they are read anew."""
        from localm.inference.backends.llamacpp import _loader
        from .llamacpp._sizing import _discover_module
        if again:
            _loader.forget_readings()
            _discover_module().end_shared_gpu_reading()
        _discover_module().start_shared_gpu_reading()
        if self.n_gpu_layers != 0:
            self._start_probe_helper()
        self._before_load = self._cards_before_load()
        # Place the draft model before the target's GPU layers are sized.
        if (getattr(self, "spec_source", None) == "draft"
                and not self._decide_draft_placement()):
            from localm.debuglog import logger as _dbg
            if self.n_gpu_layers <= 0:
                _dbg.info("draft model %s runs on the CPU with %s",
                          Path(str(self.spec_draft_model)).name, Path(self.model_path).name)
            else:
                _dbg.warning("draft model %s does not fit in VRAM beside %s; it runs "
                             "on the CPU", Path(str(self.spec_draft_model)).name,
                             Path(self.model_path).name)
        self._set_parallel_copies(self._requested_parallel_slots())
        self._recall_vram_margin()
        # Resolve the effective GPU-layer count once, so _check_vram and
        # _load_native both read the same value.
        self.effective_gpu_layers = self._effective_gpu_layers()
        # A memory reading that failed raised the overhead: place the draft again.
        if self._draft_moved_after_failed_reading():
            self.effective_gpu_layers = self._effective_gpu_layers()
        self._check_vram()

    # Whether _load_native may ask for one more sizing (:class:`_CardsNotFreeAgain`).
    _may_size_again = False

    # The failure and the parameters of the load that is made once more (:class:`_MemoryTaken`).
    _failed_load: Optional[tuple] = None
    # The parameters of the last load handed to a worker, and the cards as they were when it was planned.
    _last_params: Optional[dict] = None
    _before_load: Any = None
    # Whether something other than LocaLM took the memory.
    _taken_by_other = False

    def _sized_load(self) -> None:
        """:meth:`load` after its preflight: size it and load. Once more when the cards have less free
        after the measuring than it was sized with, and once more when something took graphics
        memory while it was loading."""
        self._may_size_again, again, self._unloads_before = True, False, self._unloads
        try:
            while True:
                try:
                    return self._size_and_load(again)
                except _CardsNotFreeAgain:
                    self._may_size_again = False
                except _MemoryTaken as taken:
                    self._failed_load = (taken.failure, self._last_params)
                again = True
        finally:
            self._failed_load = self._last_params = self._before_load = None

    # How often :meth:`unload` ran, and how often when the load began.
    _unloads = _unloads_before = 0

    def _load_given_up(self) -> bool:
        """Whether the load was superseded, or the model unloaded, since it began."""
        return self._unloads != self._unloads_before or (
            self._load_cancel is not None and self._load_cancel.is_set())

    def _cards_before_load(self) -> Any:
        """What the drivers call free now and what LocaLM has loaded beside this model
        (``_disturbed.Before``); None for a load without the GPU. Makes the reading of the cards that the
        rest of the sizing shares."""
        from .llamacpp._disturbed import Before, own_beside
        from .llamacpp._sizing import _discover_module
        if self.n_gpu_layers == 0:
            return None
        _discover_module().list_gpus(wait_for_inflight=True)
        return Before(_discover_module().driver_free(), own_beside(self))

    def _memory_was_taken(self, exc: BaseException) -> bool:
        """Whether the load that raised *exc* failed for lack of graphics memory and one of its cards,
        once its process is gone, has clearly less free than when it was planned. False for a load
        that is the second try already. Raises ModelLoadCancelled when the load is superseded meanwhile."""
        from .llamacpp._disturbed import at_rest, by_another, own_beside, taken
        from .llamacpp._sizing import _discover_module
        before = self._before_load
        if (self._failed_load is not None or not self.effective_gpu_layers or before is None or not before.free
                or _CPU_BUFFER_FAILURE_RE.search(str(exc))
                or not isinstance(_load_failure_error(exc), NotEnoughMemoryError)):
            return False
        if self._runner is not None:
            self._runner.shutdown(grace=0)
        now = at_rest(_discover_module().driver_free, self._load_given_up)
        split = self.applied_gpu_split
        cards = {d["index"] for d in split["devices"]} if split else {self.load_gpu_index}
        gone = taken(before.free, now, cards if cards <= before.free.keys() else None)
        own = own_beside(self)
        self._taken_by_other = by_another(before.own, own)
        if gone:
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "%s: the load failed (%s) and %s; of LocaLM beside it: %s; since the load began: %s", Path(self.model_path).name,
                str(exc).splitlines()[0] if str(exc) else type(exc).__name__,
                ", ".join(f"GPU {i} has {size // 1024 ** 2} MiB less free than before" for i, size in gone.items()),
                ", ".join(sorted(before.own)) or "nothing", ", ".join(sorted(own - before.own)) or "nothing")
        return bool(gone)

    def _say_load_again(self) -> None:
        """Say, once, that another program took memory and that the model is loaded again, where one did."""
        if not self._taken_by_other:
            return
        self._taken_by_other = False
        console.print(f"[yellow]  {load_again_text(escape(Path(self.model_path).name))}[/yellow]")
        if self.on_load_again is not None:
            self.on_load_again()

    def _size_and_load(self, again: bool) -> None:
        """:meth:`_size`, then the load, whose failure is raised as what the person is told."""
        from localm.discover import GpuSplitConfigError, end_shared_gpu_reading
        self._repair_before_sizing = True
        try:
            self._size(again)
            try:
                self._load_native_repairing_scales()
            except (_CardsNotFreeAgain, ModelLoadCancelled, PretokenizerUnusableModelError,
                    UnsupportedModelRoleError, AdapterLoadError, GpuSplitConfigError):
                # Propagate as-is, bypassing the load-failure handling below.
                raise
            except Exception as exc:
                unreadable = _unopenable_file_reason(exc)
                if unreadable is not None:
                    raise ModelFileUnreadableError(
                        _unreadable_message(Path(self.model_path).name, unreadable,
                                            reporter="llama.cpp"),
                        detail=unreadable) from exc
                damaged = _damaged_file_reason(exc)
                if damaged is not None:
                    raise _damaged_error(Path(self.model_path).name, damaged,
                                         reader="llama.cpp") from exc
                scale = weight_scale_refusal(str(exc))
                if scale is not None:
                    raise ModelFileNeedsReconversionError(refusal_message(
                        Path(self.model_path).name, scale, _runtime_label(),
                        self._scale_repair_note)) from exc
                if _is_newer_runtime_refusal(exc):
                    raise ModelNeedsNewerRuntimeError(
                        _load_failure_message(exc),
                        detail=_newer_runtime_need(str(exc)) or "") from exc
                if self._memory_was_taken(exc):
                    raise _MemoryTaken(exc) from exc
                vram_hint = self._load_failure_vram_hint()
                split_note = getattr(self, "_split_fit_note", "")
                if split_note:
                    vram_hint += f" {split_note}"
                raise _load_failure_error(exc, vram_hint) from exc
        finally:
            self._repair_before_sizing = False
            end_shared_gpu_reading()

    # True while load() sizes the load: a memory reading refused for a missing
    # weight scale then repairs the file.
    _repair_before_sizing = False

    def _use_repaired_copy(self) -> None:
        """Point ``_load_path``, the file the memory readings and the load
        open, at the repaired copy of the model file written earlier, or at the
        model file itself when there is none. Writes nothing."""
        from localm.model_manager.gguf_scale_repair import existing_repaired_copy
        known = existing_repaired_copy(Path(self.model_path))
        self._load_path = str(known.path) if known is not None else None

    def _repair_for_reading(self, why: str) -> bool:
        """During load(), repair the model file when the memory reading failed
        with *why* because a weight scale is missing. True when ``_load_path``
        then names the repaired file, so the reading is to be made again. False
        outside load(), for any other failure, when ``_load_path`` is already a
        repaired copy, and when the repair cannot be written (the load tries it
        again and reports why). Repairs at most once per load. Raises
        ModelLoadCancelled when the cancel event ends the repair."""
        refusal = weight_scale_refusal(why)
        if (not self._repair_before_sizing or refusal is None or not refusal.missing
                or self._load_path not in (None, self.model_path)):
            return False
        self._repair_before_sizing = False
        from localm.model_manager.gguf_scale_repair import (
            ScaleRepairCancelled, ScaleRepairImpossible, repair_model_file)
        original = Path(self.model_path)
        try:
            copy = repair_model_file(
                original, cancel=self._load_cancel,
                announce=lambda line: console.print(f"[dim]  {line}[/dim]"))
        except ScaleRepairCancelled:
            raise ModelLoadCancelled(
                f"loading {original.name} was superseded while it was being repaired"
            ) from None
        except (ScaleRepairImpossible, OSError) as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf scale repair before sizing failed: %s", exc)
            return False
        self._load_path = str(copy.path)
        return True

    def _load_native_repairing_scales(self) -> None:
        """Run ``_load_native``, loading the scale-repaired copy of the file
        (``gguf_scale_repair``) when one exists, and repairing the file and
        loading it when llama.cpp refuses it for a weight scale tensor it lacks:
        a file in localm's model store is rewritten in place, any other file is
        left alone and loaded from a repaired copy in the cache folder (its size
        is printed on every load).

        Sets ``_scale_repair_note`` to why no repair helped when the refusal
        stands: the repair could not be written, or the repaired file is refused
        too. Raises what ``_load_native`` raises, and ModelLoadCancelled when
        the cancel event ends the repair."""
        from localm.model_manager.gguf_scale_repair import (
            ScaleRepairCancelled, ScaleRepairImpossible, existing_repaired_copy,
            repair_model_file)

        original = Path(self.model_path)
        self._load_path = self.model_path
        self._scale_repair_note = None
        repaired = False
        known = existing_repaired_copy(original)
        if known is not None:
            self._load_path = str(known.path)
            repaired = True
            self._say_repaired_copy_in_use(known)
        try:
            self._load_native()
            return
        except Exception as exc:
            refusal = weight_scale_refusal(str(exc))
            if refusal is None:
                raise
            if repaired:
                self._scale_repair_note = _REPAIRED_COPY_REFUSED
                raise
            if not refusal.missing:
                raise
            first_error = exc
        try:
            copy = repair_model_file(
                original, cancel=self._load_cancel,
                announce=lambda line: console.print(f"[dim]  {line}[/dim]"))
        except ScaleRepairCancelled:
            raise ModelLoadCancelled(
                f"loading {original.name} was superseded while it was being repaired"
            ) from first_error
        except (ScaleRepairImpossible, OSError) as repair_exc:
            self._scale_repair_note = f"localm tried to repair it, but {repair_exc}"
            raise first_error from repair_exc
        self._load_path = str(copy.path)
        if not copy.in_place:
            self._say_repaired_copy_in_use(copy)
        try:
            self._load_native()
        except Exception as exc:
            if weight_scale_refusal(str(exc)) is not None:
                self._scale_repair_note = _REPAIRED_COPY_REFUSED
            raise

    @staticmethod
    def _say_repaired_copy_in_use(copy) -> None:
        """Print which repaired copy is loaded in place of the user's file and
        how much disk it uses."""
        console.print(
            f"[dim]  loading the repaired copy of this file ({copy.path.stat().st_size / 1024**3:.1f} GB "
            f"on disk in {copy.path.parent}); your file is unchanged[/dim]")

    def _load_failure_vram_hint(self) -> str:
        """The sentence a failed load adds about VRAM, or "".

        Non-empty only for a GPU load (``effective_gpu_layers`` above 0) whose
        planned VRAM need (``_planned_vram``) exceeds the free VRAM: the lower
        of a fresh reading and the reading auto-sizing planned from
        (``last_gpu_sizing``), so memory another process took after planning
        counts. It names both figures, where they were read
        (the GPU, or the N GPUs of a split) and the options
        ``_vram_fit_options`` gives for that free figure. A load placed over
        several GPUs (``_gpu_placement``) names each GPU whose planned charge
        exceeded its free VRAM instead. Never raises."""
        layers = self.effective_gpu_layers
        if not layers:
            return ""
        placement = getattr(self, "_gpu_placement", None)
        if placement is not None:
            short = [d for d in placement.loads if not d.fits]
            if not short:
                return ""
            return " " + "; ".join(
                f"GPU {d.device.index} needed about {d.need / 1024**3:.1f} GB of VRAM "
                f"and had {d.device.free / 1024**3:.1f} GB free" for d in short) + (
                " - free VRAM on those GPUs, untick them under Settings > Model > Split "
                "across GPUs, or offload fewer layers (-g).")
        try:
            planned = self._planned_vram(layers)
            if planned is None:
                return ""
            need, free, _total, devices, kv_cache, overhead = planned
            sizing = getattr(self, "last_gpu_sizing", None) or {}
            if isinstance(sizing.get("free_bytes"), int):
                free = min(free, sizing["free_bytes"])
            if free >= need:
                return ""
            where = f"the {devices} GPUs" if devices >= 2 else "the GPU"
            options = "; ".join(
                f"{label[:1].lower()}{label[1:]} ({command.split('  ')[0]})"
                for label, command in self._vram_fit_options(
                    free, need, kv_cache, overhead, layers))
            return (f" This load needed about {need / 1024**3:.1f} GB of VRAM and "
                    f"{where} had {free / 1024**3:.1f} GB free - free VRAM, or: "
                    f"{options}.")
        except Exception as exc:  # a hint must never replace the load error
            from localm.debuglog import logger as _dbg
            _dbg.debug("load-failure VRAM hint unavailable (%s: %s)",
                       type(exc).__name__, exc)
            return ""

    def _set_parallel_copies(self, copies: int) -> None:
        """Ask the next load for *copies* slots; the recurrent-state VRAM charge
        is recomputed for that many copies."""
        if copies != self.parallel_copies:
            self.parallel_copies = copies
            self._recurrent_state_vram_bytes_cached = None

    def _requested_parallel_slots(self) -> int:
        """The slots the next load asks the worker for.

        One with a draft source or for a diffusion model. An explicit count is
        used as given. ``auto`` is ``PARALLEL_AUTO_SLOTS`` for a model without
        recurrent layers, and for a model with them the largest of 4 and 2
        whose extra recurrent-state copies fit in the VRAM a full offload
        leaves free (one when the model does not fully fit, or VRAM cannot be
        measured); a CPU-only load counts as fitting."""
        from localm.inference.parallel_setting import (
            PARALLEL_AUTO_SLOTS)
        if getattr(self, "spec_source", "off") not in (None, "off") or self.is_diffusion:
            return 1
        setting = self.parallel_slots_setting
        if isinstance(setting, int):
            return max(1, setting)
        self._set_parallel_copies(1)
        per_copy = self._recurrent_state_vram_bytes()
        if per_copy <= 0 or self.n_gpu_layers == 0:
            return PARALLEL_AUTO_SLOTS
        budget = self._auto_gpu_layers_budget()
        if budget is None or budget.layers < self._DEFAULT_GPU_LAYERS:
            return 1
        headroom = budget.free - (budget.model + budget.kv + budget.overhead)
        for slots in (PARALLEL_AUTO_SLOTS, 2):
            if (slots - 1) * per_copy <= headroom:
                return slots
        return 1

    def _check_adapters(self) -> None:
        """Refuse a load whose attached LoRA adapters cannot be applied: a
        missing file, or a header that is not a GGUF LoRA adapter for this
        model's architecture. Raises :class:`AdapterLoadError` naming the
        adapter and the reason, before any VRAM probe or worker spawn."""
        from localm.model_manager import gguf_adapter_incompatibility
        for path, _scale in self.adapters:
            name = Path(path).name
            if not Path(path).is_file():
                raise AdapterLoadError(
                    f"LoRA adapter {name} is attached to this model but its file "
                    f"is missing ({path}). Detach it with 'localm adapter detach' "
                    "or restore the file.")
            reason = gguf_adapter_incompatibility(Path(path), Path(self.model_path))
            if reason is not None:
                raise AdapterLoadError(f"LoRA adapter {name} cannot be applied: {reason}")

    def _measure_params(self, gpu_layers: int, n_cpu_moe: int, n_ctx: int,
                        n_ubatch: int = 0) -> Optional[dict]:
        """The worker parameters of a load of this model with *gpu_layers* layers
        on the GPU, *n_cpu_moe* layers' routed experts in system RAM and a
        context of *n_ctx* cells and *n_ubatch* (0: as large as n_batch), as
        the runtime's memory breakdown asks for
        them (``_measured.read``); None where the breakdown does not describe the
        load: a CPU-only load, a diffusion model and a placement over several
        GPUs, which the placement plan sizes per device. The measuring process sees only the
        chosen GPUs, by ``cards`` (``discover.shown_cards``), so that it opens no other."""
        if gpu_layers == 0 or self.is_diffusion or getattr(self, "_gpu_placement", None):
            return None
        from localm.discover import GpuSplitConfigError, chosen_cards, shown_cards
        try:
            cards = chosen_cards(gpus=getattr(self, "_sizing_gpus", None) or None)
        except GpuSplitConfigError:
            return None
        if self._load_path is None:
            self._use_repaired_copy()
        params: dict[str, Any] = dict(
            model_path=self._load_path or self.model_path,
            mmproj_path=None,
            n_ctx=n_ctx,
            n_gpu_layers=gpu_layers,
            n_ctx_max=n_ctx,
            n_ctx_grow=self.n_ctx_grow,
            n_cpu_moe=n_cpu_moe,
            mtp_enabled=self.mtp_enabled,
            use_mmap=False,
        )
        if cards:
            seen, shown = shown_cards(cards)
            params["gpu_devices"] = [{"slot": c["slot"], "device_id": c.get("device_id"),
                                      "units": c.get("ratio") or 1} for c in seen]
            if shown:
                params["cards"] = {"env": shown, "index": [c["index"] for c in cards]}
        if n_ubatch:
            params["n_ubatch"] = int(n_ubatch)
        if self.adapters:
            params["adapters"] = [[p, s] for p, s in self.adapters]
        if self.mtp_draft_tokens is not None:
            params["mtp_draft_tokens"] = int(self.mtp_draft_tokens)
        source = getattr(self, "spec_source", None)
        if source is not None and source != ("mtp" if self.mtp_enabled else "off"):
            params["spec_source"] = source
        if getattr(self, "spec_draft_tokens", None) is not None:
            params["spec_draft_tokens"] = int(self.spec_draft_tokens or 0)
        if self.parallel_copies > 1:
            params["n_parallel"] = self.parallel_copies
        if self.kv_cache_type != "f16":
            params["kv_cache_type"] = self.kv_cache_type
        if self._MOE_CACHE_BYTES > 0:
            params["moe_cache_size"] = self._MOE_CACHE_BYTES
        from localm.config import load_config
        if load_config().get("gguf_unpin_host_weights") is True:
            params["no_host"] = True
        return params

    def _load_native(self) -> None:
        """Load by spawning an isolated worker process and handing it the
        already-resolved parameters (see the module docstring). Preflight sizing
        (ctx_max/gpu_layers) stays here: none of it touches the abort-prone
        native call, so it can safely run before a child even exists."""
        from localm.inference.backends.llamacpp._runner import ModelRunner
        from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

        # load() resolves this before _check_vram; recompute it for a direct
        # _load_native() call so the value is never None here. Resolved before the
        # VRAM-display read below, which is skipped for a CPU-only load.
        # VRAM before load, read through discover.list_gpus so it gets the same
        # cross-process correction and trust gate as every other VRAM display.
        # wait_for_inflight=True requires running off the event loop; this method
        # always runs on an executor or CLI thread.
        #
        # Skipped for a CPU-only load (gpu_layers == 0): nothing is placed on a
        # GPU, and this would otherwise be the first VRAM touch of the process.
        from localm.discover import (GPU_PROBE_OK, chosen_cards, configured_split_placement,
                                     default_split_main_gpu, end_shared_gpu_reading, fit_main_gpu, leading_card,
                                     list_gpus, llama_settings, main_gpu_of_its_own,
                                     load_gpu_total as load_gpu_total_of, native_backend_has_gpu,
                                     resolve_auto_split_ratios, resolve_gpu_split, shown_cards,
                                     single_gpu_index, single_gpu_placement, untold_spread, SplitPlacement)

        def _read_before():
            try:
                return list_gpus(return_status=True, wait_for_inflight=True)
            except Exception:
                return [], None

        gpu_layers = self.effective_gpu_layers
        vram_before, vram_before_status = [], None
        read = False
        if gpu_layers is None:
            # Sized here (a direct call, not through load()): the placement is
            # planned from the same reading as the VRAM-before figure.
            if self.n_gpu_layers != 0:
                vram_before, vram_before_status = _read_before()
                read = True
            self._sizing_gpus = (vram_before if vram_before_status == GPU_PROBE_OK
                                 else None)
            try:
                gpu_layers = self._effective_gpu_layers()
            finally:
                self._sizing_gpus = None
            self.effective_gpu_layers = gpu_layers
        if gpu_layers != 0 and not read:
            vram_before, vram_before_status = _read_before()

        # Resolve the effective split distribution parent-side and pin it into the
        # worker: with gpu_split_ratios unset this is the auto
        # free-VRAM-proportional split, and None when no split is configured, the
        # ratios are pinned, or per-device free is unmeasurable (the worker then
        # keeps the config-driven equal/pinned behavior). A configured split on
        # a box whose integrated GPUs llama.cpp leaves out is renumbered into
        # llama.cpp's devices (configured_split_placement); a 1-entry
        # gpu_split_indices becomes a {llama.cpp device: 1.0} mapping; otherwise
        # the implicit split fit's plan applies. main_gpu_index travels as a
        # llama.cpp device whenever the parent renumbered the placement, and is
        # left to the worker's config read otherwise. By-symbol,
        # function-scoped imports so the resolvers stay patchable.
        # wait_for_inflight=True requires running off the event loop.
        from localm.config import load_config
        self._split_fit_note = ""
        self._fit_source_index = {}
        self.load_gpu_index = None
        placement = None
        plan = None
        # A load spread over 2+ GPUs carries its placement (_plan_gpu_placement):
        # the worker gets exactly those devices and layer counts.
        gpu_placement = getattr(self, "_gpu_placement", None) if gpu_layers != 0 else None
        gpu_devices = None
        placed: list = []
        main_slot = None
        if gpu_placement is not None and gpu_placement.loads:
            placed = list(gpu_placement.loads)
            gpu_devices = [{"slot": d.device.slot, "index": d.device.index, "device_id": d.device.device_id,
                            "own_number": d.device.own_number, "units": d.units} for d in placed]
            self._fit_source_index = {d.device.slot: d.device.index for d in placed}
            # The vision projector's GPU: the one it was planned on, without a projector
            # the configured main_gpu_index when the placement uses it, else the
            # placed GPU with the most memory left.
            planned_on = gpu_placement.projector
            chosen_main = load_config().get("main_gpu_index")
            main_slot = next((d.device.slot for d in placed
                              if d.device.index == chosen_main), None)
            if planned_on is not None:
                main_slot = planned_on.slot
            elif main_slot is None:
                main_slot = max(placed, key=lambda d: d.device.free - d.need).device.slot
        elif gpu_layers != 0 and gpu_placement is None:
            # One chosen card, or a model whose layer sizes are not known: the cards themselves,
            # divided by their shares or free memory.
            gpu_devices = chosen_cards(
                gpus=vram_before if vram_before_status == GPU_PROBE_OK else None)
            if gpu_devices:
                main_slot = leading_card(gpu_devices)["slot"]
                if len(gpu_devices) == 1:
                    self.load_gpu_index = gpu_devices[0]["index"]
        saved = load_config()
        planned = llama_settings(saved, vram_before)
        configured = planned.get("gpu_split_indices")
        keep_default = (gpu_layers != 0 and gpu_devices is None
                        and bool(getattr(self, "_gpu_placement_unmatched", False))
                        and isinstance(configured, (list, tuple)) and len(configured) >= 2)
        auto_ratios = (None if gpu_devices is not None or keep_default
                       else resolve_auto_split_ratios(wait_for_inflight=True))
        worker_split = auto_ratios
        main_gpu = None
        if keep_default:
            # An empty mapping makes the worker's apply_gpu_split keep llama.cpp's
            # default split instead of the configured torch-numbered indices.
            # See test_unmatched_gpus_keep_the_default_split.
            worker_split = {}
            main_gpu = default_split_main_gpu(gpus=vram_before, wait_for_inflight=True)
        elif gpu_layers != 0 and gpu_devices is None:
            placement = configured_split_placement(ratios=auto_ratios,
                                                   gpus=vram_before,
                                                   wait_for_inflight=True)
            if placement is None and not auto_ratios:
                placement = single_gpu_placement(wait_for_inflight=True)
        if gpu_devices is not None:
            main_gpu = main_slot
        elif placement is not None:
            worker_split, main_gpu = placement.mapping, placement.main_gpu
            if len(placement.mapping) == 1:
                self.load_gpu_index = single_gpu_index(configured, gpus=[], quiet=True)
        elif not auto_ratios and not keep_default:
            plan = self._implicit_split_fit(gpu_layers)
            if plan is not None and plan.tensor_split:
                worker_split = plan.tensor_split
                self._report_split_fit(plan)
                main_gpu = fit_main_gpu(source_index=self._fit_source_index,
                                        used=list(plan.tensor_split))
                if len(plan.tensor_split) == 1:
                    (slot,) = plan.tensor_split
                    self.load_gpu_index = self._fit_source_index.get(slot, slot)
            elif plan is not None and not plan.default_fits:
                self._report_split_fit(plan)
        if (gpu_layers != 0 and gpu_devices is None and placement is None
                and not keep_default and not isinstance(worker_split, dict)):
            main_gpu = default_split_main_gpu(gpus=vram_before, wait_for_inflight=True)
        if planned is not saved:
            # The worker reads the saved settings: it gets a split and a main GPU of its own.
            worker_split = {} if worker_split is None else worker_split
            if main_gpu is None:
                main_gpu = main_gpu_of_its_own(saved, planned)

        # keep_default hands the worker an empty mapping, as a placement that names no device does.
        self.untold_cards = (untold_spread(planned, SplitPlacement({}, 0) if keep_default else placement,
                                           bool(vram_before))
                             if gpu_layers != 0 and gpu_devices is None else [])
        if self.untold_cards:
            console.print(f"[yellow]⚠ gpu:[/yellow] LocaLM could not match "
                          f"{', '.join(f'GPU {n}' for n in self.untold_cards)} to a graphics card this time, "
                          "so this model may lie on several cards. It looks again at the next load.")

        # The context ceiling is sized from the devices this load uses: a fit
        # that leaves devices out bounds it by the devices it keeps, and a
        # placement by the device that fills first as the window grows. A
        # runtime with no GPU backend keeps every layer's KV cache in RAM.
        self.runtime_has_no_gpu = False
        if gpu_layers != 0:
            self.runtime_has_no_gpu = native_backend_has_gpu() is False
        if gpu_devices is not None and gpu_placement is not None:
            ctx_max = self._placement_ctx_max(gpu_placement)
        else:
            ctx_budget = None
            if plan is not None and plan.tensor_split:
                used = [c for c in plan.default if c.index in plan.tensor_split]
                ctx_budget = (sum(c.free for c in used), len(used))
            ctx_max = self._effective_ctx_max(split_budget=ctx_budget)
        self.effective_ctx_max = ctx_max

        # Whether the worker memory-maps the model file (VramSizingMixin.
        # _resolve_use_mmap): forced on, forced off, or the build's default.
        mmap_decision = self._resolve_use_mmap(gpu_layers, vram_before)
        self.mmap_read_failed = False
        self.mmap_ram_short_note = self._warn_unmapped_weights_exceed_ram(mmap_decision)
        self.mmap_disk_note = self._warn_cpu_reads_from_disk(mmap_decision)
        self._note_mapped_load_may_stall(mmap_decision)

        # Record what this load applies, for the GUI's loaded-model status: the
        # auto override when computed, else the config ratios, else equal, through
        # the same resolve_gpu_split validation, normalized to shares. Display data
        # only, never fed back into the load. An invalid pinned config shows its
        # actual fallback (equal) shares under the pinned label.
        cfg = llama_settings(None, vram_before)
        _display_ratios = auto_ratios if auto_ratios else cfg.get("gpu_split_ratios")
        _pairs = resolve_gpu_split(cfg.get("gpu_split_indices"), _display_ratios)
        if gpu_devices is not None and gpu_placement is None:
            shares = sum(d["units"] for d in gpu_devices)
            self.applied_gpu_split = {
                "source": "pinned" if all(d["ratio"] for d in gpu_devices) else "auto",
                "devices": [{"index": d["index"], "share": d["units"] / shares} for d in gpu_devices],
            } if len(gpu_devices) >= 2 else None
        elif gpu_devices is not None:
            units = sum(d.units for d in placed) or 1
            pinned = all(d.device.ratio is not None for d in placed)
            self.applied_gpu_split = {
                "source": "pinned" if pinned else "auto",
                "devices": [{"index": d.device.index, "share": d.units / units,
                             "layers": len(d.layers), "output": d.output}
                            for d in placed],
            } if len(placed) >= 2 else None
            if len(placed) == 1:
                self.load_gpu_index = placed[0].device.index
        elif placement is not None and not placement.mapping:
            self.applied_gpu_split = None
        elif isinstance(worker_split, dict) and placement is None:
            self.applied_gpu_split = {
                "source": "auto",
                "devices": [{"index": self._fit_source_index.get(i, i), "share": s}
                            for i, s in worker_split.items()],
            } if len(worker_split) >= 2 else None
        elif len(_pairs) >= 2:
            _total = sum(r for _, r in _pairs) or 1.0
            self.applied_gpu_split = {
                "source": ("auto" if auto_ratios
                           else "pinned" if cfg.get("gpu_split_ratios")
                           else "equal"),
                "devices": [{"index": i, "share": r / _total}
                            for i, r in _pairs],
            }
        else:
            self.applied_gpu_split = None

        n_ctx_load = self.n_ctx
        limit = self._window_limit()
        if limit is not None:
            window, self.window_limit_note = limit
            if window:
                n_ctx_load = min(n_ctx_load, window)
            console.print(f"[yellow]  context:[/yellow] {self.window_limit_note}")
            from localm.debuglog import logger as _dbg
            _dbg.warning("context window limited: %s", self.window_limit_note)

        load_gpu_total = None
        if gpu_layers != 0 and vram_before:
            load_gpu_total = load_gpu_total_of(vram_before)
        params: dict[str, Any] = dict(
            model_path=self._load_path or self.model_path,
            mmproj_path=self.mmproj_path,       # vision via mtmd, in the child
            n_ctx=n_ctx_load,
            n_gpu_layers=gpu_layers,
            n_ctx_max=ctx_max,
            n_ctx_grow=self.n_ctx_grow,
            # Give the worker's own _check_context_fit the same reserved overhead
            # this parent resolved, rather than the class-level default.
            vram_overhead_bytes=self._VRAM_OVERHEAD_BYTES,
            gpu_split_ratios=worker_split,
            n_cpu_moe=self._load_n_cpu_moe(),
            mtp_enabled=self.mtp_enabled,
            use_mmap=mmap_decision.use_mmap,
            vram_margin=self.vram_margin,
            vram_idle_cap=self._idle_cap_for_worker(gpu_layers, load_gpu_total),
        )
        if self.ctx_auto and ctx_max is not None and self.ctx_vram_window is not None:
            params["ctx_auto"] = True
            params["ctx_vram_window"] = int(self.ctx_vram_window)
        if self.runtime_has_no_gpu:
            params["runtime_has_no_gpu"] = True
        if gpu_layers != 0 and self.effective_n_ubatch:
            params["n_ubatch"] = self.effective_n_ubatch
        if self.adapters:
            params["adapters"] = [[p, s] for p, s in self.adapters]
        if self.mtp_draft_tokens is not None:
            params["mtp_draft_tokens"] = int(self.mtp_draft_tokens)
        source = getattr(self, "spec_source", None)
        if source is not None and source != ("mtp" if self.mtp_enabled else "off"):
            params["spec_source"] = source
        if source == "draft":
            params["spec_draft_model"] = getattr(self, "spec_draft_model", None)
            params["spec_draft_gpu"] = bool(getattr(self, "draft_model_on_gpu", True))
        if getattr(self, "spec_draft_tokens", None) is not None:
            params["spec_draft_tokens"] = int(self.spec_draft_tokens or 0)
        if main_gpu is not None:
            params["main_gpu"] = main_gpu
        if gpu_devices is not None:
            # The worker sees only these cards, counted from 0 in this order.
            seen, params["cards"] = shown_cards(gpu_devices)
            params["gpu_devices"] = seen
            params["main_gpu"] = next(s["slot"] for s, d in zip(seen, gpu_devices, strict=True)
                                      if d["slot"] == main_slot)
        driver_cards = _driver_cards_for_worker(
            gpu_layers, vram_before if vram_before_status == GPU_PROBE_OK else [], gpu_devices,
            self._card_reading() if gpu_layers != 0 else None, shown=bool(params.get("cards")))
        if driver_cards:
            params["driver_cards"] = driver_cards
        if self.is_diffusion:
            for key in ("diffusion_steps", "diffusion_max_tokens"):
                value = cfg.get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                    params[key] = value
        if self.parallel_copies > 1:
            params["n_parallel"] = self.parallel_copies
        if self.kv_cache_type != "f16":
            params["kv_cache_type"] = self.kv_cache_type
        if self._MOE_CACHE_BYTES > 0:
            params["moe_cache_size"] = self._MOE_CACHE_BYTES
        if self.cpu_threads:
            params["cpu_threads"] = self.cpu_threads
        if gpu_layers != 0 and cfg.get("gguf_unpin_host_weights") is True:
            params["no_host"] = True
        elif gpu_layers != 0 and mmap_decision.use_mmap is False and sys.platform == "win32":
            params["pin_check"] = True
            params["pin_host_bytes"] = mmap_decision.host_bytes
        timeout = self._load_timeout_seconds()

        cap_label = f"→{ctx_max}" if ctx_max else "→∞"
        self._runner = ModelRunner()
        with Progress(
            SpinnerColumn(),
            TextColumn("[dim]{task.description}[/dim]"),
            TimeElapsedColumn(),
            transient=True,
            console=console,
        ) as progress:
            progress.add_task(
                f"Loading model  (ctx={self.n_ctx}{cap_label}, "
                f"gpu_layers={gpu_layers})",
                total=None,
            )
            # cancel_event aborts the load mid-flight if superseded, relayed to the
            # child over its control queue.
            from localm.inference.backends.llamacpp._loader import forget_readings, leave_cards
            end_shared_gpu_reading()
            forget_readings()
            if gpu_layers != 0 and not leave_cards(now=True) and self._may_size_again:
                raise _CardsNotFreeAgain
            meta, mmap_decision = self._load_in_worker(params, mmap_decision, timeout)

        self._loaded = True
        self._supports_images = bool(meta.get("supports_images"))
        self._supports_audio = bool(meta.get("supports_audio"))
        self._supports_mtp = bool(meta.get("supports_mtp"))
        self._take_sampler_report(meta)
        slots = meta.get("parallel_slots")
        self.parallel_slots = slots if isinstance(slots, int) and slots > 0 else 1
        self.parallel_note = str(meta.get("parallel_note") or "")
        self._apply_speculation_report(meta.get("speculation"))
        reported = meta.get("adapters")
        self.applied_adapters = list(reported) if isinstance(reported, list) else []
        if meta.get("diffusion") is True:
            self._diffusion_loaded = True
            capacity = meta.get("diffusion_capacity")
            if isinstance(capacity, int) and capacity > 0:
                self.effective_ctx_max = capacity
            reply = meta.get("diffusion_reply_tokens")
            if isinstance(reply, int) and reply > 0:
                self.diffusion_reply_tokens = min(reply, self.effective_ctx_max or reply)

        # An encoder-decoder model reads at most encoder_input_limit prompt
        # tokens per request, which becomes this load's context capacity.
        self.encoder_decoder = bool(meta.get("encoder_decoder"))
        encoder_limit = meta.get("encoder_input_limit")
        if self.encoder_decoder and isinstance(encoder_limit, int) and encoder_limit > 0:
            self.effective_ctx_max = encoder_limit

        # Whether the model is memory-mapped: the worker's report from the
        # native load log, else the forced mode, else None (not known).
        # mmap_forced_by_ram marks an auto load mapped while the weights it
        # keeps in system RAM do not fit available RAM; mmap_cpu_from_disk marks
        # one of those whose CPU layers read those weights on every token.
        reported = meta.get("mmap")
        self.effective_use_mmap = (reported if isinstance(reported, bool)
                                   else mmap_decision.use_mmap)
        self.mmap_forced_by_ram = (self.effective_use_mmap is True
                                   and mmap_decision.reason in ("exceeds_ram",
                                                                "cpu_exceeds_ram",
                                                                "read_failed"))
        self.mmap_cpu_from_disk = (self.mmap_forced_by_ram
                                   and mmap_decision.reason == "cpu_exceeds_ram")

        # Record the model's true transformer layer count, reported once by the
        # child, so the next load and the GUI VRAM estimate can size a partial GPU
        # offload. Static model metadata, written regardless of privacy mode.
        context = meta.get("context")
        self.live_context = context if isinstance(context, dict) else None
        self._follow_ctx_ceiling(self.live_context)
        if not (self.encoder_decoder or getattr(self, "_diffusion_loaded", False)):
            self._say_ctx_window(self.effective_ctx_max)
        n_layers = meta.get("n_layers")
        if isinstance(n_layers, int) and n_layers > 0:
            from localm.model_meta import store_n_layers
            store_n_layers(self.model_path, n_layers)

        # How many of those layers ended up on the GPU, against the model's true
        # total. gpu_layers is the exact n_gpu_layers this load handed llama.cpp,
        # which offloads min(requested, real layer count).
        total_layers = n_layers if isinstance(n_layers, int) and n_layers > 0 else self._cached_layer_count()
        self.gpu_layers_total = total_layers
        if total_layers:
            self.gpu_layers_offloaded = (total_layers if gpu_layers < 0
                                         else min(gpu_layers, total_layers))
        elif 0 <= gpu_layers < self._DEFAULT_GPU_LAYERS:
            self.gpu_layers_offloaded = gpu_layers   # already an absolute count
        else:
            self.gpu_layers_offloaded = None   # "everything" sentinel, true count unknown

        # VRAM usage after load, skipped for a CPU-only load.
        self._vram_report_thread = None
        self.vram_load_bytes = None
        if gpu_layers != 0:
            report = None
            if getattr(_vram_report_deferral, "on", False):
                report = threading.Thread(
                    target=self._report_vram_after_load,
                    args=(vram_before, vram_before_status),
                    name="localm-vram-after-load", daemon=True)
                try:
                    report.start()
                except RuntimeError:
                    report = None
            if report is None:
                self._report_vram_after_load(vram_before, vram_before_status)
            self._vram_report_thread = report

        # MoE expert placement (n_cpu_moe, configured or chosen by auto sizing):
        # llama.cpp's own load_tensors report of where each backend's share of
        # the weights landed. Gated on n_cpu_moe > 0, and an empty report is
        # stated rather than shown as nothing. The placement numbers print only
        # in the branch where the override actually applied (skip_reason is
        # None).
        n_cpu_moe = self._load_n_cpu_moe()
        self.moe_cpu_layers = 0
        self.moe_ram_read_bytes = None
        if n_cpu_moe > 0:
            # Why the override did not apply, rendered here in the parent from the
            # metadata the child returned. The child must never console.print.
            skip_reason = meta.get("moe_skip_reason")
            if skip_reason is not None:
                from .llamacpp.llama import MOE_SKIP_MESSAGES
                console.print(MOE_SKIP_MESSAGES.get(
                    skip_reason,
                    f"[yellow]  n_cpu_moe:[/yellow] did not apply ({skip_reason})."))
            else:
                by_layer = self._moe_expert_bytes_by_layer()
                self.moe_cpu_layers = (sum(1 for layer in by_layer if layer < n_cpu_moe)
                                       if by_layer else n_cpu_moe)
                placement = meta.get("weight_placement") or []
                if placement:
                    ram_mib = sum(b["mib"] for b in placement if b["is_ram"])
                    vram_mib = sum(b["mib"] for b in placement if not b["is_ram"])
                    console.print(
                        f"[dim]  moe placement: {ram_mib:.2f} MiB system RAM / "
                        f"{vram_mib:.2f} MiB VRAM across {len(placement)} backend "
                        f"buffer(s) (n_cpu_moe={n_cpu_moe})[/dim]")
                else:
                    console.print(
                        "[dim]  moe placement: not reported by this llama.cpp "
                        f"build (n_cpu_moe={n_cpu_moe} was still "
                        "requested)[/dim]")
                per_token = self._moe_ram_bytes_per_token(n_cpu_moe)
                if per_token > 0:
                    self.moe_ram_read_bytes = per_token
                    from localm.inference.engine import moe_ram_read_text
                    console.print(
                        f"[dim]  moe speed: {self.moe_cpu_layers} of "
                        f"{len(by_layer) or n_cpu_moe} layers keep their experts "
                        f"in system RAM; {moe_ram_read_text(per_token)}[/dim]")

        self._print_mmap_note()
        self._print_parallel_note()
        self._print_draft_note()
        if self.encoder_decoder:
            console.print(
                f"[dim]  encoder-decoder model: each request reads its messages "
                f"as plain text, up to {self.effective_ctx_max} tokens[/dim]")
        console.print("[green]✓[/green] Model loaded")

    def _report_vram_after_load(self, vram_before, vram_before_status) -> None:
        """Print the VRAM usage after a load: device-level driver numbers,
        corrected for cross-process blindness via discover.list_gpus. used/free
        are shown only when sysstats._vram_reading_trusted says the reading is
        both fresh and device-global, with the change since *vram_before*
        (a list_gpus reading taken before the load, with its status
        *vram_before_status*) when that one is trusted too; an untrusted reading
        shows total-only. Takes a fresh list_gpus reading, joining one in
        flight, so it must run off the event loop.

        Sets ``vram_load_bytes`` to the free VRAM the load took, summed over
        every device with a total, when every such device's before and after
        readings are trusted and the sum is positive; else None."""
        from localm.discover import list_gpus
        from localm.sysstats import _vram_reading_trusted
        try:
            vram_after, vram_after_status = list_gpus(
                return_status=True, wait_for_inflight=True)
        except Exception:
            vram_after, vram_after_status = [], None
        held, measured, untrusted = 0, False, False
        for i, gpu in enumerate(vram_after):
            total = gpu.get("total")
            if not total:
                continue
            if _vram_reading_trusted(gpu, vram_after_status):
                free = gpu["free"]
                used = (total - free) / 1024**3
                line = (f"  vram     : {used:.2f} GB in use / "
                        f"{total / 1024**3:.2f} GB total (device {i}")
                before = vram_before[i] if i < len(vram_before) else None
                if before is not None and _vram_reading_trusted(before, vram_before_status):
                    delta = (before["free"] - free) / 1024**3
                    line += f", {delta:+.2f} GB this load"
                    held += before["free"] - free
                    measured = True
                else:
                    untrusted = True
                line += ")"
            else:
                untrusted = True
                line = (f"  vram     : {total / 1024**3:.2f} GB total (device {i}"
                        f", used/free reading not trusted on this platform)")
            console.print(f"[dim]{line}[/dim]")
        self.vram_load_bytes = (held if measured and not untrusted and held > 0
                                else None)

    def _apply_speculation_report(self, report) -> None:
        """Record the loaded model's draft-model status from the worker's
        speculation report in ``draft_status`` ("" without a draft source),
        and set ``draft_model_on_gpu`` False when no draft model stayed
        loaded. A status other than "ok" / "ok-cpu" is logged as a warning."""
        self.draft_status = ""
        if not isinstance(report, dict) or report.get("source") != "draft":
            return
        status = str(report.get("status") or "")
        self.draft_status = status
        if status not in ("ok", "ok-cpu"):
            self.draft_model_on_gpu = False
            from localm.debuglog import logger

            from .llamacpp._draftmodel import draft_status_message
            logger.warning("draft model is off for %s: %s (%s)", Path(self.model_path).name,
                           draft_status_message(status), status)

    def _print_draft_note(self) -> None:
        """Print why the configured draft model is not drafting, or nothing."""
        status = self.draft_status
        if status and status not in ("ok", "ok-cpu"):
            from .llamacpp._draftmodel import draft_status_message
            console.print(f"[yellow]  drafting :[/yellow] draft model off: "
                          f"{draft_status_message(status)} ({status})")

    def _print_parallel_note(self) -> None:
        """Print how many requests the loaded model answers at once, when more
        than one, or why fewer than an explicit count asked for."""
        if self.parallel_slots > 1:
            console.print(f"[dim]  parallel : up to {self.parallel_slots} requests at "
                          f"once, sharing one context window[/dim]")
        if (self.parallel_note and isinstance(self.parallel_slots_setting, int)
                and self.parallel_slots < self.parallel_slots_setting):
            console.print(f"[dim]  parallel : {self.parallel_slots} of "
                          f"{self.parallel_slots_setting} requested: "
                          f"{self.parallel_note}[/dim]")

    def _print_mmap_note(self) -> None:
        """Print the one-line mmap note for the load just finished (see
        ``mmap_setting.describe_mmap``), or nothing when there is none or when
        ``mmap_disk_note`` already said it before the load. When the load
        warned about disk speed and the worker reports the model unmapped, say
        the warning does not apply."""
        from localm.inference.mmap_setting import describe_mmap
        if self.mmap_cpu_from_disk and self.mmap_disk_note:
            return
        if self.mmap_disk_note and self.effective_use_mmap is False:
            console.print("[dim]  mmap off: the runtime read the model into memory "
                          "instead of memory-mapping it, so the disk-speed warning "
                          "above does not apply[/dim]")
            return
        note = describe_mmap(self.use_mmap, self.effective_use_mmap,
                             self.mmap_forced_by_ram, self.mmap_cpu_from_disk)
        if note:
            console.print(f"[dim]  {note}[/dim]")

    @staticmethod
    def _warn_cpu_reads_from_disk(decision) -> str:
        """Before a load whose mmap *decision* is ``cpu_exceeds_ram`` and keeps
        the model mapped: print the disk-speed warning
        (``mmap_setting.cpu_reads_from_disk_note``), log it at WARNING and
        return it. "" otherwise."""
        if (decision.reason != "cpu_exceeds_ram" or decision.use_mmap is False
                or decision.ram_available is None):
            return ""
        read = (decision.cpu_read_bytes if decision.cpu_read_bytes is not None
                else decision.host_bytes)
        if read is None:
            return ""
        from localm.inference.mmap_setting import cpu_reads_from_disk_note
        from .llamacpp._sizing import HOST_RAM_HEADROOM_BYTES
        note = cpu_reads_from_disk_note(read, decision.ram_available,
                                        HOST_RAM_HEADROOM_BYTES)
        console.print(f"[yellow]  mmap on:[/yellow] {note}")
        from localm.debuglog import logger as _dbg
        _dbg.warning("mmap on: %s", note)
        return "mmap on: " + note

    def _load_in_worker(self, params: dict, decision, timeout: float):
        """:meth:`_spawn_and_load`, once more in a new worker when it fails and the runtime
        was replaced while it ran. For a load that is made once more (:meth:`_sized_load`) with the same
        *params* as before, raises the failure of the first one."""
        from localm.setup_llama import installed_runtime_identity
        if self._failed_load is not None:
            failure, tried = self._failed_load
            if _same_plan(params, tried):
                raise failure
            if self._load_given_up():
                raise ModelLoadCancelled("the model load was superseded")
            self._say_load_again()
        self._last_params = params
        before = installed_runtime_identity()
        try:
            return self._spawn_and_load(params, decision, timeout)
        except ModelLoadCancelled:
            raise
        except Exception as e:
            from .llamacpp._loader import runtime_replaced_since
            if not runtime_replaced_since(before):
                raise
            from localm.debuglog import logger as _dbg
            _dbg.info("the runtime was replaced during this load (%s); loading again", e)
        from .llamacpp._runner import ModelRunner
        self._runner = ModelRunner()
        return self._spawn_and_load(params, decision, timeout)

    def _spawn_and_load(self, params: dict, decision, timeout: float):
        """``(meta, decision)`` of the worker's load of *params*. A load that
        reads the weights into memory because the ``auto`` decision found room
        (``fits_ram`` or ``fits_commit``) and fails for lack of memory
        (:func:`_read_failed_for_memory`) is run once more with the model file
        memory-mapped: the user is told, and *decision* is returned as
        ``read_failed``. When that load fails too, its failure is raised with the first
        failure as its cause."""
        import time
        runner = self._runner
        if runner is None:
            raise RuntimeError("the model runner is not set up")
        eligible = decision.use_mmap is False and decision.reason in ("fits_ram", "fits_commit")
        started = time.monotonic()
        oom_before = oom_kill_reading()
        try:
            return runner.spawn_and_load(
                params, cancel_event=self._load_cancel, timeout=timeout), decision
        except ModelLoadCancelled:
            raise
        except Exception as exc:
            oom_after = oom_kill_reading()
            oom_killed = (oom_before is not None and oom_after is not None
                          and oom_after > oom_before)
            if not (eligible and _read_failed_for_memory(exc, oom_killed)):
                raise
            failure = exc
        cancel = self._load_cancel
        if cancel is not None and cancel.is_set():
            raise ModelLoadCancelled("the model load was superseded") from failure
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise failure
        from localm.debuglog import logger as _dbg
        from localm.inference.mmap_setting import read_failed_note
        from .llamacpp._runner import ModelRunner
        fit = decision.plain_bytes if decision.plain_bytes is not None else decision.host_bytes
        note = read_failed_note(fit or 0)
        _dbg.warning("mmap: %s (%s)", note, str(failure)[:300])
        console.print(f"[yellow]  {note}[/yellow]")
        mapped = dict(params, use_mmap=True)
        mapped.pop("pin_check", None)
        mapped.pop("pin_host_bytes", None)
        runner.shutdown(grace=0)
        self._runner = ModelRunner()
        try:
            meta = self._runner.spawn_and_load(
                mapped, cancel_event=self._load_cancel, timeout=remaining)
        except ModelLoadCancelled:
            raise
        except Exception as retry_exc:
            _dbg.warning("mmap: the memory-mapped load failed too (%s)", str(retry_exc)[:300])
            raise retry_exc from failure
        self.mmap_ram_short_note = note
        self.mmap_read_failed = True
        decision = decision._replace(use_mmap=True, reason="read_failed")
        self.last_mmap_decision = decision
        return meta, decision

    @staticmethod
    def _note_mapped_load_may_stall(decision) -> str:
        """Before a load whose mmap *decision* maps the model file because the
        weights it keeps in system RAM fit neither the available RAM nor the
        commit room it read (``exceeds_ram`` or ``cpu_exceeds_ram`` with a
        known ``commit_available``): log at INFO that the file is memory-mapped
        and that the desktop may stall while it loads, and return that line.
        "" otherwise."""
        weights = decision.plain_bytes if decision.plain_bytes is not None else decision.host_bytes
        if (decision.reason not in ("exceeds_ram", "cpu_exceeds_ram")
                or decision.use_mmap is False or weights is None
                or decision.commit_available is None):
            return ""
        gib = 1024 ** 3
        line = (f"mmap: the model file is memory-mapped: the {weights / gib:.1f} GB "
                f"of weights kept in system RAM fit neither the "
                f"{(decision.ram_available or 0) / gib:.1f} GB of available RAM nor the "
                f"{decision.commit_available / gib:.1f} GB the machine can still commit; "
                f"the desktop may stall while it loads")
        from localm.debuglog import logger as _dbg
        _dbg.info(line)
        return line

    @staticmethod
    def _warn_unmapped_weights_exceed_ram(decision) -> str:
        """Before a load that reads its weights into system RAM (``use_mmap``
        off, or ``auto`` with ``fits_commit``) whose bytes read into memory
        (``decision.plain_bytes``, else ``decision.host_bytes``) plus the RAM
        headroom exceed the available RAM the decision read: print the warning,
        log it at WARNING and return it. "" otherwise."""
        from .llamacpp._sizing import HOST_RAM_HEADROOM_BYTES
        weights = decision.plain_bytes if decision.plain_bytes is not None else decision.host_bytes
        if (decision.reason not in ("user_off", "fits_commit") or weights is None
                or decision.ram_available is None
                or weights + HOST_RAM_HEADROOM_BYTES <= decision.ram_available):
            return ""
        from localm.inference.mmap_setting import (read_exceeds_available_note,
                                                   unmapped_exceeds_ram_note)
        if decision.reason == "user_off":
            note = unmapped_exceeds_ram_note(weights, decision.ram_available)
        else:
            note = read_exceeds_available_note(weights, decision.ram_available,
                                               decision.commit_available)
        console.print(f"[yellow]  {note}[/yellow]")
        from localm.debuglog import logger as _dbg
        _dbg.warning(note)
        return note

    @staticmethod
    def _load_timeout_seconds() -> float:
        """Model-load timeout, from config (``gguf_load_timeout_s``) or the
        generous built-in default. Unlike the VRAM-probe daemon's short
        bounded wait (which has a safe "unmeasurable, skip" fallback), a
        stalled model load has no safe default - see ModelRunner.spawn_and_load,
        which always raises rather than silently reporting not-loaded.
        Configurable because a multi-GB model on a slow disk can legitimately
        take minutes, and that varies far more by install than a fixed constant
        could cover."""
        from localm.inference.backends.llamacpp._runner import LOAD_TIMEOUT_DEFAULT
        from localm.config import load_config
        raw = load_config().get("gguf_load_timeout_s")
        try:
            return float(raw or LOAD_TIMEOUT_DEFAULT)
        except (TypeError, ValueError):
            # A present-but-unparseable value is a misconfiguration, distinct from
            # the benign missing/empty case (None or 0 uses the default above).
            from localm.debuglog import logger as _dbg
            _dbg.warning("gguf_load_timeout_s is set but not a valid number "
                         "(%r); using the default %.0fs", raw, LOAD_TIMEOUT_DEFAULT)
            return LOAD_TIMEOUT_DEFAULT

    @staticmethod
    def _first_token_timeout_seconds() -> float:
        """How long a reply may go without progress before its FIRST token
        (``gguf_first_token_timeout_s``, see FIRST_TOKEN_TIMEOUT_DEFAULT):
        ``math.inf`` when the setting is 0 or inside a
        ``base.no_stall_limits`` block, the default when it is unset."""
        from localm.inference.backends.llamacpp._runner import FIRST_TOKEN_TIMEOUT_DEFAULT
        from localm.inference.backends.base import stall_limit_seconds
        return stall_limit_seconds("gguf_first_token_timeout_s", FIRST_TOKEN_TIMEOUT_DEFAULT)

    @staticmethod
    def _token_timeout_seconds() -> float:
        """How long a reply may go without a token or status once its first
        token came (``gguf_token_timeout_s``): ``math.inf`` when the setting is
        0 or inside a ``base.no_stall_limits`` block, the default when it is
        unset."""
        from localm.inference.backends.llamacpp._runner import _STREAM_CHUNK_TIMEOUT
        from localm.inference.backends.base import stall_limit_seconds
        return stall_limit_seconds("gguf_token_timeout_s", _STREAM_CHUNK_TIMEOUT)

    def _recall_vram_margin(self) -> None:
        """For a GPU load on Windows: name the GPU the load runs on
        (``gpu_usage.adapter_name`` for the device's total VRAM, kept as
        ``_vram_gpu_name``), set ``_vram_margin_cap`` (``VRAM_MARGIN_MAX_SHARE``
        of that total), and set ``vram_margin`` to the margin learned for this
        model file on that GPU in an earlier run (``vram_margins.recall``, at
        most the cap; a larger margin a reload carried in is kept), or to None
        when the file holds none and no margin was carried in, so a deleted
        file resets the margin from the next load. Logs a recalled margin at INFO
        and a cap that applies at WARNING; when the GPU cannot be named, says
        once per process at INFO that margins are neither kept nor recalled
        (:func:`_say_no_adapter_name`). Nothing is read for a load with no
        GPU layers or off Windows. Never raises."""
        import sys
        if sys.platform != "win32" or int(getattr(self, "n_gpu_layers", 0) or 0) == 0:
            return
        from localm import gpu_usage
        from localm.debuglog import logger as _dbg
        from localm.inference import vram_margins
        from localm.inference.backends.llamacpp._sizing import (
            capped_vram_margin, vram_margin_cap)
        try:
            total = self._total_vram_bytes()
        except Exception as exc:   # noqa: BLE001 - an unreadable total names no GPU
            _dbg.debug("gguf: total VRAM unreadable for the learned margin (%s: %s)",
                       type(exc).__name__, exc)
            total = None
        self._vram_gpu_name = gpu_usage.adapter_name(total)
        self._vram_margin_cap = vram_margin_cap(total)
        if self._vram_gpu_name is None:
            _say_no_adapter_name(total)
            return
        found = vram_margins.recall_entry(self.model_path, self._vram_gpu_name)
        if found is None:
            if not self._vram_margin_carried:
                self.vram_margin = None
            return
        kept, source = found
        kept, capped = capped_vram_margin(kept, self._vram_margin_cap)
        if capped:
            _dbg.warning("gguf: the margin learned for this model on %s is capped at %.2f GB, "
                         "a quarter of its video memory", self._vram_gpu_name,
                         kept / 1024 ** 3)
        _dbg.info("gguf: keeping %.2f GB free below the Windows video memory budget for "
                  "this model on %s, learned from a %s; kept in %s (delete that file to "
                  "reset; it applies from the next load)", kept / 1024 ** 3,
                  self._vram_gpu_name, source, vram_margins.margins_path())
        self.vram_margin = max(kept, self.vram_margin or 0)

    def _raise_vram_margin(self, margin: int, source: Optional[str] = None) -> bool:
        """Set ``vram_margin`` to *margin*, at most ``_vram_margin_cap`` (a
        cap that applies is logged at WARNING), when that is larger than the
        current one, and keep it for later runs (``vram_margins.remember``,
        for the GPU ``_recall_vram_margin`` named, learned from *source*,
        ``vram_margins.DEATH_GPU_FAULT`` when None); ``_vram_margin_saved`` says
        whether the file holds it. Returns whether the margin was raised."""
        from localm.inference.backends.llamacpp._sizing import capped_vram_margin
        margin, capped = capped_vram_margin(margin, getattr(self, "_vram_margin_cap", None))
        if capped:
            from localm.debuglog import logger as _dbg
            _dbg.warning("gguf: the margin learned below the Windows video memory budget is "
                         "capped at %.2f GB, a quarter of this GPU's video memory",
                         margin / 1024 ** 3)
        if margin <= (self.vram_margin or 0):
            return False
        self.vram_margin = margin
        from localm.inference import vram_margins
        gpu = getattr(self, "_vram_gpu_name", None)
        self._vram_margin_saved = (vram_margins.remember(self.model_path, gpu, margin,
                                                         source or vram_margins.DEATH_GPU_FAULT)
                                   or (vram_margins.recall(self.model_path, gpu) or 0) >= margin)
        return True

    def refresh_live_context(self) -> Optional[dict]:
        """On Windows, for a load with layers on the GPU: ask the worker for
        its ``live_context`` now, so a fall of the video memory budget between
        replies is seen before the next one, and keep it as ``live_context``.
        Returns ``live_context``. A worker busy with a reply, or a failed
        request (logged at DEBUG), leaves it as last reported."""
        import sys
        runner = getattr(self, "_runner", None)
        if (sys.platform != "win32" or runner is None
                or not int(getattr(self, "n_gpu_layers", 0) or 0)):
            return self.live_context
        try:
            context = runner.live_context()
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf: live context not refreshed (%s)", type(exc).__name__)
            return self.live_context
        if isinstance(context, dict):
            self.live_context = context
            self._follow_ctx_ceiling(context)
        return self.live_context

    def refresh_ctx_ceiling(self) -> Optional[int]:
        """Ask the worker for its ``live_context`` now, on every platform and
        placement, keep it as ``live_context`` and follow its ``ctx_ceiling``
        (:meth:`_follow_ctx_ceiling`). Returns ``effective_ctx_max``. A worker
        busy with a reply leaves ``live_context`` as last reported, and the
        ceiling is recomputed here from it and the system RAM available now
        (``live_ctx_ceiling``); a failed request (logged at DEBUG) leaves both
        as last reported."""
        runner = getattr(self, "_runner", None)
        if runner is None:
            return self.effective_ctx_max
        try:
            context = runner.live_context()
        except RunnerBusy:
            last = self.live_context
            if isinstance(last, dict) and isinstance(last.get("n_ctx"), int):
                try:
                    ceiling = self.live_ctx_ceiling(
                        last["n_ctx"], last.get("kv_in_vram", True) is not False)
                except Exception as exc:
                    from localm.debuglog import logger as _dbg
                    _dbg.debug("gguf: context ceiling not recomputed (%s)",
                               type(exc).__name__)
                    ceiling = None
                self._follow_ctx_ceiling({"ctx_ceiling": ceiling})
            return self.effective_ctx_max
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf: context ceiling not refreshed (%s)", type(exc).__name__)
            return self.effective_ctx_max
        if isinstance(context, dict):
            self.live_context = context
            self._follow_ctx_ceiling(context)
        return self.effective_ctx_max

    def _follow_ctx_ceiling(self, context: Optional[dict]) -> None:
        """Set ``effective_ctx_max`` to *context*'s ``ctx_ceiling`` (a
        worker's live_context) when it is a positive int, except for a
        diffusion or encoder-decoder model, whose fixed window stays."""
        ceiling = context.get("ctx_ceiling") if isinstance(context, dict) else None
        if (not isinstance(ceiling, int) or ceiling <= 0
                or getattr(self, "_diffusion_loaded", False)
                or getattr(self, "encoder_decoder", False)):
            return
        self.effective_ctx_max = ceiling

    def _learn_from_crash(self, failure: BaseException) -> None:
        """After the worker died before a reply's first token
        (``WorkerDiedError.before_reply``: creating a new context or in its
        prefill), raise the margin (:meth:`_raise_vram_margin`) when the death is
        a video memory fault: its exit reason or fault trace names a GPU memory
        or device fault (``debuglog.GPU_FAULT_RE``, learned as
        ``vram_margins.DEATH_GPU_FAULT``), or the last ``live_context`` had the
        KV cache in VRAM, a window below the load's ceiling
        (``effective_ctx_max``, when known) and less room below its Windows
        video memory budget (``vram_budget`` less ``vram_usage``) than one grow
        step of KV cache (``ctx_grow`` tokens at ``kv_per_token``), learned as
        ``vram_margins.DEATH_AFTER_GROW``. The margin is that room, at least 0,
        plus ``VRAM_MARGIN_STEP_BYTES``. Nothing is learned when the last
        ``live_context`` shows a fall of the video memory budget pending
        (``budget_dropped``, ``budget_short`` or ``evicted_by``), logged at
        INFO. A raise is logged at WARNING; any other death before the first
        token learns nothing and is logged at INFO with its exit reason."""
        if not getattr(failure, "before_reply", False):
            return
        from localm.debuglog import logger as _dbg
        from localm.inference import vram_margins
        exit_reason = str(getattr(failure, "exit_reason", "") or "")
        live = self.live_context if isinstance(self.live_context, dict) else {}
        budget, usage = live.get("vram_budget"), live.get("vram_usage")
        per, step = live.get("kv_per_token"), live.get("ctx_grow")
        source = None
        from localm.debuglog import GPU_FAULT_RE
        if GPU_FAULT_RE.search(exit_reason + "\n" + str(getattr(failure, "fault_text", "") or "")):
            source = vram_margins.DEATH_GPU_FAULT
        elif (isinstance(budget, int) and isinstance(usage, int)
              and isinstance(per, int) and isinstance(step, int)):
            ceiling = getattr(self, "effective_ctx_max", None)
            n_ctx = live.get("n_ctx")
            could_grow = (live.get("kv_in_vram") is True and isinstance(n_ctx, int) and not (
                isinstance(ceiling, int) and ceiling > 0 and n_ctx >= ceiling))
            if could_grow and budget - usage < step * per:
                source = vram_margins.DEATH_AFTER_GROW
        if source is None or not (isinstance(budget, int) and isinstance(usage, int)
                                  and isinstance(per, int) and isinstance(step, int)):
            _dbg.info("gguf: the model process died before a reply (exit %s) %s; no margin is "
                      "learned from it", exit_reason or "unknown",
                      "with no sign of a video memory fault" if source is None
                      else f"({source}), and there is no Windows video memory budget to "
                           "learn a margin below")
            return
        if live.get("budget_dropped") or live.get("budget_short") or live.get("evicted_by"):
            _dbg.info("gguf: the model process died before a reply (exit %s, a %s) while "
                      "another program held video memory (the Windows video memory budget "
                      "had fallen); no margin is learned from it", exit_reason or "unknown",
                      source)
            return
        from localm.inference.backends.llamacpp._sizing import (
            VRAM_MARGIN_BYTES, VRAM_MARGIN_STEP_BYTES)
        old = max(VRAM_MARGIN_BYTES, self.vram_margin or 0)
        if not self._raise_vram_margin(max(0, budget - usage - step * per)
                                       + VRAM_MARGIN_STEP_BYTES, source):
            return
        _dbg.warning("gguf: the model process died before a reply (exit %s, a %s) at %.2f GB used "
                     "of its %.2f GB Windows video memory budget; keeping %.2f GB free below the "
                     "budget from now on (was %.2f GB)", exit_reason or "unknown", source,
                     usage / 1024 ** 3, budget / 1024 ** 3, (self.vram_margin or 0) / 1024 ** 3,
                     old / 1024 ** 3)

    def unload(self) -> None:
        # Ask the isolated worker to close cleanly, killing it if it does not exit
        # promptly. A no-op when the worker already crashed or was never spawned.
        self._unloads += 1
        runner = self._runner
        if runner is not None:
            try:
                runner.shutdown()
            except Exception as e:
                # Teardown is best-effort: log a correlatable line and drop the
                # reference below rather than escalating to a hard failure.
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf worker shutdown failed (%s); its process may "
                           "not be fully torn down", type(e).__name__)
        self._runner = None
        self._llm = None
        self._loaded = False
        self.applied_adapters = []
        self.live_context = None

    @property
    def loaded(self) -> bool:
        # A backend whose isolated worker is gone is not loaded, whatever _loaded
        # says: the worker can be killed out from under this object on paths that
        # never run unload(). Reporting the truth makes the next request reload.
        if not self._loaded:
            return False
        is_alive = getattr(self._runner, "is_alive", None)
        return True if is_alive is None else bool(is_alive())

    @property
    def streams_waiting(self) -> int:
        """Generations queued behind one already running on the worker; 0 when
        the model is unloaded or runs several requests at once."""
        runner = self._runner
        return runner.streams_waiting if runner is not None else 0

    @property
    def is_diffusion(self) -> bool:
        """True when the model is a diffusion language model: read from the
        file's own GGUF header, or reported by the worker that loaded it."""
        return self._keeps_no_kv_cache()

    @property
    def reply_reserve(self) -> Optional[int]:
        """For a loaded diffusion model, the reply length every generation
        takes out of ``effective_ctx_max``; None otherwise."""
        reserve = getattr(self, "diffusion_reply_tokens", None)
        if self.loaded and self.is_diffusion and isinstance(reserve, int) and reserve > 0:
            return reserve
        return None

    @property
    def supports_grammar(self) -> bool:
        """llama.cpp applies a GBNF grammar natively in the sampler, so True for
        every model except a diffusion language model, which writes its reply
        all at once, and a model whose grammar sampler faulted earlier in this
        process."""
        return not self.is_diffusion and not getattr(self, "_grammar_unsupported", False)

    @property
    def supports_raw_prompt(self) -> bool:
        """True: every GGUF model takes a raw prompt."""
        return True

    @property
    def supports_logprobs(self) -> bool:
        """True for every model except a diffusion language model, which writes
        its reply all at once and has no per-token distribution to report."""
        return not self.is_diffusion

    def _take_sampler_report(self, meta: dict) -> None:
        """Remember the optional sampler families the load reply *meta* says the
        runtime can run; None when it says nothing."""
        families = meta.get("samplers")
        self._samplers = frozenset(families) if isinstance(families, list) else None

    def unsupported_sampling(self, options: dict) -> list:
        """For a diffusion language model, every option in *options* whose value
        is not 0 (its sampler has no min_p or penalties stage, which is what 0
        asks for) and every field of an optional sampler. Otherwise the fields of
        the optional samplers the runtime reported at the last load that it cannot
        run; llama.cpp's sampler chain applies min_p and the presence and frequency
        penalties. Before the first load nothing is known and none is named."""
        from localm.inference.samplers import family_of
        if self.is_diffusion:
            return [name for name, value in options.items()
                    if value != 0 or family_of(name)]
        known = getattr(self, "_samplers", None)
        if known is None:
            return []
        return [name for name in options if family_of(name) and family_of(name) not in known]

    def sampler_refusal(self, names: list) -> Optional[str]:
        """Names the model as the cause for a diffusion one, else the runtime."""
        from localm.inference.samplers import runtime_refusal, switches
        if not self.is_diffusion:
            return runtime_refusal(names)
        listed = " and ".join(switches(names))
        return (f"A text diffusion model cannot use {listed}. Leave {listed} out, or "
                f"choose another kind of model.")

    def _note_grammar_fault(self, done: dict, grammar: Optional[str],
                            grammar_lazy: bool) -> bool:
        """Apply the worker's report *done* of a reply that sent *grammar*: when
        its grammar sampler faulted (``grammar_unsupported``), the worker
        regenerated the reply without it, so a lazy grammar sets
        ``last_grammar_dropped``, and the first fault latches
        ``_grammar_unsupported`` with a warning. True when the reply must be
        reported as failed: a forced grammar that faulted, whether or not this
        reply latched the fault."""
        faulted = bool(done.get("grammar_unsupported")) and bool(grammar)
        grammar_failed = faulted and not grammar_lazy
        if faulted and grammar_lazy:
            self.last_grammar_dropped = True
        if done.get("grammar_unsupported") and not self._grammar_unsupported:
            self._grammar_unsupported = True
            outcome = ("this reply is reported as failed" if grammar_failed
                       else "this reply was generated without the grammar")
            from localm.debuglog import logger as _dbg
            _dbg.warning("native grammar sampler faulted; %s and later grammar "
                         "requests to this model are refused", outcome)
            console.print(
                "[yellow]grammar is not supported by this native llama "
                f"build; {outcome} and later grammar requests to this model "
                "are refused.[/yellow]"
            )
        return grammar_failed

    def validate_grammar(self, grammar: Optional[str], *, lazy: bool = False) -> None:
        """Raise :class:`InvalidGrammarError` for a malformed GBNF string, up front,
        so a bad grammar is a clean 400 rather than a native fault that would latch
        _grammar_unsupported and silently strip grammar from later requests. No-op
        when not loaded (no vocab to parse against) or when *grammar* is empty.

        *lazy* is ACCEPTED AND IGNORED. Accepted because the chat routes pass it
        by keyword on every grammar request, and without it in this signature
        overriding the base method would turn every GGUF grammar request into a
        TypeError. Ignored because this backend has no honest answer to give from
        here: ``_api.has_lazy_grammar()`` is the only probe available and it
        cannot be called in the server parent (it raises RuntimeError when no
        runtime is provisioned, and loads llama.dll into this process when one
        is - see ``BaseBackend.validate_grammar``). A capability claim is
        something callers act on, so answering "supported" here is not an option.

        What silence here costs is EARLINESS only. On a GGUF build lacking the
        native lazy export, ``_build_sampler`` in ``llamacpp/llama.py`` RAISES
        :class:`GrammarUnsupportedError` at generation time instead of dropping
        the grammar and answering with unconstrained text, and ``_runner.py``
        carries that type across the worker IPC as a tagged envelope, so the
        caller gets the same clean 400 an up-front check would have given - one
        request later, and never a reply that silently does not match the
        grammar.

        A diffusion language model refuses any grammar with
        :class:`GrammarUnsupportedError`, loaded or not, and so does a model whose
        grammar sampler faulted earlier in this process."""
        if grammar and self.is_diffusion:
            from .base import GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE, GrammarUnsupportedError
            raise GrammarUnsupportedError(GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE)
        if grammar and getattr(self, "_grammar_unsupported", False):
            from .base import GRAMMAR_FAULTED_MESSAGE, GrammarUnsupportedError
            raise GrammarUnsupportedError(GRAMMAR_FAULTED_MESSAGE)
        if grammar and self.loaded and self._runner is not None:   # the loaded property, not the raw flag
            try:
                self._runner.check_grammar(grammar)
            except RunnerBusy:
                # A generation is streaming on this model and holds the worker's
                # response queue. validate_grammar runs synchronously on the
                # server's event loop and must not block, so the check is deferred:
                # generation raises the same InvalidGrammarError when it builds the
                # sampler.
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf validate_grammar: worker busy with a live "
                           "stream; deferring grammar validation to generation time")

    # ------------------------------------------------------------------ #
    #  Tokenisation                                                        #
    # ------------------------------------------------------------------ #

    def count_tokens(self, text: str) -> int:
        """Return exact token count using the loaded model's vocabulary (an
        RPC to the isolated worker), or the chars/4 heuristic when the worker
        is busy streaming or the model is not loaded yet."""
        # self.loaded, not the raw self._loaded: the property is what knows the
        # worker is gone and its queues are nulled.
        if self.loaded and self._runner is not None:
            try:
                return self._runner.count_tokens(text)
            except RunnerBusy:
                # A generation is streaming and holds the worker's response queue.
                # Fall back to the chars/4 estimate rather than queue behind it.
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf count_tokens: worker busy with a live stream; "
                           "using the chars/4 estimate")
        # Not loaded yet, or the worker is mid-stream - chars/4 heuristic. A genuine
        # RPC failure (worker crash or timeout) propagates instead.
        return max(1, len(text) // 4)

    def count_messages_tokens_exact(self, messages: list[dict]) -> Optional[int]:
        """The token count of *messages* formatted with the model's chat template
        by the isolated worker, queued behind a live generation when the worker
        is busy. None when the model is not loaded or the worker request fails
        (logged at DEBUG); a text the pre-tokenizer refuses raises
        ``PretokenizerUnsafeInputError``."""
        if not (self.loaded and self._runner is not None):
            return None
        try:
            return self._runner.count_messages_tokens(messages, wait=True)
        except PretokenizerUnsafeInputError:
            raise
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf count_messages_tokens_exact failed (%s: %s)",
                       type(e).__name__, e)
            return None

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """Return exact token count of the structured messages formatted with
        the model's embedded chat template (an RPC to the isolated worker,
        which alone holds the native model pointer the template needs)."""
        if self.loaded and self._runner is not None:   # the loaded property, not the raw flag
            try:
                return self._runner.count_messages_tokens(messages)
            except RunnerBusy:
                # Worker busy with a live stream - use the heuristic rather than
                # queue behind the generation.
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf count_messages_tokens: worker busy with a live "
                           "stream; using the heuristic estimate")
            except PretokenizerUnsafeInputError:
                # The worker REFUSED this text; it did not fail. Falling back to
                # an estimate would answer a request that must be rejected, and
                # the once-per-process notice below would report a permanent
                # degradation caused by one request.
                raise
            except Exception as e:
                # An unexpected RPC failure (worker crash, timeout, encode error).
                # The super() return below dispatches back onto this class's
                # count_tokens, so the degrade is a real untemplated tokenizer
                # count, or chars/4 only if that also fails. Either way the chat
                # template's own tokens are missing. Logs str(e), not only the
                # exception type.
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf count_messages_tokens RPC failed (%s: %s); "
                           "falling back to an untemplated estimate",
                           type(e).__name__, e)
                global _count_messages_tokens_rpc_warned
                if not _count_messages_tokens_rpc_warned:
                    # One WARNING per process, so a permanently failing RPC is
                    # visible above --debug without flooding the log. Every
                    # occurrence is still logged at --debug above.
                    _count_messages_tokens_rpc_warned = True
                    _dbg.warning(
                        "gguf count_messages_tokens RPC failed (%s: %s); token "
                        "counts are silently falling back to an estimate that "
                        "ignores the chat template, instead of the real "
                        "templated count (this notice prints once per "
                        "process; see --debug for every occurrence)",
                        type(e).__name__, e)
                    # debuglog's file handler only exists under --debug, so the
                    # notice also goes to the console.
                    console.print(
                        "[yellow]token counts are falling back to an estimate "
                        "that ignores the chat template (a worker request "
                        "failed); context budgeting may be less accurate than "
                        "usual for the rest of this session[/yellow]"
                    )
        return super().count_messages_tokens(messages)

    # ------------------------------------------------------------------ #
    #  Embeddings                                                          #
    # ------------------------------------------------------------------ #

    @property
    def can_embed(self) -> bool:
        """Always False: the native ctypes binding does not expose
        create_embedding, so this backend cannot produce embeddings, and the
        answer is known without loading a model."""
        return False

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._loaded:
            raise RuntimeError("Model not loaded - call load() first")
        # The worker never exposes create_embedding, so there is no RPC to make.
        # GGUFEmbedder is the real embedding path.
        raise NotImplementedError(
            "The GGUF chat backend has no embedding call; embeddings come from the "
            "dedicated embedding model (Engine.embed routes them there).")

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #

    def chat_stream(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        grammar: Optional[str] = None,
        grammar_lazy: bool = False,
        grammar_triggers: Optional[list] = None,
        seed: Optional[int] = None,
        on_status: Optional[Callable[[str], None]] = None,
        thinking: Optional[bool] = None,
        min_p: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        logprobs: Optional[int] = None,
        on_logprobs: Optional[Callable[[list], None]] = None,
        cache_prompt: bool = True,
        raw_prompt: Optional[str] = None,
        samplers: Optional[dict] = None,
    ) -> Iterator[str]:
        self.last_grammar_dropped = False
        # Image and audio input: with an mmproj loaded they flow through to
        # create_chat_completion's media path. A model without the encoder
        # refuses the input rather than dropping it.
        from .base import (
            AUDIO_UNSUPPORTED_MESSAGE, IMAGE_UNSUPPORTED_MESSAGE, UnsupportedInputError,
            messages_contain_audio, messages_contain_image)
        if messages_contain_image(messages) and not self.supports_images:
            raise UnsupportedInputError(IMAGE_UNSUPPORTED_MESSAGE)
        if messages_contain_audio(messages) and not self.supports_audio:
            raise UnsupportedInputError(AUDIO_UNSUPPORTED_MESSAGE)
        sampling = {k: v for k, v in (("min_p", min_p), ("presence_penalty", presence_penalty),
                                      ("frequency_penalty", frequency_penalty))
                    if v is not None}
        refused = self.unsupported_sampling(sampling)
        if refused:
            raise UnsupportedInputError(
                f"{', '.join(refused)} cannot be applied by a diffusion language model")
        refused = self.unsupported_sampling(samplers or {})
        if refused:
            raise UnsupportedInputError(self.sampler_refusal(refused))
        if logprobs is not None:
            if on_logprobs is None:
                raise ValueError("logprobs needs on_logprobs to receive them")
            if not self.supports_logprobs:
                raise UnsupportedInputError(
                    "logprobs cannot be returned by a diffusion language model")

        # Once a native grammar fault has been seen, a forced grammar is refused
        # and a lazy one is left out of this reply (last_grammar_dropped).
        if grammar and getattr(self, "_grammar_unsupported", False):
            if not grammar_lazy:
                from .base import GRAMMAR_FAULTED_MESSAGE, GrammarUnsupportedError
                raise GrammarUnsupportedError(GRAMMAR_FAULTED_MESSAGE)
            console.print(
                "[yellow]grammar is not supported by this native llama build; "
                "generating this reply without its lazy grammar.[/yellow]"
            )
            grammar = None
            self.last_grammar_dropped = True

        kwargs: dict = dict(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repeat_penalty=repeat_penalty,
            grammar=grammar,
            grammar_lazy=grammar_lazy,
            grammar_triggers=grammar_triggers,
        )
        if seed is not None:
            kwargs["seed"] = seed
        if thinking is not None:
            kwargs["thinking"] = thinking
        if logprobs is not None:
            kwargs["logprobs"] = logprobs
        if not cache_prompt:
            kwargs["cache_prompt"] = False
        if raw_prompt is not None:
            kwargs["raw_prompt"] = raw_prompt
        if samplers:
            kwargs["samplers"] = samplers
        kwargs.update(sampling)

        # The grammar-fault retry-without-grammar logic runs inside the isolated
        # worker (GgufWorker.chat_stream). This method relays the resulting stream
        # and, on a normal finish, re-applies the worker's report of that decision
        # to this instance's persistent policy state.
        #
        # yield from (not a manual for-loop) is required so that closing THIS
        # generator forwards GeneratorExit into the runner's generator, which is
        # what triggers ModelRunner.chat_stream's cancel-and-drain cleanup.
        self.last_finish_reason = "stop"
        self._reset_mtp_call()
        runner = self._runner
        try:
            if runner is None:
                raise RuntimeError("The model was unloaded before this reply started. "
                                   "It will reload on the next request.")
            yield from runner.chat_stream(
                first_chunk_timeout=self._first_token_timeout_seconds(),
                chunk_timeout=self._token_timeout_seconds(),
                on_status=on_status,
                stop_on_request=self.is_diffusion,
                on_logprobs=on_logprobs,
                **kwargs)
        except GeneratorExit:
            # Closed before its end: the runner drained the worker's report first.
            if runner is not None:
                self._note_grammar_fault(getattr(runner, "last_done", None) or {},
                                         grammar, grammar_lazy)
            raise
        except RuntimeError as failure:
            # The isolated worker crashed or stalled and the model is gone. Drop it
            # so the next request triggers a clean reload.
            self.last_finish_reason = "error"
            from localm.debuglog import logger as _dbg
            # Class-neutral: this except catches every RuntimeError the runner
            # raises - a native fault, an uncaught Python exception in the worker, a
            # generation stall, and an unload racing the stream. The console line is
            # one line; the traceback goes to the debug log only.
            summary = (str(failure).splitlines() or [""])[0]
            stalled = summary.startswith("Generation stalled")
            from localm.vram import PROCESS_ENDING
            from .llamacpp._slots import UNLOADED_MESSAGE
            if isinstance(failure, WorkerDiedError):
                _dbg.debug("worker failure during generation - dropping model "
                           "instance: %s", summary)
            elif stalled:
                _dbg.warning("reply stopped by the stall limit - dropping model "
                             "instance: %s", summary)
            elif summary == UNLOADED_MESSAGE and PROCESS_ENDING.is_set():
                _dbg.info("generation ended by the shutdown unloading the model: "
                          "%s", summary)
            else:
                _dbg.error("worker failure during generation - dropping model "
                           "instance: %s", summary)
            if not stalled:
                _dbg.debug("worker failure traceback", exc_info=True)
            self._learn_from_crash(failure)
            if self._runner is runner:
                try:
                    self.unload()
                except Exception:
                    self._runner = None
                    self._llm = None
                    self._loaded = False
            elif runner is not None:
                try:
                    runner.shutdown()
                except Exception as e:
                    _dbg.debug("gguf worker shutdown failed (%s); its process may "
                               "not be fully torn down", type(e).__name__)
            raise
        else:
            done = getattr(runner, "last_done", None) or {}
            self.last_finish_reason = done.get("finish_reason", "stop")
            self._record_mtp(done)
            self.replies_done += 1
            context = done.get("context")
            if isinstance(context, dict):
                self.live_context = context
                self._follow_ctx_ceiling(context)
            grammar_failed = self._note_grammar_fault(done, grammar, grammar_lazy)
            if done.get("chatml_fallback_reason") and not self._chatml_fallback:
                # First time this model has needed the ChatML fallback: latch it and
                # surface the degrade on the console, not only in the debug log.
                self._chatml_fallback = True
                from localm.debuglog import logger as _dbg
                _dbg.warning("chat template not recognized by llama.cpp's "
                             "built-in matcher (%s); falling back to a "
                             "generic ChatML prompt",
                             done["chatml_fallback_reason"])
                console.print(
                    "[yellow]this model's chat template is not recognized; "
                    "falling back to a generic prompt format it may not "
                    "understand - chat and vision output quality may be "
                    "degraded[/yellow]"
                )
            if grammar_failed:
                from .base import GRAMMAR_FAILED_THIS_REPLY_MESSAGE, GrammarUnsupportedError
                raise GrammarUnsupportedError(GRAMMAR_FAILED_THIS_REPLY_MESSAGE)
