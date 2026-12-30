# SPDX-License-Identifier: AGPL-3.0-or-later
"""``GgufWorker`` - owns the real native model. Runs ONLY inside the isolated
child process spawned by ``_runner.py``; never imported or constructed in the
main server process.

``llama_model_load_from_file`` and every subsequent
``llama_init_from_model``/``llama_decode`` call (context growth,
token-by-token generation) can hard-abort the whole process on a native
CUDA/HIP driver failure - no Python ``try/except`` can catch it. Isolating
just the model handle is not possible (a ``ctypes.c_void_p`` is meaningless
outside the process that created it) and isolating just the load is not
sufficient (context growth hits the same abort-prone call class), so the
model's WHOLE lifecycle runs here, inside a disposable child, and a native
abort only ever kills this process, never the server."""

from __future__ import annotations

import threading
from typing import Any, Callable, Optional

from localm.inference.backends.base import PerThread

from . import _loader, _vulkan_copy
from ._budget_drop import BudgetDropTracker
from ._sizing import VramSizingMixin


def _diffusion_default_reply_tokens() -> int:
    """The reply length a diffusion model uses when none is configured."""
    from ._diffusion import DEFAULT_MAX_TOKENS
    return DEFAULT_MAX_TOKENS


HIP_RESOURCE_CACHE_ENV = "GPU_RESOURCE_CACHE_SIZE"


def set_hip_runtime_env() -> bool:
    """On Windows, when the resolved llama.cpp runtime ships the HIP backend and
    no llama.cpp runtime is loaded in this process yet, set
    ``GPU_RESOURCE_CACHE_SIZE`` to "0" in this process's environment: the HIP
    runtime then returns freed device memory to Windows at once instead of
    keeping freed blocks for later allocations. A value already in the
    environment is kept. Returns True when it set the variable. Must run before
    the runtime loads; never raises."""
    import os
    import sys
    if sys.platform != "win32" or HIP_RESOURCE_CACHE_ENV in os.environ:
        return False
    try:
        if _loader._loaded_lib is not None:
            return False
        d = _loader.runtime_binary_dir()
        if d is None or not any("hip" in p.name.lower() for p in d.glob(_loader._ggml_glob())):
            return False
    except Exception as exc:
        from localm.debuglog import logger as _dbg
        _dbg.debug("gguf worker: HIP runtime check failed (%s)", type(exc).__name__)
        return False
    os.environ[HIP_RESOURCE_CACHE_ENV] = "0"
    from localm.debuglog import logger as _dbg
    _dbg.debug("gguf worker: %s=0 set for the HIP runtime", HIP_RESOURCE_CACHE_ENV)
    return True


class GgufWorker(VramSizingMixin):
    """The real, native-call-owning half of the GGUF backend.

    Constructed with the load parameters already FULLY RESOLVED by the parent
    (``GgufBackend``) - ``n_gpu_layers``/``n_ctx_max`` are concrete ints, not
    "auto"/None sentinels - so preflight sizing (parent) and the actual load
    (here) can never disagree, and this class never needs to re-derive them
    or touch ``torch``/the VRAM-probe daemon during load itself (only
    ``_check_context_fit``, inherited from ``VramSizingMixin``, calls
    ``_free_vram_bytes()`` - and only later, mid-generation, when the
    context genuinely needs to grow).
    """

    # Set by the runner: a threading.Event that asks the current generation
    # to stop. Polled between denoising steps of a diffusion model.
    stream_cancel: Optional[threading.Event] = None
    # Shared GPU memory of this process when the budget watch started (_vram_pushed_out).
    _shared_at_load: Optional[int] = None
    _shared_by_adapter_at_load: Optional[dict] = None
    # Why the last chat_stream ended, and whether it took the grammar-fault
    # retry-without-grammar path (reported in the "done" envelope; the parent
    # owns the persistent latch). With parallel slots, the one that last ran on
    # the calling thread.
    last_finish_reason = PerThread("stop", when=lambda w: w.parallel_slots > 1)
    grammar_unsupported_this_call = PerThread(False, when=lambda w: w.parallel_slots > 1)

    def __init__(
        self,
        model_path: str,
        mmproj_path: Optional[str],
        n_ctx: int,
        n_gpu_layers: int,
        n_ctx_max: Optional[int],
        n_ctx_grow: int,
        cancel_event=None,
        vram_overhead_bytes: Optional[int] = None,
        gpu_split_ratios: Optional[list] = None,
        n_cpu_moe: int = 0,
        mtp_enabled: bool = False,
        main_gpu: Optional[int] = None,
        gpu_devices: Optional[list] = None,
        mtp_draft_tokens: Optional[int] = None,
        spec_source: Optional[str] = None,
        spec_draft_tokens: Optional[int] = None,
        spec_draft_model: Optional[str] = None,
        spec_draft_gpu: bool = True,
        use_mmap: Optional[bool] = None,
        vram_margin: Optional[int] = None,
        vram_idle_cap: Optional[int] = None,
        driver_cards: Optional[list] = None,
        adapters: Optional[list] = None,
        diffusion_steps: Optional[int] = None,
        diffusion_max_tokens: Optional[int] = None,
        n_parallel: int = 1,
        kv_cache_type: Optional[str] = None,
        moe_cache_size: int = 0,
        no_host: bool = False,
        pin_check: bool = False,
        pin_host_bytes: Optional[int] = None,
        ctx_auto: bool = False,
        ctx_vram_window: Optional[int] = None,
        runtime_has_no_gpu: bool = False,
        n_ubatch: int = 0,
        cpu_threads: int = 0,
    ) -> None:
        self.model_path = model_path
        # With ctx_auto, live_context recomputes the context ceiling
        # (live_ctx_ceiling) from ctx_vram_window and the available system RAM.
        self.ctx_auto = bool(ctx_auto)
        self.ctx_vram_window = (int(ctx_vram_window)
                                if isinstance(ctx_vram_window, int) else None)
        # The native runtime ships no GPU backend: every layer's KV cache is in RAM.
        self.runtime_has_no_gpu = bool(runtime_has_no_gpu)
        self.effective_n_ubatch = int(n_ubatch or 0)      # 0 = as large as n_batch
        self.mmproj_path = mmproj_path
        self.adapters = [(str(p), float(s)) for p, s in (adapters or [])]
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.mtp_enabled = mtp_enabled
        self.mtp_draft_tokens = mtp_draft_tokens   # None = LlamaCpp's default
        self.spec_source = spec_source             # None = follow mtp_enabled
        self.spec_draft_tokens = spec_draft_tokens # None = the source's default
        self.spec_draft_model = spec_draft_model   # draft GGUF path for the draft source
        self._draft_gpu = spec_draft_gpu           # where the parent placed the draft model
        # Already resolved by the parent - VramSizingMixin's _check_context_fit
        # reads this in preference to n_gpu_layers, matching GgufBackend's shape.
        self.effective_gpu_layers = n_gpu_layers
        self.n_cpu_moe = n_cpu_moe
        self.n_ctx_max = n_ctx_max
        self.n_ctx_grow = n_ctx_grow
        self.cancel_event = cancel_event
        # Mirrors the parent's already-resolved overhead (GgufBackend passes its
        # own self._VRAM_OVERHEAD_BYTES here - see gguf.py's _load_native), so
        # _check_context_fit's mid-session grow-time VRAM check reasons about the
        # SAME reserved overhead the initial load's layer-sizing used, not the
        # class-level default a config override would otherwise silently miss.
        if vram_overhead_bytes is not None:
            self._VRAM_OVERHEAD_BYTES = vram_overhead_bytes
        # The parent's already-resolved effective split ratios (auto
        # free-VRAM-proportional distribution) - forwarded verbatim to
        # LlamaCpp, never recomputed here: this process must not probe
        # (see discover.resolve_auto_split_ratios).
        self.gpu_split_ratios = gpu_split_ratios
        # The parent's main_gpu_index in llama.cpp's device numbering, or None
        # (LlamaCpp then reads main_gpu_index from the config).
        self.main_gpu = main_gpu
        # The parent's placement over 2+ GPUs ({"slot", "device_id", "units"}
        # per device, in order), or None (gpu_split_ratios/main_gpu apply).
        self.gpu_devices = gpu_devices
        # The parent's mmap decision: True or False forces it, None keeps the
        # build's default.
        self.use_mmap = use_mmap
        self.vram_margin = vram_margin
        # The idle video memory budget the parent read for this GPU while it held
        # none; this process holds the model, so it cannot read it itself.
        from localm.inference.backends.llamacpp._sizing import (set_driver_cards_handoff,
                                                               set_idle_cap_handoff)
        set_idle_cap_handoff(vram_idle_cap)
        set_driver_cards_handoff(driver_cards)
        # Diffusion language models only: steps and reply canvas length, None
        # for LlamaCpp's defaults.
        self.diffusion_steps = diffusion_steps
        self.diffusion_max_tokens = diffusion_max_tokens
        # Parallel slots the parent asked for; LlamaCpp may hold fewer. The
        # recurrent-state VRAM charge counts one copy per slot asked for.
        self.n_parallel = n_parallel
        self.parallel_copies = max(1, int(n_parallel or 1))
        # The parent's KV cache element type, None for llama.cpp's default (f16).
        self.kv_cache_type = kv_cache_type
        self._MOE_CACHE_BYTES = max(0, int(moe_cache_size or 0))
        self.cpu_threads = int(cpu_threads or 0)     # the cpu_threads setting, 0 = automatic
        # True keeps weights held in system RAM out of the GPU backend's pinned
        # host buffer (the gguf_unpin_host_weights setting).
        self.no_host = bool(no_host)
        # True: LlamaCpp decides from the commit charge whether the
        # pin_host_bytes of weights held in system RAM may stay pinned.
        self.pin_check = bool(pin_check)
        self.pin_host_bytes = None if pin_host_bytes is None else int(pin_host_bytes)
        self._llm = None
        self._loaded = False
        self._ram_kv_hint_shown = False

    @property
    def parallel_slots(self) -> int:
        """Replies the loaded model decodes together (1 before a load)."""
        return int(getattr(self._llm, "n_parallel", 1) or 1) if self._llm is not None else 1

    @property
    def chatml_fallback_reason(self) -> Optional[str]:
        """Non-None once this model's own embedded chat template could not be
        used (see llama.py's _apply_model_template). Sticky for the life of
        the loaded model, so unlike grammar_unsupported_this_call this is a
        passthrough to the LlamaCpp instance's own record rather than a
        per-call flag - the underlying template never changes between calls.
        Read by the runner's dispatch loop for the "done" envelope."""
        return self._llm.chat_template_fallback_reason if self._llm is not None else None

    @property
    def mtp_status(self) -> Optional[str]:
        """Why speculation is or is not running, as a short token.

        Live rather than sticky: the child can turn speculation off after the
        load that reported it (a conversation outgrowing the draft context, a
        failed draft decode), so the load response alone goes stale. Read by the
        runner's dispatch loop for the "done" envelope."""
        return getattr(self._llm, "mtp_status", None) if self._llm is not None else None

    @property
    def mtp_active_this_call(self) -> bool:
        """Whether the call that just finished actually speculated.

        A model can speculate on its text turns and never on a turn carrying an
        image, so this is per-call where mtp_status is per-model."""
        return bool(getattr(self._llm, "mtp_active_this_call", False)) if self._llm is not None else False

    @property
    def mtp_call_status(self) -> str:
        """Why the call that just finished stopped speculating partway, or "" when
        it did not. Per-call: the model itself can still speculate on its next
        request."""
        return str(getattr(self._llm, "mtp_call_status", "") or "") if self._llm is not None else ""

    @property
    def mtp_drafted(self) -> int:
        """Draft tokens the call that just finished sent to verification."""
        return int(getattr(self._llm, "mtp_drafted", 0) or 0) if self._llm is not None else 0

    @property
    def mtp_accepted(self) -> int:
        """How many of the last call's draft tokens the target model accepted."""
        return int(getattr(self._llm, "mtp_accepted", 0) or 0) if self._llm is not None else 0

    @property
    def mtp_steps(self) -> int:
        """Verification batches the last call decoded."""
        return int(getattr(self._llm, "mtp_steps", 0) or 0) if self._llm is not None else 0

    @property
    def mtp_paused_steps(self) -> int:
        """Steps the last call ran without drafting because drafting was measured slower."""
        return int(getattr(self._llm, "mtp_paused_steps", 0) or 0) if self._llm is not None else 0

    @property
    def mtp_skipped(self) -> str:
        """Why the last call could not draft at all ("grammar", "image"), or ""."""
        return str(getattr(self._llm, "mtp_skipped", "") or "") if self._llm is not None else ""

    @property
    def live_context(self) -> Optional[dict]:
        """``{"n_ctx": int, "kv_in_vram": bool}`` for the loaded model's live
        context: its size in tokens and whether its KV cache is in VRAM (False
        for a load with no layer on the GPU). None with no model or no live
        context.

        On a load with layers on the GPU it also carries ``kv_per_token``, the
        KV bytes per token the GPU keeps (as ``_check_context_fit`` charges
        them), and, when this process's Windows video memory budget is
        readable (``gpu_usage.process_vram_budget``), ``vram_budget`` and
        ``vram_usage`` in bytes.

        It always carries ``vram_margin`` (:meth:`_vram_margin`) and
        ``evicted``, 0 unless a fall of the Windows video memory budget since
        the last context creation (the budget tracker, read again here, and
        rebased here after a context creation) pushed memory out of VRAM:
        ``evicted`` is then those bytes and ``evicted_by`` is ``"budget_drop"``.
        While such a fall is pending since the last context creation,
        ``budget_dropped`` is True, and while the budget is still that low,
        ``budget_short`` is True (``BudgetDropTracker.dropped`` and ``low``).
        None of these three is set for a fall that came with no growth of
        other processes' VRAM (``BudgetDropTracker.by_other`` False).
        And, when it is a
        positive int, ``ctx_grow``, the step the context grows in. When the model's KV bytes per token are
        known it carries them as ``kv_ram_per_token`` (what a KV cache in
        system RAM takes), and with ``vram_budget`` also ``vram_ctx``: the
        tokens whose KV cache fits that budget less the usage and the margin
        (the live context's own cells counted when its KV cache is in
        VRAM). With ``ctx_auto``, for a model that is neither a diffusion nor
        an encoder-decoder model, it carries ``ctx_ceiling``, the context
        ceiling recomputed now (:meth:`live_ctx_ceiling`), and the live model
        grows up to it, and with a layer on the GPU ``ctx_in_vram``, the part of
        it whose KV cache VRAM holds. For a memory-mapped load it carries
        ``mapped_cpu``, ``lazy``, ``resident`` and ``weights_to_load``
        (:meth:`_mapped_weights`)."""
        llm = self._llm
        if llm is None or not getattr(llm, "_ctx_ptr", None):
            return None
        live: dict = {"n_ctx": int(getattr(llm, "_ctx_capacity", 0) or 0),
                      "kv_in_vram": (self.effective_gpu_layers != 0
                                     and getattr(llm, "_offload_kqv", True) is not False),
                      "vram_margin": self._vram_margin(),
                      "evicted": 0}
        tracker = getattr(self, "_budget_tracker", None)
        if tracker is not None:
            self._observe_budget(settle=False)
            if tracker.by_other is not False:
                if tracker.dropped:
                    live["budget_dropped"] = True
                if tracker.low:
                    live["budget_short"] = True
                if tracker.evicted > 0 and live["evicted"] == 0:
                    live["evicted"] = tracker.evicted
                    live["evicted_by"] = "budget_drop"
        grow = getattr(self, "n_ctx_grow", None)
        if isinstance(grow, int) and grow > 0:
            live["ctx_grow"] = grow
        per_ram = int(getattr(llm, "kv_bytes_per_token", 0) or 0)
        if per_ram > 0:
            live["kv_ram_per_token"] = per_ram
        gpu_layers = (self.effective_gpu_layers if self.effective_gpu_layers is not None
                      else self.n_gpu_layers)
        if gpu_layers:
            try:
                parts = self._ctx_grow_charge(live["n_ctx"] + 1, live["n_ctx"], gpu_layers,
                                              measure=False)
            except Exception as exc:
                from localm.debuglog import logger as _dbg
                _dbg.debug("live context: KV bytes per token unavailable (%s)",
                           type(exc).__name__)
                parts = None
            if parts is not None:
                live["kv_per_token"] = int(parts[1])
            from localm.gpu_usage import process_vram_budget
            budget = process_vram_budget()
            if budget is not None:
                live["vram_budget"], live["vram_usage"] = int(budget[0]), int(budget[1])
                per_vram = live.get("kv_per_token")
                if isinstance(per_vram, int) and per_vram > 0:
                    room = live["vram_budget"] - live["vram_usage"] - live["vram_margin"]
                    own = live["n_ctx"] if live["kv_in_vram"] else 0
                    live["vram_ctx"] = own + max(0, room) // per_vram
        ceiling = self._refresh_ctx_ceiling()
        if ceiling is not None:
            live["ctx_ceiling"] = ceiling
            if self.ctx_vram_now is not None:
                live["ctx_in_vram"] = self.ctx_vram_now
        weights = self._mapped_weights()
        if weights is not None:
            live.update(weights)
        return live

    def _weights_to_bring_in(self) -> int:
        """Bytes of a memory-mapped load's weights computed in system RAM that
        are not resident now and take RAM once a reply reads them: the mapped
        weight bytes llama.cpp placed in system RAM (the load's
        ``weight_placement``) less those read on demand
        (:meth:`_lazy_mapped_bytes`), less this process's file-backed working
        set above its reading before the load
        (``_mapped_pages.file_backed_resident_bytes``), never below 0; all of
        them when the working set cannot be read. 0 for a load that is not
        memory-mapped."""
        weights = self._mapped_weights()
        return weights["weights_to_load"] if weights is not None else 0

    # The loaded model's lazy_mapped_bytes, read once per load; None before.
    _lazy_bytes_of_load: Optional[int] = None

    def _mapped_weights(self) -> Optional[dict]:
        """For a memory-mapped load, ``{"mapped_cpu": bytes, "lazy": bytes,
        "resident": bytes or None, "other_files": bytes, "baseline": bytes,
        "weights_to_load": bytes}``: the mapped weight bytes placed in system
        RAM, those read on demand, this process's file-backed working set less
        its reading once the backend was initialised before the weights
        (``LlamaCpp.resident_before_weights``, else the reading before the
        load) and less the pages of the draft model's and the projector's files
        (:func:`resident_bytes_of`, 0 when they cannot be read; a file with the
        model's own name is not left out) (None when the working set cannot be
        read), those two figures, and what :meth:`_weights_to_bring_in` charges.
        None for a load that is not memory-mapped. Logged at DEBUG."""
        llm = self._llm
        if llm is None or getattr(llm, "mmap_mapped", None) is not True:
            return None
        placement = getattr(llm, "weight_placement", None) or []
        mib = 1024 ** 2
        mapped = sum(int(p.get("mib", 0) * mib) for p in placement
                     if p.get("is_ram") and str(p.get("backend", "")).startswith("CPU_Mapped"))
        lazy = self._lazy_bytes_of_load
        if lazy is None:
            lazy = self._lazy_bytes_of_load = int(self._lazy_mapped_bytes())
        charged = max(0, mapped - lazy)
        from ._mapped_pages import file_backed_resident_bytes, model_file_names, resident_bytes_of
        baseline = getattr(llm, "resident_before_weights", None)
        if not isinstance(baseline, int):
            baseline = int(getattr(self, "_resident_before_load", 0) or 0)
        own = model_file_names(self.model_path)
        others: set = set()
        for path in (getattr(self, "spec_draft_model", None), getattr(self, "mmproj_path", None)):
            if path:
                others |= model_file_names(str(path)) - own
        other_files = (resident_bytes_of(others) or 0) if others else 0
        resident = file_backed_resident_bytes()
        if resident is not None:
            resident = max(0, resident - baseline - other_files)
            charged = max(0, charged - resident)
        from localm.debuglog import logger as _dbg
        _dbg.debug("mapped weights: %d mapped in RAM, %d read on demand, %s resident "
                   "(baseline %d, other files %d), %d still to load", mapped, lazy,
                   resident, baseline, other_files, charged)
        return {"mapped_cpu": mapped, "lazy": lazy, "resident": resident,
                "other_files": other_files, "baseline": baseline,
                "weights_to_load": charged}

    def _report_released_pages(self) -> None:
        """Log at INFO the bytes of memory-mapped model views whose pages the
        load released from the working set as its tensors uploaded to a GPU
        (``LlamaCpp.load_releaser``); nothing when it released none."""
        releaser = getattr(self._llm, "load_releaser", None)
        released = getattr(releaser, "released", 0) if releaser is not None else 0
        if released:
            from localm.debuglog import logger as _dbg
            _dbg.info("gguf load: released the working-set pages of %d MiB of "
                      "memory-mapped model views as the weights uploaded",
                      released // (1024 ** 2))

    def _refresh_ctx_ceiling(self) -> Optional[int]:
        """Recompute the live model's context ceiling for its live context now
        (:meth:`live_ctx_ceiling`) and let the model grow up to it
        (``_n_ctx_max``), recording on the model whether memory sets it
        (``_ctx_ceiling_by_memory``: the ceiling is below the model's trained
        window, or that window is unknown; False with no ceiling). Returns it,
        or None when there is none: no model, no
        ``ctx_auto``, an encoder-decoder or diffusion model (no KV cache to
        size), RAM unreadable, or a failure (logged at WARNING)."""
        llm = self._llm
        if llm is None or getattr(llm, "is_encoder_decoder", False):
            return None
        n_ctx = int(getattr(llm, "_ctx_capacity", 0) or 0) if getattr(llm, "_ctx_ptr", None) else 0
        try:
            ceiling = self.live_ctx_ceiling(
                n_ctx, getattr(llm, "_offload_kqv", True) is not False)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.warning("live context: the context ceiling was not recomputed (%s)",
                         type(exc).__name__)
            return None
        if ceiling is not None:
            llm._n_ctx_max = ceiling
            trained = self._trained_ctx()
            llm._ctx_ceiling_by_memory = not trained or ceiling < int(trained)
        else:
            llm._ctx_ceiling_by_memory = False
        return ceiling

    @property
    def spec_report(self) -> Optional[dict]:
        """The loaded model's speculation report (LlamaCpp.speculation_report):
        its draft source, status and the last call's figures. None with no model."""
        if self._llm is None:
            return None
        report = getattr(self._llm, "speculation_report", None)
        return report() if callable(report) else None

    @property
    def draft_model_on_gpu(self) -> bool:
        """Whether a draft model is on the GPU for the context-growth charge:
        the parent's placement, and once the model is loaded, only while its
        draft source still holds a loaded draft model."""
        if not self._draft_gpu:
            return False
        source = getattr(self._llm, "_source", None) if self._llm is not None else None
        return source is None or bool(getattr(source, "loaded", True))

    def load(self, metadata_only: bool = False) -> dict:
        """Construct the real native model. Returns a metadata dict on success:
        ``{"n_layers", "kv_bytes_per_token", "supports_images", "supports_audio",
        "weight_placement", "moe_skip_reason", "mmap", "adapters",
        "encoder_decoder", "encoder_input_limit", "diffusion"}``. ``adapters``
        lists the ``{"path", "scale"}`` of each LoRA adapter applied to the
        context. ``encoder_decoder`` is True for a model that encodes its
        prompt before decoding (T5), and ``encoder_input_limit`` is then the
        most prompt tokens one request may carry (0 otherwise).
        ``weight_placement`` is llama.cpp's own per-backend load report (VRAM vs
        system RAM), the only ground truth for whether ``n_cpu_moe`` actually
        moved anything - this worker is the only process that can see it, since
        the native call that produces it runs here. ``[]`` means "not reported"
        (verbose mode, or a parse miss), never "0 bytes everywhere".
        ``moe_skip_reason`` is a key into ``llama.MOE_SKIP_MESSAGES`` (or None)
        naming why ``n_cpu_moe`` did not apply - carried out here rather than
        printed by ``_apply_cpu_moe`` itself, because THIS process is the
        isolated child and only the parent (GgufBackend) may render a
        user-facing message. ``mmap`` is whether the load memory-mapped the
        model file, read from the native load log (None when not reported).
        ``diffusion`` is True for a diffusion language model, and then
        ``diffusion_capacity`` is the most tokens (prompt plus reply) one
        generation can hold and ``diffusion_reply_tokens`` the reply length it
        is configured for. ``parallel_slots`` is how many replies the model
        decodes together, and ``parallel_note`` why that is fewer than
        requested ("" when it is not). ``samplers`` lists the optional sampler
        families the runtime can run (``LlamaCpp.sampler_families``).

        Raises :class:`~localm.inference.backends.base.ModelLoadCancelled` if
        ``cancel_event`` was set during the load (native progress-callback
        abort), or any other exception on a genuine load failure. A native
        ABORT is not, and must not be, caught here - it kills this whole
        process, which is the isolation this class exists inside; the parent
        detects the dead child and reports it (see ``_runner.py``)."""
        from localm.inference.backends.llamacpp._loader import load_lib
        from localm.inference.backends.llamacpp.llama import _capture_stdio
        from localm.debuglog import suppress_console_mirror

        # load_lib() (native CDLL open + ggml backend registration) can print
        # a native banner with no capture scope of its own - the only one
        # that exists opens inside LlamaCpp.__init__ below, strictly AFTER
        # load_lib() has already run. Left unredirected it lands mid-line in
        # whatever this process's inherited console is currently rendering -
        # the parent's live Rich load spinner - corrupting it. Paired with
        # suppress_console_mirror(): load_lib()'s logger.warning calls (e.g.
        # "no ggml compute backends registered") go through Python's logging
        # module, not fd 1/2, and the debug-mode console mirror is immune to an
        # fd redirect (see suppress_console_mirror's docstring).
        with suppress_console_mirror(), _capture_stdio() as captured:
            set_hip_runtime_env()
            try:
                load_lib()   # ensure DLLs are loaded before importing the class
            except Exception as e:
                # A genuine failure's native cause (e.g. the OS loader's own
                # dlopen error text) may be sitting in the very output just
                # suppressed - never let the capture swallow it. Append it to
                # load_lib()'s own already-actionable message rather than
                # raising a fresh exception, so this stays the same type
                # callers already handle.
                detail = captured.tail()
                if detail:
                    extra = f"\n\nCaptured native output during load:\n{detail}"
                    e.args = ((f"{e.args[0]}{extra}",) + tuple(e.args[1:])
                              if e.args else (extra,))
                raise

        from localm import cpu_threads
        from localm.inference.backends.llamacpp import LlamaCpp

        cpu_threads.configure(self.cpu_threads)
        optional: dict[str, Any] = {
            name: value for name, value in (
                ("mtp_draft_tokens", self.mtp_draft_tokens),
                ("spec_source", self.spec_source),
                ("spec_draft_tokens", self.spec_draft_tokens),
                ("spec_draft_model", self.spec_draft_model),
                ("diffusion_steps", self.diffusion_steps),
                ("diffusion_max_tokens", self.diffusion_max_tokens),
                ("kv_cache_type", self.kv_cache_type),
            ) if value is not None}
        if self.n_parallel and self.n_parallel > 1:
            optional["n_parallel"] = self.n_parallel
        if self._MOE_CACHE_BYTES > 0:
            optional["moe_cache_size"] = self._MOE_CACHE_BYTES
        if self.effective_n_ubatch:
            optional["n_ubatch"] = self.effective_n_ubatch
        if self.no_host:
            optional["no_host"] = True
        if self.pin_check:
            optional["pin_check"] = True
            optional["pin_host_bytes"] = self.pin_host_bytes
        if metadata_only:
            optional["metadata_only"] = True
        from ._mapped_pages import file_backed_resident_bytes
        self._resident_before_load = file_backed_resident_bytes() or 0
        self._lazy_bytes_of_load = None
        self._llm = LlamaCpp(
            model_path=self.model_path,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.effective_gpu_layers,
            n_ctx_max=self.n_ctx_max,
            n_ctx_grow=self.n_ctx_grow,
            mmproj_path=self.mmproj_path,        # C1: in-process vision via mtmd
            cancel_event=self.cancel_event,       # abort mid-load if superseded
            vram_check=self._check_context_fit,   # guard context GROWTH too
            ram_check=self.ram_holds_context,
            gpu_split_ratios=self.gpu_split_ratios,
            main_gpu=self.main_gpu,
            gpu_devices=self.gpu_devices,
            n_cpu_moe=self.n_cpu_moe,
            mtp_enabled=self.mtp_enabled,
            use_mmap=self.use_mmap,
            verbose=False,
            adapters=self.adapters or None,
            spec_draft_gpu=self._draft_gpu,
            **optional,
        )
        self._llm.runtime_has_no_gpu = self.runtime_has_no_gpu
        self._loaded = True
        if metadata_only:
            return {}
        self._report_released_pages()
        self._llm.engine_copies = self._engine_copy_per_token() > 0
        self._llm.copying_batch = _vulkan_copy.copying_batch(
            self.parallel_slots, self.kv_cache_type, bool((self._largest_kv_layer or (0, False))[1]))
        self._start_budget_watch()
        self._measure_two_compute_sizes()
        meta = {
            "n_layers": getattr(self._llm, "n_layers", None),
            "kv_bytes_per_token": getattr(self._llm, "kv_bytes_per_token", 0),
            "supports_images": bool(self._llm.supports_images),
            "supports_audio": bool(getattr(self._llm, "supports_audio", False)),
            "supports_mtp": bool(getattr(self._llm, "supports_mtp", False)),
            "weight_placement": getattr(self._llm, "weight_placement", []),
            "moe_skip_reason": getattr(self._llm, "moe_skip_reason", None),
            "mmap": getattr(self._llm, "mmap_mapped", None),
            "adapters": [dict(a) for a in getattr(self._llm, "applied_adapters", ())],
            "encoder_decoder": bool(getattr(self._llm, "is_encoder_decoder", False)),
            "encoder_input_limit": int(getattr(self._llm, "encoder_input_limit", 0) or 0),
            "diffusion": bool(getattr(self._llm, "is_diffusion", False)),
            "parallel_slots": self.parallel_slots,
            "parallel_note": str(getattr(self._llm, "parallel_note", "") or ""),
            "speculation": self.spec_report,
            "context": self.live_context,
            "samplers": list(getattr(self._llm, "sampler_families", ())),
        }
        if meta["diffusion"]:
            meta["diffusion_capacity"] = int(getattr(self._llm, "_diffusion_capacity", 0) or 0)
            meta["diffusion_reply_tokens"] = int(
                getattr(self._llm, "_diffusion_max_tokens", None)
                or _diffusion_default_reply_tokens())
        return meta

    def _measure_two_compute_sizes(self) -> None:
        """For a load with layers on the GPU and an automatic context window,
        measure the compute buffer of the live context and of one growth step
        above it (``LlamaCpp.measure_compute_buffer``), and their memory
        breakdowns (``LlamaCpp.measure_breakdown``), so a request's ceiling
        has estimates (``LlamaCpp.compute_buffer_estimate``,
        ``LlamaCpp.context_bytes_estimate``) without creating a measuring
        context. Never raises; a failure is logged at DEBUG."""
        llm = self._llm
        measure = getattr(llm, "measure_compute_buffer", None)
        if (not callable(measure) or not self.effective_gpu_layers
                or not getattr(self, "ctx_auto", False)):
            return
        live = int(getattr(llm, "_ctx_capacity", 0) or 0)
        step = int(getattr(self, "n_ctx_grow", 0) or 0) or 4096
        try:
            for n_ctx in (live, live + step):
                if n_ctx > 0:
                    measure(n_ctx)
                    breakdown = getattr(llm, "measure_breakdown", None)
                    if callable(breakdown):
                        breakdown(n_ctx)
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf worker: compute buffer sizes not measured at load (%s)",
                       type(exc).__name__)

    def _start_budget_watch(self) -> None:
        """On Windows, for a load with layers on the GPU: track whether
        another program's video memory use pushes the model out of VRAM
        (``_budget_drop.BudgetDropTracker``, rebased at each context creation)
        and watch the budget for changes (``gpu_usage.BudgetWatch``, which
        calls :meth:`_observe_budget`). A watch that cannot start is logged
        at DEBUG; the tracker is then still checked by :attr:`live_context`."""
        import sys
        if sys.platform != "win32" or not self.effective_gpu_layers or self._llm is None:
            return
        from localm.gpu_usage import BudgetWatch
        from localm.inference.backends.llamacpp.llama import LlamaCpp
        self._budget_tracker = BudgetDropTracker(LlamaCpp._KV_SPILL_BYTES)
        self._budget_ctx = None
        self._shared_at_load = self._shared_gpu_bytes(settle=True)
        if self._shared_at_load is not None:
            self._llm._born_outside_at_baseline = getattr(self._llm, "_born_outside", 0)
        self._shared_by_adapter_at_load = self._shared_gpu_by_adapter()
        self._observe_budget()
        watch = BudgetWatch(self._observe_budget)
        if watch.start():
            self._budget_watch = watch
        else:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf worker: no video memory budget notifications; the budget is "
                       "checked at each request instead")

    # Seconds after which a request starts a fresh settled reading in the background.
    _READING_TTL_S = 1.0

    def _video_memory_now(self, settle: bool = False) -> tuple:
        """``(paged, others)``: this process's video memory in shared system
        memory (``llama._paged_gpu_bytes``, a ``PagedVram`` or None) and the
        VRAM every other process holds (``llama._other_processes_vram``, bytes
        or None).

        With *settle*, both are read settled now (the larger reading taken
        when they do not settle) and kept with the live context and the time.
        Without, it never waits: it answers the kept reading, starting a
        settled one in the background (:meth:`_settle_in_background`) when the
        kept one is older than ``_READING_TTL_S`` or from another live
        context, and with nothing kept one plain reading of each. Never
        raises."""
        import time
        ctx = getattr(self._llm, "_ctx_ptr", None) if self._llm is not None else None
        kept = getattr(self, "_video_memory_kept", None)
        now = time.monotonic()
        if not settle:
            if kept is None or kept[0] != ctx or now - kept[1] >= self._READING_TTL_S:
                self._settle_in_background()
                kept = getattr(self, "_video_memory_kept", None)
            if kept is not None:
                return kept[2]
        try:
            from localm.gpu_usage import other_processes_vram, process_paged_vram
            from localm.inference.backends.llamacpp.llama import (
                _other_processes_vram, _paged_gpu_bytes)
            if settle:
                got = (_paged_gpu_bytes(max), _other_processes_vram(max))
            else:
                import sys
                got = (process_paged_vram() if sys.platform == "win32" else None,
                       other_processes_vram())
        except Exception as exc:
            from localm.debuglog import logger as _dbg
            _dbg.debug("gguf worker: video memory reading failed (%s)", type(exc).__name__)
            got = (None, None)
        if settle:
            self._video_memory_kept = (ctx, now, got)
        return got

    def _settle_in_background(self) -> None:
        """Start :meth:`_observe_budget` with a settled reading on a daemon
        thread, unless one is running. Never raises."""
        import threading
        lock = getattr(self, "_settle_lock", None)
        if lock is None:
            lock = self._settle_lock = threading.Lock()
        if not lock.acquire(blocking=False):
            return

        def _run():
            try:
                self._observe_budget(settle=True)
            except Exception as exc:
                from localm.debuglog import logger as _dbg
                _dbg.debug("gguf worker: background video memory reading failed (%s)",
                           type(exc).__name__)
            finally:
                lock.release()
        try:
            threading.Thread(target=_run, name="video-memory-reading", daemon=True).start()
        except Exception:
            lock.release()

    def _shared_gpu_bytes(self, settle: bool = False) -> Optional[int]:
        """This process's video memory in shared system memory
        (:meth:`_video_memory_now`, read settled with *settle*), or None when
        it cannot be read. Never raises."""
        paged = self._video_memory_now(settle)[0]
        return int(paged.paged) if paged is not None and paged.paged is not None else None

    def _shared_gpu_by_adapter(self, settle: bool = False) -> Optional[dict]:
        """``{adapter LUID: bytes}`` of :meth:`_shared_gpu_bytes`, or None when
        it cannot be read. Never raises."""
        paged = self._video_memory_now(settle)[0]
        got = getattr(paged, "by_adapter", None)
        return dict(got) if isinstance(got, dict) else None

    def _vram_pushed_out_by_adapter(self, settle: bool = False) -> dict:
        """``{adapter LUID: bytes}`` of this process's shared GPU memory on each
        adapter above its reading when the budget watch started after the load;
        {} when either reading is unmeasurable. Never raises."""
        base = self._shared_by_adapter_at_load
        if base is None:
            return {}
        now = self._shared_gpu_by_adapter(settle)
        if now is None:
            return {}
        return {luid: max(0, int(v) - int(base.get(luid, 0))) for luid, v in now.items()}

    def _vram_pushed_out(self, settle: bool = False) -> int:
        """Bytes of this model's video memory Windows holds in shared system
        memory now instead of VRAM: this process's shared GPU memory
        (:meth:`_shared_gpu_bytes`, read settled with *settle*) above its
        reading when the budget watch started after the load
        (``_shared_at_load``). 0 off Windows, for a load with no layer on the
        GPU, or when either reading is unmeasurable. Never raises."""
        base = getattr(self, "_shared_at_load", None)
        if base is None:
            return 0
        now = self._shared_gpu_bytes(settle)
        return max(0, now - base) if now is not None else 0

    def _observe_budget(self, settle: bool = True) -> None:
        """Read the video memory budget and this process's video memory in
        shared system memory (``llama._paged_gpu_bytes``, without pinned host
        memory; None when it cannot be measured) into the budget tracker: as
        its new base when the live context changed since the last reading,
        else as a later reading. Logs at INFO when a budget drop pushed memory
        out of VRAM. With *settle* False (a request's path) it never waits:
        it uses the kept reading when that is for the live context, else it
        starts a settled reading in the background and leaves the tracker as
        it is (:meth:`_video_memory_now`). Never raises."""
        tracker = getattr(self, "_budget_tracker", None)
        llm = self._llm
        if tracker is None or llm is None:
            return
        if not settle:
            kept = getattr(self, "_video_memory_kept", None)
            if kept is None or kept[0] != getattr(llm, "_ctx_ptr", None):
                self._settle_in_background()
                return
        from localm.debuglog import logger as _dbg
        try:
            from localm.gpu_usage import process_vram_budget
            reading = process_vram_budget()
        except Exception as exc:
            _dbg.debug("gguf worker: video memory reading failed (%s)", type(exc).__name__)
            return
        paged, others = self._video_memory_now(settle)
        shared = paged.paged if paged is not None else None
        ctx = getattr(llm, "_ctx_ptr", None)
        if ctx != getattr(self, "_budget_ctx", None):
            self._budget_ctx = ctx
            tracker.rebase(reading, shared, others)
            return
        before = tracker.base_budget
        had = tracker.evicted
        grew = tracker.observe(reading, shared, others)
        if grew and not had:
            by_other = tracker.by_other
            fell = ("this process's Windows video memory budget fell from %.2f GB to %.2f GB"
                    % ((before or 0) / 1024 ** 3, (tracker.budget or 0) / 1024 ** 3))
            if by_other:
                _dbg.info("gguf worker: another program took video memory: %s and %d MiB "
                          "of the model moved to system RAM; replies run slower while it "
                          "is there", fell, tracker.evicted // 1024 ** 2)
            elif by_other is None:
                _dbg.info("gguf worker: %s and %d MiB of the model moved to system RAM; "
                          "whether another program's video memory use grew could not be "
                          "read; replies run slower while it is there", fell,
                          tracker.evicted // 1024 ** 2)
            else:
                _dbg.info("gguf worker: %s and %d MiB of the model moved to system RAM "
                          "while no other program's video memory use grew: this model "
                          "uses more video memory than Windows gives it", fell,
                          tracker.evicted // 1024 ** 2)

    def measure_breakdowns(self, n_ctxs: list, keep: bool = False) -> dict:
        """Load this worker's model without allocating its weights and read the
        memory a context of each of *n_ctxs* cells would hold
        (``LlamaCpp.measure_breakdown``). ``{"read": {n_ctx: {buffer type:
        [model, context, compute]}}, "why": ""}``; ``read`` holds the contexts
        that were read and ``why`` the first reason one was not. Loads the model
        handle unless one is already loaded (*keep* of an earlier call) and frees
        it before it returns unless *keep* is True. A load failure raises as
        :meth:`load` does."""
        if self._llm is None:
            self.load(metadata_only=True)
        llm: Any = self._llm
        read: dict = {}
        why = ""
        try:
            for n_ctx in n_ctxs:
                result = llm.measure_breakdown(int(n_ctx))
                if result.figures is None:
                    why = why or result.why
                    continue
                read[int(n_ctx)] = {name: list(f) for name, f in result.figures.items()}
        finally:
            if not keep:
                self.close()
        return {"read": read, "why": why}

    def close(self) -> None:
        watch = getattr(self, "_budget_watch", None)
        self._budget_watch = None
        if watch is not None:
            watch.stop()
        self._budget_tracker = None
        self._shared_at_load = None
        self._shared_by_adapter_at_load = None
        if self._llm is not None and hasattr(self._llm, "close"):
            try:
                self._llm.close()
            except Exception as e:
                # Surface the failed native close: leftover VRAM/context here can
                # make a later load fail mysteriously, so log a correlatable line
                # rather than swallowing it. Teardown is best-effort, so we still
                # drop the instance below instead of escalating to a hard failure.
                from localm.debuglog import logger as _dbg
                _dbg.debug("llama close() failed (%s); context may not be fully freed",
                           type(e).__name__)
        self._llm = None
        self._loaded = False

    # ------------------------------------------------------------------ #
    #  Tokenisation / grammar                                              #
    # ------------------------------------------------------------------ #

    def count_tokens(self, text: str) -> int:
        return len(self._llm.tokenize(text, add_bos=False))

    def count_messages_tokens(self, messages: list[dict]) -> int:
        """Exact token count of the structured messages formatted with the
        model's embedded chat template, or, for an encoder-decoder model, of
        its encoder input (``LlamaCpp.encoder_tokens``). Raises on failure: the
        parent's RPC wrapper is what falls back to the chars/4 heuristic, at
        the process boundary rather than around the native call directly."""
        llm = self._llm
        if llm is not None and getattr(llm, "is_encoder_decoder", False):
            return len(llm.encoder_tokens(messages))
        from .llama import _apply_model_template, _untrusted_prompt_ranges
        text_messages = []
        for m in messages:
            content = m.get("content")
            if isinstance(content, list):
                text = " ".join(
                    p.get("text", "") for p in content
                    if isinstance(p, dict) and p.get("type") == "text"
                )
            else:
                text = content or ""
            text_messages.append({"role": m.get("role", "user"), "content": text})
        # Fallback status not propagated from here - this is a token-count-only
        # call, not a generation request; the real chat_stream() call below
        # will report the same model's fallback if a generation is ever made.
        prompt, _fallback_reason = _apply_model_template(self._llm._model_ptr, text_messages)
        bos_markers = ("<bos>", "<s>", "﻿")
        add_bos = not any(prompt.startswith(m) for m in bos_markers)
        if llm is None or llm._model_ptr is None:
            raise RuntimeError("no model is loaded")
        untrusted_ranges = _untrusted_prompt_ranges(
            llm._model_ptr, text_messages, prompt, _fallback_reason)
        if untrusted_ranges:
            return len(llm.tokenize(
                prompt, add_bos=add_bos, untrusted_ranges=untrusted_ranges))
        return len(llm.tokenize(prompt, add_bos=add_bos))

    def check_grammar(self, grammar: str) -> None:
        """Raises InvalidGrammarError for a malformed GBNF string - see
        LlamaCpp.check_grammar. No-op for an empty grammar."""
        if grammar:
            self._llm.check_grammar(grammar)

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
        logprob_sink: Optional[list] = None,
        cache_prompt: bool = True,
        raw_prompt: Optional[str] = None,
        samplers: Optional[dict] = None,
    ):
        """Yield text tokens one at a time. *raw_prompt* and *samplers* are passed
        on to ``LlamaCpp.create_chat_completion`` when set. With *logprobs* and *logprob_sink*,
        each generated token's record is appended to *logprob_sink* before its
        text is yielded (see ``LlamaCpp.create_chat_completion``); a retry
        without the grammar empties it first. The caller (the runner's dispatch
        loop) already filtered out an image the model cannot see and already
        nulled ``grammar`` if the parent's persistent latch says this model
        does not support it - this method only handles a fault seen for the
        FIRST time on this exact call.

        On a grammar-sampler fault (a genuinely recoverable native OSError,
        not a process abort) where nothing has been yielded yet, retries once
        unconstrained and sets ``grammar_unsupported_this_call`` so the caller
        can report it upward. Any OTHER fault is NOT caught here: it
        propagates out of this generator, uncaught, all the way out of the
        runner's dispatch loop - allowed to crash this process
        (see the module docstring / ``_runner.py``: a native fault leaves the
        loaded model in an unknown state, so continuing to serve from a
        possibly-corrupted context is the wrong call; the parent detects the
        dead child exactly as it would a hard native abort, and reports the
        same "native inference fault, reload on next request" contract).

        With ``ctx_auto``, the context ceiling is recomputed first
        (:meth:`_refresh_ctx_ceiling`)."""
        self._refresh_ctx_ceiling()

        def _make_kwargs(g: Optional[str]) -> dict:
            kw: dict = dict(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repeat_penalty=repeat_penalty,
                grammar=g,
                grammar_lazy=grammar_lazy,
                grammar_triggers=grammar_triggers,
                stream=True,
                on_status=on_status,
            )
            if seed is not None:
                kw["seed"] = seed
            if thinking is not None:
                kw["thinking"] = thinking
            for key, value in (("min_p", min_p), ("presence_penalty", presence_penalty),
                               ("frequency_penalty", frequency_penalty)):
                if value is not None:
                    kw[key] = value
            if self.stream_cancel is not None:
                kw["should_stop"] = self.stream_cancel.is_set
            if logprobs is not None:
                kw["logprobs"] = logprobs
                kw["logprob_sink"] = logprob_sink
            if not cache_prompt:
                kw["cache_prompt"] = False
            if raw_prompt is not None:
                kw["raw_prompt"] = raw_prompt
            if samplers:
                kw["samplers"] = samplers
            return kw

        def _stream(g: Optional[str]):
            for chunk in self._llm.create_chat_completion(**_make_kwargs(g)):
                choice = chunk["choices"][0]
                if choice.get("finish_reason"):
                    # "length" = the max_tokens budget ran out mid-reply
                    self.last_finish_reason = choice["finish_reason"]
                token = choice.get("delta", {}).get("content", "")
                if token:
                    yield token

        self.last_finish_reason = "stop"
        self.grammar_unsupported_this_call = False
        yielded = False
        try:
            for token in _stream(grammar):
                yielded = True
                yield token
        except OSError as e:
            # A grammar sampler fault on a build that does not implement it: the
            # model decode context is unharmed (only the sampler threw), so if
            # nothing was emitted yet, remember it and retry once WITHOUT the
            # grammar instead of failing the request.
            if grammar and not yielded:
                self.grammar_unsupported_this_call = True
                from localm.debuglog import logger as _dbg
                _dbg.warning("native grammar sampler faulted (%s); "
                             "degrading to unconstrained generation", e)
                self.last_finish_reason = "stop"
                if logprob_sink is not None:
                    logprob_sink.clear()
                yield from _stream(None)
                return
            # Any other native fault (access violation etc.): do not soften it,
            # let this process die - see the docstring above.
            raise
