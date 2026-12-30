# SPDX-License-Identifier: AGPL-3.0-or-later
"""The video memory a load needs, read from the runtime instead of estimated.

The probe daemon loads a handle of the model without allocating anything and
creates the context a load would create; ``llama_get_memory_breakdown`` then
names, per buffer type, the bytes of weights, KV cache and recurrent state, and
compute buffers (:mod:`._breakdown`). :func:`read` returns those figures for one
load shape (layers on the GPU, experts kept in system RAM, context cells) and
keeps them per model file, runtime and settings, so the same question is asked
of the runtime once, also across restarts: they are kept in
``runtime_breakdowns.json`` of the data folder. :func:`cached` answers from what is kept and never
measures. :func:`fit_layers` finds the most layers whose measured figures fit a
free-memory figure with at most :data:`MAX_PROBES` reads.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, Union

# Reads :func:`fit_layers` makes before it settles.
MAX_PROBES = 4

_LOCK = threading.Lock()
_KEPT: dict = {}
_FAILED: dict = {}      # key -> (monotonic time, reason)
# True once the figures of earlier runs were read from the data folder.
_disk_read = False
_FILE = "runtime_breakdowns.json"
# Figures kept on disk; the oldest are dropped first.
MAX_KEPT = 512
FAILURE_KEPT_SECONDS = 60.0

# Video memory the GPU runtime itself holds beside the buffers of a load: its
# device context and the kernels it loads. Charged once per load.
RUNTIME_CONTEXT_BYTES = 300 * 1024 ** 2
# The same with the CUDA runtime where no opened card was measured yet.
CUDA_CONTEXT_BYTES = 450 * 1024 ** 2
# Added to what an opened card was measured to take.
OPENED_CARD_SLACK_BYTES = 32 * 1024 ** 2
# What each opened card took (:func:`note_opened_card`), the last three measurements per runtime.
_OPENED: dict = {}
_OPENED_KEY = "opened:"

# Why nothing is measured while another thread loads a model.
LOAD_RUNS = "a model is being loaded"

# Reads that went to the probe daemon since the process started: how many and
# the seconds they took.
STATS = {"reads": 0, "seconds": 0.0}


class Measured(NamedTuple):
    """Bytes a load holds in video memory (``model``, ``context``: KV cache and
    recurrent state, ``compute``) and in host buffers (``host``)."""
    model: int
    context: int
    compute: int
    host: int

    @property
    def device(self) -> int:
        """Video memory bytes: weights, context and compute buffers."""
        return self.model + self.context + self.compute


def is_host_buffer(name: str) -> bool:
    """True for a buffer type that lives in system RAM: the CPU's own and a
    GPU backend's pinned host buffer (``*_Host``)."""
    return name.startswith("CPU") or name.endswith("_Host") or name.endswith("_host")


def device_figures(figures: dict) -> Measured:
    """The :class:`Measured` bytes of a breakdown read ``{buffer type: [model,
    context, compute]}``, split into video memory and host buffers."""
    model = context = compute = host = 0
    for name, (m, c, k) in figures.items():
        if is_host_buffer(name):
            host += m + c + k
        else:
            model, context, compute = model + m, context + c, compute + k
    return Measured(model, context, compute, host)


def _identity(path: str) -> Optional[tuple]:
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return (str(path), stat.st_size, stat.st_mtime_ns)


def _key(params: dict, n_ctx: int) -> Optional[str]:
    """The identity of one load shape: the model file (path, size, modification
    time), the runtime build, every setting but the context size and layer
    counts, those and *n_ctx*, as a digest."""
    from . import _loader
    identity = _identity(params.get("model_path", ""))
    if identity is None:
        return None
    shape = {k: v for k, v in params.items()
             if k not in ("n_ctx", "n_ctx_max", "n_ctx_grow", "n_gpu_layers", "n_cpu_moe")}
    whole = [identity, _loader.runtime_identity(), json.dumps(shape, sort_keys=True, default=str),
             int(params.get("n_gpu_layers", 0)), int(params.get("n_cpu_moe", 0) or 0), int(n_ctx)]
    return hashlib.sha256(json.dumps(whole).encode("utf-8")).hexdigest()


def _file() -> Path:
    from localm import config
    return config.HOME_DIR / _FILE


def _read_disk() -> None:
    """Merge the figures of earlier runs into :data:`_KEPT`, once. A file that
    cannot be read is ignored (the figures are read again) and logged at DEBUG.
    Caller holds :data:`_LOCK`."""
    global _disk_read
    if _disk_read:
        return
    _disk_read = True
    path = _file()
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        for key, values in data.items():
            if key.startswith(_OPENED_KEY) and isinstance(values, list):
                _OPENED.setdefault(key, [int(v) for v in values[-3:]])
            elif key not in _KEPT and isinstance(values, list) and len(values) == 4:
                _KEPT[key] = Measured(*[int(v) for v in values])
    except (OSError, ValueError, TypeError, AttributeError, RecursionError) as exc:
        from localm.debuglog import logger
        logger.debug("runtime breakdowns: ignoring unreadable %s (%s)", path.name, exc)


def _write_disk() -> None:
    """Write the most recent :data:`MAX_KEPT` figures to the data folder.
    Best-effort: a failure is logged at DEBUG and the figures are read again
    next time. Caller holds :data:`_LOCK`."""
    path = _file()
    try:
        recent = list(_KEPT.items())[-MAX_KEPT:]
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps({**_OPENED, **{k: list(v) for k, v in recent}}), encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        from localm.debuglog import logger
        logger.debug("runtime breakdowns: not written to %s (%s)", path.name, exc)


def _opened_key() -> str:
    from . import _loader
    return _OPENED_KEY + hashlib.sha256(_loader.runtime_identity().encode("utf-8")).hexdigest()


def note_opened_card(before: dict, after: dict) -> None:
    """Keep what the runtime takes of a card by opening it, from the free bytes of each card
    *before* it opened one and *after* (``discover.driver_free``). Not kept when more than one card
    changed or the difference is none an opened card has: another program moved then."""
    moved = {i: free - after[i] for i, free in before.items() if i in after and abs(free - after[i]) > 16 * 1024 ** 2}
    if len(moved) != 1 or not 64 * 1024 ** 2 <= (took := next(iter(moved.values()))) <= 1024 ** 3:
        return
    with _LOCK:
        _read_disk()
        _OPENED[_opened_key()] = [*_OPENED.get(_opened_key(), []), took][-3:]
        _write_disk()


def opened_card_bytes() -> int:
    """Video memory to keep for the runtime's own opened card: the middle one of its last
    measurements with :data:`OPENED_CARD_SLACK_BYTES`, at least :data:`RUNTIME_CONTEXT_BYTES`; without a
    measurement :data:`CUDA_CONTEXT_BYTES` for a CUDA runtime, else :data:`RUNTIME_CONTEXT_BYTES`."""
    with _LOCK:
        _read_disk()
        found = sorted(_OPENED.get(_opened_key(), []))
    if found:
        return max(RUNTIME_CONTEXT_BYTES, found[(len(found) - 1) // 2] + OPENED_CARD_SLACK_BYTES)
    from . import _loader
    cuda = any("cuda" in n for n in _loader._discover()._native_backend_ggml_names())
    return CUDA_CONTEXT_BYTES if cuda else RUNTIME_CONTEXT_BYTES


def cached(params: dict, n_ctx: int) -> Optional[Measured]:
    """The figures already read for this load shape, or None. Never measures."""
    key = _key(params, n_ctx)
    if key is None:
        return None
    with _LOCK:
        _read_disk()
        return _KEPT.get(key)


def read(params: dict, n_ctx: int, *, fetch: Optional[Callable] = None
         ) -> tuple[Optional[Measured], str]:
    """``(figures, why)`` for a load of *params* (the worker parameters
    ``GgufBackend._load_native`` builds) with a context of *n_ctx* cells, from
    what is kept or else from the probe daemon (*fetch*, default
    ``_loader.breakdown_isolated``). ``(None, reason)`` when the runtime cannot
    answer; the reason names the check that failed or that no answer came
    (:data:`LOAD_RUNS`: another thread loads a model; that answer is not remembered).
    Blocks for the duration of a model handle load, so not for an event loop
    thread."""
    key = _key(params, n_ctx)
    if key is None:
        return None, "the model file cannot be read"
    with _LOCK:
        _read_disk()
        found = _KEPT.get(key)
    if found is not None:
        return found, ""
    with _LOCK:
        failed = _FAILED.get(key)
    if failed is not None and time.monotonic() - failed[0] < FAILURE_KEPT_SECONDS:
        return None, failed[1]
    default = fetch is None
    if default:
        from . import _loader
        fetch = _loader.breakdown_isolated
    from . import _loader
    started = time.monotonic()
    with _loader.measuring() as allowed:
        if not allowed:
            return None, LOAD_RUNS
        with _LOCK:
            found = _KEPT.get(key)
        if found is not None:
            return found, ""
        answer = fetch(dict(params, n_ctx=int(n_ctx), n_ctx_max=int(n_ctx)), [int(n_ctx)])
    with _LOCK:
        STATS["reads"] += 1
        STATS["seconds"] += time.monotonic() - started
    if answer is None:
        reason = ""
        if default:
            from . import _loader
            reason = _loader.last_probe_error()
            if reason == _loader.NO_ROOM_REASON:
                return None, reason          # not remembered: room may be back by then
        return _failed(key, reason or "the runtime probe gave no answer")
    figures = answer["read"].get(int(n_ctx))
    if figures is None:
        return _failed(key, answer["why"] or "the runtime returned no figures")
    measured = device_figures(figures)
    with _LOCK:
        _KEPT[key] = measured
        _FAILED.pop(key, None)
        _write_disk()
    return measured, ""


def _failed(key: str, reason: str) -> tuple[None, str]:
    """``(None, reason)``, remembering the failure of *key* for
    :data:`FAILURE_KEPT_SECONDS` so a repeated ask does not load a model handle
    again."""
    with _LOCK:
        _FAILED[key] = (time.monotonic(), reason)
    return None, reason


_warned_reasons: set = set()


def runtime_context_bytes() -> int:
    """Video memory the GPU runtime itself holds beside every buffer a
    breakdown names: :data:`RUNTIME_CONTEXT_BYTES` on Windows with the HIP
    backend (a ``ggml-hip.dll`` in the runtime folder), 0 on every other
    platform and backend. Never raises."""
    if sys.platform != "win32":
        return 0
    try:
        from . import _loader
        folder = _loader.runtime_binary_dir()
        hip = folder is not None and (Path(folder) / "ggml-hip.dll").is_file()
    except (OSError, RuntimeError):
        return 0
    return RUNTIME_CONTEXT_BYTES if hip else 0


def estimate_for_file(path: str, n_ctx: int, n_gpu_layers: int, n_cpu_moe: int, *,
                      measure: bool, free: Optional[int] = None,
                      total: Optional[int] = None, n_ubatch: int = 0) -> Optional[dict]:
    """``{"weights", "kv_cache", "overhead", "needed"}`` bytes a load of the
    model file *path* holds in video memory with *n_ctx* cells, *n_gpu_layers*
    layers on the GPU (a negative count or one of 99 and more is every layer)
    and *n_cpu_moe* layers' routed experts in system RAM, from the runtime's
    figures: those already kept, and with *measure* True a read when none are
    (blocks for a model handle load, so not for an event loop thread). None
    when the runtime's figures are not at hand. ``overhead`` is the compute
    buffers plus what no breakdown shows (``_measured_extra_bytes``).

    With *measure*, a load that chooses the expert layers itself is read with
    the choice the loader makes against *free* bytes of a card of *total*
    (the free memory read now when *free* is None), and the answer then also
    carries ``moe_cpu_layers`` and, when room beyond the window is kept,
    ``room_ctx``. An *n_ctx* other than the configured one counts as a window
    the user set. *n_ubatch* is the micro batch of a running load (0: as large
    as n_batch); a planned load of every layer that does not fit *free* with a
    large one is given with the small one."""
    if not measure:
        return _estimate_for_file(path, n_ctx, n_gpu_layers, n_cpu_moe, measure, free, total, n_ubatch)
    from . import _loader
    with _loader.measuring():
        return _estimate_for_file(path, n_ctx, n_gpu_layers, n_cpu_moe, measure, free, total, n_ubatch)


def _estimate_for_file(path: str, n_ctx: int, n_gpu_layers: int, n_cpu_moe: int, measure: bool,
                       free: Optional[int], total: Optional[int], n_ubatch: int) -> Optional[dict]:
    """:func:`estimate_for_file` inside its measuring block."""
    from localm.config import load_config
    from localm.inference.engine import create_backend
    layers = 99 if n_gpu_layers is None or n_gpu_layers < 0 else min(int(n_gpu_layers), 99)
    configured = load_config().get("n_ctx") == int(n_ctx)
    backend: Any = create_backend(str(path), n_ctx=None if configured else int(n_ctx),
                                  n_gpu_layers=layers)
    planned = {}
    if measure and backend._trades_experts_for_context():
        reading = None if free is None else (int(free), total)
        budget = backend._auto_gpu_layers_budget(reading=reading)
        if budget is not None and budget.layers >= backend._DEFAULT_GPU_LAYERS:
            n_cpu_moe = budget.moe_cpu_layers
            planned["moe_cpu_layers"] = budget.moe_cpu_layers
            if backend.context_room_tokens_kept:
                planned["room_ctx"] = backend.context_room_tokens_kept
    elif (not n_ubatch and free is not None and layers >= 99
          and backend._may_shrink_ubatch()):
        whole = backend._measure_params(layers, int(n_cpu_moe), int(n_ctx))
        large = (None if whole is None else read(whole, int(n_ctx))[0] if measure
                 else cached(whole, int(n_ctx)))
        if (large is not None
                and large.device + backend._measured_extra_bytes(large.compute) > free):
            n_ubatch = backend._SMALL_UBATCH
    params = backend._measure_params(layers, int(n_cpu_moe), int(n_ctx), n_ubatch)
    if params is None:
        return None
    if measure:
        figures, why = read(params, int(n_ctx))
        if figures is None and why not in _warned_reasons and why != LOAD_RUNS:
            _warned_reasons.add(why)
            from localm.debuglog import logger
            logger.warning("the video memory a load needs is not read from the runtime, "
                           "so the estimate answers: %s", why)
    else:
        figures = cached(params, int(n_ctx))
    if figures is None:
        return None
    extra = backend._measured_extra_bytes(figures.compute)
    return {"weights": figures.model, "kv_cache": figures.context,
            "overhead": figures.compute + extra, "needed": figures.device + extra,
            **planned}


def forget() -> None:
    """Drop every kept figure, those on disk included."""
    global _disk_read
    with _LOCK:
        _KEPT.clear()
        _OPENED.clear()
        _FAILED.clear()
        _disk_read = True
        try:
            _file().unlink()
        except OSError:
            pass


def _layers_within(room: int, read_at: tuple, adds: Optional[Callable[[int], int]],
                   total_layers: int, *, up: bool) -> Optional[int]:
    """From the reading *read_at* ``(layers, figures)``: with *up*, how many
    further layers *room* bytes hold; without it, how many layers must come off
    to free *room* bytes. A layer counts its weights (*adds*) plus the reading's
    KV cache share per layer. None when *adds* does not know a layer."""
    if adds is None:
        return None
    count, figures = read_at
    share = figures.context // max(1, count)
    n, total, steps = count, 0, 0
    while (n < total_layers) if up else (n > 0):
        layer = adds(n if up else n - 1)
        if layer <= 0:
            return None
        if up and total + layer + share > room:
            break
        total += layer + share
        steps += 1
        n += 1 if up else -1
        if not up and total >= room:
            break
    return steps


def fit_layers(free: int, total_layers: int, probe: Callable[[int], Optional[Measured]],
               guess: int, *, extra: Union[int, Callable[[Measured], int]] = 0,
               adds: Optional[Callable[[int], int]] = None
               ) -> Optional[tuple[int, Optional[Measured]]]:
    """``(layers, figures)``: the most layers of *total_layers* whose measured
    video memory (``probe(layers).device`` plus *extra*, the bytes no probe
    sees: a draft model, a projector; a number, or a function of the figures
    read) fits *free*, read within
    :data:`MAX_PROBES` reads; ``(0, None)`` when a single layer does not fit, and
    None when a probe fails or the reads end without an answer.

    *guess* is the first count tried. The search keeps the largest count known
    to fit and the smallest known not to, and tries next the count a straight
    line through the two nearest readings puts at *free*, kept strictly between
    them; with only one side known it scales the count by *free* over that
    reading. Zero layers is never probed: it is the answer when one layer was
    read and does not fit. None when the reads ran out with no count known to
    fit and more than one layer not yet ruled out.

    *adds*, ``adds(n)``, is the weight bytes the layer after *n* puts on the
    device, 0 when not known. With it the search ends at a count that fits
    once the next layer's weights alone are more than the room left, and with
    only one side known it moves by as many layers as the room, or the
    shortfall, holds (a layer's weights plus its share of the KV cache)."""
    lo: Optional[tuple[int, Measured]] = None       # largest count that fits
    hi: Optional[tuple[int, Measured]] = None       # smallest count that does not
    seen = set()

    def beside(figures: Measured) -> int:
        return extra(figures) if callable(extra) else extra

    def need(figures: Measured) -> int:
        return figures.device + beside(figures)
    layers = max(1, min(int(guess), int(total_layers)))
    for _ in range(MAX_PROBES):
        if layers in seen:
            break
        seen.add(layers)
        figures = probe(layers)
        if figures is None:
            return None
        if need(figures) <= free:
            if lo is None or layers > lo[0]:
                lo = (layers, figures)
        elif hi is None or layers < hi[0]:
            hi = (layers, figures)
        if lo is not None and hi is not None and hi[0] - lo[0] <= 1:
            break
        if lo is not None and lo[0] >= total_layers:
            break
        if hi is not None and hi[0] <= 1:
            break
        if lo is not None and adds is not None and 0 <= free - need(lo[1]) < adds(lo[0]):
            break
        if lo is not None and hi is not None:
            span = (need(hi[1]) - need(lo[1])) / (hi[0] - lo[0])
            step = int((free - need(lo[1])) / span) if span > 0 else 1
            layers = min(max(lo[0] + step, lo[0] + 1), hi[0] - 1)
        elif lo is not None:
            step = _layers_within(free - need(lo[1]), lo, adds, total_layers, up=True)
            layers = min(int(total_layers), max(
                lo[0] + 1, lo[0] + step if step is not None
                else int(lo[0] * (free - beside(lo[1])) / max(1, lo[1].device))))
        elif hi is not None:
            step = _layers_within(need(hi[1]) - free, hi, adds, total_layers, up=False)
            layers = max(1, min(hi[0] - 1, hi[0] - step if step is not None
                                else int(hi[0] * (free - beside(hi[1])) / max(1, hi[1].device))))
    if lo is not None:
        return lo
    if hi is not None and hi[0] <= 1:
        return 0, None
    return None
