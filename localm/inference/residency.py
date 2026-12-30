# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Multi-model residency policy, shared by every serving layer.

Both the HTTP server (``http_server.switch_engine``) and the MCP server plugin
(``plugins.mcpserver.server.EngineCache``) decide the same two questions:

    1. ADMIT: can this model load ALONGSIDE the already-resident ones, with no
       eviction at all?
    2. EVICT: if not, which resident peer is the safe one to free first?

The rules live here so a change to the admit margin or the victim-safety
conditions lands in one place and both servers get it.

The policy is conservative in the PERMIT direction. Stacking a second model on
top of a resident one is only allowed on a reading that was actually taken
(``probe_ok``), that the box can produce (``free_vram is not None``), that counts
every process's VRAM rather than just the caller's own (``not
is_process_scoped``), and that clears the model's requirement plus a fixed
headroom, with no per-device split shortfall. Anything else falls back to
single-resident. A wrong PERMIT ends in a native OOM or a driver TDR, not a
graceful error.

Scope: the decision runs in one process, and the free-VRAM reading is not a
reservation. Across processes, every caller holds the per-GPU load lease
(``localm.inference.load_lease``) from its first VRAM reading until its load has
allocated or failed, so a second localm process of the same data dir, listening
or not (``localm run``, ``localm job run``, the stdio MCP server), reads free
VRAM only after the first load's memory is on the card. Other instances are
only asked to unload through ``localm.gpu_registry``, which finds them by
listening port. The shared embedder, reranker and speech model are residents
too (``shared_residents``): admission counts their VRAM in the reading, and the
eviction ladder may release an idle one (``pick_shared_eviction_victim``) once
no idle chat model is left; an embedder load in turn asks the chat owners to
unload (``localm.vram.evict_chat_for_embedder``).

Two optional knobs sit on top of the VRAM arithmetic, both OFF by default:

    max_resident_models  cap the number of concurrent resident chat models
    pinned_models        names that are never chosen as an eviction victim
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Optional, Sequence

# Multiplier from on-disk model size to the VRAM a model is expected to occupy
# once loaded.
VRAM_REQUIRED_FACTOR = 1.2
# VRAM the admit check leaves free on the device.
DEFAULT_HEADROOM_BYTES = 1024 ** 3  # 1 GB
# Footprint reported when a registered model's path is neither a file nor a
# directory, so no real size can be read.
UNKNOWN_FOOTPRINT_BYTES = 4 * 1024 ** 3


# Ceiling on the recursive walk in model_footprint_bytes. Stopping early only
# makes the measured size smaller, never larger.
_FOOTPRINT_MAX_FILES = 10_000


def alternate_layout_files(folder: Path) -> frozenset[Path]:
    """The ``consolidated*.safetensors`` files at the top of *folder* when it is a
    HuggingFace folder (``config.json``) that also holds ``model*.safetensors``
    shards: Mistral's second copy of the same weights, which no load reads and
    which must not count towards the model's size. Empty for any other folder."""
    try:
        if not (folder / "config.json").is_file():
            return frozenset()
        consolidated = frozenset(f for f in folder.glob("consolidated*.safetensors")
                                 if f.is_file())
        if not consolidated:
            return frozenset()
        has_shards = any(f.is_file() and f not in consolidated
                         for f in folder.glob("*.safetensors"))
        return consolidated if has_shards else frozenset()
    except OSError:
        return frozenset()


def model_footprint_bytes(model_path: Any) -> int:
    """On-disk size of a model: a single GGUF file, or a sharded HF directory.

    The directory walk is bounded (see _FOOTPRINT_MAX_FILES).
    """
    from localm.debuglog import logger     # function-scoped import
    p = Path(model_path)
    if p.is_file():
        return p.stat().st_size
    if p.is_dir():
        total = 0
        seen = 0
        skipped = alternate_layout_files(p)
        for f in p.rglob("*"):
            # Counted before the is_file()/stat() filters, so the bound is on
            # entries walked, not on files successfully measured.
            seen += 1
            if seen > _FOOTPRINT_MAX_FILES:
                logger.debug(
                    "footprint: stopped after walking %d entries under %s; this "
                    "does not look like a model directory, reporting the partial "
                    "size", seen - 1, p)
                break
            try:
                if not f.is_file() or f in skipped:
                    continue
                total += f.stat().st_size
            except OSError as e:
                # An unreadable entry is skipped and logged; the walk continues.
                logger.debug("footprint: skipping unreadable %s: %s", f, e)
                continue
        return total
    return UNKNOWN_FOOTPRINT_BYTES


def required_vram_bytes(file_size: int) -> int:
    """VRAM a model of ``file_size`` bytes is expected to occupy once loaded."""
    return int(file_size * VRAM_REQUIRED_FACTOR)


def fits_alongside_residents(
    *,
    free_vram: Optional[int],
    vram_required: int,
    probe_ok: bool,
    headroom: int = DEFAULT_HEADROOM_BYTES,
    shortfall: Sequence = (),
    is_process_scoped: bool = False,
) -> bool:
    """
    True when the model may load with ZERO eviction, alongside resident peers.

    Every condition is a PERMIT-direction guard:

    ``probe_ok``      the reading was actually taken. A frozen last-known-good
                      that reads HIGH would otherwise admit a load on top of
                      resident peers and OOM. The same stale value in the LOW
                      direction only costs a spurious refusal, so the REFUSE
                      direction is laxer.
    ``free_vram``     is not None: the box can report free VRAM at all. A
                      CPU-only / GGUF-only box reports nothing, and "nothing"
                      never reads as "plenty".
    ``is_process_scoped`` the reading counts only the CALLING process's own
                      VRAM allocations, not the whole device (see
                      ``discover.FREE_SCOPE_PROCESS``). Every resident model
                      lives in its OWN isolated worker subprocess
                      (backends/gguf.py), so a process-scoped reading is blind
                      to exactly the VRAM this check accounts for and can only
                      over-report free space. Treated the same as "cannot
                      measure".
    ``+ headroom``    the requirement alone is not enough of a margin.
    ``not shortfall`` aggregate free can clear the bar while ONE device of a
                      configured split is short: the GGUF backend divides a
                      model by a static ratio with no live per-device check of
                      its own. See ``discover.gpu_split_shortfall``.

    Callers that cannot measure, whose probe was inconclusive, or whose reading
    is process-scoped, get False and should fall back to single-resident rather
    than stacking until the driver OOMs.
    """
    if not probe_ok or free_vram is None or is_process_scoped:
        return False
    if shortfall:
        return False
    return free_vram >= vram_required + headroom


_PIN_LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
#  Cancel broadcast: let an unload/switch actively stop whatever is running   #
#  against a model, instead of only reading the pin count once and giving    #
#  up. Every per-request cancel_event (one per streaming/non-streaming       #
#  generation call, plus the pre-stream compaction call) registers itself    #
#  here for the duration of the call it belongs to.                          #
# --------------------------------------------------------------------------- #

_CANCEL_LOCK = threading.Lock()
_cancel_events: dict[str, set] = {}

# The text of the error a generation reports when ``cancel_all`` stopped it.
SERVER_CANCEL_TEXT = ("The reply was cut off: the model was unloaded or "
                      "replaced while it was being generated.")


class GenerationCancel(threading.Event):
    """The cancel flag of one generation call. ``by_server`` is True once
    ``cancel_all`` set it (an unload or a model switch), and stays False when
    the call's own request set it (a client disconnect)."""

    def __init__(self) -> None:
        super().__init__()
        self.by_server = False


def register_cancel(model_name: str, event) -> None:
    """Make *event* reachable by ``cancel_all(model_name)`` for as long as the
    caller's generation is in flight. Pair with ``unregister_cancel`` in a
    ``finally``, exactly like ``pin_engine``/``unpin_engine``."""
    with _CANCEL_LOCK:
        _cancel_events.setdefault(model_name, set()).add(event)


def unregister_cancel(model_name: str, event) -> None:
    """Undo ``register_cancel``. Never raises if the event or the model's
    entry is already gone (a normal outcome once the generation finishes)."""
    with _CANCEL_LOCK:
        events = _cancel_events.get(model_name)
        if events is None:
            return
        events.discard(event)
        if not events:
            del _cancel_events[model_name]


def cancel_all(model_name: str) -> int:
    """Signal every generation currently registered against *model_name*.
    Returns how many were signaled. Setting a threading.Event is the same
    per-token check every generation loop here already makes for an ordinary
    client disconnect - this just triggers it from the eviction side instead
    of a closed connection, so a model's own just-stopped generation clears
    within a token or two rather than needing the caller to wait out
    whatever `max_tokens` was set to."""
    with _CANCEL_LOCK:
        events = list(_cancel_events.get(model_name, ()))
    for event in events:
        if isinstance(event, GenerationCancel):
            event.by_server = True
        event.set()
    return len(events)


def pin_engine(engine) -> None:
    """Count one in-flight request on *engine*. A pinned engine
    (``active_requests > 0``) is never chosen by ``pick_eviction_victim``.
    An engine without an integer ``active_requests`` is left untouched."""
    with _PIN_LOCK:
        if isinstance(getattr(engine, "active_requests", None), int):
            engine.active_requests += 1


def try_pin_engine(engine, *, check: Optional[Callable[[], bool]] = None) -> bool:
    """Pin *engine* only if it is not mid-unload and *check* (when given)
    answers True, evaluated under the same lock ``begin_unload`` takes, so the
    check and the pin are one operation against an eviction. Returns whether
    the pin was taken. An engine without an integer ``active_requests`` is
    pinned by the check alone."""
    with _PIN_LOCK:
        if getattr(engine, "unloading", False) is True:
            return False
        if check is not None and not check():
            return False
        if isinstance(getattr(engine, "active_requests", None), int):
            engine.active_requests += 1
        return True


def unpin_engine(engine) -> None:
    """Release one pin taken by ``pin_engine``; never goes below zero. A
    release with no pin outstanding is logged at WARNING and ignored."""
    with _PIN_LOCK:
        if not isinstance(getattr(engine, "active_requests", None), int):
            return
        if engine.active_requests <= 0:
            _warn("unbalanced unpin on %s: no pin was outstanding",
                  getattr(engine, "display_name", engine))
            engine.active_requests = 0
            return
        engine.active_requests -= 1


def begin_unload(engine) -> bool:
    """Mark *engine* as mid-unload (``unloading = True``) unless a request is
    pinned on it. Decided under the pin lock, so a pin that lands first keeps
    the engine and a mark that lands first refuses every later
    ``try_pin_engine``. Returns whether the mark was set."""
    with _PIN_LOCK:
        if is_serving(engine):
            return False
        try:
            engine.unloading = True
        except Exception:
            return False
        return True


def is_serving(engine) -> bool:
    """True while at least one request is pinned on *engine*. A non-integer
    ``active_requests`` counts as serving, the same reading
    ``pick_eviction_victim`` gives it."""
    return getattr(engine, "active_requests", 0) != 0


def on_other_cards(engines: Mapping[str, Any]) -> frozenset:
    """The names of the models in *engines* that lie on none of the graphics cards chosen now
    (``card_use.apart``): unloading one gives a new model no room. A model whose cards could not be
    told from the choice it was loaded for (``Engine.placed_by_choice``) is not among them."""
    from localm import card_use
    return frozenset(name for name, engine in list(engines.items())
                     if getattr(engine, "placed_by_choice", True)
                     and card_use.apart(getattr(engine, "loaded_choice", None)))


def pick_victim_for_room(lru: Iterable[str], engines: Mapping[str, Any], *, requested: str,
                         pinned: frozenset, elsewhere: frozenset, short: bool, over_cap: bool) -> Optional[str]:
    """The idle model to unload next (:func:`pick_eviction_victim`): with *short* (VRAM is missing) one
    on the chosen cards, not of *elsewhere*; without such a one, and when only the number of models
    counts (*over_cap*), any."""
    victim = (pick_eviction_victim(lru, engines, requested=requested, pinned=pinned | elsewhere)
              if short else None)
    if victim is None and (over_cap or not short):
        victim = pick_eviction_victim(lru, engines, requested=requested, pinned=pinned)
    return victim


def pick_eviction_victim(
    lru: Iterable[str],
    engines: Mapping[str, Any],
    *,
    requested: Optional[str] = None,
    pinned: Iterable[str] = (),
) -> Optional[str]:
    """
    Least-recently-used resident model that is SAFE to evict, or None.

    ``lru`` is least-recently-used first. A candidate is skipped when it is:

    - the model being loaded (never evict what we are here to make room for);
    - pinned by the user;
    - serving requests (``active_requests``); or
    - already mid-unload (``unloading``). Another unload path keeps its entry
      listed until the native free completes, so without this guard eviction can
      call ``unload()`` a SECOND time on one native context - a double free that
      the per-model semaphore does not serialise, because eviction takes no lock
      on its victim. ``active_requests == 0`` alone does not catch it.
    """
    pinned_set = set(pinned)
    for candidate in lru:
        if requested is not None and candidate == requested:
            continue
        if candidate in pinned_set:
            continue
        engine = engines.get(candidate)
        if engine is None:
            continue
        if is_serving(engine):
            continue
        if getattr(engine, "unloading", False) is True:
            continue
        return candidate
    return None


def pick_busy_eviction_victim(
    lru: Iterable[str],
    engines: Mapping[str, Any],
    *,
    requested: Optional[str] = None,
    pinned: Iterable[str] = (),
) -> Optional[str]:
    """Least-recently-used resident model worth ATTEMPTING to clear via
    ``cancel_all`` + a grace period, when ``pick_eviction_victim`` found no
    already-idle candidate.

    Same exclusions as ``pick_eviction_victim`` EXCEPT ``is_serving``: this
    is the one difference, and the whole point - it is the only way an
    explicit model switch can ever make room by evicting the model that is
    ACTIVELY serving a request, which the caller may have every right to do
    (their own just-cancelled generation, or an owner's force override).
    Still never the requested model, never pinned, never already mid-unload
    - a busy engine mid-unload would double-free a native context exactly
    like the idle case guards against."""
    pinned_set = set(pinned)
    for candidate in lru:
        if requested is not None and candidate == requested:
            continue
        if candidate in pinned_set:
            continue
        engine = engines.get(candidate)
        if engine is None:
            continue
        if getattr(engine, "unloading", False) is True:
            continue
        return candidate
    return None


def resident_cap(config: Optional[Mapping] = None) -> Optional[int]:
    """
    ``max_resident_models``, or None for "no cap" (the default).

    None means the VRAM arithmetic alone decides how many models stay resident.
    A cap of 1 forces strict single-resident.

    An unusable value (not an int, or < 1) is IGNORED with a warning, never
    coerced.
    """
    cfg = _config(config)
    raw = cfg.get("max_resident_models")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        _warn("max_resident_models=%r is not an integer; ignoring the cap", raw)
        return None
    if raw < 1:
        _warn("max_resident_models=%r is below 1; ignoring the cap", raw)
        return None
    return raw


def pinned_model_names(config: Optional[Mapping] = None) -> frozenset:
    """
    ``pinned_models``: display names never chosen as an eviction victim.

    Pinning only PROTECTS; it never loads anything on its own. A non-list value,
    or a non-string entry, is dropped with a warning.
    """
    cfg = _config(config)
    raw = cfg.get("pinned_models")
    if not raw:
        return frozenset()
    if not isinstance(raw, (list, tuple)):
        _warn("pinned_models=%r is not a list; ignoring it", raw)
        return frozenset()
    names = {n for n in raw if isinstance(n, str) and n}
    # Counts the entries actually rejected, not raw length minus the set size:
    # a duplicate pin collapses in the set without having been rejected.
    dropped = sum(1 for n in raw if not (isinstance(n, str) and n))
    if dropped > 0:
        _warn("pinned_models: ignored %d entr%s that were not names",
              dropped, "y" if dropped == 1 else "ies")
    return frozenset(names)


def exceeds_resident_cap(
    resident: Iterable[str], requested: str, cap: Optional[int]
) -> bool:
    """
    True when admitting ``requested`` would leave more models resident than the
    cap allows, so a peer must be evicted even though VRAM may well fit.

    Reloading a model that is ALREADY resident never exceeds the cap.
    """
    if cap is None:
        return False
    names = set(resident)
    if requested in names:
        return False
    return len(names) + 1 > cap


# --------------------------------------------------------------------------- #
#  Shared residents: the embedder, the reranker and the speech model, loaded  #
#  once per process beside the chat models.                                   #
# --------------------------------------------------------------------------- #

#: ``(kind, module, release function)`` of every shared resident, in the order
#: the eviction ladder tries them.
SHARED_RESIDENTS = (
    ("embedding model", "localm.inference.embedder", "reset_embedder"),
    ("reranker model", "localm.inference.reranker", "reset_reranker"),
    ("speech model", "localm.inference.speech", "reset_speech"),
)


class SharedResident(NamedTuple):
    """One loaded shared resident. ``hold`` is the VRAM bytes releasing it is
    expected to free: 0 while a request is using it or when it runs on the
    CPU, None when it cannot be estimated."""

    kind: str
    hold: Optional[int]


def shared_residents() -> list:
    """Every loaded shared resident (``SharedResident``), read from each
    module's ``resident_vram_hold``, in ``SHARED_RESIDENTS`` order. A module
    not imported yet has loaded nothing and is not imported here. A module
    whose state cannot be read is logged at WARNING and listed with an
    unknown ``hold``. Takes those
    modules' locks: must not run on the event loop thread or while holding
    one of them."""
    import sys
    out = []
    for kind, module, _release in SHARED_RESIDENTS:
        mod = sys.modules.get(module)
        if mod is None:
            continue
        try:
            loaded, hold = mod.resident_vram_hold()
        except Exception as e:
            _warn("cannot read whether the %s is loaded: %s", kind, e)
            out.append(SharedResident(kind, None))
            continue
        if loaded:
            out.append(SharedResident(kind, hold if type(hold) is int else None))
    return out


def pick_shared_eviction_victim(residents: Iterable) -> Optional[SharedResident]:
    """The first shared resident worth releasing for a chat model, or None:
    one whose ``hold`` is unknown or above 0. One a request is using (or one
    on the CPU, which frees no VRAM) is never chosen."""
    for r in residents:
        if r.hold is None or r.hold > 0:
            return r
    return None


def evict_shared_resident(resident: SharedResident) -> bool:
    """Release *resident* unless a request is using it (its module's release
    function with ``force=False``, which checks and releases in one locked
    step). Returns whether it was released. Never raises; a failure is logged
    at WARNING and reads as not released."""
    import sys
    for kind, module, release in SHARED_RESIDENTS:
        if kind != resident.kind or sys.modules.get(module) is None:
            continue
        try:
            return bool(getattr(sys.modules[module], release)(force=False))
        except Exception as e:
            _warn("could not release the %s: %s", kind, e)
            return False
    return False


def _config(config: Optional[Mapping]) -> Mapping:
    if config is not None:
        return config
    from localm.config import load_config
    return load_config()


def _warn(msg: str, *args) -> None:
    from localm.debuglog import logger
    logger.warning("residency: " + msg, *args)
