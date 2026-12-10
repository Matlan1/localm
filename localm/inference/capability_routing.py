# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pick the model that answers a request, from what the request needs.

Pure planning: nothing here loads, evicts or mutates anything. It takes what a
request needs plus a registry snapshot and returns a ``RoutingDecision`` the
caller applies, so the decision is testable on its own and one function owns the
rule that a pinned model is never changed.

THE BINDING CONSTRAINT: a model the user named EXPLICITLY is never swapped. It
is enforced twice, deliberately, and the two are not redundant:

1. Structurally, at the only call site that can change which model loads.
   ``get_engine`` already computes pinned-ness to decide whether to resolve an
   unnamed request, and routing is applied INSIDE that unnamed branch, so a
   pinned request cannot reach it.
2. Here, via ``pinned``, so the gap can still be REPORTED for a pinned request
   (that is what produces the suggestion the user sees) without any path through
   this module being able to act on it.

A pinned request therefore still gets a decision describing what it lacks, and
``resolved`` on that decision is always the model the user asked for.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Optional, Sequence, Union

from localm.model_manager import capabilities as caps
from localm.model_manager.registry import is_llm

# Divisor for the tokenizer-free prompt estimate. Routing has to size a prompt
# BEFORE it knows which model will answer, and a tokenizer belongs to a model, so
# an exact count is not available at this point. Same chars/4 rule
# count_tokens_or_estimate falls back to.
_CHARS_PER_TOKEN_ESTIMATE = 4

# Headroom multiplier on the estimated prompt size when deciding whether a model
# is roomy enough. A reply needs room too, and the estimate above is rough in
# both directions, so a prompt is only treated as too big for a model when it
# exceeds the whole window including this margin.
_CONTEXT_HEADROOM = 1.25

# Below this estimated prompt size the context question is not asked at all.
# The smallest trained window among chat models in real use is 2048 tokens, so
# a prompt under it cannot overflow any of them, and asking anyway would cost
# a registry read plus a probe per candidate on every short request.
_CONTEXT_ROUTING_FLOOR_TOKENS = 2048

# Capabilities a model must have to take the request at all: a model without
# vision refuses an image, and one without audio input refuses an audio clip. A
# confirmed context shortfall is the other such need. Every other capability
# only changes how the request is answered.
_REQUIRED_TO_ANSWER = (caps.VISION, caps.AUDIO)

# The ``model_autoswitch`` setting: when an unpinned request may be answered by
# a model other than the one it names.
#   off    never; the named or loaded model always answers
#   image  only for an image or audio clip the current model cannot read; no
#          other need moves it
#   ask    never on its own; the decision carries the model it would switch to
#   loaded only to a model that is already loaded, so nothing is loaded or evicted
#   auto   to an installed model when the current one is confirmed to lack a need
#   eager  as auto, and also when the current model's capability is unknown
AUTOSWITCH_OFF = "off"
AUTOSWITCH_IMAGE = "image"
AUTOSWITCH_ASK = "ask"
AUTOSWITCH_LOADED = "loaded"
AUTOSWITCH_AUTO = "auto"
AUTOSWITCH_EAGER = "eager"
AUTOSWITCH_MODES = (AUTOSWITCH_OFF, AUTOSWITCH_IMAGE, AUTOSWITCH_ASK,
                    AUTOSWITCH_LOADED, AUTOSWITCH_AUTO, AUTOSWITCH_EAGER)
AUTOSWITCH_DEFAULT = AUTOSWITCH_IMAGE
AUTOSWITCH_KEY = "model_autoswitch"

_warned_bad_mode: set = set()


def coerce_autoswitch_mode(val) -> Optional[str]:
    """*val* as one of ``AUTOSWITCH_MODES``, or None when it is not one."""
    if isinstance(val, str) and val.strip().lower() in AUTOSWITCH_MODES:
        return val.strip().lower()
    return None


def configured_mode() -> str:
    """The ``model_autoswitch`` setting, always one of ``AUTOSWITCH_MODES``.
    An unreadable value reads as ``AUTOSWITCH_DEFAULT`` and is reported once per
    value."""
    from localm import config
    raw = config.load_config().get(AUTOSWITCH_KEY)
    mode = coerce_autoswitch_mode(raw)
    if mode is not None:
        return mode
    if repr(raw) not in _warned_bad_mode:
        _warned_bad_mode.add(repr(raw))
        from localm.debuglog import logger
        logger.warning("config %s=%r is not one of %s; using %r",
                       AUTOSWITCH_KEY, raw, list(AUTOSWITCH_MODES), AUTOSWITCH_DEFAULT)
    return AUTOSWITCH_DEFAULT


# Fit classes: what loading a candidate would mean on this machine now, best
# first. routing_fit.assess measures them.
FIT_RESIDENT = 0     # already loaded here or answered by a peer: nothing loads
FIT_GPU = 1          # every layer and expert on the GPU
FIT_EXPERTS_RAM = 2  # every layer on the GPU, routed experts in system RAM
FIT_PARTIAL = 3      # some layers on the CPU (or no GPU at all), within RAM
FIT_CPU_ONLY = 4     # a GPU exists but no layer fits on it
FIT_UNSIZED = 5      # how it would fit could not be measured
FIT_DISK = 6         # weights read from the model file on disk while answering
FIT_NAMES = {FIT_RESIDENT: "resident", FIT_GPU: "gpu", FIT_EXPERTS_RAM: "experts_in_ram",
             FIT_PARTIAL: "partial", FIT_CPU_ONLY: "cpu_only", FIT_UNSIZED: "unsized",
             FIT_DISK: "disk"}
_ASK_CLASSES = (FIT_CPU_ONLY, FIT_UNSIZED, FIT_DISK)


@dataclass(frozen=True)
class Fit:
    """How one candidate would run if routing chose it.

    *cls* is a ``FIT_*`` class. *evicts_user* names the loaded models the user
    chose that would be unloaded to reach it. *load_bytes* is the model's size
    on disk (0 for a resident one). *disk_read_bytes* is what it would read
    from disk while answering, for ``FIT_DISK``. *error* is set when the model
    could not even be prepared for loading; such a model is never chosen or
    suggested, and the error is reported as a load error. *configured_layers*
    is the GPU layer count the model's configuration sets when that count, not
    the room on the GPU, puts no layer there; None otherwise."""

    cls: int
    evicts_user: tuple[str, ...] = ()
    load_bytes: int = 0
    disk_read_bytes: int = 0
    error: str = ""
    configured_layers: Optional[int] = None

    @property
    def needs_ask(self) -> bool:
        """Whether routing must ask before using this candidate: it would run on
        the CPU only beside a GPU, its fit is unknown, it would read weights from
        disk, or it would unload a model the user chose."""
        return self.cls in _ASK_CLASSES or bool(self.evicts_user)

    def ask_reason(self) -> str:
        """Why using this candidate needs the user's yes, as one clause; empty
        when it does not."""
        parts = []
        if self.evicts_user:
            parts.append(f"loading it unloads {', '.join(self.evicts_user)}")
        if self.cls == FIT_DISK:
            gb = self.disk_read_bytes / 1024 ** 3
            size = f" {gb:.1f} GB of" if gb >= 0.1 else ""
            parts.append("it does not fit in this machine's VRAM and RAM, so it would "
                         f"read{size} its weights from disk while answering (very slow)")
        elif self.cls == FIT_CPU_ONLY and self.configured_layers is not None:
            parts.append("it would run on the CPU only, because the GPU layers setting "
                         f"(n_gpu_layers) is {self.configured_layers}")
        elif self.cls == FIT_CPU_ONLY:
            parts.append("it would run on the CPU only, because no layer fits on the GPU")
        elif self.cls == FIT_UNSIZED:
            parts.append("how it would fit on this machine could not be measured")
        return "; ".join(parts)


FitAssessor = Callable[[Sequence[str]], Mapping[str, "Fit"]]


def fit_resident_only(resident: Sequence[str]) -> FitAssessor:
    """An assessor for a caller that cannot size a load: a model in *resident*
    is ``FIT_RESIDENT`` and any other ``FIT_UNSIZED``, so routing only ever
    moves to a resident model and asks for anything else."""
    loaded = frozenset(resident)

    def assess(names: Sequence[str]) -> dict[str, Fit]:
        return {n: Fit(FIT_RESIDENT if n in loaded else FIT_UNSIZED) for n in names}
    return assess


@dataclass(frozen=True)
class CapabilityNeeds:
    """What one request needs from whatever model answers it.

    *capabilities* are boolean capability names (see
    ``capabilities.BOOLEAN_CAPABILITIES``). *min_context* is an estimated token
    count the model's trained window must cover, or None when the request states
    no context requirement."""

    capabilities: tuple[str, ...] = ()
    min_context: Optional[int] = None

    def is_empty(self) -> bool:
        return not self.capabilities and self.min_context is None


@dataclass(frozen=True)
class SkippedCandidate:
    """A model routing would have considered but left out because its last load
    failed. *failed_at* and *retry_at* are epoch seconds; *reason* is the short
    text of the failure."""

    model: str
    failed_at: float
    retry_at: float
    reason: str

    def describe(self) -> str:
        """One clause: when the model's last load failed, why, and when routing
        tries it again."""
        return (f"{self.model} was skipped because its last load failed at "
                f"{_clock_text(self.failed_at)} ({self.reason}); it is tried again "
                f"after {_clock_text(self.retry_at)} or when its load settings change")


def _clock_text(epoch: float) -> str:
    """*epoch* as local ``HH:MM``."""
    return time.strftime("%H:%M", time.localtime(epoch))


def _skipped_text(skipped: Sequence[SkippedCandidate]) -> str:
    """One clause per skipped model: when its last load failed, why, and when
    routing tries it again."""
    return "; ".join(s.describe() for s in skipped)


@dataclass(frozen=True)
class RoutingDecision:
    """What routing concluded, and enough of why to audit it afterwards.

    ``resolved`` is the model that will answer. ``routed`` says whether that
    differs from ``current``; when ``pinned`` it is always False, by
    construction.

    ``gaps`` maps each needed capability the CURRENT model does not confirm to
    its tri-state as measured (``False`` = confirmed absent, ``None`` = never
    inspected). Those are different facts and stay different here: a summary that
    flattened them would report a model nobody has looked at as one that cannot
    do the job.

    ``unmet`` names the needs the model that answers still lacks: every gap
    when no installed model could take the request, or, when a model was chosen
    for what the request cannot be answered without (an image, the context
    window), the other needs it lacks because no installed model has them all.

    ``skipped`` lists the models that meet the request's needs but were left
    out of ``candidates`` because their last load failed.

    ``policy`` is the autoswitch mode the decision was made under.
    ``suggested`` names the model that would answer if the user agreed, with
    ``resolved`` staying ``current``: under ``ask`` always, and under any other
    mode when the best candidate needs the user's yes (``Fit.needs_ask``), with
    ``ask_reason`` saying why. ``candidates`` only ever holds models routing may
    use without asking. ``fits`` maps each ranked candidate to its ``Fit``.

    ``accepted`` is True when the caller agreed in advance to what routing would
    ask about (``accept_suggestion``): the suggested model answers, and
    ``ask_reason`` still says what using it costs."""

    current: Optional[str]
    resolved: Optional[str]
    pinned: bool
    needs: CapabilityNeeds
    gaps: dict[str, Optional[bool]] = field(default_factory=dict)
    unmet: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    load_errors: tuple[str, ...] = ()
    candidate_unmet: dict[str, tuple[str, ...]] = field(default_factory=dict)
    skipped: tuple[SkippedCandidate, ...] = ()
    policy: str = AUTOSWITCH_AUTO
    suggested: Optional[str] = None
    ask_reason: str = ""
    fits: dict[str, Fit] = field(default_factory=dict)
    accepted: bool = False

    def accept_suggestion(self) -> RoutingDecision:
        """This decision with ``suggested`` answering as if the user had said
        yes: ``resolved`` and the only candidate name it, ``unmet`` is what it
        lacks, ``ask_reason`` is kept and ``accepted`` is True. Unchanged when
        nothing is suggested, the request is pinned, or the suggested model
        would read its weights from disk while answering (``FIT_DISK``)."""
        if not self.suggested or self.pinned:
            return self
        fit = self.fits.get(self.suggested)
        if fit is not None and fit.cls == FIT_DISK:
            return self
        return replace(self, resolved=self.suggested, candidates=(self.suggested,),
                       unmet=self.candidate_unmet.get(self.suggested, ()),
                       suggested=None, accepted=True)

    def answered_by(self, name: str) -> RoutingDecision:
        """This decision with candidate *name* answering: ``resolved`` names it and
        ``unmet`` is what *name* lacks (``candidate_unmet``), else unchanged."""
        return replace(self, resolved=name,
                       unmet=self.candidate_unmet.get(name, self.unmet))

    def without_route(self, load_errors: Sequence[str] = ()) -> RoutingDecision:
        """This decision with the route withdrawn: *current* answers, every gap
        is unmet, *load_errors* records why each candidate could not be used,
        and ``accepted`` is False."""
        return replace(self, resolved=self.current, unmet=tuple(sorted(self.gaps)),
                       load_errors=tuple(load_errors), accepted=False)

    def asked(self, name: str, fit: Fit,
              load_errors: Sequence[str] = ()) -> RoutingDecision:
        """This decision turned into a suggestion: *current* answers, *name* is
        ``suggested`` with *fit* (measured when its load was refused) as its fit
        and the reason, nothing is a candidate, and *load_errors* records the
        candidates that failed to load."""
        return replace(self, resolved=self.current, suggested=name,
                       ask_reason=fit.ask_reason(), candidates=(), candidate_unmet={},
                       unmet=tuple(sorted(self.gaps)), fits={**self.fits, name: fit},
                       load_errors=tuple(load_errors), accepted=False)

    def with_skipped(self, more: Sequence[SkippedCandidate]) -> RoutingDecision:
        """This decision with *more* added to ``skipped``: models found to be
        skipped after the decision was made."""
        return replace(self, skipped=self.skipped + tuple(more))

    @property
    def routed(self) -> bool:
        # Deliberately NOT gated on current being set. With no model resolved at
        # all, resolved names one and routed must agree, or the audit surface
        # reports a model that then does not answer.
        return self.resolved is not None and self.resolved != self.current

    @property
    def has_gap(self) -> bool:
        return bool(self.gaps)

    def describe_skipped(self) -> str:
        """One clause per skipped model naming when its last load failed, why,
        and when routing tries it again; empty when nothing was skipped."""
        return _skipped_text(self.skipped)

    def describe(self) -> str:
        """One line naming what happened, for the audit log and the response
        header. Says which capability drove the choice, never just that a choice
        was made, and which models were skipped because their last load
        failed."""
        if not self.has_gap:
            return "no capability gap"
        parts = []
        for cap, state in sorted(self.gaps.items()):
            parts.append(f"{cap}=" + ("absent" if state is False else "unknown"))
        gap_text = ", ".join(parts)
        skipped = f"; {_skipped_text(self.skipped)}" if self.skipped else ""
        if self.routed:
            asked = (f"; used without asking: {self.ask_reason}"
                     if self.accepted and self.ask_reason else "")
            if self.unmet:
                return (f"routed {self.current} -> {self.resolved} ({gap_text}); "
                        f"no installed model also provides "
                        f"{', '.join(self.unmet)}{asked}{skipped}")
            return f"routed {self.current} -> {self.resolved} ({gap_text}){asked}{skipped}"
        if self.pinned:
            return f"kept pinned {self.current} ({gap_text})"
        if self.suggested:
            why = f": {self.ask_reason}" if self.ask_reason else ""
            return (f"kept {self.current} ({gap_text}); {self.suggested} would "
                    f"answer if you switch{why}")
        if self.policy == AUTOSWITCH_OFF:
            return f"kept {self.current} ({gap_text}); model autoswitch is off"
        if self.load_errors:
            return (f"kept {self.current} ({gap_text}); no capable model could "
                    f"answer: {'; '.join(self.load_errors)}{skipped}")
        if self.skipped:
            return f"kept {self.current} ({gap_text}){skipped}"
        if self.unmet:
            scope = "loaded" if self.policy == AUTOSWITCH_LOADED else "installed"
            return (f"kept {self.current} ({gap_text}); "
                    f"no {scope} model provides {', '.join(self.unmet)}")
        return f"kept {self.current} ({gap_text})"


def context_need(messages: Sequence[dict]) -> Optional[int]:
    """The context window *messages* needs, or None when the prompt is too small
    for the question to matter.

    Returns the estimate plus ``_CONTEXT_HEADROOM`` so a model is only judged too
    small when the prompt exceeds its whole window with room for a reply.

    Below ``_CONTEXT_ROUTING_FLOOR_TOKENS`` this answers None rather than a small
    number: no chat model in real use has a window that small, so the comparison
    could never find a shortfall, and skipping it keeps a registry read and a
    per-candidate probe off every ordinary short request."""
    est = estimate_prompt_tokens(messages)
    if est < _CONTEXT_ROUTING_FLOOR_TOKENS:
        return None
    return int(est * _CONTEXT_HEADROOM)


def compaction_context_need(messages: Sequence[dict], trained: Optional[int],
                            ratio: float) -> Optional[int]:
    """The trained window a conversation needs so it is not compacted, for a
    client that compacts at *ratio* of the window: ``ceil(estimate / ratio)``
    once the conversation has reached *ratio* of *trained* (the answering
    model's trained window), else None. None too when *trained* is unknown."""
    if not trained or trained <= 0 or ratio <= 0:
        return None
    est = estimate_prompt_tokens(messages)
    if est < ratio * trained:
        return None
    return math.ceil(est / ratio)


def request_needs(messages: Sequence[dict], *, required: Sequence[str] = (),
                  min_context: Optional[int] = None) -> CapabilityNeeds:
    """What a chat request with *messages* needs: vision when a message carries
    an image, audio input when one carries an audio clip, the context window its
    size implies, plus *required* capabilities and *min_context*. The same
    derivation the server applies to ``/v1/chat/completions``."""
    from localm.inference.backends.base import (
        messages_contain_audio, messages_contain_image)
    wanted = list(required)
    if messages_contain_image(list(messages)) and caps.VISION not in wanted:
        wanted.append(caps.VISION)
    if messages_contain_audio(list(messages)) and caps.AUDIO not in wanted:
        wanted.append(caps.AUDIO)
    derived = context_need(messages) if messages else None
    ctx = [c for c in (derived, min_context) if isinstance(c, int) and c > 0]
    return CapabilityNeeds(capabilities=tuple(wanted),
                           min_context=max(ctx) if ctx else None)


def estimate_prompt_tokens(messages: Sequence[dict]) -> int:
    """Rough token size of *messages*, without a tokenizer.

    An ESTIMATE and treated as one: it decides only whether to prefer a roomier
    model, never whether to refuse a request, so being wrong costs a suboptimal
    model choice rather than a rejected prompt. Text parts of a structured
    content list are counted; an image part contributes nothing here, because its
    real cost depends on a projector this has not chosen yet."""
    total = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    total += len(part["text"])
    return max(1, total // _CHARS_PER_TOKEN_ESTIMATE)


def _is_routing_target(entry) -> bool:
    """Whether a registry *entry* is a chat model that can be loaded to answer:
    a text-generation LLM whose file is not recorded as missing."""
    return is_llm(entry) and not entry.get("missing")


def _model_satisfies(name: str, needs: CapabilityNeeds, reg: dict,
                     dir_cache: dict) -> bool:
    """Whether *name* is CONFIRMED to meet every need.

    Positive membership only: an unknown capability does not qualify a model,
    because routing must not send a request somewhere nobody has inspected."""
    if not _is_routing_target(reg.get(name)):
        return False
    for cap in needs.capabilities:
        if caps.model_capability(name, cap, reg=reg, dir_cache=dir_cache) is not True:
            return False
    if needs.min_context is not None:
        ctx = caps.model_context_length(name, reg=reg)
        if ctx is None or ctx < needs.min_context:
            return False
    return True


def _current_gaps(name: Optional[str], needs: CapabilityNeeds, reg: dict,
                  dir_cache: dict,
                  known: Optional[dict[str, bool]] = None,
                  ignore_unknown: bool = False) -> dict[str, Optional[bool]]:
    """The needs *name* does not confirm, each with the tri-state as measured.

    A capability is a gap when it is not confirmed True, so an UNKNOWN counts,
    and the recorded ``None`` keeps unknown distinguishable from a confirmed
    ``False`` everywhere downstream: a caller must never render "this model
    cannot do X" from a None.

    With *ignore_unknown*, an unknown capability is not a gap unless the
    request cannot be answered without it (``_REQUIRED_TO_ANSWER``); only a
    confirmed ``False`` is. Passing *name* as None still gaps every need."""
    gaps: dict[str, Optional[bool]] = {}
    known = known or {}
    if name is None:
        return {c: None for c in needs.capabilities}
    for cap in needs.capabilities:
        if known.get(cap) is True:
            continue
        state = caps.model_capability(name, cap, reg=reg, dir_cache=dir_cache)
        if state is True:
            continue
        if state is None and ignore_unknown and cap not in _REQUIRED_TO_ANSWER:
            continue
        gaps[cap] = state
    if needs.min_context is not None:
        # Context is the one need that gaps ONLY on a confirmed shortfall, never
        # on an unknown, and the asymmetry with the capabilities above is
        # deliberate. Those were REQUESTED, so an unconfirmed model does not
        # satisfy a stated requirement. This one is DERIVED from the prompt's
        # size, and an unknown window is the normal state of an entry nobody has
        # measured; treating it as a gap would manufacture a shortfall out of an
        # absence of evidence and re-route almost every request on a registry
        # that predates these fields.
        ctx = caps.model_context_length(name, reg=reg)
        if ctx is not None and ctx < needs.min_context:
            gaps[caps.CONTEXT_LENGTH] = False
    return gaps


def capable_models(needs: CapabilityNeeds, *, exclude: Optional[str] = None,
                   reg: Optional[dict] = None) -> list[str]:
    """The installed chat models confirmed to meet *needs*, *exclude* left out,
    by name. A listing only: it does not rank by fit and chooses nothing."""
    reg = caps._registry._mm.load_registry() if reg is None else reg
    if not isinstance(reg, dict):
        return []
    dir_cache: dict = {}
    return sorted(n for n in reg
                  if n != exclude and _model_satisfies(n, needs, reg, dir_cache))


def plan_route(current: Optional[str], needs: CapabilityNeeds, *,
               pinned: bool, fit: FitAssessor, resident: Sequence[str] = (),
               reg: Optional[dict] = None,
               current_known: Optional[dict[str, bool]] = None,
               skip: Union[Mapping[str, SkippedCandidate],
                           Callable[[], Mapping[str, SkippedCandidate]], None] = None,
               mode: str = AUTOSWITCH_AUTO) -> RoutingDecision:
    """Decide which model should answer a request needing *needs*.

    *current* is the model that would answer if nothing changed. *pinned* says
    the user named it explicitly, which makes the choice fixed: the returned
    decision still describes the gap, and ``resolved`` still equals *current*.

    *resident* is the models already loaded, preferred among equally qualified
    candidates so routing does not evict a perfectly good model to load an
    equivalent one.

    *mode* is the autoswitch mode (``AUTOSWITCH_MODES``; an unrecognised value
    reads as ``auto``) and applies to an unpinned request only.
    ``image`` drops every need except vision and audio input, so only an image
    or audio clip the current model cannot read moves the request. For ``off``, ``image``,
    ``ask``, ``loaded`` and ``auto`` an unknown capability on *current* (other
    than vision and audio input) is not a gap, so only a confirmed absence moves the request;
    ``eager`` also moves it on an unknown. ``off`` never moves it. ``ask``
    plans as ``auto`` but leaves ``resolved`` as *current* and names the model
    it would have used in ``suggested``. ``loaded`` considers only *resident*
    models. A pinned request still reports the unknown.

    *current_known* maps a capability to True when the live engine behind
    *current* is confirmed to have it (for example a loaded model accepting
    images through a projector the registry does not record), so that need is
    not a gap.

    Only chat LLMs whose file is not recorded missing are candidates.

    *skip* maps a model name to why it must not be tried: a model in it is
    left out of the candidates, is never chosen, and is reported in the
    decision's ``skipped`` when it would otherwise have qualified. It may be
    a callable returning that mapping, called only once a request that is not
    pinned has a gap.

    When no model meets every need, a model is still chosen when the current
    one cannot take the request at all (an image or audio clip it cannot read, a confirmed
    context shortfall): the candidates are the models that meet those needs, the
    ones meeting more of the rest first, and ``unmet`` names what the chosen one
    lacks.

    *fit* says how each candidate would run here (``routing_fit.assess``, or
    ``fit_resident_only`` for a caller that cannot size a load). It is called
    at most once, with the candidates that meet the needs. It is required: no
    caller can rank without it.

    Ranking: candidates usable without asking (``Fit.needs_ask`` False) first,
    then the fit class, then (when no model meets every need) the ones meeting
    more of the other needs, then already resident, then the smaller load,
    then the larger confirmed context window, then name, so the result is
    deterministic. When the best candidate needs asking, the decision keeps
    *current*, names it in ``suggested`` with ``ask_reason`` and leaves
    ``candidates`` empty."""
    mode = coerce_autoswitch_mode(mode) or AUTOSWITCH_AUTO
    if mode == AUTOSWITCH_IMAGE and not pinned:
        needs = CapabilityNeeds(
            capabilities=tuple(c for c in needs.capabilities
                               if c in _REQUIRED_TO_ANSWER))

    # Before the registry read, not after: a request that states no needs is the
    # common case and must not pay for a read it cannot use.
    if needs.is_empty():
        return RoutingDecision(current=current, resolved=current, pinned=pinned,
                               needs=needs, policy=mode)

    reg = caps._registry._mm.load_registry() if reg is None else reg
    if not isinstance(reg, dict):
        reg = {}
    dir_cache: dict = {}

    gaps = _current_gaps(current, needs, reg, dir_cache, current_known,
                         ignore_unknown=not pinned and mode != AUTOSWITCH_EAGER)
    if not gaps:
        return RoutingDecision(current=current, resolved=current, pinned=pinned,
                               needs=needs, policy=mode)

    if pinned:
        # The gap is reported so the caller can surface it. Nothing here may act
        # on it: resolved stays the model the user asked for.
        return RoutingDecision(current=current, resolved=current, pinned=True,
                               needs=needs, gaps=gaps, policy=mode)

    if mode == AUTOSWITCH_OFF:
        return RoutingDecision(current=current, resolved=current, pinned=False,
                               needs=needs, gaps=gaps, policy=mode)

    decision = _plan_unpinned(current, needs, gaps, reg, dir_cache, resident,
                              skip, fit, only_resident=mode == AUTOSWITCH_LOADED)
    decision = replace(decision, policy=mode)
    if mode == AUTOSWITCH_ASK and decision.routed:
        return replace(decision, resolved=current, suggested=decision.resolved,
                       candidates=(),
                       candidate_unmet=({decision.resolved: decision.unmet}
                                        if decision.unmet else {}))
    return decision


def _plan_unpinned(current, needs, gaps, reg, dir_cache, resident, skip, fit,
                   only_resident: bool) -> RoutingDecision:
    """The decision for an unpinned request whose current model has *gaps*:
    the best other model, a suggestion when the best one needs the user's yes,
    or *current* kept with every gap unmet. With *only_resident*, only a model
    in *resident* is a candidate."""
    resident_set = set(resident)
    skip = (skip() if callable(skip) else skip) or {}

    def split_skipped(names):
        usable = [n for n in names if n not in skip]
        return usable, tuple(skip[n] for n in sorted(names) if n in skip)

    def eligible(n: str) -> bool:
        return n != current and (not only_resident or n in resident_set)

    errors: list[str] = []

    def ranked(names, extra=lambda n: 0):
        fits = dict(fit(list(names)))
        for n in names:
            fits.setdefault(n, Fit(FIT_UNSIZED))
        broken = [n for n in names if fits[n].error]
        errors.extend(f"{n}: {fits[n].error}" for n in broken)
        names = [n for n in names if not fits[n].error]

        def key(n: str):
            f = fits[n]
            ctx = caps.model_context_length(n, reg=reg) or 0
            return (f.needs_ask, f.cls, extra(n), 0 if n in resident_set else 1,
                    f.load_bytes, -ctx, n)
        return sorted(names, key=key), {n: fits[n] for n in names}

    def decide(order, fits, skipped, unmet_of=None):
        if not order:
            return RoutingDecision(current=current, resolved=current, pinned=False,
                                   needs=needs, gaps=gaps, unmet=tuple(sorted(gaps)),
                                   skipped=skipped, load_errors=tuple(errors),
                                   fits=fits)
        usable = tuple(n for n in order if not fits[n].needs_ask)
        unmet_of = unmet_of or {}
        if usable:
            return RoutingDecision(
                current=current, resolved=usable[0], pinned=False, needs=needs,
                gaps=gaps, unmet=unmet_of.get(usable[0], ()), candidates=usable,
                candidate_unmet={n: unmet_of[n] for n in usable if n in unmet_of},
                skipped=skipped, fits=fits)
        best = order[0]
        return RoutingDecision(
            current=current, resolved=current, pinned=False, needs=needs, gaps=gaps,
            unmet=tuple(sorted(gaps)), skipped=skipped, suggested=best,
            candidate_unmet={best: unmet_of[best]} if best in unmet_of else {},
            ask_reason=fits[best].ask_reason(), fits=fits)

    qualified, skipped = split_skipped(
        [n for n in reg
         if eligible(n) and _model_satisfies(n, needs, reg, dir_cache)])
    if qualified:
        order, fits = ranked(qualified)
        return decide(order, fits, skipped)

    required = CapabilityNeeds(
        capabilities=tuple(c for c in needs.capabilities if c in _REQUIRED_TO_ANSWER),
        min_context=needs.min_context)
    optional = tuple(c for c in needs.capabilities if c not in _REQUIRED_TO_ANSWER)
    cannot_take = (any(c in gaps for c in required.capabilities)
                   or caps.CONTEXT_LENGTH in gaps)
    if cannot_take and optional:
        def has(n: str, cap: str) -> bool:
            return caps.model_capability(n, cap, reg=reg, dir_cache=dir_cache) is True

        partial, partial_skipped = split_skipped(
            [n for n in reg
             if eligible(n) and _model_satisfies(n, required, reg, dir_cache)])
        skipped = partial_skipped
        if partial:
            lacks = {n: tuple(sorted(c for c in optional if not has(n, c)))
                     for n in partial}
            order, fits = ranked(partial, extra=lambda n: len(lacks[n]))
            return decide(order, fits, skipped, lacks)

    return RoutingDecision(current=current, resolved=current, pinned=False,
                           needs=needs, gaps=gaps, unmet=tuple(sorted(gaps)),
                           skipped=skipped)
