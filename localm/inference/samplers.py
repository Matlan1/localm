# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional samplers: DRY, XTC, typical, top-n-sigma, adaptive-p, mirostat
and dynamic temperature.

``localm.sampler_values`` is the one list of their request fields. Fields that
work together form a family (``FAMILIES``); every family is off by default.
``resolve`` turns the fields of a request into the complete values of the families
that are in use, and names each one that has no effect with the reason.

Pure Python: no engine, no web framework, no native library."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from localm.sampler_values import (
    DRY_BASE, DRY_BREAKERS, FAMILIES, INT32_MAX, MAX_BREAKERS, MIN_P, NAMES, OFF,
    SAVED_DEFAULTS, START, VALUES, WHOLE_WINDOW, Value, breakers_problem, checked,
)

__all__ = [
    "DRY_BASE", "DRY_BREAKERS", "FAMILIES", "INT32_MAX", "MAX_BREAKERS", "MIN_P", "NAMES",
    "OFF", "SAVED_DEFAULTS", "START", "VALUES", "WHOLE_WINDOW", "Value", "breakers_problem",
    "checked",
]

# The order a report names the samplers in.
_REPORT_ORDER = ("dry", "top_n_sigma", "typical", MIN_P, "xtc", "dynatemp", "adaptive",
                 "mirostat")

# Families that cannot run with mirostat, which picks the word by itself.
NOT_WITH_MIROSTAT = ("top_n_sigma", "typical", "xtc", "dynatemp", "adaptive")

# Why something set has no effect (``Resolution.skipped``).
TEMPERATURE_ZERO = "temperature"
MIROSTAT_ON = "mirostat"
# (family, its field that switches it off although the main one is on)
SWITCHED_OFF_BY = {"dry": "dry_penalty_last_n", "xtc": "xtc_threshold"}
OLDER_PEER = "peer"
CODING = "coding"
FORMAT = "format"
MODEL = "model"
RUNTIME = "runtime"


class SamplerConflictError(ValueError):
    """Two samplers of one request that cannot run together; the message names
    both fields and what to do."""


@dataclass(frozen=True)
class Resolution:
    """What the sampler fields of a request come to. *values* holds every field
    of each family in use, *used* those families in chain order, *skipped* the
    names that were set and have no effect, each with its reason: ``temperature``,
    ``peer``, ``coding`` (a saved value, on a coding request), ``format`` (a saved
    value, on a reply bound to a format), ``model`` or ``runtime`` (cannot run it),
    the family it cannot run beside, or the field whose value switches it off.
    *min_p* is the min-p to generate with, None when none was set; it is named in
    *used* and *skipped* as ``min_p``."""
    values: dict[str, Any] = field(default_factory=dict)
    used: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)
    min_p: Optional[float] = None

    def without(self, names: Mapping[str, str]) -> Resolution:
        """The same without the families (or ``min_p``) *names* maps to the reason
        they are left out for."""
        values = {name: v for name, v in self.values.items() if family_of(name) not in names}
        return Resolution(values, tuple(f for f in self.used if f not in names),
                          {**self.skipped, **names}, None if MIN_P in names else self.min_p)

    def options(self) -> dict[str, Any]:
        """The ``samplers`` and ``min_p`` arguments of ``Engine.chat_stream``, without
        those that are not set."""
        return {**({"samplers": self.values} if self.values else {}),
                **({} if self.min_p is None else {MIN_P: self.min_p})}

    def header(self) -> dict[str, str]:
        """``{"X-Localm-Samplers": <compact ASCII JSON>}`` with ``used`` and
        ``skipped``, or ``{}`` when there is nothing to report."""
        if not self.used and not self.skipped:
            return {}
        return {HEADER: json.dumps({"used": list(self.used), "skipped": self.skipped},
                                   separators=(",", ":"))}


HEADER = "X-Localm-Samplers"


def families_in_use(requested: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Each family that *requested* switches on, in chain order, with all its
    values: the requested ones, each breaker once in the order given, and the
    defaults for the rest."""
    out: dict[str, dict[str, Any]] = {}
    for family in FAMILIES:
        values = {}
        for name, value in VALUES.items():
            if value.family == family:
                given = requested.get(name)
                if name == "dry_sequence_breakers" and given is not None:
                    given = list(dict.fromkeys(given))
                values[name] = value.default if given is None else given
        if _is_on(family, values):
            if family == "dry" and not values["dry_base"] >= 1.0:
                values["dry_base"] = DRY_BASE
            out[family] = values
    return out


def _is_on(family: str, values: Mapping[str, Any]) -> bool:
    if family == "dry":
        return values["dry_multiplier"] > 0 and values["dry_penalty_last_n"] != 0
    if family == "xtc":
        return values["xtc_probability"] > 0 and values["xtc_threshold"] <= 0.5
    if family == "typical":
        return values["typical_p"] < 1
    if family == "adaptive":
        return values["adaptive_target"] >= 0
    return values[FAMILIES[family]] > 0


def resolve(requested: Mapping[str, Any], *, temperature: float,
            truncation: Optional[Mapping[str, Any]] = None,
            saved: Optional[Mapping[str, Any]] = None) -> Resolution:
    """The samplers a request comes to.

    *requested* maps names of ``VALUES`` to the values sent (None counts as not
    sent), *temperature* is the one the reply is generated with, and
    *truncation* holds the ``top_k``, ``top_p`` and ``min_p`` the request set.
    *saved* holds values from Settings (``SAVED_DEFAULTS``). One counts only when the
    request names no value of its family; one that cannot run beside the others is
    left out and named.

    DRY that looks back over 0 tokens and XTC with a threshold above 0.5 are off.
    At temperature 0 the most likely word always wins, so only DRY is in use.
    With mirostat, ``top_k``, ``top_p`` and ``min_p`` have no effect. Raises
    :class:`SamplerConflictError` for mirostat together with a family that
    cannot run beside it."""
    families = families_in_use(requested)
    if "mirostat" in families:
        for other in NOT_WITH_MIROSTAT:
            if other in families:
                name = FAMILIES[other]
                raise SamplerConflictError(
                    f"mirostat and {name} cannot be used together, because mirostat "
                    f"chooses the words by itself. Send mirostat: 0 or "
                    f"{name}: {OFF[name]:g}.")
    skipped = switched_off(requested, families)
    named = {family_of(name) for name, value in requested.items() if value is not None}
    stored = {family: values for family, values in families_in_use(saved or {}).items()
              if family not in named}
    skipped.update({family: why for family, why in switched_off(saved or {}, stored).items()
                    if family not in named})
    skipped.update({family: FAMILIES[family] for family in families_in_use(saved or {})
                    if family in named and family not in families and family not in skipped
                    and requested.get(FAMILIES[family]) is None})
    beside = next((f for f in families if f in NOT_WITH_MIROSTAT), None)
    if beside is not None and stored.pop("mirostat", None):
        skipped["mirostat"] = beside
    if "mirostat" in families or "mirostat" in stored:
        for family in [f for f in stored if f in NOT_WITH_MIROSTAT]:
            del stored[family]
            skipped[family] = MIROSTAT_ON
    families = {f: (families | stored)[f] for f in FAMILIES if f in families or f in stored}
    cut = dict(truncation or {})
    if cut.get(MIN_P) is None:
        cut[MIN_P] = (saved or {}).get(MIN_P)
    min_p = cut[MIN_P]
    skipped.update(_without_effect(families, temperature, cut))
    for family in [f for f in families if f in skipped]:
        del families[family]
    values = {name: v for family in families.values() for name, v in family.items()}
    used = [*families, *([MIN_P] if min_p is not None and MIN_P not in skipped else [])]
    return Resolution(values, tuple(sorted(used, key=_REPORT_ORDER.index)), skipped, min_p)


def switched_off(given: Mapping[str, Any], families: Mapping[str, Any]) -> dict[str, str]:
    """The families *given* sets to a working strength that are off all the same,
    each with the field that switches it off."""
    return {family: name for family, name in SWITCHED_OFF_BY.items()
            if family not in families and (given.get(FAMILIES[family]) or 0) > 0}


def _without_effect(families: Mapping[str, Any], temperature: float,
                    cut: Mapping[str, Any]) -> dict[str, str]:
    """What has no effect at *temperature* or beside mirostat, with the reason."""
    skipped: dict[str, str] = {}
    if temperature <= 0:
        skipped = {family: TEMPERATURE_ZERO for family in families if family != "dry"}
        if cut.get(MIN_P):
            skipped[MIN_P] = TEMPERATURE_ZERO
    elif "mirostat" in families:
        for name, neutral in (("top_k", lambda v: v <= 0), ("top_p", lambda v: v >= 1),
                              (MIN_P, lambda v: v <= 0)):
            if cut.get(name) is not None and not neutral(cut[name]):
                skipped[name] = MIROSTAT_ON
    return skipped


def without_unused_companions(data: Mapping[str, Any]) -> dict[str, Any]:
    """*data*, the raw fields of a request, without the companion fields of every
    family that its main field leaves off, whatever their values are. A request that
    asks for the saved values keeps those of a family it does not name the main field
    of."""
    out = dict(data)
    options = data.get("sampler_options")
    use_saved = isinstance(options, dict) and bool(options.get("use_saved"))
    for family, switch in FAMILIES.items():
        if use_saved and data.get(switch) is None:
            continue
        if _leaves_off(family, data.get(switch)):
            for name, value in VALUES.items():
                if value.family == family and name != switch:
                    out.pop(name, None)
    return out


def _leaves_off(family: str, value: Any) -> bool:
    if value is None:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    if family == "typical":
        return number >= 1
    return number < 0 if family == "adaptive" else number <= 0


def report_in(chunk: Mapping[str, Any]) -> Optional[dict]:
    """The report a stream that opened early carries in *chunk*'s
    ``localm_headers``, or None."""
    headers = chunk.get("localm_headers")
    return report_from_header(headers.get(HEADER)) if isinstance(headers, dict) else None


def report_field(report: Optional[dict]) -> dict[str, dict]:
    """``{"localm_samplers": report}`` for the last object of a translated stream,
    or ``{}`` without a report."""
    return {"localm_samplers": report} if report else {}


def unreported_by_peer(requested: Mapping[str, Any]) -> Resolution:
    """What to report for a request another localm answered without saying what it
    did with the samplers *requested*: none was used."""
    return Resolution(skipped=dict.fromkeys(families_in_use(requested), OLDER_PEER))


def family_of(name: str) -> Optional[str]:
    """The family of the request field *name*, or None for another field."""
    value = VALUES.get(name)
    return value.family if value is not None else None


def switches(names: Iterable[str]) -> list[str]:
    """Those of the fields *names* that switch a family on, in chain order, or all
    of *names* when none does."""
    given = list(names)
    return [name for name in FAMILIES.values() if name in given] or given


def runtime_refusal(names: Iterable[str]) -> str:
    """The message for sampler fields the installed llama.cpp runtime cannot run."""
    fields = switches(names)
    listed = " and ".join(fields)
    return (f"{listed} cannot be used with the installed llama.cpp runtime. Run "
            f"'localm setup-llama --force' to install one that has "
            f"{'it' if len(fields) == 1 else 'them'}, or leave {listed} out.")


def report_from_header(raw: Any) -> Optional[dict]:
    """The object an ``X-Localm-Samplers`` header carries, or None."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None
