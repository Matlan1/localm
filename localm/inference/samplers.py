# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional samplers: DRY, XTC, typical, top-n-sigma, adaptive-p, mirostat
and dynamic temperature.

``VALUES`` is the one list of their request fields, with the names and default
values of llama.cpp's server. Fields that work together form a family
(``FAMILIES``); every family is off by default. ``resolve`` turns the fields of
a request into the complete values of the families that are in use, and names
each one that has no effect with the reason.

Pure Python: no engine, no web framework, no native library."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

INT32_MAX = 2147483647
MAX_BREAKERS = 64
MAX_BREAKER_BYTES = 40
# Entries a list of breakers may have, repeats included.
MAX_BREAKER_ENTRIES = 1024
DRY_BREAKERS = ("\n", ":", '"', "*")
DRY_BASE = 1.75

# Look back over the model's whole context window (``dry_penalty_last_n``).
WHOLE_WINDOW = -1


@dataclass(frozen=True)
class Value:
    """One request field: its family, its default, and its inclusive limits
    (None for no limit)."""
    family: str
    default: Any
    low: Optional[float] = None
    high: Optional[float] = None


VALUES: dict[str, Value] = {
    "dry_multiplier": Value("dry", 0.0, 0.0),
    "dry_base": Value("dry", DRY_BASE),
    "dry_allowed_length": Value("dry", 2, 0, INT32_MAX),
    "dry_penalty_last_n": Value("dry", 64, WHOLE_WINDOW, INT32_MAX),
    "dry_sequence_breakers": Value("dry", list(DRY_BREAKERS)),
    "top_n_sigma": Value("top_n_sigma", -1.0),
    "typical_p": Value("typical", 1.0, 0.0, 1.0),
    "xtc_probability": Value("xtc", 0.0, 0.0, 1.0),
    "xtc_threshold": Value("xtc", 0.1, 0.0, 1.0),
    "dynatemp_range": Value("dynatemp", 0.0, 0.0),
    "dynatemp_exponent": Value("dynatemp", 1.0, 0.0),
    "adaptive_target": Value("adaptive", -1.0, None, 1.0),
    "adaptive_decay": Value("adaptive", 0.9, 0.0, 0.99),
    "mirostat": Value("mirostat", 0, 0, 2),
    "mirostat_tau": Value("mirostat", 5.0, 0.0),
    "mirostat_eta": Value("mirostat", 0.1, 0.0),
}

NAMES = tuple(VALUES)

# Each family with the field that switches it on.
FAMILIES: dict[str, str] = {
    "dry": "dry_multiplier", "top_n_sigma": "top_n_sigma", "typical": "typical_p",
    "xtc": "xtc_probability", "dynatemp": "dynatemp_range",
    "adaptive": "adaptive_target", "mirostat": "mirostat",
}

# The value that switches each family off, as a request would send it.
OFF = {name: VALUES[name].default for name in FAMILIES.values()}

# Families that cannot run with mirostat, which picks the word by itself.
_NOT_WITH_MIROSTAT = ("top_n_sigma", "typical", "xtc", "dynatemp", "adaptive")

# Why something set has no effect (``Resolution.skipped``).
TEMPERATURE_ZERO = "temperature"
MIROSTAT_ON = "mirostat"
# (family, its field that switches it off although the main one is on)
_SWITCHED_OFF_BY = {"dry": "dry_penalty_last_n", "xtc": "xtc_threshold"}
OLDER_PEER = "peer"


class SamplerConflictError(ValueError):
    """Two samplers of one request that cannot run together; the message names
    both fields and what to do."""


@dataclass(frozen=True)
class Resolution:
    """What the sampler fields of a request come to. *values* holds every field
    of each family in use, *used* those families in chain order, *skipped* the
    names that were set and have no effect, each with its reason: ``temperature``,
    ``mirostat``, ``peer``, or the field whose value switches the family off."""
    values: dict[str, Any] = field(default_factory=dict)
    used: tuple[str, ...] = ()
    skipped: dict[str, str] = field(default_factory=dict)

    def header(self) -> dict[str, str]:
        """``{"X-Localm-Samplers": <compact ASCII JSON>}`` with ``used`` and
        ``skipped``, or ``{}`` when there is nothing to report."""
        if not self.used and not self.skipped:
            return {}
        return {HEADER: json.dumps({"used": list(self.used), "skipped": self.skipped},
                                   separators=(",", ":"))}


HEADER = "X-Localm-Samplers"


def breakers_problem(breakers: Any) -> Optional[str]:
    """What is wrong with a ``dry_sequence_breakers`` value, or None."""
    if not isinstance(breakers, (list, tuple)):
        return "must be a list of texts"
    if len(breakers) > MAX_BREAKER_ENTRIES:
        return f"can hold at most {MAX_BREAKER_ENTRIES} texts"
    if len(set(map(str, breakers))) > MAX_BREAKERS:
        return f"can hold at most {MAX_BREAKERS} different texts"
    for text in breakers:
        if not isinstance(text, str) or not text or "\0" in text:
            return "must hold texts that are not empty and have no zero character"
        if len(text.encode("utf-8", "surrogatepass")) > MAX_BREAKER_BYTES:
            return f"holds a text longer than {MAX_BREAKER_BYTES} bytes"
        if any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            return "holds a text that is not valid Unicode"
    return None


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
            truncation: Optional[Mapping[str, Any]] = None) -> Resolution:
    """The samplers a request comes to.

    *requested* maps names of ``VALUES`` to the values sent (None counts as not
    sent), *temperature* is the one the reply is generated with, and
    *truncation* holds the ``top_k``, ``top_p`` and ``min_p`` the request set.

    DRY that looks back over 0 tokens and XTC with a threshold above 0.5 are off.
    At temperature 0 the most likely word always wins, so only DRY is in use.
    With mirostat, ``top_k``, ``top_p`` and ``min_p`` have no effect. Raises
    :class:`SamplerConflictError` for mirostat together with a family that
    cannot run beside it."""
    families = families_in_use(requested)
    if "mirostat" in families:
        for other in _NOT_WITH_MIROSTAT:
            if other in families:
                name = FAMILIES[other]
                raise SamplerConflictError(
                    f"mirostat and {name} cannot be used together, because mirostat "
                    f"chooses the words by itself. Send mirostat: 0 or "
                    f"{name}: {OFF[name]:g}.")
    skipped = {family: name for family, name in _SWITCHED_OFF_BY.items()
               if family not in families and (requested.get(FAMILIES[family]) or 0) > 0}
    if temperature <= 0:
        for family in [f for f in families if f != "dry"]:
            del families[family]
            skipped[family] = TEMPERATURE_ZERO
    elif "mirostat" in families:
        cut = truncation or {}
        for name, neutral in (("top_k", lambda v: v <= 0), ("top_p", lambda v: v >= 1),
                              ("min_p", lambda v: v <= 0)):
            if cut.get(name) is not None and not neutral(cut[name]):
                skipped[name] = MIROSTAT_ON
    values = {name: v for family in families.values() for name, v in family.items()}
    return Resolution(values, tuple(families), skipped)


def without_unused_companions(data: Mapping[str, Any]) -> dict[str, Any]:
    """*data*, the raw fields of a request, without the companion fields of every
    family that its main field leaves off, whatever their values are."""
    out = dict(data)
    for family, switch in FAMILIES.items():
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
