# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional samplers in ``localm run``: the ``--sampler`` option, the
``/sampler`` command and the line that says what was not used.

The samplers of a chat are one dict of the values the user gave (``given``: names of
``sampler_values.VALUES`` and ``min_p``). A sampler that is in it counts instead of
the one saved in Settings, all its values included."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Optional

from localm.inference import samplers
from localm.inference.samplers import FAMILIES, MIN_P, OFF, START, VALUES
from localm.inference.saved_samplers import reply_options, saved_values

LABELS = {
    "dry": "DRY", "xtc": "XTC", MIN_P: "Min-p", "dynatemp": "Dynamic temperature",
    "typical": "Typical-p", "top_n_sigma": "Top-n-sigma", "mirostat": "Mirostat",
    "adaptive": "Adaptive-p",
}
DOES = {
    "dry": "stops repeated phrases", "xtc": "less predictable wording",
    MIN_P: "drops words far less likely than the best one",
    "dynatemp": "more random only where the model is unsure",
    "typical": "keeps words of ordinary likelihood",
    "top_n_sigma": "keeps only the clearly most likely words",
    "mirostat": "holds the surprise level steady",
    "adaptive": "prefers words of a chosen likelihood",
}
_WHY = {
    samplers.TEMPERATURE_ZERO: "the temperature is 0, so the most likely word always wins",
    samplers.CODING: "values from Settings are not used for code",
    samplers.FORMAT: "values from Settings are not used for a reply bound to a format",
    samplers.MODEL: "not possible with this model",
    samplers.RUNTIME: "not possible with the installed llama.cpp runtime; run "
                      "'localm setup-llama --force'",
    samplers.OLDER_PEER: "the localm that answered is too old",
}
_OFF_WORDS = ("off", "none", "no")


def _family(name: str) -> str:
    """The sampler *name* stands for: its own name, or one of its values' names.
    Raises ValueError for an unknown one."""
    name = name.strip().lower().replace("-", "_")
    name = {"typical_p": "typical", "dynamic_temperature": "dynatemp",
            "adaptive_p": "adaptive"}.get(name, name)
    if name in LABELS:
        return name
    found = samplers.family_of(name)
    if found is None:
        raise ValueError(f"There is no sampler called {name!r}. "
                         f"Choose one of: {', '.join(LABELS)}.")
    return found


def change(given: Mapping[str, Any], spec: str,
           saved: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """*given* after *spec*: ``NAME`` (on), ``NAME=off`` or ``NAME=VALUE``, a space
    in place of ``=`` allowed. NAME is a sampler (``dry``) or one of its values
    (``dry_base``). A sampler that gets switched on starts with its *saved* values,
    or the start value where those leave it off. Raises ValueError with what to do."""
    name, text = (re.split(r"\s*=\s*|\s+", spec.strip(), maxsplit=1) + [""])[:2]
    text = text.strip()
    family = _family(name)
    stored = saved_values() if saved is None else saved
    if family == MIN_P:
        value = given.get(MIN_P) or stored[MIN_P] or START[MIN_P]
        if text.lower() in _OFF_WORDS:
            value = 0.0
        elif text and text.lower() != "on":
            value = _checked(MIN_P, text)
        return {**given, MIN_P: value}
    switch = FAMILIES[family]
    field = name.strip().lower().replace("-", "_")
    field = field if field in VALUES else switch
    out = {k: v for k, v in given.items() if samplers.family_of(k) != family}
    if text.lower() in _OFF_WORDS:
        if field != switch:
            raise ValueError(f"{field} needs a value. To switch {LABELS[family]} off: "
                             f"{family}=off")
        return {**out, switch: OFF[switch]}
    values = {k: given.get(k, stored[k]) for k, v in VALUES.items() if v.family == family}
    if not _strong(family, values[switch]):
        values[switch] = stored[switch] if _strong(family, stored[switch]) else START[switch]
    if text and text.lower() != "on":
        values[field] = _checked(field, text)
        if not _strong(family, values[switch]):
            return {**out, switch: OFF[switch]}
    stops = samplers.SWITCHED_OFF_BY.get(family)
    if stops and stops != field and family not in samplers.families_in_use(values):
        values[stops] = START[stops]
    out.update(values)
    try:
        samplers.resolve({k: v for k, v in out.items() if k != MIN_P}, temperature=1.0)
    except samplers.SamplerConflictError:
        other = "mirostat" if family != "mirostat" else next(
            f for f in samplers.families_in_use(out) if f in samplers.NOT_WITH_MIROSTAT)
        raise ValueError(f"{LABELS[family]} cannot run together with {LABELS[other]}. "
                         f"Switch that off first: {other}=off") from None
    return out


def _strong(family: str, value: Any) -> bool:
    """Whether *value* as its main value switches *family* on."""
    return family in samplers.families_in_use({FAMILIES[family]: value})


def _checked(name: str, text: str) -> Any:
    try:
        return samplers.checked(name, text)
    except ValueError as e:
        raise ValueError(f"{name} {e}") from None


def turn_options(gen_opts: Mapping[str, Any], engine) -> tuple[dict, dict]:
    """``(options, report)``: the arguments of ``chat_stream`` for one reply, from
    *gen_opts* with its ``samplers`` and ``thinking`` (what the user gave), and what is known of them
    before the reply. For an engine in this process the values of Settings are added
    here; a server adds them itself (``saved_samplers.reply_options``)."""
    options = dict(gen_opts)
    added, found = reply_options(engine, options.pop("samplers", None),
                                 temperature=options.get("temperature"),
                                 thinking=options.pop("thinking", None))
    options.update(added)
    return options, {} if found is None else {"used": list(found.used),
                                              "skipped": found.skipped}


def reported(engine, before: dict, given: Mapping[str, Any]) -> dict:
    """What became of the samplers of the reply *engine* just gave: *before*
    (``turn_options``), or a server's own report. A server that reports nothing about
    samplers the user switched on is too old for them."""
    if before:
        return before
    report = getattr(engine, "sampler_report", None)
    if isinstance(report, dict):
        return report
    return {"used": [], "skipped": dict.fromkeys(
        samplers.families_in_use(given), samplers.OLDER_PEER)}


def why(reason: str) -> str:
    """The words for a *reason* of a sampler report."""
    if reason in LABELS:
        return f"not possible together with {LABELS[reason]}"
    return _WHY.get(reason) or f"switched off by {reason}"


def unused_line(report: Mapping[str, Any]) -> Optional[str]:
    """One line naming the samplers of *report* that were not used and why, or None."""
    skipped = {k: v for k, v in (report.get("skipped") or {}).items() if k in LABELS}
    if not skipped:
        return None
    names: dict[str, list[str]] = {}
    for name, reason in skipped.items():
        names.setdefault(reason, []).append(LABELS[name])
    return "not used: " + "; ".join(
        f"{', '.join(labels)} ({why(reason)})" for reason, labels in names.items())


def listing(given: Mapping[str, Any], report: Optional[Mapping[str, Any]] = None,
            saved: Optional[Mapping[str, Any]] = None) -> list[str]:
    """The lines of ``/sampler``: what is on, where it comes from and what the last
    reply did with it, then what else there is."""
    stored = dict(saved_values() if saved is None else saved)
    lines, on = [], set()
    named = {samplers.family_of(k) for k in given}
    skipped = (report or {}).get("skipped") or {}
    for source, values in (("this chat", given), ("Settings", stored)):
        found = {f: v for f, v in samplers.families_in_use(values).items()
                 if source == "this chat" or f not in named}
        if values.get(MIN_P) is not None and (source == "this chat" or MIN_P not in given):
            found[MIN_P] = {MIN_P: values[MIN_P]}
        for family, fields in found.items():
            on.add(family)
            shown = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}"
                              for k, v in fields.items())
            if fields.get(MIN_P) == 0:
                shown += " (no cut)"
            note = f"; not used in the last reply: {why(skipped[family])}" if family in skipped else ""
            lines.append(f"{LABELS[family]} ({source}): {shown}{note}")
        for family, stops in samplers.switched_off(values, found).items():
            if source == "this chat" or family not in named:
                on.add(family)
                lines.append(f"{LABELS[family]} ({source}): off, {stops}={values[stops]} "
                             f"switches that off; /sampler {stops}={START[stops]}")
    if not lines:
        lines.append("No optional sampler is on.")
    lines.append("Switch on with /sampler NAME, off with /sampler NAME off, "
                 "change with /sampler NAME=VALUE:")
    lines += [f"  {name:<12} {DOES[name]}" for name in LABELS if name not in on]
    return lines


def saved_note(name: str) -> Optional[str]:
    """What to add when the setting *name* was just saved: that its sampler is still
    off, or that a saved mirostat keeps others from being used. None otherwise."""
    stored = saved_values()
    found = samplers.resolve({}, temperature=1.0, saved=stored)
    family = samplers.family_of(name)
    if family is not None and name != FAMILIES[family] and (
            not _strong(family, stored[FAMILIES[family]])):
        return (f"{LABELS[family]} is off. Switch it on with: localm config "
                f"{FAMILIES[family]} {START[FAMILIES[family]]}")
    return unused_line({"skipped": found.skipped})
