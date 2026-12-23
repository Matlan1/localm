# SPDX-License-Identifier: AGPL-3.0-or-later
"""The optional samplers' values: names, defaults, limits, and how one is checked.

``VALUES`` lists the request fields with the names and default values of
llama.cpp's server; ``FAMILIES`` groups those that work together. The settings of
the same names start from ``SAVED_DEFAULTS``. What a request makes of them is in
``localm.inference.samplers``."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Optional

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
MIN_P = "min_p"
_MIN_P_VALUE = Value(MIN_P, None, 0.0, 1.0)

# Each family with the field that switches it on.
FAMILIES: dict[str, str] = {
    "dry": "dry_multiplier", "top_n_sigma": "top_n_sigma", "typical": "typical_p",
    "xtc": "xtc_probability", "dynatemp": "dynatemp_range",
    "adaptive": "adaptive_target", "mirostat": "mirostat",
}

# The value that switches each family off, as a request would send it.
OFF = {name: VALUES[name].default for name in FAMILIES.values()}

# What each value starts with when a person adds its sampler in localm's own chat.
START: dict[str, Any] = {
    "dry_multiplier": 0.8, "dry_base": DRY_BASE, "dry_allowed_length": 2,
    "dry_penalty_last_n": 1024, "dry_sequence_breakers": list(DRY_BREAKERS),
    "top_n_sigma": 1.0, "typical_p": 0.95, "xtc_probability": 0.5, "xtc_threshold": 0.1,
    "dynatemp_range": 0.5, "dynatemp_exponent": 1.0, "adaptive_target": 0.55,
    "adaptive_decay": 0.9, "mirostat": 2, "mirostat_tau": 5.0, "mirostat_eta": 0.1,
    MIN_P: 0.05,
}

# The settings of the same names: every sampler off, its other values ready to use.
# ``min_p`` None leaves min-p to the model's own chain.
SAVED_DEFAULTS: dict[str, Any] = {**START, **OFF, MIN_P: None}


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


def checked(name: str, raw: Any) -> Any:
    """*raw*, a value or its text form, as the value of the field *name*. Raises
    ValueError saying what is wrong with it. Breakers may be given as a JSON list."""
    if name == "dry_sequence_breakers":
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, RecursionError):
                raise ValueError('must be a JSON list of texts, for example '
                                 '["\\n", "."]') from None
        problem = breakers_problem(raw)
        if problem:
            raise ValueError(problem)
        return list(dict.fromkeys(raw))
    limits = _MIN_P_VALUE if name == MIN_P else VALUES[name]
    whole = isinstance(limits.default, int)
    try:
        if isinstance(raw, bool):
            raise ValueError
        number = float(raw)
        if not math.isfinite(number) or (whole and not number.is_integer()):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"must be a {'whole ' if whole else ''}number, "
                         f"not {str(raw)[:40]!r}") from None
    if limits.low is not None and number < limits.low:
        raise ValueError(f"must be {limits.low:g} or more")
    if limits.high is not None and number > limits.high:
        raise ValueError(f"must be {limits.high:g} or less")
    return int(number) if whole else number
