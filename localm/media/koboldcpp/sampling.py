# SPDX-License-Identifier: AGPL-3.0-or-later
"""Steps, CFG and shift an ACE-Step 1.5 song gets when none are chosen: those of the kind of
diffusion model that runs, the fast turbo one or a full one (base, SFT)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

TURBO = {"steps": 8, "cfg": 1.0, "shift": 3.0}
FULL = {"steps": 50, "cfg": 7.0, "shift": 3.0}
# Each value's name in KoboldCpp's request.
REQUEST_KEYS = {"steps": "inference_steps", "cfg": "guidance_scale", "shift": "shift"}


def turbo_by_name(text: str) -> Optional[bool]:
    """Whether a file or model name says turbo (True), base or SFT (False), or neither
    (None)."""
    text = text.lower()
    if "turbo" in text:
        return True
    return False if "base" in text or "sft" in text else None


def is_turbo(path, name: str = "") -> Optional[bool]:
    """Whether the ACE-Step 1.5 GGUF at *path* is a turbo model: by its ``acestep.is_turbo``,
    else the ``is_turbo`` of its ``acestep.config_json``, else its file name and *name*
    (:func:`turbo_by_name`). None when none of them says. Never raises."""
    from .convert15 import read_gguf
    try:
        meta = read_gguf(path)[0]
        said = meta.get("acestep.is_turbo")
        if said is None:
            said = json.loads(meta.get("acestep.config_json") or "{}").get("is_turbo")
        if said is not None:
            return bool(said)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
        pass
    return turbo_by_name(f"{Path(path).name} {name}")


def values_for(turbo: Optional[bool]) -> dict:
    """``{"steps", "cfg", "shift"}`` for a turbo model, a full one (False), or one that does
    not say (None: the turbo values)."""
    return dict(FULL if turbo is False else TURBO)


def fill(request: dict, dit, name: str = "") -> str:
    """Put the values of the diffusion model *dit* into *request* where it has none, and
    return the job-output line that names what the song uses."""
    turbo = is_turbo(dit, name)
    for key, value in values_for(turbo).items():
        request.setdefault(REQUEST_KEYS[key], value)
    if turbo is None:
        kind = "the file does not say whether it is a turbo model"
    else:
        kind = "a turbo model" if turbo else "a base or SFT model"
    return (f"{request['inference_steps']} steps, CFG {request['guidance_scale']:g}, shift "
            f"{request['shift']:g} ({kind}).")
