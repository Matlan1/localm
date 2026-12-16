# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sampling options of the ACE-Step v1 reference pipeline, validated."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

from . import V1Error, constants

SCHEDULERS = ("euler", "heun", "pingpong")
GUIDANCE_TYPES = ("apg", "cfg", "cfg_star")

GUIDED_ONLY = ("guidance_type", "guidance_decay", "min_guidance", "text_guidance", "lyric_guidance")
ERG_SWITCHES = ("erg_tag", "erg_lyric", "erg_diffusion")
_NUMBERS = ("steps", "guidance", "shift", "omega", "guidance_interval", "guidance_decay",
            "min_guidance", "text_guidance", "lyric_guidance", "lyrics_strength")


def guidance_window(steps: int, interval: float) -> tuple:
    """``(start, end)`` step indices of the guided span: the middle *interval* share of *steps*."""
    return int(steps * ((1 - interval) / 2)), int(steps * (interval / 2 + 0.5))


@dataclass(frozen=True)
class SamplerOptions:
    """Every text-to-music sampling input of the reference pipeline.

    ``steps`` is the number of sampling steps and ``guidance`` the guidance scale.
    ``scheduler`` is one of :data:`SCHEDULERS`, ``guidance_type`` one of
    :data:`GUIDANCE_TYPES`. Guidance runs on the middle ``guidance_interval`` share of
    the steps, its scale falling toward ``min_guidance`` by ``guidance_decay``.
    ``text_guidance`` and ``lyric_guidance`` above 1 switch to the double-condition
    guidance. The three ``erg_*`` switches weaken the unconditional branch's tag
    encoding, lyric encoding and transformer attention queries. ``oss_steps``, when not
    empty, replaces the evenly spaced schedule: the 1-based step numbers of a schedule of
    ``max(oss_steps)`` steps to run (euler and pingpong only)."""

    steps: int = constants.STEPS
    guidance: float = constants.GUIDANCE
    scheduler: str = "euler"
    guidance_type: str = "apg"
    shift: float = constants.SIGMA_SHIFT
    omega: float = 10.0
    guidance_interval: float = 0.5
    guidance_decay: float = 0.0
    min_guidance: float = 3.0
    text_guidance: float = 0.0
    lyric_guidance: float = 0.0
    lyrics_strength: float = 1.0
    erg_tag: bool = True
    erg_lyric: bool = True
    erg_diffusion: bool = True
    oss_steps: tuple = ()

    @property
    def double_condition(self) -> bool:
        """True when the text and lyric guidance scales both call for the double-condition guidance."""
        return self.text_guidance > 1.0 and self.lyric_guidance > 1.0

    @property
    def schedule_steps(self) -> int:
        """The number of steps the sampler runs: the step list's length, else ``steps``."""
        return len(self.oss_steps) if self.oss_steps else int(self.steps)

    @property
    def guidance_on(self) -> bool:
        """False when the guidance scale is 0 or 1, which turns guidance off for every step."""
        return float(self.guidance) not in (0.0, 1.0)

    @property
    def guided_span(self) -> tuple:
        """``(start, end)`` step indices of the steps that run guidance; empty when guidance is off."""
        if not self.guidance_on:
            return (0, 0)
        return guidance_window(self.schedule_steps, float(self.guidance_interval))

    def as_dict(self) -> dict:
        return asdict(self)

    def ignored_notes(self, given: dict, lyrics_blank: bool = False) -> dict:
        """``{field: sentence}`` for each value in *given* (the values the user set) that has no
        effect under the others (:meth:`inert_fields`), each sentence naming the value and why."""
        return {field: f"The {_LABELS[field]} you set has no effect {INERT_REASONS[rule]}."
                for field, rule in self.inert_fields(given, lyrics_blank).items()}

    def inert_fields(self, given: dict, lyrics_blank: bool = False) -> dict:
        """The fields in *given* (the values the user set) that the sampler would ignore
        under the other values, each mapped to its rule, a key of :data:`INERT_REASONS`.
        An ERG switch counts as set only when it is False; *lyrics_blank* is True when the
        song has no lyrics."""
        names = {k for k, v in given.items() if k not in ERG_SWITCHES or v is False}
        start, end = self.guided_span
        out: dict = {}

        def mark(fields, rule):
            for field in fields:
                if field in names and field not in out:
                    out[field] = rule

        if lyrics_blank:
            mark(("lyrics_strength",), "lyrics_blank")
        if self.oss_steps:
            mark(("steps",), "steps_list")
        if self.scheduler == "pingpong":
            mark(("omega",), "omega_pingpong")
        if not self.guidance_on:
            mark((*GUIDED_ONLY, "guidance_interval", *ERG_SWITCHES), "guidance_off")
        elif end <= start:
            mark(("guidance", *GUIDED_ONLY, *ERG_SWITCHES), "no_guided_steps")
        elif self.double_condition:
            mark(("guidance", "guidance_type", "guidance_decay", "min_guidance"), "double")
        else:
            if float(self.text_guidance) > 0 or float(self.lyric_guidance) > 0:
                mark(("text_guidance", "lyric_guidance"), "pair")
            if end - start <= 1:
                mark(("min_guidance", "guidance_decay"), "single_step")
            if float(self.guidance_decay) <= 0:
                mark(("min_guidance",), "decay_needed")
        if not self.erg_lyric:
            mark(("erg_tag",), "erg_lyric_off")
        return out

    @classmethod
    def from_dict(cls, data: dict | None) -> "SamplerOptions":
        """Options from *data* (unset keys keep their defaults); raises :class:`V1Error`
        naming the first value the reference cannot take."""
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise V1Error(f"Unknown ACE-Step v1 option: {', '.join(unknown)}")
        if data.get("oss_steps") is not None:
            data["oss_steps"] = _oss_steps(data["oss_steps"])
        merged = cls(**{k: v for k, v in data.items() if v is not None})
        merged.validate()
        return merged

    def validate(self) -> None:
        for name in _NUMBERS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise V1Error(f"The ACE-Step v1 {name.replace('_', ' ')} must be a finite number")
        if self.oss_steps and self.scheduler == "heun":
            raise V1Error("The ACE-Step v1 heun sampler takes no step list; use euler or "
                          "pingpong with oss_steps")
        if not 1 <= int(self.steps) <= constants.MAX_STEPS:
            raise V1Error(f"ACE-Step v1 takes from 1 to {constants.MAX_STEPS} sampling steps")
        if not 0 < float(self.guidance) <= constants.MAX_GUIDANCE:
            raise V1Error(f"The ACE-Step v1 guidance scale must be above 0 and at most "
                          f"{constants.MAX_GUIDANCE:g}")
        if self.scheduler not in SCHEDULERS:
            raise V1Error(f"ACE-Step v1 samplers are {', '.join(SCHEDULERS)}; "
                          f"'{self.scheduler}' is not one of them")
        if self.guidance_type not in GUIDANCE_TYPES:
            raise V1Error(f"ACE-Step v1 guidance types are {', '.join(GUIDANCE_TYPES)}; "
                          f"'{self.guidance_type}' is not one of them")
        if not 0 < float(self.shift) <= 100:
            raise V1Error("The ACE-Step v1 sampler shift must be above 0 and at most 100")
        if not 0 <= float(self.lyrics_strength) <= 10:
            raise V1Error("The ACE-Step v1 lyrics strength must be between 0 and 10")
        if not -100 <= float(self.omega) <= 100:
            raise V1Error("The ACE-Step v1 omega scale must be between -100 and 100")
        if not 0 <= float(self.guidance_interval) <= 1:
            raise V1Error("The ACE-Step v1 guidance interval must be between 0 and 1")
        if not 0 <= float(self.guidance_decay) <= 1:
            raise V1Error("The ACE-Step v1 guidance decay must be between 0 and 1")
        for name in ("min_guidance", "text_guidance", "lyric_guidance"):
            if not 0 <= float(getattr(self, name)) <= 100:
                raise V1Error(f"The ACE-Step v1 {name.replace('_', ' ')} must be between 0 and 100")


INERT_REASONS = {
    "lyrics_blank": "because the song has no lyrics",
    "steps_list": "while a step list is set (the list decides the steps)",
    "omega_pingpong": "with the pingpong sampler",
    "guidance_off": "while the guidance scale is 0 or 1 (guidance is off)",
    "no_guided_steps": "because no step falls inside the guidance interval",
    "double": "with text and lyric guidance both above 1",
    "pair": "unless text and lyric guidance are both above 1",
    "single_step": "when guidance runs on a single step",
    "decay_needed": "without a guidance decay above 0",
    "erg_lyric_off": "while the lyric weakening is off",
}

_LABELS = {
    "lyrics_strength": "lyrics strength", "steps": "step count", "guidance": "guidance scale", "omega": "omega scale",
    "guidance_type": "guidance type", "guidance_interval": "guidance interval",
    "guidance_decay": "guidance decay", "min_guidance": "minimum guidance scale",
    "text_guidance": "text guidance scale", "lyric_guidance": "lyric guidance scale",
    "erg_tag": "tag weakening", "erg_lyric": "lyric weakening",
    "erg_diffusion": "attention weakening",
}


def _oss_steps(value) -> tuple:
    """*value* (a list or a comma-separated string) as a tuple of step numbers; raises
    :class:`V1Error` for anything else."""
    parts = [p for p in str(value).replace(" ", "").split(",") if p] if isinstance(value, str) else list(value)
    try:
        steps = tuple(int(p) for p in parts)
    except (TypeError, ValueError):
        raise V1Error("The ACE-Step v1 step list must be whole numbers") from None
    if steps and not (len(steps) <= 200 and all(1 <= n <= 1000 for n in steps)):
        raise V1Error("The ACE-Step v1 step list holds at most 200 step numbers, each from 1 to 1000")
    return steps
