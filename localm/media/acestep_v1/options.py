# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sampling options of the ACE-Step v1 reference pipeline, validated."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields

from . import V1Error, constants

SCHEDULERS = ("euler", "heun", "pingpong")
GUIDANCE_TYPES = ("apg", "cfg", "cfg_star")


@dataclass(frozen=True)
class SamplerOptions:
    """Every text-to-music sampling input of the reference pipeline.

    ``steps`` is the number of sampling steps and ``guidance`` the guidance scale.
    ``scheduler`` is one of :data:`SCHEDULERS`, ``guidance_type`` one of
    :data:`GUIDANCE_TYPES`. Guidance runs on the middle ``guidance_interval`` share of
    the steps, its scale falling toward ``min_guidance`` by ``guidance_decay``.
    ``text_guidance`` and ``lyric_guidance`` above 1 switch to the double-condition
    guidance. The three ``erg_*`` switches weaken the unconditional branch's tag
    encoding, lyric encoding and transformer attention queries."""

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

    @property
    def double_condition(self) -> bool:
        """True when the text and lyric guidance scales both call for the double-condition guidance."""
        return self.text_guidance > 1.0 and self.lyric_guidance > 1.0

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "SamplerOptions":
        """Options from *data* (unset keys keep their defaults); raises :class:`V1Error`
        naming the first value the reference cannot take."""
        data = dict(data or {})
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - names)
        if unknown:
            raise V1Error(f"Unknown ACE-Step v1 option: {', '.join(unknown)}")
        merged = cls(**{k: v for k, v in data.items() if v is not None})
        merged.validate()
        return merged

    def validate(self) -> None:
        if int(self.steps) < 1:
            raise V1Error("ACE-Step v1 needs at least one sampling step")
        if float(self.guidance) <= 0:
            raise V1Error("ACE-Step v1 needs a guidance scale above zero")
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
