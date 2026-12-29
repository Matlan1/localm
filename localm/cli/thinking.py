# SPDX-License-Identifier: AGPL-3.0-or-later
"""Thinking in ``localm run``: the ``--thinking`` option, the ``/thinking`` command and
the line under a reply that did not go as chosen."""

from __future__ import annotations

import re
from typing import Optional

CHOICES = ("on", "off", "auto")
_WORDS = {"on": "on", "off": "off", "auto": "as the model does by itself"}
# Openings of a reasoning block that scrub_text leaves as they are.
_OTHER_THINKING = re.compile(r"\s*(?:\[THINK\]|<\|START_THINKING\|>|\u25c1think\u25b7)", re.IGNORECASE)


def saved() -> str:
    """The ``thinking`` setting as a choice."""
    from localm.inference.saved_samplers import saved_thinking
    value = saved_thinking()
    return "auto" if value is None else "on" if value else "off"


def listing(chosen: Optional[str]) -> str:
    """The answer of ``/thinking`` alone: what holds in this chat. *chosen* is the
    chat's own choice, or None."""
    return f"thinking: {_WORDS[chosen]}" if chosen else f"thinking: as in Settings ({_WORDS[saved()]})"


def has_thinking(text: str) -> bool:
    """True when the raw reply *text* has a reasoning block in it."""
    from localm.textnorm import scrub_text, split_think
    return bool(split_think(scrub_text(text))[1].strip() or _OTHER_THINKING.match(text))


def note(told: dict, chosen: Optional[str], reply: str, model: str, *,
         finished: bool = True) -> Optional[str]:
    """The line for a *reply* of *model* that did not go as *chosen* (None: the setting),
    or None. *told* keeps the last pair of model and choice it was said for, which is not
    said again until another one or a reply that went as chosen. *finished* is False for
    an interrupted reply, whose thinking may not have begun."""
    asked = chosen or saved()
    thought = has_thinking(reply)
    if asked == "on" and not thought and not finished:
        return None
    line = None
    if asked == "on" and not thought:
        line = f"Thinking was on; {model} answered without it."
    elif asked == "off" and thought:
        line = f"Thinking was off; {model} thought anyway."
    pair = (model, asked) if line else None
    if pair == told.get("pair"):
        return None
    told["pair"] = pair
    return line
