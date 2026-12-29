# SPDX-License-Identifier: AGPL-3.0-or-later
"""Thinking in ``localm run``: the ``--thinking`` option, the ``/thinking`` command and
the line under a reply that did not go as chosen."""

from __future__ import annotations

import re
from typing import Optional

CHOICES = ("on", "off", "auto")
_WORDS = {"on": "on", "off": "off", "auto": "as the model does by itself"}
# A reasoning block at the start of a reply in marks that scrub_text leaves as they are.
_OTHER_THINKING = re.compile(r"\s*(?:\[THINK\].*\[/THINK\]|<\|START_THINKING\|>.*<\|END_THINKING\|>"
                             r"|\u25c1think\u25b7.*\u25c1/think\u25b7)", re.IGNORECASE | re.DOTALL)
_OTHER_OPENING = re.compile(r"\s*(?:\[THINK\]|<\|START_THINKING\|>|\u25c1think\u25b7)", re.IGNORECASE)


def saved() -> str:
    """The ``thinking`` setting as a choice."""
    from localm.inference.saved_samplers import saved_thinking, thinking_word
    return thinking_word(saved_thinking())


def in_force(engine, chosen: Optional[str]) -> Optional[str]:
    """What held for the last reply of *engine*: *chosen* (the chat's own choice), else
    the setting, which a server names itself; None when it did not."""
    if chosen or not hasattr(engine, "sampler_report"):
        return chosen or saved()
    return getattr(engine, "thinking_in_force", None)


def ended(engine) -> bool:
    """False when the last reply of *engine* was cut at its length limit."""
    return getattr(engine, "last_finish_reason", "stop") != "length"


def listing(chosen: Optional[str]) -> str:
    """The answer of ``/thinking`` alone: what holds in this chat. *chosen* is the
    chat's own choice, or None."""
    return f"thinking: {_WORDS[chosen]}" if chosen else f"thinking: as in Settings ({_WORDS[saved()]})"


def has_thinking(text: str) -> Optional[bool]:
    """Whether the raw reply *text* has a reasoning block in it. None when it starts with
    an opening mark that never ends."""
    from localm.textnorm import lone_think_end, scrub_text, split_think
    answer, reasoning = split_think(scrub_text(text))
    if reasoning.strip() or lone_think_end(answer) or _OTHER_THINKING.match(text):
        return True
    return None if _OTHER_OPENING.match(text) else False


def note(told: dict, asked: Optional[str], reply: str, model: str, *,
         finished: bool = True) -> Optional[str]:
    """The line for a *reply* of *model* that did not go as *asked* (in_force(); None:
    nothing is known), or None. *told* keeps the last pair of model and choice it was said for, which is not
    said again until another one or a reply that went as chosen. *finished* is False for
    a reply that was interrupted or reached its length limit (ended()), whose thinking may
    be missing or without its marks."""
    thought = has_thinking(reply)
    if asked == "on" and not thought and (not finished or thought is None):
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
