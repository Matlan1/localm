# SPDX-License-Identifier: AGPL-3.0-or-later
"""Thinking in ``localm run``: the ``--thinking`` option, the ``/thinking`` command and
the line under a reply that did not go as chosen."""

from __future__ import annotations

from typing import Optional

from localm.textnorm import has_thinking

CHOICES = ("on", "off", "auto")
_WORDS = {"on": "on", "off": "off", "auto": "as the model does by itself"}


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
