# SPDX-License-Identifier: AGPL-3.0-or-later
"""What reading an Anthropic or OpenAI reply gives, and its failure."""
from __future__ import annotations

from dataclasses import dataclass, field


class ProviderError(RuntimeError):
    """An error the provider reported inside a reply. *code* is its own name
    for it, *message* its text."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}" if code else message)
        self.code = code
        self.message = message


@dataclass
class ProviderReply:
    """One reply. *raw* holds the blocks or items as received, *calls* the tool
    calls as ``(id, name, arguments)``; arguments that could not be read are
    None and their text is in *raw_arguments*. *keep* is False for a reply that
    must not be sent back."""

    raw: list
    text: str
    reasoning: str
    calls: list
    finish: str
    usage: dict
    keep: bool
    refusal: str = ""
    raw_arguments: dict = field(default_factory=dict)
    removed_reasoning: list = field(default_factory=list)
    #: Ids of the calls whose arguments could not be read.
    cut: set = field(default_factory=set)
