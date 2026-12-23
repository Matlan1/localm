# SPDX-License-Identifier: AGPL-3.0-or-later
"""The models a provider's list names, and which one a session uses. Reads no
network: ``HTTPBackend.provider_models`` fetches the rows."""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

from . import providers

_CHAT_ID = re.compile(r"(gpt-|o\d)")
_NOT_CHAT = ("audio", "realtime", "tts", "transcribe", "image", "embedding",
             "search", "moderation", "instruct", "gpt-live-")


@dataclass(frozen=True)
class ModelEntry:
    id: str
    label: str
    deprecated: bool = False
    other: bool = False     # an OpenAI id that does not look like a chat model


@dataclass(frozen=True)
class ModelList:
    """The models offered, or why there is no list (``problem``)."""
    entries: tuple = ()
    problem: str = ""

    def has(self, model: str) -> bool:
        return any(entry.id == model for entry in self.entries)


def parse(provider: str, rows: list) -> tuple:
    """The entries of *rows* in the order they are shown: the preferred ids,
    then the rest (Anthropic's as listed, OpenAI's newest first), the ``other``
    ones last. Retired models and ones past their shutdown date are left out."""
    today = datetime.date.today().isoformat()
    found = []
    for row in rows:
        model = row.get("id") if isinstance(row, dict) else None
        if not isinstance(model, str) or not model:
            continue
        shutdown = str(row.get("shutdown_date") or "")
        lifecycle = row.get("lifecycle")
        if lifecycle == "retired" or (shutdown and shutdown <= today):
            continue
        created = row.get("created")
        found.append((
            ModelEntry(
                id=model, label=str(row.get("display_name") or model),
                deprecated=lifecycle == "deprecated" or bool(shutdown),
                other=provider == "openai" and (
                    not _CHAT_ID.match(model)
                    or any(word in model for word in _NOT_CHAT))),
            created if isinstance(created, (int, float)) else 0))
    preferred = providers.PROVIDERS[provider].preferred

    def rank(item):
        entry, created = item
        first = (preferred.index(entry.id) if entry.id in preferred
                 else len(preferred))
        return entry.other, first, -created

    return tuple(entry for entry, _ in sorted(found, key=rank))


def resolve_model(provider: str, *, listing: ModelList, explicit: str = "",
                  env: str = "", project: str = "",
                  remembered: str = "") -> tuple:
    """``(model, notes)`` for a session on *provider*. In order: *explicit* (a
    typed model or a pick), *env* (``LOCALCODER_MODEL``) and *project* (the
    project config's model) when the list has them, *remembered*, the first
    listed chat model, the built-in default. *notes* are lines for the user."""
    if explicit:
        return explicit, []
    label = providers.PROVIDERS[provider].label
    notes: list = []
    for source, model in (("LOCALCODER_MODEL", env),
                          ("The project's model", project)):
        if not model:
            continue
        if listing.problem:
            return model, notes + [
                f"{source} ({model}) could not be checked against {label}'s list."]
        if listing.has(model):
            return model, notes
        notes.append(f"{source} ({model}) is not a model {label} offers this "
                     "key; it was ignored.")
    if remembered:
        if not listing.problem and not listing.has(remembered):
            notes.append(f"{remembered} is not in {label}'s list for this key.")
        return remembered, notes
    first = next((e.id for e in listing.entries if not e.other), "")
    return first or providers.PROVIDERS[provider].default_model, notes
