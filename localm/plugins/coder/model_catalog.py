# SPDX-License-Identifier: AGPL-3.0-or-later
"""The models a provider's list names, and which one a session uses. Reads no
network: ``HTTPBackend.provider_models`` fetches the rows and
``HTTPBackend.provider_model_check`` asks about one name."""
from __future__ import annotations

import datetime
import difflib
import re
from dataclasses import dataclass
from typing import Callable, Optional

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


@dataclass(frozen=True)
class ModelCheck:
    """Whether the provider has a model for this key: *found* is True, False, or
    None when it could not be asked, with *problem* saying why."""
    found: Optional[bool]
    problem: str = ""


class ModelUnknown(ValueError):
    """The chosen *model* is not one the provider has for this key. *line* says
    that alone, without the message's advice; *remembered* is whether it was the
    remembered model; *notes* are the lines gathered before it."""

    def __init__(self, model: str, message: str, *, line: str = "",
                 remembered: bool = False, notes: tuple = ()):
        super().__init__(message)
        self.model = model
        self.line = line or message
        self.remembered = remembered
        self.notes = tuple(notes)


def gone(row: dict) -> bool:
    """Whether a model row is retired or past its shutdown date."""
    shutdown = str(row.get("shutdown_date") or "")
    return row.get("lifecycle") == "retired" or (
        bool(shutdown) and shutdown <= datetime.date.today().isoformat())


def unknown(provider: str, model: str, listed: ModelList) -> str:
    """The line for a name the provider does not have, with the closest ids of
    *listed*."""
    label = providers.PROVIDERS[provider].label
    close = difflib.get_close_matches(
        model, [e.id for e in listed.entries], n=3, cutoff=0.6)
    line = f"{label} has no model {model} for this key."
    return line + (f" Close names: {', '.join(close)}." if close else "")


def parse(provider: str, rows: list) -> tuple:
    """The entries of *rows* in the order they are shown: the preferred ids,
    then the rest (Anthropic's as listed, OpenAI's newest first), the ``other``
    ones last. Retired models and ones past their shutdown date are left out."""
    found = []
    for row in rows:
        model = row.get("id") if isinstance(row, dict) else None
        if not isinstance(model, str) or not model:
            continue
        shutdown = str(row.get("shutdown_date") or "")
        lifecycle = row.get("lifecycle")
        if gone(row):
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


def resolve_model(provider: str, *, check: Callable[[str], ModelCheck],
                  listing: Callable[[], ModelList], explicit: str = "",
                  env: str = "", project: str = "",
                  remembered: str = "") -> tuple:
    """``(model, notes)`` for a session on *provider*. In order: *explicit* (a
    typed model or a pick), *env* (``LOCALCODER_MODEL``) and *project* (the
    project config's model) when the key has them, *remembered*, the built-in
    default, else the first listed chat model. *notes* are lines for the user.

    *check* is asked about each name; a name that cannot be asked about is used.
    *listing* is read only when the default is not found.

    Raises :class:`ModelUnknown` when *explicit* or *remembered* is not found."""
    spec = providers.PROVIDERS[provider]
    notes: list = []

    def used(model: str, result: ModelCheck) -> tuple:
        if result.found is None:
            notes.append(f"{model} was not checked: {result.problem}")
        return model, notes

    if explicit:
        result = check(explicit)
        if result.found is False:
            raise ModelUnknown(explicit, unknown(provider, explicit, listing()))
        return used(explicit, result)
    for source, model in (("LOCALCODER_MODEL", env),
                          ("The project's model", project)):
        if not model:
            continue
        result = check(model)
        if result.found is not False:
            return used(model, result)
        notes.append(f"{source} ({model}) is not a model {spec.label} offers "
                     "this key; it was ignored.")
    if remembered:
        result = check(remembered)
        if result.found is False:
            line = unknown(provider, remembered, listing())
            raise ModelUnknown(remembered, (
                f"{line} It is the remembered model: name another with --model, "
                f"or change it with localm config coder_{provider}_model <name>."),
                line=line, remembered=True, notes=tuple(notes))
        return used(remembered, result)
    default = spec.default_model
    result = check(default)
    if result.found is not False:
        return used(default, result)
    listed = listing()
    first = next((e.id for e in listed.entries if not e.other), "")
    if first:
        notes.append(f"{default} is not offered to this key; using {first}.")
    else:
        notes.append(f"{default} is not offered to this key, and no other model "
                     f"could be listed. {listed.problem}".strip())
    return first or default, notes
