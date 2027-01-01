# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whose words a message of the coder's conversation holds.

A message keeps in ``said`` the texts the person typed; an empty list is a message LocaLM
wrote. One without the key is from a conversation saved without it, and nobody knows.
A message of the model keeps in ``ours`` the pieces LocaLM put in front of its text or behind
it, such as how the task ended (``by_the_model``)."""

from __future__ import annotations

from typing import Any, Callable

from .session_tests import KEEP_FIXING

STEERING = "[user steering note"      # how a message that was sent while the coder worked starts
TOOL_RESULT = "<tool_result"
SUMMARY = "[Session summary]"
CURRENT = "\n\nCurrent request (verbatim):\n"
NO_TEXT = "(no text)"   # sent for a message of the model that holds only ``ours``
NOTE = "[LocaLM about your last message, not written by you or by the user: "


def without_lines(text: str, typed: str) -> str:
    """*text* without the whole lines that are *typed*, the first time they
    stand there; blanks around *typed* do not count."""
    typed = typed.strip()
    at = _lines_at(text, typed)
    return text if at < 0 else text[:at] + text[at + len(typed):]


def _lines_at(text: str, typed: str, whole: bool = True) -> int:
    """Where *typed* stands in *text* first with nothing but blanks beside it on its first
    and last line, or -1. Without *whole* its last line may go on."""
    at = text.find(typed) if typed else -1
    while at >= 0:
        end = at + len(typed)
        stop = text.find("\n", end)
        if not text[text.rfind("\n", 0, at) + 1:at].strip() and not (
                whole and text[end:stop if stop >= 0 else len(text)].strip()):
            return at
        line = text.find("\n", at + 1)
        at = text.find(typed, line) if line >= 0 else -1
    return -1


def sent(message: dict) -> dict:
    """*message* as a model and a saved file get it, without ``said`` and ``ours``."""
    return {k: v for k, v in message.items() if k not in ("said", "ours")} if "said" in message or "ours" in message else message


def apart(message: dict) -> tuple[list[str], Any]:
    """``(ours, text)`` of a *message* of the model: LocaLM's lines and what the model wrote. A piece
    of ``ours`` that stands at neither end of the text is left out."""
    content = message.get("content")
    found: list[str] = []
    if message.get("role") == "assistant" and isinstance(content, str):
        for piece in message.get("ours") or ():
            if content.startswith(piece):
                content = content[len(piece):].removeprefix("\n\n")
            elif content.endswith(piece):
                content = content[:-len(piece)].rstrip()
            else:
                continue
            found.append(piece)
        if found and not content.strip():
            content = NO_TEXT
    return found, content


def about(ours: list[str]) -> str:
    """*ours* as the inside of one note: its paragraphs without the brackets around each."""
    parts = [p.strip() for p in "\n\n".join(ours).split("\n\n") if p.strip()]
    return "; ".join(p[1:-1] if p.startswith("[") and p.endswith("]") else p for p in parts)


def by_the_model(messages: list) -> list:
    """*messages* with the lines that are LocaLM's taken off each message of the model and put, as
    a note of LocaLM, in front of the next user message. Same length and order; the given messages
    stay as they are. A message of the model with no user message behind it is not changed, so each
    message comes out the same in every later call."""
    from localm.textguard import compose, untrusted_span
    shown, ours, since = list(messages), [], []
    for i, message in enumerate(messages):
        if message.get("role") == "assistant":
            found, text = apart(message)
            if found:
                ours += found
                since.append((i, {**message, "content": text}))
            continue
        if message.get("role") == "user" and ours:
            for at, changed in since:
                shown[at] = changed
            content = message.get("content", "")
            note = compose(NOTE, untrusted_span(about(ours)), "]")
            shown[i] = {**message, "content": [{"type": "text", "text": note}, *content] if isinstance(content, list)
                        else compose(note, "\n\n", content)}
        ours, since = [], []
    return shown


def each_apart(messages: list) -> list:
    """*messages* with LocaLM's lines taken out of each message of the model, as a message of the role
    ``localm`` right behind it: what a summary is made from."""
    shown = []
    for message in messages:
        ours, text = apart(message)
        shown += [{**message, "content": text}, {"role": "localm", "content": about(ours)}] if ours else [message]
    return shown


def ours_at_the_end(messages: list) -> list[str]:
    """LocaLM's lines in the messages of the model that *messages* ends with."""
    found: list[str] = []
    for message in reversed(messages):
        if message.get("role") != "assistant":
            break
        found = apart(message)[0] + found
    return found


def ours_to_save(messages: list) -> dict:
    """``{index: ours}`` of the *messages* of the model that have LocaLM's lines."""
    return {str(i): m["ours"] for i, m in enumerate(messages) if m.get("ours")}


def restore_ours(messages: list, saved: Any) -> None:
    """Give the *messages* read from a file their ``ours`` from *saved* (``ours_to_save``)."""
    for i, message in enumerate(messages):
        if isinstance(message, dict):
            message.pop("ours", None)
            ours = saved.get(str(i)) if isinstance(saved, dict) else None
            if isinstance(ours, list) and message.get("role") == "assistant" and (
                    ours := [piece for piece in ours if isinstance(piece, str) and piece]):
                message["ours"] = ours


def words_of(message: dict, content: str) -> tuple[list[str], str]:
    """``(typed, rest)`` of a user *message* with the text *content*: what the person typed, and
    what LocaLM wrote beside it, "" for a tool result. The click on "Keep fixing" is
    ``Keep fixing``. A message of which nobody knows counts as typed."""
    if content.startswith(KEEP_FIXING):
        return ["Keep fixing"], ""
    result, said = content.lstrip().startswith(TOOL_RESULT), message.get("said")
    if said is None:
        if content.startswith(STEERING):
            return [content.partition("]\n")[2]], ""
        return [] if result else [content], ""
    if result and content not in said:
        return said, ""
    for text in said:
        content = without_lines(content, text)
    return said, content.strip()


def to_save(messages: list) -> dict:
    """``{index: said}`` of the user *messages* that are not LocaLM's alone, None for one of
    which nobody knows."""
    return {str(i): m.get("said") for i, m in enumerate(messages)
            if m.get("role") == "user" and m.get("said") != []}


def restore(messages: list, saved: Any, requests: Any, dropped: Any, longest: int) -> None:
    """Give the user *messages* read from a file their ``said``: from *saved* (``to_save``), or
    for a file without it from the kept *requests*, of which *dropped* are missing and each
    holds at most *longest* characters."""
    known = [r.strip() for r in requests if isinstance(r, str) and r.strip()] if isinstance(requests, list) else []
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        message.pop("said", None)
        text = message.get("content")
        if isinstance(saved, dict):
            texts = saved.get(str(i), [])
            if texts is not None:
                message["said"] = [t for t in texts if isinstance(t, str)] if isinstance(texts, list) else []
        elif not isinstance(text, str) or text.startswith((KEEP_FIXING, STEERING)):
            continue
        elif text.lstrip().startswith(TOOL_RESULT):
            message["said"] = []
        elif text.startswith(SUMMARY) and known:
            message["said"] = _in_summary(text, known, longest)
        elif found := max((_request_in(text, r, longest) for r in known), key=len, default=""):
            message["said"] = [found]
        elif isinstance(requests, list) and not dropped:
            message["said"] = []


def _in_summary(text: str, known: list[str], longest: int) -> list[str]:
    """The *known* requests a saved summary *text* holds: those it lists, and the one that was
    worked on, whole also when it is known only up to *longest* characters."""
    from .agent.context import _PINNED_REQUESTS_HEADER, _WORKING_STATE_HEADER
    current = text.partition(CURRENT)[2]
    for header in (_PINNED_REQUESTS_HEADER, _WORKING_STATE_HEADER):
        current = current.partition("\n\n" + header)[0]
    listed = text.partition(_PINNED_REQUESTS_HEADER)[2].partition(_WORKING_STATE_HEADER)[0]
    found = max((r for r in known if current.startswith(r)), key=len, default="")
    return [r for r in known if "\n- " + r in listed] + [current if len(found) >= longest else found] * bool(found)


def in_messages(messages: list, text_of: Callable[[dict], str]) -> list[str]:
    """What the person typed in the user messages among *messages*, whose text is *text_of*."""
    return [typed for m in messages if m.get("role") == "user"
            and not (text := text_of(m)).startswith(KEEP_FIXING) for typed in words_of(m, text)[0]]


def _request_in(text: str, request: str, longest: int) -> str:
    """The kept *request* where it stands in *text* as whole lines, for one cut to *longest*
    characters everything from its beginning on, else ""."""
    if _lines_at(text, request) >= 0:
        return request
    at = _lines_at(text, request, whole=False) if len(request) >= longest else -1
    return text[at:] if at >= 0 else ""
