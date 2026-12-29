# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whose words a user message of the coder's conversation holds.

A message keeps in ``said`` the texts the person typed; an empty list is a message LocaLM
wrote. One without the key is from a conversation saved without it, and nobody knows."""

from __future__ import annotations

from typing import Any

from .session_tests import KEEP_FIXING

STEERING = "[user steering note"      # how a message that was sent while the coder worked starts
TOOL_RESULT = "<tool_result"
SUMMARY = "[Session summary]"


def without_lines(text: str, typed: str) -> str:
    """*text* without the whole lines that are *typed*, the first time they
    stand there."""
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
        line = text.find("\n", at)
        at = text.find(typed, line) if line >= 0 else -1
    return -1


def sent(message: dict) -> dict:
    """*message* as a model and a saved file get it, without ``said``."""
    return {k: v for k, v in message.items() if k != "said"} if "said" in message else message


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
    known = [r for r in requests if isinstance(r, str) and r] if isinstance(requests, list) else []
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
        elif text.startswith(SUMMARY):
            message["said"] = [r for r in known if "\n- " + r in text or _lines_at(text, r) >= 0]
        elif found := max((_request_in(text, r, longest) for r in known), key=len, default=""):
            message["said"] = [found]
        elif isinstance(requests, list) and not dropped:
            message["said"] = []


def _request_in(text: str, request: str, longest: int) -> str:
    """The kept *request* where it stands in *text* as whole lines, for one cut to *longest*
    characters everything from its beginning on, else ""."""
    if _lines_at(text, request) >= 0:
        return request
    at = _lines_at(text, request, whole=False) if len(request) >= longest else -1
    return text[at:] if at >= 0 else ""
