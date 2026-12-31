# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder page showed of a conversation, saved beside it and shown again
when it is resumed."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

# Characters of the events kept with a conversation, as JSON.
KEPT_MAX = 1_000_000

# The events kept, with the fields that are drawn. Everything else (a question
# that waits, cards of jobs, notices, states) belongs to the live session only.
_FIELDS: dict[str, tuple[str, ...]] = {
    "user": ("text", "queued", "answer", "keep_fixing", "run_tests", "run_all"),
    "history": ("role", "text", "keep_fixing"),
    "assistant_text": ("text",),
    "tool_call": ("tool", "args", "diff", "call_id"),
    "tool_result": ("tool", "call_id", "ok", "outcome", "why", "summary", "output", "files",
                    "files_total", "created", "warnings", "diff", "diff_left_out", "duration_s", "unasked"),
    # A question together with its answer.
    "asked": ("tool", "args", "diff", "agent", "call_id", "exact", "exact_reason", "note", "names_off", "reasons",
              "approved", "timed_out", "verdict", "extend_by"),
    "undone": ("call_id", "why", "text"),
    "final": ("text", "ok", "end", "tests", "changed_files", "turns", "total_tokens"),
    "error": ("text",),
    # Steps before this place are not kept.
    "earlier": (),
}
# What a field holds that is no text.
_TYPES: dict[str, Any] = {
    "args": dict, "why": dict, "tests": dict, "files": list, "created": list, "warnings": list, "names_off": list,
    "reasons": list,
    "changed_files": list, "duration_s": (int, float),
    **dict.fromkeys(("ok", "queued", "answer", "keep_fixing", "run_tests", "run_all", "exact", "approved", "timed_out"), bool),
    **dict.fromkeys(("files_total", "diff_left_out", "extend_by", "turns", "total_tokens"), int),
}
# A run of streamed text goes on across these, as on the page.
_BETWEEN = {"status", "reasoning", "plan_mode", "run_nothing"}


def _slim(kind: str, event: dict) -> dict:
    return {"type": kind, **{k: event[k] for k in _FIELDS[kind]
                             if isinstance(event.get(k), _TYPES.get(k, str))}}


def _without_the_change(call: dict) -> dict:
    """The step *call* with a short mark for each argument that its diff shows
    instead: equal calls stay equal."""
    marks = {k: hashlib.sha256(v.encode("utf-8", "replace")).hexdigest()[:16]
             for k, v in (call.get("args") or {}).items()
             if k in ("content", "old", "new", "diff") and isinstance(v, str)}
    return {**call, "args": {**call["args"], **marks}} if marks else call


def _drawn(events: list[dict]) -> list[dict]:
    """*events* of a session as kept ones: streamed text joined to one event, a
    question and its answer to one, in the place of the question."""
    out: list[dict] = []
    asked: dict[Any, tuple[dict, dict]] = {}
    changes = set()
    streamed = ""
    for event in events:
        kind = event.get("type")
        if kind in _BETWEEN:
            continue
        if kind == "token":
            streamed += event.get("text") or ""
            continue
        if kind == "assistant_text" and not event.get("kept"):
            streamed = event.get("text") or ""
            continue
        if kind == "confirm_resolved":
            question, place = asked.pop(event.get("confirm_id"), (None, {}))
            if question is not None:
                # The change only where the step does not hold it.
                answered = {**question, **event}
                if question.get("call_id") in changes:
                    answered = {**_without_the_change(answered), "diff": None}
                place.update(_slim("asked", answered))
            continue
        if streamed.strip():
            out.append({"type": "assistant_text", "text": streamed})
        streamed = ""
        if kind == "tool_call" and event.get("diff"):
            changes.add(event.get("call_id"))
            event = event if event.get("kept") else _without_the_change(event)
        if kind == "keep_fixing" and event.get("started"):
            out.append({"type": "user", "text": "Run all tests" if event.get("all") else "Run the tests", "keep_fixing": True, "run_tests": True,
                        **({"run_all": True} if event.get("all") else {})} if event.get("tests")
                       else {"type": "user", "text": "Keep fixing", "keep_fixing": True})
        if kind == "confirm_request":
            place: dict = {}
            out.append(place)
            asked[event.get("confirm_id")] = (event, place)
        elif kind in _FIELDS:
            out.append(_slim(kind, event))
    if streamed.strip():
        out.append({"type": "assistant_text", "text": streamed})
    return [event for event in out if event]


def kept(events: list[dict], limit: int = KEPT_MAX, cut: bool = False) -> list[dict]:
    """What is saved of *events*: whole tasks, the newest first, up to *limit*
    characters; of a last task that is larger alone, its request and its end. *cut*
    is True when older events are gone already."""
    drawn = _drawn(events)
    start, room = len(drawn), limit
    while start:
        room -= len(json.dumps(drawn[start - 1], ensure_ascii=False))
        if room < 0:
            break
        start -= 1
    if start == 0 and not cut:
        return drawn
    tasks = [i for i, e in enumerate(drawn)
             if e["type"] == "user" and not (e.get("queued") or e.get("answer") or e.get("keep_fixing"))]
    whole = [i for i in tasks if i >= start]
    rest = drawn[whole[0]:] if whole else [*(drawn[i] for i in tasks[-1:]), *drawn[start:]]
    # Without the results whose call is not kept.
    calls = {e.get("call_id") for e in rest if e["type"] == "tool_call"}
    return [{"type": "earlier"},
            *(e for e in rest if e["type"] != "tool_result" or e.get("call_id") in calls)]


def joined(events: list[dict]) -> list[dict]:
    """*events* with each run of streamed text and of reasoning as one event."""
    out: list[dict] = []
    runs: dict[str, int] = {}
    for event in events:
        kind = event.get("type")
        if kind in ("token", "reasoning"):
            if kind in runs:
                first = out[runs[kind]]
                out[runs[kind]] = {**first, "text": first["text"] + event["text"]}
                continue
            runs[kind] = len(out)
        elif kind not in _BETWEEN and kind != "confirm_resolved":
            runs.clear()
        out.append(event)
    return out


def rewritten(value: Any, change: Callable[[str], str]) -> Any:
    """*value* with *change* applied to every text in it."""
    if isinstance(value, str):
        return change(value)
    if isinstance(value, list):
        return [rewritten(v, change) for v in value]
    if isinstance(value, dict):
        return {k: rewritten(v, change) for k, v in value.items()}
    return value


def played(saved: Any) -> list[dict]:
    """The events to show again of the field *saved*, each marked ``kept``. Only
    the kinds and fields of a kept event pass; ids of calls get new names, so
    that none is the id of a call of this process."""
    ids: dict[str, str] = {}
    out = []
    for event in saved if isinstance(saved, list) else ():
        kind = event.get("type") if isinstance(event, dict) else None
        if not isinstance(kind, str) or kind not in _FIELDS:
            continue
        slim = {**_slim(kind, event), "kept": True}
        if "call_id" in slim:
            slim["call_id"] = ids.setdefault(str(slim["call_id"]), f"kept{len(ids)}")
        out.append(slim)
    return out
