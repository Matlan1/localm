# SPDX-License-Identifier: AGPL-3.0-or-later
"""What one agent thread has sent to and received from Anthropic or OpenAI.

A :class:`ProviderRecord` holds the provider request's ``system`` text, ``tools``
and ``items``. Requests are built from it alone. :meth:`ProviderRecord.sync`
brings it up to date with the agent's text history: new messages are appended, a
history cut at its end cuts the record there, and any other change to earlier
messages starts the record again from one user message holding the history.
No item already followed by a reply is ever changed.

*api* is the provider's module object: ``name``, ``user``, ``assistant``,
``reply``, ``results``, ``declare``, ``offers``, ``change``, ``merge`` and
``is_change``.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Optional

_STOPPED_NOTE = "[Your previous reply was stopped before it was finished. It began:]"
_TRANSCRIPT_HEADER = "The session so far, as text:"
_NOT_RUN = "[not run]"
_INTERRUPTED = "[interrupted: the outcome is unknown]"
_CUT = "[not run: its arguments were cut off or not valid]"
#: The declared tool whose result carries the notes of an untrusted project.
NOTES_TOOL = "project_notes"


def _digest(role: str, content: str) -> str:
    return hashlib.sha256(f"{role}\0{content}".encode("utf-8", "replace")).hexdigest()


def _same_call(name: str, args: Any) -> str:
    return name + "\0" + json.dumps(args, sort_keys=True, default=str)


def _plain(message: dict) -> tuple[str, str]:
    content = message.get("content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(message.get("role", "user")), str(content)


def _transcript(history: list[tuple[str, str]]) -> str:
    parts = [_TRANSCRIPT_HEADER]
    parts.extend(f"[{role}]\n{content}" for role, content in history)
    return "\n\n".join(parts)


def _matched(calls: list, executed: list, cut: set,
             in_order: bool) -> dict[str, str]:
    """``{call_id: result text}`` for the calls that have their own result: the
    ones run with the same arguments, then, per tool, the rest when as many
    results are left as calls (a tool may run under other argument names than
    were asked for). Without *in_order* (*executed* is in the order the calls
    finished) the rest is matched only when one call and one result are left."""
    found: dict[str, str] = {}
    used: set[int] = set()
    open_calls: dict[str, list] = {}
    seen: set[str] = set()
    for call_id, name, args in calls:
        key = _same_call(name, args)
        if call_id in cut or key in seen:
            continue
        seen.add(key)
        for i, (ran_name, ran_args, block) in enumerate(executed):
            if i not in used and _same_call(ran_name, ran_args) == key:
                found[call_id] = block
                used.add(i)
                break
        else:
            open_calls.setdefault(name, []).append(call_id)
    for name, ids in open_calls.items():
        left = [block for i, (ran_name, _a, block) in enumerate(executed)
                if i not in used and ran_name == name]
        if len(left) == len(ids) and (in_order or len(ids) == 1):
            found.update(zip(ids, left, strict=True))
    return found


def _pair_results(calls: list, executed: list, unrun: str, cut: set,
                  in_order: bool) -> list[tuple[str, str]]:
    """``(call_id, result text)`` for every call of a reply. *executed* holds
    ``(name, args, result text)`` of the calls that ran, *cut* the ids of the
    calls whose arguments could not be read."""
    found = _matched(calls, executed, cut, in_order)
    merged = [block for name, _args, block in executed if name == "edit_files"]
    first: dict[str, str] = {}
    merged_into = ""
    out = []
    for call_id, name, args in calls:
        key = _same_call(name, args)
        if call_id in cut:
            out.append((call_id, _CUT))
            continue
        if call_id in found:
            text = found[call_id]
        elif key in first:
            text = f"[the same call as {first[key]}: see its result]"
        elif name == "edit_file" and merged:
            if merged_into:
                text = f"[part of the change reported in the result of {merged_into}]"
            else:
                text, merged_into = merged[0], call_id
        else:
            text = unrun
        first.setdefault(key, call_id)
        out.append((call_id, text))
    return out


class ProviderRecord:
    """The record of one agent thread. Not thread-safe."""

    def __init__(self, api) -> None:
        self.api = api
        self.system = ""
        self.tools: list[dict] = []
        self.offered: set[str] = set()
        self.items: list[dict] = []
        #: True when the last :meth:`sync` started the record again.
        self.restarted = False
        self._defined: set[str] = set()
        self._mirror: list[list] = []
        self._calls: list[list] = []
        self._reply_text: Optional[str] = None
        self._finished: list[list] = []
        self._answer: Optional[tuple] = None
        self._notes: list[str] = []
        self._instructions: list[str] = []
        self._open = False
        self._stale = False
        self._skip = False
        #: False when the model or platform takes no system message or item
        #: that changes tools: a change is then made to ``system`` and ``tools``.
        self.inline = True
        #: Text sent as the result of a ``project_notes`` call, after the first
        #: user message; "" for none.
        self.project_notes = ""
        self._notes_at: Optional[int] = None
        #: True for a copy, which a question beside the conversation is sent from.
        self.side = False
        self._cut_ids: list[str] = []
        self._begun = False

    # ------------------------------------------------------------ the writers

    def request_started(self) -> None:
        """A request is going out; no reply to it has arrived."""
        self._open = True

    def add_reply(self, raw: list, *, text: str, calls: list, cut=()) -> None:
        """A completed reply: *raw* as received, *text* its visible text,
        *calls* its tool calls as ``(id, name, args)`` and *cut* the ids of
        those whose arguments could not be read."""
        self._cut_ids = sorted(cut)
        self._begun = False
        self.items.extend(self.api.reply(raw))
        self._reply_text = text
        self._calls = [[i, n, a] for i, n, a in calls]
        self._finished = []
        self._answer = None
        self._open = False

    def discard_reply(self) -> None:
        """The reply just read is not kept: the history's copy of it is not sent."""
        self._open = False
        self._skip = True

    def set_in_place(self) -> None:
        """Change ``system`` and ``tools`` themselves from now on, starting the
        record again."""
        self.inline = False
        self._stale = True

    def begin(self) -> None:
        """The calls of the last reply are about to run."""
        self._begun = True

    def finished(self, name: str, args: Any, block: str) -> None:
        """One call of the last reply finished with *block*."""
        self._finished.append([name, args, str(block)])

    def answer(self, content: str, executed: list, extra: str = "") -> None:
        """The history message *content* answers the last reply's calls:
        *executed* is ``(name, args, result text)`` per call that ran and
        *extra* the text that follows the results."""
        self._answer = (_digest("user", str(content)),
                        [[n, a, str(b)] for n, a, b in executed], str(extra))

    def instruct(self, text: str) -> None:
        """Send *text* as an instruction with the next request."""
        self._instructions.append(str(text))

    def invalidate(self) -> None:
        """Make the next :meth:`sync` start the record again."""
        self._stale = True

    def copy(self) -> ProviderRecord:
        """An independent record with the same contents."""
        other = ProviderRecord(self.api)
        for name, value in self.__dict__.items():
            if name != "api":
                setattr(other, name, copy.deepcopy(value))
        other.side = True
        return other

    # ------------------------------------------------------------ bringing up to date

    def sync(self, system: str, history: list[dict], tools: list, offered: set) -> None:
        """Bring the record up to date with *history* (the agent's messages
        without the system message). *tools* are the definitions of every
        enabled tool and *offered* the names the model may call now; *system*
        is used when the record starts or starts again."""
        messages = [_plain(m) for m in history]
        self.restarted = False
        common = 0
        while (common < min(len(self._mirror), len(messages))
               and self._mirror[common][0:2] == [messages[common][0],
                                                 _digest(*messages[common])]):
            common += 1
        if self._stale:
            self._start(system, messages, tools, offered)
            return
        if common < len(self._mirror):
            if common < len(messages):
                self._start(system, messages, tools, offered)
                return
            self._cut(common)
        if not self.items and not self._mirror:
            if any(role != "user" for role, _content in messages):
                self._start(system, messages, tools, offered)
                return
            self._declare(system, tools, offered)
        for role, content in messages[common:]:
            self._consume(role, content)
            self._place_notes()
        self._place_changes(tools, offered)

    def _declare(self, system: str, tools: list, offered: set) -> None:
        self.system = str(system)
        self.offered = self.api.offers(tools, offered)
        self.tools = self._declaration(tools, offered)
        self._defined = set()

    def _declaration(self, tools: list, offered: set) -> list:
        if not self.inline:
            tools = [t for t in tools if t["function"]["name"] in self.offered]
        return self.api.declare(tools, offered)

    def _start(self, system: str, messages: list, tools: list, offered: set) -> None:
        had = bool(self.items) or len(messages) > 1
        self.items = []
        self._calls, self._finished, self._notes, self._instructions = [], [], [], []
        self._reply_text = self._answer = None
        self._open = self._stale = self._skip = False
        self._notes_at = None
        self._cut_ids, self._begun = [], False
        self._declare(system, tools, offered)
        if messages:
            alone = len(messages) == 1 and messages[0][0] == "user"
            self.items = self.api.user(messages[0][1] if alone else _transcript(messages))
        self._mirror = [[role, _digest(role, content), len(self.items), sorted(self.offered)]
                        for role, content in messages]
        self.restarted = had
        self._place_notes()

    def _place_notes(self) -> None:
        """Put the project notes behind the first user message, once."""
        if (self.project_notes and self._notes_at is None and len(self.items) == 1
                and self.items[0].get("role") == "user"):
            self._notes_at = len(self.items)
            self.items.extend(self.api.notes(NOTES_TOOL, self.project_notes))

    def _cut(self, keep: int) -> None:
        end = self._mirror[keep - 1][2] if keep else 0
        if keep:
            self.offered = set(self._mirror[keep - 1][3])
        del self.items[end:]
        if self._notes_at is not None and end <= self._notes_at:
            self._notes_at = None
        del self._mirror[keep:]
        self._calls, self._finished, self._notes = [], [], []
        self._reply_text = self._answer = None
        self._cut_ids, self._begun = [], False
        self._open = False

    def _consume(self, role: str, content: str) -> None:
        digest = _digest(role, content)
        if role == "assistant":
            if self._skip:
                self._skip = self._open = False
            elif self._reply_text is not None:
                said, sent = self._reply_text.strip(), content.rstrip()
                if said and sent != said and sent.endswith(said):
                    self._notes.append(sent[:-len(said)].strip())
                self._reply_text = None
            elif self._open:
                self._notes.append(f"{_STOPPED_NOTE}\n{content}")
                self._open = False
            elif content:
                self.items.extend(self.api.assistant(content))
        else:
            self._add_user_side(digest, content)
        self._mirror.append([role, digest, len(self.items), sorted(self.offered)])

    def _add_user_side(self, digest: str, content: str) -> None:
        self._reply_text = None
        self._open = self._skip = False
        held = []
        while self.items and self.api.is_change(self.items[-1]):
            held.insert(0, self.items.pop())
        notes, self._notes = self._notes, []
        if self._calls:
            if self._answer is not None and self._answer[0] == digest:
                _d, ran, extra = self._answer
                unrun, in_order = _NOT_RUN, True
            else:
                unrun = _INTERRUPTED if self._begun else _NOT_RUN
                ran, extra, in_order = self._finished, content, False
            pairs = _pair_results(self._calls, ran, unrun, set(self._cut_ids), in_order)
            after = "\n\n".join(p for p in (*notes, extra) if p)
            self.items.extend(self.api.results(pairs, after))
            self._calls = []
        else:
            for note in notes:
                self.items.extend(self.api.user(note))
            if content:
                self.items.extend(self.api.user(content))
        self._answer, self._finished = None, []
        self.items.extend(held)

    def _place_changes(self, tools: list, offered: set) -> None:
        """Append the tool and instruction changes not yet sent, when the last
        item is one a change may follow."""
        if not self.inline:
            now = self.api.offers(tools, offered)
            if now != self.offered:
                self.offered = now
                self.tools = self._declaration(tools, offered)
            if self._instructions:
                self.system = "\n\n".join([self.system, *self._instructions])
                self._instructions = []
            return
        if not self.items or self.api.is_reply_tail(self.items[-1]):
            return
        now = self.api.offers(tools, offered)
        declared = {self.api.tool_name(t) for t in self.tools} | self._defined
        by_name = {t["function"]["name"]: t for t in tools}
        added = [n for n in by_name if n in now and n not in self.offered]
        removed = sorted(self.offered - now)
        definitions = [by_name[n] for n in added if n not in declared]
        references = [n for n in added if n in declared]
        instructions, self._instructions = self._instructions, []
        self.offered = now
        self._defined |= {t["function"]["name"] for t in definitions}
        change = self.api.change(instructions, definitions, references, removed)
        if not change:
            return
        if self.api.is_change(self.items[-1]):
            self.items[-1:] = self.api.merge(self.items[-1], change)
        else:
            self.items.extend(change)

    # ------------------------------------------------------------ on disk

    def to_dict(self) -> dict:
        """The record as JSON values."""
        return copy.deepcopy({
            "api": self.api.name, "system": self.system, "tools": self.tools,
            "offered": sorted(self.offered), "defined": sorted(self._defined),
            "items": self.items, "mirror": self._mirror, "calls": self._calls,
            "reply_text": self._reply_text, "finished": self._finished,
            "notes": self._notes, "instructions": self._instructions,
            "inline": self.inline, "notes_at": self._notes_at,
            "cut": self._cut_ids, "begun": self._begun, "stale": self._stale,
            "skip": self._skip, "open": self._open,
            "answer": None if self._answer is None else list(self._answer)})

    @classmethod
    def from_dict(cls, data: Any, api) -> Optional[ProviderRecord]:
        """The record :meth:`to_dict` wrote for *api*, or None for anything
        else."""
        lists = ("tools", "offered", "defined", "items", "mirror", "calls", "finished",
                 "notes", "instructions")
        if not (isinstance(data, dict) and data.get("api") == api.name
                and isinstance(data.get("system"), str)
                and all(isinstance(data.get(k), list) for k in lists)):
            return None
        if not (all(isinstance(i, dict) for i in data["items"] + data["tools"])
                and all(isinstance(m, list) and len(m) == 4 and isinstance(m[2], int)
                        and isinstance(m[3], list) for m in data["mirror"])
                and all(isinstance(c, list) and len(c) == 3
                        for c in data["calls"] + data["finished"])):
            return None
        data = copy.deepcopy(data)
        record = cls(api)
        record.system = data["system"]
        record.tools, record.items = data["tools"], data["items"]
        record.offered, record._defined = set(data["offered"]), set(data["defined"])
        record._mirror, record._calls = data["mirror"], data["calls"]
        record._finished = data["finished"]
        record._notes, record._instructions = data["notes"], data["instructions"]
        record.inline = data.get("inline") is not False
        at = data.get("notes_at")
        record._notes_at = at if isinstance(at, int) else None
        cut = data.get("cut")
        record._cut_ids = [str(i) for i in cut] if isinstance(cut, list) else []
        record._begun, record._stale = data.get("begun") is True, data.get("stale") is True
        record._skip, record._open = data.get("skip") is True, data.get("open") is True
        answer = data.get("answer")
        if (isinstance(answer, list) and len(answer) == 3 and isinstance(answer[1], list)
                and all(isinstance(r, list) and len(r) == 3 for r in answer[1])):
            record._answer = (answer[0], answer[1], str(answer[2]))
        text = data.get("reply_text")
        record._reply_text = text if isinstance(text, str) else None
        return record
