# SPDX-License-Identifier: AGPL-3.0-or-later
"""A question the coder puts for a reason of its own, beside the ordinary one of its tool: the
reasons in words, and what "always" covers for the rest of the session.

The page says both in its language from the codes, every other handler in the English here."""

from __future__ import annotations

import contextlib
import contextvars
from typing import Any, NamedTuple, Optional

#: What a reason lets "always" cover: every call of the tool, this job's command line, or
#: only the same call again.
TOOL, JOB, CALL = "tool", "job", "call"


class Reason(NamedTuple):
    """Why a call is asked about: a *code* of :data:`REASONS`, the *args* of its words, and
    what "always" can *reach*. *keys* are what an "always" of the whole tool adds."""
    code: str
    reach: str
    args: dict[str, str] = {}
    keys: tuple[tuple, ...] = ()


REASONS = {
    "job_kept": "You keep this job running.",
    "job_other": "Another session started this job.",
    "job_unknown": "LocaLM could not tell whose job this is.",
    "git_programs": "With this, the git settings of this project start: {programs}.",
    "git_unread": "The git settings of this project cannot be read. Git may start programs here.",
    "data": "This call reaches LocaLM's own data: {file}.",
    "unread": "Unchanged, not readable: {files}",
    "data_unchecked": "LocaLM could not check whether this call reaches LocaLM's own data.",
    "outside": "In this task the coder has read text from outside, for example a web page.",
    "format": "The model did not write this call in the usual format.",
    "quoted": "This call may come from a text that the coder has read.",
    "reasoning": "This call stands only in the model's reasoning.",
    "unchecked": "The safety check for this command did not run.",
    "code": "This runs code of the project. In this session the coder can change that code without asking.",
}
BOXES = {
    "tool": "{tool}",
    "job": "stopping \"{job}\"",
    "command": "exactly this command",
    "call": "exactly this call",
    "hook": "exactly this hook",
    "check": "exactly this check",
}
#: What the box of a whole tool says besides, by the reason it covers.
ALSO = {
    "git_programs": "also with these programs",
    "git_unread": "also with these programs",
    "outside": "also after text from outside",
    "format": "also in another format",
}


class Box(NamedTuple):
    """What "always" covers: a *code* of :data:`BOXES`, the *args* of its words, the codes of
    :data:`ALSO`, and the *keys* it stores."""
    code: str
    args: dict[str, str]
    also: tuple[str, ...]
    keys: frozenset


class Question:
    """What a question says beside its call: *reasons*, and the *box* or None. The handler
    sets *always* when the person chose it."""

    def __init__(self, reasons=(), box: Optional[Box] = None) -> None:
        self.reasons: tuple[Reason, ...] = tuple(reasons)
        self.box = box
        self.always = False

    def lines(self) -> list[str]:
        """The reasons in English."""
        return [REASONS[r.code].format(**r.args) for r in self.reasons]

    def box_line(self) -> str:
        """What the box says, in English; "" without one."""
        if self.box is None:
            return ""
        also = "".join(f", {text}" for text in dict.fromkeys(ALSO[code] for code in self.box.also))
        return f"always allow {BOXES[self.box.code].format(**self.box.args)} in this session{also}"

    def event(self) -> dict[str, Any]:
        """The fields of the page's event."""
        return {
            "reasons": [{"code": r.code, "args": r.args} for r in self.reasons] or None,
            "box": None if self.box is None else {
                "code": self.box.code, "args": self.box.args, "also": list(self.box.also)},
        }


def exact_key(tool: str, folder, args: str) -> tuple:
    """The key of one call: *tool* with *args* (their canonical text) in *folder*."""
    return ("call", tool, str(folder), args)


def box_for(tool: str, reasons, exact: tuple, command: bool) -> Box:
    """The box of a question about a call of *tool* for *reasons*: the narrowest reach among
    them. *exact* is the key of this one call, *command* whether it is a command line."""
    reaches = {r.reach for r in reasons}
    if CALL in reaches or not reaches:
        checked = {"data", "data_unchecked", "unchecked"} & {r.code for r in reasons}
        return Box("command" if command and checked else "call", {}, (), frozenset({exact}))
    if JOB in reaches:
        job = next(r for r in reasons if r.reach == JOB)
        return Box("job", {"job": job.args["job"]}, (), frozenset(job.keys))
    return Box("tool", {"tool": tool}, tuple(r.code for r in reasons if r.code in ALSO),
               frozenset({("tool", tool), *(key for r in reasons for key in r.keys)}))


_question: contextvars.ContextVar[Optional[Question]] = contextvars.ContextVar(
    "coder_question", default=None)


@contextlib.contextmanager
def asking(question: Optional[Question]):
    """Within the block, the confirmation being asked is *question*."""
    token = _question.set(question)
    try:
        yield
    finally:
        _question.reset(token)


def current_question() -> Optional[Question]:
    """The question of the enclosing :func:`asking` block, or None."""
    return _question.get()
