# SPDX-License-Identifier: AGPL-3.0-or-later
"""The confirmation-handler protocol: how a tool call reaches a human for approval.

A ``confirm_handler`` is ``Callable[[ToolCall], bool]``. The terminal REPL, the GUI
session (``sessions.CoderSession._confirm``), and anything a third party wires into
``Agent(confirm_handler=...)`` all implement it, so it is a PUBLIC surface.

The protocol grows only by OPTIONAL keywords, negotiated per handler:

    def handler(call) -> bool:                     # the original, still valid
    def handler(call, agent=None) -> bool:         # opts in to the extension
    def handler(call, **kw) -> bool:               # also opts in

``agent`` is the label of the sub-agent whose tool call this is, or None when the
top-level agent is asking for itself.

Negotiation is by signature inspection.
"""

from __future__ import annotations

import contextvars
import inspect
from typing import Any, Optional

# The optional keyword this module negotiates. One name, checked in one place.
_AGENT_KW = "agent"


# Set by a handler whose confirmation got no answer (it timed out).
_UNANSWERED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "coder_confirm_unanswered", default=False)


def mark_unanswered() -> None:
    """Record that the confirmation the calling thread asked for got no answer
    (it timed out). The handler then returns False. :func:`invoke_confirm`
    clears the flag before each call, so it always describes the latest one."""
    _UNANSWERED.set(True)


def consume_unanswered() -> bool:
    """Return and clear the flag :func:`mark_unanswered` set."""
    value = _UNANSWERED.get()
    _UNANSWERED.set(False)
    return value


_PLAN_VERDICT: contextvars.ContextVar[Optional[tuple[str, str]]] = contextvars.ContextVar(
    "coder_confirm_plan_verdict", default=None)


def mark_plan_verdict(verdict: str, feedback: str = "") -> None:
    """Record the answer to a plan approval (``exit_plan_mode``) that carries
    more than approved or not: *verdict* is "autorun" or "revise" and
    *feedback* the user's note for a revision. A handler calls it in the thread
    that asked, just before it returns."""
    _PLAN_VERDICT.set((verdict, feedback))


def consume_plan_verdict() -> Optional[tuple[str, str]]:
    """Return and clear the ``(verdict, feedback)`` pair :func:`mark_plan_verdict`
    set, or None when the handler gave only approved or not."""
    value = _PLAN_VERDICT.get()
    _PLAN_VERDICT.set(None)
    return value


def handler_accepts_agent(handler: Any) -> bool:
    """True when *handler* can be passed the ``agent=`` keyword.

    A builtin or C callable has no introspectable signature and is treated as
    the original one-argument protocol.
    """
    try:
        sig = inspect.signature(handler)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == _AGENT_KW and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY):
            return True
    return False


_ASKER: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "coder_confirm_asker", default=None)


def current_asker() -> Any:
    """The agent whose confirmation the calling thread is asking for (the
    *asker* an enclosing :func:`invoke_confirm` was given), or None."""
    return _ASKER.get()


def invoke_confirm(handler: Any, call: Any, agent: Optional[str] = None,
                   asker: Any = None) -> bool:
    """Ask *handler* to approve *call*, naming the sub-agent when it can be told.

    Returns the handler's answer unchanged; no result is invented here and no
    default is substituted. A handler that raises propagates - callers treat an
    exception as a failed tool, not as an approval.

    *agent* is the asking sub-agent's label, or None for the top-level agent. A
    handler that opts in is passed the keyword ALWAYS, including when the value is
    None, so the call shape depends only on the handler's signature and
    ``def handler(call, agent)`` (no default) works on every confirmation.

    *asker*, when given, is the asking agent object itself; the handler and
    anything it calls read it with :func:`current_asker` (a handler that waits
    for a human uses it to stop waiting once that agent's run is stopped). A
    nested call without one keeps the enclosing call's asker.

    Inspection runs per call and is never cached. The unanswered flag
    (:func:`mark_unanswered`) is cleared before the handler runs.
    """
    _UNANSWERED.set(False)
    _PLAN_VERDICT.set(None)
    token = _ASKER.set(asker) if asker is not None else None
    try:
        if handler_accepts_agent(handler):
            return handler(call, **{_AGENT_KW: agent})
        return handler(call)
    finally:
        if token is not None:
            _ASKER.reset(token)
