# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's turn limit: the question asked when a task reaches it, the
answers to that question, and the note a run that nobody could ask ends with.

An asker is a callable ``(used, limit, default) -> answer``: *used* is the
number of turns the task has used, *limit* the task's turn limit, *default* the
number of turns offered. The answer is an ``int`` (the turns to add; 0 lifts the
limit for the rest of the task), :data:`STOP` (the user stops the task), or None
(nobody answered)."""

from __future__ import annotations

from typing import Callable, Optional, Union

STOP = "stop"

Answer = Optional[Union[int, str]]
Asker = Callable[[int, int, int], Answer]

_STOP_WORDS = {"n", "no", "s", "stop", "q", "quit"}
_NO_LIMIT_WORDS = {"u", "unlimited", "none", "no limit"}
# The most turns one answer adds.
MAX_EXTEND = 100_000


def validate_max_turns(value) -> int:
    """*value* as a turn limit: a whole number of 0 or more, 0 for no limit.
    Takes an ``int``, a float with no fraction (``20.0``) or a string of
    either (``"20"``, ``"20.0"``) and returns the ``int``. Raises
    ``ValueError`` for anything else (a bool, a negative number, a fraction,
    other text)."""
    n = None
    if isinstance(value, int) and not isinstance(value, bool):
        n = value
    elif isinstance(value, (float, str)):
        try:
            f = float(value)
        except ValueError:
            f = None
        if f is not None and f.is_integer():
            n = int(f)
    if n is None or n < 0:
        raise ValueError(
            f"max_turns must be a whole number, 0 for no turn limit; got {value!r}")
    return n


def parse_answer(raw: str, default: int) -> Answer:
    """What *raw*, typed at the turn-limit question, answers: the turns to add
    (*default* for an empty answer, 0 for no limit), :data:`STOP`, or None when
    it is not an answer."""
    text = (raw or "").strip().lower()
    if not text:
        return default
    if text in _STOP_WORDS:
        return STOP
    if text in _NO_LIMIT_WORDS:
        return 0
    try:
        n = int(text)
    except ValueError:
        return None
    return n if 0 <= n <= MAX_EXTEND else None


def ask_on_terminal(used: int, limit: int, default: int) -> Answer:
    """Ask at the terminal whether to give the task more turns. Asks again
    after an answer that is not one of the offered ones. Ctrl+C answers
    :data:`STOP`; a closed input (EOF) answers None."""
    from rich.markup import escape
    from .display import console, print_info, print_warning
    print_warning(f"Turn limit reached: this task has used {used} of its {limit} turns.")
    prompt = (f"  More turns for this task? [Enter] {default} more, a number, "
              "0 for no limit, n to stop: ")
    while True:
        try:
            raw = console.input(escape(prompt))
        except KeyboardInterrupt:
            return STOP
        except EOFError:
            return None
        answer = parse_answer(raw, default)
        if answer is not None:
            return answer
        print_info(f"  Answer a number from 0 to {MAX_EXTEND}, Enter, or n.")


# Who reads the note a task that used all its turns ends with.
FOR_USER = "user"
FOR_PARENT = "parent"
FOR_MCP = "mcp"
FOR_PAGE = "page"
FOR_JOB = "job"


def raise_hint(limit: int, reader: str = FOR_USER) -> str:
    """The note a task that used all its turns ends with when nobody could be
    asked for more: the limit, and how *reader* raises or lifts it.

    *reader* is :data:`FOR_USER` (the localm coder command, the project config
    and the GUI), :data:`FOR_PARENT` (the model that started this task as a
    sub-agent) or :data:`FOR_MCP` (a caller of the run_coder_task tool).
    :data:`FOR_PAGE` is the Coder page, :data:`FOR_JOB` the result of a scheduled job."""
    if reader == FOR_JOB:
        return f"This task used all {limit} turns of its turn limit, so localm ended it. Split it into smaller jobs."
    if reader == FOR_PAGE:
        return (f"This task used all {limit} turns of its turn limit. To give a task "
                "more turns, raise Max turns in the coder setup. 0 means no turn limit.")
    if reader == FOR_PARENT:
        return (f"This sub-agent used all {limit} turns of its turn limit. To give "
                "a sub-agent more turns, start it again with a higher max_turns "
                "(spawn_agent, spawn_agent_background and dispatch_parallel take "
                "max_turns, 1 or more).")
    if reader == FOR_MCP:
        return (f"This task used all {limit} turns of its turn limit. To give it "
                "more turns, call run_coder_task (or start_coder_task) again with a "
                "higher max_turns, or max_turns 0 for no turn limit.")
    return (f"This task used all {limit} turns of its turn limit. To give a task "
            "more turns, raise the limit: --max-turns N on localm coder, max_turns "
            "in .localcoder/config.toml, or Max turns in the GUI coder setup. 0 "
            "means no turn limit.")
