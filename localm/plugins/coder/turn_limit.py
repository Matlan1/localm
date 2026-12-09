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
    """*value* as a turn limit: a whole number, 0 for no limit. Raises
    ``ValueError`` for anything else (a bool, a negative number, a fraction,
    text)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"max_turns must be a whole number, 0 for no turn limit; got {value!r}")
    return value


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


def raise_hint(limit: int) -> str:
    """The note a task that used all its turns ends with when nobody could be
    asked for more: the limit, and how to raise or lift it."""
    return (f"This task used all {limit} turns of its turn limit. To give a task "
            "more turns, raise the limit: --max-turns N on localm coder, max_turns "
            "in .localcoder/config.toml, or Max turns in the GUI coder setup. 0 "
            "means no turn limit.")
