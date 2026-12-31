# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model calls made by unattended work (memory consolidation, scheduled jobs).

Such a call shares the loaded model with the chat the user is typing into. On a
model that answers one request at a time, a chat request arriving mid-call waits
for the whole call, so these calls run without the reasoning channel, under a
token cap, and stop as soon as a chat request is waiting.
"""

from __future__ import annotations

import sys

BACKGROUND_MAX_TOKENS = 1024
REASONING_MAX_TOKENS = 4096


class BackgroundYield(BaseException):
    """A background model call stopped because a chat request is waiting for the
    model.

    Derives from BaseException, like ``asyncio.CancelledError``, so a step's own
    ``except Exception`` cannot treat it as a failed model call and carry on with
    the rest of its pass. The caller of the pass catches it and defers the work.
    """


def foreground_waiting(engine) -> bool:
    """True when a request is queued behind the generation now running on *engine*, or this
    process's server holds new replies back until the running work has ended."""
    waiting = getattr(engine, "streams_waiting", 0)
    if isinstance(waiting, int) and not isinstance(waiting, bool) and waiting > 0:
        return True
    server = sys.modules.get("localm.inference.http_server")
    return server is not None and server._runtime_hold is not None


def background_complete(engine, prompt: str, *, yield_to_foreground: bool = False,
                        max_tokens: int = BACKGROUND_MAX_TOKENS,
                        thinking: bool | None = False,
                        stop_requested=None) -> str:
    """Run *prompt* as one user turn and return the raw reply, reasoning included.

    The reply is generated with thinking off (*thinking* False; None leaves it to the
    model, for a call the user is waiting on), with temperature 0 whatever is set for
    chats, and at most *max_tokens* tokens. With
    *yield_to_foreground*, raises :class:`BackgroundYield` before starting, or
    between two tokens, once a request is waiting for the model; the generation is
    cancelled and the model is free for that request. A reply cut at *max_tokens*, or
    ended because it only repeated itself, is logged as a warning and returned as it stands. Once *stop_requested*
    (a function returning a bool) returns True, the generation is cancelled and
    what was written is returned.
    """
    if yield_to_foreground and foreground_waiting(engine):
        raise BackgroundYield()
    from localm.inference.backends.base import stream_stop_check
    stopped = stop_requested or (lambda: False)
    parts: list[str] = []
    with stream_stop_check(stopped):
        stream = engine.chat_stream(
            [{"role": "user", "content": prompt}], max_tokens=max_tokens,
            temperature=0.0, thinking=thinking)
        try:
            for chunk in stream:
                parts.append(chunk)
                if stopped():
                    break
                if yield_to_foreground and foreground_waiting(engine):
                    raise BackgroundYield()
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
    if getattr(engine, "last_finish_reason", "stop") == "length":
        from localm.debuglog import logger
        if getattr(engine, "last_repeating", False) is True:
            logger.warning("background model call only repeated itself; it was ended")
        else:
            logger.warning("background model call hit its %d-token limit; the reply is "
                           "cut short", max_tokens)
    return "".join(parts)
