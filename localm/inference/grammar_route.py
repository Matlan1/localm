# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which route the Kimi and harmony tool-call grammars take on this machine's
llama.cpp runtime.

A grammar character rule matches the text of any token, so a model can write a
control marker (``<|tool_call_end|>``) inside a string and end its call. A newer
llama.cpp keeps every token named in a token rule out of every character rule;
on such a runtime the grammars name their marker tokens and need no text rule
for them. An older one does not, and its grammars refuse the markers' spelling
instead. Which one is loaded is asked of the runtime itself: one probe, in the
runtime's own probe process, per runtime.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Iterator, Optional

from localm.debuglog import logger

_LOCK = threading.Lock()
_ANSWERS: dict[str, Optional[bool]] = {}
_FORCED: Optional[bool] = None


def _runtime_key() -> str:
    """The runtime in use, by file and modification time, so a replaced runtime is
    asked again."""
    try:
        from localm.inference.backends.llamacpp import _loader
        return _loader.runtime_identity()
    except ImportError:
        return "unknown"


def _ask(key: str) -> Optional[bool]:
    """The probe daemon's answer for the runtime *key*, or None. A daemon that
    loaded another runtime than *key* (the runtime changed under it) is stopped
    and asked once more; an answer for another runtime is never used."""
    from localm.inference.backends.llamacpp import _loader
    for attempt in (1, 2):
        answer = _loader.grammar_opaque_tokens_isolated()
        if answer is None:
            return None
        verdict, identity = answer
        if identity == key:
            return verdict
        if attempt == 1:
            _loader.stop_probe_daemon()
    logger.warning("tool-call grammars: the runtime probe answered for another runtime "
                   "(%s) than the one in use (%s)", identity, key)
    return None


def opaque_marker_tokens() -> bool:
    """True when the llama.cpp runtime keeps tokens named in a token rule out of
    every character rule, so the tool-call grammars can name their marker
    tokens. False when it does not, and when the probe cannot tell (logged once
    per runtime); the text route is correct on every runtime. Asked once per
    runtime."""
    if _FORCED is not None:
        return _FORCED
    key = _runtime_key()
    with _LOCK:
        if key in _ANSWERS:
            return bool(_ANSWERS[key])
        try:
            answer = _ask(key)
        except Exception as e:
            logger.warning("tool-call grammars: the llama.cpp runtime could not be asked "
                           "about token rules (%s); the text route is used", e)
            answer = None
        _ANSWERS[key] = answer
    if answer is None:
        logger.warning("tool-call grammars: the llama.cpp runtime did not answer the "
                       "token-rule check; control markers are kept out of strings by "
                       "their spelling (text route), and a string with a length bound "
                       "does not refuse them")
    elif answer:
        logger.info("tool-call grammars: this llama.cpp runtime keeps named tokens out of "
                    "character rules; the Kimi and harmony grammars name their marker "
                    "tokens (token route)")
    else:
        logger.info("tool-call grammars: this llama.cpp runtime lets a character rule "
                    "match a named token; the Kimi and harmony grammars refuse control "
                    "markers by their spelling (text route), and a string with a length "
                    "bound does not refuse them")
    return bool(answer)


@contextlib.contextmanager
def forced(value: Optional[bool]) -> Iterator[None]:
    """Answer *value* for :func:`opaque_marker_tokens` in this block (None: ask the
    runtime), for tests that exercise both routes."""
    global _FORCED
    before = _FORCED
    _FORCED = value
    try:
        yield
    finally:
        _FORCED = before
