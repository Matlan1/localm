# SPDX-License-Identifier: AGPL-3.0-or-later
"""Abstract LLM backend."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Iterator, Optional


class ModelSwitchUnsupported(RuntimeError):
    """The backend has no set_model, so it cannot be repointed at another
    model in place."""


class BaseLLMBackend(ABC):
    """
    Minimal interface that all backends must satisfy.

    The agent loop only calls ``chat()`` (for tool-use turns) and
    ``chat_stream()`` (for the final response shown to the user).
    """

    # Subclasses pointing at a local GBNF-capable server set this to True
    supports_grammar: bool = False

    # True when the model server fits a reply limit longer than its context
    # window leaves to the room there is, instead of refusing the request.
    clamps_reply_limit: bool = False

    def grammar_marker_tokens(self) -> bool:
        """True when this backend runs on the llama.cpp runtime of this machine
        and that runtime keeps tokens named in a grammar's token rule out of every
        character rule, so the Kimi and harmony call grammars can name their
        marker tokens (``localm.inference.grammar_route``). False for a backend
        whose runtime is not known from here."""
        return False

    # Whether this backend sends the OpenAI-compatible ``tools`` / ``tool_choice``
    # request fields to its server. Defaults to True: the only consumer is the
    # warning that fires when a caller ASKED for native tools and will not get
    # them, so a backend that has never declared an answer does not manufacture
    # that warning. A backend that does not send them overrides this to False -
    # see ``HTTPBackend.supports_native_tools``, which does that for localm's own
    # server.
    supports_native_tools: bool = True

    # Why the most recent reply ended, as the server or engine said it: "length"
    # when the token limit cut it, "stop" when the model ended it, "" when the
    # backend was not told.
    last_finish_reason: str = ""

    # True when the most recent reply was generated without the grammar it was
    # sent with (the server's ``localm_grammar: "dropped"``, or the engine's
    # ``last_grammar_dropped``); False when it was applied or the backend was
    # not told.
    last_grammar_dropped: bool = False

    # True when a localm makes the replies: it ends a reply that only repeats itself and
    # says so (``last_repeating``), and ``thinking=False`` reaches its model.
    is_localm: bool = False

    # True when that localm ended the most recent reply because it only repeated itself.
    last_repeating: bool = False

    def count_prompt_tokens(self, messages: list[dict]) -> Optional[int]:
        """The number of tokens *messages* (the system prompt first) take as a
        prompt of this backend's model, counted by that model's own tokenizer,
        or None when this backend cannot count them."""
        return None

    @abstractmethod
    def chat(self, messages: list[dict], **kwargs) -> str:
        """Send messages, return the complete response string."""

    @abstractmethod
    def chat_stream(self, messages: list[dict],
                    on_reasoning: Optional[Callable[[str], None]] = None,
                    on_status: Optional[Callable[[str, Optional[str]], None]] = None,
                    **kwargs) -> Iterator[str]:
        """Send messages, yield VISIBLE text pieces as they arrive.

        ``on_status`` is an OPTIONAL side channel called with
        ``(text, code)`` for each status the model or server reports before
        or between pieces (loading the model, processing the prompt, waiting
        for another request): ``text`` is the English status, a
        ``localm.inference.protocol.StatusText`` when the status carries args, and
        ``code`` its stable id from
        ``localm.inference.protocol.STATUS_CODE_BY_TEXT``, or None. A backend
        without statuses ignores it.

        ``on_reasoning`` is an OPTIONAL side channel: a backend that can split a
        thinking model's reasoning from its answer (e.g. the OpenAI-compatible
        ``reasoning_content`` delta field) calls it with each reasoning piece as
        it streams, instead of mixing that text into the yielded content. A
        backend without a reasoning channel simply ignores the callback - the
        agent loop never requires it to fire. Never yield reasoning inline (e.g.
        wrapped in ``<think>`` tags): callers of this Iterator have no splitter
        downstream, so an inlined tag would leak into the visible answer, the
        audit log, and conversation history verbatim."""

    @property
    def model_id(self) -> str:
        return "(unknown)"
