# SPDX-License-Identifier: AGPL-3.0-or-later
"""
In-process coder backend backed by the inference Engine.

Used for a CPU-RESIDENT reviewer model: a small local model loaded in the coder's
OWN process, separate from the localm server's GPU model. That gives a genuinely
HETEROGENEOUS review (a different model than the one that wrote the code) that is
also fully LOCAL and PRIVATE - no cloud, no off-machine traffic - and on CPU
(``n_gpu_layers=0`` / ``device="cpu"``) so it never touches the server's GPU VRAM
or evicts the main model. The trade-off is latency: a CPU load plus slow CPU
inference, paid only when the (opt-in) reviewer runs.

The model is loaded lazily on first use; a load failure surfaces through the
caller, which for the reviewer is fail-open (a broken reviewer never blocks).
"""

from __future__ import annotations

from typing import Callable, Iterator, Optional

from localm.textnorm import ThinkSplitter, split_think

from .base import BaseLLMBackend


def engine_status_relay(on_status: Callable[[str, Optional[str]], None]
                        ) -> Callable[[str], None]:
    """An ``Engine.chat_stream`` ``on_status`` that passes each status to
    *on_status* with its code (``status_code_of``)."""
    from localm.inference.protocol import status_code_of

    def _relay(text: str) -> None:
        on_status(text, status_code_of(text))
    return _relay

# Generation kwargs the inference Engine.chat_stream accepts; anything else the
# coder passes (it forwards arbitrary gen_kwargs) is dropped so the call cannot
# raise a TypeError.
_ENGINE_GEN_KWARGS = frozenset({
    "max_tokens", "temperature", "top_p", "top_k", "repeat_penalty", "grammar",
    "grammar_lazy", "grammar_triggers", "seed", "thinking",
})


def _engine_finish(engine) -> str:
    """Why *engine*'s most recent generation on this thread ended
    (``Engine.last_finish_reason``), "" when it does not say."""
    reason = getattr(engine, "last_finish_reason", "")
    return reason if isinstance(reason, str) else ""


def _engine_grammar_dropped(engine) -> bool:
    """True when *engine*'s most recent generation on this thread was made
    without its grammar (``Engine.last_grammar_dropped``)."""
    return getattr(engine, "last_grammar_dropped", False) is True


def engine_repeating(engine) -> bool:
    """True when *engine*'s most recent generation on this thread was ended because it
    only repeated itself (``Engine.last_repeating``)."""
    return getattr(engine, "last_repeating", False) is True


def _exit_marker(gen: dict):
    """The think-split exit marker for these engine kwargs (see
    ``gbnf.think_exit_marker``): a call the lazy tool grammar forced inside an
    open think block is the answer, as it is on the server."""
    from localm.inference.gbnf import think_exit_marker
    return think_exit_marker(gen.get("grammar_lazy"), gen.get("grammar_triggers"))


class LocalEngineBackend(BaseLLMBackend):
    """A BaseLLMBackend that runs an in-process inference Engine (e.g. a small GGUF
    on CPU). Construction validates the model path but does NOT load weights; the
    first chat() loads them."""

    clamps_reply_limit = True
    is_localm = True

    def __init__(self, model_path: str, *, device: str = "cpu",
                 n_gpu_layers: int = 0, display_name=None) -> None:
        from localm.inference.engine import Engine, model_display_name
        # Engine.__init__ -> create_backend validates the path is a GGUF/HF model
        # (raises ValueError otherwise) but does not load it.
        self._engine = Engine(model_path, device=device,
                              n_gpu_layers=n_gpu_layers, display_name=display_name)
        self._model_id = display_name or model_display_name(model_path)
        self._loaded = False
        self._last_reasoning = ""
        # supports_grammar (BaseLLMBackend) gates whether callers (context.py's
        # tool-call forcing and JSON-summary compaction) trust this backend to
        # enforce a GBNF grammar it is handed rather than generating
        # unconstrained. Deferred to the Engine's own capability property
        # (engine.py's supports_grammar -> backend.supports_grammar), so an
        # HF-backed reviewer model with xgrammar installed reports True and a
        # GgufBackend reports True unconditionally.
        self.supports_grammar = self._engine.supports_grammar

    def grammar_marker_tokens(self) -> bool:
        from localm.inference.backends.gguf import GgufBackend
        if not isinstance(getattr(self._engine, "_backend", None), GgufBackend):
            return False
        from localm.inference import grammar_route
        return grammar_route.opaque_marker_tokens()

    def tool_format_signals(self) -> tuple:
        """``(tool format, template reasoning, model id)`` read from the chat
        template of the engine's model file (``capabilities.path_template_signals``);
        ``(None, None, model id)`` when it cannot be read."""
        from pathlib import Path

        from localm.model_manager.capabilities import path_template_signals
        path = getattr(self._engine, "model_path", None)
        if not isinstance(path, str) or not path:
            return None, None, self._model_id
        try:
            _tool_use, reasoning, fmt = path_template_signals(Path(path))
        except (OSError, ValueError) as e:
            from localm.debuglog import logger
            logger.debug("coder tool format: the template of %s could not be read "
                         "(%s: %s)", path, type(e).__name__, e)
            return None, None, self._model_id
        return fmt, reasoning, self._model_id

    def tool_call_markers(self) -> tuple:
        """``(openers, closers)``: the engine's model's own tool-call openings
        and closings (``capabilities.path_call_markers``); ``((), ())`` when
        they cannot be read."""
        from pathlib import Path

        from localm.model_manager.capabilities import path_call_markers
        path = getattr(self._engine, "model_path", None)
        if not isinstance(path, str) or not path:
            return (), ()
        try:
            return path_call_markers(Path(path))
        except (OSError, ValueError) as e:
            from localm.debuglog import logger
            logger.debug("coder tool format: the call markers of %s could not be read "
                         "(%s: %s)", path, type(e).__name__, e)
            return (), ()

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._engine.load()
            self._loaded = True

    @staticmethod
    def _gen(kwargs: dict) -> dict:
        return {k: v for k, v in kwargs.items()
                if k in _ENGINE_GEN_KWARGS and v is not None}

    @property
    def last_reasoning(self) -> str:
        """The most recent call's reasoning text, with the think tags removed;
        empty when the model produced none."""
        return self._last_reasoning

    def count_prompt_tokens(self, messages: list[dict]) -> Optional[int]:
        """The tokens *messages* take as a prompt of the engine's model, counted
        by its own tokenizer; None when the engine can only estimate them (an
        unloaded model, a failed count) or refuses the text (logged at DEBUG)."""
        try:
            n = self._engine.count_messages_tokens_exact(messages)
        except Exception as e:
            from localm.debuglog import logger
            logger.debug("coder: the engine could not count the prompt: %r", e)
            return None
        return n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else None

    def chat(self, messages: list[dict], **kwargs) -> str:
        """The answer alone: a thinking model's ``<think>`` scratchpad is
        split off and latched as ``last_reasoning``."""
        self._ensure_loaded()
        self._last_reasoning = ""
        self.last_finish_reason = ""
        self.last_grammar_dropped = self.last_repeating = False
        gen = self._gen(kwargs)
        text = "".join(self._engine.chat_stream(messages, **gen))
        self.last_finish_reason = _engine_finish(self._engine)
        self.last_grammar_dropped = _engine_grammar_dropped(self._engine)
        self.last_repeating = engine_repeating(self._engine)
        answer, reasoning = split_think(text, exit_marker=_exit_marker(gen))
        self._last_reasoning = reasoning
        return answer

    def chat_stream(self, messages: list[dict],
                    on_reasoning: Optional[Callable[[str], None]] = None,
                    on_status: Optional[Callable[[str, Optional[str]], None]] = None,
                    **kwargs) -> Iterator[str]:
        """The answer's pieces; reasoning pieces go to ``on_reasoning`` and are
        never yielded. Engine statuses go to ``on_status``."""
        self._ensure_loaded()
        self._last_reasoning = ""
        self.last_finish_reason = ""
        self.last_grammar_dropped = self.last_repeating = False
        gen = self._gen(kwargs)
        if on_status is not None:
            gen["on_status"] = engine_status_relay(on_status)
        splitter = ThinkSplitter(exit_marker=_exit_marker(gen))
        reasoning_parts: list[str] = []

        def _route(reasoning: str) -> None:
            if reasoning:
                reasoning_parts.append(reasoning)
                if on_reasoning is not None:
                    on_reasoning(reasoning)

        try:
            for piece in self._engine.chat_stream(messages, **gen):
                content, reasoning = splitter.feed(piece)
                _route(reasoning)
                if content:
                    yield content
            self.last_finish_reason = _engine_finish(self._engine)
            self.last_grammar_dropped = _engine_grammar_dropped(self._engine)
            self.last_repeating = engine_repeating(self._engine)
            content, reasoning = splitter.flush()
            _route(reasoning)
            if content:
                yield content
        finally:
            self._last_reasoning = "".join(reasoning_parts)

    @property
    def model_id(self) -> str:
        return self._model_id

    def unload(self) -> None:
        """Free the model (CPU RAM). Best-effort."""
        try:
            self._engine.unload()
        finally:
            self._loaded = False
