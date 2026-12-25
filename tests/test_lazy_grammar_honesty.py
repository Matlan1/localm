"""A dropped lazy grammar must reach the caller.

The acceptance criterion these tests encode:

    a caller that requested lazy grammar and received unconstrained output can tell
    FROM THE RESPONSE ALONE, without parsing the content.

xgrammar is NOT installed in this venv, so ``HFBackend.supports_grammar`` is False
and the BASE class refuses every grammar with GRAMMAR_UNSUPPORTED_MESSAGE before the
lazy branch is ever reached. Every fixture below therefore forces
``supports_grammar`` True to reach the lazy arm, and the assertions check WHICH
refusal fired - the lazy message present AND the blanket one absent - never merely
that some refusal happened.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from localm.inference.backends.base import (
    GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE,
    GRAMMAR_LAZY_NO_TRIGGERS_MESSAGE,
    GRAMMAR_LAZY_UNSUPPORTED_MESSAGE,
    GRAMMAR_LOAD_FAILED_MESSAGE,
    GRAMMAR_UNSUPPORTED_MESSAGE,
    BaseBackend,
    GrammarUnsupportedError,
    InvalidGrammarError,
)
from localm.inference.backends.hf import HFBackend
from localm.inference.engine import Engine
from localm.inference.http_server import create_app

_TEXT_MSG = [{"role": "user", "content": "hello"}]
_GRAMMAR = 'root ::= "yes" | "no"'
_TRIGGERS = [r"(<tool_call>[\s\S]*)"]


# --------------------------------------------------------------------------- #
#  Harness                                                                     #
# --------------------------------------------------------------------------- #

class _RecordingBackend(BaseBackend):
    """Records whether generation actually ran.

    ``chat_stream_calls == []`` is the load-bearing assertion in the route tests:
    an empty list proves no unconstrained text was generated and returned as
    though it satisfied the grammar. It is asserted BEFORE the status code, so a
    failure reports the LOSS rather than a number.
    """

    supports_grammar = True

    def __init__(self) -> None:
        self.chat_stream_calls: list[dict] = []

    def load(self) -> None: ...
    def unload(self) -> None: ...

    @property
    def loaded(self) -> bool:
        return True

    def chat_stream(self, messages: list[dict], **kwargs) -> Iterator[str]:
        self.chat_stream_calls.append(dict(kwargs))
        yield "unconstrained text"


class _HFLikeBackend(HFBackend):
    """The REAL ``HFBackend.validate_grammar``, with only the model half stubbed.

    Subclasses rather than re-implementing the refusal, so the shipped contract
    is what runs. ``supports_grammar`` is a class attribute here, shadowing
    HFBackend's ``find_spec("xgrammar")`` property - see the module docstring.
    """

    supports_grammar = True

    def __init__(self) -> None:
        self.model_path = "test-model"
        self._runner = None
        self._loaded = True
        self._supports_images = False
        self._can_embed = False
        self._is_multimodal = False
        self.chat_stream_calls: list[dict] = []

    @property
    def loaded(self) -> bool:
        return True

    def load(self) -> None: ...
    def unload(self) -> None: ...


class _HFLikeRecording(_HFLikeBackend):
    """As above, but generation is a recorder so the route tests can prove it never
    ran. ``HFBackend.chat_stream``'s own guard is tested separately, unstubbed."""

    def chat_stream(self, messages: list[dict], **kwargs) -> Iterator[str]:
        self.chat_stream_calls.append(dict(kwargs))
        yield "unconstrained text"


class _EngineWithBackend(Engine):
    """A real Engine (real ``validate_grammar`` delegation) over a hand-built
    backend. Subclassed, not constructed: ``Engine.__init__`` calls
    ``create_backend`` and would resolve a real model file."""

    def __init__(self, backend: BaseBackend) -> None:
        from localm.inference.engine import _LOAD_LOCK
        self.model_path = "test-model.gguf"
        self.display_name = "test-model"
        self._load_lock = _LOAD_LOCK
        self._backend = backend
        self.active_requests = 0
        self.unloading = False


def _post(engine, payload: dict):
    with TestClient(create_app(engine)) as client:
        return client.post("/v1/chat/completions", json=payload)


def _lazy_payload(**over) -> dict:
    body = {
        "model": "test-model",
        "messages": _TEXT_MSG,
        "grammar": _GRAMMAR,
        "grammar_lazy": True,
        "grammar_triggers": _TRIGGERS,
        "stream": False,
    }
    body.update(over)
    return body


# --------------------------------------------------------------------------- #
#  The route-level refusal                                                    #
# --------------------------------------------------------------------------- #

def test_lazy_refusal_reaches_the_caller_and_nothing_is_generated():
    """Ask for lazy, get told, generate nothing.

    Drives the REAL HFBackend.validate_grammar through the REAL Engine through the
    REAL route, so the ARRANGEMENT of those three is what is exercised.
    """
    backend = _HFLikeRecording()
    r = _post(_EngineWithBackend(backend), _lazy_payload())

    # No unconstrained text was produced.
    assert backend.chat_stream_calls == [], (
        "generation RAN for a lazy grammar this backend cannot apply - the caller "
        "received unconstrained text presented as a normal completion")
    assert r.status_code == 400
    body = r.text
    # WHICH refusal fired: the lazy one, not the blanket supports_grammar refusal.
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE in body
    assert GRAMMAR_UNSUPPORTED_MESSAGE not in body


def test_lazy_refusal_is_identical_on_the_streaming_path():
    """Streaming must refuse with the same status and reason, not open a 200 SSE
    stream and then degrade inside it - once bytes are committed the caller can no
    longer be told anything by the response."""
    backend = _HFLikeRecording()
    r = _post(_EngineWithBackend(backend), _lazy_payload(stream=True))

    assert backend.chat_stream_calls == []
    assert r.status_code == 400
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE in r.text


def test_a_backend_that_can_do_lazy_is_still_served():
    """The control, and the no-regression guard for the GGUF path.

    The refusal is targeted at backends that PROVED they cannot do lazy, never
    applied to every lazy request. A backend that declares grammar support and
    does not override validate_grammar (the GGUF shape) generates normally.
    """
    backend = _RecordingBackend()
    r = _post(_EngineWithBackend(backend), _lazy_payload())

    assert r.status_code == 200, r.text
    assert len(backend.chat_stream_calls) == 1
    assert backend.chat_stream_calls[0].get("grammar_lazy") is True
    assert backend.chat_stream_calls[0].get("grammar") == _GRAMMAR


def test_non_lazy_grammar_on_the_same_backend_is_untouched():
    """The lazy refusal must not leak into the ordinary grammar path: this backend
    can constrain generation, it just cannot do it lazily."""
    backend = _HFLikeRecording()
    r = _post(_EngineWithBackend(backend), _lazy_payload(grammar_lazy=False,
                                                         grammar_triggers=None))
    assert r.status_code == 200, r.text
    assert len(backend.chat_stream_calls) == 1


# --------------------------------------------------------------------------- #
#  The backend-level backstop: a caller that never went through the route      #
# --------------------------------------------------------------------------- #

def test_hf_validate_grammar_names_the_lazy_mode_not_the_missing_extra():
    b = _HFLikeBackend()
    b.validate_grammar(_GRAMMAR)                 # non-lazy: allowed
    b.validate_grammar(None, lazy=True)          # no grammar: nothing to refuse
    with pytest.raises(GrammarUnsupportedError) as ei:
        b.validate_grammar(_GRAMMAR, lazy=True)
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE in str(ei.value)
    assert GRAMMAR_UNSUPPORTED_MESSAGE not in str(ei.value)


def test_only_a_missing_package_is_refused_as_one(monkeypatch):
    """The page offers the install by this text, so a model whose grammar failed earlier,
    with the package there, and an EXL2 model must not carry it."""
    import importlib.util

    from localm.inference.backends.base import GRAMMAR_PACKAGE_MISSING_MESSAGE
    from localm.inference.backends.hf import HFBackend
    from localm.plugins.builtin.exllama.backend import ExllamaBackend

    def refusal(backend):
        with pytest.raises(GrammarUnsupportedError) as err:
            backend.validate_grammar(_GRAMMAR)
        return str(err.value)

    missing, failed = HFBackend.__new__(HFBackend), HFBackend.__new__(HFBackend)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    assert refusal(missing) == GRAMMAR_PACKAGE_MISSING_MESSAGE
    assert GRAMMAR_UNSUPPORTED_MESSAGE in GRAMMAR_PACKAGE_MISSING_MESSAGE
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: object())
    missing.validate_grammar(_GRAMMAR)
    failed._grammar_unsupported = True
    assert refusal(failed) == GRAMMAR_UNSUPPORTED_MESSAGE
    assert refusal(ExllamaBackend.__new__(ExllamaBackend)) == GRAMMAR_UNSUPPORTED_MESSAGE


def test_hf_chat_stream_refuses_lazy_even_when_validate_grammar_was_skipped():
    """Mirrors the image-rejection guarantee directly above it in chat_stream: ANY
    caller is refused, including one that never loaded the model or never called
    validate_grammar. ``_runner`` is None here, so if the guard did not fire first
    the failure would be a RuntimeError about the model not being loaded - a
    different, misleading error - rather than unconstrained generation."""
    b = _HFLikeBackend()
    with pytest.raises(GrammarUnsupportedError) as ei:
        list(b.chat_stream(_TEXT_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                           grammar_triggers=_TRIGGERS))
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE in str(ei.value)


def test_every_validate_grammar_override_accepts_the_lazy_keyword():
    """The routes call ``validate_grammar(g, lazy=...)`` by keyword, so an
    override with a ``(self, grammar)`` signature turns EVERY grammar request on
    that backend into a TypeError."""
    from localm.inference.backends.gguf import GgufBackend

    for cls in (BaseBackend, GgufBackend, HFBackend, Engine):
        params = inspect.signature(cls.validate_grammar).parameters
        assert "lazy" in params, f"{cls.__name__}.validate_grammar dropped `lazy`"
        assert params["lazy"].kind is inspect.Parameter.KEYWORD_ONLY, (
            f"{cls.__name__}.validate_grammar must take `lazy` keyword-only")


# --------------------------------------------------------------------------- #
#  The worker: never return "unconstrained" to mean "I gave up"                #
# --------------------------------------------------------------------------- #

def test_grammar_processor_raises_when_xgrammar_is_missing(monkeypatch):
    """A None entry in sys.modules makes the import statement itself raise
    ImportError, whether or not the grammar extra is installed."""
    from localm.inference.backends._hf_worker import _grammar_processor

    monkeypatch.setitem(sys.modules, "xgrammar", None)
    with pytest.raises(GrammarUnsupportedError) as err:
        _grammar_processor(_GRAMMAR, object(), object())
    assert str(err.value) == GRAMMAR_UNSUPPORTED_MESSAGE


def test_grammar_processor_reports_an_installed_xgrammar_that_fails_to_load(monkeypatch):
    """xgrammar whose native bindings refuse to load raises a RuntimeError, not
    an ImportError, at import time. That is refused with the load-failure
    message, not the install hint."""
    import importlib.abc

    from localm.inference.backends._hf_worker import _grammar_processor

    class _BrokenBindings(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "xgrammar":
                raise RuntimeError("Failed to load dynamic shared library xgrammar_bindings")
            return None

    monkeypatch.delitem(sys.modules, "xgrammar", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BrokenBindings(), *sys.meta_path])
    with pytest.raises(GrammarUnsupportedError) as err:
        _grammar_processor(_GRAMMAR, object(), object())
    assert str(err.value) == GRAMMAR_LOAD_FAILED_MESSAGE
    assert isinstance(err.value.__cause__, RuntimeError)


def test_grammar_processor_returns_none_only_when_no_grammar_was_asked_for():
    from localm.inference.backends._hf_worker import _grammar_processor

    assert _grammar_processor(None, object(), object()) is None
    assert _grammar_processor("", object(), object()) is None


def test_grammar_processor_raises_invalid_grammar_when_compilation_fails(monkeypatch):
    """A grammar xgrammar cannot compile is the same event as the native GBNF parser
    returning NULL on the GGUF side, which already raises InvalidGrammarError and
    becomes a 400 naming the grammar. It must not silently become unconstrained
    text. xgrammar is not installed here, so a stand-in module supplies the failure
    - the code path under test is this module's own except-arm, not xgrammar."""
    import types

    from localm.inference.backends import _hf_worker

    xgr = types.ModuleType("xgrammar")

    class _Info:
        @staticmethod
        def from_huggingface(tokenizer, vocab_size=None):
            return object()

    class _Compiler:
        def __init__(self, info): ...
        def compile_grammar(self, grammar):
            raise ValueError("bad rule at line 1")

    xgr.TokenizerInfo = _Info
    xgr.GrammarCompiler = _Compiler
    contrib = types.ModuleType("xgrammar.contrib")
    hf_mod = types.ModuleType("xgrammar.contrib.hf")
    hf_mod.LogitsProcessor = lambda compiled: object()
    monkeypatch.setitem(sys.modules, "xgrammar", xgr)
    monkeypatch.setitem(sys.modules, "xgrammar.contrib", contrib)
    monkeypatch.setitem(sys.modules, "xgrammar.contrib.hf", hf_mod)
    # `transformers` MUST be stubbed too: the code under test imports xgrammar AND
    # `from transformers import LogitsProcessorList` in the SAME try, so without
    # transformers that import raises first and the except-ImportError arm returns
    # GrammarUnsupportedError, never reaching the compile failure this test pins.
    # transformers is in neither core nor the dev/rag extras, so stubbing it makes
    # the test independent of whether it is installed.
    tfm = types.ModuleType("transformers")
    tfm.LogitsProcessorList = list
    monkeypatch.setitem(sys.modules, "transformers", tfm)

    with pytest.raises(InvalidGrammarError) as ei:
        _hf_worker._grammar_processor(_GRAMMAR, object(), object())
    assert "bad rule at line 1" in str(ei.value)


def test_hf_worker_chat_stream_refuses_lazy_rather_than_dropping_it():
    """Third line of defence, for a caller driving HFWorker directly.

    ``_runner``/``_tokenizer`` are absent on this minimal stub, so the test can
    only pass if the refusal happens BEFORE any generation setup.
    """
    from localm.inference.backends._hf_worker import HFWorker

    w = object.__new__(HFWorker)
    w._is_multimodal = False
    with pytest.raises(GrammarUnsupportedError) as ei:
        list(HFWorker.chat_stream(w, _TEXT_MSG, grammar=_GRAMMAR,
                                  grammar_lazy=True, grammar_triggers=_TRIGGERS))
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE in str(ei.value)


# --------------------------------------------------------------------------- #
#  The two messages must stay distinguishable                                  #
# --------------------------------------------------------------------------- #

def test_the_two_refusal_messages_cannot_be_confused():
    """``coder/agent/context.py`` routes its recovery by SUBSTRING-matching these
    two messages, and the lazy one is tested first. If either became a substring
    of the other, a lazy refusal would take the blanket branch and disable the
    forced tool-call grammar too."""
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE not in GRAMMAR_UNSUPPORTED_MESSAGE
    assert GRAMMAR_UNSUPPORTED_MESSAGE not in GRAMMAR_LAZY_UNSUPPORTED_MESSAGE
    assert "lazy" in GRAMMAR_LAZY_UNSUPPORTED_MESSAGE.lower()
    assert GRAMMAR_LAZY_UNSUPPORTED_MESSAGE not in GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE
    assert GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE not in GRAMMAR_LAZY_UNSUPPORTED_MESSAGE


_SETTINGS_PERF_JS = (Path(__file__).resolve().parents[1] / "localm" / "plugins" / "gui"
                     / "static" / "app" / "settings-perf.js")


def test_grammar_refusals_carry_the_retry_phrase():
    """The GUI's web-tool turn retries without its lazy grammar only when the
    400 detail contains "would be ignored". Every capability refusal carries
    that phrase; the lazy-without-triggers 400 is a caller error and does not."""
    with open(_SETTINGS_PERF_JS, encoding="utf-8") as f:
        assert 'String(e.detail).includes("would be ignored")' in f.read()
    from localm.inference.backends.base import GRAMMAR_FAULTED_MESSAGE
    for message in (GRAMMAR_UNSUPPORTED_MESSAGE, GRAMMAR_LAZY_UNSUPPORTED_MESSAGE,
                    GRAMMAR_DIFFUSION_UNSUPPORTED_MESSAGE, GRAMMAR_FAULTED_MESSAGE):
        assert "would be ignored" in message
    assert "would be ignored" not in GRAMMAR_LAZY_NO_TRIGGERS_MESSAGE
