# SPDX-License-Identifier: AGPL-3.0-or-later
"""The two routes of the Kimi and harmony tool-call grammars: the token route on a
runtime that keeps named tokens out of character rules, the text route on every
other, and the one answer that picks between them."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from localm.inference import gbnf, grammar_route
from localm.inference import tool_formats as tf
from localm.inference.tool_calling import Tool
from localm.textnorm import HARMONY_RESERVED_MARKERS, KIMI_CALL_MARKERS

TOOLS = [
    Tool("read_file", "", {"type": "object", "properties": {
        "path": {"type": "string"}, "n": {"type": "integer"}}, "required": ["path"]}),
    Tool("run", "", {"type": "object", "properties": {
        "cmd": {"type": "string", "minLength": 1, "maxLength": 40}}, "required": ["cmd"]}),
]

_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')
_BARE_TOKEN = re.compile(r"<\|[a-z_]+\|>")
_KIMI_ROLE_NAMES = ("im_user", "im_assistant", "im_system", "im_middle")
_HARMONY_TOKEN_NAMES = ("start", "end", "message", "channel", "constrain")


def bare_tokens(grammar: str) -> set[str]:
    return set(_BARE_TOKEN.findall(_QUOTED.sub('""', grammar)))


def quoted_markers(grammar: str) -> list[str]:
    return [q for q in _QUOTED.findall(grammar) if "<|" in q]


def kimi_grammars(tokens: bool) -> dict[str, str]:
    with tf.token_route(tokens):
        return {
            "lazy": tf.KIMI_K2.lazy_grammar(TOOLS),
            "forced": tf.KIMI_K2.forced_grammar(TOOLS),
            "choice": tf.KIMI_K2.choice_grammar(TOOLS),
            "any lazy": tf.KIMI_K2.lazy_grammar(()),
            "any forced": tf.KIMI_K2.forced_grammar(()),
        }


def harmony_grammars(tokens: bool) -> dict[str, str]:
    with tf.token_route(tokens):
        return {
            "lazy": tf.HARMONY.lazy_grammar(TOOLS),
            "forced": tf.HARMONY.forced_grammar(TOOLS),
            "choice": tf.HARMONY.choice_grammar(TOOLS),
            "any lazy": tf.HARMONY.lazy_grammar(()),
            "any forced": tf.HARMONY.forced_grammar(()),
        }


@pytest.mark.parametrize("which", ["lazy", "forced", "choice", "any lazy", "any forced"])
class TestTokenRoute:
    def test_kimi_names_its_marker_tokens_and_writes_no_marker_text(self, which):
        grammar = kimi_grammars(True)[which]
        assert set(quoted_markers(grammar)) <= {'"<|tool_call_begin|>"',
                                                '"<|tool_calls_section_begin|>"'}
        assert bare_tokens(grammar) >= {m for m in KIMI_CALL_MARKERS}
        assert {f"<|{n}|>" for n in _KIMI_ROLE_NAMES} <= bare_tokens(grammar)
        gbnf.check_grammar_structure(grammar)

    def test_harmony_names_its_marker_tokens_and_writes_no_marker_text(self, which):
        grammar = harmony_grammars(True)[which]
        assert set(quoted_markers(grammar)) <= {'"<|channel|>"', '"<|start|>"'}
        assert {f"<|{n}|>" for n in _HARMONY_TOKEN_NAMES} <= bare_tokens(grammar)
        gbnf.check_grammar_structure(grammar)

    def test_strings_and_reasoning_are_the_plain_rules(self, which):
        for grammar in (kimi_grammars(True)[which], harmony_grammars(True)[which]):
            assert "sx-" not in grammar and "h-u-" not in grammar
        if which in ("lazy", "forced", "choice"):
            assert "char{1,40}" in kimi_grammars(True)[which]
            assert "char{1,40}" in harmony_grammars(True)[which]
        assert "h-char{0,1900}" in harmony_grammars(True)["forced"]
        assert "h-char ::= ." in harmony_grammars(True)["forced"]


@pytest.mark.parametrize("which", ["lazy", "forced", "choice", "any lazy", "any forced"])
class TestTextRoute:
    def test_no_marker_is_named_as_a_token(self, which):
        assert bare_tokens(kimi_grammars(False)[which]) == set()
        assert bare_tokens(harmony_grammars(False)[which]) == set()

    def test_strings_refuse_the_markers_by_their_spelling(self, which):
        assert "sx-0" in kimi_grammars(False)[which]
        assert "sx-0" in harmony_grammars(False)[which]
        assert "h-u-body" in harmony_grammars(False)["forced"]


def test_the_route_is_off_by_default_and_each_grammar_is_cached_per_route():
    assert tf.KIMI_K2.lazy_grammar(TOOLS) == kimi_grammars(False)["lazy"]
    assert kimi_grammars(True)["lazy"] != kimi_grammars(False)["lazy"]
    assert harmony_grammars(True)["lazy"] != harmony_grammars(False)["lazy"]
    assert tf.KIMI_K2.lazy_grammar(TOOLS) == kimi_grammars(False)["lazy"]


def test_a_bounded_string_is_the_exact_bound_on_both_routes():
    for tokens in (True, False):
        for grammar in (kimi_grammars(tokens)["lazy"], harmony_grammars(tokens)["lazy"]):
            assert "char{1,40}" in grammar


def test_the_harmony_choice_answer_is_a_token_rule_on_the_token_route_only():
    assert "<|channel|> \"final\" <|message|>" in harmony_grammars(True)["choice"]
    assert '"<|channel|>final<|message|>"' in harmony_grammars(False)["choice"]


def test_the_marker_tokens_the_grammars_name_are_the_ones_textnorm_reserves():
    assert {f"<|{n}|>" for n in _HARMONY_TOKEN_NAMES} <= set(HARMONY_RESERVED_MARKERS)
    assert set(KIMI_CALL_MARKERS) <= bare_tokens(kimi_grammars(True)["lazy"])


class _Calls(list):
    stops: list


class TestTheCapabilityAnswer:
    @pytest.fixture(autouse=True)
    def fresh(self, monkeypatch):
        monkeypatch.setattr(grammar_route, "_ANSWERS", {})
        monkeypatch.setattr(grammar_route, "_runtime_key", lambda: "runtime-1")

    def _ask(self, monkeypatch, replies):
        from localm.inference.backends.llamacpp import _loader
        calls = _Calls()
        stops = []

        def fake():
            calls.append(1)
            reply = replies[min(len(calls), len(replies)) - 1]
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, tuple) or reply is None:
                return reply
            return reply, grammar_route._runtime_key()
        monkeypatch.setattr(_loader, "grammar_opaque_tokens_isolated", fake)
        monkeypatch.setattr(_loader, "stop_probe_daemon", lambda *a, **k: stops.append(1))
        calls.stops = stops
        return calls

    def test_the_runtime_is_asked_once_per_runtime(self, monkeypatch):
        calls = self._ask(monkeypatch, [True])
        assert grammar_route.opaque_marker_tokens() is True
        assert grammar_route.opaque_marker_tokens() is True
        assert len(calls) == 1
        monkeypatch.setattr(grammar_route, "_runtime_key", lambda: "runtime-2")
        self._ask(monkeypatch, [False])
        assert grammar_route.opaque_marker_tokens() is False

    @pytest.mark.parametrize("reply", [None, RuntimeError("daemon gone")])
    def test_an_answer_that_cannot_be_had_is_the_text_route_and_is_logged(self, monkeypatch, reply):
        warnings = []
        monkeypatch.setattr(grammar_route.logger, "warning",
                            lambda message, *args: warnings.append(message % args))
        self._ask(monkeypatch, [reply])
        assert grammar_route.opaque_marker_tokens() is False
        assert any("text route" in w for w in warnings), warnings

    def test_an_answer_for_another_runtime_is_never_used(self, monkeypatch):
        calls = self._ask(monkeypatch, [(True, "other-runtime"), (True, "runtime-1")])
        assert grammar_route.opaque_marker_tokens() is True
        assert len(calls) == 2 and len(calls.stops) == 1

    def test_a_daemon_that_keeps_answering_for_another_runtime_is_the_text_route(self, monkeypatch):
        warnings = []
        monkeypatch.setattr(grammar_route.logger, "warning",
                            lambda message, *args: warnings.append(message % args))
        calls = self._ask(monkeypatch, [(True, "other-runtime")])
        assert grammar_route.opaque_marker_tokens() is False
        assert len(calls) == 2
        assert any("another runtime" in w for w in warnings), warnings

    def test_the_route_taken_is_logged_once(self, monkeypatch):
        lines = []
        monkeypatch.setattr(grammar_route.logger, "info",
                            lambda message, *args: lines.append(message % args))
        self._ask(monkeypatch, [True])
        grammar_route.opaque_marker_tokens()
        grammar_route.opaque_marker_tokens()
        assert len(lines) == 1 and "token route" in lines[0]

    def test_forcing_the_answer_wins_in_its_block_only(self, monkeypatch):
        self._ask(monkeypatch, [False])
        with grammar_route.forced(True):
            assert grammar_route.opaque_marker_tokens() is True
            with grammar_route.forced(False):
                assert grammar_route.opaque_marker_tokens() is False
            assert grammar_route.opaque_marker_tokens() is True
        assert grammar_route.opaque_marker_tokens() is False


class TestTheBackendsRoute:
    def test_a_backend_that_does_not_say_takes_the_text_route(self):
        from localm.plugins.coder.backends.base import BaseLLMBackend
        assert BaseLLMBackend.grammar_marker_tokens(SimpleNamespace()) is False

    @pytest.mark.parametrize("cls_name", ["local_engine.LocalEngineBackend",
                                          "shared_engine.SharedEngineBackend"])
    def test_only_a_llama_cpp_engine_takes_the_runtimes_answer(self, cls_name):
        import importlib

        from localm.inference.backends.gguf import GgufBackend
        module, name = cls_name.split(".")
        cls = getattr(importlib.import_module(f"localm.plugins.coder.backends.{module}"), name)
        gguf = SimpleNamespace(_engine=SimpleNamespace(_backend=object.__new__(GgufBackend)))
        other = SimpleNamespace(_engine=SimpleNamespace(_backend=object()))
        with grammar_route.forced(True):
            assert cls.grammar_marker_tokens(gguf) is True
            assert cls.grammar_marker_tokens(other) is False
        with grammar_route.forced(False):
            assert cls.grammar_marker_tokens(gguf) is False
