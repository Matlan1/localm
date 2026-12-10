# SPDX-License-Identifier: AGPL-3.0-or-later
"""The end-of-run reflection of the coder yields a lesson from a thinking model:
the call asks for no thinking, and a reply the token limit cut is logged with its
token count."""

from __future__ import annotations

import json
import logging
import threading

import pytest

from localm.plugins.coder.agent.session import REFLECTION_MAX_TOKENS, _reflection_complete
from localm.plugins.coder.episodes import EpisodeStore, ReflectionAbandoned, reflect_and_store

ANSWER = json.dumps({"summary": "added divide", "what_worked": "a zero guard",
                     "what_failed": "", "lesson": "guard the divisor first"})


class _Backend:
    """A chat backend whose replies and finish reasons are scripted."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[dict] = []
        self.last_finish_reason = ""
        self.last_usage: dict = {}

    def chat(self, messages, **kwargs):
        self.calls.append(kwargs)
        text, finish = self.script.pop(0)
        self.last_finish_reason = finish
        self.last_usage = {"completion_tokens": REFLECTION_MAX_TOKENS if finish == "length" else 80}
        return text


def _reflect(tmp_path, backend):
    store = EpisodeStore(tmp_path / "proj", root=tmp_path)
    failed: list = []
    episode = reflect_and_store(
        store, task="add divide", diff="+def divide(a, b): ...", outcome="success",
        files=["calc.py"], turns=3, complete=_reflection_complete(backend, None, None, failed))
    return store, episode, failed


def test_the_reflection_asks_for_no_thinking(tmp_path):
    backend = _Backend([(ANSWER, "stop")])
    _, episode, _ = _reflect(tmp_path, backend)
    assert backend.calls == [{"max_tokens": REFLECTION_MAX_TOKENS, "thinking": False}]
    assert episode.lesson == "guard the divisor first"


def test_a_reply_cut_by_the_limit_is_logged_with_its_token_count(tmp_path, caplog):
    backend = _Backend([("<think>still reasoning", "length")])
    with caplog.at_level(logging.WARNING):
        store, _, _ = _reflect(tmp_path, backend)
    assert len(backend.calls) == 1
    cut = [r.getMessage() for r in caplog.records if "token limit" in r.getMessage()]
    assert cut and f"{REFLECTION_MAX_TOKENS} tokens generated, cap {REFLECTION_MAX_TOKENS}" in cut[0]
    assert not store.path.exists()


def test_a_reply_that_ended_normally_logs_no_cut_warning(tmp_path, caplog):
    backend = _Backend([(ANSWER, "stop")])
    with caplog.at_level(logging.WARNING):
        _reflect(tmp_path, backend)
    assert not [r for r in caplog.records if "token limit" in r.getMessage()]


def test_a_cut_reply_with_an_answer_is_used(tmp_path):
    backend = _Backend([(ANSWER, "length")])
    _, episode, _ = _reflect(tmp_path, backend)
    assert len(backend.calls) == 1 and episode.lesson == "guard the divisor first"


def test_a_reflection_abandoned_during_the_call_stores_nothing(tmp_path):
    abandoned = threading.Event()

    class _Abandoning(_Backend):
        def chat(self, messages, **kwargs):
            text = super().chat(messages, **kwargs)
            abandoned.set()
            return text

    backend = _Abandoning([(ANSWER, "stop")])
    store = EpisodeStore(tmp_path / "proj", root=tmp_path)
    with pytest.raises(ReflectionAbandoned):
        reflect_and_store(store, task="t", diff="d", outcome="success", files=[], turns=1,
                          complete=_reflection_complete(backend, abandoned, None, []))
    assert not store.path.exists()
