# SPDX-License-Identifier: AGPL-3.0-or-later
"""The end-of-run reflection of the coder yields a lesson from a thinking model:
the call asks for no thinking, and a reply the token limit cut before any answer
is asked again with the next limit."""

from __future__ import annotations

import json
import threading

import pytest

from localm.plugins.coder.agent.session import REFLECTION_TOKEN_CAPS, _reflection_complete
from localm.plugins.coder.episodes import EpisodeStore, ReflectionAbandoned, reflect_and_store

ANSWER = json.dumps({"summary": "added divide", "what_worked": "a zero guard",
                     "what_failed": "", "lesson": "guard the divisor first"})


class _Backend:
    """A chat backend whose replies and finish reasons are scripted."""

    def __init__(self, script):
        self.script = list(script)
        self.calls: list[dict] = []
        self.last_finish_reason = ""

    def chat(self, messages, **kwargs):
        self.calls.append(kwargs)
        text, finish = self.script.pop(0)
        self.last_finish_reason = finish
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
    assert backend.calls == [{"max_tokens": REFLECTION_TOKEN_CAPS[0], "thinking": False}]
    assert episode.lesson == "guard the divisor first"


def test_a_reply_cut_before_any_answer_is_asked_again_with_a_larger_limit(tmp_path):
    backend = _Backend([("<think>still reasoning", "length"), ("", "length"), (ANSWER, "stop")])
    store, episode, failed = _reflect(tmp_path, backend)
    assert [c["max_tokens"] for c in backend.calls] == list(REFLECTION_TOKEN_CAPS)
    assert episode.lesson == "guard the divisor first" and store.path.exists()
    assert failed == []


def test_an_empty_reply_that_was_not_cut_is_not_asked_again(tmp_path):
    backend = _Backend([("", "stop")])
    store, episode, _ = _reflect(tmp_path, backend)
    assert len(backend.calls) == 1
    assert not store.path.exists() and not episode.lesson


def test_the_largest_limit_is_the_last_one_tried(tmp_path):
    backend = _Backend([("", "length")] * len(REFLECTION_TOKEN_CAPS))
    store, _, _ = _reflect(tmp_path, backend)
    assert len(backend.calls) == len(REFLECTION_TOKEN_CAPS)
    assert not store.path.exists()


def test_a_cut_reply_with_an_answer_is_used_without_another_call(tmp_path):
    backend = _Backend([(ANSWER, "length")])
    _, episode, _ = _reflect(tmp_path, backend)
    assert len(backend.calls) == 1 and episode.lesson == "guard the divisor first"


def test_a_reflection_abandoned_between_attempts_asks_no_more(tmp_path):
    abandoned = threading.Event()

    class _Abandoning(_Backend):
        def chat(self, messages, **kwargs):
            text = super().chat(messages, **kwargs)
            abandoned.set()
            return text

    backend = _Abandoning([("", "length"), (ANSWER, "stop")])
    store = EpisodeStore(tmp_path / "proj", root=tmp_path)
    with pytest.raises(ReflectionAbandoned):
        reflect_and_store(store, task="t", diff="d", outcome="success", files=[], turns=1,
                          complete=_reflection_complete(backend, abandoned, None, []))
    assert len(backend.calls) == 1
