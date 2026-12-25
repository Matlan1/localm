# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply with no call that the reply length limit cut is not taken as the
final answer: the limit grows, up to what the context window leaves, and the
model sends the reply again; when it cannot grow, the model is asked for a
shorter answer, and an answer that still ends cut says so."""

from __future__ import annotations

from tests.plugins.coder.test_loose_call_format import _agent, _texts
from tests.plugins.coder.test_reply_cap_grows import _limits, _UsageBackend

_CUT = "Here is the game:\n```python\nimport tkinter as tk\nclass Game:\n    def __init__(self"


class _FinishBackend(_UsageBackend):
    """A _UsageBackend whose replies end for the *finishes* given, in order
    ("length" for a reply the limit cut)."""

    def __init__(self, replies, finishes, **kw):
        super().__init__(replies, **kw)
        self.finishes = list(finishes)
        self.last_finish_reason = ""

    def chat(self, messages, **kw):
        out = super().chat(messages, **kw)
        self.last_finish_reason = self.finishes.pop(0) if self.finishes else "stop"
        return out


def _notes(agent) -> list[str]:
    return [t for t in _texts(agent, "user") if t.startswith("[reply length]")]


def test_a_cut_answer_grows_the_limit_and_is_sent_again(tmp_path):
    backend = _FinishBackend([_CUT, "A short answer."], ["length", "stop"],
                             usages=[{"prompt_tokens": 500, "completion_tokens": 100}],
                             window=100000)
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    result = agent.run_task("what would the game look like?")
    assert _limits(backend) == [None, 200]
    notes = _notes(agent)
    assert len(notes) == 1 and "200 tokens from here on" in notes[0]
    assert "again, whole" in notes[0] and "write_file" in notes[0]
    assert result.startswith("A short answer.")
    assert "class Game" not in result


def test_a_limit_the_caller_set_asks_for_a_shorter_answer(tmp_path):
    backend = _FinishBackend([_CUT, "A short answer."], ["length", "stop"])
    agent = _agent(tmp_path, backend, max_tokens=100,
                   on_event=lambda e: None)
    result = agent.run_task("what would the game look like?")
    assert _limits(backend) == [100, 100]
    notes = _notes(agent)
    assert len(notes) == 1 and "Give a shorter answer" in notes[0]
    assert "the limit this run was given" in notes[0]
    words, condition, advice = notes[0].partition("For such a file: ")
    assert "An answer in words stays here in the reply" in words
    assert condition and "write_file" not in words and "write_file" in advice
    assert result.startswith("A short answer.")


def test_an_answer_that_stays_cut_says_so(tmp_path):
    backend = _FinishBackend([_CUT] * 4, ["length"] * 4)
    agent = _agent(tmp_path, backend, max_tokens=100,
                   max_turns=10, on_event=lambda e: None)
    result = agent.run_task("what would the game look like?")
    assert len(_notes(agent)) == 2
    assert "[cut off: this answer reached the reply length limit and ends here]" in result


def test_an_answer_that_ended_by_itself_is_final_at_once(tmp_path):
    backend = _FinishBackend(["A short answer."], ["stop"])
    agent = _agent(tmp_path, backend, max_tokens=100,
                   on_event=lambda e: None)
    result = agent.run_task("what would the game look like?")
    assert _notes(agent) == [] and _limits(backend) == [100]
    assert result.startswith("A short answer.")
