# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply the length limit cut in the middle of a call raises the reply limit
for the rest of the run, every time, up to the room the model's context window
leaves; the model is told to send the call again whole. Only when the limit
cannot grow (the window is full after compacting, or the caller set the limit)
is it told to split the work."""

from __future__ import annotations

from unittest.mock import patch

from localm.config import load_config
from localm.plugins.coder.backends.http import CoderServerError
from tests.plugins.coder.test_loose_call_format import (
    HALF_XML, _agent, _Backend, _loose, _texts, _xml)

_FULL = _xml("write_file", path="big.py", content="x = 1")


class _UsageBackend(_Backend):
    """A _Backend that reports *usages* (one per main call, in order) as
    ``last_usage`` and *window* as its context capacity."""

    def __init__(self, replies, usages=(), window=None, side_usage=None, refuse_over=None):
        super().__init__(replies)
        self.usages = list(usages)
        self.window = window
        self.side_usage = side_usage
        self.refuse_over = refuse_over
        self.last_usage = {}

    def context_capacity(self):
        return self.window

    def chat(self, messages, **kw):
        if self.refuse_over is not None and (kw.get("max_tokens") or 0) > self.refuse_over:
            self.calls.append(([dict(m) for m in messages], kw))
            raise CoderServerError(
                f"HTTP 400: max_tokens is too large: {kw['max_tokens']}", status=400)
        before = len(self.calls)
        out = super().chat(messages, **kw)
        if len(self.calls) > before:
            self.last_usage = self.usages.pop(0) if self.usages else {}
        elif self.side_usage is not None:
            self.last_usage = dict(self.side_usage)
        return out


def _limits(backend) -> list:
    return [kw.get("max_tokens") for _m, kw in backend.calls]


def _cut_notes(agent) -> list[str]:
    return [t for t in _texts(agent, "user") if "ended in the middle" in t]


def test_a_run_with_no_reply_limit_of_its_own_gets_one_after_a_cut(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."],
                            usages=[{"prompt_tokens": 500, "completion_tokens": 4096}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write big.py")
    assert _limits(backend) == [None, 8192, 8192]
    notes = _cut_notes(agent)
    assert len(notes) == 1
    assert "8192 tokens from here on" in notes[0] and "again, whole" in notes[0]
    assert "smaller steps" not in notes[0]
    assert (tmp_path / "big.py").exists()


def test_without_a_reported_length_the_server_default_is_the_base(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write big.py")
    base = load_config()["max_tokens"]
    assert _limits(backend) == [None, base * 2, base * 2]


def test_every_cut_doubles_the_limit_again_and_the_run_goes_on(tmp_path):
    usages = [{"prompt_tokens": 500, "completion_tokens": n} for n in (100, 200, 400)]
    backend = _UsageBackend([HALF_XML, HALF_XML, HALF_XML, _FULL, "Done."],
                            usages=usages, window=100000)
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    result = agent.run_task("write big.py")
    assert _limits(backend) == [None, 200, 400, 800, 800]
    assert "kept ending before" not in result
    assert (tmp_path / "big.py").exists()


def test_with_no_window_or_length_reported_the_raises_still_end(tmp_path):
    backend = _UsageBackend([HALF_XML] * 10, usages=[{"completion_tokens": 100}])
    agent = _agent(tmp_path, backend, max_turns=20, on_event=lambda e: None)
    result = agent.run_task("write big.py")
    assert _limits(backend) == [None, 200, 400]
    assert "kept ending before the call was complete" in result


def test_the_window_is_the_ceiling_and_is_named_once_it_is_reached(tmp_path):
    backend = _UsageBackend(
        [HALF_XML, HALF_XML, _FULL, "Done."], window=10000,
        usages=[{"prompt_tokens": 9850, "completion_tokens": 100},
                {"prompt_tokens": 9850, "completion_tokens": 150}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    with patch.object(agent, "_maybe_compact"), \
         patch.object(agent, "_compact_to", return_value=False) as compact:
        agent.run_task("write big.py")
    assert _limits(backend) == [None, 150, 150, 150]
    assert compact.call_count == 2
    notes = _cut_notes(agent)
    assert "150 tokens from here on" in notes[0] and "again, whole" in notes[0]
    assert "10000-token context window" in notes[1] and "smaller steps" in notes[1]
    assert "from here on" not in notes[1]


def test_compacting_makes_room_for_the_longer_reply(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."], window=10000,
                            usages=[{"prompt_tokens": 9850, "completion_tokens": 100}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    with patch.object(agent, "_maybe_compact"), \
         patch.object(agent, "_compact_to", return_value=True) as compact, \
         patch.object(agent, "_prompt_tokens_estimate", return_value=1000):
        agent.run_task("write big.py")
    assert compact.call_args.args[:2] == (10000 - 200, 10000)
    assert _limits(backend) == [None, 200, 200]


def test_a_reply_stopped_short_of_the_limit_met_the_window(tmp_path):
    backend = _UsageBackend([HALF_XML, HALF_XML, _FULL, "Done."],
                            usages=[{"prompt_tokens": 500, "completion_tokens": 100},
                                    {"prompt_tokens": 500, "completion_tokens": 60}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    with patch.object(agent, "_compact_to", return_value=False):
        agent.run_task("write big.py")
    assert _limits(backend) == [None, 200, 200, 200]
    note = _cut_notes(agent)[1]
    assert "560-token context window" in note and "smaller steps" in note


def test_a_limit_the_caller_set_stays(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."])
    agent = _agent(tmp_path, backend, max_tokens=100, on_event=lambda e: None)
    agent.run_task("write big.py")
    assert _limits(backend) == [100, 100, 100]
    note = _cut_notes(agent)[0]
    assert "the limit this run was given" in note and "smaller steps" in note
    assert agent._reply_limit is None


class _FittingBackend(_UsageBackend):
    """A _UsageBackend of a server that fits a reply limit to its window."""

    clamps_reply_limit = True


def test_a_server_that_fits_the_limit_is_asked_for_the_whole_window_every_time(tmp_path):
    backend = _FittingBackend(
        [HALF_XML, _FULL, "Done."], window=32768,
        usages=[{"prompt_tokens": 20135, "completion_tokens": 2048}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    with patch.object(agent, "_maybe_compact"):
        agent.run_task("write big.py")
    assert _limits(backend) == [32768, 32768, 32768]
    assert agent._reply_limit is None


def test_a_server_that_fits_the_limit_follows_a_window_that_grew(tmp_path):
    backend = _FittingBackend(
        [HALF_XML, _FULL, "Done."], window=32768,
        usages=[{"prompt_tokens": 22012, "completion_tokens": 10756}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    sent = []
    real = backend.chat

    def _chat(messages, **kw):
        sent.append(kw.get("max_tokens"))
        if len(sent) == 1:
            backend.window = 71680
        return real(messages, **kw)
    backend.chat = _chat
    with patch.object(agent, "_maybe_compact"):
        agent.run_task("write big.py")
    assert sent[:2] == [32768, 71680]


def test_a_cut_rewrite_of_a_file_over_the_limit_is_not_asked_for_again(tmp_path):
    (tmp_path / "big.py").write_text("name_of_a_value = 12345\n" * 400)
    backend = _UsageBackend([HALF_XML, "I stop here."], window=100000,
                            usages=[{"prompt_tokens": 500, "completion_tokens": 100}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write big.py")
    note = _cut_notes(agent)[0]
    assert "200 tokens from here on" in note and "edit_file" in note
    assert "again, whole" not in note


def test_the_note_for_a_grown_limit_forbids_shortening(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write big.py")
    assert "do not shorten" in _cut_notes(agent)[0]


def test_a_side_call_after_the_cut_reply_does_not_set_the_limit(tmp_path):
    first = _loose("write_file", path="a.txt", content="1") + "\n" + HALF_XML
    backend = _UsageBackend([first, _FULL, "Done."],
                            usages=[{"prompt_tokens": 500, "completion_tokens": 4096}],
                            side_usage={"prompt_tokens": 40, "completion_tokens": 3})
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    agent.run_task("write a.txt and big.py")
    assert backend.checks, "the loose call was not checked, so no side call ran"
    assert _limits(backend) == [None, 8192, 8192]


def test_a_refused_raise_steps_back_and_asks_for_smaller_steps(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."], refuse_over=150,
                            usages=[{"completion_tokens": 100}] * 3)
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    result = agent.run_task("write big.py")
    assert _limits(backend) == [None, 200, None, None]
    notes = [t for t in _texts(agent, "user") if "refused a reply as long as 200" in t]
    assert len(notes) == 1 and "at most 100 tokens" in notes[0]
    assert "smaller steps" in notes[0]
    assert agent._reply_ceiling and (tmp_path / "big.py").exists()
    assert "max_tokens is too large" not in result


def test_a_known_window_without_a_prompt_count_uses_the_estimate(tmp_path):
    backend = _UsageBackend([HALF_XML, _FULL, "Done."], window=10000,
                            usages=[{"completion_tokens": 100}])
    agent = _agent(tmp_path, backend, on_event=lambda e: None)
    with patch.object(agent, "_maybe_compact"), \
         patch.object(agent, "_compact_to", return_value=False), \
         patch.object(agent, "_prompt_tokens_estimate", return_value=9850):
        agent.run_task("write big.py")
    assert _limits(backend) == [None, 150, 150]
