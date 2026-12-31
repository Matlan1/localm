# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder reply that only repeats itself does not fill the conversation: it is kept up to
the end of its first round, the model is asked once more, and a second one ends the task."""

from __future__ import annotations

import json

import pytest

from localm.plugins.coder.agent import context as context_mod
from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml
from tests.test_grammar_dropped_signal import EngineOver, _Worker, gguf
from tests.test_repeating_reply import ROUND, START

THINKS = "<think>" + START + ROUND * 40
LOOPS = "I look at the test again.\n\n" + ROUND * 200
WRITE = _xml("write_file", path="a.txt", content="1")


def _localm(*replies) -> SharedEngineBackend:
    return SharedEngineBackend(EngineOver(gguf(_Worker(replies), n_ctx=65536)), "test-model")


def _requests(backend) -> list[dict]:
    return backend.engine._backend._runner.requests


def _run(tmp_path, backend, task="what does this do?", **kw):
    events: list[dict] = []
    agent = _agent(tmp_path, backend, on_event=lambda e: events.append(e), **kw)
    return agent, agent.run_task(task), events


def _codes(events) -> list[str]:
    return [e["code"] for e in events if e.get("type") == "info" and str(e.get("code", "")).startswith("repeating")]


def _ends(events) -> dict:
    return next(e for e in events if e.get("code") == "repeating_end")


def test_thinking_that_repeats_is_asked_again_without_thinking(tmp_path):
    backend = _localm(THINKS, "It adds two numbers.")
    agent, said, events = _run(tmp_path, backend)
    assert said.startswith("It adds two numbers.")
    assert [r.get("thinking") for r in _requests(backend)] == [None, False]
    assert _codes(events) == ["repeating_quiet"]
    # Nothing was said before the thinking repeated itself, so the same question goes out again.
    assert _requests(backend)[1]["messages"] == _requests(backend)[0]["messages"]


def test_thinking_is_off_for_that_one_reply_alone(tmp_path):
    backend = _localm(THINKS, WRITE, "Done.")
    _agent_, _said, _events = _run(tmp_path, backend, "create a.txt")
    assert [r.get("thinking") for r in _requests(backend)][:3] == [None, False, None]
    assert (tmp_path / "a.txt").read_text() == "1"


def test_an_answer_that_repeats_is_kept_up_to_its_first_round(tmp_path):
    backend = _localm(LOOPS, "It adds two numbers.")
    agent, said, events = _run(tmp_path, backend)
    assert said.startswith("It adds two numbers.")
    assert _codes(events) == ["repeating_told"]
    kept = [t for t in _texts(agent, "assistant") if t.startswith("I look at the test again.")]
    assert len(kept) == 1 and kept[0].count("Wait, let me try") == 1
    assert [t for t in _texts(agent, "user") if t.startswith("[repetition]")]
    # No thinking was in it, so nothing is said or asked about thinking.
    assert _requests(backend)[1].get("thinking") is None


def test_the_second_one_in_a_row_ends_the_task_and_names_it(tmp_path):
    backend = _localm(THINKS, LOOPS, "never asked")
    agent, said, events = _run(tmp_path, backend)
    assert len(_requests(backend)) == 2
    assert _codes(events) == ["repeating_quiet", "repeating_end"]
    assert said.startswith(_ends(events)["text"])
    assert agent._run_end.end == "not finished" and agent._run_end.tests()["repeating"] is True
    assert "context window" not in said
    assert sum(len(t) for t in _texts(agent, "assistant")) < 3000


def test_a_step_in_between_starts_the_count_anew(tmp_path):
    backend = _localm(THINKS, WRITE, THINKS, "Done.")
    agent, said, events = _run(tmp_path, backend, "create a.txt")
    assert "repeating_end" not in _codes(events)
    assert agent._run_end.tests()["repeating"] is False


def test_whole_calls_before_the_repetition_run_once(tmp_path):
    backend = _localm("I write it.\n" + WRITE + "\n" + ROUND * 200, "Done.")
    agent, said, events = _run(tmp_path, backend, "create a.txt")
    assert (tmp_path / "a.txt").read_text() == "1"
    assert said.startswith("Done.")
    results = [t for t in _texts(agent, "user") if "[repetition]" in t]
    assert len(results) == 1 and "a.txt" in results[0]


@pytest.mark.parametrize("answer, written", [("A", "1"), ("I do not know.", None)])
def test_a_whole_native_call_before_the_repetition_is_settled_and_not_called_unfinished(
        tmp_path, answer, written):
    native = ("<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n"
              "<parameter=content>\n1\n</parameter>\n</function>\n</tool_call>")
    backend = _localm(native + "\n" + ROUND * 200, answer, "Done.")
    agent, _said, _events = _run(tmp_path, backend, "create a.txt")
    found = (tmp_path / "a.txt").read_text().strip() if (tmp_path / "a.txt").exists() else None
    assert found == written
    assert not [t for t in _texts(agent, "user") if "kept repeating itself" in t]


def test_a_native_call_that_repeats_inside_its_value_is_not_written_half(tmp_path):
    backend = _localm("<tool_call>\n<function=write_file>\n<parameter=path>\nbig.txt\n</parameter>\n"
                      "<parameter=content>\n" + "abcd " * 9000, "I leave it.")
    agent, _said, _events = _run(tmp_path, backend, "what would big.txt hold?")
    assert not (tmp_path / "big.txt").exists()
    assert [t for t in _texts(agent, "user") if "kept repeating itself" in t]


def test_the_note_about_the_reply_limit_is_not_given(tmp_path):
    backend = _localm(LOOPS, "It adds two numbers.")
    agent, _said, _events = _run(tmp_path, backend)
    assert not [t for t in _texts(agent, "user") if t.startswith("[reply length]")]
    assert agent._reply_limit is None


def test_a_file_that_only_repeats_is_not_written_half(tmp_path):
    body = json.dumps({"name": "write_file", "args": {"path": "big.txt", "content": "x"}})[:-3]
    backend = _localm("<tool_call>\n" + body + "abcd " * 9000, "I leave it.")
    agent, _said, _events = _run(tmp_path, backend, "what would big.txt hold?")
    assert not (tmp_path / "big.txt").exists()
    notes = [t for t in _texts(agent, "user") if "kept repeating itself" in t]
    assert len(notes) == 1 and "was NOT run" in notes[0]
    assert "reply limit is unchanged" in notes[0]


def _first_is_cut(monkeypatch, backend, window: int, prompt: int = 2000) -> None:
    """The first reply of *backend* ends at "length", its window is *window* tokens, every
    prompt *prompt* of them, and a character of a reply is a token."""
    worker = backend.engine._backend._runner
    whole = worker.chat_stream

    def cut(**kw):
        yield from whole(**kw)
        if len(worker.requests) == 1:
            worker.last_done = {**worker.last_done, "finish_reason": "length"}

    monkeypatch.setattr(worker, "chat_stream", cut)
    monkeypatch.setattr(worker, "count_messages_tokens", lambda messages: prompt)
    monkeypatch.setattr(worker, "count_tokens", len)
    monkeypatch.setattr(context_mod._ContextMixin, "_known_ctx_window", lambda self: window)


@pytest.mark.parametrize("window, prompt, zeros", [(16384, 2000, 9000), (18000, 10000, 7000)])
def test_a_loop_that_fills_the_whole_window_is_no_reply_that_was_too_long(
        tmp_path, monkeypatch, window, prompt, zeros):
    body = json.dumps({"name": "write_file", "args": {"path": "big.txt", "content": "x"}})[:-3]
    backend = _localm("<tool_call>\n" + body + "0" * zeros, "I leave it.")
    _first_is_cut(monkeypatch, backend, window, prompt)
    agent, _said, _events = _run(tmp_path, backend, "what would big.txt hold?")
    assert [t for t in _texts(agent, "user") if "kept repeating itself" in t]
    assert not (tmp_path / "big.txt").exists() and agent._reply_limit is None


@pytest.mark.parametrize("window, prompt", [(16384, 2000), (18000, 14000)])
@pytest.mark.parametrize("reply", [
    '<tool_call>\n{"name": "write_file", "args": {"path": "grid.txt", "content": "'
    + "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\\n" * 40,
    "The week:\n" + ("- up at seven\n- work\n- a walk\n- read a book until it is late\n" * 40)])
def test_right_text_with_equal_lines_that_is_cut_short_is_no_repetition(
        tmp_path, monkeypatch, reply, window, prompt):
    backend = _localm(reply, "I leave it.")
    _first_is_cut(monkeypatch, backend, window, prompt)
    agent, _said, events = _run(tmp_path, backend, "what would grid.txt hold?")
    told = "\n".join(_texts(agent, "user"))
    assert "kept repeating itself" not in told and "[repetition]" not in told
    assert _codes(events) == [] and agent._run_end.tests()["repeating"] is False


@pytest.mark.parametrize("before", ["", '<tool_call>\n{"name": "write_file", "args": {"path": "n.txt", "content": "'])
def test_of_a_long_way_to_the_repetition_only_start_and_end_are_kept(tmp_path, before):
    way = " ".join(f"line {n} of it" for n in range(20_000))
    backend = _localm(before + "I count. " + way + ROUND * 200, "It adds two numbers.")
    agent, said, events = _run(tmp_path, backend)
    asked = [str(r["messages"][-1]["content"])[:200] for r in _requests(backend)]
    assert len(asked) == 2 and said.startswith("It adds two numbers."), asked
    # The gauge of the next turn goes by what was kept, not by the reply that was ended.
    assert [e["ctx_ratio"] for e in events if e.get("type") == "turn"][-1] < 0.5
    kept = [t for t in _texts(agent, "assistant") if "I count." in t]
    assert len(kept) == 1 and len(kept[0]) < 8100
    assert "line 1 of it" in kept[0] and kept[0].count("Wait, let me try") == 1


def test_whole_calls_stand_as_written_in_a_long_reply_that_is_shortened(tmp_path):
    way = " ".join(f"line {n} of it" for n in range(2000))
    write = _xml("write_file", path="a.txt", content="x" * 9000)
    backend = _localm("I count. " + way + write + way + ROUND * 200, "Done.")
    agent, _said, _events = _run(tmp_path, backend, "create a.txt")
    assert (tmp_path / "a.txt").read_text() == "x" * 9000
    kept = [t for t in _texts(agent, "assistant") if "I count." in t]
    assert len(kept) == 1 and write in kept[0]
    assert len(kept[0]) < len(write) + 2 * 8100 and kept[0].count("[... cut ...]") == 2


def test_thinking_ended_by_a_lone_mark_is_not_kept_with_a_long_reply(tmp_path):
    way = " ".join(f"line {n} of it" for n in range(2000))
    thought = " ".join(f"thought {n}." for n in range(500))
    backend = _localm(thought + "\n</think>\n\nI count. " + way + ROUND * 200, "It adds two numbers.")
    agent, _said, _events = _run(tmp_path, backend)
    kept = _texts(agent, "assistant")
    assert [t[:8] for t in kept] == ["I count.", "It adds "], [(len(t), t[:80]) for t in kept]
    assert "line 1 of it" in kept[0] and len(kept[0]) < 8100


def test_thinking_in_other_marks_is_asked_again_without_thinking(tmp_path):
    backend = _localm("[THINK]" + START + ROUND * 40, "It adds two numbers.")
    agent, _said, events = _run(tmp_path, backend)
    assert [r.get("thinking") for r in _requests(backend)] == [None, False]
    assert _codes(events) == ["repeating_quiet"]
    assert not [t for t in _texts(agent, "assistant") if "[THINK]" in t]


def test_a_call_shown_as_an_example_before_the_repetition_is_named_too(tmp_path, monkeypatch):
    from localm.plugins.coder.agent import Agent
    monkeypatch.setattr(Agent, "_loose_calls_to_check", lambda self, calls: list(calls))
    monkeypatch.setattr(Agent, "_ask_if_calls_meant",
                        lambda self, loose, *a, **k: {id(c): False for c in loose})
    from localm.plugins.coder.agent import loop as loop_mod
    whole = loop_mod._dedupe_calls

    def loosely_written(calls, *a, **k):
        for call in calls:
            call.lenient = True
        return whole(calls, *a, **k)

    monkeypatch.setattr(loop_mod, "_dedupe_calls", loosely_written)
    backend = _localm("Like this:\n" + WRITE + "\n" + ROUND * 200, "Done.")
    agent, _said, events = _run(tmp_path, backend, "how would you write a.txt?")
    assert _codes(events) == ["repeating_told"]
    assert [t for t in _texts(agent, "user") if "[nothing ran]" in t and "[repetition]" in t]


def test_on_the_last_turn_it_is_the_turn_limit_that_ends_the_run(tmp_path):
    asked = []
    events: list[dict] = []
    agent = _agent(tmp_path, _localm(THINKS, "It adds two numbers."), max_turns=1,
                   on_event=lambda e: events.append(e))
    agent.turn_limit_asker = lambda used, limit, step: asked.append(used) or 2
    said = agent.run_task("what does this do?")
    assert asked == [1] and said.startswith("It adds two numbers.")
    assert _codes(events) == ["repeating_quiet"]


def test_a_long_closing_summary_that_repeats_is_shortened(tmp_path):
    way = " ".join(f"line {n} of it" for n in range(2000))
    agent, said, _events = _run(tmp_path, _localm(WRITE, "I count. " + way + ROUND * 200),
                                "create a.txt", max_turns=1)
    assert said.startswith("I count. line 0") and said.count("Wait, let me try") == 1
    assert len(said) < 9000 and max(map(len, _texts(agent, "assistant"))) < 9000


def test_a_closing_summary_keeps_its_first_round_only(tmp_path):
    backend = _localm(WRITE, LOOPS)
    agent, said, _events = _run(tmp_path, backend, "create a.txt", max_turns=1)
    assert said.count("Wait, let me try") == 1


def test_a_file_of_zeros_is_written_whole(tmp_path):
    zeros = "A" * 5336
    backend = _localm(_xml("write_file", path="zeros.b64", content=zeros), "Done.")
    _run(tmp_path, backend, "create zeros.b64")
    assert (tmp_path / "zeros.b64").read_text() == zeros


# --- a model of another provider --------------------------------------------

class _Provider(_Backend):
    """Streams its replies in small pieces, the part in ``<think>`` as reasoning, and says
    nothing about repetition."""

    def chat_stream(self, messages, on_reasoning=None, on_status=None, **kw):
        reply = super().chat(messages, **kw)
        thought, closed, answer = reply.removeprefix("<think>").partition("</think>")
        if not reply.startswith("<think>"):
            thought, answer = "", reply
        for at in range(0, len(thought), 7):
            on_reasoning(thought[at:at + 7])
        for at in range(0, len(answer), 7):
            yield answer[at:at + 7]


@pytest.mark.parametrize("first", [THINKS, LOOPS], ids=["thinking", "answer"])
def test_the_coder_watches_a_provider_itself_and_promises_nothing(tmp_path, first):
    backend = _Provider([first, "It adds two numbers."])
    agent, said, events = _run(tmp_path, backend)
    assert said.startswith("It adds two numbers.")
    assert _codes(events) == ["repeating_told"]
    assert "thinking" not in backend.calls[1][1]
    assert [t for t in _texts(agent, "user") if t.startswith("[repetition]")]


def test_a_reply_that_comes_whole_is_looked_at_too(tmp_path):
    backend = _Backend([LOOPS, "It adds two numbers."])
    agent = _agent(tmp_path, backend)
    assert agent.run_task("what does this do?").startswith("It adds two numbers.")
    kept = [t for t in _texts(agent, "assistant") if t.startswith("I look at the test again.")]
    assert len(kept) == 1 and kept[0].count("Wait, let me try") == 1


def test_the_look_for_blanks_in_a_call_stays():
    guard = context_mod._RunawayGuard({"write_file"})
    guard.feed('<tool_call>{"name": "write_file", "args": {"path": "a", "content": "')
    assert "blank characters" in guard.feed("\\n" * 700)
