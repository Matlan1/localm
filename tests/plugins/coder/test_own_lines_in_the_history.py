# SPDX-License-Identifier: AGPL-3.0-or-later
"""LocaLM's lines about how a task ended are never sent to the model as its own words: they go in front of
the next user message. What is stored keeps them in the model's message."""

from __future__ import annotations

import copy
import json
from itertools import pairwise

import pytest

from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.backends import anthropic_api
from localm.plugins.coder.backends.record import ProviderRecord
from localm.plugins.coder.said import NO_TEXT, NOTE, by_the_model, ours_to_save, restore_ours


def _tc(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


class _Scripted:
    model_id = "test-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 5}
    finish = "stop"

    def __init__(self, responses):
        self.responses, self.requests, self.asked = list(responses), [], []

    def context_capacity(self):
        return 32768

    def chat(self, messages, **kw):
        self.last_finish_reason = self.finish
        self.asked += [str(m["content"]) for m in messages]
        if kw.get("max_tokens") == 1024:
            return '{"summary": "s", "what_worked": "w", "what_failed": "f", "lesson": "l"}'
        self.requests.append([(m["role"], str(m["content"])) for m in messages])
        assert all(set(m) <= {"role", "content"} for m in messages)
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]

    def chat_stream(self, messages, **kw):
        yield self.chat(messages, **kw)


@pytest.fixture
def work(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    (tmp_path / "work").mkdir()
    return tmp_path / "work"


def _agent(work, responses, **kw):
    from localm.plugins.coder.agent import Agent
    return Agent(_Scripted(responses), cwd=work, self_verify=False, mode=SessionMode.FULL,
                 **{"auto_approve": True, "max_turns": 12, **kw})


def _last_request(agent):
    return agent.backend.requests[-1]


CHECK = 'exit 3'
FAILS = 'not finished: your check "exit 3" fails (exit 3)'


def test_the_end_of_a_task_is_a_note_before_the_next_message_and_stays_in_what_is_stored(work):
    agent = _agent(work, [_tc("write_file", path="a.txt", content="1\n"), "I wrote it."], verify_cmd=CHECK)
    agent.run_task("write a.txt")
    stored = copy.deepcopy(agent._messages)
    assert stored[-1]["content"].startswith(f"[{FAILS}]") and stored[-1]["content"].endswith("\n\nI wrote it.")
    agent.run_task("what is in a.txt?")
    sent = _last_request(agent)
    at = len(stored)
    assert sent[at] == ("assistant", "I wrote it.")
    role, text = sent[at + 1]
    assert role == "user" and text.startswith(NOTE + FAILS) and text.endswith("what is in a.txt?")
    assert not any(FAILS in text for role, text in sent if role == "assistant")
    assert agent._messages[:at] == stored
    assert f"[{FAILS}]" in agent._write_session_markdown().read_text(encoding="utf-8")


def test_what_was_sent_once_is_sent_the_same_in_every_later_request(work):
    agent = _agent(work, [_tc("write_file", path="a.txt", content="1\n"), "I wrote it."], verify_cmd=CHECK)
    for task in ("write a.txt", "what is in a.txt?", "and now?"):
        agent.run_task(task)
    requests = agent.backend.requests
    assert len(requests) >= 4
    for before, after in pairwise(requests):
        assert after[1:len(before)] == before[1:]


@pytest.mark.parametrize("turns,replies,said,ends", [
    (30, [_tc("read_file", path=f"missing{i}.txt") for i in range(25)], NO_TEXT, "circuit breaker"),
    (1, [_tc("write_file", path="a.txt", content="1\n"), "I wrote a.txt and checked nothing."],
     "I wrote a.txt and checked nothing.", "max_turns=1 reached"),
])
def test_a_run_that_ended_without_an_answer_leaves_only_the_models_words(work, turns, replies, said, ends):
    agent = _agent(work, replies, max_turns=turns)
    agent.run_task("do it")
    at = len(agent._messages)
    assert ends in agent._messages[-1]["content"] and "[session record:" in agent._messages[-1]["content"]
    agent.backend.responses = ["Yes."]
    agent.run_task("and?")
    sent = _last_request(agent)
    assert sent[at] == ("assistant", said)
    assert ends in sent[at + 1][1] and "session record:" in sent[at + 1][1] and sent[at + 1][1].endswith("and?")


def test_a_resumed_session_sends_the_same_and_an_older_file_what_it_holds(work):
    agent = _agent(work, [_tc("write_file", path="a.txt", content="1\n"), "I wrote it."], verify_cmd=CHECK)
    agent.run_task("write a.txt")
    assert agent.save_checkpoint()
    data = json.loads(agent._checkpoint_path.read_text(encoding="utf-8"))
    assert all(set(m) == {"role", "content"} for m in data["messages"])
    for known in (True, False):
        again = _agent(work, ["Yes."])
        again.resume_checkpoint(copy.deepcopy({k: v for k, v in data.items() if known or k != "ours"}))
        again.run_task("go on")
        sent = _last_request(again)[len(data["messages"])]
        assert sent == ("assistant", "I wrote it." if known else data["messages"][-1]["content"])


def _user(text):
    return {"role": "user", "content": text}


OURS = "[no tests ran]"
ANSWER = {"role": "assistant", "content": OURS + "\n\nDone.", "ours": [OURS]}


def test_only_the_first_of_two_user_messages_gets_the_note_and_without_one_nothing_changes():
    given = [_user("a"), ANSWER, _user("b"), _user("c")]
    kept = copy.deepcopy(given)
    shown = by_the_model(given)
    assert [str(m["content"]) for m in shown] == ["a", "Done.", NOTE + "no tests ran]\n\nb", "c"]
    assert given == kept
    assert by_the_model(given[:2]) == given[:2]


@pytest.mark.parametrize("answer", ["[no tests ran]\n\nThat is what the tool printed.", "[1, 2, 3]", "[x] done"])
def test_an_answer_that_begins_with_a_bracket_stays_whole(answer):
    alone = {"role": "assistant", "content": answer}
    assert by_the_model([alone, _user("b")]) == [alone, _user("b")]
    both = {"role": "assistant", "content": OURS + "\n\n" + answer, "ours": [OURS]}
    assert by_the_model([both, _user("b")])[0]["content"] == answer


def test_a_message_with_a_picture_gets_the_note_as_a_text_part():
    parts = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:,"}}]
    shown = by_the_model([ANSWER, _user(parts)])[1]["content"]
    assert shown[0]["type"] == "text" and "no tests ran" in shown[0]["text"] and shown[1:] == parts


def test_a_mark_that_does_not_fit_its_message_is_not_used():
    messages = [{"role": "assistant", "content": "Done."}, _user("b")]
    for saved in (None, [], {"0": 7}, {"1": [OURS]}, {"0": [OURS, 7, ""]}, {"0": ["elsewhere"]}):
        restore_ours(messages, saved)
        assert [m["content"] for m in by_the_model(messages)] == ["Done.", "b"]
    restored = [dict(m, ours=None) for m in (_user("a"), ANSWER)]
    restore_ours(restored, json.loads(json.dumps(ours_to_save([_user("a"), ANSWER]))))
    assert restored == [_user("a"), ANSWER]


def test_an_online_model_gets_the_note_once_and_its_own_reply_as_it_wrote_it():
    record = ProviderRecord(anthropic_api.API)
    record.sync("SYS", [_user("one")], [], set())
    record.request_started()
    reply = [{"type": "text", "text": "Done."}]
    record.add_reply(reply, text="Done.", calls=[])
    record.sync("SYS", by_the_model([_user("one"), ANSWER, _user("two")]), [], set())
    assert record.items[1]["content"] == reply
    assert json.dumps(record.items[2:]).count("no tests ran") == 1


def test_the_summary_of_a_long_conversation_reads_them_as_localms_and_the_kept_part_too(work):
    agent = _agent(work, ["- fact"])
    long = {"role": "assistant", "content": OURS + "\n\nDone.", "ours": [OURS]}
    agent._messages = [m for i in range(6) for m in (_user(f"task {i}"), dict(long))]
    assert agent._compact_history() is True
    asked = "\n".join(agent.backend.asked)
    assert "ASSISTANT: Done." in asked and "LOCALM: no tests ran" in asked
    assert "ASSISTANT: [no tests ran]" not in asked and "USER: [LocaLM" not in asked
    shown = by_the_model(agent._messages)
    assert shown[1]["content"] == "Understood. Continuing from this context."
    assert str(shown[2]["content"]).startswith(NOTE + "no tests ran]\n\ntask ")
    assert not any("[no tests ran]" in str(m["content"]) for m in shown[:-1] if m["role"] == "assistant")


def test_a_long_note_does_not_push_the_request_out_of_what_is_summarised(work):
    agent = _agent(work, ["- fact"])
    lines = "[session record: " + "x" * 3000 + "]"
    agent._messages = [m for i in range(6) for m in (
        _user(f"rename thing {i}"), {"role": "assistant", "content": lines, "ours": [lines]})]
    assert agent._compact_history() is True
    assert "USER: rename thing 1" in "\n".join(agent.backend.asked)


def test_the_digest_in_place_of_a_summary_keeps_them_apart_too(work, monkeypatch):
    agent = _agent(work, ["- fact"])
    lines = "[session record: " + "x" * 3000 + "]"
    agent._messages = [m for i in range(6) for m in (
        _user(f"rename thing {i}"), {"role": "assistant", "content": lines + "\n\nDone.", "ours": [lines]})]

    def refuse(messages, **kw):
        raise RuntimeError("no model")
    monkeypatch.setattr(agent.backend, "chat", refuse)
    assert agent._compact_history() is True
    digest = str(agent._messages[0]["content"])
    assert "ASSISTANT: Done." in digest and "LOCALM: session record:" in digest and "USER: rename thing 1" in digest
    assert "ASSISTANT: [session record:" not in digest


def test_running_the_tests_again_by_a_click_leaves_no_line_in_the_models_words(work):
    agent = _agent(work, [_tc("write_file", path="a.txt", content="1\n"), "I wrote it."], verify_cmd=CHECK)
    agent.run_task("write a.txt")
    agent.run_tests_now()
    agent.run_task("and now?")
    sent = _last_request(agent)
    assert not any(FAILS in text for role, text in sent if role == "assistant")
    assert ("assistant", "I wrote it.") in sent
    assert sent[-1][1].count(FAILS) == 2 and sent[-1][1].endswith("and now?")


def test_an_answer_that_was_cut_off_is_sent_as_the_model_wrote_it(work):
    agent = _agent(work, ["a long answer"], max_turns=1)
    agent.backend.finish = "length"
    out = agent.run_task("tell me")
    assert "[cut off: " in out
    agent.backend.finish = "stop"
    agent.run_task("go on")
    sent = _last_request(agent)
    assert ("assistant", "a long answer") in sent
    assert "cut off: " in sent[-1][1]


def test_the_stop_after_refused_calls_is_not_the_models_word(work):
    agent = _agent(work, [_tc("write_file", path=f"a{i}.txt", content="1\n") for i in range(20)], auto_approve=False)
    agent.confirm_handler = lambda *a, **kw: False
    out = agent.run_task("write them")
    assert "you rejected the last" in out
    agent.backend.responses = ["Yes."]
    agent.run_task("and?")
    sent = _last_request(agent)
    assert not any("you rejected the last" in text for role, text in sent if role == "assistant")
    assert "you rejected the last" in sent[-1][1]
