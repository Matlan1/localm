# SPDX-License-Identifier: AGPL-3.0-or-later
"""Requests of a backend on Anthropic's or OpenAI's own address, against a
loopback stand-in that enforces their rules."""
from __future__ import annotations

import dataclasses

import pytest

from localm.plugins.coder import providers
from localm.plugins.coder.backends.http import (
    CoderServerError, HTTPBackend, make_anthropic_backend, make_openai_backend)
from localm.plugins.coder.backends.record import ProviderRecord
from tests._provider_standin import serving

READ = {"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}
GREP = {"type": "function", "function": {
    "name": "grep", "description": "Search.",
    "parameters": {"type": "object", "properties": {}}}}
CLAUDE_ENTRY = {
    "max_tokens": 128000, "max_input_tokens": 1000000,
    "capabilities": {"thinking": {"types": {"adaptive": {"supported": True}}},
                     "context_management": {"clear_tool_uses_20250919": {"supported": True}}}}
BOTH = ["anthropic", "openai"]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    folder = tmp_path / ".localm"
    folder.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(folder))


def point_at(server, monkeypatch):
    for name, provider in list(providers.PROVIDERS.items()):
        monkeypatch.setitem(providers.PROVIDERS, name,
                            dataclasses.replace(provider, base_url=f"{server.url}/{name}"))


@pytest.fixture
def standin(monkeypatch):
    with serving() as server:
        server.model_entry = CLAUDE_ENTRY
        point_at(server, monkeypatch)
        yield server


def backend(name, **kw):
    make = make_anthropic_backend if name == "anthropic" else make_openai_backend
    return make(api_key="sk-test-0000000000000000", **kw)


def posts(standin):
    return [r for r in standin.requests if r["method"] == "POST"]


class Session:
    """The history an agent keeps, and the calls it makes with it."""

    def __init__(self, name, **kw):
        self.backend = backend(name, **kw)
        self.record = ProviderRecord(self.backend.record_api)
        self.history = []
        self.tools, self.offered = [READ], {"read_file"}
        self.system = "You are a coder."
        self.reasoning = []

    def messages(self):
        return [{"role": "system", "content": self.system}, *self.history]

    def kwargs(self, **kw):
        return {"record": self.record, "tool_sets": (self.tools, self.offered), **kw}

    def say(self, text, stream=True, **kw):
        self.history.append({"role": "user", "content": text})
        return self.turn(stream, **kw)

    def turn(self, stream=True, **kw):
        if stream:
            reply = "".join(self.backend.chat_stream(
                self.messages(), on_reasoning=self.reasoning.append, **self.kwargs(**kw)))
        else:
            reply = self.backend.chat(self.messages(), **self.kwargs(**kw))
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def results(self, *blocks, stream=True):
        content = "\n\n".join(block for _n, _a, block in blocks)
        self.record.answer(content, list(blocks))
        return self.say(content, stream)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("name", BOTH)
def test_a_tool_round_trip_keeps_the_reasoning_and_answers_each_call(standin, name, stream):
    session = Session(name)
    standin.script = [{"text": "looking", "calls": [("read_file", {"path": "a"}),
                                                   ("read_file", {"path": "b"})]},
                      {"text": "done"}]
    first = session.say("read both", stream)
    assert first.startswith("looking") and first.count("<tool_call>") == 2
    assert session.results(("read_file", {"path": "a"}, "A"),
                           ("read_file", {"path": "b"}, "B"), stream=stream) == "done"
    session.say("thanks", stream)
    assert standin.violations == [] and standin.dropped_reasoning == 0
    last = posts(standin)[-1]["body"]
    sent = str(last.get("messages") or last.get("input"))
    assert "<tool_call>" not in sent and "tool_result name" not in sent
    assert ("signature" if name == "anthropic" else "encrypted_content") in sent


@pytest.mark.parametrize("name", BOTH)
def test_usage_counts_the_whole_prompt(standin, name):
    session = Session(name)
    standin.script = [{"text": "done"}]
    session.say("hello")
    assert session.backend.last_usage["prompt_tokens"] == 8
    assert session.backend.last_usage["cached_tokens"] == 3


def test_claude_streams_its_reasoning_and_asks_as_the_model_allows(standin):
    session = Session("anthropic")
    standin.script = [{"text": "done"}]
    session.say("hello")
    assert session.reasoning == ["hmm"]
    request = posts(standin)[-1]
    body = request["body"]
    assert body["max_tokens"] == 128000
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["context_management"]["edits"][0]["trigger"]["value"] == 600000
    assert "context-management-2025-06-27" in request["headers"]["anthropic-beta"]
    assert request["headers"]["anthropic-version"] == "2023-06-01"


def test_claude_with_no_model_entry_still_asks_for_a_long_reply(standin):
    standin.model_entry = None
    session = Session("anthropic")
    session.say("hello")
    body = posts(standin)[-1]["body"]
    assert body["max_tokens"] == 16000
    assert "thinking" not in body and "context_management" not in body
    assert session.backend.context_capacity() is None


def test_openai_stores_nothing_and_sets_no_reply_limit_of_its_own(standin):
    session = Session("openai")
    session.say("hello")
    body = posts(standin)[-1]["body"]
    assert body["store"] is False and body["instructions"] == "You are a coder."
    assert "max_output_tokens" not in body and "temperature" not in body
    assert session.backend.context_capacity() == 1_050_000


@pytest.mark.parametrize("name", BOTH)
def test_the_provider_is_asked_nothing_about_a_localm_server(standin, name):
    session = Session(name)
    session.backend.context_capacity()
    session.backend.tool_format_signals()
    session.say("hello")
    assert not [r["path"] for r in standin.requests
                if r["path"].endswith(("/config", "/props"))]


@pytest.mark.parametrize("name", BOTH)
def test_only_what_the_user_set_is_sent(standin, name):
    session = Session(name)
    session.say("hello", temperature=0.0, thinking=False, grammar="x", top_p=0.5)
    body = posts(standin)[-1]["body"]
    assert not {"temperature", "top_p", "grammar", "chat_template_kwargs"} & set(body)


@pytest.mark.parametrize("name", BOTH)
def test_a_setting_the_model_refuses_is_left_out_and_said(standin, name):
    session = Session(name)
    standin.script = [{"text": "done"}]
    assert session.say("hello", user_params={"temperature": 0.2}) == "done"
    notices = session.backend.pop_notices()
    assert len(notices) == 1 and "temperature" in notices[0]
    assert "temperature" not in posts(standin)[-1]["body"]
    before = len(posts(standin))
    session.say("again", user_params={"temperature": 0.2})
    assert len(posts(standin)) == before + 1
    assert session.backend.pop_notices() == []


@pytest.mark.parametrize("name", BOTH)
def test_a_side_call_gets_room_for_reasoning_and_no_tools(standin, name):
    one = backend(name)
    one.set_tools([READ])
    one.chat([{"role": "user", "content": "summarise"}], max_tokens=1024, temperature=0.0)
    body = posts(standin)[-1]["body"]
    assert body.get("max_tokens" if name == "anthropic" else "max_output_tokens") == 26024
    assert "tools" not in body


@pytest.mark.parametrize("name", BOTH)
def test_a_tool_that_turns_up_later_keeps_the_reasoning(standin, name):
    session = Session(name)
    session.tools = [READ, GREP]
    standin.script = [{"calls": [("read_file", {})]}, {"calls": [("grep", {})]},
                      {"text": "done"}]
    session.say("go")
    session.offered = {"read_file", "grep"}
    session.results(("read_file", {}, "A"))
    session.results(("grep", {}, "B"))
    assert standin.violations == [] and standin.dropped_reasoning == 0


@pytest.mark.parametrize("name", BOTH)
def test_a_server_that_starts_late_and_a_disabled_tool_keep_the_reasoning(standin, name):
    session = Session(name)
    session.tools, session.offered = [READ, GREP], {"read_file", "grep"}
    standin.script = [{"text": "one"}, {"text": "two"}]
    session.say("go")
    late = {"type": "function", "function": {
        "name": "mcp_x", "description": "x", "parameters": {"type": "object",
                                                           "properties": {}}}}
    session.tools, session.offered = [READ, late], {"read_file", "mcp_x"}
    session.say("on")
    assert standin.violations == [] and standin.dropped_reasoning == 0
    body = posts(standin)[-1]["body"]
    if name == "openai":
        allowed = [t["name"] for t in body["tool_choice"]["tools"]]
        assert allowed == ["read_file", "mcp_x"]
    else:
        kinds = [b["type"] for b in body["messages"][-1]["content"]]
        assert kinds == ["tool_addition", "tool_removal"]


@pytest.mark.parametrize("refused", ["tool_addition", "inline-tools"])
def test_a_platform_without_tool_changes_gets_the_tool_list_itself(monkeypatch, refused):
    with serving(refuse=(refused,)) as server:
        server.model_entry = CLAUDE_ENTRY
        point_at(server, monkeypatch)
        session = Session("anthropic")
        session.tools = [READ, GREP]
        server.script = [{"calls": [("read_file", {})]}, {"text": "done"}]
        session.say("go")
        session.offered = {"read_file", "grep"}
        assert session.results(("read_file", {}, "A")) == "done"
        body = posts(server)[-1]["body"]
        assert [t["name"] for t in body["tools"]] == ["read_file", "grep"]
        assert not [m for m in body["messages"] if m["role"] == "system"]


def test_reasoning_bound_to_another_conversation_starts_the_record_again(standin):
    session = Session("anthropic")
    standin.script = [{"text": "one"}, {"text": "two"}]
    session.say("go")
    session.record.system = "changed by a bug"
    assert session.say("on") == "two"
    assert any("localm error" in n for n in session.backend.pop_notices())
    assert len(posts(standin)) == 3


@pytest.mark.parametrize("name", BOTH)
def test_a_reply_stopped_part_way_is_not_sent_back(standin, name):
    session = Session(name)
    standin.script = [{"text": "half"}, {"text": "done"}]
    session.history.append({"role": "user", "content": "go"})
    stream = session.backend.chat_stream(session.messages(), **session.kwargs())
    assert next(stream) == "half"
    stream.close()
    session.history.append({"role": "assistant", "content": "half"})
    session.say("on")
    body = posts(standin)[-1]["body"]
    sent = body.get("messages") or body.get("input")
    assert [m["role"] for m in sent] == ["user", "user", "user"]
    assert standin.violations == []


@pytest.mark.parametrize("name", BOTH)
def test_a_call_cut_at_the_reply_limit_is_not_sent_back(standin, name):
    session = Session(name)
    stop = {"stop": "max_tokens"} if name == "anthropic" else {}
    standin.script = [{"calls": [("read_file", '{"path": "a')], **stop}, {"text": "done"}]
    reply = session.say("go")
    assert "<tool_call>" in reply
    content = "R"
    session.record.answer(content, [("read_file", {}, content)])
    assert session.say(content) == "done"
    assert standin.violations == []
    body = posts(standin)[-1]["body"]
    assert "toolu_" not in str(body) and "call_" not in str(body)


def test_a_refusal_is_said_and_not_sent_back(standin):
    session = Session("anthropic")
    standin.script = [{"stop": "refusal", "thinking": False}, {"text": "done"}]
    assert "refused" in session.say("go")
    session.say("on")
    assert standin.violations == []
    assert [m["role"] for m in posts(standin)[-1]["body"]["messages"]] == ["user", "user"]


@pytest.mark.parametrize("name", BOTH)
def test_an_error_names_no_key(standin, name):
    standin.status = 500
    standin.reply = {"error": {"message": "bad key sk-test-0000000000000000"}}
    one = backend(name)
    with pytest.raises(CoderServerError) as raised:
        one.chat([{"role": "user", "content": "x"}])
    assert "sk-test" not in str(raised.value)


def test_another_server_in_anthropic_shape_is_sent_as_before(standin):
    one = HTTPBackend(f"{standin.url}/other", "m", api_key="k", anthropic=True)
    assert one.record_api is None


def test_a_second_record_learns_that_tool_changes_are_refused(monkeypatch):
    with serving(refuse=("inline-tools",)) as server:
        server.model_entry = CLAUDE_ENTRY
        point_at(server, monkeypatch)
        first = Session("anthropic")
        first.tools = [READ, GREP]
        assert first.say("go") == "ok"
        second = Session("anthropic")
        second.backend, second.tools = first.backend, [READ, GREP]
        assert second.say("go") == "ok"
        assert "defer_loading" not in str(posts(server)[-1]["body"]["tools"])


@pytest.mark.parametrize("name", BOTH)
def test_a_good_call_beside_a_broken_one_is_kept_and_answered(standin, name):
    session = Session(name)
    standin.script = [{"calls": [("read_file", {"path": "a"}),
                                 ("read_file", '{"path": "b')]}, {"text": "done"}]
    reply = session.say("go")
    assert reply.count("<tool_call>") == 2
    assert session.results(("read_file", {"path": "a"}, "block a")) == "done"
    assert standin.violations == [] and standin.dropped_reasoning == 0
    body = str(posts(standin)[-1]["body"])
    assert "block a" in body and "cut off" in body
    assert ("signature" if name == "anthropic" else "encrypted_content") in body


def test_the_calls_of_a_refused_reply_do_not_run(standin):
    session = Session("anthropic")
    standin.script = [{"calls": [("read_file", {})], "stop": "refusal"}]
    reply = session.say("go")
    assert "refused" in reply and "<tool_call>" not in reply


def test_a_model_entry_that_could_not_be_read_is_asked_for_again(standin):
    standin.model_status = 529
    session = Session("anthropic")
    session.say("go")
    assert "thinking" not in posts(standin)[-1]["body"]
    standin.model_status = None
    session.say("on")
    assert posts(standin)[-1]["body"]["thinking"]["type"] == "adaptive"


@pytest.mark.parametrize("name", BOTH)
def test_a_side_question_from_the_record_gets_room_for_reasoning(standin, name):
    session = Session(name)
    session.say("go")
    session.backend.chat(
        [*session.messages(), {"role": "user", "content": "meant it?"}],
        record=session.record.copy(), tool_sets=(session.tools, session.offered),
        max_tokens=512)
    body = posts(standin)[-1]["body"]
    assert body.get("max_tokens" if name == "anthropic" else "max_output_tokens") == 25512
