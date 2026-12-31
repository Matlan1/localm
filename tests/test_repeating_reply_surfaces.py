# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply that only repeats itself is ended by the real engine, and every surface says so:
the API in its four forms, a job, the terminal, MCP and another localm that asks this one."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from localm.inference.http_server import create_app
from localm.inference.protocol import REPEATED_NOTE, REPEATING_FIELD
from tests.test_grammar_dropped_signal import EngineOver, _finish_chunks, _sse, _Worker, gguf
from tests.test_repeating_reply import CARD, ROUND, START

_MSG = [{"role": "user", "content": "How long is the trip?"}]
THINKS = "<think>" + START + ROUND * 40
LOOPS = "The trip takes 145 minutes.\n\n" + ROUND * 200
CARDS = "Here are the cards:\n" + CARD * 6


def _engine(*replies) -> EngineOver:
    return EngineOver(gguf(_Worker(replies), n_ctx=65536))


def _post(engine, path="/v1/chat/completions", **body):
    with TestClient(create_app(engine)) as client:
        r = client.post(path, json={"model": "test-model", "messages": _MSG, **body})
    assert r.status_code == 200, r.text
    return r


# --- the engine -------------------------------------------------------------

@pytest.mark.parametrize("reply, most", [(THINKS, 5 * len(ROUND) + 500), (LOOPS, 20_600)])
def test_the_engine_ends_the_reply_and_the_generation(reply, most):
    engine = _engine(reply, "Two hours and 25 minutes.")
    worker = engine._backend._runner
    said = "".join(engine.chat_stream(_MSG))
    assert reply.startswith(said) and len(said) < most
    assert engine.last_repeating is True and engine.last_finish_reason == "length"
    # Only a generation that was closed before its end reports through GeneratorExit.
    assert worker.last_done == {"finish_reason": "stop", "grammar_unsupported": False}
    assert "".join(engine.chat_stream(_MSG)) == "Two hours and 25 minutes."
    assert engine.last_repeating is False and engine.last_finish_reason == "stop"


def test_a_right_answer_with_equal_parts_is_left_alone():
    engine = _engine(CARDS)
    assert "".join(engine.chat_stream(_MSG)) == CARDS
    assert engine.last_repeating is False and engine.last_finish_reason == "stop"


def test_two_replies_at_once_do_not_share_the_mark():
    engine = _engine(THINKS)
    "".join(engine.chat_stream(_MSG))
    seen = []

    def other():
        "".join(engine.chat_stream(_MSG))
        seen.append((engine.last_repeating, engine.last_finish_reason))

    thread = threading.Thread(target=other)
    thread.start()
    thread.join(20)
    assert seen == [(False, "stop")]
    assert engine.last_repeating is True


def test_a_stop_before_the_fifth_time_is_a_stop():
    engine = _engine(THINKS)
    stream = engine.chat_stream(_MSG)
    for _ in range(3 * len(ROUND) // 9):
        next(stream)
    stream.close()
    assert engine.last_repeating is False


# --- the API ----------------------------------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("reply, keep", [
    (THINKS, 0), (LOOPS, len("The trip takes 145 minutes.\n\n" + ROUND))], ids=["thinking", "answer"])
def test_the_chat_route_says_length_and_names_the_part_to_keep(stream, reply, keep):
    r = _post(_engine(reply), stream=stream)
    body = _finish_chunks(_sse(r.text))[0] if stream else r.json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert keep - 5 <= body[REPEATING_FIELD] <= keep
    if stream:
        assert [c for c in _sse(r.text) if REPEATING_FIELD in c] == [body]


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_a_right_reply_carries_nothing(stream):
    r = _post(_engine(CARDS), stream=stream)
    assert REPEATING_FIELD not in r.text


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_a_reply_a_stop_sequence_ended_did_not_repeat(stream):
    r = _post(_engine("Hello STOP " + ROUND * 200), stream=stream, stop=["STOP"])
    body = _finish_chunks(_sse(r.text))[0] if stream else r.json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert REPEATING_FIELD not in r.text


def test_only_a_reply_that_ended_for_it_is_named():
    from localm.inference.http_server import _repeated_answer
    assert _repeated_answer("length", True, "x") == "x"
    assert _repeated_answer("stop", True, "x") is None and _repeated_answer("length", False, "x") is None


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_the_completions_route_says_it_too(stream):
    with TestClient(create_app(_engine(LOOPS))) as client:
        r = client.post("/v1/completions", json={"model": "test-model", "prompt": "Go on:", "stream": stream})
    body = _finish_chunks(_sse(r.text))[0] if stream else r.json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert 0 < body[REPEATING_FIELD] <= len("The trip takes 145 minutes.\n\n" + ROUND)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_one_short_piece_over_and_over_beside_tools_is_named_too(stream):
    tools = [{"type": "function", "function": {
        "name": "weather", "parameters": {"type": "object", "properties": {}}}}]
    r = _post(_engine("It is " + "very " * 2000), stream=stream, tools=tools)
    body = _finish_chunks(_sse(r.text))[0] if stream else r.json()
    assert body["choices"][0]["finish_reason"] == "length"
    assert body[REPEATING_FIELD] <= len("It is very ")


def test_the_other_forms_of_the_api_say_it_in_their_words():
    with TestClient(create_app(_engine(LOOPS, LOOPS, LOOPS))) as client:
        ollama = client.post("/api/chat", json={"model": "test-model", "messages": _MSG, "stream": False}).json()
        claude = client.post("/v1/messages", json={"model": "test-model", "messages": _MSG, "max_tokens": 9000}).json()
        response = client.post("/v1/responses", json={"model": "test-model", "input": "How long?", "store": False}).json()
    assert ollama["done_reason"] == "length"
    assert claude["stop_reason"] == "max_tokens"
    assert response["status"] == "incomplete"


# --- another localm that asks this one --------------------------------------

def _lines(*chunks):
    r = MagicMock()
    r.status_code = 200
    r.headers = {}
    r.iter_lines = lambda decode_unicode=False: iter([*("data: " + json.dumps(c) for c in chunks), "data: [DONE]"])
    return r


@pytest.mark.parametrize("extra, repeating", [({REPEATING_FIELD: 0}, True), ({}, False)],
                         ids=["says so", "an older one"])
def test_the_http_engine_reads_it(monkeypatch, extra, repeating):
    from localm.inference.http_engine import HttpEngine
    monkeypatch.setattr("requests.post", lambda *a, **k: _lines(
        {"choices": [{"delta": {"content": "x"}}]},
        {"choices": [{"delta": {}, "finish_reason": "length"}], **extra}))
    engine = HttpEngine("http://x/v1")
    assert "".join(engine.chat_stream(_MSG)) == "x"
    assert engine.last_finish_reason == "length" and engine.last_repeating is repeating


# --- a job ------------------------------------------------------------------

@pytest.fixture
def offline(monkeypatch):
    from localm.plugins.builtin.jobs import webtool
    monkeypatch.setattr(webtool, "web_enabled", lambda: False)
    return webtool


def _asked(engine) -> list:
    return [r.get("thinking") for r in engine._backend._runner.requests]


def test_a_job_asks_once_more_without_thinking(offline):
    engine, told = _engine(THINKS, "Two hours and 25 minutes."), []
    assert offline.run_chat_with_web(engine, "How long?", repeats=told) == "Two hours and 25 minutes."
    assert told == ["quiet"]
    assert _asked(engine) == [None, False]


def test_a_job_says_nothing_of_thinking_that_was_not_there(offline):
    engine, told = _engine(LOOPS, "Two hours and 25 minutes."), []
    assert offline.run_chat_with_web(engine, "How long?", repeats=told) == "Two hours and 25 minutes."
    assert told == ["again"]


def test_a_job_whose_second_answer_repeats_too_ends_with_what_came_before(offline):
    engine, told = _engine(THINKS, LOOPS, "never asked"), []
    said = offline.run_chat_with_web(engine, "How long?", repeats=told)
    assert said.startswith("The trip takes 145 minutes.") and said.count("Wait, let me try") == 1
    assert told == ["quiet", "ended"] and len(_asked(engine)) == 2


def test_after_a_lookup_thinking_stays_off_and_no_lookup_starts_from_a_stopped_reply(monkeypatch):
    from localm.plugins.builtin.jobs import webtool
    call = '<tool_call>{"name": "web_search", "args": {"queries": ["trip"]}}</tool_call>'
    looked = []

    def look(calls, **kw):
        looked.append(calls)
        kw["seen"].add("trip")
        return "[result]", 2

    monkeypatch.setattr(webtool, "web_enabled", lambda: True)
    monkeypatch.setattr(webtool, "_tool_call_grammar", lambda engine: None)
    monkeypatch.setattr(webtool, "run_web_calls", look)
    engine, told = _engine(THINKS, call, call + LOOPS), []
    webtool.run_chat_with_web(engine, "How long?", repeats=told)
    assert _asked(engine) == [None, False, False]
    assert len(looked) == 1
    assert told == ["quiet", "ended"]


def test_the_result_of_a_job_keeps_what_came_of_it(offline, monkeypatch, tmp_path):
    from localm.plugins.builtin.jobs import cli, runner
    from localm.plugins.builtin.jobs.store import Job
    monkeypatch.setattr(runner, "_served_engine", lambda *a, **k: None)
    result = runner.run_job(Job(id="a", name="trip", prompt="How long?", schedule_kind="interval",
                                schedule=3600, task_kind="chat"), engine=_engine(THINKS, "145 minutes."))
    assert (result["status"], result["output"], result["repeated"]) == ("ok", "145 minutes.", "quiet")
    assert "without thinking" in cli.REPEATED[result["repeated"]]


# --- the terminal and MCP ---------------------------------------------------

def test_the_terminal_says_it_under_the_reply(capsys):
    from localm.cli.chat import _stream_once
    _stream_once(_engine(LOOPS), _MSG)
    assert f"({REPEATED_NOTE})" in " ".join(capsys.readouterr().out.split())
    _stream_once(_engine("145 minutes."), _MSG)
    assert REPEATED_NOTE not in capsys.readouterr().out


def test_the_terminal_chat_sends_back_the_first_round_only(monkeypatch, capsys):
    from localm.cli import chat
    engine = _engine(LOOPS, "Yes.")
    said = iter(["How long is the trip?", "Sure?", "/exit"])
    monkeypatch.setattr(chat.console, "input", lambda *a, **k: next(said))
    chat._interactive(engine, None, {})
    second = engine._backend._runner.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert second[1]["content"].count("Wait, let me try") == 1


def test_the_mcp_chat_tool_puts_it_behind_the_text():
    from contextlib import nullcontext

    from localm.plugins.mcpserver.tools import chat as chat_tool
    engine = _engine(LOOPS)
    engines = MagicMock()
    engines.route.return_value = SimpleNamespace(
        resolved="test-model", current="test-model", routed=False, candidates=(), has_gap=False, gaps={}, unmet=(),
        suggested=None, ask_reason="", pinned=True, skipped=(), load_errors=())
    engines.get_loaded_chat.return_value = engine
    engines.is_peer.return_value = False
    engines.serving.side_effect = lambda _engine: nullcontext()
    result = chat_tool.build(engines)["chat"]["handler"]({"prompt": "How long?"})
    texts = [part["text"] for part in result["content"]]
    assert texts[0].startswith("The trip takes") and f"({REPEATED_NOTE})" in texts


def test_unattended_calls_log_it_as_what_it_is(caplog):
    from localm.inference.background_generation import background_complete
    with caplog.at_level("WARNING", logger="localm"):
        background_complete(_engine(LOOPS), "Sum up.")
    said = " ".join(r.getMessage() for r in caplog.records)
    assert "only repeated itself" in said and "token limit" not in said
