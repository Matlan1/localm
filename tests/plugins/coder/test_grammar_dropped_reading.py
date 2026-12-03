# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder reads a reply the server or engine made without its tool-call
grammar as a reply made without one.

The HTTP backend reads ``localm_grammar: "dropped"`` from the reply the real
chat route sends (streamed and not); the in-process backends read the engine's
``last_grammar_dropped``. The agent then clears ``_reply_grammar`` for that
reply, so a call the JSON grammar would have ended (``grammar_closed``) is read
leniently and asked about. A server that never sends the field is read as
having applied the grammar. The refusal a GGUF model gives every grammar
after the fault turns the grammar off for the session, and a question it
refused is asked again without one."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from localm.inference.http_server import create_app
from localm.plugins.coder.backends import http as http_mod
from localm.plugins.coder.backends.http import HTTPBackend
from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
from tests.test_grammar_dropped_signal import EngineOver, _Worker, gguf

GRAMMAR_ENDED_WRITE = ('<tool_call>\n{"name": "write_file", "args": {"path": "a.txt", '
                       '"content": "1"}}\n')
_MSG = [{"role": "user", "content": "write a.txt"}]
_GRAMMAR = 'root ::= "{" [a-z]* "}"'
_TRIGGERS = [r"(<tool_call>[\s\S]*)"]
# A model window that holds the context_reserve every coder request carries.
_AGENT_CTX = HTTPBackend.AGENT_CONTEXT_RESERVE


# --- the HTTP backend reads what the route sends ------------------------------

class _Reply:
    """A ``requests``-shaped view of a TestClient response."""

    def __init__(self, r) -> None:
        self._r = r
        self.status_code = r.status_code
        self.headers = r.headers
        self.url = str(r.url)
        self.text = r.text

    def json(self):
        return self._r.json()

    def iter_lines(self):
        return iter(self._r.text.splitlines())

    def raise_for_status(self) -> None:
        self._r.raise_for_status()

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def _served(engine):
    """An HTTPBackend whose requests go to the real app of *engine*."""
    client = TestClient(create_app(engine))
    client.__enter__()

    def _post(url, *, headers, json_body, **_kw):
        path = url.split("://", 1)[1].split("/", 1)[1]
        return _Reply(client.post("/" + path, json=json_body, headers=headers))

    backend = HTTPBackend("http://127.0.0.1:9/v1", "test-model", localm_server=True)
    return backend, client, patch.object(http_mod, "_post_with_retry", _post)


@pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat_stream"])
@pytest.mark.parametrize("faults", [True, False], ids=["dropped", "applied"])
def test_the_http_backend_reads_the_route_s_field(stream, faults):
    engine = EngineOver(gguf(_Worker([GRAMMAR_ENDED_WRITE], faults=faults), _AGENT_CTX))
    backend, client, patched = _served(engine)
    kw = {"grammar": _GRAMMAR, "grammar_lazy": True, "grammar_triggers": _TRIGGERS}
    try:
        with patched:
            text = ("".join(backend.chat_stream(_MSG, **kw)) if stream
                    else backend.chat(_MSG, **kw))
    finally:
        client.__exit__(None, None, None)
    assert text == GRAMMAR_ENDED_WRITE
    assert backend.last_finish_reason == "stop"
    assert backend.last_grammar_dropped is faults


def test_the_mark_does_not_outlive_its_reply():
    engine = EngineOver(gguf(_Worker([GRAMMAR_ENDED_WRITE, "plain"]), _AGENT_CTX))
    backend, client, patched = _served(engine)
    try:
        with patched:
            "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR, grammar_lazy=True,
                                        grammar_triggers=_TRIGGERS))
            assert backend.last_grammar_dropped is True
            "".join(backend.chat_stream(_MSG))
    finally:
        client.__exit__(None, None, None)
    assert backend.last_grammar_dropped is False


class _OlderServer:
    """A response shaped like a server that never sends the field."""

    def __init__(self, body: dict | list) -> None:
        self.body = body
        self.status_code = 200
        self.headers: dict = {}
        self.url = "http://127.0.0.1:9/v1/chat/completions"

    def json(self):
        return self.body

    def iter_lines(self):
        return iter(f"data: {json.dumps(c)}" for c in self.body)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False


def test_an_older_server_that_never_sends_the_field_reads_as_applied():
    backend = HTTPBackend("http://127.0.0.1:9/v1", "test-model", localm_server=True)
    whole = {"model": "m", "choices": [{"message": {"content": "hi"},
                                       "finish_reason": "stop"}]}
    chunks = [{"model": "m", "choices": [{"delta": {"content": "hi"}}]},
              {"model": "m", "choices": [{"delta": {}, "finish_reason": "stop"}]}]
    with patch.object(http_mod, "_post_with_retry", lambda *a, **k: _OlderServer(whole)):
        assert backend.chat(_MSG, grammar=_GRAMMAR) == "hi"
    assert backend.last_grammar_dropped is False
    with patch.object(http_mod, "_post_with_retry", lambda *a, **k: _OlderServer(chunks)):
        assert "".join(backend.chat_stream(_MSG, grammar=_GRAMMAR)) == "hi"
    assert backend.last_grammar_dropped is False


# --- the in-process backend reads the engine ------------------------------------

@pytest.mark.parametrize("stream", [False, True], ids=["chat", "chat_stream"])
@pytest.mark.parametrize("faults", [True, False], ids=["dropped", "applied"])
def test_the_shared_engine_backend_reads_the_engine(stream, faults):
    backend = SharedEngineBackend(
        EngineOver(gguf(_Worker([GRAMMAR_ENDED_WRITE], faults=faults))), "test-model")
    kw = {"grammar": _GRAMMAR, "grammar_lazy": True, "grammar_triggers": _TRIGGERS}
    text = ("".join(backend.chat_stream(_MSG, **kw)) if stream
            else backend.chat(_MSG, **kw))
    assert text == GRAMMAR_ENDED_WRITE
    assert backend.last_grammar_dropped is faults


def test_the_local_engine_backend_reads_the_engine():
    from localm.plugins.coder.backends.local_engine import LocalEngineBackend
    backend = LocalEngineBackend.__new__(LocalEngineBackend)
    backend._engine = EngineOver(gguf(_Worker([GRAMMAR_ENDED_WRITE, "plain"])))
    backend._model_id = "test-model"
    backend._loaded = True
    backend._last_reasoning = ""
    kw = {"grammar": _GRAMMAR, "grammar_lazy": True, "grammar_triggers": _TRIGGERS}
    assert "".join(backend.chat_stream(_MSG, **kw)) == GRAMMAR_ENDED_WRITE
    assert backend.last_grammar_dropped is True
    assert backend.chat(_MSG) == "plain"
    assert backend.last_grammar_dropped is False


# --- the agent ----------------------------------------------------------------

class _Backend:
    """Answers the canned replies in order, ``[run]`` when asked whether a call
    was meant to run, and reports each reply's ``last_grammar_dropped`` as
    *dropped*."""

    model_id = "stub-model"
    native_tools = False
    supports_grammar = True
    last_usage: dict = {}
    last_finish_reason = "stop"

    def __init__(self, replies, *, dropped: bool) -> None:
        self.replies = list(replies)
        self.dropped = dropped
        self.last_grammar_dropped = False
        self.checks: list = []
        self.calls: list = []

    def set_tools(self, defs) -> None:
        pass

    def chat(self, messages, **kw):
        self.last_grammar_dropped = False
        if messages[-1]["content"].startswith("[tool-call check]"):
            self.checks.append(messages[-1]["content"])
            return "[run]"
        if messages[-1]["content"].startswith("[request check]"):
            return "[no]"
        self.calls.append(kw)
        self.last_grammar_dropped = self.dropped and "grammar" in kw
        return self.replies.pop(0) if self.replies else "Done."

    def chat_stream(self, messages, **kw):
        kw.pop("on_reasoning", None)
        kw.pop("on_status", None)
        reply = self.chat(messages, **kw)
        for i in range(0, len(reply), 7):
            yield reply[i:i + 7]


def _agent(tmp_path: Path, backend):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        return Agent(backend=backend, cwd=tmp_path, self_verify=False, auto_approve=True)


def _notice_kinds(agent) -> list[str]:
    return [c.args[0] for c in agent._audit.notice.call_args_list]


def test_a_reply_made_without_its_grammar_is_not_read_as_grammar_closed(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE], dropped=True)
    agent = _agent(tmp_path, backend)
    agent._call_llm(agent._build_messages(), interactive=False)
    assert agent._reply_grammar is None
    assert agent._parse_options()["grammar_closed"] is False
    assert "grammar_dropped" in _notice_kinds(agent)


def test_a_reply_made_under_its_grammar_is_still_grammar_closed(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE], dropped=False)
    agent = _agent(tmp_path, backend)
    agent._call_llm(agent._build_messages(), interactive=False)
    assert agent._reply_grammar == ("json", False)
    assert agent._parse_options()["grammar_closed"] is True
    assert "grammar_dropped" not in _notice_kinds(agent)


def test_a_grammar_shaped_call_in_a_dropped_reply_is_asked_about(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE, "Written."], dropped=True)
    agent = _agent(tmp_path, backend)
    agent.run_task("create a.txt containing 1")
    assert "grammar" in backend.calls[0]
    assert len(backend.checks) == 1
    assert (tmp_path / "a.txt").read_text() == "1"


def test_the_same_call_under_the_grammar_runs_with_no_question(tmp_path):
    backend = _Backend([GRAMMAR_ENDED_WRITE, "Written."], dropped=False)
    agent = _agent(tmp_path, backend)
    agent.run_task("create a.txt containing 1")
    assert backend.checks == []
    assert (tmp_path / "a.txt").read_text() == "1"


@pytest.mark.parametrize("check,runs", [("[run]", True), ("[example]", False)])
def test_a_dropped_grammar_on_the_real_engine_asks_before_the_call_runs(tmp_path, check, runs):
    worker = _Worker([GRAMMAR_ENDED_WRITE, "Written."], check=check)
    agent = _agent(tmp_path, SharedEngineBackend(EngineOver(gguf(worker)), "test-model"))
    agent.run_task("create a.txt containing 1")
    notices = [(c.args[0], str(c.args[1])) for c in agent._audit.notice.call_args_list]
    kinds = [k for k, _ in notices]
    assert kinds.index("grammar_dropped") < kinds.index("loose_call_check")
    assert "grammar_unsupported" in kinds
    asked = [text for k, text in notices if k == "loose_call_check"]
    assert asked == [f"asked whether write_file was meant to run; the model answered {check!r}"]
    assert worker.requests[0]["grammar"] and worker.requests[0]["grammar_lazy"]
    assert str(worker.requests[1]["messages"][-1]["content"]).startswith("[tool-call check]")
    assert all(not r.get("grammar") for r in worker.requests[1:])
    assert (tmp_path / "a.txt").exists() is runs


def test_the_faulted_refusal_turns_the_grammar_off_instead_of_ending_the_task(tmp_path):
    from localm.inference.backends.base import GRAMMAR_FAULTED_MESSAGE
    from localm.plugins.coder.backends.http import CoderServerError
    agent = _agent(tmp_path, _Backend([], dropped=False))
    assert agent._disable_grammar_on_unsupported(CoderServerError(
        "HTTP 400 error from http://x/v1/chat/completions: " + GRAMMAR_FAULTED_MESSAGE))
    assert agent._tool_call_grammar() is None
    assert agent.can_force_tool_calls() is False


def test_a_refused_choice_grammar_is_turned_off_and_the_choice_asked_again(tmp_path):
    from localm.inference.backends.base import GRAMMAR_FAULTED_MESSAGE
    from localm.plugins.coder.backends.http import CoderServerError
    from tests.plugins.coder.test_native_tool_format_wiring import (
        _ambiguous_write, _make_agent, _run)
    agent = _make_agent(tmp_path, signals=None)
    agent.backend.supports_grammar = True
    asked: list[bool] = []

    def _chat(messages, **kw):
        asked.append("grammar" in kw)
        if "grammar" in kw:
            raise CoderServerError("HTTP 400 error from http://x/v1/chat/completions: "
                                   + GRAMMAR_FAULTED_MESSAGE)
        return "A"

    agent.backend.chat.side_effect = _chat
    _run(agent, "write w.py", [_ambiguous_write(), "Done."])
    assert asked == [True, False]
    assert (tmp_path / "w.py").read_text() == "head = 1"
    assert "grammar_unsupported" in _notice_kinds(agent)
