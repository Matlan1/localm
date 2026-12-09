# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run that ends without an answer carries what an answer carries: the session
record and the notice about test and CI files it changed. And a prompt the
server refuses as too long for the window, when compaction cannot cure it, ends
the run in coder terms instead of leaving the loop with the chat server's text.

Real ``Agent`` loop in every test; the model is scripted, the server for the
overflow cases is a real HTTP stub behind the real ``HTTPBackend``."""

from __future__ import annotations

import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localm.plugins.coder.audit import SessionMode

NOTICE = "a passing check cannot vouch for"
RECORD = "[session record:"
TEST_FILE = "tests/test_widget.py"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home_dir))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home_dir)
    monkeypatch.setattr(cfg, "MODELS_DIR", home_dir / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home_dir / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home_dir / "registry.json")
    return home_dir


@pytest.fixture
def work(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    return d


class _Scripted:
    model_id = "test-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 5}

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def context_capacity(self):
        return 32768

    def chat(self, messages, **kw):
        if kw.get("max_tokens") == 1024:
            return ('{"summary": "s", "what_worked": "w", "what_failed": "f", '
                    '"lesson": "l"}')
        r = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return r

    def chat_stream(self, messages, **kw):
        yield self.chat(messages, **kw)


def _tc(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


_WRITE_TEST = _tc("write_file", path=TEST_FILE, content="def test_widget():\n    assert True\n")
_BREAKER = [_tc("read_file", path="missing.txt")] * 4


def _agent(work, responses, **kw):
    from localm.plugins.coder.agent import Agent
    kw.setdefault("auto_approve", True)
    kw.setdefault("self_verify", False)
    kw.setdefault("max_turns", 12)
    kw.setdefault("mode", SessionMode.LOG)
    return Agent(_Scripted(responses), cwd=work, **kw)


def _assert_carries_both(text: str) -> None:
    assert text.count(RECORD) == 1, text
    assert TEST_FILE in text.split(RECORD)[1], text
    assert text.count(NOTICE) == 1, text


# ---- CD-55: every end without an answer carries the record and the notice ----

def test_breaker_end_after_a_test_file_write_carries_record_and_notice(home, work):
    agent = _agent(work, [_WRITE_TEST] + _BREAKER)
    out = agent.run_task("add a test")
    assert "circuit breaker" in out
    assert agent.last_run_ok is False
    _assert_carries_both(out)
    # the saved conversation ends with the same text
    assert NOTICE in str(agent._messages[-1].get("content"))


def test_breaker_end_without_changes_adds_no_notice(home, work):
    agent = _agent(work, _BREAKER)
    out = agent.run_task("read it")
    assert "circuit breaker" in out
    assert NOTICE not in out
    assert out.count(RECORD) == 1 and "no files changed" in out


def test_turn_limit_without_a_summary_carries_both(home, work):
    agent = _agent(work, [_WRITE_TEST, _tc("list_files", path=".")], max_turns=2)
    out = agent.run_task("add a test")
    assert "max_turns=2 reached" in out
    _assert_carries_both(out)


def test_turn_limit_with_a_summary_carries_both_once(home, work):
    agent = _agent(work, [_WRITE_TEST, _tc("list_files", path="."),
                          "I wrote a test and listed the folder."], max_turns=2)
    out = agent.run_task("add a test")
    assert "I wrote a test and listed the folder." in out
    _assert_carries_both(out)


def test_stop_during_generation_carries_both(home, work):
    agent = _agent(work, [_WRITE_TEST, "partial answer"])
    original = agent.backend.chat

    def _chat_then_stop(messages, **kw):
        out = original(messages, **kw)
        if agent.backend.calls == 2:
            agent.request_stop()
        return out

    agent.backend.chat = _chat_then_stop
    out = agent.run_task("add a test")
    assert out.startswith("partial answer")
    assert agent._user_stopped is True
    _assert_carries_both(out)


def test_stop_between_turns_carries_both(home, work):
    agent = _agent(work, [_WRITE_TEST, _tc("list_files", path=".")])
    original = agent.backend.chat

    def _chat_then_stop(messages, **kw):
        out = original(messages, **kw)
        if agent.backend.calls == 1:
            agent.request_stop()
        return out

    agent.backend.chat = _chat_then_stop
    out = agent.run_task("add a test")
    assert agent._user_stopped is True
    assert "partial" not in out
    # the run stopped on the first reply, before it wrote anything: no notice
    assert out.count(RECORD) == 1 and NOTICE not in out


def test_repeated_response_breaker_carries_both(home, work):
    same = _tc("list_files", path=".")
    agent = _agent(work, [_WRITE_TEST] + [same] * 12, max_turns=20)
    out = agent.run_task("add a test")
    assert "repeated essentially the same response" in out
    _assert_carries_both(out)


def test_turn_limit_stop_carries_both(home, work, monkeypatch):
    import localm.plugins.coder.agent as agent_pkg
    from localm.plugins.coder import turn_limit
    monkeypatch.setattr(turn_limit, "ask_on_terminal", lambda *a: turn_limit.STOP)
    shown = []
    monkeypatch.setattr(agent_pkg, "print_warning", lambda m, *a, **k: shown.append(m))
    agent = _agent(work, [_WRITE_TEST] + [_tc("list_files", path=str(i)) for i in range(8)],
                   max_turns=3, turn_budget=2)
    out = agent.run_task("add a test", interactive=True)
    assert "stopped by user at the turn limit (3 turns)" in out
    assert agent._user_stopped is True
    _assert_carries_both(out)
    # the console showed the notice once, at the end of the run
    assert sum(NOTICE in m for m in shown) == 1


def test_answer_path_shows_the_notice_exactly_once(home, work):
    agent = _agent(work, [_WRITE_TEST, "Added the test."])
    out = agent.run_task("add a test")
    assert "Added the test." in out
    _assert_carries_both(out)


def test_one_shot_with_finish_agent_prints_the_notice_once(home, work, monkeypatch):
    import localm.plugins.coder.agent as agent_pkg
    import localm.plugins.coder.runner as runner
    shown = []
    monkeypatch.setattr(agent_pkg, "print_warning", lambda m, *a, **k: shown.append(m))
    monkeypatch.setattr(runner, "print_warning", lambda m, *a, **k: shown.append(m))
    agent = _agent(work, [_WRITE_TEST] + _BREAKER)
    result = runner.run_single_task(agent, "add a test")
    runner.finish_agent(agent)
    assert result.success is False
    _assert_carries_both(result.response)
    assert sum(NOTICE in m for m in shown) == 1


def test_interactive_end_prints_the_notice_and_finish_does_not_repeat_it(home, work, monkeypatch):
    import localm.plugins.coder.agent as agent_pkg
    import localm.plugins.coder.runner as runner
    shown = []
    monkeypatch.setattr(agent_pkg, "print_warning", lambda m, *a, **k: shown.append(m))
    monkeypatch.setattr(runner, "print_warning", lambda m, *a, **k: shown.append(m))
    agent = _agent(work, [_WRITE_TEST] + _BREAKER)
    agent.run_task("add a test", interactive=True)
    runner.finish_agent(agent)
    assert sum(NOTICE in m for m in shown) == 1


def test_a_failing_record_leaves_the_text_as_it_was(home, work, monkeypatch):
    agent = _agent(work, _BREAKER)
    monkeypatch.setattr(type(agent), "_grounding_footer",
                        lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    out = agent._close_unanswered_end("[circuit breaker: x]", False)
    assert out == "[circuit breaker: x]"


def _drain_final(session, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            ev = session.events.get(timeout=0.2)
        except queue.Empty:
            continue
        if ev["type"] == "final":
            return ev
    raise AssertionError("no final event")


def test_gui_final_event_carries_the_notice(home, work):
    from localm.plugins.coder.sessions import CoderSession
    session = CoderSession(work, _Scripted([_WRITE_TEST] + _BREAKER),
                           auto_approve=True, max_turns=12)
    try:
        assert session.send_message("add a test") == "started"
        final = _drain_final(session)
        assert final["ok"] is False
        _assert_carries_both(final["text"])
    finally:
        session.close()


# ---- CD-54: a refused-as-too-long prompt ends the run in coder terms ----

class _Stub(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    behaviour = "413"          # "413", "401", "500", "413-then-ok"
    seen = 0
    limit = 20000              # for "413-then-ok": a body over this is refused

    def log_message(self, format, *args):
        pass

    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(404, {"detail": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n)
        type(self).seen += 1
        mode = type(self).behaviour
        if mode == "401":
            return self._send(401, {"detail": "bad key"})
        if mode == "500":
            return self._send(500, {"detail": "the engine fell over"})
        if mode == "413" or (mode == "413-then-ok" and len(raw) > type(self).limit):
            return self._send(413, {"detail": (
                "Prompt (9000 tokens) exceeds the 4096-token context window set by "
                "Context window (max) (n_ctx_max). Start a new chat, or raise that "
                "setting.")})
        return self._send(200, {"choices": [{"message": {"role": "assistant",
                                                         "content": "All done."},
                                             "finish_reason": "stop"}],
                                "usage": {"total_tokens": 7}})


@pytest.fixture
def stub():
    _Stub.seen = 0
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _http_agent(stub, work, **kw):
    from localm.plugins.coder.agent import Agent
    from localm.plugins.coder.backends.http import HTTPBackend
    port = stub.server_address[1]
    backend = HTTPBackend(f"http://127.0.0.1:{port}/v1", "stub-model")
    kw.setdefault("auto_approve", True)
    kw.setdefault("self_verify", False)
    kw.setdefault("mode", SessionMode.LOG)
    return Agent(backend, cwd=work, **kw)


def test_a_413_that_compaction_cannot_cure_ends_in_coder_terms(home, work, stub):
    from localm.plugins.coder.runner import run_single_task
    _Stub.behaviour = "413"
    agent = _http_agent(stub, work)
    result = run_single_task(agent, "do the thing")
    assert result.success is False
    out = result.response
    assert "4,096" in out and "9,000" in out
    assert "n_ctx_max" in out
    assert "Start a new chat" not in out
    assert out.count(RECORD) == 1
    assert agent.last_run_ok is False


def test_gui_final_event_for_the_413_is_not_ok(home, work, stub):
    from localm.plugins.coder.sessions import CoderSession
    from localm.plugins.coder.backends.http import HTTPBackend
    _Stub.behaviour = "413"
    backend = HTTPBackend(f"http://127.0.0.1:{stub.server_address[1]}/v1", "stub-model")
    session = CoderSession(work, backend, auto_approve=True, max_turns=5)
    try:
        assert session.send_message("do the thing") == "started"
        final = _drain_final(session)
        assert final["ok"] is False
        assert "4,096" in final["text"] and RECORD in final["text"]
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["401", "500"])
def test_other_server_errors_still_raise(home, work, stub, mode):
    _Stub.behaviour = mode
    agent = _http_agent(stub, work)
    with pytest.raises(RuntimeError):
        agent.run_task("do the thing")


def test_a_lost_server_still_raises(home, work, stub):
    from localm.plugins.coder.backends.http import CoderServerLostError
    agent = _http_agent(stub, work)

    def _lost(messages, interactive):
        raise CoderServerLostError("the server at x stopped answering; context window "
                                   "exceeded? (http 413 context)")

    agent._call_llm = _lost
    with pytest.raises(CoderServerLostError):
        agent.run_task("do the thing")


def test_a_413_cured_by_compaction_completes(home, work, stub):
    _Stub.behaviour = "413-then-ok"
    agent = _http_agent(stub, work)
    for i in range(30):
        agent._add_user(f"earlier request {i}: " + "x " * 600)
        agent._add_assistant(f"earlier answer {i}: " + "y " * 600)
    out = agent.run_task("do the thing")
    assert agent.last_run_ok is True, out
    assert "All done." in out
    assert _Stub.seen >= 2
