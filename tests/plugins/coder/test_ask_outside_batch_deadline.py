# SPDX-License-Identifier: AGPL-3.0-or-later
"""The parallel batch of read-only calls does not cut a call that waits for
the user's answer: through a confirm handler (a GUI card) the calls stay in
parallel and the time a question is open does not count against the batch
deadline; at the terminal a call that may ask runs on its own."""

from __future__ import annotations

import time

from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import ToolResult
from tests.plugins.coder.test_drain_review_fixes import _agent


def _calls(*names):
    return [ToolCall(name=n, args={"collection": "c", "query": "q"} if n == "rag_search"
                     else {"path": "a.txt"}, raw="", start=0, end=0) for n in names]


def _gui_agent(tmp_path, monkeypatch):
    agent = _agent(tmp_path, auto_approve=False)
    agent.confirm_handler = lambda call, agent=None: True
    monkeypatch.setattr(type(agent), "_PARALLEL_BATCH_TIMEOUT_S", 0.2)
    return agent


def _asking(agent, seconds):
    """Simulate a call whose approval card stays open for *seconds*."""
    with agent._asks_lock:
        agent._asks_open += 1
    try:
        time.sleep(seconds)
    finally:
        with agent._asks_lock:
            agent._asks_open -= 1


def test_a_call_waiting_for_a_card_is_not_cut_by_the_batch_deadline(tmp_path, monkeypatch):
    agent = _gui_agent(tmp_path, monkeypatch)
    started: list[float] = []

    def fake_execute(call, interactive=False):
        started.append(time.monotonic())
        if call.name == "rag_search":
            _asking(agent, 0.8)
        return ToolResult.success(f"{call.name} done")

    monkeypatch.setattr(agent, "_execute_tool", fake_execute)
    blocks = agent._execute_tools(_calls("read_file", "rag_search"), interactive=False)
    joined = "\n".join(blocks)
    assert "rag_search done" in joined, joined
    assert "did not finish" not in joined, joined
    assert len(started) == 2 and abs(started[0] - started[1]) < 0.15, "not run in parallel"


def test_a_hung_read_is_still_cut_when_no_card_is_open(tmp_path, monkeypatch):
    agent = _gui_agent(tmp_path, monkeypatch)

    def fake_execute(call, interactive=False):
        time.sleep(0.6)
        return ToolResult.success(f"{call.name} done")

    monkeypatch.setattr(agent, "_execute_tool", fake_execute)
    blocks = agent._execute_tools(_calls("read_file", "list_dir"), interactive=False)
    assert "did not finish" in "\n".join(blocks)


def _net_calls():
    return [ToolCall(name="fetch_url", args={"url": "https://example.com/a"}, raw="",
                     start=0, end=0),
            ToolCall(name="web_search", args={"query": "b"}, raw="", start=0, end=0)]


def _terminal_batch(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("LOCALM_NET_MODE", mode)
    agent = _agent(tmp_path, auto_approve=False)
    monkeypatch.setattr(type(agent), "_PARALLEL_BATCH_TIMEOUT_S", 0.2)

    def fake_execute(call, interactive=False):
        time.sleep(0.6)
        return ToolResult.success(f"{call.name} done")

    monkeypatch.setattr(agent, "_execute_tool", fake_execute)
    return "\n".join(agent._execute_tools(_net_calls(), interactive=True))


def test_at_the_terminal_network_calls_that_ask_run_one_at_a_time(tmp_path, monkeypatch):
    joined = _terminal_batch(tmp_path, monkeypatch, "ask")
    assert "did not finish" not in joined, joined


def test_at_the_terminal_network_calls_that_cannot_ask_run_in_parallel(tmp_path, monkeypatch):
    joined = _terminal_batch(tmp_path, monkeypatch, "allow")
    assert "did not finish" in joined, joined


def test_a_card_counts_as_open_while_the_handler_waits(tmp_path, monkeypatch):
    agent = _agent(tmp_path, auto_approve=False)
    seen: list[bool] = []

    def handler(call, agent=None):
        seen.append(agent_ref.asking_user())
        return False

    agent_ref = agent
    agent.confirm_handler = handler
    call = ToolCall(name="write_file", args={"path": "x.txt", "content": "y"},
                    raw="", start=0, end=0)
    agent._execute_tool(call, interactive=False)
    assert seen == [True]
    assert agent.asking_user() is False


def _may_ask(tmp_path, monkeypatch, call=None, **setup):
    from localm.plugins.coder.tools import TOOL_REGISTRY
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    agent = _agent(tmp_path, auto_approve=False)
    for name, value in setup.items():
        setattr(agent, name, value)
    call = call or _net_calls()[0]
    return agent._network_call_may_ask(call, TOOL_REGISTRY[call.name])


def test_a_network_call_that_cannot_ask(tmp_path, monkeypatch):
    assert _may_ask(tmp_path, monkeypatch) is False


def test_a_network_call_after_untrusted_content_may_ask(tmp_path, monkeypatch):
    assert _may_ask(tmp_path, monkeypatch, _untrusted_in_context=True) is True


def test_a_lenient_network_call_may_ask(tmp_path, monkeypatch):
    call = ToolCall(name="fetch_url", args={"url": "https://example.com/a"}, raw="",
                    start=0, end=0, lenient=True)
    assert _may_ask(tmp_path, monkeypatch, call=call) is True


def test_a_network_call_named_in_always_confirm_may_ask(tmp_path, monkeypatch):
    assert _may_ask(tmp_path, monkeypatch, always_confirm={"fetch_url"}) is True


def test_an_unreadable_network_mode_counts_as_asking(tmp_path, monkeypatch, caplog):
    import logging

    import localm.netpolicy as netpolicy

    def broken():
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(netpolicy, "network_mode", broken)
    with caplog.at_level(logging.WARNING):
        assert _may_ask(tmp_path, monkeypatch) is True
    assert any("network mode could not be read" in r.getMessage() for r in caplog.records)
