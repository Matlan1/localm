# SPDX-License-Identifier: AGPL-3.0-or-later
"""A call that may ask for approval through a confirm handler (a GUI card)
runs outside the parallel batch of read-only tools, so its wait for the
answer is not cut by the batch deadline."""

from __future__ import annotations

import time

from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import ToolResult
from tests.plugins.coder.test_drain_review_fixes import _agent


def _calls(*names):
    return [ToolCall(name=n, args={"collection": "c", "query": "q"} if n == "rag_search"
                     else {"path": "a.txt"}, raw="", start=0, end=0) for n in names]


def test_a_call_waiting_for_a_card_is_not_cut_by_the_batch_deadline(tmp_path, monkeypatch):
    agent = _agent(tmp_path, auto_approve=False)
    agent.confirm_handler = lambda call, agent=None: True
    monkeypatch.setattr(type(agent), "_PARALLEL_BATCH_TIMEOUT_S", 0.2)

    def fake_execute(call, interactive=False):
        if call.name == "rag_search":
            time.sleep(0.6)
        return ToolResult.success(f"{call.name} done")

    monkeypatch.setattr(agent, "_execute_tool", fake_execute)
    blocks = agent._execute_tools(_calls("read_file", "rag_search"), interactive=False)
    joined = "\n".join(blocks)
    assert "rag_search done" in joined, joined
    assert "did not finish" not in joined, joined


def test_read_only_calls_with_no_question_still_run_in_parallel(tmp_path, monkeypatch):
    agent = _agent(tmp_path, auto_approve=False)
    agent.confirm_handler = lambda call, agent=None: True
    monkeypatch.setattr(type(agent), "_PARALLEL_BATCH_TIMEOUT_S", 0.2)

    def fake_execute(call, interactive=False):
        time.sleep(0.6)
        return ToolResult.success(f"{call.name} done")

    monkeypatch.setattr(agent, "_execute_tool", fake_execute)
    blocks = agent._execute_tools(_calls("read_file", "list_dir"), interactive=False)
    assert "did not finish" in "\n".join(blocks)
