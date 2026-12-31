# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply that loops on blank characters or one repeated unit inside an open
tool call is stopped early, so the turn ends as a cut-off call at once instead
of after the whole token budget; a long legitimate call is read to the end."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from localm.plugins.coder.agent.context import (
    _RUNAWAY_BLANK_CHARS, _RunawayGuard)
from localm.plugins.coder.parser import unfinished_call

_OPEN = '<tool_call>{"name": "edit_file", "args": {"path": "tests.py", "old": "x", "new": "'
_NAMES = {"edit_file", "write_file"}


def _make_agent(tmp_path: Path) -> Any:
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "test-model"
    backend.native_tools = False
    backend.supports_grammar = False
    backend.last_usage = {}
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path)
    agent._audit = MagicMock()
    return agent


def _read(agent, chunks):
    consumed = []

    def fake_chat_stream(messages, on_reasoning=None, **kw):
        for c in chunks:
            consumed.append(c)
            yield c

    agent.backend.chat_stream.side_effect = fake_chat_stream
    reply = agent._stream_and_record(
        [{"role": "user", "content": "go"}], on_token=lambda p: None,
        on_reasoning=lambda p: None)
    return reply, consumed


def test_escaped_newline_loop_inside_an_open_call_stops_near_the_threshold(tmp_path):
    agent = _make_agent(tmp_path)
    chunks = [_OPEN] + ["\\\\n"] * 2000
    reply, consumed = _read(agent, chunks)
    assert len(consumed) < 700
    assert unfinished_call(reply, _NAMES) == "edit_file"
    agent._audit.notice.assert_called_once()
    assert agent._audit.notice.call_args.args[0] == "runaway_generation"


def test_single_escaped_and_raw_blanks_count_the_same(tmp_path):
    for unit in ("\\n", " ", "\n    "):
        agent = _make_agent(tmp_path)
        _, consumed = _read(agent, [_OPEN] + [unit] * 2000)
        assert len(consumed) < 1500, repr(unit)


def test_repeated_unit_inside_an_open_call_stops(tmp_path):
    agent = _make_agent(tmp_path)
    _, consumed = _read(agent, [_OPEN] + ["ab,"] * 9000)
    assert 20_000 <= 3 * len(consumed) < 20_600


def test_legitimate_long_call_with_blank_lines_is_read_to_the_end(tmp_path):
    agent = _make_agent(tmp_path)
    body = "def f():\\n    pass\\n" + "\\n" * 100 + "def g():\\n    return 1\\n"
    body += "".join(f"line_{i} = {i * 7}\\n" for i in range(400))
    full = _OPEN + body + '"}}</tool_call>'
    chunks = [full[i:i + 9] for i in range(0, len(full), 9)]
    _, consumed = _read(agent, chunks)
    assert len(consumed) == len(chunks)
    agent._audit.notice.assert_not_called()


def test_blank_run_outside_a_call_is_not_stopped(tmp_path):
    agent = _make_agent(tmp_path)
    chunks = ["Here is the answer.\n"] + ["\n"] * (_RUNAWAY_BLANK_CHARS * 2)
    _, consumed = _read(agent, chunks)
    assert len(consumed) == len(chunks)


def test_an_escape_split_across_chunks_is_still_counted():
    guard = _RunawayGuard(_NAMES)
    assert guard.feed(_OPEN) == ""
    hit = ""
    for _ in range(_RUNAWAY_BLANK_CHARS):
        guard.feed("\\")
        hit = guard.feed("n")
        if hit:
            break
    assert "blank characters" in hit


def test_text_between_blank_runs_resets_the_count():
    guard = _RunawayGuard(_NAMES)
    guard.feed(_OPEN)
    for _ in range(10):
        assert guard.feed("\n" * (_RUNAWAY_BLANK_CHARS - 50) + "x") == ""
