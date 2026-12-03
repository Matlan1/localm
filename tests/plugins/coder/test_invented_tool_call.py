# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply that opens with a call of a tool that does not exist is answered as a
call: the model is told the tool does not exist and which tools do, its next
turn is held to a tool call, and the call never stays in the feed as answer
text. The replies are a Llama 3.3 8B model's first replies to "write a 2 player
tic tac toe game with gui, players can either be cpu or user controlled"."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder.agent.context import _InventedCallStop
from localm.plugins.coder.parser import invented_opening, parse_tool_calls
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import _agent

TASK = "write a 2 player tic tac toe game with gui, players can either be cpu or user controlled"
LLAMA = (tf.TOOL_FORMAT_LLAMA3_JSON, "Llama3.3-8B-Instruct-Thinking-Heretic.i1-Q6_K")
NAMES = {"write_file", "read_file", "edit_file", "run_shell"}

# Run 2: the call alone.
ALONE = '{"name": "write_tic_tac_toe_game", "parameters": {"gui_type": "tkinter", "add_cpc": true}}'
# Run 1: the call, then a comment, prose and code (trimmed).
WITH_TEXT = (
    '{"name": "write_tic_tac_toe_game", "parameters": {"gui": "true", "players": '
    '"[\\"user\\", \\"cpu\\"]", "cpu_type": "[\\"random\\", \\"minimax\\"]", '
    '"game_mode": "2player"}} # Initial game specification\n\n'
    "# The game's architecture\n\n```\n+-----------+\n| GAME LOGIC |\n+-----------+\n```\n\n"
    "# Implementation\n\n### Game Logic\n\n```python\n\"\"\"\nTic Tac Toe Game Logic\n\"\"\"\n\n"
    "import random\n\nGAME_BOARD_SIZE = 3\n```\n")
NATIVE = ("<function=write_tic_tac_toe_game>\n<parameter=gui>\ntkinter\n</parameter>\n"
          "</function>")
WRITE = '{"name": "write_file", "parameters": {"path": "ttt.py", "content": "print(1)\\n"}}'


def _run(agent, replies):
    """Run TASK; returns (final text, the forced flag each call saw, events)."""
    queue = iter(replies)
    forced: list[bool] = []
    events: list[tuple[str, dict]] = []
    agent.on_event = lambda event: events.append((event["type"], event))

    def _call(*_a, **_k):
        forced.append(bool(agent._force_tool_grammar))
        agent._reply_finish = "stop"
        return next(queue, "Done: ttt.py is written.")

    with patch.object(agent, "_call_llm", side_effect=_call), \
         patch.object(type(agent), "can_force_tool_calls", lambda self: True):
        result = agent.run_task(TASK)
    return result, forced, events


def _users(agent) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user"]


@pytest.mark.parametrize("reply", [ALONE, WITH_TEXT], ids=["run2-alone", "run1-text-after"])
def test_an_invented_call_on_llama3_is_answered_as_an_unknown_tool(tmp_path, reply):
    agent = _agent(tmp_path, *LLAMA, max_turns=6)
    result, forced, events = _run(agent, [reply, WRITE])
    users = _users(agent)
    told = [u for u in users if "Unknown tool 'write_tic_tac_toe_game'" in u]
    assert told, users
    assert "write_file" in told[0] and "read_file" in told[0]
    assert "no tool has that name, so nothing ran" in told[0]
    assert not [u for u in users if "could not parse" in u]
    # The next turn was held to a tool call, and the model then wrote the file.
    assert forced[:2] == [False, True]
    assert (tmp_path / "ttt.py").read_text() == "print(1)\n"
    assert "write_tic_tac_toe_game" not in result
    # The feed's fix-up replaced the streamed call with the text around it.
    fixed = [d["text"] for k, d in events if k == "assistant_text"]
    assert fixed and "write_tic_tac_toe_game" not in fixed[0]


def test_on_a_question_the_next_turn_stays_free_for_a_plain_answer(tmp_path):
    agent = _agent(tmp_path, *LLAMA, max_turns=6)
    queue = iter(['{"name": "explain_grids", "parameters": {}}',
                  "A grid lays widgets out in rows and columns."])
    forced: list[bool] = []

    def _call(*_a, **_k):
        forced.append(bool(agent._force_tool_grammar))
        agent._reply_finish = "stop"
        return next(queue)

    with patch.object(agent, "_call_llm", side_effect=_call), \
         patch.object(type(agent), "can_force_tool_calls", lambda self: True):
        result = agent.run_task("what is a tkinter grid?")
    assert forced == [False, False]
    assert [u for u in _users(agent) if "If you did NOT mean to call a tool" in u]
    assert "A grid lays widgets out in rows and columns." in result


def test_a_bare_native_call_of_an_invented_tool_is_answered_too(tmp_path):
    agent = _agent(tmp_path, tf.TOOL_FORMAT_QWEN3_CODER_XML, "Qwen3-Coder-30B-A3B-Instruct-Q6_K",
                   max_turns=6)
    _result, _forced, _events = _run(agent, [NATIVE, "Nothing more to do."])
    assert [u for u in _users(agent) if "Unknown tool 'write_tic_tac_toe_game'" in u]


@pytest.mark.parametrize("text", [
    '{"name": "my-game", "version": "1.0.0", "scripts": {"start": "node ."}}',
    'Call it like this:\n{"name": "write_tic_tac_toe_game", "parameters": {}}',
    '```json\n{"name": "write_tic_tac_toe_game", "parameters": {}}\n```',
    '{"name": "", "parameters": {}}',
])
def test_json_that_is_not_an_opening_call_is_not_read_as_one(text):
    assert invented_opening(text, NAMES) is None
    assert not [c for c in parse_tool_calls(text, NAMES, llama3=True) if c.invented]


@pytest.mark.parametrize("text", [ALONE, WITH_TEXT, "<think>plan</think>\n" + ALONE,
                                  "<|python_tag|>" + ALONE, NATIVE])
def test_the_opening_call_is_read_in_every_session(text):
    for llama3 in (False, True):
        calls = parse_tool_calls(text, NAMES, llama3=llama3)
        assert [(c.name, c.invented, c.lenient) for c in calls] == [
            ("write_tic_tac_toe_game", True, False)]


def test_a_call_of_a_real_tool_is_unchanged():
    calls = parse_tool_calls(WRITE, NAMES, llama3=True)
    assert [(c.name, c.invented, c.lenient) for c in calls] == [("write_file", False, False)]


def test_the_stream_stops_right_after_the_invented_call():
    stop = _InventedCallStop(NAMES)
    cut = WITH_TEXT.index("} #") + 1
    pieces = [WITH_TEXT[i:i + 7] for i in range(0, len(WITH_TEXT), 7)]
    seen = ""
    for piece in pieces:
        seen += piece
        name = stop.feed(piece)
        if name:
            break
    assert name == "write_tic_tac_toe_game"
    assert cut <= len(seen) < cut + 7


@pytest.mark.parametrize("text", [WRITE + "\nmore", "Here is the plan.\n" + ALONE,
                                  '{"name": "my-game", "version": "1"} and more'])
def test_the_stream_runs_on_for_any_other_opening(text):
    stop = _InventedCallStop(NAMES)
    assert not any(stop.feed(text[i:i + 5]) for i in range(0, len(text), 5))


def test_a_llama3_stream_is_closed_after_the_invented_call(tmp_path):
    agent = _agent(tmp_path, *LLAMA)
    taken: list[str] = []

    def _gen():
        for i in range(0, len(WITH_TEXT), 9):
            taken.append(WITH_TEXT[i:i + 9])
            yield WITH_TEXT[i:i + 9]

    agent.backend.chat_stream.return_value = _gen()
    agent.backend.last_usage = {}
    shown: list[str] = []
    reply = agent._stream_and_record([{"role": "user", "content": TASK}],
                                     on_token=shown.append, on_reasoning=lambda p: None)
    end = WITH_TEXT.index("} #") + 1
    assert end <= len(reply) < end + 9
    assert len("".join(taken)) < len(WITH_TEXT)
