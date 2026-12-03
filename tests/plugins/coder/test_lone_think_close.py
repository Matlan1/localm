# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model that ends its reasoning with a ``</think>`` it never opened (its
template opens the reasoning for it, or it left out its own opening marker, as
Gemma 4 finetunes do with ``<channel|>``): the text before the close is
reasoning. It never reaches the history the model reads back, the run's answer
or the terminal as answer text; a close inside a call or in code is text."""

from __future__ import annotations

import random
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from localm.textnorm import LoneThinkClose, lone_think_end

REASONING = "The user wants a winner check. I will patch the file.\n"
REPLY = REASONING + "</think>\nI added check_winner()."


#  The rule

class TestTheRule:
    @pytest.mark.parametrize("text,answer", [
        (REPLY, "\nI added check_winner()."),
        ("No reasoning here.", "No reasoning here."),
        ("R1\n</think>\nA1\n  </think>\nA2", "\nA2"),
        ("End a block with </think> on its own line.",
         "End a block with </think> on its own line."),
        ("</think>Answer", "Answer"),
        ("<think>r</think>A", "<think>r</think>A"),
        ("Use `</think>` to end it.", "Use `</think>` to end it."),
        ("```\n</think>\n```\nA", "```\n</think>\n```\nA"),
        ("", ""),
    ])
    def test_the_answer_starts_after_the_last_lone_close(self, text, answer):
        assert text[lone_think_end(text):] == answer

    def test_the_parts_do_not_depend_on_how_the_text_is_cut(self):
        text = "a `x` R\n</think>\nb ```\n</think>\n```\n</think>\nd </think> e\n</thi"

        def lone_at(parts) -> list[int]:
            out, pos = [], 0
            for part, lone in parts:
                if lone:
                    out.append(pos)
                pos += len(part)
            return out

        whole = LoneThinkClose()
        want = whole.feed(text) + whole.flush()
        tags = [m.start() for m in re.finditer("</think>", text)]
        assert lone_at(want) == [tags[0], tags[2]]
        rng = random.Random(7)
        for _ in range(300):
            cuts = sorted(rng.sample(range(1, len(text)), rng.randint(1, 12)))
            finder = LoneThinkClose()
            got = []
            for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True):
                got += finder.feed(text[a:b])
            got += finder.flush()
            assert "".join(p for p, _ in got) == text
            assert lone_at(got) == lone_at(want), cuts


#  The coder

def _agent(tmp_path: Path, on_event=None):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "gemma4e4b"
    backend.native_tools = False
    backend.supports_grammar = False
    backend.last_usage = {}
    backend.last_reasoning = ""
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path, on_event=on_event)
    agent._audit = MagicMock()
    return agent


def _stream(agent, pieces):
    def chat_stream(messages, on_reasoning=None, **kw):
        yield from pieces
    agent.backend.chat_stream.side_effect = chat_stream


def _assistant(agent) -> list[str]:
    return [m["content"] for m in agent._messages if m["role"] == "assistant"]


class TestTheCoder:
    def test_the_history_keeps_only_the_answer(self, tmp_path):
        agent = _agent(tmp_path, on_event=lambda e: None)
        _stream(agent, [REASONING[:20], REASONING[20:], "</", "think", ">\n",
                        "I added check_winner()."])
        reply = agent._call_llm([{"role": "user", "content": "go"}], interactive=False)
        assert reply == REPLY
        agent._add_assistant(reply)
        assert _assistant(agent) == ["I added check_winner()."]

    def test_the_gui_gets_the_close_to_place_the_reasoning(self, tmp_path):
        events = []
        agent = _agent(tmp_path, on_event=events.append)
        _stream(agent, [REASONING, "</think>", "\nDone."])
        agent._call_llm([{"role": "user", "content": "go"}], interactive=False)
        shown = "".join(e["text"] for e in events if e["type"] == "token")
        assert shown == REASONING + "</think>\nDone."

    def test_the_terminal_never_prints_the_close_and_marks_the_reasoning(self, tmp_path):
        agent = _agent(tmp_path)
        _stream(agent, [REASONING, "</", "think>", "\nDone."])
        with patch("localm.plugins.coder.agent.context.print_reasoning_token") as reason, \
             patch("localm.plugins.coder.agent.context.print_streaming_token") as token:
            reply = agent._call_llm([{"role": "user", "content": "go"}], interactive=True)
        assert reply == REASONING + "</think>\nDone."
        printed = "".join(c.args[0] for c in token.call_args_list)
        assert "</think>" not in printed and "Done." in printed
        assert any("reasoning" in c.args[0] for c in reason.call_args_list)

    def test_a_silent_reply_keeps_only_the_answer_too(self, tmp_path):
        agent = _agent(tmp_path)
        agent.backend.chat.return_value = REPLY
        reply = agent._call_llm([{"role": "user", "content": "go"}], interactive=False)
        agent._add_assistant(reply)
        assert _assistant(agent) == ["I added check_winner()."]

    def test_a_close_inside_a_call_is_text_of_the_call(self, tmp_path):
        agent = _agent(tmp_path, on_event=lambda e: None)
        call = ('<tool_call>\n{"name": "write_file", "args": {"path": "a.py", '
                '"content": "x = \\"</think>\\"\\n"}}\n</tool_call>')
        _stream(agent, ["Writing it.\n", call])
        reply = agent._call_llm([{"role": "user", "content": "go"}], interactive=False)
        agent._add_assistant(reply)
        assert _assistant(agent) == ["Writing it.\n" + call]

    def test_a_close_in_code_is_text(self, tmp_path):
        agent = _agent(tmp_path, on_event=lambda e: None)
        text = "The tag `</think>` ends a block."
        _stream(agent, [text])
        agent._add_assistant(agent._call_llm([{"role": "user", "content": "go"}],
                                             interactive=False))
        assert _assistant(agent) == [text]

    def test_a_whole_run_answers_without_the_reasoning(self, tmp_path):
        agent = _agent(tmp_path, on_event=lambda e: None)
        _stream(agent, ["The user greets me.\n</think>\nHello!"])
        answer = agent.run_task("Say hello.")
        assert answer.startswith("Hello!")
        assert "</think>" not in answer and "greets" not in answer
        assert _assistant(agent) == ["Hello!"]

    def test_a_notice_in_front_of_the_answer_leaves_the_reasoning_out(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        agent = _agent(tmp_path, on_event=lambda e: None)
        agent.max_turns = 4
        _stream(agent, ["I should add it to a.py.\n</think>\n"
                        "I added check_winner() to a.py."])
        answer = agent.run_task("Add check_winner() to a.py.")
        said = _assistant(agent)
        assert any(s.startswith("[tool use not achieved") for s in said)
        for text in [answer, *said]:
            assert "</think>" not in text and "I should add" not in text

    @pytest.mark.parametrize("progress", [False, True])
    def test_a_one_shot_run_prints_only_the_answer(self, tmp_path, progress):
        agent = _agent(tmp_path)
        agent.report_progress = progress
        agent.progress_sink = lambda line: None
        agent.backend.chat.return_value = "I should greet.\n</think>\nHello!"
        _stream(agent, ["I should greet.\n</think>\nHello!"])
        with patch("localm.plugins.coder.agent.loop.print_assistant_response") as printed:
            agent.run_task("Say hello.")
        shown = [c.args[0] for c in printed.call_args_list]
        assert shown and shown[0].startswith("Hello!")
        assert not any("</think>" in s or "I should greet" in s for s in shown)

    def test_the_summary_of_a_run_out_of_turns_leaves_the_reasoning_out(self, tmp_path):
        (tmp_path / "a.py").write_text("x = 1\n")
        agent = _agent(tmp_path)
        agent.max_turns = 1
        call = ('<tool_call>\n{"name": "read_file", "args": {"path": "a.py"}}\n'
                '</tool_call>')
        agent.backend.chat.side_effect = [
            "Reading.\n" + call,
            "I should sum up.\n</think>\nI read a.py and changed nothing."]
        with patch("localm.plugins.coder.agent.loop.print_assistant_response") as printed:
            answer = agent.run_task("Look at a.py.")
        shown = [c.args[0] for c in printed.call_args_list]
        assert shown and shown[0].startswith("I read a.py")
        for text in [answer, *shown]:
            assert "</think>" not in text and "I should sum up" not in text
