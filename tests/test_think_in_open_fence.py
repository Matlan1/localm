# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model that opens a code fence it never closes and writes its reasoning
there (Mistral-Nemo did, twice in one reply): the ``<think>`` block in that
fence is reasoning, never content. A ``<think>`` in a fence a later line of
backticks closes is code that mentions the tag, and stays content. The stream
splits it the same as the whole text, however the text is cut."""

from __future__ import annotations

import random

import pytest

from localm.textnorm import ThinkSplitter, split_think, strip_think

_THOUGHT = (
    "<think>Let me create the file using edit_file. This method will replace "
    "the entire content of the file with the new code.\n\nI'll use:\n"
    '- Path: "hello.py"\n- Old content: ""\n- New content: The Python code\n</think>')
_AFTER = " # Creating hello.py\n\nI'll create this file using a different method:\n\n```python\n"
# The reply as the model wrote it (raw output of the run, the edit_file call
# cut short as it was).
MISTRAL = (
    "# Writing the File\n\nLet me try a different method. I'll use `edit_file` to "
    "create the new file and then check its content.\n\n```python\n"
    + _THOUGHT + _AFTER + _THOUGHT + _AFTER
    + '<tool_call>{\n  "name": "edit_file",\n  "args": {\n    "path": "hello.py",\n'
    '    "old": "",\n    "new": "def greet(name: str) -> str:\\n    return name\\n"\n'
    "  }\n}</tool_call>")

CLOSED = [
    "Example:\n\n```\n<think>x</think>\n```\n\nDone.",
    "```python\n<think>a</think>\n```",
    "Tags:\n````md\n<think>r</think>\n```\nstill code\n````\nend",
    "```\r\n<think>x</think>\r\n```\r\nDone.",
]


def _streamed(text: str, cuts: list[int]) -> tuple[str, str]:
    splitter = ThinkSplitter()
    content, reasoning = [], []
    for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True):
        c, r = splitter.feed(text[a:b])
        content.append(c)
        reasoning.append(r)
    c, r = splitter.flush()
    return "".join(content) + c, "".join(reasoning) + r


class TestAFenceNeverClosed:
    def test_its_reasoning_is_reasoning(self):
        content, reasoning = split_think(MISTRAL)
        assert "<think>" not in content and "</think>" not in content
        assert "Let me create the file" not in content
        assert reasoning.count("Let me create the file using edit_file.") == 2
        assert content.count(" # Creating hello.py") == 2
        assert content.endswith("</tool_call>")
        assert "<think>" not in strip_think(MISTRAL)

    @pytest.mark.parametrize("text", CLOSED)
    def test_a_closed_fence_keeps_the_tag_as_code(self, text):
        assert split_think(text) == (text, "")

    def test_an_info_string_closes_no_fence(self):
        content, reasoning = split_think("```py\n<think>a</think>\n```python\nb")
        assert (content, reasoning) == ("```py\n\n```python\nb", "a")


class TestTheStream:
    @pytest.mark.parametrize("text", [MISTRAL, *CLOSED])
    def test_every_cut_splits_it_as_the_whole_text(self, text):
        want = split_think(text)
        assert _streamed(text, []) == want
        rng = random.Random(5)
        for _ in range(300):
            cuts = sorted(rng.sample(range(1, len(text)), min(len(text) - 1, rng.randint(1, 24))))
            assert _streamed(text, cuts) == want, cuts

    def test_nothing_after_a_tag_in_an_open_fence_is_shown_before_it_is_settled(self):
        splitter = ThinkSplitter()
        content, reasoning = splitter.feed("Code:\n```python\n<think>plan</think>\nx = 1\n")
        assert (content, reasoning) == ("Code:\n```python\n", "")
        content, reasoning = splitter.feed("```\nDone.")
        assert (content, reasoning) == ("<think>plan</think>\nx = 1\n```\nDone.", "")

    def test_a_held_tag_is_reasoning_when_the_stream_ends_with_the_fence_open(self):
        splitter = ThinkSplitter()
        assert splitter.feed("```python\n<think>plan</think>\nx = 1\n") == ("```python\n", "")
        assert splitter.flush() == ("\nx = 1\n", "plan")


class TestOneRuleForEveryReader:
    def test_an_info_string_run_closes_no_fence_for_the_code_state_either(self):
        text = "```\n<think>a</think>\n```python\n<think>b</think>\n```\n"
        assert split_think(text) == (text, "")
        assert _streamed(text, []) == (text, "")

    def test_a_tag_in_a_span_reads_the_same_whole_and_streamed(self):
        text = "`a\n<think>\n<think>x"
        assert split_think(text) == _streamed(text, []) == (text, "")

    def test_a_kimi_call_after_a_closed_fence_with_a_tag_is_read(self):
        from localm.textnorm import scrub_text
        call = ('<|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:0'
                '<|tool_call_argument_begin|>{"path": "a"}<|tool_call_end|>'
                '<|tool_calls_section_end|>')
        out = scrub_text("```\n<think>x</think>\n```" + call)
        assert out.endswith('<tool_call>\n{"name": "read_file", "arguments": {"path": "a"}}\n'
                            '</tool_call>')

    def test_the_close_of_an_open_fence_is_looked_for_once(self, monkeypatch):
        from localm import textnorm
        calls = []
        real = textnorm._fence_close

        def counted(text, start, fence):
            calls.append(start)
            return real(text, start, fence)

        monkeypatch.setattr(textnorm, "_fence_close", counted)
        never = "```\n" + "<think>x</think>" * 200
        closed = "```\n" + "<think>x</think>" * 200 + "\n```\n"
        for text in (never, closed):
            calls.clear()
            split_think(text)
            assert len(calls) == 1, text[-10:]
            calls.clear()
            _streamed(text, list(range(4, len(text), 4)))
            assert len(calls) <= len(text) // 4 + 2
            calls.clear()
            _streamed(text, [])
            assert len(calls) <= 2
