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
