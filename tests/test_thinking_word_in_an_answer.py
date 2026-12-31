# SPDX-License-Identifier: AGPL-3.0-or-later
"""An answer that names ``<think>`` or ``<thinking>`` within a line keeps the word and
all that follows it; a model that really thinks in the middle of its answer still has
its thinking taken out. The stream gives the same as the whole text."""

from __future__ import annotations

import random

import pytest

from localm.textnorm import ThinkSplitter, scrub_stream, scrub_text, split_think


def _pieces(text: str, cuts) -> list[str]:
    ends = [*cuts, len(text)]
    return [text[a:b] for a, b in zip([0, *ends], ends, strict=False)]


def _streamed(text: str, cuts) -> tuple[str, str]:
    splitter = ThinkSplitter()
    parts = [splitter.feed(piece) for piece in scrub_stream(iter(_pieces(text, cuts)))] + [splitter.flush()]
    return "".join(c for c, _ in parts), "".join(r for _, r in parts)


@pytest.mark.parametrize("text", [
    "Keep this.\n# the <thinking> and <b> tags stay\nLast line.",
    "The <think> and </think> tags wrap reasoning.\nMore.",
    'text.split("<think>")[0] takes the part before it.',
    "It opens with (<think>), then goes on.",
    "The tag is *<think>*: a mark.",
    "Write <think>.",
    "In `<thinking>` and `</thinking>` the word stays.",
    "- a <reflection>, a <thought> and a <reasoning> tag",
    "Use <thinking>     here, a <thought> \u2014 and <reasoning>\u3001 too.",
])
def test_a_line_that_names_the_tag_keeps_it(text):
    assert split_think(scrub_text(text)) == (text, "")
    assert _streamed(text, range(len(text))) == (text, "")
    assert all(_streamed(text, [k]) == (text, "") for k in range(len(text)))


@pytest.mark.parametrize("text, answer, thought", [
    ("Text. <think>\nplan\n</think>\nAnswer.", "Text. \nAnswer.", "\nplan\n"),
    ("Text. <thinking> \nplan\n</thinking>\nAnswer.", "Text. \nAnswer.", " \nplan\n"),
    ("intro <think>mid</think> outro", "intro  outro", "mid"),
    ("intro <reasoning>über</reasoning> outro", "intro  outro", "über"),
    ("Text.<think> plan</think> done", "Text. done", " plan"),
    ("<think> plan", "", " plan"),
    ("Text.\n  <think> plan", "Text.\n  ", " plan"),
    ("Text <think>", "Text ", ""),
    ("Text <think>" + " " * 70 + "a", "Text ", " " * 70 + "a"),
    ("(<think>a" + " " * 70 + "b", "(", "a" + " " * 70 + "b"),
    ("<think>a</think>One <think> mention", "One <think> mention", "a"),
])
def test_thinking_in_an_answer_is_still_taken_out(text, answer, thought):
    assert split_think(scrub_text(text)) == (answer, thought)
    assert all(_streamed(text, [k]) == (answer, thought) for k in range(len(text)))


def test_the_stream_gives_the_same_as_the_whole_text():
    rnd = random.Random(3)
    words = ["<think>", "</think>", "<thinking>", "</thinking>", " ", " " * 63, "\n", "<|start|>", "<|message|>", "a", "`", "```", '"', "(", ".", "[", "<b>",
             "<|channel>thought\n", "<channel|>"]
    for _ in range(4000):
        text = "".join(rnd.choice(words) for _ in range(rnd.randint(1, 10)))
        cuts = sorted(rnd.sample(range(len(text) + 1), min(3, len(text))))
        scrubbed = scrub_text(text)
        assert scrub_text(scrubbed) == scrubbed, text
        assert "".join(scrub_stream(iter(_pieces(text, cuts)))) == scrubbed, (text, cuts)
        splitter = ThinkSplitter()
        parts = [splitter.feed(piece) for piece in _pieces(scrubbed, [c for c in cuts if c <= len(scrubbed)])]
        parts.append(splitter.flush())
        assert ("".join(c for c, _ in parts), "".join(r for _, r in parts)) == split_think(scrubbed), (text, cuts)


@pytest.mark.parametrize("tokens, answer", [
    (["<th", "inking>", " plan", "</th", "inking>", " The", " answer"], [b" The", b" answer"]),
    (["Use", " <thinking>", " tags", "."], [b"Use", b" <thinking>", b" tags", b"."]),
])
def test_the_probabilities_are_those_of_the_answers_words(tokens, answer):
    from localm.inference.logprobs import LogprobAligner
    text = scrub_text("".join(tokens))
    aligner = LogprobAligner()
    aligner.add([(token.encode(), -0.5, ()) for token in tokens])
    aligner.finish()
    aligner.received(text)
    start = text.rfind("</think>") + len("</think>") if "</think>" in text else 0
    assert [entry["bytes"] for entry in aligner.take([(start, len(text))])] == answer
