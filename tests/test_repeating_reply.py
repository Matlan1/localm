# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reply that only repeats itself ends by itself, and a right one never does."""

from __future__ import annotations

import base64
import json

import pytest

from localm.textnorm import RepeatWatch, first_round

START = "The person asks how long the trip takes. It leaves at 9:40 and arrives at 12:05.\n\n"
ROUND = ("Wait, let me try this once more: convert both times into minutes past midnight, "
         "so 12:05 is 725 and 9:40 is 580. The difference is 145 minutes, which is two hours and "
         "25 minutes. But is that right? I should check the first number again, because it may be wrong.\n\n")
WEEK = ("### Week of ________\n\n| Day | Meal | Notes |\n|---|---|---|\n"
        + "".join(f"| {d} | | |\n" for d in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"))
        + "\n**Goal this week:** ______________\n\n")
CARD = ('<div class="card">\n  <img src="photo.png" alt="A photo of the product">\n  <h3>Product name</h3>\n'
        "  <p>Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.</p>\n"
        '  <a href="#" class="button">Read more</a>\n</div>\n')


def ended_at(text: str, size: int = 4, **how) -> int:
    """The number of characters fed when the watch ends *text*, or -1."""
    watch = RepeatWatch(**how)
    for at in range(0, len(text), size):
        if watch.feed(text[at:at + size]):
            return at + size
    return -1


@pytest.mark.parametrize("size", [1, 4, 150, 700])
def test_thinking_ends_with_the_fifth_time(size):
    before = "<think>" + START
    fifth = len(before) + 5 * len(ROUND)
    at = ended_at(before + ROUND * 20, size)
    # Up to five characters earlier: the text before may end as the round does.
    assert fifth - 5 <= at < fifth + 200 + size


LONG_ROUND = "".join(f"Step {n}: I look at line {n * 7} of the file and compare it.\n" for n in range(70))


@pytest.mark.parametrize("unit", ["Let me check the file again.\n", "=", "0 0 0 1 ", LONG_ROUND])
def test_the_repeated_text_may_be_short_or_long(unit):
    need = max(1000, 5 * len(unit))
    at = ended_at("<think>" + START + unit * (need // len(unit) + 300))
    assert need <= at <= len("<think>" + START) + need + 204


def test_four_times_are_no_loop():
    assert len(ROUND) * 4 > 1000
    assert ended_at("<think>" + START + ROUND * 4 + "So it takes two hours and 25 minutes.</think>145 minutes.") == -1


@pytest.mark.parametrize("text", [
    pytest.param("Here is your planner:\n\n" + WEEK * 8, id="a planner with eight equal weeks"),
    pytest.param("<!DOCTYPE html>\n<html><body>\n" + CARD * 6 + "</body></html>", id="six equal cards"),
    pytest.param("<think>The person wants six cards.</think>\n" + CARD * 6, id="cards after thinking"),
    pytest.param("\n".join(["0," * 63 + "0"] * 80), id="80 rows of zeros"),
    pytest.param("<tool_call>" + json.dumps({"name": "write_file", "args": {
        "path": "zeros.b64", "content": base64.b64encode(bytes(4000)).decode()}}) + "</tool_call>",
        id="a file of zeros in a call"),
    pytest.param("<function=write_file><parameter=content>" + CARD * 6 + "</parameter></function>",
                 id="cards in a call without its wrapper"),
])
def test_a_right_answer_is_written_whole(text):
    assert ended_at(text) == -1


@pytest.mark.parametrize("unit", [ROUND, "0" * 64 + "\n", "A"])
def test_an_endless_answer_ends(unit):
    at = ended_at("Here it is:\n" + unit * (60_000 // len(unit)))
    assert 20_000 <= at <= 20_000 + len("Here it is:\n") + 204


@pytest.mark.parametrize("opening", ["[THINK]", "<|START_THINKING|>", "\u25c1think\u25b7"])
def test_thinking_in_other_marks_is_thinking(opening):
    assert 0 < ended_at(opening + START + ROUND * 40) < 5 * len(ROUND) + 500
    closed = opening.replace("[", "[/").replace("START", "END").replace("\u25c1", "\u25c1/")
    assert ended_at(opening + START + closed + ROUND * 40) == -1


def test_a_loop_in_the_answer_is_told_from_one_in_the_thinking():
    assert ended_at("<think>" + START + "</think>" + ROUND * 200) >= 20_000
    assert 0 < ended_at(ROUND * 20, thinking=True) <= 5 * len(ROUND) + 204
    assert ended_at(ROUND * 20, thinking=False) == -1


def test_a_call_inside_open_thinking_is_the_answer():
    text = "<think>I write the page.<tool_call>" + CARD * 6
    assert ended_at(text) > 0
    assert ended_at(text, exit_marker="<tool_call>") == -1


def test_a_reply_that_came_whole_is_not_cut_in_its_middle():
    whole = "<think>" + START + ROUND * 9 + "That is it.</think>Two hours and 25 minutes."
    assert ended_at(whole, len(whole)) == -1


def test_nothing_is_no_loop():
    watch = RepeatWatch()
    assert not any(watch.feed("") for _ in range(500))


def numbered(line: str, times: int, first: int = 1) -> str:
    return "".join(line.format(n=n) for n in range(first, first + times))


OPENINGS = ["{n}. ", "{n}) ", "- {n}. ", "  * {n}) ", "## {n}. ", "**{n}. ", "> {n}. ",
            "**{n}.** ", "- **{n})** ", "__{n}__. "]


@pytest.mark.parametrize("opening", OPENINGS)
@pytest.mark.parametrize("size", [1, 150])
def test_thinking_that_only_counts_its_rounds_ends(opening, size):
    line = opening + "Wait, I look at the word once more and count its letters from the start.\n"
    before = "<think>" + START
    at = ended_at(before + numbered(line, 60, first=7), size)
    assert 1000 <= at < len(before) + 1500


def test_an_answer_that_only_counts_its_rounds_ends_at_the_same_length():
    text = numbered("{n}. Check the file again and repair what is wrong in it.\n", 1500)
    at = ended_at("Here it is:\n" + text)
    plain = 20_000 + len(numbered("{n}", len(text[:at].splitlines())))
    assert plain - 400 <= at <= plain + 400


@pytest.mark.parametrize("text", [
    pytest.param(numbered("{n}. ______________________\n", 200), id="a form with 200 empty lines"),
    pytest.param("".join(f"{n}. Task {n * 7 % 101} for room {n % 13}\n" for n in range(1, 1500)), id="1500 tasks"),
    pytest.param(numbered("{n}\n", 5000), id="only numbers"),
    pytest.param(numbered("INSERT INTO t VALUES ({n}, 'user{n}');\n", 1000), id="rows of a table"),
    pytest.param(numbered("Step {n}: look at the word once more.\n", 1000), id="a number inside the line"),
])
def test_a_right_numbered_text_is_written_whole(text):
    assert ended_at(text) == -1


def test_first_round_leaves_different_numbered_lines_alone():
    text = "".join(f"{n}. Task {n * 7 % 101} for room {n % 13}\n" for n in range(1, 1500))
    assert first_round(text) == text


@pytest.mark.parametrize("line", ["{n}. The same line.\n", "- {n}) The same line, " + "and on " * 60 + "\n"])
def test_the_first_round_of_a_numbered_loop_keeps_its_number(line):
    text = START + numbered(line, 200, first=99_999_990)
    kept = first_round(text)
    assert text.startswith(kept)
    whole = len(START + line.format(n=99_999_990))
    assert whole - 5 <= len(kept) <= whole


@pytest.mark.parametrize("cut", ["", "1", "10", "10.", "10. ", "10. The", "- 10", "**10.**"])
def test_a_numbered_loop_that_was_cut_anywhere_has_its_first_round(cut):
    text = START + numbered("{n}. The same line once more, and nothing new in it.\n", 60) + cut
    whole = len(START + "1. The same line once more, and nothing new in it.\n")
    assert whole - 5 <= len(first_round(text)) <= whole


@pytest.mark.parametrize("size", [1, 7, 199, 450, 100_000])
def test_the_text_without_its_numbers_is_the_same_in_any_pieces(size):
    from localm.textnorm import _LINE_NUMBER, _Unnumbered
    text = (numbered("{n}. short\n", 30) + "  - 12) " + "long 7. line " * 60 + "\n"
            + numbered("**{n}. bold** 3. three\n\n", 40) + " " * 300 + "5. late\n17. last")
    seen, end = _Unnumbered(), ""
    for at in range(0, len(text), size):
        end = seen.feed(text[at:at + size])
    assert end == _LINE_NUMBER.sub(r"\1\2", text)[-20_000:]


@pytest.mark.parametrize("times", [5, 6.4, 40])
def test_first_round_keeps_what_stands_before_the_second(times):
    loop = ROUND * int(times) + ROUND[:int(len(ROUND) * (times % 1))]
    kept = first_round(START + loop)
    assert (START + loop).startswith(kept)
    # Up to five characters shorter: the text before may end as the round does.
    assert len(START + ROUND) - 5 <= len(kept) <= len(START + ROUND)


@pytest.mark.parametrize("text", ["", "short", START + ROUND * 4, "A table:\n" + "-" * 900, WEEK * 4])
def test_first_round_leaves_other_texts_alone(text):
    assert first_round(text) == text
