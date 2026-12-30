# SPDX-License-Identifier: AGPL-3.0-or-later
"""The line numbers of reads go before anything the model has read does: with them a conversation keeps every answer that it
would keep without them, and only the numbers go, never a word of a file."""

from __future__ import annotations

import pytest

from localm.plugins.coder.agent.context import _DROPPED_OUTPUT_MARK
from localm.plugins.coder.line_numbers import NO_NUMBERS, NUMBERED, without_numbers
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import tool_read_file
from tests.plugins.coder.test_compaction_policy import _agent, _Backend, home, proj  # noqa: F401

_GONE = "[LocaLM took the line numbers out of this to save room. grep and outline_file give them.]"


def _answer(cwd, name, **part):
    return f'<tool_result name="read_file" status="ok">\n{tool_read_file(cwd, name, **part).output}\n</tool_result>'


def _text(message):
    return message.split("<content>\n", 1)[1].split(f"\n</content>\n{_GONE}")[0]


@pytest.mark.parametrize("text, part", [
    ("a\n\nb\n", {}), ("a\nb", {}), ("one\n", {}), ("1\tAnna\n2\tBen\n", {}), ("x\n5\tx\n3\ty\n", {}), ("a\n7: b\n    9: c\n", {}),
    ("</lines>\n<content>\n1\tz\n</content>\n", {}), ("a\x0cb\nc\n", {}), ("a\nb\n9\tc\nd\n", {"offset": 3}), ("1\tAnna" + NUMBERED + "\n2\tBen\n", {})],
    ids=["empty line", "no line end", "one line", "own numbers", "own numbers in no order", "other signs", "tags", "form feed", "from the middle", "our own sentence"])
def test_only_the_numbers_go_and_no_line_moves(tmp_path, text, part):
    (tmp_path / "f.txt").write_text(text, encoding="utf-8", newline="\n")
    shown = _answer(tmp_path, "f.txt", **part)
    bare = without_numbers(shown)
    assert _text(bare) == "\n".join(text.split("\n")[part.get("offset", 1) - 1:])
    assert without_numbers(bare) == bare and shown.count("\n") == bare.count("\n")


def test_a_cut_read_loses_the_numbers_on_both_sides_and_keeps_those_of_the_file(tmp_path):
    lines = [f"{n}\tid {n} ".ljust(40, "q") for n in range(1, 3001)]
    (tmp_path / "f.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    begin, end = _text(without_numbers(_answer(tmp_path, "f.txt"))).split("\n\n... [")
    assert begin.split("\n")[:-1] == lines[:begin.count("\n")]
    end = end.split("] ...\n\n")[1].split("\n[file truncated")[0].split("\n")[:-1]
    assert len(end) > 20 and end == lines[-len(end):]


@pytest.mark.parametrize("line", ["text {n}", "{own}\tname{n}", "{n}\t" + "9999\tq" * 80], ids=["plain", "own numbers", "long lines with numbers in them"])
def test_a_read_cut_a_second_time_loses_all_our_numbers_and_none_of_the_file(proj, home, line):  # noqa: F811
    count = 7200 // len(line.format(n=100, own=100000) + "100 \n")
    text = [line.format(n=n, own=100000 + n) for n in range(1, count + 1)]
    (proj / "f.txt").write_text("\n".join(text) + "\n", encoding="utf-8", newline="\n")
    agent, shown = _agent(proj, _Backend(16384)), _answer(proj, "f.txt")
    assert "[file truncated" not in shown and len(shown) > agent._COMPRESS_MIN_CHARS
    for room in range(1000, 2000, 3):
        agent._result_room = lambda needed, room=room: room
        [short] = agent._compress_results([shown])
        if short == shown:
            continue
        begin, end = _text(without_numbers(short)).split("\n[... ")
        begin, end = begin.split("\n"), end.split("middle ...]\n")[1].split("\n")[:-1]
        assert begin[:-1] == text[:len(begin) - 1] and text[len(begin) - 1].startswith(begin[-1]), room
        assert end[1:] == text[-len(end) + 1:] and text[-len(end)].endswith(end[0]), room


def test_the_two_ends_of_a_shortened_answer_never_overlap(proj, home):  # noqa: F811
    from localm.inference.compact import token_meter
    agent = _agent(proj, _Backend(16384))
    for length in range(6400, 6500):
        block = "a" * (length * 3 // 4 - 8) + "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n" + "b" * (length // 4 - 8)
        agent._result_room = lambda needed, block=block: token_meter()(block) - 1
        [short] = agent._compress_results([block])
        assert short == block or int(short.split("[... ")[1].split(" chars")[0]) > 0, length


def test_a_refusal_of_the_server_makes_more_room_than_the_numbers(proj, home):  # noqa: F811
    agent = _conversation(proj, 26000, True)
    assert agent._compact_after_overflow()
    assert len(_kept(agent)) < 9 and not any(NUMBERED in m["content"] for m in agent._messages)


def test_the_beginning_of_a_cut_read_never_ends_inside_a_number(tmp_path):
    from localm.plugins.coder.tools.files import _shown_text
    text = "".join(f"v{n} = {n}\n" for n in range(1, 900))
    for budget in range(3000, 3060):
        begin = _shown_text(text, 1, 899, budget)[0].split("\n\n... [")[0]
        assert all("\t" in line for line in begin.rstrip("\n").split("\n")), budget


def test_the_end_of_one_very_long_line_keeps_a_number_it_begins_with(tmp_path):
    begins = []
    for pad in range(3):
        (tmp_path / "f.txt").write_text("a\n" + "7\tx" * 9000 + "p" * pad, encoding="utf-8", newline="\n")
        shown = _answer(tmp_path, "f.txt").split("] ...\n\n")[1]
        assert without_numbers(_answer(tmp_path, "f.txt")).split("] ...\n\n")[1].split("\n")[0] == shown.split("\n")[0]
        begins.append(shown[:2])
    assert "7\t" in begins


def test_reads_beside_other_answers_and_a_text_without_a_read(tmp_path):
    (tmp_path / "f.txt").write_text("a\nb\n", encoding="utf-8")
    read = _answer(tmp_path, "f.txt")
    bare = without_numbers(f"  12: x\n{read}\n\n{read}\n\n  13: y")
    assert bare.startswith("  12: x\n") and bare.endswith("\n\n  13: y") and bare.count(_GONE) == 2 and NUMBERED not in bare
    assert without_numbers("1\ta\n2\tb\n") == "1\ta\n2\tb\n"


def _conversation(proj, window, numbers, files=9):  # noqa: F811
    agent = _agent(proj, _Backend(window))
    for i in range(files):
        (proj / f"m{i}.py").write_text("".join(f"def f{n}(a, b):  # {i}\n    return a + b * {n}\n" for n in range(50)), encoding="utf-8")
        answer = _answer(proj, f"m{i}.py")
        agent._messages.append({"role": "assistant", "content": f'<tool_call>\n{{"name": "read_file", "args": {{"path": "m{i}.py"}}}}\n</tool_call>'})
        agent._messages.append({"role": "user", "content": answer if numbers else without_numbers(answer, say=False)})
    return agent


def _kept(agent):
    return [i for i, m in enumerate(agent._messages) if "return a + b" in m["content"] and _DROPPED_OUTPUT_MARK not in m["content"]]


def test_no_answer_goes_earlier_than_without_the_numbers(proj, home):  # noqa: F811
    size = [_conversation(proj, 10 ** 6, numbers)._prompt_tokens_now() for numbers in (False, True)]
    seen = set()
    for window in range(int(size[0] * 1.1), int(size[1] * 1.4), 60):
        without, with_them = (_conversation(proj, window, numbers) for numbers in (False, True))
        for agent in (without, with_them):
            agent._maybe_compact(interactive=False)
        assert _kept(with_them) == _kept(without), window
        seen.add((len(_kept(with_them)), sum(NUMBERED in m["content"] for m in with_them._messages)))
    assert {kept for kept, _ in seen} == {1, 9} and (9, 9) in seen and (9, 0) in seen
    assert any(0 < numbered < 9 for _, numbered in seen), "the newest reads keep their numbers while that is enough"


def test_nor_when_the_server_made_room_itself(proj, home):  # noqa: F811
    dropped = set()
    for window in range(16000, 26000, 1000):
        kept = []
        for numbers in (False, True):
            agent = _conversation(proj, window, numbers)
            agent._server_compacted = True
            agent._maybe_compact(interactive=False)
            kept.append(_kept(agent))
        assert set(kept[0]) <= set(kept[1]), window
        dropped.add(len(kept[0]))
    assert len(dropped) > 1


def test_a_long_file_read_again_after_its_numbers_went_is_not_sent_twice(proj, home):  # noqa: F811
    (proj / "long.py").write_text("".join(f"value_{n} = {n}  # a line of a long file\n" for n in range(180)), encoding="utf-8")
    agent = _agent(proj, _Backend(10 ** 6))
    answers = []
    for _ in range(2):
        call = ToolCall(name="read_file", args={"path": "long.py"}, raw="", start=0, end=0)
        answers += agent._execute_tools([call], interactive=False)
        agent._messages.append({"role": "user", "content": answers[-1]})
        agent._take_numbers_out(high=1, window=10 ** 6)
    assert "value_90 = 90" in answers[0] and "is unchanged since you read it" in answers[1] and "value_90 = 90" not in answers[1]


def _read(agent, name, **part):
    call = ToolCall(name="read_file", args={"path": name, **part}, raw="", start=0, end=0)
    return agent._execute_tools([call], interactive=False)[0]


def test_files_read_after_the_numbers_went_are_shown_as_they_are(proj, home):  # noqa: F811
    agent = _conversation(proj, 10 ** 6, True, files=2)
    (proj / "own.txt").write_text("1\tAnna\n2\tBen\n3\tCy\n", encoding="utf-8", newline="\n")
    assert "<content>\n1\t1\tAnna\n2\t2\tBen\n" in _read(agent, "own.txt") and not agent._numbers_out
    agent._take_numbers_out(high=1, window=10 ** 6)
    whole, part = _read(agent, "own.txt"), _read(agent, "own.txt", offset=2, limit=1)
    assert "<content>\n1\tAnna\n2\tBen\n3\tCy\n\n</content>" in whole and "<content>\n2\tBen\n\n</content>" in part
    assert "[LocaLM " not in whole + part and NO_NUMBERS in part and NO_NUMBERS not in whole


def test_a_read_without_numbers_shows_as_much_of_a_file_as_its_room_holds(tmp_path, monkeypatch):
    lines = [f"    total_{n} = item_{n} + tax" for n in range(1, 241)]
    text = "\n".join(lines) + "\n"
    (tmp_path / "f.py").write_text(text, encoding="utf-8", newline="\n")
    monkeypatch.setattr("localm.plugins.coder.tools.files._read_budget", lambda: len(text))
    assert tool_read_file(tmp_path, "f.py").truncated
    bare = tool_read_file(tmp_path, "f.py", _numbered=False)
    assert not bare.truncated and f"<content>\n{text}\n</content>{NO_NUMBERS}" in bare.output
    monkeypatch.setattr("localm.plugins.coder.tools.files._read_budget", lambda: 3000)
    begin, end = tool_read_file(tmp_path, "f.py", _numbered=False).output.split("<content>\n")[1].split("\n\n... [")
    end = end.split("] ...\n\n")[1].split("\n[file truncated - lines ")
    kept = end[0].rstrip("\n").split("\n")
    assert len(begin) == 1500 and text.startswith(begin) and kept == lines[-len(kept):] and 1400 < len(end[0]) <= 1500
    first, last = map(int, end[1].split(" of ")[0].split("-"))
    assert first == begin.count("\n") + 1 and last == 240 - len(kept)
    (tmp_path / "one.txt").write_text("x" * 5000, encoding="utf-8")
    one = tool_read_file(tmp_path, "one.txt", _numbered=False).output
    assert one.count("x" * 1500) == 2 and "lines 1-1 of 1 are missing" in one


def test_reads_have_numbers_while_there_is_room(proj, home):  # noqa: F811
    agent = _conversation(proj, 10 ** 6, True, files=2)
    agent._maybe_compact(interactive=False)
    assert NUMBERED in _read(agent, "m1.py")


def test_a_conversation_saved_after_the_numbers_went_goes_on_without(proj, home):  # noqa: F811
    agent = _conversation(proj, 10 ** 6, True, files=2)
    agent._take_numbers_out(high=1, window=10 ** 6)
    assert agent.save_checkpoint()
    later = _agent(proj, _Backend(10 ** 6))
    later.resume_checkpoint(later.load_checkpoint())
    assert NUMBERED not in _read(later, "m1.py")


@pytest.mark.parametrize("begin", [lambda agent: agent.reset(), lambda agent: agent.resume_checkpoint({"messages": []})], ids=["cleared", "resumed"])
def test_another_conversation_begins_with_numbers(proj, home, begin):  # noqa: F811
    agent = _conversation(proj, 10 ** 6, True, files=2)
    agent._take_numbers_out(high=1, window=10 ** 6)
    assert NUMBERED not in _read(agent, "m1.py")
    begin(agent)
    assert NUMBERED in _read(agent, "m1.py")


@pytest.mark.parametrize("first", ["before", "after"])
def test_a_file_read_again_without_numbers_is_known(proj, home, first):  # noqa: F811
    (proj / "long.py").write_text("".join(f"value_{n} = {n}  # a line of a long file\n" for n in range(180)), encoding="utf-8")
    agent = _conversation(proj, 10 ** 6, True, files=1)
    if first == "before":
        agent._messages.append({"role": "user", "content": _read(agent, "long.py")})
    agent._take_numbers_out(high=1, window=10 ** 6)
    if first == "after":
        agent._messages.append({"role": "user", "content": _read(agent, "long.py")})
    again = _read(agent, "long.py")
    assert "is unchanged since you read it" in again and "value_90 = 90" not in again


def test_the_newest_reads_keep_their_numbers_and_the_person_is_told(proj, home):  # noqa: F811
    need = _conversation(proj, 10 ** 6, True)._prompt_tokens_now()
    window = next(w for w in range(need, need * 2, 20) if _conversation(proj, w, True)._compaction_bounds(w)[0] >= need - 60)
    agent = _conversation(proj, window, True)
    agent._maybe_compact(interactive=False)
    numbered = [NUMBERED in agent._messages[i]["content"] for i in _kept(agent)]
    assert len(numbered) == 9 and numbered == sorted(numbered) and True in numbered and False in numbered
    said = [e["text"] for e in agent.events if e["type"] == "info" and "Took the line numbers out of" in e["text"]]
    assert said == [f"Took the line numbers out of {numbered.count(False)} earlier message(s) with files to free space."]


def test_an_attached_file_loses_its_numbers_and_what_the_person_typed_stays(proj, home):  # noqa: F811
    agent = _conversation(proj, 16384, True, files=1)
    typed, pasted = "Look at @m0.py please", _answer(proj, "m0.py")
    attached = typed + "\n<attached_file path=\"m0.py\">\n" + tool_read_file(proj, "m0.py").output + "\n</attached_file>"
    agent._messages = [{"role": "user", "content": attached, "said": [typed]}, {"role": "user", "content": pasted, "said": [pasted]}]
    assert not agent._take_numbers_out(high=1, window=16384)
    first, second = agent._messages
    assert NUMBERED not in first["content"] and first["content"].startswith(typed) and first["said"] == [typed]
    assert second == {"role": "user", "content": pasted, "said": [pasted]}


def test_a_conversation_a_cloud_model_keeps_a_record_of_is_left_alone(proj, home):  # noqa: F811
    agent = _conversation(proj, 16384, True, files=2)
    before = [dict(m) for m in agent._messages]
    agent._provider_record = lambda: object()
    assert not agent._take_numbers_out(high=1, window=16384) and agent._messages == before
