# SPDX-License-Identifier: AGPL-3.0-or-later
"""A write_file call a reply ended in the middle of keeps its complete lines:
the model is asked for only the rest with its start_line, the next write_file of
the same path is joined to the kept lines, and the target is written only when
the call is whole. A join that cannot tell where the content goes asks for
start_line and holds the content; a call cut again goes on from what was kept,
never from the start, and two cuts without a new line end the run."""

from __future__ import annotations

import json
import os
import time

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder.agent import cut_writes
from localm.plugins.coder.parser import ToolCall
from tests import test_harmony_tool_format as H
from tests import test_kimi_tool_format as K
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import (
    HALF_CALLS, SESSIONS, _agent, _notes, _run)
from tests.plugins.coder.test_loose_call_format import _replies_were

KEPT_CALLS = {fmt: text.replace("x = 1; y", "x = 1\\ny = 2\\nz")
              for fmt, text in HALF_CALLS.items()}
KEPT_CALLS[tf.TOOL_FORMAT_QWEN3_CODER_XML] = HALF_CALLS[tf.TOOL_FORMAT_QWEN3_CODER_XML].replace(
    "x = 1; y", "x = 1\ny = 2\nz")
JSON = SESSIONS[0]


def _whole(fmt: str, content: str, start_line=None, path: str = "big.py") -> str:
    """A complete write_file call of *content* in *fmt*, with *start_line*
    (written before the content) when given."""
    args: dict = {"path": path}
    if start_line is not None:
        args["start_line"] = start_line
    args["content"] = content
    if fmt == tf.TOOL_FORMAT_QWEN3_CODER_XML:
        line = (f"<parameter=start_line>\n{start_line}\n</parameter>\n"
                if start_line is not None else "")
        return ("<tool_call>\n<function=write_file>\n"
                f"<parameter=path>\n{path}\n</parameter>\n{line}"
                f"<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>")
    if fmt == tf.TOOL_FORMAT_LLAMA3_JSON:
        return '{"name": "write_file", "parameters": ' + json.dumps(args) + "}"
    if fmt == tf.TOOL_FORMAT_KIMI_K2:
        return K.content_of(K.section(K.one("write_file", args)))
    if fmt == tf.TOOL_FORMAT_HARMONY:
        return H.content_of(H.call("write_file", args))
    return '<tool_call>\n{"name": "write_file", "args": ' + json.dumps(args) + "}\n</tool_call>"


def _kept(text, fragment=""):
    return cut_writes.Kept(text, fragment)


@pytest.mark.parametrize("fmt,model", SESSIONS)
def test_a_cut_write_keeps_its_complete_lines_and_asks_for_the_rest(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length")])
    notes = _notes(agent, "so the file is NOT written yet")
    assert len(notes) == 1
    assert "first 2 line(s) are kept" in notes[0] and "x = 1\ny = 2" in notes[0]
    both = ("with start_line 3 and only the lines from line 3 on (the rest), or with "
            "start_line 1 and the whole file again")
    assert both in notes[0] and "Line 3 was cut after 'z'" in notes[0]
    assert not (tmp_path / "big.py").exists()
    cut = [str(m["content"]) for m in agent._messages if m["role"] == "assistant"
           and "was cut off here" in str(m["content"])]
    assert cut and "first 2 line(s) are kept, ending with:\nx = 1\ny = 2\n" in cut[0]
    assert both in cut[0]
    assert "<parameter=content>" not in cut[0] and '"content"' not in cut[0]


@pytest.mark.parametrize("fmt,model", SESSIONS)
def test_the_rest_with_its_start_line_is_joined_in_every_format(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), _whole(fmt, "z = 3\n", 3), "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "x = 1\ny = 2\nz = 3\n"
    assert agent.__dict__.get("_kept_writes") == {}


def test_a_continuation_cut_again_goes_on_from_all_that_was_kept(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    second = _whole(fmt, "z = 3\nw = 4\nv", 3)
    second = second[:second.index('v"') + 1]
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), (second, "length"),
                                 _whole(fmt, "v = 5\n", 5), "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == (
        "x = 1\ny = 2\nz = 3\nw = 4\nv = 5\n")


@pytest.mark.parametrize("kept,content,start,confirmed,want", [
    ("x = 1\ny = 2\n", "x = 1\ny = 2\nz = 3\n", None, False, "x = 1\ny = 2\nz = 3\n"),
    ("a1\na2\na3\n", "a1\na2\na3\na4\n", None, False, "a1\na2\na3\na4\n"),
    ("a1\na2\n", "z\n", 3, False, "a1\na2\nz\n"),
    ("a1\na2\n", "new\n", 1, False, "new\n"),
    ("x\n}\n}\n", "}\nnext\n", 4, True, "x\n}\n}\n}\nnext\n"),
    ("x\n}\n}\n", "}\nnext\n", 3, False, "x\n}\n}\nnext\n"),
    ("a1\na2\n", "a2\n", 2, False, "a1\na2\n"),
    ("a\x0cb\nc\n", "d\n", 3, False, "a\x0cb\nc\nd\n"),
    ('s = "a\u2028b"\nq\n', "r\n", 3, False, 's = "a\u2028b"\nq\nr\n'),
], ids=["whole-again", "whole-head-again", "the-rest", "start-line-1-is-the-whole-file",
        "repeated-lines-confirmed", "start-line-before-repeats", "start-line-replaces",
        "form-feed-in-a-line", "line-separator-in-a-line"])
def test_a_join_places_the_content_where_start_line_says(kept, content, start, confirmed, want):
    assert cut_writes.join(_kept(kept), content, start, confirmed) == (want, "")


@pytest.mark.parametrize("kept,content,start", [
    ("import os\nx = 1\ny = 2\n", "# new version\nprint(1)\n", None),
    ("import os\nx = 1\ny = 2\n", "    z = 3\n", None),
    ("line one\nline two\nline three\n", "line two\nline three\nline four\n", None),
    ("mod.py f1 0\nmod.py f2 1\n", "mod.py f2 1\nmod.py f3 2\n", None),
    ("a1\na2\n", "a3\n", None),
    ("x = 1\ny = 2\n", "x = 1", None),
    ("a1\na2\n", "a3\n", 9),
    ("x\n}\n}\n", "}\nnext\n", 4),
    ("mod.py f1 0\nmod.py f2 1\n", "mod.py f2 1\nmod.py f3 2\n", 3),
], ids=["new-version", "indented-rest", "repeats-last-lines", "index-like-repeat",
        "plain-rest", "one-line-start", "start-line-past-the-end",
        "repeated-line-at-the-next-line", "index-like-repeat-at-the-next-line"])
def test_anything_start_line_does_not_say_is_asked(kept, content, start):
    joined, why = cut_writes.join(_kept(kept), content, start)
    assert joined is None and why.endswith("?")


@pytest.mark.parametrize("value,want", [
    (4, (4, True)), ("4", (4, True)), (" 12 ", (12, True)), (None, (None, True)),
    (True, (None, False)), ("four", (None, False)), (4.0, (None, False))])
def test_a_start_line_is_an_int_or_a_string_of_digits(value, want):
    assert cut_writes.line_number(value) == want


@pytest.mark.parametrize("fmt", [f for f, _m in SESSIONS])
def test_the_start_line_of_a_cut_call_is_read_in_every_format(fmt):
    cut = _whole(fmt, "z = 3\nw", 7)
    cut = cut[:cut.index("z = 3") + 7]
    assert cut_writes.progress_start_line(cut) == 7
    assert cut_writes.progress_start_line(_whole(fmt, "a\n")) is None


def test_a_cut_continuation_with_its_start_line_keeps_its_lines():
    kept = _kept("a 1\nb 2\nc 3\n", "d 4 wr")
    more = cut_writes.keep_more(kept, "d 4 right\ne 5\nf 6\ng", 4)
    assert (more.text, more.fragment, more.stalls) == (
        "a 1\nb 2\nc 3\nd 4 right\ne 5\nf 6\n", "g", 0)
    same = cut_writes.keep_more(more, "a 1\nb 2\nc", None)
    assert (same.text, same.stalls) == (more.text, 1)


def test_two_cuts_without_a_new_line_end_the_run_with_the_kept_part(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    cut = (KEPT_CALLS[fmt], "length")
    answer = _run(agent, "write big.py", [cut, cut, cut, "Done."])
    assert "cut off again without one new complete line, 2 times in a row" in answer
    assert "big.py is NOT written" in answer and "first 2 line(s)" in answer
    assert not (tmp_path / "big.py").exists()


def test_a_stalled_cut_after_another_call_in_the_reply_ends_the_run_too(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    both = (_whole(fmt, "a\n", path="a.txt") + "\n" + KEPT_CALLS[fmt], "length")
    answer = _run(agent, "write big.py", [both, both, both, "Done."])
    assert "cut off again without one new complete line, 2 times in a row" in answer
    assert (tmp_path / "a.txt").exists() and not (tmp_path / "big.py").exists()


def test_an_unclear_continuation_is_held_and_placed_by_start_line_alone(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    first = HALF_CALLS[fmt].replace("x = 1; y", "x\\n}\\n}\\n")
    _run(agent, "write big.py", [(first, "length"), _whole(fmt, "}\nend\n"),
                                 _whole(fmt, "", 4), "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "x\n}\n}\n}\nend\n"
    asked = [str(m["content"]) for m in agent._messages
             if "the content you sent is held and used" in str(m["content"])]
    assert asked and "Is this the rest (start_line 4) or the whole file again" in asked[0]


def test_a_write_of_another_path_leaves_the_kept_part_and_the_run_names_it(
        tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    answer = _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"),
                                          _whole(fmt, "print(1)\n", path="other.py"), "Done."])
    assert (tmp_path / "other.py").read_text(encoding="utf-8") == "print(1)\n"
    assert not (tmp_path / "big.py").exists()
    assert "big.py does not exist: its write_file was cut off" in answer
    assert "memory only" in answer


def test_a_new_task_does_not_join_what_an_earlier_task_kept(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), "I stop."])
    _run(agent, "write big.py again", [_whole(fmt, "fresh\n"), "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "fresh\n"


def test_a_target_another_tool_wrote_drops_the_kept_part(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    assert agent._keep_cut_write(KEPT_CALLS[fmt])
    (tmp_path / "big.py").write_text("edited elsewhere\n", encoding="utf-8")
    call = ToolCall(name="write_file", args={"path": "big.py", "content": "z = 3\n"},
                    raw="", start=0, end=0)
    joined = agent._join_kept_write(call)
    assert joined.args["content"] == "z = 3\n" and not joined.refused
    assert agent.__dict__.get("_kept_writes") == {}


def test_the_kept_part_stays_until_the_joined_write_ran(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    assert agent._keep_cut_write(KEPT_CALLS[fmt])
    call = ToolCall(name="write_file",
                    args={"path": "big.py", "start_line": "3", "content": "z = 3\n"},
                    raw="", start=0, end=0)
    joined = agent._join_kept_write(call)
    assert joined.args == {"path": "big.py", "content": "x = 1\ny = 2\nz = 3\n"}
    assert joined.kept_key == "big.py" and "big.py" in agent._kept_writes


def test_the_stand_in_starts_at_the_cut_call_not_at_a_brace_inside_its_content(tmp_path):
    fmt = tf.TOOL_FORMAT_LLAMA3_JSON
    model = dict(SESSIONS)[fmt]
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    text = ('{"name": "write_file", "parameters": {"path": "big.py", '
            '"content": "d = {\\"a\\": 1}\\ne = {\\"b\\": 2}\\nf')
    _run(agent, "write big.py", [(text, "length")])
    cut = [str(m["content"]) for m in agent._messages if m["role"] == "assistant"
           and "was cut off here" in str(m["content"])]
    assert cut and cut[0].startswith("[a write_file call for big.py")


def test_outside_privacy_mode_the_kept_part_is_a_file_of_the_session_until_joined(
        tmp_path, monkeypatch):
    from localm.plugins.coder.audit import SessionMode
    home = tmp_path / "home"
    monkeypatch.setattr("localm.config.home_dir", lambda: home)
    proj = tmp_path / "proj"
    proj.mkdir()
    fmt, model = JSON
    agent = _agent(proj, fmt, model, mode=SessionMode.FULL)
    _replies_were(agent.backend)
    seen = []
    join = agent._join_kept_write

    def _watch(call):
        seen.extend(p.read_text(encoding="utf-8")
                    for p in (home / "coder" / "kept").rglob("*-big.py"))
        return join(call)
    agent._join_kept_write = _watch
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), _whole(fmt, "z = 3\n", 3), "Done."])
    assert seen == ["x = 1\ny = 2\n"]
    assert list(home.rglob("*-big.py")) == []
    assert (proj / "big.py").read_text(encoding="utf-8") == "x = 1\ny = 2\nz = 3\n"


def test_kept_files_older_than_the_limit_are_deleted(tmp_path):
    old = tmp_path / "s1" / "aa-old.py"
    new = tmp_path / "s2" / "bb-new.py"
    for f in (old, new):
        f.parent.mkdir(parents=True)
        f.write_text("x\n", encoding="utf-8")
    past = time.time() - cut_writes.MAX_AGE_S - 60
    os.utime(old, (past, past))
    assert cut_writes.prune(tmp_path) == 1
    assert not old.exists() and not old.parent.exists() and new.exists()


def test_the_kept_folder_is_inside_a_data_folder_uninstall_and_delete_know():
    from localm.install_manifest import DATA_DIRS
    assert "coder" in DATA_DIRS


def test_a_cut_with_no_complete_line_keeps_nothing(tmp_path):
    fmt, model = JSON
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(HALF_CALLS[fmt], "length")])
    assert not agent.__dict__.get("_kept_writes")
    assert not _notes(agent, "so the file is NOT written yet")


_BODY = 'line one\n"quoted" \\ back\né \U0001F600 end\n'


def _written(fmt: str) -> str:
    if fmt == tf.TOOL_FORMAT_QWEN3_CODER_XML:
        return ("<tool_call>\n<function=write_file>\n<parameter=path>\nX.md\n</parameter>\n"
                f"<parameter=content>\n{_BODY}\n</parameter>\n")
    if fmt == tf.TOOL_FORMAT_GEMMA4:
        return '<|tool_call>call:write_file{path:<|"|>X.md<|"|>,content:<|"|>' + _BODY + '<|"|>}'
    return ('{"name": "write_file", "arguments": {"path": "X.md", "content": '
            + json.dumps(_BODY) + "}}")


@pytest.mark.parametrize("cls", [tf.JsonFormat, tf.QwenXmlFormat, tf.Gemma4Format,
                                 tf.KimiFormat, tf.HarmonyFormat, tf.Llama3JsonFormat])
def test_every_format_reads_a_cut_value_as_a_start_of_the_whole_one(cls):
    fmt = cls()
    whole = _written(fmt.name)
    assert fmt.progress_value(whole, "content") == (_BODY, True)
    assert fmt.progress_value(whole, "path") == ("X.md", True)
    for k in range(len(whole)):
        value, done = fmt.progress_value(whole[:k], "content")
        assert value is None or (_BODY.startswith(value) and (not done or value == _BODY))
