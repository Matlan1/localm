# SPDX-License-Identifier: AGPL-3.0-or-later
"""A write_file call a reply ended in the middle of keeps its complete lines:
the model is asked for only the rest, the next write_file of the same path is
joined to the kept lines, and the target is written only when the call is
whole. A call cut again goes on from what was kept, never from the start."""

from __future__ import annotations

import json

import pytest

from localm.inference import tool_formats as tf
from localm.plugins.coder.agent import cut_writes
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import (
    HALF_CALLS, SESSIONS, _agent, _notes, _run)
from tests.plugins.coder.test_loose_call_format import _replies_were

KEPT_CALLS = {fmt: text.replace("x = 1; y", "x = 1\\ny = 2\\nz")
              for fmt, text in HALF_CALLS.items()}
KEPT_CALLS[tf.TOOL_FORMAT_QWEN3_CODER_XML] = HALF_CALLS[tf.TOOL_FORMAT_QWEN3_CODER_XML].replace(
    "x = 1; y", "x = 1\ny = 2\nz")


def _whole(fmt: str, content: str) -> str:
    if fmt == tf.TOOL_FORMAT_QWEN3_CODER_XML:
        return ("<tool_call>\n<function=write_file>\n<parameter=path>\nbig.py\n</parameter>\n"
                f"<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>")
    args = json.dumps({"path": "big.py", "content": content})
    if fmt == tf.TOOL_FORMAT_LLAMA3_JSON:
        return '{"name": "write_file", "parameters": ' + args + "}"
    return '<tool_call>\n{"name": "write_file", "args": ' + args + "}\n</tool_call>"


@pytest.mark.parametrize("fmt,model", SESSIONS)
def test_a_cut_write_keeps_its_complete_lines_and_asks_for_the_rest(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length")])
    notes = _notes(agent, "so the file is NOT written yet")
    assert len(notes) == 1
    assert "first 2 line(s) are kept" in notes[0] and "x = 1\ny = 2" in notes[0]
    assert "start_line 3" in notes[0] and "began with 'z'" in notes[0]
    assert not (tmp_path / "big.py").exists()
    cut = [str(m["content"]) for m in agent._messages if m["role"] == "assistant"
           and "was cut off here" in str(m["content"])]
    assert cut and "first 2 line(s) are kept, ending with:\nx = 1\ny = 2]" in cut[0]
    assert "<parameter=content>" not in cut[0] and '"content"' not in cut[0]


@pytest.mark.parametrize("fmt,model", [s for s in SESSIONS if s[0] in (
    tf.TOOL_FORMAT_JSON, tf.TOOL_FORMAT_QWEN3_CODER_XML, tf.TOOL_FORMAT_LLAMA3_JSON)])
def test_the_rest_sent_next_is_joined_to_the_kept_lines(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), _whole(fmt, "z = 3\n"), "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "x = 1\ny = 2\nz = 3\n"
    assert agent.__dict__.get("_kept_writes") == {}


@pytest.mark.parametrize("fmt,model", [s for s in SESSIONS if s[0] == tf.TOOL_FORMAT_JSON])
def test_a_continuation_cut_again_goes_on_from_all_that_was_kept(tmp_path, fmt, model):
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    second = _whole(fmt, "z = 3\nw = 4\nv")
    second = second[:second.index("v") + 1]
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), (second, "length"),
                                 _whole(fmt, "v = 5\n"), "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == (
        "x = 1\ny = 2\nz = 3\nw = 4\nv = 5\n")
    assert not [t for t in _notes(agent, "ended in the middle") if "again, whole" in t]


def _kept(text, fragment=""):
    return cut_writes.Kept(text, fragment)


@pytest.mark.parametrize("kept,content,start,want", [
    ("x = 1\ny = 2\n", "x = 1\ny = 2\nz = 3\n", None, "x = 1\ny = 2\nz = 3\n"),
    ("x = 1\ny = 2\n", "x = 1", None, "x = 1\ny = 2\nx = 1"),
    ("a1\na2\na3\n", "a2\na3\na4\n", None, "a1\na2\na3\na4\n"),
    ("a1\na2\na3\n", "a1\na2\na3\na4\n", None, "a1\na2\na3\na4\n"),
    ("a1\na2\na3\n", "a4\n", None, "a1\na2\na3\na4\n"),
    ("mod.py f1 0\nmod.py f2 1\n", "mod.py f2 1\nmod.py f3 2\n", None,
     "mod.py f1 0\nmod.py f2 1\nmod.py f3 2\n"),
    ("x\n}\n}\n", "}\nnext\n", 4, "x\n}\n}\n}\nnext\n"),
    ("x\n}\n}\n", "}\nnext\n", 3, "x\n}\n}\nnext\n"),
    ("a1\na2\n", "a2\n", 2, "a1\na2\n"),
], ids=["whole-again", "one-line-start-is-not-a-restart", "repeats-last-lines",
        "repeats-whole-head", "plain-rest", "index-like-repeat-of-last-line",
        "repeated-lines-new-one", "repeated-lines-repeat-one", "start-line-replaces"])
def test_a_join_never_doubles_or_drops_a_line(kept, content, start, want):
    assert cut_writes.join(_kept(kept), content, start) == (want, "")


@pytest.mark.parametrize("kept,fragment,content,start", [
    ("x\n}\n}\n", "", "}\nnext\n", None),
    ("a1\na2\n", "a3_par", "tial\na4\n", None),
    ("a1\na2\n", "", "a3\n", 9),
    ("\n\n", "", "\nb\n", None),
], ids=["repeated-line-unclear", "starts-in-the-cut-line", "start-line-past-the-end",
        "blank-lines"])
def test_an_unclear_join_asks_for_start_line(kept, fragment, content, start):
    joined, why = cut_writes.join(_kept(kept, fragment), content, start)
    assert joined is None and why


def test_a_cut_continuation_keeps_more_and_counts_stalls():
    kept = _kept("x = 1\ny = 2\n", "z")
    more = cut_writes.keep_more(kept, "z = 3\nw")
    assert (more.text, more.fragment, more.stalls) == ("x = 1\ny = 2\nz = 3\n", "w", 0)
    same = cut_writes.keep_more(more, "x = 1\ny = 2\nz")
    assert (same.text, same.stalls) == (more.text, 1)
    longer = cut_writes.keep_more(same, "x = 1\ny = 2\nz = 3\nw = 4\nv")
    assert (longer.text, longer.stalls) == ("x = 1\ny = 2\nz = 3\nw = 4\n", 0)


def test_two_cuts_without_a_new_line_end_the_run_with_the_kept_part(tmp_path):
    fmt, model = SESSIONS[0]
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    cut = (KEPT_CALLS[fmt], "length")
    answer = _run(agent, "write big.py", [cut, cut, cut, "Done."])
    assert "cut off again without one new complete line, 2 times in a row" in answer
    assert "big.py is NOT written" in answer and "first 2 line(s)" in answer
    assert not (tmp_path / "big.py").exists()


def test_an_unclear_continuation_is_asked_for_its_start_line_and_then_joined(tmp_path):
    fmt, model = SESSIONS[0]
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    first = HALF_CALLS[fmt].replace("x = 1; y", "x\\n}\\n}\\n")
    unclear = _whole(fmt, "}\nend\n")
    clear = unclear.replace('"args": {', '"args": {"start_line": 4, ')
    _run(agent, "write big.py", [(first, "length"), unclear, clear, "Done."])
    assert (tmp_path / "big.py").read_text(encoding="utf-8") == "x\n}\n}\n}\nend\n"
    asked = [str(m["content"]) for m in agent._messages if "start_line" in str(m["content"])
             and "was not run" in str(m["content"])]
    assert asked


def test_a_write_of_another_path_leaves_the_kept_part_and_the_run_names_it(tmp_path):
    fmt, model = SESSIONS[0]
    agent = _agent(tmp_path, fmt, model)
    _replies_were(agent.backend)
    other = _whole(fmt, "print(1)\n").replace("big.py", "other.py")
    answer = _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), other, "Done."])
    assert (tmp_path / "other.py").read_text(encoding="utf-8") == "print(1)\n"
    assert not (tmp_path / "big.py").exists()
    assert "big.py is NOT written" in answer and "memory only" in answer


def test_outside_privacy_mode_the_kept_part_is_a_file_of_the_session_until_joined(
        tmp_path, monkeypatch):
    from localm.plugins.coder.audit import SessionMode
    home = tmp_path / "home"
    monkeypatch.setattr("localm.config.home_dir", lambda: home)
    proj = tmp_path / "proj"
    proj.mkdir()
    fmt, model = SESSIONS[0]
    agent = _agent(proj, fmt, model, mode=SessionMode.FULL)
    _replies_were(agent.backend)
    seen = []
    join = agent._join_kept_write

    def _watch(call):
        seen.extend(p.read_text(encoding="utf-8") for p in home.rglob("*-big.py"))
        return join(call)
    agent._join_kept_write = _watch
    _run(agent, "write big.py", [(KEPT_CALLS[fmt], "length"), _whole(fmt, "z = 3\n"), "Done."])
    assert seen == ["x = 1\ny = 2\n"]
    assert list(home.rglob("*-big.py")) == []
    assert (proj / "big.py").read_text(encoding="utf-8") == "x = 1\ny = 2\nz = 3\n"


def test_a_cut_with_no_complete_line_keeps_nothing(tmp_path):
    fmt, model = SESSIONS[0]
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
