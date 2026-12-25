# SPDX-License-Identifier: AGPL-3.0-or-later
"""Edits that were refused together with others and never made: the coder is asked about
them once before it ends, and what is still open then stands at the end."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from localm.audit import SessionMode
from localm.plugins.coder import left_open
from localm.plugins.coder.left_open import (
    MOST_PLACES, Place, Source, in_short, open_places, question, refused_edits)
from localm.plugins.coder.run_end import Facts, decide
from localm.plugins.coder.tools.files import tool_edit_file


class _StubBackend:
    model_id = "stub-model"
    native_tools = False

    def set_tools(self, defs):
        pass


@pytest.fixture
def make(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")

    def _make(**kwargs):
        from localm.plugins.coder.agent import Agent
        project = tmp_path / "project"
        project.mkdir()
        (project / "a.txt").write_text("the total is one\n", encoding="utf-8")
        (project / "b.txt").write_text("first\nsee total here\nlast\n", encoding="utf-8")
        agent = Agent(_StubBackend(), cwd=project, mode=SessionMode.PRIVACY, auto_approve=True,
                      self_verify=False, **kwargs)
        agent.can_force_tool_calls = lambda: False
        agent.events = []
        agent.on_event = agent.events.append
        return agent
    return _make


def _call(name: str, **args) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "args": args}) + "\n</tool_call>\n"


A = {"path": "a.txt", "old": "the total is one", "new": "the sum is one"}
B = {"path": "b.txt", "old": "see total here", "new": "see sum here"}
MISS = {"path": "b.txt", "old": "nowhere to be found", "new": "x"}
REFUSED = _call("edit_files", edits=[A, B, MISS])
MAKE_A, MAKE_B = _call("edit_file", **A), _call("edit_file", **B)


def _run(agent, replies, last="Done.", task="Change total to sum in the two files", chat=False) -> str:
    left = iter(replies)

    def _reply(*_args, **_kwargs):
        reply = next(left, last)
        agent._reply_finish = "stop"
        return reply() if callable(reply) else reply
    with patch.object(agent, "_call_llm", side_effect=_reply):
        return (agent.chat if chat else agent.run_task)(task)


def _asked(agent) -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user"
            and "refused together with others and never made" in str(m["content"])]


NOT_MADE = "refused edits were never made, still with the old text: "


@pytest.mark.parametrize("replies, last, left", [
    ([REFUSED, MAKE_A, "Done.", MAKE_B], "Done.", ""),
    ([REFUSED, MAKE_A, "Done."], "Done.", "b.txt:2"),
    ([REFUSED, "Done."], "Done.", "a.txt:1; b.txt:2"),
    ([REFUSED, MAKE_A, "Done."], "[not needed] b.txt quotes the old name.", ""),
    ([REFUSED, MAKE_A, "Done.", _call("write_file", path="b.txt", content="all new\n")], "Done.", ""),
], ids=["made after the question", "done again", "none made", "not needed", "changed in another way"])
def test_the_model_is_asked_once_and_the_end_goes_by_the_files(make, replies, last, left):
    agent = make()
    answer = _run(agent, replies, last=last)
    assert len(_asked(agent)) == 1
    assert "- b.txt line 2: see total here" in _asked(agent)[0]
    assert agent.last_run_ok is (not left), answer
    assert (f"[not finished: {NOT_MADE}{left}]" in answer) if left else NOT_MADE not in answer
    assert "[not needed]" not in answer
    final = [e for e in agent.events if e["type"] == "final"][-1]
    assert final["tests"]["left"] == ([p for p in left.split("; ")] if left else [])


@pytest.mark.parametrize("replies", [
    [REFUSED, MAKE_A, MAKE_B], [_call("edit_files", edits=[A, B])], [_call("edit_files", edits=[MISS]), MAKE_A, MAKE_B]],
    ids=["made without a question", "never refused", "one edit alone"])
def test_nothing_is_asked_when_nothing_is_open(make, replies):
    agent = make()
    answer = _run(agent, replies)
    assert _asked(agent) == [] and agent.last_run_ok is True, answer


def test_the_question_names_the_line_of_now(make):
    agent = make()
    grow = _call("edit_file", path="b.txt", old="first", new="zero\nhalf\nfirst")
    answer = _run(agent, [REFUSED, MAKE_A, grow, "Done.", _call("edit_file", path="b.txt", old="zero\n", new="")])
    assert "- b.txt line 4: see total here" in _asked(agent)[0]
    assert f"{NOT_MADE}b.txt:3]" in answer


def test_an_edit_refused_before_anybody_is_asked_to_allow_it_counts(make):
    agent = make()
    agent.auto_approve = False
    asked = []
    agent.confirm_handler = lambda call, *_args, **_kwargs: asked.append(call.name) or True
    _run(agent, [REFUSED, "Done."])
    assert asked == []
    assert len(_asked(agent)) == 1


def test_the_next_task_of_a_session_is_not_asked_about_the_last_one(make):
    agent = make()
    _run(agent, [REFUSED, "Done."], chat=True)
    assert agent.last_run_ok is False and len(_asked(agent)) == 1
    _run(agent, [], last="It says one.", task="What does a.txt say?", chat=True)
    assert agent.last_run_ok is True and len(_asked(agent)) == 1


@pytest.mark.parametrize("switch", ["verify_off", "restricted"])
def test_without_a_question_the_end_names_the_places_and_the_task_is_finished(make, switch):
    agent = make()
    setattr(agent, switch, True)
    answer = _run(agent, [REFUSED, MAKE_A, "Done."])
    assert _asked(agent) == [] and agent.last_run_ok is True
    assert f"\n\n[{NOT_MADE}b.txt:2]" in answer and "not finished" not in answer


def test_an_edit_refused_after_the_question_is_named_and_the_task_is_finished(make):
    agent = make()
    (agent.cwd / "c.txt").write_text("late total\n", encoding="utf-8")
    late = _call("edit_files", edits=[{"path": "c.txt", "old": "late total", "new": "late sum"}, MISS])
    answer = _run(agent, [REFUSED, "Done.", MAKE_A, MAKE_B, late])
    assert len(_asked(agent)) == 1 and agent.last_run_ok is True, answer
    assert f"\n\n[{NOT_MADE}c.txt:1]" in answer


def test_a_missing_addition_is_asked_about_and_never_stands_at_the_end(make):
    agent = make()
    add = {"path": "a.txt", "old": "the total is one", "new": "the total is one\nw = compute(a)"}
    answer = _run(agent, [_call("edit_files", edits=[add, MISS]), "Done.",
                          _call("edit_file", path="a.txt", old="the total is one", new="the total is one\nw = compute(a, 2)")])
    assert len(_asked(agent)) == 1 and "- a.txt line 1: not added: w = compute(a)" in _asked(agent)[0]
    assert agent.last_run_ok is True and NOT_MADE not in answer, answer


@pytest.mark.parametrize("facts, notes", [
    (Facts(left=("a.py:1",), left_asked=True), f"\n\n[not finished: {NOT_MADE}a.py:1]"),
    (Facts(left=("a.py:1",), tests_pass=True), f"\n\n[tests pass]\n\n[{NOT_MADE}a.py:1]"),
    (Facts(left=("a.py:1",), cut="stopped"), f"\n\n[the tests did not finish: stopped]\n\n[{NOT_MADE}a.py:1]"),
    (Facts(left=tuple(f"{i}.py:1" for i in range(12))), f"\n\n[{NOT_MADE}{'; '.join(f'{i}.py:1' for i in range(10))} and 2 more]"),
], ids=["asked", "not asked", "tests cut", "twelve files"])
def test_the_end_line(facts, notes):
    assert decide(facts).notes() == notes


def test_stop_while_the_question_is_open_ends_as_stopped(make):
    agent = make()

    def _stop():
        agent.request_stop()
        return MAKE_A
    _run(agent, [REFUSED, "Done.", _stop])
    assert len(_asked(agent)) == 1 and agent._run_end.end == "stopped"


# ---------------------------------------------------------------------------
#  Which places are open
# ---------------------------------------------------------------------------

def _open(cwd, *edits, then=()):
    kept = refused_edits(cwd, list(edits))
    for path, old, new in then:
        assert tool_edit_file(cwd, path, old, new).ok
    return [tuple(p)[:3] for p in open_places(cwd, kept)]


X = {"path": "x.py", "old": "no such line", "new": "y"}


def test_a_line_that_is_there_twice_counts_as_made_once_one_is(tmp_path):
    (tmp_path / "m.py").write_text("a = total\nb = 1\na = total\n", encoding="utf-8")
    edit = {"path": "m.py", "old": "a = total", "new": "a = subtotal"}
    assert _open(tmp_path, edit, X) == [("m.py", 1, "a = total")]
    assert _open(tmp_path, edit, X, then=[("m.py", "a = total", "a = subtotal")]) == []


def test_new_text_that_holds_the_old_one_counts_as_made(tmp_path):
    (tmp_path / "m.py").write_text("return x\n", encoding="utf-8")
    edit = {"path": "m.py", "old": "return x", "new": "if ok:\n    log(return x)"}
    assert _open(tmp_path, edit, X) == [("m.py", 1, "return x")]
    assert _open(tmp_path, edit, X, then=[("m.py", edit["old"], edit["new"])]) == []


def test_each_line_of_an_edit_is_open_by_itself_and_a_bracket_is_none(tmp_path):
    (tmp_path / "m.cc").write_text("one();\n  mid();\ntwo();\n}\n", encoding="utf-8")
    edit = {"path": "m.cc", "old": "one();\ntwo();\n}", "new": "uno();\ndue();"}
    assert _open(tmp_path, edit, X) == [("m.cc", 1, "one();"), ("m.cc", 3, "two();")]
    assert _open(tmp_path, edit, X, then=[("m.cc", "one();", "uno();")]) == [("m.cc", 3, "two();")]


def test_a_line_that_was_only_to_be_added(tmp_path):
    (tmp_path / "m.py").write_text("x = 1\nimport os\n", encoding="utf-8")
    edit = {"path": "m.py", "old": "import os", "new": "import os\nimport sys"}
    assert _open(tmp_path, edit, X) == [("m.py", 2, "not added: import sys")]
    assert [p.sure for p in open_places(tmp_path, refused_edits(tmp_path, [edit, X]))] == [False]
    assert _open(tmp_path, edit, X, then=[("m.py", "import os", "import os\nimport sys")]) == []


@pytest.mark.parametrize("bad", [
    {"path": "../out.py", "old": "a", "new": "b"}, {"path": "gone.py", "old": "a", "new": "b"},
    {"path": "m.py", "old": "", "new": "b"}, {"path": "m.py", "old": "x = 1", "new": "x = 1"},
    {"path": "m.py", "old": "not in it", "new": "b"}, {"path": 3, "old": "a", "new": "b"}, {"path": "m.py"}, "text", None])
def test_an_edit_that_cannot_be_looked_for_is_left_out(tmp_path, bad):
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path.parent / "out.py").write_text("a\n", encoding="utf-8")
    assert refused_edits(tmp_path, [bad, bad]) == {}
    assert refused_edits(tmp_path, bad) == {}


def test_a_file_that_is_gone_since_has_no_open_place(tmp_path):
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    kept = refused_edits(tmp_path, [{"path": "m.py", "old": "x = 1", "new": "x = 2"}, X])
    (tmp_path / "m.py").unlink()
    assert kept and open_places(tmp_path, kept) == []


def test_the_question_names_a_place_once_and_a_long_list_ends(tmp_path):
    asked = question([Source("One:", [Place("a.py", 3, "x"), Place("big.txt")]), Source("Two:", [Place("a.py", 3, "x"), Place("b.py", 4, "y")])])
    assert asked.splitlines()[:-1] == ["[unfinished] Before you end:", "One:", "- a.py line 3: x", "- big.txt", "Two:", "- b.py line 4: y"]
    (tmp_path / "m.py").write_text("".join(f"line_{i}\n" for i in range(40)), encoding="utf-8")
    many = open_places(tmp_path, refused_edits(tmp_path, [
        {"path": "m.py", "old": f"line_{i}", "new": "z"} for i in range(40)]))
    assert len(many) == 40 and in_short(many) == ("m.py:1,2,3,4,5,6,7,8,9,10 (+30)",)
    asked = question([Source("One:", many)]).splitlines()
    assert len([ln for ln in asked if ln.startswith("- m.py")]) == MOST_PLACES and asked[-2] == "- and 10 more"
    assert in_short([Place("a.py", 11, "x"), Place("big.txt"), Place("a.py", 7, "y")]) == ("a.py:7,11", "big.txt")


def test_each_file_is_read_once_however_many_edits_it_has(tmp_path, monkeypatch):
    (tmp_path / "m.py").write_text("".join(f"line_{i}\n" for i in range(20)), encoding="utf-8")
    read, real = [], left_open._read
    monkeypatch.setattr(left_open, "_read", lambda cwd, path: read.append(path) or real(cwd, path))
    kept = refused_edits(tmp_path, [{"path": "m.py", "old": f"line_{i}", "new": "z"} for i in range(20)])
    assert len(open_places(tmp_path, kept)) == 20 and read == ["m.py", "m.py"]


def test_a_name_inside_a_longer_one_is_none(tmp_path):
    (tmp_path / "m.py").write_text("subtotal = total_2\nx.total = 1\nx total total\n", encoding="utf-8")
    assert _open(tmp_path, {"path": "m.py", "old": "total", "new": "sum"}, X) == [("m.py", 2, "total")]
    assert _open(tmp_path, {"path": "m.py", "old": "total total", "new": "sum"}, X) == [("m.py", 3, "total total")]
