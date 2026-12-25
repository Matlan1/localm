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
from localm.plugins.coder.run_end import TESTS_FAIL, Facts, Said, decide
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
        agent = Agent(_StubBackend(), cwd=project, auto_approve=True, self_verify=False,
                      **{"mode": SessionMode.PRIVACY, **kwargs})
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


def _asked(agent, words="refused together with others and never made") -> list[str]:
    return [str(m["content"]) for m in agent._messages if m["role"] == "user"
            and words in str(m["content"])]


NO_JOB = "no scheduled job was set up"
NOT_MADE = "refused edits were never made, still with the old text: "


@pytest.mark.parametrize("replies, last, left", [
    ([REFUSED, MAKE_A, "Done.", MAKE_B], "Done.", ""),
    ([REFUSED, MAKE_A, "Done."], "Done.", "b.txt:2"),
    ([REFUSED, "Done."], "Done.", "a.txt:1; b.txt:2"),
    ([REFUSED, MAKE_A, "Done."], "[not needed] b.txt quotes the old name.", ""),
    ([REFUSED, MAKE_A, "Done.", _call("write_file", path="b.txt", content="all new\n")], "Done.", ""),
    ([REFUSED, MAKE_A, "Done.", _call("edit_file", path="b.txt", old="total here", new="total there")], "Done.", ""),
], ids=["made after the question", "done again", "none made", "not needed", "changed in another way", "changed in another way by an edit"])
def test_the_model_is_asked_once_and_the_end_goes_by_the_files(make, replies, last, left):
    agent = make()
    answer = _run(agent, replies, last=last)
    assert len(_asked(agent)) == 1
    assert "- b.txt line 2: see total here" in _asked(agent)[0]
    assert agent.last_run_ok is (not left), answer
    assert (f"[not finished: {NOT_MADE}{left}]" in answer) if left else NOT_MADE not in answer
    assert "[not needed]" not in answer
    assert agent._run_end.tests()["left"] == (left.split("; ") if left else [])


@pytest.mark.parametrize("replies", [
    [REFUSED, MAKE_A, MAKE_B], [_call("edit_files", edits=[A, B])], 
    [_call("edit_files", edits=[{"path": "b.txt", "old": "first\nlast", "new": "x"}]), MAKE_A]],
    ids=["made without a question", "never refused", "one edit alone"])
def test_nothing_is_asked_when_nothing_is_open(make, replies):
    agent = make()
    answer = _run(agent, replies)
    assert _asked(agent, "[unfinished]") == [] and agent.last_run_ok is True, answer


def test_an_edit_that_never_fitted_is_asked_about_and_does_not_count(make):
    agent = make()
    (agent.cwd / "c.py").write_text("t = 1\nadd()\nt = 3\n", encoding="utf-8")
    never = {"path": "c.py", "old": "t = 1\nt = 3", "new": "s = 1\ns = 3"}
    answer = _run(agent, [_call("edit_files", edits=[A, never]), MAKE_A, "Done."])
    asked, = _asked(agent, "belong to refused edits too")
    assert "- c.py line 1: t = 1\n- c.py line 3: t = 3\n" in asked and "never made" not in asked
    assert agent.last_run_ok is True and NOT_MADE not in answer and "not finished" not in answer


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
    asked, = _asked(agent, "belong to refused edits too")
    assert "- a.txt line 1: not added: w = compute(a)" in asked
    assert agent.last_run_ok is True and NOT_MADE not in answer, answer


@pytest.mark.parametrize("facts, notes", [
    (Facts(left=("a.py:1",), left_asked=True), f"\n\n[not finished: {NOT_MADE}a.py:1]"),
    (Facts(left=("a.py:1",), tests_pass=True), f"\n\n[tests pass]\n\n[{NOT_MADE}a.py:1]"),
    (Facts(left=("a.py:1",), no_job="other"), f"\n\n[not finished: {NOT_MADE}a.py:1; {NO_JOB}]"),
    (Facts(left=("a.py:1",), no_job="none", cut="stopped"),
     f"\n\n[the tests did not finish: stopped]\n\n[{NOT_MADE}a.py:1]\n\n[{NO_JOB}]"),
    (Facts(left=("a.py:1",), cut="stopped"), f"\n\n[the tests did not finish: stopped]\n\n[{NOT_MADE}a.py:1]"),
    (Facts(left=tuple(f"{i}.py:1" for i in range(12))), f"\n\n[{NOT_MADE}{'; '.join(f'{i}.py:1' for i in range(10))} and 2 more]"),
], ids=["asked", "not asked", "and no job", "and no job, tests cut", "tests cut", "twelve files"])
def test_the_end_line(facts, notes):
    assert decide(facts).notes() == notes


def test_stop_while_the_question_is_open_ends_as_stopped(make):
    agent = make()

    def _stop():
        agent.request_stop()
        return MAKE_A
    _run(agent, [REFUSED, "Done.", _stop])
    assert len(_asked(agent)) == 1 and agent._run_end.end == "stopped"


@pytest.mark.parametrize("replies, last, end, start", [
    ([MAKE_A, "Done."], "Done.", f"[not finished: {NOT_MADE}b.txt:2; {NO_JOB}]", "Done."),
    ([MAKE_A, "Done."], "[not needed] [no tool needed] All said.", "", "All said."),
    ([MAKE_A, "Done."], "[no tool needed] [not needed] All said.", "", "All said."),
    ([MAKE_A, "It is done."], "[not needed]\n[no tool needed]", "", "It is done."),
    ([MAKE_A, "Done.", MAKE_B], "[no tool needed] All said.", "", "All said."),
    ([MAKE_A, "Done."], "[not needed] All said.", f"[{NO_JOB}]", "All said."),
], ids=["done again", "both markers", "both the other way round", "the markers alone", "made, no job wanted", "only the edits"])
def test_a_missing_job_stands_in_the_same_question(make, monkeypatch, replies, last, end, start):
    from localm.plugins.coder.schedules import Schedules
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    agent = make(mode=SessionMode.LOG, schedules=Schedules())
    answer = _run(agent, [REFUSED, *replies], last=last,
                  task="Change total to sum in the two files, and check them again every day at 6:00")
    asked = [str(m["content"]) for m in agent._messages if m["role"] == "user"
             and ("[unfinished]" in str(m["content"]) or "[not scheduled]" in str(m["content"]))]
    assert len(asked) == 1 and "\n\n[not scheduled] Nothing is set up yet." in asked[0]
    assert answer.startswith(start) and "needed]" not in answer
    assert (end in answer) if end else (NO_JOB not in answer and NOT_MADE not in answer), answer
    assert agent.last_run_ok is not end.startswith("[not finished")


LATE = _call("edit_files", edits=[{"path": "c.txt", "old": "late total", "new": "late sum"}, MISS])


LATE_B = _call("edit_files", edits=[B, MISS])


def test_not_needed_settles_only_what_stood_in_the_question(make):
    agent = make()
    (agent.cwd / "c.txt").write_text("late total\n", encoding="utf-8")
    answer = _run(agent, [REFUSED, MAKE_A, "Done.", LATE], last="[not needed] It quotes the old name.")
    assert f"\n\n[{NOT_MADE}c.txt:1]" in answer and agent.last_run_ok is True


def test_the_next_round_of_a_goal_asks_about_new_places_and_keeps_what_was_not_needed(make):
    agent = make()
    (agent.cwd / "c.txt").write_text("late total\n", encoding="utf-8")
    _run(agent, [REFUSED, MAKE_A, "Done."], last="[not needed] It quotes the old name.")
    left = iter([LATE, "Done.", "[not needed] That one too."])
    with patch.object(agent, "_call_llm", side_effect=lambda *_a, **_k: next(left)):
        answer = agent.continue_task("The check fails, go on.")
    assert len(_asked(agent)) == 2 and "c.txt" in _asked(agent)[1] and "b.txt" not in _asked(agent)[1]
    assert NOT_MADE not in answer, answer


def test_an_edit_called_not_needed_and_refused_again_is_open_again(make):
    agent = make()
    answer = _run(agent, [REFUSED, MAKE_A, "Done.", "[not needed] It quotes the old name.\n" + LATE_B], last="Now it is done.")
    assert len(_asked(agent)) == 1 and f"[not finished: {NOT_MADE}b.txt:2]" in answer


def test_an_edit_made_with_another_new_text_is_made(make):
    agent = make()
    (agent.cwd / "a.txt").write_text("return x\n", encoding="utf-8")
    refused = _call("edit_files", edits=[{"path": "a.txt", "old": "return x", "new": "log(0)\nreturn x"}, MISS])
    answer = _run(agent, [refused, _call("edit_file", path="./a.txt", old="return x", new="log(1)\nreturn x")])
    assert _asked(agent, "[unfinished]") == [] and NOT_MADE not in answer


def test_a_later_refusal_of_the_same_edit_replaces_the_first(make):
    agent = make()
    again = _call("edit_files", edits=[{**A, "new": "the grand total is one"}, MISS])
    _run(agent, [REFUSED, again, "Done."])
    assert {e.new for e in agent._refused_edits.values() if e.path == "a.txt"} == {"the grand total is one"}


@pytest.mark.parametrize("tests, end", [(False, "not finished"), (True, "tests fail")])
def test_the_rounds_of_a_goal_are_one_task(make, tests, end):
    agent = make()
    _run(agent, [REFUSED, MAKE_A, "Done."])
    with patch.object(agent, "_call_llm", return_value="Still done."):
        answer = agent.continue_task("The check fails, go on.")
    assert len(_asked(agent)) == 1 and f"[not finished: {NOT_MADE}b.txt:2]" in answer
    missed = agent.goal_missed(answer, "check.py (exit 1)", tests=tests)
    assert agent._run_end.end == end
    assert "check.py (exit 1)" in missed and missed.count(f"{NOT_MADE}b.txt:2]") == 1


def test_failing_tests_decide_the_end_before_a_missing_edit():
    red = Said("test_add", tests=["test_add"], old=False, stale=False)
    ended = decide(Facts(red=(red,), left=("a.py:1",), left_asked=True))
    assert ended.end == TESTS_FAIL
    assert ended.notes() == f"\n\n[tests fail: test_add]\n\n[{NOT_MADE}a.py:1]"


# ---------------------------------------------------------------------------
#  Which places are open
# ---------------------------------------------------------------------------

def _open(cwd, *edits, then=()):
    kept = refused_edits(cwd, list(edits))
    for path, old, new in then:
        made = tool_edit_file(cwd, path, old, new)
        assert made.ok, made.output
        kept = left_open.without_made(cwd, kept, [{"path": path, "old": old, "new": new}])
    return [tuple(p)[:3] for p in open_places(cwd, kept)]


X = {"path": "x.py", "old": "no such line", "new": "y"}


TWO = "def a():\n    timeout = 30\n\n\ndef b():\n    timeout = 30\n"
IN_A = {"path": "m.py", "old": "def a():\n    timeout = 30", "new": "def a():\n    timeout = 60"}
IN_B = {"path": "m.py", "old": "def b():\n    timeout = 30", "new": "def b():\n    timeout = 90"}


def test_two_edits_that_share_a_line_are_open_each_at_its_own_place(tmp_path):
    (tmp_path / "m.py").write_text(TWO, encoding="utf-8")
    assert _open(tmp_path, IN_A, IN_B) == [("m.py", 2, "timeout = 30"), ("m.py", 6, "timeout = 30")]
    assert _open(tmp_path, IN_A, IN_B, then=[("m.py", IN_A["old"], IN_A["new"])]) == [("m.py", 6, "timeout = 30")]
    assert _open(tmp_path, IN_B, X, then=[("m.py", IN_B["old"], IN_B["new"])]) == []


@pytest.mark.parametrize("text, old, new, line", [
    ("if x:\n  go()\n", "  go()", "    go()", 2),
    ("top\none\n", "one", "  one", 2),
    ("b\none\ntwo\n", "one\ntwo", "two\none", 2),
    ("a\nrun()\nrun()\n", "run()\nrun()", "run()", 2),
], ids=["indented", "indented from the edge", "swapped", "one of two equal lines"])
def test_an_edit_without_a_line_of_its_own(tmp_path, text, old, new, line):
    (tmp_path / "m.txt").write_text(text, encoding="utf-8")
    edit = {"path": "m.txt", "old": old, "new": new}
    assert _open(tmp_path, edit, X)[0] == ("m.txt", line, old.splitlines()[0].strip())
    assert _open(tmp_path, edit, X, then=[("m.txt", old, new)]) == []


EXCEPT = "class E(Exception):\n    pass\n\n\ntry:\n    run()\nexcept E:\n    log()\n"
NEVER = ("except E:\n    pass", "except E:\n    raise")
RIGHT = ("except E:\n    log()", "except E:\n    raise")
CLOSE = "def one():\n    close()\n\n\ndef two():\n    open_it()\n    close()\n"
CART = "int main() {\n  assert(t() == 0);\n  add(1);\n  assert(t() == 3);\n}\n"
TOTALS = ("assert(t() == 0);\nassert(t() == 3);", "assert(s() == 0);\nassert(s() == 3);")
BLOCK = "  assert(t() == 0);\n  add(1);\n  assert(t() == 3);"
CHAIN = [("v = 1", "v = 2"), ("v = 2", "v = 3")]


@pytest.mark.parametrize("text, edits, made, left", [
    (EXCEPT, [NEVER, ("run()", "run(1)")], [RIGHT, ("run()", "run(1)")], [(2, False)]),
    ("a = 1\nb = 2\n", [("a = 1", "a = 10"), ("b = 2", "b = 20")], [("a = 1\nb = 2", "a = 10\nb = 2")], [(2, False)]),
    ("def f():\n    x = load()\n", [("x = load()", "x = load() or {}")],
     [("def f():\n    x = load()", "def f():\n    if ok:\n        x = load()")], [(3, False)]),
    (TWO, [("timeout = 30", "timeout = 60"), (IN_B["old"], IN_B["new"])], [(IN_B["old"], IN_B["new"])], [(2, False)]),
    ("a()\nsave()\nb()\n", [("b()", "b()\nsave()")], [], [(3, False)]),
    ("a()\nsave()\nb()\n", [("b()", "b()\nsave()")], [("b()", "b()\nsave()")], []),
    (CLOSE, [("    open_it()\n    close()", "    open_all()\n    close_all()")], [], [(6, True), (7, True)]),
    (CLOSE, [("    open_it()\n    close()", "    open_all()\n    close_all()")], [("open_it()", "open_all()")], [(2, False)]),
    (CART, [TOTALS], [], [(2, False), (4, False)]),
    (CART, [TOTALS], [("assert(t() == 0);", "assert(s() == 0);")], [(4, False)]),
    (CART, [TOTALS], [(BLOCK, BLOCK.replace("t()", "s()"))], []),
    ("v = 1\n", CHAIN, [], [(1, True)]), ("v = 1\n", CHAIN, CHAIN, []),
    ("t = 30\n", [("t = 30", "t = 60")], [("= 30", "= 30  # seconds")], []),
    ('{"a": 1,\n "b": 2\n}\n', [('"b": 2', '"b": 3')], [("2\n}", '2,\n "c": 4\n}')], [(2, False)]),
], ids=["never fitted, a line of another place", "kept as context", "moved with its line kept", "the other of two equal places",
        "to be added and there elsewhere", "added", "both lines at their place", "half made", "never fitted",
        "never fitted, half made", "never fitted, a block around it", "chain", "a whole chain", "a comment behind", "a comma behind"])
def test_only_a_whole_text_that_still_stands_is_sure(tmp_path, text, edits, made, left):
    (tmp_path / "m.py").write_text(text, encoding="utf-8", newline="\n")
    kept = refused_edits(tmp_path, [*({"path": "m.py", "old": old, "new": new} for old, new in edits), X])
    for old, new in made:
        assert tool_edit_file(tmp_path, "m.py", old, new).ok
        kept = left_open.without_made(tmp_path, kept, [{"path": "m.py", "old": old, "new": new}])
    assert [(p.line, p.sure) for p in open_places(tmp_path, kept)] == left


def test_the_same_line_of_two_edits_is_two_things(tmp_path):
    (tmp_path / "m.py").write_text(TWO, encoding="utf-8")
    keys = {p.key for p in open_places(tmp_path, refused_edits(tmp_path, [IN_A, IN_B]))}
    assert len(keys) == 2 and {text for _path, text, _of in keys} == {"timeout = 30"}


GROWN = {"path": "m.py", "old": "def f(x):\n    return x", "new": "def f(x):\n    return x or 0"}


@pytest.mark.parametrize("text, edit, after", [
    ("go(total)\n", ("total", "subtotal"), "go(subtotal)\n"),
    ("return x\n", ("return x", "if ok:\n    log(return x)"), "if ok:\n    log(return x)\n"),
    ("- x\n", ("- x", "- y"), "a - x\n"),
    ("import os\n", ("import os", "import os\nimport sys"), "import os\nimport sys\n"),
    ("if x:\n  go()\n", ("  go()", "    go()"), "if x:\n    go()\n"),
    ("b\none\ntwo\n", ("one\ntwo", "two\none"), "b\ntwo\none\n"),
], ids=["inside the new word", "inside the new line", "no longer at the begin", "added", "indented", "swapped"])
def test_a_file_written_whole_with_the_edit_in_it_has_no_open_place(tmp_path, text, edit, after):
    (tmp_path / "m.txt").write_text(text, encoding="utf-8", newline="\n")
    kept = refused_edits(tmp_path, [{"path": "m.txt", "old": edit[0], "new": edit[1]}, X])
    assert open_places(tmp_path, kept)
    (tmp_path / "m.txt").write_text(after, encoding="utf-8", newline="\n")
    assert open_places(tmp_path, kept) == []


@pytest.mark.parametrize("text", [
    "def f(x):\n    return x or 1\n", "def f(x):\n    return x.value\n", "def f(x):\n    y = 1; return x\n"])
def test_a_line_that_has_grown_is_no_old_line(tmp_path, text):
    (tmp_path / "m.py").write_text("def f(x):\n    return x\n", encoding="utf-8")
    kept = refused_edits(tmp_path, [GROWN, X])
    assert [tuple(p)[:3] for p in open_places(tmp_path, kept)] == [("m.py", 2, "return x")]
    (tmp_path / "m.py").write_text(text, encoding="utf-8")
    assert open_places(tmp_path, kept) == []


def test_a_long_line_is_cut_in_the_question_only(tmp_path):
    (tmp_path / "m.py").write_text("y" * 150 + "\n", encoding="utf-8")
    left = open_places(tmp_path, refused_edits(tmp_path, [{"path": "m.py", "old": "y" * 150, "new": "z"}, X]))
    assert left[0].text == "y" * 150 and f": {'y' * 100}...\n" in question([Source("One:", left)])


def test_an_edit_inside_a_line_is_looked_for_inside_lines(tmp_path):
    (tmp_path / "m.py").write_text("go(total, 1)\n", encoding="utf-8")
    kept = refused_edits(tmp_path, [{"path": "m.py", "old": "total", "new": "summe"}, X])
    (tmp_path / "m.py").write_text("go(total, 2, 3)\n", encoding="utf-8")
    assert [tuple(p)[:3] for p in open_places(tmp_path, kept)] == [("m.py", 1, "total")]


@pytest.mark.parametrize("made, still", [
    ({"path": "m.py", "old": "a()", "new": "z()"}, 0), ({"path": "m.py", "old": "# call\na()", "new": "a()"}, 1),
    ({"path": "n.py", "old": "a()", "new": "z()"}, 1), ({"path": "m.py", "old": "b()", "new": "z()"}, 1),
    ({"path": "m.py", "old": "c()", "new": "a()"}, 0), ({"path": "m.py", "old": "b()", "new": "a()"}, 1)],
    ids=["the same text", "a longer text that keeps it", "another file", "another text", "the way back", "the step before"])
def test_which_edit_a_made_one_stands_for(tmp_path, made, still):
    for name in ("m.py", "n.py"):
        (tmp_path / name).write_text("# call\na()\nb()\n", encoding="utf-8")
    kept = refused_edits(tmp_path, [{"path": "m.py", "old": "a()", "new": "c()"}, X])
    assert len(kept) == 1 and len(left_open.without_made(tmp_path, kept, [made])) == still


def test_one_of_two_equal_places_changed_in_a_file_written_whole_is_only_asked_about(tmp_path):
    (tmp_path / "m.txt").write_text("a = total\nb = 1\na = total\n", encoding="utf-8")
    kept = refused_edits(tmp_path, [{"path": "m.txt", "old": "a = total", "new": "a = sum"}, X])
    assert [(p.line, p.sure) for p in open_places(tmp_path, kept)] == [(1, True)]
    (tmp_path / "m.txt").write_text("a = sum\nb = 1\na = total\n", encoding="utf-8")
    assert [(p.line, p.sure) for p in open_places(tmp_path, kept)] == [(3, False)]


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
    {"path": 3, "old": "a", "new": "b"}, {"path": "m.py"}, "text", None])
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
    read, real = [], left_open._file
    monkeypatch.setattr(left_open, "_file", lambda cwd, path: read.append(path) or real(cwd, path))
    kept = refused_edits(tmp_path, [{"path": "m.py", "old": f"line_{i}", "new": "z"} for i in range(20)])
    assert len(open_places(tmp_path, kept)) == 20 and read == ["m.py", "m.py"]


def test_the_place_is_the_one_the_edit_tool_would_change(tmp_path):
    (tmp_path / "m.py").write_text("x = 1\nsubtotal = 2\ntotal = 3\n", encoding="utf-8")
    assert _open(tmp_path, {"path": "m.py", "old": "total", "new": "sum"}, X) == [("m.py", 2, "total")]
    assert _open(tmp_path, {"path": "m.py", "old": "total = 3", "new": "sum = 3"}, X) == [("m.py", 3, "total = 3")]
