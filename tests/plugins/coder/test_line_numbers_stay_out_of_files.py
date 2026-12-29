# SPDX-License-Identifier: AGPL-3.0-or-later
"""A line number of LocaLM's own answers never lands in a file by mistake: every writing tool, in a real session.
A person's own tables, lists and listings are written as they are."""

from __future__ import annotations

import json
import time

import pytest

from localm.plugins.coder.line_numbers import in_wanted, left_in, shown_lines
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import SESSIONS, _run
from tests.plugins.coder.test_cut_off_reasons_and_head_fragments import _agent as _in_format
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _replies_were, _texts, _xml

_TEXT = "alpha\nbeta\ngamma\ndelta\n"
_NUMBERED = "1\talpha\n2\tbeta\n3\tnew\n4\tdelta\n"
_JS = "function f(x) {\n    return x;\n}\n"
_REFUSED = "begin with their line number"
_GREP = _xml("grep", pattern="beta|gamma", path="n.txt")
_READ = _xml("read_file", path="n.txt")
_CELL = json.dumps({"cells": [{"cell_type": "code", "source": ["x"], "metadata": {}, "outputs": [], "execution_count": None}],
                    "metadata": {}, "nbformat": 4, "nbformat_minor": 5})


def _session(tmp_path, calls, files=None, ask="change n.txt", **kwargs):
    for name, text in {"n.txt": _TEXT, **(files or {})}.items():
        (tmp_path / name).write_bytes(text.encode("utf-8"))
    agent = _agent(tmp_path, _Backend([*calls, "Done."]), on_event=kwargs.pop("on_event", lambda e: None), **kwargs)
    agent.run_task(ask)
    return agent, "\n".join(_texts(agent, "user"))


def _text(path):
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


_WRONG = {
    "write_file": (_READ, _xml("write_file", path="n.txt", content=_NUMBERED)),
    "write_file, as grep writes them": (_READ, _xml("write_file", path="n.txt", content="   1: alpha\n   2: beta\n   3: new\n   4: delta\n")),
    "edit_file": (_READ, _xml("edit_file", path="n.txt", old="beta", new="2\tnew")),
    "edit_file, expected lines too": (_READ, _xml("edit_file", path="n.txt", old="2\tbeta\n3\tgamma", new="2\tbeta\n3\tnew")),
    "edit_files": (_READ, _xml("edit_files", edits=[{"path": "n.txt", "old": "alpha", "new": "first"},
                                                   {"path": "n.txt", "old": "gamma", "new": "   3: new"}])),
    "patch_file": (_READ, _xml("patch_file", path="n.txt", diff="@@ -1,3 +1,3 @@\n alpha\n-beta\n+2\tnew\n gamma\n")),
    "patch_file, expected lines too": (_READ, _xml("patch_file", path="n.txt", diff="--- a/n.txt\n+++ b/n.txt\n@@ -1,3 +1,3 @@\n 1\talpha\n-2\tbeta\n+2\tnew\n 3\tgamma\n")),
    "search_replace": (_GREP, _xml("search_replace", pattern="^delta$", replacement="   2: beta", glob="n.txt")),
    "search_replace, a changed line": (_GREP, _xml("search_replace", pattern="^beta$", replacement="   2: beta and more", glob="n.txt")),
    "search_replace, a tab in letters": (_READ, _xml("search_replace", pattern="^beta$", replacement="2\\tbeta2", glob="n.txt")),
    "edit_file, behind the indentation": (_xml("read_file", path="m.js"), _xml("edit_file", path="m.js", old="return x;", new="   2: return x + 1;")),
    "search_replace, behind the indentation": (_xml("read_file", path="m.js"), _xml("search_replace", pattern="return x;", replacement="   2: return x + 1;", glob="*.js")),
    "patch_file, behind the indentation": (_xml("read_file", path="m.js"), _xml(
        "patch_file", path="m.js", diff="@@ -1,3 +1,3 @@\n function f(x) {\n-    return x;\n+    2\treturn x + 1;\n }\n")),
    "edit_files, half of the numbers unknown": (_READ, _xml("edit_files", edits=[
        {"path": "n.txt", "old": "alpha", "new": "7\tseven"}, {"path": "n.txt", "old": "gamma", "new": "3\tnew"}])),
    "edit_files, an unknown number before it": (_READ, _xml("edit_files", edits=[
        {"path": "n.txt", "old": "alpha", "new": "7\tseven"}, {"path": "n.txt", "old": "gamma", "new": "3\tnew"}, {"path": "n.txt", "old": "delta", "new": "4\tlast"}])),
    "edit_notebook_cell": (_GREP, _xml("edit_notebook_cell", path="n.ipynb", cell_index=0, source="   2: beta\n   3: gamma")),
}


@pytest.mark.parametrize("patch_mode", [False, True], ids=["", "patch mode"])
@pytest.mark.parametrize("tool", _WRONG)
def test_no_tool_writes_a_line_number_into_a_file(tmp_path, tool, patch_mode):
    calls, files = _WRONG[tool], {"n.ipynb": _CELL, "m.js": _JS}
    for name, text in {"n.txt": _TEXT, **files}.items():
        (tmp_path / name).write_bytes(text.encode("utf-8"))
    agent = _agent(tmp_path, _Backend([*calls, "Done."]), on_event=lambda e: None)
    agent.patch_mode = patch_mode
    agent.run_task("change n.txt")
    assert _REFUSED in "\n".join(_texts(agent, "user"))
    assert (_text(tmp_path / "n.txt"), _text(tmp_path / "n.ipynb"), _text(tmp_path / "m.js")) == (_TEXT, _CELL, _JS)
    assert not agent._patch_overlay.has_changes()


@pytest.mark.parametrize("text", ["   2: beta\n   3: gamma\n", "   2: beta\n   3: \n   4: \n", "   2: BETA\n   3: gammas\n", "   2: beta\r\n   3: gamma\r\n"],
                         ids=["as shown", "with empty lines", "changed", "with CR LF"])
def test_the_lines_of_a_search_copied_into_a_new_file_are_refused(tmp_path, text):
    _agent_, said = _session(tmp_path, [_GREP, _xml("write_file", path="part.md", content=text)])
    assert _REFUSED in said and not (tmp_path / "part.md").exists()


def test_the_same_call_once_more_is_refused_once_more(tmp_path):
    write = _xml("write_file", path="n.txt", content=_NUMBERED)
    _agent_, said = _session(tmp_path, [_READ, write, write])
    assert said.count(_REFUSED) == 2 and _text(tmp_path / "n.txt") == _TEXT


@pytest.mark.parametrize("flag, written", [(True, True), ("true", True), (False, False), ("false", False)])
def test_a_person_who_wants_the_numbers_gets_them(tmp_path, flag, written):
    _agent_, said = _session(tmp_path, [_READ, _xml("write_file", path="n.txt", content=_NUMBERED, keep_numbers=flag)])
    assert _text(tmp_path / "n.txt") == (_NUMBERED if written else _TEXT) and (_REFUSED in said) is not written


def test_nobody_is_asked_about_a_call_that_is_refused_and_the_page_is_told_why(tmp_path):
    asked, events = [], []
    _session(tmp_path, [_READ, _xml("edit_file", path="n.txt", old="beta", new="2\tnew")], auto_approve=False,
             confirm_handler=lambda call: asked.append(call) or True, on_event=events.append)
    ends = [event for event in events if (event.get("why") or {}).get("code") == "line_numbers"]
    assert asked == [] and len(ends) == 1


def test_a_write_that_was_cut_off_is_judged_whole_and_can_be_sent_again(tmp_path):
    agent = _in_format(tmp_path, *SESSIONS[0])
    _replies_were(agent.backend)
    (tmp_path / "n.txt").write_bytes(_TEXT.encode())
    whole = "alpha\nbeta\nnew\ndelta\n"
    cut = _xml("write_file", path="n.txt", content=whole)
    _run(agent, "change n.txt", [_READ, (cut[:cut.index("ew")], "length"),
                                 _xml("write_file", path="n.txt", start_line=3, content="3\tnew\ndelta\n"),
                                 _xml("write_file", path="n.txt", start_line=1, content=whole), "Done."])
    assert "with start_line 1, without the numbers" in "\n".join(_texts(agent, "user"))
    assert _text(tmp_path / "n.txt") == whole


_TABLE = "1\tAnna\n2\tBen\n3\tCem\n"
_OWN = {
    "a table with ids": ([], "b.tsv", _TABLE),
    "a table copied from a file": ([_xml("read_file", path="a.tsv")], "b.tsv", _TABLE),
    "a table copied out of a search, without the numbers of the search": ([_xml("grep", pattern="n", path="a.tsv")], "b.tsv", "1\tAnna\n2\tBen\n"),
    "a table that is changed": ([_xml("read_file", path="a.tsv")], "a.tsv", _TABLE.replace("Ben", "Bob")),
    "a list": ([_READ], "todo.md", "1: buy\n2: cook\n"),
    "keys": ([_READ], "codes.yaml", "codes:\n  200: ok\n  404: not found\n"),
    "a dictionary": ([_READ], "d.py", "D = {\n    1: 'a',\n    2: 'b',\n}\n"),
    "BASIC": ([_READ], "a.bas", "10 PRINT 1\n20 GOTO 10\n"),
    "a listing": ([_READ], "a.lst", "0040: mov\n0044: ret\n"),
}


@pytest.mark.parametrize("what", _OWN)
def test_a_persons_own_numbers_are_written(tmp_path, what):
    before, name, text = _OWN[what]
    _agent_, said = _session(tmp_path, [*before, _xml("write_file", path=name, content=text)], {"a.tsv": _TABLE},
                             ask=f"Write {name} with exactly these lines:\n{text}")
    assert _text(tmp_path / name) == text and _REFUSED not in said


def test_a_row_more_in_a_table_is_written(tmp_path):
    _session(tmp_path, [_xml("read_file", path="a.tsv"), _xml("edit_file", path="a.tsv", old="3\tCem\n", new="3\tCem\n4\tDea\n")], {"a.tsv": _TABLE})
    assert _text(tmp_path / "a.tsv") == _TABLE + "4\tDea\n"


def test_a_table_with_ids_loses_only_the_numbers_of_the_search(tmp_path):
    """Most lines were shown so, one was not: the whole call is refused, and without the numbers it is written."""
    grep = _xml("grep", pattern="n", path="a.tsv")
    mixed = _xml("write_file", path="b.tsv", content="   1: 1\tAnna\n   2: 2\tBen\n   3: total\n")
    _agent_, said = _session(tmp_path, [grep, mixed, _xml("write_file", path="b.tsv", content="1\tAnna\n2\tBen\ntotal\n")], {"a.tsv": _TABLE})
    assert said.count(_REFUSED) == 1 and _text(tmp_path / "b.tsv") == "1\tAnna\n2\tBen\ntotal\n"


@pytest.mark.parametrize("glob", ["/*.py", ".", "//nohost/share/x"])
def test_the_tool_answers_for_a_glob_it_cannot_use(tmp_path, glob):
    _agent_, said = _session(tmp_path, [_READ, _xml("search_replace", pattern="alpha", replacement="2\tx", glob=glob)])
    assert '<tool_result name="search_replace" status="error">' in said and _REFUSED not in said and _text(tmp_path / "n.txt") == _TEXT


@pytest.mark.parametrize("notebook", ["[" * 100_000, '{"cells": {"a": {}}}', '{"cells": 3}', "[]", "no JSON"],
                         ids=["too deep", "cells by name", "a number", "a list", "text"])
def test_the_tool_answers_for_a_notebook_that_is_none(tmp_path, notebook):
    _agent_, said = _session(tmp_path, [_GREP, _xml("edit_notebook_cell", path="n.ipynb", cell_index=0, source="   2: beta")], {"n.ipynb": notebook})
    assert '<tool_result name="edit_notebook_cell" status="error">' in said and _REFUSED not in said and _text(tmp_path / "n.ipynb") == notebook


def test_a_dry_run_is_not_judged(tmp_path):
    _agent_, said = _session(tmp_path, [_READ, _xml("search_replace", pattern="^beta$", replacement="2\tbeta2", glob="n.txt", dry_run=True)])
    assert "[dry-run] Would replace 1 match" in said and _REFUSED not in said


@pytest.mark.parametrize("text", [_TABLE, _TABLE.replace("\n", "s\n"), _TABLE.replace("Ben", "Christina")])
def test_a_table_read_back_from_kept_output_is_written(tmp_path, text):
    """read_output puts its own number before the id: only a row with both numbers is a copy of the answer."""
    agent = _agent(tmp_path, _Backend([_xml("write_file", path="b.tsv", content=text), "Done."]), on_event=lambda e: None)
    rows = "".join(f"{n}\t{row}\n" for n, row in enumerate(_TABLE.splitlines(), 1))
    agent._messages.append({"role": "user", "content": f'<tool_result name="read_output" status="ok">\n[lines 1-3 of o1 (3 lines), from run_shell]\n{rows}</tool_result>'})
    agent.run_task("write b.tsv")
    assert _text(tmp_path / "b.tsv") == text


@pytest.mark.parametrize("before, old, new", [
    ("1,Anna\n2,Ben\n", "1,Anna\n2,Ben", "1\tAnna\n2\tBen"), ("3,Anna\n1,Annb\n2,Anne\n", "3,Anna\n1,Annb\n2,Anne", "1\tAnnb\n2\tAnne\n3\tAnna"), ("ports:\n" + "# c\n" * 8, "ports:\n" + "# c\n" * 8, "ports:\n" + "# c\n" * 8 + "  10: metrics\n")])
def test_a_persons_number_that_happens_to_be_that_of_its_line_is_written(tmp_path, before, old, new):
    _session(tmp_path, [_xml("read_file", path="own.txt"), _xml("edit_file", path="own.txt", old=old, new=new)], {"own.txt": before})
    assert _text(tmp_path / "own.txt") == before.replace(old, new)


def _shown(*lines):
    return lambda: shown_lines(['<tool_result name="edit_file" status="ok">\n' + "\n".join(lines) + "\n</tool_result>"])


@pytest.mark.parametrize("before, after, shown, found", [
    ("a\nb\n", "a\n2\tX\n", (), "2\tX"), ("a\nb\n", "a\n   2: X\n", (), "   2: X"), ("a\nb\n", "a\n  2: X\n", (), ""),
    ("n\nm\na\nb\n", "n\nm\na\n2\tX\n", ("2\tb",), "2\tX"), ("n\nm\na\nb\n", "n\nm\na\n2\tX\n", (), ""),
    ("", "1\ta\n", (), ""), ("", "1\ta\n", ("1\ta",), "1\ta"), ("", "", (), ""), ("a\n", "", (), ""), ("\n\n", "x\n2\ty\n", (), ""),
    ("a\nb\nc\n", "a\n2\tb\n7\tq\n9\tr\n", (), ""), ("", "3\treturn x + 1\n", ("3\treturn x",), "3\treturn x + 1"), ("", "3\tcook\n", ("3\treturn x",), ""), ("1\ta\n2\tb\n", "1\ta\n2\tX\n", ("2\t2\tb",), ""), ("1\ta\n2\tb\nc\n", "1\ta\n2\tb\n3\tcc\n", ("3\tc",), "3\tcc"), ("a\n", "a\n12345678\tx\n", (), "")])
def test_which_lines_count(before, after, shown, found):
    assert left_in(before, after, _shown(*shown)) == found


def test_a_line_is_compared_with_what_was_shown_last_with_its_number():
    others = {f"something else {n}": None for n in range(20)}
    assert left_in("", "3\treturn x + 1\n", lambda: {"3\t": {**others, "return x": None}}) == "3\treturn x + 1"
    assert left_in("", "3\treturn x + 1\n", lambda: {"3\t": {"return x": None, **others}}) == ""


def test_only_answers_that_number_lines_are_known_and_only_when_asked_for():
    block = '<tool_result name="{}" status="ok">\n{}\n</tool_result>'
    said = [block.format("grep", "## a\n→    7: x\n     8: y"), "5\tdictated", block.format("read_file", "1\tid"), block.format("read_output", "3\t4\tz"),
            block.format("read_output", "[lines 1-1 of o1 (1 lines), from grep]\n12\t→    9: k")]
    assert {head: list(texts) for head, texts in shown_lines(said).items()} == {
        "   7: ": ["x"], "   8: ": ["y"], "3\t": ["4\tz"], "12\t": ["→    9: k"], "   9: ": ["k"]}

    def never():
        raise AssertionError("the conversation was read for a plain change")
    assert left_in("a\nb\n", "a\nc\n", never) == "" and in_wanted("a\nc", "a\nb\n", never) == ""


@pytest.mark.parametrize("changed", [lambda line: line, lambda line: line.replace("abc", "xyz", 1), lambda line: "q" * 90], ids=["the same", "changed", "others"])
def test_a_long_file_and_a_long_conversation_are_judged_in_no_time(changed):
    old = [f"line {n} " + "abcdefgh " * 20 for n in range(20_000)]
    began = time.process_time()
    assert left_in("\n".join(old), "\n".join(f"{n}\t{changed(line)}" for n, line in enumerate(old, 1)), dict).startswith("1\t")
    many = {f"{n}\t": dict.fromkeys(f"another {k} text" for k in range(3000)) for n in range(1, 201)}
    assert left_in("", "\n".join(f"{n}\t{line}" for n, line in enumerate(old[:200], 1)), lambda: many) == ""
    assert time.process_time() - began < 8
