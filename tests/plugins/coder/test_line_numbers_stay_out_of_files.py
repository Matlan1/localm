# SPDX-License-Identifier: AGPL-3.0-or-later
"""A line number of LocaLM's own answers never lands in a file by mistake: every writing tool, in a real session.
A person's own tables, lists and listings are written as they are."""

from __future__ import annotations

import json

import pytest

from localm.plugins.coder.line_numbers import in_wanted, left_in, shown_lines
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml

_TEXT = "alpha\nbeta\ngamma\ndelta\n"
_NUMBERED = "1\talpha\n2\tbeta\n3\tnew\n4\tdelta\n"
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
    "edit_notebook_cell": (_GREP, _xml("edit_notebook_cell", path="n.ipynb", cell_index=0, source="   2: beta\n   3: gamma")),
}


@pytest.mark.parametrize("patch_mode", [False, True], ids=["", "patch mode"])
@pytest.mark.parametrize("tool", _WRONG)
def test_no_tool_writes_a_line_number_into_a_file(tmp_path, tool, patch_mode):
    calls, files = _WRONG[tool], {"n.ipynb": _CELL}
    for name, text in {"n.txt": _TEXT, **files}.items():
        (tmp_path / name).write_bytes(text.encode("utf-8"))
    agent = _agent(tmp_path, _Backend([*calls, "Done."]), on_event=lambda e: None)
    agent.patch_mode = patch_mode
    agent.run_task("change n.txt")
    assert _REFUSED in "\n".join(_texts(agent, "user"))
    assert _text(tmp_path / "n.txt") == _TEXT and _text(tmp_path / "n.ipynb") == _CELL
    assert not agent._patch_overlay.has_changes()


def test_the_lines_of_a_search_copied_into_a_new_file_are_refused(tmp_path):
    _agent_, said = _session(tmp_path, [_GREP, _xml("write_file", path="part.md", content="   2: beta\n   3: gamma\n")])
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
    from localm.plugins.coder.agent import cut_writes
    agent = _agent(tmp_path, _Backend([
        _READ, _xml("write_file", path="n.txt", content="3\tnew\ndelta\n", start_line=3),
        _xml("write_file", path="n.txt", content="alpha\nbeta\nnew\ndelta\n", start_line=1), "Done."]), on_event=lambda e: None)
    (tmp_path / "n.txt").write_bytes(_TEXT.encode())
    agent._kept_writes = {cut_writes.path_key("n.txt"): cut_writes.Kept(text="alpha\nbeta\n")}
    agent.run_task("change n.txt")
    assert "with start_line 1, without the numbers" in "\n".join(_texts(agent, "user"))
    assert _text(tmp_path / "n.txt") == "alpha\nbeta\nnew\ndelta\n"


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


@pytest.mark.parametrize("before, after, shown, found", [
    ("a\nb\n", "a\n2\tX\n", (), "2\tX"), ("a\nb\n", "a\n   2: X\n", (), "   2: X"), ("a\nb\n", "a\n  2: X\n", (), ""),
    ("n\nm\na\nb\n", "n\nm\na\n2\tX\n", ("2\tb",), "2\tX"), ("n\nm\na\nb\n", "n\nm\na\n2\tX\n", (), ""),
    ("", "1\ta\n", (), ""), ("", "1\ta\n", ("1\ta",), "1\ta"), ("", "", (), ""), ("a\n", "", (), ""), ("\n\n", "x\n2\ty\n", (), ""),
    ("a\nb\nc\n", "a\n2\tb\n7\tq\n9\tr\n", (), ""), ("1\ta\n2\tb\n", "1\ta\n2\tX\n", ("2\tb",), ""), ("a\n", "a\n12345678\tx\n", (), "")])
def test_which_lines_count(before, after, shown, found):
    assert left_in(before, after, lambda: set(shown)) == found


def test_only_answers_that_number_lines_are_known_and_only_when_asked_for():
    block = '<tool_result name="{}" status="ok">\n{}\n</tool_result>'
    said = [block.format("grep", "## a\n→    7: x\n     8: y"), "5\tdictated", block.format("read_file", "1\tid"), block.format("read_output", "3\tz")]
    assert shown_lines(said) == {"   7: x", "   8: y", "3\tz"}

    def never():
        raise AssertionError("the conversation was read for a plain change")
    assert left_in("a\nb\n", "a\nc\n", never) == "" and in_wanted("a\nc", "a\nb\n", never) == ""


def test_a_long_file_is_judged_in_no_time():
    import time
    text = "".join(f"line {n}\n" for n in range(20_000))
    began = time.process_time()
    assert left_in(text, "".join(f"{n}\t{line}\n" for n, line in enumerate(text.splitlines(), 1)), set) == "1\tline 0"
    assert time.process_time() - began < 3
