# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every answer of the coder gives a line of a file the same number: only a line feed, a carriage return or both end a line."""

from __future__ import annotations

import pytest

from localm import textfile
from localm.plugins.coder.diffutil import unified_diff_lines
from localm.plugins.coder.run_baseline import added_line_numbers
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _texts, _xml


def _session(tmp_path, calls, files):
    for name, text in files.items():
        (tmp_path / name).write_bytes(text.encode("utf-8"))
    agent = _agent(tmp_path, _Backend([*calls, "Done."]), on_event=lambda e: None)
    agent.run_task("change the file")
    return "\n".join(_texts(agent, "user"))


@pytest.mark.parametrize("text, lines", [
    ("a\nb\n", ["a\n", "b\n"]), ("a\nb", ["a\n", "b"]), ("a\r\n\r\nb\r\n", ["a\r\n", "\r\n", "b\r\n"]), ("a\rb\n\r", ["a\r", "b\n", "\r"]), ("\n", ["\n"]), ("", []),
    ("a\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029b\nc", ["a\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029b\n", "c"])],
    ids=["lines", "no line end", "CR LF", "CR", "an empty line", "empty", "other separators"])
def test_only_a_line_feed_and_a_carriage_return_end_a_line(text, lines):
    assert textfile.lines(text, keepends=True) == lines
    assert textfile.lines(text) == [line.rstrip("\r\n") for line in lines]


def test_every_answer_gives_a_line_the_same_number(tmp_path):
    source = "a = 1\n\x0c\ndef f():\n    return 'x\u2028y\x85z'\n\n\ndef g():\n    return f()\n"
    said = {name: _session(tmp_path, [_xml(name, **args)], {"s.py": source}) for name, args in (
        ("read_file", {"path": "s.py", "offset": 7, "limit": 1}), ("grep", {"pattern": "def g", "path": "s.py"}),
        ("outline_file", {"path": "s.py"}), ("find_references", {"symbol": "f"}))}
    assert "<lines>7-7 of 8</lines>\n<content>\ndef g():\n" in said["read_file"] and "7: def g():" in said["grep"]
    assert "L3-4  def f()" in said["outline_file"] and "L7-8  def g()" in said["outline_file"]
    assert "s.py:8 in g: return f()" in said["find_references"] and "s.py:3: def f():" in said["find_references"]


def test_an_outline_by_words_counts_the_same(tmp_path):
    """Lua has no grammar in the outline, so its declarations are found by their words."""
    said = _session(tmp_path, [_xml("outline_file", path="s.lua")], {"s.lua": "-- a\x0cb\u2028c\nfunction go()\n  return 1\nend\n"})
    assert "L2-4" in said and "go" in said


def test_a_missed_edit_and_an_added_line_have_the_same_number(tmp_path):
    before = "a = 1\x0cb\nc = 2\x0cd\nalpha = 1\nbeta = 2\n"
    said = _session(tmp_path, [_xml("edit_file", path="s.txt", old="alpha = 9\nbeta = 9", new="x")], {"s.txt": before})
    assert "   3: alpha = 1\n   4: beta = 2" in said
    assert added_line_numbers(before, before + "new\n") == {5}


def test_the_nearest_line_is_shown_also_when_it_holds_another_separator(tmp_path):
    before = "a = 1\nmsg = 'ab\u2028" + "c" * 60 + "'\nz = 2\n"
    said = _session(tmp_path, [_xml("edit_file", path="s.txt", old="msg = 'ab\u2028" + "c" * 59 + "X'", new="x")], {"s.txt": before})
    assert "   2: msg = 'ab\u2028ccc" in said


def test_a_diff_the_counts_and_an_undo_have_the_lines_of_a_read(tmp_path):
    before = "x = 1\x0c\ny = 2\n"
    assert "".join(unified_diff_lines(before, before.replace("2", "3"), "a", "b")) == "--- a\n+++ b\n@@ -1,2 +1,2 @@\n x = 1\x0c\n-y = 2\n+y = 3\n"
    (tmp_path / "s.txt").write_bytes(before.encode())
    agent = _agent(tmp_path, _Backend([_xml("edit_file", path="s.txt", old="x = 1", new="x = 5"), "Done."]), on_event=lambda e: None)
    agent.run_task("change s.txt")
    assert [(one["added"], one["removed"]) for one in agent.changed_file_stats()] == [(1, 1)]
    assert "(2 lines)" in agent.undo()


def test_a_dash_is_named_with_its_line(tmp_path):
    from localm.plugins.coder.requirements import explicit_findings
    (tmp_path / "s.md").write_bytes("a\x0cb\nc \u2014 d\n".encode("utf-8"))
    found = explicit_findings(tmp_path, "Write s.md. Do not use em dashes.", ["s.md"], start_text=lambda rel: "")
    assert ["s.md:2" in str(one) for one in found] == [True]
