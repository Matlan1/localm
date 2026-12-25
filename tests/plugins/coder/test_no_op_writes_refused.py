# SPDX-License-Identifier: AGPL-3.0-or-later
"""A write, patch or search_replace that would leave every file as it was is
refused with "nothing changed", like an edit_file whose old and new text are
identical, so the model cannot count it as a change it made."""

from __future__ import annotations

import os

from localm.plugins.coder.tools import files

_TEXT = "x = 1\ny = 2\n"


def _project(tmp_path):
    (tmp_path / "a.py").write_text(_TEXT, encoding="utf-8")
    return tmp_path


def test_writing_the_content_a_file_already_holds_is_refused(tmp_path):
    cwd = _project(tmp_path)
    result = files.tool_write_file(cwd, "a.py", _TEXT)
    assert not result.ok
    assert "already holds exactly this content: nothing changed" in result.output
    assert files.write_call_refusal(cwd, {"path": "a.py", "content": _TEXT})


def test_a_write_that_changes_the_file_still_runs(tmp_path):
    cwd = _project(tmp_path)
    assert files.tool_write_file(cwd, "a.py", "x = 2\n").ok
    assert (cwd / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    assert files.tool_write_file(cwd, "empty.py", "").ok


def test_a_patch_that_changes_nothing_is_refused(tmp_path):
    cwd = _project(tmp_path)
    diff = "--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,2 @@\n x = 1\n y = 2\n"
    result = files.tool_patch_file(cwd, "a.py", diff)
    assert not result.ok
    assert "the patch changes nothing in a.py" in result.output
    assert files.patch_call_refusal(cwd, {"path": "a.py", "diff": diff})


def test_a_search_replace_that_gives_the_same_text_is_refused(tmp_path):
    cwd = _project(tmp_path)
    result = files.tool_search_replace(cwd, "x = 1", "x = 1", glob="*.py")
    assert not result.ok
    assert "changed nothing" in result.output and "a.py" in result.output
    assert (cwd / "a.py").read_text(encoding="utf-8") == _TEXT


def test_a_search_replace_that_changes_one_file_reports_only_that_file(tmp_path):
    cwd = _project(tmp_path)
    (cwd / "b.py").write_text("y = 2\n", encoding="utf-8")
    result = files.tool_search_replace(cwd, r"y = \d", "y = 2", glob="*.py")
    assert not result.ok
    result = files.tool_search_replace(cwd, "x = 1", "x = 5", glob="*.py")
    assert result.ok and "a.py" in result.output and "b.py" not in result.output


def test_a_write_keeps_the_line_endings_of_the_file_so_it_changes_nothing(tmp_path):
    other_endings = b"a\r\nb\r\n" if os.linesep == "\n" else b"a\nb\n"
    (tmp_path / "a.txt").write_bytes(other_endings)
    result = files.tool_write_file(tmp_path, "a.txt", "a\nb\n")
    assert not result.ok and "nothing changed" in result.output
    assert (tmp_path / "a.txt").read_bytes() == other_endings
