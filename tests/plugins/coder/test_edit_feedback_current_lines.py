# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder's file tools tell the model about a file with many broken
lines: an edit shows the changed lines as they now read, a miss names the line
of `old` that is not in the file, a rewrite that keeps an old error is not told
it did not cause it, and the failing lines are counted in full."""

from __future__ import annotations

from localm.plugins.coder.tools.files import (
    _failing_lines_note, tool_edit_file, tool_edit_files, tool_patch_file,
    tool_search_replace, tool_write_file)

# A tkinter-style class whose `self.` lost its dot on many lines, block
# openers included, with Windows line ends.
_LINES = ["class Game:", "    def __init__(self, root):", "        self.root = root"]
_LINES += [f"        self button{i} = root" for i in range(12)]
_LINES += ["        if self over:", "            self status = 'done'",
           "    def start(self):", "        self quit = self.root.quit", ""]
BROKEN = "\n".join(_LINES)


def _project(tmp_path):
    (tmp_path / "game.py").write_text(BROKEN, encoding="utf-8", newline="\r\n")
    return tmp_path


def test_an_edit_shows_the_changed_line_as_it_now_reads(tmp_path):
    out = tool_edit_file(_project(tmp_path), "game.py",
                         "        self quit = self.root.quit",
                         "        self.quit = self.root.quit").output
    assert "game.py now reads" in out
    assert "  19:         self.quit = self.root.quit" in out


def test_a_patch_and_a_multi_edit_show_their_changed_lines(tmp_path):
    cwd = _project(tmp_path)
    out = tool_patch_file(cwd, "game.py",
                          "@@ -4,1 +4,1 @@\n-        self button0 = root\n"
                          "+        self.button0 = root\n").output
    assert "   4:         self.button0 = root" in out
    out = tool_edit_files(cwd, [{"path": "game.py", "old": "        self button1 = root",
                                 "new": "        self.button1 = root"}]).output
    assert "   5:         self.button1 = root" in out


def test_a_miss_names_the_line_of_old_that_is_not_in_the_file(tmp_path):
    cwd = _project(tmp_path)
    tool_edit_file(cwd, "game.py", "        self quit = self.root.quit",
                   "        self.quit = self.root.quit")
    stale = "    def start(self):\n        self quit = self.root.quit"
    result = tool_edit_file(cwd, "game.py", stale, "    def start(self):\n        pass")
    assert not result.ok
    assert "This line of `old` is not in the file: `self quit = self.root.quit`" in result.output
    assert "The file has, at line 19: `self.quit = self.root.quit`" in result.output


def test_a_rewrite_that_keeps_an_old_error_is_told_its_content_has_it(tmp_path):
    cwd = _project(tmp_path)
    out = tool_write_file(cwd, "game.py", BROKEN.replace("self button0", "self.button0")).output
    assert "did not cause it" not in out
    assert "the content you wrote still has it" in out


def test_every_failing_line_is_counted_with_a_regex_hint(tmp_path):
    note = _failing_lines_note(tmp_path / "game.py", BROKEN)
    assert "the first 8 of 15 lines that do not parse" in note
    assert "one search_replace call" in note and "`glob` is game.py" in note


def test_a_search_replace_shows_its_lines_and_what_still_does_not_parse(tmp_path):
    cwd = _project(tmp_path)
    result = tool_search_replace(cwd, r"self (button\d+)", r"self.\1", glob="game.py")
    assert "game.py now reads" in result.output
    assert "   4:         self.button0 = root" in result.output
    assert "[syntax check]" in result.output
    assert "self over" in result.output
    assert result.changes is not None and len(result.changes) == 1


def test_a_search_replace_that_fixes_every_line_reports_no_syntax_error(tmp_path):
    cwd = _project(tmp_path)
    result = tool_search_replace(cwd, r"self ([a-z])", r"self.\1", glob="game.py")
    assert "[syntax check]" not in result.output
    assert "  19:         self.quit = self.root.quit" in result.output


def test_a_search_replace_keeps_its_changes_past_a_test_count_note(tmp_path):
    body = "".join(f"def test_{i}():\n    assert True\n\n" for i in range(4))
    (tmp_path / "test_x.py").write_text(body, encoding="utf-8")
    result = tool_search_replace(tmp_path, r"def test_([123])", r"def helper_\1",
                                 glob="test_x.py")
    assert "[test count]" in result.output
    assert result.changes is not None and len(result.changes) == 1


def test_a_search_replace_keeps_its_changes_past_the_linter_block(tmp_path, monkeypatch):
    from localm.plugins.coder.tools import files
    monkeypatch.setattr(files, "run_diagnostics",
                        lambda cwd, paths: "[ruff] 1 issue(s):\n  game.py:1:1 F401")
    cwd = _project(tmp_path)
    result = tool_search_replace(cwd, r"self ([a-z])", r"self.\1", glob="game.py")
    assert "[ruff] 1 issue(s)" in result.output
    assert result.changes is not None and len(result.changes) == 1
