# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coder's file tools tell the model about a file with many broken
lines: an edit shows the changed lines as they now read, a miss names the line
of `old` that is not in the file, a rewrite that keeps an old error is not told
it did not cause it, and the failing lines are counted in full."""

from __future__ import annotations

from pathlib import Path

from localm.plugins.coder.tools.files import (
    _failing_lines_note, tool_edit_file, tool_edit_files, tool_patch_file,
    tool_read_file, tool_search_replace, tool_write_file)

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


def test_a_miss_says_that_the_lines_do_not_stand_one_after_the_other(tmp_path):
    (tmp_path / "t.cc").write_text("int main() {\n  assert(c.total() == 0);\n  c.add(1);\n  assert(c.total() == 1);\n}\n",
                                   encoding="utf-8")
    result = tool_edit_file(tmp_path, "t.cc", "assert(c.total() == 0);\nassert(c.total() == 1);", "x")
    assert not result.ok and "is not in the file" not in result.output
    assert "Each line of `old` is in the file, but not one after the other: they are at lines 2, 4." in result.output


def test_lines_that_fit_in_two_places_are_not_called_apart(tmp_path):
    (tmp_path / "t.cc").write_text("  a();\n  b();\nc();\n    a();\n    b();\n", encoding="utf-8")
    result = tool_edit_file(tmp_path, "t.cc", "a();\nb();", "x")
    assert not result.ok and "one after the other" not in result.output and "is not in the file" not in result.output


def test_a_rewrite_that_keeps_an_old_error_is_told_its_content_has_it(tmp_path):
    cwd = _project(tmp_path)
    out = tool_write_file(cwd, "game.py", BROKEN.replace("self button0", "self.button0")).output
    assert "did not cause it" not in out
    assert "the content you wrote still has it" in out


def test_every_failing_line_is_counted_with_a_regex_hint(tmp_path):
    note = _failing_lines_note(tmp_path / "game.py", BROKEN, Path("game.py"))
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
                        lambda cwd, paths, before: "[mistakes] 1 issue(s):\n  game.py:1: F821")
    cwd = _project(tmp_path)
    result = tool_search_replace(cwd, r"self ([a-z])", r"self.\1", glob="game.py")
    assert "[mistakes] 1 issue(s)" in result.output
    assert result.changes is not None and len(result.changes) == 1


def _suggested_call(out):
    import re
    m = re.search(r"`pattern` (.+?) , `replacement` (\S+) and `glob`", out)
    assert m, out
    return m.group(1), m.group(2)


def test_a_write_full_of_lost_dots_is_offered_one_call_that_makes_it_parse(tmp_path):
    out = tool_write_file(tmp_path, "game.py", BROKEN).output
    assert "one call fixes them all" in out
    pattern, replacement = _suggested_call(out)
    result = tool_search_replace(tmp_path, pattern, replacement, glob="game.py")
    assert "[syntax check]" not in result.output
    text = (tmp_path / "game.py").read_text(encoding="utf-8")
    compile(text, "game.py", "exec")
    assert "self.button11 = root" in text and "if self.over:" in text


def test_the_offered_call_leaves_a_keyword_after_the_name_alone(tmp_path):
    source = BROKEN + "    def other(self, a):\n        return self if a else None\n"
    out = tool_write_file(tmp_path, "game.py", source).output
    pattern, replacement = _suggested_call(out)
    tool_search_replace(tmp_path, pattern, replacement, glob="game.py")
    text = (tmp_path / "game.py").read_text(encoding="utf-8")
    compile(text, "game.py", "exec")
    assert "return self if a else None" in text


def test_no_call_is_offered_when_the_lines_fail_another_way(tmp_path):
    source = "".join(f"def f{i}(:\n    pass\n" for i in range(6))
    out = tool_write_file(tmp_path, "bad.py", source).output
    assert "[syntax check]" in out
    assert "one call fixes them all" not in out


def test_reading_a_file_full_of_lost_dots_offers_the_call(tmp_path):
    out = tool_read_file(_project(tmp_path), "game.py").output
    assert "[syntax check] game.py does not parse" in out
    assert "one call fixes them all" in out


def test_the_offered_call_repairs_chained_names_and_leaves_strings_alone(tmp_path):
    source = (BROKEN + "    def end(self):\n"
              "        self label = \"Player X wins\"\n"
              "        self button = Button(command=self root quit)\n")
    out = tool_write_file(tmp_path, "game.py", source).output
    pattern, replacement = _suggested_call(out)
    tool_search_replace(tmp_path, pattern, replacement, glob="game.py")
    text = (tmp_path / "game.py").read_text(encoding="utf-8")
    compile(text, "game.py", "exec")
    assert '"Player X wins"' in text
    assert "command=self.root.quit" in text


def test_no_call_is_offered_that_would_change_a_string(tmp_path):
    source = BROKEN + "    def say(self):\n        return \"self destruct now\"\n"
    out = tool_write_file(tmp_path, "game.py", source).output
    assert "[syntax check]" in out
    assert "one call fixes them all" not in out


def test_no_call_is_offered_that_would_change_a_comment(tmp_path):
    source = BROKEN + "    def say(self):\n        # the self test below\n        return 1\n"
    out = tool_write_file(tmp_path, "game.py", source).output
    assert "[syntax check]" in out
    assert "one call fixes them all" not in out


def test_no_call_is_offered_that_would_change_a_trailing_comment(tmp_path):
    source = BROKEN.replace("self status = 'done'", "self status = 'done'  # self check")
    out = tool_write_file(tmp_path, "game.py", source).output
    assert "[syntax check]" in out
    assert "one call fixes them all" not in out


def test_a_comment_on_a_failing_line_names_no_candidate(tmp_path):
    from localm.plugins.coder.tools.files import _dot_repair
    source = "def f():\n    x = 1  # note value\n    y = 2  # note value\n"
    assert _dot_repair(source, [(2, "    x = 1  # note value"),
                                (3, "    y = 2  # note value")]) is None


def test_the_offered_call_names_a_file_below_the_project_root_by_its_path(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "game.py").write_text(BROKEN, encoding="utf-8")
    out = tool_read_file(tmp_path, "pkg/game.py").output
    assert "`glob` pkg/game.py," in out
    pattern, replacement = _suggested_call(out)
    tool_search_replace(tmp_path, pattern, replacement, glob="pkg/game.py")
    compile((tmp_path / "pkg" / "game.py").read_text(encoding="utf-8"), "game.py", "exec")


def test_lines_that_each_lost_two_dots_are_offered_the_call(tmp_path):
    source = "class A:\n    def f(self):\n" + "".join(
        f"        self root title({i})\n" for i in range(6))
    out = tool_write_file(tmp_path, "chain.py", source).output
    pattern, replacement = _suggested_call(out)
    tool_search_replace(tmp_path, pattern, replacement, glob="chain.py")
    text = (tmp_path / "chain.py").read_text(encoding="utf-8")
    compile(text, "chain.py", "exec")
    assert "self.root.title(5)" in text


def test_no_call_is_offered_for_python_2_print_statements(tmp_path):
    out = tool_write_file(tmp_path, "old.py", "print hello\nprint world\n").output
    assert "[syntax check]" in out
    assert "one call fixes them all" not in out


def test_counting_failing_lines_stops_at_its_parse_budget(monkeypatch):
    from localm.plugins.coder.tools import files
    monkeypatch.setattr(files, "_FAILING_LINES_PARSE_BUDGET", len(BROKEN) * 2)
    note = files._failing_lines_note(Path("game.py"), BROKEN, Path("game.py"))
    assert "the first 7 of at least 7 lines that do not parse" in note


def test_a_search_replace_that_joins_lines_names_them(tmp_path):
    (tmp_path / "j.py").write_text("x = self\ny = 1\nz = 2\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"(self)\s+(\w)", r"\1.\2", glob="j.py").output
    assert "[line breaks] j.py: this replacement joined lines (3 -> 2 lines)" in out
    assert "line 1: `x = self.y = 1`" in out


def test_a_search_replace_that_keeps_every_line_break_is_not_warned(tmp_path):
    (tmp_path / "k.py").write_text("x = self y\nz = 2\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"(self) (\w)", r"\1.\2", glob="k.py").output
    assert "[line breaks]" not in out


def test_a_dry_run_that_would_join_lines_says_so(tmp_path):
    (tmp_path / "j.py").write_text("x = self\ny = 1\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"(self)\s+(\w)", r"\1.\2", glob="j.py",
                              dry_run=True).output
    assert "[line breaks] j.py" in out
    assert (tmp_path / "j.py").read_text(encoding="utf-8") == "x = self\ny = 1\n"


def test_joined_lines_are_not_told_an_old_error_was_not_theirs(tmp_path):
    (tmp_path / "j.py").write_text("a b\nx = self\nreturn_value = 1\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"(self)\s+(\w)", r"\1.\2", glob="j.py").output
    assert "[line breaks] j.py" in out and "[syntax check]" in out
    assert "did not cause it" not in out


def test_a_join_is_named_at_its_line_after_an_earlier_match_added_a_line(tmp_path):
    (tmp_path / "j.py").write_text("a\n;b\nx = self\ny = 1\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"(\n);|(?<=self)\n(?=y)", r"\1\1",
                              glob="j.py").output
    assert (tmp_path / "j.py").read_text(encoding="utf-8") == "a\n\nb\nx = selfy = 1\n"
    assert "joined lines (4 -> 4 lines)" in out
    assert "line 4: `x = selfy = 1`" in out


def test_collapsing_blank_lines_or_deleting_a_line_joins_nothing(tmp_path):
    (tmp_path / "c.py").write_text("x = self\n\n\ny = 1\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"(self)\s+(\w)", "\\1\n\\2", glob="c.py").output
    assert "[line breaks]" not in out
    (tmp_path / "d.py").write_text("import os\nimport sys\n", encoding="utf-8")
    out = tool_search_replace(tmp_path, r"import os\n", "", glob="d.py").output
    assert "[line breaks]" not in out


def test_a_join_check_the_regex_budget_stops_is_reported_not_raised(monkeypatch):
    import regex

    from localm.plugins.coder.tools import files

    def too_slow(*_a, **_k):
        raise files._ModelRegexTooSlow("slow")

    monkeypatch.setattr(files, "_run_model_regex", too_slow)
    joined = files._joined_lines(regex.compile(r"x\s"), "", "x\ny\n", "y\n")
    assert joined is None
    assert "not checked for joined lines" in files._joined_lines_note("j.py", "", "", None)


_REPETITIVE = [["    def m(self):", "        x = 1", "", "        return x", "    }"][i % 5]
               for i in range(20_000)]


def _bounded_matcher(monkeypatch):
    """Make files.difflib.SequenceMatcher refuse inputs past _DIFF_CELLS_LIMIT."""
    import difflib

    from localm.plugins.coder.tools import files
    real = difflib.SequenceMatcher
    sizes: list = []

    def matcher(isjunk, a, b, autojunk=True):
        sizes.append((len(a), len(b)))
        assert len(a) * len(b) <= files._DIFF_CELLS_LIMIT, (len(a), len(b))
        return real(isjunk, a, b, autojunk=autojunk)
    monkeypatch.setattr(files.difflib, "SequenceMatcher", matcher)
    return sizes


def test_an_edit_of_a_large_repetitive_file_diffs_only_the_changed_part(monkeypatch):
    from localm.plugins.coder.tools.files import _changed_lines_note
    sizes = _bounded_matcher(monkeypatch)
    after = list(_REPETITIVE)
    after[12_001] = "        x = 2"
    note = _changed_lines_note("f.py", "\n".join(_REPETITIVE), "\n".join(after))
    assert sizes == [(1, 1)]
    assert "12002:         x = 2" in note
    assert "more line(s)" not in note


def test_many_scattered_changes_in_a_large_file_are_each_found(monkeypatch):
    from localm.plugins.coder.tools.files import _changed_lines_note
    _bounded_matcher(monkeypatch)
    after = [line.replace("x = 1", "x = 2") for line in _REPETITIVE]
    note = _changed_lines_note("f.py", "\n".join(_REPETITIVE), "\n".join(after))
    assert "   2:         x = 2" in note and "   7:         x = 2" in note
    assert "   4:         return x" not in note


def test_a_large_change_of_line_count_is_shown_from_its_first_line(monkeypatch):
    from localm.plugins.coder.tools.files import _changed_lines_note
    _bounded_matcher(monkeypatch)
    after = list(_REPETITIVE)
    after.insert(10, "        z = 0")
    after.insert(len(after) - 10, "        z = 9")
    note = _changed_lines_note("f.py", "\n".join(_REPETITIVE), "\n".join(after))
    assert "  11:         z = 0" in note
    assert "more line(s) of the changed regions not shown" in note


def test_small_edits_find_the_same_runs_as_a_whole_file_diff():
    import difflib

    from localm.plugins.coder.tools.files import _changed_runs
    old = [f"line {i}" for i in range(60)]
    cases = [old[:5] + ["new"] + old[5:], old[:10] + old[12:],
             [line + "!" if i % 7 == 0 else line for i, line in enumerate(old)],
             ["top"] + old + ["bottom"], old[:30] + ["a", "b"] + old[33:]]
    for new in cases:
        whole = [(j1 + 1, j2) for tag, _a, _b, j1, j2
                 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()
                 if tag != "equal"]
        assert _changed_runs(old, new) == whole, new


def test_a_line_inserted_into_repeating_lines_is_named_at_its_place():
    from localm.plugins.coder.tools.files import _changed_runs
    old = _REPETITIVE[:60]
    assert _changed_runs(old, old[:5] + ["new"] + old[5:]) == [(6, 6)]
