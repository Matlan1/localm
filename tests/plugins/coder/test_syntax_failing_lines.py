# SPDX-License-Identifier: AGPL-3.0-or-later
"""A Python file that does not parse after a write or an edit: the model is shown
every failing line with its number and text, not only the parser's line number."""

from pathlib import Path

from localm.plugins.coder.tools.files import (
    _python_failing_lines, _syntax_warning, tool_write_file)

BROKEN = (
    "class Game:\n"
    "    def __init__(self, root):\n"
    "        self.root = root\n"
    "        self update_status()\n"
    "        self.board = []\n"
    "        self buttons = []\n"
    "        tk.Button(text='x').pack(side=tk LEFT)\n"
    "\n"
    "    def update_status(self):\n"
    "        return None\n"
)


def test_write_shows_every_failing_line(tmp_path):
    out = tool_write_file(tmp_path, "game.py", BROKEN).output

    assert "line 4: `self update_status()`" in out
    assert "line 6: `self buttons = []`" in out
    assert "line 7: `tk.Button(text='x').pack(side=tk LEFT)`" in out
    assert "fix every one of them in one change" in out


def test_change_to_a_file_broken_another_way_lists_the_new_lines():
    before = "x = (\n"
    after = "y = 1\nself value = 2\nz = 3\n"

    warn = _syntax_warning(Path("e.py"), before, after, "edit")

    assert warn is not None
    assert "line 2: `self value = 2`" in warn


def test_parsing_file_has_no_note():
    assert _syntax_warning(Path("ok.py"), None, "x = 1\n", "write") is None


def test_other_file_types_get_no_python_note():
    warn = _syntax_warning(Path("a.json"), None, "{", "write")
    assert warn is not None
    assert "do not parse" not in warn and "does not parse:" not in warn


def test_list_is_bounded():
    text = "".join(f"a{i} b{i}\n" for i in range(20))
    found = _python_failing_lines(text)
    assert [n for n, _ in found] == list(range(1, 9))
    warn = _syntax_warning(Path("m.py"), None, text, "write", Path("m.py"))
    assert warn is not None
    assert "(the first 8 of 20 lines that do not parse." in warn
    assert "one search_replace call" in warn and "`glob` is m.py" in warn


def test_replacement_indent_error_is_not_listed():
    # A block header without its colon: replacing it with pass leaves the body
    # indented, an error the replacement made and not the model.
    text = "def f()\n    return 1\nx = 1\n"
    assert [n for n, _ in _python_failing_lines(text)] == [1]


def test_error_already_in_the_file_keeps_its_own_message():
    before = "x = (\n"
    warn = _syntax_warning(Path("o.py"), before, before + "y = 2\n", "edit")
    assert warn is not None
    assert "already in the file before your edit" in warn
