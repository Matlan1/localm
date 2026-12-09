# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's syntax checks compile with localm's own Python. A project that
names a newer Python (``.python-version``, ``requires-python``) gets notes that
say so instead of asking for valid code to be rewritten, and an edit in such
a project is not refused over a parse error this Python cannot judge."""

from __future__ import annotations

import sys

import pytest

from localm.plugins.coder.tools.files import (
    _other_python, _project_python, tool_edit_file, tool_read_file, tool_write_file)

# Valid on Python 3.14 (unparenthesised except list), a SyntaxError before it.
NEWER = ("def f():\n    try:\n        return 1\n"
         "    except ValueError, TypeError:\n        return 2\n")
OURS = f"{sys.version_info.major}.{sys.version_info.minor}"

pytestmark = pytest.mark.skipif(
    sys.version_info >= (3, 14), reason="this Python reads the 3.14 construct")


def _compiles(text: str) -> bool:
    try:
        compile(text, "x.py", "exec")
        return True
    except SyntaxError:
        return False


def _project(tmp_path, marker: str):
    (tmp_path / ".git").mkdir()
    name, content = marker.split("=", 1)
    (tmp_path / name).write_text(content, encoding="utf-8")
    return tmp_path


def test_the_construct_is_one_this_python_refuses():
    assert not _compiles(NEWER)


def test_a_read_in_a_project_naming_a_newer_python_does_not_ask_for_a_fix(tmp_path):
    cwd = _project(tmp_path, ".python-version=3.14\n")
    (cwd / "m.py").write_text(NEWER, encoding="utf-8")
    out = tool_read_file(cwd, "m.py").output
    assert f"[syntax check] m.py does not parse with Python {OURS}" in out
    assert "this project names Python 3.14 (named in .python-version)" in out
    assert "Change these lines only if they are wrong for that Python." in out
    assert "fix every one" not in out


def test_requires_python_names_the_project_python(tmp_path):
    cwd = _project(tmp_path, 'pyproject.toml=[project]\nname = "x"\nrequires-python = ">=3.14"\n')
    (cwd / "pkg").mkdir()
    (cwd / "pkg" / "m.py").write_text(NEWER, encoding="utf-8")
    assert _project_python(cwd / "pkg" / "m.py") == ((3, 14), "pyproject.toml")
    out = tool_read_file(cwd, "pkg/m.py").output
    assert "Python 3.14 (named in pyproject.toml)" in out


def test_an_edit_writing_newer_syntax_in_such_a_project_is_not_refused(tmp_path):
    cwd = _project(tmp_path, ".python-version=3.14.0\n")
    valid = NEWER.replace("except ValueError, TypeError:", "except ValueError:")
    (cwd / "m.py").write_text(valid, encoding="utf-8")
    result = tool_edit_file(cwd, "m.py", "except ValueError:",
                            "except ValueError, TypeError:")
    assert result.ok, result.output
    assert (cwd / "m.py").read_text(encoding="utf-8") == NEWER
    assert "this project names Python 3.14" in result.output
    assert "fix it there" not in result.output


def test_a_write_in_such_a_project_is_not_told_to_fix_every_line(tmp_path):
    cwd = _project(tmp_path, ".python-version=3.14\n")
    out = tool_write_file(cwd, "m.py", NEWER + NEWER.replace("def f", "def g")).output
    assert "this project names Python 3.14" in out
    assert "fix every one" not in out


def test_a_project_naming_an_older_python_keeps_the_refusal(tmp_path):
    cwd = _project(tmp_path, ".python-version=3.10\n")
    valid = NEWER.replace("except ValueError, TypeError:", "except ValueError:")
    (cwd / "m.py").write_text(valid, encoding="utf-8")
    result = tool_edit_file(cwd, "m.py", "except ValueError:",
                            "except ValueError, TypeError:")
    assert not result.ok
    assert (cwd / "m.py").read_text(encoding="utf-8") == valid


def test_a_read_with_no_project_python_names_this_python_and_asks_for_no_fix(tmp_path):
    (tmp_path / ".git").mkdir()
    source = "".join(f"print 'line {i}'\n" for i in range(3))
    (tmp_path / "old.py").write_text(source, encoding="utf-8")
    out = tool_read_file(tmp_path, "old.py").output
    assert f"does not parse with Python {OURS}" in out
    assert "leave it as it is" in out
    assert "fix every one" not in out


@pytest.mark.parametrize("content, expected", [
    ("system\n", None), ("# pinned\n3.14t\n", (3, 14)), ("pypy3.11-7.3\n", (3, 11)),
    ("", None)])
def test_python_version_file_lines(tmp_path, content, expected):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".python-version").write_text(content, encoding="utf-8")
    found = _project_python(tmp_path / "m.py")
    assert (found[0] if found else None) == expected


def test_the_search_stops_at_the_project_root(tmp_path):
    (tmp_path / ".python-version").write_text("3.14\n", encoding="utf-8")
    (tmp_path / "proj" / ".localcoder").mkdir(parents=True)
    assert _project_python(tmp_path / "proj" / "m.py") is None
    assert _other_python(tmp_path / "proj" / "m.py") is None


def test_poetry_python_names_the_project_python(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[tool.poetry.dependencies]\npython = "^3.14"\n', encoding="utf-8")
    assert _project_python(tmp_path / "m.py") == ((3, 14), "pyproject.toml")
