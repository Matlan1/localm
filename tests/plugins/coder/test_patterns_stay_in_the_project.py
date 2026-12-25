# SPDX-License-Identifier: AGPL-3.0-or-later
"""A pattern or path that names a place outside of the project is refused before
anything is looked up there. No test reaches a real place: the lookups are replaced."""

import os
from unittest.mock import patch

import pytest

from localm.plugins.coder.tools import tool_grep, tool_search_files, tool_search_replace
from localm.plugins.coder.tools.git import tool_git_diff, tool_git_log

FAR = ["//host/share/*", "\\\\host\\share\\*", "\\/host/share/x", "//?/UNC/host/share/*", "\\\\.\\pipe\\*", "\\??\\UNC\\host\\share"]


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src/a.py").write_text("old = 1\n", encoding="utf-8")
    (tmp_path / "proj_other.py").write_text("old = 2\n", encoding="utf-8")
    return root


@pytest.mark.parametrize("path,pattern", [
    *((".", far) for far in FAR), *(("src", far) for far in FAR), (".", "../*"), (".", "../proj*"), (".", ".."), (".", "src/../../*"), (".", "*/../../*"),
    (".", "**/../*"), (".", "ABOVE/*"), (".", "ABOVE/proj_other.py"), ("src", "../../*"), ("src", "../../proj_other.py"), ("src", "*/../../../*")])
def test_the_file_search_refuses_a_pattern_that_leaves_the_project(project, path, pattern):
    with patch("glob.glob", side_effect=AssertionError("looked")) as looked:
        result = tool_search_files(project, pattern.replace("ABOVE", project.parent.as_posix()), path)
    assert not looked.called
    assert not result.ok and "outside the working directory" in result.output


@pytest.mark.parametrize("path,pattern", [
    (".", "*.py"), (".", "src/*"), (".", "src/a.py"), (".", "**/*.py"), ("src", "../src/*.py"), ("src", "../*/a.py"), (".", "./src/a.*"), (".", "INSIDE/src/*"),
    (".", "INSIDE/**/*.py")])
def test_the_file_search_finds_what_lies_in_the_project(project, path, pattern):
    result = tool_search_files(project, pattern.replace("INSIDE", project.as_posix()), path)
    assert result.ok and "a.py" in result.output and "proj_other" not in result.output


@pytest.mark.parametrize("tool", [tool_git_diff, tool_git_log])
@pytest.mark.parametrize("path", [*FAR, ":(top)//host/share/x", "://host/share/x", ":!//host/share/x", ":(top,literal)\\\\host\\share"])
def test_git_is_not_asked_about_a_place_outside_of_the_project(project, tool, path):
    with patch("localm.plugins.coder.tools.git._git", side_effect=AssertionError("asked")) as asked:
        result = tool(project, path=path)
    assert not asked.called
    assert not result.ok and "outside the project folder" in result.output


@pytest.mark.parametrize("path", ["src//a.py", "src/a.py", ":(top)src", "C:/x"])
def test_git_is_asked_about_every_other_path(project, path):
    with patch("localm.plugins.coder.tools.git._git", return_value=("a line", True)) as asked:
        assert tool_git_diff(project, path=path).ok
    assert asked.call_args.args[-1] == path


@pytest.mark.parametrize("pattern", FAR)
def test_a_glob_of_the_other_searches_does_not_leave_the_project(project, pattern):
    """The walk over a folder is the one place where they look files up."""
    real = os.scandir

    def near(place="."):
        assert "host" not in str(place) and "pipe" not in str(place), "looked"
        return real(place)

    with patch("os.scandir", near):
        for call in (lambda: tool_grep(project, "old", glob=pattern), lambda: tool_search_replace(project, "old", "new", glob=pattern)):
            try:
                assert not call().changes
            except NotImplementedError:
                pass
    assert (project / "src/a.py").read_text(encoding="utf-8") == "old = 1\n"
