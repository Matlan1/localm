# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every coder tool that writes a file refuses to write outside the project root,
and the repair pattern built from file text holds only literal words.

The write in ``_write_keeping_eol`` is reached by edit_file, patch_file,
edit_files and search_replace; each must confine its path first. The bytes of a
file outside the project are asserted, never the tool's report.
"""

import os
import re
import subprocess
import sys

import pytest

from localm.plugins.coder.tools import (
    tool_edit_file, tool_edit_files, tool_patch_file, tool_search_replace,
)
from localm.plugins.coder.tools.files import _dot_pattern

SECRET = "SECRET\n"


@pytest.fixture
def world(tmp_path):
    proj = tmp_path / "proj"
    outside = tmp_path / "outside"
    proj.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text(SECRET, encoding="utf-8")
    (proj / "inside.txt").write_text(SECRET, encoding="utf-8")
    return proj, outside


def _link_file(proj, outside):
    try:
        os.symlink(outside / "secret.txt", proj / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("cannot create a symlink here")
    return "link.txt"


def _link_dir(proj, outside):
    if sys.platform == "win32":
        done = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(proj / "jn"), str(outside)],
            capture_output=True, check=False)
        if done.returncode != 0:
            pytest.skip("cannot create a junction here")
    else:
        os.symlink(outside, proj / "jn", target_is_directory=True)
    return "jn/secret.txt"


def _escape_path(kind, proj, outside):
    if kind == "dotdot":
        return "../outside/secret.txt"
    if kind == "absolute":
        return str(outside / "secret.txt")
    if kind == "through-inside-file":
        return "inside.txt/../../outside/secret.txt"
    if kind == "file-link":
        return _link_file(proj, outside)
    return _link_dir(proj, outside)


def _writers():
    def edit_file(proj, p):
        return tool_edit_file(proj, p, "SECRET", "HACKED")

    def patch_file(proj, p):
        return tool_patch_file(proj, p, "@@ -1 +1 @@\n-SECRET\n+HACKED\n")

    def edit_files(proj, p):
        return tool_edit_files(proj, [{"path": p, "old": "SECRET", "new": "HACKED"}])

    return {"edit_file": edit_file, "patch_file": patch_file, "edit_files": edit_files}


@pytest.mark.parametrize("writer", sorted(_writers()))
@pytest.mark.parametrize("kind", ["dotdot", "absolute", "through-inside-file",
                                  "file-link", "directory-link"])
def test_path_writer_refuses_a_path_outside_the_project(world, writer, kind):
    proj, outside = world
    path = _escape_path(kind, proj, outside)
    result = _writers()[writer](proj, path)
    assert result.ok is False
    assert (outside / "secret.txt").read_text(encoding="utf-8") == SECRET


@pytest.mark.parametrize("kind", ["dotdot", "file-link", "directory-link"])
def test_search_replace_glob_cannot_reach_outside_the_project(world, kind):
    proj, outside = world
    if kind == "dotdot":
        glob = "../outside/*.txt"
    elif kind == "file-link":
        glob = _link_file(proj, outside)
    else:
        _link_dir(proj, outside)
        glob = "jn/*.txt"
    tool_search_replace(proj, "SECRET", "HACKED", glob=glob)
    assert (outside / "secret.txt").read_text(encoding="utf-8") == SECRET


def test_search_replace_sweep_skips_a_link_to_outside_and_edits_inside(world):
    proj, outside = world
    _link_file(proj, outside)
    result = tool_search_replace(proj, "SECRET", "HACKED", glob="**/*.txt")
    assert result.ok is True
    assert (outside / "secret.txt").read_text(encoding="utf-8") == SECRET
    assert (proj / "inside.txt").read_text(encoding="utf-8") == "HACKED\n"


class TestDotPattern:
    def test_pattern_is_the_escaped_names_and_the_keywords_after_them(self):
        pattern = _dot_pattern("self if x\nx+ b\n", ["self", "x+"])
        assert pattern == r"\b(self|x\+) (?!(?:if)\b)(?=[A-Za-z_])"

    def test_a_name_with_regex_syntax_matches_only_itself(self):
        pattern = _dot_pattern("a b", ["a+"])
        assert re.search(pattern, "a+ b")
        assert not re.search(pattern, "aaa b")

    def test_words_taken_from_the_text_are_only_keywords_or_plain_words(self):
        text = "self (a|a)*$ y\nself \\1 z\nself if q\nself match r\n"
        pattern = _dot_pattern(text, ["self"])
        guard = re.search(r"\(\?!\(\?:(.*)\)\\b\)", pattern).group(1)
        assert set(guard.split("|")) <= {"if", "match"}
        assert re.fullmatch(r"[A-Za-z_|]*", guard)
