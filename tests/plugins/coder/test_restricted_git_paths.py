"""A shared key's session reads git in a project below the repository root and is
told no name of a folder above the project."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from localm.plugins.coder.tools.git import tool_git_diff, tool_git_log, tool_git_status

ABOVE = "above-the-project"


def _git(folder: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=t", *args],
                   cwd=folder, check=False, capture_output=True)


def _repository(tmp_path: Path, above: str = ABOVE) -> Path:
    """A repository whose project folder is two folders below its root."""
    repo = tmp_path / "repo"
    proj = repo / above / "proj"
    proj.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "true")
    (proj / "a.py").write_bytes(b"one\n")
    (proj / "notes.txt").write_bytes(f"see {above}/proj/readme\n".encode())
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    return proj


def _said(result) -> str:
    return result.output


def _names_nothing_above(said: str, tmp_path: Path, above: str = ABOVE) -> None:
    assert f"{above}/proj/a.py" not in said and above not in said.replace(f"see {above}/proj/readme", "")
    assert str(tmp_path) not in said and tmp_path.as_posix() not in said


def test_a_warning_of_git_names_no_folder_above_the_project(tmp_path):
    proj = _repository(tmp_path)
    (proj / "a.py").write_bytes(b"two\n")
    assert f"{ABOVE}/proj/a.py" in _said(tool_git_diff(proj))
    said = _said(tool_git_diff(proj, _restricted=True))
    assert "a.py" in said and "warning" in said
    _names_nothing_above(said, tmp_path)


def _conflict(tmp_path: Path) -> Path:
    proj = _repository(tmp_path)
    _git(proj, "checkout", "-qb", "other")
    (proj / "a.py").write_bytes(b"theirs\n")
    _git(proj, "commit", "-qam", "theirs")
    _git(proj, "checkout", "-q", "main")
    (proj / "a.py").write_bytes(b"ours\n")
    _git(proj, "commit", "-qam", "ours")
    _git(proj, "merge", "other")
    return proj


@pytest.mark.parametrize("staged", [False, True], ids=["unstaged", "staged"])
def test_a_merge_conflict_names_no_folder_above_the_project(tmp_path, staged):
    proj = _conflict(tmp_path)
    assert f"{ABOVE}/proj/a.py" in _said(tool_git_diff(proj, staged=staged))
    said = _said(tool_git_diff(proj, staged=staged, _restricted=True))
    assert "a.py" in said
    _names_nothing_above(said, tmp_path)
    _names_nothing_above(_said(tool_git_status(proj, _restricted=True)), tmp_path)


def test_a_folder_name_with_other_letters_is_not_named(tmp_path):
    above = "über-the-project"
    proj = _repository(tmp_path, above)
    (proj / "a.py").write_bytes(b"two\n")
    for result in (tool_git_status(proj, _restricted=True), tool_git_diff(proj, _restricted=True),
                   tool_git_log(proj, _restricted=True)):
        said = _said(result)
        _names_nothing_above(said, tmp_path, above)
        assert "\\303" not in said and "the-project" not in said


def test_a_line_of_a_file_that_holds_the_folder_names_stays(tmp_path):
    proj = _repository(tmp_path)
    (proj / "notes.txt").write_bytes(f"see {ABOVE}/proj/readme\nmore\n".encode())
    assert f"see {ABOVE}/proj/readme" in _said(tool_git_diff(proj, _restricted=True))


@pytest.mark.parametrize("tool", [tool_git_status, tool_git_diff, tool_git_log], ids=["status", "diff", "log"])
def test_an_error_of_git_names_no_path(tmp_path, tool):
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".git").write_text(f"gitdir: {(tmp_path / 'gone with space' / 'repo').as_posix()}\n", encoding="utf-8")
    result = tool(proj, _restricted=True)
    assert not result.ok
    assert "gone with space" not in result.output
    _names_nothing_above(result.output, tmp_path)
