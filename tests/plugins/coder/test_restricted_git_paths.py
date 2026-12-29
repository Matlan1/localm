"""A shared key's session reads git in a project below the repository root and is
told no name of a folder above the project."""

from __future__ import annotations

import subprocess
import sys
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


def test_two_kinds_of_conflict_name_no_folder_above(tmp_path):
    proj = _repository(tmp_path)
    (proj / "b.py").write_bytes(b"one\n")
    _git(proj, "add", "b.py")
    _git(proj, "commit", "-qm", "b")
    _git(proj, "checkout", "-qb", "other")
    (proj / "a.py").write_bytes(b"theirs\n")
    _git(proj, "rm", "-q", "b.py")
    _git(proj, "commit", "-qam", "theirs")
    _git(proj, "checkout", "-q", "main")
    (proj / "a.py").write_bytes(b"ours\n")
    (proj / "b.py").write_bytes(b"ours\n")
    _git(proj, "commit", "-qam", "ours")
    _git(proj, "merge", "other")
    for staged in (False, True):
        said = _said(tool_git_diff(proj, staged=staged, _restricted=True))
        assert "b.py" in said
        _names_nothing_above(said, tmp_path)


def test_a_warning_about_a_file_above_the_project_names_it_from_the_project(tmp_path):
    proj = _repository(tmp_path)
    (proj.parent / ".gitattributes").write_bytes(b"*.py foo$bar\n")
    (proj / "a.py").write_bytes(b"two\n")
    for result in (tool_git_status(proj, _restricted=True), tool_git_diff(proj, _restricted=True)):
        _names_nothing_above(_said(result), tmp_path)
    assert "../.gitattributes" in _said(tool_git_diff(proj, _restricted=True))


def test_long_folder_names_are_not_shortened_into_the_answer(tmp_path):
    above = "o" * 60 + "/SECRETCLIENT"
    repo = tmp_path / "repo"
    proj = repo / above / "proj"
    proj.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    name = "m.py"
    (proj / name).write_bytes(b"one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    _git(proj, "checkout", "-qb", "other")
    (proj / name).write_bytes(b"theirs\n")
    _git(proj, "commit", "-qam", "theirs")
    _git(proj, "checkout", "-q", "main")
    (proj / name).write_bytes(b"ours\n")
    _git(proj, "commit", "-qam", "ours")
    _git(proj, "merge", "other")
    for staged in (False, True):
        said = _said(tool_git_diff(proj, staged=staged, _restricted=True))
        assert name in said
        assert "SECRETCLIENT" not in said


def test_a_submodule_setting_names_no_folder_above(tmp_path):
    proj = _repository(tmp_path)
    library = tmp_path / "library"
    library.mkdir()
    _git(library, "init", "-q", "-b", "main")
    (library / "l.py").write_bytes(b"one\n")
    _git(library, "add", "-A")
    _git(library, "commit", "-qm", "l")
    _git(proj, "-c", "protocol.file.allow=always", "submodule", "add", "-q", library.as_posix(), "vendor")
    _git(proj, "commit", "-qm", "sub")
    (proj / "vendor" / "l.py").write_bytes(b"two\n")
    _git(proj / "vendor", "commit", "-qam", "two")
    (proj / "a.py").write_bytes(b"two\n")
    _git(proj, "config", "diff.submodule", "log")
    said = _said(tool_git_diff(proj, _restricted=True))
    assert "vendor" in said
    _names_nothing_above(said, tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="repositories in folders below are judged on Windows")
def test_a_refusal_about_another_computer_names_no_folder(tmp_path):
    proj = _repository(tmp_path)
    inner = proj / "vendored"
    inner.mkdir()
    _git(inner, "init", "-q")
    _git(inner, "config", "core.excludesfile", "//nohost.invalid/share/x")
    for tool in (tool_git_status, tool_git_diff, tool_git_log):
        result = tool(proj, _restricted=True)
        assert not result.ok and "another computer" in result.output
        _names_nothing_above(result.output, tmp_path)
        assert "vendored" not in result.output


def test_an_apostrophe_in_a_folder_name_hides_the_whole_path(tmp_path):
    proj = tmp_path / "proj"
    proj.mkdir()
    gone = tmp_path / "Jane's secret-client" / "repo"
    (proj / ".git").write_text(f"gitdir: {gone.as_posix()}\n", encoding="utf-8")
    result = tool_git_status(proj, _restricted=True)
    assert not result.ok
    assert "secret-client" not in result.output and "Jane" not in result.output


def test_another_owner_of_the_repository_names_no_path(tmp_path, monkeypatch):
    proj = _repository(tmp_path / "Jane's secret-client")
    empty = tmp_path / "empty.gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    result = tool_git_log(proj, _restricted=True)
    assert "dubious ownership" in result.output
    assert "secret-client" not in result.output and "Jane" not in result.output


@pytest.mark.parametrize("project, below", [("src", "lib/src/x.py"), ("a", "data/x.txt"), ("app", "webapp/y.py")])
def test_a_folder_further_down_with_the_projects_name_stays(tmp_path, project, below):
    repo = tmp_path / "repo"
    proj = repo / project
    (proj / below).parent.mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "true")
    (proj / below).write_bytes(b"one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    (proj / below).write_bytes(b"two\n")
    said = _said(tool_git_diff(proj, _restricted=True))
    assert f"diff --git a/{below} b/{below}" in said and f"+++ b/{below}" in said
    assert f"'{below}'" in said
    _git(repo, "add", "-A")
    staged = _said(tool_git_diff(proj, staged=True, _restricted=True))
    assert f"diff --git a/{below} b/{below}" in staged and f"+++ b/{below}" in staged


def test_a_conflict_names_the_file_from_the_project_folder_down(tmp_path):
    repo = tmp_path / "repo"
    proj = repo / "src"
    (proj / "src").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    (proj / "src" / "in.py").write_bytes(b"one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    _git(repo, "checkout", "-qb", "other")
    (proj / "src" / "in.py").write_bytes(b"theirs\n")
    _git(repo, "commit", "-qam", "theirs")
    _git(repo, "checkout", "-q", "main")
    (proj / "src" / "in.py").write_bytes(b"ours\n")
    _git(repo, "commit", "-qam", "ours")
    _git(repo, "merge", "other")
    said = _said(tool_git_diff(proj, _restricted=True))
    assert "* Unmerged path src/in.py" in said and "diff --git a/src/in.py b/src/in.py" in said
    assert "+<<<<<<< " in said and "+theirs" in said
    staged = _said(tool_git_diff(proj, staged=True, _restricted=True))
    assert "* Unmerged path src/in.py" in staged


def test_a_conflict_whose_lines_git_counts_wrongly_names_no_folder_above(tmp_path):
    proj = _repository(tmp_path)
    for name in ("c.py", "d.py"):
        (proj / name).write_bytes(b"")
    _git(proj, "add", "-A")
    _git(proj, "commit", "-qm", "empty")
    _git(proj, "checkout", "-qb", "other")
    (proj / "c.py").write_bytes(b"e\ne\nc\nd\ne\ne\n")
    (proj / "d.py").write_bytes(b"theirs\n")
    _git(proj, "commit", "-qam", "theirs")
    _git(proj, "checkout", "-q", "main")
    (proj / "c.py").write_bytes(b"e\ne\nd\ne\ne\n")
    (proj / "d.py").write_bytes(b"ours\n")
    _git(proj, "commit", "-qam", "ours")
    _git(proj, "merge", "other")
    (proj / "c.py").write_bytes(b"e\ne\nd\ne\ne\nb\n")
    said = _said(tool_git_diff(proj, _restricted=True))
    assert "d.py" in said
    _names_nothing_above(said, tmp_path)


def test_a_lone_carriage_return_rewrites_nothing(tmp_path):
    proj = _repository(tmp_path)
    (proj / "notes.txt").write_bytes(f"new\r more\nsee {ABOVE}/proj/readme\n".encode())
    said = _said(tool_git_diff(proj, _restricted=True))
    assert f" see {ABOVE}/proj/readme" in said


def test_a_blank_in_a_file_name_does_not_start_a_path(tmp_path):
    repo = tmp_path / "repo"
    proj = repo / "src"
    (proj / "my src").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "core.autocrlf", "true")
    (proj / "my src" / "x.py").write_bytes(b"one\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    (proj / "my src" / "x.py").write_bytes(b"two\n")
    assert "'my src/x.py'" in _said(tool_git_diff(proj, _restricted=True))


@pytest.mark.parametrize("tool", [tool_git_status, tool_git_diff, tool_git_log], ids=["status", "diff", "log"])
def test_an_unquoted_path_with_blanks_is_not_named(tmp_path, monkeypatch, tool):
    proj = _repository(tmp_path)
    home = tmp_path / "Jane Secretclient" / "set up"
    home.mkdir(parents=True)
    (home / ".gitconfig").write_bytes(b"[core\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))
    result = tool(proj, _restricted=True)
    assert "Secretclient" not in result.output and "set up" not in result.output
