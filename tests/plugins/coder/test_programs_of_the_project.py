# SPDX-License-Identifier: AGPL-3.0-or-later
"""What counts as a program of the project: one in the folder the coder is open in, or in a
Python environment of it or of a folder above. Such a program starts only behind the question
about the project's own checks, and the tests and builds, which are behind it, still find it."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import project_checks, toolchains
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.predone_checks import project_linters
from localm.plugins.coder.pyenv import find_any_python
from localm.plugins.coder.toolchains import session_context
from localm.plugins.coder.tools.shell import resolve_tool
from tests.plugins.coder.test_coder_languages import _link_to

WINDOWS = sys.platform == "win32"
BIN, EXE = ("Scripts", ".exe") if WINDOWS else ("bin", "")
GIT_COPY = ".claude/worktrees/x"
FOLDERS = {"top": ".", "below": "backend", "far below": "backend/src/app", "copy": GIT_COPY}


class _Backend:
    model = "m"


def _program(folder: Path, name: str, text: str = "") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    exe = folder / (name + EXE)
    exe.write_text(text, encoding="utf-8")
    exe.chmod(0o755)
    return exe


def _environment(top: Path, *names: str) -> Path:
    """The folder with the programs *names* of an environment in *top*."""
    for name in names:
        _program(top / ".venv" / BIN, name)
    (top / ".venv" / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    return top / ".venv" / BIN


def _worktree(top: Path, folder: Path) -> None:
    """The files with which git makes *folder* a worktree of the repository in *top*."""
    own = top / ".git" / "worktrees" / folder.name
    own.mkdir(parents=True)
    (own / "commondir").write_text("../..\n", encoding="utf-8")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".git").write_text(f"gitdir: {own.as_posix()}\n", encoding="utf-8")


def _path(monkeypatch, *folders) -> None:
    monkeypatch.setenv("PATH", os.pathsep.join(map(str, folders)))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A project without git; the person's home is elsewhere."""
    (tmp_path / "home").mkdir()
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    top = tmp_path / "work" / "repo"
    for folder in FOLDERS.values():
        (top / folder).mkdir(parents=True, exist_ok=True)
    return top


@pytest.fixture(params=FOLDERS.values(), ids=FOLDERS)
def opened(request, repo):
    return repo / request.param


def test_an_environment_of_the_project_is_its_own_from_every_folder(repo, opened):
    assert toolchains.of_project(str(_environment(repo, "ruff") / ("ruff" + EXE)), opened)


@pytest.mark.parametrize("copy", [GIT_COPY, "../copy"], ids=["inside", "beside"])
def test_an_environment_in_a_folder_of_the_repository_is_its_own_in_a_git_copy(repo, copy):
    copy = repo / copy
    _worktree(repo, copy)
    (copy / "backend").mkdir()
    exe = str(_environment(repo / "backend", "ruff") / ("ruff" + EXE))
    assert toolchains.of_project(exe, copy / "backend") and toolchains.of_project(exe, copy)
    other = copy / "frontend"
    other.mkdir()
    assert not toolchains.of_project(exe, other)
    (copy / ".git").write_text("gitdir: \n", encoding="utf-8")
    assert not toolchains.of_project(exe, copy / "backend")


@pytest.mark.parametrize("kind", ["plain", "separate folder", "submodule"])
def test_a_copy_that_localm_makes_knows_its_repository(repo, tmp_path, kind):
    from localm.plugins.coder.tools.git import git_repo_root, git_worktree_add

    def git(*args, cwd=repo):
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.com", "-c", "commit.gpgsign=false",
                        "-c", "protocol.file.allow=always", *args], cwd=cwd, check=True, capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    top = repo
    git("init", "-q", *([f"--separate-git-dir={tmp_path / 'store'}"] if kind == "separate folder" else []))
    (repo / "backend" / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "backend/a.py")
    git("commit", "-q", "-m", "x")
    if kind == "submodule":
        outer = tmp_path / "outer"
        outer.mkdir()
        git("init", "-q", cwd=outer)
        git("submodule", "add", "-q", str(repo), "inner", cwd=outer)
        top = outer / "inner"
    exe = str(_environment(top / "backend", "ruff") / ("ruff" + EXE))
    copy = tmp_path / "copies" / "one"
    said, made = git_worktree_add(git_repo_root(top), copy, "coder/one")
    assert made, said
    assert toolchains.of_project(exe, copy / "backend") and toolchains.of_project(exe, copy)
    (copy / "frontend").mkdir()
    assert not toolchains.of_project(exe, copy / "frontend")


def test_a_sub_agent_in_its_own_copy_does_not_run_the_ruff_of_the_project_unasked(repo, monkeypatch):
    copy = repo / GIT_COPY
    _worktree(repo, copy)
    (copy / "backend").mkdir()
    (copy / "backend" / "ruff.toml").write_text("", encoding="utf-8")
    _path(monkeypatch, _environment(repo / "backend", "ruff"))
    parent = Agent(_Backend(), cwd=repo / "backend", auto_approve=False, self_verify=False)
    child = Agent(_Backend(), cwd=copy / "backend", auto_approve=False, self_verify=False, parent=parent)
    parent.checks_asker = lambda names: None
    assert project_checks.stand(child, "lint") == ("open", "")
    project_checks.settle(parent, run=False, keep=False)
    assert project_checks.stand(child, "lint") == ("no", "")


def test_what_marks_an_environment_need_not_be_readable(repo):
    exe = _program(repo / ".venv" / BIN, "ruff")
    assert not toolchains.of_project(str(exe), repo / "backend")
    (repo / ".venv" / "pyvenv.cfg").mkdir()
    assert toolchains.of_project(str(exe), repo / "backend")


def test_an_environment_of_another_project_is_not(repo):
    other = repo.parent / "other"
    other.mkdir()
    assert not toolchains.of_project(str(_environment(repo, "ruff") / ("ruff" + EXE)), other)


def test_a_folder_above_that_is_no_environment_is_not_the_projects(repo):
    exe = _program(repo / "tools" / BIN, "ruff")
    assert not toolchains.of_project(str(exe), repo / "backend")
    assert toolchains.of_project(str(exe), repo)


@pytest.mark.parametrize("place", [".", "bin", "Scripts", "Library/bin"])
def test_a_conda_environment_counts_wherever_its_program_lies(repo, place):
    (repo / "env" / "conda-meta").mkdir(parents=True)
    assert toolchains.of_project(str(_program(repo / "env" / place, "clang-format")), repo / "backend")


def test_a_program_of_the_system_is_not_resolved(repo, tmp_path, monkeypatch):
    system = tmp_path / "system"
    exe = str(_program(system, "ruff"))
    monkeypatch.setenv("SystemRoot", str(system))
    monkeypatch.setattr("localm.sysprog.posix_system_dirs", lambda: [str(system)])
    resolved = []
    real = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda path, **kw: resolved.append(str(path)) or real(path, **kw))
    assert not toolchains.of_project(exe, repo)
    assert resolved and not [path for path in resolved if path.startswith(str(system))]
    assert toolchains.of_project(exe, system)


def test_an_environment_in_the_home_folder_is_the_persons(repo, monkeypatch):
    exe = str(_environment(repo, "ruff") / ("ruff" + EXE))
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(repo))
    assert not toolchains.of_project(exe, repo / "backend")


def test_an_environment_in_the_root_of_a_drive_is_no_projects(repo, monkeypatch):
    root = os.path.abspath(os.sep)
    monkeypatch.setattr(toolchains, "_environment_of", lambda folder: os.path.join(root, "venv"))
    assert not toolchains.of_project(str(_program(repo.parent / "x", "ruff")), repo)


def test_a_link_to_the_environment_counts(repo, tmp_path):
    scripts = _environment(repo, "ruff")
    if not _link_to(scripts, tmp_path / "linked"):
        pytest.skip("this system does not allow a folder link")
    assert toolchains.of_project(str(tmp_path / "linked" / ("ruff" + EXE)), repo / "backend")


@pytest.mark.skipif(WINDOWS, reason="a link to a file needs a right on Windows")
def test_a_link_to_the_program_counts(repo, tmp_path):
    link = tmp_path / "ruff"
    link.symlink_to(_environment(repo, "ruff") / "ruff")
    assert toolchains.of_project(str(link), repo / "backend")


def test_a_program_that_cannot_be_resolved_is_the_projects(repo, tmp_path, monkeypatch):
    exe = str(_program(tmp_path / "far", "ruff"))
    assert not toolchains.of_project(exe, repo)

    def fails(folder):
        raise OSError("no such share")
    monkeypatch.setattr(toolchains, "_environment_of", fails)
    assert toolchains.of_project(exe, repo)


def test_the_question_names_the_ruff_of_the_project(repo, opened, monkeypatch):
    (opened / "ruff.toml").write_text("", encoding="utf-8")
    _path(monkeypatch, _environment(repo, "ruff"))
    assert project_linters(opened) == ["ruff"]
    agent = Agent(_Backend(), cwd=opened, auto_approve=False, self_verify=False)
    agent.checks_asker = lambda names: None
    assert project_checks.stand(agent, "lint") == ("open", "")
    assert project_checks.names(agent, None) == ["ruff"]


def test_a_ruff_from_elsewhere_needs_no_question(repo, opened, tmp_path, monkeypatch):
    (opened / "ruff.toml").write_text("", encoding="utf-8")
    _path(monkeypatch, _program(tmp_path / "tools", "ruff").parent, _environment(repo, "ruff"))
    assert project_linters(opened) == []


def test_the_question_names_a_formatter_of_the_project_that_runs_no_code_of_it(repo, tmp_path, monkeypatch):
    below = repo / "backend"
    (below / ".clang-format").write_text("", encoding="utf-8")
    _path(monkeypatch, _program(tmp_path / "tools", "clang-format").parent)
    assert project_linters(below) == []
    _path(monkeypatch, _environment(repo, "clang-format"))
    assert project_linters(below) == ["clang-format"]


def test_what_starts_without_a_question_is_looked_for_outside_the_project(repo, opened, tmp_path, monkeypatch):
    context = session_context(opened)
    scripts = _environment(repo, "gofmt")
    _path(monkeypatch, scripts)
    assert context.tool("go", "gofmt") is None
    outside = _program(tmp_path / "tools", "gofmt")
    _path(monkeypatch, scripts, outside.parent)
    assert Path(context.tool("go", "gofmt")) == outside


def test_tests_and_builds_still_find_the_environment_above(repo, monkeypatch):
    scripts = _environment(repo, "cmake", "python3", "python")
    _path(monkeypatch, scripts)
    assert Path(resolve_tool("cmake", repo / "backend")).parent == scripts
    assert Path(find_any_python(repo / "backend").python).parent == scripts


def _scan(monkeypatch, tmp_path) -> list:
    """What the scan for Pythons starts, instead of starting it."""
    started: list = []
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: tmp_path / "toolchains")
    monkeypatch.setattr("localm.uv_tool.own_uv", lambda root: str(tmp_path / "uv"))
    monkeypatch.setattr(toolchains, "probe_version", lambda name, path: started.append(path) or "3.11.9")
    monkeypatch.setattr(toolchains, "_run", lambda argv, path=None, **kw: started.append((argv[0], path)) or (0, "[]"))
    return started


def test_the_scan_for_pythons_leaves_the_projects_alone(repo, opened, tmp_path, monkeypatch):
    started = _scan(monkeypatch, tmp_path)
    outside = _program(tmp_path / "tools", "python")
    _path(monkeypatch, _environment(repo, "python", "python3", "py"), outside.parent)
    found = toolchains.installed_pythons(refresh=True, exclude=opened)
    assert [Path(tool.path) for tool in found] == [outside]
    uv, python = started
    assert uv == (str(tmp_path / "uv"), str(outside.parent)) and Path(python) == outside


def test_the_scan_in_one_folder_says_nothing_about_another_project(repo, tmp_path, monkeypatch):
    _scan(monkeypatch, tmp_path)
    scripts = _environment(repo, "python")
    _path(monkeypatch, scripts)
    other = tmp_path / "other"
    other.mkdir()
    toolchains._python_lists.clear()
    assert [Path(tool.path).parent for tool in toolchains.installed_pythons(exclude=other)] == [scripts]
    assert toolchains.installed_pythons(exclude=repo / "backend") == ()


def test_the_uv_of_localm_is_used_and_not_one_of_the_project(repo, opened, tmp_path, monkeypatch):
    from localm import uv_tool
    started: list = []
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: tmp_path / "toolchains")
    monkeypatch.setattr(toolchains, "python_install_refusal", lambda: None)
    monkeypatch.setattr(uv_tool, "search_places", lambda root: ([], []))
    monkeypatch.setattr(uv_tool, "bundled_uv", lambda: str(tmp_path / "own" / "uv"))
    monkeypatch.setattr(toolchains, "_run", lambda argv, path=None, **kw: started.append(argv[0]) or (0, "[]"))
    monkeypatch.setattr(toolchains.subprocess, "run", lambda argv, **kw: started.append(argv[0]) or SimpleNamespace(
        returncode=0, stdout=b"", stderr=b""))
    _path(monkeypatch, _environment(repo, "uv", "python", "python3"))
    toolchains._uv_pythons(opened)
    with pytest.raises(toolchains.ToolchainError, match="no interpreter"):
        toolchains.install_python("3.11")
    assert started == [str(tmp_path / "own" / "uv")] * 2


def test_a_scan_for_no_project_gives_uv_the_whole_path(repo, tmp_path, monkeypatch):
    started = _scan(monkeypatch, tmp_path)
    _path(monkeypatch, _environment(repo, "ruff"))
    assert toolchains._uv_pythons() == [] and started == [(str(tmp_path / "uv"), None)]


@pytest.mark.skipif(WINDOWS, reason="a script cannot stand in for python.exe")
def test_uv_does_not_start_the_python_of_the_project(repo, tmp_path, monkeypatch):
    from localm import uv_tool
    uv = uv_tool.own_uv(uv_tool.install_root())
    if not uv:
        pytest.skip("this installation has no uv")
    monkeypatch.setattr(toolchains, "toolchains_home", lambda: tmp_path / "toolchains")
    mark = tmp_path / "started"
    scripts = _environment(repo, "python3")
    _program(scripts, "python3", f"#!/bin/sh\necho x >> '{mark}'\nexit 1\n")
    _path(monkeypatch, scripts, "/usr/bin", "/bin")
    toolchains._uv_pythons()
    assert mark.exists(), "uv starts what it finds on PATH"
    mark.unlink()
    toolchains._uv_pythons(repo / "backend")
    assert not mark.exists()


def test_an_edit_does_not_start_the_python_of_the_project(repo, opened, tmp_path, monkeypatch):
    from localm.plugins.coder.toolchains import using_context
    from localm.plugins.coder.tools.files import tool_write_file
    (opened / "pyproject.toml").write_text('[project]\nrequires-python = "==3.11.*"\n', encoding="utf-8")
    _path(monkeypatch, _environment(repo, "python", "python3"))
    started = _scan(monkeypatch, tmp_path)
    toolchains._python_lists.clear()
    context = session_context(opened)
    with using_context(context):
        assert tool_write_file(opened, "m.py", "x = 1\n").ok
    assert context.python_judge().kind == "fallback"
    assert started and not [one for one in started if ".venv" in str(one)]
