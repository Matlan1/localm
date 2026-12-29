# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's git tools must not run a program named by a repository's config."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from localm.plugins.coder import display, doctor, shell_guard
from localm.plugins.coder.agent.constants import EXECUTES_PROJECT_CODE
from localm.plugins.coder.display import exact_approval_reason, exact_approval_required
from localm.plugins.coder.predone_checks import scratch_candidates
from localm.plugins.coder.runner import describe_denied
from localm.plugins.coder.shell_guard import is_read_only
from localm.plugins.coder.tools import git as git_tools
from localm.plugins.coder.tools.agents import _finalize_isolated_child
from tests.plugins.coder.test_session_test_gate import _call, _make_agent, _run as _run_task

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _run(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                   env={**__import__("os").environ, "GIT_AUTHOR_NAME": "t",
                        "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"})


def _repo(tmp_path: Path, config: str) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _run(repo, "init", "-q")
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    (repo / ".gitattributes").write_text("*.txt diff=evil\n", encoding="utf-8")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-q", "-m", "first")
    (repo / "a.txt").write_text("two\n", encoding="utf-8")
    with open(repo / ".git" / "config", "a", encoding="utf-8") as fh:
        fh.write(config)
    return repo


_CONFIGS = {
    "fsmonitor": '[core]\n\tfsmonitor = "touch MARK; echo"\n',
    "external": '[diff]\n\texternal = "touch MARK; echo"\n',
    "textconv": '[diff "evil"]\n\ttextconv = "touch MARK; cat"\n',
}


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_read_tools_run_nothing(tmp_path, name):
    repo = _repo(tmp_path, _CONFIGS[name])
    git_tools.tool_git_status(repo)
    git_tools.tool_git_diff(repo)
    git_tools.tool_git_log(repo)
    assert not (repo / "MARK").exists()


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_hardened_runner_alone_runs_nothing(tmp_path, name):
    repo = _repo(tmp_path, _CONFIGS[name])
    git_tools._git(repo, "status", "--short")
    git_tools._git(repo, "diff", "-p")
    git_tools._git(repo, "log", "-p", "--max-count=2")
    assert not (repo / "MARK").exists()


def test_fsmonitor_repo_is_refused_by_the_read_tools(tmp_path):
    repo = _repo(tmp_path, _CONFIGS["fsmonitor"])
    for result in (git_tools.tool_git_status(repo), git_tools.tool_git_diff(repo),
                   git_tools.tool_git_log(repo)):
        assert result.ok is False
        assert "refused" in result.output


def test_clean_repo_still_works(tmp_path):
    repo = _repo(tmp_path, "")
    status = git_tools.tool_git_status(repo)
    assert status.ok and "a.txt" in status.output
    diff = git_tools.tool_git_diff(repo)
    assert diff.ok and "two" in diff.output
    assert git_tools.tool_git_log(repo).ok


def test_unhardened_git_would_have_run_the_driver(tmp_path):
    repo = _repo(tmp_path, _CONFIGS["textconv"])
    subprocess.run(["git", "diff"], cwd=repo, capture_output=True)
    assert (repo / "MARK").exists()


def test_argv_and_env_hardening():
    argv = git_tools.git_argv("diff", "--stat")
    assert argv[:1] == ["git"]
    assert "core.fsmonitor=" in argv and "protocol.ext.allow=never" in argv
    assert "safe.bareRepository=explicit" in argv
    assert argv[argv.index("diff"):] == ["diff", "--no-ext-diff", "--no-textconv", "--stat"]
    assert git_tools.git_argv("status")[-1] == "status"
    assert git_tools.git_env({"PATH": "x", "GIT_EXTERNAL_DIFF": "y"}) == {"PATH": "x"}


def test_system_line_ending_config_still_applies(tmp_path):
    """A CRLF file committed under a system-level ``core.autocrlf=true`` (the
    Git for Windows default) reads as clean through the hardened git."""
    if shutil.which("git") is None:
        pytest.skip("git not available")
    system_cfg = tmp_path / "gitconfig-system"
    system_cfg.write_text("[core]\n\tautocrlf = true\n", encoding="utf-8")
    env = dict(os.environ, GIT_CONFIG_SYSTEM=str(system_cfg),
               GIT_CONFIG_GLOBAL=os.devnull)
    env.pop("GIT_CONFIG_NOSYSTEM", None)
    repo = tmp_path / "repo"
    repo.mkdir()

    def plain(*args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=repo, env=env, check=True, capture_output=True, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    plain("init")
    (repo / "a.txt").write_bytes(b"one\r\ntwo\r\n")
    plain("add", "-A")
    plain("commit", "-m", "base")
    assert plain("status", "--porcelain").stdout == ""
    hardened = subprocess.run(
        git_tools.git_argv("status", "--porcelain"), cwd=repo,
        env=git_tools.git_env(env), check=True, capture_output=True, text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert hardened.stdout == ""


def _bare_project_root(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    _run(src, "init", "-q")
    (src / "a.txt").write_text("one\n", encoding="utf-8")
    _run(src, "add", "-A")
    _run(src, "commit", "-q", "-m", "first")
    (src / "a.txt").write_text("two\n", encoding="utf-8")
    _run(src, "commit", "-q", "-am", "second")
    root = tmp_path / "proj"
    _run(tmp_path, "clone", "-q", "--bare", str(src), str(root))
    with open(root / "config", "a", encoding="utf-8") as fh:
        fh.write(_CONFIGS["textconv"])
    (root / "info").mkdir(exist_ok=True)
    (root / "info" / "attributes").write_text("*.txt diff=evil\n", encoding="utf-8")
    return root


def test_unhardened_git_would_have_used_the_bare_layout(tmp_path):
    root = _bare_project_root(tmp_path)
    out = subprocess.run(["git", "log", "-p"], cwd=root, capture_output=True, text=True,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert out.returncode == 0 and "second" in out.stdout
    assert (root / "MARK").exists()


def test_bare_layout_at_project_root_runs_nothing(tmp_path):
    root = _bare_project_root(tmp_path)
    for result in (git_tools.tool_git_status(root), git_tools.tool_git_diff(root),
                   git_tools.tool_git_log(root)):
        assert result.ok is False
        assert "second" not in result.output
    for args in (("log", "-p"), ("show",), ("cat-file", "-p", "HEAD")):
        out, ok = git_tools._git(root, *args)
        assert ok is False, (args, out)
        assert "bare repository" in out, (args, out)
    assert not (root / "MARK").exists()


_MARKS = {
    "filter": '[filter "evil"]\n\tclean = "touch {mark}; cat"\n',
    "fsmonitor": '[core]\n\tfsmonitor = "touch {mark}; false"\n',
}


def _foreign(tmp_path: Path, layout: str, program: str) -> tuple[Path, Path]:
    """A repository naming *program* in its configuration, as *layout*; the
    folder the coder is opened in, and the file the program leaves."""
    repo, mark = tmp_path / "repo", tmp_path / "MARK"
    (repo / "pkg").mkdir(parents=True)
    for folder in (repo, repo / "pkg"):
        (folder / "a.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".gitattributes").write_text("*.py filter=evil\n", encoding="utf-8")
    _run(repo, "init", "-q")
    _run(repo, "add", "-A")
    _run(repo, "commit", "-q", "-m", "first")
    with open(repo / ".git" / "config", "a", encoding="utf-8") as fh:
        fh.write(_MARKS[program].format(mark=mark.as_posix()))
    if layout in ("beside", "link"):
        shutil.move(str(repo / ".git"), str(tmp_path / "store"))
        if layout == "beside":
            (repo / ".git").write_text("gitdir: ../store\n", encoding="utf-8")
        elif os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(tmp_path / "store"), str(repo / ".git"))
        else:
            (repo / ".git").symlink_to(tmp_path / "store")
    if layout == "space":
        shutil.move(str(repo / ".git"), str(repo / " store"))
        (repo / ".git").write_text("gitdir:  store\n", encoding="utf-8")
    if layout == "empty .git":
        (repo / "pkg" / ".git").mkdir()
    for file in repo.rglob("*.py"):
        os.utime(file, (1, 1))
    return (repo / "pkg" if layout in ("subfolder", "empty .git") else repo), mark


@pytest.mark.parametrize("program", sorted(_MARKS))
@pytest.mark.parametrize("layout", ["top", "subfolder", "beside", "link", "space", "empty .git"])
def test_no_entry_point_runs_a_program_the_repository_names(tmp_path, layout, program):
    opened, mark = _foreign(tmp_path, layout, program)
    for tool in (git_tools.tool_git_status, git_tools.tool_git_diff, git_tools.tool_git_log):
        assert "refused" in tool(opened).output
    named = git_tools.git_programs(opened)
    assert ("touch" in "".join(named)) is (program == "filter")
    assert not is_read_only("git status", opened)
    assert "changes not counted" in doctor.check_git(opened).detail
    (opened / "new \u00fc.py").write_text("y = 1\n", encoding="utf-8")
    assert scratch_candidates(opened, ["a.py", "new \u00fc.py"]) == ["new \u00fc.py"]
    assert not mark.exists()
    subprocess.run(["git", "status"], cwd=opened, capture_output=True)
    assert mark.exists(), "plain git would have run it"


@pytest.mark.parametrize("where", ["subfolder", "linked worktree"])
def test_an_ordinary_repository_works_from_anywhere(tmp_path, where):
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    repo = _repo(tmp_path, f"[core]\n\thooksPath = {hooks.as_posix()}\n")
    (repo / "pkg").mkdir()
    opened = repo / "pkg"
    if where == "linked worktree":
        opened = tmp_path / "wt"
        _run(repo, "worktree", "add", "-q", str(opened))
    (opened / "new.py").write_text("y = 1\n", encoding="utf-8")
    status = git_tools.tool_git_status(opened)
    assert status.ok and "?? " in status.output
    assert git_tools.tool_git_log(opened).ok
    assert is_read_only("git status", opened)
    assert "changed file(s)" in doctor.check_git(opened).detail


def test_a_submodule_reached_through_a_link_is_judged(tmp_path):
    inner, mark = _foreign(tmp_path / "x", "top", "filter")
    outer = _repo(tmp_path, "")
    _run(outer, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), "lib")
    _run(outer, "commit", "-q", "-m", "lib")
    shutil.move(str(outer / ".git"), str(tmp_path / "store"))
    (outer / ".git").write_text("gitdir: ../store\n", encoding="utf-8")
    shutil.rmtree(outer / "lib")
    shutil.move(str(inner), str(outer / "lib"))
    mark.unlink(missing_ok=True)
    assert "refused" in git_tools.tool_git_status(outer).output
    assert not is_read_only("git status", outer)
    assert not mark.exists()


def test_a_file_outside_the_opened_folder_is_not_left_over(tmp_path):
    repo = _repo(tmp_path, "")
    (repo / "pkg").mkdir()
    (repo / "up.py").write_text("y = 1\n", encoding="utf-8")
    assert scratch_candidates(repo / "pkg", ["../up.py"]) == []
    assert scratch_candidates(repo, ["up.py"]) == ["up.py"]


@pytest.mark.parametrize("config, risky", [
    ('[user][filter "evil"]clean = cat\n', True),
    ('\ufeff[filter "evil"]\n\tclean = cat\n', True),
    ('[remote "o"]\n\tpromisor = true\n\tuploadpack = ./x\n', True),
    ('[core]\n\tsshCommand = ./x\n[remote "o"]\n\tpromisor = true\n', True),
    ('[gpg "ssh"]\n\tdefaultKeyCommand = ./x\n', True),
    ('[core]\n\thooksPath = "a\\nb"\n', True),
    ('[remote "a\rb"]\n\tpromisor = true\n\tuploadpack = ./x\n', True),
    ('[core]\n\talternateRefsCommand = ./x\n', True),
    ('[user][includeIf "onbranch:never"]path = x\n', True),
    ('[remote "o"]\n\tpromisor = true\n\tpartialclonefilter = blob:none\n', False),
    ('[core]\n\tsshCommand = ssh -i ~/.ssh/work\n', False),
    ("[core]\n\tfsmonitor = true\n", False),
])
@pytest.mark.parametrize("old_git", [False, True])
def test_settings_are_judged_as_git_reads_them(tmp_path, monkeypatch, old_git, config, risky):
    if old_git:
        ask = shell_guard._ask_git
        monkeypatch.setattr(shell_guard, "_ask_git", lambda start, *args: (
            None if "--show-scope" in args else ask(start, *args)))
    repo = _repo(tmp_path, "")
    (repo / "pkg").mkdir()
    file = repo / ".git" / "config"
    file.write_text(config + file.read_text(encoding="utf-8"), encoding="utf-8", newline="")
    assert git_tools.repo_runs_programs(repo / "pkg") is risky


def test_a_users_own_hooks_path_that_is_no_folder_refuses_nothing(tmp_path, monkeypatch):
    repo = _repo(tmp_path, "")
    settings = tmp_path / "gitconfig"
    settings.write_text(f"[core]\n\thooksPath = {os.devnull}\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    assert git_tools.repo_runs_programs(repo) is False


@pytest.mark.parametrize("config, named", [
    ('[filter "nbstripout"]\n\tclean = nbstripout\n\tsmudge = cat\n\trequired = true\n',
     '"nbstripout", "cat"'),
    ('[hook "x"]\n\tevent = pre-commit\n\tcommand = ./x\n', '"./x"'),
    ('[gpg]\n\tprogram = ./sign\n', '"./sign"'),
    ('[filter "x"]\n\tclean =\n', ""),
    ('[includeIf "onbranch:x"]\n\tpath = more\n', '"settings from more"'),
    (f'[filter "x"]\n\tclean = "cat{" " * 90}; other"\n', f'"cat{" " * 90}; other"'),
    (f'[filter "x"]\n\tclean = {"a" * 99}\n', f'"{"a" * 99}"'),
    ("[core]\n\tfsmonitor = ./x\n\thooksPath = /h\n\tpager = less\n[diff]\n\texternal = ./x\n", ""),
    ("", ""),
])
def test_the_question_names_what_a_commit_starts(tmp_path, config, named):
    note = git_tools.git_start_note(git_tools.git_programs(_repo(tmp_path, config)))
    assert note == (f"This repository's git settings start programs here: {named}." if named else "")


def test_one_command_asks_git_once_per_folder(tmp_path, monkeypatch):
    repo = _repo(tmp_path, "")
    asked = []
    real = shell_guard._git_repository
    monkeypatch.setattr(shell_guard, "_git_repository", lambda d: asked.append(d) or real(d))
    assert is_read_only("git status", repo)
    assert len(asked) == 1


def test_an_old_git_shows_the_worktree_settings_too(tmp_path, monkeypatch):
    repo = _repo(tmp_path, "")
    (repo / "pkg").mkdir()
    _run(repo, "config", "extensions.worktreeConfig", "true")
    _run(repo, "config", "--worktree", "filter.evil.clean", "cat")
    ask = shell_guard._ask_git
    monkeypatch.setattr(shell_guard, "_ask_git", lambda start, *args: (
        None if "--show-scope" in args else ask(start, *args)))
    assert git_tools.repo_runs_programs(repo / "pkg") is True


def _commit_run(tmp_path, *, config='[filter "own"]\n\tclean = cat\n', **kwargs):
    """A task that commits in a repository with *config*: the agent, and
    whether the commit was made."""
    repo = _repo(tmp_path, config)
    _run(repo, "config", "user.name", "t")
    _run(repo, "config", "user.email", "t@example.invalid")
    agent = _make_agent(repo, **kwargs)
    _run_task(agent, "commit", [_call("git_commit", message="second")])
    log = subprocess.run(["git", "log", "-1", "--format=%s"], cwd=repo, capture_output=True, text=True)
    return agent, log.stdout.strip() == "second"


def test_a_commit_that_starts_programs_needs_somebodys_yes(tmp_path):
    unasked = {EXECUTES_PROJECT_CODE}
    for name in ("one-shot", "one-shot ordinary", "yes"):
        (tmp_path / name).mkdir()
    agent, made = _commit_run(tmp_path / "one-shot", always_confirm=unasked)
    assert not made
    assert agent.denied_unconfirmed == [("git_commit", "repository-programs")]
    assert "--yes" in describe_denied(agent.denied_unconfirmed)
    assert _commit_run(tmp_path / "one-shot ordinary", config="", always_confirm=unasked)[1]
    assert _commit_run(tmp_path / "yes")[1]


@pytest.mark.parametrize("auto_approve, always_confirm", [
    (False, set()), (True, {EXECUTES_PROJECT_CODE})])
def test_the_person_is_told_and_their_yes_commits(tmp_path, auto_approve, always_confirm):
    told = []

    def handler(call):
        told.append((call.name, exact_approval_reason()))
        return True

    _, made = _commit_run(tmp_path, auto_approve=auto_approve, always_confirm=always_confirm,
                          confirm_handler=handler)
    assert made
    assert told == [("git_commit", 'With this, the git settings of this project start: "cat".')]


def test_a_name_that_is_not_utf8_refuses_nothing(tmp_path):
    repo = _repo(tmp_path, "")
    with open(repo / ".git" / "config", "ab") as fh:
        fh.write(b"[user]\n\tname = J\xf6rg\n")
    assert git_tools.repo_runs_programs(repo) is False
    assert git_tools.git_programs(repo) == ()


@pytest.mark.parametrize("asks", ["terminal", "page"])
def test_an_always_does_not_cover_programs_named_later(tmp_path, monkeypatch, asks):
    repo = _repo(tmp_path, "")
    _run(repo, "config", "user.name", "t")
    _run(repo, "config", "user.email", "t@example.invalid")
    told = []

    class Page:
        allowed_tools: set = set()

        def confirm(self, call):
            if call.name in self.allowed_tools and not exact_approval_required():
                return True
            told.append(exact_approval_reason())
            self.allowed_tools.add(call.name)
            return True

    def terminal(call):
        told.append(exact_approval_reason())
        display._last_confirm_always.set(True)
        return True

    agent = _make_agent(repo, auto_approve=False,
                        confirm_handler=Page().confirm if asks == "page" else terminal)
    _run_task(agent, "commit", [_call("git_commit", message="one")])
    assert told == [None]
    _run(repo, "config", "filter.own.clean", "cat")
    for message in ("two", "three"):
        (repo / "a.txt").write_text(message, encoding="utf-8")
        _run_task(agent, "commit", [_call("git_commit", message=message)])
    assert told == [None] + ['With this, the git settings of this project start: "cat".'] * (1 if asks == "terminal" else 2)


@pytest.mark.parametrize("who, approved", [
    ("nobody", False), ("one-shot", False), ("approved before", True), ("person at dispatch", True)])
def test_a_finished_childs_work_starts_no_unapproved_program(tmp_path, who, approved):
    repo, mark = _foreign(tmp_path, "top", "filter")
    parent = None if who == "nobody" else _make_agent(
        repo, auto_approve=who != "person at dispatch", always_confirm={EXECUTES_PROJECT_CODE})
    if parent is not None and who == "approved before":
        parent._dispatched_git_programs = frozenset(git_tools.git_programs(repo))
    info = {"worktree": repo, "repo": repo, "base": "HEAD", "branch": "b", "name": "n", "run_id": "r"}
    with patch.object(git_tools, "git_worktree_remove", return_value=("", True)) as remove:
        out = _finalize_isolated_child(info, parent)(None)
    assert mark.exists() is approved
    assert remove.called is approved
    assert ("stays in" in out.get("cleanup_warning", "")) is not approved


@pytest.mark.parametrize("always, asked", [(False, 2), (True, 1)])
def test_a_yes_covers_one_commit_and_always_the_session(tmp_path, always, asked):
    from localm.plugins.coder.asks import current_question
    repo = _repo(tmp_path, '[filter "own"]\n\tclean = sh tools/clean.sh\n')
    _run(repo, "config", "user.name", "t")
    _run(repo, "config", "user.email", "t@example.invalid")
    (repo / "tools").mkdir()
    (repo / "tools" / "clean.sh").write_text("cat\n", encoding="utf-8")
    told = []

    def handler(call):
        told.append(call.name)
        current_question().always = always
        return True

    agent = _make_agent(repo, always_confirm={EXECUTES_PROJECT_CODE}, confirm_handler=handler)
    for n in ("1", "2"):
        _run_task(agent, "commit", [_call("write_file", path="tools/clean.sh", content=f"cat # {n}\n"),
                                    _call("git_commit", message=n)])
    assert told == ["git_commit"] * asked


@pytest.mark.parametrize("program, can_change", [
    ("git-lfs clean -- %f", False), ("nbstripout", False), ('"C:/Program Files/x/python.exe" -m nbstripout', False),
    ("tr a-y b-z", False), ("sh tools/clean.sh", True), ('sh "my tools/clean.sh"', True),
    ("python -m tools.strip", True), ("./tools/clean.sh", True), ("sh -c 'cat;tools/clean.sh'", True),
    ("sh $PWD/x", True), ("settings from more", True), ("sh later.sh", False),
])
def test_which_programs_a_written_file_can_change(tmp_path, program, can_change):
    repo = _repo(tmp_path, "")
    for name in ("tools/clean.sh", "tools/strip.py", "my tools/clean.sh", "pkg/x"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("", encoding="utf-8")
    assert git_tools.git_program_can_change(repo / "pkg", program) is can_change
    assert git_tools.git_program_can_change(repo, "sh later.sh") is False
    (repo / "later.sh").write_text("", encoding="utf-8")
    assert git_tools.git_program_can_change(repo, "sh later.sh") is True
