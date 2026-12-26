# SPDX-License-Identifier: AGPL-3.0-or-later
"""A push names the programs the repository makes git start, as a commit does."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from localm.plugins.coder.agent.constants import EXECUTES_PROJECT_CODE
from localm.plugins.coder.agent.run_nothing import refusal
from localm.plugins.coder.display import exact_approval_reason
from localm.plugins.coder.tools import TOOL_REGISTRY, git as git_tools
from tests.plugins.coder.test_git_tools_hardened import _repo, _run
from tests.plugins.coder.test_session_test_gate import _call, _make_agent, _run as _run_task

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


def _with_target(tmp_path: Path, config: str = "", target: str = "") -> tuple[Path, Path]:
    """A repository with *config* and its remote, a bare one beside it with the settings *target*."""
    repo, bare = _repo(tmp_path, config), tmp_path / "remote.git"
    _run(tmp_path, "init", "-q", "--bare", str(bare))
    _run(repo, "config", "remote.origin.url", bare.as_posix())
    with open(bare / "config", "a", encoding="utf-8") as fh:
        fh.write(target)
    return repo, bare


def _hook(folder: Path, name: str, mark: Path) -> None:
    folder.mkdir(exist_ok=True)
    (folder / name).write_text(f'#!/bin/sh\ntouch "{mark.as_posix()}"\n', encoding="utf-8", newline="\n")
    (folder / name).chmod(0o755)


@pytest.mark.parametrize("config, named", [
    ('[remote "origin"]\n\treceivepack = "./x; git-receive-pack"\n', ("./x; git-receive-pack",)),
    ('[remote "other"]\n\treceivepack = ./x\n', ()),
    ("[core]\n\tsshCommand = ./ssh\n\tgitProxy = ./proxy\n\taskPass = ./ask\n", ("./ssh", "./proxy", "./ask")),
    ('[credential]\n\thelper = !./x\n[credential "https://h"]\n\thelper = ./y\n', ("!./x", "./y")),
    ('[credential]\n\thelper = foo\n[alias]\n\tcredential-foo = !./x\n', ("!./x",)),
    ('[remote "origin"]\n\tvcs = x/run\n', ("x/run",)),
    ('[hook "h"]\n\tevent = pre-push\n\tcommand = ./x\n', ("./x",)),
    ("[push]\n\tgpgSign = if-asked\n[gpg]\n\tprogram = ./sign\n", ("./sign",)),
    ("[gpg]\n\tprogram = ./sign\n", ()),
    ('[credential]\n\thelper = manager\n\thelper = cache --timeout=3600\n', ()),
    ('[filter "lfs"]\n\tclean = git-lfs clean -- %f\n\tprocess = git-lfs filter-process\n', ()),
    ('[remote "origin"]\n\tpushurl = git@github.com:a/b.git\n\tpushurl = ssh://git@h:22/a\n[url "https://h/"]\n\tinsteadOf = gh:\n', ()),
    ("", ()),
])
def test_what_a_push_starts(tmp_path, config, named):
    repo, _ = _with_target(tmp_path, config)
    assert git_tools.git_programs(repo, "origin") == named


@pytest.mark.parametrize("url", ["https://github.com/a/b.git", "git@github.com:a/b.git", "ssh://git@h/a", "h:a/b"])
def test_an_ordinary_push_names_nothing_also_with_the_persons_own_programs(tmp_path, monkeypatch, url):
    settings = tmp_path / "gitconfig"
    settings.write_text("[credential]\n\thelper = !mine\n[core]\n\tsshCommand = mine\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    repo = _repo(tmp_path, "")
    _run(repo, "remote", "add", "origin", url)
    assert git_tools.git_programs(repo, "origin") == ()


@pytest.mark.parametrize("way", ["url", "pushurl", "insteadOf", "file", "relative", "path"])
def test_the_hooks_of_a_target_on_this_computer_are_named(tmp_path, way):
    repo, bare = _with_target(tmp_path)
    remote, plain = "origin", bare.as_posix()
    if way == "pushurl":
        _run(repo, "config", "remote.origin.url", "https://h/x")
        _run(repo, "config", "remote.origin.pushurl", plain)
    elif way == "insteadOf":
        _run(repo, "config", "remote.origin.url", "https://h/remote.git")
        _run(repo, "config", f"url.{tmp_path.as_posix()}/.pushInsteadOf", "https://h/")
    elif way == "file":
        _run(repo, "config", "remote.origin.url", bare.as_uri())
    elif way == "relative":
        _run(repo, "config", "remote.origin.url", "../remote")
    elif way == "path":
        remote = plain
    assert git_tools.git_programs(repo, remote) == ()
    _hook(bare / "hooks", "pre-receive", tmp_path / "MARK")
    assert [os.path.samefile(p.removeprefix("hooks in "), bare / "hooks")
            for p in git_tools.git_programs(repo, remote)] == [True]
    assert git_tools.tool_git_push(repo, remote).ok
    assert (tmp_path / "MARK").exists(), "git runs the hook"


@pytest.mark.parametrize("prefix", ["", ":(optional)", "%(prefix)/"])
@pytest.mark.parametrize("after", ['[includeIf "onbranch:never"]\n\tpath = more\n', ""])
def test_every_hooks_folder_a_target_names_counts(tmp_path, after, prefix):
    real = (tmp_path / "remote.git" / "real").as_posix()
    repo, bare = _with_target(tmp_path, target=f"[core]\n\thooksPath = {prefix}{real}\n" + after)
    (bare / ("more" if after else "config.worktree")).write_text("[core]\n\thooksPath = empty\n", encoding="utf-8")
    _hook(bare / "real", "pre-receive", tmp_path / "MARK")
    assert [p.replace("\\", "/") for p in git_tools.git_programs(repo, "origin")] == [f"hooks in {bare.as_posix()}/real"]


def test_a_group_of_remotes_and_a_remote_in_an_old_form_are_judged(tmp_path):
    repo, bare = _with_target(tmp_path)
    _hook(bare / "hooks", "update", tmp_path / "MARK")
    _run(repo, "config", "--rename-section", "remote.origin", "remote.other")
    _run(repo, "config", "remote.origin.prune", "true")
    for group in ("origin", "my.x"):
        _run(repo, "config", f"remotes.{group}", bare.as_posix())
        assert "could not be read" in git_tools.git_programs(repo, group)[0]
    _run(repo, "config", "--unset", "remotes.origin")
    _run(repo, "worktree", "add", "-q", str(tmp_path / "wt"))
    (repo / ".git" / "remotes").mkdir(exist_ok=True)
    (repo / ".git" / "remotes" / "origin").write_text(f"URL: {bare.as_posix()}\n", encoding="utf-8")
    for folder in (repo, tmp_path / "wt"):
        assert "could not be read" in git_tools.git_programs(folder, "origin")[0]


def test_other_programs_of_the_target_and_of_a_submodule_are_named(tmp_path):
    repo, bare = _with_target(tmp_path, target='[hook "h"]\n\tevent = pre-receive\n\tcommand = ./there\n')
    assert git_tools.git_programs(repo, "origin") == ("./there",)
    assert git_tools.git_programs(repo, "//nas.invalid/team/x.git") == ("hooks in " + os.path.normpath("//nas.invalid/team/x.git"),)
    (tmp_path / "sub").mkdir()
    inner = _repo(tmp_path / "sub", "")
    _run(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(inner), "lib")
    _run(repo / "lib", "config", "core.sshCommand", "./below")
    assert "./below" not in git_tools.git_programs(repo, "origin")
    _run(repo, "config", "push.recurseSubmodules", "on-demand")
    assert "./below" in git_tools.git_programs(repo, "origin")
    _run(repo / "lib", "config", "remotes.origin", "other")
    assert "could not be read" in git_tools.git_programs(repo, "origin")[0]


def _push_run(tmp_path: Path, monkeypatch, config: str, **kwargs):
    monkeypatch.setattr("localm.netpolicy.network_mode", lambda *a, **k: "allow")
    repo, bare = _with_target(tmp_path, config)
    agent = _make_agent(repo, **kwargs)
    _run_task(agent, "push", [_call("git_push")])
    heads = subprocess.run(["git", "branch"], cwd=bare, capture_output=True, text=True).stdout
    return agent, bool(heads.strip())


_OWN = '[remote "origin"]\n\treceivepack = git-receive-pack\n[core]\n\taskPass = ./ask\n'


def test_a_push_that_starts_programs_needs_somebodys_yes(tmp_path, monkeypatch):
    for name in ("one-shot", "ordinary", "yes", "asked"):
        (tmp_path / name).mkdir()
    unasked = {EXECUTES_PROJECT_CODE}
    agent, pushed = _push_run(tmp_path / "one-shot", monkeypatch, _OWN, always_confirm=unasked)
    assert not pushed
    assert agent.denied_unconfirmed == [("git_push", "repository-programs")]
    assert _push_run(tmp_path / "ordinary", monkeypatch, "", always_confirm=unasked)[1]
    assert _push_run(tmp_path / "yes", monkeypatch, _OWN)[1]
    told = []
    assert _push_run(tmp_path / "asked", monkeypatch, _OWN, auto_approve=False,
                     confirm_handler=lambda call: told.append(exact_approval_reason()) or True)[1]
    assert told == ['This repository\'s git settings start programs here: "./ask".']


def test_with_running_switched_off_only_an_ordinary_push_goes(tmp_path):
    repo, _ = _with_target(tmp_path, '[filter "x"]\n\tclean = cat\n')
    tool = TOOL_REGISTRY["git_push"]
    assert refusal("git_push", {}, tool, repo, False) is None
    _run(repo, "config", "core.sshCommand", "./x")
    assert "names a program" in str(refusal("git_push", {}, tool, repo, False))
