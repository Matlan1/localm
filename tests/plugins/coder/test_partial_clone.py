# SPDX-License-Identifier: AGPL-3.0-or-later
"""In a partial clone a command the coder runs without asking downloads nothing
through git, unless the network mode is ``allow``."""

import os
import shutil
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.coder import display
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.tools import git as git_tools

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(cwd, *args):
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_NO_LAZY_FETCH="1")
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "core.autocrlf=false", *args], cwd=cwd, env=env,
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture()
def clone(tmp_path):
    """A blobless clone of a two-commit repository: the first commit's file is not downloaded."""
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q")
    for text, message in (("one\n", "one"), ("two\n", "two")):
        (src / "a.txt").write_text(text, encoding="utf-8")
        _git(src, "add", "a.txt")
        _git(src, "commit", "-q", "-m", message)
    _git(src, "config", "uploadpack.allowFilter", "true")
    subprocess.run(["git", "clone", "-q", "--no-local", "--filter=blob:none", src.as_uri(), "part"],
                   cwd=tmp_path, check=True, capture_output=True)
    part = tmp_path / "part"
    assert _missing(part) == 1
    return part


def _missing(repo):
    listed = _git(repo, "rev-list", "--objects", "--all", "--missing=print")
    return sum(1 for line in listed.splitlines() if line.startswith("?"))


def _agent(cwd):
    from localm.plugins.coder.agent import Agent
    backend = MagicMock()
    backend.model_id = "m"
    backend.native_tools = False
    backend.supports_grammar = False
    backend.last_usage = {}
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=cwd, auto_approve=False)
    agent._audit = MagicMock()
    return agent


def _run(agent, command):
    call = ToolCall(name="run_shell", args={"command": command}, raw="", start=0, end=0)
    return agent._execute_tool(call, interactive=True)


def _answer(monkeypatch, reply):
    prompts = []
    monkeypatch.setattr(display.console, "input",
                        lambda prompt="": prompts.append(prompt) or reply)
    return prompts


@pytest.mark.parametrize("command", ["git log -p", "git show HEAD~1", "git blame a.txt"])
def test_a_command_run_without_asking_downloads_nothing(clone, monkeypatch, command):
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "n")

    result = _run(agent, command)

    assert _missing(clone) == 1
    assert prompts == []
    assert not result.ok
    assert "has not downloaded" in result.output, result.output


def test_the_same_command_again_asks_and_then_downloads(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "y")
    _run(agent, "git log -p")
    assert prompts == []

    result = _run(agent, "git log -p")

    assert len(prompts) == 1
    assert result.ok, result.output
    assert _missing(clone) == 0


def test_history_without_file_contents_runs_without_asking(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "off")
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "n")

    result = _run(agent, "git log --oneline")

    assert result.ok and "two" in result.output, result.output
    assert prompts == []


def test_network_mode_allow_downloads_without_asking(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "allow")
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "n")

    result = _run(agent, "git log -p")

    assert result.ok, result.output
    assert prompts == []
    assert _missing(clone) == 0


@pytest.mark.parametrize("mode, left", [("ask", 1), ("allow", 0)])
def test_the_git_diff_tool_downloads_only_in_allow_mode(clone, monkeypatch, mode, left):
    monkeypatch.setenv("LOCALM_NET_MODE", mode)
    _git(clone, "reset", "-q", "--soft", "HEAD~1")

    result = git_tools.tool_git_diff(clone, staged=True)

    assert _missing(clone) == left
    assert result.ok is (left == 0), result.output


def test_a_git_that_cannot_be_kept_from_downloading_asks(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    monkeypatch.setattr(git_tools, "_stops_lazy_fetch", lambda: False)
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "n")

    _run(agent, "git log -p")
    refused = git_tools.tool_git_log(clone)

    assert len(prompts) == 1
    assert _missing(clone) == 1
    assert not refused.ok and "asks first" in refused.output


def test_a_piped_command_that_was_left_without_objects_asks_the_next_time(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "n")

    _run(agent, "git log -p | sort")
    assert prompts == []
    _run(agent, "git log -p | sort")

    assert len(prompts) == 1
    assert _missing(clone) == 1


def test_a_command_that_hides_its_errors_asks_at_once(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    agent = _agent(clone)
    prompts = _answer(monkeypatch, "n")

    _run(agent, "git log -p 2>nul" if os.name == "nt" else "git log -p 2>/dev/null")

    assert len(prompts) == 1
    assert _missing(clone) == 1


def test_git_status_does_not_download_with_an_older_git(clone, monkeypatch):
    monkeypatch.setenv("LOCALM_NET_MODE", "ask")
    monkeypatch.setattr(git_tools, "_stops_lazy_fetch", lambda: False)
    monkeypatch.setattr(git_tools, "_read_env", lambda: None)
    _git(clone, "reset", "-q", "--soft", "HEAD~1")
    _git(clone, "mv", "a.txt", "b.txt")

    result = git_tools.tool_git_status(clone)

    assert result.ok, result.output
    assert _missing(clone) == 1
