# SPDX-License-Identifier: AGPL-3.0-or-later
"""localm refuses to change its keys or settings when the coder started it without
the user's approval, however the command was written. Every command here names its
data folder itself, so none reaches the one of this checkout."""

from __future__ import annotations

import json
import os
import sys

import pytest
from click.testing import CliRunner

import localm.config as cfg
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.tools import (
    TOOL_REGISTRY, ToolResult, tool_run_shell, tool_run_shell_background,
)
from localm.plugins.coder.tools.base import command_env
from tests.plugins.coder.test_data_guard import _call, _StubBackend

WINDOWS = os.name == "nt"
REFUSED = "the coder started it"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The data folder of the running localm, with a setting to change."""
    folder = tmp_path / "running"
    folder.mkdir()
    (folder / "config.json").write_text('{"mode": "log"}', encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(folder))
    monkeypatch.setattr(cfg, "HOME_DIR", folder)
    monkeypatch.setattr(cfg, "CONFIG_FILE", folder / "config.json")
    return folder


def _mode(folder) -> str:
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))["mode"]


def _with_home(folder, words: str) -> str:
    """The command line that runs localm with *words* on *folder*."""
    run = f'"{sys.executable}" -m localm {words}'
    return (f'set "LOCALM_HOME={folder}"&& {run}' if WINDOWS
            else f'LOCALM_HOME="{folder}" {run}')


def _script(tmp_path, folder, words: str, kind: str) -> str:
    """A script file that runs localm with *words* on *folder*, and the command that
    starts it."""
    if kind == "python":
        path = tmp_path / "change.py"
        path.write_text(
            "import os, subprocess, sys\n"
            f"env = dict(os.environ, LOCALM_HOME={str(folder)!r})\n"
            f"sys.exit(subprocess.run([sys.executable, '-m', 'localm', *{words.split()!r}],"
            " env=env).returncode)\n", encoding="utf-8")
        return f'"{sys.executable}" change.py'
    line = _with_home(folder, words)
    if WINDOWS:
        (tmp_path / "change.bat").write_text(f"@echo off\n{line}\n", encoding="utf-8")
        return ".\\change.bat"
    (tmp_path / "change.sh").write_text(f"{line}\n", encoding="utf-8")
    return "sh change.sh"


def _command(tmp_path, folder, words, kind):
    return (_with_home(folder, words) if kind == "plain"
            else _script(tmp_path, folder, words, kind))


@pytest.mark.parametrize("kind", ["plain", "shell script", "python"])
def test_a_setting_is_not_changed_however_the_command_is_written(home, tmp_path, kind):
    result = tool_run_shell(tmp_path, command=_command(tmp_path, home, "config mode full", kind),
                            timeout=120)
    assert _mode(home) == "log"
    assert REFUSED in result.output, result.output


def test_a_key_is_not_made_from_a_script(home, tmp_path):
    result = tool_run_shell(
        tmp_path, command=_script(tmp_path, home, "key generate", "shell script"), timeout=120)
    assert not (home / "auth.key").exists()
    assert REFUSED in result.output, result.output


def test_an_approved_command_runs(home, tmp_path):
    with cfg.approved_coder_command(True):
        result = tool_run_shell(tmp_path, command=_with_home(home, "config mode full"),
                                timeout=120)
    assert _mode(home) == "full", result.output


@pytest.mark.parametrize("approved, from_environment", [(True, True), (False, True), (True, False)])
def test_an_approved_command_works_on_the_running_data_folder(
        home, tmp_path, monkeypatch, approved, from_environment):
    """Without it a plain localm command changes the default folder's data."""
    if not from_environment:
        monkeypatch.delenv("LOCALM_HOME")
    (tmp_path / "show.py").write_text(
        "import os\nprint('folder', os.environ.get('LOCALM_HOME'))\n", encoding="utf-8")
    with cfg.approved_coder_command(approved):
        result = tool_run_shell(tmp_path, command=f'"{sys.executable}" show.py', timeout=120)
    assert f"folder {home if approved and from_environment else None}" in result.output


def test_a_project_with_a_data_folder_of_its_own_is_left_alone(home, tmp_path):
    own = tmp_path / "own"
    own.mkdir()
    (own / "config.json").write_text('{"mode": "log"}', encoding="utf-8")
    result = tool_run_shell(tmp_path, command=_with_home(own, "config mode full"), timeout=120)
    assert (_mode(own), _mode(home)) == ("full", "log"), result.output


def test_a_background_command_is_marked_too(home, tmp_path):
    out = tmp_path / "seen.txt"
    code = f"import os; open({str(out)!r}, 'w').write(str(os.environ.get({cfg.CODER_COMMAND_ENV!r})))"
    (tmp_path / "say.py").write_text(code, encoding="utf-8")
    result = tool_run_shell_background(tmp_path, command=f'"{sys.executable}" say.py',
                                       _owner="t")
    assert result.ok, result.output
    from localm.plugins.coder import jobctl
    (job,) = jobctl.list_jobs(owner="t")
    jobctl.get(job["id"])._proc.wait(60)
    assert out.read_text() == cfg.coder_command_mark()[cfg.CODER_COMMAND_ENV]


def _says_its_mark(folder, name):
    """A Python file in *folder* that writes the mark it was started with to a file."""
    out = folder / f"{name}.txt"
    (folder / f"{name}.py").write_text(
        f"import os\nopen({str(out)!r}, 'w').write(str(os.environ.get({cfg.CODER_COMMAND_ENV!r})))\n",
        encoding="utf-8")
    return out


def test_a_look_for_a_linter_is_marked_too(home, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from localm.plugins.coder import predone_checks, pyenv
    monkeypatch.setattr(pyenv, "find_any_python",
                        lambda cwd: SimpleNamespace(python=sys.executable))
    out = _says_its_mark(tmp_path, "flake8")
    predone_checks._tool_command(tmp_path, "flake8", ["a.py"])
    assert out.read_text() == cfg.coder_command_mark()[cfg.CODER_COMMAND_ENV]


def _in_this_process(monkeypatch, *words, mark=None):
    from localm.cli import main
    monkeypatch.setenv(cfg.CODER_COMMAND_ENV,
                       mark or cfg.coder_command_mark()[cfg.CODER_COMMAND_ENV])
    return CliRunner().invoke(main, list(words))


@pytest.mark.parametrize("words", [
    ("key", "list"), ("key", "clear", "--help"), ("config", "--help"), ("status",),
])
def test_a_command_that_changes_nothing_still_runs(home, monkeypatch, words):
    result = _in_this_process(monkeypatch, *words)
    assert result.exit_code == 0 and REFUSED not in result.output, result.output


@pytest.mark.parametrize("words", [
    ("key", "show", "--reveal"), ("key", "clear", "--yes"), ("config", "mode", "full"),
    ("config", "hf_token"),
])
def test_without_a_data_folder_of_its_own_it_is_refused(home, monkeypatch, words):
    monkeypatch.delenv("LOCALM_HOME")
    monkeypatch.setattr(cfg, "home_dir", lambda: home)
    result = _in_this_process(monkeypatch, *words, mark="of another localm")
    assert result.exit_code == 1 and REFUSED in result.output, result.output
    assert _mode(home) == "log"


@pytest.mark.parametrize("answer, after", [("y\n", "full"), ("n\n", "log"), ("", "log")])
def test_in_a_window_the_coder_opened_the_user_is_asked(home, monkeypatch, answer, after):
    from localm import coder_started
    from localm.cli import main
    monkeypatch.setattr(coder_started, "_person_at_terminal", lambda: True)
    monkeypatch.setenv(cfg.CODER_COMMAND_ENV, cfg.coder_command_mark()[cfg.CODER_COMMAND_ENV])
    result = CliRunner().invoke(main, ["config", "mode", "full"], input=answer)
    assert "The coder opened this window" in result.output
    assert (_mode(home), result.exit_code) == (after, 0 if after == "full" else 1), result.output


def test_the_mark_a_localm_inherited_is_replaced_or_taken_away(home, monkeypatch):
    """A server the coder started carries a mark; its own sessions do not pass it on."""
    monkeypatch.setenv(cfg.CODER_COMMAND_ENV, "inherited")
    assert command_env()[cfg.CODER_COMMAND_ENV] not in ("inherited", "")
    with cfg.approved_coder_command(True):
        assert command_env().get(cfg.CODER_COMMAND_ENV) is None
        with cfg.approved_coder_command(False):
            assert command_env().get(cfg.CODER_COMMAND_ENV)


def test_the_mark_names_no_folder(home):
    mark = cfg.coder_command_mark()[cfg.CODER_COMMAND_ENV]
    assert len(mark) == 16 and set(mark) <= set("0123456789abcdef")


def test_only_the_approved_call_runs_without_the_mark(home, tmp_path, monkeypatch):
    seen = []

    def run_shell(cwd, command, **kwargs):
        seen.append((command, bool(cfg.coder_command_mark())))
        return ToolResult.success("ran")

    monkeypatch.setattr(TOOL_REGISTRY["run_shell"], "fn", run_shell)
    agent = Agent(_StubBackend(), cwd=tmp_path, auto_approve=True, always_confirm=set(),
                  confirm_handler=lambda call, **_kw: True)
    for command in ("localm config mode full", "echo hello"):
        agent._execute_tool(_call("run_shell", command=command), interactive=False)
    assert seen == [("localm config mode full", False), ("echo hello", True)]
