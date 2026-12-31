# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder command that ends before its settings are read leaves no line in the shell history in privacy mode."""

import json

import pytest
from click.testing import CliRunner

from localm.plugins.coder.cli import _main
from localm.plugins.engine import PluginManager

REFUSED = {
    "no task for --estimate": ["--estimate"],
    "--until with --run-nothing": ["the task", "--until", "true", "--run-nothing"],
    "a task after --resume": ["--resume", "do the thing"],
    "a key that cannot be sent": ["--api-key", "bad\x01key", "the task"],
    "a number that is none": ["--max-turns", "abc", "the task"],
    "an unknown option": ["--no-such-option"],
}


def _run(args, tmp_path, monkeypatch, settings, active=True, code=None):
    home = tmp_path / "data"
    home.mkdir(exist_ok=True)
    (home / "config.json").write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    import localm.config as config
    monkeypatch.setattr(config, "HOME_DIR", home)
    monkeypatch.setattr(config, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(PluginManager, "is_active", lambda self, name: active)
    cleaned = []
    monkeypatch.setattr(_main, "clear_shell_history_traces", lambda **kw: cleaned.append(kw["task"]))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(_main.main, args)
    assert result.exit_code == code if code is not None else result.exit_code != 0, result.output
    return cleaned


@pytest.mark.parametrize("args", REFUSED.values(), ids=REFUSED.keys())
def test_a_refused_command_is_cleaned_in_privacy_mode(args, tmp_path, monkeypatch):
    assert len(_run(args, tmp_path, monkeypatch, {"coder_mode": "privacy"})) == 1


@pytest.mark.parametrize("args", REFUSED.values(), ids=REFUSED.keys())
def test_a_refused_command_stays_outside_privacy_mode(args, tmp_path, monkeypatch):
    assert _run(args, tmp_path, monkeypatch, {"coder_mode": "full"}) == []


@pytest.mark.parametrize("flag", [["--mode", "privacy"], ["--mode=privacy"]])
def test_the_mode_on_the_command_line_counts_for_a_command_that_is_not_read(flag, tmp_path, monkeypatch):
    assert len(_run([*flag, "--max-turns", "abc"], tmp_path, monkeypatch, {"coder_mode": "full"})) == 1


@pytest.mark.parametrize("folder_option", [["-c", "{}"], ["-c{}"], ["-yc", "{}"], ["--cwd", "{}"], ["--cwd={}"]])
def test_the_folder_on_the_command_line_decides_for_a_command_that_is_not_read(folder_option, tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".localcoder").mkdir(parents=True)
    (project / ".localcoder" / "config.toml").write_text('mode = "privacy"\n', encoding="utf-8")
    args = [part.format(project) for part in folder_option]

    assert len(_run([*args, "--max-turns", "abc"], tmp_path, monkeypatch, {"coder_mode": "full"})) == 1


@pytest.mark.parametrize("own_mode, cleaned", [("full", 0), ("privacy", 1)])
def test_a_project_config_that_cannot_be_read_leaves_it_to_the_own_setting(own_mode, cleaned, tmp_path, monkeypatch):
    (tmp_path / ".localcoder").mkdir()
    (tmp_path / ".localcoder" / "config.toml").write_text("mode = [broken\n", encoding="utf-8")

    assert len(_run(["the task"], tmp_path, monkeypatch, {"coder_mode": own_mode})) == cleaned


@pytest.mark.parametrize("args", [["the task", "--help"], ["-h", "the task"]])
@pytest.mark.parametrize("own_mode, cleaned", [("full", []), ("privacy", ["the task"])])
def test_a_command_that_only_shows_the_help_is_cleaned_in_privacy_mode(args, own_mode, cleaned, tmp_path, monkeypatch):
    assert _run(args, tmp_path, monkeypatch, {"coder_mode": own_mode}, code=0) == cleaned


def test_an_empty_argument_is_not_taken_for_an_option(tmp_path, monkeypatch):
    args = ["--mode", "privacy", "--system", "", "--max-turns", "abc"]

    assert len(_run(args, tmp_path, monkeypatch, {"coder_mode": "full"})) == 1


def test_the_task_of_a_line_that_is_not_read_is_the_task(tmp_path, monkeypatch):
    args = ["--cwd", str(tmp_path), "--until", "pytest -x", "rotate the secret key", "--max-turns", "abc"]

    assert _run(args, tmp_path, monkeypatch, {"coder_mode": "privacy"}) == ["rotate the secret key"]


@pytest.mark.parametrize("flag", ["--yes=1", "--help=1"])
@pytest.mark.parametrize("own_mode, asked, cleaned", [("full", "privacy", 1), ("privacy", "full", 0)])
def test_the_mode_behind_a_flag_with_a_value_counts(flag, own_mode, asked, cleaned, tmp_path, monkeypatch):
    args = [flag, "--mode", asked, "the task"]

    assert len(_run(args, tmp_path, monkeypatch, {"coder_mode": own_mode})) == cleaned


@pytest.mark.parametrize("own_mode, cleaned", [("full", 0), ("privacy", 1)])
def test_a_command_refused_because_the_coder_is_not_active_is_cleaned(own_mode, cleaned, tmp_path, monkeypatch):
    assert len(_run(["the task"], tmp_path, monkeypatch, {"coder_mode": own_mode}, active=False)) == cleaned
