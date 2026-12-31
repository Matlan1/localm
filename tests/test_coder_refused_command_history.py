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


def _run(args, tmp_path, monkeypatch, settings):
    home = tmp_path / "data"
    home.mkdir(exist_ok=True)
    (home / "config.json").write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    import localm.config as config
    monkeypatch.setattr(config, "HOME_DIR", home)
    monkeypatch.setattr(config, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(PluginManager, "is_active", lambda self, name: True)
    cleaned = []
    monkeypatch.setattr(_main, "clear_shell_history_traces", lambda **kw: cleaned.append(kw["task"]))
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(_main.main, args)
    assert result.exit_code != 0, result.output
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
