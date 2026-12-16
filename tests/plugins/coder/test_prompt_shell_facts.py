# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder tells the model which system and which shell run its commands, in
the system prompt of every model family and tool format and in run_shell's own
description (the text native tool calling sends), derived from the launcher
``platform_shell`` itself."""

import sys
from pathlib import Path

import pytest

from localm.plugins.coder.agent.tooldefs import _build_openai_tool_defs
from localm.plugins.coder.prompts import _brief_tool_docs, build_system_prompt
from localm.plugins.coder.tools import TOOL_REGISTRY, base


def _prompt(**kw) -> str:
    return str(build_system_prompt(Path("."), **kw))


@pytest.mark.parametrize("kw", [
    {}, {"model_name": "qwen3-coder-30b"}, {"model_name": "smollm2-135m"},
    {"native_tools": True},
])
def test_every_prompt_names_the_system_and_the_shell(kw):
    prompt = _prompt(**kw)
    assert base.shell_facts(("grep", "search_files", "list_dir", "read_file")) in prompt
    assert "use grep, search_files, list_dir and read_file, not a command" in prompt
    assert f"Commands run on {base.system_name()}" in prompt
    assert base.shell_name() in prompt


def test_a_session_without_the_shell_is_not_told_about_it():
    prompt = _prompt(disabled_tools=frozenset({"run_shell"}))
    assert f"Commands run on {base.system_name()}" not in prompt


def test_only_the_file_tools_the_session_has_are_named():
    prompt = _prompt(disabled_tools=frozenset({"grep", "search_files"}))
    assert "To find, list or read files, use list_dir and read_file, not a command." in prompt
    none = _prompt(disabled_tools=frozenset({"grep", "search_files", "list_dir", "read_file"}))
    assert f"Commands run on {base.system_name()}" in none
    assert "To find, list or read files" not in none


def test_run_shell_describes_the_system_and_shell_where_native_tools_read_it():
    wanted = f"on {base.system_name()}, through {base.shell_name()}"
    assert wanted in TOOL_REGISTRY["run_shell"].description
    [native] = [d for d in _build_openai_tool_defs() if d["function"]["name"] == "run_shell"]
    assert wanted in native["function"]["description"]
    [line] = [ln for ln in str(_brief_tool_docs()).splitlines() if ln.startswith("run_shell(")]
    assert wanted in line


@pytest.mark.skipif(sys.platform != "win32", reason="Windows names cmd.exe")
def test_on_windows_the_shell_is_cmd_and_unix_commands_are_named():
    assert base.shell_name() == "cmd.exe"
    assert base.system_name() == "Windows"
    facts = base.shell_facts()
    assert "cmd.exe" in facts and "grep" in facts and "findstr" in facts


def test_off_windows_the_shell_comes_from_the_launcher(monkeypatch):
    monkeypatch.setattr(base.sys, "platform", "linux")
    name = base.shell_name()
    assert name.startswith("/bin/sh")
    assert base.platform_shell("x")[0] == "/bin/sh"
    assert "findstr" not in base.shell_facts()
