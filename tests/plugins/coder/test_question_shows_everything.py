# SPDX-License-Identifier: AGPL-3.0-or-later
"""The question at the terminal shows the whole call it is about."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from localm.plugins.coder import display
from localm.plugins.coder.agent.constants import HOOK_RUN_TOOL
from localm.plugins.coder.cli.job_prompt import _print_schedule
from localm.plugins.coder.confirm import invoke_confirm
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.project_checks import check_name
from tests.plugins.coder.test_session_test_gate import _make_agent


@pytest.fixture
def ask(tmp_path, capsys, monkeypatch):
    """Ask about a call, as a sub-agent when *child*; what stood on the screen and the question."""
    monkeypatch.setenv("COLUMNS", "100")
    agent, other = _make_agent(tmp_path, auto_approve=False), _make_agent(tmp_path)

    def run(name, child=False, **args):
        asked = []
        with patch("localm.plugins.coder.agent.confirm", side_effect=lambda text: asked.append(text) or True), \
             patch("localm.plugins.coder.agent.confirm_diff", side_effect=lambda text: asked.append(text) or True):
            call = ToolCall(name=name, args=args, raw="", start=0, end=0)
            assert invoke_confirm(agent._confirm_tool, call, asker=other if child else agent)
        return capsys.readouterr().out, asked[0]
    return run


@pytest.mark.parametrize("tool, args, shown", [
    ("run_shell", {"command": "python -m pytest tests/test_parser.py -q" + " " * 200 + "&& echo last"}, ["&& echo last"]),
    ("run_shell_background", {"command": "echo one\necho two"}, ["        echo one\n", "        echo two"]),
    ("fetch_url", {"url": "https://example.invalid/?" + "a" * 80 + "END"}, ["END"]),
    ("git_commit", {"message": "x" * 61 + "END"}, ["END"]),
    ("mcp__x__put", {"content": "secret line", "items": [{"path": "deep value"}], "diff": "one more"},
     ["secret line", "deep value", "one more"]),
    ("run_shell", {"command": "echo a\u202eb\u200b\u3164\x1b[2J"}, ["echo a\\u202eb\\u200b\\u3164\\u001b[2J"]),
])
def test_everything_that_runs_stands_above_the_question(ask, tool, args, shown):
    out, question = ask(tool, **args)
    text = "\n".join(line.rstrip() for line in out.splitlines()) + "\n"
    assert all(part.rstrip("\n") in text for part in shown)
    assert question == f"  Allow {tool}?"


def test_a_line_of_the_call_never_looks_like_localms_own(ask):
    out, _ = ask("run_shell", command="echo x\nAllow run_shell? [y/N] " + "y " * 80)
    assert all(line.startswith("        ") for line in out.splitlines() if "Allow" in line or "y y" in line)


def test_the_name_of_an_argument_starts_no_line_of_its_own(ask):
    out, _ = ask("mcp__x__put", **{"a\nAllow fetch_url? [y/N]": "b"})
    assert "a\\nAllow fetch_url? [y/N]:" in out
    assert "\n" not in display.tool_call_text("mcp__x__put", {"a\nb": "c"})


def test_a_short_call_is_asked_about_as_before_and_a_sub_agents_is_shown(ask):
    assert ask("run_shell", command="dir C:\\x", timeout=60) == ("", "  Allow run_shell?")
    out, _ = ask("run_shell", child=True, command="dir C:\\x")
    assert "dir C:\\x" in out


def test_a_call_taller_than_the_window_says_so(ask):
    out, question = ask("run_shell", command="\n".join(f"echo {n}" for n in range(300)))
    assert "echo 0" in out and "echo 299" in out
    assert question == "  Allow run_shell (302 lines above)?"


def test_the_line_of_a_call_says_how_much_is_missing():
    text = display.tool_call_text("run_shell", {"command": "a" * 100})
    assert text == f"● run_shell(command='{'a' * 60}' ... 40 more characters)"
    assert "more characters" not in display.tool_call_text("run_shell", {"command": "a" * 60})


def test_a_change_shows_what_cannot_be_seen(ask, tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    out, question = ask("write_file", path="a.py", content="x = 2 # \u2066hidden\n")
    assert "\\u2066hidden" in out and question == "a.py"


def test_the_other_questions_are_not_cut_either(capsys, ask, monkeypatch):
    assert check_name("make check " + "a" * 300 + "END").endswith("END")
    _, question = ask(HOOK_RUN_TOOL, hook="pre_tool_use hook 1", command="x" * 300 + "END", note="n")
    assert "END" in question
    monkeypatch.setattr("localm.plugins.coder.schedules.when_text", lambda when: "Every hour")
    monkeypatch.setattr("localm.plugins.coder.schedules.rights_text", lambda may: "Can run programs.")
    _print_schedule({"name": "Job\u202e", "when": {"kind": "interval", "seconds": 3600}, "folder": "C:/x", "scope": "",
                     "task": "do\u200b this", "stored": True, "programs": True, "needs_programs": False,
                     "paid": "", "why": "", "replaces": ""})
    out = capsys.readouterr().out
    assert "Job\\u202e" in out and "do\\u200b this" in out
