# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the model and the person are told about the project notes
(LOCALCODER.md): the mark in a folder that is not trusted, and the line that says
the model is given them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from localm.plugins.coder import display, hook_trust
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.cli import goal, repl
from localm.plugins.coder.hooks import ToolHooks
from localm.plugins.coder.memory import UNTRUSTED_NOTES
from localm.plugins.coder.sessions import CoderSession

GIVEN = "Project notes: LOCALCODER.md is given to the model."
INFO = "Project notes: LOCALCODER.md is given to the model, as information only."
AFTER_NO = "Project notes: LOCALCODER.md is still given to the model, as information only."
NEEDS_TRUST = {
    "instructions": ("system.md", "Be brief.\n"),
    "hooks": ("config.toml", '[[hooks.pre_tool_use]]\ncommand = ["echo", "x"]\n'),
    "mcp": ("config.toml", '[mcp.servers.x]\ncommand = "none-such"\n'),
    "verify": ("config.toml", 'verify = "echo ok"\n'),
    "unreadable": ("config.toml", "verify = = \n"),
}


def _folder(root, kind=None, notes="use tabs\n"):
    root.mkdir()
    if notes:
        (root / "LOCALCODER.md").write_text(notes, encoding="utf-8")
    if kind:
        name, text = NEEDS_TRUST[kind]
        (root / ".localcoder").mkdir()
        (root / ".localcoder" / name).write_text(text, encoding="utf-8")
    return root


def _agent(folder, **kwargs):
    backend = SimpleNamespace(model_id="stub", native_tools=False)
    return Agent(backend=backend, cwd=folder, self_verify=False, **kwargs)


def _marked(agent) -> bool:
    prompt = str(agent._system_prompt)
    assert "use tabs" in prompt
    before = prompt[:prompt.index("use tabs")]
    return before.endswith(f"## Project Memory\n\n{UNTRUSTED_NOTES}\n\n")


def _trust(folder):
    hooks = ToolHooks.load(folder)
    hook_trust.remember_trust(hooks.trust_path, hooks.digest)


@pytest.mark.parametrize("kind", sorted(NEEDS_TRUST))
def test_a_local_model_gets_the_notes_marked_until_the_folder_is_trusted(tmp_path, kind):
    folder = _folder(tmp_path / "p", kind)
    agent = _agent(folder)
    assert _marked(agent) and agent.project_notes()[2] == INFO
    if kind != "unreadable":
        _trust(folder)
        assert agent.apply_project_trust() is True
        assert not _marked(agent) and agent.project_notes()[2] == GIVEN


def test_a_folder_with_only_notes_is_not_marked(tmp_path):
    agent = _agent(_folder(tmp_path / "p"))
    assert not _marked(agent) and agent.project_notes()[2] == GIVEN


def test_no_notes_no_line_and_no_mark(tmp_path):
    agent = _agent(_folder(tmp_path / "p", "hooks", notes=""))
    assert agent.project_notes() is None and UNTRUSTED_NOTES not in str(agent._system_prompt)


def test_a_session_that_loads_no_hooks_gets_the_mark_too(tmp_path):
    agent = _agent(_folder(tmp_path / "p", "hooks"), restricted=True)
    assert agent._tool_hooks is None and _marked(agent)


def test_the_mark_follows_the_session_into_another_folder(tmp_path):
    agent = _agent(_folder(tmp_path / "a", "hooks"))
    agent._tool_hooks.revoke()
    agent.set_cwd(_folder(tmp_path / "b"))
    assert not _marked(agent)
    agent.set_cwd(tmp_path / "a")
    assert _marked(agent)


def test_a_sub_agent_in_a_copy_of_a_trusted_folder_is_not_told_otherwise(tmp_path):
    folder = _folder(tmp_path / "p", "hooks")
    _trust(folder)
    parent = _agent(folder)
    child = _agent(_folder(tmp_path / "copy", "hooks"), parent=parent)
    assert not _marked(child)
    parent._tool_hooks.revoke()
    child._rebuild_system_prompt()
    assert _marked(child)


@pytest.mark.parametrize("answer, line", [("a", GIVEN), ("y", GIVEN), ("", AFTER_NO)])
def test_cd_says_what_the_model_is_given_after_the_question(
        tmp_path, monkeypatch, capsys, answer, line):
    agent = _agent(_folder(tmp_path / "a", notes=""))
    folder = _folder(tmp_path / "b", "hooks")
    monkeypatch.setattr(display.console, "input", lambda *a, **k: answer)
    repl._handle_command(f"/cd {folder}", agent)
    assert " ".join(capsys.readouterr().out.split()).count("Project notes:") == 1
    assert agent.project_notes()[2] == line and _marked(agent) is (line == AFTER_NO)


def test_hooks_trust_and_forget_say_it_and_change_the_prompt(tmp_path, capsys):
    agent = _agent(_folder(tmp_path / "p", "hooks"))
    repl._handle_command("/hooks trust", agent)
    assert GIVEN in " ".join(capsys.readouterr().out.split()) and not _marked(agent)
    repl._handle_command("/hooks forget", agent)
    assert AFTER_NO in " ".join(capsys.readouterr().out.split())
    agent.apply_project_trust()
    assert _marked(agent)


def test_the_page_is_told_at_the_start_after_a_move_and_after_a_yes(tmp_path):
    backend = SimpleNamespace(model_id="stub", native_tools=False)
    session = CoderSession(_folder(tmp_path / "a", "hooks"), backend, auto_verify=False)

    def said():
        return [(e["code"], e["file"], e["text"]) for e in session.history
                if str(e.get("code", "")).startswith("notes_")]

    assert said() == [("notes_info", "LOCALCODER.md", INFO)]
    _trust(tmp_path / "a")
    session.agent.apply_project_trust()
    assert said()[1:] == [("notes_given", "LOCALCODER.md", GIVEN)]
    session.set_cwd(_folder(tmp_path / "b", notes=""))
    assert len(said()) == 2
    session.set_cwd(_folder(tmp_path / "c"))
    assert said()[2:] == [("notes_given", "LOCALCODER.md", GIVEN)]


def test_notes_from_another_file_are_named(tmp_path):
    folder = _folder(tmp_path / "p", "instructions", notes="")
    (folder / ".localcoder" / "memory.md").write_text("use tabs\n", encoding="utf-8")
    assert _agent(folder).project_notes() is None
    _trust(folder)
    assert _agent(folder).project_notes()[1:] == (
        ".localcoder/memory.md", "Project notes: .localcoder/memory.md is given to the model.")


@pytest.mark.parametrize("code, end", [(0, "Goal met: `npm test` exited 0"),
                                       (1, "Goal NOT met: `npm test` still failing")])
def test_goal_mode_shows_a_list_command_as_typed(tmp_path, monkeypatch, capsys, code, end):
    tasks = []
    agent = SimpleNamespace(_note_typed_request=lambda task: None,
                            run_task=lambda task, **kw: tasks.append(task) or "done")
    monkeypatch.setattr("localm.plugins.coder.cli._run_verify", lambda *a: (code, "out"))
    goal._run_goal_loop(agent, "fix it", ["npm", "test"], 1, tmp_path)
    out = " ".join("".join(capsys.readouterr()).split())
    assert "until `npm test` exits 0" in out and end in out
    assert "running `npm test`" in tasks[0]
