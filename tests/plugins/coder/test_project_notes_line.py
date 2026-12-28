# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the model and the person are told about the project notes
(LOCALCODER.md): the mark in a folder that is not trusted, and the line that says
the model is given them."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from localm.plugins.coder import display, hook_trust
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.cli import _main, goal, repl
from localm.plugins.coder.hooks import ToolHooks
from localm.plugins.coder.memory import UNTRUSTED_NOTES
from localm.plugins.coder.sessions import CoderSession
from localm.plugins.engine import PluginManager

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
    marked = UNTRUSTED_NOTES in prompt
    mark = f"{UNTRUSTED_NOTES}\n\n" if marked else ""
    assert f"## Project Memory\n\n{mark}use tabs" in prompt
    return marked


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
    child.reload_memory()
    assert _marked(child)
    events = []
    child.on_event = events.append
    child.apply_project_trust(interactive=True)
    assert events == []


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
    assert AFTER_NO in " ".join(capsys.readouterr().out.split()) and _marked(agent)
    repl._handle_command("/hooks", agent)
    assert "Project notes" not in capsys.readouterr().out


@pytest.mark.parametrize("restricted", [False, True])
def test_a_task_follows_trust_given_and_withdrawn_elsewhere(tmp_path, restricted):
    folder = _folder(tmp_path / "p")
    sent = []
    backend = SimpleNamespace(model_id="stub", native_tools=False)
    backend.chat = lambda messages, **kw: sent.append(str(messages[0]["content"])) or "done"
    session = CoderSession(folder, backend, auto_verify=False, restricted=restricted)

    def task():
        session.run_estimate("x")
        return UNTRUSTED_NOTES in sent[-1], [
            e["text"] for e in session.history if str(e.get("code", "")).startswith("notes_")]

    assert task() == (False, [GIVEN])
    (folder / ".localcoder").mkdir()
    config = folder / ".localcoder" / "config.toml"
    config.write_text(NEEDS_TRUST["hooks"][1], encoding="utf-8")
    assert task() == (True, [GIVEN, INFO])
    config.write_text(NEEDS_TRUST["hooks"][1] + "# changed\n", encoding="utf-8")
    _trust(folder)
    assert task() == (False, [GIVEN, INFO, GIVEN])
    hook_trust.forget_trust(ToolHooks.load(folder).trust_path)
    assert task() == (True, [GIVEN, INFO, GIVEN, INFO])


def test_the_terminal_says_a_change_made_elsewhere_once_at_the_next_task(tmp_path, capsys):
    folder = _folder(tmp_path / "p", "hooks")
    agent = _agent(folder)
    assert agent.notes_news()[2] == INFO
    _trust(folder)
    agent.apply_project_trust(interactive=True)
    agent.apply_project_trust(interactive=True)
    assert " ".join(capsys.readouterr().out.split()) == GIVEN


def test_the_line_names_the_file_the_model_was_given(tmp_path):
    folder = _folder(tmp_path / "p", "instructions", notes="")
    (folder / ".localcoder" / "memory.md").write_text("use tabs\n", encoding="utf-8")
    _trust(folder)
    agent = _agent(folder)
    (folder / "LOCALCODER.md").write_text("use spaces\n", encoding="utf-8")
    assert agent.project_notes()[1] == ".localcoder/memory.md"
    agent.reload_memory()
    assert agent.project_notes()[1] == "LOCALCODER.md" and "use spaces" in agent._system_prompt


def test_notes_of_a_folder_no_longer_trusted_leave_a_restricted_session(tmp_path):
    folder = _folder(tmp_path / "p", "instructions", notes="")
    (folder / ".localcoder" / "memory.md").write_text("use tabs\n", encoding="utf-8")
    _trust(folder)
    agent = _agent(folder, restricted=True)
    assert "use tabs" in agent._system_prompt
    hook_trust.forget_trust(ToolHooks.load(folder).trust_path)
    agent.reindex()
    agent.apply_project_trust()
    assert "use tabs" not in agent._system_prompt and agent.project_notes() is None


@pytest.mark.parametrize("args, stream", [(["do x"], "stderr"), ([], "stdout")])
def test_the_start_says_it_once_on_the_right_stream(tmp_path, monkeypatch, args, stream):
    PluginManager(None).set_installed_state("coder", True)
    backend = MagicMock(model_id="stub", native_tools=False, _base_url="http://127.0.0.1:9/v1")
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
    monkeypatch.setattr(_main, "_repl", MagicMock())
    monkeypatch.setattr(_main, "run_single_task", MagicMock())
    monkeypatch.setattr(_main, "finish_agent", lambda a: None)
    folder = _folder(tmp_path / "p")
    result = CliRunner().invoke(_main.main, ["-m", "stub", "--cwd", str(folder), *args])
    assert " ".join(getattr(result, stream).split()).count(GIVEN) == 1, result.output
    assert " ".join(result.output.split()).count("Project notes:") == 1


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
    agent = SimpleNamespace(_note_typed_request=lambda task: None, _look_at_list=lambda: None, _gone_asks=frozenset(), goal_met=lambda text, command: text, goal_missed=lambda text, said, tests: text,
                            run_task=lambda task, **kw: tasks.append(task) or "done")
    monkeypatch.setattr("localm.plugins.coder.cli._run_verify", lambda *a: (code, "out"))
    goal._run_goal_loop(agent, "fix it", ["npm", "test"], 1, tmp_path)
    out = " ".join("".join(capsys.readouterr()).split())
    assert "until `npm test` exits 0" in out and end in out
    assert "running `npm test`" in tasks[0]
