"""An undo is told to the agent; the small coder wording and launch fixes of the same unit."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from localm.plugins.coder.agent import Agent


class _Recording:
    model_id = "test-model"
    native_tools = False
    supports_grammar = False
    last_usage = {"total_tokens": 5}

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.seen: list[list[dict]] = []

    def chat(self, messages, **kw):
        self.seen.append([dict(m) for m in messages])
        r = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return r

    def chat_stream(self, messages, **kw):
        yield self.chat(messages, **kw)


def _tc(name: str, **args) -> str:
    return "<tool_call>" + json.dumps({"name": name, "args": args}) + "</tool_call>"


def _agent(tmp_path: Path, responses, **kw):
    backend = _Recording(responses)
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        agent = Agent(backend=backend, cwd=tmp_path, auto_approve=True,
                      self_verify=False, **kw)
    return agent, backend


def _edited(tmp_path: Path, **kw):
    (tmp_path / "a.txt").write_text("1\n2\n3\n4\n5\n6\n", encoding="utf-8")
    agent, backend = _agent(tmp_path, [
        _tc("write_file", path="a.txt", content="x\n"), "Done.", "Ok."], **kw)
    agent.run_task("shrink it")
    return agent, backend


def _note_text(agent) -> str:
    sent = [str(m["content"]) for m in agent._messages
            if m["role"] == "user" and "[undo]" in str(m["content"])]
    return "\n".join(sent + list(agent.__dict__.get("_pending_undo_notes", [])))


def test_agent_undo_adds_a_note_the_next_turn_sees(tmp_path):
    agent, backend = _edited(tmp_path)
    msg = agent.undo()
    assert msg is not None and "restored" in msg
    agent.chat("now continue")
    text = "\n".join(str(m["content"]) for m in backend.seen[-1])
    assert "[undo]" in text and "write_file" in text and "a.txt" in text
    assert text.index("[undo]") < text.index("now continue")


def test_roles_alternate_and_the_note_is_inside_the_next_user_message(tmp_path):
    agent, backend = _edited(tmp_path)
    agent.undo()
    assert agent._messages[-1]["role"] == "assistant"
    agent.chat("what does the file contain now?")
    roles = [m["role"] for m in agent._messages]
    assert all(a != b for a, b in zip(roles, roles[1:], strict=False) if a == "user")
    last_user = [m for m in agent._messages if m["role"] == "user"][-1]
    assert "[undo]" in str(last_user["content"])
    assert "what does the file contain now?" in str(last_user["content"])
    assert list(agent.__dict__.get("_pending_undo_notes", [])) == []
    assert sum("[undo]" in str(m["content"]) for m in agent._messages) == 1


def test_pending_note_survives_a_saved_session(tmp_path):
    from localm.plugins.coder.audit import SessionMode
    agent, _ = _edited(tmp_path, mode=SessionMode.LOG)
    agent.undo()
    data = json.loads(agent._checkpoint_path.read_text(encoding="utf-8"))
    assert any("[undo]" in n for n in data["pending_undo_notes"])
    other, _ = _agent(tmp_path, ["Ok."], mode=SessionMode.LOG)
    other.resume_checkpoint(agent.load_checkpoint())
    assert any("[undo]" in n for n in other.__dict__["_pending_undo_notes"])


def test_cli_undo_command_adds_the_note(tmp_path):
    from localm.plugins.coder.cli.repl import _handle_command
    agent, _ = _edited(tmp_path)
    assert _handle_command("/undo", agent) is False
    assert "write_file" in _note_text(agent)


def test_empty_stack_adds_no_note(tmp_path):
    agent, _ = _agent(tmp_path, ["Done."])
    assert agent.undo() is None
    assert _note_text(agent) == ""


def test_six_line_file_reports_six_lines(tmp_path):
    agent, _ = _edited(tmp_path)
    msg = agent.undo()
    assert msg is not None and "(6 lines)" in msg
    assert "(6 lines)" in _note_text(agent)


def test_failed_restore_is_named_in_the_note(tmp_path):
    agent, _ = _edited(tmp_path)
    with patch("localm.storekit.os.replace", side_effect=OSError("denied")):
        msg = agent.undo()
    assert msg is not None and "did NOT fully succeed" in msg
    assert "FAILED" in _note_text(agent)


def test_missing_verify_program_is_could_not_run(tmp_path):
    from localm.plugins.coder.verify import launch_failed, run_verify
    out = run_verify("nosuchprog_xyz --check", tmp_path)
    assert out[0] == 125 and launch_failed(out)
    assert "nosuchprog_xyz" in out[1]


def test_existing_and_builtin_verify_commands_still_run(tmp_path):
    import sys
    from localm.plugins.coder.verify import launch_failed, run_verify
    py = f'"{sys.executable}" -c "raise SystemExit(3)"'
    out = run_verify(py, tmp_path)
    assert out[0] == 3 and not launch_failed(out)
    out = run_verify("echo hi", tmp_path)
    assert out[0] == 0 and not launch_failed(out)


def test_settings_only_trust_prompt_does_not_say_run_them():
    from types import SimpleNamespace
    from localm.plugins.coder.cli import hooks_cli
    hooks = SimpleNamespace(has_commands=lambda: False, has_mcp=lambda: False,
                            has_hooks=lambda: False, has_project_items=lambda: True,
                            needs_trust=lambda: True, trusted=False, own={})
    seen = {}

    def fake_input(prompt):
        seen["prompt"] = prompt
        return "n"

    with patch.object(hooks_cli, "_show_hooks"), \
            patch.object(hooks_cli.console, "input", side_effect=fake_input):
        assert hooks_cli.ask_trust(hooks) == "no"
    assert "Use them?" in seen["prompt"] and "Run them?" not in seen["prompt"]


def test_coder_stub_names_the_plugin_not_an_extra(monkeypatch):
    import importlib
    from click.testing import CliRunner
    from localm.cli import maintenance
    monkeypatch.setattr(maintenance.main, "commands", dict(maintenance.main.commands))
    maintenance.main.commands.pop("coder", None)

    def _boom(mod_name, *a, **kw):
        raise ImportError(mod_name)

    monkeypatch.setattr(importlib, "import_module", _boom)
    maintenance._wire_plugin_cli_entries()
    out = CliRunner().invoke(maintenance.main, ["coder"]).output
    assert "localm plugin install coder" in out
    assert "pip install" not in out
