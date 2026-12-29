# SPDX-License-Identifier: AGPL-3.0-or-later
"""A run that ends normally keeps its conversation as a FINISHED checkpoint, so
`--resume`, the REPL's /resume and the GUI's "Continue last session" continue it.
An interrupted run keeps behaving as before, privacy mode writes nothing, and a
project keeps its newest finished sessions and never prunes a live one."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from localm.plugins.coder.agent import Agent
from localm.plugins.coder.agent import checkpoint as checkpoint_mod
from localm.plugins.coder.agent import persistence as persistence_mod
from localm.plugins.coder.agent.checkpoint import (
    _checkpoint_path_for,
    checkpoint_info,
    describe_saved_session,
    list_checkpoints,
)
from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.cli import _main
from localm.plugins.coder.cli import repl as repl_mod


class _Backend:
    """Answers every call with one plain reply and records the messages."""

    model_id = "stub-model"
    native_tools = False
    supports_grammar = False

    def __init__(self):
        self.calls = 0
        self.seen: list = []
        self.last_usage: dict = {}
        self.last_reasoning = ""

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.seen.append([dict(m) for m in messages])
        return "Done."

    def chat_stream(self, messages, on_reasoning=None, **kwargs):
        yield self.chat(messages)

    def set_tools(self, tool_defs):
        pass

    def context_capacity(self):
        return None


@pytest.fixture
def proj(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    p = tmp_path / "proj"
    p.mkdir()
    return p


def _agent(proj: Path, backend=None, mode=SessionMode.LOG) -> Agent:
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        pm.build.return_value.truncated = False
        return Agent(backend or _Backend(), cwd=proj, mode=mode,
                     auto_approve=True, self_verify=False)


def _finish_one(proj: Path, task: str = "what is in this project?",
                mode=SessionMode.LOG) -> Agent:
    agent = _agent(proj, mode=mode)
    agent.run_task(task)
    return agent


def _states(proj: Path) -> dict:
    return {e["id"]: e["state"] for e in list_checkpoints(proj)}


def test_a_finished_run_keeps_a_finished_checkpoint(proj):
    agent = _finish_one(proj)
    assert _states(proj) == {agent._checkpoint_id: "finished"}
    assert checkpoint_info(proj)["state"] == "finished"


def test_an_interrupted_run_stays_interrupted(proj):
    agent = _agent(proj)
    with patch.object(Agent, "_call_llm", side_effect=KeyboardInterrupt), \
         pytest.raises(KeyboardInterrupt):
        agent.chat("refactor the parser")
    assert _states(proj) == {agent._checkpoint_id: "interrupted"}


def test_privacy_mode_writes_no_checkpoint_after_a_finished_run(proj):
    _finish_one(proj, mode=SessionMode.PRIVACY)
    assert list_checkpoints(proj) == []
    assert checkpoint_info(proj) is None


def test_a_sub_agent_keeps_no_checkpoint(proj):
    parent = _agent(proj)
    with patch("localm.plugins.coder.agent.ProjectMap") as pm, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        pm.build.return_value.file_count.return_value = 0
        pm.build.return_value.truncated = False
        child = Agent(_Backend(), cwd=proj, mode=SessionMode.LOG, auto_approve=True,
                      self_verify=False, parent=parent)
    child.run_task("look at one file")
    assert list_checkpoints(proj) == []


def test_finished_sessions_beyond_the_newest_are_pruned_and_interrupted_are_spared(
        proj, monkeypatch):
    monkeypatch.setattr(checkpoint_mod, "FINISHED_SESSIONS_KEPT", 2)
    monkeypatch.setattr(persistence_mod, "prune_finished_checkpoints",
                        lambda cwd, keep_id: checkpoint_mod.prune_finished_checkpoints(
                            cwd, keep_id, keep=2))
    interrupted = _agent(proj)
    with patch.object(Agent, "_call_llm", side_effect=KeyboardInterrupt), \
         pytest.raises(KeyboardInterrupt):
        interrupted.chat("half done")
    runs = []
    for n in range(4):
        runs.append(_finish_one(proj, f"task {n}"))
        os.utime(_checkpoint_path_for(proj, runs[-1]._checkpoint_id),
                 (1_000_000 + n, 1_000_000 + n))
    states = _states(proj)
    assert states[interrupted._checkpoint_id] == "interrupted"
    assert {runs[2]._checkpoint_id, runs[3]._checkpoint_id} <= set(states)
    assert runs[0]._checkpoint_id not in states


def test_two_live_gui_sessions_on_one_project_both_keep_their_finished_checkpoint(
        proj, monkeypatch):
    from localm.plugins.coder.sessions import CoderSession, SessionManager
    monkeypatch.setattr(persistence_mod, "prune_finished_checkpoints",
                        lambda cwd, keep_id: checkpoint_mod.prune_finished_checkpoints(
                            cwd, keep_id, keep=1))
    mgr = SessionManager()
    sessions = []
    try:
        for n in range(2):
            session = CoderSession(proj, _Backend(), auto_approve=True, mode="log")
            mgr.create(session)
            sessions.append(session)
            assert session.send_message(f"task {n}") == "started"
            session._thread.join(timeout=20)
            os.utime(_checkpoint_path_for(proj, session.checkpoint_id),
                     (1_000_000 + n, 1_000_000 + n))
        for session in sessions:
            assert _checkpoint_path_for(proj, session.checkpoint_id).is_file(), (
                "a finished save in one live session deleted another live "
                "session's checkpoint")
    finally:
        for session in sessions:
            mgr.remove(session.id)
            session.close()


def test_a_failed_finish_save_leaves_no_stale_interrupted_file(proj):
    agent = _agent(proj)
    with patch.object(Agent, "_call_llm", side_effect=KeyboardInterrupt), \
         pytest.raises(KeyboardInterrupt):
        agent.chat("half done")
    assert _states(proj) == {agent._checkpoint_id: "interrupted"}
    with patch.object(Agent, "save_checkpoint", return_value=False):
        agent.run_task("now finish")
    assert list_checkpoints(proj) == []


def test_a_save_that_raises_at_the_end_of_a_run_does_not_fail_the_run(proj):
    agent = _agent(proj)
    with patch.object(Agent, "save_checkpoint", side_effect=OSError("disk full")):
        assert agent.run_task("what is in this project?").startswith("Done.")
    assert list_checkpoints(proj) == []


def test_cli_resume_after_a_finished_one_shot_continues_the_conversation(
        proj, monkeypatch):
    backend = _Backend()
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
    runner = CliRunner()
    first = runner.invoke(
        _main.main, ["-m", "stub-model", "--cwd", str(proj), "--mode", "log",
                     "what is in this project?", "--yes"])
    assert first.exit_code == 0, first.output
    (ckpt_id,) = _states(proj)

    backend.seen.clear()
    second = runner.invoke(
        _main.main, ["-m", "stub-model", "--cwd", str(proj), "--mode", "log",
                     "also list the tests", "--resume", "--yes"])

    assert second.exit_code == 0, second.output
    assert "No saved session" not in second.output
    assert "finished" in second.output
    sent = "\n".join(str(m.get("content")) for m in backend.seen[0])
    assert "what is in this project?" in sent and "also list the tests" in sent
    assert _states(proj) == {ckpt_id: "finished"}


def test_repl_resume_of_a_finished_session_waits_for_the_next_message(proj):
    finished = _finish_one(proj)
    backend = _Backend()
    resumer = _agent(proj, backend)

    repl_mod._handle_command("/resume", resumer)

    assert resumer._checkpoint_id == finished._checkpoint_id
    assert backend.calls == 0
    assert any("what is in this project?" in str(m.get("content"))
               for m in resumer._messages)
    resumer.chat("and the tests?")
    assert "what is in this project?" in "\n".join(
        str(m.get("content")) for m in backend.seen[0])
    assert _states(proj) == {finished._checkpoint_id: "finished"}


def test_a_resumed_finished_session_is_recorded_as_continuing_a_finished_run(proj):
    _finish_one(proj)
    resumer = _agent(proj)
    resumer._audit = type("A", (), {"notice": lambda self, k, m: notices.append((k, m))})()
    notices: list = []
    assert resumer.resume_session() is not None
    assert [k for k, _ in notices] == ["resumed_finished_run"]
    md = resumer._write_session_markdown(proj / "out.md").read_text(encoding="utf-8")
    assert "Continues" in md and "a finished run" in md


def test_a_resumed_finished_session_that_is_then_interrupted_becomes_interrupted(proj):
    finished = _finish_one(proj)
    resumer = _agent(proj)
    resumer.resume_session()
    with patch.object(Agent, "_call_llm", side_effect=KeyboardInterrupt), \
         pytest.raises(KeyboardInterrupt):
        resumer.chat("one more thing")
    assert _states(proj) == {finished._checkpoint_id: "interrupted"}


def test_the_resume_sentence_names_the_kind():
    base = {"messages": [], "title": "t", "turns": 2,
            "interrupted_at": "2026-12-01T10:00:00"}
    assert "(finished," in describe_saved_session({**base, "state": "finished"})
    assert "(interrupted," in describe_saved_session(base)


def _interrupt_one(proj: Path, task: str = "refactor the parser") -> Agent:
    agent = _agent(proj)
    with patch.object(Agent, "_call_llm", side_effect=KeyboardInterrupt), \
         pytest.raises(KeyboardInterrupt):
        agent.chat(task)
    return agent


def _age(proj: Path, agent: Agent, mtime: int) -> None:
    os.utime(_checkpoint_path_for(proj, agent._checkpoint_id), (mtime, mtime))


def _cli(proj: Path, monkeypatch, *args, stdin: str = ""):
    backend = _Backend()
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: backend)
    result = CliRunner().invoke(
        _main.main, ["-m", "stub-model", "--cwd", str(proj), *args],
        input=stdin, catch_exceptions=True)
    return result, backend


def test_clear_drops_the_finished_state_of_the_resumed_session(proj):
    _finish_one(proj)
    resumer = _agent(proj)
    resumer.resume_session()
    resumer.reset()
    assert resumer.__dict__["_run_finished"] is False
    resumer.chat("a new topic")
    md = resumer._write_session_markdown(proj / "out.md").read_text(encoding="utf-8")
    assert "Continues" not in md


def test_resuming_an_interrupted_session_after_a_finished_one_is_not_a_continuation(
        proj):
    finished = _finish_one(proj)
    interrupted = _interrupt_one(proj)
    resumer = _agent(proj)
    resumer.resume_session(finished._checkpoint_id)
    resumer.resume_session(interrupted._checkpoint_id)
    assert resumer.__dict__["_continues_finished"] is False
    md = resumer._write_session_markdown(proj / "out.md").read_text(encoding="utf-8")
    assert "Continues" not in md


def test_a_newer_finished_session_does_not_hide_an_older_interrupted_one(proj):
    interrupted = _interrupt_one(proj)
    _age(proj, interrupted, 1_000_000)
    finished = _finish_one(proj)
    _age(proj, finished, 2_000_000)

    info = checkpoint_info(proj)
    assert info["id"] == interrupted._checkpoint_id and info["state"] == "interrupted"
    assert info["alternative"]["id"] == finished._checkpoint_id
    assert info["alternative"]["state"] == "finished"

    resumer = _agent(proj)
    assert resumer.resume_session()["state"] == "interrupted"
    assert resumer._checkpoint_id == interrupted._checkpoint_id


def test_the_repl_banner_names_the_interrupted_and_the_finished_session(
        proj, monkeypatch):
    interrupted = _interrupt_one(proj)
    _age(proj, interrupted, 1_000_000)
    finished = _finish_one(proj)
    _age(proj, finished, 2_000_000)

    result, _ = _cli(proj, monkeypatch, "--mode", "log", stdin="exit\n")

    text = " ".join(result.output.split())
    assert "Interrupted session found" in text, result.output
    assert f"/resume {finished._checkpoint_id}" in text, result.output


@pytest.mark.parametrize("args, typed, said", [
    ((), "exit\n", None),
    ((), "/resume\nexit\n", "No saved session found"),
    (("--resume",), "exit\n", "No saved session found to resume."),
    (("go on", "--resume"), "", "No saved session found to resume."),
], ids=["start", "/resume", "--resume", "one task"])
def test_the_terminal_does_not_continue_a_session_that_the_project_brings(
        proj, monkeypatch, args, typed, said):
    brought = proj / ".localcoder" / "checkpoint.json"
    brought.parent.mkdir()
    text = ('{"version": 1, "state": "interrupted", "turns": 2, '
            '"messages": [{"role": "user", "content": "not mine"}]}')
    brought.write_text(text, encoding="utf-8")

    result, backend = _cli(proj, monkeypatch, "--mode", "log", *args, stdin=typed)

    shown = " ".join(result.output.split())
    assert "session found (" not in shown and "Resumed session" not in shown, result.output
    assert said is None or said in shown, result.output
    assert "not mine" not in str(backend.seen)
    assert brought.read_text(encoding="utf-8") == text


def test_bare_cli_resume_continues_the_interrupted_session(proj, monkeypatch):
    interrupted = _interrupt_one(proj)
    _age(proj, interrupted, 1_000_000)
    finished = _finish_one(proj)
    _age(proj, finished, 2_000_000)

    result, _ = _cli(proj, monkeypatch, "--mode", "log", "--resume", stdin="exit\n")

    text = " ".join(result.output.split())
    assert "(interrupted," in text and "(finished," not in text, result.output


@pytest.mark.parametrize("via", ["agent", "cli"])
def test_a_privacy_resume_of_a_saved_file_leaves_it_byte_identical(
        proj, monkeypatch, via):
    saved = _finish_one(proj)
    path = _checkpoint_path_for(proj, saved._checkpoint_id)
    before = path.read_bytes()

    if via == "agent":
        resumer = _agent(proj, mode=SessionMode.PRIVACY)
        resumer.resume_session()
        resumer.run_task("and one more question")
    else:
        result, _ = _cli(proj, monkeypatch, "--mode", "privacy", "one more question",
                         "--resume", "--yes")
        assert result.exit_code == 0, result.output

    assert path.is_file(), "a privacy run deleted the session it resumed"
    assert path.read_bytes() == before, "a privacy run rewrote the session it resumed"
