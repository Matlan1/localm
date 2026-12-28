# SPDX-License-Identifier: AGPL-3.0-or-later
"""The user's side of the coder's background jobs, in the agent and the REPL:
Ctrl+C stops a run's jobs but not a kept one, ``/bg stop|keep|unkeep``, the
session-start note naming jobs other runs left in the folder, the exact
approval the agent needs to stop a kept job, a job list that one unreadable
record does not break, and a bounded output buffer.

The agent tests drive a real Agent (runner.build_agent + run_single_task) with
a scripted backend; the jobs are real processes."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl, jobs_run
from localm.plugins.coder import runner as coder_runner


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    yield
    bg.reset_registry()


@pytest.fixture
def stop_spy(monkeypatch):
    seen: list[str] = []
    real = jobctl.stop

    def _spy(job):
        seen.append(job.id)
        return real(job)

    monkeypatch.setattr(jobctl, "stop", _spy)
    return seen


def _sleeper(tag: str) -> list:
    return [sys.executable, "-c", f"import time; time.sleep(120)  # {tag}"]


def _wait_state(job, timeout: float = 30.0) -> str:
    deadline = time.monotonic() + timeout
    while job.state == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    return job.state


def _xml_call(tool: str, **args) -> str:
    return "<tool_call>\n" + json.dumps({"name": tool, "args": args}) + "\n</tool_call>"


class _ScriptedBackend:
    """Answers one canned reply per call (a callable is called for it),
    repeating the last, and keeps every message list it was sent."""
    model_id = "stub-model"
    native_tools = False
    supports_grammar = False

    def __init__(self, replies):
        self._replies = list(replies)
        self.calls = 0
        self.seen: list = []

    def set_tools(self, defs):
        pass

    def chat(self, messages, **kw) -> str:
        self.seen.append([dict(m) for m in messages])
        reply = self._replies[min(self.calls, len(self._replies) - 1)]
        self.calls += 1
        return str(reply() if callable(reply) else reply)

    def chat_stream(self, messages, **kw):
        return iter([self.chat(messages, **kw)])


def _run(project: Path, replies, *, yes: bool = True, setup=None):
    """Build a real agent for *project* and run one task; *setup(agent)* runs
    before the task (the agent's job_owner is known by then)."""
    cfg = coder_runner.resolve_task_config(project, yes=yes)
    backend = _ScriptedBackend(replies)
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
            patch("localm.plugins.coder.agent.make_audit_log"), \
            patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        agent = coder_runner.build_agent(
            backend, project, task="do the task", max_turns=cfg.max_turns,
            auto_approve=cfg.auto_approve, always_confirm=cfg.always_confirm,
            session_mode=cfg.session_mode, gen_kw=cfg.gen_kw)
        if setup is not None:
            setup(agent)
        result = coder_runner.run_single_task(agent, "do the task")
    return agent, backend, result


def _project(tmp_path: Path, name: str = "proj") -> Path:
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    return folder


# --------------------------------------------------------------------------- #
#  Stopping a kept job needs an exact approval naming it                      #
# --------------------------------------------------------------------------- #

def test_stopping_a_kept_job_asks_for_an_exact_approval_under_yes(tmp_path):
    project = _project(tmp_path)
    asked: list = []
    holder: dict = {}

    def handler(call, *a, **kw):
        from localm.plugins.coder.display import (
            exact_approval_reason, exact_approval_required,
        )
        asked.append((call.name, exact_approval_required(), exact_approval_reason()))
        return False

    def setup(agent):
        holder["job"] = jobctl.start(_sleeper("kept"), project, owner=agent.job_owner,
                                     disposition="keep")
        agent.confirm_handler = handler

    _agent, _backend, _result = _run(
        project, [lambda: _xml_call("kill_shell_job", job_id=holder["job"].id), "Done."],
        setup=setup)
    job = holder["job"]
    assert len(asked) == 1, asked
    name, exact, reason = asked[0]
    assert name == "kill_shell_job" and exact is True
    assert job.id in reason and "kept running" in reason, reason
    assert job.state == "running", "a refused approval still stopped the kept job"
    job.kill()


def test_an_unattended_run_cannot_stop_a_kept_job(tmp_path):
    project = _project(tmp_path)
    holder: dict = {}

    def setup(agent):
        holder["job"] = jobctl.start(_sleeper("kept"), project, owner=agent.job_owner,
                                     disposition="keep")

    _agent, _backend, result = _run(
        project, [lambda: _xml_call("kill_shell_job", job_id=holder["job"].id), "Done."],
        setup=setup)
    job = holder["job"]
    assert job.state == "running"
    assert ("kill_shell_job", "kept-job") in result.denied, result.denied
    assert "kept running" in coder_runner.describe_denied(result.denied)
    job.kill()


def test_a_job_that_is_not_kept_stops_without_a_question_under_yes(tmp_path, stop_spy):
    project = _project(tmp_path)
    holder: dict = {}

    def setup(agent):
        holder["job"] = jobctl.start(_sleeper("plain"), project, owner=agent.job_owner)

    _agent, _backend, result = _run(
        project, [lambda: _xml_call("kill_shell_job", job_id=holder["job"].id), "Done."],
        setup=setup)
    assert _wait_state(holder["job"]) == "killed"
    assert result.denied == ()
    assert stop_spy == [holder["job"].id], "kill_shell_job did not go through jobctl.stop"


# --------------------------------------------------------------------------- #
#  The session-start note                                                      #
# --------------------------------------------------------------------------- #

def test_the_first_turn_names_the_jobs_other_runs_left_in_the_folder(tmp_path):
    project = _project(tmp_path)
    elsewhere = _project(tmp_path, "other")
    kept = jobctl.start(_sleeper("kept-here"), project, owner="earlier-run",
                        disposition="keep", label="python -m http.server 8765")
    away = jobctl.start(_sleeper("away"), elsewhere, owner="earlier-run",
                        label="npm run dev elsewhere")
    try:
        _agent, backend, _result = _run(project, ["Done."])
        first = "\n".join(str(m.get("content")) for m in backend.seen[0])
        assert "Background jobs already running in this folder" in first
        assert kept.id in first and "python -m http.server 8765" in first
        assert "kept running by the user" in first
        assert "localm coder jobs stop" in first
        assert "npm run dev elsewhere" not in first, "a job of another folder was named"
    finally:
        kept.kill()
        away.kill()


def test_no_note_when_no_other_run_has_a_job_in_the_folder(tmp_path):
    project = _project(tmp_path)
    _agent, backend, _result = _run(project, ["Done."])
    first = "\n".join(str(m.get("content")) for m in backend.seen[0])
    assert "Background jobs already running" not in first


def test_the_note_names_only_jobs_the_caller_may_see(tmp_path):
    project = _project(tmp_path)
    mine = jobctl.start(_sleeper("a"), project, owner="o1", principal="key-a",
                        label="server of key a")
    theirs = jobctl.start(_sleeper("b"), project, owner="o2", principal="key-b",
                          label="server of key b")
    try:
        agent = SimpleNamespace(cwd=project, job_owner="me", job_host=None,
                                job_viewer="key-a")
        note = jobs_run.folder_jobs_note(agent)
        assert note is not None and "server of key a" in note
        assert "server of key b" not in note
        owner_view = jobs_run.folder_jobs_note(
            SimpleNamespace(cwd=project, job_owner="me", job_host=None,
                            job_viewer=jobctl.ANY))
        assert owner_view is not None and "server of key b" in owner_view
    finally:
        mine.kill()
        theirs.kill()


def test_in_a_server_an_agent_of_unknown_caller_is_shown_no_jobs(tmp_path, monkeypatch):
    from localm import portmux
    monkeypatch.setattr(portmux, "_active_runs", 1)
    project = _project(tmp_path)
    job = jobctl.start(_sleeper("a"), project, owner="o1", label="owner's server")
    try:
        agent = SimpleNamespace(cwd=project, job_owner="me", job_host=None)
        assert jobs_run.folder_jobs_note(agent) is None
    finally:
        job.kill()


def test_a_listing_that_fails_gives_no_note_and_a_warning(tmp_path, caplog):
    class _Broken(jobctl.LocalJobs):
        remote = True
        unusable = None

        def list(self, owner):
            raise OSError("the server is gone")

    agent = SimpleNamespace(cwd=tmp_path, job_owner="me", job_host=_Broken())
    import logging
    with caplog.at_level(logging.WARNING):
        assert jobs_run.folder_jobs_note(agent) is None
    assert any("could not be listed" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
#  REPL: Ctrl+C and /bg                                                        #
# --------------------------------------------------------------------------- #

def _flat(text: str) -> str:
    """*text* with every run of whitespace as one space, as the console wraps
    long lines at its width."""
    return " ".join(text.split())


def _repl_agent(tmp_path, owner="repl-run") -> Any:
    return SimpleNamespace(
        cwd=tmp_path, job_owner=owner, job_host=None, job_choice=None, kept_asks=frozenset(),
        goal_cmd=None, plan_mode=False, quit_requested=False, scope=None, _run_end=None,
        _scope_allows=None, verbose=False)


def test_ctrl_c_in_the_repl_stops_the_runs_jobs_but_not_a_kept_one(
        tmp_path, monkeypatch, stop_spy, capsys):
    from localm.plugins.coder.cli import repl
    agent = _repl_agent(tmp_path)
    plain = jobctl.start(_sleeper("plain"), tmp_path, owner=agent.job_owner,
                         label="tsc --watch")
    kept = jobctl.start(_sleeper("kept"), tmp_path, owner=agent.job_owner,
                        disposition="keep", label="npm run dev")
    other = jobctl.start(_sleeper("other"), tmp_path, owner="another-run")
    inputs = iter([("build it", []), EOFError()])

    def _read():
        item = next(inputs)
        if isinstance(item, BaseException):
            raise item
        return item

    def _chat(*_a, **_k):
        raise KeyboardInterrupt

    agent.chat = _chat
    monkeypatch.setattr(repl, "_setup_readline", lambda a: None)
    monkeypatch.setattr(repl, "_read_input", _read)
    try:
        repl._repl(agent)
        out = _flat(capsys.readouterr().out)
        assert _wait_state(plain) == "killed"
        assert kept.state == "running" and other.state == "running"
        assert stop_spy == [plain.id]
        assert f"{plain.id} (tsc --watch) stopped" in out
        assert f"localm coder jobs stop {kept.id}" in out, out
    finally:
        kept.kill()
        other.kill()


def test_bg_keep_is_refused_where_the_job_cannot_outlive_the_run(tmp_path, capsys):
    from localm.plugins.coder.cli.repl import _handle_command
    agent = _repl_agent(tmp_path)
    agent.job_host = jobctl.LocalJobs(keeps=False, why="This run is not attached "
                                                      "to a localm server")
    job = jobctl.start(_sleeper("cli"), tmp_path, owner=agent.job_owner)
    try:
        _handle_command(f"/bg keep {job.id}", agent)
        out = _flat(capsys.readouterr().out)
        assert job.disposition == "with_run"
        assert "cannot be kept" in out and "not attached to a localm server" in out
        assert "localm coder jobs stop" not in out
    finally:
        job.kill()


def test_bg_stop_keep_and_unkeep(tmp_path, stop_spy, capsys, monkeypatch):
    from localm import portmux
    from localm.plugins.coder.cli.repl import _handle_command
    monkeypatch.setattr(portmux, "_active_runs", 1)   # this process is the server
    agent = _repl_agent(tmp_path)
    job = jobctl.start(_sleeper("bg"), tmp_path, owner="some-run")
    try:
        assert _handle_command(f"/bg keep {job.id}", agent) is False
        assert job.disposition == "keep"
        assert f"localm coder jobs stop {job.id}" in _flat(capsys.readouterr().out)
        _handle_command(f"/bg unkeep {job.id}", agent)
        assert job.disposition == "with_run"
        _handle_command(f"/bg stop {job.id}", agent)
        assert _wait_state(job) == "killed"
        assert stop_spy == [job.id]
        _handle_command("/bg stop job_999", agent)
        assert "No background job job_999" in _flat(capsys.readouterr().out)
        _handle_command("/bg frobnicate job_1", agent)
        assert "Usage: /bg" in _flat(capsys.readouterr().out)
    finally:
        job.kill()


# --------------------------------------------------------------------------- #
#  The list: one unreadable record; clear; the output bound                    #
# --------------------------------------------------------------------------- #

def test_one_unreadable_record_does_not_hide_the_others(tmp_path, monkeypatch, caplog):
    good = jobctl.start(_sleeper("good"), tmp_path, owner="r")
    bad = jobctl.start(_sleeper("bad"), tmp_path, owner="r", label="broken one")

    def _boom():
        raise RuntimeError("state lost")

    monkeypatch.setattr(bad, "status", _boom)
    import logging
    try:
        with caplog.at_level(logging.WARNING):
            listed = {j["id"]: j for j in jobctl.list_jobs()}
        assert listed[good.id]["state"] == "running"
        assert listed[bad.id]["state"] == "unreadable"
        assert "could not be read" in listed[bad.id]["error"]
        assert "state lost" not in listed[bad.id]["error"], "the exception reached the record"
        assert listed[bad.id]["label"] == "broken one"
        assert any(bad.id in r.getMessage() and r.exc_info
                   and "state lost" in str(r.exc_info[1]) for r in caplog.records)
    finally:
        monkeypatch.undo()
        good.kill()
        bad.kill()


def test_clear_takes_out_ended_jobs_only(tmp_path):
    ended = jobctl.start([sys.executable, "-c", "pass"], tmp_path, owner="r")
    running = jobctl.start(_sleeper("run"), tmp_path, owner="r")
    try:
        assert _wait_state(ended) == "done"
        assert jobctl.clear_finished() == [ended.id]
        assert jobctl.get(ended.id) is None
        assert jobctl.get(running.id) is running
    finally:
        running.kill()


def test_a_job_that_prints_ten_megabytes_keeps_a_bounded_tail(tmp_path):
    code = ("import sys\n"
            "line = 'x' * 1023 + '\\n'\n"
            "for _ in range(10 * 1024):\n"
            "    sys.stdout.write(line)\n"
            "sys.stdout.write('THE END\\n')\n")
    job = jobctl.start([sys.executable, "-c", code], tmp_path, owner="r")
    assert _wait_state(job, 120) == "done"
    out, err, dropped = job.output()
    assert len(out) + len(err) <= 2 * bg._RING_MAX_CHARS
    assert dropped >= 10 * 1024 * 1024 - 2 * bg._RING_MAX_CHARS
    assert out.rstrip().endswith("THE END"), "the newest output was not the part kept"
    record = jobctl.describe(job, output_chars=10_000_000)
    assert len(record["stdout"]) <= jobctl._OUTPUT_TAIL_MAX
