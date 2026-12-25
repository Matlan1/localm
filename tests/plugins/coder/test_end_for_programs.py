# SPDX-License-Identifier: AGPL-3.0-or-later
"""How a coder run ended reaches every program that reads it: the exit code and the
JSON of a one-shot, an MCP result, a scheduled job, a session and a parent model."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from localm.plugins.coder.cli import _main
from localm.plugins.coder.run_end import (
    FINISHED, NO_CHANGE, NOT_FINISHED, STOPPED, TESTS_FAIL, end_in, end_of, verdict)
from localm.plugins.coder.tools import agents, parallel
from tests.plugins.coder.test_loose_call_format import _agent, _Backend, _xml
from tests.test_mcpserver import _coder_server, _scripted_engine_factory, coder_env  # noqa: F401

_PY = Path(sys.executable).as_posix()
_TASK = "run the tests and tell me the result"
_ENDS = [FINISHED, TESTS_FAIL, NOT_FINISHED]


def _files(folder, end):
    """A project whose run of _replies(end) ends as *end*."""
    folder.mkdir(parents=True, exist_ok=True)
    sign = "+" if end == FINISHED else "-"
    (folder / "calc.py").write_text(f"def add(a, b):\n    return a {sign} b\n", encoding="utf-8")
    (folder / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n", encoding="utf-8")
    return folder


def _replies(end):
    look = _xml("read_file", path="calc.py")
    return [_xml("run_tests", runner="pytest"), *([look, look] if end == NOT_FINISHED else ["That is it."])]


def _limit(end):
    return 1 if end == NOT_FINISHED else 8


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    import localm.config as cfg
    for name, path in (("HOME_DIR", home), ("MODELS_DIR", home / "models"),
                       ("CONFIG_FILE", home / "config.json"), ("REGISTRY_FILE", home / "registry.json")):
        monkeypatch.setattr(cfg, name, path)
    monkeypatch.setattr("localm.plugins.engine.PluginManager.is_active", lambda self, name: True)
    return home


# --------------------------------------------------------------------------- #
#  The word                                                                    #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("agent, end", [
    (SimpleNamespace(_run_end=SimpleNamespace(end=TESTS_FAIL), last_run_ok=False), TESTS_FAIL),
    (SimpleNamespace(_run_end=SimpleNamespace(end=STOPPED), last_run_ok=False), STOPPED),
    (SimpleNamespace(_run_end=SimpleNamespace(end=NO_CHANGE), last_run_ok=False), NOT_FINISHED),
    (SimpleNamespace(_run_end=None, last_run_ok=False), NOT_FINISHED),
    (SimpleNamespace(_run_end=None, last_run_ok=True), FINISHED),
])
def test_the_word_for_the_end_of_a_run(agent, end):
    assert end_of(agent) == end


@pytest.mark.parametrize("result, end", [
    ({"end": TESTS_FAIL, "ok": False}, TESTS_FAIL), ({"ok": False}, NOT_FINISHED), ({"ok": True}, FINISHED),
    ({}, STOPPED), ({"error": "RuntimeError: boom"}, NOT_FINISHED)])
def test_a_recorded_result_names_its_end(result, end):
    child = SimpleNamespace(_run_end=SimpleNamespace(end=STOPPED), last_run_ok=False)
    assert end_in(result, child) == end


# --------------------------------------------------------------------------- #
#  The one-shot                                                                #
# --------------------------------------------------------------------------- #

def _one_shot(tmp_path, monkeypatch, end, *args):
    project = _files(tmp_path / "proj", end)
    monkeypatch.setattr(_main, "_build_backend", lambda *a, **k: _Backend(_replies(end)))
    return CliRunner().invoke(_main.main, ["-m", "stub-model", "--cwd", str(project), "--yes",
                                           "--max-turns", str(_limit(end)), *args, _TASK])


@pytest.mark.parametrize("end, code, line", [
    (FINISHED, 0, ""),
    (TESTS_FAIL, 3, "Tests fail (exit 3): test_add in test_calc.py. To continue,"),
    (NOT_FINISHED, 1, "Task not finished (exit 1): max_turns=1 reached. To continue,")])
@pytest.mark.parametrize("ci", [False, True])
def test_a_one_shot_exits_by_its_end(home, tmp_path, monkeypatch, end, code, line, ci):
    done = _one_shot(tmp_path, monkeypatch, end, "--output-format", "json", *(["--ci"] if ci else []))
    assert done.exit_code == code, done.output
    said = json.loads(done.stdout)
    assert (said["end"], said["success"]) == (end, end == FINISHED)
    shown = " ".join(done.stderr.split())
    assert line in shown and ("To continue" in shown) == bool(line)
    assert "files the run changed" not in shown


@pytest.mark.parametrize("end, command, code, note", [
    (TESTS_FAIL, f'"{_PY}" -m pytest -q -p no:cacheprovider', 3, "tests fail: test_add in test_calc.py"),
    (FINISHED, f'"{_PY}" -m pytest -q -p no:cacheprovider test_more.py', 3, "tests fail: {} (exit 1)"),
    (FINISHED, f'"{_PY}" -c "raise SystemExit(1)"', 1, "not finished: {} fails (exit 1)"),
    (FINISHED, f'"{_PY}" -m pytest -q -p no:cacheprovider -k nothing', 1,
     "not finished: {} collected no tests (exit 5)")])
def test_a_missed_goal_exits_and_speaks_by_its_command(home, tmp_path, monkeypatch, end, command, code, note):
    _files(tmp_path / "proj", end)
    (tmp_path / "proj" / "test_more.py").write_text("def test_more():\n    assert False\n", encoding="utf-8")
    if end == FINISHED:
        monkeypatch.setattr(sys.modules[__name__], "_replies", lambda end: [
            _xml("run_tests", runner="pytest", path="test_calc.py"), "Seen."])
    done = _one_shot(tmp_path, monkeypatch, end, "--until", command, "--goal-max-iters", "1",
                     "--output-format", "json")
    assert done.exit_code == code, done.output
    said, note = json.loads(done.stdout), note.format(command)
    assert said["end"] == {3: TESTS_FAIL, 1: NOT_FINISHED}[code]
    notes = [line for line in said["response"].splitlines() if line.startswith("[") and "session record" not in line]
    assert len(notes) == 1 and notes[0].startswith(f"[{note}"), said["response"]
    line = " ".join(done.stderr.split())
    assert " ".join(note.split(": ", 1)[1].split()) in line[line.index(f"(exit {code}): "):], line


# --------------------------------------------------------------------------- #
#  MCP                                                                         #
# --------------------------------------------------------------------------- #

def _mcp(server, name, **args):
    result = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                            "params": {"name": name, "arguments": args}})["result"]
    return result["content"][0]["text"], result["isError"]


@pytest.mark.parametrize("end, state", list(zip(_ENDS, ["done", "tests fail", "failed"], strict=True)))
def test_an_mcp_task_says_how_it_ended(coder_env, tmp_path, end, state):  # noqa: F811
    def server():
        return _coder_server(_scripted_engine_factory(_replies(end)), coder_shell=True)[0]
    args = {"task": _TASK, "cwd": str(_files(tmp_path / "proj", end)), "yes": True, "max_turns": _limit(end)}
    text, is_error = _mcp(server(), "run_coder_task", **args)
    assert f"end={end}]" in text and is_error == (end == NOT_FINISHED), text
    later = server()
    started, _ = _mcp(later, "start_coder_task", **args)
    job = started.split("Started coder task ", 1)[1].split(".", 1)[0]
    text, is_error = _mcp(later, "coder_task_status", task_id=job, wait_seconds=60)
    assert text.startswith(f"Coder task {job}: {state} after"), text
    assert is_error == (end == NOT_FINISHED)


def test_a_cancelled_mcp_task_ends_as_stopped(coder_env, tmp_path):  # noqa: F811
    gate, entered = threading.Event(), threading.Event()
    server, _ = _coder_server(_scripted_engine_factory(["done"], gate=gate, entered=entered))
    started, _ = _mcp(server, "start_coder_task", task=_TASK, cwd=str(_files(tmp_path / "proj", FINISHED)))
    job = started.split("Started coder task ", 1)[1].split(".", 1)[0]
    assert entered.wait(30)
    _mcp(server, "cancel_coder_task", task_id=job)
    release = threading.Timer(1.5, gate.set)
    release.start()
    text, is_error = _mcp(server, "coder_task_status", task_id=job, wait_seconds=60)
    assert f"{job}: cancelled after" in text and f"end={STOPPED}]" in text and is_error, text


# --------------------------------------------------------------------------- #
#  Jobs                                                                        #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("end, status, code, said", [
    (FINISHED, "ok", 0, "[tests pass]"),
    (TESTS_FAIL, "tests fail", 3, "Tests fail in this run of nightly."),
    (NOT_FINISHED, "error", 1, "Job failed: The coder run did not finish its task.")])
def test_a_job_records_and_exits_by_its_end(home, tmp_path, monkeypatch, end, status, code, said):
    from localm.plugins.builtin.jobs import cli, runner
    from localm.plugins.builtin.jobs.store import Job, JobStore
    from localm.plugins.coder.agent import Agent
    store = JobStore(home / "jobs")
    job = store.add(Job(name="nightly", task_kind="coder", prompt=_TASK, allow_shell=True,
                        cwd=str(_files(tmp_path / "proj", end)), schedule_kind="interval", schedule=3600))
    monkeypatch.setattr(cli, "_store", lambda: store)
    monkeypatch.setattr(cli, "_running_server", lambda: None)
    monkeypatch.setattr(runner, "_coder_backend", lambda job: _Backend(_replies(end)))
    built = Agent.__init__
    monkeypatch.setattr(Agent, "__init__", lambda self, *a, **k: built(
        self, *a, **{**k, "max_turns": _limit(end)}))
    done = CliRunner().invoke(cli.main, ["run", job.id])
    assert done.exit_code == code and said in done.output, done.output
    assert store.get(job.id).last_status == status
    shown = CliRunner().invoke(cli.main, ["results", job.id]).output
    assert f"] {status}  (result" in shown
    if end == TESTS_FAIL:
        assert "[tests fail: test_add in test_calc.py]" in shown


def test_a_job_with_red_tests_on_the_server_exits_3(home, monkeypatch):
    from tests.test_jobs_cli_uses_running_server import _setup
    cli, _store, job, server, local_runs, _ = _setup(
        home, monkeypatch, 200, {"result_id": "r1", "status": "tests fail", "output": "[tests fail: test_add]",
                                 "error": None})
    try:
        done = CliRunner().invoke(cli.main, ["run", job.id])
    finally:
        server.close()
    assert local_runs == [] and done.exit_code == 3 and "[tests fail: test_add]" in done.output, done.output


# --------------------------------------------------------------------------- #
#  Sub-agents and the session                                                  #
# --------------------------------------------------------------------------- #

def _child(folder, end):
    return _agent(_files(folder, end), _Backend(_replies(end)), max_turns=_limit(end))


@pytest.mark.parametrize("end", _ENDS)
def test_a_parent_reads_how_its_sub_agent_ended(tmp_path, monkeypatch, end):
    child = _child(tmp_path / "child", end)
    monkeypatch.setattr(agents, "_prepare_child", lambda *a, **k: (child, _TASK))
    result = agents.tool_spawn_agent(tmp_path, task=_TASK, name="kid",
                                     _parent_agent=_agent(tmp_path, _Backend([])))
    assert f"sub-agent 'kid' {verdict(end)} " in result.summary and result.ok


@pytest.mark.parametrize("end, state", list(zip(_ENDS, ["done", "done", "failed"], strict=True)))
def test_a_parent_reads_how_its_background_sub_agent_ended(tmp_path, monkeypatch, end, state):
    from localm.plugins.coder import background
    parent = _agent(tmp_path, _Backend([]))
    job = background.AgentJob(_child(tmp_path / "child", end), _TASK, label="kid", owner=parent.job_owner,
                              finalize=lambda child: {"branch": "coder/kid", "file_count": 1})
    deadline = time.monotonic() + 60
    while job.status()["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert job.status()["state"] == state
    registry = SimpleNamespace(get=lambda job_id: job, ids=lambda kind=None: [job.id],
                               take_dropped_undrained=lambda *a, **k: 0,
                               drain_finished=lambda **k: [job.status()])
    monkeypatch.setattr(background, "get_registry", lambda: registry)
    assert f"({job.id}) {verdict(end)} " in agents.tool_check_agent_job(tmp_path, job.id).output
    assert f"({job.id}) {verdict(end)} " in parent._drain_background_agents()[0]
    assert parent._delegated[0].status == {FINISHED: "ok", NOT_FINISHED: "error"}.get(end, TESTS_FAIL)


@pytest.mark.parametrize("end, status, ok, done, why", [
    (FINISHED, "ok", True, "1/1 child(ren) finished; ", {"code": "agents_finished", "n": 1, "of": 1}),
    (TESTS_FAIL, "tests fail", True, "0/1 child(ren) finished, 1 with failing tests; ",
     {"code": "agents_tests_fail", "n": 1, "of": 1, "red": 1}),
    (NOT_FINISHED, "error", False, "0/1 child(ren) finished; ", {"code": "agents_finished", "n": 0, "of": 1})])
def test_a_parent_reads_how_its_parallel_sub_agent_ended(tmp_path, end, status, ok, done, why):
    repo = _files(tmp_path / "repo", end)
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "start"]):
        subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@x", *command], cwd=repo, check=True,
                       capture_output=True)
    replies = [_xml("write_file", path="notes.txt", content="seen\n"), *_replies(end)]
    parent = _agent(repo, _Backend(replies))
    result = parallel.tool_dispatch_parallel(
        repo, tasks=[{"name": "kid", "task": _TASK}], max_turns=_limit(end) + 1, _parent_agent=parent)
    assert f"=== kid [{status}] ===" in result.output and result.ok is ok, result.output
    assert done in result.summary and result.why == why
    assert ("To take one of these" in result.output) == (end == FINISHED)


@pytest.mark.parametrize("end", _ENDS)
def test_a_session_reports_the_end_next_to_ok(home, tmp_path, monkeypatch, end):
    from localm.plugins.coder import sessions
    project = _files(tmp_path / "proj", end)
    session = sessions.CoderSession(project, _Backend(_replies(end)), max_turns=_limit(end),
                                    auto_approve=True)
    session.agent.turn_limit_asker = None
    try:
        session.send_message(_TASK)
        deadline = time.monotonic() + 60
        while session.last_result is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (session.last_result["end"], session.last_result["ok"]) == (end, end == FINISHED)
        said = session.last_result["tests"]
        assert (said["passed"], [red["tests"] for red in said["red"]]) == (
            (True, []) if end == FINISHED else (False, [["test_add"]]))
        json.dumps(session.last_result)
    finally:
        session.close()
