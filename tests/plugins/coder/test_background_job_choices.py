# SPDX-License-Identifier: AGPL-3.0-or-later
"""What happens to a coder background job when its run ends: the
ask/keep/stop choice at session, project and setting level, the caps as
settings, a second start of the same command, what the model is told (ports,
lifetime, the record), the end of an unattended run, the CLI question, and the
crash watchdog's relaunch and start-line note."""

from __future__ import annotations

import io
import json
import socket
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm.plugins.coder import background as bg
from localm.plugins.coder import job_choices, jobctl, jobs_run
from localm.plugins.coder.tools.shell import (
    tool_check_shell_job,
    tool_kill_shell_job,
    tool_run_shell_background,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    jobctl.local_jobs.noted = False   # the once-per-process "cannot be kept" note
    yield
    bg.reset_registry()
    jobctl.local_jobs.noted = False


@pytest.fixture(autouse=True)
def _in_a_server(monkeypatch):
    """These tests are the server's side: a job kept here outlives its run."""
    from localm import portmux
    monkeypatch.setattr(portmux, "_active_runs", 1)


def _settings(**values) -> None:
    from localm import config
    path = Path(config.CONFIG_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    current = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    current.update(values)
    path.write_text(json.dumps(current), encoding="utf-8")


def _sleeper(seconds: int = 60) -> str:
    return f'"{sys.executable}" -c "import time; time.sleep({seconds})"'


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server(port: int) -> str:
    return f'"{sys.executable}" -m http.server {port} --bind 127.0.0.1'


def _job_id(res) -> str:
    return res.output.split("<job>")[1].split("</job>")[0]


def _agent(cwd: Path, owner: str = "run-a", host=None, choice=None):
    return SimpleNamespace(cwd=cwd, job_owner=owner, job_host=host, job_choice=choice)


def _wait_ports(job_id: str, timeout: float = 20.0) -> list:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = bg.get_registry().get(job_id)
        if job is not None and job.ports:
            return job.ports
        time.sleep(0.2)
    raise AssertionError(f"{job_id} opened no counted port")


# -- the choice ----------------------------------------------------------- #

def test_the_closest_level_wins_session_then_project_then_setting(tmp_path):
    assert job_choices.choice_for(tmp_path) == ("ask", "setting")
    _settings(coder_background_servers="stop")
    assert job_choices.choice_for(tmp_path) == ("stop", "setting")
    job_choices.set_project_choice(tmp_path, "keep")
    assert job_choices.choice_for(tmp_path) == ("keep", "project")
    assert job_choices.choice_for(tmp_path / ".." / tmp_path.name) == ("keep", "project")
    assert job_choices.choice_for(tmp_path, "stop") == ("stop", "session")
    other = tmp_path / "other"
    other.mkdir()
    assert job_choices.choice_for(other) == ("stop", "setting")
    job_choices.set_project_choice(tmp_path, None)
    assert job_choices.choice_for(tmp_path) == ("stop", "setting")


def test_a_setting_that_is_not_a_choice_asks_and_is_logged(tmp_path, caplog):
    _settings(coder_background_servers="forever")
    with caplog.at_level("WARNING", logger="localm"):
        assert job_choices.choice_for(tmp_path) == ("ask", "setting")
    assert "forever" in caplog.text


def test_an_unreadable_project_store_is_never_overwritten(tmp_path):
    store = job_choices._store()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("{not json", encoding="utf-8")
    with pytest.raises(OSError):
        job_choices.set_project_choice(tmp_path, "keep")
    assert store.read_text(encoding="utf-8") == "{not json"
    assert job_choices.project_choice(tmp_path) is None
    with pytest.raises(ValueError):
        job_choices.set_project_choice(tmp_path, "forever")


# -- caps ----------------------------------------------------------------- #

def test_the_per_run_cap_is_the_setting_and_its_refusal_names_it(tmp_path):
    _settings(coder_background_jobs_per_run=1)
    first = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    assert first.ok, first.output
    second = tool_run_shell_background(tmp_path, _sleeper(61), _owner="run-a")
    assert not second.ok
    assert "coder_background_jobs_per_run" in second.output
    assert _job_id(first) in second.output
    other = tool_run_shell_background(tmp_path, _sleeper(62), _owner="run-b")
    assert other.ok, other.output


def test_the_per_server_cap_is_the_setting(tmp_path):
    _settings(coder_background_jobs_per_server=1)
    assert tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a").ok
    refused = tool_run_shell_background(tmp_path, _sleeper(61), _owner="run-b")
    assert not refused.ok and "coder_background_jobs_per_server" in refused.output


# -- a second start of the same command ------------------------------------ #

def test_the_same_command_in_the_same_folder_returns_the_running_job(tmp_path):
    first = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    again = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    assert _job_id(again) == _job_id(first)
    assert "nothing new was started" in again.output
    assert len(bg.get_registry().running("shell")) == 1
    elsewhere = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-b")
    assert _job_id(elsewhere) != _job_id(first)


def test_a_restart_of_a_kept_command_is_kept_too(tmp_path):
    first = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    jobctl.set_disposition(_job_id(first), "keep")
    bg.get_registry().get(_job_id(first)).kill()
    again = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    job = bg.get_registry().get(_job_id(again))
    assert job.disposition == "keep"
    assert "kept an earlier copy" in again.output


# -- the setting at start --------------------------------------------------- #

def test_keep_in_the_settings_starts_the_job_kept(tmp_path):
    _settings(coder_background_servers="keep")
    res = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    assert bg.get_registry().get(_job_id(res)).disposition == "keep"
    assert "in their settings" in res.output


def test_a_cli_run_without_a_server_never_keeps_and_says_so_once(tmp_path):
    _settings(coder_background_servers="keep")
    host = jobctl.LocalJobs(keeps=False, why="This run talks to an online model")
    first = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a", _jobs=host)
    second = tool_run_shell_background(tmp_path, _sleeper(61), _owner="run-a", _jobs=host)
    for res in (first, second):
        assert bg.get_registry().get(_job_id(res)).disposition == "with_run"
    assert "online model" in first.output and "cannot be kept" in first.output
    assert "cannot be kept" not in second.output


# -- what the model is told ------------------------------------------------- #

def test_check_shell_job_shows_the_port_and_the_lifetime(tmp_path):
    port = _free_port()
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    job_id = _job_id(res)
    _wait_ports(job_id)
    checked = tool_check_shell_job(tmp_path, job_id, _owner="run-a")
    assert f"http://127.0.0.1:{port}" in checked.output
    assert "<lifetime>stops when this run ends" in checked.output
    jobctl.set_disposition(job_id, "keep")
    kept = tool_check_shell_job(tmp_path, job_id, _owner="run-a")
    assert "<lifetime>kept" in kept.output


def test_the_tools_find_only_the_jobs_of_their_own_run(tmp_path):
    mine = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    theirs = tool_run_shell_background(tmp_path, _sleeper(61), _owner="run-b")
    peek = tool_check_shell_job(tmp_path, _job_id(theirs), _owner="run-a")
    assert not peek.ok and "No background job" in peek.output
    known = peek.output.split("Known job ids:")[1]
    assert _job_id(theirs) not in known and _job_id(mine) in known
    kill = tool_kill_shell_job(tmp_path, _job_id(theirs), _owner="run-a")
    assert not kill.ok
    assert bg.get_registry().get(_job_id(theirs)).state == "running"


def test_the_model_hears_of_a_port_once_and_again_when_it_is_kept(tmp_path):
    port = _free_port()
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    _wait_ports(_job_id(res))
    notes = jobs_run.port_notes(agent)
    assert len(notes) == 1 and f"http://127.0.0.1:{port}" in notes[0]
    assert "do not start a second copy" in notes[0]
    assert "stops when this run ends" in notes[0]
    assert jobs_run.port_notes(agent) == []
    jobctl.set_disposition(_job_id(res), "keep")
    again = jobs_run.port_notes(agent)
    assert len(again) == 1 and "kept running by the user's choice" in again[0]


def test_the_record_names_the_url_and_lifetime(tmp_path):
    port = _free_port()
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    _wait_ports(_job_id(res))
    entries = jobs_run.record_entries(agent)
    assert len(entries) == 1
    assert _job_id(res) in entries[0] and f"http://127.0.0.1:{port}" in entries[0]
    assert "stops when this run ends" in entries[0]


# -- the end of a run -------------------------------------------------------- #

def test_an_unattended_run_with_ask_stops_a_listening_job_and_says_why(tmp_path):
    port = _free_port()
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    _wait_ports(_job_id(res))
    lines = jobs_run.finish(agent)
    assert bg.get_registry().get(_job_id(res)).state == "killed"
    assert any("stopped with this run" in ln and "nobody could be asked" in ln
               for ln in lines), lines


def test_keep_in_the_settings_keeps_a_job_at_the_end_of_a_run(tmp_path):
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    _settings(coder_background_servers="keep")
    lines = jobs_run.finish(agent)
    job = bg.get_registry().get(_job_id(res))
    assert job.state == "running" and job.disposition == "keep"
    assert any("kept running by your choice" in ln for ln in lines), lines


def test_a_job_that_opens_no_port_is_not_asked_about(tmp_path):
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    asked = []
    lines = jobs_run.finish(agent, ask=lambda rec: asked.append(rec) or ("keep", "job"))
    assert asked == []
    assert bg.get_registry().get(_job_id(res)).state == "killed"
    assert any("stopped with this run" in ln for ln in lines)


def test_the_question_is_asked_once_and_the_answer_can_cover_the_session(tmp_path):
    port = _free_port()
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    _wait_ports(_job_id(res))
    asked = []
    done = jobs_run.ask_now(agent, lambda rec: asked.append(rec["id"]) or ("keep", "session"))
    assert asked == [_job_id(res)] and "kept running" in done[0]
    assert agent.job_choice == "keep"
    assert jobs_run.ask_now(agent, lambda rec: asked.append(rec["id"])) == []
    assert asked == [_job_id(res)]
    notes = jobs_run.port_notes(agent)
    assert any("The user answered" in n for n in notes), notes
    later = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a",
                                      _job_choice=agent.job_choice)
    assert bg.get_registry().get(_job_id(later)).disposition == "keep"


def test_an_answer_for_the_project_is_remembered(tmp_path):
    port = _free_port()
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    _wait_ports(_job_id(res))
    jobs_run.ask_now(agent, lambda rec: ("with_run", "project"))
    assert job_choices.choice_for(tmp_path) == ("stop", "project")
    jobs_run.finish(agent)
    assert bg.get_registry().get(_job_id(res)).state == "killed"


def test_stop_now_stops_the_job(tmp_path):
    port = _free_port()
    agent = _agent(tmp_path)
    res = tool_run_shell_background(tmp_path, _server(port), _owner="run-a")
    _wait_ports(_job_id(res))
    done = jobs_run.ask_now(agent, lambda rec: ("stop", "job"))
    assert "stopped" in done[0]
    assert bg.get_registry().get(_job_id(res)).state == "killed"


def test_a_timed_run_ends_its_jobs_unattended_and_says_so(tmp_path, monkeypatch):
    from localm.plugins.coder import runner
    agent = SimpleNamespace(cwd=tmp_path, job_owner="run-t", job_host=None,
                            job_choice=None, reflect_in_background=None)
    started = {}
    port = _free_port()

    def _single(a, task, **_typed):
        assert a.job_questions is False
        started["res"] = tool_run_shell_background(tmp_path, _server(port), _owner="run-t")
        _wait_ports(_job_id(started["res"]))
        started["record"] = jobs_run.record_entries(a)
        return runner.TaskResult(success=True, response="ok", turns=1, total_tokens=0)

    monkeypatch.setattr(runner, "run_single_task", _single)
    monkeypatch.setattr(runner, "finish_agent", lambda a: None)
    result = runner.run_task_with_timeout(agent, "t", 60)
    assert bg.get_registry().get(_job_id(started["res"])).state == "killed"
    assert "nobody can be asked" in started["record"][0]
    assert "[background job]" in result.response
    assert "nobody could be asked whether to keep it" in result.response


def test_outside_a_server_a_job_is_never_kept(tmp_path, monkeypatch):
    from localm import portmux
    monkeypatch.setattr(portmux, "_active_runs", 0)
    _settings(coder_background_servers="keep")
    res = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    assert bg.get_registry().get(_job_id(res)).disposition == "with_run"
    assert "cannot be kept" in res.output
    assert "stops when this run ends; it cannot be kept" in \
        jobs_run.record_entries(_agent(tmp_path))[0]


def test_a_job_answered_stop_with_run_is_not_kept_by_a_later_session_keep(tmp_path):
    first_port, second_port = _free_port(), _free_port()
    agent = _agent(tmp_path)
    first = tool_run_shell_background(tmp_path, _server(first_port), _owner="run-a")
    _wait_ports(_job_id(first))
    jobs_run.ask_now(agent, lambda rec: ("with_run", "job"))
    second = tool_run_shell_background(tmp_path, _server(second_port), _owner="run-a")
    _wait_ports(_job_id(second))
    jobs_run.ask_now(agent, lambda rec: ("keep", "session"))
    jobs_run.finish(agent)
    assert bg.get_registry().get(_job_id(first)).state == "killed"
    assert bg.get_registry().get(_job_id(second)).state == "running"


def test_another_run_starting_a_kept_command_gets_the_kept_job(tmp_path):
    first = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    jobctl.set_disposition(_job_id(first), "keep")
    again = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-b")
    assert _job_id(again) == _job_id(first)
    assert "The user kept it running" in again.output
    assert len(bg.get_registry().running("shell")) == 1
    assert tool_check_shell_job(tmp_path, _job_id(first), _owner="run-b").ok
    jobs_run.finish(_agent(tmp_path, owner="run-b"))
    assert bg.get_registry().get(_job_id(first)).state == "running"


def test_a_job_that_cannot_outlive_the_run_says_why_at_the_end(tmp_path, monkeypatch):
    from localm import portmux
    monkeypatch.setattr(portmux, "_active_runs", 0)
    host = jobctl.LocalJobs(keeps=False, why="This run talks to an online model")
    res = tool_run_shell_background(tmp_path, _server(_free_port()), _owner="run-a",
                                    _jobs=host)
    _wait_ports(_job_id(res))
    agent = _agent(tmp_path, host=host)
    assert jobs_run.questions(agent) == []
    lines = jobs_run.finish(agent)
    assert any("online model, so it could not be kept" in ln for ln in lines), lines
    assert not any("nobody could be asked" in ln for ln in lines)


def test_the_server_wide_cap_names_only_this_runs_jobs_as_killable(tmp_path):
    _settings(coder_background_jobs_per_server=2)
    mine = tool_run_shell_background(tmp_path, _sleeper(), _owner="run-a")
    theirs = tool_run_shell_background(tmp_path, _sleeper(61), _owner="run-b")
    refused = tool_run_shell_background(tmp_path, _sleeper(62), _owner="run-a")
    assert not refused.ok
    assert _job_id(mine) in refused.output and _job_id(theirs) not in refused.output
    assert "1 belong to other runs" in refused.output


def test_the_cli_asks_only_at_a_terminal():
    from localm.plugins.coder.cli.job_prompt import can_ask
    assert not can_ask(ci=True, output_format=None)
    assert not can_ask(ci=False, output_format="jsonl")
    assert not can_ask(ci=False, output_format="json")


def test_the_terminal_question_reads_the_answer_and_the_scope(monkeypatch):
    from localm.plugins.coder.cli import job_prompt
    from rich.console import Console
    answers = iter(["x", "k", "p"])
    quiet = Console(file=io.StringIO(), highlight=False)
    monkeypatch.setattr(quiet, "input", lambda prompt="": next(answers))
    monkeypatch.setattr(job_prompt, "console", quiet)
    rec = {"id": "job_1", "label": "npm run dev",
           "ports": [{"url": "http://localhost:5173"}]}
    assert job_prompt.ask_on_terminal(rec) == ("keep", "project")

    def _eof(prompt=""):
        raise EOFError
    monkeypatch.setattr(quiet, "input", _eof)
    assert job_prompt.ask_on_terminal(rec) is None


def test_the_terminal_question_shows_the_keys_it_offers(monkeypatch):
    from rich.console import Console

    from localm.plugins.coder.cli import job_prompt
    shown = io.StringIO()
    monkeypatch.setattr(job_prompt, "console", Console(file=shown, highlight=False, width=300))
    monkeypatch.setattr("sys.stdin", io.StringIO("k\np\n"))
    rec = {"id": "job_1", "label": "npm run dev",
           "ports": [{"url": "http://localhost:5173"}]}
    assert job_prompt.ask_on_terminal(rec) == ("keep", "project")
    text = shown.getvalue()
    assert "[k] keep until localm stops" in text and "[s] stop when this run ends" in text
    assert "[n] stop now" in text and "[Enter] this job" in text and "[p] always" in text


# -- the crash watchdog --------------------------------------------------- #

def _watchdog():
    import importlib.util
    script = Path(__file__).resolve().parents[3] / "scripts" / "crash_recovery_watchdog.py"
    spec = importlib.util.spec_from_file_location("_d5b_watchdog", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_relaunched_server_gets_a_debug_log_of_its_own(tmp_path):
    wd = _watchdog()
    dead_log = str(tmp_path / "localm_dead.log")
    env = wd.relaunch_env({"LOCALM_DEBUG": dead_log, "PATH": "p"}, [1.0])
    assert env["LOCALM_DEBUG"] == "1" and env["PATH"] == "p"
    assert env[wd._HISTORY_ENV] == "1.000"
    assert wd.relaunch_env({"LOCALM_DEBUG": "1"}, [])["LOCALM_DEBUG"] == "1"
    assert "LOCALM_DEBUG" not in wd.relaunch_env({}, [])


def test_an_install_without_crash_teardown_says_so_at_start(monkeypatch, capsys):
    from localm import portmux
    monkeypatch.setattr(portmux, "_get_stable_stream", lambda: sys.stderr)
    portmux._no_coder_job_teardown("this install has no crash watchdog",
                                   in_container=False)
    err = capsys.readouterr().err
    assert "background jobs the coder started keep running" in err
    assert "this install has no crash watchdog" in err


def test_in_the_container_the_start_line_stays_quiet(monkeypatch, capsys):
    from localm import portmux
    monkeypatch.setattr(portmux, "_get_stable_stream", lambda: sys.stderr)
    portmux._no_coder_job_teardown("no process record", in_container=True)
    assert capsys.readouterr().err == ""


def test_a_missing_watchdog_script_is_said_at_start(monkeypatch, tmp_path):
    from localm import portmux, updater
    said = []
    monkeypatch.delenv("LOCALM_CRASH_WATCHDOG", raising=False)
    monkeypatch.setattr(updater, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(portmux, "_no_coder_job_teardown",
                        lambda why, in_container: said.append(why))
    portmux._spawn_crash_recovery_watchdog(host="127.0.0.1", port=9, tls=False,
                                           instance_id="i-1")
    assert said and "crash watchdog" in said[0]
