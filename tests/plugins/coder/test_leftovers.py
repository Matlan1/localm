# SPDX-License-Identifier: AGPL-3.0-or-later
"""A command that a run waits for ends and leaves a program running: the run lists it,
stops it, and its end ends it. The command itself is as fast and says the same as before."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import procs
from localm.plugins.coder import background as bg
from localm.plugins.coder import hooks, jobctl, jobs_run, leftovers
from localm.plugins.coder.agent import Agent
from localm.plugins.coder.parser import ToolCall
from localm.plugins.coder.providers import in_payers_environment
from localm.plugins.coder.tools.base import run_subprocess
from localm.plugins.coder.tools.shell import tool_run_shell
from tests.plugins.coder.test_background_left import PROGRAM, STARTER, _alive, _until
from tests.plugins.coder.test_project_demands import _Backend

RUN = "run-1"
SERVER = ("import http.server, os, sys; open(sys.argv[1], 'a').write(f'{os.getpid()} '); "
          "http.server.HTTPServer(('127.0.0.1', 0), http.server.SimpleHTTPRequestHandler).serve_forever()")


@pytest.fixture(autouse=True)
def _clean():
    bg.reset_registry()
    yield
    bg.reset_registry()


@pytest.fixture
def leave(tmp_path):
    """``leave()`` runs a command of the run that ends and leaves a program: ``(result, its number)``."""
    script = tmp_path / "start.py"
    script.write_text(STARTER, encoding="utf-8")
    count = iter(range(99))

    def _leave(code=PROGRAM, *, starters=0, wait=0, owner=RUN, timeout=60, cwd=tmp_path):
        noted = tmp_path / f"pids{next(count)}"
        argv = [sys.executable, str(script), str(starters), str(wait), "-c", code, str(noted)]
        with leftovers.of_run(owner), leftovers.written("start the server"):
            result = run_subprocess(argv, cwd, timeout=timeout)
        return result, _until(lambda: noted.exists() and noted.read_text().split() and int(noted.read_text().split()[-1]))

    return _leave


def _jobs(owner=RUN):
    return [j for j in jobctl.list_jobs(owner=owner) if j["left"]]


def test_what_a_command_leaves_becomes_a_job_of_its_run(leave):
    result, number = leave()
    assert (result.ok, result.returncode, result.stdout.strip()) == (True, 0, "started")
    (job,) = _until(_jobs)
    assert (job["label"], job["state"], job["result"], job["owner"]) == ("start the server", "done", {"exit_code": 0}, RUN)
    assert bg.get_registry().get(job["id"]).kill() == "killed"
    assert not _alive(number) and not _jobs()


def test_the_command_is_what_the_list_calls_it(tmp_path):
    (tmp_path / "start.py").write_text(STARTER, encoding="utf-8")
    command = f'"{sys.executable}" start.py 0 0 -c "import time; time.sleep(120)" x'
    with leftovers.of_run(RUN):
        assert tool_run_shell(tmp_path, command).ok
    leftovers.settle()
    assert [j["label"] for j in _jobs()] == [command]


def test_the_result_does_not_wait_for_the_look(leave, monkeypatch):
    looks = []
    monkeypatch.setattr(leftovers, "_look", lambda *a, **k: looks.append(a) or time.sleep(3))
    began = time.monotonic()
    with leftovers.of_run(RUN):
        assert run_subprocess([sys.executable, "-c", "print(1)"], Path.cwd(), timeout=30).stdout.strip() == "1"
    assert time.monotonic() - began < 3
    _until(lambda: looks)


def test_a_command_that_leaves_nothing_is_no_job(tmp_path):
    with leftovers.of_run(RUN):
        run_subprocess([sys.executable, "-c", "print(1)"], tmp_path, timeout=30)
    assert leftovers.pending()
    _until(lambda: not leftovers.pending())
    assert jobctl.list_jobs() == []


def test_a_program_that_ends_soon_after_is_never_listed(leave):
    leave("import os, sys, time; open(sys.argv[1], 'a').write(f'{os.getpid()} '); time.sleep(1)")
    _until(lambda: not leftovers.pending())
    assert jobctl.list_jobs() == []


def test_a_command_of_no_run_is_not_followed(tmp_path):
    said = run_subprocess([sys.executable, "-c", f"import os; print(os.environ.get({procs.LABEL_ENV!r}))"],
                          tmp_path, timeout=30, env={k: v for k, v in os.environ.items() if k != procs.LABEL_ENV})
    assert said.stdout.strip() == "None" and not leftovers.pending()


@pytest.mark.parametrize("end,other_goes_on", [
    (lambda: jobctl.release(RUN), True),
    (lambda: jobs_run.finish(SimpleNamespace(job_owner=RUN, cwd=Path.cwd())), True),
    (lambda: jobs_run.interrupted(SimpleNamespace(job_owner=RUN, cwd=Path.cwd())), True),
    (lambda: bg.terminate_all_for_exit(), False),
], ids=["session", "run", "ctrl-c", "localm"])
def test_every_end_right_after_the_command_ends_what_it_left(leave, end, other_goes_on):
    _, number = leave()
    _, other = leave(owner="run-2")
    end()
    assert not _alive(number)
    assert _alive(other) is other_goes_on


def test_the_end_of_a_run_names_what_it_ended(leave):
    leave()
    (line,) = jobs_run.finish(SimpleNamespace(job_owner=RUN, cwd=Path.cwd()))
    assert "start the server" in line and "stopped with this run" in line


def test_what_the_person_keeps_goes_on_until_localm_ends(leave):
    _, number = leave()
    leftovers.settle()
    jobctl.set_disposition(_jobs()[0]["id"], "keep")
    assert jobctl.release(RUN) == [] and _alive(number)
    bg.terminate_all_for_exit()
    assert not _alive(number)


def test_the_time_a_look_can_take_counts_at_the_exit(leave):
    leave()
    assert leftovers.pending() and bg.exit_budget_s() > 0


def test_a_process_that_ends_right_after_ends_what_was_left(tmp_path):
    (tmp_path / "start.py").write_text(STARTER, encoding="utf-8")
    noted = tmp_path / "pids"
    code = textwrap.dedent(f"""
        import sys
        from pathlib import Path
        from localm.plugins.coder import leftovers
        from localm.plugins.coder.tools.base import run_subprocess
        with leftovers.of_run("r"):
            run_subprocess([sys.executable, "start.py", "0", "1", "-c", {PROGRAM!r}, {str(noted)!r}], Path.cwd(), timeout=60)
        """)
    root = Path(__file__).resolve().parents[3]
    done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "PYTHONPATH": str(root), "LOCALM_HOME": str(tmp_path / "home")})
    assert done.returncode == 0, done.stderr
    assert not _alive(int(noted.read_text().split()[-1])), done.stderr


def test_a_time_limit_ends_what_lost_its_starter_too(leave):
    result, number = leave(starters=1, wait=60, timeout=6)
    assert result.timed_out
    _until(lambda: not _alive(number))
    assert jobctl.list_jobs() == []


def test_what_is_left_takes_no_place_of_a_background_command(leave, tmp_path):
    for _ in range(bg.CODER_BACKGROUND_JOBS_PER_RUN):
        leave()
    leftovers.settle()
    assert len(_jobs()) == bg.CODER_BACKGROUND_JOBS_PER_RUN
    job, _ = jobctl.launch([sys.executable, "-c", "print(1)"], tmp_path, owner=RUN)
    assert job.kind == "shell"


def test_one_search_serves_every_command_that_ended(leave, monkeypatch):
    searches, real = [], procs.find_labelled
    monkeypatch.setattr(leftovers.procs, "find_labelled",
                        lambda labels, *a, **k: searches.append(set(labels)) or real(labels, *a, **k))
    with leftovers._look_lock:
        leave()
        leave()
        both = {command.label for command in leftovers._ended}
        procs.find_labelled({"of another job": "0"}, ())
    leftovers.settle()
    assert len(both) == 2 and next(one for one in searches if one & both) == both and len(_jobs()) == 2


def test_a_look_that_cannot_tell_is_repeated_and_then_said(tmp_path, monkeypatch, caplog):
    looks = []
    monkeypatch.setattr(leftovers, "SECOND_LOOK_S", 0.05)
    monkeypatch.setattr(leftovers.procs, "find_labelled", lambda labels, *a, **k: looks.extend(labels) or ({}, [(7, "slow")]))
    with leftovers.of_run(RUN), caplog.at_level("WARNING", logger="localm"):
        label = run_subprocess([sys.executable, "-c", f"import os; print(os.environ[{procs.LABEL_ENV!r}])"], tmp_path, timeout=30).stdout.strip().split(";")[-1]
        procs.find_labelled({"of another job": "0"}, ())
        _until(lambda: not leftovers.pending())
    assert label and looks.count(label) == leftovers.UNFINISHED_LOOKS
    assert "could not be told" in caplog.text


def test_a_window_opened_for_the_person_is_not_listed_and_stays(leave, monkeypatch):
    _, number = leave()
    monkeypatch.setattr(procs.Descendants, "doomed", lambda self: [])
    leftovers.settle()
    assert jobctl.list_jobs() == [] and _alive(number)
    monkeypatch.undo()
    import psutil
    psutil.Process(number).kill()


def test_the_address_of_a_server_is_the_jobs(leave):
    leave(SERVER)
    leftovers.settle()
    (job,) = _jobs()
    live = bg.get_registry().get(job["id"])
    assert _until(lambda: jobctl.ports(live))[0]["url"].startswith("http://127.0.0.1:")


def test_a_hook_leaves_a_job_too(tmp_path):
    (tmp_path / "start.py").write_text(STARTER, encoding="utf-8")
    spec = SimpleNamespace(command=[sys.executable, "start.py", "0", "0", "-c", PROGRAM, str(tmp_path / "pids")],
                           event="post_tool_use", timeout=30)
    with leftovers.of_run(RUN):
        assert hooks.run_hook(spec, {"tool": "write_file"}, tmp_path).returncode == 0
    _until(lambda: (tmp_path / "pids").exists())
    leftovers.settle()
    assert len(_jobs()) == 1


def test_a_removed_work_folder_takes_its_programs_with_it(leave, tmp_path):
    (tmp_path / "work").mkdir()
    _, inside = leave(cwd=tmp_path / "work")
    _, outside = leave()
    leftovers.end_in(tmp_path / "work")
    assert not _alive(inside) and _alive(outside)


def test_a_revoked_key_ends_it(leave):
    _, number = leave()
    stamp = lambda job: setattr(job, "key_hash", "k")  # noqa: E731
    bg.add_submit_listener(stamp)
    try:
        jobctl.end_key_jobs("k")
    finally:
        bg.remove_submit_listener(stamp)
    assert not _alive(number)


def test_a_run_and_its_tool_calls_name_the_run(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / "data"))
    assert in_payers_environment(lambda agent: leftovers._run.get())(SimpleNamespace(job_owner="me")) == "me"
    agent = Agent(_Backend(), cwd=tmp_path, auto_approve=True, self_verify=False)
    (tmp_path / "start.py").write_text(STARTER, encoding="utf-8")
    command = f'"{sys.executable}" start.py 0 0 -c "import time; time.sleep(120)" x'
    assert agent._execute_tool(ToolCall(name="run_shell", args={"command": command}, raw="", start=0, end=0), False).ok
    leftovers.settle()
    assert [j["label"] for j in _jobs(agent.job_owner)] == [command]
    agent.cancel("over")
    assert not _jobs(agent.job_owner)


def test_the_command_of_a_goal_is_one_of_the_run(tmp_path, monkeypatch):
    from localm.plugins.coder import cli
    from localm.plugins.coder.cli.goal import _run_goal_loop
    ran = []
    monkeypatch.setattr(cli, "_run_verify", lambda *a: ran.append(leftovers._run.get()) or (0, "1 passed"))
    agent = SimpleNamespace(job_owner="me", goal_running=None, _gone_asks=0, _look_at_list=lambda: None,
                            _note_typed_request=lambda task: None, run_task=lambda *a, **k: "ok",
                            goal_met=lambda response, shown: response)
    assert _run_goal_loop(agent, "do it", "make check", 1, tmp_path)[0]
    assert ran == ["me"]


def test_the_exit_ends_what_is_known_before_it_looks(leave, tmp_path, monkeypatch):
    job, _ = jobctl.launch([sys.executable, "-c", "import time; time.sleep(120)"], tmp_path, owner=RUN)
    ended = []
    monkeypatch.setattr(leftovers, "settle", lambda *a, **k: ended.append(job.state))
    assert bg.get_registry().shutdown_all() == 1
    assert ended == ["killed"]


def test_a_record_that_cannot_be_written_makes_one_job_and_is_said(leave, monkeypatch, caplog):
    def full(pid, *, purpose):
        raise OSError("no space")
    monkeypatch.setattr(leftovers.procs, "record", full)
    with caplog.at_level("WARNING", logger="localm"):
        leave()
        leftovers.settle()
        leftovers.settle()
    assert len(_jobs()) == 1 and not leftovers.pending() and "is not ended should LocaLM crash" in caplog.text


def test_one_that_cannot_be_followed_does_not_hold_up_the_others(leave, monkeypatch, caplog):
    real, first = leftovers._adopt, []
    def adopt(command, *args):
        if not first:
            first.append(command)
            raise ZeroDivisionError
        real(command, *args)
    monkeypatch.setattr(leftovers, "_adopt", adopt)
    with leftovers._look_lock:
        _, number = leave()
        leave()
    leftovers.settle()
    assert len(_jobs()) == 1 and not leftovers.pending() and "cannot be followed" in caplog.text
    import psutil
    psutil.Process(number).kill()
