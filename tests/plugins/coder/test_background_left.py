# SPDX-License-Identifier: AGPL-3.0-or-later
"""A background command that ends and leaves a program running: the job says so, the
program is stopped with it, and nothing else is."""

from __future__ import annotations

import subprocess
import sys
import threading
import time

import pytest

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl, jobs_remote, jobs_run, ports
from localm.plugins.coder.cli import jobs_cli
from localm.plugins.coder.tools.shell import tool_check_shell_job

QUIET = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
# Starts argv[3:] through argv[1] more starters, waits argv[2] seconds and ends.
STARTER = """import subprocess, sys, time
more, wait, rest = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
argv = [sys.executable, __file__, str(more - 1), "0", *rest] if more else [sys.executable, *rest]
subprocess.Popen(argv, creationflags=%d, stdin=-3, **({} if rest[-1] == "shared" else {"stdout": -3, "stderr": -3}))
time.sleep(float(wait)); print("started", flush=True)
""" % QUIET
# Writes its number into argv[1] and runs on.
PROGRAM = "import os, sys, time; open(sys.argv[1], 'a').write(f'{os.getpid()} '); time.sleep(120)"
# The same, but after two seconds another one takes its place, through a starter that is gone at once.
SHORT = """import os, subprocess, sys, time
open(sys.argv[1], "a").write(f"{os.getpid()} "); time.sleep(2)
subprocess.Popen([sys.executable, "-c", %r, sys.argv[1]], creationflags=%d); time.sleep(0.2)
""" % ("import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r, sys.argv[1]], creationflags=%d)"
       % (PROGRAM, QUIET), QUIET)


def _until(ask, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        got = ask()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError(f"waited {timeout:g} s in vain")


def _alive(pid: int) -> bool:
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.fixture(autouse=True)
def _clean():
    bg.reset_registry()
    yield
    bg.reset_registry()


@pytest.fixture
def leave(tmp_path):
    """``leave()`` runs a command that ends and leaves a program: ``(job, its numbers)``."""
    script = tmp_path / "start.py"
    script.write_text(STARTER, encoding="utf-8")
    count = iter(range(99))

    def _leave(code=PROGRAM, *, starters=0, wait=0.1, wait_end=True, shared="", **job):
        noted = tmp_path / f"pids{next(count)}"
        argv = [sys.executable, str(script), str(starters), str(wait), "-c", code, str(noted)]
        made = bg.get_registry().submit(lambda: bg.ShellJob(
            [*argv, *([shared] if shared else [])], tmp_path, label="start the server", **job), "shell")
        numbers = lambda: [int(n) for n in noted.read_text().split()] if noted.exists() else []  # noqa: E731
        if wait_end:
            _until(lambda: made.state != "running" and numbers())
        return made, numbers

    return _leave


@pytest.mark.parametrize("starters,wait", [(0, 0), (0, 1.5), (1, 0)])
def test_what_a_command_leaves_is_counted_and_stopped(leave, starters, wait):
    job, numbers = leave(starters=starters, wait=wait)
    st = job.status()
    assert (st["state"], st["result"]) == ("done", {"exit_code": 0}), "the command is through"
    assert st["left"] >= 1 and job.active
    assert job.output()[0].strip() == "started"
    assert job.kill() == "killed"
    assert not _alive(numbers()[0])
    assert (job.status()["state"], job.status()["left"], job.active) == ("killed", 0, False)


def test_a_program_that_holds_the_output_delays_nothing_and_is_no_problem(leave):
    job, _ = leave(shared="shared")
    assert (job.state, job.warnings) == ("done", [])
    assert job.finished_at - job.started_at < 10
    assert job.output()[0].strip() == "started"


def test_a_command_that_leaves_nothing_is_through(tmp_path):
    job = bg.get_registry().submit(lambda: bg.ShellJob(
        [sys.executable, "-c", "print(1)"], tmp_path, label="build"), "shell")
    _until(lambda: job.state != "running")
    assert (job.status()["state"], job.status()["left"], job.active) == ("done", 0, False)
    assert job.kill() == "already done"
    _until(lambda: job._tree.closed)


def test_the_end_of_a_run_and_of_localm_stops_what_was_left_and_nothing_else(leave):
    stranger = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], creationflags=QUIET)
    try:
        ends, ends_pid = leave(owner="run1")
        kept, kept_pid = leave(owner="run1")
        other, other_pid = leave(owner="run2")
        bg.get_registry().set_disposition(kept.id, "keep")
        budget = bg.exit_budget_s()
        assert budget >= 3 * 2 * bg._KILL_GRACE, "what was left takes its time at the exit, too"
        assert jobctl.release("run1") == [(ends.id, "killed")]
        assert [_alive(p()[0]) for p in (ends_pid, kept_pid, other_pid)] == [False, True, True]
        assert bg.terminate_all_for_exit() == 2
        assert [_alive(p()[0]) for p in (kept_pid, other_pid)] == [False, False]
        assert stranger.poll() is None, "a program that is not of the coder was ended"
    finally:
        stranger.kill()
        stranger.wait()


def test_a_revoked_key_stops_what_its_command_left(leave):
    job, numbers = leave()
    job.key_hash = "h1"
    assert jobctl.end_key_jobs("h2") == []
    assert jobctl.end_key_jobs("h1") == [(job.id, "killed")]
    assert not _alive(numbers()[0])


def test_a_key_that_ends_elsewhere_stops_what_its_command_left(leave, monkeypatch):
    from localm import auth
    live = [True]
    asked = []
    monkeypatch.setattr(auth, "key_hash_live_checked", lambda h: asked.append(h) or live[0])
    job, numbers = leave()
    job.key_hash = "h1"
    jobctl.KeyWatch(interval=0.05).ensure()
    _until(lambda: len(asked) > 3)
    assert job.active, "a key that still counts stopped the server"
    live[0] = False
    _until(lambda: job.state == "killed")
    assert not _alive(numbers()[0])


def test_a_program_that_ends_by_itself_ends_the_job_and_that_is_told(leave):
    import psutil
    told = []
    listener = lambda job: told.append((job.state, job.left))  # noqa: E731
    bg.add_change_listener(listener)
    try:
        job, numbers = leave()
        _until(lambda: told)
        assert told[0][0] == "done" and told[0][1] >= 1
        psutil.Process(numbers()[0]).kill()
        _until(lambda: told[-1] == ("done", 0))
        assert (job.state, job.active) == ("done", False)
    finally:
        bg.remove_change_listener(listener)


def test_a_program_that_took_the_place_of_the_first_still_counts(leave):
    job, numbers = leave(SHORT)
    first, second = _until(lambda: len(numbers()) == 2 and numbers())
    _until(lambda: not _alive(first))
    time.sleep(2.5 * bg._LEFT_INTERVAL)
    assert job.active, "the second program runs"
    assert job.kill() == "killed"
    assert not _alive(second)


def test_a_stop_while_localm_looks_leaves_nothing(leave, monkeypatch):
    real, looking, go_on = bg.ShellJob._find_left, threading.Event(), threading.Event()

    def slow(self, *args):
        found = real(self, *args)
        if threading.current_thread() is self._watcher:
            looking.set()
            go_on.wait(30)
        return found

    monkeypatch.setattr(bg.ShellJob, "_find_left", slow)
    job, numbers = leave(wait_end=False)
    assert looking.wait(30)
    pid = _until(numbers)[0]
    assert (job.state, job.kill()) == ("running", "killed")
    go_on.set()
    job._watcher.join(30)
    assert not job._watcher.is_alive()
    assert (job.state, job.left, _alive(pid)) == ("killed", 0, False)


def test_a_look_that_fails_is_said_and_the_command_is_through(leave, monkeypatch):
    from localm import procs

    def broken(self):
        raise RuntimeError("no table")

    monkeypatch.setattr(procs.Descendants, "refresh", broken)
    job, numbers = leave()
    try:
        assert (job.status()["state"], job.status()["left"]) == ("done", None)
        assert "RuntimeError" in job._tree_unverified_reason
    finally:
        import psutil
        psutil.Process(numbers()[0]).kill()


@pytest.mark.parametrize("opened", ["before the first look", "after it, then a stop", "after it, then a wait"])
def test_a_window_opened_for_the_user_is_not_the_jobs_and_stays(leave, monkeypatch, opened):
    from localm import procs
    if opened == "before the first look":
        monkeypatch.setattr(procs.Descendants, "doomed", lambda self: [])
    job, numbers = leave()
    try:
        if opened != "before the first look":
            assert job.left
            monkeypatch.setattr(procs.Descendants, "doomed", lambda self: [])
        if opened == "after it, then a stop":
            assert job.kill() == "already done"
        _until(lambda: not job.active)
        assert (job.state, job.left, _alive(numbers()[0])) == ("done", 0, True)
    finally:
        import psutil
        psutil.Process(numbers()[0]).kill()


def test_a_command_that_is_through_takes_no_place_and_runs_again(leave, tmp_path):
    first, _ = leave(owner="run1")
    reg = bg.get_registry()
    reg.keep_finished = 0
    assert reg.running("shell") == []
    assert jobctl._same_command(reg, "run1", None, str(tmp_path), "start the server") == (None, False)
    reg.submit(lambda: bg.ShellJob([sys.executable, "-c", ""], tmp_path, label="x"), "shell")
    assert reg.get(first.id) is first, "a job that left something is not dropped from the list"
    assert reg.remove_finished(lambda job: job is first) == []


def test_the_port_of_a_server_that_was_left_is_the_jobs(leave):
    code = ("import os, socket, sys, time; s = socket.create_server(('127.0.0.1', 0)); "
            "open(sys.argv[1], 'a').write(f'{s.getsockname()[1]} '); time.sleep(120)")
    job, numbers = leave(code)
    assert ports.observe(job) == {numbers()[0]: ("127.0.0.1", True)}
    try:
        ports.sample_now(job)
        assert [p["port"] for p in ports.sample_now(job)] == numbers()
        time.sleep(0.5)
        assert job.id in ports.get_sampler().watched(), "nobody looks at its ports any more"
        job.ports = []
        jobctl.LocalJobs().get(job.id, sample_ports=True)
        assert [p["port"] for p in job.ports] == numbers()
        out = tool_check_shell_job(None, job.id)
        assert out.ok and "<state>done</state>" in out.output and "<exit_code>0</exit_code>" in out.output
        assert "a program it started still runs" in out.output
        assert f"http://127.0.0.1:{numbers()[0]}" in out.output and "<lifetime>stops when" in out.output
    finally:
        job.kill()
    assert job.pids == [] and "still runs" not in tool_check_shell_job(None, job.id).output


def test_the_number_follows_what_still_runs(leave):
    import psutil
    job, numbers = leave("import subprocess, sys; subprocess.Popen([sys.executable, '-c', %r, sys.argv[1]], "
                         "creationflags=%d); exec(%r)" % (PROGRAM, QUIET, PROGRAM))
    _until(lambda: len(numbers()) == 2)
    both = _until(lambda: job.left if job.left and job.left > 1 else 0)
    psutil.Process(numbers()[1]).kill()
    _until(lambda: job.left < both)
    assert job.active


def test_a_command_that_is_through_has_no_ports_of_others(tmp_path):
    job = bg.get_registry().submit(lambda: bg.ShellJob([sys.executable, "-c", ""], tmp_path, label="x"), "shell")
    _until(lambda: job.state != "running")
    asked = []
    real, ports.psutil_listening = ports.psutil_listening, lambda pid: asked.append(pid) or {("127.0.0.1", 1)}
    try:
        assert ports.observe(job) == {}
    finally:
        ports.psutil_listening = real
    assert asked == [], "its number may be another program's by now"


def test_the_terminal_calls_it_running(capsys):
    rec = {"id": "job_1", "kind": "shell", "label": "start", "state": "done", "left": 1, "started_at": time.time() - 9,
           "finished_at": time.time() - 8, "result": {"exit_code": 0}, "disposition": "with_run"}
    ended = {**rec, "left": 0}
    assert [jobs_run.runs(r) for r in (rec, ended, {**rec, "left": None}, {"state": "running"})] == [True, False, False, True]
    assert [jobs_cli._state(r) for r in (rec, {**rec, "disposition": "keep"}, ended)] == ["running", "kept", "exited 0"]
    assert [jobs_cli._age(r) for r in (rec, ended)] == ["9s", "1s"]
    assert jobs_cli._order(rec)[0] < jobs_cli._order(ended)[0]
    assert jobs_remote.RemoteJob(rec, None).status()["left"] == 1


def test_bg_lists_it_under_running(leave, capsys):
    from localm.plugins.coder.cli.repl import _handle_command_extended
    leave()
    _handle_command_extended("bg", "", None)
    out = capsys.readouterr().out
    assert "Running" in out and "Finished" not in out
