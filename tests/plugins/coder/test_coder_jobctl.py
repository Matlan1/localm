# SPDX-License-Identifier: AGPL-3.0-or-later
"""jobctl: the one path to the coder's background shell jobs.

A run's jobs stop when the run ends unless the user kept one; a kept job still
stops on every server stop path (graceful stop, in-place restart, update). The
process tests start a job whose own child sleeps and check the OS, not the
job's bookkeeping.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from localm.plugins.coder import background as bg
from localm.plugins.coder import jobctl

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_TREE = """\
import pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                         creationflags=%d)
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(300)
""" % _NO_WINDOW


@pytest.fixture(autouse=True)
def _clean_registry():
    bg.reset_registry()
    yield
    bg.reset_registry()


def _wait(predicate, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return predicate()


def _running(proc: psutil.Process) -> bool:
    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _end(proc: psutil.Process) -> None:
    """Kill *proc* if it still runs; one that ends between the check and the
    kill counts as ended."""
    if _running(proc):
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass


class _Trees:
    """Jobs whose process trees are torn down after the test, by recorded pid."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.script = tmp_path / "tree.py"
        self.script.write_text(_TREE, encoding="utf-8")
        self.procs: list[psutil.Process] = []
        self.n = 0

    def start(self, owner: str, **kw):
        self.n += 1
        marker = self.tmp_path / f"child{self.n}.pid"
        job = jobctl.start([sys.executable, str(self.script), str(marker)],
                           self.tmp_path, owner=owner, **kw)
        assert _wait(lambda: marker.exists() and marker.read_text().strip())
        tree = [psutil.Process(job.pid), psutil.Process(int(marker.read_text()))]
        self.procs.extend(tree)
        return job, tree

    def cleanup(self) -> None:
        for proc in self.procs:
            _end(proc)


@pytest.fixture
def trees(tmp_path):
    t = _Trees(tmp_path)
    yield t
    t.cleanup()


def _dead(tree) -> bool:
    return _wait(lambda: not any(_running(p) for p in tree), 15)


# --------------------------------------------------------------------------- #
#  Release                                                                     #
# --------------------------------------------------------------------------- #

def test_release_stops_the_runs_jobs_and_spares_kept_ones(trees):
    plain, plain_tree = trees.start("run-a")
    kept, kept_tree = trees.start("run-a")
    other, other_tree = trees.start("run-b")
    jobctl.set_disposition(kept.id, "keep")

    stopped = jobctl.release("run-a")

    assert [i for i, _o in stopped] == [plain.id]
    assert _dead(plain_tree)
    assert all(_running(p) for p in kept_tree), "a kept job was stopped with its run"
    assert all(_running(p) for p in other_tree), "another run's job was stopped"
    assert kept.state == "running" and other.state == "running"


def test_a_kept_job_can_be_let_go_again(trees):
    job, tree = trees.start("run-a")
    jobctl.set_disposition(job.id, "keep")
    jobctl.set_disposition(job.id, "with_run")
    jobctl.release("run-a")
    assert _dead(tree)


def test_only_a_shell_job_can_be_kept():
    class _Agentish(bg.BackgroundJob):
        kind = "agent"

        def _poll(self):
            return {"summary": ""}

    reg = bg.get_registry()
    job = reg.submit(lambda: _Agentish("x"), kind="agent")
    with pytest.raises(ValueError):
        jobctl.set_disposition(job.id, "keep")
    with pytest.raises(ValueError):
        jobctl.set_disposition(job.id, "forever")
    with pytest.raises(KeyError):
        jobctl.set_disposition("job_nope", "keep")


# --------------------------------------------------------------------------- #
#  Every server stop path stops kept jobs too                                   #
# --------------------------------------------------------------------------- #

def test_a_graceful_stop_leaves_no_process_of_a_kept_jobs_tree(trees):
    job, tree = trees.start("run-a")
    jobctl.set_disposition(job.id, "keep")
    assert bg.terminate_all_for_exit() == 1
    assert _dead(tree)


def test_do_shutdown_stops_a_kept_job(trees, monkeypatch):
    from localm.inference import http_server as hs
    monkeypatch.setattr(hs, "_engine", None)
    job, tree = trees.start("run-a")
    jobctl.set_disposition(job.id, "keep")
    monkeypatch.setattr(os, "_exit", lambda code: (_ for _ in ()).throw(SystemExit(code)))
    with pytest.raises(SystemExit):
        hs._do_shutdown()
    assert _dead(tree)


def test_an_execv_restart_stops_a_kept_job(trees, monkeypatch):
    from localm.inference import http_server as hs
    monkeypatch.setattr(hs, "_engine", None)
    job, tree = trees.start("run-a")
    jobctl.set_disposition(job.id, "keep")
    monkeypatch.setattr(os, "execve",
                        lambda exe, argv, env=None: (_ for _ in ()).throw(SystemExit(0)))
    with pytest.raises(SystemExit):
        hs._do_restart()
    assert _dead(tree)


_HOLDER = """\
import pathlib, sys, time
from localm.plugins.coder import jobctl
out, script = pathlib.Path(sys.argv[1]), sys.argv[2]
job = jobctl.start([sys.executable, script, str(out) + ".child"], out.parent,
                   owner="run-x")
jobctl.set_disposition(job.id, "keep")
out.write_text(str(job.pid))
time.sleep(300)
"""


_ENDER = """\
import sys
from localm import procs
targets = {int(p) for p in sys.argv[1].split(",")}
left = procs.end_others(timeout=20.0,
                        spare=lambda entries: [e for e in entries if e.pid not in targets])
print("left", sorted(e.pid for e in left if e.pid in targets))
"""


def test_the_update_ends_a_kept_job(tmp_path):
    """procs.end_others (what an update runs) ends a kept job's process. It is
    run from a process that did not start the job's holder (end_others spares
    what its caller started); every process but the holder and its job tree is
    spared."""
    script = tmp_path / "tree.py"
    script.write_text(_TREE, encoding="utf-8")
    holder_script = tmp_path / "holder.py"
    holder_script.write_text(_HOLDER, encoding="utf-8")
    out = tmp_path / "holder.out"
    launcher = subprocess.Popen([sys.executable, str(holder_script), str(out), str(script)],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    tree: list[psutil.Process] = []
    try:
        child = Path(str(out) + ".child")
        assert _wait(lambda: out.exists() and out.read_text().strip()
                     and child.exists() and child.read_text().strip(), 30)
        job = psutil.Process(int(out.read_text()))
        tree = [job, psutil.Process(int(child.read_text()))]
        targets = {job.pid, *(p.pid for p in tree),
                   *(p.pid for p in job.children(recursive=True))}
        tree.extend(job.children(recursive=True))
        holder = job.parent()
        targets.add(holder.pid)
        tree.append(holder)

        ender_script = tmp_path / "ender.py"
        ender_script.write_text(_ENDER, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(ender_script), ",".join(str(t) for t in targets)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
            creationflags=_NO_WINDOW)
        assert done.returncode == 0, done.stdout + done.stderr
        assert done.stdout.strip() == "left []", done.stdout
        assert _dead([job]), "a kept job outlived the update's end_others"
    finally:
        for p in tree:
            _end(p)
        if launcher.poll() is None:
            launcher.kill()
        launcher.wait(timeout=10)


# --------------------------------------------------------------------------- #
#  Caps                                                                        #
# --------------------------------------------------------------------------- #

class _Idle(bg.BackgroundJob):
    kind = "shell"

    def __init__(self, owner):
        super().__init__("idle", owner=owner)
        self.stopped = False
        self.start_watcher()

    def _poll(self):
        return 0 if self.stopped else None

    def _terminate(self, *, force: bool) -> None:
        self.stopped = True


def test_four_per_run_and_twelve_per_server():
    reg = bg.get_registry()
    for _ in range(bg.CODER_BACKGROUND_JOBS_PER_RUN):
        reg.submit(lambda: _Idle("run-a"), kind="shell", owner="run-a")
    made = []
    with pytest.raises(bg.JobCapacityError, match="this run"):
        reg.submit(lambda: made.append(1) or _Idle("run-a"), kind="shell", owner="run-a")
    assert made == []
    for owner in ("run-b", "run-c"):
        for _ in range(bg.CODER_BACKGROUND_JOBS_PER_RUN):
            reg.submit(lambda o=owner: _Idle(o), kind="shell", owner=owner)
    with pytest.raises(bg.JobCapacityError, match="12/12"):
        reg.submit(lambda: _Idle("run-d"), kind="shell", owner="run-d")


def test_a_keep_set_while_release_runs_is_honoured():
    """release lists the run's jobs, then stops them one by one; a job kept in
    between (here: while the first one is being stopped) is not stopped."""
    reg = bg.get_registry()
    first = reg.submit(lambda: _Idle("run-a"), kind="shell", owner="run-a")
    second = reg.submit(lambda: _Idle("run-a"), kind="shell", owner="run-a")
    stopped: list[str] = []

    def _stop(job):
        stopped.append(job.id)
        if job is first:
            reg.set_disposition(second.id, "keep")
        return job.kill()

    reg.release("run-a", stop=_stop)
    assert stopped == [first.id]
    assert second.state == "running"
    second.kill()


def test_cancelling_a_run_stops_its_jobs_but_not_a_kept_one(trees):
    """Agent.cancel (a run timeout, a revoked key, the Stop button) stops the
    run's background shell jobs through jobctl.release: a kept one runs on."""
    import threading
    from types import SimpleNamespace

    from localm.plugins.coder.agent.core import Agent
    plain, plain_tree = trees.start("run-c")
    kept, kept_tree = trees.start("run-c")
    jobctl.set_disposition(kept.id, "keep")
    agent = SimpleNamespace(_cancel_reason="", _cancel_event=threading.Event(),
                            _stop_requested=False, parent=None,
                            backend=SimpleNamespace(), job_owner="run-c")
    Agent.cancel(agent, "run timed out")  # type: ignore[arg-type]
    assert _dead(plain_tree)
    assert all(_running(p) for p in kept_tree), "cancel stopped a job the user kept"
    assert kept.state == "running"


# --------------------------------------------------------------------------- #
#  Leases                                                                      #
# --------------------------------------------------------------------------- #

def test_a_lapsed_lease_releases_its_owner(monkeypatch):
    released = []
    monkeypatch.setattr(jobctl, "release",
                        lambda owner, principal=jobctl.ANY: released.append(owner) or [])
    leases = jobctl.Leases(grace=0.2)
    leases.opened("run-a")
    leases.closed("run-a")
    assert released == []
    assert _wait(lambda: released == ["run-a"], 5)


def test_a_lease_that_comes_back_within_the_grace_keeps_the_run(monkeypatch):
    released = []
    monkeypatch.setattr(jobctl, "release",
                        lambda owner, principal=jobctl.ANY: released.append(owner) or [])
    leases = jobctl.Leases(grace=0.3)
    leases.opened("run-a")
    leases.closed("run-a")
    leases.opened("run-a")
    time.sleep(0.6)
    assert released == []
    leases.closed("run-a")
    assert _wait(lambda: released == ["run-a"], 5)


# --------------------------------------------------------------------------- #
#  Every surface reaches jobctl.stop                                            #
# --------------------------------------------------------------------------- #

@pytest.fixture
def stop_spy(monkeypatch):
    seen: list[str] = []
    real = jobctl.stop

    def _spy(job):
        seen.append(job.id)
        return real(job)

    monkeypatch.setattr(jobctl, "stop", _spy)
    return seen


def test_release_reaches_jobctl_stop(trees, stop_spy):
    job, _tree = trees.start("run-a")
    jobctl.release("run-a")
    assert stop_spy == [job.id]


def test_a_lapsed_lease_reaches_jobctl_stop(trees, stop_spy):
    job, tree = trees.start("run-a")
    leases = jobctl.Leases(grace=0.1)
    leases.opened("run-a")
    leases.closed("run-a")
    assert _wait(lambda: stop_spy == [job.id], 15)
    assert _wait(lambda: job.state != "running", 30), "the kill never finished"
    assert job.state == "killed", (job.state, job.warnings)
    assert _dead(tree)


# --------------------------------------------------------------------------- #
#  What a stop says, and that it is logged                                     #
# --------------------------------------------------------------------------- #

def test_a_kill_whose_tree_could_not_be_checked_says_so_and_is_logged_as_a_warning(
        trees, monkeypatch, caplog):
    """Without psutil the tree of a killed job cannot be checked: the outcome is
    not a plain "killed", and log_stopped logs it at WARNING."""
    import logging
    job, _tree = trees.start("run-a")
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "psutil", None)
        outcome = jobctl.stop(job)
    assert outcome.startswith("killed; its descendants could not be checked"), outcome
    caplog.set_level(logging.DEBUG, logger="localm")
    jobctl.log_stopped([(job.id, outcome), ("job_done", "already killed")], "a test")
    levels = {r.getMessage().split()[3]: r.levelno for r in caplog.records
              if r.getMessage().startswith("coder: background job")}
    assert levels.get(job.id) == logging.WARNING, levels
    assert levels.get("job_done") == logging.DEBUG, levels


def test_a_kill_with_surviving_descendants_reports_them():
    class _Survivor(_Idle):
        def _verify_tree_gone(self):
            return "1 descendant(s) still running: pid(s) 4242"

    reg = bg.get_registry()
    job = reg.submit(lambda: _Survivor("run-a"), kind="shell", owner="run-a")
    assert job.kill() == "killed; 1 descendant(s) still running: pid(s) 4242"


def test_a_lapsed_lease_logs_what_it_stopped(trees, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="localm")
    job, _tree = trees.start("run-l")
    leases = jobctl.Leases(grace=0.1)
    leases.opened("run-l")
    leases.closed("run-l")
    assert _wait(lambda: job.state != "running", 30)
    assert _wait(lambda: any(job.id in r.getMessage() and "lease of run run-l lapsed"
                             in r.getMessage() for r in caplog.records), 10), (
        "the lapsed lease's stop was not logged")


def test_a_cancel_logs_what_it_stopped(trees, caplog):
    import logging
    import threading
    from types import SimpleNamespace

    from localm.plugins.coder.agent.core import Agent
    caplog.set_level(logging.INFO, logger="localm")
    job, _tree = trees.start("run-x")
    agent = SimpleNamespace(_cancel_reason="", _cancel_event=threading.Event(),
                            _stop_requested=False, parent=None,
                            backend=SimpleNamespace(), job_owner="run-x")
    Agent.cancel(agent, "run timed out")  # type: ignore[arg-type]
    assert any(r.levelno == logging.INFO and job.id in r.getMessage()
               and "run timed out" in r.getMessage() for r in caplog.records), (
        "the cancel's stop was not logged")
