# SPDX-License-Identifier: AGPL-3.0-or-later
"""Once a localm server is gone, nothing the coder started for it runs.

A server that dies without a clean stop leaves its background jobs running:
nothing in it gets to kill them. The crash watchdog
(``scripts/crash_recovery_watchdog.py``) stops the dead server's recorded
"coder shell" jobs, by pid and recorded start, before it relaunches; the next
server start does the same for a dead earlier server of the home whose
watchdog did not (``portmux._stop_leftover_coder_jobs``).

The server here is a stand-in process that imports localm (so it has a process
record), starts a real ShellJob whose own child sleeps, and is killed hard by
the pid it reported. Only processes this test started are ever killed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from localm import procs

REPO = Path(__file__).resolve().parents[1]
WATCHDOG_SCRIPT = REPO / "scripts" / "crash_recovery_watchdog.py"
PROCS_DIR = Path(procs.root()) / procs.FOLDER
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_FAKE_HERE = "0123456789abcdef"


def _own_here():
    from localm import portmux
    return portmux._procs_here()


HERE = _own_here()

_JOB = """\
import pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                         creationflags=%d)
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(300)
""" % _NO_WINDOW

_SERVER = """\
import json, pathlib, sys, time
from localm import procs
from localm.plugins.coder import background as bg
out, job_script = pathlib.Path(sys.argv[1]), sys.argv[2]
job = bg.ShellJob([sys.executable, job_script, str(out) + ".child"], out.parent,
                  label="stand-in job", owner="run-1")
job.disposition = "keep"
me = procs.current()
out.write_text(json.dumps({"pid": me.pid, "start": me.start, "job": job.pid}))
time.sleep(300)
"""


def _load_wd():
    spec = importlib.util.spec_from_file_location("crash_recovery_watchdog", WATCHDOG_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wait(predicate, timeout=30.0):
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


class _StandIn:
    """A stand-in server with one kept coder job and that job's child."""

    def __init__(self, tmp_path: Path) -> None:
        job_script = tmp_path / "job.py"
        job_script.write_text(_JOB, encoding="utf-8")
        server_script = tmp_path / "server.py"
        server_script.write_text(_SERVER, encoding="utf-8")
        self.out = tmp_path / "server.json"
        self.launcher = subprocess.Popen(
            [sys.executable, str(server_script), str(self.out), str(job_script)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW)
        self.mine: list[psutil.Process] = []
        child_file = Path(str(self.out) + ".child")
        assert _wait(lambda: self.out.exists() and child_file.exists()
                     and child_file.read_text().strip()), "the stand-in did not start"
        time.sleep(0.2)
        info = json.loads(self.out.read_text())
        self.pid, self.start = info["pid"], info["start"]
        self.server = psutil.Process(self.pid)
        self.job = psutil.Process(info["job"])
        self.child = psutil.Process(int(child_file.read_text()))
        self.mine = [self.server, self.job, self.child]

    def kill_server_hard(self) -> None:
        self.server.kill()
        assert _wait(lambda: not _running(self.server), 10)
        try:
            self.launcher.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    def cleanup(self) -> None:
        for proc in self.mine:
            _end(proc)
        if self.launcher.poll() is None:
            self.launcher.kill()
            self.launcher.wait(timeout=10)


@pytest.fixture
def stand_in(tmp_path):
    made: list[_StandIn] = []

    def _make() -> _StandIn:
        s = _StandIn(tmp_path)
        made.append(s)
        return s

    yield _make
    for s in made:
        s.cleanup()


def _marker(crash_dir: Path, instance_id: str, pid: int, start: str) -> Path:
    crash_dir.mkdir(parents=True, exist_ok=True)
    path = crash_dir / f"server-crash.{instance_id}.marker"
    path.write_text(json.dumps({"pid": pid, "context": {"procs_start": start},
                                "diagnostics": False}), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
#  The watchdog                                                               #
# --------------------------------------------------------------------------- #

def test_a_hard_killed_server_has_its_job_tree_stopped_before_the_relaunch(
        tmp_path, stand_in, monkeypatch):
    wd = _load_wd()
    monkeypatch.setattr(wd, "_MIN_UPTIME_TO_RELAUNCH_S", 0.0)
    s = stand_in()
    assert _running(s.job) and _running(s.child)
    crash_dir = tmp_path / "run"
    _marker(crash_dir, "inst-a", s.pid, s.start)
    at_relaunch: dict = {}

    def _relaunch(argv, **_kw):
        at_relaunch["job"] = _running(s.job)
        at_relaunch["child"] = _running(s.child)
        return 4242

    monkeypatch.setattr(wd, "relaunch", _relaunch)
    result: dict = {}
    port = _closed_port()
    watcher = threading.Thread(target=lambda: result.update(code=wd.run(
        pid=s.pid, host="127.0.0.1", port=port, scheme="http",
        instance_id="inst-a", crash_dir=crash_dir, relaunch_argv=["unused"],
        restart_history=[], poll_interval=0.05, grace_s=0.3, request_timeout=0.3,
        log_path=tmp_path / "wd.log", procs_dir=PROCS_DIR, server_start=s.start, procs_here=HERE)),
        daemon=True)
    watcher.start()
    time.sleep(0.3)
    s.kill_server_hard()
    watcher.join(timeout=60)
    assert not watcher.is_alive()
    assert result.get("code") == wd.EXIT_OK
    assert at_relaunch == {"job": False, "child": False}, (
        f"the dead server's coder job tree still ran when it was relaunched: "
        f"{at_relaunch}; log: {(tmp_path / 'wd.log').read_text()}")


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_a_job_slow_to_end_still_has_its_children_ended(stand_in, monkeypatch):
    """The job has not ended when the first grace runs out: its child, found
    before the job was ended, is still ended, and the job is then waited for
    again."""
    wd = _load_wd()
    s = stand_in()
    real = wd._win_k32()
    grace_ms = int(wd._JOB_STOP_GRACE_S * 1000)
    slow: list[int] = []

    class _SlowJobExit:
        def __getattr__(self, name):
            return getattr(real, name)

        def WaitForSingleObject(self, handle, ms):
            if ms == grace_ms and not slow:
                slow.append(ms)
                return 0x102
            return real.WaitForSingleObject(handle, ms)

    monkeypatch.setattr(wd, "_win_k32", lambda: _SlowJobExit())
    outcome = wd.stop_job_tree(s.job.pid, wd.process_start_text(s.job.pid))
    assert slow, "the job's first wait was never reached"
    assert not _running(s.child), f"the job's child still runs: {outcome}"
    assert _wait(lambda: not _running(s.job), 5)
    assert outcome.startswith("stopped"), outcome


def test_a_clean_stop_record_keeps_the_watchdog_watching_until_the_server_ends(
        tmp_path, stand_in):
    """A server killed while stopping (marker turned into its stopping record)
    also has its jobs stopped; it is not relaunched."""
    wd = _load_wd()
    s = stand_in()
    crash_dir = tmp_path / "run"
    marker = _marker(crash_dir, "inst-s", s.pid, s.start)
    marker.rename(crash_dir / "server-crash.inst-s.stopping")
    result: dict = {}
    watcher = threading.Thread(target=lambda: result.update(code=wd.run(
        pid=s.pid, host="127.0.0.1", port=_closed_port(), scheme="http",
        instance_id="inst-s", crash_dir=crash_dir, relaunch_argv=["unused"],
        restart_history=[], poll_interval=0.05, grace_s=0.3, request_timeout=0.3,
        log_path=None, procs_dir=PROCS_DIR, server_start=s.start, procs_here=HERE)), daemon=True)
    watcher.start()
    time.sleep(0.5)
    assert watcher.is_alive(), "the watchdog stopped watching a server still stopping"
    s.kill_server_hard()
    watcher.join(timeout=60)
    assert result.get("code") == wd.EXIT_OK
    assert _wait(lambda: not _running(s.job) and not _running(s.child), 15)


# --------------------------------------------------------------------------- #
#  The startup sweep                                                          #
# --------------------------------------------------------------------------- #

def test_a_server_start_stops_the_jobs_a_dead_earlier_server_left(tmp_path, stand_in):
    """No watchdog ran (killed, or none): the next start stops the leftover."""
    from localm import portmux
    s = stand_in()
    crash_dir = tmp_path / "run"
    _marker(crash_dir, "inst-b", s.pid, s.start)
    s.kill_server_hard()
    assert _running(s.job) and _running(s.child), (
        "the job died with the server, so this test proves nothing here")
    assert portmux._stop_leftover_coder_jobs(crash_dir) == 1
    assert _wait(lambda: not _running(s.job) and not _running(s.child), 15)


def test_the_sweep_leaves_the_jobs_of_a_live_server_alone(tmp_path, stand_in):
    from localm import portmux
    s = stand_in()
    crash_dir = tmp_path / "run"
    _marker(crash_dir, "inst-live", s.pid, s.start)
    assert portmux._stop_leftover_coder_jobs(crash_dir) == 0
    time.sleep(0.3)
    assert _running(s.job) and _running(s.child)


def test_run_server_sweeps_before_it_reports_and_arms(monkeypatch):
    from localm import bugreport, portmux
    calls: list[str] = []
    monkeypatch.setattr(portmux, "_stop_leftover_coder_jobs",
                        lambda crash_dir: calls.append("sweep") or 0)
    monkeypatch.setattr(bugreport, "check_and_report_prior_crash",
                        lambda *a, **k: calls.append("report"))
    seen: dict = {}

    def _arm(context=None, home=None, instance_id=None):
        calls.append("arm")
        seen.update(context or {})
        return True

    monkeypatch.setattr(bugreport, "arm_crash_guard", _arm)
    monkeypatch.setattr(bugreport, "clear_crash_marker", lambda **k: None)
    monkeypatch.setattr(portmux, "_spawn_crash_recovery_watchdog", lambda **k: None)
    monkeypatch.setattr(portmux, "_serve", lambda *a, **k: None)
    portmux.run_server(object(), "127.0.0.1", 9)
    assert calls == ["sweep", "report", "arm"]
    assert seen.get("procs_start") == procs.current().start


# --------------------------------------------------------------------------- #
#  Never a process that is not the recorded one                               #
# --------------------------------------------------------------------------- #

def _sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                            stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)


def _record(folder: Path, pid: int, start: str, purpose: str, parent: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = f"0123456789abcdef-{pid}-{start}"
    path = folder / f"{name}.proc"
    path.write_bytes(f"{name}\n{purpose}\n{parent}\n".encode("ascii"))
    return path


@pytest.fixture
def sleeper():
    made: list[subprocess.Popen] = []

    def _make() -> subprocess.Popen:
        p = _sleeper()
        made.append(p)
        return p

    yield _make
    for p in made:
        if p.poll() is None:
            p.kill()
            p.wait(timeout=10)


def _real_start(wd, pid: int) -> str:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        start = wd.process_start_text(pid)
        if start:
            return start
        time.sleep(0.05)
    raise AssertionError(f"no start for pid {pid}")


def test_a_pid_reused_by_another_process_is_never_signalled(tmp_path, sleeper):
    wd = _load_wd()
    other = sleeper()
    real = _real_start(wd, other.pid)
    wrong = str(int(real.rpartition(".")[2]) - 1)
    if "." in real:
        wrong = real.rpartition(".")[0] + "." + wrong
    folder = tmp_path / "rec"
    _record(folder, other.pid, wrong, "coder shell", "999999-123")
    assert wd.stop_recorded_jobs(folder, 999999, "123", here=_FAKE_HERE) == 0
    time.sleep(0.3)
    assert other.poll() is None, "a process whose start differs from the record was signalled"


def test_fires_control_the_recorded_process_itself_is_stopped(tmp_path, sleeper):
    wd = _load_wd()
    job = sleeper()
    folder = tmp_path / "rec"
    _record(folder, job.pid, _real_start(wd, job.pid), "coder shell", "999999-123")
    assert wd.stop_recorded_jobs(folder, 999999, "123", here=_FAKE_HERE) == 1
    assert job.wait(timeout=15) is not None


@pytest.mark.parametrize("purpose,parent", [("crash watchdog", "999999-123"),
                                            ("coder shell", "999999-124"),
                                            ("coder shell", "")])
def test_only_coder_jobs_of_that_server_are_stopped(tmp_path, sleeper, purpose, parent):
    wd = _load_wd()
    other = sleeper()
    folder = tmp_path / "rec"
    _record(folder, other.pid, _real_start(wd, other.pid), purpose, parent)
    assert wd.stop_recorded_jobs(folder, 999999, "123", here=_FAKE_HERE) == 0
    time.sleep(0.2)
    assert other.poll() is None


# --------------------------------------------------------------------------- #
#  The tree stop checks the whole tree                                         #
# --------------------------------------------------------------------------- #

_TERM_IGNORING_MEMBER = """\
import pathlib, signal, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"])
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(300)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_a_group_member_that_ignores_sigterm_is_still_stopped(tmp_path):
    """The leader dies on SIGTERM; its child traps it (npm under node, a vite
    child) and would keep its port. The group is signalled again while it has
    a member, and the result says the group was checked empty."""
    wd = _load_wd()
    script = tmp_path / "leader.py"
    script.write_text(_TERM_IGNORING_MEMBER, encoding="utf-8")
    marker = tmp_path / "child.pid"
    leader = subprocess.Popen([sys.executable, str(script), str(marker)],
                              stdin=subprocess.DEVNULL, start_new_session=True)
    child = None
    try:
        assert _wait(lambda: marker.exists() and marker.read_text().strip(), 20)
        child = psutil.Process(int(marker.read_text()))
        time.sleep(0.3)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        leader.wait(timeout=10)
        assert _wait(lambda: not _running(child), 10), (
            f"the member that ignores SIGTERM survived; outcome {outcome!r}")
        assert outcome.startswith("stopped (process group"), outcome
    finally:
        if child is not None and _running(child):
            child.kill()
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=10)


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_windows_tree_stop_checks_the_tree_and_names_survivors(tmp_path, monkeypatch):
    wd = _load_wd()
    script = tmp_path / "leader.py"
    script.write_text(_JOB, encoding="utf-8")
    marker = tmp_path / "child.pid"

    def _start():
        proc = subprocess.Popen([sys.executable, str(script), str(marker)],
                                stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
        assert _wait(lambda: marker.exists() and marker.read_text().strip(), 20)
        kid = psutil.Process(int(marker.read_text()))
        marker.unlink()
        return proc, kid

    leader, child = _start()
    try:
        def _no_walker(*a, **k):
            raise AssertionError(f"the tree stop started a program: {a!r}")

        monkeypatch.setattr(wd.subprocess, "run", _no_walker)
        monkeypatch.setattr(wd.subprocess, "Popen", _no_walker)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        monkeypatch.undo()
        assert "checked gone" in outcome and outcome.startswith("stopped"), outcome
        assert "taskkill" not in outcome, outcome
        assert _wait(lambda: not _running(child), 10)
    finally:
        if _running(child):
            child.kill()
        if leader.poll() is None:
            leader.kill()

    leader, child = _start()
    try:
        monkeypatch.setattr(wd, "_win_end", lambda k32, pid, start, held=None: False)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        assert "still run" in outcome and not outcome.startswith("stopped"), outcome
    finally:
        if _running(child):
            child.kill()
        if leader.poll() is None:
            leader.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
@pytest.mark.parametrize("how", ["start differs from the live process",
                                 "started before the job"])
def test_a_reused_pid_in_the_process_table_is_never_killed(tmp_path, monkeypatch, how):
    """The table names an unrelated process as the job's child: once with a
    start the live process does not have (its pid was reused after the read),
    once with its real start, older than the job. Neither is provably younger
    than the job, so neither is ended."""
    wd = _load_wd()
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                                 stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    by_start = _real_start(wd, bystander.pid)
    time.sleep(0.1)
    leader = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    try:
        leader_start = _real_start(wd, leader.pid)
        fake_start = str(int(by_start) + 10**7) if how.startswith("start") else by_start
        real_table = wd._win_table

        def _table():
            rows = real_table()
            rows[bystander.pid] = (leader.pid, fake_start)
            return rows

        monkeypatch.setattr(wd, "_win_table", _table)
        assert bystander.pid not in wd._win_descendants(leader.pid, leader_start)
        outcome = wd.stop_job_tree(leader.pid, leader_start)
        assert outcome.startswith("stopped"), outcome
        time.sleep(0.3)
        assert bystander.poll() is None, f"a process the table misnamed was killed ({how})"
    finally:
        for p in (bystander, leader):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=10)


_SPAWNER_LEADER = """\
import pathlib, subprocess, sys, time
spawner = (
    "import pathlib, subprocess, sys, time\\n"
    "out = pathlib.Path(sys.argv[1])\\n"
    "while True:\\n"
    "    c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],"
    " creationflags=0x08000000)\\n"
    "    with open(out, 'a') as fh:\\n"
    "        fh.write(str(c.pid) + '\\\\n')\\n"
    "    time.sleep(0.05)\\n")
subprocess.Popen([sys.executable, "-c", spawner, sys.argv[1]], creationflags=0x08000000)
time.sleep(300)
"""


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_a_descendant_that_keeps_spawning_during_the_stop_is_ended_with_its_children(
        tmp_path):
    """A descendant starts a new child every 50 ms. Parents are ended before
    children and the tree is read until nothing new appears, so no child it
    started is left running."""
    wd = _load_wd()
    script = tmp_path / "leader.py"
    script.write_text(_SPAWNER_LEADER, encoding="utf-8")
    spawned = tmp_path / "spawned.txt"
    leader = subprocess.Popen([sys.executable, str(script), str(spawned)],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    try:
        assert _wait(lambda: spawned.exists() and len(spawned.read_text().split()) >= 4, 30)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        stopped_at = time.time()
        time.sleep(0.5)
        pids = [int(p) for p in spawned.read_text().split()]
        left = []
        for p in pids:
            try:
                proc = psutil.Process(p)
                if proc.create_time() <= stopped_at and _running(proc):
                    left.append(p)
            except psutil.Error:
                continue
        assert not left, f"children started during the stop survived: {left}; {outcome!r}"
        assert outcome.startswith("stopped"), outcome
    finally:
        for p in (spawned.read_text().split() if spawned.exists() else ()):
            try:
                proc = psutil.Process(int(p))
                if proc.create_time() <= time.time():
                    for kid in proc.children(recursive=True):
                        kid.kill()
                    proc.kill()
            except psutil.Error:
                pass
        if leader.poll() is None:
            leader.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_descendants_that_appear_after_a_read_are_found_by_the_next_one(
        tmp_path, monkeypatch):
    """The first read of the tree misses a grandchild of the job and its own
    child (as when it starts right after the read); its parent then ends with
    the job (the venv launcher takes its child with it). The stop reads again,
    walking from every process found so far, so the grandchild is found and
    ended too."""
    wd = _load_wd()
    script = tmp_path / "leader.py"
    script.write_text(_JOB, encoding="utf-8")
    marker = tmp_path / "child.pid"
    leader = subprocess.Popen([sys.executable, str(script), str(marker)],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    child = None
    try:
        assert _wait(lambda: marker.exists() and marker.read_text().strip(), 20)
        child = psutil.Process(int(marker.read_text()))
        late = {child.pid, *(p.pid for p in child.children(recursive=True))}
        real = wd._win_descendants
        calls = {"n": 0}

        def _late(pid, start, **kw):
            calls["n"] += 1
            found = real(pid, start, **kw)
            if calls["n"] == 1:
                found = {p: s for p, s in found.items() if p not in late}
            return found

        monkeypatch.setattr(wd, "_win_descendants", _late)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        assert _wait(lambda: not _running(child), 10), (
            f"a child the first reads missed was left running; {outcome!r}")
        assert outcome.startswith("stopped"), outcome
    finally:
        if child is not None and _running(child):
            child.kill()
        if leader.poll() is None:
            leader.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_a_failed_read_before_the_stop_is_tried_again(tmp_path, monkeypatch):
    """The first read before the job is ended fails; it is tried again before
    the job is ended, so its descendants are found and ended."""
    wd = _load_wd()
    script = tmp_path / "leader.py"
    script.write_text(_JOB, encoding="utf-8")
    marker = tmp_path / "child.pid"
    leader = subprocess.Popen([sys.executable, str(script), str(marker)],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    tree: list = []
    try:
        assert _wait(lambda: marker.exists() and marker.read_text().strip(), 20)
        tree = [psutil.Process(leader.pid), *psutil.Process(leader.pid).children(recursive=True)]
        child = psutil.Process(int(marker.read_text()))
        real = wd._win_descendants
        calls = {"n": 0}

        def _first_fails(pid, start, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("the running processes cannot be listed (test)")
            return real(pid, start, **kw)

        monkeypatch.setattr(wd, "_win_descendants", _first_fails)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        assert calls["n"] >= 2, "no read after the job was ended"
        assert _wait(lambda: not _running(child), 10), (
            f"a descendant kept running after a failed first read; {outcome!r}")
        assert outcome.startswith("stopped"), outcome
    finally:
        for p in tree:
            _end(p)


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_when_every_read_before_the_stop_fails_the_tree_is_read_after_it(
        tmp_path, monkeypatch):
    """Every read before the job is ended fails: the tree is still read after
    the job ended and what that read finds is ended, but the result does not
    claim a checked tree, because a child whose parent ended with the job can
    no longer be found."""
    wd = _load_wd()
    script = tmp_path / "leader.py"
    script.write_text(_JOB, encoding="utf-8")
    marker = tmp_path / "child.pid"
    leader = subprocess.Popen([sys.executable, str(script), str(marker)],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    tree: list = []
    try:
        assert _wait(lambda: marker.exists() and marker.read_text().strip(), 20)
        tree = [psutil.Process(leader.pid), *psutil.Process(leader.pid).children(recursive=True)]
        real = wd._win_descendants
        calls = {"n": 0, "after": 0}

        def _before_fails(pid, start, **kw):
            calls["n"] += 1
            if calls["n"] <= wd._PRESTOP_READ_TRIES:
                raise OSError("the running processes cannot be listed (test)")
            calls["after"] += 1
            return real(pid, start, **kw)

        monkeypatch.setattr(wd, "_win_descendants", _before_fails)
        outcome = wd.stop_job_tree(leader.pid, _real_start(wd, leader.pid))
        assert calls["after"] >= 1, "the tree was not read after the job ended"
        assert "every read before it failed" in outcome, outcome
        assert not outcome.startswith("stopped"), outcome
    finally:
        for p in tree:
            _end(p)


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_a_tree_still_growing_at_the_last_read_says_how_many_reads(monkeypatch):
    """Every read finds a new (already gone) process: the stop makes exactly
    _TREE_READS reads, ends what the last one found, and says the tree was
    still growing at the last of that many reads."""
    wd = _load_wd()
    monkeypatch.setattr(wd, "_TREE_READS", 3)
    leader = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    try:
        start = _real_start(wd, leader.pid)
        calls = {"n": 0}
        ended: list = []

        def _always_new(pid, s, **kw):
            calls["n"] += 1
            return {4_000_000 + calls["n"] * 4: "1"}

        real_end = wd._win_end

        def _end(k32, p, s, held=None):
            ended.append(p)
            return real_end(k32, p, s, held)

        monkeypatch.setattr(wd, "_win_descendants", _always_new)
        monkeypatch.setattr(wd, "_win_end", _end)
        outcome = wd.stop_job_tree(leader.pid, start)
        assert calls["n"] == 3, calls
        assert ended == [4_000_004, 4_000_008, 4_000_012], (
            f"what a read found was not ended: {ended}")
        assert "still growing at the last of 3 reads" in outcome, outcome
        assert not outcome.startswith("stopped"), outcome
    finally:
        if leader.poll() is None:
            leader.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows tree stop")
def test_a_tree_that_cannot_be_listed_is_reported_unchecked(monkeypatch):
    wd = _load_wd()
    leader = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                              stdin=subprocess.DEVNULL, creationflags=_NO_WINDOW)
    try:
        start = _real_start(wd, leader.pid)

        def _fail():
            raise OSError("the running processes cannot be listed (test)")

        monkeypatch.setattr(wd, "_win_table", _fail)
        outcome = wd.stop_job_tree(leader.pid, start)
        assert "not checked" in outcome and not outcome.startswith("stopped"), outcome
        assert leader.wait(timeout=10) is not None
    finally:
        if leader.poll() is None:
            leader.kill()


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows process table")
def test_watchdog_process_table_matches_procs(sleeper):
    wd = _load_wd()
    child = sleeper()
    start = _real_start(wd, child.pid)
    ours, theirs = wd._win_table(), procs._win_table()
    for pid in (os.getpid(), child.pid):
        assert ours[pid] == (theirs[pid][0], str(theirs[pid][1]))
    me = procs.current()
    own = wd._win_order(me.pid, me.start)
    assert own is not None, "the watchdog read no creation order for this process"
    assert own == procs._win_order(me.pid, int(me.start))
    child_order = wd._win_order(child.pid, start)
    assert child_order is not None and child_order > own
    assert child_order == procs._win_order(child.pid, int(start))
    assert wd._win_order(child.pid, str(int(start) + 1)) is None


# --------------------------------------------------------------------------- #
#  The watchdog's copies of localm's formats                                  #
# --------------------------------------------------------------------------- #

def test_watchdog_start_text_matches_procs(sleeper):
    wd = _load_wd()
    assert wd.process_start_text(procs.current().pid) == procs.current().start
    child = sleeper()
    row = None
    deadline = time.monotonic() + 10
    while (not row or row == procs._UNKNOWN) and time.monotonic() < deadline:
        row = procs._process(child.pid)
    assert wd.process_start_text(child.pid) == procs._text(row[1])


def test_watchdog_reads_the_record_procs_writes(tmp_path):
    wd = _load_wd()
    job = procs.start([sys.executable, "-c", "import time; time.sleep(60)"],
                      purpose="coder shell", stdin=subprocess.DEVNULL,
                      creationflags=_NO_WINDOW)
    try:
        me = procs.current()
        start = _real_start(wd, job.pid)
        assert _wait(lambda: (job.pid, start) in wd.read_job_records(
            PROCS_DIR, me.pid, me.start, here=HERE), 10)
        assert wd.read_job_records(PROCS_DIR, me.pid, me.start,
                                   here="0" * 16) == [], (
            "a record named for another machine or folder was read")
        assert wd.read_job_records(PROCS_DIR, me.pid, me.start) == []
    finally:
        job.kill()
        job.wait(timeout=10)


def test_portmux_reads_the_record_id_procs_names_its_files_with():
    assert HERE == procs._PLACE[1]


def test_stopping_path_matches_bugreport(tmp_path):
    from localm.bugreport import crash_guard
    wd = _load_wd()
    assert wd.stopping_path(tmp_path, "abc") == crash_guard._crash_stopping_path(tmp_path, "abc")


def test_the_watchdog_is_given_the_server_record(monkeypatch):
    from localm import portmux
    seen: dict = {}

    def _start(argv, purpose, **kw):
        seen["argv"] = argv
        return None

    monkeypatch.setattr(procs, "start", _start)
    monkeypatch.setattr(portmux, "_tell", lambda watchdog: None)
    monkeypatch.delenv("LOCALM_CRASH_WATCHDOG", raising=False)
    portmux._spawn_crash_recovery_watchdog(host="127.0.0.1", port=9, tls=False,
                                           instance_id="abc")
    argv = seen["argv"]
    assert argv[argv.index("--server-start") + 1] == procs.current().start
    assert argv[argv.index("--procs-here") + 1] == procs._PLACE[1]
    assert Path(argv[argv.index("--procs-dir") + 1]) == PROCS_DIR


# --------------------------------------------------------------------------- #
#  Every server start gets a watchdog                                         #
# --------------------------------------------------------------------------- #

_OWN_SERVE_ALLOWED = {
    "localm/portmux.py",
    # The update's short-lived probe of the new build's GUI (no coder, no home).
    "localm/cli/update_steps.py",
}


def test_every_server_localm_serves_goes_through_run_server():
    """portmux.run_server spawns the crash watchdog. A uvicorn server started
    anywhere else would run without one."""
    pattern = re.compile(r"uvicorn\.(Server|run)\(")
    found = set()
    for path in (REPO / "localm").rglob("*.py"):
        if pattern.search(path.read_text(encoding="utf-8", errors="replace")):
            found.add(path.relative_to(REPO).as_posix())
    assert found <= _OWN_SERVE_ALLOWED, (
        f"a server is served outside portmux.run_server: {sorted(found - _OWN_SERVE_ALLOWED)}")
    advertised = (REPO / "localm" / "inference" / "http_server.py").read_text(encoding="utf-8")
    assert "portmux.run_server(app" in advertised


def _closed_port() -> int:
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port
