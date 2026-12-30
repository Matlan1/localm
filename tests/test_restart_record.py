# SPDX-License-Identifier: AGPL-3.0-or-later
"""A restart that does not come up is started again, and a stop by a person stays a stop."""
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

import localm
from localm import bugreport, instances, procid, restart_record

ROOT = Path(__file__).resolve().parents[1]
GUI = ["python", "-m", "localm", "gui"]


def _load_wd():
    spec = importlib.util.spec_from_file_location("crash_recovery_watchdog",
                                                  ROOT / "scripts" / "crash_recovery_watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(restart_record.ENV, raising=False)
    monkeypatch.setattr(restart_record, "_own", None)
    monkeypatch.setattr(localm, "_restart_stops", {})
    yield
    restart_record.restore_signals()


@pytest.fixture()
def crash_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    return d


def _marker(crash_dir, iid="abc", **content):
    path = crash_dir / f"server-crash.{iid}.marker"
    path.write_text(json.dumps({"pid": 1234, "context": {}, "diagnostics": True, **content}), encoding="utf-8")
    return path


def _hand_over(crash_dir, iid="abc", watchdog_pid=None):
    return restart_record.hand_over(crash_dir, iid, port=8642, root_dir="/project",
                                    watchdog_pid=watchdog_pid, variables={"LOCALM_RESTART_IN_PROGRESS": "1"})


@pytest.fixture()
def sleeper():
    started = []

    def start(seconds=30):
        p = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])
        started.append(p)
        return p
    yield start
    for p in started:
        p.kill()
        p.wait()


# -- the record ----------------------------------------------------------------

def test_the_record_replaces_the_marker_and_keeps_what_it_held(crash_dir):
    marker = _marker(crash_dir)
    record = _hand_over(crash_dir)
    data = restart_record.read(record)
    assert not marker.exists()
    assert data["marker"]["pid"] == 1234 and data["diagnostics"] is True and data["successor"] is None
    assert data["variables"] == {"LOCALM_RESTART_IN_PROGRESS": "1"}


def test_an_instance_without_a_marker_gets_no_record(crash_dir):
    assert _hand_over(crash_dir) is None
    assert list(crash_dir.iterdir()) == []


def test_the_new_server_writes_itself_in_and_deletes_the_record_once_armed(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    restart_record.take_over(GUI)
    assert restart_record.read(record)["successor"]["pid"] == os.getpid()
    assert restart_record.pending()
    restart_record.done()
    assert not record.exists() and restart_record.ENV not in os.environ and not restart_record.pending()


def test_a_worker_of_the_new_server_takes_nothing_over(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    restart_record.take_over(["python", "-c", "x", "--multiprocessing-fork"])
    assert restart_record.read(record)["successor"] is None and not restart_record.pending()


def test_ctrl_c_before_the_server_is_armed_deletes_the_record_and_still_interrupts(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    before = signal.getsignal(signal.SIGINT)
    restart_record.take_over(["python", "-m", "localm", "serve"])
    with pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)
        time.sleep(1)
    assert not record.exists()
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM ends a Windows process outright")
def test_kill_before_the_server_is_armed_deletes_the_record_and_still_ends(crash_dir):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    # "gui" on the command line: the package heeds the stops as it is imported.
    code = ("import os, signal; import localm\n"
            "os.kill(os.getpid(), signal.SIGTERM)\n"
            "import time; time.sleep(10)\n")
    done = subprocess.run([sys.executable, "-c", code, "gui"],
                          env={**os.environ, restart_record.ENV: str(record)}, cwd=ROOT, timeout=60)
    assert done.returncode == -signal.SIGTERM and not record.exists()


def test_a_clean_stop_deletes_the_record(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setattr(bugreport, "_crash_dir", lambda home=None: crash_dir)
    bugreport.clear_crash_marker(instance_id="abc")
    assert not record.exists()


def test_a_stop_of_the_new_process_also_cancels_the_record_of_the_old_instance(crash_dir):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    data = restart_record.read(record)
    data["successor"] = {"pid": 4321, "identity": None}
    restart_record.write(record, data)
    restart_record.cancel(crash_dir, ["the-new-id"], [4321])
    assert not record.exists()


def test_only_a_record_nothing_acts_on_is_left_over(crash_dir, sleeper):
    live, gone = sleeper(), sleeper(0)
    gone.wait(timeout=60)                                # its pid is that of no running process
    for iid, watchdog, age in (("fresh", None, 0), ("watched", live.pid, 1000), ("dead", None, 1000)):
        _marker(crash_dir, iid, pid=gone.pid)
        record = _hand_over(crash_dir, iid, watchdog_pid=watchdog)
        data = restart_record.read(record)
        data["at"] -= age
        restart_record.write(record, data)
    assert [data["instance_id"] for _r, data in restart_record.leftovers(crash_dir)] == ["dead"]
    for record, data in restart_record.leftovers(crash_dir):
        restart_record.to_marker(crash_dir, record, data)
    assert (crash_dir / "server-crash.dead.marker").is_file()
    assert not restart_record.path(crash_dir, "dead").exists()


def test_the_watcher_reads_the_same_file(crash_dir):
    assert _load_wd().record_path(crash_dir, "abc") == restart_record.path(crash_dir, "abc")


# -- the watcher, against real processes ----------------------------------------

#: The server: arms a marker, hands it over and re-execs itself into *then*.
_SERVER = """
import json, os, sys, time
sys.path.insert(0, {root!r})
from localm import restart_record
crash_dir, then = sys.argv[1], sys.argv[2]
with open(os.path.join(crash_dir, "server-crash.abc.marker"), "w") as f:
    json.dump({{"pid": os.getpid(), "context": {{}}, "diagnostics": True}}, f)
time.sleep(1.5)
record = restart_record.hand_over(crash_dir, "abc", port=1, root_dir="", watchdog_pid=None, variables={{}})
os.environ[restart_record.ENV] = str(record)
os.environ["THEN"] = then
sys.stdout.flush()
# Windows' execv splits an argument at its spaces, so the code travels in a variable.
os.execv(sys.executable, [sys.executable, "-c", "exec(__import__('os').environ['THEN'])"])
"""

_ARMS = "import os, time; time.sleep({after}); os.unlink(os.environ['LOCALM_RESTART_RECORD'])"
_DIES = "import sys; sys.exit(3)"


def _watch(tmp_path, crash_dir, then, relaunched, history=()):
    """Run the watcher over a server that re-execs into *then*; a relaunch runs
    *relaunched* and is counted. Returns ``(status, relaunches)``."""
    wd = _load_wd()
    count = tmp_path / "relaunches"
    argv = [sys.executable, "-c",
            f"open({str(count)!r}, 'a').write('x'); {relaunched}"]
    server = subprocess.Popen([sys.executable, "-c", _SERVER.format(root=str(ROOT)), str(crash_dir), then])
    status = {}

    def run():
        status["value"] = wd.run(pid=own, host="127.0.0.1", port=1, scheme="http", instance_id="abc",
                                 crash_dir=crash_dir, relaunch_argv=argv, restart_history=list(history),
                                 poll_interval=0.5, grace_s=1.0, request_timeout=0.5, log_path=tmp_path / "wd.log")
    watcher = threading.Thread(target=run, daemon=True)
    try:
        # As in the server, where the watcher starts once the marker is there.
        end = time.monotonic() + 30
        while not (crash_dir / "server-crash.abc.marker").exists() and time.monotonic() < end:
            time.sleep(0.02)
        # The server's own pid, as it hands it to its watcher: on Windows a venv's
        # python.exe is a launcher with another pid.
        own = json.loads((crash_dir / "server-crash.abc.marker").read_text(encoding="utf-8"))["pid"]
        watcher.start()
        server.wait(timeout=60)
        watcher.join(timeout=90)
        assert not watcher.is_alive(), (tmp_path / "wd.log").read_text(encoding="utf-8")
        said = (tmp_path / "wd.log").read_text(encoding="utf-8")
        assert "is restarting" in said, said
    finally:
        server.kill()
    return status["value"], len(count.read_text()) if count.exists() else 0


def test_a_new_process_that_dies_is_started_again(tmp_path, crash_dir):
    status, relaunches = _watch(tmp_path, crash_dir, _DIES, _ARMS.format(after=1))
    assert status == 0 and relaunches == 1
    assert not restart_record.path(crash_dir, "abc").exists()


def test_a_slow_new_process_is_waited_for_and_nothing_else_is_started(tmp_path, crash_dir):
    status, relaunches = _watch(tmp_path, crash_dir, _ARMS.format(after=8), _DIES)
    assert status == 0 and relaunches == 0


def test_a_new_process_that_a_person_stops_is_not_started_again(tmp_path, crash_dir):
    # A stop deletes the record and ends the process.
    stops = _ARMS.format(after=1) + "; import sys; sys.exit(130)"
    status, relaunches = _watch(tmp_path, crash_dir, stops, _DIES)
    assert status == 0 and relaunches == 0


def test_a_start_that_always_dies_ends_at_the_limit_as_a_crash(tmp_path, crash_dir):
    wd = _load_wd()
    status, relaunches = _watch(tmp_path, crash_dir, _DIES, _DIES)
    assert status == wd.EXIT_STORM_CAPPED and relaunches == wd._STORM_LIMIT
    assert (crash_dir / "server-crash.abc.marker").is_file()
    assert not restart_record.path(crash_dir, "abc").exists()


def test_a_server_that_came_from_a_restart_is_started_again_when_it_dies_at_once(tmp_path, crash_dir):
    wd = _load_wd()
    started = []
    wd.relaunch = lambda argv, **kw: started.append(argv) or 1
    for restarted, expected in ((False, wd.EXIT_DIED_ON_STARTUP), (True, 0)):
        _marker(crash_dir)
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        status = wd.run(pid=p.pid, host="127.0.0.1", port=1, scheme="http", instance_id="abc",
                        crash_dir=crash_dir, relaunch_argv=["x"], restart_history=[], poll_interval=0.2,
                        grace_s=0.2, request_timeout=0.2, log_path=None, restarted=restarted)
        assert status == expected
    assert len(started) == 1


# -- localm stop ----------------------------------------------------------------

def test_localm_stop_ends_a_restart_that_is_still_starting(tmp_path, monkeypatch, sleeper):
    from localm.cli import main
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    crash_dir = bugreport._crash_dir(home=home)
    crash_dir.mkdir(parents=True, exist_ok=True)
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    waiting = sleeper()
    data = restart_record.read(record)
    data["successor"] = {"pid": waiting.pid, "identity": procid.process_start_identity(waiting.pid)}
    restart_record.write(record, data)
    monkeypatch.setattr("localm.config.home_dir", lambda: home)

    result = CliRunner().invoke(main, ["stop", "--all"])

    assert result.exit_code == 0, result.output
    assert "still starting" in result.output
    assert not record.exists()
    waiting.wait(timeout=20)
    assert not instances.pid_alive(waiting.pid)


# -- the server side ------------------------------------------------------------

@pytest.fixture()
def server(tmp_path, monkeypatch, crash_dir):
    from localm.inference import http_server as hs
    monkeypatch.setattr(bugreport, "_crash_dir", lambda home=None: crash_dir)
    monkeypatch.setattr(hs, "_restart_env_before", {})
    monkeypatch.setattr(instances, "unregister_own", lambda iid: None)
    monkeypatch.setattr(instances, "restore_own", lambda removed: None)
    return hs


def test_the_record_is_written_for_the_re_exec_and_dropped_when_a_stop_ends_it(server, crash_dir, monkeypatch):
    seen = {}

    def execv(exe, argv):
        record = Path(os.environ[restart_record.ENV])
        seen["record"] = restart_record.read(record)
        seen["marker"] = (crash_dir / "server-crash.abc.marker").exists()
        raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", execv)
    from localm import portmux
    monkeypatch.setattr(portmux, "stop_asked", lambda: bool(seen))
    _marker(crash_dir)
    server._set_restart_env()
    server._execv_restart(8642, "abc", watched=True)
    assert seen["marker"] is False
    assert seen["record"]["variables"]["LOCALM_RESTART_IN_PROGRESS"]
    assert not restart_record.path(crash_dir, "abc").exists()
    assert restart_record.ENV not in os.environ


@pytest.mark.parametrize("update, installed, watched", [
    (None, "same", True), (None, "other", False), (object(), "same", False)])
def test_only_a_plain_restart_of_the_same_version_is_watched(server, monkeypatch, update, installed, watched):
    from localm import _version, updater
    calls = {}
    monkeypatch.setattr(_version, "read_version",
                        lambda *a, **kw: _version.AT_START if installed == "same" else "9.9.9")
    monkeypatch.setattr(updater, "newer_version_installed", lambda: True)
    monkeypatch.setattr(server, "_hand_off_update", lambda *a: None)
    monkeypatch.setattr(server, "_set_restart_env", lambda: None)
    monkeypatch.setattr(server, "_execv_restart", lambda *a, **kw: calls.update(kw))
    monkeypatch.setattr(bugreport, "disarm_crash_guard", lambda **kw: calls.setdefault("disarmed", True))
    server._do_restart(port=8642, instance_id="abc", update=update)
    assert calls["watched"] is watched
    assert calls.get("disarmed", False) is (not watched)


def test_a_new_process_whose_record_a_stop_deleted_does_not_start(crash_dir, monkeypatch):
    monkeypatch.setenv(restart_record.ENV, str(restart_record.path(crash_dir, "abc")))
    with pytest.raises(SystemExit) as ended:
        restart_record.take_over(GUI)
    assert ended.value.code == 0 and restart_record.ENV not in os.environ
    assert list(crash_dir.iterdir()) == []


@pytest.mark.parametrize("successor", [None, {"pid": "own", "identity": None}])
def test_localm_stop_removes_a_record_without_ending_a_pid_it_cannot_confirm(
        tmp_path, monkeypatch, sleeper, successor):
    from localm.cli import main
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr("localm.config.home_dir", lambda: home)
    crash_dir = bugreport._crash_dir(home=home)
    crash_dir.mkdir(parents=True, exist_ok=True)
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    other = sleeper()
    data = restart_record.read(record)
    data["successor"] = successor and {**successor, "pid": other.pid}
    restart_record.write(record, data)

    result = CliRunner().invoke(main, ["stop", "--all"])

    # A live pid that cannot be told apart from another process is not ended, and said.
    assert result.exit_code == (1 if successor else 0), result.output
    assert ("cannot be identified" in result.output) is bool(successor)
    assert not record.exists() and other.poll() is None


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no signal mask")
@pytest.mark.parametrize("command", ["gui", "doctor"])
def test_every_process_of_a_restart_lets_the_held_back_signals_through(crash_dir, command):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    code = ("import signal; signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGTERM])\n"
            "from localm import restart_record as r\n"
            f"r.take_over(['python', '-m', 'localm', {command!r}])\n"
            "print(signal.SIGTERM in signal.pthread_sigmask(signal.SIG_BLOCK, []))\n")
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, restart_record.ENV: str(record)},
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip() == "False", done.stderr


def test_the_signals_are_handed_back_on_the_main_thread_only(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    before = signal.getsignal(signal.SIGTERM)
    restart_record.take_over(GUI)
    worker = threading.Thread(target=restart_record.restore_signals)
    worker.start()
    worker.join()
    assert signal.getsignal(signal.SIGTERM) is not before
    restart_record.restore_signals()
    assert signal.getsignal(signal.SIGTERM) is before


def test_routing_the_stop_signals_takes_them_back_from_the_record(crash_dir, monkeypatch):
    from localm import portmux
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    restart_record.take_over(GUI)
    with portmux.route_stop_signals() as routed:
        assert signal.SIGTERM in routed
    assert record.exists()


@pytest.mark.parametrize("stop", ["ending", "guard cleared"])
def test_a_stop_during_the_teardown_ends_the_restart(server, monkeypatch, stop):
    from localm.vram import PROCESS_ENDING
    armed = ["abc"]
    monkeypatch.setattr(bugreport, "armed_instance_id", lambda: armed[0])

    def stopped(*a, **kw):
        if stop == "ending":
            PROCESS_ENDING.set()
        else:
            armed[0] = None
    monkeypatch.setattr(server, "_cancel_generations_for_exit", stopped)
    monkeypatch.setattr(server, "_set_restart_env", lambda: None)
    monkeypatch.setattr(server, "_finish_pending_runtime_update", lambda *a, **kw: None)
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("restarted after a stop"))
    try:
        server._do_restart(port=8642, instance_id="abc")
    finally:
        PROCESS_ENDING.clear()


def test_a_server_started_by_hand_meanwhile_is_left_alone(tmp_path, crash_dir, monkeypatch):
    wd = _load_wd()
    _marker(crash_dir)
    _hand_over(crash_dir)
    monkeypatch.setattr(wd, "probe_whoami", lambda *a: {"instance_id": "someone-else"})
    monkeypatch.setattr(wd, "relaunch", lambda *a, **kw: pytest.fail("started a second server"))
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    status = wd.run(pid=p.pid, host="127.0.0.1", port=1, scheme="http", instance_id="abc",
                    crash_dir=crash_dir, relaunch_argv=["x"], restart_history=[], poll_interval=0.2,
                    grace_s=0.2, request_timeout=0.2, log_path=None)
    assert status == 0 and not restart_record.path(crash_dir, "abc").exists()


def test_cancel_returns_what_the_record_held_when_it_was_deleted(crash_dir):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    data = restart_record.read(record)
    data["successor"] = {"pid": 77, "identity": None}
    restart_record.write(record, data)
    assert [d["successor"]["pid"] for d in restart_record.cancel(crash_dir, ["abc"])] == [77]
    assert list(crash_dir.iterdir()) == []


def test_localm_stop_also_ends_what_a_waiting_start_runs(tmp_path, monkeypatch):
    """A start that repairs itself waits for a child that retries while there is no
    connection."""
    import psutil

    from localm.cli import main
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr("localm.config.home_dir", lambda: home)
    crash_dir = bugreport._crash_dir(home=home)
    crash_dir.mkdir(parents=True, exist_ok=True)
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    code = ("import subprocess, sys\n"
            "subprocess.call([sys.executable, '-c', 'import time; time.sleep(60)'])\n")
    start = subprocess.Popen([sys.executable, "-c", code])
    try:
        end, below = time.monotonic() + 30, []
        while not below and time.monotonic() < end:
            time.sleep(0.2)
            below = psutil.Process(start.pid).children(recursive=True)
        time.sleep(1)
        below = psutil.Process(start.pid).children(recursive=True)
        data = restart_record.read(record)
        data["successor"] = {"pid": start.pid, "identity": procid.process_start_identity(start.pid)}
        restart_record.write(record, data)

        result = CliRunner().invoke(main, ["stop", "--all"])

        assert result.exit_code == 0, result.output
        _gone, alive = psutil.wait_procs(below, timeout=20)
        assert below and not alive
    finally:
        start.kill()
        start.wait()


def test_a_stop_after_the_record_was_written_stops_the_re_exec(server, crash_dir, monkeypatch):
    from localm import portmux
    _marker(crash_dir)
    monkeypatch.setattr(server, "_set_restart_env", lambda: None)
    # Asked while the record is being written, as a stop from another thread is.
    monkeypatch.setattr(portmux, "stop_asked",
                        lambda: not (crash_dir / "server-crash.abc.marker").exists())
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("restarted after a stop"))
    server._execv_restart(8642, "abc", watched=True)
    assert not restart_record.path(crash_dir, "abc").exists()
    assert restart_record.ENV not in os.environ


def test_a_stop_in_the_old_server_leaves_the_variable_for_the_next_process(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    monkeypatch.setattr(bugreport, "_crash_dir", lambda home=None: crash_dir)
    bugreport.clear_crash_marker(instance_id="abc")
    assert not record.exists() and os.environ[restart_record.ENV] == str(record)


@pytest.mark.skipif(sys.platform == "win32", reason="an open file cannot be renamed there")
def test_a_stop_that_takes_the_record_while_it_is_written_ends_the_new_server(crash_dir, monkeypatch):
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    dumps = json.dumps

    def stop_then_dump(data, **kw):
        restart_record.cancel(crash_dir, ["abc"])
        return dumps(data, **kw)
    monkeypatch.setattr(restart_record.json, "dumps", stop_then_dump)
    with pytest.raises(SystemExit) as ended:
        restart_record.take_over(GUI)
    assert ended.value.code == 0


def test_a_second_restart_returns_while_one_runs(server, monkeypatch):
    seen = []

    def once(**kw):
        seen.append(server._do_restart(port=8642, instance_id="abc"))
    monkeypatch.setattr(server, "_restart_once", once)
    assert server._do_restart(port=8642, instance_id="abc") is True
    assert seen == [False]


def test_a_shutdown_asked_of_the_served_server_is_remembered(monkeypatch):
    from localm import portmux
    monkeypatch.setattr(portmux, "_active_runs", 1)
    monkeypatch.setattr(portmux, "_stop_requested", False)
    monkeypatch.setattr(portmux, "_stopping", False)
    monkeypatch.setattr(portmux, "_stop_noted", False)
    assert not portmux.stop_asked()
    portmux.note_stop()
    assert portmux.stop_asked()


def test_a_routed_stop_of_a_server_still_starting_ends_the_restart(crash_dir, monkeypatch):
    from localm import portmux
    _marker(crash_dir)
    record = _hand_over(crash_dir)
    monkeypatch.setenv(restart_record.ENV, str(record))
    restart_record.take_over(GUI)
    portmux.request_stop()
    assert not record.exists()


def test_a_record_whose_server_still_waits_is_not_left_over(crash_dir, monkeypatch):
    monkeypatch.delenv(restart_record.ENV, raising=False)
    monkeypatch.setattr(restart_record, "_own", None)
    _marker(crash_dir, pid=os.getpid())
    record = _hand_over(crash_dir)
    data = restart_record.read(record)
    restart_record.write(record, {**data, "at": time.time() - 600})

    assert restart_record.leftovers(crash_dir) == []


@pytest.mark.skipif(sys.platform != "win32", reason="console stop codes are Windows'")
def test_a_waiting_server_closed_from_its_console_counts_as_stopped():
    code = ("import ctypes, sys; sys.stdin.readline(); "
            "ctypes.windll.kernel32.ExitProcess(0xC000013A)")
    server = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    successor = _load_wd()._Successor(server.pid, None, time.time())
    try:
        assert not successor.stopped_by_a_person()
        server.communicate(b"\n", timeout=60)
        assert successor.stopped_by_a_person()
    finally:
        successor.close()
        server.kill()


def test_the_instance_registry_leaves_a_record_alone(tmp_path):
    crash_dir = instances.run_dir(tmp_path)
    crash_dir.mkdir(parents=True, exist_ok=True)
    _marker(crash_dir)
    record = _hand_over(crash_dir)

    instances.reap_stale(tmp_path)

    assert restart_record.read(record) is not None
    assert instances.list_entries(tmp_path) == []
