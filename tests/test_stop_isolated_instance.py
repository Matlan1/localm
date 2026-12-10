# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm stop <id>` stops a server started with `--isolated`.

An isolated server writes no registry entry, only a hold marker, so `ps`,
`stop` with no argument and `stop --all` never see it; an id (or prefix)
still finds it and stops it the way it stops any other instance. Real
`localm serve --isolated` processes in a throwaway LOCALM_HOME.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from localm import config, instances
from localm.cli import main

REPO = Path(__file__).resolve().parent.parent
_NO_CONSOLE = ({"creationflags": subprocess.CREATE_NO_WINDOW}
               if sys.platform == "win32" else {})


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _env(home: Path) -> dict:
    env = dict(os.environ)
    env["LOCALM_HOME"] = str(home)
    env["LOCALM_CRASH_WATCHDOG"] = "off"
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"]
                                     if env.get("PYTHONPATH") else "")
    return env


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), 0.5):
            return True
    except OSError:
        return False


class _Server:
    def __init__(self, home: Path, log: Path):
        self.home = home
        self.port = _free_port()
        self.log = log
        self._fh = open(log, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "localm", "serve", "--no-model", "--isolated",
             "--port", str(self.port)],
            env=_env(home), cwd=str(REPO), stdout=self._fh,
            stderr=subprocess.STDOUT, **_NO_CONSOLE)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError(f"server exited early: {self.output()}")
            if list((home / "run").glob("*.hold")) and _port_open(self.port):
                break
            time.sleep(0.2)
        else:
            raise AssertionError(f"server never came up: {self.output()}")
        self.marker = next((home / "run").glob("*.hold"))
        self.instance_id = json.loads(
            self.marker.read_text(encoding="utf-8"))["instance_id"]

    def output(self) -> str:
        self._fh.flush()
        return self.log.read_text(encoding="utf-8", errors="replace")

    def stop_cli(self, *args: str, timeout: float = 90):
        return subprocess.run(
            [sys.executable, "-m", "localm", "stop", *args],
            env=_env(self.home), cwd=str(REPO), capture_output=True, text=True,
            timeout=timeout, **_NO_CONSOLE)

    def wait_exit(self, timeout: float = 30) -> bool:
        try:
            self.proc.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=30)
        self._fh.close()


@pytest.fixture
def server(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(
        json.dumps({"update_url": "", "bugreport_upload_url": ""}), encoding="utf-8")
    s = _Server(home, tmp_path / "server.log")
    try:
        yield s
    finally:
        s.close()


def test_the_isolated_server_prints_the_id_that_stops_it(server):
    out = server.output()
    assert f"localm stop {server.instance_id[:8]}" in out, out


def test_stop_by_id_stops_the_server_and_frees_the_port(server):
    res = server.stop_cli(server.instance_id[:8])
    assert res.returncode == 0, res.stdout + res.stderr
    assert "stopped" in res.stdout
    assert server.wait_exit(), "the server process was still running"
    assert not _port_open(server.port)
    assert not server.marker.exists()


def test_stop_by_the_full_id_works_too(server):
    res = server.stop_cli(server.instance_id)
    assert res.returncode == 0, res.stdout + res.stderr
    assert server.wait_exit()


def test_stop_with_no_argument_and_all_leave_an_isolated_server_running(server):
    for args in ([], ["--all"]):
        server.stop_cli(*args)
        assert server.proc.poll() is None, f"`stop {' '.join(args)}` stopped it"
        assert _port_open(server.port)
        assert server.marker.exists()


def test_an_id_matching_a_registry_entry_and_a_marker_stops_neither(server):
    twin = server.instance_id[:8] + "0" * (len(server.instance_id) - 8)
    path = instances.register_instance(
        server.home, instance_id=twin, port=_free_port(), host="127.0.0.1",
        root_dir=str(server.home), mode="api", token="t")
    entry = json.loads(Path(path).read_text(encoding="utf-8"))
    entry["pid"] = server.proc.pid
    Path(path).write_text(json.dumps(entry), encoding="utf-8")
    res = server.stop_cli(server.instance_id[:8])
    assert res.returncode == 1, res.stdout + res.stderr
    assert "matches 2 instances" in res.stdout
    assert server.proc.poll() is None
    assert _port_open(server.port)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "home_dir", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def child():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                            **_NO_CONSOLE)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def _marker(home, iid, pid, *, identity="match"):
    entry = {"instance_id": iid, "pid": pid, "port": _free_port(),
             "host": "127.0.0.1", "scheme": "http", "token": "t",
             "pid_space": instances.pid_space_id()}
    real = instances.process_start_identity(pid)
    assert real is not None
    if identity == "match":
        entry["start_identity"] = real
    else:
        entry["start_identity"] = (
            {"boot": real["boot"], "ticks": real["ticks"] - 1} if "ticks" in real
            else {"created": real["created"] - 100.0})
    path = instances.hold_marker_path(home, iid)
    path.parent.mkdir(parents=True, exist_ok=True)
    instances._write_entry(path, entry)
    return path


def test_a_marker_whose_process_is_gone_matches_nothing_and_is_removed(home):
    done = subprocess.Popen([sys.executable, "-c", "pass"], **_NO_CONSOLE)
    done.wait(timeout=30)
    path = _marker(home, "gone0000deadbeef", os.getpid())
    data = json.loads(path.read_text(encoding="utf-8"))
    data["pid"] = done.pid
    path.write_text(json.dumps(data), encoding="utf-8")
    res = CliRunner().invoke(main, ["stop", "gone0000"])
    assert res.exit_code == 1
    assert "No running instance matches" in res.output
    assert not path.exists()


def test_a_marker_whose_pid_is_another_program_is_not_killed(home, child):
    path = _marker(home, "reuse000deadbeef", child.pid, identity="other")
    res = CliRunner().invoke(main, ["stop", "reuse000", "--timeout", "2"])
    assert res.exit_code == 0, res.output
    assert "stale" in res.output
    assert child.poll() is None, "stop ended a process that is not the server"
    assert not path.exists()


def test_a_marker_server_that_does_not_answer_is_ended_by_pid(home, child):
    path = _marker(home, "silent00deadbeef", child.pid)
    res = CliRunner().invoke(main, ["stop", "silent00", "--timeout", "5"])
    assert res.exit_code == 0, res.output
    assert "stopped" in res.output
    child.wait(timeout=20)
    assert not path.exists()
