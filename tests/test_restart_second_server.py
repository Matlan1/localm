# SPDX-License-Identifier: AGPL-3.0-or-later
"""With two servers for one folder (the second started with ``--new``), a restart or a
crash relaunch of the first brings it back on its own port beside the second."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from localm import instances

REPO = Path(__file__).resolve().parents[1]
_NO_WINDOW = {"creationflags": 0x08000000} if sys.platform == "win32" else {}
_KEY = "second-server-test-key"


def _load_wd():
    spec = importlib.util.spec_from_file_location(
        "crash_recovery_watchdog", REPO / "scripts" / "crash_recovery_watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: Ports given out in this test process.
_given = itertools.count()


def _free_port() -> int:
    """A port that can be bound now, below the range the system hands out by itself,
    out of a block of its own for each test worker."""
    worker = int(os.environ.get("PYTEST_XDIST_WORKER", "gw0").removeprefix("gw"))
    for _ in range(500):
        port = 20000 + worker % 24 * 500 + next(_given) % 500
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port
    pytest.fail("no free port for a test server")


class _Servers:
    """Real ``localm gui`` servers of one throwaway home and one working folder."""

    def __init__(self, folder: Path) -> None:
        self.wd = _load_wd()
        self.home, self.work, self.folder = folder / "home", folder / "work", folder
        self.home.mkdir()
        self.work.mkdir()
        (self.home / "config.json").write_text(json.dumps(
            {"mode": "full", "keep_diagnostics": True, "update_url": "",
             "bugreport_upload_url": ""}), encoding="utf-8")
        self.env = dict(os.environ, LOCALM_HOME=str(self.home), LOCALM_API_KEY=_KEY)
        self.env.pop("LOCALM_CRASH_WATCHDOG", None)
        self.ports: list = []
        self.started: list = []

    def who(self, port: int):
        answer = self.wd.probe_whoami("127.0.0.1", port, "http", 2.0)
        return answer and answer.get("instance_id")

    def serves(self, port: int) -> bool:
        """Whether a server of this home answers on *port*."""
        answering = self.who(port)
        return bool(answering) and any(
            entry.get("instance_id") == answering for entry in instances.list_entries(self.home))

    def wait(self, found, seconds: float, what: str):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            value = found()
            if value:
                return value
            time.sleep(0.1)
        logs = "\n".join(p.read_text(errors="replace")[-2000:]
                         for p in sorted(self.folder.glob("console-*.log")))
        pytest.fail(f"{what}\n{logs}")

    def start(self, *extra: str, launch: tuple = ("-m", "localm")) -> int:
        port = _free_port()
        console = self.folder / f"console-{len(self.started)}.log"
        with open(console, "w") as out:
            self.started.append(subprocess.Popen(
                [sys.executable, "-P", *launch, "gui", "--no-model", "--no-browser",
                 "--debug", "--port", str(port), *extra], env=self.env, cwd=str(self.work),
                stdout=out, stderr=out, stdin=subprocess.DEVNULL, **_NO_WINDOW))
        self.ports.append(port)
        self.wait(lambda: self.serves(port), 120, f"the server on port {port} did not start")
        return port

    def post(self, port: int, route: str) -> None:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{route}", data=b"", method="POST",
            headers={"Authorization": "Bearer " + _KEY})
        try:
            urllib.request.urlopen(request, timeout=30).close()
        except OSError:
            # What the servers said, and which of them have ended.
            print("exit codes:", [server.poll() for server in self.started])
            for log in sorted(self.folder.glob("console-*.log")):
                print(f"--- {log.name}\n{log.read_text(errors='replace')[-4000:]}")
            raise

    def pid_on(self, port: int) -> int:
        for marker in (self.home / "run").glob("server-crash.*.marker"):
            data = json.loads(marker.read_text(encoding="utf-8"))
            if data["context"]["port"] == port and self.wd.pid_alive(data["pid"]):
                return data["pid"]
        pytest.fail(f"no running server is recorded for port {port}")

    def stop(self) -> None:
        """End every server of the home, one a pending relaunch would start included, and
        fail when a port still answers."""
        pids = []
        for marker in (self.home / "run").glob("server-crash.*.marker"):
            pids.append(self.wd.read_marker_pid(marker))
            # Without its marker the watchdog starts nothing.
            marker.unlink(missing_ok=True)
        for port in self.ports:
            if self.who(port):
                try:
                    self.post(port, "/v1/server/shutdown")
                except OSError as e:
                    print(f"shutdown of port {port} failed: {e}")
        end = time.monotonic() + 30
        while any(self.who(p) for p in self.ports) and time.monotonic() < end:
            time.sleep(0.2)
        for pid in pids:
            if pid and self.wd.pid_alive(pid):
                os.kill(pid, signal.SIGTERM)
        for proc in self.started:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=60)
        end = time.monotonic() + 30
        while any(self.who(p) for p in self.ports) and time.monotonic() < end:
            time.sleep(0.2)
        assert [p for p in self.ports if self.who(p)] == [], "a test server is still running"


@pytest.fixture
def servers(tmp_path):
    made = _Servers(tmp_path)
    yield made
    made.stop()


def test_the_first_of_two_servers_comes_back_from_a_restart(servers):
    first = servers.start()
    second = servers.start("--new")
    before = servers.who(first), servers.who(second)
    servers.post(first, "/v1/server/restart")
    servers.wait(lambda: servers.who(first) not in (None, before[0]), 120,
                 "the restarted server did not come back")
    assert servers.who(second) == before[1]


def test_the_first_of_two_servers_comes_back_from_a_crash(servers):
    first = servers.start()
    second = servers.start("--new")
    before = servers.who(first), servers.who(second)
    time.sleep(servers.wd._MIN_UPTIME_TO_RELAUNCH_S + 3)
    os.kill(servers.pid_on(first), signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)
    servers.wait(lambda: servers.who(first) not in (None, before[0]), 150,
                 "the crashed server was not started again")
    assert servers.who(second) == before[1]


@pytest.mark.parametrize("restarting", [True, False])
def test_a_restarted_server_does_not_look_for_a_server_to_attach_to(monkeypatch, restarting):
    from localm.plugins.gui import cli as gui_cli

    looked = []
    monkeypatch.setattr(instances, "find_attachable", lambda *a, **k: looked.append(True))
    if restarting:
        monkeypatch.setenv("LOCALM_RESTART_IN_PROGRESS", "1")
    else:
        monkeypatch.delenv("LOCALM_RESTART_IN_PROGRESS", raising=False)
    assert gui_cli._attach_to_running(
        None, model=None, project=None, force_new=False, isolated=False, api_mode=False,
        no_browser=True) is False
    assert looked == ([] if restarting else [True])


