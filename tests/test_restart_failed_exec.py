# SPDX-License-Identifier: AGPL-3.0-or-later
"""A server that goes on after its re-exec failed records its session again and has its
crash guard and crash watchdog again."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import urllib.request

import pytest

from localm import audit, portmux
from localm.inference import http_server
from localm.vram import PROCESS_ENDING
from tests.test_restart_second_server import _KEY, _Servers

#: Starts the CLI in a process whose os.execv raises.
_REFUSED_EXEC = """
import os
def refused(*args):
    raise OSError("exec refused for this test")
os.execv = refused
from localm.cli import console_main
console_main()
"""


@pytest.fixture
def servers(tmp_path):
    made = _Servers(tmp_path)
    made.env.pop("LOCALM_MODE", None)
    yield made
    made.stop()


def _mode(port: int) -> str:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/config",
                                     headers={"Authorization": "Bearer " + _KEY})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return json.loads(answer.read())["effective_mode"]


def _markers(servers) -> list:
    return list((servers.home / "run").glob("server-crash.*.marker"))


def _audit_records(servers) -> list:
    return [json.loads(line)["data"].get("msg")
            for f in (servers.home / "sessions").glob("*_server.jsonl")
            for line in f.read_text(encoding="utf-8").split("\n")[:-1]]


def test_a_server_whose_restart_failed_records_and_is_guarded_again(servers):
    port = servers.start(launch=("-c", _REFUSED_EXEC))
    instance = servers.who(port)
    assert _mode(port) == "full" and len(_markers(servers)) == 1
    time.sleep(servers.wd._MIN_UPTIME_TO_RELAUNCH_S + 3)

    servers.post(port, "/v1/server/restart")
    servers.wait(lambda: "session resumed" in _audit_records(servers), 90,
                 "the session log was not opened again")
    servers.wait(lambda: _markers(servers), 30, "the crash guard was not armed again")

    assert servers.who(port) == instance
    assert _mode(port) == "full"
    assert _audit_records(servers) == ["session started", "session ended", "session resumed"]

    os.kill(servers.pid_on(port), signal.SIGTERM if sys.platform == "win32" else signal.SIGKILL)
    servers.wait(lambda: servers.who(port) not in (None, instance), 150,
                 "the crashed server was not started again")
    time.sleep(servers.wd.DEFAULT_POLL_INTERVAL_S + 2)
    log = (servers.home / "logs" / "crash-watchdog.log").read_text(errors="replace")
    assert log.count("relaunched (pid") == 1


class _Watchdog:
    def __init__(self, calls: list, running: bool) -> None:
        self.calls, self.running = calls, running

    def poll(self):
        return None if self.running else 0

    def terminate(self) -> None:
        self.calls.append("end")
        self.running = False

    def wait(self, timeout=None) -> int:
        self.calls.append("waited")
        return 0


@pytest.mark.parametrize("running, expected", [
    (True, ["end", "waited", ("arm", ("args",), True)]), (False, [("arm", ("args",), True)]),
], ids=["watchdog still running", "watchdog gone"])
def test_arming_again_leaves_one_watchdog(monkeypatch, running, expected):
    calls: list = []
    monkeypatch.setattr(portmux, "_guard",
                        (("args",), _Watchdog(calls, running), time.monotonic() - 100))
    monkeypatch.setattr(portmux, "_stopping", False)
    monkeypatch.setattr(portmux, "_stop_requested", False)
    monkeypatch.setattr(portmux, "_arm_crash_guard",
                        lambda *a, up_for: calls.append(("arm", a, up_for >= 100)))
    portmux.rearm_crash_guard()
    assert calls == expected


@pytest.mark.parametrize("state", ["_stopping", "_stop_requested", "not serving"])
def test_nothing_is_armed_for_a_server_that_is_not_going_on(monkeypatch, state):
    calls: list = []
    guard = None if state == "not serving" else (("args",), _Watchdog(calls, True), 0.0)
    monkeypatch.setattr(portmux, "_guard", guard)
    monkeypatch.setattr(portmux, "_stopping", state == "_stopping")
    monkeypatch.setattr(portmux, "_stop_requested", state == "_stop_requested")
    monkeypatch.setattr(portmux, "_arm_crash_guard", lambda *a, up_for: calls.append("arm"))
    portmux.rearm_crash_guard()
    assert calls == []


def test_two_failed_restarts_at_once_leave_one_watchdog(monkeypatch):
    started: list = []

    def arm(*args, up_for):
        time.sleep(0.5)
        watchdog = _Watchdog([], True)
        started.append(watchdog)
        portmux._guard = (args, watchdog, 0.0)

    monkeypatch.setattr(portmux, "_guard", (("args",), _Watchdog([], True), 0.0))
    monkeypatch.setattr(portmux, "_stopping", False)
    monkeypatch.setattr(portmux, "_stop_requested", False)
    monkeypatch.setattr(portmux, "_arm_crash_guard", arm)
    threads = [threading.Thread(target=portmux.rearm_crash_guard) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert [w.running for w in started] == [False, True]


@pytest.mark.parametrize("ending", [True, False], ids=["ending", "going on"])
def test_nothing_is_resumed_in_a_process_that_is_ending(monkeypatch, ending):
    calls: list = []
    monkeypatch.setattr(portmux, "rearm_crash_guard", lambda: calls.append("arm"))
    monkeypatch.setattr(http_server, "_session_recorder", None)
    was = PROCESS_ENDING.is_set()
    PROCESS_ENDING.set() if ending else PROCESS_ENDING.clear()
    try:
        http_server._resume_after_failed_restart()
    finally:
        PROCESS_ENDING.set() if was else PROCESS_ENDING.clear()
    assert calls == ([] if ending else ["arm"])


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setenv("LOCALM_MODE", "full")
    made = audit.SessionRecorder("server", label="server")
    yield made
    made.close()


def test_a_reopened_recorder_writes_to_the_same_files(recorder):
    log, transcript, mode = recorder.current()
    recorder.close()
    assert recorder.current() == (recorder.current()[0], None, audit.SessionMode.PRIVACY)
    recorder.reopen()
    assert recorder.current() == (log, transcript, mode)
    recorder.current()[0].user("after the restart")
    assert "after the restart" in log.path.read_text(encoding="utf-8")


def test_a_recorder_reopened_in_privacy_mode_writes_nothing(recorder, monkeypatch):
    log = recorder.current()[0]
    recorder.close()
    lines = log.path.read_text(encoding="utf-8")
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    recorder.reopen()
    assert recorder.current()[2] == audit.SessionMode.PRIVACY
    assert log.path.read_text(encoding="utf-8") == lines


def test_reopening_a_recorder_that_is_open_changes_nothing(recorder):
    before = recorder.current()
    lines = before[0].path.read_text(encoding="utf-8")
    recorder.reopen()
    assert recorder.current() == before
    assert before[0].path.read_text(encoding="utf-8") == lines


def test_a_log_that_cannot_be_opened_again_is_replaced_by_a_new_one(recorder, monkeypatch):
    log = recorder.current()[0]
    recorder.close()

    def refused():
        raise OSError("refused")
    monkeypatch.setattr(log, "reopen", refused)
    recorder.reopen()
    new, _transcript, mode = recorder.current()
    assert mode == audit.SessionMode.FULL and new is not log and new.path.is_file()
