# SPDX-License-Identifier: AGPL-3.0-or-later
"""A restart whose new process the system refuses to start is tried again until it starts
or the server is stopped; requests are answered with the reason meanwhile."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

import pytest
from fastapi.testclient import TestClient

from localm import debuglog, instances, portmux, restart_record
from localm.inference import http_server as hs
from localm.vram import PROCESS_ENDING
from tests.test_restart_second_server import _KEY, _Servers

#: Starts the CLI in a process whose first *times* calls of os.execv are refused.
_REFUSED = """
import errno, os
real, left = os.execv, [{times}]
def refused(*args):
    if left[0]:
        left[0] -= 1
        raise OSError(errno.ENOENT, "No such file or directory")
    return real(*args)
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


def _get(port: int, route: str):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{route}",
                                     headers={"Authorization": "Bearer " + _KEY})
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            return answer.status, json.loads(answer.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _entries(servers) -> list:
    return instances.list_entries(servers.home)


def test_a_refused_start_is_tried_again_until_it_works(servers):
    port = servers.start(launch=("-c", _REFUSED.format(times=3)))
    first = servers.who(port)

    servers.post(port, "/v1/server/restart")
    waiting = servers.wait(lambda: _get(port, "/whoami")[1].get("restart_waiting"), 90,
                           "the server never said that it waits")
    status, said = _get(port, "/v1/config")
    assert (status, said["restart_waiting"]) == (503, waiting)
    assert waiting == "No such file or directory"
    servers.wait(lambda: any(e.get("instance_id") == first for e in _entries(servers)), 30,
                 "`localm ps` does not find the waiting server")
    instances.reap_stale(servers.home)          # as `localm ps` does
    assert list((servers.home / "run").glob("server-restart.*.restart"))
    servers.wait(lambda: servers.who(port) not in (None, first), 180, "no new server came up")

    assert _get(port, "/v1/config")[0] == 200
    assert not list((servers.home / "run").glob("server-restart.*.restart"))


def test_a_stop_ends_a_restart_that_keeps_trying(servers):
    port = servers.start(launch=("-c", _REFUSED.format(times=10**6)))
    servers.post(port, "/v1/server/restart")
    servers.wait(lambda: _get(port, "/whoami")[1].get("restart_waiting"), 90,
                 "the server never said that it waits")

    servers.post(port, "/v1/server/shutdown")

    servers.wait(lambda: servers.who(port) is None, 90, "the server did not stop")
    assert not list((servers.home / "run").glob("server-restart.*.restart"))


#: Makes a restarted server slow to start, so that it is listed while it is under way.
_SLOW_NEW_START = """
import os, time
if os.environ.get("LOCALM_RESTART_RECORD"):
    time.sleep(45)
"""


def test_listing_the_servers_during_a_restart_leaves_it_alone(servers, tmp_path):
    (tmp_path / "slow").mkdir()
    (tmp_path / "slow" / "sitecustomize.py").write_text(_SLOW_NEW_START, encoding="utf-8")
    servers.env["PYTHONPATH"] = str(tmp_path / "slow")
    port = servers.start()
    first = servers.who(port)
    time.sleep(3)

    servers.post(port, "/v1/server/restart")
    servers.wait(lambda: list((servers.home / "run").glob("server-restart.*")), 60,
                 "the restart left no record")
    listed = subprocess.run(
        [sys.executable, "-P", "-m", "localm", "ps"], env=servers.env, cwd=str(servers.work),
        capture_output=True, timeout=120, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert listed.returncode == 0
    instances.reap_stale(servers.home)          # as a second server does when it starts
    servers.start()

    servers.wait(lambda: servers.who(port) not in (None, first), 180, "no new server came up")


# -- the loop itself ------------------------------------------------------------

@pytest.fixture
def quiet(monkeypatch, tmp_path):
    """_execv_restart without a registry, a watchdog or real waiting."""
    from localm import bugreport
    monkeypatch.setattr(bugreport, "_crash_dir", lambda home=None: tmp_path)
    monkeypatch.setattr(instances, "unregister_own", lambda iid: None)
    monkeypatch.setattr(instances, "restore_own", lambda removed: None)
    monkeypatch.setattr(hs, "_restart_env_before", {})
    monkeypatch.setattr(hs, "restart_waiting", None)
    clock = [0.0]
    import threading
    import time
    me, real = threading.get_ident(), time.monotonic
    monkeypatch.setattr(time, "monotonic",
                        lambda: clock[0] if threading.get_ident() == me else real())

    def sleep(seconds):
        clock[0] += seconds
    from tests._thread_sleep import own_thread_only
    monkeypatch.setattr(time, "sleep", own_thread_only(sleep))
    yield clock
    hs._put_restart_env_back()      # what a stubbed re-exec leaves set


def test_the_tries_are_1_2_5_and_then_every_10_seconds(quiet, monkeypatch):
    tried = []

    def refused(*args):
        tried.append(quiet[0])
        if len(tried) == 6:
            PROCESS_ENDING.set()
        raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", refused)
    try:
        hs._execv_restart(8642, "abc")
    finally:
        PROCESS_ENDING.clear()
    waits = [round(b - a) for a, b in zip(tried, tried[1:], strict=False)]
    assert waits == [1, 2, 5, 10, 10]
    assert hs.restart_waiting is None and restart_record.ENV not in os.environ


def _refused_twice(monkeypatch) -> list:
    tried = []

    def execv(*args):
        tried.append(1)
        if len(tried) < 3:
            raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", execv)
    return tried


def test_a_restart_that_cleared_the_guard_itself_keeps_trying(quiet, monkeypatch):
    tried = _refused_twice(monkeypatch)

    hs._execv_restart(8642, "abc", watched=False, armed=True)

    assert len(tried) == 3


def test_a_record_that_cannot_be_written_does_not_end_the_restart(quiet, monkeypatch):
    from localm import bugreport
    cleared = []
    monkeypatch.setattr(bugreport, "armed_instance_id", lambda: None if cleared else "abc")
    monkeypatch.setattr(bugreport, "disarm_crash_guard",
                        lambda home=None, instance_id=None: cleared.append(instance_id))

    def unwritable(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(restart_record, "hand_over", unwritable)
    tried = _refused_twice(monkeypatch)

    hs._execv_restart(8642, "abc", watched=True, armed=True)

    assert cleared == ["abc"] and len(tried) == 3


def test_a_stop_that_was_over_between_two_looks_still_ends_the_retrying(quiet, monkeypatch):
    tried = []

    def refused(*args):
        tried.append(1)
        if len(tried) == 1:
            portmux._request_stop()         # no run_server any more: no flag stays set
        if len(tried) < 5:
            raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", refused)

    hs._execv_restart(8642, "abc", watched=False)

    assert len(tried) == 1 and not portmux.stop_asked()


def test_a_registry_that_cannot_be_written_does_not_end_the_retrying(quiet, monkeypatch):
    def full(removed):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(instances, "restore_own", full)
    tried = _refused_twice(monkeypatch)

    hs._execv_restart(8642, "abc")

    assert len(tried) == 3


def test_after_a_handed_over_update_a_refused_start_ends_the_process(quiet, monkeypatch):
    ended = []

    def end(status):
        ended.append(status)
        raise SystemExit(status)
    monkeypatch.setattr(debuglog, "end_process", end)
    monkeypatch.setenv("LOCALM_UPDATE_PRIMARY", "u1")

    def refused(*args):
        raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", refused)

    with pytest.raises(SystemExit):
        hs._execv_restart(8642, "abc")

    assert ended == [1]


def test_the_freeze_recovery_leaves_a_restart_that_keeps_trying(monkeypatch):
    monkeypatch.setattr(hs, "restart_waiting", "No such file or directory")
    monkeypatch.setattr(hs, "_do_restart", lambda **kw: True)
    monkeypatch.setattr(hs, "_execv_restart", lambda *a, **kw: pytest.fail("a second re-exec"))
    app = type("App", (), {"state": type("State", (), {})()})()
    hs._hang_restart_action(app)


@pytest.mark.parametrize("path, status", [
    ("/v1/models", 503), ("/api/models", 503), ("/health", None), ("/whoami", 200), ("/", None)])
def test_only_api_requests_are_answered_503_while_it_waits(monkeypatch, path, status):
    app = hs.create_app(None)
    monkeypatch.setattr(hs, "restart_waiting", "No such file or directory")
    with TestClient(app, base_url="http://127.0.0.1") as client:
        answer = client.get(path)
    if status is None:
        assert "restart_waiting" not in answer.text
    else:
        assert answer.status_code == status
        assert answer.json()["restart_waiting"] == "No such file or directory"


def test_nothing_is_answered_503_when_no_restart_waits():
    app = hs.create_app(None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert "restart_waiting" not in client.get("/whoami").json()


def test_the_loop_is_entered_only_by_one_restart(monkeypatch):
    monkeypatch.setattr(portmux, "_active_runs", 0)
    monkeypatch.setattr(hs, "_restart_once", lambda **kw: None)
    assert hs._restart_running.acquire(blocking=False)
    try:
        assert hs._do_restart(port=1, instance_id="x") is False
    finally:
        hs._restart_running.release()
    assert sys.modules["localm.inference.http_server"].restart_waiting is None
