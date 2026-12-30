# SPDX-License-Identifier: AGPL-3.0-or-later
"""After a crash the server the watchdog starts loads the model that was loaded."""

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import localm.inference.http_server as hs
from localm import portmux, startnotes
from localm.config import save_registry, update_config
from tests.test_gui_cli_startup_characterization import gui  # noqa: F401

WATCHDOG = Path(__file__).resolve().parents[1] / "scripts" / "crash_recovery_watchdog.py"
ALPHA = json.dumps({"model": "alpha", "loaded": True})
ODD = json.dumps({"model": "a \n b \u00e4 \u2028", "loaded": True})


def _until(check, seconds=30.0):
    end = time.monotonic() + seconds
    while not check() and time.monotonic() < end:
        time.sleep(0.02)
    return check()


@pytest.mark.parametrize("lines, told", [
    ([ALPHA], ALPHA), ([ALPHA, ODD], ODD), ([], None), ([ALPHA, "cut of"], ALPHA)])
@pytest.mark.parametrize("closed_first", [True, False])
def test_the_server_started_after_a_crash_is_told_what_was_loaded(tmp_path, lines, told, closed_first):
    out = tmp_path / "started.txt"
    server = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    (tmp_path / "server-crash.one.marker").write_text(json.dumps({"pid": server.pid}), encoding="utf-8")
    start = ("import os, pathlib, sys; p = pathlib.Path(sys.argv[1] + '.new'); "
             "p.write_text(os.environ.get('LOCALM_RESTART_MODEL', 'nothing')); p.rename(sys.argv[1])")
    env = {k: v for k, v in os.environ.items() if k != hs.RESTART_MODEL_ENV}
    watchdog = subprocess.Popen(
        [sys.executable, str(WATCHDOG), "--pid", str(server.pid), "--host", "127.0.0.1", "--port", "9",
         "--instance-id", "one", "--crash-dir", str(tmp_path), "--listen", "--up-for", "60", "--grace", "0.2",
         "--poll-interval", "0.1", "--request-timeout", "0.2",
         "--relaunch-argv", json.dumps([sys.executable, "-c", start, str(out)])],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, env=env)
    try:
        for line in lines:
            watchdog.stdin.write(line.encode("ascii") + (b"" if line == "cut of" else b"\n"))
        watchdog.stdin.flush()
        if closed_first:
            watchdog.stdin.close()
            time.sleep(0.5)
            assert watchdog.poll() is None, "the end of the input is not the end of the server"
        server.kill()
        assert _until(out.exists)
        assert out.read_text() == (told or "nothing")
        assert watchdog.wait(30) == 0
    finally:
        for process in (server, watchdog):
            process.kill()
            process.wait()
            if process.stdin and not process.stdin.closed:
                process.stdin.close()


def test_a_watchdog_that_ends_while_the_server_still_tells_it_ends_well(tmp_path):
    """A clean stop: the marker goes while the server and its end of the pipe are there."""
    server = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    marker = tmp_path / "server-crash.one.marker"
    marker.write_text(json.dumps({"pid": server.pid}), encoding="utf-8")
    watchdog = subprocess.Popen(
        [sys.executable, str(WATCHDOG), "--pid", str(server.pid), "--host", "127.0.0.1", "--port", "9",
         "--instance-id", "one", "--crash-dir", str(tmp_path), "--listen", "--poll-interval", "0.1",
         "--relaunch-argv", json.dumps([sys.executable, "-c", "pass"])],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        watchdog.stdin.write(ALPHA.encode("ascii") + b"\n")
        watchdog.stdin.flush()
        time.sleep(1)
        marker.unlink()
        said = watchdog.stdout.read()
        assert watchdog.wait(30) == 0, said
    finally:
        for process in (server, watchdog):
            process.kill()
            process.wait()
            process.stdin.close()
        watchdog.stdout.close()


class _Pipe:
    def __init__(self, fails=None):
        self.lines, self.fails, self.go = [], fails, threading.Event()

    def write(self, data):
        self.go.wait(20)
        if self.fails:
            raise self.fails
        self.lines.append(data)

    def flush(self):
        pass


@pytest.fixture
def telling(monkeypatch):
    monkeypatch.setattr(portmux, "_told", "")
    started = []

    def start(pipe):
        thread = threading.Thread(target=portmux._tell, args=(SimpleNamespace(stdin=pipe),), daemon=True)
        thread.start()
        started.append((pipe, thread))
        return thread
    yield start
    for pipe, thread in started:
        pipe.go.set()
        pipe.fails = OSError("over")
        for n in range(200):
            portmux.tell_watchdog(f"end {n}")
            thread.join(0.05)
            if not thread.is_alive():
                break
        assert not thread.is_alive(), "it writes to a watchdog that is gone"


def test_a_watchdog_that_does_not_read_holds_nothing_up_and_gets_the_newest(telling):
    pipe = _Pipe()
    portmux.tell_watchdog("0")
    telling(pipe)
    began = time.monotonic()
    for n in range(1, 2000):
        portmux.tell_watchdog(str(n))
    assert time.monotonic() - began < 10, "no line waited for the watchdog"
    pipe.go.set()
    assert _until(lambda: pipe.lines and pipe.lines[-1] == b"1999\n") and len(pipe.lines) <= 3


def test_a_watchdog_that_is_gone_ends_the_telling_only(telling):
    pipe = _Pipe(fails=BrokenPipeError("gone"))
    pipe.go.set()
    thread = telling(pipe)
    portmux.tell_watchdog(ALPHA)
    thread.join(20)
    assert not thread.is_alive()
    portmux.tell_watchdog(ODD)


def test_the_server_tells_each_change_once(monkeypatch):
    told = []
    monkeypatch.setattr(portmux, "tell_watchdog", told.append)
    for name in ("_active_model_name", "_last_active_model_name", "_default_model_name"):
        monkeypatch.setattr(hs, name, None)
    monkeypatch.setattr(hs, "_loads_in_flight", {})
    monkeypatch.setattr(hs, "_engines", {})
    real = asyncio.sleep
    changes = [{}, {"_loads_in_flight": {"alpha": 1}}, {"_loads_in_flight": {}, "_active_model_name": "alpha"}, {},
               {"_engines": {"alpha": SimpleNamespace(loading=True)}}, {"_engines": {}},
               {"_active_model_name": None, "_last_active_model_name": "alpha"}, None]

    async def tick(seconds):
        await real(0)
        change = changes.pop(0)
        if change is None:
            raise asyncio.CancelledError
        for name, value in change.items():
            monkeypatch.setattr(hs, name, value)
    monkeypatch.setattr(hs.asyncio, "sleep", tick)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(hs._follow_loaded_model())
    assert [tuple(json.loads(line).values())[:3] for line in told] == [
        ("", False, False), ("alpha", False, True), ("alpha", True, False), ("alpha", False, True),
        ("alpha", True, False), ("alpha", False, False)]
    assert all("\n" not in line and line.isascii() for line in told)


@pytest.mark.parametrize("failing, active, loads, engine, told", [
    (True, None, ["alpha"], False, ("alpha", False, True)), (True, "alpha", [], True, ("alpha", False, True)),
    (True, "alpha", ["beta"], False, ("alpha", True, False)), (True, "alpha", [], False, ("alpha", True, False)),
    (False, None, ["alpha"], False, ("alpha", True, False)), (False, "alpha", [], True, ("alpha", True, False))])
def test_a_load_that_was_under_way_is_told_apart(monkeypatch, failing, active, loads, engine, told):
    save_registry({name: {"path": f"{name}.gguf", "model_type": "llm"} for name in ("alpha", "beta")})
    monkeypatch.setattr(hs, "_active_model_name", active)
    monkeypatch.setattr(hs, "_last_active_model_name", None)
    monkeypatch.setattr(hs, "_loads_in_flight", dict.fromkeys(loads, 1))
    monkeypatch.setattr(hs, "_engines", {active: SimpleNamespace(loading=engine)} if active else {})
    assert tuple(json.loads(hs.model_for_restart(failing=failing)).values())[:3] == told


@pytest.mark.parametrize("args", [(), ("alpha",)])
def test_a_model_whose_load_ended_the_server_is_not_loaded_again_and_it_is_said(gui, monkeypatch, args):  # noqa: F811
    monkeypatch.setattr(startnotes, "_notes", [])
    for name in ("alpha", "beta"):
        gui.register_model(name)
    update_config(lambda c: c.update(start_model="beta"))
    gui.mp.setenv("LOCALM_CRASH_WATCHDOG_HISTORY", "1")
    gui.mp.setenv(hs.RESTART_MODEL_ENV, json.dumps({"model": "alpha", "loaded": False, "ended": True, "by": "1"}))
    answers = []
    gui.during_serve = lambda app: answers.append(hs._resolve_unnamed_model_name())
    assert gui.invoke(*args, "--no-browser").exit_code == 0
    assert gui.engines == [] and answers == [None], "no request that names none loads it either"
    assert startnotes.notes() == [{"kind": "start_model_ended", "params": {"model": "alpha"}}]


def test_a_frozen_server_restarts_as_one_that_failed(monkeypatch):
    asked, restart = [], hs._do_restart
    monkeypatch.setattr(hs, "_do_restart", lambda **k: asked.append(k) or False)
    hs._hang_restart_action(SimpleNamespace(state=SimpleNamespace(instance_port=1, instance_id=None)))
    assert [k["frozen"] for k in asked] == [True]
    noted = []
    monkeypatch.setattr(hs, "_note_loaded_model", lambda frozen: noted.append(frozen) or (_ for _ in ()).throw(SystemExit))
    for frozen in (True, False):
        with pytest.raises(SystemExit):
            restart(frozen=frozen)
    assert noted == [True, False]
