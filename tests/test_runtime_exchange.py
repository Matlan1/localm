# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a running server does while its llama.cpp runtime is replaced
(``localm.inference.runtime_exchange``) and the parts around it."""

import asyncio
import sys
import threading
import time

import pytest

from localm import install_manifest, jobmanager, procs, selfcmd, updater_runtime
from localm.inference import http_server as hs
from localm.inference.backends.llamacpp import _loader
from localm.inference.runtime_exchange import Exchange, Unwatched
from localm.model_manager import PROGRESS_SENTINEL
from localm.setup_llama import repair, runtime_dir
import localm.setup_llama as sl


class _Job(Unwatched):
    def __init__(self):
        self.events = []

    def push(self, event):
        self.events.append(event)

    def states(self):
        return [e["state"] for e in self.events]


class _Engine:
    loaded = True
    active_requests = 1
    display_name = "m"


@pytest.fixture
def server(monkeypatch):
    """A server loop with one loaded model that answers a request; ``unloads`` has the
    *force* of every unload asked for."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    engine, unloads, loads = _Engine(), [], []

    async def unload(*, force=False, media=False):
        unloads.append(force)
        if force or not engine.active_requests:
            engine.loaded, engine.active_requests = False, 0
            return {}
        return {"confirm_required": {"m": "a reply"}}

    async def switch(name, factory, **kw):
        loads.append(name)
        if server.load_error:
            raise RuntimeError(server.load_error)
        return {"status": "loaded"}

    server = type("S", (), {})()
    server.loop, server.engine, server.unloads, server.loads = loop, engine, unloads, loads
    server.load_error = None
    monkeypatch.setattr(hs, "_server_loop", loop)
    monkeypatch.setattr(hs, "_engines", {"m": engine})
    monkeypatch.setattr(hs, "_active_model_name", "m")
    monkeypatch.setattr(hs, "_loads_in_flight", {})
    monkeypatch.setattr(hs, "unload_all_models", unload)
    monkeypatch.setattr(hs, "switch_engine", switch)
    monkeypatch.setattr(Exchange, "_others", staticmethod(lambda: ([], [])))
    yield server
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def _until(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_the_exchange_waits_for_the_reply_and_new_ones_wait_with_it(server):
    exchange, job = Exchange(), _Job()
    ready = threading.Thread(target=exchange.ready, args=(job,))
    ready.start()
    _until(lambda: "waiting" in job.states())
    assert job.events[0]["models"] == ["m"] and hs._runtime_hold is not None
    new = asyncio.run_coroutine_threadsafe(hs.get_engine("nothing-registered"), server.loop)
    time.sleep(0.3)
    assert not new.done() and ready.is_alive() and True not in server.unloads
    server.engine.active_requests = 0
    ready.join(10)
    assert job.states()[-1] == "replacing" and not new.done()
    assert exchange.after(job, True) is True
    assert server.loads == ["m"] and hs._runtime_hold is None
    _until(new.done)


def test_finish_now_stops_the_reply(server):
    exchange, job = Exchange(), _Job()
    ready = threading.Thread(target=exchange.ready, args=(job,))
    ready.start()
    _until(lambda: "waiting" in job.states())
    exchange.finish_now.set()
    ready.join(10)
    assert server.unloads[-1] is True and job.states()[-1] == "replacing"
    exchange.after(job, True)


def test_a_model_being_loaded_is_waited_for_too(server):
    server.engine.active_requests = 0
    hs._loads_in_flight["other"] = 1
    exchange, job = Exchange(), _Job()
    ready = threading.Thread(target=exchange.ready, args=(job,))
    ready.start()
    _until(lambda: "waiting" in job.states())
    time.sleep(0.2)
    assert job.events[0]["models"] == ["other"] and ready.is_alive()
    hs._loads_in_flight.clear()
    ready.join(10)
    exchange.after(job, True)


def test_a_model_that_does_not_load_with_the_new_runtime_is_named(server):
    server.engine.active_requests = 0
    server.load_error = "no kernel for this card"
    exchange, job = Exchange(), _Job()
    exchange.ready(job)
    assert exchange.after(job, True) is True
    assert job.events[-1] == {"type": "runtime", "state": "not_loaded", "model": "m",
                              "error": "no kernel for this card"}


def test_the_other_programs_are_named_and_servers_are_asked(monkeypatch):
    from localm import updater_handoff
    found = [{"key": "1", "pid": 11, "purpose": "gui"}, {"key": "2", "pid": 22, "purpose": "run"},
             {"key": "3", "pid": 33, "purpose": "worker"}]
    monkeypatch.setattr(updater_handoff, "other_processes", lambda root: found)
    monkeypatch.setattr(updater_handoff, "servers_of", lambda processes: {"1": {"url": "u"}})
    assert Exchange._others() == ([{"url": "u"}], ["localm run (pid 22)"])


def test_only_localm_workers_that_hold_the_runtime_are_ended(tmp_path, monkeypatch):
    class Entry:
        def __init__(self, pid, purpose):
            self.pid, self.purpose = pid, purpose
    entries = [Entry(1, "worker"), Entry(2, "localm.inference._vram_probe"), Entry(3, "run"),
               Entry(4, "worker")]
    holding = {1, 2, 3, 99}
    ended = []
    monkeypatch.setattr(updater_runtime, "holders",
                        lambda folder: [{"pid": p, "name": "x"} for p in sorted(holding)])
    monkeypatch.setattr(procs, "list", lambda *a, **k: entries)
    monkeypatch.setattr(install_manifest, "list_processes", lambda: [])

    def stop(pids, deadline, starts):
        ended.extend(pids)
        holding.difference_update(pids)
    monkeypatch.setattr(install_manifest, "stop_tree", stop)
    runtime_dir.end_engine_workers(tmp_path)
    assert ended == [1, 2]


@pytest.mark.parametrize("replaced, loads", [(True, 2), (False, 1)])
def test_a_load_cut_off_by_the_exchange_is_made_again(monkeypatch, replaced, loads):
    from localm.inference.backends import gguf
    from localm.inference.backends.llamacpp import _runner
    identity, tries = ["old"], []
    monkeypatch.setattr(sl, "installed_runtime_identity", lambda: list(identity))
    monkeypatch.setattr(_loader, "wait_for_runtime_files",
                        lambda: identity.__setitem__(0, "new") if replaced else None)
    monkeypatch.setattr(_runner, "ModelRunner", lambda: "new runner")
    backend = object.__new__(gguf.GgufBackend)

    def spawn(params, decision, timeout):
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("the model process ended")
        return {"ok": True}, decision
    backend._spawn_and_load = spawn
    if replaced:
        assert backend._load_in_worker({}, None, 1.0) == ({"ok": True}, None)
    else:
        with pytest.raises(RuntimeError, match="ended"):
            backend._load_in_worker({}, None, 1.0)
    assert len(tries) == loads


_CHILD = f"""
import sys
print({PROGRESS_SENTINEL!r} + '{{"type": "ready"}}', flush=True)
answer = sys.stdin.readline().strip()
print("answer=" + answer, flush=True)
sys.exit(0 if answer == "go" else 1)
"""


def _child(*args, **kw):
    return [sys.executable, "-c", _CHILD]


@pytest.mark.parametrize("cancel, status, after_ok", [(False, "done", True),
                                                      (True, "failed", False)])
def test_a_job_answers_go_once_it_is_ready(monkeypatch, cancel, status, after_ok):
    monkeypatch.setattr(selfcmd, "argv", _child)
    seen = []

    def ready(job):
        seen.append("ready")
        if cancel:
            raise jobmanager.JobCancelled()

    def after(job, ok):
        seen.append(ok)
        return ok
    job = jobmanager.JobManager().start_cli("runtime-update", ["x"], ready=ready, after=after)
    _until(lambda: job.status != "running" and len(seen) == 2)
    assert (seen, job.status) == (["ready", after_ok], status)


def test_a_repair_waits_before_the_installed_runtime_is_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.updater._deps_env", lambda root: None)
    said, seen = [], []
    code, _tail = repair._run(_child(), tmp_path, said.append, lambda: seen.append(list(said)))
    assert (code, seen, said) == (0, [[]], ["answer=go"])


def test_the_page_can_end_the_wait_only_while_one_runs():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from localm.plugins.gui.routes import runtime

    app = FastAPI()
    runtime.register(app, type("C", (), {"jobs": jobmanager.JobManager()})())
    assert TestClient(app).post("/api/runtime/finish").status_code == 409
