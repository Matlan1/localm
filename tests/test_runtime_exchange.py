# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime is replaced while models are loaded: files really loaded by other processes, the
command that asks before it replaces, and what the server does with replies and models."""

import asyncio
import glob
import shutil
import subprocess
import sys
import threading
import time
import types

import pytest

import localm.inference.http_server as hs
import localm.setup_llama as sl
from localm import jobmanager, procs, selfcmd
from localm.inference import runtime_exchange
from localm.inference.backends import gguf
from localm.inference.backends.llamacpp import _loader
from localm.update_mechanism import steps

_HOLDER = "import ctypes, sys; ctypes.CDLL(sys.argv[1]); print('ready', flush=True); sys.stdin.read()"


@pytest.fixture
def loaded(tmp_path):
    """The installed folder and a function that starts a process with its library loaded."""
    import numpy
    ending = "pyd" if sys.platform == "win32" else "so"
    source = glob.glob(f"{numpy.__path__[0]}/linalg/_umath_linalg*.{ending}")[0]
    live = tmp_path / "pkg" / "lib"
    live.mkdir(parents=True)
    shutil.copy(source, live / sl._lib_name())
    (live / ".localm-backend").write_text("vulkan b1", encoding="utf-8")
    started = []

    def start():
        proc = subprocess.Popen(
            [sys.executable, "-c", "import numpy.linalg; " + _HOLDER, str(live / sl._lib_name())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        started.append(proc)
        assert proc.stdout.readline().strip() == "ready"
        return proc
    yield live, start
    for proc in started:
        proc.kill()
        proc.wait(10)


def _new(live):
    staged = live.with_name("lib.incoming")
    staged.mkdir()
    (staged / sl._lib_name()).write_bytes(b"new build")
    (staged / ".localm-backend").write_text("hip b2", encoding="utf-8")
    return staged


def _named(monkeypatch, **purposes):
    entries = [types.SimpleNamespace(pid=pid, purpose=what) for what, pids in purposes.items()
               for pid in _with_children(pids)]
    monkeypatch.setattr(procs, "list", lambda *a, **k: entries)


def _with_children(pid):
    from localm import install_manifest
    table = {row[0]: row for row in install_manifest.list_processes()}
    return install_manifest.descendants(table, pid)


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not tell who has a file loaded")
def test_loaded_files_are_replaced_and_only_workers_end(loaded, monkeypatch):
    live, start = loaded
    worker, server, foreign = start(), start(), start()
    _named(monkeypatch, worker=worker.pid, command=server.pid)
    sl.put_in_place(live, _new(live))
    assert (live / sl._lib_name()).read_bytes() == b"new build"
    assert steps.unsettled(live.parent) is None
    assert worker.wait(10) is not None
    assert server.poll() is None and foreign.poll() is None


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not tell who has a file loaded")
def test_a_worker_that_began_meanwhile_ends_too(loaded, monkeypatch):
    live, start = loaded
    late, move_in = [], steps.move_in

    def move(*a, **k):
        late.append(start())
        _named(monkeypatch, worker=late[0].pid)
        return move_in(*a, **k)
    monkeypatch.setattr(steps, "move_in", move)
    monkeypatch.setattr(procs, "list", lambda *a, **k: [])
    sl.put_in_place(live, _new(live))
    assert (live / sl._lib_name()).read_bytes() == b"new build"
    assert late[0].wait(10) is not None


def test_a_model_load_waits_for_the_replacement(monkeypatch, tmp_path):
    waited = []
    monkeypatch.setattr(steps, "unsettled",
                        lambda root, *, wait_s=0.0, repair="": waited.append(wait_s))
    from localm.config import find_binary_dir
    if not find_binary_dir():
        pytest.skip("no llama runtime provisioned on this machine")
    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    _loader._settled_binary_dir(None)
    assert waited == [steps.SETTLE_WAIT_S]


@pytest.mark.parametrize("replaced", [True, False])
def test_a_load_caught_in_the_middle_begins_again_once(monkeypatch, replaced):
    backend = gguf.GgufBackend.__new__(gguf.GgufBackend)
    now, tries = ["old"], []

    def load(self, params, decision, timeout):
        tries.append(now[0])
        if len(tries) == 1:
            now[0] = "new" if replaced else "old"
            raise RuntimeError("the worker ended")
        return {}, decision
    monkeypatch.setattr(sl, "installed_runtime_identity", lambda: list(before_and_after))
    monkeypatch.setattr(_loader, "wait_for_runtime_files",
                        lambda: before_and_after.__setitem__(0, now[0]))
    before_and_after = ["old"]
    monkeypatch.setattr(gguf.GgufBackend, "_spawn_and_load", load)
    if replaced:
        assert backend._load_in_worker({}, "auto", 5) == ({}, "auto") and tries == ["old", "new"]
    else:
        with pytest.raises(RuntimeError, match="the worker ended"):
            backend._load_in_worker({}, "auto", 5)
        assert tries == ["old"]


# ------------------------------- the command and its job -------------------------------

_COMMAND = """
import sys
from localm.model_manager import PROGRESS_SENTINEL
print(PROGRESS_SENTINEL + '{"type": "ready"}', flush=True)
said = sys.stdin.readline().strip()
print("read", repr(said), flush=True)
sys.exit(0 if said == "go" else 1)
"""


def _run(monkeypatch, ready, after):
    monkeypatch.setattr(selfcmd, "argv", lambda *a, **k: [sys.executable, "-c", _COMMAND])
    job = jobmanager.JobManager().start_cli("runtime-update", [], ready=ready, after=after)
    deadline = time.monotonic() + 60
    while job.finished_at is None and time.monotonic() < deadline:
        time.sleep(0.02)
    return job, [e["text"] for e in job._history if e["type"] == "line"]


def _fails(job):
    raise RuntimeError("no room")


@pytest.mark.parametrize("ready, line, ok", [
    (lambda job: None, "read 'go'", True), (_fails, "read ''", False),
    (lambda job: (job.cancel(), job.raise_if_cancelled()), None, False)])
def test_the_command_goes_on_only_when_the_server_is_ready(monkeypatch, ready, line, ok):
    ended = []
    job, lines = _run(monkeypatch, ready, lambda job, good: ended.append(good) or good)
    assert ended == [ok]
    assert job.status == ("done" if ok else "failed" if line else "cancelled")
    assert line is None or line in lines


def test_setup_asks_before_it_replaces(monkeypatch, capsys):
    from localm.setup_llama import cli
    monkeypatch.setattr(sys, "stdin", types.SimpleNamespace(readline=lambda: ""))
    with pytest.raises(SystemExit):
        cli._wait_for_go()
    assert '"ready"' in capsys.readouterr().out


# ------------------------------- replies and models -------------------------------

class _Job:
    def __init__(self):
        self.events, self.cancelled = [], False

    def push(self, event):
        self.events.append(event)

    def raise_if_cancelled(self):
        if self.cancelled:
            raise jobmanager.JobCancelled("stopped")

    def states(self):
        return [e["state"] for e in self.events]


@pytest.fixture
def server(monkeypatch):
    """A running server loop with one loaded model that answers until it is told to stop."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    state = types.SimpleNamespace(busy=True, forced=[], loads=[], fail=None, loop=loop)

    async def unload(*, force=False, media=False):
        state.forced.append(force)
        if force:
            state.busy = False
        return {"confirm_required": {"chat-model": "1 active request"}} if state.busy else {}

    async def switch(name, make, **k):
        state.loads.append((name, hs._runtime_hold))
        if state.fail:
            raise state.fail
    monkeypatch.setattr(hs, "_server_loop", loop)
    monkeypatch.setattr(hs, "_runtime_hold", None)
    monkeypatch.setattr(hs, "_active_model_name", "chat-model")
    monkeypatch.setattr(hs, "_engines", {"chat-model": types.SimpleNamespace(loaded=True)})
    monkeypatch.setattr(hs, "unload_all_models", unload)
    monkeypatch.setattr(hs, "switch_engine", switch)
    monkeypatch.setattr(hs, "_loads_in_flight", {})
    monkeypatch.setattr(runtime_exchange, "_other_servers", lambda: ([], []))
    yield state
    loop.call_soon_threadsafe(loop.stop)
    thread.join(10)


def _begin(exchange, job):
    thread = threading.Thread(target=exchange.ready, args=(job,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not job.events and time.monotonic() < deadline:
        time.sleep(0.01)
    return thread


def test_a_running_reply_finishes_first_and_a_new_one_waits(server):
    exchange, job = runtime_exchange.Exchange(), _Job()
    thread = _begin(exchange, job)
    assert (job.events[0]["state"], job.events[0]["models"]) == ("waiting", ["chat-model"])
    said = []
    waiting = asyncio.run_coroutine_threadsafe(
        hs.get_engine("no-such-model", load=False, on_status=said.append), server.loop)
    time.sleep(0.3)
    assert not waiting.done() and said == [hs.REPLACING_RUNTIME_STATUS]
    server.busy = False
    thread.join(10)
    assert job.states() == ["waiting", "replacing"] and True not in server.forced
    assert not waiting.done()
    assert exchange.after(job, True) is True
    assert server.loads == [("chat-model", None)]
    with pytest.raises(hs.HTTPException):
        waiting.result(10)


@pytest.mark.parametrize("how", ["button", "time"])
def test_a_reply_that_never_ends_is_stopped(server, monkeypatch, how):
    if how == "time":
        monkeypatch.setattr(runtime_exchange, "WAIT_S", 1.0)
    exchange, job = runtime_exchange.Exchange(), _Job()
    thread = _begin(exchange, job)
    if how == "button":
        exchange.finish_now.set()
    thread.join(10)
    assert not thread.is_alive() and server.forced[-1] is True
    exchange.after(job, True)


def test_a_cancelled_update_lets_replies_go_on(server):
    exchange, job = runtime_exchange.Exchange(), _Job()
    job.cancelled = True
    with pytest.raises(jobmanager.JobCancelled):
        exchange.ready(job)
    exchange.after(job, False)
    assert hs._runtime_hold is None and server.forced == []


def test_a_model_that_does_not_load_afterwards_is_named(server):
    server.busy, server.fail = False, hs.HTTPException(500, "unknown architecture")
    exchange, job = runtime_exchange.Exchange(), _Job()
    exchange.ready(job)
    assert exchange.after(job, True) is True
    assert job.events[-1] == {"type": "runtime", "state": "not_loaded", "model": "chat-model",
                              "error": "unknown architecture"}


def test_setup_in_the_terminal_waits_for_the_replies_of_running_servers(monkeypatch):
    from localm import selfclient
    answers = [{"confirm_required": {"my-model": "1 active request"}}, {}]
    asked, said = [], []

    def request(method, path, *, base_url, json, **k):
        asked.append((path, base_url, json["force"]))
        return types.SimpleNamespace(status_code=200, json=lambda: answers.pop(0))
    monkeypatch.setattr(selfclient, "self_request", request)
    monkeypatch.setattr(runtime_exchange, "_other_servers",
                        lambda: ([{"url": "u", "token": None}], []))
    runtime_exchange.finish_replies(lambda models, until: said.append(models))
    assert asked == [("/models/unload", "u", False)] * 2 and said == [["my-model"]]


def test_a_model_being_loaded_is_waited_for_too(server):
    server.busy = False
    hs._loads_in_flight["other"] = 1
    exchange, job = runtime_exchange.Exchange(), _Job()
    thread = _begin(exchange, job)
    time.sleep(0.3)
    assert job.events[0]["models"] == ["other"] and thread.is_alive()
    hs._loads_in_flight.clear()
    thread.join(10)
    assert job.states() == ["waiting", "replacing"]
    exchange.after(job, True)


def test_the_other_programs_are_named_and_servers_are_asked(monkeypatch):
    from localm import updater_handoff
    found = [{"key": "1", "pid": 11, "purpose": "gui"}, {"key": "2", "pid": 22, "purpose": "run"},
             {"key": "3", "pid": 33, "purpose": "worker"}]
    monkeypatch.setattr(updater_handoff, "other_processes", lambda root: found)
    monkeypatch.setattr(updater_handoff, "servers_of", lambda processes: {"1": {"url": "u"}})
    assert runtime_exchange._other_servers() == ([{"url": "u"}], ["localm run (pid 22)"])


def test_a_repair_waits_before_the_installed_runtime_is_replaced(tmp_path, monkeypatch):
    from localm.setup_llama import repair
    monkeypatch.setattr("localm.updater._deps_env", lambda root: None)
    said, seen = [], []
    code, _tail = repair._run([sys.executable, "-c", _COMMAND], tmp_path, said.append,
                              lambda: seen.append(list(said)))
    assert (code, seen, said) == (0, [[]], ["read 'go'"])


def test_the_page_can_end_the_wait_only_while_one_runs():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from localm.plugins.gui.routes import runtime

    app = FastAPI()
    runtime.register(app, types.SimpleNamespace(jobs=jobmanager.JobManager()))
    assert TestClient(app).post("/api/runtime/finish").status_code == 409


def test_a_reply_that_already_holds_a_model_is_not_held_back(server):
    async def second_model(pinned):
        if pinned:
            hs._pin(types.SimpleNamespace(active_requests=0))
        return await hs.get_engine("no-such-model", load=False)

    server.busy = False
    exchange, job = runtime_exchange.Exchange(), _Job()
    exchange.ready(job)
    inside = asyncio.run_coroutine_threadsafe(second_model(True), server.loop)
    new = asyncio.run_coroutine_threadsafe(second_model(False), server.loop)
    with pytest.raises(hs.HTTPException):
        inside.result(10)
    assert not new.done()
    exchange.after(job, True)


def test_the_users_newer_model_stays(server, monkeypatch):
    server.busy = False
    exchange, job = runtime_exchange.Exchange(), _Job()
    exchange.ready(job)
    monkeypatch.setattr(hs, "_active_model_name", "another")
    assert exchange.after(job, True) is True and server.loads == []
