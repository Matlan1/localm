# SPDX-License-Identifier: AGPL-3.0-or-later
"""The runtime is replaced while models are loaded: files really loaded by other processes, the
command that asks before it replaces, and what the server does with replies and models."""

import asyncio
import importlib.util
import os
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
    specs = map(importlib.util.find_spec, ("_ctypes", "_sqlite3", "_decimal", "_bz2", "_lzma"))
    source = next((s.origin for s in specs if s and os.path.isfile(s.origin or "")), None)
    if source is None:
        pytest.skip("this Python has no extension module in a file of its own")
    live = tmp_path / "pkg" / "lib"
    live.mkdir(parents=True)
    shutil.copy(source, live / sl._lib_name())
    (live / ".localm-backend").write_text("vulkan b1", encoding="utf-8")
    started = []

    def start():
        proc = subprocess.Popen(
            [sys.executable, "-c", _HOLDER, str(live / sl._lib_name())],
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
    ended_first, move_in = [], steps.move_in

    def move(*a, **k):
        try:
            worker.wait(5)
            ended_first.append(True)
        except subprocess.TimeoutExpired:
            ended_first.append(False)
        return move_in(*a, **k)
    monkeypatch.setattr(steps, "move_in", move)
    sl.put_in_place(live, _new(live))
    assert ended_first == [True]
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
    ended, running = [], []
    job, lines = _run(monkeypatch, ready, lambda job, good: (
        running.append(job.status), ended.append(good), good)[-1])
    assert ended == [ok] and running == ["running"]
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
    monkeypatch.setattr(hs, "_reload_after", None)
    monkeypatch.setattr(hs, "_active_model_name", "chat-model")
    state.engine = types.SimpleNamespace(loaded=True, display_name="chat-model")
    monkeypatch.setattr(hs, "_engines", {"chat-model": state.engine})
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(hs, "_inference_sem", None)
    monkeypatch.setattr(hs, "_inference_sems", {})
    monkeypatch.setattr(hs, "_engines_lru", [])
    monkeypatch.setattr("localm.config.load_registry", lambda: {})
    monkeypatch.setattr(hs, "unload_all_models", unload)
    monkeypatch.setattr(hs, "switch_engine", switch)
    monkeypatch.setattr(hs, "_loads_in_flight", {})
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
    assert waiting.result(10) is server.engine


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
    assert inside.result(10) is server.engine
    assert not new.done()
    exchange.after(job, True)
    assert new.result(10) is server.engine


@pytest.mark.parametrize("unloaded, loads", [(None, ["chat-model"]), ("other", ["chat-model"]),
                                             ("chat-model", []), ("*", [])])
def test_a_model_unloaded_during_the_wait_stays_unloaded(server, unloaded, loads):
    server.busy = False
    exchange, job = runtime_exchange.Exchange(), _Job()
    exchange.ready(job)
    if unloaded:
        hs.user_unloads(None if unloaded == "*" else unloaded)
    assert exchange.after(job, True) is True
    assert [name for name, _hold in server.loads] == loads


def test_a_switch_during_the_wait_is_what_is_loaded_afterwards(monkeypatch):
    async def switched(name, *a, **k):
        return {"status": "confirm_required" if name == "asks" else "loaded"}
    monkeypatch.setattr(hs, "_switch_engine_leased", switched)
    monkeypatch.setattr(hs, "_runtime_hold", asyncio.Event())
    monkeypatch.setattr(hs, "_reload_after", "old")
    asyncio.run(hs.switch_engine("asks", None))
    asyncio.run(hs.switch_engine("routed", None, preempt=False))
    assert hs._reload_after == "old"
    asyncio.run(hs.switch_engine("new", None))
    assert hs._reload_after == "new"


@pytest.mark.parametrize("replaced", [True, False])
def test_an_embedding_worker_ended_by_the_replacement_is_started_again(monkeypatch, replaced):
    from localm.inference import embedder
    monkeypatch.setattr(_loader, "runtime_replaced_since", lambda identity: replaced)
    emb = object.__new__(embedder.IsolatedEmbedder)
    emb.__dict__.update(_runner=None, _runtime=["old"], _stopped=False, n_gpu_layers=99,
                        gpu_fallback_reason=None, model_path="e.gguf")
    monkeypatch.setattr(emb, "_reload", lambda: emb.__dict__.update(_runner="new"))
    monkeypatch.setattr(emb, "_close_if_stopped", lambda: None)
    calls = []

    def call(runner):
        calls.append(runner)
        if len(calls) == 1:
            raise RuntimeError("the worker ended")
        return "vector"
    assert emb._call_locked(call) == "vector" and calls == [None, "new"]
    assert (emb.n_gpu_layers, emb.gpu_fallback_reason is None) == ((99, True) if replaced
                                                                  else (0, False))


@pytest.mark.parametrize("held, warned", [([1], True), ([], False)])
def test_the_terminal_says_that_a_running_reply_breaks_off(monkeypatch, capsys, tmp_path,
                                                           held, warned):
    from localm.setup_llama import cli, runtime_dir
    monkeypatch.setattr(runtime_dir, "engine_workers", lambda folder: held)
    cli._warn_of_cut_replies(tmp_path)
    assert ("breaks off" in " ".join(capsys.readouterr().out.split())) is warned


def test_a_reply_driven_by_a_plugin_is_not_held_back_and_only_while_it_runs():
    engine = types.SimpleNamespace(display_name="m", active_requests=0, unloading=False)
    with hs.driving_engine(engine):
        assert hs._answering_here.get() is True
    assert hs._answering_here.get() is False


def test_a_background_pass_does_not_hold_the_exchange(server):
    from localm.inference import background_generation as bg
    server.busy, stop, ended = False, threading.Event(), []

    def stream(messages, **k):
        while not stop.wait(0.05):
            yield "word "
    engine = types.SimpleNamespace(loaded=True, display_name="chat-model", active_requests=0,
                                   unloading=False, chat_stream=stream)
    hs._engines["chat-model"] = engine

    def background():
        try:
            with hs.driving_engine(engine):
                bg.background_complete(engine, "p", yield_to_foreground=True)
            ended.append("ran on")
        except bg.BackgroundYield:
            ended.append("gave way")
    running = threading.Thread(target=background, daemon=True)
    running.start()
    exchange, job = runtime_exchange.Exchange(), _Job()
    try:
        deadline = time.monotonic() + 10
        while not engine.active_requests and time.monotonic() < deadline:
            time.sleep(0.01)
        ready = threading.Thread(target=exchange.ready, args=(job,), daemon=True)
        ready.start()
        ready.join(10)
        assert not ready.is_alive() and ended == ["gave way"]
    finally:
        stop.set()
        running.join(10)
        exchange.after(job, True)
