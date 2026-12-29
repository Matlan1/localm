# SPDX-License-Identifier: AGPL-3.0-or-later
"""MCP coder tasks with no time limit: a client's cancellation stops a running
run_coder_task, and start_coder_task / coder_task_status / cancel_coder_task
run a task in the background and report on it."""

from __future__ import annotations

import json
import threading
import time
from unittest.mock import patch

import pytest

from tests.test_mcpserver import (  # noqa: F401
    _coder_server, _project, _scripted_engine_factory, _wait_until, coder_env)

pytestmark = pytest.mark.usefixtures("coder_env")


@pytest.fixture
def no_project_scan():
    with patch("localm.plugins.coder.agent.ProjectMap") as MockPM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        MockPM.build.return_value.file_count.return_value = 0
        yield


def _call(server, name, args, mid=1):
    return server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call",
                          "params": {"name": name, "arguments": args}})["result"]


def _text(result):
    return result["content"][0]["text"]


def _started_id(result):
    text = _text(result)
    assert result["isError"] is False, text
    return text.split("Started coder task ", 1)[1].split(".", 1)[0]


class _Lines:
    """A stdin that yields *first*, waits for *ready*, yields *then*, then ends
    once *done* is set."""

    def __init__(self, first, ready, then, done):
        self._first, self._ready, self._then, self._done = first, ready, then, done

    def __iter__(self):
        yield self._first
        assert self._ready.wait(10), "the run never started generating"
        yield self._then
        self._done.wait(30)


def test_a_cancelled_run_coder_task_call_stops_the_run(tmp_path, monkeypatch, no_project_scan):
    from localm.plugins.coder import runner as coder_runner
    monkeypatch.setattr(coder_runner, "STOP_GRACE_SECONDS", 0.5)
    gate, entered = threading.Event(), threading.Event()
    factory = _scripted_engine_factory(["done"], gate=gate, entered=entered)
    server, _ = _coder_server(factory)
    call = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                       "params": {"name": "run_coder_task",
                                  "arguments": {"task": "t", "cwd": str(_project(tmp_path))}}})
    cancel = json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled",
                         "params": {"requestId": 9, "reason": "client timeout"}})
    out_lines: list[str] = []
    answered = threading.Event()

    class _Out:
        def write(self, text):
            out_lines.append(text)
            if '"id": 9' in text:
                answered.set()

        def flush(self):
            pass

    stdin = _Lines(call + "\n", entered, cancel + "\n", answered)
    worker = threading.Thread(target=server.run_stdio, args=(stdin, _Out()), daemon=True)
    started = time.monotonic()
    worker.start()
    try:
        assert answered.wait(20), "the cancelled call never answered"
    finally:
        gate.set()
    assert time.monotonic() - started < 15
    reply = json.loads("".join(out_lines).splitlines()[-1])
    assert reply["id"] == 9
    assert "cancelled by the caller" in _text(reply["result"])
    worker.join(10)


def test_a_cancel_for_another_request_is_ignored(tmp_path, no_project_scan):
    factory = _scripted_engine_factory(["done"])
    server, _ = _coder_server(factory)
    server._out = object()
    cancel = threading.Event()
    server._inflight = {3: cancel}
    assert server._take_cancel({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                "params": {"requestId": 4}})
    assert not cancel.is_set()
    assert server._take_cancel({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                "params": {"requestId": 3}})
    assert cancel.is_set()
    assert not server._take_cancel({"jsonrpc": "2.0", "id": 1, "method": "ping"})


def test_a_started_task_reports_its_result(tmp_path, no_project_scan):
    factory = _scripted_engine_factory(["all done here"])
    server, engines = _coder_server(factory)
    task_id = _started_id(_call(server, "start_coder_task",
                                {"task": "t", "cwd": str(_project(tmp_path))}))
    status = _call(server, "coder_task_status", {"task_id": task_id, "wait_seconds": 20})
    text = _text(status)
    assert f"Coder task {task_id}: done" in text, text
    assert "all done here" in text and "success=True" in text
    assert status["isError"] is False
    engine = engines._engines["stub-model"]
    assert _wait_until(lambda: engine.active_requests == 0)
    listing = _text(_call(server, "coder_task_status", {}))
    assert task_id in listing and "done" in listing


def test_a_started_task_can_be_cancelled(tmp_path, monkeypatch, no_project_scan):
    from localm.plugins.coder import runner as coder_runner
    monkeypatch.setattr(coder_runner, "STOP_GRACE_SECONDS", 0.5)
    gate, entered = threading.Event(), threading.Event()
    factory = _scripted_engine_factory(["done"], gate=gate, entered=entered)
    server, _ = _coder_server(factory)
    try:
        task_id = _started_id(_call(server, "start_coder_task",
                                    {"task": "t", "cwd": str(_project(tmp_path))}))
        assert entered.wait(10)
        running = _text(_call(server, "coder_task_status", {"task_id": task_id}))
        assert f"Coder task {task_id}: running" in running, running
        assert "is being cancelled" in _text(
            _call(server, "cancel_coder_task", {"task_id": task_id}))
        ended = _call(server, "coder_task_status", {"task_id": task_id, "wait_seconds": 20})
    finally:
        gate.set()
    assert f"Coder task {task_id}: cancelled" in _text(ended), _text(ended)
    assert "cancelled by the caller" in _text(ended)
    assert ended["isError"] is True


def test_an_unknown_task_id_is_an_error(tmp_path):
    server, _ = _coder_server(_scripted_engine_factory(["done"]))
    for tool in ("coder_task_status", "cancel_coder_task"):
        result = _call(server, tool, {"task_id": "nope"})
        assert result["isError"] is True and "No coder task" in _text(result)


def test_a_bad_start_is_refused_and_lists_no_task(tmp_path):
    server, _ = _coder_server(_scripted_engine_factory(["done"]))
    result = _call(server, "start_coder_task", {"task": "t", "cwd": str(tmp_path / "missing")})
    assert result["isError"] is True and "not a directory" in _text(result)
    assert "No coder tasks" in _text(_call(server, "coder_task_status", {}))


def test_the_server_stop_cancels_running_tasks(tmp_path, monkeypatch,
                                               no_project_scan):
    import localm.plugins.mcpserver.server as srv
    from localm.plugins.coder import runner as coder_runner
    monkeypatch.setattr(coder_runner, "STOP_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(srv, "_shutdown_hooks", [])
    gate, entered = threading.Event(), threading.Event()
    factory = _scripted_engine_factory(["done"], gate=gate, entered=entered)
    server, _ = _coder_server(factory)
    try:
        task_id = _started_id(_call(server, "start_coder_task",
                                    {"task": "t", "cwd": str(_project(tmp_path))}))
        assert entered.wait(10)
        srv._run_shutdown_hooks()
        status = _text(_call(server, "coder_task_status", {"task_id": task_id}))
    finally:
        gate.set()
    assert f"Coder task {task_id}: cancelled" in status, status


def test_the_client_closing_stdin_cancels_the_running_call(tmp_path, monkeypatch,
                                                          no_project_scan):
    import io
    from localm.plugins.coder import runner as coder_runner
    monkeypatch.setattr(coder_runner, "STOP_GRACE_SECONDS", 0.5)
    gate = threading.Event()
    factory = _scripted_engine_factory(["done"], gate=gate)
    server, _ = _coder_server(factory)
    call = json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                       "params": {"name": "run_coder_task",
                                  "arguments": {"task": "t", "cwd": str(_project(tmp_path))}}})
    out = io.StringIO()
    worker = threading.Thread(target=server.run_stdio, args=(io.StringIO(call + "\n"), out),
                              daemon=True)
    try:
        worker.start()
        worker.join(20)
        assert not worker.is_alive(), "the call ran on after the client closed stdin"
    finally:
        gate.set()
    reply = json.loads(out.getvalue().splitlines()[-1])
    assert "cancelled by the caller" in _text(reply["result"])


def test_a_cancel_that_arrives_before_its_call_is_handled_still_applies(tmp_path):
    server, engines = _coder_server(_scripted_engine_factory(["done"]))
    server._out = object()
    assert server._take_cancel({"jsonrpc": "2.0", "method": "notifications/cancelled",
                                "params": {"requestId": 7}})
    result = _call(server, "run_coder_task", {"task": "t", "cwd": str(_project(tmp_path))},
                   mid=7)
    assert result["isError"] is True
    assert "cancelled by the caller before it started" in _text(result)
    assert engines._engines["stub-model"].calls == []
    again = _call(server, "coder_task_status", {}, mid=7)
    assert again["isError"] is False


_CHILD_WHILE_READING = r"""
import subprocess, sys, threading
from localm.plugins.mcpserver.server import _private_stdin
src = _private_stdin()
threading.Thread(target=src.readline, daemon=True).start()
import time; time.sleep(0.5)
subprocess.run([sys.executable, "-c", "pass"], timeout=20)
print("child started", flush=True)
captured = subprocess.run(
    [sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))"],
    capture_output=True, text=True, timeout=20)
print("captured child read", captured.stdout.strip(), flush=True)
"""


def test_a_child_process_starts_while_the_server_waits_for_input():
    lines = _lines_within(_CHILD_WHILE_READING, 2, 60)
    assert len(lines) >= 1 and "child started" in lines[0], (
        "a child process did not start while the server waited for input", lines)
    assert len(lines) >= 2 and lines[1].strip() == "captured child read ''", lines


def test_start_coder_task_returns_before_the_model_is_loaded(tmp_path, monkeypatch,
                                                             no_project_scan):
    from localm.plugins.mcpserver.server import EngineCache
    real_get = EngineCache.get
    loading = threading.Event()
    release = threading.Event()

    def slow_get(self, requested):
        loading.set()
        release.wait(20)
        return real_get(self, requested)

    monkeypatch.setattr(EngineCache, "get", slow_get)
    server, _ = _coder_server(_scripted_engine_factory(["finished"]))
    started = time.monotonic()
    try:
        task_id = _started_id(_call(server, "start_coder_task",
                                    {"task": "t", "cwd": str(_project(tmp_path))}))
        assert time.monotonic() - started < 2.0
        assert loading.wait(10)
        status = _text(_call(server, "coder_task_status", {"task_id": task_id}))
        assert f"Coder task {task_id}: running" in status and "loading the model" in status
    finally:
        release.set()
    done = _text(_call(server, "coder_task_status", {"task_id": task_id, "wait_seconds": 20}))
    assert f"Coder task {task_id}: done" in done and "finished" in done, done


def _slow_load(monkeypatch):
    """Patch EngineCache.get to hold each load until the returned *release* is
    set; *loading* is set once a load has begun."""
    from localm.plugins.mcpserver.server import EngineCache
    real_get = EngineCache.get
    loading, release = threading.Event(), threading.Event()

    def slow_get(self, requested):
        loading.set()
        release.wait(20)
        return real_get(self, requested)

    monkeypatch.setattr(EngineCache, "get", slow_get)
    return loading, release


def test_a_task_cancelled_while_its_model_loads_ends_before_it_starts(
        tmp_path, monkeypatch, no_project_scan):
    loading, release = _slow_load(monkeypatch)
    server, engines = _coder_server(_scripted_engine_factory(["finished"]))
    try:
        task_id = _started_id(_call(server, "start_coder_task",
                                    {"task": "t", "cwd": str(_project(tmp_path))}))
        assert loading.wait(10)
        reply = _text(_call(server, "cancel_coder_task", {"task_id": task_id}))
        assert "still loading" in reply, reply
    finally:
        release.set()
    done = _call(server, "coder_task_status", {"task_id": task_id, "wait_seconds": 20})
    assert f"Coder task {task_id}: cancelled" in _text(done), _text(done)
    assert "cancelled by the caller before it started" in _text(done)
    assert engines._engines["stub-model"].calls == []


def test_a_task_whose_cancel_cleanup_raises_still_ends(tmp_path, monkeypatch,
                                                       no_project_scan):
    from localm.plugins.coder import runner as coder_runner

    def broken_finish(agent):
        raise RuntimeError("cleanup broke")

    monkeypatch.setattr(coder_runner, "finish_agent", broken_finish)
    loading, release = _slow_load(monkeypatch)
    server, _ = _coder_server(_scripted_engine_factory(["finished"]))
    try:
        task_id = _started_id(_call(server, "start_coder_task",
                                    {"task": "t", "cwd": str(_project(tmp_path))}))
        assert loading.wait(10)
        _call(server, "cancel_coder_task", {"task_id": task_id})
    finally:
        release.set()
    done = _call(server, "coder_task_status", {"task_id": task_id, "wait_seconds": 20})
    assert done["isError"] is True
    assert f"Coder task {task_id}: cancelled" in _text(done), _text(done)
    assert "cleanup broke" in _text(done)


def test_a_background_load_reports_to_its_task_not_to_the_open_call(
        tmp_path, monkeypatch, no_project_scan):
    import localm.plugins.mcpserver.server as srv
    from localm.plugins.mcpserver.server import EngineCache
    from localm.plugins.mcpserver.tools.media_coder import _CoderJob
    real_get = EngineCache.get
    loading, release = threading.Event(), threading.Event()

    def reporting_get(self, requested):
        loading.set()
        release.wait(20)
        srv.report_progress("load progress")
        return real_get(self, requested)

    monkeypatch.setattr(EngineCache, "get", reporting_get)
    to_job: list[str] = []
    real_note = _CoderJob.note_progress

    def note(self, text):
        to_job.append(text)
        real_note(self, text)

    monkeypatch.setattr(_CoderJob, "note_progress", note)
    server, _ = _coder_server(_scripted_engine_factory(["finished"]))
    task_id = _started_id(_call(server, "start_coder_task",
                                {"task": "t", "cwd": str(_project(tmp_path))}))
    assert loading.wait(10)
    open_call: list[str] = []
    monkeypatch.setattr(srv, "_progress_sink", open_call.append)
    release.set()
    done = _call(server, "coder_task_status", {"task_id": task_id, "wait_seconds": 20})
    assert f"Coder task {task_id}: done" in _text(done), _text(done)
    assert "load progress" in to_job, to_job
    assert "load progress" not in open_call, open_call


_STDIN_AFTER = r"""
import os, sys
from localm.plugins.mcpserver.server import _private_stdin
src = _private_stdin()
print(sys.stdin.isatty(), os.isatty(0), repr(sys.stdin.read()), src is not sys.stdin,
      flush=True)
"""


def _lines_within(script: str, count: int, seconds: float) -> list:
    """The first *count* stdout lines of a Python child running *script* with
    its stdin a pipe this process keeps open, read for up to *seconds*. The
    child and its own children are then killed."""
    import subprocess
    import sys

    import psutil
    proc = subprocess.Popen([sys.executable, "-c", script],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    lines: list = []
    reader = threading.Thread(target=lambda: lines.extend(proc.stdout.readlines()),
                              daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + seconds
        while len(lines) < count and time.monotonic() < deadline and reader.is_alive():
            time.sleep(0.1)
        return list(lines[:count])
    finally:
        try:
            for child in psutil.Process(proc.pid).children(recursive=True):
                child.kill()
        except psutil.NoSuchProcess:
            pass
        proc.stdin.close()
        proc.kill()
        proc.wait(30)


def test_the_server_stdin_is_an_empty_input_that_is_not_a_terminal():
    lines = _lines_within(_STDIN_AFTER, 1, 60)
    assert lines and lines[0].split() == ["False", "False", "''", "True"], lines


def test_a_stdin_that_is_not_fd_0_is_left_alone(monkeypatch):
    import os
    import sys
    import localm.plugins.mcpserver.server as srv

    class _Other:
        encoding = "utf-8"

        def fileno(self):
            return 7

    other = _Other()
    touched: list = []

    def dup(fd):
        touched.append(("dup", fd))
        raise OSError("not a real descriptor")

    monkeypatch.setattr(sys, "stdin", other)
    monkeypatch.setattr(os, "dup", dup)
    monkeypatch.setattr(os, "dup2", lambda *a: touched.append(("dup2", a)))
    assert srv._private_stdin() is other
    assert touched == []


def test_a_caller_cancel_names_itself_when_the_run_fails_while_winding_down(
        monkeypatch, caplog):
    import logging

    from localm.plugins.coder import runner as coder_runner
    released, ended = threading.Event(), threading.Event()

    class _Agent:
        turns = total_tokens = 0
        denied_unconfirmed = ()

        def cancel(self, reason):
            self.reason = reason

    def run_single_task(agent, task, typed):
        released.wait(10)
        raise RuntimeError("broke while winding down")

    monkeypatch.setattr(coder_runner, "run_single_task", run_single_task)
    monkeypatch.setattr(coder_runner, "end_background_jobs", lambda agent: [])
    monkeypatch.setattr(coder_runner, "finish_agent", lambda agent: None)
    monkeypatch.setattr(coder_runner, "STOP_GRACE_SECONDS", 0.1)
    cancel = threading.Event()
    cancel.set()
    with caplog.at_level(logging.WARNING):
        result = coder_runner.run_task_with_timeout(
            _Agent(), "t", None, on_finished=ended.set, requested_timeout=None,
            cancel=cancel)
        assert "cancelled by the caller" in result.response
        released.set()
        assert ended.wait(10)
        for _ in range(100):
            if any("winding down" in r.getMessage() for r in caplog.records):
                break
            time.sleep(0.05)
    lines = [r.getMessage() for r in caplog.records if "winding down" in r.getMessage()]
    assert lines and lines[0].startswith("coder task cancelled by the caller, then failed"), lines
    assert "timeout" not in lines[0], lines


def test_prints_during_shutdown_never_reach_the_protocol_stream(monkeypatch):
    import io
    import sys

    import localm.plugins.mcpserver.server as srv
    from localm.plugins.coder.display import print_warning

    protocol = io.StringIO()
    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                          "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                     "clientInfo": {"name": "t", "version": "0"}}})
    monkeypatch.setattr(sys, "stdin", io.StringIO(request + "\n"))
    monkeypatch.setattr(sys, "stdout", protocol)
    monkeypatch.setattr(srv, "_redirect_consoles_to_stderr", lambda: None)
    monkeypatch.setattr(srv, "build_tools", lambda *a, **k: {})
    monkeypatch.setattr(srv.EngineCache, "unload_all",
                        lambda self: print_warning("printed while unloading"))
    srv.on_shutdown(lambda: print("printed by a shutdown hook"))
    try:
        srv.serve_stdio(model="chat-a")
    finally:
        srv._shutdown_hooks.clear()
    lines = [line for line in protocol.getvalue().splitlines() if line.strip()]
    assert lines, "the initialize reply never arrived"
    for line in lines:
        json.loads(line)


class _Script:
    """A stdin that yields each line once the event before it is set, then
    ends once *done* is set."""

    def __init__(self, steps, done):
        self._steps, self._done = steps, done

    def __iter__(self):
        for ready, line in self._steps:
            if ready is not None:
                assert ready.wait(10), "a step of the script never became ready"
            yield line
        self._done.wait(30)


def test_the_server_answers_other_requests_while_run_coder_task_runs(
        tmp_path, no_project_scan):
    gate, entered = threading.Event(), threading.Event()
    server, _ = _coder_server(_scripted_engine_factory(["done"], gate=gate, entered=entered))
    call = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                       "params": {"name": "run_coder_task",
                                  "arguments": {"task": "t", "cwd": str(_project(tmp_path))}}})
    ping = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"})
    status = json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call",
                         "params": {"name": "coder_task_status", "arguments": {}}})
    replies: dict = {}
    got = {10: threading.Event(), 11: threading.Event(), 9: threading.Event()}

    class _Out:
        def write(self, text):
            for line in text.splitlines():
                msg = json.loads(line)
                if msg.get("id") in got:
                    replies[msg["id"]] = msg
                    got[msg["id"]].set()

        def flush(self):
            pass

    stdin = _Script([(None, call + "\n"), (entered, ping + "\n"), (None, status + "\n")],
                    got[9])
    worker = threading.Thread(target=server.run_stdio, args=(stdin, _Out()), daemon=True)
    worker.start()
    try:
        assert got[10].wait(10), "ping was not answered while the task ran"
        assert got[11].wait(10), "coder_task_status was not answered while the task ran"
        assert not got[9].is_set()
    finally:
        gate.set()
    assert got[9].wait(20), "the coder task never answered"
    assert replies[10]["result"] == {}
    assert replies[11]["result"]["isError"] is False
    assert "done" in _text(replies[9]["result"])
    worker.join(10)
    assert not worker.is_alive()


def test_the_loop_waits_for_a_running_coder_task_when_stdin_ends(tmp_path, no_project_scan):
    gate, entered = threading.Event(), threading.Event()
    server, _ = _coder_server(_scripted_engine_factory(["done"], gate=gate, entered=entered))
    call = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                       "params": {"name": "run_coder_task",
                                  "arguments": {"task": "t", "cwd": str(_project(tmp_path))}}})
    lines: list = []

    class _Out:
        def write(self, text):
            lines.append(text)

        def flush(self):
            pass

    returned = threading.Event()

    def run():
        server.run_stdio(_Script([(None, call + "\n")], entered), _Out())
        returned.set()

    threading.Thread(target=run, daemon=True).start()
    assert entered.wait(10)
    assert not returned.wait(0.5), "the loop returned while the coder task still ran"
    gate.set()
    assert returned.wait(20)
    assert any('"id": 9' in line for line in lines)


def _stoppable_engine_factory(entered, stopped, release):
    """The scripted stub engine, whose reply waits until the coder's stop
    check says stop (then sets *stopped*) or *release* is set."""
    from localm.inference.backends.base import stream_stop_requested
    base = _scripted_engine_factory(["done"])

    def factory(model_name):
        engine = base(model_name)

        def chat_stream(messages, **kw):
            def pieces():
                entered.set()
                while not release.is_set():
                    if stream_stop_requested():
                        stopped.set()
                        return
                    time.sleep(0.02)
                yield "done"
            return pieces()

        engine.chat_stream.side_effect = chat_stream
        return engine

    factory.loads = base.loads
    return factory


def test_a_loop_that_fails_cancels_the_running_coder_task(tmp_path, no_project_scan):
    entered, stopped, release = threading.Event(), threading.Event(), threading.Event()
    server, _ = _coder_server(_stoppable_engine_factory(entered, stopped, release))
    call = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                       "params": {"name": "run_coder_task",
                                  "arguments": {"task": "t", "cwd": str(_project(tmp_path))}}})
    ping = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"})

    class _Out:
        def write(self, text):
            if '"id": 10' in text:
                raise OSError("the protocol stream broke")

        def flush(self):
            pass

    returned, raised = threading.Event(), []

    def run():
        try:
            server.run_stdio(_Script([(None, call + "\n"), (entered, ping + "\n")],
                                     threading.Event()), _Out())
        except OSError as e:
            raised.append(e)
        returned.set()

    threading.Thread(target=run, daemon=True).start()
    try:
        assert entered.wait(10)
        assert returned.wait(20), "the loop waited for a coder task nothing cancelled"
        assert stopped.is_set()
        assert raised and "protocol stream broke" in str(raised[0])
    finally:
        release.set()


def test_a_run_that_ended_before_its_cancel_was_seen_keeps_its_result():
    from localm.plugins.coder.runner import _wait_for_worker
    worker = threading.Thread(target=lambda: None)
    worker.start()
    worker.join()
    cancel = threading.Event()
    cancel.set()
    assert _wait_for_worker(worker, None, cancel, None, 60.0) is None


@pytest.mark.parametrize("mid", [None, [1], {"a": 1}, True, 1.5], ids=repr)
def test_a_request_whose_id_is_not_a_string_or_integer_is_an_invalid_request(mid):
    from unittest.mock import MagicMock

    from localm.plugins.mcpserver.server import MCPStdioServer, _text_result
    handler = MagicMock(return_value=_text_result("ran"))
    server = MCPStdioServer({"t": {"description": "t", "inputSchema": {"type": "object"},
                                   "handler": handler}})
    server._out = object()
    reply = server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call",
                           "params": {"name": "t", "arguments": {}}})
    assert reply is not None and reply["id"] is None
    assert reply["error"]["code"] == -32600
    handler.assert_not_called()
    assert server._inflight == {}


@pytest.mark.parametrize("mid", ["a", 7, 0], ids=repr)
def test_a_request_with_a_string_or_integer_id_is_answered_with_it(mid):
    from localm.plugins.mcpserver.server import MCPStdioServer, _text_result
    server = MCPStdioServer({"t": {"description": "t", "inputSchema": {"type": "object"},
                                   "handler": lambda args: _text_result("ran")}})
    server._out = object()
    reply = server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call",
                           "params": {"name": "t", "arguments": {}}})
    assert reply["id"] == mid
    assert reply["result"]["content"][0]["text"] == "ran"


def test_a_message_without_an_id_is_a_notification_and_gets_no_reply():
    from localm.plugins.mcpserver.server import MCPStdioServer
    server = MCPStdioServer({})
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
