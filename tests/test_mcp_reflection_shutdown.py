# SPDX-License-Identifier: AGPL-3.0-or-later
"""`localm mcp` shutdown: a coder lesson still being distilled when the client
closes stdin is waited for and stored, or skipped by name after the budget, and
the unload that follows is logged as the stop, never as a worker failure."""

from __future__ import annotations

import logging
import sys
import threading
import time

import pytest
from fastapi.testclient import TestClient

import localm.plugins.mcpserver.server as server
from localm.inference import http_server as hs
from localm.inference.backends.gguf import GgufBackend
from localm.inference.backends.llamacpp._slots import UNLOADED_MESSAGE
from localm.plugins.coder.agent import session as agent_session
from localm.vram import MEDIA_CLOSING, PROCESS_ENDING
from tests.test_coder_sessions_closed_on_exit import _coder_app
from tests.test_lessons_shutdown import _Backend, _lessons, _session


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


@pytest.fixture(autouse=True)
def _clean():
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    yield
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    agent_session.abandon_reflections()
    agent_session._abandoning.clear()


def _serve(monkeypatch, at_stdin_close, at_unload=None) -> None:
    """Run serve_stdio with *at_stdin_close* as the client's last act and
    *at_unload* run where the engines unload. The GUI's session manager module is
    not loaded in the `localm mcp` process, so it is hidden here too."""
    monkeypatch.delitem(sys.modules, "localm.plugins.coder.sessions", raising=False)
    def _run(self, stdin=None, stdout=None):
        at_stdin_close()

    monkeypatch.setattr(server.MCPStdioServer, "run_stdio", _run)
    monkeypatch.setattr(server, "_redirect_consoles_to_stderr", lambda: None)
    monkeypatch.setattr(server, "build_tools", lambda *a, **k: {})
    monkeypatch.setattr(server, "_private_stdin", lambda: None)
    monkeypatch.setattr(server.EngineCache, "unload_all",
                        lambda self: at_unload() if at_unload else None)
    server.serve_stdio(model="chat-a")


def _start_lesson(sess, backend) -> None:
    """Close the session the way the end of a run does, then wait until the
    lesson's model call is running."""
    sess.close()
    assert backend.started.wait(10), "the lesson never started"


def test_a_lesson_running_at_stdin_close_is_waited_for_and_stored(
        tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend(delay=0.5)
    stored_at_unload = []
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)

        _serve(monkeypatch, lambda: _start_lesson(sess, backend),
               at_unload=lambda: stored_at_unload.append(len(_lessons(store))))

        assert stored_at_unload == [1], "the models unloaded before the lesson was stored"
        assert len(_lessons(store)) == 1


def test_a_lesson_past_the_budget_is_skipped_by_name_with_no_error(
        tmp_path, monkeypatch, caplog):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(server, "_SHUTDOWN_LESSON_BUDGET_S", 0.3)
    gate = threading.Event()
    backend = _Backend(gate=gate, fail=True)
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)
        with caplog.at_level(logging.DEBUG):
            t0 = time.monotonic()
            _serve(monkeypatch, lambda: _start_lesson(sess, backend),
                   at_unload=gate.set)
            took = time.monotonic() - t0
            deadline = time.monotonic() + 5
            while agent_session._live_reflections() and time.monotonic() < deadline:
                time.sleep(0.02)

        assert took < 5, "a lesson that would not finish held the shutdown"
        assert _lessons(store) == []
        skipped = [r for r in caplog.records
                   if "each is skipped unless it finishes first" in r.getMessage()]
        assert len(skipped) == 1 and skipped[0].levelno == logging.INFO
        assert sess.checkpoint_id in skipped[0].getMessage()
        assert [r.getMessage() for r in caplog.records
                if r.levelno >= logging.WARNING] == []


def test_a_session_closing_after_the_shutdown_began_starts_no_lesson(
        tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend()
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)
        agent_session.abandon_reflections()
        PROCESS_ENDING.set()

        sess.close()

        assert backend.calls == 0
        assert agent_session._live_reflections() == []
        assert _lessons(store) == []


def test_the_shutdown_marks_the_process_as_ending_before_the_unload(monkeypatch):
    seen = []
    _serve(monkeypatch, lambda: None, at_unload=lambda: seen.append(PROCESS_ENDING.is_set()))
    assert seen == [True]


class _CutRunner:
    """A model worker whose generation the unload aborts."""

    def __init__(self, message: str):
        self.message = message

    def chat_stream(self, **_kwargs):
        yield "partial"
        raise RuntimeError(self.message)

    def shutdown(self, *a, **k):
        pass


def _cut_generation(message: str) -> GgufBackend:
    b = GgufBackend("does-not-exist.gguf", n_ctx=512)
    b._loaded = True
    b._runner = _CutRunner(message)
    return b


def _drive(backend: GgufBackend) -> None:
    with pytest.raises(RuntimeError):
        list(backend.chat_stream([{"role": "user", "content": "hi"}], max_tokens=8))


def test_an_unload_during_shutdown_is_logged_as_the_stop_not_an_error(caplog):
    PROCESS_ENDING.set()
    with caplog.at_level(logging.DEBUG, logger="localm"):
        _drive(_cut_generation(UNLOADED_MESSAGE))
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
    stop = [r for r in caplog.records if r.levelno == logging.INFO
            and "shutdown unloading the model" in r.getMessage()]
    assert len(stop) == 1


def test_an_unload_outside_shutdown_is_still_a_worker_failure(caplog):
    with caplog.at_level(logging.DEBUG, logger="localm"):
        _drive(_cut_generation(UNLOADED_MESSAGE))
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "worker failure during generation" in errors[0].getMessage()


def test_another_worker_failure_during_shutdown_is_still_an_error(caplog):
    PROCESS_ENDING.set()
    with caplog.at_level(logging.DEBUG, logger="localm"):
        _drive(_cut_generation("the native sampler faulted"))
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "worker failure during generation" in errors[0].getMessage()
