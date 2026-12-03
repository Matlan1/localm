# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stop finishes, or cleanly skips, the lessons the closing coder sessions are
distilling before it unloads the model: no model call is cut mid-reply."""

from __future__ import annotations

import json
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

from localm import instances
from localm.audit import SessionMode
from localm.inference import http_server as hs, residency
from localm.plugins.coder import sessions as coder_sessions
from localm.plugins.coder.agent import session as agent_session
from localm.plugins.coder.episodes import EpisodeStore
from localm.vram import MEDIA_CLOSING, PROCESS_ENDING
from tests.test_coder_sessions_closed_on_exit import _coder_app, _open_session

_LESSON = json.dumps({"summary": "s", "what_worked": "w", "what_failed": "f",
                      "lesson": "write the lesson before the model goes"})


@pytest.fixture(autouse=True)
def _clean():
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    yield
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    agent_session.abandon_reflections()


class _Backend:
    """The model: answers the reflection after *delay* seconds, or when *gate* opens."""

    def __init__(self, delay: float = 0.0, gate: threading.Event | None = None,
                 fail: bool = False):
        self.delay, self.gate, self.fail = delay, gate, fail
        self.calls = 0
        self.started = threading.Event()

    def chat(self, messages, **_kw):
        self.calls += 1
        self.started.set()
        if self.gate is not None:
            self.gate.wait(30)
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("the model was unloaded under this reply")
        return _LESSON


def _session(client, app, tmp_path, backend, mode=None):
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    sess = _open_session(client, app, proj)
    agent = sess.agent
    store = EpisodeStore(proj, root=tmp_path / "episodes")
    agent._episodic = True
    agent._episode_store = store
    agent._had_any_failure = True
    agent.reflect_in_background = True
    agent.backend = backend
    if mode is not None:
        agent.mode = mode
    return sess, store


def _lessons(store) -> list:
    return store.path.read_text(encoding="utf-8").splitlines() if store.path.exists() else []


def test_the_stop_waits_for_a_lesson_that_finishes_in_time(tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend(delay=0.4)
    with TestClient(app) as client:
        _sess, store = _session(client, app, tmp_path, backend)

        coder_sessions.close_all_for_exit()

        assert backend.calls == 1
        assert len(_lessons(store)) == 1, "the stop returned before the lesson was written"


def test_a_lesson_that_cannot_finish_is_skipped_and_named_not_an_error(
        tmp_path, monkeypatch, caplog):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    gate = threading.Event()
    backend = _Backend(gate=gate)
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)
        with caplog.at_level(logging.DEBUG):
            t0 = time.monotonic()
            coder_sessions.close_all_for_exit(timeout_s=2, lesson_timeout_s=0.3)
            took = time.monotonic() - t0
            assert backend.started.is_set()
            assert took < 1.5, "a hung distillation held the stop"
            gate.set()
            deadline = time.monotonic() + 5
            while agent_session._live_reflections() and time.monotonic() < deadline:
                time.sleep(0.02)

        assert _lessons(store) == [], "a lesson was written after the stop skipped it"
        skipped = [r for r in caplog.records
                   if "skipped, not written" in r.getMessage()]
        assert skipped and skipped[0].levelno == logging.INFO
        assert sess.checkpoint_id in skipped[0].getMessage()
        assert any("was not written" in r.getMessage() and r.levelno == logging.INFO
                   for r in caplog.records)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                    and ("lesson" in r.getMessage().lower()
                         or "reflection" in r.getMessage().lower())]


def test_a_reply_that_fails_after_the_skip_is_a_skip_not_a_warning(
        tmp_path, monkeypatch, capsys, caplog):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    gate = threading.Event()
    backend = _Backend(gate=gate, fail=True)
    with TestClient(app) as client:
        _sess, store = _session(client, app, tmp_path, backend)
        with caplog.at_level(logging.INFO):
            coder_sessions.close_all_for_exit(timeout_s=2, lesson_timeout_s=0.2)
            gate.set()
            deadline = time.monotonic() + 5
            while agent_session._live_reflections() and time.monotonic() < deadline:
                time.sleep(0.02)

        assert _lessons(store) == []
        assert "reflection skipped" not in capsys.readouterr().out
        assert any("was not written" in r.getMessage() for r in caplog.records)


def test_privacy_mode_writes_no_lesson_and_starts_no_reflection(tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend()
    with TestClient(app) as client:
        _sess, store = _session(client, app, tmp_path, backend, mode=SessionMode.PRIVACY)

        coder_sessions.close_all_for_exit()

        assert backend.calls == 0
        assert _lessons(store) == []
        assert agent_session._live_reflections() == []


def test_several_sessions_distil_together_inside_one_budget(tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backends = [_Backend(delay=0.5) for _ in range(3)]
    stores = []
    with TestClient(app) as client:
        for i, backend in enumerate(backends):
            proj = tmp_path / f"p{i}"
            proj.mkdir()
            sess = _open_session(client, app, proj)
            agent = sess.agent
            store = EpisodeStore(proj, root=tmp_path / "episodes")
            agent._episodic, agent._episode_store = True, store
            agent._had_any_failure, agent.reflect_in_background = True, True
            agent.backend = backend
            stores.append(store)

        t0 = time.monotonic()
        coder_sessions.close_all_for_exit()
        took = time.monotonic() - t0

        assert [len(_lessons(s)) for s in stores] == [1, 1, 1]
        assert took < 1.4, "the lessons were distilled one after another"


def test_the_stop_budgets_fit_inside_the_stop_timeout():
    assert (coder_sessions._EXIT_CLOSE_BUDGET_S + coder_sessions._EXIT_LESSON_BUDGET_S
            + hs._EXIT_GENERATION_CLEAR_S) < instances.STOP_TIMEOUT_S


class _Busy:
    loaded = True
    unloading = False

    def __init__(self, name, order):
        self.name, self.order = name, order
        self.active_requests = 1
        self.cancelled = threading.Event()
        residency.register_cancel(name, self.cancelled)

    def unload(self):
        self.order.append(("unload", self.name, self.cancelled.is_set(),
                           self.active_requests))
        self.loaded = False

    def finish_when_cancelled(self):
        self.cancelled.wait(5)
        self.active_requests = 0


def test_the_teardown_cancels_a_running_generation_before_it_unloads(monkeypatch):
    order: list = []
    engine = _Busy("busy-model", order)
    worker = threading.Thread(target=engine.finish_when_cancelled, daemon=True)
    worker.start()
    monkeypatch.setattr(hs, "_engines", {"busy-model": engine})
    monkeypatch.setattr(hs, "_engine", None)
    try:
        hs._shutdown_teardown()
    finally:
        residency.unregister_cancel("busy-model", engine.cancelled)
        worker.join(5)

    assert order == [("unload", "busy-model", True, 0)], order


def test_the_teardown_unloads_only_after_the_lessons_are_settled(monkeypatch):
    order: list = []

    class _Idle:
        loaded = True
        active_requests = 0

        def unload(self):
            order.append("unload")

    monkeypatch.setattr(hs, "_engines", {"m": _Idle()})
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(coder_sessions, "close_all_for_exit",
                        lambda *a, **k: order.append("lessons") or 0)

    hs._shutdown_teardown()

    assert order == ["lessons", "unload"]


def test_a_cancel_that_does_not_clear_is_logged_and_the_stop_goes_on(
        monkeypatch, caplog):
    order: list = []
    engine = _Busy("stuck-model", order)
    monkeypatch.setattr(hs, "_engines", {"stuck-model": engine})
    monkeypatch.setattr(hs, "_EXIT_GENERATION_CLEAR_S", 0.1)
    try:
        with caplog.at_level(logging.INFO):
            hs._cancel_generations_for_exit()
    finally:
        residency.unregister_cancel("stuck-model", engine.cancelled)

    assert engine.cancelled.is_set()
    assert any("stuck-model" in r.getMessage() and r.levelno == logging.INFO
               for r in caplog.records)
