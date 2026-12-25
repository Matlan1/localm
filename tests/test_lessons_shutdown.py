# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stop finishes, or cleanly skips, the lessons the closing coder sessions are
distilling before it unloads the model: no model call is cut mid-reply."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Any, cast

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


pytestmark = pytest.mark.usefixtures("close_coder_sessions")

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
    agent_session._abandoning.clear()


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


def _dir(path):
    path.mkdir(exist_ok=True)
    return path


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
                   if "each is skipped unless it finishes first" in r.getMessage()]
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


def test_a_model_already_gone_at_the_stop_is_a_named_skip_not_a_warning(
        tmp_path, monkeypatch, caplog, capsys):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    for backend in (_Backend(fail=True), _EmptyBackend()):
        with TestClient(app) as client:
            sess, store = _session(client, app, tmp_path, backend)
            MEDIA_CLOSING.set()
            try:
                caplog.clear()
                with caplog.at_level(logging.INFO):
                    coder_sessions.close_all_for_exit(lesson_timeout_s=2)
            finally:
                MEDIA_CLOSING.clear()

            assert _lessons(store) == [], type(backend).__name__
            assert any("was not written" in r.getMessage() and r.levelno == logging.INFO
                       for r in caplog.records), type(backend).__name__
            assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
            assert "reflection skipped" not in capsys.readouterr().out
            _ = sess


class _EmptyBackend(_Backend):
    def chat(self, messages, **_kw):
        self.calls += 1
        return ""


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


def _live_exit_steps(tmp_path, monkeypatch, client, app):
    from types import SimpleNamespace

    from localm import jobmanager
    from localm.media import comfy_client
    from localm.plugins.coder import background

    child = SimpleNamespace(poll=lambda: None)
    job = SimpleNamespace(status="running", _proc=child)
    manager = SimpleNamespace(_lock=threading.RLock(), _jobs={"j": job})
    monkeypatch.setattr(jobmanager, "_MANAGERS", [manager])
    monkeypatch.setattr(background, "_registry",
                        SimpleNamespace(running=lambda: [object()]))
    monkeypatch.setattr(comfy_client, "_spawned_procs", {"http://x": object()})
    busy = _Busy("busy-model", [])
    monkeypatch.setattr(hs, "_engines", {"busy-model": busy})
    _open_session(client, app, _dir(tmp_path / "p"))
    residency.unregister_cancel("busy-model", busy.cancelled)


def test_the_stop_reply_counts_every_step_that_runs_before_the_unload(
        tmp_path, monkeypatch):
    from localm import jobmanager
    from localm.media import comfy_client
    from localm.plugins.coder import background

    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    with TestClient(app) as client:
        _live_exit_steps(tmp_path, monkeypatch, client, app)
        per_step = {
            "terminate_children_for_exit": jobmanager.exit_budget_s(),
            "terminate_all_for_exit": background.exit_budget_s(),
            "close_all_for_exit": coder_sessions.exit_extra_wait_s(),
            "stop_all_spawned_comfy": comfy_client.exit_budget_s(),
            "_cancel_generations_for_exit": hs._generation_clear_wait_s(),
        }
        assert set(per_step) == set(instances.counted_steps())
        assert all(v > 0 for v in per_step.values()), per_step
        assert instances.extra_wait_s() == pytest.approx(sum(per_step.values()))
        reply = type("R", (), {"json": staticmethod(
            lambda: {"exit_wait_s": instances.extra_wait_s()})})()
        waited = instances.shutdown_wait(reply)

    in_base = 0.25 + coder_sessions._EXIT_CLOSE_BUDGET_S
    assert in_base <= instances.STOP_TIMEOUT_S
    assert waited >= instances.STOP_TIMEOUT_S + sum(per_step.values())


def test_a_step_added_to_the_teardown_without_a_counted_wait_fails_here():
    import ast
    import importlib
    import inspect

    # A step is counted when its module is loaded.
    importlib.import_module("localm.plugins.coder.background")
    tree = ast.parse(inspect.getsource(hs._shutdown_teardown))
    stop = None
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and "_engines" in ast.dump(node.iter):
            stop = node.lineno
            break
    assert stop is not None, "the engine unload loop moved"
    steps = {alias.name for node in ast.walk(tree)
             if isinstance(node, ast.ImportFrom) and node.lineno < stop
             for alias in node.names}
    free = {"MEDIA_CLOSING", "instances", "logger"}
    assert steps - free <= set(instances.counted_steps()), (
        steps - free - set(instances.counted_steps()))
    assert "_cancel_generations_for_exit" in instances.counted_steps()


def test_a_session_closing_after_the_lessons_were_abandoned_starts_none(
        tmp_path, monkeypatch, caplog):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend()
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)
        agent_session.abandon_reflections()
        MEDIA_CLOSING.set()
        try:
            with caplog.at_level(logging.INFO):
                sess.close()
        finally:
            MEDIA_CLOSING.clear()
            agent_session._abandoning.clear()

        assert backend.calls == 0
        assert _lessons(store) == []
        assert any("was not written" in r.getMessage() for r in caplog.records)


def test_a_generation_cancelled_by_the_stop_is_not_logged_as_an_error(caplog):
    from localm.inference.http_server import _complete
    from tests.test_stream_disconnect_cancel import _MSG, _LockingEngine

    async def scenario():
        eng = _LockingEngine()
        task = asyncio.ensure_future(
            _complete(cast(Any, eng), _MSG, "lock-model", asyncio.Semaphore(1),
                      request=None,
                      max_tokens=0))
        deadline = time.monotonic() + 3
        while not eng.inference_lock.locked() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert residency.cancel_all("lock-model") == 1
        await asyncio.wait_for(task, timeout=5)

    with caplog.at_level(logging.DEBUG):
        asyncio.run(scenario())

    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], [
        r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("cancelled by the server" in r.getMessage() for r in caplog.records)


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
    monkeypatch.setattr(instances, "EXIT_GENERATION_CLEAR_S", 0.1)
    try:
        with caplog.at_level(logging.INFO):
            hs._cancel_generations_for_exit()
    finally:
        residency.unregister_cancel("stuck-model", engine.cancelled)

    assert engine.cancelled.is_set()
    assert any("stuck-model" in r.getMessage() and r.levelno == logging.INFO
               for r in caplog.records)


def _wait_reflections_done(timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while agent_session._live_reflections() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not agent_session._live_reflections()


def test_a_session_closed_directly_is_not_closed_again_by_the_stop(
        tmp_path, monkeypatch, caplog):
    """A session closed with close() stays in its manager; the stop's sweep
    must not close it a second time: no second lesson, no write to the closed
    audit file, no warning."""
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend()
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)
        log = sess.audit_log_path()
        assert log is not None
        sess.close()
        _wait_reflections_done()
        assert backend.calls == 1 and len(_lessons(store)) == 1

        MEDIA_CLOSING.set()
        try:
            caplog.clear()
            with caplog.at_level(logging.INFO):
                coder_sessions.close_all_for_exit(lesson_timeout_s=2)
        finally:
            MEDIA_CLOSING.clear()
            agent_session._abandoning.clear()

        assert backend.calls == 1, "the stop distilled a lesson for a closed session"
        assert len(_lessons(store)) == 1
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING], [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
        ended = [ln for ln in log.read_text(encoding="utf-8").splitlines()
                 if '"session ended"' in ln]
        assert len(ended) == 1


def test_a_second_close_of_a_session_does_nothing(tmp_path, monkeypatch, caplog):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    backend = _Backend()
    with TestClient(app) as client:
        sess, store = _session(client, app, tmp_path, backend)
        with caplog.at_level(logging.INFO):
            sess.close()
            _wait_reflections_done()
            sess.close()
            sess.agent.close()
            _wait_reflections_done()
        assert backend.calls == 1 and len(_lessons(store)) == 1
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_an_audit_log_closes_once_and_a_real_write_failure_still_warns(
        tmp_path, monkeypatch, caplog):
    from localm import audit

    monkeypatch.setattr(audit, "_SESSIONS_DIR", tmp_path / "sessions")
    log = audit.AuditLog(label="x", session_id="once")
    with caplog.at_level(logging.INFO):
        log.close()
        log.close()
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert sum('"session ended"' in ln for ln in lines) == 1

    # A write after the close is still a failed write and still says so.
    log.notice("late", "written after the close")
    assert [r for r in caplog.records if r.levelno == logging.WARNING
            and "audit log write failed" in r.getMessage()]


def test_a_close_that_failed_before_the_audit_closed_is_retried(
        tmp_path, monkeypatch):
    app, _home = _coder_app(tmp_path, monkeypatch)
    monkeypatch.setattr(hs, "_engine", None)
    with TestClient(app) as client:
        sess, _store = _session(client, app, tmp_path, _Backend())
        sess.agent._episodic = False
        log = sess.audit_log_path()
        assert log is not None
        real = sess.persist_checkpoint
        monkeypatch.setattr(sess, "persist_checkpoint",
                            lambda: (_ for _ in ()).throw(OSError("disk")))
        with pytest.raises(OSError):
            sess.close()
        assert '"session ended"' not in log.read_text(encoding="utf-8")

        monkeypatch.setattr(sess, "persist_checkpoint", real)
        sess.close()
        assert '"session ended"' in log.read_text(encoding="utf-8")
