# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stop sequence ends in order: no model load starts once the stop has begun,
and every audit record a coder run writes lands before its audit file closes."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Any, cast

import pytest
from fastapi import HTTPException

from localm.inference import http_server as hs, switch_admission
from localm.vram import MEDIA_CLOSING, PROCESS_ENDING
from tests.test_coder_sessions_closed_on_exit import (_audit_records, _coder_app,
                                                      _open_session)


pytestmark = pytest.mark.usefixtures("close_coder_sessions")


@pytest.fixture(autouse=True)
def _loads_allowed():
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()
    yield
    MEDIA_CLOSING.clear()
    PROCESS_ENDING.clear()


def test_no_load_starts_while_the_process_is_stopping():
    built = []

    def factory(name):
        built.append(name)
        raise AssertionError("an engine was built while the process was stopping")

    MEDIA_CLOSING.set()
    with pytest.raises(HTTPException) as err:
        asyncio.run(hs.switch_engine("some-model", factory))

    assert err.value.status_code == 503
    assert "stopping" in str(err.value.detail)
    assert built == []


def test_loads_stay_refused_from_before_the_teardown_to_the_exit(monkeypatch):
    seen = {}

    def teardown(**_kw):
        seen["teardown"] = _refused()
        MEDIA_CLOSING.clear()  # what the decorator does when a teardown returns

    def flush():
        seen["flush"] = _refused()

    monkeypatch.setattr(hs, "_shutdown_teardown", teardown)
    monkeypatch.setattr("localm.debuglog.flush_log_handlers", flush)
    monkeypatch.setattr(os, "_exit", lambda _code: seen.setdefault("exit", _refused()))

    hs._do_shutdown()

    assert seen == {"teardown": True, "flush": True, "exit": True}
    assert not PROCESS_ENDING.is_set(), "a stubbed exit left the stop flag set"


def _refused() -> bool:
    try:
        hs._refuse_while_stopping()
    except HTTPException:
        return True
    return False


def test_every_session_is_told_to_stop_before_the_first_is_waited_on(monkeypatch):
    from localm.plugins.coder import sessions as coder_sessions

    order = []

    class _S:
        def __init__(self, n):
            self.id = n

        def stop(self):
            order.append(("stop", self.id))

        def close(self):
            order.append(("close", self.id))

    manager = coder_sessions.SessionManager()
    sessions: Any = manager._sessions
    sessions.update({"a": _S("a"), "b": _S("b"), "c": _S("c")})

    coder_sessions.close_all_for_exit(timeout_s=10)

    stops = [i for i, e in enumerate(order) if e[0] == "stop"]
    closes = [i for i, e in enumerate(order) if e[0] == "close"]
    assert len(stops) == 3 and len(closes) == 3
    assert max(stops) < min(closes), order


class _Engine:
    def __init__(self, loaded):
        self.loaded = loaded
        self.unloading = False
        self.model_path = None
        self.placement_heal = hs.PlacementHeal(frozenset(), False, True, 0.0)


def _probe():
    return switch_admission.VramProbe(free=20 * 1024 ** 3, probe_ok=True,
                                      process_scoped=False, shortfall=(),
                                      shares_adaptive=False)


def test_a_placement_upgrade_is_not_judged_on_an_engine_that_is_already_unloaded():
    needed = 10 * 1024 ** 3
    loop = asyncio.new_event_loop()
    try:
        loaded = loop.run_until_complete(hs._placement_recheck_fits(
            loop, "m", _Engine(True), _probe(), needed))
        gone = loop.run_until_complete(hs._placement_recheck_fits(
            loop, "m", _Engine(False), _probe(), needed))
    finally:
        loop.close()

    assert loaded is True, "control: a loaded engine with the VRAM free fits"
    assert gone is False


def test_a_stopped_run_writes_its_last_audit_records_before_the_file_closes(
        tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    app, home = _coder_app(tmp_path, monkeypatch)
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(hs, "_engine", None)

    with TestClient(app) as client:
        sess = _open_session(client, app, proj)
        checkpoint_id = sess.checkpoint_id
        agent = sess.agent

        def _run():
            while not agent._stop_requested:
                time.sleep(0.01)
            time.sleep(0.3)
            agent._audit.notice("late", "written after the stop was seen")

        sess._thread = threading.Thread(target=_run, daemon=True)
        sess._thread.start()

        sess.close()

        records = _audit_records(home, checkpoint_id)
        kinds = [r for r in records if '"late"' in r]
        assert kinds, "the record the stopped run wrote was lost"
        assert '"session ended"' in records[-1]
        assert records.index(kinds[0]) < len(records) - 1


def test_a_run_that_outlasts_the_wait_is_reported(tmp_path, monkeypatch, caplog):
    from localm.plugins.coder import sessions as coder_sessions

    release = threading.Event()
    thread = threading.Thread(target=release.wait, args=(30,), daemon=True)
    thread.start()

    class _Stub:
        id = "stub"
        _thread = thread

    monkeypatch.setattr(coder_sessions, "_RUN_END_WAIT_S", 0.2)
    import logging
    try:
        with caplog.at_level(logging.WARNING):
            coder_sessions.CoderSession._wait_for_run_end(cast(Any, _Stub()))
    finally:
        release.set()

    assert any("still going" in r.getMessage() for r in caplog.records)


# ---- the interleavings the stop checks must close ----

from tests.test_eviction_victim_race import GatedEngine  # noqa: E402
from tests.test_switch_engine_off_loop import _fresh_switch_state  # noqa: E402,F401
from tests.test_switch_engine_transition_matrix import _install  # noqa: E402


def test_a_load_is_refused_at_the_last_point_before_the_native_load():
    engine = GatedEngine("model-x")

    MEDIA_CLOSING.set()  # the stop began after the checks on the event loop
    with pytest.raises(HTTPException) as err:
        hs._load_for_switch(engine, None)

    assert err.value.status_code == 503
    assert not engine.loaded, "the native load ran although the stop had begun"


class _LoadsWhileTheStopBegins(GatedEngine):
    def load(self):
        MEDIA_CLOSING.set()  # the stop's unload loop already passed: no such engine yet
        super().load()


def test_a_load_that_finishes_after_the_stop_began_is_freed_not_kept(monkeypatch):
    b = _LoadsWhileTheStopBegins("model-b")
    env = _install(monkeypatch, {"model-b": b})

    with pytest.raises(HTTPException) as err:
        asyncio.run(hs.switch_engine("model-b", env.factory, preempt=False))

    assert err.value.status_code == 503
    assert b.unload_calls == 1 and not b.loaded, "the engine was left loaded"
    assert "model-b" not in hs._engines


def test_the_teardown_refuses_loads_before_it_unregisters_the_instance(monkeypatch):
    seen = []
    monkeypatch.setattr("localm.instances.unregister_own",
                        lambda _id: seen.append(_refused()))
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", None)

    hs._shutdown_teardown()

    assert seen == [True]


def test_a_follow_up_run_started_as_the_first_ends_is_waited_on_too(
        tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    app, home = _coder_app(tmp_path, monkeypatch)
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(hs, "_engine", None)

    with TestClient(app) as client:
        sess = _open_session(client, app, proj)
        checkpoint_id = sess.checkpoint_id
        agent = sess.agent
        stopped = threading.Event()

        def _follow_up():
            while not stopped.is_set():
                time.sleep(0.01)
            time.sleep(0.3)
            agent._audit.notice("follow-up", "written by the second run")

        def _first():
            while not agent._stop_requested:
                time.sleep(0.01)
            # the queued message's run starts as this one ends, after close() read
            # the thread it joins
            sess._thread = threading.Thread(target=_follow_up, daemon=True)
            sess._thread.start()
            stopped.set()

        sess._thread = threading.Thread(target=_first, daemon=True)
        sess._thread.start()

        sess.close()

        records = _audit_records(home, checkpoint_id)
        late = [r for r in records if '"follow-up"' in r]
        assert late, "the follow-up run's record was lost"
        assert '"session ended"' in records[-1]


def test_the_server_audit_file_closes_after_the_coder_sessions_and_jobs(monkeypatch):
    from localm.plugins.coder import background, sessions as coder_sessions

    order = []

    class _Recorder:
        def close(self):
            order.append("audit")

    monkeypatch.setattr(hs, "_session_recorder", _Recorder())
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(background, "terminate_all_for_exit",
                        lambda: order.append("jobs") or 0)
    monkeypatch.setattr(coder_sessions, "close_all_for_exit",
                        lambda *a, **k: order.append("sessions") or 0)

    hs._shutdown_teardown()

    assert order == ["jobs", "sessions", "audit"]
