# SPDX-License-Identifier: AGPL-3.0-or-later
"""A server stop or restart closes every live GUI coder session.

``_do_shutdown`` ends at ``os._exit(0)`` and ``_do_restart`` at ``os.execv``.
Each live session still records its end there: its audit log ends with the
"session ended" record and its conversation is saved, and a session whose close
blocks or fails does not keep the stop from completing."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.inference import http_server as hs
from localm.plugins.coder import sessions as coder_sessions

_OWNER = {"Authorization": "Bearer ownersecret"}


def _coder_app(tmp_path: Path, monkeypatch) -> tuple[FastAPI, Path]:
    home = tmp_path / ".localm"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", "ownersecret")
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    import localm.audit as audit
    monkeypatch.setattr(audit, "_SESSIONS_DIR", home / "sessions")
    from localm.plugins.engine import PluginManager
    app = FastAPI()
    app.state.test_plugin_manager = PluginManager(
        app, external_root=tmp_path / "noplugins")
    app.state.test_plugin_manager.install("coder")

    async def switch_model(name):
        pass

    from localm.plugins.gui.web import attach_gui
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    return app, home


def _open_session(client: TestClient, app: FastAPI, proj: Path):
    r = client.post("/api/coder/sessions", headers=_OWNER,
                    json={"cwd": str(proj), "mode": "log"})
    assert r.status_code == 200, r.text
    sess = app.state.coder_sessions.get(r.json()["id"])
    sess.agent._messages = [{"role": "user", "content": "marker task"}]
    sess.agent._turns = 1
    return sess


def _audit_records(home: Path, checkpoint_id: str) -> list[str]:
    logs = list((home / "sessions").glob(f"*_{checkpoint_id}_*.jsonl"))
    assert len(logs) == 1, f"expected one audit log for {checkpoint_id}: {logs}"
    return logs[0].read_text(encoding="utf-8").splitlines()


def _raise_exit(*_args):
    raise SystemExit(0)


@pytest.mark.parametrize("path", ["shutdown", "restart"])
def test_the_exit_paths_close_a_live_gui_coder_session(tmp_path, monkeypatch, path):
    app, home = _coder_app(tmp_path, monkeypatch)
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(os, "_exit", _raise_exit)
    monkeypatch.setattr(os, "execv", _raise_exit)

    with TestClient(app) as client:
        sess = _open_session(client, app, proj)
        checkpoint_id = sess.checkpoint_id
        exited = None
        try:
            if path == "shutdown":
                hs._do_shutdown()
            else:
                hs._do_restart()
        except SystemExit as e:
            exited = e

        records = _audit_records(home, checkpoint_id)
        assert '"session ended"' in records[-1], (
            f"the {path} path left the live coder session open: its audit log "
            f"never recorded its end (last record: {records[-1]})")
        saved = (home / "checkpoints").rglob(f"{checkpoint_id}.json")
        assert any("marker task" in p.read_text(encoding="utf-8") for p in saved)
        assert sess.closed
        assert exited is not None, f"_do_{path} did not reach its exit call"


def test_a_session_that_will_not_close_does_not_hang_the_stop(monkeypatch):
    release = threading.Event()

    class _Stuck:
        id = "stuck"

        def close(self):
            release.wait(60)

    manager = coder_sessions.SessionManager()
    manager._sessions["stuck"] = _Stuck()
    monkeypatch.setattr(coder_sessions, "_EXIT_CLOSE_BUDGET_S", 0.3)
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(os, "_exit", _raise_exit)

    started = time.monotonic()
    exited = None
    try:
        hs._do_shutdown()
    except SystemExit as e:
        exited = e
    finally:
        release.set()
    elapsed = time.monotonic() - started

    assert elapsed < 20, f"a session whose close blocks held the stop for {elapsed:.1f}s"
    assert exited is not None, "_do_shutdown did not reach its exit call"


def test_a_failing_close_does_not_keep_the_other_sessions_open():
    class _Boom:
        id = "boom"

        def close(self):
            raise RuntimeError("boom")

    class _Recording:
        id = "recording"
        closed = False

        def close(self):
            self.closed = True

    recording = _Recording()
    manager = coder_sessions.SessionManager()
    manager._sessions["boom"] = _Boom()
    manager._sessions["recording"] = recording

    closed = coder_sessions.close_all_for_exit(timeout_s=10)

    assert recording.closed, "a session after one whose close raised stayed open"
    assert closed >= 1
    assert manager.snapshot() == []


def test_a_failure_closing_sessions_does_not_block_the_stop(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(coder_sessions, "close_all_for_exit", _boom)
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(os, "_exit", _raise_exit)

    exited = None
    try:
        hs._do_shutdown()
    except SystemExit as e:
        exited = e
    assert exited is not None, "a failure closing coder sessions blocked the stop"


def test_disabling_the_coder_plugin_ends_its_live_sessions(tmp_path, monkeypatch):
    app, home = _coder_app(tmp_path, monkeypatch)
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.setattr(hs, "_engine", None)

    with TestClient(app) as client:
        sess = _open_session(client, app, proj)
        app.state.test_plugin_manager.disable("coder")

        assert app.state.coder_sessions.snapshot() == [], (
            "a live coder session survived the coder plugin being disabled")
        deadline = time.monotonic() + 30
        while not sess.closed and time.monotonic() < deadline:
            time.sleep(0.05)
        assert sess.closed, "the disabled plugin's session was never closed"
        records = _audit_records(home, sess.checkpoint_id)
        deadline = time.monotonic() + 30
        while '"session ended"' not in records[-1] and time.monotonic() < deadline:
            time.sleep(0.05)
            records = _audit_records(home, sess.checkpoint_id)
        assert '"session ended"' in records[-1], records[-1]
        r = client.post(f"/api/coder/sessions/{sess.id}/stop", headers=_OWNER)
        assert r.status_code in (404, 405), r.status_code


def test_stopping_all_live_sessions_survives_one_that_fails():
    class _Boom:
        id = "boom"

        def stop(self):
            raise RuntimeError("boom")

        def close(self):
            raise RuntimeError("boom")

    class _Recording:
        id = "recording"

        def __init__(self):
            self.stopped = False
            self.closed = threading.Event()

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed.set()

    recording = _Recording()
    manager = coder_sessions.SessionManager()
    manager._sessions["boom"] = _Boom()
    manager._sessions["recording"] = recording

    removed = coder_sessions.stop_all_live_sessions()

    assert removed >= 2
    assert recording.stopped, "a session after one whose stop raised was not stopped"
    assert manager.snapshot() == []
    assert recording.closed.wait(10), "the background close never reached the session"


def test_an_exit_right_after_a_disable_waits_for_its_closes(monkeypatch):
    class _Slow:
        id = "slow"

        def __init__(self):
            self.closed = False

        def stop(self):
            pass

        def close(self):
            time.sleep(0.5)
            self.closed = True

    slow = _Slow()
    manager = coder_sessions.SessionManager()
    manager._sessions["slow"] = slow

    assert coder_sessions.stop_all_live_sessions() >= 1
    coder_sessions.close_all_for_exit(timeout_s=10)

    assert slow.closed, "the exit path did not wait for a close the disable started"


@pytest.mark.parametrize("stop", ["_do_shutdown", "_do_restart"])
def test_a_server_stop_closes_the_browsers(monkeypatch, stop):
    from localm.browser import session as bsession
    closed = []
    monkeypatch.setattr(bsession, "close_all_for_exit", lambda: closed.append(1))
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(os, "_exit", _raise_exit)
    monkeypatch.setattr(os, "execv", _raise_exit)
    try:
        getattr(hs, stop)()
    except SystemExit:
        pass
    assert closed == [1]


@pytest.mark.parametrize("stop", ["_do_shutdown", "_do_restart"])
def test_a_browser_that_never_closes_does_not_hold_up_a_server_stop(monkeypatch, caplog, stop):
    from localm.browser import session as bsession
    release = threading.Event()
    entered, returned = [], []

    class _Hanging:
        def __init__(self, session_id):
            self.session_id = session_id

        def stop(self):
            entered.append(self.session_id)
            release.wait(20)
            returned.append(self.session_id)

    monkeypatch.setattr(bsession, "_SESSIONS", {sid: _Hanging(sid) for sid in ("one", "two")})
    monkeypatch.setattr(bsession, "EXIT_CLOSE_SECONDS", 0.5)
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(os, "_exit", _raise_exit)
    monkeypatch.setattr(os, "execv", _raise_exit)
    try:
        try:
            getattr(hs, stop)()
        except SystemExit:
            pass
        assert sorted(entered) == ["one", "two"], "the browsers were not closed at once"
        assert returned == [], "the stop waited for a browser that does not close"
        assert "a profile folder may stay" in caplog.text
    finally:
        release.set()
