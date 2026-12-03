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
from localm.vram import MEDIA_CLOSING
from tests.test_coder_sessions_closed_on_exit import (_audit_records, _coder_app,
                                                      _open_session)


@pytest.fixture(autouse=True)
def _loads_allowed():
    MEDIA_CLOSING.clear()
    yield
    MEDIA_CLOSING.clear()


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


def test_the_exit_leaves_loads_refused_until_the_process_ends(monkeypatch):
    seen = []
    monkeypatch.setattr(hs, "_shutdown_teardown", lambda **_kw: MEDIA_CLOSING.clear())
    monkeypatch.setattr(os, "_exit", lambda _code: seen.append(MEDIA_CLOSING.is_set()))

    hs._do_shutdown()

    assert seen == [True], "loads were allowed again between the teardown and the exit"
    assert not MEDIA_CLOSING.is_set(), "a stubbed exit left the stop flag set"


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
