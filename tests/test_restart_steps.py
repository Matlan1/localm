# SPDX-License-Identifier: AGPL-3.0-or-later
"""A restart and a stop say what they are doing (``restart_step``), and a restart that
took several starts is noted by the server that comes up."""

from __future__ import annotations

import contextlib
import os
import types

import pytest
from fastapi.testclient import TestClient

from localm import (card_setup, debuglog, instances, livefeed, portmux, startnotes,
                    updater, updater_components, updater_runtime)
from localm.inference import http_server as hs
from tests.test_restart_failed_exec import quiet  # noqa: F401  (fixture)
from tests.test_restart_record import _DIES, _watch, crash_dir  # noqa: F401  (fixture)

pytestmark = pytest.mark.real_runtime_update


@pytest.fixture
def said(monkeypatch) -> list:
    """Every step said, in order, during restarts that unload and start nothing."""
    seen: list = []
    monkeypatch.setattr(hs, "restart_step", None)
    monkeypatch.setattr(livefeed, "poke", lambda: seen.append(hs.restart_step))
    monkeypatch.setattr(hs, "_engines", {})
    monkeypatch.setattr(hs, "_engine", None)
    monkeypatch.setattr(hs, "_execv_restart", lambda *a, **k: None)
    monkeypatch.setattr(hs, "_hand_off_update", lambda *a: None)
    monkeypatch.setattr(hs, "_set_restart_env", lambda: None)
    monkeypatch.setattr(updater, "newer_version_installed", lambda: False)
    for module in (updater_runtime, updater_components):
        monkeypatch.setattr(module, "read_pending", lambda *a, **k: None)
        monkeypatch.setattr(module, "catch_up", lambda *a, **k: None)
    return seen


def _pend(monkeypatch, module, *, repair: bool, state: str = "updated") -> None:
    monkeypatch.setattr(module, "read_pending", lambda *a, **k: {"repair": repair})
    monkeypatch.setattr(module, "finish_pending",
                        lambda *a, **k: {"state": state, "note": "n"})
    monkeypatch.setattr(module, "failed", lambda status: False, raising=False)


def test_a_plain_restart_says_unloading_then_restart_then_nothing(said):
    hs._do_restart()

    assert said == ["unloading", "restart", None]


def test_an_update_says_that_it_installs_one(said, monkeypatch):
    monkeypatch.setattr(hs, "_hand_off_update",
                        lambda *a: monkeypatch.setenv("LOCALM_UPDATE_PRIMARY", "u1"))

    hs._do_restart(update=object())

    assert said == ["unloading", "update", None]


def test_an_update_that_was_not_started_says_a_restart(said, monkeypatch):
    monkeypatch.delenv("LOCALM_UPDATE_PRIMARY", raising=False)

    hs._do_restart(update=object())

    assert said == ["unloading", "restart", None]


def test_a_pending_repair_is_said_as_a_repair(said, monkeypatch):
    _pend(monkeypatch, updater_runtime, repair=True)

    hs._do_restart()

    assert said == ["unloading", "repair", "restart", None]


def test_a_failed_component_update_says_that_it_goes_back(said, monkeypatch):
    _pend(monkeypatch, updater_components, repair=False, state="failed")
    monkeypatch.setattr(updater, "rollback_last", lambda **k: None)

    hs._do_restart()

    assert said == ["unloading", "parts", "rollback", "restart", None]


def test_the_setup_for_another_card_is_said(said, monkeypatch):
    monkeypatch.setattr(card_setup, "finish", lambda: None)

    hs._do_restart(card=True)

    assert said == ["unloading", "card", "restart", None]


def test_a_stop_during_a_restart_stays_said(said, monkeypatch):
    _pend(monkeypatch, updater_runtime, repair=False)

    def stopped_meanwhile(*a, **k):
        hs._say_step("stopping")
        return {"state": "updated", "note": "n"}
    monkeypatch.setattr(updater_runtime, "finish_pending", stopped_meanwhile)

    hs._do_restart()

    assert said == ["unloading", "parts", "stopping"]
    assert hs.restart_step == "stopping"


def test_update_steps_outside_a_restart_say_nothing(said, monkeypatch):
    _pend(monkeypatch, updater_runtime, repair=False)

    hs._finish_pending_update_steps()

    assert said == [] and hs.restart_step is None


def test_a_second_restart_leaves_the_step_of_the_first(said):
    assert hs._restart_running.acquire(blocking=False)
    try:
        hs._say_step("card")
        assert hs._do_restart() is False
        assert hs.restart_step == "card"
    finally:
        hs._restart_running.release()


def test_a_step_that_cannot_be_told_does_not_hold_up_the_restart(said, monkeypatch):
    def broken():
        raise RuntimeError("no feed")
    monkeypatch.setattr(livefeed, "poke", broken)
    started = []
    monkeypatch.setattr(hs, "_execv_restart", lambda *a, **k: started.append(1))

    hs._do_restart()

    assert started == [1] and hs.restart_step is None


def test_a_stop_says_that_it_stops(said, monkeypatch):
    monkeypatch.setattr(hs, "_shutdown_teardown", lambda **k: said.append("teardown"))
    monkeypatch.setattr(debuglog, "end_process", lambda status: None)

    hs._do_shutdown()

    assert said == ["stopping", "teardown", None]


def test_whoami_says_the_step_only_while_there_is_one(monkeypatch):
    app = hs.create_app(None)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert "restart_step" not in client.get("/whoami").json()
        monkeypatch.setattr(hs, "restart_step", "repair")
        assert client.get("/whoami").json()["restart_step"] == "repair"


def test_a_start_after_refused_ones_is_told_how_many_it_took(quiet, monkeypatch):  # noqa: F811
    handed = []

    def refused_twice(*args):
        handed.append(os.environ.get(hs._RESTART_TRIES_ENV))
        if len(handed) < 3:
            raise OSError(2, "No such file or directory")
    monkeypatch.setattr(os, "execv", refused_twice)
    monkeypatch.setenv(hs._RESTART_TRIES_ENV, "7")          # left over, not passed on

    try:
        hs._execv_restart(8642, "abc")
    finally:
        hs._put_restart_env_back()

    assert handed == [None, "2", "3"]


def test_the_watcher_tells_the_server_it_starts_which_start_it_is(tmp_path, crash_dir):  # noqa: F811
    told = tmp_path / "told"
    relaunched = (f"import os, sys; open({str(told)!r}, 'a').write("
                  "os.environ['LOCALM_RESTART_TRIES'] + ','); sys.exit(3)")

    _watch(tmp_path, crash_dir, _DIES, relaunched)

    assert told.read_text(encoding="utf-8").startswith("2,3,")


@pytest.mark.parametrize("tries, expected", [
    ("3", [{"kind": "restart_tries", "params": {"count": 3}}]), ("1", []), (None, [])])
def test_the_server_that_comes_up_notes_several_starts_once(monkeypatch, tries, expected):
    monkeypatch.setattr(startnotes, "_notes", [])
    monkeypatch.setattr(portmux, "run_server", lambda *a, **k: None)
    monkeypatch.setattr(hs, "_shutdown_teardown", lambda **k: None)
    monkeypatch.setattr(instances, "advertise",
                        lambda *a, **k: contextlib.nullcontext({}))
    if tries is None:
        monkeypatch.delenv(hs._RESTART_TRIES_ENV, raising=False)
    else:
        monkeypatch.setenv(hs._RESTART_TRIES_ENV, tries)
    app = types.SimpleNamespace(state=types.SimpleNamespace())

    hs.run_advertised(app, "0.0.0.0", 1, mode="api")

    assert startnotes.notes() == expected
    assert hs._RESTART_TRIES_ENV not in os.environ
