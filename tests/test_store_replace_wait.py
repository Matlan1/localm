# SPDX-License-Identifier: AGPL-3.0-or-later
"""A save of config.json or registry.json waits out a file that another program
holds open for a few seconds, readers in this process are answered while it
waits, writers stay in order, and a hold longer than the wait ends in an error
that names the file and leaves it unchanged.

The Windows tests hold the file with a real second process (Python's open()
shares the file for reading and writing but not for deletion, so os.replace
onto it is refused with WinError 5, as with a scanner or indexer)."""

import json
import os
import runpy
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import localm.config as cfg
import localm.storekit as storekit

windows_only = pytest.mark.skipif(sys.platform != "win32",
                                  reason="the transient sharing refusal is Windows behaviour")

_HOLDER = (
    "import sys, time\n"
    "f = open(sys.argv[1], 'rb')\n"
    "print('held', flush=True)\n"
    "time.sleep(float(sys.argv[2]))\n"
    "f.close()\n"
)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / ".localm"
    h.mkdir()
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    return h


def _hold(path: Path, seconds: float) -> subprocess.Popen:
    """A second process that holds *path* open for *seconds*; returns once it
    has opened it."""
    proc = subprocess.Popen([sys.executable, "-c", _HOLDER, str(path), str(seconds)],
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    return proc


def _stored(home: Path) -> dict:
    return json.loads((home / "config.json").read_text(encoding="utf-8"))


@windows_only
def test_a_save_waits_out_a_file_another_process_holds_for_two_seconds(home):
    cfg.save_config(dict(cfg.load_config(), net_mode="off"))
    holder = _hold(cfg.CONFIG_FILE, 2.0)
    try:
        started = time.monotonic()
        cfg.save_config(dict(cfg.load_config(), net_mode="allow"))
        waited = time.monotonic() - started
    finally:
        holder.wait(timeout=30)
    assert waited > 1.5
    assert _stored(home)["net_mode"] == "allow"
    assert not list(home.glob("config.json.*.tmp"))


@windows_only
def test_a_hold_longer_than_the_wait_names_the_file_and_leaves_it_unchanged(home, monkeypatch):
    monkeypatch.setattr(storekit, "REPLACE_WAIT_S", 0.6)
    cfg.save_config(dict(cfg.load_config(), net_mode="off"))
    before = (home / "config.json").read_bytes()
    holder = _hold(cfg.CONFIG_FILE, 4.0)
    try:
        started = time.monotonic()
        with pytest.raises(storekit.StoreFileBusy) as info:
            cfg.update_config(lambda c: c.__setitem__("net_mode", "allow"))
        waited = time.monotonic() - started
    finally:
        holder.wait(timeout=30)
    message = str(info.value)
    assert "config.json could not be replaced" in message
    assert "virus scanner" in message and "left unchanged" in message
    assert str(home) not in info.value.strerror
    assert isinstance(info.value, PermissionError)
    assert isinstance(info.value.__cause__, PermissionError)
    assert 0.5 < waited < 3.0
    assert (home / "config.json").read_bytes() == before
    assert not list(home.glob("config.json.*.tmp"))


@windows_only
def test_readers_are_answered_while_a_save_waits(home):
    cfg.save_config(dict(cfg.load_config(), net_mode="off"))
    holder = _hold(cfg.CONFIG_FILE, 2.0)
    saver = threading.Thread(
        target=cfg.save_config, args=(dict(cfg.load_config(), net_mode="allow"),))
    try:
        saver.start()
        time.sleep(0.4)
        assert saver.is_alive(), "the save did not wait for the held file"
        started = time.monotonic()
        seen = cfg.load_config()["net_mode"]
        read_took = time.monotonic() - started
        assert saver.is_alive()
    finally:
        saver.join(timeout=30)
        holder.wait(timeout=30)
    assert seen == "off"
    assert read_took < 0.5, f"a read waited {read_took:.2f} s behind the save"
    assert _stored(home)["net_mode"] == "allow"


@windows_only
def test_a_second_save_starts_only_after_the_waiting_one_finished(home, monkeypatch):
    cfg.save_config(dict(cfg.load_config(), net_mode="off"))
    reads_by_second: list[float] = []
    real_read = cfg._read_json
    second = threading.Event()

    def spy(path, default):
        if threading.current_thread().name == "second-save":
            reads_by_second.append(time.monotonic())
        return real_read(path, default)

    monkeypatch.setattr(cfg, "_read_json", spy)
    holder = _hold(cfg.CONFIG_FILE, 1.5)
    first = threading.Thread(target=cfg.save_config,
                             args=(dict(cfg.load_config(), net_mode="allow"),))
    other = threading.Thread(target=lambda: (second.set(), cfg.save_config(
        dict(cfg.DEFAULT_CONFIG, net_mode="ask", n_ctx=1234))), name="second-save")
    try:
        first.start()
        time.sleep(0.3)
        other.start()
        second.wait(5)
        time.sleep(0.5)
        assert first.is_alive()
        assert reads_by_second == [], "the second save read the file while the first waited"
    finally:
        first.join(timeout=30)
        other.join(timeout=30)
        holder.wait(timeout=30)
    assert reads_by_second
    assert _stored(home)["n_ctx"] == 1234


@windows_only
def test_a_read_only_file_is_refused_at_once(tmp_path):
    src, dst = tmp_path / "new.json", tmp_path / "config.json"
    src.write_text("{}", encoding="utf-8")
    dst.write_text('{"kept": 1}', encoding="utf-8")
    os.chmod(dst, stat.S_IREAD)
    try:
        started = time.monotonic()
        with pytest.raises(PermissionError) as info:
            storekit.replace_atomic(src, dst)
        took = time.monotonic() - started
    finally:
        os.chmod(dst, stat.S_IREAD | stat.S_IWRITE)
    assert dst.read_text(encoding="utf-8") == '{"kept": 1}'
    assert not isinstance(info.value, storekit.StoreFileBusy)
    assert took < 0.5


def test_the_wait_is_a_deadline_with_spread_pauses(tmp_path, monkeypatch):
    attempts = []

    def refused(src, dst):
        attempts.append(1)
        err = PermissionError(13, "Access is denied")
        err.winerror = 5
        raise err

    monkeypatch.setattr(storekit.os, "replace", refused)
    monkeypatch.setattr(storekit, "_is_transient_permission_error", lambda e: True)
    pauses: list[float] = []
    with pytest.raises(storekit.StoreFileBusy) as info:
        storekit.replace_atomic(tmp_path / "a", tmp_path / "b.json",
                                pause=pauses.append, wait_s=3.0)
    assert sum(pauses) == pytest.approx(3.0, abs=1e-6)
    assert len(attempts) == len(pauses) + 1
    assert max(pauses) <= storekit._REPLACE_PAUSE_CAP
    assert len(set(pauses)) == len(pauses)
    assert "b.json could not be replaced (Access is denied)" in str(info.value)


def test_a_posix_denial_is_raised_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(storekit, "_is_transient_permission_error", lambda e: False)

    def denied(src, dst):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(storekit.os, "replace", denied)
    pauses: list[float] = []
    with pytest.raises(PermissionError) as info:
        storekit.replace_atomic(tmp_path / "a", tmp_path / "b", pause=pauses.append)
    assert not isinstance(info.value, storekit.StoreFileBusy)
    assert pauses == []


def test_the_config_route_budget_covers_the_longest_save():
    # Run from its file: the loaded module keeps the times of its first import.
    from localm.inference.routes import config as routes
    budget = runpy.run_path(routes.__file__)["_CONFIG_RMW_TIMEOUT_S"]
    assert budget > storekit._CROSS_LOCK_TIMEOUT + 2 * storekit.REPLACE_WAIT_S


def test_a_busy_store_file_answers_503_with_the_message():
    from fastapi.testclient import TestClient

    from localm.inference.http_server import create_app
    app = create_app(None)

    @app.get("/probe/busy")
    async def _busy():
        raise storekit.StoreFileBusy(13, "config.json could not be replaced (x): try again",
                                     "/somewhere/config.json")

    response = TestClient(app, raise_server_exceptions=False).get("/probe/busy")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    assert "config.json could not be replaced (x): try again" in response.text
    assert "/somewhere" not in response.text
