# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's auto-started server: it loads the model once at the coder's
context window, the start line names the localm servers already running, and a
`--new` run stops the server it started while a plain run leaves its server up.

The real backend builder runs; the spawn, the clock and attach discovery are
stubbed (as in test_coder_new_starts_own_server)."""

import click
import pytest

import localm.instances as instances
import localm.plugins.coder.cli as ccli
from localm.plugins.coder.backends.http import HTTPBackend
from localm.plugins.coder.cli import _main
from localm.plugins.gui import cli as guicli

TARGET = {"base_url": "http://127.0.0.1:2222/v1", "token": None, "port": 2222,
          "mode": "api"}
MINE = {"instance_id": "abcdef123456", "launch_tag": "tag-mine", "pid": 4242,
        "port": 2222, "host": "127.0.0.1", "scheme": "http", "token": "t"}
OTHER = {"instance_id": "999999999999", "launch_tag": "tag-other", "pid": 4343,
         "port": 3333, "host": "127.0.0.1", "scheme": "http", "token": "t"}


class _LiveProc:
    returncode = None

    def poll(self):
        return None


def _stub_world(monkeypatch):
    monkeypatch.setattr(instances, "resolve_root_dir", lambda **kw: "/proj")
    monkeypatch.setattr(instances, "list_entries", lambda home: [])
    monkeypatch.setattr(instances, "snapshot", lambda home, **kw: [])
    monkeypatch.setattr("time.sleep", lambda s: None)
    lookups = []

    def attach_target(*a, **kw):
        lookups.append(1)
        return TARGET if len(lookups) > 1 else None

    monkeypatch.setattr(instances, "attach_target", attach_target)
    spawned = []
    monkeypatch.setattr("subprocess.Popen",
                        lambda cmd, **kw: spawned.append(cmd) or _LiveProc())
    monkeypatch.setattr(_main, "HTTPBackend", lambda *a, **kw: object())
    return spawned


def _build(tmp_path, *, force_new):
    with click.Context(ccli.main):
        _main._build_backend(None, None, "m", "k", False, None, False, force_new,
                             str(tmp_path), False)


class _FakeEngine:
    def __init__(self, can):
        self._can = can
        self.reserved = None

    def can_reserve_context(self):
        return self._can

    def reserve_context(self, tokens):
        self.reserved = tokens


def test_autostart_child_is_given_the_coders_context_reserve(monkeypatch, tmp_path):
    spawned = _stub_world(monkeypatch)
    _build(tmp_path, force_new=False)
    cmd = spawned[0]
    assert cmd[cmd.index("--context-reserve") + 1] == str(
        HTTPBackend.AGENT_CONTEXT_RESERVE)


def test_gui_startup_reserves_the_window_on_the_first_load():
    engine = _FakeEngine(True)
    guicli._apply_context_reserve(engine, 32768)
    assert engine.reserved == 32768


@pytest.mark.parametrize("engine,tokens", [
    (_FakeEngine(False), 32768), (_FakeEngine(True), None), (None, 32768)])
def test_gui_startup_loads_as_before_when_nothing_can_be_reserved(engine, tokens):
    guicli._apply_context_reserve(engine, tokens)
    assert engine is None or engine.reserved is None


def test_start_line_names_the_localm_already_running(monkeypatch, tmp_path):
    monkeypatch.setattr(instances, "snapshot", lambda home, **kw: [
        {"alive": True, "root_dir": "/other/app", "port": 8650},
        {"alive": False, "root_dir": "/dead", "port": 1}])
    line = _main._starting_server_line(tmp_path, "/proj")
    assert "/other/app" in line and "8650" in line
    assert "/dead" not in line and "/proj" in line


def test_start_line_says_no_server_when_none_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(instances, "snapshot", lambda home, **kw: [])
    assert "No server running" in _main._starting_server_line(tmp_path, "/proj")


def _fake_shutdown(monkeypatch, entries):
    monkeypatch.setattr(instances, "list_entries", lambda home: entries)
    monkeypatch.setattr(instances, "entry_process_state",
                        lambda e: ("same", ""))
    monkeypatch.setattr(instances, "pid_alive", lambda pid: False)
    posts = []

    class _Resp:
        status_code = 200
        headers: dict = {}

    monkeypatch.setattr(_main.requests, "post",
                        lambda url, **kw: posts.append(url) or _Resp())
    return posts


def test_new_run_stops_only_the_server_it_started(monkeypatch, tmp_path):
    spawned = _stub_world(monkeypatch)
    posts = _fake_shutdown(monkeypatch, [MINE, OTHER])
    monkeypatch.setattr(instances, "new_launch_tag", lambda: "tag-mine")
    _build(tmp_path, force_new=True)
    assert "--new" in spawned[0]
    assert posts == ["http://127.0.0.1:2222/v1/server/shutdown"]


def test_plain_run_leaves_its_server_running(monkeypatch, tmp_path):
    _stub_world(monkeypatch)
    posts = _fake_shutdown(monkeypatch, [MINE])
    _build(tmp_path, force_new=False)
    assert posts == []


def test_a_server_that_does_not_stop_is_named_in_a_warning(monkeypatch, capsys):
    _fake_shutdown(monkeypatch, [MINE])
    monkeypatch.setattr(instances, "pid_alive", lambda pid: True)
    monkeypatch.setattr(instances, "shutdown_wait", lambda resp: 0.0)
    _main._stop_started_server("tag-mine", False)
    out = capsys.readouterr().out
    assert "2222" in out and "localm stop abcdef12" in out


def test_a_registry_host_this_machine_does_not_hold_is_never_dialed(monkeypatch, capsys):
    foreign = {**MINE, "host": "203.0.113.5"}
    posts = _fake_shutdown(monkeypatch, [foreign])
    _main._stop_started_server("tag-mine", False)
    assert posts == []
    assert "localm stop abcdef12" in capsys.readouterr().out


import pytest as _pytest_for_listener  # noqa: E402

@_pytest_for_listener.fixture(autouse=True)
def _the_stubbed_instance_listener_is_ours(monkeypatch):
    """The instance these tests fake has no listening socket; the attach
    drops an instance whose listener this OS user does not run."""
    monkeypatch.setattr("localm.peer_routing.peer_listener_is_ours",
                        lambda host, port: True)
