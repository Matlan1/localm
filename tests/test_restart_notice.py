# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the restart routes say is known about a restart: its pending work, and where the
server is reached afterwards when that changes."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from localm import auth, config, updater_components, updater_runtime
from localm.inference import http_server as hs


def _app(host: str, scheme: str):
    return SimpleNamespace(state=SimpleNamespace(bind_host=host, instance_scheme=scheme))


def _settings(monkeypatch, cfg: dict, *, key: bool = True, argv: tuple = ()):
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    monkeypatch.setattr(auth, "any_key_configured", lambda: key)
    monkeypatch.setattr(auth, "get_api_key", lambda: "owner-key-0123456789" if key else None)
    monkeypatch.setattr(hs, "_can_bind", lambda host: host != "192.0.2.1")
    monkeypatch.setattr(sys, "argv", ["localm", "gui", *argv])


def _to(scheme: str, host, local_only: bool = False) -> dict:
    return {"scheme": scheme, "host": host, "local_only": local_only}


@pytest.mark.parametrize("now, cfg, key, argv, expected", [
    # the network setting was turned off
    (("0.0.0.0", "https"), {}, True, (), _to("http", "127.0.0.1", True)),
    # turned on: this computer's address gets https
    (("127.0.0.1", "http"), {"bind_host": "0.0.0.0"}, True, (), _to("https", None)),
    # encryption switched off
    (("0.0.0.0", "https"), {"bind_host": "0.0.0.0", "tls_enabled": False}, True, (), _to("http", None)),
    # one address of this computer instead of all of them
    (("0.0.0.0", "http"), {"bind_host": "192.168.1.5", "tls_enabled": False}, True, (),
     _to("http", "192.168.1.5")),
    # nothing changes
    (("0.0.0.0", "https"), {"bind_host": "0.0.0.0"}, True, (), None),
    (("127.0.0.1", "http"), {}, True, (), None),
    # a certificate in the settings counts past this computer only, as at start
    (("127.0.0.1", "http"), {"tls_cert": "c.pem", "tls_key": "k.pem"}, True, (), None),
    # all addresses include this computer's
    (("127.0.0.1", "http"), {"bind_host": "0.0.0.0", "tls_enabled": False}, True, (), None),
    # without a key the start stays on this computer
    (("127.0.0.1", "http"), {"bind_host": "0.0.0.0"}, False, (), None),
    # the command line says it, and the restart keeps the command line
    (("0.0.0.0", "https"), {}, True, ("-H", "0.0.0.0"), None),
    (("0.0.0.0", "http"), {"bind_host": "0.0.0.0"}, True, ("--no-tls",), None),
])
def test_the_address_is_told_only_when_the_restart_changes_it(
        monkeypatch, now, cfg, key, argv, expected):
    _settings(monkeypatch, cfg, key=key, argv=argv)

    assert hs._next_address(_app(*now)) == expected


@pytest.mark.parametrize("runtime, components, card, expected", [
    (None, None, False, None),
    ({"repair": True}, None, False, "repair"),
    ({"repair": True}, {"parts": []}, False, "update"),
    (None, {"parts": []}, False, "update"),
    (None, None, True, "card"),
])
def test_the_pending_work_is_named(monkeypatch, runtime, components, card, expected):
    monkeypatch.setattr(updater_runtime, "read_pending", lambda: runtime)
    monkeypatch.setattr(updater_components, "read_pending", lambda: components)
    _settings(monkeypatch, {})

    said = hs._restart_notice(_app("127.0.0.1", "http"), owner=True, card=card)

    assert said == {"work": expected, "address": None}


@pytest.mark.parametrize("key, host", [("short", "0.0.0.0"), (None, "0.0.0.0"),
                                       ("owner-key-0123456789", "192.0.2.1")])
def test_an_address_the_start_would_not_take_is_not_promised(monkeypatch, key, host):
    _settings(monkeypatch, {"bind_host": host})
    monkeypatch.setattr(auth, "get_api_key", lambda: key)

    assert hs._next_address(_app("127.0.0.1", "http")) is None


def test_nothing_is_promised_when_the_command_lines_address_was_not_taken(monkeypatch):
    _settings(monkeypatch, {}, argv=("-H", "192.0.2.1"))
    app = _app("127.0.0.1", "https")
    app.state.bind_fallback = "the address was not there"

    assert hs._next_address(app) is None


def test_the_address_is_told_to_the_owner_only(monkeypatch):
    _settings(monkeypatch, {})
    monkeypatch.setattr(updater_runtime, "read_pending", lambda: None)
    monkeypatch.setattr(updater_components, "read_pending", lambda: None)

    assert hs._restart_notice(_app("0.0.0.0", "https"), owner=False)["address"] is None
    assert hs._restart_notice(_app("0.0.0.0", "https"), owner=True)["address"] is not None


def test_a_notice_that_cannot_be_read_does_not_fail_the_restart(monkeypatch):
    def broken():
        raise OSError("damaged")
    monkeypatch.setattr(updater_runtime, "read_pending", broken)

    assert hs._restart_notice(_app("127.0.0.1", "http"), owner=True) == {
        "work": None, "address": None}


def test_the_restart_route_says_it(monkeypatch):
    from fastapi.testclient import TestClient
    asked = []
    monkeypatch.setattr(hs, "_request_restart", lambda *a, **kw: asked.append(kw))
    monkeypatch.setattr(hs, "_restart_notice", lambda app, **kw: {"work": "update", "address": None})
    monkeypatch.setenv("LOCALM_API_KEY", "owner-key-0123456789")
    app = hs.create_app(None)

    with TestClient(app, base_url="http://127.0.0.1") as client:
        said = client.post("/v1/server/restart",
                           headers={"Authorization": "Bearer owner-key-0123456789"}).json()

    assert said == {"restarting": True, "wait": {"work": "update", "address": None}}
    assert len(asked) == 1
