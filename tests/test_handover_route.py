# SPDX-License-Identifier: AGPL-3.0-or-later
"""/api/handover: what a tab gives the server for its reload is kept in memory for the
same key until the tab says it has it, and written nowhere."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localm import auth
from localm import scopes as S
from localm.inference import http_server as hs
from localm.plugins.gui.routes import handover

OWNER = "owner-key-for-this-test-0123456789"
WORDS = "zq-the-private-words-qz"
BODY = ('{"chat": {"conversations": [{"content": "%s"}]}}' % WORDS).encode()


@pytest.fixture
def client(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", OWNER)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    app = hs.create_app(None)
    handover.register(app, None)
    with TestClient(app, base_url="http://127.0.0.1") as c:
        c.home = home
        yield c


def _as(key=OWNER):
    return {"Authorization": f"Bearer {key}"}


def _keep(client, key=OWNER, body=BODY):
    return client.post("/api/handover", content=body, headers=_as(key))


def test_it_is_kept_until_the_page_has_it(client):
    ident = _keep(client).json()["id"]

    for _ in range(2):          # the first answer may not arrive
        answer = client.post(f"/api/handover/{ident}", headers=_as())
        assert answer.status_code == 200 and answer.content == BODY
    assert client.delete(f"/api/handover/{ident}", headers=_as()).status_code == 200

    assert client.post(f"/api/handover/{ident}", headers=_as()).status_code == 404
    assert client.delete(f"/api/handover/{ident}", headers=_as()).status_code == 404


def test_only_the_same_key_gets_it(client):
    ident = _keep(client).json()["id"]
    other = auth.create_key("other", [S.CONFIG_READ])["key"]

    assert client.post(f"/api/handover/{ident}", headers=_as(other)).status_code == 404
    assert client.delete(f"/api/handover/{ident}", headers=_as(other)).status_code == 404
    assert client.post(f"/api/handover/{ident}").status_code == 401
    assert client.post("/api/handover", content=BODY).status_code == 401
    assert client.post(f"/api/handover/{ident}", headers=_as()).status_code == 200


def test_each_tab_has_its_own(client):
    first, second = _keep(client, body=b"one").json()["id"], _keep(client, body=b"two").json()["id"]

    assert first != second
    assert client.post(f"/api/handover/{second}", headers=_as()).content == b"two"
    assert client.post(f"/api/handover/{first}", headers=_as()).content == b"one"


def test_it_goes_with_the_key_that_gave_it(client):
    made = auth.create_key("phone", [S.CONFIG_READ])
    mine = _keep(client).json()["id"]
    assert _keep(client, made["key"]).status_code == 200
    assert len(client.app.state.handover) == 2

    auth.revoke_key(made["id"])
    client.post(f"/api/handover/{mine}", headers=_as())

    assert list(client.app.state.handover) == [mine]


def test_an_owner_session_keeps_it_when_the_owner_key_is_changed(client, monkeypatch):
    from localm import sessions
    old = auth._hash_key(OWNER)
    sessions.create(scopes=[S.ADMIN], key_hash=old, owner_key_minted=True)
    assert _keep(client).status_code == 200

    monkeypatch.setenv("LOCALM_API_KEY", "the-new-owner-key-0123456789abcdef")

    assert handover._key_gone(old) is False
    assert handover._key_gone("0" * 64) is True      # a hash nothing stands for


def test_it_goes_after_its_time(client, monkeypatch):
    monkeypatch.setattr(handover, "KEEP_S", 0.05)
    ident = _keep(client).json()["id"]
    time.sleep(0.2)

    assert client.post(f"/api/handover/{ident}", headers=_as()).status_code == 404


def test_size_and_number_are_bounded(client, monkeypatch):
    monkeypatch.setattr(handover, "MAX_BYTES", len(BODY))
    monkeypatch.setattr(handover, "MAX_HELD", 2)

    assert _keep(client, body=BODY + b" ").status_code == 413
    assert _keep(client).status_code == 200
    assert _keep(client).status_code == 200
    assert _keep(client).status_code == 429


def test_nothing_of_it_reaches_the_disk_or_the_log(client, caplog, monkeypatch):
    monkeypatch.setenv("LOCALM_MODE", "full")
    caplog.set_level(logging.DEBUG)
    lines = []          # the route's own log calls, whatever level the logger is at
    monkeypatch.setattr(handover.logger, "debug", lambda msg, *args: lines.append(msg % args))
    ident = _keep(client).json()["id"]
    client.post(f"/api/handover/{ident}", headers=_as())
    client.delete(f"/api/handover/{ident}", headers=_as())

    said = "\n".join(lines)
    assert f"handover: kept {len(BODY)} bytes" in said and "(fetched)" in said
    assert WORDS not in said
    assert WORDS not in caplog.text
    written = [p for p in Path(client.home).rglob("*")
               if p.is_file() and WORDS.encode() in p.read_bytes()]
    assert written == []
