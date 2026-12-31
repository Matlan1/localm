# SPDX-License-Identifier: AGPL-3.0-or-later
"""A key is made only with a name that can be saved, and only while the key that asks for
it may make it."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from localm import auth, sessions
from localm.inference.http_server import create_app

OWNER_KEY = "owner-key-making-0123456789"
HALF = "\ud800"


@pytest.fixture
def client(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    monkeypatch.setattr(sessions, "_CACHE", {"mtime": None, "records": None})
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    with TestClient(create_app(None), raise_server_exceptions=False) as c:
        yield c


def _make(client, key, **body):
    return client.post("/v1/keys", content=json.dumps({"name": "new", "scopes": ["chat"], **body}),
                       headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})


def _listed(client):
    r = client.get("/v1/keys", headers={"Authorization": f"Bearer {OWNER_KEY}"})
    assert r.status_code == 200, r.text
    return {k["name"] for k in r.json()["keys"]}


# ---- the name ----

@pytest.mark.parametrize("name", [HALF, f"phone {HALF}", 3, ["phone"], {"a": 1}])
def test_a_name_that_cannot_be_saved_makes_no_key(client, name):
    assert _make(client, OWNER_KEY, name=name).status_code == 400
    assert _listed(client) == set()


@pytest.mark.parametrize("name, stored", [("", "key"), ("  ", "key"), (None, "key"), (" phone ", "phone")])
def test_a_name_that_can_be_saved_makes_one(client, name, stored):
    assert _make(client, OWNER_KEY, name=name).status_code == 200
    assert _listed(client) == {stored}


def test_the_list_shows_the_keys_also_when_one_was_saved_with_such_a_name(client):
    made = auth.create_key("phone", ["rag"], rag_roots=["/docs"])
    auth.create_key("laptop", ["chat"])

    def edit(record, _records):
        record.update(name=f"old {HALF}", rag_roots=[f"/docs/{HALF}"])

    auth._edit_key(made["id"], edit, None)
    assert _listed(client) == {"old ?", "laptop"}
    r = client.patch(f"/v1/keys/{made['id']}", json={"expires_in": 60},
                     headers={"Authorization": f"Bearer {OWNER_KEY}"})
    assert (r.status_code, r.json().get("name")) == (200, "old ?")


# ---- who asks ----

@pytest.fixture
def before_it_is_written(monkeypatch):
    """What the test gives runs once the request was admitted, before the key is written."""
    real = auth.create_key

    def late(act):
        def create(*args, **kwargs):
            monkeypatch.setattr(auth, "create_key", real)
            act()
            return real(*args, **kwargs)
        monkeypatch.setattr(auth, "create_key", create)
    return late


def _expire(key_id):
    auth.change_key(key_id, expires=time.time() + 0.05)
    time.sleep(0.1)


@pytest.mark.parametrize("end", [
    lambda key_id: auth.change_key(key_id, scopes=["chat"]), auth.revoke_key, _expire,
], ids=["demoted", "revoked", "expired"])
@pytest.mark.parametrize("held", [["admin"], ["keys:admin", "chat"]])
def test_a_key_that_may_not_make_keys_any_more_when_it_is_written_makes_none(
        client, before_it_is_written, held, end):
    maker = auth.create_key("maker", held, allow_privileged=True)
    before_it_is_written(lambda: end(maker["id"]))
    r = _make(client, maker["key"])
    assert r.status_code == 403, r.text
    assert "new" not in _listed(client)


@pytest.mark.parametrize("asked", [
    {"scopes": ["admin"]}, {"scopes": ["image"]}, {"fs_access": "host"}, {"rag_roots": ["/docs"]},
    {"memory": "owner"}, {"owner_provider_keys": True}])
def test_a_former_admin_key_that_still_manages_keys_makes_none_beyond_its_rights(
        client, before_it_is_written, asked):
    maker = auth.create_key("maker", ["admin"], allow_privileged=True, owner_provider_keys=True)
    before_it_is_written(lambda: auth.change_key(maker["id"], scopes=["keys:admin", "chat"],
                                                 allow_privileged=True))
    assert _make(client, maker["key"], **asked).status_code == 403
    assert "new" not in _listed(client)


@pytest.mark.parametrize("asked", [
    {}, {"scopes": ["admin"]}, {"fs_access": "host"}, {"rag_roots": ["/docs"]}, {"memory": "owner"},
    {"owner_provider_keys": True}])
def test_the_owner_and_an_admin_key_make_every_key(client, asked):
    maker = auth.create_key("maker", ["admin"], allow_privileged=True, owner_provider_keys=True)
    for key in (OWNER_KEY, maker["key"]):
        assert _make(client, key, **asked).status_code == 200


def test_a_key_that_manages_keys_makes_one_with_its_own_rights(client):
    maker = auth.create_key("maker", ["keys:admin", "chat"], allow_privileged=True)
    assert _make(client, maker["key"]).status_code == 200
    assert _make(client, maker["key"], scopes=["keys:admin"]).status_code == 403


def test_the_owner_makes_the_first_key_on_an_open_server(client, monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY")
    r = _make(client, client.app.state.shell_token)
    assert r.status_code == 200, r.text
