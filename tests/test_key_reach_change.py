# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which folders a key may use for Knowledge, whether it may use the files of the computer
and whether it may spend the owner's provider keys is changed while the key is in use."""
from __future__ import annotations

import json

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from localm import auth, sessions
from localm.cli import main
from localm.inference.http_server import create_app, effective_fs_access, effective_rag_roots

OWNER_KEY = "owner-key-reach-0123456789"


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    monkeypatch.setattr(sessions, "_CACHE", {"mtime": None, "records": None})
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    return tmp_path


@pytest.fixture
def client(home):
    app = create_app(None)

    @app.get("/reach")
    async def reach(request: Request):
        return [effective_fs_access(request), effective_rag_roots(request)]

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _change(c, key, key_id, body):
    return c.patch(f"/v1/keys/{key_id}", content=json.dumps(body),
                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})


def _stored(key_id):
    return next(r for r in auth._load_keystore() if r["id"] == key_id)


def test_it_counts_at_the_next_request_also_in_a_signed_in_browser(client):
    made = auth.create_key("phone", ["rag"])
    bearer = {"Authorization": f"Bearer {made['key']}"}
    with TestClient(client.app) as browser:
        assert browser.post("/api/session", json={"key": made["key"]}).status_code == 200
        for body, now in (({"fs_access": "host", "rag_roots": ["/docs", " /docs ", "/notes"]}, ["host", ["/docs", "/notes"]]),
                          ({"rag_roots": ["/notes"]}, ["host", ["/notes"]]),
                          ({"rag_roots": []}, ["host", []]), ({"fs_access": "none"}, ["none", []])):
            assert _change(client, OWNER_KEY, made["id"], body).status_code == 200
            assert client.get("/reach", headers=bearer).json() == now
            assert browser.get("/reach").json() == now


def test_the_provider_keys_too(client):
    made = auth.create_key("phone", ["coder"])
    hashed = auth.key_hash_of(made["id"])
    for allowed in (True, False):
        assert _change(client, OWNER_KEY, made["id"], {"owner_provider_keys": allowed}).status_code == 200
        assert auth.may_use_owner_provider_keys(hashed) is allowed


@pytest.mark.parametrize("had, body, ends", [
    ({"fs_access": "host"}, {"fs_access": "none"}, True),
    ({"fs_access": "none"}, {"fs_access": "host"}, False),
    ({}, {"rag_roots": ["/a"]}, True),
    ({"rag_roots": ["/a", "/b"]}, {"rag_roots": ["/a"]}, True),
    ({"rag_roots": ["/a"]}, {"rag_roots": ["/b", "/a"]}, False),
    ({"rag_roots": ["/a"]}, {"rag_roots": []}, True),
    ({"rag_roots": ["/a/sub"]}, {"rag_roots": ["/a"]}, False),
    ({"rag_roots": ["/a"]}, {"rag_roots": ["/a/sub"]}, True),
    ({"rag_roots": ["/ab"]}, {"rag_roots": ["/a"]}, True),
    ({"owner_provider_keys": True}, {"owner_provider_keys": False}, True),
    ({}, {"owner_provider_keys": True}, False),
    ({}, {"fs_access": "none", "rag_roots": [], "owner_provider_keys": False}, False)])
def test_what_runs_ends_only_when_the_key_reaches_less(client, had, body, ends):
    made = auth.create_key("phone", ["rag", "coder"], **had)
    hashed = auth.key_hash_of(made["id"])
    before = auth.cuts_at_start(hashed)
    assert _change(client, OWNER_KEY, made["id"], body).status_code == 200
    assert auth.key_hash_live_checked(hashed, before) is not ends


def test_folders_changed_meanwhile_are_not_put_back(client):
    made = auth.create_key("phone", ["rag"], rag_roots=["/a", "/b"])
    old = {"rag_roots": ["/a", "/b", "/c"], "rag_roots_before": ["/a", "/b"]}
    assert _change(client, OWNER_KEY, made["id"], {"rag_roots": ["/a"]}).status_code == 200
    assert _change(client, OWNER_KEY, made["id"], old).status_code == 409
    assert _stored(made["id"])["rag_roots"] == ["/a"]
    assert _change(client, OWNER_KEY, made["id"], {**old, "rag_roots_before": ["/a"]}).status_code == 200
    assert _change(client, OWNER_KEY, made["id"], {**old, "rag_roots_before": "/a"}).status_code == 400
    assert _change(client, OWNER_KEY, made["id"], {"rag_roots_before": ["/a"]}).status_code == 400


def test_an_admin_key_reaches_everything_whatever_is_set(client):
    made = auth.create_key("laptop", ["admin"], allow_privileged=True)
    hashed = auth.key_hash_of(made["id"])
    before = auth.cuts_at_start(hashed)
    assert _change(client, OWNER_KEY, made["id"], {"rag_roots": ["/a"], "fs_access": "none"}).status_code == 200
    assert auth.key_hash_live_checked(hashed, before) is True


@pytest.mark.parametrize("body", [
    {"fs_access": "shared"}, {"fs_access": None}, {"rag_roots": "/docs"}, {"rag_roots": [1]}, {"rag_roots": [""]},
    {"rag_roots": ["/docs", "  "]}, {"rag_roots": ["/\ud800"]}, {"rag_roots": None}, {"owner_provider_keys": "yes"}])
def test_anything_else_is_refused_and_changes_nothing(client, body):
    made = auth.create_key("phone", ["rag"], rag_roots=["/docs"])
    before = _stored(made["id"])
    assert _change(client, OWNER_KEY, made["id"], body).status_code == 400
    assert _stored(made["id"]) == before


@pytest.mark.parametrize("body", [{"fs_access": "host"}, {"rag_roots": []}, {"owner_provider_keys": True}])
def test_a_key_that_only_manages_keys_changes_none_of_it(client, body):
    asker = auth.create_key("device", ["keys:admin"], allow_privileged=True)
    made = auth.create_key("phone", ["rag"], rag_roots=["/docs"])
    for target in (asker, made):
        before = _stored(target["id"])
        assert _change(client, asker["key"], target["id"], body).status_code == 403
        assert {**_stored(target["id"]), "last_used": None} == {**before, "last_used": None}


def test_an_admin_key_gives_the_provider_keys_only_when_it_may_use_them_itself(client):
    without = auth.create_key("a", ["admin"], allow_privileged=True)
    with_them = auth.create_key("b", ["admin"], allow_privileged=True, owner_provider_keys=True)
    made = auth.create_key("phone", ["coder"])
    for target in (made, without):
        assert _change(client, without["key"], target["id"], {"owner_provider_keys": True}).status_code == 403
        assert _stored(target["id"])["owner_provider_keys"] is False
    assert _change(client, with_them["key"], made["id"], {"owner_provider_keys": True}).status_code == 200
    assert _change(client, without["key"], made["id"], {"owner_provider_keys": False}).status_code == 200


def test_in_the_terminal(home):
    from click.testing import CliRunner
    made = auth.create_key("phone", ["rag"])

    def run(*args):
        return CliRunner().invoke(main, ["key", "change", made["id"], *args])

    assert run("--fs-access", "host", "--rag-root", "/a", "--rag-root", "/b", "--allow-owner-provider-keys").exit_code == 0
    got = _stored(made["id"])
    assert (got["fs_access"], got["rag_roots"], got["owner_provider_keys"]) == ("host", ["/a", "/b"], True)
    assert run("--general-folders", "--no-owner-provider-keys").exit_code == 0
    got = _stored(made["id"])
    assert (got["fs_access"], got["rag_roots"], got["owner_provider_keys"]) == ("host", [], False)
    assert run("--general-folders", "--rag-root", "/a").exit_code == 2
    assert run("--rag-root", "").exit_code == 1
    assert run().exit_code == 2
    assert _stored(made["id"])["rag_roots"] == []
