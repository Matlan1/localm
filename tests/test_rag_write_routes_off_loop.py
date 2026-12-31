# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Knowledge write routes that open an existing collection (add, upload,
re-embed, repair, remove-document) do it on a worker thread: on a snapshot-cache
miss the open parses chunks.jsonl and vectors.json. The credential write of
PATCH /v1/config takes a cross-process lock that waits in a blocking sleep, so it
runs on a worker thread too."""
from __future__ import annotations

import asyncio
import base64
import json
import time

import pytest
from fastapi.testclient import TestClient

from localm.inference.http_server import create_app
from localm.rag.store import Collection

OWNER_KEY = "owner-key-rag-write-routes-off-loop"


def _owner():
    return {"Authorization": f"Bearer {OWNER_KEY}"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    import localm.config as cfg
    home = tmp_path / ".localm"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    app = create_app(None)
    from localm.plugins.engine import PluginManager
    PluginManager(app, external_root=tmp_path / "noplugins").install("rag")
    with TestClient(app) as c:
        yield c, home


def _cold_collection(home):
    base = home / "rag"
    coll = Collection("cold", base=base).create()
    coll._chunks = [{"text": "wind energy", "source": "f.txt", "pos": 0}]
    coll._vectors = [[1.0, 0.0, 0.0]]
    coll._save()
    meta_path = base / "cold" / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("_stats_cache", None)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return base


@pytest.fixture
def load_spy(monkeypatch):
    calls = []
    orig = Collection._load

    def spy(self, *args, **kwargs):
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        calls.append(on_loop)
        return orig(self, *args, **kwargs)

    monkeypatch.setattr(Collection, "_load", spy)
    return calls


@pytest.mark.parametrize("path,body", [
    ("reembed", None),
    ("repair", {"embed": False, "confirm": True}),
    ("remove-doc", {"path": "nowhere.txt"}),
    ("remove-gone", {"docs": ["nowhere.txt"]}),
])
def test_opening_a_cold_collection_runs_off_the_event_loop(client, load_spy, path, body):
    c, home = client
    _cold_collection(home)
    load_spy.clear()
    kwargs = {"headers": _owner()}
    if body is not None:
        kwargs["json"] = body
    r = c.post(f"/api/rag/collections/cold/{path}", **kwargs)
    assert r.status_code in (200, 400, 404), r.text
    assert load_spy, f"{path}: the cold collection was never opened"
    assert not any(load_spy), f"{path}: Collection._load ran on the event loop thread"


@pytest.mark.parametrize("path,body", [
    ("add", {"paths": []}),
    ("upload", {"files": []}),
])
def test_add_and_upload_do_not_open_the_collection_in_the_request(client, load_spy, path, body):
    c, home = client
    _cold_collection(home)
    load_spy.clear()
    r = c.post(f"/api/rag/collections/cold/{path}", headers=_owner(), json=body)
    assert r.status_code == 400, r.text
    assert load_spy == []


@pytest.mark.parametrize("path,body", [
    ("add", {"paths": ["x"]}),
    ("upload", {"files": []}),
])
@pytest.mark.parametrize("name,status", [("missing", 404), ("bad..name", 400)])
def test_add_and_upload_still_refuse_a_missing_or_invalid_collection(client, path, body, name, status):
    c, _home = client
    r = c.post(f"/api/rag/collections/{name}/{path}", headers=_owner(), json=body)
    assert r.status_code == status, r.text


def test_an_upload_opens_the_collection_off_the_event_loop_in_its_job(client, load_spy):
    c, home = client
    _cold_collection(home)
    load_spy.clear()
    r = c.post("/api/rag/collections/cold/upload", headers=_owner(), json={
        "embed": False,
        "files": [{"filename": "new.txt",
                   "content_b64": base64.b64encode(b"new text").decode()}]})
    assert r.status_code == 200, r.text
    job_id = r.json()["job_id"]
    deadline = time.monotonic() + 30
    status = None
    while time.monotonic() < deadline:
        ops = c.get("/api/activity", headers=_owner()).json()["operations"]
        status = next((o["status"] for o in ops if o["id"] == job_id), None)
        if status not in (None, "running", "queued"):
            break
        time.sleep(0.05)
    assert status == "done"
    assert load_spy and not any(load_spy), load_spy
    docs = Collection("cold", base=home / "rag").docs()
    assert "upload:new.txt" in [d["path"] for d in docs]


def test_the_credential_write_of_a_config_save_runs_off_the_event_loop(client, monkeypatch):
    c, _home = client
    seen = []

    def spy(updates):
        try:
            asyncio.get_running_loop()
            seen.append("loop")
        except RuntimeError:
            seen.append("thread")
        return []

    monkeypatch.setattr("localm.model_source_credentials.set_credentials", spy)
    r = c.patch("/v1/config", headers=_owner(), json={"hf_token": "hf_abcdefghijklmnop"})
    assert r.status_code == 200, r.text
    assert seen == ["thread"]


@pytest.mark.parametrize("who", ["owner", "key"])
def test_the_list_and_the_details_are_put_together_off_the_event_loop(client, monkeypatch, who):
    from localm import auth
    c, home = client
    Collection("kb", base=home / "rag").create().add_uploads([{"filename": "a.txt", "data": b"wind energy"}])
    headers = _owner() if who == "owner" else {"Authorization": f"Bearer {auth.create_key('k', ['rag'])['key']}"}
    on_loop = []
    real = Collection._peek_meta.__func__

    def spy(cls, *args, **kwargs):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(cls, *args, **kwargs)

    monkeypatch.setattr(Collection, "_peek_meta", classmethod(spy))
    for at in ("", "/kb", "/kb/gone"):
        on_loop.clear()
        assert c.get(f"/api/rag/collections{at}", headers=headers).status_code == 200
        assert not any(on_loop) and (on_loop or at == "/kb/gone"), at
    on_loop.clear()
    assert c.post("/api/rag/collections/kb/remove-doc", json={"path": "upload:none.txt"}, headers=headers).status_code == 404
    assert not any(on_loop) and bool(on_loop) is (who == "key")


def test_what_a_key_is_not_shown_is_worked_out_off_the_event_loop(client, monkeypatch):
    from localm import auth
    from localm.rag._store import leftout
    c, home = client
    chats = home / "chats"
    chats.mkdir()
    (chats / "c.json").write_text("a chat about wind", encoding="utf-8")
    for name, also in (("mixed", [{"filename": "a.txt", "data": b"wind energy"}]), ("hidden", [])):
        coll = Collection(name, base=home / "rag").create()
        coll.add_paths([str(chats)])
        coll.add_uploads(also)
    key = {"Authorization": f"Bearer {auth.create_key('k', ['rag'])['key']}"}
    on_loop = []
    real = leftout.only_for_owner

    def spy(*args):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real(*args)

    monkeypatch.setattr(leftout, "only_for_owner", spy)
    for method, at, body, status in (("GET", "", None, 200), ("GET", "/mixed", None, 200), ("GET", "/mixed/gone", None, 200),
                                     ("POST", "/mixed/repair", {"embed": False}, 400), ("GET", "/hidden", None, 404),
                                     ("POST", "", {"name": "hidden"}, 200)):
        on_loop.clear()
        r = c.request(method, f"/api/rag/collections{at}", json=body, headers=key)
        assert r.status_code == status and on_loop and not any(on_loop), (method, at, r.text)
