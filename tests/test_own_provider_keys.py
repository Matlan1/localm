# SPDX-License-Identifier: AGPL-3.0-or-later
"""A LocaLM key saves its own Claude and OpenAI keys: only it spends them, nobody
reads them back, and they go when the LocaLM key does."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from localm import auth
from localm import model_source_credentials as msc
from localm.plugins.coder import model_catalog
from localm.plugins.coder.backends.http import HTTPBackend
from localm.plugins.coder.providers import Payer, saved_key
from tests._provider_standin import point_at, serving

pytestmark = pytest.mark.usefixtures("close_coder_sessions")

OWNER_KEY = "owner-admin-key-own-0123456789"
MINE = "sk-ant-holders-own-0123456789"
THEIRS = "sk-ant-second-holder-0123456789"


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    h = tmp_path / ".localm"
    h.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LOCALM_HOME", str(h))
    monkeypatch.setattr(cfg, "HOME_DIR", h)
    monkeypatch.setattr(cfg, "MODELS_DIR", h / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", h / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", h / "registry.json")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    import localm.netpolicy as np
    real = np.check_url

    def check_url(url, **kw):
        # The providers' own addresses are not looked up in a test.
        if url.startswith(("https://api.anthropic.com", "https://api.openai.com")):
            return None
        return real(url, **kw)

    monkeypatch.setattr(np, "check_url", check_url)
    from localm.config import update_config
    update_config(lambda c: c.update({"coder_mode": "log"}))
    return h


def _made(name, scopes=("coder",), **kw):
    made = auth.create_key(name, list(scopes), allow_privileged=True, **kw)
    return made, auth.key_hash_of(made["id"])


def _save(key_id, value, name="anthropic_api_key"):
    return msc.set_credentials({name: value}, key_id=key_id)


def _stored(home):
    return json.loads((home / "model_source_credentials.json").read_text("utf-8"))


# ---- the store -------------------------------------------------------------- #

def test_save_replace_and_remove_touch_only_that_keys_entry(home):
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    _save("aaaa", MINE)
    _save("bbbb", THEIRS)
    _save("aaaa", "sk-ant-replaced-0123456789")
    stored = _stored(home)
    assert stored["anthropic_api_key"] == "sk-owner-0123456789"
    assert stored["localm_keys"]["aaaa"] == {
        "anthropic_api_key": "sk-ant-replaced-0123456789"}
    _save("aaaa", "")
    assert "aaaa" not in _stored(home)["localm_keys"]
    assert _stored(home)["localm_keys"]["bbbb"] == {"anthropic_api_key": THEIRS}


def test_a_key_entry_takes_only_the_two_provider_names(home):
    for name in ("hf_token", "civitai_api_key", "tavily_api_key"):
        with pytest.raises(ValueError):
            _save("aaaa", "value-0123456789", name)
    with pytest.raises(ValueError) as e:
        _save("aaaa", "sk has spaces")
    assert "sk has spaces" not in str(e.value)
    assert not (home / "model_source_credentials.json").exists()


def test_an_unreadable_file_is_never_overwritten(home):
    path = home / "model_source_credentials.json"
    path.write_bytes(b"{not json")
    from localm.storekit import ConfigUnreadable
    with pytest.raises(ConfigUnreadable):
        _save("aaaa", MINE)
    assert path.read_bytes() == b"{not json"


def test_saved_holder_keys_are_removed_from_reports(home):
    _save("aaaa", MINE)
    assert MINE in msc.known_secrets()


@pytest.mark.parametrize("value", [MINE, "holder-key-without-a-prefix-0123456789"])
def test_a_holders_key_in_a_log_line_is_removed_from_a_report(home, value):
    from localm.bugreport.scrub import _scrub_secrets
    _save("aaaa", value)
    line = f"ERROR the provider refused the request made with {value} just now"
    scrubbed = _scrub_secrets(line)
    assert value not in scrubbed and "the provider refused" in scrubbed


# ---- which key is used ------------------------------------------------------- #

def test_a_holders_own_key_comes_before_the_owners(home):
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    made, key_hash = _made("k", owner_provider_keys=True)
    key = saved_key("anthropic", Payer(key_hash))
    assert (key(), key.source()) == ("sk-owner-0123456789", "saved")
    _save(made["id"], MINE)
    assert (key(), key.source()) == (MINE, "own")


def test_a_key_without_the_permission_gets_its_own_and_nothing_else(home):
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    mine, my_hash = _made("a")
    other, other_hash = _made("b")
    _save(mine["id"], MINE)
    assert saved_key("anthropic", Payer(my_hash))() == MINE
    theirs = saved_key("anthropic", Payer(other_hash))
    assert theirs() == ""
    assert "save yours in the Coder tab" in theirs.advice()
    assert saved_key("anthropic")() == "sk-owner-0123456789"


def test_an_unreadable_file_refuses_a_holder_even_when_allowed(home, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env-owner-0123456789")
    _, key_hash = _made("k", owner_provider_keys=True)
    (home / "model_source_credentials.json").write_bytes(b"{not json")
    key = saved_key("anthropic", Payer(key_hash, page=True))
    assert key() == ""
    assert key.source() == "unreadable"
    assert "cannot be read" in key.advice()


# ---- the LocaLM key going away ---------------------------------------------- #

def test_revoke_removes_that_keys_saved_keys(home):
    mine, _ = _made("a")
    other, _ = _made("b")
    _save(mine["id"], MINE)
    _save(other["id"], THEIRS)
    auth.revoke_key(mine["id"])
    assert list(_stored(home)["localm_keys"]) == [other["id"]]


def test_clearing_all_keys_removes_every_holders_keys(home):
    mine, _ = _made("a")
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    _save(mine["id"], MINE)
    assert auth.clear_api_key() == []
    assert not _stored(home).get("localm_keys")
    assert _stored(home)["anthropic_api_key"] == "sk-owner-0123456789"


def test_an_expired_keys_saved_keys_are_dropped(home):
    old, _ = _made("old", expires=1.0)
    _save(old["id"], MINE)
    assert auth.drop_dead_own_keys() == 1
    assert MINE not in (home / "model_source_credentials.json").read_text("utf-8")


def test_an_unreadable_key_list_drops_nothing(home):
    mine, _ = _made("a")
    _save(mine["id"], MINE)
    (home / "auth.json").write_bytes(b"{not json")
    assert auth.drop_dead_own_keys() == 0
    assert mine["id"] in _stored(home)["localm_keys"]


def test_a_removal_that_fails_is_reported(home, monkeypatch):
    mine, _ = _made("a")
    _save(mine["id"], MINE)

    def refuse(keep):
        raise OSError("read-only")

    monkeypatch.setattr(msc, "drop_own_credentials", refuse)
    problems: list = []
    assert auth.revoke_key(mine["id"], problems=problems) is True
    assert len(problems) == 1 and MINE not in problems[0]
    assert any("saved by key holders" in f["what"] for f in auth.clear_api_key())


# ---- the routes -------------------------------------------------------------- #

def _app(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    from localm.plugins.engine import PluginManager
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("coder")

    async def switch_model(name):
        pass

    from localm.plugins.gui.web import attach_gui
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=switch_model, active_model=lambda: "m")
    proj = tmp_path / "proj"
    proj.mkdir()
    app.state.root_dir = str(proj)
    return app, proj


def _h(key):
    return {"Authorization": f"Bearer {key}"}


def test_a_holder_saves_replaces_and_removes_their_key(home, tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    mine, _ = _made("a")
    other, _ = _made("b")
    _save(other["id"], THEIRS)
    with TestClient(app) as client:
        url = "/api/coder/provider-keys/anthropic"
        r = client.put(url, headers=_h(mine["key"]), json={"api_key": MINE})
        assert r.status_code == 200, r.text
        assert r.json()["own"] is True and MINE not in r.text
        seen = client.get("/api/coder/provider-keys", headers=_h(mine["key"]))
        assert seen.json() == {"holder": True, "providers": {
            "anthropic": {"own": True}, "openai": {"own": False}}}
        assert MINE not in seen.text
        r = client.put(url, headers=_h(mine["key"]), json={"api_key": ""})
        assert r.json()["own"] is False
        assert _stored(home)["localm_keys"] == {
            other["id"]: {"anthropic_api_key": THEIRS}}


def test_what_a_save_refuses_and_never_repeats(home, tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    mine, _ = _made("a")
    with TestClient(app) as client:
        url = "/api/coder/provider-keys/anthropic"
        for body in ({"api_key": "sk has spaces"}, {"api_key": 5}, {}, {"key": MINE}):
            r = client.put(url, headers=_h(mine["key"]), json=body)
            assert r.status_code == 400, (body, r.text)
            assert "sk has spaces" not in r.text and MINE not in r.text
        r = client.put(url, headers=_h(OWNER_KEY), json={"api_key": MINE})
        assert r.status_code == 409 and "Settings" in r.json()["detail"]
        assert client.put("/api/coder/provider-keys/huggingface", headers=_h(mine["key"]),
                          json={"api_key": MINE}).status_code == 404
        (home / "model_source_credentials.json").write_bytes(b"{not json")
        r = client.put(url, headers=_h(mine["key"]), json={"api_key": MINE})
        assert r.status_code == 409 and MINE not in r.text


def test_a_plain_coder_key_uses_its_own_key_and_no_address(home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    mine, _ = _made("a")
    _save(mine["id"], MINE)
    with TestClient(app) as client:
        body = {"cwd": str(proj), "mode": "log", "backend": "anthropic"}
        r = client.post("/api/coder/sessions", headers=_h(mine["key"]), json=body)
        assert r.status_code == 200, r.text
        assert any("with your saved key" in n for n in r.json()["notes"])
        assert app.state.coder_sessions.get(r.json()["id"]).cwd == proj.resolve()
        assert r.json()["cwd"].endswith("proj") and r.json()["cwd"] != str(proj.resolve())
        r = client.post("/api/coder/sessions", headers=_h(mine["key"]),
                        json={**body, "backend": "url",
                              "backend_url": "http://127.0.0.1:11434/v1"})
        assert r.status_code == 403, r.text


def test_the_note_says_when_a_saved_key_also_pays_the_review(home, tmp_path, monkeypatch):
    from localm.config import update_config
    update_config(lambda c: c.update({"coder_review": True,
                                      "coder_reviewer": "anthropic"}))
    app, proj = _app(tmp_path, monkeypatch)
    mine, _ = _made("a", ["coder:full"])
    _save(mine["id"], MINE)
    with TestClient(app) as client:
        r = client.post("/api/coder/sessions", headers=_h(mine["key"]),
                        json={"cwd": str(proj), "mode": "log"})
        assert r.status_code == 200, r.text
        assert any("review of its changes is billed to your saved Anthropic key" in n
                   for n in r.json()["notes"]), r.json()["notes"]


def test_the_owner_sees_which_keys_saved_one_and_can_remove_it(home, tmp_path, monkeypatch):
    mine, _ = _made("a")
    _save(mine["id"], MINE)
    from localm.inference.http_server import create_app
    with TestClient(create_app(None)) as client:
        r = client.get("/v1/keys", headers=_h(OWNER_KEY))
        assert r.json()["keys"][0]["own_provider_keys"] == ["anthropic"]
        assert MINE not in r.text
        url = f"/v1/keys/{mine['id']}/provider-keys"
        assert client.delete(url, headers=_h(mine["key"])).status_code == 403
        assert client.delete(url, headers=_h(OWNER_KEY)).status_code == 200
        assert client.delete("/v1/keys/nope/provider-keys",
                             headers=_h(OWNER_KEY)).status_code == 404
        r = client.get("/v1/keys", headers=_h(OWNER_KEY))
        assert r.json()["keys"][0]["own_provider_keys"] == []


def test_the_model_list_asks_with_the_callers_own_key(home, tmp_path, monkeypatch):
    from localm.config import update_config
    # A running session holds its server to the network policy, the stand-in too.
    update_config(lambda c: c.update({"net_allow_private": True}))
    app, proj = _app(tmp_path, monkeypatch)
    mine, _ = _made("a")
    other, _ = _made("b")
    _save(mine["id"], MINE)
    with serving() as server, TestClient(app) as client:
        point_at(server, monkeypatch)
        server.model_rows = [{"id": "claude-opus-5-6"}]
        url = "/api/coder/providers/anthropic/models"

        def keys_asked():
            return [r["headers"].get("x-api-key") for r in server.requests]

        r = client.post(url, headers=_h(mine["key"]), json={})
        assert r.status_code == 200, r.text
        assert r.json()["models"] == ["claude-opus-5-6"], r.json()
        assert MINE not in r.text
        assert keys_asked() == [MINE]
        r = client.post(url, headers=_h(other["key"]), json={})
        assert r.json()["models"] == [] and keys_asked() == [MINE]
        r = client.post(url, headers=_h(other["key"]),
                        json={"backend_api_key": "sk-typed-0123456789"})
        assert r.json()["models"] == ["claude-opus-5-6"], r.json()
        assert keys_asked()[-1] == "sk-typed-0123456789"
        assert "sk-typed" not in r.text
        r = client.post("/api/coder/providers/url/models", headers=_h(mine["key"]),
                        json={"backend_url": "http://127.0.0.1:11434/v1"})
        assert r.status_code == 403
        sid = client.post("/api/coder/sessions", headers=_h(mine["key"]), json={
            "cwd": str(proj), "mode": "log", "backend": "anthropic"}).json()["id"]
        r = client.post(url, headers=_h(mine["key"]), json={"session_id": sid})
        assert r.json()["models"] == ["claude-opus-5-6"], r.json()
        assert client.post(url, headers=_h(other["key"]),
                           json={"session_id": sid}).status_code == 404


def test_the_owners_named_model_is_remembered(home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    mine, _ = _made("a")
    _save(mine["id"], MINE)
    from localm.config import load_config
    with serving() as server, TestClient(app) as client:
        point_at(server, monkeypatch)
        server.model_rows = [{"id": "claude-sonnet-5-6"}]
        body = {"cwd": str(proj), "mode": "log", "backend": "anthropic",
                "backend_model": "claude-sonnet-5-6"}
        assert client.post("/api/coder/sessions", headers=_h(mine["key"]),
                           json=body).status_code == 200
        assert not load_config().get("coder_anthropic_model")
        assert client.post("/api/coder/sessions", headers=_h(OWNER_KEY),
                           json=body).status_code == 200
        deadline = time.monotonic() + 10
        while (load_config().get("coder_anthropic_model") != "claude-sonnet-5-6"
               and time.monotonic() < deadline):
            time.sleep(0.05)
        assert load_config().get("coder_anthropic_model") == "claude-sonnet-5-6"


def test_a_start_does_not_wait_for_the_model_check(home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    asked, answer = threading.Event(), threading.Event()

    def silent(self, model):
        asked.set()
        answer.wait(20)
        return model_catalog.ModelCheck(False)

    monkeypatch.setattr(HTTPBackend, "provider_model_check", silent)
    with serving() as server, TestClient(app) as client:
        point_at(server, monkeypatch)
        start = time.monotonic()
        r = client.post("/api/coder/sessions", headers=_h(OWNER_KEY), json={
            "cwd": str(proj), "mode": "log", "backend": "anthropic",
            "backend_model": "claude-sonnet-5-6"})
        took = time.monotonic() - start
        answer.set()
        assert r.status_code == 200 and asked.wait(5)
        assert took < 15, took


def test_an_allowed_admin_key_spends_the_owners_money_never_a_holders(
        home, tmp_path, monkeypatch):
    app, proj = _app(tmp_path, monkeypatch)
    msc.set_credentials({"anthropic_api_key": "sk-owner-0123456789"})
    admin, _ = _made("admin", ["admin"], owner_provider_keys=True)
    mine, _ = _made("a", ["coder:full"], owner_provider_keys=True)
    with TestClient(app) as client:
        def session_of(key):
            r = client.post("/api/coder/sessions", headers=_h(key), json={
                "cwd": str(proj), "mode": "log", "backend": "anthropic"})
            assert r.status_code == 200, r.text
            return r.json()["id"]

        def as_admin(sid):
            return client.post("/api/coder/providers/anthropic/models",
                               headers=_h(admin["key"]), json={"session_id": sid})

        with serving() as server:
            point_at(server, monkeypatch)
            on_owners = session_of(mine["key"])
            assert as_admin(on_owners).status_code == 200
            client.delete(f"/api/coder/sessions/{on_owners}", headers=_h(OWNER_KEY))
            _save(mine["id"], MINE)
            on_own = session_of(mine["key"])
            assert as_admin(on_own).status_code == 403
            assert client.post(f"/api/coder/sessions/{on_own}/message",
                               headers=_h(admin["key"]),
                               json={"text": "hi"}).status_code == 403


def test_a_job_reviewed_on_a_holders_saved_key_is_theirs(home, tmp_path, monkeypatch):
    from localm.config import update_config
    from localm.plugins.builtin.jobs.plug import _check_owner_spending
    from localm.plugins.builtin.jobs.runner import reviewer_key_source
    from localm.plugins.builtin.jobs.store import Job
    update_config(lambda c: c.update({"coder_review": True,
                                      "coder_reviewer": "anthropic"}))
    mine, key_hash = _made("a", ["coder:full"])

    def job():
        return Job(name="j", task_kind="coder", prompt="p", schedule_kind="interval",
                   schedule="60", cwd=str(tmp_path), allow_shell=True, owner=key_hash)

    assert reviewer_key_source(job()) is None
    _save(mine["id"], MINE)
    assert reviewer_key_source(job()) == "own"

    admin, admin_hash = _made("admin", ["admin"], owner_provider_keys=True)
    monkeypatch.setattr("localm.inference.http_server.principal_id",
                        lambda request: admin_hash)
    monkeypatch.setattr("localm.inference.http_server.caller_may_use_owner_keys",
                        lambda request: True)
    with pytest.raises(HTTPException) as refused:
        _check_owner_spending(job(), None)
    assert refused.value.status_code == 403
