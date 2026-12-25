# SPDX-License-Identifier: AGPL-3.0-or-later
"""The owner lets an existing key chat, or stops it: over the API and in the
terminal, for the key itself and for a browser that is already signed in with it."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from localm import auth, mgmt_events, sessions
from localm.cli import main
from localm.inference.http_server import create_app

OWNER_KEY = "owner-key-chat-switch-0123456789"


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
    with TestClient(create_app(None)) as c:
        yield c


def _h(key):
    return {"Authorization": f"Bearer {key}"}


def _may_chat(c, **kw):
    """True when the chat route lets the caller past its scope check, whatever it
    answers after that (no model is loaded here)."""
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]}, **kw)
    assert r.status_code not in (401, 422), r.text
    if r.status_code == 403:
        assert "scope: chat" in r.text
    return r.status_code != 403


def _switch(c, key, key_id, body):
    return c.patch(f"/v1/keys/{key_id}", headers=_h(key), json=body)


def _stored(key_id):
    return next(r for r in json.loads(auth.keystore_file().read_text(encoding="utf-8"))
                if r["id"] == key_id)


@pytest.mark.parametrize("scopes", [[], ["image"]])
def test_the_owner_lets_a_key_chat_and_stops_it_again(client, scopes):
    made = auth.create_key("phone", scopes)
    before = _stored(made["id"])
    assert not _may_chat(client, headers=_h(made["key"]))

    on = _switch(client, OWNER_KEY, made["id"], {"chat": True})
    assert on.status_code == 200, on.text
    assert on.json() == {"id": made["id"], "scopes": sorted([*scopes, "chat"]), "can_chat": True}
    assert _may_chat(client, headers=_h(made["key"]))
    assert {**_stored(made["id"]), "scopes": None, "last_used": None} == {
        **before, "scopes": None, "last_used": None}

    off = _switch(client, OWNER_KEY, made["id"], {"chat": False})
    assert off.json() == {"id": made["id"], "scopes": scopes, "can_chat": False}
    assert not _may_chat(client, headers=_h(made["key"]))


def test_other_keys_are_not_touched(client):
    other = auth.create_key("pictures", ["image"])
    made = auth.create_key("phone", [])
    before = _stored(other["id"])
    assert _switch(client, OWNER_KEY, made["id"], {"chat": True}).status_code == 200
    assert _stored(other["id"]) == before
    assert not _may_chat(client, headers=_h(other["key"]))


def test_a_signed_in_browser_follows_the_key_without_a_new_sign_in(client):
    made = auth.create_key("phone", ["image"])
    assert client.post("/api/session", json={"key": made["key"]}).status_code == 200

    def browser():
        r = client.get("/api/session")
        assert r.status_code == 200, r.text
        return r.json()

    def chats():
        return _may_chat(client, headers={"X-CSRF-Token": browser()["csrf"]})

    assert browser()["scopes"] == ["image"] and not chats()
    auth.set_key_chat(made["id"], True)
    assert browser()["scopes"] == ["chat", "image"] and chats()
    auth.set_key_chat(made["id"], False)
    assert browser()["scopes"] == ["image"] and not chats()


def test_a_browsers_rights_come_from_the_key_and_not_from_the_copy(home):
    """The copy in the session store may be stale or altered; it grants nothing."""
    from localm.inference.http_server import _principal_from_token
    made = auth.create_key("phone", ["image"])
    sid = sessions.create(scopes={"image", "chat", "admin"},
                          key_hash=auth.key_hash_of(made["id"]),
                          fs_access="none", owner_key_minted=False)
    assert _principal_from_token(sid, "cookie")[0] == {"image"}


def test_the_copies_in_the_session_store_are_corrected(home):
    made, other = auth.create_key("phone", ["image"]), auth.create_key("tablet", ["image"])
    mine = [sessions.create(scopes={"image"}, key_hash=auth.key_hash_of(made["id"])) for _ in "12"]
    theirs = sessions.create(scopes={"image"}, key_hash=auth.key_hash_of(other["id"]))
    auth.set_key_chat(made["id"], True)
    assert [sessions.lookup(s)["scopes"] for s in mine] == [["chat", "image"]] * 2
    assert sessions.lookup(theirs)["scopes"] == ["image"]


def test_a_session_store_that_cannot_be_written_is_told_and_the_switch_holds(client, monkeypatch):
    made = auth.create_key("phone", [])
    monkeypatch.setattr(sessions, "set_scopes_by_key_hash", lambda *a: None)
    r = _switch(client, OWNER_KEY, made["id"], {"chat": True})
    assert r.status_code == 200 and r.json()["can_chat"] is True
    assert len(r.json()["warnings"]) == 1
    assert _may_chat(client, headers=_h(made["key"]))


@pytest.mark.parametrize("held", [["keys:admin"], ["keys:admin", "chat"]])
def test_a_keys_admin_key_cannot_switch_any_key_itself_included(client, held):
    device = auth.create_key("device", held, allow_privileged=True)
    made = auth.create_key("pictures", ["image"])
    for target in (made["id"], device["id"]):
        before = _stored(target)["scopes"]
        for value in (True, False):
            assert _switch(client, device["key"], target, {"chat": value}).status_code == 403
        assert _stored(target)["scopes"] == before


def test_a_key_without_keys_admin_cannot_switch_itself(client):
    made = auth.create_key("pictures", ["image"])
    assert _switch(client, made["key"], made["id"], {"chat": True}).status_code == 403
    assert _stored(made["id"])["scopes"] == ["image"]


def test_an_admin_key_may_switch_others_and_always_chats_itself(client):
    admin = auth.create_key("laptop", ["admin"], allow_privileged=True)
    made = auth.create_key("phone", [])
    assert _switch(client, admin["key"], made["id"], {"chat": True}).status_code == 200
    r = _switch(client, OWNER_KEY, admin["id"], {"chat": False})
    assert r.status_code == 400 and "admin" in r.text
    assert _stored(admin["id"])["scopes"] == ["admin"]


@pytest.mark.parametrize("body", [
    {}, {"chat": "yes"}, {"chat": 1}, {"chat": None}, {"scopes": ["admin"]},
    {"chat": True, "scopes": ["admin"]}, {"chat": True, "fs_access": "host"}])
def test_anything_but_one_yes_or_no_is_refused_and_changes_nothing(client, body):
    made = auth.create_key("phone", ["image"])
    before = _stored(made["id"])
    assert _switch(client, OWNER_KEY, made["id"], body).status_code == 400
    assert _stored(made["id"]) == before


def test_an_unknown_key_is_404(client):
    auth.create_key("phone", [])
    assert _switch(client, OWNER_KEY, "nosuch", {"chat": True}).status_code == 404


def test_an_unreadable_key_file_is_409_and_stays_as_it_is(client):
    made = auth.create_key("phone", [])
    auth.keystore_file().write_text("not json", encoding="utf-8")
    assert _switch(client, OWNER_KEY, made["id"], {"chat": True}).status_code == 409
    assert auth.keystore_file().read_text(encoding="utf-8") == "not json"


def test_the_list_and_a_new_key_say_whether_the_key_can_chat(client):
    made = {}
    for name, scopes in (("empty", []), ("pictures", ["image"]), ("phone", ["chat"]),
                         ("laptop", ["admin"])):
        r = client.post("/v1/keys", headers=_h(OWNER_KEY), json={"name": name, "scopes": scopes})
        assert r.status_code == 200, r.text
        made[name] = r.json()["can_chat"]
    listed = {k["name"]: k["can_chat"]
              for k in client.get("/v1/keys", headers=_h(OWNER_KEY)).json()["keys"]}
    assert made == listed == {"empty": False, "pictures": False, "phone": True, "laptop": True}


def test_a_switch_is_in_the_management_log(home, monkeypatch):
    seen = []
    monkeypatch.setattr(mgmt_events, "_write_gate", lambda: True)
    made = auth.create_key("phone", [])
    auth.set_key_chat(made["id"], True)
    for line in mgmt_events.log_path(home).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        seen.append((row["kind"], row.get("principal")))
    assert seen[-1] == ("key_changed", made["id"])


class TestTerminal:
    @pytest.fixture
    def run(self, home, cli_runner):
        def _run(*args):
            r = cli_runner.invoke(main, ["key", *args])
            return r.exit_code, " ".join(r.output.split())
        return _run

    def test_on_and_off(self, run):
        made = auth.create_key("phone", ["image"])
        code, out = run("chat", made["id"], "on")
        assert code == 0 and "can chat" in out
        assert _stored(made["id"])["scopes"] == ["chat", "image"]
        code, out = run("chat", made["id"], "off")
        assert code == 0 and "cannot chat" in out
        assert _stored(made["id"])["scopes"] == ["image"]
        assert "could not be saved" not in out

    def test_a_session_store_that_cannot_be_written_is_told(self, run, monkeypatch):
        made = auth.create_key("phone", [])
        sessions.create(scopes=set(), key_hash=auth.key_hash_of(made["id"]))

        def refuse(records):
            raise OSError("no")
        monkeypatch.setattr(sessions, "_save", refuse)
        code, out = run("chat", made["id"], "on")
        assert _stored(made["id"])["scopes"] == ["chat"]
        assert code == 0 and "can chat now" in out and "could not be saved" in out

    def test_unknown_key_admin_key_and_wrong_word_end_with_an_error(self, run):
        admin = auth.create_key("laptop", ["admin"], allow_privileged=True)
        code, out = run("chat", "nosuch", "on")
        assert code == 1 and "No such key" in out
        code, out = run("chat", admin["id"], "off")
        assert code == 1 and "admin" in out
        assert run("chat", admin["id"], "maybe")[0] == 2

    def test_the_list_says_which_keys_can_chat(self, home, cli_runner, monkeypatch):
        monkeypatch.delenv("COLUMNS", raising=False)
        auth.create_key("phone", ["chat"])
        auth.create_key("pictures", ["image"])
        listed = cli_runner.invoke(main, ["key", "list"]).output
        lines = listed.replace("\u2503", "\u2502").splitlines()
        table = [[cell.strip() for cell in line.split("\u2502")]
                 for line in lines if "\u2502" in line]
        column = {row[2]: row[table[0].index("Chat")] for row in table[1:]}
        assert column == {"phone": "yes", "pictures": "no"}, listed

    def test_create_says_when_the_key_cannot_chat_and_how_to_let_it(self, run):
        code, out = run("create", "pictures", "--scope", "image")
        made = auth.list_keys()[0]
        assert code == 0 and "cannot chat" in out and f"localm key chat {made['id']} on" in out
        assert "cannot chat" not in run("create", "phone", "--scope", "chat")[1]
        assert "cannot chat" not in run("create", "laptop", "--scope", "admin",
                                        "--allow-privileged")[1]
