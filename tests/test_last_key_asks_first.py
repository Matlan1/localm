# SPDX-License-Identifier: AGPL-3.0-or-later
"""Removing the last API key while a key is required: with ``last_key`` in the request
nothing is removed before the person agrees to switch the requirement off as well."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localm import auth, model_source_credentials, scopes
from localm.config import load_config, update_config
from localm.inference.http_server import LAST_KEY_HEADER, create_app

CLEAR = "/api/auth/key/clear"


@pytest.fixture
def owner(monkeypatch):
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    key = auth.regenerate_key()
    return TestClient(create_app(None), headers={"Authorization": f"Bearer {key}"})


def test_ask_removes_nothing_while_the_setting_requires_a_key(owner):
    update_config(lambda cfg: cfg.update(require_auth=True))
    r = owner.post(CLEAR, json={"last_key": "ask"})
    assert r.status_code == 409, r.text
    assert r.headers[LAST_KEY_HEADER] == "setting"
    assert auth.key_file().exists()
    assert load_config()["require_auth"] is True
    assert owner.get("/v1/config").status_code == 200, "still signed in"


def test_open_switches_the_setting_off_and_removes_the_key(owner):
    update_config(lambda cfg: cfg.update(require_auth=True))
    r = owner.post(CLEAR, json={"last_key": "open"})
    assert r.json() == {"cleared": True, "warnings": [], "still_protected": None}
    assert not auth.key_file().exists()
    assert load_config()["require_auth"] is False


def _held_open(monkeypatch, held):
    """Make every attempt to delete the file *held* fail, as while another program has it open."""
    delete = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == held:
            raise PermissionError(13, "in use by another program")
        return delete(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)


def test_a_key_that_cannot_be_deleted_leaves_the_setting_on(owner, monkeypatch):
    update_config(lambda cfg: cfg.update(require_auth=True))
    _held_open(monkeypatch, auth.key_file())
    r = owner.post(CLEAR, json={"last_key": "open"})
    assert r.json() == {"cleared": False, "warnings": ["the API key file"], "still_protected": "key"}
    assert load_config()["require_auth"] is True
    assert owner.get("/v1/config").status_code == 200, "the key still works"


def _derivation_records_stay(monkeypatch):
    _held_open(monkeypatch, auth.owner_kdf_file())
    return "the owner key derivation records"


def _saved_keys_stay(_monkeypatch):
    path = model_source_credentials.credentials_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ damaged", encoding="utf-8")
    return "the Claude and OpenAI keys saved by key holders"


@pytest.mark.parametrize("leftover", [_derivation_records_stay, _saved_keys_stay])
def test_a_leftover_that_lets_nobody_in_keeps_the_setting_off(owner, monkeypatch, leftover):
    update_config(lambda cfg: cfg.update(require_auth=True))
    what = leftover(monkeypatch)
    r = owner.post(CLEAR, json={"last_key": "open"})
    assert r.json() == {"cleared": False, "warnings": [what], "still_protected": None}
    assert not auth.any_key_configured()
    assert load_config()["require_auth"] is False, "nobody would get in any more"


@pytest.mark.parametrize("last_key", ["ask", "open"])
def test_a_requirement_from_the_environment_keeps_the_key(owner, monkeypatch, last_key):
    monkeypatch.setenv("LOCALM_REQUIRE_AUTH", "1")
    r = owner.post(CLEAR, json={"last_key": last_key})
    assert r.status_code == 409, r.text
    assert r.headers[LAST_KEY_HEADER] == "environment"
    assert auth.key_file().exists()


def test_a_setting_that_cannot_be_written_keeps_the_key(owner, monkeypatch):
    from localm import config
    update_config(lambda cfg: cfg.update(require_auth=True))

    def unreadable(_change):
        raise config.ConfigUnreadable("config.json cannot be read")

    monkeypatch.setattr(config, "update_config", unreadable)
    assert owner.post(CLEAR, json={"last_key": "open"}).status_code == 409
    assert auth.key_file().exists()


@pytest.mark.parametrize("body", [None, {"last_key": "ask"}])
def test_nothing_is_asked_where_nobody_is_locked_out(owner, body):
    r = owner.post(CLEAR, json=body) if body else owner.post(CLEAR)
    assert r.json() == {"cleared": True, "warnings": [], "still_protected": None}


@pytest.mark.parametrize("sent", [{"json": {"last_key": "yes"}}, {"json": [1]}, {"content": b"{"}])
def test_a_wrong_body_removes_nothing(owner, sent):
    assert owner.post(CLEAR, **sent).status_code == 400
    assert auth.key_file().exists()


def test_the_last_named_key_is_kept_too(owner):
    auth.clear_api_key()
    admin = auth.create_key("admin-device", [scopes.KEYS_ADMIN], allow_privileged=True)
    phone = auth.create_key("phone", ["models:read"])
    update_config(lambda cfg: cfg.update(require_auth=True))
    head = {"Authorization": f"Bearer {admin['key']}"}
    assert owner.delete(f"/v1/keys/{phone['id']}?last_key=ask", headers=head).status_code == 200
    r = owner.delete(f"/v1/keys/{admin['id']}?last_key=ask", headers=head)
    assert r.status_code == 409, r.text
    assert r.headers[LAST_KEY_HEADER] == "setting"
    assert [k["id"] for k in auth.list_keys()] == [admin["id"]]
    assert owner.delete(f"/v1/keys/{admin['id']}", headers=head).status_code == 200
