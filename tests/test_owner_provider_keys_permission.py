# SPDX-License-Identifier: AGPL-3.0-or-later
"""The per-key permission to spend the owner's Claude and OpenAI keys: absent
means no, it is set when the key is created, and only the owner, or an admin key
that has it, may set it."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from localm import auth
from localm.inference.http_server import create_app

OWNER_KEY = "owner-admin-key-permission-0123456789"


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
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    return h


@pytest.fixture
def client(home, monkeypatch):
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    with TestClient(create_app(None)) as c:
        yield c


def _h(key):
    return {"Authorization": f"Bearer {key}"}


def _mint(c, key, **extra):
    return c.post("/v1/keys", headers=_h(key),
                  json={"name": "n", "scopes": ["chat"], **extra})


def _record(home, key_id):
    records = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    return next(r for r in records if r["id"] == key_id)


def test_a_new_key_is_not_allowed_unless_asked(home):
    made = auth.create_key("phone", ["coder"])
    assert made["owner_provider_keys"] is False
    assert auth.may_use_owner_provider_keys(auth.key_hash_of(made["id"])) is False


def test_an_allowed_key_is_recorded_listed_and_answered(home):
    made = auth.create_key("phone", ["coder"], owner_provider_keys=True)
    assert made["owner_provider_keys"] is True
    assert _record(home, made["id"])["owner_provider_keys"] is True
    assert auth.list_keys()[0]["owner_provider_keys"] is True
    assert auth.may_use_owner_provider_keys(auth.key_hash_of(made["id"])) is True


def test_an_old_record_is_not_allowed(home):
    made = auth.create_key("phone", ["coder"], owner_provider_keys=True)
    records = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    del records[0]["owner_provider_keys"]
    (home / "auth.json").write_text(json.dumps(records), encoding="utf-8")
    assert auth.list_keys()[0]["owner_provider_keys"] is False
    assert auth.may_use_owner_provider_keys(auth.key_hash_of(made["id"])) is False


@pytest.mark.parametrize("stored", ["true", 1, "yes", [True]])
def test_only_a_stored_true_counts(home, stored):
    made = auth.create_key("phone", ["coder"])
    records = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    records[0]["owner_provider_keys"] = stored
    (home / "auth.json").write_text(json.dumps(records), encoding="utf-8")
    assert auth.may_use_owner_provider_keys(auth.key_hash_of(made["id"])) is False


def test_a_revoked_expired_or_unknown_key_is_not_allowed(home):
    gone = auth.create_key("a", ["coder"], owner_provider_keys=True)
    gone_hash = auth.key_hash_of(gone["id"])
    auth.revoke_key(gone["id"])
    old = auth.create_key("b", ["coder"], owner_provider_keys=True, expires=1.0)
    assert auth.may_use_owner_provider_keys(gone_hash) is False
    assert auth.may_use_owner_provider_keys(auth.key_hash_of(old["id"])) is False
    assert auth.may_use_owner_provider_keys("") is False
    assert auth.may_use_owner_provider_keys(None) is False


def test_the_owner_key_may_grant_it(client, home):
    resp = _mint(client, OWNER_KEY, owner_provider_keys=True)
    assert resp.status_code == 200, resp.text
    assert resp.json()["owner_provider_keys"] is True
    assert _record(home, resp.json()["id"])["owner_provider_keys"] is True


def test_an_admin_key_may_grant_it_only_when_it_has_it(client, home):
    without = auth.create_key("a", ["admin"], allow_privileged=True)["key"]
    having = auth.create_key("b", ["admin"], allow_privileged=True,
                             owner_provider_keys=True)["key"]
    refused = _mint(client, without, owner_provider_keys=True)
    assert refused.status_code == 403, refused.text
    allowed = _mint(client, having, owner_provider_keys=True)
    assert allowed.status_code == 200, allowed.text
    assert [k["name"] for k in auth.list_keys()] == ["a", "b", "n"]


def test_a_keys_admin_key_cannot_grant_it(client, home):
    minter = auth.create_key("m", ["keys:admin", "chat"], allow_privileged=True,
                             owner_provider_keys=True)["key"]
    resp = _mint(client, minter, owner_provider_keys=True)
    assert resp.status_code == 403, resp.text
    assert _mint(client, minter, owner_provider_keys=False).status_code == 200


def test_open_mode_cannot_grant_it(home):
    with TestClient(create_app(None)) as c:
        token = getattr(c.app.state, "shell_token", "") or ""
        resp = c.post("/v1/keys", headers={"Authorization": f"Bearer {token}"},
                      json={"name": "n", "scopes": ["chat"], "owner_provider_keys": True})
    assert resp.status_code == 403, resp.text
    assert auth.list_keys() == []


@pytest.mark.parametrize("value", ["true", 1, "no", []])
def test_a_value_that_is_not_true_or_false_is_refused(client, home, value):
    resp = _mint(client, OWNER_KEY, owner_provider_keys=value)
    assert resp.status_code == 400, resp.text
    assert auth.list_keys() == []


def test_the_key_list_over_http_says_who_may(client, home):
    auth.create_key("yes", ["chat"], owner_provider_keys=True)
    auth.create_key("no", ["chat"])
    rows = client.get("/v1/keys", headers=_h(OWNER_KEY)).json()["keys"]
    assert [(r["name"], r["owner_provider_keys"]) for r in rows] == [("yes", True),
                                                                     ("no", False)]


def test_the_terminal_creates_and_lists_the_permission(cli_runner, monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("COLUMNS", raising=False)
    from localm.cli import main
    out = cli_runner.invoke(main, ["key", "create", "dev", "--scope", "coder",
                                   "--allow-owner-provider-keys"])
    assert out.exit_code == 0, out.output
    assert "may use your Claude and OpenAI keys" in " ".join(out.output.split())
    plain = cli_runner.invoke(main, ["key", "create", "other", "--scope", "coder"])
    assert "may use your Claude" not in " ".join(plain.output.split())
    assert [k["owner_provider_keys"] for k in auth.list_keys()] == [True, False]
    listed = cli_runner.invoke(main, ["key", "list"]).output
    assert "Your" in listed and "keys" in listed
    rows = {name: [cell.strip() for cell in line.split("\u2502")]
            for line in listed.splitlines() for name in ("dev", "other")
            if f" {name} " in line}
    assert "yes" in rows["dev"] and "no" not in rows["dev"], listed
    assert "no" in rows["other"] and "yes" not in rows["other"], listed
