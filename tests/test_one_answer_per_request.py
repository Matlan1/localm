# SPDX-License-Identifier: AGPL-3.0-or-later
"""Who a request is from, and what it may do, is answered once per request.

Nothing that fails or changes after that answer gives the request more.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from localm import auth, scopes, storekit
from localm.inference import http_server as hs
from localm.inference.routes._chat_bridge import derived_request

_ROOTS = ["/srv/only-this"]

_HELPERS = {
    "caller_scopes": hs.caller_scopes,
    "caller_auth_state": hs.caller_auth_state,
    "caller_grants": lambda r: hs.caller_grants(r, scopes.MODELS_WRITE),
    "caller_is_operator": hs.caller_is_operator,
    "caller_is_admin_key": hs.caller_is_admin_key,
    "principal_id": hs.principal_id,
    "memory_principal": hs.memory_principal,
    "effective_fs_access": hs.effective_fs_access,
    "effective_rag_roots": hs.effective_rag_roots,
    "preview_allowed": hs.preview_allowed,
    "job_owner_ok": lambda r: hs.job_owner_ok(r, "f" * 64),
}


@pytest.fixture(autouse=True)
def _no_owner_key(monkeypatch):
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(storekit, "_no_wait_until", {})


def _limited() -> dict:
    return auth.create_key("limited", ["models:read"], rag_roots=_ROOTS)


def _request(token: str | None) -> Request:
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    return Request({"type": "http", "method": "GET", "path": "/x",
                    "query_string": b"", "headers": headers})


def _count_lookups(monkeypatch) -> list:
    calls, real = [], auth.key_grant

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(auth, "key_grant", counted)
    return calls


def _refuse_keystore(monkeypatch) -> None:
    """Every read of the keystore from here on is refused."""
    real, target = Path.read_text, auth.keystore_file()
    monkeypatch.setattr(storekit, "_is_transient_permission_error", lambda e: True)
    monkeypatch.setattr(storekit, "_transient_backoff", lambda attempt: None)

    def read_text(self, *args, **kwargs):
        if self == target:
            raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)


@pytest.mark.parametrize("name", sorted(_HELPERS))
def test_a_keystore_that_refuses_after_admission_changes_no_answer(monkeypatch, name):
    key = _limited()["key"]
    expected = _HELPERS[name](_request(key))
    request = _request(key)
    lookups = _count_lookups(monkeypatch)
    hs._enforce_request(request, None)
    _refuse_keystore(monkeypatch)
    assert _HELPERS[name](request) == expected
    assert len(lookups) == 1


@pytest.mark.parametrize("name", sorted(_HELPERS))
def test_revoking_the_only_key_after_admission_changes_no_answer(name):
    made = _limited()
    expected = _HELPERS[name](_request(made["key"]))
    request = _request(made["key"])
    hs._enforce_request(request, None)
    assert auth.revoke_key(made["id"]) is True
    assert auth.any_key_configured() is False
    assert _HELPERS[name](request) == expected


@pytest.mark.parametrize("token", ["not-a-key-not-a-key", None],
                         ids=["unknown token", "no token"])
def test_a_key_that_does_not_resolve_gets_the_narrowest_answers(token):
    _limited()
    request = _request(token)
    assert hs.caller_scopes(request) is None
    assert hs.caller_grants(request, scopes.MODELS_READ) is False
    assert hs.caller_is_operator(request) is False
    assert hs.effective_fs_access(request) == "none"
    assert hs.preview_allowed(request) in (True, False)
    for helper in (hs.principal_id, hs.memory_principal, hs.effective_rag_roots):
        with pytest.raises(HTTPException) as refused:
            helper(request)
        assert refused.value.status_code == 401, helper.__name__


def test_open_mode_answers_as_before_and_stays_open_for_the_request():
    request = _request(None)
    hs._enforce_request(request, None)
    _limited()
    assert hs.caller_scopes(request) is None
    assert hs.caller_is_operator(request) is True
    assert hs.principal_id(request) is None
    assert hs.effective_fs_access(request) == "host"
    assert hs.effective_rag_roots(request) == []
    assert hs.caller_is_operator(_request(None)) is False


def test_an_answer_belongs_to_one_request_and_one_credential():
    first, second = _limited()["key"], auth.create_key("B", ["models:read"])["key"]
    one, two = _request(first), _request(second)
    assert hs.principal_id(one) != hs.principal_id(two)

    again = derived_request(one, "/y", b"{}")
    assert hs.principal_id(again) == hs.principal_id(one)

    scope = dict(one.scope)
    scope["headers"] = two.scope["headers"]
    other = Request(scope)
    assert hs.principal_id(other) == hs.principal_id(two)
    assert hs.principal_id(one) != hs.principal_id(two)


def test_a_route_in_a_mounted_app_answers_for_its_own_caller():
    first, second = _limited()["key"], auth.create_key("B", ["models:read"])["key"]
    sub = FastAPI()

    @sub.get("/who", dependencies=[Depends(hs.require_scope(scopes.MODELS_READ))])
    def who(request: Request):
        return {"id": hs.principal_id(request), "roots": hs.effective_rag_roots(request)}

    app = FastAPI()
    app.mount("/plugin", sub)
    client = TestClient(app)

    def ask(key):
        return client.get("/plugin/who", headers={"Authorization": f"Bearer {key}"}).json()

    assert ask(first) == {"id": hs.principal_id(_request(first)), "roots": _ROOTS}
    assert ask(second) == {"id": hs.principal_id(_request(second)), "roots": []}


@pytest.mark.parametrize("token", ["not-a-key-not-a-key", None],
                         ids=["unknown token", "no token"])
def test_a_route_with_no_check_of_its_own_is_not_open_when_a_key_is_configured(token):
    _limited()
    app = hs.create_app(_engine())

    @app.get("/asks-without-checking")
    def asks(request: Request):
        refused = []
        for helper in (hs.principal_id, hs.memory_principal, hs.effective_rag_roots):
            try:
                helper(request)
            except HTTPException as e:
                refused.append(e.status_code)
        return {"state": hs.caller_auth_state(request),
                "scopes": hs.caller_scopes(request),
                "operator": hs.caller_is_operator(request),
                "grants": hs.caller_grants(request, scopes.MODELS_READ),
                "fs": hs.effective_fs_access(request),
                "refused": refused}

    headers = {"Authorization": f"Bearer {token}"} if token else {}
    assert TestClient(app).get("/asks-without-checking", headers=headers).json() == {
        "state": "anonymous", "scopes": None, "operator": False, "grants": False,
        "fs": "none", "refused": [401, 401, 401]}


def test_a_coder_session_is_not_started_under_a_key_revoked_meanwhile():
    from localm.plugins.builtin.coder.plug import _caller_identity
    made = auth.create_key("coder", [scopes.CODER])
    request = _request(made["key"])
    hs._enforce_request(request, scopes.CODER)
    assert auth.revoke_key(made["id"]) is True
    with pytest.raises(HTTPException) as refused:
        _caller_identity(request)
    assert refused.value.status_code == 401


def test_a_coder_job_is_not_started_under_an_admin_key_revoked_meanwhile(monkeypatch):
    from localm.plugins.builtin.coder.plug import _caller_identity
    made = auth.create_key("second admin", [scopes.ADMIN], allow_privileged=True)
    auth.create_key("stays", [scopes.CODER])
    request = _request(made["key"])
    hs._enforce_request(request, scopes.CODER)
    assert auth.revoke_key(made["id"]) is True
    with pytest.raises(HTTPException) as refused:
        _caller_identity(request)
    assert refused.value.status_code == 401


@pytest.mark.parametrize("headers,lookup", [
    ({"X-Client-Id": "coder"}, "_owner_caller_headers"),
    ({"X-Localm-Session-Mode": "privacy"}, "request_session_mode"),
], ids=["coder request", "privacy request"])
def test_a_look_before_the_route_does_not_admit_the_request(monkeypatch, headers, lookup):
    made = auth.create_key("admin", [scopes.ADMIN], allow_privileged=True)
    auth.create_key("stays", ["models:read"])
    app = hs.create_app(_engine())
    real, seen = getattr(hs, lookup), []

    def look_then_revoke(request):
        answer = real(request)
        if not seen:
            seen.append(auth.revoke_key(made["id"]))
        return answer

    monkeypatch.setattr(hs, lookup, look_then_revoke)
    reply = TestClient(app).get(
        "/v1/keys", headers={"Authorization": f"Bearer {made['key']}", **headers})
    assert seen == [True]
    assert reply.status_code == 401


def test_the_open_mode_guard_does_not_admit_the_request(monkeypatch):
    app = hs.create_app(_engine())
    real, seen = auth.any_key_configured, []

    def open_then_keyed():
        if not seen:
            seen.append(real())
            auth.create_key("first", ["models:read"])
            return False
        return real()

    monkeypatch.setattr(auth, "any_key_configured", open_then_keyed)
    reply = TestClient(app).post(
        "/v1/models/unload", json={},
        headers={"Authorization": f"Bearer {app.state.shell_token}"})
    assert seen == [False]
    assert reply.status_code == 401


def _engine():
    engine = MagicMock()
    engine.display_name = "test-model"
    return engine
