# SPDX-License-Identifier: AGPL-3.0-or-later
"""While other devices can reach LocaLM, the packages of a plugin or a model are installed only for the owner key:
each of the five routes, asked in the real server app by every kind of caller."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from localm import auth, scopes
from localm.inference.http_server import create_app
from localm.plugins import deps_task

OWNER = "the-owner-key-of-this-test-0123456789"
NETWORK = "192.168.0.10"


@pytest.fixture
def server(monkeypatch):
    """The app with the five routes, nothing of which installs anything: ``started`` holds what would have been."""
    from localm.model_manager import model_packages
    from localm.plugins.gui.routes.models import packages
    for name in ("LOCALM_API_KEY", "LOCALM_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    app = create_app(None)
    packages.register(app, SimpleNamespace())
    app.state.bind_host = NETWORK
    started = []

    def begin(name):
        started.append(name)
        return deps_task.DepInstallTask(name)

    manager = app.state.plugin_manager
    monkeypatch.setattr(manager, "_spec_for", lambda name: object())
    monkeypatch.setattr(manager, "is_installed", lambda name: True)
    monkeypatch.setattr(manager, "plugin_missing_deps", lambda name: ["x>=1"])
    monkeypatch.setattr(manager, "start_dep_install", begin)
    monkeypatch.setattr(model_packages, "plan", lambda modules: started.append(modules) or model_packages.Plan(
        modules=modules, adds=[("xgrammar", "1")], requirements="xgrammar\n"))
    monkeypatch.setattr(model_packages, "take", lambda plan_id: object())
    monkeypatch.setattr(packages, "start_install", begin)
    monkeypatch.setattr(packages, "_task", {"current": None})
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, app=app, started=started)


def _ask(server, headers=None):
    """The status of each of the five routes."""
    c = server.client
    return [c.post("/api/plugins/voice/install-deps", headers=headers).status_code,
            c.get("/api/plugins/voice/install-deps/events", headers=headers).status_code,
            c.post("/api/models/packages/plan", json={"grammar": True}, headers=headers).status_code,
            c.post("/api/models/packages/install", json={"plan_id": "x"}, headers=headers).status_code,
            c.get("/api/models/packages/install/events", headers=headers).status_code]


#: What the five answer once they are let through: the two event routes find no install.
THROUGH = [200, 404, 200, 200, 404]


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


def test_a_server_without_a_key_installs_nothing_for_the_network(server):
    """--insecure: everybody who reaches it counts as the owner elsewhere."""
    server.app.state.insecure_bind = True
    shell = _bearer(server.app.state.shell_token)

    assert _ask(server, shell) == [403] * 5
    assert server.started == []
    told = server.client.post("/api/plugins/voice/install-deps", headers=shell).json()["detail"]
    assert told == deps_task.OWNER_KEY_NEEDED

    server.app.state.bind_host = "127.0.0.1"
    assert _ask(server, shell) == THROUGH, "the same request passes every other check"


def test_the_owner_key_installs_from_another_device(server):
    auth.set_api_key(OWNER)

    assert _ask(server, _bearer(OWNER)) == THROUGH
    assert server.started == ["voice", ["xgrammar"], server.started[2]] and len(server.started) == 3


def test_a_key_for_the_plugins_alone_installs_only_at_this_computer(server):
    auth.set_api_key(OWNER)
    key = auth.create_key("plugins", [scopes.PLUGINS_ADMIN], allow_privileged=True)["key"]

    assert _ask(server, _bearer(key)) == [403] * 5 and server.started == []
    server.app.state.bind_host = "127.0.0.1"
    assert _ask(server, _bearer(key)) == THROUGH


def test_a_key_with_the_right_admin_counts_as_the_owner(server):
    auth.set_api_key(OWNER)
    key = auth.create_key("second", [scopes.ADMIN], allow_privileged=True)

    assert _ask(server, _bearer(key["key"])) == THROUGH
    auth.revoke_key(key["id"])
    assert _ask(server, _bearer(key["key"])) == [401] * 5


@pytest.mark.parametrize("headers", [None, {"Authorization": "Bearer wrong"}])
def test_nobody_without_a_key_installs_when_one_is_set(server, headers):
    auth.set_api_key(OWNER)

    assert _ask(server, headers) == [401] * 5 and server.started == []


def test_a_browser_signed_in_with_the_owner_key_installs_until_it_is_signed_out(server):
    auth.set_api_key(OWNER)
    phone = server.client
    assert phone.post("/api/session", json={"key": OWNER}).status_code == 200
    token = {"X-CSRF-Token": phone.get("/api/session").json()["csrf"]}

    assert _ask(server) == [403, 404, 403, 403, 404], "a change without the token of the page is refused"
    assert server.started == []
    assert _ask(server, token) == THROUGH

    with TestClient(server.app) as computer:
        done = computer.post("/api/auth/key/rotate", json={"sign_out": True}, headers=_bearer(OWNER))
        assert done.status_code == 200, done.text
    assert _ask(server, token) == [401] * 5


@pytest.mark.parametrize("bind", ["0.0.0.0", "::", "10.0.0.7", "", None])
def test_an_address_that_is_not_this_computer_needs_the_owner_key(server, bind):
    auth.set_api_key(OWNER)
    key = auth.create_key("plugins", [scopes.PLUGINS_ADMIN], allow_privileged=True)["key"]
    server.app.state.bind_host = bind

    assert _ask(server, _bearer(key)) == [403] * 5
    assert _ask(server, _bearer(OWNER)) == THROUGH
