# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a browser gets from an API-only server: /docs from files that ship with
localm, / of a server other computers can reach, and / after the GUI was added."""

import re

import pytest
from fastapi.testclient import TestClient

from localm import __version__
from localm.inference.app_assembly.api_pages import DOCS_FILES, heading
from localm.inference.http_server import create_app, mount_gui_surface

_NETWORK = "http://192.168.1.50:8642"


@pytest.fixture
def app(tmp_path, monkeypatch):
    import localm.config as cfg
    from localm import auth
    home = tmp_path / ".localm"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    auth.set_api_key("network-page-key")
    yield create_app(None, api_landing=True)
    auth.clear_api_key()


def _on_the_network(app):
    app.state.bind_host = "0.0.0.0"
    return TestClient(app, base_url=_NETWORK)


def test_docs_needs_nothing_from_another_host(app):
    page = TestClient(app).get("/docs")
    assert page.status_code == 200
    addresses = re.findall(r"""(?:src|href)=["']([^"']*)""", page.text)
    assert set(DOCS_FILES) <= set(addresses)
    assert all(a.startswith("/docs/") or a == "data:," for a in addresses), addresses
    assert "://" not in page.text


def test_docs_can_be_searched(app):
    """More than about 100 calls are drawn only while in view, so the browser's own
    search does not find them."""
    assert '"filter": true' in TestClient(app).get("/docs").text


def test_every_inline_script_of_docs_carries_the_nonce_of_its_policy(app):
    page = TestClient(app).get("/docs")
    nonce = re.search(r"'nonce-([^']+)'", page.headers["content-security-policy"])[1]
    inline = [tag for tag in re.findall(r"<script[^>]*>", page.text) if "src=" not in tag]
    assert inline == [f'<script nonce="{nonce}">']


def test_the_files_of_docs_are_served(app):
    client = TestClient(app)
    for address, media_type in (("/docs/swagger-ui.js", "text/javascript"),
                                ("/docs/swagger-ui.css", "text/css")):
        answer = client.get(address)
        assert answer.status_code == 200, address
        assert answer.headers["content-type"].startswith(media_type)
        assert answer.content == DOCS_FILES[address][0].read_bytes()


def test_redoc_leads_to_docs(app):
    answer = TestClient(app).get("/redoc", follow_redirects=False)
    assert (answer.status_code, answer.headers["location"]) == (307, "/docs")


@pytest.mark.parametrize("path, name", [
    ("/v1/chat/completions", "Chat"), ("/api/chat", "Chat"), ("/health", "Health"),
    ("/api/bug-report/send", "Bug report"), ("/v1/models/{model_id}", "Models"),
])
def test_a_call_is_listed_under_the_first_part_of_its_path(path, name):
    assert heading(path) == name


def test_the_schema_has_a_heading_for_every_call_and_offers_the_key(app):
    schema = TestClient(app).get("/openapi.json").json()
    assert {call["tags"][0] for call in schema["paths"]["/v1/models"].values()} == {"Models"}
    assert all(call["tags"] for calls in schema["paths"].values() for call in calls.values())
    assert schema["components"]["securitySchemes"]["API key"] == {
        "type": "http", "scheme": "bearer"}
    assert schema["security"] == [{"API key": []}, {}]
    assert schema["components"]["schemas"], "the generated schemas are still there"


def test_a_call_added_later_has_a_heading_too(app):
    client = TestClient(app)
    client.get("/openapi.json")

    @app.get("/api/later/thing")
    def thing():
        return {}
    app.openapi_schema = None
    added = client.get("/openapi.json").json()["paths"]["/api/later/thing"]["get"]
    assert added["tags"] == ["Later"]


def test_the_root_leads_to_docs_on_this_computer(app):
    answer = TestClient(app).get("/", follow_redirects=False)
    assert (answer.status_code, answer.headers["location"]) == (307, "/docs")


def test_the_root_of_a_network_server_is_a_page_and_not_a_dead_link(app):
    client = _on_the_network(app)
    page = client.get("/", follow_redirects=False)
    assert page.status_code == 200
    assert "LocaLM is running" in page.text
    assert f"<code>{_NETWORK}/v1</code>" in page.text
    assert "<script" not in page.text and "href=" not in page.text
    assert __version__ not in page.text
    for path in ("/docs", "/openapi.json", *DOCS_FILES):
        assert client.get(path).status_code == 404, path


def test_the_root_is_the_page_once_the_gui_was_added(app):
    app.state.bind_host, app.state.instance_port = "127.0.0.1", 8642
    client = TestClient(app, base_url="http://127.0.0.1:8642")
    assert client.get("/", follow_redirects=False).status_code == 307
    assert mount_gui_surface(app) is True
    page = client.get("/", follow_redirects=False)
    assert page.status_code == 200
    assert "<title>LocaLM</title>" in page.text
    assert client.head("/").status_code == 200
