# SPDX-License-Identifier: AGPL-3.0-or-later
"""Without an API key, memory belongs to LocaLM's own page and to programs: a web page from
another address gets answers without it, on every chat route, until cors_origins names it."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from localm.memory import MemoryRecord
from localm.plugins.builtin.memory import plug
from tests._shared_model_guard import (  # noqa: F401
    no_embedder_download,
    no_shared_model_left_resident,
)

HERE = "http://127.0.0.1:8642"
OTHER = "http://localhost:3000"
KNOWN = "User prefers Rust and cargo"
ASKS = "help me fix my rust cargo build"
SAYS = "remember that my bicycle is green"


def _said(text):
    return [{"role": "user", "content": text}]


ROUTES = {
    "/v1/chat/completions": lambda text: {"model": "m", "messages": _said(text)},
    "/v1/messages": lambda text: {"model": "m", "max_tokens": 50, "messages": _said(text)},
    "/v1/responses": lambda text: {"model": "m", "input": text},
    "/api/chat": lambda text: {"model": "m", "messages": _said(text), "stream": False},
    "/api/generate": lambda text: {"model": "m", "prompt": text, "stream": False},
}


@pytest.fixture
def served(tmp_path, monkeypatch):
    """``served(**config)``: a client of a server without a key, with Memory on, that keeps a
    log; ``.asked`` holds the messages of the last chat the model was given."""
    import localm.audit as audit
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.delenv("LOCALM_REQUIRE_AUTH", raising=False)
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", tmp_path / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", tmp_path / "registry.json")
    monkeypatch.setattr(audit, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(plug, "_maybe_auto_consolidate", lambda principal=None: None)

    def start(**config):
        from localm.inference.http_server import create_app
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        engine, asked = MagicMock(), []
        engine.display_name = "m"
        engine.model_path = ""
        engine.gpu_placement = None
        engine.count_tokens.return_value = 2
        engine.count_messages_tokens.return_value = 3
        engine.context_capacity.return_value = 4096
        engine.last_finish_reason = "stop"
        engine.supports_images = True
        type(engine).loaded = property(lambda self: True)

        def stream(messages, **kw):
            asked[:] = [dict(m) for m in messages]
            yield "fine"

        engine.chat_stream.side_effect = stream
        app = create_app(engine)
        app.state.plugin_manager.install("memory")
        app.state.plugin_manager.enable("memory")
        plug._chat_store(None).add(MemoryRecord(text=KNOWN, source="user", importance=0.9))
        client = TestClient(app, base_url=HERE)
        client.asked = asked
        return client

    return start


def _facts() -> set:
    return {r.text for r in plug._chat_store(None).all()}


def _recalled(client) -> bool:
    return "Rust and cargo" in json.dumps(client.asked)


def _send(client, route, text, **headers):
    r = client.post(route, json=ROUTES[route](text), headers=headers)
    assert r.status_code == 200, r.text


@pytest.mark.parametrize("route", ROUTES)
def test_a_page_from_another_address_gets_answers_without_memory(served, route):
    client = served()
    _send(client, route, SAYS, Origin=OTHER)
    _send(client, route, ASKS, Origin=OTHER)
    assert client.asked and not _recalled(client)
    assert _facts() == {KNOWN}


@pytest.mark.parametrize("route", ROUTES)
def test_a_program_keeps_its_memory(served, route):
    client = served()
    _send(client, route, SAYS)
    _send(client, route, ASKS)
    assert _recalled(client)
    assert any("bicycle" in fact for fact in _facts())


@pytest.mark.parametrize("address", [
    "http://127.0.0.1:8642", "http://localhost:8642", "http://[::1]:8642", "https://127.0.0.1:8642",
    "http://localhost"])
def test_the_own_page_keeps_its_memory_under_every_address_it_is_opened_by(served, address):
    client = served()
    for text in (SAYS, ASKS):
        _send(client, "/v1/chat/completions", text, Origin=address, Host=address.split("://")[1],
              **{"X-Client-Id": "chat"})
    assert _recalled(client)
    assert any("bicycle" in fact for fact in _facts())


@pytest.mark.parametrize("origin, config, kept", [
    (OTHER, {"cors_origins": [OTHER]}, True),
    (OTHER, {"cors_origins": ["https://app.example"]}, False),
    (OTHER, {"cors_origins": "*"}, False),
    ("null", {}, False),
    ("file://", {}, False),
    ("https://app.example", {}, False),
    ("http://127.0.0.1:86420", {}, False),
    ("chrome-extension://abcdefgh", {}, True),
    ("app://notes", {}, True),
])
def test_who_counts_as_a_page_from_another_address(served, origin, config, kept):
    client = served(**config)
    _send(client, "/v1/chat/completions", ASKS, Origin=origin)
    assert _recalled(client) is kept


def test_what_such_a_page_said_is_not_learned_from_the_log_later(served, tmp_path):
    client = served()
    _send(client, "/v1/chat/completions", "I live in Hamburg and I own a yellow boat.", Origin=OTHER)
    r = client.post("/v1/completions", json={"model": "m", "prompt": "I collect old stamps from Peru."},
                    headers={"Origin": OTHER})
    assert r.status_code == 200, r.text
    _send(client, "/v1/chat/completions", "I live in Bremen and I own a red kayak.")
    log = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "sessions").glob("*.jsonl"))
    assert "Hamburg" in log and "Peru" in log and "Bremen" in log

    prompts: list = []

    def complete(prompt, *a, **kw):
        prompts.append(prompt)
        return "[]"

    plug.synthesize_memory(complete)
    plug.synthesize_memory(complete, again=True)
    read = "\n".join(prompts)
    assert "Bremen" in read
    assert "Hamburg" not in read and "Peru" not in read
    assert all("Hamburg" not in talk.text() for talk in plug._logged_talks(False))


def test_a_request_passed_on_to_another_localm_says_so(monkeypatch):
    import asyncio

    from localm import peer_routing
    from localm.inference.app_assembly.security import other_page
    sent = {}

    class Reply:
        status_code = 200
        headers = {"content-type": "application/json"}

        def iter_content(self, chunk_size=None):
            yield b"{}"

        def close(self):
            pass

    def post(method, url, **kw):
        sent.update(kw["headers"])
        return Reply()

    monkeypatch.setattr("localm.loopback_http.local_request", post)
    monkeypatch.setattr(peer_routing, "ensure_peer_keeps_mode", lambda *a, **k: None)
    monkeypatch.setattr(peer_routing, "_local_request_mode",
                        lambda request: __import__("localm.audit", fromlist=["x"]).SessionMode.FULL)
    monkeypatch.setattr(peer_routing, "peer_listener_is_ours", lambda host, port: True)
    route = peer_routing.PeerRoute(model="m", instance_id="p", host="127.0.0.1", port=1, scheme="http", api_key="k")

    def passed_on(**headers):
        sent.clear()
        request = SimpleNamespace(headers={"host": "127.0.0.1:8642", **headers}, scope={"type": "http"},
                                  app=SimpleNamespace(state=SimpleNamespace(named_origins=frozenset())))
        asyncio.run(peer_routing.forward(route, request, "/v1/chat/completions", body=b"{}"))
        return other_page(SimpleNamespace(headers=dict(sent)))

    assert passed_on(origin=OTHER) is True
    assert passed_on(origin=HERE) is False
    assert passed_on() is False
