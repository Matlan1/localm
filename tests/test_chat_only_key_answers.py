# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a key that may only chat is told: the model that answers it and the few values
a chat works with. Every short answer is compared field by field, so a new field of
the full answer cannot reach such a key unnoticed."""
from __future__ import annotations

import json
import os

import pytest
from fastapi.testclient import TestClient

import localm.inference.http_server as hs
from localm import auth

OWNER_KEY = "owner-key-chat-only-0123456789"
SECRETS = ("other-model", "secret-folder", "Call me Captain")


class _Model:
    active_requests = 0
    supports_images = can_be_multimodal = unloading = loading = False
    last_finish_reason = "stop"
    model_path = os.path.abspath("secret-folder/in-use.gguf")
    effective_ctx_max = 8192

    def __init__(self, name):
        self.display_name = name
        self.loaded = True

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def chat_stream(self, messages, on_status=None, **kw):
        yield "ok"

    def count_tokens(self, text):
        return 3

    def count_messages_tokens(self, messages):
        return 5

    def context_capacity(self):
        return 8192


@pytest.fixture
def server(tmp_path, monkeypatch):
    """The app with its page; two registered models, "in-use" being the active one."""
    import localm.config as cfg
    import localm.plugins.gui.web as web
    from localm.model_manager import capabilities
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    for name, value in (("HOME_DIR", tmp_path), ("MODELS_DIR", tmp_path / "models"),
                        ("CONFIG_FILE", tmp_path / "config.json"),
                        ("REGISTRY_FILE", tmp_path / "registry.json")):
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    registry = {n: {"path": f"Z:/secret-folder/{n}.gguf", "source": "local",
                    "model_type": "llm"} for n in ("in-use", "other-model")}
    monkeypatch.setattr(cfg, "load_registry", lambda: registry)
    monkeypatch.setattr(capabilities, "model_capability",
                        lambda name, cap, **kw: cap == capabilities.VISION)
    cfg.save_config({**cfg.load_config(), "chat_system_prompt": "Call me Captain",
                     "mode": "privacy", "chat_mode": "log"})
    app = hs.create_app(_Model("in-use"))
    web.attach_gui(app, self_url="http://127.0.0.1:0/v1", switch_model=lambda name: None,
                   active_model=lambda: hs._active_model_name or "")
    with TestClient(app) as client:
        yield client


def _headers(*scopes):
    return {"Authorization": f"Bearer {auth.create_key('k', list(scopes))['key']}"}


def _json(r):
    assert r.status_code == 200, r.text
    assert not [s for s in SECRETS if s in r.text], r.text
    return r.json()


def test_every_short_answer_field_by_field(server):
    h = _headers("chat")
    row = {"active": True, "loaded": True, "vision": True, "audio_input": False}

    assert _json(server.get("/api/models", headers=h)) == {
        "models": [{"name": "in-use", "model_type": "llm", **row}],
        "active": "in-use", "limited": True}

    listed = _json(server.get("/v1/models", headers=h))
    created = listed["data"][0].pop("created")
    assert isinstance(created, int)
    entry = {"id": "in-use", "object": "model", "owned_by": "localm", **row}
    assert listed == {"object": "list", "data": [entry], "limited": True}

    one = _json(server.get("/v1/models/in-use", headers=h))
    one.pop("created")
    assert one == {**entry, "limited": True}

    tags = _json(server.get("/api/tags", headers=h))
    digest = tags["models"][0].pop("digest")
    assert digest
    assert tags == {"models": [{"name": "in-use", "model": "in-use", "size": 0, "details": {},
                                "modified_at": tags["models"][0]["modified_at"]}]}
    assert tags["models"][0]["modified_at"].startswith("1970-")

    shown = _json(server.post("/api/show", headers=h, json={"model": "in-use"}))
    assert shown.pop("modified_at").startswith("1970-")
    assert shown == {"modelfile": "", "parameters": "", "template": "", "details": {},
                     "model_info": {}, "capabilities": ["completion", "vision"]}

    config = _json(server.get("/v1/config", headers=h))
    assert set(config) == {
        "limited", "instance_id", "effective_mode", "effective_chat_mode", "memory_enabled", "thinking",
        "chat_tool_grammar", "language", "chat_system_prompt", "effective_ctx_max", "effective_ctx_model",
        "effective_ctx_model_key", "sampler_start", "tool_format", "chat_template_reasoning",
        "tool_call_markers"}
    assert (config["limited"], config["effective_ctx_max"], config["effective_ctx_model"]) == (
        True, 8192, "in-use")
    assert (config["language"], config["chat_system_prompt"]) == ("en", "")


def test_the_owner_lets_other_keys_have_the_system_prompt(server):
    import localm.config as cfg
    h = _headers("chat")
    for on, told in ((True, "Call me Captain"), (False, ""), ("yes", "")):
        cfg.save_config({**cfg.load_config(), "chat_system_prompt_for_keys": on, "language": "de"})
        config = server.get("/v1/config", headers=h).json()
        assert (config["chat_system_prompt"], config["language"]) == (told, "de"), on
    r = server.patch("/v1/config", headers=h, json={"chat_system_prompt_for_keys": True})
    assert r.status_code == 403


@pytest.mark.parametrize("mode,chat_mode,told", [
    ("privacy", "log", "log"), ("log", "privacy", "log"), ("full", "privacy", "full"),
    ("privacy", "privacy", "privacy"), ("log", "full", "full")])
def test_a_chat_is_called_private_only_when_nothing_is_kept_of_it(
        server, mode, chat_mode, told):
    """The chat store goes by the chat mode, the server's own log of such a key's chats
    by the server's mode."""
    import localm.config as cfg
    cfg.save_config({**cfg.load_config(), "mode": mode, "chat_mode": chat_mode})
    with TestClient(hs.create_app(_Model("in-use"))) as c:
        config = _json(c.get("/v1/config", headers=_headers("chat")))
    assert (config["effective_mode"], config["effective_chat_mode"]) == (mode, told)


@pytest.mark.parametrize("method,path,body", [
    ("GET", "/v1/models/other-model", None),
    ("POST", "/api/show", {"model": "other-model"}),
    ("GET", "/v1/models/nosuch", None),
    ("POST", "/api/show", {"model": "nosuch"}),
])
def test_another_model_is_refused_whether_it_exists_or_not(server, method, path, body):
    r = server.request(method, path, headers=_headers("chat"), json=body)
    assert r.status_code == 403 and "models:read" in r.text


@pytest.mark.parametrize("path", ["/v1/models", "/v1/models/in-use", "/api/models",
                                  "/api/tags", "/v1/config"])
def test_a_key_with_neither_right_stays_out(server, path):
    assert server.get(path, headers=_headers("image")).status_code == 403
    assert server.get(path).status_code == 401


@pytest.mark.parametrize("scopes", [("models:read", "config:read"),
                                    ("chat", "models:read", "config:read")])
def test_a_key_that_may_read_gets_the_full_answers(server, scopes):
    h = _headers(*scopes)
    assert {m["id"] for m in server.get("/v1/models", headers=h).json()["data"]} == {
        "in-use", "other-model"}
    assert len(server.get("/api/tags", headers=h).json()["models"]) == 2
    config = server.get("/v1/config", headers=h).json()
    assert "limited" not in config and config["chat_system_prompt"] == "Call me Captain"


def test_only_who_may_list_models_reads_their_names_in_an_error(server):
    def wrong(*scopes, key=None):
        h = {"Authorization": f"Bearer {key}"} if key else _headers(*scopes)
        return [server.post(path, headers=h, json={"model": "nosuch", **body}) for path, body in (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]}),
            ("/v1/completions", {"prompt": "x"}),
            ("/v1/embeddings", {"input": "x"}))]

    for r in wrong("chat"):
        assert r.status_code == 404 and "'nosuch' is not registered" in r.text
        assert "other-model" not in r.text
    assert "other-model" not in wrong()[2].text
    for r in wrong("chat", "models:read") + wrong(key=OWNER_KEY):
        assert r.status_code == 404 and "other-model" in r.text


@pytest.mark.parametrize("body", [{"model": ""}, {}], ids=["empty", "left out"])
@pytest.mark.parametrize("slow", [False, True])
def test_a_reply_to_a_request_without_a_name_carries_the_real_one(
        server, monkeypatch, body, slow):
    """The page of such a key names no model and labels the reply with this name."""
    if slow:
        monkeypatch.setattr(hs, "PREP_STATUS_GRACE_S", 0)
    r = server.post("/v1/chat/completions", headers=_headers("chat"), json={
        **body, "stream": True, "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200, r.text
    chunks = [json.loads(line[6:]) for line in r.text.splitlines()
              if line.startswith("data: {")]
    assert {c["model"] for c in chunks if "model" in c} == {"in-use"}


def test_with_no_model_there_is_no_row(server, monkeypatch):
    h = _headers("chat")
    for name in ("_active_model_name", "_last_active_model_name", "_default_model_name"):
        monkeypatch.setattr(hs, name, None)
    monkeypatch.setattr(hs, "_engine", None)
    assert _json(server.get("/v1/models", headers=h))["data"] == []
    assert _json(server.get("/api/tags", headers=h)) == {"models": []}
    assert _json(server.get("/api/models", headers=h))["models"] == []
    assert server.post("/api/show", headers=h, json={"model": "in-use"}).status_code == 403


def test_a_model_removed_meanwhile_is_not_named(server, monkeypatch):
    import localm.config as cfg
    h = _headers("chat")
    assert _json(server.get("/v1/models", headers=h))["data"][0]["id"] == "in-use"
    left = {"third": {"path": "Z:/x/third.gguf", "source": "local", "model_type": "llm"}}
    monkeypatch.setattr(cfg, "load_registry", lambda: left)
    monkeypatch.setitem(hs._engines, "in-use", hs._engine)
    monkeypatch.setattr(hs, "_registered_seen", {"in-use"})
    hs._engine.loaded = False
    for path in ("/api/models", "/v1/models", "/api/tags"):
        r = server.get(path, headers=h)
        assert r.status_code == 200 and "in-use" not in r.text, path


def test_an_unloaded_model_is_named_as_the_one_that_comes_back(server, monkeypatch):
    monkeypatch.setattr(hs, "_active_model_name", None)
    monkeypatch.setattr(hs, "_last_active_model_name", "in-use")
    data = _json(server.get("/api/models", headers=_headers("chat")))
    assert data["resumable"] == "in-use" and data["models"][0]["active"] is False


def test_an_attached_terminal_reads_a_short_list_as_unknown(server, monkeypatch):
    """Reading it as the model of the command would load a second copy of it."""
    import requests
    from localm.inference.http_engine import remote_model_status
    h = _headers("chat")
    monkeypatch.setattr(requests, "get", lambda url, headers=None, **kw: server.get(
        url.replace("http://host", ""), headers=headers))
    assert remote_model_status("http://host/v1", h["Authorization"].split()[1]) == (
        "unknown", None)
    assert remote_model_status("http://host/v1", OWNER_KEY) == ("loaded", "in-use")
