# SPDX-License-Identifier: AGPL-3.0-or-later
"""Memory in the owner's own chats follows the mode chosen for chats: with "keep
nothing" for the server and "keep a log" for chats, the page uses and stores facts.
Everything that must stay private stays without memory. Driven through the real chat
route, with the memory plugin's own hooks and a stand-in model."""
from __future__ import annotations

import json
import threading

import pytest
from fastapi.testclient import TestClient

import localm.inference.http_server as hs
from localm import audit, auth
from localm.plugins.builtin.memory import plug

OWNER_KEY = "owner-key-page-memory-0123456789"
PAGE = {"X-Client-Id": "chat"}
PRIVATE = {**PAGE, "X-Localm-Session-Mode": "privacy"}


class _Model:
    display_name = "standin"
    loaded = True
    active_requests = 0
    supports_images = can_be_multimodal = unloading = False
    last_finish_reason = "stop"

    def load(self):
        pass

    def unload(self):
        pass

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
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    for name, value in (("HOME_DIR", tmp_path), ("MODELS_DIR", tmp_path / "models"),
                        ("CONFIG_FILE", tmp_path / "config.json"),
                        ("REGISTRY_FILE", tmp_path / "registry.json")):
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    monkeypatch.setattr(audit, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    passes = []
    monkeypatch.setattr(plug, "_maybe_auto_consolidate", lambda principal: passes.append(principal))
    monkeypatch.setattr(plug, "_maybe_sweep_backfill", lambda: None)
    clients = []

    def start(**modes):
        cfg.save_config({**cfg.load_config(), **modes})
        app = hs.create_app(_Model())
        app.state.chat_pipeline.add_hook("inlet", plug._memory_inlet_hook, plugin="memory")
        app.state.chat_pipeline.add_hook("outlet", plug._memory_outlet, plugin="memory")
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        client.passes = passes
        return client

    yield start
    for c in clients:
        c.__exit__(None, None, None)


def _say(client, text, headers=None, key=OWNER_KEY, stream=False):
    """What the reply's memory header says about one message: a dict."""
    r = client.post("/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}", **(headers or {})},
                    json={"model": "standin", "stream": stream,
                          "messages": [{"role": "user", "content": text}]})
    assert r.status_code == 200, r.text
    return json.loads(r.headers.get("x-localm-memory") or "{}")


def _facts(principal=None):
    return [r.text for r in plug._chat_store(principal).all()]


def _seed():
    plug.add_user_fact(plug._chat_store(None), "my editor is Helix", None)


ASK = "Which editor do I use, is it Helix?"
TELL = "Remember that my cat is called Momo."


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("chat_mode", ["log", "full"])
def test_the_page_uses_and_stores_facts_when_only_chats_are_kept(server, chat_mode, stream):
    c = server(mode="privacy", chat_mode=chat_mode)
    _seed()
    assert _say(c, ASK, PAGE, stream=stream).get("n") == 1
    assert _say(c, TELL, PAGE, stream=stream)["saved"]["status"] == "saved"
    assert _facts() == ["my editor is Helix", "my cat is called Momo"]


def test_the_servers_own_log_stays_empty(server, tmp_path):
    c = server(mode="privacy", chat_mode="full")
    _say(c, TELL, PAGE)
    assert not list((tmp_path / "sessions").glob("*"))


def test_a_page_turn_starts_the_pass_when_only_chats_are_kept(server):
    c = server(mode="privacy", chat_mode="log")
    _say(c, ASK, PAGE)
    assert c.passes == [None]


@pytest.mark.parametrize("stream", [False, True])
def test_the_name_of_a_message_is_noted_with_the_place_it_is_learned_from(server, stream):
    from localm.memory import position

    def noted(modes, headers=PAGE, key=OWNER_KEY, **more):
        c = server(**modes)
        name = f"n{len(names)}"
        names.append(name)
        r = c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}", **headers}, json={
            "model": "standin", "stream": stream,
            "messages": [{"role": "user", "content": ASK, "turns": [name], **more}]})
        assert r.status_code == 200 and name not in r.text
        return position.noted(plug._chat_store(None).path).get(name, (0, None))[1]

    names: list = []
    only_chats = {"mode": "privacy", "chat_mode": "log"}
    assert noted(only_chats) == position.UNREAD
    for foreign in ("n1", 5, {"a": 1}, [["n1"], 3, "", "a b", "x" * 41, "../n1", "n\n"]):
        noted(only_chats, turns=foreign)
    assert list(position.noted(plug._chat_store(None).path)) == ["n0"]
    phone = auth.create_key("phone", ["chat"])["key"]
    assert [noted(only_chats, headers=headers, key=phone) for headers in (PAGE, {})] == [None, None]
    assert noted(only_chats, headers=PRIVATE) is None
    assert noted(only_chats, headers={"X-Client-Id": "coder"}) is None
    assert noted({**only_chats, "memory_auto_consolidate": False}) == position.OFF
    assert noted({"mode": "log", "chat_mode": None, "memory_auto_consolidate": True}) == position.LOGGED


@pytest.mark.parametrize("first", ["log", "log, learned", "privacy", "privacy, passed over"])
@pytest.mark.parametrize("named", [True, False])
def test_an_answer_made_anew_keeps_whether_it_was_learned_from(server, tmp_path, first, named):
    from localm.memory import position
    if not named and "privacy" in first:
        pytest.skip("only a named message is noted for the saved chats")
    names = {"turns": ["n0"]} if named else {}

    def ask(mode, learning, **more):
        c = server(mode=mode, chat_mode="full", memory_auto_consolidate=learning)
        r = c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {OWNER_KEY}", **PAGE}, json={
            "model": "standin", "messages": [{"role": "user", "content": ASK + "\u2028", **names, **more}]})
        assert r.status_code == 200, r.text

    before = "learned" in first
    ask(first.split(",")[0], before)
    if "passed over" in first:
        position.pass_over(plug._chat_store(None).path, position.OFF)
    ask("log", True, again=True)
    names = {"turns": ["n1"]} if named else {}
    ask("log", True)
    lines = [json.loads(line) for p in sorted((tmp_path / "sessions").glob("*.jsonl"), key=lambda p: p.stat().st_mtime)
             for line in p.read_text(encoding="utf-8").split("\n") if line]
    learned = [r["data"].get("learn", True) for r in sorted(lines, key=lambda r: r["t"]) if r["type"] == "user"]
    assert learned == [*([before] if "log" in first else []), before, True]


def test_with_a_server_log_a_page_turn_starts_the_pass(server):
    c = server(mode="log")
    _say(c, ASK, PAGE)
    assert c.passes == [None]


@pytest.mark.parametrize("modes,headers", [
    ({"mode": "privacy", "chat_mode": "log"}, PRIVATE),
    ({"mode": "log", "chat_mode": "full"}, PRIVATE),
    ({"mode": "privacy", "chat_mode": "log"}, {**PAGE, "X-Localm-Session-Mode": "nonsense"}),
    ({"mode": "privacy", "chat_mode": "privacy"}, PAGE),
    ({"mode": "full", "chat_mode": "privacy"}, PAGE),
    ({"mode": "privacy"}, PAGE),
    ({"mode": "privacy", "chat_mode": "log"}, {"X-Client-Id": "coder"}),
], ids=["marked chat", "marked chat, server logs", "unknown mark", "both nothing",
        "chats nothing", "default", "coder"])
def test_what_must_stay_private_neither_reads_nor_stores(server, modes, headers):
    c = server(**modes)
    _seed()
    assert not _say(c, ASK, headers).get("n")
    assert _say(c, TELL, headers).get("saved", {}).get("status") != "saved"
    assert _facts() == ["my editor is Helix"]
    assert c.passes == []


def test_a_write_marked_private_is_refused_and_an_unmarked_one_is_saved(server):
    """The page marks `/remember` while it is in privacy mode itself, also when the
    server's choice for chats has changed meanwhile."""
    c = server(mode="privacy", chat_mode="log")
    c.app.include_router(plug._router)

    def append(text, **headers):
        return c.post("/api/memory/append", json={"text": text}, headers={
            "Authorization": f"Bearer {OWNER_KEY}", **headers}).status_code

    assert append("I am moving to Lisbon", **{"X-Localm-Session-Mode": "privacy"}) == 403
    assert _facts() == []
    assert append("I like tea") == 200
    assert _facts() == ["I like tea"]


def test_a_coder_turn_starts_no_pass_when_the_server_keeps_nothing(server):
    c = server(mode="privacy", chat_mode="log", coder_mode="full")
    _say(c, "fix the parser", {"X-Client-Id": "coder", "X-Localm-Session-Mode": "full"})
    assert c.passes == [] and _facts() == []


def test_a_limited_key_is_answered_as_before(server):
    """On the page it follows the server's mode; a program that names no surface keeps
    what it has."""
    c = server(mode="privacy", chat_mode="log")
    key = auth.create_key("phone", ["chat"])
    mine = auth.key_hash_of(key["id"])
    assert _say(c, TELL, PAGE, key=key["key"])["saved"]["status"] == "off"
    assert _facts(mine) == []
    assert _say(c, TELL, key=key["key"])["saved"]["status"] == "saved"
    assert _facts(mine) == ["my cat is called Momo"] and _facts() == []


def test_an_unreadable_config_keeps_nothing(server, tmp_path):
    c = server(mode="privacy", chat_mode="log")
    (tmp_path / "config.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "config.json.bak").unlink(missing_ok=True)
    assert _say(c, TELL, PAGE).get("saved", {}).get("status") != "saved"
    assert _facts() == []


def test_the_mark_goes_along_into_threads_and_an_inner_block_takes_it_back():
    seen = {}

    def look(name):
        seen[name] = (audit.request_is_privacy(), audit.request_chat_is_kept())

    with audit.request_privacy(True, chat_kept=True):
        look("block")
        kept = audit.carry_request_privacy(lambda: look("thread"))
        with audit.request_privacy(True):
            look("inner")
            inner = audit.carry_request_privacy(lambda: look("inner thread"))
    for fn in (kept, inner):
        t = threading.Thread(target=fn)
        t.start()
        t.join()
    look("after")
    assert seen == {"block": (True, True), "thread": (True, True), "inner": (True, False),
                    "inner thread": (True, False), "after": (False, False)}
