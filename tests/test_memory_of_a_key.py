# SPDX-License-Identifier: AGPL-3.0-or-later
"""The memory of a key learns only from what was said with that key, unless the key uses
the owner's. What was remembered with a key can be erased."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

import localm.inference.http_server as hs
from localm import audit, auth
from localm.cli import main
from localm.memory import MemoryRecord, key_code, position
from localm.memory.store import MemoryStore
from localm.plugins.builtin.jobs import runner
from localm.plugins.builtin.jobs.store import Job
from localm.plugins.builtin.memory import plug

OWNER_KEY = "owner-key-own-memory-0123456789"
FACTS = {"nurse": "User is a nurse in Leeds.", "York": "User lives in York."}


class _Model:
    active_requests = 0
    supports_images = can_be_multimodal = unloading = loading = False
    supports_raw_prompt = loaded = True
    last_finish_reason = "stop"
    model_path = ""
    effective_ctx_max = 8192
    display_name = "m"
    gpu_placement = None

    def load(self):
        pass

    unload = load

    def chat_stream(self, messages, on_status=None, **kw):
        yield "ok"

    def count_tokens(self, text):
        return 3

    def count_messages_tokens(self, messages):
        return 5

    def context_capacity(self):
        return 8192


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setenv("LOCALM_API_KEY", OWNER_KEY)
    for name, value in (("HOME_DIR", tmp_path), ("MODELS_DIR", tmp_path / "models"),
                        ("CONFIG_FILE", tmp_path / "config.json"), ("REGISTRY_FILE", tmp_path / "registry.json")):
        monkeypatch.setattr(cfg, name, value)
    monkeypatch.setattr(audit, "_SESSIONS_DIR", tmp_path / "sessions")
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    monkeypatch.setattr(plug, "_LOADED_MS", time.time() * 1000 - 60_000)
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: name == "memory")
    return tmp_path


@pytest.fixture
def server(home):
    with TestClient(hs.create_app(_Model())) as client:
        yield client


def _key(name="k", scopes=("chat",), **more):
    """``(id, key, hash)`` of a new key."""
    made = auth.create_key(name, list(scopes), allow_privileged=True, **more)
    return made["id"], made["key"], auth._hash_key(made["key"])


def _h(key=OWNER_KEY):
    return {"Authorization": f"Bearer {key}"}


def _turns(home):
    return [(r["type"], r["data"]) for path in (home / "sessions").glob("*.jsonl")
            for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r["type"] in ("user", "llm")]


def _say(home, text, principal=None, *, name="talk", at=None):
    """A line of a session log with *text*, for the memory of *principal*."""
    at = time.time() * 1000 if at is None else at
    (home / "sessions").mkdir(exist_ok=True)
    code = key_code(principal)
    with open(home / "sessions" / f"{name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": at, "type": "user", "data": {"content": text, **({"by": code} if code else {})}}) + "\n")


def _learn(principal, **more):
    asked = []

    def complete(prompt):
        if '"facts"' not in prompt:
            return "They talked about: " + " and ".join(w for w in ("nurse", "York") if w in prompt)
        asked.append(prompt.split("=== conversation ===\n")[-1].split("\n=== end ===")[0])
        return json.dumps({"facts": [{"fact": f, "confidence": 0.9} for w, f in FACTS.items() if w in asked[-1]]})
    plug.synthesize_memory(complete, principal=principal, **more)
    return "\n".join(asked)


def _knows(principal):
    return {r.text for r in plug._chat_store(principal).all() if r.kind != "episodic"}


# --- every way in ------------------------------------------------------------------------ #

ASKED = [{"role": "user", "content": "I live in York."}]
BODIES = {
    "/v1/chat/completions": {"messages": ASKED},
    "/v1/completions": {"prompt": "I live in York."},
    "/v1/messages": {"messages": ASKED, "max_tokens": 9},
    "/v1/responses": {"input": "I live in York."},
    "/api/chat": {"messages": ASKED},
    "/api/generate": {"prompt": "I live in York."},
}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", BODIES)
def test_each_way_to_chat_says_whose_memory_a_line_is_for(home, server, path, stream):
    phone, anna, owner = _key("phone", memory="owner"), _key("anna"), OWNER_KEY
    codes = []
    for key in (owner, phone[1], anna[1]):
        said = server.post(path, headers=_h(key), json={"model": "m", "stream": stream, **BODIES[path]})
        assert said.status_code == 200, said.text
        codes += [(kind, data.get("by")) for kind, data in _turns(home)[len(codes):]]
    anna_code = plug._chat_path(anna[2]).stem
    assert codes == [("user", None), ("llm", None)] * 2 + [("user", anna_code), ("llm", anna_code)]
    assert anna[2] not in json.dumps(_turns(home)) and anna[1] not in json.dumps(_turns(home))


def test_no_way_to_chat_is_left_out(server):
    paths = {r.path for r in server.app.routes if "POST" in (getattr(r, "methods", None) or ())}
    chats = {p for p in paths if p.startswith(("/v1/", "/api/")) and p.rsplit("/", 1)[-1] in
             ("completions", "messages", "responses", "chat", "generate")}
    assert chats == set(BODIES)


@pytest.mark.parametrize("key, code", [("own", True), ("owner", False), ("admin", False), (None, False)])
def test_the_coder_s_own_log_says_it_too(home, key, code):
    from localm.plugins.coder.agent.context import _ContextMixin
    known = None if key is None else _key(scopes=("admin",) if key == "admin" else ("coder",),
                                          memory="owner" if key == "owner" else "own")[2]
    said = _ContextMixin._by(SimpleNamespace(knowledge_key=known))
    assert said == ({"by": plug._chat_path(known).stem} if code else {})


# --- what is learned --------------------------------------------------------------------- #

def test_a_memory_reads_only_its_own_lines(home):
    anna, ben = _key("anna")[2], _key("ben")[2]
    _say(home, "I am a nurse in Leeds.")
    _say(home, "I live in York.", ben)
    _say(home, "Hello, how are you?", anna)
    for principal, facts in ((anna, set()), (ben, {FACTS["York"]}), (None, {FACTS["nurse"]})):
        assert _learn(principal) and _knows(principal) == facts
        again = _learn(principal, again=True)
        assert [w for w in ("nurse", "York", "Hello") if w in again] == {
            anna: ["Hello"], ben: ["York"], None: ["nurse"]}[principal]


def test_the_summary_of_a_conversation_holds_only_the_own_part(home):
    anna = _key("anna")[2]
    old = time.time() * 1000 - 50_000
    for i in range(4):
        _say(home, f"I am a nurse in Leeds and on night duty this week, day {i}.", at=old)
        _say(home, f"I live in York and look for a flat with a garden, try {i}.", anna, at=old)
    plug._LOADED_MS = old - 1
    import os
    log = home / "sessions" / "talk.jsonl"
    os.utime(log, (time.time() - 10 * plug.EPISODIC_SETTLE_SECONDS,) * 2)
    for principal, own, other in ((anna, "York", "nurse"), (None, "nurse", "York")):
        _learn(principal)
        [summary] = [r.text for r in plug._chat_store(principal).all() if r.kind == "episodic"]
        assert own in summary and other not in summary


def test_the_same_words_with_two_keys_are_new_to_each(home):
    anna = _key("anna")[2]
    _say(home, "I live in York.")
    _say(home, "I live in York.", anna)
    _learn(None)
    assert plug._read_in_logs(plug._chat_store(anna), whose=key_code(anna)) == set()
    _learn(anna)
    assert _knows(anna) == _knows(None) == {FACTS["York"]}


def test_a_key_that_goes_back_to_its_own_memory_takes_nothing_along(home):
    key_id, _key_, phone = _key("phone", memory="owner")
    assert auth.memory_of(phone) is None
    _say(home, "I am a nurse in Leeds.", auth.memory_of(phone))
    auth.change_key(key_id, memory="own")
    assert auth.memory_of(phone) == phone
    _say(home, "Hello, how are you?", phone)
    assert "nurse" not in _learn(phone) and _knows(phone) == set()


def test_each_memory_has_its_own_clock(home, monkeypatch):
    anna = _key("anna")[2]
    started = []
    monkeypatch.setattr(plug, "_live_engine", lambda: SimpleNamespace(loaded=True))
    monkeypatch.setattr("localm.config.home_bound", lambda run, name: lambda: started.append(name))
    for principal in (None, anna, None, anna):
        plug._auto_running = False
        plug._maybe_auto_consolidate(principal)
        time.sleep(0.05)
    plug._auto_running = False
    assert len(started) == 2
    assert min(plug._auto_last_run(None), plug._auto_last_run(anna)) > 0


@pytest.mark.parametrize("memory, whose", [("own", False), ("owner", True)])
def test_a_job_and_a_chat_agree_on_the_memory(home, memory, whose):
    known = _key("phone", ("chat", "jobs"), memory=memory)[2]
    expected = None if whose else known
    job = Job(name="t", task_kind="memory", prompt="", schedule_kind="interval", schedule=60, owner=known)
    ctx = SimpleNamespace(principal=known, scopes=("chat",))
    assert runner._memory_of(job) == plug._ctx_principal(ctx) == expected


def test_a_key_file_that_cannot_be_read_never_opens_the_owner_s_memory(home, monkeypatch):
    phone = _key("phone", memory="owner")[2]
    (home / "auth.json").write_text("{", encoding="utf-8")
    assert auth.memory_of(phone) == phone


def test_facts_the_model_repeats_are_no_answer(home):
    assert plug._answered("<remembered_facts>\n- User is a nurse.\n</remembered_facts>\nHello.") == "Hello."
    assert plug._answered("<remembered_facts>\n- User is a nurse.") == ""


# --- the choice and the erasing ---------------------------------------------------------- #

def _fill(principal):
    store = plug._chat_store(principal)
    store.add(MemoryRecord(text="User lives in York.", source="synth"))
    return store


def _memories(server, key_id, method="get", key=OWNER_KEY):
    return getattr(server, method)(f"/v1/keys/{key_id}/memory", headers=_h(key))


def test_what_was_remembered_with_a_key_is_erased_for_good(home, server):
    key_id, _secret, anna = _key("anna")
    _say(home, "I live in York.", anna)
    _fill(anna)
    _fill(None)
    assert _memories(server, key_id).json() == {"id": key_id, "entries": 1}
    assert _memories(server, key_id, "delete").json() == {"id": key_id, "entries": 1}
    assert plug._chat_store(anna).remnants() == [] and _knows(None) == {FACTS["York"]}
    assert _learn(anna) == "" and _knows(anna) == set()


def test_after_erasing_no_summary_is_made_of_what_was_said_before(home, server):
    import os
    key_id, _secret, anna = _key("anna")
    for i in range(4):
        _say(home, f"I live in York and look for a flat with a garden, try {i}.", anna, at=time.time() * 1000 - 9000)
    os.utime(home / "sessions" / "talk.jsonl", (time.time() - 10 * plug.EPISODIC_SETTLE_SECONDS,) * 2)
    assert _memories(server, key_id, "delete").status_code == 200
    _learn(anna)
    assert plug._chat_store(anna).all() == []


def test_the_owner_s_memory_stays_when_the_key_uses_it(home, server):
    key_id, _secret, phone = _key("phone", memory="owner")
    _fill(None)
    _fill(phone)
    assert _memories(server, key_id, "delete").json()["entries"] == 1
    assert _knows(None) == {FACTS["York"]} and _knows(phone) == set()


@pytest.mark.parametrize("forget", [True, False])
def test_removing_a_key_erases_only_when_asked_to(home, server, forget):
    key_id, _secret, anna = _key("anna")
    _fill(anna)
    done = server.delete(f"/v1/keys/{key_id}{'?forget=true' if forget else ''}", headers=_h())
    assert done.status_code == 200 and "warnings" not in done.json()
    assert _knows(anna) == (set() if forget else {FACTS["York"]})


def test_a_removal_that_cannot_erase_says_so(home, server, monkeypatch):
    key_id, _secret, anna = _key("anna")
    _fill(anna)
    monkeypatch.setattr(MemoryStore, "remnants", lambda self: ["live records"])
    done = server.delete(f"/v1/keys/{key_id}?forget=true", headers=_h())
    assert done.json()["status"] == "revoked" and "live records" in done.json()["warnings"][0]


def test_only_the_owner_or_an_admin_key_chooses_and_erases(home, server):
    key_id, _secret, anna = _key("anna")
    _fill(anna)
    keeper, admin = _key("keeper", ("keys:admin", "chat"))[1], _key("root", ("admin",))[1]
    body = {"name": "n", "scopes": ["chat"], "memory": "owner"}
    assert server.post("/v1/keys", headers=_h(keeper), json=body).status_code == 403
    assert server.patch(f"/v1/keys/{key_id}", headers=_h(keeper), json={"memory": "owner"}).status_code == 403
    for method in ("get", "delete"):
        assert _memories(server, key_id, method, keeper).status_code == 403
    assert server.delete(f"/v1/keys/{key_id}?forget=true", headers=_h(keeper)).status_code == 403
    assert _knows(anna) == {FACTS["York"]} and auth.memory_of(anna) == anna
    made = server.post("/v1/keys", headers=_h(admin), json=body)
    assert made.status_code == 200
    assert auth.memory_of(auth._hash_key(made.json()["key"])) is None
    assert server.patch(f"/v1/keys/{key_id}", headers=_h(), json={"memory": "owner"}).status_code == 200
    assert auth.memory_of(anna) is None
    assert {k["name"]: k["memory"] for k in server.get("/v1/keys", headers=_h()).json()["keys"]} == {
        "anna": "owner", "keeper": "own", "root": "own", "n": "owner"}
    assert server.patch(f"/v1/keys/{key_id}", headers=_h(), json={"memory": "both"}).status_code == 400


def test_an_unknown_key_has_no_memory_to_erase(server):
    assert _memories(server, "nobody", "delete").status_code == 404


def test_the_choice_in_the_terminal(home):
    made = CliRunner().invoke(main, ["key", "create", "phone", "-s", "chat", "--memory", "owner"])
    assert made.exit_code == 0, made.output
    [key] = auth.list_keys()
    assert key["memory"] == "owner"
    assert CliRunner().invoke(main, ["key", "change", key["id"], "--memory", "own"]).exit_code == 0
    assert auth.list_keys()[0]["memory"] == "own"


def test_the_time_of_erasing_outlives_a_later_read(home):
    store = _fill(None)
    assert position.cleared(store.path) == 0
    store.clear(include_forgotten=True)
    position.read_up_to(store.path, "logs", 0.0)
    position.move(store.path, "logs", time.time() * 1000)
    assert time.time() * 1000 - position.cleared(store.path) < 60_000


def test_a_place_that_cannot_be_kept_is_no_success(home, server, monkeypatch):
    key_id, _secret, anna = _key("anna")
    _fill(anna)
    monkeypatch.setattr(position, "_change", lambda *a, **k: None)
    answer = _memories(server, key_id, "delete")
    assert answer.status_code == 500 and "learned again" in answer.json()["detail"]
    done = server.delete(f"/v1/keys/{key_id}?forget=true", headers=_h())
    assert "learned again" in done.json()["warnings"][0]


def test_a_memory_that_is_in_use_is_told(home, server, monkeypatch):
    from localm.rag.collection_lock import CollectionLockedError
    key_id, _secret, anna = _key("anna")
    _fill(anna)

    def held(self, **more):
        raise CollectionLockedError("chat", None, 1.0)
    monkeypatch.setattr(MemoryStore, "clear", held)
    assert _memories(server, key_id, "delete").status_code == 409


@pytest.mark.parametrize("who, chats", [("phone", False), ("admin", True)])
def test_a_key_on_the_owner_s_memory_never_starts_a_look_at_the_saved_chats(home, server, monkeypatch, who, chats):
    key = _key("phone", ("chat", "memory", "jobs"), memory="owner") if who == "phone" else _key("a", ("admin",))
    seen = []
    monkeypatch.setattr(plug, "synthesize_memory", lambda complete, **more: seen.append(
        (more["principal"], more["owner_chats"])) or {"status": "ok", "added": 0, "facts": []})
    monkeypatch.setattr(plug, "_live_engine", _Model)
    request = SimpleNamespace(headers={}, state=SimpleNamespace())
    monkeypatch.setattr(hs, "memory_principal", lambda request: None if chats else key[2])
    import asyncio
    asyncio.run(plug.memory_consolidate(None, request))
    job = Job(name="t", task_kind="memory", prompt="", schedule_kind="interval", schedule=60, owner=key[2])
    runner._run_memory(job, engine=_Model())
    assert seen == [(None, chats)] * 2
