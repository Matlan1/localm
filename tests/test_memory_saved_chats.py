# SPDX-License-Identifier: AGPL-3.0-or-later
"""While the server keeps no log of its own, the memory learns from the owner's saved chats:
from what is said after the update, once, and for nobody but the owner."""

from __future__ import annotations

import asyncio
import json
import os
import time
import types

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.memory import position
from localm.plugins.builtin.chat import plug as chat
from localm.plugins.builtin.jobs import runner
from localm.plugins.builtin.jobs.store import Job
from localm.plugins.builtin.memory import plug

NURSE, TENNIS = "I'm a nurse in Leeds.", "I play tennis on Friday."
LONG = "I plan a cycling holiday along the Danube from Passau to Vienna with my brother in August."


class _Model:
    """Writes the facts whose word stands in the transcript; keeps what it was asked."""

    facts = {"nurse": "User is a nurse in Leeds.", "tennis": "User plays tennis on Friday."}
    loaded = True

    def __init__(self):
        self.read, self.summed = [], []

    def __call__(self, prompt):
        if '"facts"' not in prompt:
            self.summed.append(prompt)
            return "Talked about work and sport, number %d." % len(self.summed)
        self.read.append(prompt.split("=== conversation ===\n")[-1].split("\n=== end ===")[0])
        return json.dumps({"facts": [
            {"fact": f, "confidence": 0.9} for w, f in self.facts.items() if w in self.read[-1]]})


class _Page:
    """Saves chats as the page does, by a clock the test moves (ms since 1970)."""

    def __init__(self, home, client):
        self.home, self.client, self.now = home, client, time.time() * 1000 - 3_600_000
        self.chats, self.count = {}, 0

    def said(self, text, **more):
        self.count += 1
        return {"role": "user", "content": text, "turn": f"t{self.count}", **more}

    def save(self, cid, *rows, wait=60_000, **fields):
        """Add *rows* to the chat *cid* (a text is a message of the user and an answer), save it
        and let *wait* pass."""
        kept = self.chats.setdefault(cid, [])
        for row in rows:
            kept += [row] if isinstance(row, dict) else [self.said(row), {"role": "assistant", "content": "I see."}]
        r = self.client.put(f"/api/conversations/{cid}", json={"title": "t", "messages": kept, **fields})
        assert r.status_code == 200, r.text
        self.now += wait

    def stored(self, cid):
        return json.loads((self.home / "chats" / f"{cid}.json").read_text(encoding="utf-8"))

    def log(self, name, *texts):
        """The server or the terminal writes *texts* into a session log."""
        path = self.home / "sessions" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"t": self.now, "type": "user", "data": {"content": text}}) + "\n")
        os.utime(path, (self.now / 1000,) * 2)


@pytest.fixture
def modes(tmp_path, monkeypatch):
    import localm.config as cfg
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path))
    monkeypatch.delenv("LOCALM_MODE", raising=False)
    for name, value in (("HOME_DIR", tmp_path), ("CONFIG_FILE", tmp_path / "config.json")):
        monkeypatch.setattr(cfg, name, value)

    def choose(**values):
        cfg.save_config({**cfg.load_config(), **values})

    choose(mode="privacy", chat_mode="full")
    return choose


@pytest.fixture
def page(tmp_path, monkeypatch, modes):
    import localm.inference.http_server as hs
    monkeypatch.setattr(hs, "memory_principal", lambda request: None)
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: name in ("chat", "memory"))
    for mod in (chat, plug):
        monkeypatch.setattr(mod, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    app = FastAPI()
    app.include_router(chat._router)
    page = _Page(tmp_path, TestClient(app))
    clock = types.SimpleNamespace(time=lambda: page.now / 1000, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr(chat, "time", clock)
    monkeypatch.setattr(plug, "_time", clock)
    monkeypatch.setattr(position, "_now", lambda: page.now)
    monkeypatch.setattr(plug, "_LOADED_MS", page.now - 1)
    return page


def _learn(model=None, **more):
    model = model or _Model()
    return plug.synthesize_memory(model, **{"owner_chats": True, **more}), model


def _facts(kind="semantic"):
    return [r.text for r in plug._chat_store(None).all() if r.kind == kind]


def _forget_all():
    store = plug._chat_store(None)
    for r in store.all():
        store.delete(r.id)


def test_a_fact_told_on_the_page_is_learned_once(page):
    page.save("c1", NURSE)
    res, model = _learn()
    assert (res["added"], _facts()) == (1, ["User is a nurse in Leeds."])
    assert model.read == ["User: " + NURSE]
    _forget_all()
    res, model = _learn()
    assert (res["reason"], model.read, _facts()) == ("nothing_new", [], [])
    page.save("c1", TENNIS)
    assert _learn()[1].read == ["Assistant: I see.\nUser: " + TENNIS]


def test_chats_from_before_the_update_are_not_read_also_when_renamed_copied_or_uploaded_late(page):
    old = [{"role": "user", "content": NURSE}, {"role": "assistant", "content": "I see."}]
    page.save("c1", *old, updated_at=page.now + 1e6, title="renamed", pinned=True)
    page.save("copy", *old)
    page.save("c1", TENNIS)
    _res, model = _learn()
    assert model.read == ["Assistant: I see.\nUser: " + TENNIS]


def test_a_chat_that_arrives_late_or_from_a_device_with_a_slow_clock_is_read(page):
    page.save("c1", TENNIS)
    _learn()
    page.save("offline", NURSE, updated_at=page.now - 3_600_000)
    _learn()
    assert "User is a nurse in Leeds." in _facts()


def test_nothing_of_a_long_chat_that_arrives_at_once_is_jumped_over(page):
    page.save("c1", *(f"Note number {n}: " + "word " * 300 for n in range(12)))
    model, passes = _Model(), 0
    while _learn(model)[0].get("more"):
        passes += 1
        page.now += 60_000
    read = "\n".join(model.read)
    assert passes and [read.count(f"Note number {n}:") for n in range(12)] == [1] * 12


def test_a_deleted_fact_is_learned_again_when_it_is_said_again(page):
    page.save("c1", NURSE)
    _learn()
    _forget_all()
    page.save("c2", NURSE)
    _learn()
    assert _facts() == ["User is a nurse in Leeds."]
    _forget_all()
    page.save("c2", NURSE)
    _learn()
    assert _facts() == ["User is a nurse in Leeds."]


def test_a_copy_of_a_chat_brings_no_deleted_fact_back(page):
    page.save("c1", NURSE)
    _learn()
    _forget_all()
    page.save("copy", *({k: v for k, v in row.items() if k != "turn"} for row in page.chats["c1"]))
    assert _learn()[1].read == []
    page.save("copy", TENNIS)
    _learn()
    assert _facts() == ["User plays tennis on Friday."]


def test_a_change_of_the_setting_makes_nothing_read_twice(page, modes):
    modes(mode="log")
    page.log("server", NURSE)
    page.save("c1", NURSE)
    assert _learn()[1].read == ["User: " + NURSE]
    modes(mode="privacy")
    page.now += 60_000
    assert _learn()[1].read == []
    page.save("c2", TENNIS)
    assert _learn()[1].read == ["User: " + TENNIS]
    modes(mode="log")
    assert _learn()[1].read == []


def test_what_a_log_holds_unread_is_read_once_after_the_change(page, modes):
    modes(mode="log")
    texts = [NURSE, *(f"{n} " + "word " * 390 for n in range(4))]
    page.log("server", *texts)
    page.save("c1", *texts)
    modes(mode="privacy")
    _learn()
    assert _facts() == ["User is a nurse in Leeds."]
    _forget_all()
    page.now += 60_000
    res, model = _learn()
    while res.get("more"):
        res = _learn(model)[0]
    assert _facts() == [] and "nurse" not in "".join(model.read)


def test_what_only_the_chats_hold_is_read_also_after_a_log_began(page, modes):
    page.save("c1", NURSE)
    modes(mode="log")
    page.log("server", TENNIS)
    page.save("c1", TENNIS)
    assert _learn()[1].read == [f"User: {TENNIS}\nUser: {NURSE}"]
    assert _learn()[1].read == []


def test_the_terminals_log_and_the_saved_chats_are_read_in_one_pass(page):
    page.log("terminal", TENNIS)
    page.save("c1", NURSE)
    _res, model = _learn()
    assert model.read == [f"User: {TENNIS}\nUser: {NURSE}"]
    page.log("terminal", *("word " * 390 for _ in range(4)))
    page.save("c2", NURSE)
    res, model = _learn()
    assert res["more"] and "nurse" not in model.read[0]
    assert _learn()[1].read == ["User: " + NURSE]


def _press_the_button(model, messages, monkeypatch, **more):
    monkeypatch.setattr(plug, "_live_engine", lambda: model)
    monkeypatch.setattr("localm.inference.background_generation.background_complete",
                        lambda eng, prompt, **kw: eng(prompt))
    rows = [{k: v for k, v in m.items() if k != "turn"} for m in messages]
    return asyncio.run(plug.memory_consolidate(plug.MemoryConsolidate(messages=rows or None, **more), None))


def test_the_button_and_the_pass_know_what_the_other_has_read(page, monkeypatch):
    page.save("c1", NURSE)
    assert _press_the_button(_Model(), page.chats["c1"], monkeypatch)["added"] == 1
    page.now += 60_000
    assert _learn()[1].read == []
    page.save("c2", TENNIS)
    _learn()
    assert _press_the_button(_Model(), page.chats["c2"], monkeypatch)["status"] == "ask"


def test_the_button_without_a_chat_reads_the_newest_again(page, monkeypatch):
    page.save("c1", NURSE)
    _learn()
    _forget_all()
    _press_the_button(_Model(), [], monkeypatch, again=True)
    assert _facts() == ["User is a nurse in Leeds."]


def test_who_is_not_the_owner_never_has_a_saved_chat_opened(page, monkeypatch):
    page.save("c1", NURSE)
    opened = []
    real = chat.owner_talks
    monkeypatch.setattr(chat, "owner_talks", lambda *a, **kw: opened.append(1) or real(*a, **kw))
    model = _Model()
    monkeypatch.setattr("localm.inference.background_generation.background_complete",
                        lambda eng, prompt, **kw: eng(prompt))
    for made_by_owner in (False, True):
        monkeypatch.setattr(runner, "_created_by_owner", lambda job, owner=made_by_owner: owner)
        try:
            result = runner._run_memory(Job(id="j", name="n", task_kind="memory", owner="someone"), engine=model)
        except runner._Skipped as e:
            result = str(e)
        assert (bool(opened), "nurse" in result, len(model.read)) == (made_by_owner, made_by_owner, int(made_by_owner))
    monkeypatch.setattr(plug, "_live_engine", lambda: model)
    opened.clear()
    page.save("c2", TENNIS)
    plug._auto_consolidate_bg("a" * 64)
    assert opened == [] and len(model.read) == 1
    plug._auto_consolidate_bg(None)
    assert opened and len(model.read) == 2


def test_only_the_users_own_words_are_read(page):
    page.save("c1", page.said("My secret is nurse.", refused=True), page.said("nurse in a document", tag="kb"),
              {"role": "user", "kind": "tool", "text": "nurse on a page", "content": "nurse", "turn": "x1"},
              page.said("nurse in a summary", bridge=True), page.said("/web nurse", turn=None), TENNIS)
    assert _learn()[1].read == ["User: " + TENNIS]


def test_a_compaction_changes_nothing(page):
    page.save("c1", NURSE, TENNIS)
    _learn()
    rows = page.chats["c1"]
    before = page.stored("c1")["said"]
    page.chats["c1"] = [{"role": "user", "content": "Summary: a nurse.", "bridge": True, "compacted": rows[:2]},
                        {"role": "assistant", "content": "Understood.", "bridge": True}, *rows[2:]]
    page.save("c1")
    assert page.stored("c1")["said"] == before
    assert _learn()[1].read == []


def test_a_message_in_a_parked_branch_keeps_its_time(page):
    page.save("c1", NURSE)
    said = page.stored("c1")["said"]
    tail, page.chats["c1"] = page.chats["c1"], []
    page.save("c1", TENNIS, branches=[{"parent": "root", "tails": [tail, None], "current": 1}])
    assert said.items() < page.stored("c1")["said"].items()


def test_what_is_said_while_learning_is_off_is_not_read_later(page, modes):
    plug._follow_learning(None)
    modes(memory_auto_consolidate=False)
    page.save("c1", NURSE)
    plug._follow_learning(None)
    modes(memory_auto_consolidate=True)
    page.now += 60_000
    page.save("c1", TENNIS)
    plug._follow_learning(None)
    assert _learn()[1].read == ["Assistant: I see.\nUser: " + TENNIS]
    page.save("c1", LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    model = _learn()[1]
    assert len(model.summed) == 1 and "Danube" in model.summed[0] and "nurse" not in model.summed[0]


def test_a_reply_that_was_stopped_while_learning_is_off_changes_nothing(page, modes):
    modes(memory_auto_consolidate=False)
    page.save("c1", NURSE, wait=0)
    page.now -= 600                                      # the page stores a message after a moment
    plug._memory_outlet("", [], types.SimpleNamespace(outcome="abort", scopes=("admin",), principal=None))
    page.now += 60_000
    modes(memory_auto_consolidate=True)
    plug._follow_learning(None)
    assert _learn()[1].read == []


def test_a_chat_that_cannot_be_read_now_is_waited_for_and_a_damaged_one_is_not(page, monkeypatch):
    page.save("c1", NURSE)
    page.save("c2", TENNIS)
    real = chat._load_json

    def refuse(path):
        if path.stem == "c1":
            raise PermissionError("in use")
        return real(path)

    monkeypatch.setattr(chat, "_load_json", refuse)
    assert _learn()[1].read == []
    monkeypatch.setattr(chat, "_load_json", real)
    (page.home / "chats" / "c1.json").write_text("{", encoding="utf-8")
    assert _learn()[1].read == ["User: " + TENNIS]


def test_a_chat_in_use_costs_nothing_the_button_has_kept(page, monkeypatch):
    page.save("c1", NURSE)
    _press_the_button(_Model(), page.chats["c1"], monkeypatch)
    _forget_all()
    page.now += 60_000
    real = chat._load_json

    def refuse(path):
        raise PermissionError("in use")

    monkeypatch.setattr(chat, "_load_json", refuse)
    assert _learn()[1].read == []
    assert _press_the_button(_Model(), [], monkeypatch, again=True)["added"] == 0
    monkeypatch.setattr(chat, "_load_json", real)
    assert _learn()[1].read == []


def test_a_message_saved_this_moment_waits_for_the_next_pass(page):
    page.save("c1", NURSE, wait=0)
    assert _learn()[0]["reason"] == "nothing_new"
    page.now += 60_000
    assert _learn()[1].read == ["User: " + NURSE]


def test_a_deleted_chat_is_not_read(page):
    page.save("c1", NURSE)
    page.save("c2", TENNIS)
    assert page.client.delete("/api/conversations/c1").status_code == 200
    assert _learn()[1].read == ["User: " + TENNIS]


def test_each_chat_gets_one_summary_and_a_pin_or_an_old_chat_none(page):
    page.save("old", {"role": "user", "content": LONG})
    page.save("c1", LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    _res, model = _learn()
    assert len(model.summed) == 1 and _facts("episodic") == ["Talked about work and sport, number 1."]
    page.save("c1", pinned=True, title="other", wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    assert _learn(model)[1].summed[1:] == []
    page.save("c1", "We also want to visit the abbey in Melk and taste apricots.",
              wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    _learn(model)
    assert len(model.summed) == 2 and len(_facts("episodic")) == 1


def test_the_times_are_in_no_answer_and_a_page_cannot_set_them(page):
    page.save("c1", NURSE, said={"t1": 1}, wait=0)
    assert page.stored("c1")["said"] == {"t1": int(page.now)}
    assert "said" not in page.client.get("/api/conversations/c1").json()
    for query in ("", "?meta=true"):
        assert '"said"' not in page.client.get("/api/conversations" + query).text


@pytest.mark.parametrize("said", [5, [], {"t1": "x"}, {"t1": float("nan")}, None])
def test_a_damaged_list_of_times_costs_no_chat(page, said):
    page.save("c1", NURSE)
    path = page.home / "chats" / "c1.json"
    path.write_text(json.dumps({**page.stored("c1"), "said": said}), encoding="utf-8")
    _learn()
    page.save("c1", TENNIS)
    _learn()
    assert "User plays tennis on Friday." in _facts()


def test_what_is_learned_from_is_said(page, modes, monkeypatch, caplog):
    def said(principal=None):
        monkeypatch.setattr("localm.inference.http_server.memory_principal", lambda request: principal)
        return asyncio.run(plug.memory_get(types.SimpleNamespace(headers={})))["learning"]

    monkeypatch.setattr("localm.inference.http_server.path_formatter", lambda request: str)
    monkeypatch.setattr(plug, "_embedder_download_status", lambda request: {})
    assert (said(), said("a" * 64)) == ("saved", "not_kept")
    modes(mode="log")
    assert (said(), said("a" * 64)) == ("logs", "logs")
    modes(memory_auto_consolidate=False)
    assert said() == "grow_off"
    modes(memory_enabled=False)
    assert said() == "recall_off"
    modes(mode="privacy", chat_mode="privacy")
    assert said() == "privacy"
    modes(chat_mode="log", memory_enabled=True, memory_auto_consolidate=True)
    with caplog.at_level("INFO", logger="localm"):
        plug._follow_learning(None)
        plug._follow_learning(None)
    assert sum("learned from by itself: saved" in r.getMessage() for r in caplog.records) == 1


def test_a_job_that_learns_nothing_says_why_in_a_sentence(page, modes):
    job = Job(id="j", name="n", task_kind="memory")
    with pytest.raises(runner._Skipped, match="nothing is saved that this job may read"):
        runner._run_memory(job, engine=_Model())
    modes(chat_mode="privacy")
    with pytest.raises(runner._Skipped, match="in privacy mode LocaLM keeps no chats"):
        runner._skip_memory_before_loading()
