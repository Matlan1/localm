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

from localm.audit import automatic_write_allowed, memory_learns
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
    """Talks to the server and stores its chats as the page does, by a clock the test moves
    (ms since 1970)."""

    def __init__(self, home, client):
        self.home, self.client, self.now = home, client, time.time() * 1000 - 3_600_000
        self.chats, self.count = {}, 0

    def said(self, text, **more):
        self.count += 1
        return {"role": "user", "content": text, "turn": f"t{self.count}", **more}

    def answered(self, row, *, stopped=False, failed=False, meanwhile=lambda: None, **more):
        """The server answers *row*: the memory's hooks at both ends, then the log. A stopped
        answer has no end, a failed one only the log."""
        learn = memory_learns()
        said = [{"role": "user", "content": row["content"], "turns": [row["turn"]], "learn": learn, **more}]
        ctx = types.SimpleNamespace(outcome="success", scopes=("admin",), principal=None, state={})
        plug._note_said(said, ctx)
        meanwhile()
        if stopped:
            return
        if not failed:
            plug._memory_outlet("I see.", said, ctx)
        if automatic_write_allowed("server"):
            self.log("server", row["content"], **more, **({} if learn else {"learn": False}))

    def store(self, cid, *rows, **fields):
        self.chats.setdefault(cid, []).extend(rows)
        r = self.client.put(f"/api/conversations/{cid}", json={"title": "t", "messages": self.chats[cid], **fields})
        assert r.status_code == 200, r.text
        os.utime(self.home / "chats" / f"{cid}.json", (self.now / 1000,) * 2)

    def save(self, cid, *texts, wait=60_000, **fields):
        """Say *texts* in the chat *cid*, each with an answer, store it and let *wait* pass."""
        rows = []
        for text in texts:
            rows += [self.said(text), {"role": "assistant", "content": "I see."}]
            self.answered(rows[-2])
            self.now += 10
        self.store(cid, *rows, **fields)
        self.now += wait

    def stored(self, cid):
        return json.loads((self.home / "chats" / f"{cid}.json").read_text(encoding="utf-8"))

    def log(self, name, *texts, **more):
        """The server or the terminal writes *texts* into a session log."""
        path = self.home / "sessions" / f"{name}.jsonl"
        path.parent.mkdir(exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for text in texts:
                f.write(json.dumps({"t": self.now, "type": "user", "data": {"content": text, **more}}) + "\n")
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
    monkeypatch.setattr(plug, "_maybe_auto_consolidate", lambda principal: None)
    monkeypatch.setattr(plug, "_maybe_sweep_backfill", lambda: None)
    app = FastAPI()
    app.include_router(chat._router)
    page = _Page(tmp_path, TestClient(app))
    clock = types.SimpleNamespace(time=lambda: page.now / 1000, monotonic=time.monotonic, sleep=time.sleep)
    monkeypatch.setattr(plug, "_time", clock)
    monkeypatch.setattr(position, "_now", lambda: page.now)
    monkeypatch.setattr(plug, "_LOADED_MS", page.now - 1)
    return page


def _learn(model=None, **more):
    model = model or _Model()
    return plug.synthesize_memory(model, **{"owner_chats": True, "by_itself": True, **more}), model


def _learn_all(model):
    """Passes until nothing is left; how many there were."""
    for passes in range(1, 20):
        if not _learn(model)[0].get("more"):
            return passes
    pytest.fail("the passes never come to an end")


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
    page.store("c1", *old, updated_at=page.now + 1e6, title="renamed", pinned=True)
    page.store("copy", *old)
    page.save("c1", TENNIS)
    _res, model = _learn()
    assert model.read == ["Assistant: I see.\nUser: " + TENNIS]


def test_a_chat_that_is_stored_late_or_by_a_device_with_a_slow_clock_is_read(page):
    first = page.said(NURSE)
    page.answered(first)
    page.save("c1", TENNIS)
    assert _learn()[1].read == ["User: " + TENNIS]
    page.now += 86_400_000
    page.store("offline", first, updated_at=page.now - 3_600_000)
    assert _learn()[1].read == ["User: " + NURSE]


def test_nothing_of_a_long_chat_that_is_stored_at_once_is_jumped_over(page):
    page.save("c1", *(f"Note number {n}: " + "word " * 300 for n in range(12)))
    model = _Model()
    passes = _learn_all(model)
    read = "\n".join(model.read)
    assert passes > 1 and [read.count(f"Note number {n}:") for n in range(12)] == [1] * 12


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
    page.store("copy", *page.chats["c1"])
    assert _learn()[1].read == []
    page.save("copy", TENNIS)
    _learn()
    assert _facts() == ["User plays tennis on Friday."]


def test_each_message_is_learned_once_while_the_mode_changes(page, modes):
    said = []

    def talk(mode, *texts):
        modes(mode=mode)
        page.save("c1", *texts)
        said.extend(texts)

    model = _Model()
    talk("log", "First in the log.")
    talk("privacy", "Second in the chat only.")
    _learn(model)
    talk("privacy", "Third in the chat only.")
    talk("log", "Fourth in the log.")
    _learn(model)
    talk("log", *(f"{n} long " + "word " * 390 for n in range(4)))
    talk("privacy", "Last in the chat only.")
    _learn_all(model)
    talk("log")
    _learn(model)
    read = "\n".join(model.read)
    assert [read.count("User: " + text.strip()) for text in said] == [1] * len(said)


def test_a_message_that_is_stored_later_counts_by_the_moment_it_was_said(page, modes):
    """Said while learning is off, or while the server keeps a log, and stored after that."""
    modes(memory_auto_consolidate=False)
    off = page.said(NURSE)
    page.answered(off)
    page.now += 60_000
    modes(memory_auto_consolidate=True, mode="log")
    logged = page.said("My cat is called Momo and she is grey.")
    page.answered(logged)
    modes(mode="privacy")
    page.now += 86_400_000
    page.save("c1", TENNIS)
    page.store("c1", off, logged)
    read = "".join(_learn()[1].read)
    assert "nurse" not in read and read.count("Momo") == 1 and "tennis" in read


@pytest.mark.parametrize("before, after", [("privacy", "privacy"), ("privacy", "log"), ("log", "privacy")])
@pytest.mark.parametrize("read", [True, False])
def test_a_reply_made_anew_repeats_nothing_in_any_mode(page, modes, before, after, read):
    modes(mode=before)
    page.save("c1", NURSE)
    model = _learn()[1] if read else _Model()
    modes(mode=after)
    page.answered(page.chats["c1"][0], again=True)
    page.now += 60_000
    _learn(model)
    assert "".join(model.read).count(NURSE) == 1


@pytest.mark.parametrize("mode", ["privacy", "log"])
def test_what_was_said_while_learning_was_off_is_read_only_when_asked_for(page, modes, mode):
    modes(mode=mode)
    _learn()
    modes(memory_auto_consolidate=False)
    page.save("c1", NURSE)
    assert "".join(_learn(by_itself=False)[1].read).count("nurse") == 1
    page.save("c1", LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    modes(memory_auto_consolidate=True)
    page.answered(page.chats["c1"][2], again=True)
    page.now += 60_000
    model = _learn()[1]
    assert model.read == [] and "Danube" not in "".join(model.summed if mode == "privacy" else [])
    assert _learn(by_itself=False)[1].read == []


@pytest.mark.parametrize("before", [True, False])
def test_the_switch_when_a_message_comes_decides(page, modes, before):
    modes(memory_auto_consolidate=before)
    page.answered(row := page.said(NURSE), meanwhile=lambda: modes(memory_auto_consolidate=not before))
    page.store("c1", row)
    assert bool(_learn()[1].read) is before


def test_a_message_whose_answer_was_stopped_or_failed_is_learned_once(page, modes):
    for text, how in ((NURSE, "stopped"), (TENNIS, "failed")):
        page.answered(row := page.said(text), **{how: True})
        page.store("c1", row, {"role": "assistant", "content": "I", how: True})
    assert _learn()[1].read == [f"User: {NURSE}\nAssistant: I\nUser: {TENNIS}"]
    modes(mode="log")
    page.answered(row := page.said(LONG), failed=True)
    page.store("c1", row)
    modes(mode="privacy")
    page.save("c1", "Something else then.")
    assert "".join(_learn()[1].read).count("Danube") == 1


@pytest.mark.parametrize("before, after", [("privacy", "log"), ("log", "privacy")])
def test_the_mode_at_the_end_of_an_answer_decides(page, modes, before, after):
    modes(mode=before)
    page.answered(row := page.said(NURSE), meanwhile=lambda: modes(mode=after))
    page.store("c1", row)
    page.now += 60_000
    model = _learn()[1]
    _learn(model)
    assert "".join(model.read).count(NURSE) == 1


def test_what_an_edit_parked_is_still_learned_but_not_summarised(page):
    page.save("c1", "Hello there, how are you?", NURSE)
    tail, page.chats["c1"] = page.chats["c1"], []
    page.save("c1", TENNIS, LONG, branches=[{"parent": "root", "tails": [tail, None], "current": 1}],
              wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    model = _learn()[1]
    assert "nurse" in model.read[0] and "tennis" in model.read[0]
    assert len(model.summed) == 1 and "Danube" in model.summed[0] and "nurse" not in model.summed[0]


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


def test_the_button_marks_every_message_of_a_turn(page, monkeypatch):
    for text in (NURSE, TENNIS):
        page.answered(row := page.said(text))
        page.store("c1", row)
    page.store("c1", {"role": "assistant", "content": "I see."})
    assert _press_the_button(_Model(), page.chats["c1"], monkeypatch)["added"] == 2
    assert _learn()[1].read == []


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
    rows = [page.said("My secret is nurse.", refused=True), page.said("nurse in a document", tag="kb"),
            page.said("nurse on a page", kind="tool"), page.said("nurse in a summary", bridge=True),
            page.said("nurse from a program", origin="client"), page.said("/web nurse")]
    for row in rows[:-1]:
        page.answered(row)
    page.store("c1", *rows)
    page.save("c1", TENNIS)
    assert _learn()[1].read == ["User: " + TENNIS]


def test_a_compaction_before_the_pass_loses_nothing_and_after_it_repeats_nothing(page):
    page.save("c1", NURSE, TENNIS)
    rows = page.chats.pop("c1")
    page.store("c1", {"role": "user", "content": "Summary: a nurse.", "bridge": True, "compacted": rows[:2]},
               {"role": "assistant", "content": "Understood.", "bridge": True}, *rows[2:])
    assert _learn()[1].read == [f"User: {NURSE}\nAssistant: I see.\nUser: {TENNIS}"]
    page.chats.pop("c1")
    page.store("c1", {"role": "user", "content": "Summary.", "bridge": True, "compacted": rows},
               base_rev=page.stored("c1")["rev"])
    assert _learn()[1].read == []


def test_what_is_said_while_learning_is_off_is_not_read_later_nor_summarised(page, modes):
    page.save("c1", "Hello there, how are you?")
    modes(memory_auto_consolidate=False)
    page.save("c1", NURSE)
    modes(memory_auto_consolidate=True)
    page.save("c1", TENNIS, LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    model = _learn()[1]
    assert "tennis" in model.read[0] and "nurse" not in model.read[0]
    assert len(model.summed) == 1 and "Danube" in model.summed[0] and "nurse" not in model.summed[0]


def test_a_chat_that_cannot_be_read_now_is_read_later_and_a_damaged_one_harms_no_other(page, monkeypatch):
    page.save("c1", NURSE)
    page.save("c2", TENNIS)
    real = chat._load_json

    def refuse(path):
        if path.stem == "c1":
            raise PermissionError("in use")
        return real(path)

    monkeypatch.setattr(chat, "_load_json", refuse)
    assert _learn()[1].read == ["User: " + TENNIS]
    monkeypatch.setattr(chat, "_load_json", real)
    assert _learn()[1].read == ["User: " + NURSE]
    page.save("c1", NURSE)
    page.save("c2", TENNIS)
    (page.home / "chats" / "c1.json").write_text("{", encoding="utf-8")
    assert _learn()[1].read == ["Assistant: I see.\nUser: " + TENNIS]


def test_a_failed_pass_is_tried_again_and_given_up_after_three(page, caplog):
    page.save("c1", NURSE)

    answers = [_learn(lambda prompt: "no list")[0]["status"] for _ in range(5)]
    assert answers == ["error"] * position.MAX_TRIES + ["ok"] * 2
    assert any("of the saved chats are left out" in r.getMessage() for r in caplog.records)
    page.save("c1", TENNIS)
    assert _learn()[1].read == ["Assistant: I see.\nUser: " + TENNIS]


def test_a_note_that_fails_does_not_keep_the_pass_from_starting(page, monkeypatch, caplog):
    started = []
    monkeypatch.setattr(plug, "_maybe_auto_consolidate", started.append)
    monkeypatch.setattr(plug, "_only_chats_are_kept", lambda: 1 / 0)
    monkeypatch.setattr(plug, "_begin_to_read", lambda principal: None)
    page.answered(page.said(NURSE))
    assert started == [None]
    assert sum("could not note where a message" in r.getMessage() for r in caplog.records) == 2


def test_clearing_the_memory_forgets_what_was_to_be_read(page):
    page.save("c1", NURSE)
    position.move_all(plug._chat_store(None).path)
    assert _learn()[1].read == []
    page.answered(page.chats["c1"][0], again=True)
    assert _learn()[1].read == []


def test_a_deleted_chat_is_not_read_and_takes_its_names_along(page):
    page.save("c1", NURSE)
    page.save("c2", TENNIS)
    assert page.client.delete("/api/conversations/c1").status_code == 200
    assert list(position.noted(plug._chat_store(None).path)) == ["t2"]
    assert _learn()[1].read == ["User: " + TENNIS]
    page.save("c3", NURSE)
    page.store("copy", *page.chats["c3"])
    page.client.delete("/api/conversations/c3")
    assert _learn()[1].read == ["User: " + NURSE]


def test_each_chat_gets_one_summary_and_a_pin_or_an_old_chat_none(page):
    page.store("old", {"role": "user", "content": LONG})
    page.save("c1", LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    _res, model = _learn()
    assert len(model.summed) == 1 and _facts("episodic") == ["Talked about work and sport, number 1."]
    page.store("c1", pinned=True, title="other")
    assert _learn(model)[1].summed[1:] == []
    page.save("c1", "We also want to visit the abbey in Melk and taste apricots.",
              wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    _learn(model)
    assert len(model.summed) == 2 and len(_facts("episodic")) == 1


@pytest.mark.parametrize("content", ["{", "[]", '{"t1": 5}', '{"t1": ["x", 0]}', '{"t1": [NaN, 0]}'])
def test_a_damaged_list_of_what_to_read_stops_nothing(page, content):
    page.save("c1", NURSE)
    position._noted_file(plug._chat_store(None).path).write_text(content, encoding="utf-8")
    _learn()
    page.save("c1", TENNIS)
    assert _learn()[1].read == ["Assistant: I see.\nUser: " + TENNIS]


def test_a_list_in_use_for_a_moment_loses_no_message(page, monkeypatch):
    real, refused = type(page.home).read_text, []

    def read_text(path, *a, **kw):
        if path.name.endswith(".chats.json") and len(refused) < 3:
            refused.append(1)
            error = PermissionError(13, "in use")
            error.winerror = 32
            raise error
        return real(path, *a, **kw)

    page.save("c1", TENNIS)
    monkeypatch.setattr(type(page.home), "read_text", read_text)
    monkeypatch.setattr("localm.storekit._is_transient_permission_error", lambda e: True)
    page.save("c1", NURSE)
    assert len(refused) == 3 and "nurse" in _learn()[1].read[0]


def test_a_pass_opens_only_chats_that_changed_since(page, monkeypatch):
    for n in range(2):
        page.save(f"c{n}", LONG + f" Part {n}.", wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    assert len(_learn()[1].summed) == 2
    page.save("new", LONG)
    monkeypatch.setattr(plug, "_LONGEST_ANSWER_MS", 0)
    opened, real = [], chat._load_json
    monkeypatch.setattr(chat, "_load_json", lambda p: opened.append(p.stem) or real(p))
    _learn()
    assert "new" in opened and "c0" not in opened


def test_the_list_of_what_to_read_holds_no_text_and_says_what_falls_out_unread(page, monkeypatch, caplog):
    monkeypatch.setattr(position, "_MAX_NOTED", 3)
    page.save("c1", NURSE)
    _learn()
    page.save("c1", *(f"Message {n} about nothing." for n in range(4)))
    body = position._noted_file(plug._chat_store(None).path).read_text(encoding="utf-8")
    assert list(json.loads(body)) == ["t3", "t4", "t5", position._MORE] and "nurse" not in body
    assert sum("too long ago" in r.getMessage() for r in caplog.records) == 1        # t2; t1 was read


def test_a_chat_that_is_stored_after_a_newer_one_was_summarised_gets_its_summary(page):
    settled = plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000
    page.answered(late := page.said(LONG))
    page.now += 60_000
    page.save("c1", "We want to repair the old piano in the living room before Easter.", wait=settled)
    model = _learn()[1]
    assert len(model.summed) == 1
    page.store("late", late)
    _learn(model)
    assert len(model.summed) == 2 and "Danube" in model.summed[1]
    page.store("c1", title="renamed", pinned=True)
    assert len(_learn(model)[1].summed) == 2


def _as_the_build_before_reads_it(path):
    """What ``noted`` of localm#3818 keeps of the file *path*, which that build then writes."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {n: e for n, e in data.items()
            if isinstance(e, list) and len(e) == 2 and position._is_time(e[0]) and e[1] in range(4)}


def test_an_update_from_the_build_before_and_the_way_back_repeat_and_lose_nothing(page):
    settled = plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000
    page.save("c1", LONG, wait=settled)
    model = _learn()[1]
    page.save("c1", NURSE)
    path = position._noted_file(plug._chat_store(None).path)
    for _build in range(2):
        old = _as_the_build_before_reads_it(path)
        assert list(old) == ["t1", "t2"]
        path.write_text(json.dumps(old), encoding="utf-8")          # as that build writes it
    page.now += settled
    assert _learn(model)[1].read[1:] == ["Assistant: I see.\nUser: " + NURSE]
    assert len(model.summed) == 2 and len(_facts("episodic")) == 1
    path.write_text(json.dumps(_as_the_build_before_reads_it(path)), encoding="utf-8")
    assert len(_learn(model)[1].summed) == 2 and len(model.read) == 2


def test_a_summary_that_is_still_due_at_the_update_is_not_taken_for_done(page, monkeypatch):
    page.now = time.time() * 1000 - 200_000                         # too fresh for a summary
    page.answered(late := page.said(LONG))
    page.now += 60_000
    page.save("c1", "We want to repair the old piano in the living room before Easter.")
    model = _learn()[1]
    assert not model.summed
    path = position._noted_file(plug._chat_store(None).path)
    path.write_text(json.dumps(_as_the_build_before_reads_it(path)), encoding="utf-8")
    monkeypatch.setattr(plug, "EPISODIC_SETTLE_SECONDS", 0.0)
    assert len(_learn(model)[1].summed) == 1
    page.store("late", late)
    assert len(_learn(model)[1].summed) == 2 and "Danube" in model.summed[1]


def test_a_separator_in_a_message_does_not_bring_its_reply_into_the_summary(tmp_path):
    log = tmp_path / "s.jsonl"
    log.write_text("".join(json.dumps({"type": kind, "data": data}, ensure_ascii=False) + "\n" for kind, data in (
        ("user", {"content": "one\u2028two", "learn": False}), ("llm", {"content": "about one and two"}),
        ("user", {"content": "three"}), ("llm", {"content": "about three"}))), encoding="utf-8")
    text = plug._session_text(log, by_itself=True)
    assert "about three" in text and "one" not in text


def test_what_is_beside_the_messages_goes_with_them_and_is_no_message(page, monkeypatch):
    path = position._noted_file(plug._chat_store(None).path)
    page.save("c1", LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    _learn()
    assert json.loads(path.read_text(encoding="utf-8"))[position._MORE] == {"summed": ["t1"], "silent": []}
    monkeypatch.setattr(position, "_MAX_NOTED", 2)
    page.save("c1", NURSE, TENNIS)
    assert list(position.noted(plug._chat_store(None).path)) == ["t2", "t3"]
    page.client.delete("/api/conversations/c1")
    assert json.loads(path.read_text(encoding="utf-8")) == {position._MORE: {"summed": [], "silent": []}}


@pytest.mark.parametrize("answer, asked", [("fail", 3), ("", 1)])
def test_a_chat_without_a_usable_summary_is_not_asked_for_again_and_again(page, answer, asked):
    from localm.memory import ConsolidationModelError
    calls = []

    def model(prompt):
        if '"facts"' in prompt:
            return '{"facts": []}'
        calls.append("Danube" in prompt)
        if answer == "fail":
            raise ConsolidationModelError("no")
        return answer

    page.save("c1", LONG, wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    page.save("chatter", "Hi.", wait=plug.EPISODIC_SETTLE_SECONDS * 1000 + 60_000)
    for n in range(5):
        page.save("other", f"Number {n}.")                          # the model answers something each time
        _learn(model)
    assert calls.count(True) == asked, calls


def test_what_is_learned_from_is_said(page, modes, monkeypatch, caplog):
    def said(principal=None):
        monkeypatch.setattr("localm.inference.http_server.memory_principal", lambda request: principal)
        return asyncio.run(plug.memory_get(types.SimpleNamespace(headers={})))["learning"]

    monkeypatch.setattr("localm.inference.http_server.path_formatter", lambda request: str)
    monkeypatch.setattr(plug, "_embedder_download_status", lambda request, texts: {})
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
        plug._begin_to_read(None)
        plug._begin_to_read(None)
    assert sum("learned from by itself: saved" in r.getMessage() for r in caplog.records) == 1


def test_a_job_that_learns_nothing_says_why_in_a_sentence(page, modes):
    job = Job(id="j", name="n", task_kind="memory")
    with pytest.raises(runner._Skipped, match="nothing is saved that this job may read"):
        runner._run_memory(job, engine=_Model())
    modes(chat_mode="privacy")
    with pytest.raises(runner._Skipped, match="in privacy mode LocaLM keeps no chats"):
        runner._skip_memory_before_loading()
