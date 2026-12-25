# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fact leaves the memory only once its copy is in the archive of removed facts."""

from __future__ import annotations

import asyncio
import json
import os

import pytest

from localm.memory import N_MAX, MemoryRecord, MemoryStore
from localm.memory.consolidate import ARCHIVE_FAILED_WARNING, run_consolidation
from localm.plugins.builtin.jobs import runner
from localm.plugins.builtin.jobs.store import Job
from localm.plugins.builtin.memory import plug

NOW = 1_700_000_000.0


@pytest.fixture(autouse=True)
def _writes(monkeypatch):
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setenv("LOCALM_MODE", "log")


def _fill(store, n, importance=0.8):
    for i in range(n):
        store.add(MemoryRecord(text=f"user fact {i}", source="user", importance=importance,
                               last_used=NOW - i * 60), save=False)
    store._save()
    return store


def _texts(store):
    fresh = MemoryStore("owner", "chat", root=store.path.parents[1])
    return {r.text for r in fresh.all()}, {e["text"] for e in fresh.forgotten()}


def _block(store):
    """Make every write of *store*'s archive fail: a folder is in its place."""
    store._forgotten_file().mkdir()


def _never(_prompt):
    raise AssertionError("the model was called")


def _no_facts(_prompt):
    return json.dumps({"facts": []})


@pytest.fixture
def store(tmp_path):
    return MemoryStore("owner", "chat", root=tmp_path)


def test_prune_keeps_the_facts_it_could_not_archive(store):
    _fill(store, 20)
    _block(store)
    assert store.prune(now=NOW, n_max=10) == 0
    assert store.last_prune_kept == 10 and store.last_evicted_user == []
    assert len(_texts(store)[0]) == 20


def test_the_next_prune_catches_up(store):
    _fill(store, 20)
    _block(store)
    store.prune(now=NOW, n_max=10)
    store._forgotten_file().rmdir()
    assert store.prune(now=NOW, n_max=10) == 10
    assert store.last_prune_kept == 0
    live, gone = _texts(store)
    assert len(live) == 10 and len(live | gone) == 20


def test_more_facts_than_the_archive_holds_are_all_archived(store, monkeypatch):
    monkeypatch.setattr("localm.memory.store._FORGOTTEN_MAX", 10)
    _fill(store, 40)
    assert store.prune(now=NOW, n_max=5) == 35
    live, gone = _texts(store)
    assert len(live | gone) == 40


def test_the_archive_drops_its_oldest_entries_only(store, monkeypatch):
    monkeypatch.setattr("localm.memory.store._FORGOTTEN_MAX", 3)
    _fill(store, 4)
    for text in ("user fact 0", "user fact 1", "user fact 2", "user fact 3"):
        assert store.forget(next(r.id for r in store.all() if r.text == text))
    assert _texts(store)[1] == {"user fact 1", "user fact 2", "user fact 3"}


def test_a_damaged_archive_line_stops_nothing_and_stays(store):
    _fill(store, 20)
    damaged = b'{"id": "x", "text": "caf\xe9"}'
    store._forgotten_file().write_bytes(damaged + b"\n")
    assert store.prune(now=NOW, n_max=10) == 10
    assert store.forget(store.all()[0].id) is True
    live, gone = _texts(store)
    assert len(live) == 9 and len(live | gone) == 20
    assert store._forgotten_file().read_bytes().splitlines()[0] == damaged


def test_restoring_a_fact_leaves_damaged_lines_alone(store):
    _fill(store, 3)
    damaged = [b'{"id": "x", "text": "caf\xe9"}', b'{"id": "y", "te']
    store._forgotten_file().write_bytes(b"\n".join(damaged) + b"\n")
    mem_id = store.all()[0].id
    store.forget(mem_id)
    assert store.restore_forgotten(mem_id).id == mem_id
    assert store._forgotten_file().read_bytes().splitlines() == damaged
    assert len(_texts(store)[0]) == 3


def test_a_retry_after_a_failed_save_archives_nothing_twice(store, monkeypatch):
    _fill(store, 20)
    with monkeypatch.context() as m:
        def refuse(*_a, **_k):
            raise PermissionError("held open")
        m.setattr(store, "_save", refuse)
        with pytest.raises(PermissionError):
            store.prune(now=NOW, n_max=10)
    assert store.prune(now=NOW, n_max=10) == 10
    assert len(store.forgotten()) == 10 and len(store.all()) == 10


def test_a_full_store_that_cannot_shrink_learns_nothing(store):
    _fill(store, N_MAX + 4)
    _block(store)
    res = run_consolidation(store, "User: my name is Ada", _never, now=NOW)
    assert (res["status"], res["reason"]) == ("skipped", "archive")
    assert res["archive_failed"] is True and res["warning"] == ARCHIVE_FAILED_WARNING
    assert len(_texts(store)[0]) == N_MAX + 4


def test_a_pass_that_ends_over_the_limit_says_so(store):
    _fill(store, N_MAX)
    _block(store)

    res = run_consolidation(store, "User: my name is Ada", _ada, now=NOW)
    assert res["status"] == "ok" and res["added"] == 1
    assert res["archive_failed"] is True and "evicted_user" not in res


def test_facts_dropped_before_the_pass_are_counted(store):
    _fill(store, N_MAX + 4)
    res = run_consolidation(store, "User: hello", _no_facts, now=NOW)
    assert res["status"] == "ok" and res["evicted_user"] == 4
    assert "4 of the facts you entered" in res["warning"]


def _ada(_prompt):
    return json.dumps({"facts": [{"text": "User's name is Ada", "confidence": 0.95}]})


def test_facts_dropped_before_and_after_the_pass_are_added_up(store):
    _fill(store, N_MAX + 4, importance=0.2)
    res = run_consolidation(store, "User: my name is Ada", _ada, now=NOW)
    assert res["added"] == 1 and res["evicted_user"] == 5
    assert len([t for t in _texts(store)[1] if t.startswith("user fact")]) == 5


def test_a_faded_fact_that_cannot_be_archived_is_not_called_over_the_limit(store):
    _fill(store, 3)
    store.add(MemoryRecord(text="old", source="synth", importance=0.1,
                           last_used=NOW - 1000 * 86400))
    _block(store)
    res = run_consolidation(store, "User: hello", _no_facts, now=NOW)
    assert store.last_prune_kept == 1
    assert "archive_failed" not in res and "warning" not in res


class _Engine:
    loaded = True
    display_name = "stub-model"
    active_requests = 0

    def chat_stream(self, messages, **kw):
        yield _no_facts("")


@pytest.fixture
def chat_store(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "sessions").mkdir(parents=True)
    log = home / "sessions" / "s1.jsonl"
    log.write_text(json.dumps({"type": "user", "content": "my name is Ada"}) + "\n",
                   encoding="utf-8")
    os.utime(log, (1_000_000.0, 1_000_000.0))
    monkeypatch.setattr(plug, "_home", lambda: home)
    monkeypatch.setattr(plug, "_memory_root", lambda: home / "memory")
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    monkeypatch.setattr(plug, "_recent_sessions_text", lambda **kw: "User: my name is Ada")
    monkeypatch.setattr(plug, "_unread_sessions_text", lambda after, **kw: ("User: my name is Ada", after, False))
    return _fill(plug._chat_store(), N_MAX + 4)


def _job():
    return Job(name="t", task_kind="memory", prompt="", schedule_kind="interval", schedule=60)


def test_the_route_reports_the_archive(chat_store, monkeypatch):
    monkeypatch.setattr(plug, "_live_engine", lambda: _Engine())
    _block(chat_store)
    res = asyncio.run(plug.memory_consolidate(request=None))
    assert res["reason"] == "archive" and res["archive_failed"] is True
    assert res["warning"] == ARCHIVE_FAILED_WARNING


def test_the_job_reports_the_archive_and_dropped_facts(chat_store):
    _block(chat_store)
    record = runner.run_job(_job(), engine=_Engine())
    assert record["status"] == "skipped" and ARCHIVE_FAILED_WARNING in json.dumps(record)
    chat_store._forgotten_file().rmdir()
    assert "4 of the facts you entered" in runner._run_memory(_job(), engine=_Engine())


def test_a_failed_model_call_still_reports_the_dropped_facts(chat_store, monkeypatch):
    from fastapi import HTTPException

    class _Broken(_Engine):
        def chat_stream(self, messages, **kw):
            raise RuntimeError("engine evicted mid-run")

    monkeypatch.setattr(plug, "_live_engine", lambda: _Broken())
    with pytest.raises(HTTPException) as err:
        asyncio.run(plug.memory_consolidate(request=None))
    assert "4 of the facts you entered" in err.value.detail


def test_the_background_pass_logs_the_archive(chat_store, monkeypatch, caplog):
    monkeypatch.setattr(plug, "_live_engine", lambda: _Engine())
    _block(chat_store)
    with caplog.at_level("INFO", logger="localm"):
        plug._auto_consolidate_bg()
    hit = [r for r in caplog.records if "pass complete" in r.getMessage()][-1]
    assert hit.levelname == "WARNING" and ARCHIVE_FAILED_WARNING in hit.getMessage()


def _save(text, base):
    return asyncio.run(plug.memory_put(plug.MemoryUpdate(text=text, base=base)))


def test_a_list_over_the_limit_can_be_edited_but_not_grow(chat_store):
    from fastapi import HTTPException
    base = plug._rendered_text(plug._request_store(None))
    assert _save(base.replace("user fact 3\n", "user fact three\n"), base)["count"] == N_MAX + 4
    assert "user fact three" in _texts(chat_store)[0]
    base = plug._rendered_text(plug._request_store(None))
    for claimed in (base, base + "\n- a\n- b"):
        with pytest.raises(HTTPException) as err:
            _save(base + "\n- one more", claimed)
        assert err.value.status_code == 413
