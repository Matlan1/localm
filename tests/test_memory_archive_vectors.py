# SPDX-License-Identifier: AGPL-3.0-or-later
"""The vector fill leaves the archive of dropped facts alone, and "clear everything"
leaves nothing of a dropped fact on the disk."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from localm.memory import MemoryRecord, MemoryStore, PendingCorrection
from localm.memory.backfill import backfill_all, vectorless_scan
from localm.plugins.builtin.memory import plug

LEFTOVERS = (".forgotten.vec.json", ".corrections.vec.json")


def _embed(texts):
    return [[float(len(t)), 1.0] for t in texts]


@pytest.fixture
def store(tmp_path):
    """A memory with one fact, one dropped fact and one pending correction."""
    s = MemoryStore("p", "chat", root=tmp_path)
    kept = s.add(MemoryRecord(text="I like tea", source="user"))
    dropped = s.add(MemoryRecord(text="my PIN is 4711", source="user"))
    assert s._archive_forgotten([dropped]) and s.delete(dropped.id)
    s.propose_corrections([PendingCorrection(target_id=kept.id, action="update", proposed_text="I like coffee",
                                             target_text="I like tea", confidence=0.9)])
    return s


def _leftovers(store):
    for suffix in LEFTOVERS:
        store.path.with_suffix(suffix).write_text('{"dim": 2, "vectors": {"a": [1, 2]}}', encoding="utf-8")


def test_the_fill_takes_only_memories(store, tmp_path):
    beside = {p: p.read_bytes() for p in (store._forgotten_file(), store._corrections_file())}
    assert vectorless_scan(tmp_path) == (1, 0)
    assert backfill_all(tmp_path, _embed) == {"namespaces": 1, "embedded": 1, "remaining": 0, "unreadable": 0}
    assert {p: p.read_bytes() for p in beside} == beside
    assert store.forgotten()[0]["forgotten_at"] and len(store.corrections()) == 1
    _leftovers(store)
    backfill_all(tmp_path, _embed)
    assert not any(store.path.with_suffix(suffix).exists() for suffix in LEFTOVERS)


def test_clearing_everything_deletes_the_leftovers_of_an_older_version(store):
    _leftovers(store)
    cut_off = store.path.with_name(f"{store.path.name}.123.456.tmp")
    cut_off.write_text("my PIN is 4711", encoding="utf-8")
    other = store.path.with_name("0123456789abcdef.jsonl.123.456.tmp")
    other.write_text("somebody else's", encoding="utf-8")
    assert "leftover files" in store.remnants()
    store.clear(include_forgotten=True)
    assert MemoryStore("p", "chat", root=store.path.parent.parent).remnants() == []
    assert not cut_off.exists() and other.exists()
    assert [p.name for p in store.path.parent.iterdir() if ".vec." in p.name] == []


def _locked(monkeypatch, name):
    """Make every file whose name ends with *name* one that cannot be deleted."""
    unlink = Path.unlink

    def refuse(self, missing_ok=False):
        if self.name.endswith(name):
            raise PermissionError(13, "in use", str(self))
        unlink(self, missing_ok=missing_ok)
    monkeypatch.setattr(Path, "unlink", refuse)


def test_a_leftover_that_cannot_be_deleted_keeps_nothing_else(store, monkeypatch):
    _leftovers(store)
    _locked(monkeypatch, ".forgotten.vec.json")
    store.clear(include_forgotten=True)
    assert not store._forgotten_file().exists() and not store._corrections_file().exists()
    assert not store.path.with_suffix(".corrections.vec.json").exists()
    assert store.remnants() == ["leftover files"]


@pytest.mark.parametrize("locked", [False, True])
def test_deleting_a_fact_deletes_the_file_of_a_write_that_was_cut_off(store, monkeypatch, locked):
    cut_off = store.path.with_name(f"{store.path.name}.123.456.tmp")
    other = store.path.with_name("0123456789abcdef.jsonl.123.456.tmp")
    for path in (cut_off, other):
        path.write_text("I like tea", encoding="utf-8")
    if locked:
        _locked(monkeypatch, cut_off.name)
    assert store.delete(store.all()[0].id) and store.all() == []
    assert cut_off.exists() is locked and other.exists()


def test_the_leftovers_go_when_localm_starts(store, tmp_path, monkeypatch):
    backfill_all(tmp_path, _embed)
    _leftovers(store)
    monkeypatch.setattr(plug, "_memory_root", lambda: tmp_path)
    nothing = types.SimpleNamespace(track=lambda *a: None, mount_router=lambda *a: None,
                                    register_chat_hook=lambda *a: None)
    monkeypatch.setattr(plug, "_HOST", None)
    plug.register(nothing)
    assert [p.name for p in store.path.parent.iterdir() if ".vec." in p.name] == [store._vec_file().name]
    assert store.forgotten()[0]["text"] == "my PIN is 4711"
