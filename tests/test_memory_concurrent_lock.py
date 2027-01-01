# SPDX-License-Identifier: AGPL-3.0-or-later
"""Concurrent-write regression suite: with no per-namespace write lock,
MemoryStore's concurrent writers silently lose data.

Mirrors rag/store.py's test_concurrent_add_paths_no_data_loss, the identical
bug already fixed there: each writer constructs its OWN MemoryStore instance
(exactly how every HTTP request/plugin call does it - see
localm/plugins/builtin/memory/plug.py's ``_chat_store``), so a per-instance lock
cannot help. Unlocked, each instance ``_load()``s the same on-disk state,
appends its own record, and ``_save()``s - last writer wins and the rest are
silently dropped; a fixed ``.tmp`` filename per namespace also lets concurrent
saves collide on the SAME temp path (PermissionError on Windows).

Also covers a separate and narrower Windows-only race: namespace_file()'s
path-safety check compares Path.resolve() output directly, and two DIFFERENT
namespaces of the same agent (distinct ns_hash -> distinct per-namespace lock,
so they do not serialise against each other) racing on their SHARED,
not-yet-existing agent directory (e.g. ``<home>/memory/chat/``) can make it
return mismatched \\?\\-prefixed vs. unprefixed forms for the identical
location, spuriously raising ValueError - loud, not silent, and only on a true
cold start (see test_cold_start_concurrent_namespaces_no_path_safety_race
below).
"""

from __future__ import annotations

import json
import threading

import pytest

from localm.memory import MemoryRecord, MemoryStore

N_WRITERS = 8


def test_concurrent_add_no_data_loss(tmp_path):
    """N threads, each with its OWN MemoryStore instance, concurrently add() a
    distinct record to the SAME namespace. All N must survive and no writer may
    raise (in particular no PermissionError from a colliding temp file)."""
    # Warm the namespace (mkdir + first save) before racing: a cold concurrent
    # FIRST write into a directory that does not exist yet hits a separate,
    # unrelated Windows Path.resolve() quirk in namespace_file() (an existing vs
    # not-yet-existing target resolves to a UNC-prefixed path or not, so the
    # path-safety comparison can spuriously raise), not the lock race under test.
    seed = MemoryStore("owner", "chat", root=tmp_path)
    seed.add(MemoryRecord(text="seed", source="user"))
    seed.delete(seed.all()[0].id)
    start = threading.Barrier(N_WRITERS)
    errors: list = []
    ids: list = []
    lock = threading.Lock()

    def worker(i):
        try:
            start.wait()                          # release every thread together
            rec = MemoryStore("owner", "chat", root=tmp_path).add(
                MemoryRecord(text=f"unique concurrent fact {i}", source="user"))
            with lock:
                ids.append(rec.id)
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(N_WRITERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    final = MemoryStore("owner", "chat", root=tmp_path)
    stored_ids = {r.id for r in final.all()}
    assert len(final) == N_WRITERS, (
        f"data loss: expected {N_WRITERS} records, got {len(final)}")
    assert set(ids) == stored_ids, "a writer's record id is missing from disk"


def test_cold_start_concurrent_namespaces_no_path_safety_race(tmp_path):
    """The per-namespace lock MemoryStore.__init__ takes around
    namespace_file() only serialises writers to the SAME namespace - it cannot
    serialise DIFFERENT namespaces of the same agent (distinct scope_key ->
    distinct ns_hash -> distinct lock) against each other. Those namespaces
    share one parent directory (``<root>/chat/``), so when it does not exist
    yet, one namespace's first _save() (its mkdir) can race a sibling
    namespace's concurrent namespace_file() call resolving a file under that
    same directory. On Windows this can make Path.resolve() return a
    \\?\\-prefixed extended-length path for one and an unprefixed path for the
    other, even though both denote the identical location, so the path-safety
    comparison spuriously raises ValueError.

    A same-single-namespace race (as in test_concurrent_add_no_data_loss above)
    does NOT reach this code path, because the namespace lock already serialises
    same-namespace construction - hence a SEPARATE, DISTINCT-namespace test is
    required to exercise it, unlike the sibling tests above which warm the
    namespace first specifically to avoid this race."""
    n = 40
    start = threading.Barrier(n)
    errors: list = []

    def worker(i):
        try:
            start.wait()                          # release every thread together
            MemoryStore("owner", "chat", scope_key=f"scope-{i}", root=tmp_path).add(
                MemoryRecord(text=f"cold start fact {i}", source="user"))
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    for i in range(n):
        ns_store = MemoryStore("owner", "chat", scope_key=f"scope-{i}", root=tmp_path)
        assert len(ns_store) == 1, f"data loss in namespace scope-{i}"


def test_concurrent_add_update_delete_no_data_loss(tmp_path):
    """Mixed concurrent add/update/delete against one namespace: every add must
    persist, and the store must never end up corrupt or partially written."""
    seed = MemoryStore("owner", "chat", root=tmp_path)
    to_update = seed.add(MemoryRecord(text="will be updated", source="user"))
    to_delete = seed.add(MemoryRecord(text="will be deleted", source="user"))

    start = threading.Barrier(6)
    errors: list = []

    def add_worker(i):
        try:
            start.wait()
            MemoryStore("owner", "chat", root=tmp_path).add(
                MemoryRecord(text=f"added {i}", source="user"))
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    def update_worker():
        try:
            start.wait()
            MemoryStore("owner", "chat", root=tmp_path).update(
                to_update.id, text="updated text")
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    def delete_worker():
        try:
            start.wait()
            MemoryStore("owner", "chat", root=tmp_path).delete(to_delete.id)
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    threads = (
        [threading.Thread(target=add_worker, args=(i,)) for i in range(4)]
        + [threading.Thread(target=update_worker), threading.Thread(target=delete_worker)]
    )
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    final = MemoryStore("owner", "chat", root=tmp_path)
    # 2 seeded + 4 added - 1 deleted = 5
    assert len(final) == 5, f"data loss: expected 5 records, got {len(final)}"
    updated = final.get(to_update.id)
    assert updated is not None and updated.text == "updated text"
    assert final.get(to_delete.id) is None


def test_atomic_write_unique_tmp_path_survives_concurrent_saves(tmp_path):
    """Two threads saving the SAME namespace concurrently must not collide on
    _atomic_write's temp file: with both using ``<file>.tmp`` verbatim, one
    thread's ``tmp.replace()`` races the other's ``tmp.write_text()`` and raises
    PermissionError on Windows."""
    s = MemoryStore("owner", "chat", root=tmp_path)
    s.add(MemoryRecord(text="seed", source="user"))   # warm the namespace dir
    s.delete(s.all()[0].id)
    start = threading.Barrier(2)
    errors: list = []

    def saver(text):
        try:
            start.wait()
            MemoryStore("owner", "chat", root=tmp_path).add(
                MemoryRecord(text=text, source="user"))
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=saver, args=(f"race {i}",)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert len(MemoryStore("owner", "chat", root=tmp_path)) == 2


def test_concurrent_consolidation_and_add_no_data_loss(tmp_path, monkeypatch):
    """run_consolidation() snapshots store.all() under a brief lock, runs the
    SLOW per-candidate _decide() LLM step for each near-but-not-exactly matching
    candidate with NO lock held, then reloads under the lock and merges the
    decided deltas onto that fresh state before replace(). An add() that commits
    inside the lock-free decide window lands between the snapshot and the
    replace() and must survive the merge, not be discarded by a stale-snapshot
    overwrite.

    The delay sits inside _decide() (the "EXISTING:" marker unique to
    _DECIDE_PROMPT), after store.all() has been read: an add() committed before
    the snapshot is read is covered by the reload alone, so the window under
    test is the one after the snapshot. The seeded record's text is a difflib
    near-duplicate of the extracted candidate (ratio over MATCH_THRESHOLD, not
    the same words), so _nearest() routes it to _decide() instead of a
    deterministic ADD/NO_OP shortcut that would skip the LLM call.

    The add thread is joined and its record checked on disk BEFORE the decide
    gate is released, so the add is committed inside the window on every run.
    _decide_changeset holds no lock, so that join cannot deadlock."""
    monkeypatch.setenv("LOCALM_MODE", "log")
    from localm.memory import run_consolidation
    store = MemoryStore("owner", "chat", root=tmp_path)
    store.add(MemoryRecord(text="User prefers dark mode in the editor",
                           source="synth"))

    decide_started = threading.Event()
    release = threading.Event()
    add_join_timeout = 5
    decide_gate_timeout = 2 * add_join_timeout

    def slow_complete(prompt: str) -> str:
        if "EXISTING:" in prompt:                 # _decide(), not extract()
            decide_started.set()
            release.wait(timeout=decide_gate_timeout)
            return json.dumps({"decision": "ADD", "confidence": 0.9})
        return json.dumps({"facts": [
            {"fact": "User prefers dark mode in the terminal", "confidence": 0.9}]})

    errors: list = []

    def consolidate_worker():
        try:
            run_consolidation(store, "User: I like dark mode in the terminal too",
                              slow_complete)
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    t1 = threading.Thread(target=consolidate_worker)
    t1.start()
    assert decide_started.wait(timeout=5), "consolidation's _decide() never started"

    concurrent = {}

    def add_worker():
        try:
            concurrent["rec"] = MemoryStore("owner", "chat", root=tmp_path).add(
                MemoryRecord(text="concurrent user fact", source="user"))
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    t2 = threading.Thread(target=add_worker)
    t2.start()
    t2.join(timeout=add_join_timeout)
    assert not t2.is_alive(), (
        "the concurrent add() did not complete inside the decide window")
    assert not errors, errors
    on_disk = {r.id for r in MemoryStore("owner", "chat", root=tmp_path).all()}
    assert concurrent["rec"].id in on_disk, (
        "the concurrent add() was not committed before the decide gate was released")
    release.set()
    t1.join(timeout=5)
    assert not t1.is_alive(), "consolidation did not finish after its decide gate opened"

    assert not errors, errors
    final_ids = {r.id for r in MemoryStore("owner", "chat", root=tmp_path).all()}
    assert concurrent["rec"].id in final_ids, (
        "data loss: the concurrent add() was silently discarded by "
        "consolidation's replace()")


def test_reinforce_recall_does_not_resurrect_concurrent_delete(tmp_path):
    """recall(reinforce=True) is called on every chat turn. Saving this
    instance's whole self._records unlocked would let a concurrent delete()
    landing in that window be silently reverted, resurrecting the deleted
    record."""
    store = MemoryStore("owner", "chat", root=tmp_path)
    rec = store.add(MemoryRecord(text="a fact about the user's editor preference",
                                 source="user", importance=0.8))

    start = threading.Barrier(2)
    errors: list = []

    def recall_worker():
        try:
            start.wait()
            MemoryStore("owner", "chat", root=tmp_path).recall(
                "editor preference", reinforce=True)
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    def delete_worker():
        try:
            start.wait()
            MemoryStore("owner", "chat", root=tmp_path).delete(rec.id)
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=recall_worker),
               threading.Thread(target=delete_worker)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    final = MemoryStore("owner", "chat", root=tmp_path)
    # Whichever ran first, the lock serialises them, so the delete must always
    # hold in the end - recall's reinforce-save must never resurrect it.
    assert final.get(rec.id) is None, (
        "reinforce's save silently resurrected a concurrently-deleted record")


def test_concurrent_restore_forgotten_no_duplicate(tmp_path):
    """restore_forgotten's read-matches-then-write-once sequence must not let
    two concurrent restores of the SAME archived id both succeed - exactly one
    may actually apply the snapshot; the loser finds nothing left to restore
    (the archive entry was already consumed, or by the time it acquires the lock
    a live record with that id already exists)."""
    seed = MemoryStore("owner", "chat", root=tmp_path)
    for i in range(20):
        seed.add(MemoryRecord(text=f"user fact {i}", source="user", importance=0.8,
                              last_used=1_700_000_000.0 - i * 86400.0), save=False)
    seed._save()
    seed.prune(now=1_700_000_000.0, n_max=19)
    forgotten_id = seed.forgotten()[0]["id"]

    start = threading.Barrier(2)
    errors: list = []
    results: list = []
    lock = threading.Lock()

    def restorer():
        try:
            start.wait()
            r = MemoryStore("owner", "chat", root=tmp_path).restore_forgotten(forgotten_id)
            with lock:
                results.append(r)
        except Exception as e:                    # pragma: no cover
            errors.append(e)

    threads = [threading.Thread(target=restorer) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    succeeded = [r for r in results if r is not None]
    assert len(succeeded) == 1, (
        f"expected exactly one concurrent restore to succeed, got {len(succeeded)}")
    final = MemoryStore("owner", "chat", root=tmp_path)
    assert len([r for r in final.all() if r.id == forgotten_id]) == 1, (
        "concurrent restores produced a duplicate live record")
    assert final.forgotten() == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
