# SPDX-License-Identifier: AGPL-3.0-or-later
"""A lesson of the coder leaves the log only once its copy is in the file of dropped
lessons, and nothing that cannot be read is thrown away."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from localm import jsonl
from localm.plugins.coder import episodes as ep_mod
from localm.plugins.coder.episodes import (NOT_WRITTEN, Episode, EpisodeStore,
                                           consolidate)

MERGED = '{"summary": "m", "what_worked": "", "what_failed": "", "lesson": "both"}'


@pytest.fixture
def store(tmp_path):
    return EpisodeStore(tmp_path / "project", root=tmp_path / "eps")


def _ep(text, **kw):
    return Episode(task=f"job {text}", lesson=text, **kw)


def _lessons(store):
    return [e.lesson for e in store.all()]


def _block(store):
    """Every write of the file of dropped lessons fails: a folder is in its place."""
    store.archive_path.mkdir(parents=True)


@pytest.fixture
def no_rewrite(monkeypatch, store):
    """The log can be added to but not replaced, as while another program has it open."""
    real = ep_mod.write_lines

    def refused(path, lines):
        if path == store.path:
            raise PermissionError(13, "Access is denied")
        real(path, lines)

    return lambda: monkeypatch.setattr(ep_mod, "write_lines", refused)


def test_a_full_log_keeps_every_lesson_until_a_copy_can_be_written(store, monkeypatch):
    monkeypatch.setattr(ep_mod, "_MAX_EPISODES", 2)
    now = time.time()
    store.add(_ep("one", ts=now - 3))
    store.add(_ep("two", ts=now - 2))
    _block(store)
    store.add(_ep("three", ts=now - 1))
    assert _lessons(store) == ["one", "two", "three"]
    assert store.last_archive_ok is False and store.last_evicted == []

    store.archive_path.rmdir()
    store.add(_ep("four", ts=now))
    assert _lessons(store) == ["three", "four"] and store.last_archive_ok is True
    assert [r["lesson"] for r in store.forgotten()] == ["one", "two"]


def test_the_same_lesson_again_keeps_the_first_without_a_copy(store):
    store.add(_ep("one"))
    _block(store)
    store.add(_ep("one"))
    assert _lessons(store) == ["one", "one"] and store.last_merged == []
    assert store.last_archive_ok is False


def test_forget_keeps_the_lesson_without_a_copy(store):
    ep = store.add(_ep("one"))
    _block(store)
    with pytest.raises(OSError):
        store.forget(ep.id)
    assert _lessons(store) == ["one"] and store.forget("unknown") is False


def test_a_lesson_is_not_listed_as_dropped_while_it_is_still_in_the_log(
        store, no_rewrite, monkeypatch):
    ep = store.add(_ep("one"))
    with monkeypatch.context():
        no_rewrite()
        with pytest.raises(OSError):
            store.forget(ep.id)
    assert _lessons(store) == ["one"] and store.forgotten() == []
    monkeypatch.undo()
    assert store.forget(ep.id) is True
    assert _lessons(store) == [] and [r["lesson"] for r in store.forgotten()] == ["one"]


def test_a_new_lesson_is_saved_while_the_log_cannot_be_replaced(store, no_rewrite,
                                                                monkeypatch):
    monkeypatch.setattr(ep_mod, "_MAX_EPISODES", 1)
    store.add(_ep("one"))
    no_rewrite()
    store.add(_ep("two"))
    assert _lessons(store) == ["one", "two"] and store.forgotten() == []
    assert store.last_archive_ok is False and store.last_evicted == []


def test_a_merge_changes_nothing_without_a_copy(store):
    store.add(_ep("retry with exponential backoff"))
    store.add(_ep("retry using exponential backoff"))
    before = store.path.read_bytes()
    _block(store)
    with pytest.raises(OSError):
        consolidate(store, complete=lambda p: MERGED)
    assert store.path.read_bytes() == before


def test_a_merged_lesson_never_takes_the_id_of_an_original(store):
    """Also when the model gives the newest one back word for word."""
    a = store.add(_ep("retry with exponential backoff", ts=1000.0))
    b = store.add(_ep("retry using exponential backoff", ts=2000.0))
    consolidate(store, complete=lambda p: json.dumps({"lesson": b.lesson}))
    merged = store.all()[0]
    assert merged.id not in (a.id, b.id)
    assert {r["id"] for r in store.forgotten()} == {a.id, b.id}
    store.restore(b.id)
    assert {e.id for e in store.all()} == {merged.id, b.id}


def test_a_merge_leaves_a_group_alone_that_lost_a_lesson_meanwhile(store):
    ep = store.add(_ep("retry with exponential backoff"))
    store.add(_ep("retry using exponential backoff"))

    def complete(_prompt):
        store.forget(ep.id)
        return MERGED

    rep = consolidate(store, complete=complete)
    assert rep["merged"] == 0 and rep["skipped"] == 1
    assert _lessons(store) == ["retry using exponential backoff"]


def test_the_terminal_says_that_nothing_was_changed(store, tmp_path, monkeypatch, capsys):
    from localm.plugins.coder.cli import _main
    ep = store.add(_ep("one"))
    _block(store)
    monkeypatch.setattr(ep_mod, "EpisodeStore", lambda cwd: store)
    with pytest.raises(SystemExit) as end:
        _main._handle_episode_flags(tmp_path, False, False, forget_episode_id=ep.id)
    err = capsys.readouterr().err
    assert end.value.code == 3 and NOT_WRITTEN in err
    assert str(store.path.parent) in err


@pytest.mark.parametrize("damaged", [b'{"task": "bad \xff byte", "lesson": "x"}',
                                     b'{"task": "cut in ha', b'{"lesson": "no task"}',
                                     b"not json at all", b"[1, 2]"])
@pytest.mark.parametrize("which", ["path", "archive_path"])
def test_a_line_that_cannot_be_read_costs_nothing(store, which, damaged):
    dropped = store.add(_ep("dropped"))
    store.add(_ep("one"))
    other = store.add(_ep("two"))
    store.forget(dropped.id)
    file = getattr(store, which)
    file.write_bytes(damaged + b"\n" + file.read_bytes())

    assert _lessons(store) == ["one", "two"]
    if damaged != b'{"lesson": "no task"}':
        assert [r["lesson"] for r in store.forgotten()] == ["dropped"]
    store.add(_ep("three"))
    store.forget(other.id)
    store.restore(dropped.id)
    assert _lessons(store) == ["one", "three", "dropped"]
    assert file.read_bytes().replace(b"\r", b"").split(b"\n").count(damaged) == 1


def test_fields_of_a_newer_version_survive_every_step(store):
    store.path.parent.mkdir(parents=True)
    store.path.write_text(json.dumps({"id": "n1", "task": "t", "lesson": "L", "ts": 5.0,
                                      "rating": 4}) + "\n", encoding="utf-8")
    store.add(_ep("two"))
    store.forget("n1")
    assert store.forgotten()[0]["rating"] == 4
    store.restore("n1")
    assert json.loads(jsonl.read_lines(store.path)[-1])["rating"] == 4


def test_a_lesson_with_half_an_emoji_can_be_saved_and_shown(store):
    ep = store.add(_ep("half \ud83d here, whole \ud83d\ude00"))
    assert ep.lesson == "half \ufffd here, whole \U0001f600"
    assert _lessons(store) == [ep.lesson]
    store.path.write_text(json.dumps({"task": "older", "lesson": "x \ud83d"}) + "\n",
                          encoding="utf-8")
    assert _lessons(store) == ["x \ufffd"]
    store.forget(store.all()[0].id)
    json.dumps(store.forgotten(), ensure_ascii=False).encode("utf-8")


# ------------------------------------------------- the end of the file


def test_a_torn_last_line_does_not_run_into_the_next_lesson(store):
    store.add(_ep("one"))
    torn = b'{"task": "job torn", "les'
    with open(store.path, "ab") as fh:
        fh.write(torn)
    store.add(_ep("two"))
    store.add(_ep("three"))
    assert _lessons(store) == ["one", "two", "three"]
    assert torn in store.path.read_bytes().split(b"\n")


def test_a_lesson_whose_line_feed_is_missing_is_still_read(store):
    store.add(_ep("one"))
    store.path.write_bytes(store.path.read_bytes().rstrip(b"\r\n"))
    store.add(_ep("two"))
    assert _lessons(store) == ["one", "two"]


def test_an_append_that_fails_part_way_is_taken_back(tmp_path, monkeypatch):
    import builtins
    file = tmp_path / "a.jsonl"
    file.write_bytes(b"one\n")
    real = open

    class _Full:
        def __init__(self, fh):
            self.fh = fh

        def __getattr__(self, name):
            return getattr(self.fh, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

        def write(self, data):
            if len(data) < 6:
                raise OSError(28, "No space left on device")
            return self.fh.write(data[:4])

    monkeypatch.setattr(builtins, "open", lambda *a, **kw: _Full(real(*a, **kw)))
    with pytest.raises(OSError, match="No space"):
        jsonl.append_lines(file, ["two two two"])
    assert file.read_bytes() == b"one\n"


def test_append_and_write_keep_undecodable_bytes(tmp_path):
    file = tmp_path / "a.jsonl"
    jsonl.append_lines(file, ["one"])
    with open(file, "ab") as fh:
        fh.write(b"\xff\xfe\n")
    jsonl.append_lines(file, ["two"])
    lines = jsonl.read_lines(file)
    jsonl.write_lines(file, lines[1:])
    assert file.read_bytes().replace(b"\r", b"") == b"\xff\xfe\ntwo\n"
    assert jsonl.read_lines(tmp_path / "missing.jsonl") == []


# ------------------------------------------------- two programs

_OTHER = """
import sys, time
from pathlib import Path
from localm.plugins.coder import episodes as E
from localm import jsonl
what, project, root = sys.argv[1:4]
s = E.EpisodeStore(Path(project), root=Path(root))
real = E.write_lines
def slow(path, lines):
    if path == s.path:
        print("REWRITING", flush=True)
        time.sleep(1.5)
    real(path, lines)
E.write_lines = slow
if what == "merge":
    E.consolidate(s, complete=lambda p: '{"lesson": "both"}')
elif what == "restore":
    E._MAX_EPISODES = 2
    s.restore(s.forgotten()[0]["id"])
else:
    s.forget(s.all()[0].id)
"""


@pytest.mark.parametrize("what, left", [
    ("merge", {"both", "added meanwhile"}),
    ("restore", {"retry using exponential backoff", "dropped", "added meanwhile"}),
    ("forget", {"retry using exponential backoff", "added meanwhile"}),
])
def test_a_lesson_added_while_another_program_rewrites_the_file_stays(
        store, tmp_path, what, left):
    if what == "restore":
        store.forget(store.add(_ep("dropped")).id)
    now = time.time()
    store.add(_ep("retry with exponential backoff", ts=now - 90 * 86400))
    store.add(_ep("retry using exponential backoff", ts=now))
    env = dict(os.environ, PYTHONPATH=str(Path(jsonl.__file__).parents[1]))
    other = subprocess.Popen(
        [sys.executable, "-c", _OTHER, what, str(store.cwd), str(store.path.parent)],
        stdout=subprocess.PIPE, text=True, env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        assert other.stdout.readline().strip() == "REWRITING"
        store.add(_ep("added meanwhile"))
        assert other.wait(timeout=30) == 0
    finally:
        other.kill()
        other.stdout.close()
    assert set(_lessons(store)) == left


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace an open file")
def test_a_reader_of_the_dropped_lessons_stops_nothing(store):
    ep = store.add(_ep("one"))
    store.forget(store.add(_ep("zero")).id)
    with open(store.archive_path, "rb"):
        assert store.forget(ep.id) is True
    assert [r["lesson"] for r in store.forgotten()] == ["zero", "one"]
