# SPDX-License-Identifier: AGPL-3.0-or-later
"""``LeakedWriterWatch`` names a thread that was running before the test started
and creates a folder in the test's tmp_path, and ignores every other writer."""

from __future__ import annotations

import threading

from tests._leaked_writer_guard import LeakedWriterWatch


def _run_in_thread(fn, *, name):
    t = threading.Thread(target=fn, name=name, daemon=True)
    t.start()
    return t


def test_a_thread_started_before_the_watch_that_makes_a_folder_is_named(tmp_path):
    go = threading.Event()
    done = threading.Event()

    def leaked():
        go.wait(10)
        (tmp_path / ".localm").mkdir(parents=True, exist_ok=True)
        (tmp_path / ".localm" / "models").mkdir(exist_ok=True)
        done.set()

    t = _run_in_thread(leaked, name="leaked-writer")
    with LeakedWriterWatch(tmp_path) as watch:
        go.set()
        assert done.wait(10)
    t.join(10)
    assert {h.thread for h in watch.hits} == {"leaked-writer"}
    assert any(h.path.endswith("models") for h in watch.hits)
    assert "leaked" in watch.hits[0].stack
    assert "leaked-writer" in watch.report()


def test_a_thread_started_inside_the_watch_is_not_a_leak(tmp_path):
    with LeakedWriterWatch(tmp_path) as watch:
        _run_in_thread(lambda: (tmp_path / "fresh").mkdir(), name="fresh").join(10)
    assert watch.hits == []
    assert (tmp_path / "fresh").is_dir()


def test_the_test_thread_itself_and_other_roots_are_not_a_leak(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    go = threading.Event()
    done = threading.Event()

    def leaked_elsewhere():
        go.wait(10)
        (outside / "x").mkdir()
        done.set()

    t = _run_in_thread(leaked_elsewhere, name="elsewhere")
    with LeakedWriterWatch(root) as watch:
        (root / "mine").mkdir()
        go.set()
        assert done.wait(10)
    t.join(10)
    assert watch.hits == []


def test_the_watch_restores_os_mkdir(tmp_path):
    import os
    before = os.mkdir
    with LeakedWriterWatch(tmp_path):
        assert os.mkdir is not before
    assert os.mkdir is before
