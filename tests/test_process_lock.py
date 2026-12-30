# SPDX-License-Identifier: AGPL-3.0-or-later
"""The lock between processes that stands for a lock folder of localm up to 0.3.7: one holder at a
time, freed by the system when its holder ends, and the old folder counts only while a running
localm process of this install owns it."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from localm import storekit

_REPO = str(Path(__file__).resolve().parents[1])
_HOLDER = ("import sys\n"
           "from pathlib import Path\n"
           "from localm import storekit\n"
           "lock = storekit.take_process_lock(Path(sys.argv[1]), lambda f: None)\n"
           "print('held' if lock else 'busy', flush=True)\n"
           "sys.stdin.readline()\n")


def _take(folder, owner=None):
    return storekit.take_process_lock(folder, lambda _f: owner)


def _holder(folder):
    env = dict(os.environ, PYTHONPATH=_REPO)
    child = subprocess.Popen([sys.executable, "-c", _HOLDER, str(folder)], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
    assert child.stdout.readline().strip() == "held"
    return child


def test_one_holder_at_a_time_and_no_folder_is_made(tmp_path):
    folder = tmp_path / "data" / "thing.update.lock"
    lock = _take(folder)
    assert lock is not None and _take(folder) is None
    assert not folder.exists()
    assert (folder.parent / "thing.update.flock").is_file()
    lock.release()
    again = _take(folder)
    assert again is not None
    again.release()


def test_another_process_excludes_and_a_killed_one_frees_at_once(tmp_path):
    folder = tmp_path / "thing.lock"
    child = _holder(folder)
    try:
        assert _take(folder) is None
        child.kill()
        child.wait(timeout=30)
        lock = _take(folder)
        assert lock is not None
        lock.release()
    finally:
        if child.poll() is None:
            child.kill()


@pytest.mark.parametrize("owner, running, held", [
    (424242, [424242], True),
    (424242, [7], False),
    (None, [424242], False),
    ("its own", "its own", False),
])
def test_an_old_lock_folder(tmp_path, monkeypatch, owner, running, held):
    from localm import procs
    if owner == "its own":
        owner, running = os.getpid(), [os.getpid()]
    monkeypatch.setattr(procs, "list", lambda *a, **k: [SimpleNamespace(pid=pid) for pid in running])
    folder = tmp_path / "thing.lock"
    folder.mkdir()
    (folder / "owner.json").write_text("{}", encoding="utf-8")

    lock = _take(folder, owner)

    assert (lock is None) is held
    assert folder.is_dir() is held
    if lock is not None:
        lock.release()
    else:
        free = _take(tmp_path / "thing.lock", None)
        assert free is not None, "a refusal left the file lock taken"
        free.release()


@pytest.mark.parametrize("listing", ["nothing", "an error"])
def test_without_a_list_of_processes_a_live_owner_counts(tmp_path, monkeypatch, listing):
    from localm import procs

    def listed(*_a, **_k):
        if listing == "an error":
            raise OSError("no record")
        return []

    monkeypatch.setattr(procs, "list", listed)
    folder = tmp_path / "thing.lock"
    folder.mkdir()
    other = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.readline()"], stdin=subprocess.PIPE)
    try:
        assert _take(folder, other.pid) is None
    finally:
        other.communicate(b"\n", timeout=30)
    lock = _take(folder, other.pid)
    assert lock is not None and not folder.exists()
    lock.release()
