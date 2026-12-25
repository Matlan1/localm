# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a Knowledge collection holds that is no longer on this computer: found without taking a
folder that does not answer for a deleted one, and removed exactly as listed."""
import errno
import os
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from localm.rag import store
from localm.rag.store import Collection
from tests.test_rag_confinement import rag_route_app  # noqa: F401

NAMES = [f"note{i}.txt" for i in range(1, 7)]


@pytest.fixture
def kb(rag_route_app):  # noqa: F811
    """A collection of two folders with six files each, and the client of its routes."""
    app, home = rag_route_app
    folders = [home / "boats", home / "rivers"]
    for folder in folders:
        folder.mkdir()
        for name in NAMES:
            (folder / name).write_text(f"{folder.name} {name}", encoding="utf-8")
    Collection("kb").add_paths(folders)
    with TestClient(app) as client:
        yield client, *folders


def _docs():
    return {os.path.basename(d) for d in Collection("kb")._meta["docs"] if "boats" in d}


def _look(client):
    answer = client.get("/api/rag/collections/kb/gone")
    assert answer.status_code == 200, answer.text
    return answer.json()


def _remove(client, **what):
    answer = client.post("/api/rag/collections/kb/remove-gone", json=what)
    assert answer.status_code == 200, answer.text
    return answer.json()


def test_nothing_is_gone_when_everything_is_there(kb):
    assert _look(kb[0]) == {"folders": [], "docs": [], "unsure": []}


def test_missing_documents_are_removed_all_at_once_and_no_other(kb):
    client, boats, _rivers = kb
    for name in NAMES[:4]:
        (boats / name).unlink()
    Collection("kb").resync()
    gone = _look(client)
    assert gone["folders"] == [] and [os.path.basename(d) for d in gone["docs"]] == NAMES[:4]
    (boats / NAMES[0]).write_text("back again", encoding="utf-8")
    there = str(boats / NAMES[5])
    answer = _remove(client, docs=[*gone["docs"], there, str(boats / "never indexed.txt")])
    assert answer["removed"] == 3 and sorted(map(os.path.basename, answer["kept"])) == [NAMES[0], NAMES[5]]
    assert _docs() == {NAMES[0], NAMES[4], NAMES[5]}
    left = Collection("kb")
    assert len(left._chunks) == 9 and (boats / NAMES[0]).is_file()


def test_a_deleted_folder_goes_with_its_documents_and_the_sync_works_again(kb):
    client, boats, rivers = kb
    shutil.rmtree(boats)
    gone = _look(client)
    assert [os.path.basename(f["folder"]) for f in gone["folders"]] == ["boats"] and len(gone["folders"][0]["docs"]) == 6
    assert gone["docs"] == [] and _docs() == set(NAMES)
    folder = gone["folders"][0]
    assert _remove(client, docs=folder["docs"], folders=[folder["folder"], str(rivers)]) == {"removed": 6, "kept": []}
    left = Collection("kb")
    assert _docs() == set() and [os.path.basename(r) for r in left.roots()] == ["rivers"]
    assert left.resync()["unavailable_roots"] == []


def _refused(code, winerror):
    def stat(path, *args, **kwargs):
        if os.path.basename(str(path)) in ("boats", *NAMES) and "boats" in str(path):
            raise OSError(code, "no", str(path), winerror) if os.name == "nt" else OSError(code, "no", str(path))
        return REAL(path, *args, **kwargs)
    REAL = os.stat
    return stat


@pytest.mark.parametrize("code, winerror", [(errno.EACCES, 5), (errno.EIO, 1117), (errno.EHOSTDOWN if hasattr(errno, "EHOSTDOWN") else errno.EIO, 53),
                                            (errno.EINVAL, 67), (errno.EIO, 21)])
def test_a_folder_that_cannot_be_looked_at_is_not_gone(kb, monkeypatch, code, winerror):
    client, boats, _rivers = kb
    monkeypatch.setattr(store.os, "stat", _refused(code, winerror))
    gone = _look(client)
    assert gone["folders"] == [] and gone["docs"] == [] and [os.path.basename(f) for f in gone["unsure"]] == ["boats"]
    answer = _remove(client, docs=[str(boats / n) for n in NAMES], folders=[str(boats)])
    monkeypatch.undo()
    assert answer["removed"] == 0 and len(answer["kept"]) == 6


def test_a_folder_that_answers_slowly_is_not_gone_and_holds_nothing(kb, monkeypatch):
    client, boats, rivers = kb
    from localm.plugins.builtin.rag import plug
    monkeypatch.setattr(plug, "_FOLDER_LOOK_S", 0.5)
    real = Collection.folder_is_gone

    def slow(self, folder):
        if os.path.basename(folder) == "boats":
            time.sleep(4)
            return True
        return real(self, folder)

    monkeypatch.setattr(Collection, "folder_is_gone", slow)
    shutil.rmtree(rivers)
    began = time.monotonic()
    gone = _look(client)
    assert time.monotonic() - began < 3.5
    assert [os.path.basename(f) for f in gone["unsure"]] == ["boats"]
    assert [os.path.basename(f["folder"]) for f in gone["folders"]] == ["rivers"]


def test_an_empty_mount_point_is_not_gone(kb, monkeypatch):
    client, boats, _rivers = kb
    shutil.rmtree(boats)
    boats.mkdir()
    monkeypatch.setattr(os.path, "ismount", lambda p: os.path.basename(str(p)) == "boats")
    gone = _look(client)
    assert [os.path.basename(f) for f in gone["unsure"]] == ["boats"] and gone["folders"] == [] and gone["docs"] == []

