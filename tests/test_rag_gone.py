# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a Knowledge collection holds that is no longer on this computer: found without taking a
folder that does not answer for a deleted one, and removed exactly as listed."""
import errno
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from localm.rag import store
from localm.rag.store import Collection
from tests.test_jobs_rag_kind import _rag_job
from tests.test_rag_confinement import _scoped_rag_app, rag_route_app  # noqa: F401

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
    assert _look(kb[0]) == {"folders": [], "docs": [], "drives": [], "unsure": [], "empty": []}


def test_missing_documents_are_removed_all_at_once_and_no_other(kb):
    client, boats, _rivers = kb
    for name in NAMES[:4]:
        (boats / name).unlink()
    Collection("kb").resync()
    gone = _look(client)
    assert gone["folders"] == gone["drives"] == [] and [os.path.basename(d) for d in gone["docs"]] == NAMES[:4]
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
    assert _remove(client, docs=folder["docs"], folders=[folder["folder"], str(rivers)]) == {"removed": 6, "kept": [str(rivers)]}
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
    with monkeypatch.context() as system:
        system.setattr(store.os, "stat", _refused(code, winerror))
        gone = _look(client)
        answer = _remove(client, docs=[str(boats / n) for n in NAMES], folders=[str(boats)])
    assert gone["folders"] == [] and gone["docs"] == [] and [os.path.basename(f) for f in gone["unsure"]] == ["boats"]
    assert answer["removed"] == 0 and len(answer["kept"]) == 7 and len(_docs()) == 6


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


def _empty(folder):
    for name in NAMES:
        (folder / name).unlink()


def test_an_empty_folder_is_named_as_empty_and_nothing_is_marked(kb):
    client, boats, _rivers = kb
    _empty(boats)
    before = _look(client)
    result = Collection("kb").resync()
    assert result["missing"] == [] and [r["root"] for r in result["unavailable_roots"]] == [str(boats)]
    assert _look(client) == before
    assert before == {"folders": [], "docs": [], "drives": [], "unsure": [], "empty": [
        {"folder": str(boats), "docs": [str(boats / n) for n in NAMES], "folders": []}]}
    assert _remove(client, docs=before["empty"][0]["docs"], folders=before["empty"][0]["folders"]) == {"removed": 6, "kept": []}
    assert _docs() == set() and str(boats) in Collection("kb").roots()
    assert Collection("kb").resync()["unavailable_roots"] == []


def test_a_folder_and_files_inside_an_emptied_one_are_named_with_it(kb):
    client, boats, rivers = kb
    for parent in ("drive", "part"):
        (rivers / parent / "deep").mkdir(parents=True)
        (rivers / parent / "deep" / "x.txt").write_text(parent, encoding="utf-8")
    Collection("kb").add_paths([rivers, rivers / "drive" / "deep"])
    for parent in ("drive", "part"):
        shutil.rmtree(rivers / parent / "deep")
    Collection("kb").resync()
    gone = _look(client)
    assert gone["folders"] == gone["docs"] == gone["unsure"] == []
    assert {e["folder"]: (e["docs"], e["folders"]) for e in gone["empty"]} == {
        str(rivers / parent): ([str(rivers / parent / "deep" / "x.txt")], [str(rivers / "drive" / "deep")] if parent == "drive" else [])
        for parent in ("drive", "part")}


def test_a_folder_that_could_not_be_looked_into_is_not_empty(kb, monkeypatch):
    client, boats, _rivers = kb
    real = Path.iterdir

    def refused(self):
        if self.name == "boats":
            raise PermissionError(errno.EACCES, "no", str(self))
        return real(self)

    monkeypatch.setattr(Path, "iterdir", refused)
    gone = _look(client)
    assert gone["empty"] == gone["folders"] == gone["docs"] == [] and gone["unsure"] == [str(boats)]


@pytest.mark.skipif(sys.platform != "linux" or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted",
                    reason="mounts a file system, which only the machines at GitHub are for")
@pytest.mark.parametrize("inside", ["", "docs"])
def test_a_drive_taken_away_marks_nothing_and_comes_back_whole(kb, tmp_path, inside):
    client, _boats, _rivers = kb
    drive, image = tmp_path / "usb", tmp_path / "usb.img"
    drive.mkdir()

    def run(*command):
        subprocess.run(["sudo", "-n", *command], check=True, capture_output=True, timeout=60)

    with open(image, "wb") as f:
        f.truncate(16 * 1024 * 1024)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-O", "^has_journal", str(image)], check=True, capture_output=True, timeout=60)
    run("mount", "-o", "loop", str(image), str(drive))
    try:
        run("rm", "-rf", str(drive / "lost+found"))
        run("chown", str(os.getuid()), str(drive))
        folder = drive / inside
        folder.mkdir(exist_ok=True)
        (folder / "far.txt").write_text("the lighthouse on the drive", encoding="utf-8")
        Collection("kb").add_paths([folder])
        assert os.path.ismount(drive) and _look(client)["empty"] == []
        run("umount", str(drive))
        assert drive.is_dir() and not os.path.ismount(drive) and not any(drive.iterdir())
        result = Collection("kb").resync()
        assert result["missing"] == [] and [r["root"] for r in result["unavailable_roots"]] == [str(folder)]
        gone = _look(client)
        assert gone["folders"] == gone["docs"] == [] and gone["empty"] == [
            {"folder": str(drive), "docs": [str(folder / "far.txt")], "folders": [str(folder)] if inside else []}]
        run("mount", "-o", "loop", str(image), str(drive))
        assert Collection("kb").resync()["unavailable_roots"] == [] and _look(client)["empty"] == []
        assert "lighthouse" in Collection("kb").query("lighthouse")[0]["text"]
    finally:
        subprocess.run(["sudo", "-n", "umount", str(drive)], capture_output=True, timeout=60)


def test_a_drive_that_is_not_there_is_named_for_its_folders_and_files(kb, monkeypatch):
    client, boats, rivers = kb
    (rivers / NAMES[0]).unlink()
    Collection("kb").resync()
    shutil.rmtree(boats)
    drive, real = Path(boats).anchor, store.is_gone
    monkeypatch.setattr(store, "is_gone", lambda path: True if path == drive else real(path))
    gone = _look(client)
    assert gone["drives"] == [drive] and len(gone["folders"]) == len(gone["docs"]) == 1
    assert all(p.startswith(drive) for p in [gone["folders"][0]["folder"], *gone["docs"]])


@pytest.mark.skipif(os.name != "nt", reason="only Windows has drive letters")
def test_a_letter_without_a_drive_is_gone():
    free = next((f"{c}:\\" for c in "QXYZWVUTSRPONMLKJIHG" if c not in {d[0] for d in os.listdrives()}), None)
    if free is None:
        pytest.skip("every letter has a drive")
    assert store.is_gone(free) is True and store.is_gone(free + "docs") is True


def test_a_file_that_comes_back_while_a_sync_runs_keeps_its_text(kb):
    client, boats, _rivers = kb
    names = [str(boats / n) for n in NAMES[:2]]
    for name in names:
        os.unlink(name)
    lock, answer = store._collection_lock("kb"), {}
    with lock:
        press = threading.Thread(target=lambda: answer.update(_remove(client, docs=names)))
        press.start()
        time.sleep(0.7)
        Path(names[0]).write_text("back again", encoding="utf-8")
    press.join(30)
    assert answer == {"removed": 1, "kept": names[:1]} and NAMES[0] in _docs() and NAMES[1] not in _docs()


def test_a_removal_says_that_another_run_holds_the_collection(kb, monkeypatch):
    client, boats, _rivers = kb
    monkeypatch.setattr(store, "_GONE_WAIT_S", 0.2)
    shutil.rmtree(boats)
    held, done = threading.Event(), threading.Event()

    def sync():
        with store._collection_lock("kb"):
            held.set()
            done.wait(30)

    run = threading.Thread(target=sync)
    run.start()
    held.wait(30)
    answer = client.post("/api/rag/collections/kb/remove-gone", json={"folders": [str(boats)]})
    done.set()
    run.join(30)
    assert answer.status_code == 409 and len(_docs()) == 6


def test_a_deleted_collection_does_not_come_back(kb):
    _client, boats, _rivers = kb
    opened = Collection("kb")
    docs = [d for d in opened._meta["docs"] if "boats" in d]
    shutil.rmtree(boats)
    store.delete_collection("kb")
    assert opened.remove_gone(docs, [str(boats)]) == {"removed": 0, "kept": []}
    assert not opened.exists() and not opened.dir.exists()


def test_an_uploaded_text_is_never_removed_as_gone(kb):
    Collection("kb").add_uploads([{"filename": "mine.txt", "data": b"only here"}])
    key = next(d for d in Collection("kb")._meta["docs"] if d.startswith("upload:"))
    assert Collection("kb").remove_gone([key], []) == {"removed": 0, "kept": [key]}
    assert key in Collection("kb")._meta["docs"]


def test_a_folder_that_is_back_stays_and_is_named(kb):
    client, boats, _rivers = kb
    assert _remove(client, folders=[str(boats)]) == {"removed": 0, "kept": [str(boats)]}
    assert len(Collection("kb").roots()) == 2


def test_what_was_not_looked_at_in_time_stays(kb, monkeypatch):
    client, boats, _rivers = kb
    monkeypatch.setattr(store, "_GONE_LOOK_S", -1)
    docs = [str(boats / n) for n in NAMES]
    shutil.rmtree(boats)
    assert _remove(client, docs=docs, folders=[str(boats)]) == {"removed": 0, "kept": [*docs, str(boats)]}
    assert len(_docs()) == 6 and len(Collection("kb").roots()) == 2


def test_one_slow_file_hides_no_other_and_its_folder_is_named(kb, monkeypatch):
    client, boats, rivers = kb
    from localm.plugins.builtin.rag import plug
    monkeypatch.setattr(plug, "_DOCS_LOOK_S", 1.0)
    (boats / NAMES[0]).unlink()
    (rivers / NAMES[0]).unlink()
    Collection("kb").resync()
    real = store.is_gone

    def slow(path):
        if "rivers" in path:
            time.sleep(4)
        return real(path)

    monkeypatch.setattr(store, "is_gone", slow)
    monkeypatch.setattr(plug, "_FOLDER_LOOK_S", 30.0)
    monkeypatch.setattr(Collection, "folder_is_gone", lambda self, folder: False)
    gone = _look(client)
    assert gone["docs"] == [str(boats / NAMES[0])] and gone["unsure"] == [str(rivers)]


def test_a_file_in_the_place_of_a_folder_and_a_folder_in_a_gone_one(kb):
    client, boats, rivers = kb
    (rivers / "deep").mkdir()
    (rivers / "deep" / "x.txt").write_text("deep water", encoding="utf-8")
    Collection("kb").add_paths([rivers / "deep"])
    shutil.rmtree(rivers)
    shutil.rmtree(boats)
    boats.write_text("a file now", encoding="utf-8")
    gone = _look(client)
    assert {f["folder"]: len(f["docs"]) for f in gone["folders"]} == {str(boats): 6, str(rivers): 7}
    for folder in gone["folders"]:
        assert _remove(client, docs=folder["docs"], folders=[folder["folder"]])["kept"] == []
    assert Collection("kb").roots() == [] and Collection("kb")._meta["docs"] == {}


def test_another_key_sees_no_folder_that_holds_none_of_its_documents(tmp_path, monkeypatch):
    app, home, key = _scoped_rag_app(tmp_path, monkeypatch)
    for name in ("empty", "full", "away"):
        (home / name).mkdir()
        if name != "empty":
            (home / name / "a.txt").write_text(name, encoding="utf-8")
    Collection("kb").add_paths([home / name for name in ("empty", "full", "away")])
    for name in ("empty", "full"):
        shutil.rmtree(home / name)
    real = Collection.folder_is_gone
    monkeypatch.setattr(Collection, "folder_is_gone", lambda self, f: None if f.endswith("away") else real(self, f))
    with TestClient(app) as client:
        gone = client.get("/api/rag/collections/kb/gone", headers=key).json()
        full = gone["folders"][0]
        for folders in ([str(home / "empty")], [full["folder"]]):
            answer = client.post("/api/rag/collections/kb/remove-gone", headers=key, json={"docs": full["docs"], "folders": folders})
            assert answer.status_code == 200 and answer.json()["kept"] == []
    assert len(Collection("kb").roots()) == 3 and len(Collection("kb")._meta["docs"]) == 1
    assert [os.path.basename(f["folder"]) for f in gone["folders"]] == ["full"] and gone["unsure"] == []


def test_a_file_that_is_back_keeps_only_the_record_of_its_own_folder(kb):
    client, boats, rivers = kb
    docs = sorted(d for d in Collection("kb")._meta["docs"])
    shutil.rmtree(boats)
    shutil.rmtree(rivers)
    rivers.mkdir()
    (rivers / NAMES[0]).write_text("back", encoding="utf-8")
    answer = _remove(client, docs=docs, folders=[str(boats), str(rivers)])
    assert answer == {"removed": 11, "kept": [str(rivers / NAMES[0]), str(rivers)]}
    assert Collection("kb").roots() == [str(rivers)]


def test_the_sync_of_a_collection_works_again_after_a_missing_drive_is_removed(kb, monkeypatch):
    from localm.plugins.builtin.jobs.runner import run_job
    client, boats, rivers = kb
    shutil.rmtree(boats)
    shutil.rmtree(rivers)
    drive, real = Path(boats).anchor, store.is_gone
    monkeypatch.setattr(store, "is_gone", lambda path: True if path == drive else real(path))
    assert run_job(_rag_job(collection="kb"), engine=None)["status"] == "error"
    gone = _look(client)
    assert gone["drives"] == [drive]
    _remove(client, docs=[d for f in gone["folders"] for d in f["docs"]], folders=[f["folder"] for f in gone["folders"]])
    assert Collection("kb").roots() == []
    result = run_job(_rag_job(collection="kb"), engine=None)
    assert result["status"] != "error", result
