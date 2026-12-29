# SPDX-License-Identifier: AGPL-3.0-or-later
"""A document stays one document when only upper and lower case of its file's or a
folder's name changes, and two files that differ only in that stay two."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from localm.rag._store.names import Names
from localm.rag.store import Collection, indexing_policy

T0 = 1_700_000_000


def _write(path: Path, text: str, at: int = 0) -> Path:
    path.write_text(text, encoding="utf-8")
    os.utime(path, (T0 + at, T0 + at))
    return path


def _rename(path: Path, name: str) -> Path:
    between = path.with_name("between")
    path.rename(between)
    return between.rename(path.with_name(name))


def _again(coll) -> Collection:
    return Collection(coll.name, base=coll.dir.parent)


def _docs(coll, tmp_path) -> list:
    return sorted(Path(d).relative_to(tmp_path.resolve()).as_posix()
                  for d in _again(coll).documents())


def _found(coll, words, sender="") -> list:
    view = _again(coll)
    return [h["text"] for h in (view.open_view(sender) if sender else view).query(words, k=9)]


def _sources(coll) -> set:
    return {c["source"] for c in coll._chunks}


@contextlib.contextmanager
def _letters_decide():
    """The names as they come from the disk, with nobody asked whether two are one."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(Names, "file", lambda self, found: found)
        m.setattr(Names, "folder", lambda self, found: found)
        m.setattr(Names, "doubles", lambda self: [])
        yield


@pytest.fixture
def docs(tmp_path):
    (tmp_path / "docs").mkdir()
    _write(tmp_path / "docs" / "a.md", "made up apple")
    _write(tmp_path / "docs" / "gone.md", "made up plum")
    return tmp_path / "docs"


@pytest.fixture
def coll(tmp_path):
    return Collection("kb", base=tmp_path / "rag").create()


@pytest.fixture
def one_name(tmp_path):
    """A disk on which docs and DOCS are one folder."""
    (tmp_path / "probe").mkdir()
    if not (tmp_path / "PROBE").exists():
        pytest.skip("this disk tells upper and lower case apart")


@pytest.fixture
def two_names(tmp_path):
    """A folder in which a.txt and A.txt are two files."""
    d = tmp_path / "docs"
    d.mkdir()
    if (tmp_path / "DOCS").exists():
        if os.name != "nt" or subprocess.run(
                ["fsutil", "file", "setCaseSensitiveInfo", str(d), "enable"],
                capture_output=True).returncode:
            pytest.skip("no folder here tells upper and lower case apart")
    _write(d / "a.txt", "made up apple")
    _write(d / "A.txt", "made up banana")
    return d


@pytest.mark.usefixtures("one_name")
class TestRenamed:
    WAYS = {
        "re-sync": lambda c, d: c.resync(),
        "the folder": lambda c, d: c.add_paths([d]),
        "the folder as it was called": lambda c, d: c.add_paths([d.with_name("docs")]),
        "the folder above": lambda c, d: c.add_paths([d.parent]),
        "the file": lambda c, d: c.add_paths([d / "a.md"]),
        "repair": lambda c, d: c.add_paths(c.documents(), force=True, known_only=True),
        "look": lambda c, d: c.look(),
    }

    @pytest.fixture
    def docs(self, tmp_path):
        d = tmp_path / "above" / "docs"
        d.mkdir(parents=True)
        _write(d / "a.md", "made up apple")
        _write(d / "gone.md", "made up plum")
        _write(d / "prod.env", "made up swordfish")
        return d

    @pytest.mark.parametrize("way", WAYS)
    def test_a_folder(self, tmp_path, docs, coll, way):
        coll.add_paths([docs])
        coll.remove_doc(str(docs.resolve() / "gone.md"))
        now = _rename(docs, "Docs")
        self.WAYS[way](_again(coll), now)
        self.WAYS[way](_again(coll), now)
        assert _docs(coll, tmp_path) == ["above/docs/a.md"]
        assert _found(coll, "made up") == ["made up apple"]
        out = _again(coll).left_out()
        assert out["recorded"] and [Path(r).name for r in out["removed"]] == ["gone.md"]
        assert [Path(k["path"]).relative_to(tmp_path.resolve()).as_posix()
                for k in out["keys"]] == ["above/docs/prod.env"]
        assert "Docs" not in {Path(r).name for r in _again(coll).roots()}

    def test_a_new_and_a_changed_file_in_it(self, tmp_path, docs, coll):
        coll.add_paths([docs])
        now = _rename(docs, "Docs")
        _write(now / "a.md", "made up cherry", 9)
        _write(now / "new.md", "made up fig")
        for _ in range(2):
            _again(coll).resync()
            assert _docs(coll, tmp_path) == [f"above/docs/{n}" for n in ("a.md", "gone.md", "new.md")]
        assert not _found(coll, "apple") and _found(coll, "cherry") == ["made up cherry"]

    def test_the_folder_above_and_the_file_too(self, tmp_path, docs, coll):
        coll.add_paths([docs])
        now = _rename(_rename(docs.parent, "Above") / "docs", "DOCS")
        _rename(now / "a.md", "A.md")
        _again(coll).resync()
        assert _docs(coll, tmp_path) == ["above/docs/a.md", "above/docs/gone.md"]

    def test_a_new_key_file_in_it_is_listed(self, docs, coll):
        coll.add_paths([docs])
        now = _rename(docs, "Docs")
        _write(now / "test.env", "made up marlin")
        _again(coll).add_paths([now])
        assert {Path(k["path"]).name for k in _again(coll).left_out()["keys"]} == {
            "prod.env", "test.env"}

    def test_a_chosen_key_file_without_text(self, docs, coll):
        (docs / "server.key").write_bytes(b"\x00\x01\x02" * 60)
        (docs / "prod.env").unlink()
        coll.add_paths([docs], key_files=True)
        assert len(coll._meta["chosen_keys"]) == 1
        _rename(docs / "server.key", "Server.key")
        for _ in range(2):
            _again(coll).resync()
            after = _again(coll)
            assert not after.left_out()["keys"] and len(after._meta["chosen_keys"]) == 1

    def test_there_and_back_and_away(self, tmp_path, docs, coll):
        coll.add_paths([docs])
        for name in ("Docs", "docs", "DOCS"):
            _rename(docs, name)
            _again(coll).resync()
            assert len(_docs(coll, tmp_path)) == 2
        shutil.move(docs, tmp_path / "away")
        _again(coll).resync()
        shutil.move(tmp_path / "away", docs.with_name("dOCS"))
        _again(coll).resync()
        assert _docs(coll, tmp_path) == ["above/docs/a.md", "above/docs/gone.md"]

    def test_another_keys_resync_opens_nothing(self, docs, coll):
        _write(docs / "prod.env", "made up swordfish")
        coll.add_paths([docs], key_files=True)
        now = _rename(docs, "Docs")
        _again(coll).resync(policy=indexing_policy({}, key_roots=[str(now)]))
        assert _found(coll, "swordfish") and not _found(coll, "swordfish", "k1")

    def test_a_picture_is_read_once_when_it_happens_meanwhile(self, tmp_path, docs, coll):
        (docs / "p.png").write_bytes(b"\x89PNG made up")
        coll.add_paths([docs])
        reads = []

        def describe(data, *a, **k):
            reads.append(1)
            if len(reads) == 1:
                _rename(docs, "Docs")
            return "made up swordfish"

        _again(coll).add_paths([docs], describe_image_fn=describe)
        assert len(reads) == 1 and _found(coll, "swordfish")
        assert _docs(coll, tmp_path).count("above/docs/p.png") == 1


class TestTwoFiles:
    """On a disk, or in a folder, that tells upper and lower case apart."""

    def test_both_stay(self, tmp_path, two_names, coll):
        coll.add_paths([two_names])
        for _ in range(2):
            assert _docs(coll, tmp_path) == ["docs/A.txt", "docs/a.txt"]
            assert _found(coll, "apple") and _found(coll, "banana")
            _again(coll).resync()
        (two_names / "a.txt").unlink()
        _again(coll).resync(prune_missing=True)
        assert _docs(coll, tmp_path) == ["docs/A.txt"]

    def test_the_second_one_comes_later(self, tmp_path, two_names, coll):
        coll.add_paths([two_names / "a.txt"])
        _again(coll).add_paths([two_names / "A.txt"])
        assert _docs(coll, tmp_path) == ["docs/A.txt", "docs/a.txt"]

    def test_two_links_to_one_file(self, tmp_path, two_names, coll):
        (two_names / "A.txt").unlink()
        os.link(two_names / "a.txt", two_names / "A.txt")
        coll.add_paths([two_names])
        _again(coll).resync()
        assert _docs(coll, tmp_path) == ["docs/A.txt", "docs/a.txt"]

    def test_in_a_folder_that_was_renamed(self, tmp_path, two_names, coll):
        coll.add_paths([two_names])
        _write(_rename(two_names, "Docs") / "A.txt", "made up cherry", 9)
        same = two_names.exists()
        _again(coll).add_paths([tmp_path / "Docs"])
        assert len(_docs(coll, tmp_path)) == (2 if same else 4)
        assert _found(coll, "apple") and _found(coll, "cherry")
        assert bool(_found(coll, "banana")) is not same


@pytest.mark.usefixtures("one_name")
class TestDoubles:
    """A collection that holds one file under two spellings already."""

    @staticmethod
    def _double(coll, docs, **second) -> Path:
        with _letters_decide():
            now = _rename(docs, "Docs")
            _again(coll).add_paths([now.resolve()], **second)
        assert len(_again(coll).roots()) == 2
        return now.resolve()

    @staticmethod
    def _another_add(coll, tmp_path) -> None:
        """A run that reaches none of the doubled files."""
        (tmp_path / "other").mkdir()
        _again(coll).add_paths([tmp_path / "other"])

    @pytest.fixture
    def coll(self, coll, docs):
        coll.add_paths([docs.resolve()])
        return coll

    def test_become_one_with_the_present_text(self, tmp_path, docs, coll):
        now = self._double(coll, docs)
        assert len(_docs(coll, tmp_path)) == 4
        _write(now / "a.md", "made up cherry", 9)
        _again(coll).resync()
        assert _docs(coll, tmp_path) == ["docs/a.md", "docs/gone.md"]
        assert len(_again(coll).roots()) == 1
        assert not _found(coll, "apple") and _found(coll, "cherry") == ["made up cherry"]

    @pytest.mark.parametrize("first_is_newer", [False, True])
    def test_the_older_text_goes_when_the_run_does_not_reach_the_file(
            self, tmp_path, docs, coll, first_is_newer):
        now = self._double(coll, docs)
        with _letters_decide():
            _write(now / "a.md", "made up cherry", 9)
            if first_is_newer:
                now = _rename(now, "docs")
            _again(coll).add_paths([now.resolve()])
        _write(now / "a.md", "made up fig, not read yet", 20)
        assert _found(coll, "apple") and _found(coll, "cherry")
        self._another_add(coll, tmp_path)
        assert not _found(coll, "apple") and _found(coll, "cherry") == ["made up cherry"]
        assert _docs(coll, tmp_path) == ["docs/a.md", "docs/gone.md"]

    def test_the_present_text_stays_when_its_file_is_the_older_one(self, tmp_path, docs, coll):
        now = self._double(coll, docs)
        with _letters_decide():
            _write(now / "a.md", "made up cherry", -9)
            _again(coll).add_paths([now])
        self._another_add(coll, tmp_path)
        assert not _found(coll, "apple") and _found(coll, "cherry") == ["made up cherry"]

    def test_three_spellings_with_the_mark_on_the_last(self, tmp_path, docs, coll):
        now = self._double(coll, docs)
        with _letters_decide():
            _write(now / "a.md", "made up cherry", 9)
            _again(coll).add_paths([now])
            _again(coll).add_paths([_rename(now, "DOCS").resolve()])
        c = _again(coll)
        c._load()
        c._meta["docs"][str(now.with_name("DOCS") / "a.md")]["key_file"] = True
        c._save()
        assert len(_docs(coll, tmp_path)) == 6
        self._another_add(coll, tmp_path)
        assert _docs(coll, tmp_path) == ["docs/a.md", "docs/gone.md"]
        assert _found(coll, "made up cherry", "k1") == ["made up plum"]
        assert _found(coll, "cherry")[0] == "made up cherry" and not _found(coll, "apple")

    def test_many_are_joined_in_one_go(self, docs, coll):
        for n in range(9):
            _write(docs / f"n{n}.md", f"made up {n}")
        _again(coll).add_paths([docs.resolve()])
        self._double(coll, docs)
        looks = []

        class Counted(list):
            def __iter__(self):
                looks.append(1)
                return super().__iter__()

        c = _again(coll)
        c._load()
        c._chunks = Counted(c._chunks)
        assert c._join_doubles() and len(c._meta["docs"]) == 11 and len(looks) <= 3

    @pytest.mark.parametrize("marked", ["docs", "Docs"])
    def test_stay_the_owners_when_one_was(self, tmp_path, docs, coll, marked):
        self._double(coll, docs)
        c = _again(coll)
        c._load()
        c._meta["docs"][str(docs.resolve().with_name(marked) / "a.md")]["key_file"] = True
        c._save()
        self._another_add(coll, tmp_path)
        after = _again(coll)
        assert len(after.documents()) == 2 and _found(coll, "apple") == ["made up apple"]
        assert _sources(after) == set(after.documents())
        assert not _found(coll, "apple", "k1") and _found(coll, "plum", "k1")

    @pytest.mark.parametrize("embedded", [0, 1])
    def test_keep_the_vectors_one_of_them_has(self, tmp_path, docs, coll, embedded):
        embed = {"embed_fn": lambda texts: [[1.0, 0.5] for _ in texts], "model_name": "A"}
        if not embedded:
            _again(coll).add_paths([docs.resolve()], force=True, **embed)
        self._double(coll, docs, **(embed if embedded else {}))
        self._another_add(coll, tmp_path)
        after = _again(coll)
        after._load()
        assert len(after.documents()) == 2 and after._sources_with_vectors() == set(after.documents())

    def test_one_that_is_in_wins_over_the_note_that_it_was_removed(self, tmp_path, docs, coll):
        coll.remove_doc(str(docs.resolve() / "gone.md"))
        self._double(coll, docs)
        _again(coll).resync()
        assert _docs(coll, tmp_path) == ["Docs/gone.md", "docs/a.md"]
        assert not _again(coll).left_out()["removed"]
        assert _found(coll, "apple") == ["made up apple"]

    @pytest.mark.parametrize("chosen_in", ["the first", "the second", "the first, without a record"])
    def test_an_archive_keeps_what_was_chosen(self, docs, coll, chosen_in):
        with zipfile.ZipFile(docs / "z.zip", "w") as z:
            z.writestr("prod.env", "made up swordfish")
            z.writestr("test.env", "made up marlin")
            z.writestr("n.md", "made up fig")
        second = chosen_in == "the second"
        _again(coll).add_paths([docs.resolve()], key_files=not second)
        now = self._double(coll, docs, key_files=second)
        if chosen_in.endswith("record"):
            c = _again(coll)
            c._load()
            del c._meta["archive_keys"][str(now.with_name("docs") / "z.zip")]
            c._meta["archive_keys"][str(now / "z.zip")].update({"in": ["test.env"], "left": ["prod.env"]})
            c._save()
        _again(coll).resync()
        for words in ("swordfish", "marlin"):
            assert _found(coll, words) and not _found(coll, words, "k1")
        assert len([d for d in _again(coll).documents() if d.endswith("z.zip")]) == 1
        assert now.exists()

    def test_both_stay_while_the_folder_is_away(self, tmp_path, docs, coll):
        shutil.move(self._double(coll, docs), tmp_path / "away")
        _again(coll).resync()
        assert len(_docs(coll, tmp_path)) == 4


def test_what_is_no_file_name_is_never_asked_about(monkeypatch):
    asked = []
    monkeypatch.setattr(os.path, "samefile", lambda *a: asked.append(a))
    share = "\\\\host\\share\\"
    names = Names(["upload:a.md", "upload:A.md", share + "a", share + "A", 5, "x\0y", "X\0Y"], ["", 7])
    assert names.doubles() == []
    assert not any("host" in p or "upload" in p for pair in asked for p in pair)
