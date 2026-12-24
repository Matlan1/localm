# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files that look like keys, passwords or certificates in a Knowledge
collection: left out of folders and archives and listed by name, added when the
owner chooses them, kept fresh by a re-sync, and refused to any other key."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm.rag import extract
from localm.rag.extract import is_secret_index_name
from localm.rag.store import Collection, ConfinementError, indexing_policy

FAKE = "MADE UP, NOT A KEY "


def _zip(path: Path, *members: str, note: str = "") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for m in members:
            z.writestr(m, f"{FAKE}{m} {note}")
    return path


def _tar(path: Path, *members: str) -> Path:
    with tarfile.open(path, "w:gz") as t:
        for m in members:
            data = f"{FAKE}{m}".encode()
            info = tarfile.TarInfo(m)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    (d / "sub").mkdir(parents=True)
    for n in ("notes.md", ".env", "sub/id_rsa", "passwords.txt"):
        (d / n).write_text(FAKE + n, encoding="utf-8")
    return d


@pytest.fixture
def coll(tmp_path):
    return Collection("kb", base=tmp_path / "rag").create()


@pytest.fixture
def owner(docs):
    return indexing_policy({"rag_allowed_roots": [str(docs)]}, owner=True)


@pytest.fixture
def other(docs):
    return indexing_policy({}, key_roots=[str(docs)])


def _text(coll) -> str:
    return "\n".join(c["text"] for c in coll._chunks)


def _left(coll) -> dict:
    """{file name: members inside, or None} of what is listed."""
    return {Path(k["path"]).name: k.get("members") for k in coll.left_out()["keys"]}


def _names(coll) -> set:
    return {Path(d).name for d in coll.documents()}


class TestNames:
    @pytest.mark.parametrize("name", [
        ".env", "prod.env", "prod.env.local", ".env.gz", "id_rsa", "id_ed25519_work",
        "server.pem", "server.pem.gz", "vault.kdbx", "terraform.tfstate",
        "terraform.tfstate.backup", "terraform.tfvars", "passwords.txt", "Secrets.yaml",
        "credentials", "credentials.json", ".credentials.json", "auth.json",
        "client_secret_1.json", "service-account.json", "kubeconfig",
        "Passw\u00f6rter.txt", "Passwo\u0308rter.csv", "contrase\u00f1as.txt",
        "mots de passe.txt", "mot_de_passe"])
    def test_counts(self, name):
        assert is_secret_index_name(name)

    @pytest.mark.parametrize("name", [
        "id_rsa.pub", "example.env", "prod.env.sample", ".env.example", "vite.env.ts",
        "secrets.md", "secrets.py", "password-policy.txt", "key.md", "tokens.json",
        "id_rsa_howto.md", "environment.yml", "terraform.tfvars.example"])
    def test_does_not_count(self, name):
        assert not is_secret_index_name(name)

    def test_an_asciidoc_chapter_is_a_document_and_a_pgp_file_is_not(self, coll, docs):
        (docs / "chapter.asc").write_text("== Chapter\nabout turbines", encoding="utf-8")
        (docs / "msg.asc").write_text("-----BEGIN PGP MESSAGE-----\nmade up", encoding="utf-8")
        coll.add_paths([docs])
        assert "chapter.asc" in _names(coll)
        assert "msg.asc" in _left(coll) and "msg.asc" not in _names(coll)


class TestFolder:
    def test_key_files_are_left_out_and_listed_by_name(self, coll, docs):
        res = coll.add_paths([docs])
        assert _names(coll) == {"notes.md"}
        assert set(_left(coll)) == {".env", "id_rsa", "passwords.txt"}
        assert {Path(k["path"]).name for k in res["left_out_keys"]} == set(_left(coll))
        assert res["new_left_out_keys"] is True

    def test_a_folder_with_nothing_but_a_key_file_has_its_list(self, coll, tmp_path):
        only = tmp_path / "only"
        only.mkdir()
        (only / ".env").write_text("A=1", encoding="utf-8")
        coll.add_paths([only])
        assert set(_left(Collection("kb", base=coll.dir.parent))) == {".env"}

    def test_adding_one_and_adding_all_from_the_list(self, coll, docs, owner):
        coll.add_paths([docs], policy=owner)
        coll.add_paths([], key_files=[str((docs / ".env").resolve())], policy=owner)
        assert ".env" in _names(coll) and set(_left(coll)) == {"id_rsa", "passwords.txt"}
        coll.add_paths([], key_files=[k["path"] for k in coll.left_out()["keys"]], policy=owner)
        assert _left(coll) == {} and "id_rsa" in _names(coll)

    def test_key_files_true_takes_them_all_at_once(self, coll, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs], key_files=True)
        assert _left(coll) == {}
        assert {".env", "id_rsa", "passwords.txt"} <= _names(coll)
        assert f"{FAKE}id_rsa " in _text(coll)

    def test_removing_a_key_file_puts_it_back_on_the_list(self, coll, docs):
        coll.add_paths([docs], key_files=True)
        coll.remove_doc(str((docs / ".env").resolve()))
        assert set(_left(coll)) == {".env"}
        coll.resync()
        assert set(_left(coll)) == {".env"} and ".env" not in _names(coll)

    def test_a_chosen_file_without_text_leaves_the_list(self, coll, docs):
        (docs / "vault.kdbx").write_bytes(b"\x03\xd9\xa2\x9a\x00\xff" * 40)
        coll.add_paths([docs])
        assert "vault.kdbx" in _left(coll)
        coll.add_paths([], key_files=[str((docs / "vault.kdbx").resolve())])
        for _ in range(2):
            assert "vault.kdbx" not in _left(coll)
            assert [(g["n"], [Path(n).name for n in g["names"]])
                    for g in coll.left_out()["other"]] == [(1, ["vault.kdbx"])]
            coll.resync()

    def test_other_reasons_are_in_the_same_record(self, coll, docs):
        (docs / "w.gguf").write_bytes(b"x")
        (docs / "empty.txt").write_bytes(b"")
        (docs / ".ssh").mkdir()
        (docs / ".ssh" / "config").write_text("x", encoding="utf-8")
        res = coll.add_paths([docs])
        reasons = {g["reason"]: g["n"] for g in coll.left_out()["other"]}
        assert reasons == {"binary or unsupported format (.gguf)": 1, "empty file": 1,
                           ".ssh folder (never searched)": 1}
        assert ".ssh folder (never searched)" in [i["reason"] for i in res["not_indexed"]]


class TestArchives:
    @pytest.mark.parametrize("make,name", [(_zip, "b.zip"), (_tar, "b.tgz"), (_zip, "b.bak")])
    def test_key_files_inside_are_left_out_listed_and_added(self, coll, docs, make, name):
        make(docs / name, "a.md", "id_rsa", ".env", "sub/server.pem")
        coll.add_paths([docs])
        assert f"{FAKE}a.md" in _text(coll)
        assert "id_rsa" not in _text(coll) and "server.pem" not in _text(coll)
        assert _left(coll)[name] == [".env", "id_rsa", "sub/server.pem"]
        coll.add_paths([], key_files=[str((docs / name).resolve())])
        assert name not in _left(coll)
        for member in ("id_rsa", ".env", "sub/server.pem"):
            assert f"{FAKE}{member}" in _text(coll)

    def test_an_archive_compressed_again_is_looked_into(self, coll, docs):
        inner = _zip(docs.parent / "in.zip", "a.md", "id_rsa").read_bytes()
        (docs / "in.zip.gz").write_bytes(gzip.compress(inner))
        coll.add_paths([docs])
        assert "id_rsa" not in _text(coll)
        assert _left(coll)["in.zip.gz"] == ["id_rsa"]

    def test_an_archive_with_nothing_else_is_listed(self, coll, docs):
        _zip(docs / "keys.zip", "id_rsa")
        coll.add_paths([docs])
        assert "keys.zip" not in _names(coll) and _left(coll)["keys.zip"] == ["id_rsa"]

    def test_a_new_key_file_in_a_chosen_archive_is_listed(self, coll, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs], key_files=True)
        _zip(docs / "b.zip", "a.md", "id_rsa", "new.pem", note="changed")
        res = coll.resync()
        assert f"{FAKE}id_rsa changed" in _text(coll) and "new.pem" not in _text(coll)
        assert _left(coll) == {"b.zip": ["new.pem"]} and res["new_left_out_keys"] is True

    def test_an_unreadable_archive_fails_as_before(self, coll, docs):
        (docs / "bad.zip").write_bytes(b"not a zip")
        res = coll.add_paths([docs])
        assert "Cannot" in res["failed"][0]["error"] and "bad.zip" in res["failed"][0]["error"]

    def test_a_chat_attachment_is_read_whole(self, tmp_path):
        data = _zip(tmp_path / "b.zip", "a.md", "id_rsa").read_bytes()
        assert f"{FAKE}id_rsa" in extract.extract_bytes(data, "b.zip")

    def test_a_reading_with_an_older_choice_is_not_used(self, coll, docs):
        """The first add reads the archive before the lock; the owner adds its key
        file meanwhile; the first add must not write its reading over it."""
        _zip(docs / "b.zip", "a.md", "id_rsa", "pic.png")
        path = str((docs / "b.zip").resolve())
        reading, go_on = threading.Event(), threading.Event()

        def describe(_data, _mime):
            reading.set()
            assert go_on.wait(20)
            return "a picture"

        with zipfile.ZipFile(docs / "b.zip", "a") as z:
            z.writestr("real.png", b"\x89PNG\r\n\x1a\n" + b"0" * 20)
        slow = threading.Thread(target=lambda: Collection("kb", base=coll.dir.parent)
                                .add_paths([docs], describe_image_fn=describe))
        slow.start()
        assert reading.wait(20)
        coll.add_paths([docs / "b.zip"], key_files=True)
        go_on.set()
        slow.join(20)
        coll._load(use_cache=False)
        assert f"{FAKE}id_rsa" in _text(coll) and path in coll.documents()


class TestResync:
    def test_a_chosen_key_file_stays_fresh_and_a_new_one_is_listed(self, coll, docs, owner):
        coll.add_paths([docs / ".env", docs], policy=owner)
        (docs / ".env").write_text("CHANGED made up", encoding="utf-8")
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        res = coll.resync(policy=owner)
        assert "CHANGED made up" in _text(coll)
        assert res["new_left_out_keys"] is True and "new.pem" in _left(coll)
        assert "new.pem" not in _names(coll)
        assert coll.resync(policy=owner)["new_left_out_keys"] is False

    def test_a_new_one_met_first_by_another_key_is_still_told_the_owner(
            self, coll, docs, owner, other):
        coll.add_paths([docs], policy=owner)
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        assert "new_left_out_keys" not in coll.resync(policy=other)
        assert coll.resync(policy=owner)["new_left_out_keys"] is True
        assert coll.resync(policy=owner)["new_left_out_keys"] is False

    def test_added_with_key_files_a_later_one_is_still_only_listed(self, coll, docs):
        coll.add_paths([docs], key_files=True)
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        coll.resync()
        assert set(_left(coll)) == {"new.pem"}


class TestCollectionsFromBefore:
    """A collection as the version before left it: key files and an archive with
    key files in it, and no record of what was left out."""

    @pytest.fixture
    def old(self, coll, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa", ".env")
        coll.add_paths([docs / "notes.md", docs / "passwords.txt", docs / "b.zip"])
        coll.add_paths([docs / "b.zip"], key_files=True)
        coll.add_paths([docs])
        meta = coll.dir / "meta.json"
        data = json.loads(meta.read_text("utf-8"))
        for block in ("left_out", "archive_keys", "chosen_keys"):
            data.pop(block, None)
        meta.write_text(json.dumps(data), encoding="utf-8")
        return Collection("kb", base=coll.dir.parent, cache=False)

    def test_says_that_nothing_is_recorded_until_a_look(self, old):
        assert old.left_out()["recorded"] is False
        before = sorted(old.documents())
        left = old.look()
        assert left["recorded"] is True and set(_left(old)) == {".env", "id_rsa"}
        assert sorted(old.documents()) == before

    @pytest.mark.parametrize("how", ["resync", "repair", "changed", "add"])
    def test_nothing_leaves_it_and_it_stays_fresh(self, old, docs, how):
        (docs / "passwords.txt").write_text("CHANGED made up", encoding="utf-8")
        if how == "changed":
            _zip(docs / "b.zip", "a.md", "id_rsa", ".env", note="changed")
        if how == "repair":
            old.add_paths(old.documents(), force=True)
        elif how == "add":
            old.add_paths([docs])
        else:
            old.resync()
        assert {"notes.md", "passwords.txt", "b.zip"} <= _names(old)
        assert "CHANGED made up" in _text(old)
        assert f"{FAKE}id_rsa" in _text(old) and f"{FAKE}.env" in _text(old)
        assert "b.zip" not in _left(old)

    def test_a_damaged_meta_keeps_an_archives_key_files(self, old, docs):
        (old.dir / "meta.json").write_text("{broken", encoding="utf-8")
        c = Collection("kb", base=old.dir.parent, cache=False)
        c.add_paths([docs / "b.zip"])
        assert f"{FAKE}id_rsa" in _text(c)


class TestAnotherKey:
    def test_a_folder_gives_no_key_file_and_no_word_about_one(self, coll, docs, other):
        _zip(docs / "b.zip", "a.md", "id_rsa", ".env")
        (docs / "server.pem.gz").write_bytes(gzip.compress(FAKE.encode() + b"pem"))
        (docs / ".ssh").mkdir()
        res = coll.add_paths([docs], policy=other)
        assert _names(coll) == {"notes.md", "b.zip"}
        assert "id_rsa" not in _text(coll) and "passwords" not in _text(coll)
        assert "left_out_keys" not in res and "new_left_out_keys" not in res
        told = json.dumps(res)
        for name in ("id_rsa", ".env", "passwords", "server.pem", ".ssh"):
            assert name not in told

    @pytest.mark.parametrize("name", ["server.pem.gz", "prod.env", "passwords.txt", "a.asc"])
    def test_a_key_file_by_name_is_refused(self, coll, docs, other, name):
        (docs / name).write_text(FAKE, encoding="utf-8")
        with pytest.raises(ConfinementError) as e:
            coll.add_paths([docs / name], policy=other, key_files=True)
        assert e.value.reason == "secret_file"

    def test_key_files_true_is_not_followed(self, coll, docs, other):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs], policy=other, key_files=True)
        assert _names(coll) == {"notes.md", "b.zip"} and "id_rsa" not in _text(coll)

    @pytest.mark.parametrize("how", ["reindex", "repair", "resync"])
    def test_what_the_owner_chose_stays_as_it_is(self, coll, docs, owner, other, how):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs], policy=owner, key_files=True)
        _zip(docs / "b.zip", "a.md", "id_rsa", "x.pem", note="changed")
        before, listed = _text(coll), _left(coll)
        if how == "reindex":
            res = coll.add_paths([docs], policy=other, force=True)
        elif how == "repair":
            res = coll.add_paths([docs / "notes.md", docs / "b.zip"], policy=other, force=True)
        else:
            res = coll.resync(policy=other)
        assert res["key_files_kept_for_owner"] == (4 if how == "resync" else 1)
        assert sorted(_text(coll).splitlines()) == sorted(before.splitlines())
        assert _left(coll) == listed


class TestUploads:
    def _up(self, tmp_path):
        return [{"filename": "id_rsa", "data": FAKE.encode()},
                {"filename": "b.zip",
                 "data": _zip(tmp_path / "b.zip", "a.md", "server.pem").read_bytes()}]

    def test_the_owners_archive_lists_its_key_files(self, coll, tmp_path):
        ups = self._up(tmp_path)
        res = coll.add_uploads(ups)
        assert "upload:id_rsa" in coll.documents()
        assert "server.pem" not in _text(coll)
        assert res["left_out_keys"] == [{"path": "upload:b.zip", "members": ["server.pem"]}]
        assert coll.left_out()["keys"] == res["left_out_keys"]
        coll.add_uploads(ups, key_files=True)
        assert f"{FAKE}server.pem" in _text(coll) and coll.left_out()["keys"] == []

    def test_another_keys_upload_goes_in_whole(self, coll, tmp_path):
        res = coll.add_uploads(self._up(tmp_path), owner=False)
        assert f"{FAKE}server.pem" in _text(coll) and "left_out_keys" not in res


class TestSearchByAnotherKey:
    """What ``open_view`` searches: everything but the owner's key files."""

    @pytest.fixture
    def mixed(self, coll, docs):
        (docs / ".env").write_text("printer password hunter2", encoding="utf-8")
        (docs / "notes.md").write_text("the printer stands in room four", encoding="utf-8")
        (docs / "chapter.asc").write_text("== Printer\nabout turbines", encoding="utf-8")
        with zipfile.ZipFile(docs / "b.zip", "w") as z:
            z.writestr("a.md", "printer paper")
            z.writestr("id_rsa", "printer key swordfish")
        with zipfile.ZipFile(docs / "plain.zip", "w") as z:
            z.writestr("a.md", "printer ink")
        coll.add_paths([docs], key_files=True)
        coll.add_uploads([{"filename": "id_rsa", "data": b"printer owner upload"}])
        coll.add_uploads([{"filename": "prod.env", "data": b"printer guest upload"}],
                         owner=False)
        return Collection("kb", base=coll.dir.parent)

    @staticmethod
    def _found(c, text="printer", **kw):
        return {Path(h["source"].removeprefix("upload:")).name: h["score"]
                for h in c.query(text, k=20, **kw)}

    def test_only_the_owner_finds_the_owners_key_files(self, mixed):
        assert {".env", "b.zip", "id_rsa"} <= set(self._found(mixed))
        assert set(self._found(mixed.open_view())) == {
            "notes.md", "chapter.asc", "plain.zip", "prod.env"}

    def test_a_guessed_word_changes_nothing(self, mixed):
        """hunter2 and swordfish stand only in closed documents: a query with one
        of them scores exactly like a query with a word nobody wrote."""
        view = mixed.open_view()
        nobody = self._found(view, "printer zzqqxx")
        for guess in ("hunter2", "swordfish"):
            assert self._found(view, guess) == {}
            assert self._found(view, f"printer {guess}") == nobody
            assert (self._found(view, f"printer {guess}", relevant_only=True)
                    == self._found(view, "printer zzqqxx", relevant_only=True))

    def test_with_vectors(self, mixed):
        def embed(texts):
            return [[1.0, float("hunter2" in t), float("room" in t)] for t in texts]
        mixed.reembed(embed_fn=embed)
        c = Collection("kb", base=mixed.dir.parent)
        for _ in range(2):       # built, then taken from the cache
            view = c.open_view()
            assert ".env" not in self._found(view, "hunter2", embed_fn=embed)
            assert len(view._vectors) == len(view._chunks) == len(view._norm_matrix)
            c = Collection("kb", base=mixed.dir.parent)
        assert ".env" in self._found(c, "hunter2", embed_fn=embed)

    def test_a_damaged_meta_opens_nothing(self, mixed):
        (mixed.dir / "meta.json").write_text("{broken", encoding="utf-8")
        found = self._found(Collection("kb", base=mixed.dir.parent, cache=False).open_view())
        assert not {".env", "b.zip", "id_rsa"} & set(found)

    def test_a_change_to_the_collection_reaches_the_view(self, mixed, docs):
        mixed.open_view()
        mixed.remove_doc(str((docs / "notes.md").resolve()))
        assert "notes.md" not in self._found(Collection("kb", base=mixed.dir.parent).open_view())

    def test_without_key_files_it_is_the_collection_itself(self, coll, docs):
        coll.add_paths([docs / "notes.md"])
        c = Collection("kb", base=coll.dir.parent)
        assert c.open_view() is c


# --------------------------------------------------------------------------- #
#  Routes, with the owner's key and a key that has rag and jobs rights         #
# --------------------------------------------------------------------------- #

@pytest.fixture
def app(tmp_path, monkeypatch, docs):
    from localm import auth
    from localm.jobmanager import JobManager
    from localm.plugins.engine import PluginManager
    import localm.config as cfg
    home = tmp_path / ".localm"
    home.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_API_KEY", "owner-key-xyz")
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    app = FastAPI()
    PluginManager(app, external_root=tmp_path / "noplugins").install("rag")
    app.state.jobs = JobManager()
    app.state.other = {"Authorization": f"Bearer {auth.create_key('dev', ['rag'])['key']}"}
    app.state.owner = {"Authorization": "Bearer owner-key-xyz"}
    with TestClient(app) as client:
        client.post("/api/rag/collections", json={"name": "kb"}, headers=app.state.owner)
        app.state.client = client
        yield app


def _post(app, who, path, status=200, **body):
    """POST and, for a job, wait for it. Returns its log lines, or the answer."""
    r = app.state.client.post(f"/api/rag/collections/kb/{path}", json=body,
                              headers=getattr(app.state, who))
    assert r.status_code == status, r.text
    if status != 200 or "job_id" not in r.json():
        return r.json()
    end = time.time() + 30
    while time.time() < end:
        job = app.state.jobs.get(r.json()["job_id"])
        if job.status != "running":
            return "\n".join(e.get("text", "") for e in job.events)
        time.sleep(0.02)
    raise AssertionError("job still running")


def _detail(app, who):
    return app.state.client.get("/api/rag/collections/kb",
                                headers=getattr(app.state, who)).json()


class TestRoutes:
    def test_the_owner_sees_the_list_and_adds_from_it(self, app, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        log = _post(app, "owner", "add", paths=[str(docs)], embed=False)
        assert "4 files that look like keys, passwords or certificates were left out" in log
        listed = [k["path"] for k in _detail(app, "owner")["left_out"]["keys"]]
        assert len(listed) == 4
        _post(app, "owner", "add", key_files=listed, embed=False)
        d = _detail(app, "owner")
        assert d["left_out"]["keys"] == [] and d["n_docs"] == 5

    def test_a_path_not_on_the_list_is_refused_and_nothing_is_added(self, app, docs):
        body = _post(app, "owner", "add", 400, key_files=[str(docs / ".env")])
        assert ".env" in body["detail"] and _detail(app, "owner")["n_docs"] == 0

    def test_more_than_fifty_from_the_list(self, app, docs):
        for i in range(60):
            (docs / f"k{i}.pem").write_text(FAKE, encoding="utf-8")
        _post(app, "owner", "add", paths=[str(docs)], embed=False)
        listed = [k["path"] for k in _detail(app, "owner")["left_out"]["keys"]]
        _post(app, "owner", "add", key_files=listed, embed=False)
        assert _detail(app, "owner")["n_docs"] == 64

    def test_look_records_and_indexes_nothing(self, app, docs):
        _post(app, "owner", "add", paths=[str(docs)], embed=False)
        (docs / "later.pem").write_text(FAKE, encoding="utf-8")
        (docs / "later.md").write_text("later", encoding="utf-8")
        _post(app, "owner", "look")
        d = _detail(app, "owner")
        assert any(k["path"].endswith("later.pem") for k in d["left_out"]["keys"])
        assert d["n_docs"] == 1

    def test_another_key_gets_the_same_sentence_with_and_without_key_files(self, app, docs):
        clean = docs.parent / "clean"
        clean.mkdir()
        (clean / "a.md").write_text("a", encoding="utf-8")
        said = [_post(app, "other", "add", paths=[str(p)], embed=False).splitlines()[-1]
                for p in (docs, clean)]
        assert said[0] == said[1]
        assert said[0].startswith("Files that look like keys, passwords or certificates are never")

    def test_another_key_learns_nothing_and_may_not_choose(self, app, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        log = _post(app, "other", "add", paths=[str(docs)], embed=False)
        assert "id_rsa" not in log and "passwords.txt" not in log and "left out" not in log
        assert "left_out" not in _detail(app, "other")
        _post(app, "other", "add", 403, paths=[str(docs)], key_files=True)
        _post(app, "other", "look", 403)
        _post(app, "other", "add", 400, paths=[str(docs / "passwords.txt")])
        hits = _post(app, "other", "query", query="MADE UP NOT KEY id_rsa passwords", k=20)
        assert "id_rsa" not in json.dumps(hits["hits"])

    def test_a_search_by_another_key_never_shows_the_owners_key_files(self, app, docs):
        (docs / ".env").write_text("printer hunter2", encoding="utf-8")
        (docs / "notes.md").write_text("printer", encoding="utf-8")
        _post(app, "owner", "add", paths=[str(docs)], key_files=True, embed=False)
        for text in ("printer", "hunter2", "printer hunter2"):
            other = _post(app, "other", "query", query=text, k=20)["hits"]
            assert not [h for h in other if h["source"].endswith(".env")]
        assert [h["source"] for h in _post(app, "owner", "query", query="hunter2")["hits"]]

    def test_another_key_may_not_index_the_collections_themselves(self, app, docs, tmp_path):
        _post(app, "owner", "add", paths=[str(docs)], key_files=True, embed=False)
        own = tmp_path / ".localm" / "rag"
        for p in (own, own / "kb", own / "kb" / "chunks.jsonl"):
            assert "Only the owner" in _post(app, "other", "add", 400, paths=[str(p)])["detail"]
        _post(app, "other", "add", paths=[str(tmp_path / ".localm")], embed=False)
        assert not [d for d in _detail(app, "owner")["docs"] if "chunks" in Path(d["path"]).name]

    def test_uploads(self, app, tmp_path):
        import base64
        data = base64.b64encode(
            _zip(tmp_path / "u.zip", "a.md", "server.pem").read_bytes()).decode()
        files = [{"filename": "u.zip", "content_b64": data}]
        _post(app, "other", "upload", 403, files=files, key_files=True)
        _post(app, "owner", "upload", files=files, embed=False)
        assert _detail(app, "owner")["left_out"]["keys"] == [
            {"path": "upload:u.zip", "members": ["server.pem"]}]
        _post(app, "owner", "upload", files=files, embed=False, key_files=True)
        assert _detail(app, "owner")["left_out"]["keys"] == []


class TestScheduledResync:
    def _run(self, monkeypatch, **owner_fields):
        from localm.plugins.builtin.jobs import runner
        from localm.plugins.builtin.jobs.store import Job
        monkeypatch.setattr(runner, "_rag_embed_fn", lambda: None)
        return runner._run_rag(Job(name="n", task_kind="rag", prompt="", collection="kb",
                                   **owner_fields))

    def test_the_owners_job_refreshes_chosen_files_and_says_there_are_new_ones(
            self, app, docs, monkeypatch):
        _post(app, "owner", "add", paths=[str(docs), str(docs / ".env")], embed=False)
        (docs / ".env").write_text("CHANGED made up", encoding="utf-8")
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        out = self._run(monkeypatch, owner="x", owner_is_owner_key=True)
        assert "CHANGED made up" in _text(Collection("kb"))
        assert "New files that look like keys" in out and "new.pem" not in out
        assert "New files" not in self._run(monkeypatch, owner="x", owner_is_owner_key=True)

    def test_another_keys_job_says_what_it_did_not_read_again(self, app, docs, monkeypatch):
        from localm.plugins.builtin.jobs import runner
        _post(app, "owner", "add", paths=[str(docs), str(docs / ".env")], embed=False)
        (docs / ".env").write_text("CHANGED made up", encoding="utf-8")
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        monkeypatch.setattr(runner, "_created_by_owner", lambda job: False)
        monkeypatch.setattr(runner, "_creator_rag_roots", lambda job: [])
        out = self._run(monkeypatch, owner="other")
        assert "CHANGED" not in _text(Collection("kb"))
        assert "1 file with keys, passwords or certificates was not read again" in out
        assert "New files" not in out and "new.pem" not in out


class TestCommandLine:
    def _rag(self, *args):
        from localm.cli.rag import rag_group
        return CliRunner().invoke(rag_group, list(args))

    def test_add_lists_and_key_files_adds(self, app, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        r = self._rag("add", "cli", str(docs))
        assert r.exit_code == 0, r.output
        flat = r.output.replace("\n", "")
        assert "4 files that look like keys, passwords or certificates were left out:" in flat
        assert ".env" in flat and "b.zip: id_rsa" in flat and "--key-files" in flat
        assert "4 files" in self._rag("docs", "cli", "--left-out").output.replace("\n", "")
        r = self._rag("add", "cli", str(docs), "--key-files")
        assert "left out" not in r.output and r.exit_code == 0
        assert "Nothing was left out" in self._rag("docs", "cli", "--left-out").output
