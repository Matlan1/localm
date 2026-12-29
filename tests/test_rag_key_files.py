# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files that look like keys, passwords or certificates in a Knowledge
collection: left out of folders and archives and listed by name, added when the
owner chooses them, kept fresh by a re-sync, and refused to any other key."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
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
        (docs / "tags.asc").write_text(
            "== Tags\n\n-----BEGIN PGP SIGNATURE-----\nmade up", encoding="utf-8")
        (docs / "msg.asc").write_text("-----BEGIN PGP MESSAGE-----\nmade up", encoding="utf-8")
        (docs / "utf16.asc").write_text("-----BEGIN " "PRIVATE KEY-----\nmade up", encoding="utf-16")
        (docs / "note.asc").write_text(
            "my key\n\n-----BEGIN PGP PRIVATE KEY BLOCK-----\nmade up", encoding="utf-8")
        coll.add_paths([docs])
        assert {"chapter.asc", "tags.asc"} <= _names(coll)
        assert {"msg.asc", "utf16.asc", "note.asc"} <= set(_left(coll))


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
        coll.add_paths([docs / ".env"], policy=owner)
        assert ".env" in _names(coll) and set(_left(coll)) == {"id_rsa", "passwords.txt"}
        coll.add_paths([k["path"] for k in coll.left_out()["keys"]], policy=owner)
        assert _left(coll) == {} and "id_rsa" in _names(coll)

    def test_key_files_true_takes_them_all_at_once(self, coll, docs):
        _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs], key_files=True)
        assert _left(coll) == {}
        assert {".env", "id_rsa", "passwords.txt"} <= _names(coll)
        assert f"[file: id_rsa]\n{FAKE}id_rsa" in _text(coll)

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
        coll.add_paths([docs / "vault.kdbx"])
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
        assert [i["reason"] for i in res["refused"]] == [".ssh folder (never searched)"]

    def test_a_key_file_in_a_denied_folder_is_no_part_of_the_list(self, coll, docs):
        (docs / "no").mkdir()
        (docs / "no" / "x.pem").write_text(FAKE, encoding="utf-8")
        policy = {"mode": "blacklist", "allowed": [], "denied": [docs / "no"], "owner": True}
        coll.add_paths([docs], policy=policy)
        assert "x.pem" not in _left(coll)
        assert {"reason": "in a folder on the denied list", "n": 1,
                "names": [str(docs / "no" / "x.pem")]} in coll.left_out()["other"]
        coll.add_paths([k["path"] for k in coll.left_out()["keys"]], policy=policy)
        assert _left(coll) == {}

    def test_a_folder_inside_an_added_one_is_counted_once(self, coll, docs):
        (docs / "sub" / "v.mp4").write_bytes(b"x")
        coll.add_paths([docs / "sub"])
        coll.add_paths([docs])
        coll.resync()
        assert [(g["reason"], g["n"]) for g in coll.left_out()["other"]] == [
            ("binary or unsupported format (.mp4)", 1)]
        (docs / "sub" / "id_rsa").unlink()
        coll.add_paths([docs / "sub"])
        assert "id_rsa" not in _left(coll)

    def test_nothing_new_is_said_of_a_key_file_that_was_named(self, coll, docs):
        coll.add_paths([docs])
        (docs / "server.key").write_text(FAKE, encoding="utf-8")
        coll.add_paths([docs / "server.key"])
        assert coll.resync()["new_left_out_keys"] is False

    def test_a_listed_file_that_is_gone_or_unreadable(self, coll, docs, monkeypatch):
        coll.add_paths([docs])
        gone, unreadable = str((docs / ".env").resolve()), str((docs / "passwords.txt").resolve())
        (docs / ".env").unlink()
        from localm.rag._store import indexing
        real = indexing._sha256_file

        def sha(path):
            if path.name == "passwords.txt":
                raise PermissionError("made up")
            return real(path)
        monkeypatch.setattr(indexing, "_sha256_file", sha)
        res = coll.add_paths([gone, unreadable])
        assert res["not_found"] == [gone] and [f["path"] for f in res["failed"]] == [unreadable]
        assert "passwords.txt" in _left(coll)
        coll.resync()
        assert ".env" not in _left(coll)

    def test_a_run_that_changes_nothing_keeps_the_search_cache(self, coll, docs, owner, other):
        from localm.rag._store.cache import _get_cached_collection_data
        coll.add_paths([docs])
        Collection("kb", base=coll.dir.parent).query("made")
        before = _get_cached_collection_data(coll.dir)
        coll.add_paths([docs])
        coll.resync()
        assert before is not None and _get_cached_collection_data(coll.dir) is before
        for policy in (other, owner, other, owner):
            coll.resync(policy=policy)
        assert _get_cached_collection_data(coll.dir) is before

    def test_every_run_and_look_notes_when_it_looked(self, coll, docs, other):
        assert coll.left_out()["at"] is None
        at = 0.0
        for run in (lambda: coll.add_paths([docs]), coll.resync, coll.look,
                    lambda: coll.resync(policy=other)):
            run()
            assert coll.left_out()["at"] > at
            at = coll.left_out()["at"]
        assert Collection.peek_detail("kb", coll.dir.parent)["left_out"]["at"] == at

    def test_the_date_is_that_of_the_folder_looked_at_longest_ago(self, coll, docs):
        more = docs.parent / "more"
        more.mkdir()
        coll.add_paths([docs])
        at = coll.left_out()["at"]
        coll.add_paths([more])
        assert coll.left_out()["at"] == at
        looked = json.loads((coll.dir / "looked.json").read_text("utf-8"))
        del looked[str(docs)]
        (coll.dir / "looked.json").write_text(json.dumps(looked), encoding="utf-8")
        assert coll.left_out()["at"] is None

    @pytest.mark.parametrize("text", ["{", "[1]", "ROOT: null", "ROOT: \"x\"", "ROOT: [1]",
                                      "[" * 100_000], ids=range(6))
    def test_an_odd_looked_file_only_costs_the_date(self, coll, docs, text):
        coll.add_paths([docs])
        root = json.dumps(str(docs))
        (coll.dir / "looked.json").write_text(
            "{" + text.replace("ROOT", root) + "}" if "ROOT" in text else text, encoding="utf-8")
        assert coll.left_out()["at"] is None and len(_left(coll)) == 3
        coll.look()
        assert coll.left_out()["at"] > 0


class TestLook:
    def test_it_lists_what_is_new_and_indexes_nothing(self, coll, docs):
        coll.add_paths([docs])
        (docs / "later.pem").write_text(FAKE, encoding="utf-8")
        (docs / "later.md").write_text("later", encoding="utf-8")
        _zip(docs / "late.zip", "a.md", "id_dsa")
        before = _text(coll)
        assert {k for k in _left(coll)} == {".env", "id_rsa", "passwords.txt"}
        coll.look()
        assert _left(coll) == {".env": None, "id_rsa": None, "passwords.txt": None,
                               "later.pem": None, "late.zip": ["id_dsa"]}
        assert _text(coll) == before and _names(coll) == {"notes.md"}

    def test_a_removed_file_does_not_come_back(self, coll, docs):
        coll.add_paths([docs])
        coll.add_paths([docs / ".env"])
        assert coll.remove_doc(str(docs / "notes.md")) and coll.remove_doc(str(docs / ".env"))
        coll.look()
        assert coll.documents() == [] and ".env" in _left(coll)

    def test_a_chosen_file_without_text_stays_chosen(self, coll, docs):
        vault = docs / "vault.kdbx"
        vault.write_bytes(b"\x03\xd9\xa2\x9a\x00\xff" * 40)
        coll.add_paths([docs, vault])
        assert "vault.kdbx" not in _left(coll)
        coll.look()
        assert "vault.kdbx" not in _left(coll)
        assert [str(vault)] in [g["names"] for g in coll.left_out()["other"]]

    def test_other_reasons_stay_and_gone_files_go(self, coll, docs):
        (docs / "empty.md").write_text("", encoding="utf-8")
        (docs / "v.mp4").write_bytes(b"x")
        _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs])
        (docs / "v.mp4").unlink()
        (docs / "b.zip").unlink()
        (docs / ".env").unlink()
        coll.look()
        assert [g["reason"] for g in coll.left_out()["other"]] == ["empty file"]
        assert set(_left(coll)) == {"id_rsa", "passwords.txt"}

    def test_a_folder_that_is_away_keeps_its_list(self, coll, docs):
        coll.add_paths([docs])
        listed, at = _left(coll), coll.left_out()["at"]
        docs.rename(docs.parent / "away")
        coll.look()
        assert _left(coll) == listed and coll.left_out()["at"] == at

    @pytest.mark.parametrize("met_by_another_key", [False, True])
    def test_what_a_look_showed_is_not_new_any_more(self, coll, docs, other, met_by_another_key):
        coll.add_paths([docs])
        (docs / "later.pem").write_text(FAKE, encoding="utf-8")
        _zip(docs / "b.zip", "a.md", "id_rsa")
        if met_by_another_key:
            coll.resync(policy=other)
        coll.look()
        assert coll.resync()["new_left_out_keys"] is False

    def test_key_files_of_an_archive_that_is_gone_are_not_offered(self, coll, docs):
        z = _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs])
        coll.add_paths([z], key_files=True)
        _zip(z, "a.md", "id_rsa", "late.pem")
        coll.resync()
        assert _left(coll)["b.zip"] == ["late.pem"]
        kept = z.read_bytes()
        z.unlink()
        for run in (coll.look, coll.resync):
            run()
            assert "b.zip" not in _left(coll) and str(z) in coll._closed_sources()
        z.write_bytes(kept)
        coll.look()
        assert _left(coll)["b.zip"] == ["late.pem"] and f"{FAKE}id_rsa" in _text(coll)

    @pytest.mark.parametrize("then", ["changed", "gone"])
    def test_an_archive_indexed_with_key_files_stays_the_owners(self, coll, docs, then):
        z = _zip(docs / "b.zip", "a.md", "id_rsa")
        coll.add_paths([docs])
        coll.add_paths([z], key_files=True)
        z.unlink()
        if then == "changed":
            _zip(z, "a.md")
        coll.look()
        doc = next(d for d in coll.detail()["docs"] if d["path"].endswith("b.zip"))
        assert doc["only_for_owner"] == "inside" and str(z) in coll._closed_sources()
        coll.resync(prune_missing=True)
        assert str(z) not in coll._closed_sources() and "b.zip" not in _left(coll)
        assert "b.zip" in _names(coll) if then == "changed" else "b.zip" not in _names(coll)
        _zip(z, "a.md", "id_rsa")
        coll.resync()
        assert _left(coll)["b.zip"] == ["id_rsa"] and f"{FAKE}id_rsa" not in _text(coll)

    def test_a_collection_deleted_meanwhile_stays_deleted(self, coll, docs, monkeypatch):
        import shutil
        coll.add_paths([docs])
        real = coll._expand

        def expand(*a):
            files = real(*a)
            shutil.rmtree(coll.dir)
            return files
        monkeypatch.setattr(coll, "_expand", expand)
        with pytest.raises(ValueError, match="No such collection"):
            coll.look()
        assert not coll.dir.exists()

    def test_a_document_a_link_calls_a_key_file_is_closed(self, coll, docs):
        coll.add_paths([docs])
        try:
            (docs / "server.key").symlink_to(docs / "notes.md")
        except OSError:
            pytest.skip("no links here")
        assert coll.detail()["docs"][0].get("only_for_owner") is None
        coll.look()
        assert coll.detail()["docs"][0]["only_for_owner"] == "key"

    def test_which_documents_only_the_owner_can_search(self, coll, docs):
        (docs / "guide.asc").write_text("= A guide", encoding="utf-8")
        _zip(docs / "b.zip", "a.md", "id_rsa")
        _zip(docs / "c.zip", "a.md", "id_rsa")
        coll.add_paths([docs / n for n in ("notes.md", ".env", "guide.asc", "c.zip")])
        coll.add_paths([docs / "b.zip"], key_files=True)
        coll.add_uploads([{"filename": "own.pem", "data": FAKE.encode()}], owner=False)
        coll.add_uploads([{"filename": "mine.pem", "data": FAKE.encode()}])
        said = {Path(d["path"]).name: d.get("only_for_owner") for d in coll.detail()["docs"]}
        assert said == {"notes.md": None, ".env": "key", "guide.asc": None, "c.zip": None,
                        "b.zip": "inside", "upload:own.pem": None, "upload:mine.pem": "key"}
        closed = {Path(s).name for s in coll._closed_sources()}
        assert closed == {n for n, why in said.items() if why}


@pytest.fixture
def linked(docs):
    """``docs/link/.env``, a link to a file with a harmless name."""
    (docs / "link").mkdir()
    (docs / "dev-config").write_text("printer SECRETVAL", encoding="utf-8")
    try:
        (docs / "link" / ".env").symlink_to(docs / "dev-config")
    except OSError:
        pytest.skip("no right to make a link here")
    return docs / "link"


class TestLinks:
    def test_a_link_named_like_a_key_file_counts_as_one(self, coll, linked, other):
        with pytest.raises(ConfinementError):
            coll.add_paths([linked / ".env"], policy=other)
        coll.add_paths([linked])
        assert set(_left(coll)) == {"dev-config"} and coll.documents() == []
        coll.add_paths([k["path"] for k in coll.left_out()["keys"]])
        assert coll.query("SECRETVAL") and not coll.open_view().query("SECRETVAL")

    @pytest.mark.parametrize("had_it", [False, True])
    def test_one_the_owner_names_is_only_the_owners(self, coll, docs, linked, had_it):
        if had_it:
            coll.add_paths([docs / "dev-config"])
            assert coll.open_view().query("SECRETVAL")
        coll.add_paths([linked / ".env"])
        assert _names(coll) == {"dev-config"}
        assert coll.query("SECRETVAL") and not coll.open_view().query("SECRETVAL")
        (docs / "dev-config").write_text("printer NEWVAL", encoding="utf-8")
        coll.resync()
        assert coll.query("NEWVAL") and not coll.open_view().query("NEWVAL")

    def test_its_target_in_an_added_folder_is_left_out_too(self, coll, docs, linked, other):
        c = Collection("guest", base=coll.dir.parent).create()
        c.add_paths([docs], policy=other)
        assert _names(c) == {"notes.md"}
        coll.add_paths([docs])
        assert _names(coll) == {"notes.md"} and "dev-config" in _left(coll)

    def test_a_document_a_link_calls_a_key_file_later_is_closed(self, coll, docs, linked, other):
        """Whoever's run meets the link first."""
        coll.add_paths([docs / "dev-config"])
        assert coll.open_view().query("SECRETVAL")
        coll.add_paths([docs], policy=other)
        assert coll.query("SECRETVAL") and not coll.open_view().query("SECRETVAL")

    @pytest.mark.parametrize("how", ["resync", "repair"])
    def test_another_keys_run_leaves_it_as_it_is(self, coll, docs, linked, other, how):
        coll.add_paths([docs, linked / ".env"])
        (docs / "dev-config").write_text("printer NEWVAL", encoding="utf-8")
        res = (coll.resync(policy=other) if how == "resync"
               else coll.add_paths([docs / "dev-config"], policy=other, force=True))
        assert "SECRETVAL" in _text(coll) and "NEWVAL" not in _text(coll)
        assert res["key_files_kept_for_owner"] == 1

    def test_one_that_gets_its_text_later_is_only_the_owners(self, coll, docs, linked):
        (docs / "dev-config").write_bytes(b"")
        coll.add_paths([linked / ".env"])
        (docs / "dev-config").write_text("printer NEWVAL", encoding="utf-8")
        coll.add_paths([docs / "dev-config"])
        assert coll.query("NEWVAL") and not coll.open_view().query("NEWVAL")

    def test_a_file_that_is_no_key_file_any_more_is_everybodys(self, coll, docs, linked):
        coll.add_paths([docs])
        assert "dev-config" in _left(coll)
        (linked / ".env").unlink()
        coll.resync()
        assert "dev-config" not in _left(coll) and coll.open_view().query("SECRETVAL")

    def test_a_named_one_without_text_leaves_the_list(self, coll, docs, linked):
        (docs / "dev-config").write_bytes(b"\x03\xd9\xa2\x9a\x00\xff" * 40)
        coll.add_paths([linked])
        assert set(_left(coll)) == {"dev-config"}
        coll.add_paths([linked / ".env"])
        assert _left(coll) == {}

    def test_a_link_to_a_key_file_counts_as_one(self, coll, docs):
        (docs / "in").mkdir()
        try:
            (docs / "in" / "readme.txt").symlink_to(docs / ".env")
        except OSError:
            pytest.skip("no right to make a link here")
        coll.add_paths([docs / "in"])
        assert set(_left(coll)) == {".env"} and coll.documents() == []


class TestArchives:
    @pytest.mark.parametrize("make,name", [(_zip, "b.zip"), (_tar, "b.tgz"), (_zip, "b.bak")])
    def test_key_files_inside_are_left_out_listed_and_added(self, coll, docs, make, name):
        make(docs / name, "a.md", "id_rsa", ".env", "sub/server.pem")
        coll.add_paths([docs])
        assert f"{FAKE}a.md" in _text(coll)
        assert "id_rsa" not in _text(coll) and "server.pem" not in _text(coll)
        assert _left(coll)[name] == [".env", "id_rsa", "sub/server.pem"]
        coll.add_paths([docs / name], key_files=True)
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

    def test_names_with_either_slash(self, tmp_path):
        with zipfile.ZipFile(tmp_path / "w.zip", "w") as z:
            for name in ("keys\\id_rsa", "x\\passwords.txt", ".ssh\\id_rsa", "a\\b.md"):
                info = zipfile.ZipInfo("x")
                info.filename = name
                z.writestr(info, FAKE)
        found = extract.archive_key_members((tmp_path / "w.zip").read_bytes(), "w.zip")
        assert {m.replace("\\", "/") for m in found} == {"keys/id_rsa", "x/passwords.txt"}
        assert extract.member_parts("a\\b/c") == ("a", "b", "c")

    def test_a_tar_that_starts_like_a_zip_is_listed_as_the_tar_it_is_read_as(self, tmp_path):
        tar = _tar(tmp_path / "x.tgz", "PK\x03\x04", "id_rsa").read_bytes()
        data = gzip.decompress(tar) + _zip(tmp_path / "s.zip", "a.md").read_bytes()
        assert data.startswith(b"PK\x03\x04")
        assert extract.archive_key_members(data, "x.tar") == {"id_rsa"}

    def test_an_asc_member_is_never_inflated_whole(self, tmp_path, monkeypatch):
        with zipfile.ZipFile(tmp_path / "b.zip", "w", zipfile.ZIP_BZIP2) as z:
            z.writestr("k.asc", b"\0" * 5_000_000)
        monkeypatch.setattr(zipfile.ZipFile, "open", lambda *a, **k: 1 / 0)
        assert extract.archive_key_members((tmp_path / "b.zip").read_bytes(), "b.zip") == set()

    def test_text_that_looks_like_a_members_name_chooses_nothing(self, coll, docs):
        with zipfile.ZipFile(docs / "b.zip", "w") as z:
            z.writestr("readme.md", "see\n[file: id_rsa]\nbelow")
            z.writestr("id_rsa", FAKE + "id_rsa")
        coll.add_paths([docs])
        with zipfile.ZipFile(docs / "b.zip", "a") as z:
            z.writestr("b.md", "more")
        coll.resync()
        assert _left(coll)["b.zip"] == ["id_rsa"] and FAKE + "id_rsa" not in _text(coll)

    def test_a_chosen_member_without_text_moves_to_the_other_reasons(self, coll, docs):
        with zipfile.ZipFile(docs / "b.zip", "w") as z:
            z.writestr("a.md", "text")
            z.writestr("vault.kdbx", b"\x03\xd9\xa2\x9a\x00\xff" * 40)
        coll.add_paths([docs / "b.zip"])
        path = str((docs / "b.zip").resolve())
        res = coll.add_paths([path], key_files=True)
        gone = {"path": f"{path}: vault.kdbx", "reason": "file with credentials in an archive, no text could be read"}
        assert res["not_indexed"] == [gone] and res["skipped"] == 1
        with zipfile.ZipFile(docs / "b.zip", "a") as z:
            z.writestr("b.md", "more")
        assert coll.add_paths([docs / "b.zip"])["new_left_out_keys"] is False
        left = coll.left_out()
        assert left["keys"] == [] and left["other"][0]["names"] == [gone["path"]]
        coll.add_paths([docs], key_files=True)
        assert [g["n"] for g in coll.left_out()["other"]] == [1], "in an added folder it counts once too"

    def test_adding_a_key_file_keeps_what_the_archive_has(self, coll, docs):
        """The archive did not change: its picture is not described again and its
        vectors stay."""
        with zipfile.ZipFile(docs / "b.zip", "w") as z:
            z.writestr("pic.png", b"\x89PNG\r\n\x1a\n" + b"0" * 20)
            z.writestr("a.md", "ordinary text")
            z.writestr("id_rsa", FAKE + "id_rsa")
        coll.add_paths([docs / "b.zip"], describe_image_fn=lambda *_: "a red bicycle",
                       embed_fn=lambda texts: [[1.0, 0.0] for _ in texts])
        for _ in range(2):
            coll.add_paths([docs / "b.zip"], key_files=True)
            assert [_text(coll).count(t) for t in ("a red bicycle", "ordinary text", FAKE)] == [1] * 3
            assert [bool(v) for v in coll._vectors] == [True, False]
            assert coll.docs()[0]["chunks"] == 2

    @pytest.mark.parametrize("upload", [False, True])
    def test_a_key_file_refused_with_its_vectors_is_still_listed(self, coll, docs, upload):
        """Another embedding model: the add is refused, and works later."""
        data = _zip(docs / "b.zip", "a.md", "id_rsa").read_bytes()

        def add(dim, **kw):
            kw["embed_fn"] = lambda texts: [[1.0] * dim for _ in texts]
            if upload:
                return coll.add_uploads([{"filename": "b.zip", "data": data}], **kw)
            return coll.add_paths([docs / "b.zip"], **kw)

        add(3)
        with pytest.raises(ValueError, match="dim"):
            add(4, key_files=True)
        coll._load(use_cache=False)
        assert list(_left(coll).values()) == [["id_rsa"]] and "id_rsa" not in _text(coll)
        assert add(3, key_files=True)["updated"] == 1
        assert f"{FAKE}id_rsa" in _text(coll) and _left(coll) == {}

    @pytest.mark.parametrize("upload", [False, True])
    def test_a_stop_while_an_archive_is_read_ends_the_run(self, coll, docs, upload):
        """A key revoked meanwhile raises a PermissionError in the progress callback."""
        data = _zip(docs / "b.zip", "a.md", "id_rsa").read_bytes()

        def stop(text, **_kw):
            if "reading" in text:
                raise PermissionError("the key was revoked")
        with pytest.raises(PermissionError, match="revoked"):
            if upload:
                coll.add_uploads([{"filename": "b.zip", "data": data}], on_progress=stop)
            else:
                coll.add_paths([docs / "b.zip"], on_progress=stop)
        coll._load(use_cache=False)
        assert coll.documents() == [] and coll.left_out()["keys"] == []

    def test_a_file_that_is_no_archive_any_more(self, coll, docs):
        _zip(docs / "b.foo", "a.md", "id_rsa")
        coll.add_paths([docs])
        (docs / "b.foo").write_text("plain text", encoding="utf-8")
        coll.add_paths([docs])
        assert "b.foo" not in _left(coll)

    def test_after_the_older_version_read_the_archive(self, coll, docs):
        """It replaces the document's entry and knows no record of key files."""
        _zip(docs / "b.zip", "a.md", ".env", "id_rsa")
        coll.add_paths([docs / "b.zip"], key_files=True)
        _zip(docs / "b.zip", "a.md", ".env", "id_rsa", note="changed")
        data = (docs / "b.zip").read_bytes()
        text = extract.extract_bytes(data, "b.zip")
        key = str((docs / "b.zip").resolve())
        meta = json.loads((coll.dir / "meta.json").read_text("utf-8"))
        meta["docs"][key] = {"size": len(data), "chunks": 1, "mtime": 1,
                             "hash": hashlib.sha256(data).hexdigest()}
        (coll.dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (coll.dir / "chunks.jsonl").write_text(
            json.dumps({"source": key, "pos": 1, "text": text}) + "\n", encoding="utf-8")
        c = Collection("kb", base=coll.dir.parent, cache=False)
        c.resync()
        assert _left(c) == {"b.zip": [".env"]} and "id_rsa changed" in _text(c)

    @pytest.mark.parametrize("upload", [False, True])
    def test_a_reading_with_an_older_choice_is_not_used(self, coll, docs, upload):
        """The first add reads the archive before the lock; the owner adds its key
        file meanwhile; the first add must not write its reading over it."""
        with zipfile.ZipFile(docs / "b.zip", "w") as z:
            z.writestr("id_rsa", FAKE + "id_rsa")
            z.writestr("real.png", b"\x89PNG\r\n\x1a\n" + b"0" * 20)
        reading, go_on = threading.Event(), threading.Event()

        def describe(_data, _mime):
            reading.set()
            assert go_on.wait(20)
            return "a picture"

        def add(c, **kw):
            if upload:
                c.add_uploads([{"filename": "b.zip", "data": (docs / "b.zip").read_bytes()}], **kw)
            else:
                c.add_paths([docs / "b.zip"], **kw)

        slow = threading.Thread(target=add, args=[Collection("kb", base=coll.dir.parent)],
                                kwargs={"describe_image_fn": describe, "force": True})
        slow.start()
        assert reading.wait(20)
        add(coll, key_files=True)
        go_on.set()
        slow.join(20)
        coll._load(use_cache=False)
        assert f"{FAKE}id_rsa" in _text(coll) and "a picture" in _text(coll)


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

    @pytest.mark.parametrize("where", ["folder", "archive"])
    def test_an_owners_run_elsewhere_does_not_use_up_what_another_key_met(
            self, coll, docs, owner, other, where):
        _zip(docs / "b.zip", "a.md")
        coll.add_paths([docs], policy=owner)
        if where == "folder":
            (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        else:
            _zip(docs / "b.zip", "a.md", "new.pem")
        coll.resync(policy=other)
        assert coll.add_paths([docs / "notes.md"], policy=owner)["new_left_out_keys"] is False
        assert coll.resync(policy=owner)["new_left_out_keys"] is True
        assert coll.resync(policy=owner)["new_left_out_keys"] is False

    @pytest.mark.parametrize("gone", [False, True])
    def test_one_the_owner_added_or_removed_meanwhile_is_not_told(
            self, coll, docs, owner, other, gone):
        coll.add_paths([docs], policy=owner)
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        coll.resync(policy=other)
        if gone:
            (docs / "new.pem").unlink()
        else:
            coll.add_paths([docs / "new.pem"], policy=owner)
        assert coll.resync(policy=owner)["new_left_out_keys"] is False

    def test_a_refused_run_does_not_use_up_what_another_key_met(self, coll, docs, owner, other):
        def embed(dim):
            return lambda texts: [[1.0] * dim for _ in texts]
        _zip(docs / "b.zip", "a.md")
        coll.add_paths([docs], policy=owner, embed_fn=embed(3))
        _zip(docs / "b.zip", "a.md", "new.pem")
        coll.resync(policy=other, embed_fn=embed(3))
        (docs / "notes.md").write_text("changed", encoding="utf-8")
        with pytest.raises(ValueError, match="dim"):
            coll.resync(policy=owner, embed_fn=embed(4))
        coll._load(use_cache=False)
        assert coll.resync(policy=owner, embed_fn=embed(3))["new_left_out_keys"] is True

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

    @pytest.mark.parametrize("how", ["resync", "look"])
    def test_says_that_nothing_is_recorded_until_a_run(self, old, how):
        assert old.left_out()["recorded"] is False
        before = sorted(old.documents())
        getattr(old, how)()
        assert old.left_out()["recorded"] is True and set(_left(old)) == {".env", "id_rsa"}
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

    @pytest.mark.parametrize("block", ["archive_keys", "left_out", "chosen_keys", "removed"])
    def test_a_block_that_is_no_object_is_dropped(self, coll, docs, block):
        coll.add_paths([docs])
        meta = coll.dir / "meta.json"
        data = json.loads(meta.read_text("utf-8"))
        data[block] = ["x"]
        meta.write_text(json.dumps(data), encoding="utf-8")
        assert Collection.peek_detail("kb", coll.dir.parent) is not None
        c = Collection("kb", base=coll.dir.parent, cache=False)
        c.resync()
        assert set(_left(c)) == {".env", "id_rsa", "passwords.txt"}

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
        (docs / "id_rsa.bin").write_bytes(b"x")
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


class TestLocalmsOwnFiles:
    """The files of localm's data folder that hold keys count as key files there,
    and one of the same name elsewhere does not."""

    OWN = ("config.json", "config.json.bak", "config.json.12.34.tmp", "sessions.json",
           "auth.kdf.json", "model_source_credentials.json", "jobs/jobs.json", "run/1.json")

    @pytest.fixture
    def home(self, docs, monkeypatch):
        home = docs / "data"
        monkeypatch.setenv("LOCALM_HOME", str(home))
        for n in (*self.OWN, "registry.json", "prompts.json"):
            (home / n).parent.mkdir(parents=True, exist_ok=True)
            (home / n).write_text(json.dumps({"printer": f"OWNSECRET {n}"}), encoding="utf-8")
        (docs / "config.json").write_text('{"printer": "a project"}', encoding="utf-8")
        return home

    def test_they_are_listed_for_the_owner_and_theirs_to_choose(self, coll, docs, home):
        coll.add_paths([docs])
        assert {"config.json", "registry.json", "prompts.json"} <= _names(coll)
        listed = {Path(k["path"]).relative_to(home.resolve()).as_posix()
                  for k in coll.left_out()["keys"] if "data" in Path(k["path"]).parts}
        assert listed == set(self.OWN)
        coll.add_paths([home / "sessions.json"])
        assert coll.query("OWNSECRET sessions")
        assert "OWNSECRET sessions" not in str(coll.open_view().query("printer", k=20))
        assert "a project" in str(coll.open_view().query("printer", k=20))

    def test_one_an_older_version_indexed_is_only_the_owners(self, coll, docs, home):
        coll.add_paths([docs, home / "sessions.json"])
        meta = coll.dir / "meta.json"
        data = json.loads(meta.read_text(encoding="utf-8"))
        marked = [d for d in data["docs"].values() if d.pop("key_file", None)]
        assert len(marked) == 1
        meta.write_text(json.dumps(data), encoding="utf-8")
        old = Collection("kb", base=coll.dir.parent)
        assert "OWNSECRET sessions" in str(old.query("printer", k=20))
        found = str(old.open_view().query("printer", k=20))
        assert "OWNSECRET sessions" not in found and "a project" in found

    def test_another_key_gets_none(self, coll, docs, home, other):
        coll.add_paths([docs], policy=other)
        assert not [n for n in self.OWN if f"OWNSECRET {n}" in _text(coll)]
        for n in self.OWN:
            with pytest.raises(ConfinementError) as e:
                coll.add_paths([home / n], policy=other)
            assert e.value.reason == "secret_file"

    def test_a_copy_of_the_saved_keys_counts_anywhere(self, coll, docs):
        (docs / "model_source_credentials.json.bak").write_text("{}", encoding="utf-8")
        coll.add_paths([docs])
        assert "model_source_credentials.json.bak" in _left(coll)

    def test_in_an_archive_of_a_data_folder(self, coll, docs):
        _zip(docs / "b.zip", "old/config.json", "old/registry.json", "old/jobs/jobs.json",
             "project/config.json", "project/sessions.json")
        coll.add_paths([docs / "b.zip"])
        assert _left(coll)["b.zip"] == ["old/config.json", "old/jobs/jobs.json"]
        assert "project/config.json" in _text(coll)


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


class TestRemoved:
    """A document that was removed stays out of its folder until the file itself is named."""

    @pytest.fixture
    def out(self, coll, docs):
        """Everything in *docs* is added, then notes.md, .env and box.zip are removed."""
        _zip(docs / "box.zip", "a.md", "id_rsa")
        (docs / "plan.md").write_text("plan", encoding="utf-8")
        coll.add_paths([docs], key_files=True)
        for n in ("notes.md", ".env", "box.zip"):
            assert coll.remove_doc(str((docs / n).resolve()))
        return coll

    @staticmethod
    def _out(coll) -> set:
        return {Path(p).name for p in coll.left_out()["removed"]}

    @pytest.mark.parametrize("how", ["add", "force", "key_files", "resync", "look", "other", "repair"])
    def test_no_run_over_the_folder_takes_it_in(self, out, docs, other, how):
        known = [d for d in out.documents()]
        run = {"add": lambda: out.add_paths([docs]), "force": lambda: out.add_paths([docs], force=True),
               "key_files": lambda: out.add_paths([docs], key_files=True),
               "resync": out.resync, "look": out.look, "other": lambda: out.add_paths([docs], policy=other),
               "repair": lambda: out.add_paths(known, force=True, known_only=True)}[how]
        res = run()
        assert _names(out) == {"plan.md", "id_rsa", "passwords.txt"}
        assert self._out(out) == {"notes.md", "box.zip"} and set(_left(out)) == {".env"}
        if how not in ("look", "repair"):
            assert {Path(p).name for p in res["stay_out"]} == {"notes.md", "box.zip"}

    def test_nor_does_the_folder_above_when_it_is_added_later(self, coll, docs):
        (docs / "sub" / "deep.md").write_text("deep", encoding="utf-8")
        coll.add_paths([docs / "sub"])
        coll.remove_doc(str((docs / "sub" / "deep.md").resolve()))
        coll.add_paths([docs])
        assert _names(coll) == {"notes.md"} and self._out(coll) == {"deep.md"}

    def test_naming_the_file_takes_it_in_for_good(self, out, docs):
        out.add_paths([docs / "notes.md", docs / "box.zip", docs / ".env"])
        assert {"notes.md", "box.zip", ".env"} <= _names(out) and self._out(out) == set()
        assert _left(out) == {"box.zip": ["id_rsa"]} and f"{FAKE}id_rsa" not in _text(out).replace(
            (docs / "sub" / "id_rsa").read_text("utf-8"), "")
        out.resync()
        assert {"notes.md", "box.zip", ".env"} <= _names(out)

    def test_a_folder_named_with_a_removed_file_in_it(self, out, docs):
        res = out.add_paths([docs, docs / "notes.md"])
        assert "notes.md" in _names(out) and [Path(p).name for p in res["stay_out"]] == ["box.zip"]

    def test_a_repair_follows_a_folder_that_was_moved(self, coll, docs):
        """A link stands in its old place, so the file has another path than the document."""
        coll.add_paths([docs / "notes.md"])
        docs.rename(docs.parent / "moved")
        try:
            docs.symlink_to(docs.parent / "moved", target_is_directory=True)
        except OSError:
            pytest.skip("no right to make a link here")
        (docs / "notes.md").write_text("printer after the move", encoding="utf-8")
        coll.add_paths(coll.documents(), force=True, known_only=True)
        assert "after the move" in _text(coll)

    def test_a_file_removed_while_a_repair_waits_stays_out(self, coll, docs):
        coll.add_paths([docs])
        known = coll.documents()
        coll.remove_doc(str((docs / "notes.md").resolve()))
        coll.add_paths(known, force=True, known_only=True)
        assert _names(coll) == set() and self._out(coll) == {"notes.md"}

    def test_while_it_is_not_on_the_disk_it_is_not_listed_but_stays_out(self, out, docs):
        text = (docs / "notes.md").read_text("utf-8")
        (docs / "notes.md").unlink()
        out.look()
        assert self._out(out) == {"box.zip"}
        (docs / "notes.md").write_text(text + " changed", encoding="utf-8")
        out.resync()
        assert "notes.md" not in _names(out) and self._out(out) == {"notes.md", "box.zip"}

    def test_a_folder_that_is_away_changes_nothing(self, out, docs):
        docs.rename(docs.parent / "away")
        out.resync()
        assert self._out(out) == {"notes.md", "box.zip"}
        (docs.parent / "away").rename(docs)
        out.resync()
        assert "notes.md" not in _names(out)

    def test_a_removed_folder_that_comes_back_is_new(self, out, docs):
        root = str(docs.resolve())
        docs.rename(docs.parent / "away")
        out.remove_gone(list(out.documents()), [root])
        (docs.parent / "away").rename(docs)
        out.add_paths([docs])
        assert {"notes.md", "box.zip", "plan.md"} <= _names(out)

    def test_a_document_an_older_version_took_in_again_is_one(self, out, docs):
        key = str((docs / "notes.md").resolve())
        record = out._meta["removed"][key]
        out.add_paths([docs / "notes.md"])
        out._meta["removed"][key] = record
        out._save_meta()
        assert self._out(out) == {"box.zip"}
        out.resync()
        assert "notes.md" in _names(out) and key not in out._meta["removed"]

    def test_an_upload_is_not_recorded(self, coll):
        coll.add_uploads([{"filename": "a.txt", "data": b"apple"}])
        coll.remove_doc("upload:a.txt")
        assert "removed" not in coll._meta

    def test_a_key_file_by_a_link_is_one_again(self, coll, docs, linked):
        coll.add_paths([docs, linked / ".env"])
        coll.remove_doc(str((docs / "dev-config").resolve()))
        (linked / ".env").unlink()
        coll.resync()
        assert self._out(coll) == {"dev-config"}
        coll.add_paths([docs / "dev-config"])
        assert coll.query("SECRETVAL") and not coll.open_view().query("SECRETVAL")

    def test_another_key_reads_no_name_and_no_number(self, app, docs):
        _post(app, "owner", "add", paths=[str(docs)], embed=False)
        app.state.client.post("/api/rag/collections/kb/remove-doc", headers=app.state.owner,
                              json={"path": str((docs / "notes.md").resolve())}).raise_for_status()
        log = _post(app, "other", "add", paths=[str(docs)], embed=False)
        assert "Files removed from this collection earlier stay out." in log and "notes.md" not in log
        assert "1 file removed from this collection earlier stays out" in _post(
            app, "owner", "add", paths=[str(docs)], embed=False)
        assert [Path(p).name for p in _detail(app, "owner")["left_out"]["removed"]] == ["notes.md"]


class TestSentToo:
    """A key that sends exactly what the collection has as the owner's finds it."""

    @staticmethod
    def _finds(coll, who, text="swordfish"):
        return bool(Collection("kb", base=coll.dir.parent).open_view(who).query(text))

    @staticmethod
    def _send(coll, who, data=b"made up swordfish", name="secrets.json", **kw):
        said = []
        coll.add_uploads([{"filename": name, "data": data}], owner=False, sender=who,
                         on_progress=lambda t="", **_: said.append(t), **kw)
        return said[-1]

    @pytest.fixture
    def owners(self, coll):
        coll.add_uploads([{"filename": "secrets.json", "data": b"made up swordfish"}])
        return coll

    @pytest.mark.parametrize("force", [False, True])
    def test_only_the_key_that_sent_it(self, owners, force):
        assert not self._finds(owners, "k1")
        said = self._send(owners, "k1", force=force)
        assert force or said == "skip secrets.json (unchanged; searches with this key find it now)"
        assert [self._finds(owners, w) for w in ("k1", "k2", None)] == [True, False, False]
        self._send(owners, "k2", force=force)
        assert [self._finds(owners, w) for w in ("k1", "k2", "k3", None)] == [True, True, False, False]

    def test_other_content_opens_nothing_and_ends_it(self, owners):
        self._send(owners, "k1")
        owners.add_uploads([{"filename": "secrets.json", "data": b"made up marlin"}])
        assert not self._finds(owners, "k1", "marlin")
        self._send(owners, "k1", b"made up marlin, nearly")
        assert not self._finds(owners, "k1", "swordfish") and self._finds(owners, "k1", "nearly")

    def test_an_open_one_stays_open(self, coll):
        self._send(coll, "k1")
        assert self._send(coll, "k2") == "indexed secrets.json (1 chunk)", "each key has its own"
        docs = coll._meta["docs"]
        assert self._finds(coll, "k3") and {d.get("by") for d in docs.values()} == {"k1", "k2"}
        assert not any("sent_by" in d for d in docs.values()) and "upload:secrets.json" not in docs

    @pytest.mark.parametrize("force", [False, True])
    def test_an_archive_with_its_key_files(self, coll, tmp_path, force):
        data = _zip(tmp_path / "b.zip", "a.md", "server.pem").read_bytes()
        coll.add_uploads([{"filename": "b.zip", "data": data}], key_files=True)
        self._send(coll, "k1", data, "b.zip", force=force)
        assert self._finds(coll, "k1", "server.pem") and not self._finds(coll, "k2", "a.md")

    @pytest.mark.parametrize("force", [False, True])
    def test_an_archive_without_them_stays_as_it_is(self, coll, tmp_path, force):
        data = _zip(tmp_path / "b.zip", "a.md", "server.pem").read_bytes()
        coll.add_uploads([{"filename": "b.zip", "data": data}])
        said = self._send(coll, "k1", data, "b.zip", force=force)
        assert force or "its files that look like keys are not in this collection" in said
        assert f"{FAKE}server.pem" not in _text(coll) and self._finds(coll, "k2", "a.md")

    def test_a_damaged_list_of_senders_opens_nothing(self, owners):
        for bad in ("k1", {"k1": 1}, 7, None):
            owners._meta["docs"]["upload:secrets.json"]["sent_by"] = bad
            owners._save_meta()
            assert not self._finds(owners, "k1") and not self._finds(owners, None)

    def test_over_the_routes_no_answer_holds_a_key(self, app):
        import base64
        files = [{"filename": "secrets.json", "content_b64": base64.b64encode(b"made up swordfish").decode()}]
        _post(app, "owner", "upload", files=files, embed=False)
        _open_document(app)
        assert [d["path"] for d in _detail(app, "other")["docs"]] == ["upload:open.md"]
        assert "find it now" in _post(app, "other", "upload", files=files, embed=False)
        assert _post(app, "other", "query", query="swordfish")["hits"]
        assert [d["path"] for d in _detail(app, "other")["docs"]] == ["upload:open.md", "upload:secrets.json"]
        assert "sent_by" not in json.dumps(_detail(app, "other"))
        assert _detail(app, "owner")["docs"][1]["sent_by"] == 1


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

    @pytest.mark.parametrize("matrix", [True, False])
    def test_with_vectors(self, mixed, monkeypatch, matrix):
        """With the matrix numpy makes of them, where it is installed, and without."""
        from localm.rag import store
        if not matrix:
            monkeypatch.setattr(store, "_numpy", None)

        def embed(texts):
            return [[1.0, float("hunter2" in t), float("room" in t)] for t in texts]
        mixed.reembed(embed_fn=embed)
        c = Collection("kb", base=mixed.dir.parent)
        for _ in range(2):       # built, then taken from the cache
            view = c.open_view()
            has_matrix = c._norm_matrix is not None
            assert has_matrix is (store._numpy is not None)
            assert len(view._vectors) == len(view._chunks)
            assert len(view._norm_matrix if has_matrix else view._vectors) == len(view._chunks)
            assert ".env" not in self._found(view, "hunter2", embed_fn=embed)
            assert next(iter(self._found(view, "room", embed_fn=embed))) == "notes.md"
            c = Collection("kb", base=mixed.dir.parent)
        assert ".env" in self._found(c, "hunter2", embed_fn=embed)

    def test_a_damaged_meta_opens_nothing(self, mixed):
        (mixed.dir / "meta.json").write_text("{broken", encoding="utf-8")
        found = self._found(Collection("kb", base=mixed.dir.parent, cache=False).open_view())
        assert not {".env", "b.zip", "id_rsa"} & set(found)

    def test_the_shared_index_scores_like_one_of_its_own(self):
        from localm.rag.bm25 import BM25
        texts = ["red printer room", "printer hunter2 secret", "blue room room", "", "printer printed"]
        keep = [0, 2, 4]
        shared, own = BM25(texts).visible(keep), BM25([texts[i] for i in keep])
        for q in ("printer room", "hunter2", "print red printer", "blue room hunter2"):
            assert shared.scores(q) == own.scores(q)
            for name in ("coverage", "matched_terms"):
                assert getattr(shared, name)(q, [0, 1, 2]) == getattr(own, name)(q, [0, 1, 2])
            assert shared.unindexed_terms(q) == own.unindexed_terms(q)
            assert shared.held_terms(q) == own.held_terms(q)
            assert shared.shares_phrase(q, texts[0]) == own.shares_phrase(q, texts[0])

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
            return "\n".join(e.get("text", "") for e in job._history)
        time.sleep(0.02)
    raise AssertionError("job still running")


def _open_document(app):
    """A document every key is shown, so that the collection is there for them."""
    import base64
    _post(app, "owner", "upload", embed=False, files=[
        {"filename": "open.md", "content_b64": base64.b64encode(b"for everybody").decode()}])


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
        _post(app, "owner", "add", paths=listed, key_files=True, embed=False)
        d = _detail(app, "owner")
        assert d["left_out"]["keys"] == [] and d["n_docs"] == 5

    def test_the_owners_job_gives_the_page_the_names(self, app, docs):
        _post(app, "owner", "add", paths=[str(docs)], embed=False)
        events = [e for j in app.state.jobs._jobs.values() for e in j._history
                  if e["type"] == "left_out"]
        assert events[0]["keys"] == _detail(app, "owner")["left_out"]["keys"] != []

    def test_look_is_the_owners(self, app, docs):
        _post(app, "owner", "add", paths=[str(docs)], embed=False)
        (docs / "later.pem").write_text(FAKE, encoding="utf-8")
        assert "4 files that look like keys" in _post(app, "owner", "look")
        d = _detail(app, "owner")
        assert len(d["left_out"]["keys"]) == 4 and d["n_docs"] == 1
        _post(app, "other", "look", 403)
        assert app.state.client.post("/api/rag/collections/nope/look",
                                     headers=app.state.owner).status_code == 404

    @pytest.mark.parametrize("path", ["add", "repair", "upload"])
    def test_another_keys_job_has_no_name_and_no_number(self, app, docs, path):
        import base64
        z = _zip(docs / "b.zip", "a.md", "id_rsa", "x.pem")
        _post(app, "owner", "add", paths=[str(docs)], key_files=True, embed=False)
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        body = {"add": {"paths": [str(docs)], "embed": False, "reindex": True, "confirm": True},
                "repair": {"embed": False, "confirm": True},
                "upload": {"files": [{"filename": "u.zip", "content_b64":
                                      base64.b64encode(z.read_bytes()).decode()}],
                           "embed": False}}[path]
        log = _post(app, "other", path, **body)
        events = [e["type"] for j in app.state.jobs._jobs.values() for e in j._history]
        assert "left_out" not in events
        for name in ("b.zip", "new.pem", "x.pem", ".env", "passwords.txt", "id_rsa"):
            assert name not in log
        assert "not read again" not in log
        assert not re.search(r"\d+ files? (with|that look)", log)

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
        d = _detail(app, "other")
        assert "left_out" not in d and {k for doc in d["docs"] for k in doc} == {"path", "chunks", "own"}
        _post(app, "other", "add", 403, paths=[str(docs)], key_files=True)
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

    def test_a_link_the_owner_names_stays_closed_to_another_key(self, app, linked):
        _post(app, "owner", "add", paths=[str(linked / ".env")], embed=False)
        _open_document(app)
        assert _post(app, "owner", "query", query="SECRETVAL")["hits"]
        assert _post(app, "other", "query", query="SECRETVAL")["hits"] == []

    def test_another_key_may_not_index_the_collections_themselves(self, app, docs, tmp_path):
        _post(app, "owner", "add", paths=[str(docs)], key_files=True, embed=False)
        own = tmp_path / ".localm" / "rag"
        spelled = [Path(str(own).replace("rag", "RAG"))] if Path(str(own).upper()).exists() else []
        for p in (own, own / "kb", own / "kb" / "chunks.jsonl", *spelled):
            assert "Only the owner" in _post(app, "other", "add", 400, paths=[str(p)])["detail"]
        _post(app, "other", "add", paths=[str(tmp_path / ".localm")], embed=False)
        assert not [d for d in _detail(app, "owner")["docs"] if "chunks" in Path(d["path"]).name]

    def test_another_keys_repair_answers_as_without_the_owners_key_files(self, app, docs):
        _post(app, "owner", "add", paths=[str(docs / ".env")], embed=False)
        _open_document(app)
        said = _post(app, "other", "repair", 400, embed=False, confirm=True)["detail"]
        assert said.startswith("Every document in 'kb' was added via upload")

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
        (docs / ".ssh").mkdir()
        (docs / "vault.kdbx").write_bytes(b"\x03\xd9\xa2\x9a\x00\xff" * 40)
        Collection("kb").add_paths([docs / "vault.kdbx"])
        out = self._run(monkeypatch, owner="x", owner_is_owner_key=True)
        assert ".ssh" not in out and "kdbx" in out
        assert "CHANGED made up" in _text(Collection("kb"))
        assert "New files that look like keys" in out and "new.pem" not in out
        assert "New files" not in self._run(monkeypatch, owner="x", owner_is_owner_key=True)

    def test_another_keys_job_does_not_say_that_it_left_something(self, app, docs, monkeypatch):
        from localm.plugins.builtin.jobs import runner
        _post(app, "owner", "add", paths=[str(docs), str(docs / ".env")], embed=False)
        (docs / ".env").write_text("CHANGED made up", encoding="utf-8")
        (docs / "new.pem").write_text(FAKE, encoding="utf-8")
        monkeypatch.setattr(runner, "_created_by_owner", lambda job: False)
        monkeypatch.setattr(runner, "_creator_rag_roots", lambda job: [])
        out = self._run(monkeypatch, owner="other")
        assert "CHANGED" not in _text(Collection("kb"))
        assert out.startswith("re-synced 'kb': ") and "not read again" not in out
        assert not re.search("keys|passwords|certificates|New files|new.pem", out)

    @pytest.fixture
    def gone(self, app, docs, linked):
        """The owner's notes.md, .env and dev-config, a key file by a link; all three are deleted."""
        _post(app, "owner", "add", paths=[str(docs / n) for n in ("notes.md", ".env", "link/.env")], embed=False)
        for n in ("notes.md", ".env", "dev-config"):
            (docs / n).unlink()
        return app

    @pytest.mark.parametrize("owner", [True, False])
    def test_the_result_names_missing_key_files_only_to_the_owner(self, gone, monkeypatch, owner):
        from localm.plugins.builtin.jobs import runner
        monkeypatch.setattr(runner, "_created_by_owner", lambda job: owner)
        monkeypatch.setattr(runner, "_creator_rag_roots", lambda job: [])
        for out in (self._run(monkeypatch, owner="x"), self._run(monkeypatch, owner="x")):
            assert f"{3 if owner else 1} document(s) are no longer on disk" in out and "notes.md" in out
            assert (".env" in out, "dev-config" in out) == (owner, owner) and "not listed here" not in out
            assert ("3 chunks over" in out) == owner and ("chunk" in out) == owner

    def test_nor_do_the_lists_and_a_repair(self, gone):
        Collection("kb").resync()
        c = gone.state.client
        for who, n in (("owner", 3), ("other", 1)):
            head = getattr(gone.state, who)
            row = c.get("/api/rag/collections", headers=head).json()["collections"][0]
            d = _detail(gone, who)
            for told in (row, d):
                assert (told["n_docs"], told["n_missing"], told["n_chunks"]) == (n, n, n)
            assert len(d["docs"]) == n and "docs" not in row
            assert len(c.get("/api/rag/collections/kb/gone", headers=head).json()["docs"]) == n
            log = _post(gone, who, "repair", embed=False, confirm=True)
            assert "notes.md" in log and ("dev-config" in log) == (who == "owner")

    def test_no_number_in_another_keys_job_counts_them(self, app, docs, linked):
        import base64
        _post(app, "owner", "add", paths=[str(docs / n) for n in ("notes.md", ".env", "link/.env")], embed=False)
        up = {"files": [{"filename": "a.txt", "content_b64": base64.b64encode(b"apple").decode()}], "embed": False}
        for who in ("owner", "other"):
            for path, body in (("add", {"paths": [str(docs / "notes.md")], "embed": False}), ("upload", up),
                               ("repair", {"embed": False, "confirm": True})):
                log = _post(app, who, path, **body)
                assert ("chunks total" in log) == (who == "owner"), log
        job = list(app.state.jobs._jobs.values())[-1]
        assert {e["total"] for e in job._history if e.get("total")} == {1}, "the repair of the other key reads one file"

    @pytest.mark.parametrize("block, value", [("docs", {"x": "no record"}), ("archive_keys", {"x": 7}), ("left_out", {"x": []})])
    def test_one_damaged_record_ends_no_list(self, app, docs, block, value):
        _post(app, "owner", "add", paths=[str(docs / "notes.md")], embed=False)
        meta = Collection("kb").dir / "meta.json"
        data = json.loads(meta.read_text("utf-8"))
        data[block] = {**data.get(block, {}), **value}
        meta.write_text(json.dumps(data), encoding="utf-8")
        for who in ("owner", "other"):
            assert app.state.client.get("/api/rag/collections", headers=getattr(app.state, who)).status_code == 200
            assert [Path(d["path"]).name for d in _detail(app, who)["docs"]] == ["notes.md"]

    def test_a_pgp_key_counts_wherever_it_comes_from(self, app, docs):
        pgp = "-----BEGIN PGP PRIVATE KEY BLOCK-----\nMADE UP, NOT A KEY"
        (docs / "own.asc").write_text(pgp, encoding="utf-8")
        Collection("kb").add_paths([docs / "own.asc"])
        Collection("kb").add_uploads([{"filename": "sent.asc", "data": pgp.encode()},
                                      {"filename": "guide.asc", "data": b"= A guide\n\ntext"}])
        assert {Path(d["path"]).name: d.get("only_for_owner") for d in _detail(app, "owner")["docs"]} == {
            "own.asc": "key", "upload:sent.asc": "key", "upload:guide.asc": None}
        assert [d["path"] for d in _detail(app, "other")["docs"]] == ["upload:guide.asc"]


class TestReasons:
    """The page knows every reason by its English text and names no command."""

    def _page(self):
        import re
        import localm
        src = (Path(localm.__file__).parent / "plugins/gui/static/app/i18n-en.js").read_text("utf-8")
        found = re.findall(r'^  "knowledge\.reason\.\w+": (".*"),$', src, re.MULTILINE)
        return [json.loads(text) for text in found]

    def test_every_reason_is_on_the_page(self):
        import re
        from localm.rag._store import indexing, leftout
        reasons = [v for m in (extract, indexing, leftout) for n, v in vars(m).items()
                   if n.endswith("_REASON") and isinstance(v, str)]
        reasons += [*indexing._REFUSED_REASONS.values(), extract.binary_skip_reason(".mp4"),
                    extract.binary_skip_reason(""), indexing.runtime_dir_reason("/x/runtimes"),
                    indexing.skip_dir_reason(".git"), indexing.credential_dir_reason(".ssh")]
        for name, data in (("a.txt", b"\x89PNG\r\n\x1a\n" + bytes(40)), ("b.md", b""),
                           ("c.html", b"<p></p>")):
            with pytest.raises(extract.NoTextToIndex) as e:
                extract.extract_bytes(data, name)
            reasons.append(e.value.reason)
        assert len(reasons) > 18
        known = [re.sub(r"\\{\w+\\}", ".+", re.escape(text)) for text in self._page()]
        assert [r for r in reasons if not any(re.fullmatch(k, r) for k in known)] == []

    def test_no_reason_names_a_command(self):
        for text in self._page():
            assert "pip " not in text and "localm " not in text and "=" not in text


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
