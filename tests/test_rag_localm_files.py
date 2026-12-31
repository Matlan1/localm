# SPDX-License-Identifier: AGPL-3.0-or-later
"""What LocaLM writes for itself, chats, logs and the rest of its data folder, is added to
Knowledge and found there by the owner only; a key adds what is its own."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from localm import auth, runtime_location
from localm.media.gallery import own_data_file
from localm.models_folder import DATA_DIRS
from localm.rag._store.leftout import only_owner_is_told
from localm.rag.store import Collection, ConfinementError, confine_index_path, indexing_policy

FILES = {"chats/c1.json": "zirconium", "sessions/s.jsonl": "vanadium", "logs/today.log": "tantalum",
         "memory/m.md": "tungsten", "uploads/u.txt": "rhodium", "gui_images/a.png.json": "iridium",
         "gui_images/b.png.json": "osmium", "skills/s.md": "ruthenium"}
OWN = {"my own/note.txt": "palladium"}


@pytest.fixture
def home(tmp_path, monkeypatch):
    import localm.config as cfg
    data = tmp_path / "data"
    monkeypatch.setenv("LOCALM_HOME", str(data))
    monkeypatch.setattr(cfg, "HOME_DIR", data)
    monkeypatch.setattr(cfg, "CONFIG_FILE", data / "config.json")
    (tmp_path / "install").mkdir()
    monkeypatch.setattr(runtime_location, "install_root", lambda: tmp_path / "install")
    for rel, word in {**FILES, **OWN}.items():
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(f"Something about {word}.", encoding="utf-8")
    return data


def _key(scopes, **kw):
    made = auth.create_key("k", scopes, allow_privileged=True, **kw)
    return auth.key_hash_of(made["id"])


def _policy(folder, **kw):
    policy = indexing_policy(**kw)
    if not policy.get("key_scoped"):
        policy["allowed"] = [folder]
    return policy


def _add(name, home, sender=None, roots=None):
    policy = _policy(home, owner=sender is None, own_file=own_data_file(sender), key_roots=roots)
    collection = Collection(name)
    result = collection.add_paths(roots or [str(home)], policy=policy, sender=sender)
    return collection, result


def _found(name, sender):
    view = Collection(name) if sender is None else Collection(name).open_view(sender)
    return {w for w in {**FILES, **OWN}.values() if any(w in h["text"] for h in view.query(w, k=5))}


def _listed(name, sender):
    return {Path(d["path"]).name for d in Collection(name).detail(sender=sender)["docs"]}


def test_a_key_adds_and_finds_none_of_them(home):
    key = _key(["rag"])
    _, result = _add("mine", home, key)
    assert result["localm_files_left"] is True
    assert _found("mine", key) == {"palladium"}
    assert _found("mine", None) == {"palladium"}


def test_a_key_that_names_one_is_refused(home):
    key = _key(["rag"])
    for rel in FILES:
        with pytest.raises(ConfinementError) as refused:
            confine_index_path(home / rel, _policy(home, own_file=own_data_file(key)))
        assert refused.value.reason == "secret_file", rel


@pytest.mark.parametrize("name", sorted(DATA_DIRS - {"models"}))
def test_every_folder_localm_makes_is_closed_and_another_is_not(home, name):
    policy = _policy(home, own_file=own_data_file(_key(["rag"])))
    for folder, open_ in ((name, False), (f"{name} of mine", True)):
        path = home / folder / "inside" / "x.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
        try:
            confine_index_path(path, policy)
            taken = True
        except ConfinementError:
            taken = False
        assert taken is open_, path


def test_another_key_finds_none_of_what_the_owner_added(home):
    key = _key(["rag"])
    collection, result = _add("shared", home)
    assert "localm_files_left" not in result
    assert _found("shared", None) == {*FILES.values(), "palladium"}
    assert _found("shared", key) == {"palladium"}
    assert _listed("shared", key) == {"note.txt"}
    marks = {Path(d["path"]).name: d.get("only_for_owner") for d in collection.detail()["docs"]}
    assert marks["c1.json"] == marks["today.log"] == "localm" and marks["note.txt"] is None


def test_what_a_key_added_of_them_before_is_closed_to_it(home):
    """A collection made before: the entry says who added the chat, not that it is that key's."""
    key = _key(["rag"])
    collection, _ = _add("old", home)
    for entry in collection._meta["docs"].values():
        entry["by"] = key
    collection._save()
    assert _found("old", key) == {"palladium"}


def test_a_key_adds_and_finds_what_is_its_own(home):
    media, setter = _key(["rag", "image"]), _key(["rag", "config:write"])
    (home / "gallery_index").mkdir()
    (home / "gallery_index" / "image.json").write_text(
        json.dumps({"a.png": media, "b.png": setter}), encoding="utf-8")
    _add("m", home, media)
    _add("s", home, setter)
    assert _found("m", media) == {"palladium", "iridium"}
    assert _found("s", setter) == {"palladium", "osmium", "rhodium"}
    assert _found("m", setter) == {"palladium"}, "another key's picture settings"
    assert _found("m", None) == {"palladium", "iridium"}


def test_the_key_s_own_stays_its_own_when_the_owner_reads_the_changed_file(home):
    setter = _key(["rag", "config:write"])
    _add("s", home, setter)
    (home / "uploads" / "u.txt").write_text("Now rhodium and more.", encoding="utf-8")
    _add("s", home)
    assert "rhodium" in _found("s", setter)


def test_a_key_gets_its_own_in_a_collection_where_the_owner_added_it(home):
    setter = _key(["rag", "config:write"])
    _add("s", home)
    assert _found("s", setter) == {"palladium"}
    _add("s", home, setter)
    assert _found("s", setter) == {"palladium", "rhodium"}


def test_an_unreadable_list_of_owners_opens_no_picture(home):
    media = _key(["rag", "image"])
    (home / "gallery_index").mkdir()
    (home / "gallery_index" / "image.json").write_text("{", encoding="utf-8")
    _add("m", home, media)
    assert _found("m", media) == {"palladium"}


def test_a_folder_in_there_that_the_key_was_given_counts(home):
    given = _key(["rag"], rag_roots=[str(home / "skills")])
    _add("g", home, given, [str(home / "skills")])
    assert _found("g", given) == {"ruthenium"}


def test_a_folder_above_that_the_key_was_given_opens_none(home):
    given = _key(["rag"], rag_roots=[str(home.parent)])
    _add("g", home, given, [str(home.parent)])
    assert _found("g", given) == {"palladium"}


def test_the_names_of_the_files_left_out_are_not_told_to_the_key(home):
    (home / "gui_images" / "secret name.mp4").write_bytes(b"\0")
    _, result = _add("mine", home, _key(["rag"]))
    assert result["not_indexed"] == [] and "refused" not in result
    assert only_owner_is_told(str(home / "chats" / "c1.json"), set())


def test_a_removed_one_is_not_kept_as_a_file_with_credentials(home):
    collection, _ = _add("shared", home)
    path = next(d["path"] for d in collection.detail()["docs"] if d["path"].endswith("c1.json"))
    assert collection.remove_doc(path)
    left = Collection("shared").left_out()
    assert left["keys"] == [] and left["removed"] == [path]
    assert "key_file" not in Collection("shared")._meta["removed"][path]
