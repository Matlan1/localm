# SPDX-License-Identifier: AGPL-3.0-or-later
"""What LocaLM writes for itself, chats, logs and the rest of its data folder, is added to
Knowledge and found there by the owner only; a key adds what is its own."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from localm import auth, runtime_location
from localm.media import gallery
from localm.models_folder import DATA_DIRS, set_data_file_owners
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
    set_data_file_owners(gallery.DataFileOwners)
    for rel, word in {**FILES, **OWN}.items():
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(f"Something about {word}.", encoding="utf-8")
    return data


def _galleries(home, **owners):
    """The list of who made which picture: a=KEY for a.png."""
    (home / "gallery_index").mkdir(exist_ok=True)
    (home / "gallery_index" / "image.json").write_text(
        json.dumps({f"{name}.png": key for name, key in owners.items()}), encoding="utf-8")


def _key(scopes, **kw):
    made = auth.create_key("k", scopes, allow_privileged=True, **kw)
    return auth.key_hash_of(made["id"])


def _policy(folder, **kw):
    policy = indexing_policy(**kw)
    if not policy.get("key_scoped"):
        policy["allowed"] = [folder]
    return policy


def _add(name, home, sender=None, roots=None):
    policy = _policy(home, owner=sender is None, sender=sender, key_roots=roots)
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
            confine_index_path(home / rel, _policy(home, sender=key))
        assert refused.value.reason == "secret_file", rel


@pytest.mark.parametrize("name", sorted(DATA_DIRS - {"models"} | {"plugin-data", "toolchains"}))
def test_every_folder_localm_makes_is_closed_and_another_is_not(home, name):
    policy = _policy(home, sender=_key(["rag"]))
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


def test_of_what_a_key_added_before_only_its_own_stays_open_to_it(home):
    """A collection made by a version that let the key add everything."""
    key = _key(["rag", "image"])
    _galleries(home, a=key)
    collection, _ = _add("old", home)
    for entry in collection._meta["docs"].values():
        entry["by"] = key
    collection._save()
    assert _found("old", key) == {"palladium", "iridium"}
    assert _listed("old", key) == {"note.txt", "a.png.json"}


def test_a_key_adds_and_finds_what_is_its_own(home):
    media, setter = _key(["rag", "image"]), _key(["rag", "config:write"])
    _galleries(home, a=media, b=setter)
    _add("m", home, media)
    _add("s", home, setter)
    assert _found("m", media) == {"palladium", "iridium"}
    assert _found("s", setter) == {"palladium", "osmium", "rhodium"}
    assert _found("m", setter) == {"palladium"}, "another key's picture settings"
    assert _found("m", None) == {"palladium", "iridium"}


def test_a_key_that_loses_the_right_finds_its_uploads_no_more(home):
    made = auth.create_key("k", ["rag", "config:write"], allow_privileged=True)
    setter = auth.key_hash_of(made["id"])
    _add("s", home, setter)
    assert _found("s", setter) == {"palladium", "rhodium"}
    auth.change_key(made["id"], scopes=["rag"])
    assert _found("s", setter) == {"palladium"}
    assert _listed("s", setter) == {"note.txt"}
    auth.revoke_key(made["id"])
    assert _found("s", setter) == {"palladium"}


def test_a_folder_of_the_data_folder_that_is_a_link_is_closed_too(home):
    elsewhere = home.parent / "elsewhere"
    (home / "memory").rename(elsewhere)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(elsewhere), str(home / "memory"))
    else:
        (home / "memory").symlink_to(elsewhere, target_is_directory=True)
    for path in (home / "memory" / "m.md", elsewhere / "m.md"):
        with pytest.raises(ConfinementError):
            confine_index_path(path, _policy(home.parent, sender=_key(["rag"])))
    (elsewhere.parent / "free.txt").write_text("x", encoding="utf-8")
    confine_index_path(elsewhere.parent / "free.txt", _policy(home.parent, sender=_key(["rag"])))


@pytest.mark.parametrize("name", ["registry.json", "registry.json.bak"])
def test_a_model_list_set_aside_is_closed(home, name):
    aside = home / f"{name}.unreadable-20261231-120000"
    aside.write_text("{}", encoding="utf-8")
    with pytest.raises(ConfinementError):
        confine_index_path(aside, _policy(home, sender=_key(["rag"])))


def test_a_text_stays_with_the_key_whose_file_was_read(home):
    alice, bob = _key(["rag", "image"]), _key(["rag", "image"])
    _galleries(home, a=alice)
    _add("m", home, alice)
    side = home / "gui_images" / "a.png.json"
    side.unlink()
    _galleries(home)
    assert _found("m", alice) == {"palladium", "iridium"} and "a.png.json" in _listed("m", alice)
    side.write_text("Something about osmium.", encoding="utf-8")
    _galleries(home, a=bob)
    assert _found("m", bob) == {"palladium"} and _listed("m", bob) == {"note.txt"}
    _add("m", home)
    assert _found("m", bob) == {"palladium", "osmium"} and _found("m", alice) == {"palladium"}


def test_a_file_that_changes_hands_while_it_is_read_is_nobodys(home, monkeypatch):
    from localm.rag._store import indexing
    alice, bob = _key(["rag", "image"]), _key(["rag", "image"])
    _galleries(home, a=alice)
    real = indexing.extract_text

    def read(path, *a, **kw):
        text = real(path, *a, **kw)
        if Path(path).name == "a.png.json":
            _galleries(home, a=bob, more=bob)
        return text

    monkeypatch.setattr(indexing, "extract_text", read)
    _add("m", home, alice)
    assert _found("m", None) >= {"iridium"}, "it was read"
    assert _found("m", bob) == {"palladium"}


def test_a_picture_read_with_a_model_is_its_makers_too(home):
    from PIL import Image
    alice = _key(["rag", "image"])
    _galleries(home, a=alice)
    Image.new("RGB", (8, 8)).save(home / "gui_images" / "a.png")
    Collection("m").add_paths([home], policy=_policy(home, owner=True),
                              describe_image_fn=lambda *_a, **_kw: "A photo of vanadium.")
    (home / "gui_images" / "a.png").unlink()
    _galleries(home)
    assert "a.png" in _listed("m", alice) and "vanadium" in _found("m", alice)


def test_a_revoked_key_finds_nothing_of_it(home):
    made = auth.create_key("k", ["rag", "image"])
    media = auth.key_hash_of(made["id"])
    _galleries(home, a=media)
    _add("m", home, media)
    assert _found("m", media) == {"palladium", "iridium"}
    auth.revoke_key(made["id"])
    assert _found("m", media) == {"palladium"}


def test_a_key_takes_out_the_text_of_its_deleted_file(home):
    media = _key(["rag", "image"])
    _galleries(home, a=media)
    collection, _ = _add("m", home, media)
    (home / "gui_images" / "a.png.json").unlink()
    _galleries(home)
    name = next(d["path"] for d in collection.detail(sender=media)["docs"] if d["path"].endswith("a.png.json"))
    assert collection.remove_doc(name, sender=media)
    assert _found("m", None) == {"palladium"}


def test_a_file_nobody_read_since_is_its_makers_once_it_is_added_again(home):
    media = _key(["rag", "image"])
    _add("m", home)
    _galleries(home, a=media)
    assert _found("m", media) == {"palladium"}
    _add("m", home, media)
    assert _found("m", media) == {"palladium", "iridium"}


def test_each_list_is_read_once_per_look(home, monkeypatch):
    media = _key(["rag", "image"])
    names = [f"p{n}" for n in range(30)]
    for name in names:
        (home / "gui_images" / f"{name}.png.json").write_text(f"picture {name}", encoding="utf-8")
    _galleries(home, **dict.fromkeys(names, media))
    collection, _ = _add("m", home, media)
    for entry in collection._meta["docs"].values():
        entry.pop("file_of", None)
    asked = []

    def count(where, what):
        real = getattr(where, what)
        monkeypatch.setattr(where, what, lambda *a: asked.append(what) or real(*a))

    count(auth, "grant_for_key_hash")
    count(gallery, "_read_effective")
    assert len(collection.detail(sender=media)["docs"]) == 31
    for what in ("grant_for_key_hash", "_read_effective"):
        assert 0 < asked.count(what) < 6, asked
    asked.clear()
    assert collection.open_view(media).query("picture", k=5)
    assert len(asked) < 12, asked


def test_a_key_gets_its_own_in_a_collection_where_the_owner_added_it(home):
    _add("s", home)
    assert _found("s", _key(["rag", "config:write"])) == {"palladium", "rhodium"}
    assert _found("s", _key(["rag"])) == {"palladium"}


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


def test_a_key_is_told_of_its_own_file_that_is_gone(home):
    from localm.plugins.builtin.jobs.runner import _format_rag_result
    media = _key(["rag", "image"])
    _galleries(home, a=media)
    collection, _ = _add("m", home, media)
    (home / "gui_images" / "a.png.json").unlink()
    result = collection.resync(policy=_policy(home, sender=media), sender=media)
    said = _format_rag_result("m", result, [], embedded=False, had_vectors=False)
    assert "a.png.json" in said and "c1.json" not in said


def test_a_key_is_told_of_its_own_new_file_that_could_not_be_read(home):
    from localm.plugins.builtin.jobs.runner import _format_rag_result
    media, other = _key(["rag", "image"]), _key(["rag", "image"])
    _galleries(home, a=media, empty=media, theirs=other)
    collection, _ = _add("m", home, media)
    for name in ("empty", "theirs"):
        (home / "gui_images" / f"{name}.png.json").write_text("", encoding="utf-8")
    result = collection.resync(policy=_policy(home, sender=media), sender=media)
    said = _format_rag_result("m", result, [], embedded=False, had_vectors=False)
    assert "1 skipped (nothing to index):\n  1 empty file" in said, said


def test_the_terminal_keeps_whose_a_file_is(home):
    from click.testing import CliRunner

    from localm.cli import main
    media = _key(["rag", "image"])
    _galleries(home, a=media)
    _add("m", home, media)
    (home / "gui_images" / "a.png.json").write_text("Something about iridium, changed.", encoding="utf-8")
    set_data_file_owners(None)
    ran = CliRunner().invoke(main, ["rag", "resync", "m"])
    assert ran.exit_code == 0 and "1 updated" in ran.output, ran.output
    (home / "gui_images" / "a.png.json").unlink()
    _galleries(home)
    assert _found("m", media) == {"palladium", "iridium"}


def test_a_removed_one_is_not_kept_as_a_file_with_credentials(home):
    collection, _ = _add("shared", home)
    path = next(d["path"] for d in collection.detail()["docs"] if d["path"].endswith("c1.json"))
    assert collection.remove_doc(path)
    left = Collection("shared").left_out()
    assert left["keys"] == [] and left["removed"] == [path]
    assert "key_file" not in Collection("shared")._meta["removed"][path]
