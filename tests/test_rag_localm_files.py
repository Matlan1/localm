# SPDX-License-Identifier: AGPL-3.0-or-later
"""What LocaLM writes for itself, chats, logs and the rest of its data folder, is added to
Knowledge and found there by the owner only; a key adds what is its own."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path

import pytest

from localm import auth, models_folder, runtime_location
from localm.media import gallery
from localm.models_folder import DATA_DIRS, set_data_file_owners
from localm.rag._store import leftout, places
from localm.rag._store.confine import LocalmFolders, in_index_dir, is_localm_file, is_own_secret
from localm.rag._store.leftout import only_for_owner, only_owner_is_told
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


def _link_folder(link, target):
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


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
    _link_folder(home / "memory", elsewhere)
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


# --------------------------------------------------------------------------- #
#  Asked once per folder                                                        #
# --------------------------------------------------------------------------- #

def _short(path):
    """The path with the short names Windows gives, where it gives them."""
    if sys.platform != "win32":
        return path
    import ctypes
    room = ctypes.create_unicode_buffer(600)
    return Path(room.value) if ctypes.windll.kernel32.GetShortPathNameW(str(path), room, 600) else path


def _mixed(home):
    """Paths to files of localm's own and to others, by every way there is to one."""
    outside = home.parent
    for rel in ("docs/a.txt", "docs/deep/er/b.txt", "install/.localm-update/kept/chats/k.json", "install/readme.txt",
                "data of mine/c.txt", "elsewhere/m2.md"):
        (outside / rel).parent.mkdir(parents=True, exist_ok=True)
        (outside / rel).write_text("Something of one's own.", encoding="utf-8")
    (home / "auth.json").write_text("{}", encoding="utf-8")
    shutil.rmtree(home / "memory")
    _link_folder(home / "memory", outside / "elsewhere")
    _link_folder(outside / "docs" / "way in", home)
    _link_folder(outside / "docs" / "way out", outside / "elsewhere")
    ways = [outside / "docs", outside / "install", outside / "data of mine", outside / "elsewhere", home]
    found = {Path(folder) / name for way in ways for folder, _dirs, names in os.walk(way, followlinks=True) for name in names}
    os.link(home / "chats" / "c1.json", outside / "docs" / "hard.json")
    found |= {outside / "docs" / "hard.json", home / "gone" / "x.txt", home / "chats" / "gone.json", outside / "gone" / "x.txt"}
    try:
        (outside / "docs" / "link.json").symlink_to(home / "chats" / "c1.json")
        found.add(outside / "docs" / "link.json")
    except OSError:
        pass
    found |= {_short(p) for p in found}
    return sorted(str(p) for p in found) + ["upload:a.txt", "relative.txt"]


def test_what_is_asked_once_per_folder_says_what_each_file_says_alone(home, monkeypatch):
    paths, folders = _mixed(home), LocalmFolders()
    own = [p for p in paths if not p.startswith("upload:") and (is_own_secret(p) or is_localm_file(p))]
    assert len(own) >= 15 and len(paths) - len(own) >= 10
    assert [p for p in own if not folders.hold(p)] == []
    for ordinary in ("docs/a.txt", "docs/deep/er/b.txt", "install/readme.txt", "data of mine/c.txt", "docs/hard.json", "gone/x.txt"):
        assert folders.hold(home.parent / ordinary) is False, ordinary
    monkeypatch.chdir(home)
    for relative in (os.path.join("chats", "c1.json"), os.path.join("chats", "deep", "x.json"), "auth.json"):
        assert LocalmFolders().hold(relative) is True and (is_own_secret(relative) or is_localm_file(relative)), relative
    meta = {"docs": {p: {"chunks": 1} for p in paths}}
    alone = {p for p in paths if only_for_owner(p, {}, None) in ("key", "localm")}
    assert Collection._hidden_in(meta, "a key") == alone and len(alone) >= 15


def test_a_file_that_a_link_leads_to_is_hidden_wherever_the_link_lies(home):
    docs = home.parent / "docs"
    docs.mkdir()
    (docs / "note.txt").write_text("Something about palladium.", encoding="utf-8")
    _link_folder(docs / "way in", home / "chats")
    linked = {"c1.json"}
    try:
        (docs / "today.txt").symlink_to(home / "logs" / "today.log")
        linked.add("today.log")
    except OSError:
        pass
    collection = Collection("links")
    collection.add_paths([str(docs), str(docs / "way in")], policy=_policy(home.parent, owner=True))
    assert {Path(d["path"]).name for d in collection.detail()["docs"]} == linked | {"note.txt"}
    key = _key(["rag"])
    assert _listed("links", key) == {"note.txt"} and _found("links", key) == {"palladium"}
    assert Collection.peek_detail("links", sender=key)["n_docs"] == 1


def test_each_folder_is_looked_at_once(home, monkeypatch):
    docs = home.parent / "docs"
    for n in range(40):
        (docs / f"d{n % 2}").mkdir(parents=True, exist_ok=True)
        (docs / f"d{n % 2}" / f"{n}.txt").write_text(f"paper {n}", encoding="utf-8")
    _add("many", docs)
    looked, asked = [], []
    real, why = LocalmFolders._id, leftout.only_for_owner
    monkeypatch.setattr(LocalmFolders, "_id", staticmethod(lambda f: looked.append(f) or real(f)))
    monkeypatch.setattr(leftout, "only_for_owner", lambda *a: asked.append(a[0]) or why(*a))
    key = _key(["rag"])
    assert Collection._hidden_in(Collection("many")._meta, key) == set()
    assert len(looked) == len(set(looked)) < 2 + 2 + len(docs.parents) + 2 and len(asked) == 40
    asked.clear()
    assert Collection.is_there_for("many", key) and len(asked) == 1, "the first document it is shown is enough"


def test_an_answer_is_not_kept_for_the_next_one(home):
    folder = home.parent / "docs"
    chat = folder / "chats" / "c1.json"
    chat.parent.mkdir(parents=True)
    chat.write_text("x", encoding="utf-8")
    meta = {"docs": {str(chat): {"chunks": 1}}}
    assert LocalmFolders().hold(chat) is False and not is_localm_file(chat)
    assert Collection._hidden_in(meta, "a key") == set()
    shutil.rmtree(folder)
    _link_folder(folder, home)
    assert Collection._hidden_in(meta, "a key") == {str(chat)}
    assert LocalmFolders().hold(chat) is True


def test_a_link_in_the_data_folder_that_leads_elsewhere_now_is_followed(home):
    shutil.rmtree(home / "memory")
    middle, first, second = (home.parent / name for name in ("middle", "first", "second"))
    for folder in (first, second):
        folder.mkdir()
        (folder / "m.md").write_text("x", encoding="utf-8")
    _link_folder(middle, first)
    _link_folder(home / "memory", middle)
    meta = {"docs": {str(folder / "m.md"): {"chunks": 1} for folder in (first, second)}}
    assert Collection._hidden_in(meta, "a key") == {str(first / "m.md")}
    os.rmdir(middle) if sys.platform == "win32" else middle.unlink()
    _link_folder(middle, second)
    assert Collection._hidden_in(meta, "a key") == {str(first / "m.md"), str(second / "m.md")}, "where it led before counts too"


def test_without_a_document_it_is_shown_a_collection_is_not_there(home):
    collection, _ = _add("theirs", home / "chats")
    key = _key(["rag"])
    assert not Collection.is_there_for("theirs", key) and Collection.peek_detail("theirs", sender=key) == {}
    assert not collection.is_shown_to(key) and collection.is_shown_to(None)


# --------------------------------------------------------------------------- #
#  The data folder in another place                                             #
# --------------------------------------------------------------------------- #

def _move(home, monkeypatch, how="rename"):
    """LocaLM's data folder in another place, as docs/data.md says; with "copy" the old one stays."""
    import localm.config as cfg
    new = home.parent / "moved"
    shutil.copytree(home, new) if how == "copy" else os.rename(home, new)
    monkeypatch.setenv("LOCALM_HOME", str(new))
    monkeypatch.setattr(cfg, "HOME_DIR", new)
    monkeypatch.setattr(cfg, "CONFIG_FILE", new / "config.json")
    return new


def _as_before(home):
    """The data folder *home* as a version left it that did not keep where it is."""
    for name in (models_folder.FILE, models_folder.FILE + ".bak"):
        (home / name).unlink(missing_ok=True)
    _started_again()


def _started_again():
    """What a process knows of the places is gone; the file is read again."""
    for known in (places._left, models_folder._known, models_folder._unread, models_folder._refused):
        known.clear()


def _kept(home):
    return json.loads((home / models_folder.FILE).read_text(encoding="utf-8")).get("places")


@pytest.mark.parametrize("how", ["rename", "copy"])
@pytest.mark.parametrize("kept", [True, False], ids=["kept", "moved before the update"])
def test_what_is_localms_own_stays_the_owners_after_the_data_folder_moved(home, monkeypatch, how, kept):
    key = _key(["rag"])
    (home / "registry.json").write_text("{}", encoding="utf-8")
    _add("shared", home)
    _add("chats", home / "chats")
    assert _kept(home) == {str(home): ""}
    if not kept:
        _as_before(home)
    new = _move(home, monkeypatch, how)
    (new / "chats" / "c1.json").write_text("Something about zirconium, and more of it.", encoding="utf-8")
    assert _found("shared", key) == {"palladium"} and _listed("shared", key) == {"note.txt"}
    assert _found("shared", None) == {*FILES.values(), "palladium"}
    told = Collection.peek_detail("shared", sender=key)
    assert [Path(d["path"]).name for d in told["docs"]] == ["note.txt"] and told["n_docs"] == 1
    assert not Collection.is_there_for("chats", key) and Collection.is_there_for("shared", key)
    marks = {Path(d["path"]).name: d.get("only_for_owner") for d in Collection("shared").detail()["docs"]}
    assert {n for n, why in marks.items() if why is None} == {"note.txt"}
    assert _kept(new) == {str(home): "", str(new): ""}


def test_what_is_read_in_the_old_data_folder_is_localms_own_too(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    _move(home, monkeypatch, "copy")
    (home / "chats" / "c2.json").write_text("Something about niobium.", encoding="utf-8")
    _add("shared", home)
    _, result = _add("another", home, key)
    assert result["localm_files_left"] is True
    for name in ("shared", "another"):
        assert not Collection(name).open_view(key).query("niobium", k=5)
        assert _listed(name, key) == {"note.txt"}
    assert Collection("shared").query("niobium", k=5) and not Collection("another").query("niobium", k=5)
    assert not [s for s in Collection("shared").documents() if "chunks.jsonl" in s], "its old collections"
    with pytest.raises(ConfinementError):
        confine_index_path(home / "chats" / "c2.json", _policy(home.parent, sender=key))
    with pytest.raises(ConfinementError):
        confine_index_path(home / "rag", _policy(home.parent, sender=key))


def test_a_key_adds_nothing_from_a_place_found_only_now(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    (home / "registry.json").write_text("{}", encoding="utf-8")
    _as_before(home)
    _move(home, monkeypatch, "copy")
    with pytest.raises(ConfinementError):
        confine_index_path(home / "chats" / "c1.json", _policy(home.parent, sender=key))


@pytest.mark.parametrize("ask", [
    lambda key: _found("shared", key) == {"palladium"}, lambda key: _listed("shared", key) == {"note.txt"},
    lambda key: not Collection.is_there_for("chats", key)], ids=["search", "list", "there"])
def test_each_question_of_a_key_finds_the_place_first(home, monkeypatch, ask):
    key = _key(["rag"])
    _add("shared", home)
    _add("chats", home / "chats")
    _as_before(home)
    _move(home, monkeypatch)
    assert ask(key)


def test_a_way_is_kept_when_a_file_is_read_over_it(home, monkeypatch):
    from localm.rag._store import confine, indexing
    places.learn_places()
    way = home.parent / "way"
    _link_folder(way, home)
    for module in (confine, indexing):
        monkeypatch.setattr(module, "resolve_keeping_mapped_drive", Path)
    _add("shared", way / "chats")
    assert Collection("shared").documents() == [str(way / "chats" / "c1.json")]
    assert _kept(home) == {str(home): "", str(way): ""}


def test_a_damaged_list_is_found_again(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    new = _move(home, monkeypatch)
    assert _listed("shared", key) == {"note.txt"} and len(_kept(new)) == 2
    for name in (models_folder.FILE, models_folder.FILE + ".bak"):
        (new / name).write_text("{", encoding="utf-8")
    _started_again()
    assert _listed("shared", key) == {"note.txt"} and _kept(new) == {str(home): "", str(new): ""}


def test_a_linked_folder_whose_drive_is_away_stays_closed(home):
    key = _key(["rag"])
    drive = home.parent / "drive"
    os.rename(home / "chats", drive)
    _link_folder(home / "chats", drive)
    _add("shared", drive)
    assert _kept(home)[str(drive)] == "chats"
    os.rename(drive, home.parent / "away")
    _started_again()
    assert _found("shared", key) == set() and not Collection.is_there_for("shared", key)


@pytest.mark.parametrize("when", ["read over it", "found later"])
def test_another_way_to_the_data_folder_that_is_gone_stays_closed(home, when):
    """A stand-in for the letter of a network drive, which a stored path keeps."""
    key = _key(["rag"])
    way = home.parent / "way"
    _link_folder(way, home)
    _add("shared", home)
    folder = Collection("shared").dir
    for name in ("meta.json", "chunks.jsonl"):
        text = (folder / name).read_text(encoding="utf-8")
        (folder / name).write_text(text.replace(json.dumps(str(home))[1:-1], json.dumps(str(way))[1:-1]), encoding="utf-8")
    if when == "read over it":
        places.note_ways([str(way / "chats" / "c1.json")])
    else:
        _started_again()
        assert _listed("shared", key) == {"note.txt"}
    assert _kept(home)[str(way)] == ""
    os.rmdir(way) if sys.platform == "win32" else way.unlink()
    assert _found("shared", key) == {"palladium"} and _listed("shared", key) == {"note.txt"}


@pytest.mark.parametrize("what", ["there, the same chat", "gone, another chat", "gone, the same skill"])
def test_other_documents_stay_open(home, monkeypatch, what):
    """Also one in a folder that is named like one of LocaLM's."""
    key = _key(["rag"])
    papers = home.parent / "papers"
    rel, text = {"there, the same chat": ("chats/c1.json", "Something about zirconium."),
                 "gone, another chat": ("chats/c1.json", "An essay about zirconium.."),
                 "gone, the same skill": ("skills/s.md", "Something about ruthenium.")}[what]
    for name, words in {"note.txt": "Something about palladium.", rel: text}.items():
        (papers / name).parent.mkdir(parents=True, exist_ok=True)
        (papers / name).write_text(words, encoding="utf-8")
    _add("papers", papers)
    new = _move(home, monkeypatch)
    if what.startswith("gone"):
        shutil.rmtree(papers)
    assert _listed("papers", key) == {"note.txt", Path(rel).name}
    assert str(papers) not in _kept(new)


def test_a_key_keeps_its_own_after_the_data_folder_moved(home, monkeypatch):
    media, setter, other = _key(["rag", "image"]), _key(["rag", "config:write"]), _key(["rag"])
    given = _key(["rag"], rag_roots=[str(home / "skills")])
    _galleries(home, a=media, b=setter)
    _add("m", home, media)
    _add("s", home, setter)
    _add("all", home)
    _move(home, monkeypatch)
    assert _found("m", media) == {"palladium", "iridium"}
    assert _found("s", setter) == {"palladium", "osmium", "rhodium"}
    assert _found("m", other) == _found("s", other) == _found("m", setter) == {"palladium"}
    assert _found("all", given) == {"palladium", "ruthenium"}, "what it was given lies at that place"


def test_what_a_key_was_given_at_one_place_opens_nothing_at_another(home, monkeypatch):
    old = _key(["rag"], rag_roots=[str(home / "skills")])
    _add("before", home / "skills")
    new = _move(home, monkeypatch, "copy")
    today = _key(["rag"], rag_roots=[str(new / "skills")])
    _add("after", new / "skills")
    assert _found("before", old) == _found("after", today) == {"ruthenium"}
    assert _found("after", old) == set() and _found("before", today) == set()
    assert confine_index_path(home / "skills" / "s.md", _policy(home, sender=old, key_roots=[str(home / "skills")]))


def test_a_place_is_known_by_its_text(home):
    models_folder.add_places(home, {"D:\\Old\\Data": "", "E:\\Talks\\": "chats"})
    for path, rel in {"D:\\Old\\Data\\chats\\C1.json": "chats/C1.json", "d:/old/DATA/Chats/C1.json": "chats/C1.json",
                      "e:\\talks\\c1.json": "chats/c1.json", "D:\\Old\\Data2\\chats\\c1.json": "",
                      "D:\\Old\\Data": ""}.items():
        assert "/".join(models_folder.former_parts(path, home)) == rel, path
        assert LocalmFolders().hold(path) is bool(rel), path
    assert is_localm_file("D:/Old/Data/chats/c1.json") and not is_localm_file("D:/Old/Data/my own/c1.json")


def test_settings_keys_and_collections_of_a_former_place_are_what_they_were(home):
    gone = home.parent / "gone"
    models_folder.add_places(home, {str(gone): ""})
    assert is_own_secret(gone / "config.json") and is_own_secret(gone / "jobs" / "j.json")
    assert not is_own_secret(gone / "chats" / "config.json")
    assert only_for_owner(str(gone / "config.json"), {}, None) == "key"
    assert in_index_dir(gone / "rag" / "kb" / "chunks.jsonl") and in_index_dir(gone / "rag")
    assert not in_index_dir(gone / "chats")


def test_a_copy_an_update_keeps_is_nobodys_own_at_a_former_place(home):
    copy = home.parent / "gone" / "updates" / "data-before-1" / "skills"
    models_folder.add_places(home, {str(home.parent / "gone"): ""})
    given = _key(["rag"], rag_roots=[str(copy)])
    assert leftout._own_localm({str(copy / "s.md"): {"by": given}}, given) == set()


def test_the_places_do_not_count_as_an_answer_about_the_models_folder(home):
    assert not models_folder.is_kept(home)
    models_folder.add_places(home, {str(home): ""})
    assert _kept(home) and not models_folder.is_kept(home)
    models_folder.set_always(home, True)
    assert models_folder.is_kept(home) and _kept(home) == {str(home): ""}


def test_a_version_that_does_not_know_the_places_keeps_them(home, monkeypatch):
    """Its read and write as in 0.3.8: a field it does not know is handed on."""
    models_folder.add_places(home, {str(home): ""})
    with monkeypatch.context() as m:
        m.setattr(models_folder, "_read", lambda h: {
            k: v for k, v in json.loads((h / models_folder.FILE).read_text(encoding="utf-8")).items()
            if k not in ("notes", "off_list") or isinstance(v, dict)})
        models_folder._change(home, lambda d: d.update(shared=False))
    assert _kept(home) == {str(home): ""}


def test_a_data_folder_that_cannot_be_written_closes_all_the_same(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    _as_before(home)
    new = _move(home, monkeypatch)

    def refused(*a, **k):
        raise PermissionError(13, "Permission denied")
    with monkeypatch.context() as m:
        m.setattr(models_folder, "_change", refused)
        assert _listed("shared", key) == {"note.txt"} and _found("shared", key) == {"palladium"}
    assert not (new / models_folder.FILE).exists()


def test_the_server_looks_for_the_places_after_its_start(home, monkeypatch):
    from localm.plugins.builtin.rag import plug
    _add("shared", home)
    _as_before(home)
    new = _move(home, monkeypatch)
    started = []
    host = type("Host", (), {"mount_router": lambda *a: None, "on_startup": lambda self, f: started.append(f)})()
    monkeypatch.setattr(plug, "_host", None)
    plug.register(host)
    assert not (new / models_folder.FILE).exists() and len(started) == 1
    started[0]()
    for thread in [t for t in threading.enumerate() if t.name == "rag-places"]:
        thread.join(30)
    assert _kept(new) == {str(home): "", str(new): ""}


def test_the_documents_are_gone_through_once(home, monkeypatch):
    _add("shared", home)
    _started_again()
    looked = []
    monkeypatch.setattr(places, "_learn_from", lambda f, *a: looked.append(f) or True)
    for _ in range(3):
        _listed("shared", _key(["rag"]))
    assert len(looked) == 1


def test_no_bug_report_names_the_places(home, monkeypatch):
    from localm import bugreport
    models_folder.add_places(home, {"D:\\zz-old-place": ""})
    made = bugreport.build_report("it does not start", context=bugreport.collect_diagnostics())
    assert "zz-old-place" not in json.dumps(made, default=str)


@pytest.mark.parametrize("first, second", [("Data", "Data/LocaLM"), ("Up/LocaLM", "Up")], ids=["further in", "one up"])
def test_a_place_in_another_place_counts(home, monkeypatch, first, second):
    import localm.config as cfg
    key = _key(["rag"])
    top = home.parent / "disk"
    _add("shared", home)
    before = home
    for number, rel in enumerate([first, second, "New"]):
        step, now = home.parent / f"step{number}", top / rel
        os.rename(before, step)
        now.parent.mkdir(parents=True, exist_ok=True)
        if now.exists():
            now.rmdir()
        os.rename(step, now)
        monkeypatch.setenv("LOCALM_HOME", str(now))
        monkeypatch.setattr(cfg, "HOME_DIR", now)
        _add("shared", now)
        assert _found("shared", key) == {"palladium"}, rel
        before = now
    _started_again()
    assert _found("shared", key) == {"palladium"} and _listed("shared", key) == {"note.txt"}
    for rel in (first, second):
        assert is_localm_file(top / rel / "chats" / "c1.json") and in_index_dir(top / rel / "rag" / "x"), rel
        assert is_own_secret(top / rel / "config.json"), rel


def test_a_move_one_folder_up_before_the_update_is_found(home, monkeypatch):
    import localm.config as cfg
    key = _key(["rag"])
    top = home.parent / "Up"
    top.mkdir()
    os.rename(home, top / "LocaLM")
    monkeypatch.setenv("LOCALM_HOME", str(top / "LocaLM"))
    monkeypatch.setattr(cfg, "HOME_DIR", top / "LocaLM")
    _add("shared", top / "LocaLM")
    _as_before(top / "LocaLM")
    for entry in list((top / "LocaLM").iterdir()):
        os.rename(entry, top / entry.name)
    (top / "LocaLM").rmdir()
    monkeypatch.setenv("LOCALM_HOME", str(top))
    monkeypatch.setattr(cfg, "HOME_DIR", top)
    models_folder.add_places(top, {str(top): ""})
    assert _found("shared", key) == {"palladium"} and _listed("shared", key) == {"note.txt"}


def test_the_folder_beside_a_linked_one_is_no_place(home):
    """The chats moved into another folder under their own name, while LocaLM runs."""
    key = _key(["rag"])
    big = home.parent / "Big"
    (big / "skills").mkdir(parents=True)
    (big / "skills" / "paper.txt").write_text("Something about palladium.", encoding="utf-8")
    places.learn_places()
    os.rename(home / "chats", big / "chats")
    _link_folder(home / "chats", big / "chats")
    _add("shared", big)
    assert _kept(home) == {str(home): "", str(big / "chats"): "chats"}
    assert _listed("shared", key) == {"paper.txt"} and _found("shared", key) == {"palladium"}


def test_a_list_of_places_that_cannot_be_read_now_opens_nothing(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    new = _move(home, monkeypatch)
    assert _listed("shared", key) == {"note.txt"}
    with monkeypatch.context() as m:
        m.setattr(models_folder, "_read", lambda h: None)
        os.utime(new / models_folder.FILE, ns=(1, 1))
        assert _listed("shared", key) == {"note.txt"}, "what this process knew"
        for known in (models_folder._known, models_folder._unread):
            known.clear()
        assert _listed("shared", key) == {"note.txt"}, "what the copy beside it says"


def test_a_collection_that_cannot_be_read_now_is_looked_at_later(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    _as_before(home)
    new = _move(home, monkeypatch)
    real, refused = Path.read_text, []

    def read(self, *a, **k):
        if self.name == "meta.json" and not refused:
            refused.append(self)
            raise PermissionError(13, "in use")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", read)
    places.learn_places()
    assert refused and str(home) not in _kept(new)
    assert _listed("shared", key) == {"note.txt"} and str(home) in _kept(new)


def test_a_write_that_was_refused_is_made_up_for_later(home, monkeypatch):
    tried = []

    def refused(*a, **k):
        tried.append(a)
        raise PermissionError(13, "Permission denied")
    with monkeypatch.context() as m:
        m.setattr(models_folder, "_change", refused)
        for name in ("one", "two"):
            models_folder.add_places(home, {str(home.parent / name): ""})
        assert len(tried) == 1, "each one waits up to 10 s for the lock"
    assert len(models_folder.places(home)) == 2 and not (home / models_folder.FILE).exists()
    monkeypatch.setattr(models_folder, "_PAUSE_S", 0)
    models_folder.add_places(home, {str(home.parent / "three"): ""})
    assert set(_kept(home)) == {str(home.parent / name) for name in ("one", "two", "three")}


def test_a_key_that_has_nothing_there_costs_no_look_at_each_document(home, monkeypatch):
    plain, setter = _key(["rag"]), _key(["rag", "config:write"])
    _add("shared", home)
    _move(home, monkeypatch)
    asked = []
    real = leftout.owned_former_parts
    monkeypatch.setattr(leftout, "owned_former_parts", lambda *a: asked.append(a[0]) or real(*a))
    docs = Collection("shared")._meta["docs"]
    assert leftout._own_localm(docs, plain) == set() and not asked
    assert {Path(s).name for s in leftout._own_localm(docs, setter)} == {"u.txt"} and asked


@pytest.mark.parametrize("how", ["rename", "copy"])
def test_a_chat_that_a_key_added_with_an_older_version_shows_the_place(home, monkeypatch, how):
    key, other = _key(["rag"]), _key(["rag"])
    (home / "registry.json").write_text("{}", encoding="utf-8")
    _add("theirs", home / "chats")
    path = Collection("theirs").dir / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    for entry in meta["docs"].values():
        entry["by"] = key
    path.write_text(json.dumps(meta), encoding="utf-8")
    _as_before(home)
    _move(home, monkeypatch, how)
    assert not Collection.is_there_for("theirs", other) and not Collection.is_there_for("theirs", key)


def test_places_that_the_file_lost_are_written_again(home, monkeypatch):
    key = _key(["rag"])
    _add("shared", home)
    new = _move(home, monkeypatch)
    assert _listed("shared", key) == {"note.txt"}
    (new / "chats" / "c1.json").write_text("Something about zirconium, and more of it.", encoding="utf-8")
    for name in (models_folder.FILE, models_folder.FILE + ".bak"):
        (new / name).write_text("{", encoding="utf-8")
    assert _listed("shared", key) == {"note.txt"} and _kept(new) == {str(home): "", str(new): ""}


def test_a_file_that_cannot_be_read_is_not_tried_for_each_document(home, monkeypatch):
    _add("shared", home)
    _started_again()
    tried = []
    monkeypatch.setattr(models_folder, "_read", lambda h: tried.append(h))
    assert _listed("shared", _key(["rag"])) == {"note.txt"} and len(tried) == 1
    monkeypatch.setattr(models_folder, "_READ_PAUSE_S", 0)
    models_folder.places(home)
    assert len(tried) == 2


def test_threads_that_keep_places_at_once_lose_none(home, monkeypatch):
    """While nothing can be written, so that only the process knows them."""
    models_folder.add_places(home, {str(home): ""})
    _started_again()
    real, reading, kept = models_folder._read, threading.Event(), threading.Event()

    def slowly(folder):
        found = real(folder)
        if not reading.is_set():
            reading.set()
            kept.wait(1)
        return found

    def refused(*a, **k):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(models_folder, "_read", slowly)
    monkeypatch.setattr(models_folder, "_change", refused)
    way = str(home.parent / "way")
    first = threading.Thread(target=models_folder.places, args=(home,))
    first.start()
    assert reading.wait(10)
    models_folder.add_places(home, {way: ""})
    kept.set()
    first.join(10)
    assert set(models_folder.places(home)) == {str(home), way}


def test_without_a_data_folder_nothing_is_written_or_logged(home, caplog):
    import logging
    nowhere = home.parent / "not made yet"
    with caplog.at_level(logging.INFO, logger="localm"):
        models_folder.add_places(nowhere, {str(nowhere): ""})
    assert not nowhere.exists() and models_folder.places(nowhere) == {str(nowhere): ""}
    assert not [r for r in caplog.records if "data folder" in r.getMessage()]
