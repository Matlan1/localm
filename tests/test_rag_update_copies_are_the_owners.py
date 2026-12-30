# SPDX-License-Identifier: AGPL-3.0-or-later
"""The copies of the data folder that an update or a downgrade makes are added to
Knowledge by the owner only."""

from __future__ import annotations

from pathlib import Path

import pytest

from localm import runtime_location, updater
from localm.rag.store import Collection, ConfinementError, confine_index_path, indexing_policy
from localm.update_mechanism import mover


@pytest.fixture
def home(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("LOCALM_HOME", str(data))
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", data)
    monkeypatch.setattr(cfg, "CONFIG_FILE", data / "config.json")
    install = tmp_path / "install"
    install.mkdir()
    monkeypatch.setattr(runtime_location, "install_root", lambda: install)
    return data


def _policy(folder, owner=False):
    policy = indexing_policy(owner=owner)
    policy["allowed"] = [*policy.get("allowed", []), folder]
    return policy


def _copy_before_a_downgrade(data):
    for rel, text in (("config.json", "{}"), ("jobs/jobs.json", "{}"), ("rag/mine/chunks.jsonl", "{}\n"),
                      ("memory/note.md", "a note")):
        (data / rel).parent.mkdir(parents=True, exist_ok=True)
        (data / rel).write_text(text, encoding="utf-8")
    return updater._backup_data_for_downgrade("0.3.7")


def test_another_key_cannot_add_a_file_of_the_copy_before_a_downgrade(home):
    copy = _copy_before_a_downgrade(home)
    held = sorted(p for p in copy.rglob("*") if p.is_file())
    assert held

    for path in held:
        with pytest.raises(ConfinementError) as refused:
            confine_index_path(path, _policy(home.parent))
        assert refused.value.reason == "secret_file", path


def test_the_owner_adds_them(home):
    copy = _copy_before_a_downgrade(home)

    for path in (p for p in copy.rglob("*") if p.is_file()):
        assert confine_index_path(path, _policy(home.parent, owner=True)) == path.resolve()


def test_another_key_cannot_add_the_data_a_running_update_keeps(home):
    kept = home.parent / "install" / mover.FOLDER / "abc" / "data" / "config.json"
    kept.parent.mkdir(parents=True)
    kept.write_text("{}", encoding="utf-8")

    with pytest.raises(ConfinementError) as refused:
        confine_index_path(kept, _policy(home.parent))
    assert refused.value.reason == "secret_file"


def test_another_file_of_the_data_folder_stays_addable(home):
    note = home / "updates" / "notes.txt"
    note.parent.mkdir(parents=True)
    note.write_text("x", encoding="utf-8")

    assert confine_index_path(note, _policy(home.parent)) == note.resolve()


def _added(name, folder, policy, **who):
    collection = Collection(name)
    collection.add_paths([str(folder)], policy=policy, **who)
    return sorted(Path(doc["path"]).name for doc in collection.detail()["docs"])


def test_the_owner_s_folder_add_takes_the_copy_in(home):
    copy = _copy_before_a_downgrade(home)

    names = _added("mine-all", copy, _policy(home.parent, owner=True))

    assert {"note.md", "chunks.jsonl", "config.json", "jobs.json"} <= set(names), names


def test_another_key_s_search_shows_nothing_of_a_copy_the_owner_added(home):
    copy = _copy_before_a_downgrade(home)
    collection = Collection("shared")
    collection.add_paths([str(copy / "memory" / "note.md")], policy=_policy(home.parent, owner=True))
    assert collection.query("note", k=5)

    assert Collection("shared").open_view("a" * 64).query("note", k=5) == []
