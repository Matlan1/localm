# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which jobs of the coder wait for the user: the answer for everything and for a
folder, and what waits whatever was chosen."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path

import pytest

import localm.config as cfg
from localm.plugins.coder import schedule_choices as sc
from localm.plugins.coder.schedule_choices import choose, decide, folders

STARTS, WAITS = (True, None), (False, None)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(cfg, "home_dir", lambda: data)
    return data


@pytest.fixture
def general(monkeypatch):
    """Sets the answer for everything."""
    state = {}
    monkeypatch.setattr(cfg, "load_config", lambda: state)
    return lambda value: state.__setitem__(sc.SETTING, value)


@pytest.fixture
def shop(tmp_path):
    folder = tmp_path / "work" / "shop"
    folder.mkdir(parents=True)
    return folder


@pytest.mark.parametrize("answer, plain, risky", [
    (None, WAITS, WAITS), ("ask", WAITS, WAITS), ("risky", STARTS, WAITS), ("start", STARTS, STARTS)])
def test_the_three_answers_for_everything_and_for_one_folder(shop, general, answer, plain, risky):
    if answer:
        general(answer)
    assert (decide(shop, False, False), decide(shop, True, False)) == (plain, risky)
    general("ask" if answer == "start" else "start")
    choose(shop, answer or "ask")
    assert (decide(shop, False, False), decide(shop, True, False)) == (plain, risky)
    choose(shop, None)
    assert decide(shop, False, False) == (WAITS if answer == "start" else STARTS)


@pytest.mark.parametrize("everything, above, starts", [
    ("start", "ask", False), ("ask", "start", False), ("start", "start", True), ("start", None, True)])
def test_a_folder_above_can_only_make_it_stricter(shop, general, everything, above, starts):
    general(everything)
    choose(shop.parent, above)
    assert decide(shop, True, False).starts is starts
    assert sc.answer(shop)["of"] == (str(shop.parent) if above == "ask" else "all")
    choose(shop, "start")
    assert decide(shop, True, False).starts, "its own answer wins"


def test_outside_content_and_a_broad_folder_wait_whatever_was_chosen(shop, home, general, monkeypatch):
    general("start")
    assert decide(shop, False, True) == (False, "outside")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: shop / "me"))
    for folder in (shop / "me", shop, Path(shop.anchor), home, home / "jobs", home.parent):
        folder.mkdir(exist_ok=True)
        assert decide(folder, False, False) == (False, "broad"), folder
    (shop / "me" / "code").mkdir()
    assert decide(shop / "me" / "code", False, False).starts
    general("ask")
    assert decide(shop, False, True) == WAITS, "no reason beside the user's own answer"


def test_another_folder_at_the_same_place_has_no_answer(shop, general):
    general("ask")
    choose(shop, "start")
    (shop / "new.txt").write_text("x", encoding="utf-8")
    (shop / "sub").mkdir()
    assert decide(shop, True, False).starts
    aside = shop.with_name("aside")
    shop.rename(aside)
    shutil.copytree(aside, shop)
    assert decide(shop, True, False) == (False, "replaced")
    assert [f["state"] for f in folders()] == ["replaced"]
    choose(shop, "start")
    assert decide(shop, True, False).starts
    shutil.rmtree(shop)
    assert [f["state"] for f in folders()] == ["missing"]
    choose(shop, None)
    assert folders() == []


@pytest.mark.parametrize("text", ["{", "[]", '{"x": 1}', '{"x": {"choice": "always"}}', '{"x": {"choice": ["ask"]}}'])
def test_answers_that_cannot_be_read_wait_and_stay_as_they_are(shop, home, general, text):
    general("start")
    choose(shop, "start")
    choose(shop, "risky")
    store = home / "coder-schedule-choices.json"
    store.write_text(text, encoding="utf-8")
    assert decide(shop, False, False) == (False, "unreadable") and folders() is None
    with pytest.raises(OSError, match="not changed"):
        choose(shop, "start")
    assert store.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("value", ["always", None, ["start"], 1])
def test_a_setting_that_is_no_answer_waits(shop, general, value):
    general(value)
    choose(shop, "start")
    assert decide(shop, False, False) == (False, "unreadable")


def test_an_older_answer_in_a_backup_copy_does_not_count(shop, home, monkeypatch):
    config = home / "config.json"
    monkeypatch.setattr(cfg, "CONFIG_FILE", config)
    backup = home / "config.json.bak"
    config.write_text('{"coder_schedules": "start"}', encoding="utf-8")
    assert decide(shop, True, False).starts
    config.replace(backup)
    assert decide(shop, True, False) == (False, "unreadable"), "config.json is gone"
    config.write_text("{ damaged", encoding="utf-8")
    assert decide(shop, True, False) == (False, "unreadable")
    config.write_text('{"coder_schedules": "start"}', encoding="utf-8")
    choose(shop, "start")
    store = home / "coder-schedule-choices.json"
    store.replace(home / "coder-schedule-choices.json.bak")
    assert folders() == []
    store.write_text("{ damaged", encoding="utf-8")
    assert folders() is None and decide(shop, True, False) == (False, "unreadable")


def test_the_answer_of_a_folder_that_is_a_link_now_can_be_dropped(shop, general):
    general("ask")
    choose(shop, "start")
    real = shop.with_name("real")
    shop.rename(real)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(real), str(shop))
    else:
        shop.symlink_to(real)
    assert [f["state"] for f in folders()] != [] and not decide(shop, True, False).starts
    choose(real, "ask")
    choose(shop, None)
    assert [f["choice"] for f in folders()] == ["ask"], "the folder behind the link keeps its own"
    choose(shop, None)
    assert folders() == []


def test_unreadable_answers_can_be_discarded_and_readable_ones_stay(shop, home, general):
    general("start")
    choose(shop, "ask")
    sc.discard_unreadable()
    assert not decide(shop, False, False).starts, "readable: nothing is lost"
    sc.answers_file().write_text('{"x": {"choice": "Start"}}', encoding="utf-8")
    assert folders() is None and decide(shop, False, False) == (False, "unreadable")
    sc.discard_unreadable()
    assert folders() == [] and decide(shop, False, False) == STARTS


def test_a_replaced_folders_answer_is_not_shown_as_the_one_that_counts(shop, general):
    general("ask")
    choose(shop, "start")
    shop.rename(shop.with_name("old"))
    shop.mkdir()
    counts = sc.answer(shop)
    assert (counts["choice"], counts["chosen"], counts["replaced"]) == ("ask", False, True)
    choose(shop, "start")
    assert "replaced" not in sc.answer(shop) and decide(shop, True, False) == STARTS


def test_the_answer_without_the_folders_own(shop, general):
    general("start")
    choose(shop, "risky")
    choose(shop.parent, "ask")
    assert sc.answer(shop)["of"] == "folder"
    assert sc.answer(shop, own=False) == {"choice": "ask", "of": str(shop.parent), "chosen": True}


def test_a_setting_that_cannot_be_read_waits(shop, monkeypatch):
    def broken():
        raise ValueError("no config")
    monkeypatch.setattr(cfg, "load_config", broken)
    assert decide(shop, False, False) == (False, "unreadable")


def test_one_folder_has_one_answer_however_it_is_written(shop, general):
    general("ask")
    choose(shop / ".." / "shop", "start")
    spelled = [shop, str(shop) + os.sep] + ([str(shop).upper()] if sys.platform == "win32" else [])
    assert all(decide(s, True, False).starts for s in spelled)
    assert folders() == [{"folder": str(shop.resolve()), "choice": "start", "state": "ok"}]


def test_only_a_folder_gets_one_of_the_three_answers(shop, home):
    for folder, choice in ((shop, "always"), (shop / "none", "start"), (__file__, "start")):
        with pytest.raises(ValueError):
            choose(folder, choice)
    assert not (home / "coder-schedule-choices.json").exists()


def test_answers_given_at_once_are_all_kept(shop, home):
    many = [shop / f"p{i}" for i in range(12)]
    for folder in many:
        folder.mkdir()
    threads = [threading.Thread(target=choose, args=(folder, "risky")) for folder in many]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(json.loads((home / "coder-schedule-choices.json").read_text(encoding="utf-8"))) == 12
