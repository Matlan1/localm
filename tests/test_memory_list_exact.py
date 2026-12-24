# SPDX-License-Identifier: AGPL-3.0-or-later
"""The memory page's list is read back as it was written: a fact changes, multiplies or
disappears only when the person changed it."""

from __future__ import annotations

import asyncio

import pytest

from localm.memory import MemoryRecord
from localm.plugins.builtin.memory import plug

TRAIN = "My train:\n- 7:12\n\n- platform 3"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr("localm.plugins.lookup.is_available", lambda name: True)
    monkeypatch.setenv("LOCALM_MODE", "log")
    monkeypatch.setattr(plug, "_home", lambda: tmp_path)
    monkeypatch.setattr(plug, "_memory_root", lambda: tmp_path / "memory")
    monkeypatch.setattr(plug, "_embed_fn", lambda: None)
    monkeypatch.setattr(plug, "_fill_vectors_later", lambda store: None)
    return plug._request_store(None)


def _put(store, *texts):
    store.replace([MemoryRecord(text=t, source="user") for t in texts])


def _list():
    return plug._rendered_text(plug._request_store(None))


def _save(text, base):
    return asyncio.run(plug.memory_put(plug.MemoryUpdate(text=text, base=base)))


def _facts():
    return [r.text for r in plug._request_store(None).all()]


@pytest.mark.parametrize("texts", [
    [TRAIN, "I like tea"],
    ["-5 C is the limit for my greenhouse", "**Allergic** to nuts", "- a dash first", "* star"],
    ["Likes Tea", "likes tea"],
    ["one\r\ntwo\rthree", "with\u2028a separator\x0band\x85others", "  indented"],
])
@pytest.mark.parametrize("box", [str, lambda t: t.replace("\n", "\r\n")])
def test_a_list_saved_without_a_change_changes_nothing(store, texts, box):
    _put(store, *texts)
    before = store.path.read_bytes()
    shown = _list()
    assert _save(box(shown), shown) == {"status": "saved", "count": len(texts), "kept_newer": 0}
    assert store.path.read_bytes() == before


@pytest.mark.parametrize("text", [TRAIN, "-5 C is the limit", "**Allergic** to nuts"])
def test_every_fact_can_be_deleted_on_the_page(store, text):
    _put(store, text, "I like tea")
    shown = _list()
    _save("- I like tea", shown)
    assert _facts() == ["I like tea"]


def test_a_changed_line_changes_its_fact_only(store):
    _put(store, TRAIN, "-5 C is the limit", "I like tea")
    tea = plug._request_store(None).all()[2].id
    shown = _list()
    _save(shown.replace("7:12", "7:40"), shown)
    assert _facts() == [TRAIN.replace("7:12", "7:40"), "-5 C is the limit", "I like tea"]
    assert plug._request_store(None).all()[2].id == tea


def test_one_of_two_facts_that_differ_in_case_can_be_deleted(store):
    _put(store, "Likes Tea", "likes tea")
    second = plug._request_store(None).all()[1].id
    _save("- likes tea", _list())
    assert [(r.id, r.text) for r in plug._request_store(None).all()] == [(second, "likes tea")]


def test_a_changed_fact_keeps_a_mark_of_its_own(store):
    _put(store, "- 5 degrees is my limit", "* star")
    shown = _list()
    _save(shown.replace("limit", "maximum"), shown)
    assert _facts() == ["- 5 degrees is my maximum", "* star"]


def test_two_windows_with_an_old_and_a_new_page_lose_nothing(store):
    _put(store, TRAIN, "-5 C is the limit", "I like tea")
    old = "\n".join(f"- {t}" for t in (TRAIN, "-5 C is the limit", "I like tea"))
    new = _list()
    _save(new.replace("7:12", "7:50") + "\n- from the new page", new)
    _save(old.replace("\n- I like tea", "") + "\n- from the old page", old)
    assert sorted(_facts()) == sorted([TRAIN.replace("7:12", "7:50"), "-5 C is the limit",
                                       "from the new page", "from the old page"])


def test_a_page_opened_before_the_update_damages_nothing(store):
    """It shows further lines without the indentation."""
    _put(store, TRAIN, "I like tea", "b")
    shown = "\n".join(f"- {t}" for t in (TRAIN, "I like tea", "b"))
    before = store.path.read_bytes()
    _save(shown, shown)
    assert store.path.read_bytes() == before
    _save(shown.replace("\n- I like tea", ""), shown)
    assert sorted(_facts()) == sorted([TRAIN, "b"])


def test_a_fact_deleted_elsewhere_does_not_come_back(store):
    _put(store, "a", "b")
    shown = _list()
    _put(store, "b")
    _save(shown + "\n- c", shown)
    assert _facts() == ["b", "c"]


def test_typed_lines_lose_their_mark_and_keep_a_dash_that_belongs_to_them(store):
    _put(store, "a")
    shown = _list()
    _save(shown + "\nplain\n* star\n-7 at night\n-\n---\n***\n- first\n  second\nA", shown)
    assert _facts() == ["a", "plain", "star", "-7 at night", "first\nsecond"]


@pytest.mark.parametrize("typed, kept", [("-5 C is the limit", "-5 C is the limit"),
                                         ("**never** nuts", "**never** nuts"),
                                         ("- I like tea", "I like tea"), ("* - tea", "tea")])
def test_remember_keeps_a_dash_that_belongs_to_the_fact(store, typed, kept):
    asyncio.run(plug.memory_append(plug.MemoryAppend(text=typed)))
    assert _facts() == [kept]


def test_a_mark_alone_is_nothing_to_remember(store):
    from fastapi import HTTPException
    for typed in ("-", " - ", "* -", "---", "***"):
        with pytest.raises(HTTPException) as err:
            asyncio.run(plug.memory_append(plug.MemoryAppend(text=typed)))
        assert err.value.status_code == 400
