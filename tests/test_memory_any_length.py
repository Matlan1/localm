# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fact of any length: whole here, its beginning in a version that knows only short ones."""

from __future__ import annotations

import json
import re

import pytest

from localm.memory import MAX_TEXT_LEN, FactTooLong, MemoryRecord, MemoryStore
from localm.memory.longtext import SHORT_TEXT_LEN, beginning, join_line, line_key, split_line


@pytest.fixture
def open_store(tmp_path):
    return lambda: MemoryStore("owner", "chat", root=tmp_path)


def _long(start: str, words: int = 400) -> str:
    return start + " " + " ".join(f"word{n}." for n in range(words)) + " The end."


def _lines(store) -> list[dict]:
    return [json.loads(line) for line in store.path.read_text(encoding="utf-8").splitlines()]


def _texts(store) -> list[str]:
    return [r.text for r in store.all()]


RENT = _long("The rent is 780 euros.")
SAME = _long("The rent is 780 euros.") + " And one more."
LINES = "Recipe for bread:\n- 500 g flour\n- water\n" + _long("Knead it.")
BULLET = "- * " + _long("Care plan for Oma.")
SPACES = "The rent  is 780\teuros. " + RENT.split("euros. ", 1)[1] + " Third."
ALL = [RENT, SAME, LINES, BULLET, SPACES, "I like tea."]


# ---- the store of version 0.3.6 ---------------------------------------------- #

def _old_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _old_bullet(line: str) -> str:
    return re.sub(r"^[\s\-*]+", "", line).strip()


def _old_page_save(store, change=lambda text: text) -> None:
    """What 0.3.6 did when its list was opened, *change*d and saved, on the file of *store*."""
    records = _lines(store)
    shown = "\n".join(f"- {r['text']}" for r in records)
    facts = [_old_bullet(ln)[:500] for ln in change(shown).splitlines() if _old_bullet(ln)]
    base = {_old_key(_old_bullet(ln)) for ln in shown.splitlines() if _old_bullet(ln)}
    existing: dict = {}
    for r in records:
        existing.setdefault(_old_key(r["text"]), r)
    seen, out = set(), []
    for f in facts:
        key = _old_key(f)
        if key in seen:
            continue
        seen.add(key)
        keep = existing.get(key) or MemoryRecord(text=f, source="user").to_dict()
        keep["text"] = f
        out.append(keep)
    out += [r for r in records if _old_key(r["text"]) not in seen and _old_key(r["text"]) not in base]
    store.path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")


def test_a_long_fact_comes_back_whole(open_store):
    store = open_store()
    for text in ALL:
        store.add(MemoryRecord(text=text, source="user", meta={"mine": 1}))
    again = open_store()
    assert _texts(again) == ALL
    assert all(r.meta == {"mine": 1} for r in again.all())


def test_an_older_version_sees_one_short_line_each_and_no_two_alike(open_store):
    store = open_store()
    for text in [*ALL, beginning(RENT)]:
        store.add(MemoryRecord(text=text, source="user"))
    seen = [line["text"] for line in _lines(store)]
    assert all(len(text) <= SHORT_TEXT_LEN and "\n" not in text for text in seen)
    assert len({line_key(text) for text in seen}) == len(seen)
    assert all(text == _old_bullet(text) for text in seen)
    assert [text.endswith("...]") or bool(re.search(r"\[\.\.\. \d\]$", text)) for text in seen] == [True] * 5 + [False, True]
    assert _texts(open_store()) == [*ALL, beginning(RENT)]


def test_a_save_of_the_list_in_0_3_6_leaves_every_long_fact_whole(open_store):
    store = open_store()
    for text in ALL:
        store.add(MemoryRecord(text=text, source="user"))
    _old_page_save(store)
    assert _texts(open_store()) == ALL
    _old_page_save(store, lambda shown: shown.replace("I like tea.", "I like coffee."))
    assert sorted(_texts(open_store())) == sorted([*ALL[:-1], "I like coffee."])
    _old_page_save(store)
    assert len(open_store()) == len(ALL)


def test_a_beginning_changed_elsewhere_counts_and_the_old_whole_can_be_brought_back(open_store):
    store = open_store()
    fact = store.add(MemoryRecord(text=RENT, source="user"))
    line = _lines(store)[0]
    line["text"] = "The rent is 800 euros."
    store.path.write_text(json.dumps(line) + "\n", encoding="utf-8")

    changed = open_store()
    assert _texts(changed) == ["The rent is 800 euros."]
    changed.add(MemoryRecord(text="I like tea."))
    assert "full_text" not in store.path.read_text(encoding="utf-8")
    assert [e["text"] for e in open_store().forgotten()] == [RENT]
    changed.add(MemoryRecord(text="I like coffee."))
    assert len(open_store().forgotten()) == 1
    assert open_store().restore_forgotten(fact.id).text == RENT
    assert _texts(open_store())[0] == RENT


def test_the_old_whole_stays_in_its_line_while_it_cannot_be_archived(open_store, monkeypatch):
    store = open_store()
    store.add(MemoryRecord(text=RENT, source="user"))
    line = _lines(store)[0]
    store.path.write_text(json.dumps({**line, "text": "The rent is 800 euros."}) + "\n", encoding="utf-8")
    changed = open_store()
    with monkeypatch.context() as broken:
        broken.setattr(MemoryStore, "_archive_forgotten", lambda self, records: not records)
        changed.add(MemoryRecord(text="I like tea."))
    assert _texts(open_store())[0] == "The rent is 800 euros."
    open_store().add(MemoryRecord(text="I like coffee."))
    assert [e["text"] for e in open_store().forgotten()] == [RENT]


def test_deleting_and_clearing_leave_nothing_of_a_changed_long_fact(open_store):
    for drop in (lambda s: s.delete(s.all()[0].id), lambda s: s.clear(include_forgotten=True)):
        store = open_store()
        store.add(MemoryRecord(text=RENT, source="user"))
        line = _lines(store)[0]
        store.path.write_text(json.dumps({**line, "text": "The rent is 800 euros."}) + "\n", encoding="utf-8")
        drop(open_store())
        held = "".join(p.read_text(encoding="utf-8") for p in store.path.parent.iterdir() if p.is_file())
        assert "word399" not in held


def test_a_forgotten_long_fact_comes_back_whole(open_store):
    store = open_store()
    fact = store.add(MemoryRecord(text=LINES, source="user"))
    assert store.forget(fact.id)
    [entry] = open_store().forgotten()
    assert (entry["text"], entry["meta"]) == (LINES, {})
    assert open_store().restore_forgotten(fact.id).text == LINES
    assert open_store().forgotten() == []


@pytest.mark.parametrize("line, text, old", [
    ({"text": "Short.", "meta": {"full_text": 7}}, "Short.", ""),
    ({"text": "", "meta": {"full_text": RENT}}, RENT, ""),
    ({"text": beginning(RENT, 12), "meta": {"full_text": RENT}}, RENT, ""),
    ({"text": beginning(RENT)[:-1], "meta": {"full_text": RENT}}, beginning(RENT)[:-1], RENT),
    ({"text": "Short.", "meta": None}, "Short.", ""),
])
def test_what_a_line_says(line, text, old):
    data, left = join_line(line)
    assert (data["text"], left) == (text, old)
    assert "full_text" not in (data["meta"] or {})


@pytest.mark.parametrize("text", ["-" * 600, "\n" * 5 + "x" * 600, "* " * 400 + "end", "\u2028".join(["ein Satz"] * 100)])
def test_every_long_text_has_a_beginning(text):
    line = split_line({"text": text, "meta": {}})
    assert 0 < len(line["text"]) <= SHORT_TEXT_LEN and len(line["text"].splitlines()) == 1
    assert join_line(line)[0] == {"text": text, "meta": {}}


def test_the_limit(open_store):
    store = open_store()
    store.add(MemoryRecord(text="x" * MAX_TEXT_LEN))
    with pytest.raises(FactTooLong):
        store.add(MemoryRecord(text="x" * (MAX_TEXT_LEN + 1)))
    assert MAX_TEXT_LEN == 20_000 and len(open_store()) == 1


def test_the_vector_file_is_written_only_when_a_vector_changed(open_store, monkeypatch):
    store = open_store()
    def embed(texts):
        return [[1.0, float(len(t))] for t in texts]
    one = store.add(MemoryRecord(text="I like tea."), embed_fn=embed)
    two = store.add(MemoryRecord(text="I like coffee."), embed_fn=embed)
    file = store.path.with_suffix(".vec.json")
    written = []
    real = MemoryStore._save_vectors
    monkeypatch.setattr(MemoryStore, "_save_vectors", lambda self: (written.append(1), real(self))[1])

    store.recall("tea", embed_fn=embed, reinforce=True)
    open_store().update(one.id, importance=0.9)
    assert not written and open_store().get(one.id).importance == 0.9
    open_store().update(one.id, text="I like green tea.", embed_fn=embed)
    assert len(written) == 1 and json.loads(file.read_text())["vectors"][one.id] == [1.0, 17.0]
    open_store().delete(two.id)
    assert len(written) == 2 and list(json.loads(file.read_text())["vectors"]) == [one.id]
    file.write_text("{", encoding="utf-8")
    open_store().update(one.id, importance=0.5)
    assert len(written) == 3 and not file.is_file()
