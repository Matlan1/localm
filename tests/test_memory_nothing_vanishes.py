# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whatever a model answers, and whatever the person does meanwhile: every name, number and
"not" of a sentence that was learned stands in the memory until the person takes it out."""

from __future__ import annotations

import json
import random
import re
from collections import Counter

import pytest

from localm.memory import MemoryRecord, MemoryStore, consolidate, run_consolidation
from localm.memory.wordings import earlier

SENTENCES = [
    "User lives in Berlin", "User lives in Munich", "User lives in Linz, Austria (moved from Graz last month).",
    "User currently lives in Linz", "User no longer lives in Berlin",
    "User has a daughter named Mila who is 7 and allergic to hazelnuts", "User has a daughter named Mila who is 7 years old.",
    "User has a daughter named Mila who is 8", "Mila is not allergic to hazelnuts", "User's wife is a nurse", "User is a nurse",
    "User is not a nurse", "Anna is Tarek's sister", "Tarek is Anna's sister", "User eats meat", "User no longer eats meat",
    "User programs in C", "User programs in C++", "User keeps the freezer at -18 degrees", "User keeps the freezer at 18 degrees",
    "User has 2 cats", "User has 3 cats and a dog named Rex", "User's workshop closes on Mondays", "User's workshop has 4 employees",
    "Der Nutzer wohnt in Kiel", "Der Nutzer wohnt nicht in Kiel", "Der Nutzer arbeitet als Hebamme in Kiel.",
    "Der Nutzer hört mit dem Rauchen auf", "Der Nutzer hört mit dem Rauchen nicht auf", "Der Nutzer hat einen Sohn namens Finn, 4 Jahre alt",
    "L'utilisateur habite à Lyon", "L'utilisateur n'habite plus à Lyon", "L'utilisateur a 2 enfants, Zoé et Luc",
    "El usuario vive en Sevilla", "El usuario ya no vive en Sevilla", "El usuario tiene un perro llamado Toby",
]
NOTS = {"not", "no", "longer", "nicht", "plus", "n"}
#: German words with a capital letter that are no names.
NOUNS = {"nutzer", "rauchen", "sohn"}
VERDICTS = ["UPDATE", "DELETE", "NO_OP", "ADD", "MAYBE"]


def _telling(text: str) -> tuple[set, set]:
    """The names, numbers and signs of *text*, and its words for "not"."""
    words = re.findall(r"-?\w+[+]*", text)
    names = {w.lower() for w in words[1:] if w[0].isupper()} | {w for w in words if w[0].isdigit() or w[0] == "-" or "+" in w}
    return names - NOUNS, {w.lower() for w in words if w.lower() in NOTS}


def _texts(store: MemoryStore) -> list[str]:
    """Everything the memory still says: the facts, their earlier wordings and the suggestions."""
    return [*(t for r in store.all() for t in (r.text, *(w.text for w in earlier(r)))),
            *(c.proposed_text for c in store._load_corrections())]


def _stands(sentence: str, texts: list[str]) -> bool:
    names, nots = _telling(sentence)
    return any(names <= held[0] and nots == held[1] for held in map(_telling, texts))


class _Run:
    """One memory with a random model and a random person; *log* tells what happened."""

    def __init__(self, seed: int, root, acts: Counter | None = None) -> None:
        self.dice, self.root, self.log = random.Random(seed), root, [f"seed {seed}"]
        self.learned: list[str] = []
        self.apart: list[tuple[str, str]] = []
        self.now = 1_800_000_000.0
        self.acts = Counter() if acts is None else acts

    def store(self) -> MemoryStore:
        return MemoryStore("owner", "chat", root=self.root)

    def _verdict(self) -> str:
        if self.dice.random() < 0.3:
            self._person()
        verdict, sure = self.dice.choice(VERDICTS), self.dice.choice([None, 0.4, 0.7, 0.95])
        self.log.append(f"    the model says {verdict} {sure}")
        return self.dice.choice([json.dumps({"decision": verdict, **({} if sure is None else {"confidence": sure})})] * 9 + ["Hm."])

    def _person(self) -> None:
        store, act = self.store(), self.dice.choice(["delete", "edit", "both", "accept", "reject", "type"])
        records = store.all()
        if act == "type":
            text = self.dice.choice(SENTENCES)
            store.add(MemoryRecord(text=text, source="user", created=self.now, last_used=self.now))
        elif act in ("accept", "reject"):
            if not (cards := store.corrections()):
                return
            store.resolve_correction(cards[0].id, act == "accept", now=self.now)
        elif records:
            fact = self.dice.choice(records)
            text = fact.text
            if act == "delete":
                store.delete(fact.id)
            elif act == "edit":
                store.update(fact.id, text=f"I say it myself: {self.dice.randrange(100)}", source="user")
            elif past := earlier(fact):
                text = self.dice.choice(past).text
                if store.split(fact.id, text)[0] == "split":
                    self.apart.append((fact.text, text))
        else:
            return
        self.acts[act] += 1
        self.log.append(f"    the person: {act} {text if act not in ('accept', 'reject') else ''}")
        texts = _texts(self.store())
        self.learned = [s for s in self.learned if _stands(s, texts)]
        self.apart = [pair for pair in self.apart if set(pair) <= {r.text for r in self.store().all()}]

    def read(self, sentences: list[str], *, again: bool = False, said_at=None) -> None:
        self.log.append(f"  read{' once more' if again else ''}: {sentences}")
        facts = json.dumps({"facts": [{"fact": s, "confidence": 0.9} for s in sentences]})
        run_consolidation(self.store(), "The conversation.", lambda p: self._verdict() if "CANDIDATE:" in p else facts,
                          now=self.now, again=again, said_at=said_at)
        self.learned += [s for s in sentences if s not in self.learned]

    def check(self) -> None:
        store = self.store()
        texts = _texts(store)
        turned_down = {key[2] for key in store._load_dismissed()}
        for sentence in self.learned:
            if sentence.casefold() in turned_down:
                continue
            assert _stands(sentence, texts), "\n".join([f"{sentence!r} is gone", *self.log, "left:", *texts])
        for one, other in self.apart:
            for r in store.all():
                said = [r.text, *(w.text for w in earlier(r))]
                assert not {one, other} <= set(said), "\n".join([f"put together again: {one!r}, {other!r}", *self.log])


@pytest.fixture(autouse=True)
def _writes(monkeypatch):
    monkeypatch.setattr("localm.memory.consolidate.writes_allowed", lambda surface: True)


@pytest.mark.parametrize("block", range(6))
def test_no_name_number_or_not_of_a_learned_sentence_vanishes(tmp_path, monkeypatch, block):
    """10 memories of 14 passes each per block. Every kind of step has to come up in every block."""
    steps: Counter = Counter()
    land = consolidate._land

    def counted(records, step, now, cards):
        waiting = len(cards)
        outcome = land(records, step, now, cards)
        steps[step.kind, "card" if len(cards) > waiting else outcome] += 1
        return outcome
    monkeypatch.setattr(consolidate, "_land", counted)
    acts: Counter = Counter()
    for seed in range(block * 10, block * 10 + 10):
        run = _Run(seed, tmp_path / str(seed), acts)
        for _ in range(14):
            run.now += run.dice.choice([60, 86_400])
            run.read(run.dice.sample(SENTENCES, run.dice.randint(1, 5)), again=run.dice.random() < 0.3,
                     said_at=run.dice.choice([None, run.now]))
            run.check()
    assert {("new", "added"), ("same", "noop"), ("changed", "updated"), ("changed", "added"), ("changed", "card"),
            ("below", "updated")} <= steps.keys(), steps
    assert acts.keys() >= {"delete", "edit", "both", "accept", "reject", "type"}, acts


@pytest.mark.parametrize("seed", range(20))
def test_the_same_conversation_read_again_changes_nothing(tmp_path, seed):
    run = _Run(seed, tmp_path)
    run._person = lambda: None
    sentences = run.dice.sample(SENTENCES, 8)
    run.read(sentences)
    before = [(r.text, earlier(r)) for r in run.store().all()]
    for _ in range(2):
        run.now += 86_400
        run.read(sentences, again=True)
        assert [(r.text, earlier(r)) for r in run.store().all()] == before, "\n".join(run.log)


@pytest.mark.parametrize("seed", range(10))
def test_deleting_every_fact_leaves_no_word_of_them(tmp_path, seed):
    run = _Run(seed, tmp_path)
    run._person = lambda: None
    for _ in range(5):
        run.now += 3600
        run.read(run.dice.sample(SENTENCES, 5))
    for r in run.store().all():
        run.store().delete(r.id)
    left = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    assert not [w for w in ("Berlin", "Mila", "Kiel", "Lyon", "Sevilla", "Tarek", "nurse") if w in left], left
