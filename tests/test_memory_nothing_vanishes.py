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

TOWNS = ["Berlin", "Munich", "Bern", "LA", "Linz, Austria", "Graz"]
NAMES = ["Mila", "Tim", "Anna", "Tarek"]
NUMBERS = ["7", "8", "82", "82.5", "1,500", "500", "-5", "5"]
#: One of each is filled in at random, so that sentences about the same thing meet all the time.
PATTERNS = {
    "home": ["User lives in {town}", "User no longer lives in {town}", "User currently lives in {town}", "User works in {town}",
             "User lived in {town} and lives in {town} now"],
    "family": ["User has a daughter named {name} who is {n}", "User has a daughter named {name} who is {n} years old.",
               "User has a daughter named {name} who is {n} and allergic to nuts", "{name} is not allergic to nuts",
               "{name} is {name}'s sister", "{name} is allergic to nuts, {name} is not"],
    "numbers": ["User weighs {n} kg", "User pays {n} euros rent", "User keeps the freezer at {n} degrees", "User does not pay {n} euros rent"],
    "de": ["Der Nutzer wohnt in {town}", "Der Nutzer wohnt nicht mehr in {town}", "Der Nutzer hat einen Sohn namens {name}, {n} Jahre alt",
           "Der Nutzer h\u00f6rt in {town} auf", "Der Nutzer h\u00f6rt in {town} nicht auf"],
    "fr": ["L'utilisateur habite \u00e0 {town}", "L'utilisateur n'habite plus \u00e0 {town}", "L'utilisateur a {n} chats"],
    "es": ["El usuario vive en {town}", "El usuario ya no vive en {town}", "El usuario tiene {n} perros"],
}
NOTS = {"not", "no", "longer", "nicht", "plus", "n"}
ANSWERS = ["changed", "changed", "changed", "same", "same", "new", "maybe"]


def _sentence(dice: random.Random, topic: str) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: dice.choice({"town": TOWNS, "name": NAMES, "n": NUMBERS}[m[1]]), dice.choice(PATTERNS[topic]))


def _telling(text: str) -> tuple[set, set]:
    """The names and numbers of *text*, and its words for "not"."""
    words = re.findall(r"(?<!\w)-?\d+(?:[.,]\d+)*|\w+", text)
    names = {w.lower() for w in words if w[0].isupper()} | {w for w in words if w[-1].isdigit()}
    return names - {"user", "der", "nutzer", "sohn", "jahre", "l", "el"}, {w.lower() for w in words if w.lower() in NOTS}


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
        self.topics = self.dice.sample(sorted(PATTERNS), 2)
        self.taken: list[str] = []

    def sentences(self, many: int) -> list[str]:
        return list(dict.fromkeys(_sentence(self.dice, self.dice.choice(self.topics)) for _ in range(many)))

    def store(self) -> MemoryStore:
        return MemoryStore("owner", "chat", root=self.root)

    def _verdict(self) -> str:
        if self.dice.random() < 0.4:
            self._person()
        answer, number = self.dice.choice(ANSWERS), self.dice.choice([None, 0, 1, 1, 1, 2, 3, 9])
        self.log.append(f"    the model says {answer} {number}")
        return self.dice.choice([json.dumps({"answer": answer, **({} if number is None else {"number": number})})] * 9 + ["Hm."])

    def _person(self) -> None:
        store = self.store()
        act = self.dice.choice(["delete", "edit", "both", "type", *["accept", "reject"] * (2 if store._load_corrections() else 0)])
        records, before = store.all(), _texts(store)
        if act == "type":
            text = self.sentences(1)[0]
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
        # What the person took away: of the sentences learned so far, and of those of this pass.
        self.taken += [t for t in before if t not in texts]
        self.learned = [s for s in self.learned if _stands(s, texts)]
        self.apart = [pair for pair in self.apart if set(pair) <= {r.text for r in self.store().all()}]

    def read(self, sentences: list[str], *, again: bool = False, said=None) -> None:
        self.log.append(f"  read{' once more' if again else ''}: {sentences}")
        self.taken = []
        facts = json.dumps({"facts": [{"fact": s, "confidence": 0.9} for s in sentences]})
        run_consolidation(self.store(), "The conversation.", lambda p: self._verdict() if "NEW:" in p else facts,
                          now=self.now, again=again, said=said)
        self.learned += [s for s in sentences if s not in self.learned and not _stands(s, self.taken)]

    def check(self) -> None:
        store = self.store()
        texts = _texts(store)
        turned_down = {key[2] for key in store._load_dismissed()}
        for sentence in self.learned:
            if sentence.casefold() in turned_down:
                continue
            assert _stands(sentence, texts), "\n".join(
                [f"{sentence!r} is gone: {' / '.join(x.strip() for x in self.log[-9:])}", *self.log, "left:", *texts])
        for one, other in self.apart:
            for r in store.all():
                said = [r.text, *(w.text for w in earlier(r))]
                assert not {one, other} <= set(said), "\n".join([f"put together again: {one!r}, {other!r}", *self.log])


@pytest.fixture(autouse=True)
def _writes(monkeypatch):
    monkeypatch.setattr("localm.memory.consolidate.writes_allowed", lambda surface: True)


@pytest.mark.parametrize("block", range(6))
def test_no_name_number_or_not_of_a_learned_sentence_vanishes(tmp_path, monkeypatch, block):
    """30 memories of 10 passes each per block. Every kind of step has to come up in every block, except a
    changed fact that is gone meanwhile (``test_the_person_deletes_the_fact_while_the_model_decides``)."""
    steps: Counter = Counter()
    land = consolidate._land

    def counted(records, step, now, cards):
        waiting = len(cards)
        outcome = land(records, step, now, cards)
        steps[step.kind, "card" if len(cards) > waiting else outcome] += 1
        return outcome
    monkeypatch.setattr(consolidate, "_land", counted)
    acts: Counter = Counter()
    for seed in range(block * 30, block * 30 + 30):
        run = _Run(seed, tmp_path / str(seed), acts)
        for _ in range(10):
            run.now += run.dice.choice([60, 86_400])
            run._person()
            run.read(run.sentences(run.dice.randint(1, 5)), again=run.dice.random() < 0.3,
                     said=run.dice.choice([None, (run.now, run.now)]))
            run.check()
    print(f"steps {dict(steps)} acts {dict(acts)}")
    assert {("new", "added"), ("same", "noop"), ("changed", "updated"), ("changed", "card"),
            ("below", "updated")} <= steps.keys(), f"{steps}"
    assert acts.keys() >= {"delete", "edit", "both", "accept", "reject", "type"}, f"{acts}"


@pytest.mark.parametrize("seed", range(20))
def test_the_same_conversation_read_again_changes_nothing(tmp_path, seed):
    run = _Run(seed, tmp_path)
    run._person = lambda: None
    sentences = run.sentences(8)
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
        run.read(run.sentences(5))
    for r in run.store().all():
        run.store().delete(r.id)
    left = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*") if p.is_file())
    assert not [w for w in ("Berlin", "Munich", "Linz", "Graz", "Mila", "Anna", "Tarek", "82.5", "1,500", "rent") if w in left], left
