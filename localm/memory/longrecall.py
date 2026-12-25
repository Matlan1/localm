# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which facts of more than SHORT_TEXT_LEN characters a message means, and where in them.

A long fact is searched part by part (``passages.parts``). By words it is meant when the
words the message is about stand in it with at least WORD_SHARE of their weight; by meaning
when its best part is near enough."""

from __future__ import annotations

import base64
import hashlib
import threading
from array import array
from pathlib import Path
from typing import NamedTuple, Optional, Sequence

from localm.rag.bm25 import BM25, ENGLISH_STOP_WORDS
from localm.textlang import SMALL_WORDS, as_one, asking_words, foreign_language, language_of, small_words, telling_words

#: Share of the weight of a message's topic words that has to stand in a fact.
WORD_SHARE = 1 / 3
#: Parts of one fact that are named as the places that matched.
_PLACES = 3
#: How much farther than the best part another one may be to be named, too.
_NEARLY = 0.05
#: Weight a word has at least.
_LEAST = 0.1


class Found(NamedTuple):
    """What a message found in one long fact: how strongly (0 to 1), "meaning" or "word", and
    the places."""

    score: float
    how: str
    places: tuple[tuple[int, int], ...]


def model_of(embed_fn) -> str:
    """The name of the model behind *embed_fn* with the size of its file, "" when it has none."""
    while getattr(embed_fn, "_fn", None) is not None:
        embed_fn = embed_fn._fn
    path = getattr(getattr(embed_fn, "__self__", None), "model_path", None)
    if not path:
        return ""
    try:
        return f"{Path(str(path)).name}:{Path(str(path)).stat().st_size}"
    except OSError:
        return Path(str(path)).name


# ---- vectors --------------------------------------------------------------- #

def pack(vectors: Sequence[Sequence[float]]) -> str:
    """*vectors* (of one length) with one byte per number, each scaled by its largest one."""
    out = array("b")
    for vec in vectors:
        most = max(map(abs, vec)) or 1.0
        out.extend(round(x / most * 127) for x in vec)
    return base64.b64encode(out.tobytes()).decode("ascii")


def is_whole(parts: dict) -> bool:
    """Whether *parts*, the vectors of one text as they are kept, has all it says it has."""
    count, size, packed = parts.get("n"), parts.get("d"), parts.get("q")
    return (isinstance(count, int) and isinstance(size, int) and count > 0 and size > 0
            and isinstance(packed, str) and len(packed) == (count * size + 2) // 3 * 4)


def nearness(packed: str, count: int, vector: Sequence[float]) -> Optional[list[float]]:
    """The cosine of *vector* to each of the *count* packed ones; None when they do not have
    its length."""
    try:
        raw = base64.b64decode(packed, validate=True)
    except (ValueError, TypeError):
        return None
    size = len(vector)
    if not size or len(raw) != count * size:
        return None
    try:
        import numpy as np
        held = np.frombuffer(raw, dtype="int8").reshape(count, size).astype("float32")
        asked = np.asarray(vector, dtype="float32")
        lengths = np.linalg.norm(held, axis=1) * float(np.linalg.norm(asked))
        return [float(x) for x in np.divide(held @ asked, lengths, out=np.zeros(count, "float32"), where=lengths > 0)]
    except ImportError:
        numbers = array("b", raw)
        own = sum(x * x for x in vector) ** 0.5
        out = []
        for at in range(0, len(numbers), size):
            row = numbers[at:at + size]
            length = sum(x * x for x in row) ** 0.5 * own
            out.append(sum(a * b for a, b in zip(row, vector, strict=True)) / length if length else 0.0)
        return out


# ---- words ----------------------------------------------------------------- #

class _Index:
    """The word search over the parts of some long texts."""

    def __init__(self, texts: Sequence[str]) -> None:
        from .passages import parts
        self.cut = [parts(text) for text in texts]
        self.owner = [n for n, cut in enumerate(self.cut) for _ in cut]
        self.first = [0]
        for cut in self.cut:
            self.first.append(self.first[-1] + len(cut))
        self.langs = [language_of(text) for text in texts]
        self.words = BM25([text[a:b] for text, cut in zip(texts, self.cut, strict=True) for a, b in cut],
                          stop_words=ENGLISH_STOP_WORDS, languages=True)

    def topic(self, query: str) -> tuple[set[str], Optional[str]]:
        """What *query* is about, without the small and asking words of its language, and that
        language, None for English."""
        from localm.rag._store.search import _is_word
        telling = telling_words(query)
        lang = language_of(query) or (language_of(query, {"de": 2, "fr": 2, "es": 2}) if telling else None)
        drop = small_words(telling) | asking_words(query, lang or "en") | SMALL_WORDS[lang or "en"]
        return {t for t in self.words.counted(query) if _is_word(t)
                and t not in drop and t.removesuffix("s") not in drop}, lang

    def find(self, query: str) -> dict[int, Found]:
        """The texts *query* means by its words, by their place in the list."""
        topic, lang = self.topic(query)
        every = list(range(len(self.owner)))
        found: dict[int, Found] = {}
        one = {t: {d for d, c in zip(every, self.words.coverage(query, every, {t}), strict=True) if c} for t in topic}
        whole = as_one(topic, query)
        held = {w: set.intersection(*(one[t] for t in w)) for w in whole}
        weight = {w: max(_LEAST, *(self.words.weight_of(query, t) for t in w)) for w in whole}
        total = sum(weight.values())
        for n, cut in enumerate(self.cut):
            own = self.langs[n]
            if lang and own and own != lang:
                continue
            here: dict[int, float] = {}
            got = 0.0
            for w in whole:
                docs = [d for d in held[w] if self.first[n] <= d < self.first[n + 1]]
                if w <= SMALL_WORDS.get(own or "en", frozenset()):
                    continue
                got += weight[w] if docs else 0.0
                for d in docs:
                    here[d] = here.get(d, 0.0) + weight[w]
            if total and got / total >= WORD_SHARE:
                best = sorted(here, key=lambda d: (-here[d], d))[:_PLACES]
                found[n] = Found(got / total, "word", tuple(sorted(cut[d - self.first[n]] for d in best)))
        return found


_kept: dict[bytes, _Index] = {}
_kept_lock = threading.Lock()


def _index(texts: Sequence[str]) -> _Index:
    """The index of *texts*; the last two are kept, because a store is opened for each message."""
    key = hashlib.sha256("\0".join(texts).encode("utf-8", "surrogatepass")).digest()
    with _kept_lock:
        known = _kept.pop(key, None)
        if known is not None:
            _kept[key] = known
            return known
    made = _Index(texts)
    with _kept_lock:
        _kept[key] = made
        while len(_kept) > 2:
            del _kept[next(iter(_kept))]
    return made


def by_words(texts: Sequence[str], query: str) -> dict[int, Found]:
    """The *texts* (long facts) that *query* means by its words."""
    return _index(texts).find(query) if texts else {}


def by_meaning(texts: Sequence[str], near: Sequence[Optional[list[float]]], bar: float) -> dict[int, Found]:
    """The *texts* of which a part reaches *bar*; *near* are the cosines of their parts."""
    found = {}
    for n, row in enumerate(near):
        cosines = row or []
        best = max(cosines, default=0.0)
        if cosines and best >= bar:
            cut = _index(texts).cut[n]
            if len(cut) != len(cosines):
                continue                      # cut by another version
            close = sorted((i for i, c in enumerate(cosines) if c >= max(bar, best - _NEARLY)),
                           key=lambda i: (-cosines[i], i))[:_PLACES]
            found[n] = Found(min(1.0, best), "meaning", tuple(sorted(cut[i] for i in close)))
    return found


def together(texts: Sequence[str], fact: str) -> Optional[tuple[int, int]]:
    """``(text, part)`` where every topic word of the short *fact* stands in one part of one of
    *texts*, or in two that follow each other. None for a fact with fewer than two such words."""
    if not texts:
        return None
    index = _index(texts)
    topic, _lang = index.topic(fact)
    topic -= {"user", "nutzer", "benutzer", "utilisateur", "usuario"}
    if len(topic) < 2:
        return None
    every = list(range(len(index.owner)))
    held = [{d for d, c in zip(every, index.words.coverage(fact, every, {t}), strict=True) if c} for t in topic]
    for d in every:
        after = d + 1 if d + 1 < len(every) and index.owner[d + 1] == index.owner[d] else d
        if all(d in docs or after in docs for docs in held):
            return index.owner[d], d - index.first[index.owner[d]]
    return None


def nearest(near: Sequence[Optional[list[float]]], bar: float) -> Optional[tuple[int, int]]:
    """``(text, part)`` of the highest of the cosines *near* that reaches *bar*, or None."""
    best = max(((c, n, i) for n, row in enumerate(near) for i, c in enumerate(row or [])), default=(0.0, 0, 0))
    return (best[1], best[2]) if best[0] >= bar else None


def around(texts: Sequence[str], n: int, part: int) -> str:
    """The part of the text *n* with the ones before and after it."""
    cut = _index(texts).cut[n]
    return texts[n][cut[max(0, part - 1)][0]:cut[min(len(cut) - 1, part + 1)][1]].strip()


def same_language(query: str, text: str) -> bool:
    """Whether a model that knows only English can compare *query* with *text*."""
    return foreign_language(telling_words(query) | telling_words(text)) is None
