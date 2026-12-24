# SPDX-License-Identifier: AGPL-3.0-or-later
"""Minimal BM25 ranking - pure stdlib, fast enough for home-scale corpora.

A few thousand chunks score in single-digit milliseconds; this is the
always-available retrieval baseline (the ctypes GGUF binding has no
embedding support, so vectors can never be assumed).
"""

from __future__ import annotations

import math
import re
from collections import Counter

_K1 = 1.5
_B = 0.75

# Unicode-aware word runs: keeps accented latin, Cyrillic, Greek, Arabic,
# CJK, etc. (Python 3's \w is unicode by default; re.UNICODE is explicit).
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Scripts that are written without spaces between words (CJK ideographs,
# Hiragana, Katakana, Hangul). For these we have no reliable word boundary,
# so we fall back to per-character tokens: that lets a query character match
# a corpus character, which is the standard cheap approach for space-free
# scripts. Latin / Cyrillic / Arabic / etc. word runs are kept whole.
_CJK_RANGES = (
    (0x3040, 0x30FF),    # Hiragana + Katakana
    (0x3400, 0x4DBF),    # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),    # CJK Unified Ideographs
    (0xF900, 0xFAFF),    # CJK Compatibility Ideographs
    (0xAC00, 0xD7AF),    # Hangul syllables
    (0x20000, 0x2A6DF),  # CJK Unified Ideographs Extension B
)


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


# Common English function words. OPT-IN only (see tokenize/BM25 stop_words): a
# caller filters these from the LEXICAL index+query so a stopword can never be
# the SOLE basis of a match. On a small or topically-narrow corpus a stopword
# can land in few enough docs to earn a high IDF and, once max-normalised into
# the hybrid blend, outrank the true semantic match. Kept to genuine function
# words; non-English tokens are absent from the set and pass through untouched.
#
# NOT the default: localm.memory.store imports tokenize() and depends on
# stopwords SURVIVING (its self-reference check reads "i"/"me"/"my" from the raw
# token stream), and memory/coder keep their own relevance-gate stopword
# copies.
ENGLISH_STOP_WORDS = frozenset(
    "a an and are as at be been but by can could did do does done for from had has "
    "have he her him his i if in into is it its me my no not of on only or our over "
    "own same she should so some such than that the their them then there these they "
    "this to too under up us very was we were what when where which who will with "
    "would you your".split()
)


#: Question and conversation words that ``BM25.coverage`` does not count as
#: query terms (they say how something is asked, not what it is about).
QUERY_FILLER = frozenset(
    "about again anything describe explain hello hey hi how just know mean meant "
    "many much ok okay please something tell thank thanks thing things want why work works"
    .split()
)

#: Consecutive tokens ``BM25.shares_phrase`` needs when they are single
#: characters of a space-free script.
_CJK_PHRASE_CHARS = 4

_STEM_SUFFIXES = ("ing", "ed", "es", "s")


def stem(term: str) -> str:
    """*term* with one plural/tense suffix (ing, ed, es, s) and then a final
    "e" removed, keeping at least three characters; so "change", "changes",
    "changed" and "changing" share the stem "chang"."""
    for suffix in _STEM_SUFFIXES:
        if term.endswith(suffix) and len(term) - len(suffix) >= 3:
            term = term[:-len(suffix)]
            break
    if term.endswith("e") and len(term) > 3:
        term = term[:-1]
    return term


def tokenize(text: str, stop_words: frozenset[str] | None = None) -> list[str]:
    """Lowercase unicode word tokens.

    Word runs are split on unicode word boundaries (so accented latin,
    Cyrillic, Arabic, etc. survive instead of collapsing to nothing under
    the old ASCII-only rule). Characters from space-free scripts (CJK,
    Hangul) are emitted one token per character so a query can still match.

    When *stop_words* is given, tokens in that set are dropped (case is already
    folded above). Default None leaves every token in place; callers that need
    stopwords (e.g. the memory self-reference check) rely on that.
    """
    tokens: list[str] = []
    for run in _TOKEN_RE.findall(text.lower()):
        buf: list[str] = []
        for ch in run:
            if _is_cjk(ch):
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch)
        if buf:
            tokens.append("".join(buf))
    if stop_words:
        tokens = [t for t in tokens if t not in stop_words]
    return tokens


def _idf(n: int, count: int) -> float:
    """The standard BM25 idf of a term in *count* of *n* texts, with the +1 inside
    the log (never negative)."""
    return math.log(1 + (n - count + 0.5) / (count + 0.5))


class _VisiblePostings:
    """The postings of a ``BM25.visible`` index, worked out per term asked for."""

    def __init__(self, postings: dict, place: list[int]) -> None:
        self._postings, self._place = postings, place

    def get(self, term: str):
        return [(self._place[i], f) for i, f in self._postings.get(term, ())
                if self._place[i] >= 0] or None

    def __contains__(self, term: str) -> bool:
        return any(self._place[i] >= 0 for i, _ in self._postings.get(term, ()))

    def __getitem__(self, term: str):
        found = self.get(term)
        if found is None:
            raise KeyError(term)
        return found


class _VisibleIdf:
    """The idf table of a ``BM25.visible`` index, worked out per term asked for."""

    def __init__(self, postings: _VisiblePostings, n: int) -> None:
        self._postings, self._n = postings, n

    def get(self, term: str):
        found = self._postings.get(term)
        return None if found is None else _idf(self._n, len(found))

    def __getitem__(self, term: str) -> float:
        return _idf(self._n, len(self._postings[term]))


class BM25:
    """Index a list of texts once; score queries against all of them."""

    def __init__(self, texts: list[str],
                 stop_words: frozenset[str] | None = None) -> None:
        # Applied to BOTH sides: indexed here, queries in scores(). Filtering at
        # index time also keeps stopwords out of the IDF table and document
        # lengths, so a stopword contributes no lexical signal at all.
        self._stop_words = stop_words
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        df: Counter = Counter()
        for i, text in enumerate(texts):
            tokens = tokenize(text, stop_words)
            tf = Counter(tokens)
            self._lengths.append(len(tokens))
            for term, count in tf.items():
                if term not in self._postings:
                    self._postings[term] = []
                self._postings[term].append((i, count))
            df.update(tf.keys())
        self._n = len(texts)
        self._avg_len = (sum(self._lengths) / self._n) if self._n else 0.0
        self._idf = {term: _idf(self._n, count) for term, count in df.items()}

    def visible(self, keep: list[int]) -> BM25:
        """This index as built from the texts *keep* (ascending) alone, sharing its
        postings."""
        out = object.__new__(BM25)
        place = [-1] * self._n
        for new, old in enumerate(keep):
            place[old] = new
        out._stop_words = self._stop_words
        out._lengths = [self._lengths[i] for i in keep]
        out._n = len(keep)
        out._avg_len = (sum(out._lengths) / out._n) if out._n else 0.0
        out._postings = _VisiblePostings(self._postings, place)
        out._idf = _VisibleIdf(out._postings, out._n)
        return out

    def scores(self, query: str) -> list[float]:
        """BM25 score of *query* against every indexed text, in index order."""
        out = [0.0] * self._n
        if not self._n or not self._avg_len:
            return out
        terms = tokenize(query, self._stop_words)
        for term in terms:
            idf = self._idf.get(term)
            if idf is None:
                continue
            postings = self._postings.get(term)
            if not postings:
                continue
            for i, f in postings:
                denom = f + _K1 * (1 - _B + _B * self._lengths[i] / self._avg_len)
                out[i] += idf * (f * (_K1 + 1)) / denom
        return out

    def coverage(self, query: str, docs: list[int]) -> list[float]:
        """IDF-weighted fraction of *query*'s distinct terms that occur in each
        of *docs* (indexes into the indexed texts), in the order given.

        Words in ``QUERY_FILLER`` are not counted. A query term matches any indexed term with the same ``stem`` and weighs as the
        rarest of them; a term with no indexed match weighs as much as the
        rarest possible term. Every value is 0.0 when the query has no counted
        terms or the index is empty; otherwise each lies in [0, 1]."""
        total, weight, _ = self._match(query, docs)
        if not total:
            return [0.0] * len(docs)
        return [weight[d] / total for d in docs]

    def matched_terms(self, query: str, docs: list[int]) -> list[int]:
        """How many of *query*'s distinct counted terms (see ``coverage``) occur
        in each of *docs*, in the order given."""
        _, _, count = self._match(query, docs)
        return [count[d] for d in docs]

    def counted_terms(self, query: str) -> int:
        """How many distinct terms of *query* ``coverage`` and ``matched_terms``
        count."""
        return len(self._counted(query))

    def unindexed_terms(self, query: str) -> set[str]:
        """The counted terms of *query* (see ``coverage``) that no indexed text
        holds in any form ``coverage`` would match."""
        return {term for term in self._counted(query) if not self._variants(term)}

    def held_terms(self, query: str) -> int:
        """How many counted terms of *query* (see ``coverage``) some indexed
        text holds."""
        return len(self._counted(query) - self.unindexed_terms(query))

    def shares_phrase(self, query: str, text: str) -> bool:
        """Whether two words that stand next to each other in *query* stand next
        to each other in *text*, in that order, compared by ``stem``. Each of
        the two is a counted query term, at least three characters long and in
        no more than half of the indexed texts (in any number of them when
        there are at most two). Characters of space-free scripts need
        ``_CJK_PHRASE_CHARS`` in a row instead."""
        counted = self._counted(query)
        most = max(2, self._n // 2)

        def distinctive(term: str) -> bool:
            variants = self._variants(term)
            return (len(term) >= 3 and term in counted and bool(variants)
                    and max(len(self._postings[v]) for v in variants) <= most)

        def runs(tokens: list[str], size: int):
            return zip(*(tokens[i:] for i in range(size)), strict=False)

        asked, held = tokenize(query), tokenize(text)
        pairs = {tuple(map(stem, run)) for run in runs(asked, 2)
                 if run[0] != run[1] and all(map(distinctive, run))}
        chars = {run for run in runs(asked, _CJK_PHRASE_CHARS)
                 if all(len(c) == 1 and _is_cjk(c) for c in run)}
        return (any(tuple(map(stem, run)) in pairs for run in runs(held, 2))
                or any(run in chars for run in runs(held, _CJK_PHRASE_CHARS)))

    def _counted(self, query: str) -> set[str]:
        return set(tokenize(query, self._stop_words)) - QUERY_FILLER

    def _variants(self, term: str) -> list[str]:
        """The indexed terms that share *term*'s ``stem``."""
        root = stem(term)
        return [v for v in {term} | {b + s for b in (root, root + "e")
                                     for s in ("", "s", "es", "d", "ed", "ing")}
                if v in self._postings and stem(v) == root]

    def _match(self, query: str, docs: list[int]):
        """``(total weight, matched weight per doc, matched term count per doc)``
        of *query*'s counted terms against *docs*; the total is 0.0 when the
        query has no counted terms or the index is empty."""
        terms = self._counted(query)
        weight = dict.fromkeys(docs, 0.0)
        count = dict.fromkeys(docs, 0)
        if not terms or not self._n:
            return 0.0, weight, count
        unseen = math.log(1 + (self._n + 0.5) / 0.5)
        total = 0.0
        for term in terms:
            variants = self._variants(term)
            w = max((self._idf[v] for v in variants), default=unseen)
            total += w
            hit = {i for v in variants for i, _ in self._postings[v] if i in weight}
            for i in hit:
                weight[i] += w
                count[i] += 1
        return total, weight, count
