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
    "ok okay please something tell thank thanks thing things want why work works"
    .split()
)

#: Words that ask for an amount, a price or a time. ``BM25.coverage`` can count
#: one only for a text that holds it.
QUESTION_WORDS = frozenset("cost many much price time".split())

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
        # Standard BM25 idf with the +1 inside the log (never negative)
        self._idf = {
            term: math.log(1 + (self._n - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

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

    def coverage(self, query: str, docs: list[int], *,
                 question_words_only_if_held: bool = False) -> list[float]:
        """IDF-weighted fraction of *query*'s distinct terms that occur in each
        of *docs* (indexes into the indexed texts), in the order given.

        Words in ``QUERY_FILLER`` are not counted. A query term matches any indexed term with the same ``stem`` and weighs as the
        rarest of them; a term with no indexed match weighs as much as the
        rarest possible term. With *question_words_only_if_held*, a word of
        ``QUESTION_WORDS`` is left out of the terms of each doc that does not
        hold it. Every value is 0.0 when the query has no counted
        terms or the index is empty; otherwise each lies in [0, 1]."""
        total, weight, _, lacked = self._match(query, docs, question_words_only_if_held)
        return [weight[d] / (total - lacked[d]) if total - lacked[d] > 1e-9 else 0.0
                for d in docs]

    def matched_terms(self, query: str, docs: list[int]) -> list[int]:
        """How many of *query*'s distinct counted terms (see ``coverage``) occur
        in each of *docs*, in the order given."""
        _, _, count, _ = self._match(query, docs)
        return [count[d] for d in docs]

    def subject_terms(self, query: str) -> int:
        """How many distinct terms ``coverage`` counts in *query* besides the
        words of ``QUESTION_WORDS``."""
        asking = {stem(w) for w in QUESTION_WORDS}
        return sum(stem(term) not in asking for term in self._counted(query))

    def asks_for_an_amount(self, query: str) -> bool:
        """Whether *query* holds a word of ``QUESTION_WORDS``."""
        asking = {stem(w) for w in QUESTION_WORDS}
        return any(stem(term) in asking for term in tokenize(query))

    def counted_terms(self, query: str) -> int:
        """How many distinct terms of *query* ``coverage`` and ``matched_terms``
        count."""
        return len(self._counted(query))

    def unindexed_terms(self, query: str) -> set[str]:
        """The counted terms of *query* (see ``coverage``) that no indexed text
        holds in any form ``coverage`` would match."""
        return {term for term in self._counted(query) if not self._variants(term)}

    def _counted(self, query: str) -> set[str]:
        return set(tokenize(query, self._stop_words)) - QUERY_FILLER

    def _variants(self, term: str) -> list[str]:
        """The indexed terms that share *term*'s ``stem``."""
        root = stem(term)
        return [v for v in {term} | {b + s for b in (root, root + "e")
                                     for s in ("", "s", "es", "d", "ed", "ing")}
                if v in self._postings and stem(v) == root]

    def _match(self, query: str, docs: list[int],
               question_words_only_if_held: bool = False):
        """``(total weight, matched weight per doc, matched term count per doc,
        left-out weight per doc)`` of *query*'s counted terms against *docs*;
        the total is 0.0 when the query has no counted terms or the index is
        empty. The left-out weight is that of the ``QUESTION_WORDS`` terms a doc
        does not hold, with *question_words_only_if_held*, else 0.0."""
        terms = self._counted(query)
        weight = dict.fromkeys(docs, 0.0)
        count = dict.fromkeys(docs, 0)
        lacked = dict.fromkeys(docs, 0.0)
        if not terms or not self._n:
            return 0.0, weight, count, lacked
        unseen = math.log(1 + (self._n + 0.5) / 0.5)
        asking = {stem(w) for w in QUESTION_WORDS} if question_words_only_if_held else set()
        total = 0.0
        for term in terms:
            variants = self._variants(term)
            w = max((self._idf[v] for v in variants), default=unseen)
            total += w
            hit = {i for v in variants for i, _ in self._postings[v] if i in weight}
            for i in hit:
                weight[i] += w
                count[i] += 1
            if stem(term) in asking:
                for i in lacked:
                    if i not in hit:
                        lacked[i] += w
        return total, weight, count, lacked
