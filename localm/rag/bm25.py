# SPDX-License-Identifier: AGPL-3.0-or-later
"""Minimal BM25 ranking - pure stdlib, fast enough for home-scale corpora.

A few thousand chunks score in single-digit milliseconds; this is the
always-available retrieval baseline (the ctypes GGUF binding has no
embedding support, so vectors can never be assumed).
"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter
from typing import Optional

from localm.textlang import (
    BEFORE_NOT, ORDINARY_IN_ENGLISH, SMALL_WORDS, as_one, asking_words, language_of, left_out, tells_no_language)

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

#: Share of the indexed texts in one language from which one small word is enough for a
#: query in it, and from which a query that tells no language is taken to be in it.
_OFTEN, _MOSTLY = 0.2, 0.8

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


#: Endings of the forms of one word, the longest first, and the letters a word keeps at
#: least when one is cut off.
_ENDINGS: dict[str, tuple[int, tuple[str, ...]]] = {
    "de": (4, ("ern", "em", "en", "er", "es", "e", "n", "s")),
    "es": (5, ("os", "as", "es", "o", "a", "e", "s")),
}


def root(term: str, lang: str) -> str:
    """*term* without the longest of the endings of *lang* that leaves enough letters."""
    keep, endings = _ENDINGS.get(lang, (0, ()))
    for ending in endings:
        if term.endswith(ending) and len(term) - len(ending) >= keep:
            return term[:-len(ending)]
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


class BM25:
    """Index a list of texts once; score queries against all of them."""

    # In a ``visible`` index: the place of each text of the shared postings, -1 for
    # a text that is not visible.
    _place: list[int] | None = None

    def __init__(self, texts: list[str], stop_words: frozenset[str] | None = None,
                 languages: bool = False) -> None:
        """*stop_words* are left out of every text and query. With *languages*, the
        small words of a German, French or Spanish text do not count in it either, nor
        those of a query's own language in the query; ``plain`` is the index without that."""
        # Applied to BOTH sides: indexed here, queries in scores(). Filtering at
        # index time also keeps stopwords out of the IDF table and document
        # lengths, so a stopword contributes no lexical signal at all.
        self._stop_words = stop_words
        # With *languages*: the language of each text, None for English and unknown,
        # and how many of its words count. The postings hold every word.
        self._langs: list[Optional[str]] | None = [] if languages else None
        self._counting: list[int] = []
        self._foreign: frozenset[str] = frozenset()
        self._lengths: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        df: Counter = Counter()
        for i, text in enumerate(texts):
            tokens = tokenize(text, stop_words)
            if self._langs is not None:
                self._langs.append(language_of(text))
                small = left_out(self._langs[-1])
                self._counting.append(sum(t not in small for t in tokens) if small else len(tokens))
            tf = Counter(tokens)
            self._lengths.append(len(tokens))
            for term, count in tf.items():
                if term not in self._postings:
                    self._postings[term] = []
                self._postings[term].append((i, count))
            df.update(tf.keys())
        self._n = len(texts)
        self._set_languages()
        self._idf = {term: _idf(self._n, count) for term, count in df.items()}

    def _set_languages(self) -> None:
        """Set what follows from ``_langs`` and the lengths of the texts."""
        self._foreign = frozenset(filter(None, self._langs or ()))
        self._small = {word: frozenset(lang for lang in self._foreign if word in left_out(lang))
                       for word in frozenset().union(*map(left_out, self._foreign))}
        shares = {lang: self._langs.count(lang) / self._n for lang in self._foreign} if self._langs else {}
        self._mostly = next((lang for lang, share in shares.items() if share >= _MOSTLY), None)
        # Points a query needs (textlang.language_of).
        self._needs = {lang: 2 if share >= _OFTEN else 4 for lang, share in shares.items()}
        counting = self._lengths if self._langs is None else self._counting
        self._avg_len = (sum(counting) / self._n) if self._n else 0.0

    def plain(self) -> BM25:
        """This index as built without *languages*, sharing its postings."""
        out = copy.copy(self)
        out._langs = None
        out._set_languages()
        return out

    def visible(self, keep: list[int]) -> BM25:
        """This index as built from the texts *keep* (ascending) alone, sharing its
        postings."""
        out = copy.copy(self)
        out._place = [-1] * self._n
        for new, old in enumerate(keep):
            out._place[old] = new
        out._lengths = [self._lengths[i] for i in keep]
        if self._langs is not None:
            out._langs = [self._langs[i] for i in keep]
            out._counting = [self._counting[i] for i in keep]
        out._n = len(keep)
        out._set_languages()
        out._idf = {}
        return out

    def _texts_with(self, term: str) -> list[tuple[int, int]]:
        """``(text, count)`` of each indexed text that holds *term* as a word that
        counts there."""
        found = self._postings.get(term) or []
        if self._place is not None:
            found = [(self._place[i], f) for i, f in found if self._place[i] >= 0]
        small_in = self._small.get(term)
        if small_in and self._langs is not None:
            found = [(i, f) for i, f in found if self._langs[i] not in small_in]
        return found

    def _holding(self, term: str) -> int:
        """How many indexed texts hold *term*, as a small word, too."""
        found = self._postings.get(term) or []
        return len(found) if self._place is None else sum(self._place[i] >= 0 for i, _ in found)

    def _idf_of(self, term: str) -> float:
        """The idf of the indexed *term*."""
        return (self._idf[term] if self._place is None and term not in self._small
                else _idf(self._n, len(self._texts_with(term))))

    def scores(self, query: str) -> list[float]:
        """BM25 score of *query* against every indexed text, in index order."""
        out = [0.0] * self._n
        if not self._n or not self._avg_len:
            return out
        lengths = self._lengths if self._langs is None else self._counting
        lang = self._read_as(query)
        seen = set()
        for term in self._terms(query):
            forms = self._variants(term, lang) if lang else [term] if self._texts_with(term) else []
            if not forms or lang and tuple(forms) in seen:
                continue
            seen.add(tuple(forms))
            idf = max(map(self._idf_of, forms))
            postings: Counter[int] = Counter()
            for form in forms:
                postings.update(dict(self._texts_with(form)))
            for i, f in postings.items():
                denom = f + _K1 * (1 - _B + _B * lengths[i] / self._avg_len)
                out[i] += idf * (f * (_K1 + 1)) / denom
        return out

    def _terms(self, query: str) -> list[str]:
        """The words of *query* that are looked up: all but the stop words and, with
        *languages*, the small words of its own language and those that count in none of
        the indexed texts. All but the stop words when nothing else is
        left."""
        terms = tokenize(query, self._stop_words)
        if self._langs is None:
            return terms
        own = left_out(self._read_as(query))
        gone = self._small.keys() - ORDINARY_IN_ENGLISH
        return [t for t in terms if t not in own
                and not (t in gone and not self._texts_with(t))] or terms

    def language(self, query: str) -> Optional[str]:
        """"de", "fr" or "es" when *query* tells that it is in it, else None
        (``textlang.language_of``). It has to tell a language the more clearly, the fewer
        of the indexed texts are in it. None without *languages*."""
        return None if self._langs is None else language_of(query, self._needs)

    def _read_as(self, query: str) -> Optional[str]:
        """``language``, or the language nearly all indexed texts are in for a *query*
        that tells none."""
        return self._mostly if self._mostly and tells_no_language(query) else self.language(query)

    def subject(self, query: str) -> set[str]:
        """The counted terms of *query* (see ``coverage``) without the small words and
        the ``textlang.asking_words`` (or their plural with s) of its language, English
        when none is told: what it is about."""
        lang = self._read_as(query) or "en"
        asking, small = asking_words(query, lang), SMALL_WORDS[lang]
        return {t for t in self.counted(query)
                if t not in small and t not in asking and t.removesuffix("s") not in asking
                and t not in BEFORE_NOT}

    def language_of(self, doc: int) -> Optional[str]:
        """"de", "fr" or "es" for an indexed text known to be in it, else None."""
        return self._langs[doc] if self._langs is not None else None

    def coverage(self, query: str, docs: list[int],
                 terms: Optional[set[str]] = None) -> list[float]:
        """IDF-weighted fraction of *query*'s distinct terms that occur in each
        of *docs* (indexes into the indexed texts), in the order given.

        Words in ``QUERY_FILLER`` are not counted; *terms* are the terms to count
        instead of all others. A query term matches any indexed term with the same
        ``stem``, or ``root`` in the language of the query, and weighs as the rarest of them; a term with no indexed match
        weighs as much as one in a single text (without *languages* more than that). Every value is 0.0 when there are
        no counted terms or the index is empty; otherwise each lies in [0, 1], rounded to
        nine places."""
        total, weight, _ = self._match(query, docs, terms)
        if not total:
            return [0.0] * len(docs)
        return [round(weight[d] / total, 9) for d in docs]

    def weight_of(self, query: str, term: str) -> float:
        """What *term* of *query* weighs in ``coverage``."""
        return self._match(query, [], {term})[0]

    def matched_terms(self, query: str, docs: list[int],
                      terms: Optional[set[str]] = None) -> list[int]:
        """How many of *query*'s distinct counted terms (see ``coverage``) occur
        in each of *docs*, in the order given. The pieces of a word with a hyphen or an
        apostrophe ("aujourd'hui") count once."""
        _, _, count = self._match(query, docs, terms)
        return [count[d] for d in docs]

    def counted_terms(self, query: str) -> int:
        """How many distinct terms of *query* ``matched_terms`` counts."""
        return len(as_one(self.counted(query), query))

    def unindexed_terms(self, query: str) -> set[str]:
        """The counted terms of *query* (see ``coverage``) that no indexed text
        holds in any form ``coverage`` would match."""
        lang = self._read_as(query)
        return {term for term in self.counted(query) if not self._variants(term, lang)}

    def held_terms(self, query: str) -> int:
        """How many counted terms of *query* (see ``matched_terms``) some indexed
        text holds."""
        return len(as_one(self.counted(query) - self.unindexed_terms(query), query))

    def shares_phrase(self, query: str, text: str) -> bool:
        """Whether two words that stand next to each other in *query* stand next
        to each other in *text*, in that order, compared by ``stem``. Each of
        the two is a counted query term, at least three characters long and in
        no more than half of the indexed texts (in any number of them when
        there are at most two). Characters of space-free scripts need
        ``_CJK_PHRASE_CHARS`` in a row instead."""
        counted = self.counted(query)
        most = max(2, self._n // 2)
        lang = self._read_as(query)

        def distinctive(term: str) -> bool:
            variants = self._variants(term, lang)
            return (len(term) >= 3 and term in counted and bool(variants)
                    and max(len(self._texts_with(v)) for v in variants) <= most)

        def runs(tokens: list[str], size: int):
            return zip(*(tokens[i:] for i in range(size)), strict=False)

        asked, held = tokenize(query), tokenize(text)
        pairs = {tuple(map(stem, run)) for run in runs(asked, 2)
                 if run[0] != run[1] and all(map(distinctive, run))}
        chars = {run for run in runs(asked, _CJK_PHRASE_CHARS)
                 if all(len(c) == 1 and _is_cjk(c) for c in run)}
        return (any(tuple(map(stem, run)) in pairs for run in runs(held, 2))
                or any(run in chars for run in runs(held, _CJK_PHRASE_CHARS)))

    def counted(self, query: str) -> set[str]:
        """The terms of *query* that ``coverage`` and ``matched_terms`` count."""
        return set(self._terms(query)) - QUERY_FILLER

    def _variants(self, term: str, lang: Optional[str]) -> list[str]:
        """The indexed terms that share *term*'s ``stem``, or its ``root`` in *lang*, the
        language the query is read in."""
        base = stem(term)
        found = {v for v in {term} | {b + s for b in (base, base + "e")
                                      for s in ("", "s", "es", "d", "ed", "ing")} if stem(v) == base}
        if lang in _ENDINGS:
            base = root(term, lang)
            found |= {v for v in {base} | {base + e for e in _ENDINGS[lang][1]} if root(v, lang) == base}
        return sorted(v for v in found if self._texts_with(v))

    def _match(self, query: str, docs: list[int], terms: Optional[set[str]] = None):
        """``(total weight, matched weight per doc, matched term count per doc)``
        of *query*'s counted terms against *docs*; the total is 0.0 when the
        query has no counted terms or the index is empty. A term that no text holds weighs
        as if none did, in German, French and Spanish as if one did; one that only texts
        hold in which it is a small word weighs by their number."""
        terms = self.counted(query) if terms is None else terms
        weight = dict.fromkeys(docs, 0.0)
        count = dict.fromkeys(docs, 0)
        if not terms or not self._n:
            return 0.0, weight, count
        lang = self._read_as(query)
        total = 0.0
        word_of = {term: word for word in as_one(terms, query) for term in word}
        counted: set = set()
        for term in terms:
            variants = self._variants(term, lang)
            w = (max(map(self._idf_of, variants)) if variants
                 else _idf(self._n, self._holding(term) or (1 if lang else 0)))
            total += w
            hit = {i for v in variants for i, _ in self._texts_with(v) if i in weight}
            for i in hit:
                weight[i] += w
                count[i] += (i, word_of[term]) not in counted
                counted.add((i, word_of[term]))
        return total, weight, count
