# SPDX-License-Identifier: AGPL-3.0-or-later
"""Searching a collection: BM25, cosine similarity and the relevance floor."""

from __future__ import annotations

import copy
import math
import operator
import re
import sys
import weakref
from pathlib import Path
from typing import Callable, Optional

from localm.debuglog import logger as _log
from localm.rag import store as _st

from localm.textlang import BEFORE_NOT, as_one

from ..bm25 import BM25, ENGLISH_STOP_WORDS, tokenize
from .cache import _COLLECTION_CACHE
from .confine import any_senders_own
from .leftout import senders
from .types import EmbedFn, RerankFn
from .vectors import _cosine, _maxnorm, _vectors_finite, _warn_numpy_degrade


#: Chunks handed to the reranker when ``Collection.query`` is given a
#: ``rerank_fn`` and no explicit ``rerank_candidates``.
DEFAULT_RERANK_CANDIDATES = 20

_WARNED_RERANK_DEGRADES: set = set()
_WARNED_UNCALIBRATED: set = set()


#: Absolute relevance floors applied by ``Collection.query(relevant_only=True)``
#: when the collection's vectors were built with one of these embedding models:
#: ``(strong, weak, coverage)``. A hit is relevant when its raw query cosine
#: reaches *strong*, or reaches *weak* while the hit holds at least *coverage*
#: of the query's IDF-weighted terms (``BM25.coverage``).
RELEVANCE_FLOORS: dict[str, tuple[float, float, float]] = {
    "bge-small-en-v1.5": (0.67, 0.60, 0.65),
    "nomic-embed-text-v1.5": (0.72, 0.56, 0.55),
}

#: Those of them that tell only English texts apart.
ENGLISH_ONLY_MODELS = frozenset({"bge-small-en-v1.5", "nomic-embed-text-v1.5"})

#: Floors, in the form of ``RELEVANCE_FLOORS``, for a hit that ranks below the
#: chunks the floors above are measured on (the top *k* by the blend, or the
#: reranker's candidate pool).
DEEP_RELEVANCE_FLOORS: dict[str, tuple[float, float, float]] = {
    "bge-small-en-v1.5": (0.71, 0.64, 0.65),
    "nomic-embed-text-v1.5": (0.74, 0.60, 0.65),
}


def calibrated_floors(model: str, *, deep: bool = False
                      ) -> Optional[tuple[float, float, float]]:
    """The ``RELEVANCE_FLOORS`` entry (``DEEP_RELEVANCE_FLOORS`` with *deep*)
    for the embedding model recorded as *model*: by that name, else by the
    sha256 of the file it is registered as, so a known model registered under
    another name keeps its floors. None for a model that has no measured
    floors."""
    known = known_model(model)
    return (DEEP_RELEVANCE_FLOORS if deep else RELEVANCE_FLOORS).get(known) if known else None


def known_model(model: str) -> Optional[str]:
    """The name in ``RELEVANCE_FLOORS`` of the embedding model recorded as *model*,
    found as ``calibrated_floors`` says, or None."""
    if model in RELEVANCE_FLOORS or not model:
        return model or None
    from localm.config import load_registry
    from localm.inference.embedder import known_embedding_model_for_sha256
    entry = load_registry().get(model)
    if not isinstance(entry, dict):
        return None
    return known_embedding_model_for_sha256(str(entry.get("sha256") or ""))


def _blend(lexical: list[float], cosines: Optional[list[float]]) -> list[float]:
    """*lexical* and the max-normalised *cosines* half and half; *lexical* without cosines."""
    if cosines is None:
        return lexical
    return [0.5 * lex + 0.5 * vec for lex, vec in zip(lexical, _maxnorm(cosines), strict=True)]


def _is_word(term: str) -> bool:
    """Whether *term* is more than a number, a single Latin letter or a piece of "isn't"."""
    return not (term.isdigit() or len(term) == 1 and term.isascii() or term in BEFORE_NOT)


def _best_first(scores: list[float]) -> list[int]:
    """The indexes of *scores* above 0, the highest first."""
    return [i for i in sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            if scores[i] > 0]


#: Phrasings that point back at the conversation rather than at a topic
#: ("why did that search fail", "your previous answer", "the second one").
#: Every alternative is a fixed sequence of words, so matching stays linear.
_CONVERSATION_REF_RE = re.compile(
    r"\b(?:that|this|those|these|it)\W*\Z"
    r"|\b(?:why|how|what|when|where)\s+(?:did|does|do|is|was|were|has|had)\s+"
    r"(?:that|this|those|these|it)\b"
    r"|\b(?:your|my|our)\s+(?:last|previous|earlier|first|second)\b"
    r"|\b(?:previous|last|earlier)\s+(?:answer|reply|message|response|question|search)\b"
    r"|\bwe\s+(?:just\s+)?(?:talked|discussed|said|did)\b"
    r"|\b(?:first|second|third|other|last)\s+one\b"
    r"|\b(?:say|explain|do|try)\s+(?:that|it)\s+again\b"
    r"|\byou\s+(?:just\s+)?(?:said|mentioned|wrote|suggested)\b"
    r"|\b(?:thing|part|point|bit|step|example|list)\s+(?:you|we|i)\s+"
    r"(?:just\s+)?(?:made|gave|meant|listed)\b"
    r"|\b(?:as|like)\s+i\s+(?:said|mentioned|asked)\b"
    r"|\b(?:above|earlier|previous|prior)\s+one\b",
    re.IGNORECASE)


#: "What does it say about treacle?", asked of a document.
_ASKED_OF_A_DOCUMENT_RE = re.compile(
    r"\b(?:did|does|do)\s+(?:that|this|those|these|it)\s+(?:say|mention)\s+(?:about|on)\s", re.IGNORECASE)


def asks_a_document(text: str) -> bool:
    """True for a *text* such as "What does it say about treacle?" that names a topic
    after it and refers to the conversation by nothing else."""
    return (_ASKED_OF_A_DOCUMENT_RE.search(text) is not None
            and not refers_to_conversation(_ASKED_OF_A_DOCUMENT_RE.sub(" ", text)))


def refers_to_conversation(text: str) -> bool:
    """True when *text* is phrased as a reference back to the conversation
    (see ``_CONVERSATION_REF_RE``)."""
    return _CONVERSATION_REF_RE.search(text) is not None


#: Coverage a hit needs under ``relevant_only`` when there is no calibrated
#: cosine: lexical-only scoring, vectors from a model not in RELEVANCE_FLOORS,
#: or a chunk stored without a vector.
LEXICAL_RELEVANCE_COVERAGE = 0.6

#: The same for a chunk in German, French or Spanish, whose word forms ``stem``
#: matches less often.
FOREIGN_LEXICAL_RELEVANCE_COVERAGE = 0.45

#: The coverage a chunk judged on keywords must reach when it ranks below the
#: top chunks (see ``DEEP_RELEVANCE_FLOORS``).
DEEP_LEXICAL_RELEVANCE_COVERAGE = 0.75

#: Distinct query words a chunk must contain to pass on that coverage, unless
#: the query is a single word or about one (``BM25.subject``).
LEXICAL_RELEVANCE_MIN_TERMS = 2


class _CollectionSearch:
    """Mixin of ``Collection``: querying a collection."""

    name: str
    dir: Path
    _meta: dict
    _chunks: list[dict]
    _vectors: Optional[list]
    _note_vector_degrade: Callable[..., None]
    embedding_model: Callable[[], Optional[str]]
    embedding_model_mixed: Callable[[], bool]
    _closed_sources: Callable[..., set]
    _has_vectors: Callable[..., bool]
    _snapshot_ref: Optional[weakref.ref]

    def open_view(self, sender: Optional[str] = None):
        """This collection as the key *sender* (``principal_id``), or every key but the
        owner's, searches it: without the documents ``_closed_sources`` names, whose words
        change neither the hits nor their scores. This instance itself when there are none.
        The view of a key that may search more than the others is made for this call only."""
        index = self._lexical_index()

        def build(sender=None):
            closed = self._closed_sources(sender)
            if not closed:
                return False, 0
            keep = [i for i, c in enumerate(self._chunks) if c.get("source") not in closed]
            view = copy.copy(self)
            view._snapshot_ref = view._vectors = view._norm_matrix = None
            view._chunks = view._bm25_source = [self._chunks[i] for i in keep]
            view._bm25, view._bm25_size = index.visible(keep), len(keep)
            extra = 5 * sys.getsizeof(keep)
            if self._vectors is not None and len(self._vectors) == len(self._chunks):
                view._vectors = [self._vectors[i] for i in keep]
                if self._norm_matrix is not None and self._norm_source is self._vectors:
                    view._norm_matrix = self._norm_matrix[keep]
                    view._norm_source = view._vectors
                    extra += view._norm_matrix.nbytes
            return view, extra

        docs = self._meta.get("docs", {})
        if sender and (any(sender in senders(e) for e in docs.values()) or any_senders_own(docs, sender)):
            view = build(sender)[0]
            return copy.copy(view) if view else self
        snap = self._snapshot_ref() if self._snapshot_ref is not None else None
        view = _COLLECTION_CACHE.open_view(snap, build) if snap is not None else build()[0]
        return copy.copy(view) if view else self

    def query(self, text: str, k: int = 4,
              embed_fn: Optional[EmbedFn] = None, *,
              relevant_only: bool = False,
              rerank_fn: Optional[RerankFn] = None,
              rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
              rerank_min_score: Optional[float] = None,
              rerank_lean_score: Optional[float] = None,
              context: Optional[str] = None) -> list[dict]:
        """Top-*k* chunks for *text*: max-normalised BM25, blended 50/50 with
        max-normalised cosine similarity when vectors cover the corpus and the
        query can be embedded. ``score`` is that blend, relative to the best
        chunk for this query, so the top hit scores near 1.0 however weak it is.

        With *relevant_only*, every scored chunk is also checked against an
        absolute floor before the top *k* are taken, and dropped when it falls
        below it, so a chunk that clears the floor is returned even when chunks
        that fail it rank above it by the blend: the raw cosine
        floors in ``RELEVANCE_FLOORS`` for the collection's embedding model, or
        ``LEXICAL_RELEVANCE_COVERAGE`` of the query's words (``BM25.coverage``;
        ``DEEP_LEXICAL_RELEVANCE_COVERAGE`` below the top chunks), or every
        query word that some chunk holds together with a phrase of the query
        (``BM25.shares_phrase``), for a chunk with no calibrated cosine. A chunk that
        holds the one word a query is about (``BM25.subject``; no number and no single
        letter) always clears it. Chunks that clear the floor for a chunk without a cosine
        take the places among the *k* (with *rerank_fn* among its candidates) that those
        clearing it by their cosine leave free. A query in German, French or Spanish on
        a collection whose embedding model tells only English apart is judged and ranked by
        its words alone, and as with ``BM25.plain`` when no chunk clears the floor that way.
        One that ``asks_a_document`` is no reference to the conversation without *context*.
        A query that ``refers_to_conversation`` keeps only hits over the strong cosine floor, and none without one. A
        query unrelated to the collection then returns [].

        With *rerank_fn*, the best *rerank_candidates* chunks by the blend above
        (never fewer than *k*, after the *relevant_only* floor) are re-scored by
        ``rerank_fn(query, chunk_texts)``, which returns one finite float per
        text, and the top *k* by that score are returned, each carrying
        ``rerank_score`` next to the blended ``score``. A *rerank_fn* that raises
        or returns the wrong number of scores, or a non-finite one, leaves the
        blended order in place and records why in ``rerank_degrade_reason``
        (None after a query that reranked or was not asked to).

        With *relevant_only*, *rerank_fn* and *rerank_min_score* together, the
        reranker's score replaces the floor above as the relevance gate: the
        whole candidate pool is reranked and only hits scoring at least
        *rerank_min_score* are returned, so a paraphrased question the floor
        would drop is kept when the reranker ranks its answer highly. The scale
        of *rerank_min_score* is the reranker's own. A query that
        ``refers_to_conversation`` keeps the floor above, and so does a query
        whose reranking degraded.

        With *rerank_lean_score* as well (a lower score on the same scale), a hit
        scoring below *rerank_min_score* is still returned when the reranker
        scores it at least *rerank_lean_score* and the first-stage signals agree
        on it (``_retrieval_agrees``): its raw cosine reaches the weak floor of
        ``RELEVANCE_FLOORS`` and every counted word of the query occurs somewhere
        in the collection. A short question with no context of its own ("How do
        I connect a phone?"), which the reranker scores low but not near zero,
        then still finds the document about it, while a question naming
        something the collection never mentions does not.

        With *relevant_only* and *context* (the user's previous message), a *text*
        that ``refers_to_conversation`` is searched as ``context`` followed by
        *text* and judged like any other question, so a follow-up such as "what
        does that resync do?" finds what the conversation was about.
        ``context_applied`` says whether the last query did this."""
        self.rerank_degrade_reason = None
        self.context_applied = False
        if not text.strip() or not self._chunks:
            return []
        conversational = relevant_only and refers_to_conversation(text)
        if conversational and context and context.strip():
            text = f"{context.strip()} {text}"
            conversational = False
            self.context_applied = True
        elif conversational:
            conversational = not asks_a_document(text)
        index = self._lexical_index()
        cosines = self._raw_cosines(text, embed_fn)
        lexical = _maxnorm(index.scores(text))
        scores = _blend(lexical, cosines)
        k = max(1, k)
        pool = k if rerank_fn is None else max(k, rerank_candidates)
        ranked = _best_first(scores)

        def judged() -> tuple[list[int], list[float]]:
            """The chunks that clear the floor, best first, and every chunk's score."""
            by_words = [] if cosines is None else self._relevant(
                text, _best_first(lexical), index, None, conversational, measured=pool)
            if cosines is not None and self._strange_to_model(index.language(text)):
                if by_words:
                    return by_words, lexical
                plain = index.plain()
                blended = _blend(_maxnorm(plain.scores(text)), cosines)
                return self._relevant(text, _best_first(blended), plain, cosines,
                                      conversational, measured=pool), blended
            near = self._relevant(text, ranked, index, cosines, conversational, measured=pool)
            held = set(near)
            return near + [i for i in by_words if i not in held], scores

        gate_min = None
        if relevant_only and rerank_fn is not None and not conversational:
            gate_min = rerank_min_score
        if relevant_only and gate_min is None:
            ranked, scores = judged()
        order = ranked[:pool]
        reranked: dict[int, float] = {}
        if rerank_fn is not None and (len(order) > 1
                                      or (gate_min is not None and order)):
            reranked = self._rerank_scores(text, order, rerank_fn)
            if reranked:
                order = sorted(order, key=lambda i: reranked[i], reverse=True)
                if gate_min is not None:
                    leaning = [i for i in order if reranked[i] < gate_min
                               and rerank_lean_score is not None
                               and reranked[i] >= rerank_lean_score]
                    agreed = self._retrieval_agrees(text, leaning, index, cosines)
                    order = [i for i in order
                             if reranked[i] >= gate_min or i in agreed]
            elif gate_min is not None:
                order, scores = judged()
        order = order[:k]
        if not reranked:
            order.sort(key=lambda i: scores[i], reverse=True)
        return [
            {**self._chunks[i], "score": round(scores[i], 4),
             **({"rerank_score": round(reranked[i], 4)} if reranked else {})}
            for i in order
        ]

    def _rerank_scores(self, text: str, order: list[int],
                       rerank_fn: RerankFn) -> dict[int, float]:
        """``rerank_fn``'s score for each chunk index in *order*; {} when it
        raised or returned something unusable, with the reason recorded in
        ``rerank_degrade_reason`` and logged once per distinct reason."""
        try:
            raw = rerank_fn(text, [self._chunks[i]["text"] for i in order])
            values = [float(v) for v in raw]
        except Exception as e:
            return self._note_rerank_degrade(
                f"reranking failed ({type(e).__name__}); "
                f"using the unreranked order")
        if len(values) != len(order):
            return self._note_rerank_degrade(
                f"the reranker returned {len(values)} scores for "
                f"{len(order)} chunks; using the unreranked order")
        if not all(math.isfinite(v) for v in values):
            return self._note_rerank_degrade(
                "the reranker returned a non-finite score; using the "
                "unreranked order")
        return dict(zip(order, values, strict=True))

    def _note_rerank_degrade(self, reason: str) -> dict[int, float]:
        """Record *reason* as why this query was not reranked and return {}."""
        self.rerank_degrade_reason = reason
        key = (str(self.dir), reason)
        if key not in _WARNED_RERANK_DEGRADES:
            _WARNED_RERANK_DEGRADES.add(key)
            _log.warning("RAG collection %r: %s", self.name, reason)
        return {}

    def _relevant(self, text: str, order: list[int], index: BM25,
                  cosines: Optional[list[float]],
                  conversational: bool, measured: Optional[int] = None) -> list[int]:
        """The members of *order* that clear the absolute relevance floor
        documented on ``query``, in the same order. *conversational* is whether
        *text* is judged as a reference back to the conversation. A chunk with a
        calibrated cosine is judged by ``RELEVANCE_FLOORS`` among the first
        *measured* members of *order* (all when None) and by
        ``DEEP_RELEVANCE_FLOORS`` after them, where an embedding model with no
        deep floors keeps none; a chunk without one is judged on keywords, by
        ``LEXICAL_RELEVANCE_COVERAGE`` among those first members and by
        ``DEEP_LEXICAL_RELEVANCE_COVERAGE`` after them, or at any rank by holding
        every query word some chunk holds and a phrase of the query. A chunk known to
        be in German, French or Spanish needs only ``FOREIGN_LEXICAL_RELEVANCE_COVERAGE``
        among the first. Unless *conversational*, a chunk with the only word of
        ``BM25.subject`` clears it whatever its rank and its cosine, when that is no number
        and no single letter."""
        if not order:
            return []
        floors = deep = None
        if cosines is not None and not self.embedding_model_mixed():
            floors = calibrated_floors(self.embedding_model() or "")
            deep = calibrated_floors(self.embedding_model() or "", deep=True)
            if floors is None:
                key = (str(self.dir), self.embedding_model())
                if key not in _WARNED_UNCALIBRATED:
                    _WARNED_UNCALIBRATED.add(key)
                    _log.info("RAG collection %r: no measured relevance floors for "
                              "embedding model %r; relevance-only queries match on "
                              "keywords", self.name, self.embedding_model())
        vectors = self._vectors or []
        coverage = index.coverage(text, order)
        held = index.held_terms(text)
        matched = index.matched_terms(text, order)
        subject = index.subject(text)
        about = list(zip(index.coverage(text, order, subject),
                         index.matched_terms(text, order, subject), strict=True))
        single_word = len(tokenize(text)) == 1
        named = any(map(_is_word, subject))
        words = index.matched_terms(text, order, {t for t in index.counted(text) if _is_word(t)})
        one_word = named and len(as_one(subject, text)) == 1
        head = len(order) if measured is None else measured

        def passes(rank: int, i: int, cov: float, terms: int) -> bool:
            if one_word and about[rank][0] >= 1 and not conversational:
                return True
            if floors is not None and i < len(vectors) and vectors[i]:
                judged_by = floors if rank < head else deep
                if judged_by is None:
                    return False
                strong, weak, need = judged_by
                if conversational:
                    return cosines[i] >= strong
                return cosines[i] >= strong or (cosines[i] >= weak and cov >= need)
            wanted = (DEEP_LEXICAL_RELEVANCE_COVERAGE if rank >= head
                      else FOREIGN_LEXICAL_RELEVANCE_COVERAGE if index.language_of(i)
                      else LEXICAL_RELEVANCE_COVERAGE)
            if conversational:
                return False
            if named and about[rank][1] >= LEXICAL_RELEVANCE_MIN_TERMS and about[rank][0] >= wanted:
                return True
            if not (terms >= LEXICAL_RELEVANCE_MIN_TERMS and words[rank] or single_word):
                return False
            return cov >= wanted or (
                terms == held and index.shares_phrase(text, self._chunks[i]["text"]))

        keep = [i for rank, (i, cov, terms)
                in enumerate(zip(order, coverage, matched, strict=True))
                if passes(rank, i, cov, terms)]
        if len(keep) < len(order):
            _log.debug("RAG collection %r: %d of %d hit(s) below the relevance "
                       "floor (%s%s)", self.name, len(order) - len(keep), len(order),
                       "cosine" if floors is not None else "keyword coverage",
                       ", conversation reference" if conversational else "")
        return keep

    def _strange_to_model(self, lang: Optional[str]) -> bool:
        """Whether *lang* is not English (None) and the collection's vectors come from one
        of ``ENGLISH_ONLY_MODELS``."""
        if self.embedding_model_mixed() or lang is None:
            return False
        return known_model(self.embedding_model() or "") in ENGLISH_ONLY_MODELS

    def _retrieval_agrees(self, text: str, order: list[int], index: BM25,
                          cosines: Optional[list[float]]) -> set[int]:
        """The members of *order* the first-stage signals place on *text*: the
        raw cosine reaches the weak floor of the collection's embedding model in
        ``RELEVANCE_FLOORS``, and no counted word of *text* is missing from the
        whole collection (``BM25.unindexed_terms``). Empty when *text* has no
        counted word or there is no calibrated cosine (no vectors, mixed or
        unmeasured embedding models)."""
        if cosines is None or not order or self.embedding_model_mixed():
            return set()
        floors = calibrated_floors(self.embedding_model() or "")
        if (floors is None or not index.counted_terms(text)
                or index.unindexed_terms(text)):
            return set()
        vectors = self._vectors or []
        agreed = {i for i in order
                  if i < len(vectors) and vectors[i] and cosines[i] >= floors[1]}
        if agreed:
            _log.debug("RAG collection %r: %d hit(s) between the reranker's lean "
                       "and minimum scores kept on the cosine and keyword signals",
                       self.name, len(agreed))
        return agreed

    def _lexical_index(self) -> BM25:
        """The BM25 index over this instance's current chunks, built once per
        chunks list. An instance whose chunks are exactly its cached snapshot's
        shares that snapshot's index."""
        chunks = self._chunks
        if (self._bm25 is not None and self._bm25_source is chunks
                and self._bm25_size == len(chunks)):
            return self._bm25
        snap = self._snapshot_ref() if self._snapshot_ref is not None else None
        if (snap is not None and len(chunks) == len(snap.chunks)
                and all(map(operator.is_, chunks, snap.chunks))):
            index = _COLLECTION_CACHE.lexical_index(snap)
        else:
            # Without small words in the lexical index, a query and a chunk that
            # overlap ONLY on one cannot win the BM25 half.
            index = BM25([c["text"] for c in chunks], stop_words=ENGLISH_STOP_WORDS,
                         languages=True)
        self._bm25, self._bm25_source, self._bm25_size = index, chunks, len(chunks)
        return index

    def _vector_scores(self, text: str,
                       embed_fn: Optional[EmbedFn]) -> Optional[list[float]]:
        """``_raw_cosines`` divided by its maximum, so the best chunk scores
        1.0; None when vector scoring is unavailable."""
        cosines = self._raw_cosines(text, embed_fn)
        return None if cosines is None else _maxnorm(cosines)

    def _raw_cosines(self, text: str,
                     embed_fn: Optional[EmbedFn]) -> Optional[list[float]]:
        """Cosine similarity of the embedded *text* to every chunk, in chunk
        order; None when vector scoring is unavailable (no embedder, no or
        partial vectors, mixed or mismatched dimensions, a failed or non-finite
        query embedding), with the reason recorded by _note_vector_degrade."""
        if embed_fn is None or self._vectors is None:
            return None
        if len(self._vectors) != len(self._chunks):
            self._note_vector_degrade(
                f"{len(self._vectors)} stored vectors for {len(self._chunks)} chunks; "
                "using BM25 lexical retrieval only", warn=True)
            return None
        present = [v for v in self._vectors if v]
        if not self._has_vectors(self._chunks, self._vectors, self._meta.get("docs")):
            # Partial coverage while a collection is still embedding: recorded
            # (visible in stats) but not warned about.
            self._note_vector_degrade(
                "vector coverage below 80% (index not fully embedded); "
                "using BM25 lexical retrieval only", warn=False)
            return None
        # Stored vectors must share one dimensionality. A legacy collection with
        # mixed-dim vectors is ambiguous, so vector scoring is skipped and the
        # answer is lexical.
        dims = {len(v) for v in present}
        if len(dims) > 1:
            self._note_vector_degrade(
                "stored vectors have mixed dimensionality (legacy index); "
                "using BM25 lexical retrieval only", warn=True)
            return None
        stored_dim = next(iter(dims))
        try:
            qvecs = embed_fn([text])
            qvec = qvecs[0]
        except Exception as e:
            # The embedder raised: a real failure (backend down, model unloaded),
            # not an expected transient like partial coverage. The note is
            # idempotent, so this warns once per distinct error, not per query.
            self._note_vector_degrade(
                f"query embedding failed ({type(e).__name__}); "
                f"using BM25 lexical retrieval only", warn=True)
            return None
        # A query vector of a different dimensionality than the stored ones (a
        # switched embedding model) falls back to lexical-only.
        if len(qvec) != stored_dim:
            self._note_vector_degrade(
                f"embedding model changed (query dim {len(qvec)} != stored "
                f"{stored_dim}); using BM25 lexical retrieval only - rebuild the "
                f"collection to restore semantic search", warn=True)
            return None
        built_with = self.embedding_model()
        query_model = getattr(qvecs, "model", None)
        names_model = getattr(qvecs, "names_model", None)
        if (query_model and built_with and callable(names_model)
                and not self.embedding_model_mixed() and not names_model(built_with)):
            self._note_vector_degrade(
                f"embedding model changed (the query is embedded with {query_model}, "
                f"the collection was built with {built_with}); using BM25 lexical "
                f"retrieval only - run 'localm rag reembed {self.name}' to restore "
                f"semantic search", warn=True)
            return None
        if not _vectors_finite([qvec]):
            # A non-finite query embedding would make every cosine nan and empty
            # the result set.
            self._note_vector_degrade(
                "query embedding has non-finite (NaN/inf) values; using BM25 "
                "lexical retrieval only", warn=True)
            return None
        # Vectors are usable: clear any stale query-time degrade note.
        self.vector_degrade_reason = None
        if _st._numpy is not None:
            try:
                np = _st._numpy
                if (self._norm_matrix is None or self._norm_source is not self._vectors
                        or len(self._norm_matrix) != len(self._vectors)):
                    mat = np.zeros((len(self._vectors), stored_dim), dtype="float32")
                    for idx, vec in enumerate(self._vectors):
                        if vec and len(vec) == stored_dim:
                            mat[idx] = vec
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms = np.where(norms == 0, 1.0, norms)
                    normalized = mat / norms
                    self._norm_matrix = np.where(np.isfinite(normalized), normalized, 0.0)
                    self._norm_source = self._vectors

                qv = np.asarray(qvec, dtype="float32")
                qnorm = float(np.linalg.norm(qv))
                if qnorm > 0:
                    qv = qv / qnorm
                    sims = np.dot(self._norm_matrix, qv)
                    sims = np.where(np.isfinite(sims), sims, 0.0)
                    return [float(s) for s in sims]
                else:
                    return [0.0] * len(self._vectors)
            except Exception as e:
                _warn_numpy_degrade(e, "matrix scoring")
        return [_cosine(qvec, v) if v else 0.0 for v in self._vectors]
