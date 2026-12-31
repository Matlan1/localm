# SPDX-License-Identifier: AGPL-3.0-or-later
"""
The per-namespace memory store: persistence + retrieval + forgetting.

One store == one ``(principal, agent, scope_key)`` namespace, backed by a single
JSONL file (one record per line) under ``<home>/memory/<agent>/<ns>.jsonl`` with
an OPTIONAL aligned vector sidecar ``<ns>.vec.json`` (``{"dim", "vectors": {id:
vec}}``). Keying vectors by record id (not position) keeps them correct across
edits and deletes.

Design mirrors ``localm/rag/store.py``: home-scale JSON, atomic tmp+replace, BM25
always-available, embeddings OPTIONAL, and a per-namespace lock so concurrent
writers cannot silently clobber each other. It stays SMALL: consolidation + decay
+ the ``N_MAX`` cap keep a namespace to a few hundred distilled records, never a
transcript, so whole-file rewrites are cheap.

Retrieval blends the Generative-Agents signals (Park et al. 2023): relevance
(lexical BM25, optionally 50/50 with embedding cosine when an embedder is present),
recency (exponential decay since last use), and importance (write-time salience).
This store imports no session/audit state; the privacy gate lives with the caller
(see ``gating.writes_allowed`` and the ``reinforce`` flag on ``recall``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

from localm.jsonl import UNDECODED_BYTE, read_lines, split_jsonl
from localm.rag import BM25
from localm.rag.collection_lock import CollectionLockedError
from localm.rag.bm25 import tokenize as _tokenize
from localm.rag.store import _cosine
from localm.storeformat import StoreFormatTooNew, check_stamp
from localm.storekit import NamespaceLockRegistry, atomic_write as _storekit_atomic_write
from localm.textlang import (MIN_COMPOUND_CHARS, foreign_language, has_foreign_word, one_in_other,
                             small_words, telling_words, without_accents)

from . import longrecall, position, wordings
from .corrections import PendingCorrection
from .longtext import FULL, SHORT_TEXT_LEN, join_line, line_key, split_line
from .record import MemoryRecord, synth_importance
from .relevance import generic_tokens, lexical_match

EmbedFn = Callable[[list[str]], list[list[float]]]


class FactTooLong(ValueError):
    """A text that is over MAX_TEXT_LEN: ``chars`` is its length, ``limit`` the most a
    fact can have, ``begins`` its first words."""

    def __init__(self, text: str):
        self.chars, self.limit = len(text), MAX_TEXT_LEN
        start = " ".join(text[:80].split())[:40]
        whole = start.rpartition(" ")[0]
        self.begins = whole if len(whole) > 15 else start
        super().__init__(f"this text has {self.chars} characters, and one fact can have at "
                         f"most {self.limit}. Shorten it or add it as a document in Knowledge.")


def check_length(text: str, before: str = "") -> None:
    """Raise FactTooLong when *text* is over MAX_TEXT_LEN and longer than *before*, the
    text it takes the place of."""
    if len(text) > max(MAX_TEXT_LEN, len(before)):
        raise FactTooLong(text)


class EmbedderUnavailable(Exception):
    """Raised by a DeferredEmbed that resolved to no embedding model. The store
    treats it as "no vector for this record", never as an error."""


def english_only(embed_fn: Optional[EmbedFn]) -> bool:
    """Whether the embedding model behind *embed_fn* tells only English texts apart
    (``english_only`` of the callable or of the embedder it is a method of)."""
    return bool(getattr(embed_fn, "english_only", False)
                or getattr(getattr(embed_fn, "__self__", None), "english_only", False))


class DeferredEmbed:
    """An embed callable that resolves its embedder on the first call.

    *resolve* returns the embed callable, or None when no embedding model is
    available. It runs at most once, on the first ``ensure()`` or call; the
    outcome (including "unavailable") is kept. A call with no embedder raises
    EmbedderUnavailable, which the store's writers treat as "store without a
    vector", the same as ``embed_fn=None``. ``unavailable`` is True only once the
    resolution found no embedder, so ``_vector_status`` reports ``no_embedder``
    only when that is true.

    ``ensure()`` resolves now and returns whether an embedder exists. Resolving
    must not happen while the namespace lock is held: a caller that is about to
    take the lock and knows a vector will be needed calls ``ensure()`` first."""

    def __init__(self, resolve: Callable[[], Optional[EmbedFn]]):
        self._resolve = resolve
        self._fn: Optional[EmbedFn] = None
        self._resolved = False

    @property
    def unavailable(self) -> bool:
        return self._resolved and self._fn is None

    @property
    def resolved(self) -> bool:
        return self._resolved

    @property
    def english_only(self) -> bool:
        return english_only(self._fn)

    def ensure(self) -> bool:
        if not self._resolved:
            self._fn = self._resolve()
            self._resolved = True
        return self._fn is not None

    def __call__(self, texts: list[str]) -> list[list[float]]:
        self.ensure()
        fn = self._fn
        if fn is None:
            raise EmbedderUnavailable("no embedding model is available")
        return fn(texts)


#: Seconds a recall waits at most for its turn at the embedding model.
QUERY_WAIT = 3.0
#: Seconds a vector fill gives way to other users of the embedding model at most, before
#: each text it embeds.
FILL_GIVES_WAY = 5.0


class _AskedTogether:
    """The embed callable for the texts of one recall: all are embedded in one call, which
    waits QUERY_WAIT seconds at most for its turn where the model allows it
    (``embed_within``). When it failed, every further call fails, too, without a try."""

    def __init__(self, embed_fn: EmbedFn, texts: list[str]):
        self._fn, self._texts = embed_fn, texts
        self._vectors: dict = {}
        self._error: Optional[Exception] = None

    @property
    def unavailable(self) -> bool:
        return getattr(self._fn, "unavailable", False)

    @property
    def english_only(self) -> bool:
        return english_only(self._fn)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if self._error is not None:
            raise self._error
        if not self._vectors:
            within = getattr(getattr(self._fn, "__self__", None), "embed_within", None)
            try:
                made = within(self._texts, QUERY_WAIT) if within else self._fn(self._texts)
                self._vectors = dict(zip(self._texts, made, strict=True))
            except Exception as e:
                self._error = e
                raise
        return [self._vectors[t] for t in texts]


class EmbeddedAhead:
    """Vectors computed before the namespace lock was taken, as an embed callable.
    A text it holds no vector for raises EmbedderUnavailable, so a writer stores
    that record without one and the next vector fill adds it."""

    def __init__(self, vectors: dict):
        self._vectors = vectors

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if any(t not in self._vectors for t in texts):
            raise EmbedderUnavailable("no vector was computed ahead for this text")
        return [self._vectors[t] for t in texts]


# ---- on-disk format -------------------------------------------------------- #
# Stamped on every JSONL line at save ("v"). Load tolerates lines without it
# (files written before versioning are format 1). Bump this on a breaking
# MemoryRecord schema change and branch on the stored value in _load(). A line
# stamped newer than this value makes _load() raise StoreFormatTooNew; a line
# that does not parse is kept verbatim and written back by _save().
#
# Also reused, unchanged, as the "v" stamp for the three correction sidecars
# (.corrections.jsonl, .forgotten.jsonl, .corrections-dismissed.json) - a SHARED
# counter across four independent schemas, not a per-schema one. A bump for a
# MemoryRecord-only change also stamps a new value onto the sidecars even though
# their own schemas did not change; any version-gated migration written against
# "v" must branch per-schema (which file it came from), not assume the raw number
# alone identifies a MemoryRecord revision.
FORMAT_VERSION = 1

# ---- bounds (DoS / poisoning / bloat) ------------------------------------- #
MAX_TEXT_LEN = 20_000       # per-record text cap; a longer text is refused

#: Vector files an older version made for the archive and for the pending corrections.
SIDECAR_VECTORS = (".forgotten.vec.json", ".corrections.vec.json")

N_MAX = 256                 # records per namespace; prune evicts the weakest
K_CAP = 32                  # hard ceiling on a recall k

# ---- retrieval scoring ---------------------------------------------------- #
W_REL, W_REC, W_IMP = 0.5, 0.3, 0.2     # blend weights (sum 1.0)
# Within the relevance signal, semantic cosine is weighted ABOVE lexical BM25 when
# an embedder is present: paraphrased factual queries share few tokens with the
# stored fact, so BM25 is near-zero and noisy. Some BM25 is kept so exact-term
# queries (ids, filenames) still hit.
REL_LEX_SHARE = 0.20       # BM25 share of relevance when vectors present (rest = cosine)
TAU_DAYS = 30.0             # recency e-folding time: 30d -> 0.37, 90d -> 0.05
FLOOR = 0.05               # a recalled memory must beat this normalized score
TINY_CORPUS = 8            # below this, BM25 idf is noisy -> rank by rec+imp only
VEC_COVERAGE = 0.8         # blend cosine only when >= this fraction have vectors

# ---- absolute relevance gate (recall precision) --------------------------- #
# Recall injects a memory ONLY when it actually relates to the query, mirroring the
# coder's episode gate (plugins/coder/episodes.py), so an OFF-TOPIC turn injects
# NOTHING. Gates are ABSOLUTE (not max-normalised) so silence-when-irrelevant
# holds:
#   lexical: the query shares a CONTENT word (stopwords removed) with the record, OR
#   semantic: the raw cosine to the record clears REL_COS_MIN (when vectors usable).
# The blended score below still RANKS the eligible records; the gate only decides
# eligibility. The pinned user/import recency keeps a relevant durable fact
# prominent among the eligible records; an off-topic user fact fails the gate
# regardless.
# Absolute cosine floor for the semantic gate, matching the coder episode gate.
REL_COS_MIN = 0.55
# The same floor when a word of the query hits another record.
REL_COS_COMPANION = 0.75
# Stopwords stripped from the LEXICAL gate: a query and a fact sharing only "the"
# must NOT clear it. Mirrors the coder episode store's _STOPWORDS.
_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does done for from had has "
    "have he her him his i if in into is it its me my no not of on only or our over "
    "own same she should so some such than that the their them then there these they "
    "this to too under up us very was we were what when where which who will with "
    "would you your".split()
)


def shared_words(words: set, held: set, telling: frozenset) -> set:
    """Those of *words*, without accents, that *held* has and that are no small word of the
    language of the two texts, given by their *telling* words; in a language other than
    English also as part of a longer word. The only word of a message is never small."""
    small = small_words(telling) if len(words) > 1 else frozenset()
    asked = {without_accents(w) for w in words - small}
    kept = {without_accents(h) for h in held - small}
    found = asked & kept
    if foreign_language(telling) is not None:
        found |= {w for w in asked - found if len(w) >= MIN_COMPOUND_CHARS
                  and any(one_in_other(w, h) for h in kept)}
    return found


def _content_tokens(text: str) -> set:
    """Lowercased CONTENT-word token set (stopwords removed) for the lexical relevance
    gate. Reuses the shared rag tokenizer (unicode-aware) so CJK/accented queries work;
    empty when *text* is all stopwords/punctuation."""
    return {t for t in _tokenize(text or "") if t not in _STOPWORDS}


# ---- self-reference discriminator ------------------------------------------ #
# First-person pronouns, read from the RAW query BEFORE _STOPWORDS is applied -
# every one of these IS a stopword (see _STOPWORDS above). TRUSTED_SOURCES records
# are PROFILE facts, so they are on-topic exactly when the user asks about
# themselves.
#
# A HEURISTIC, not relevance: "is the metric system better?" is about the user's
# stored preference but carries no pronoun, so it still misses.
_SELF_REF = frozenset({"i", "me", "my", "mine", "myself", "ich", "mir", "mich", "mein",
                       "meine", "meinen", "meinem", "meiner", "meines"})

# "my" does NOT mean "about me" when it introduces ANOTHER PERSON: a possessive
# naming a RELATIONSHIP is about that other person, so it must not open the
# profile-fact fallback. "my name", "my birthday", "my preference" are untouched
# and still self-referential.
_OTHER_PERSON = frozenset({
    "friend", "friends", "colleague", "colleagues", "coworker", "coworkers",
    "boss", "manager", "neighbour", "neighbor", "neighbours", "neighbors",
    "wife", "husband", "partner", "spouse", "girlfriend", "boyfriend",
    "mother", "mum", "mom", "father", "dad", "parents", "brother", "sister",
    "sibling", "siblings", "son", "daughter", "child", "children", "kids",
    "cousin", "uncle", "aunt", "nephew", "niece", "grandma", "grandmother",
    "grandpa", "grandfather", "family", "mate", "buddy", "pal", "team",
    "guest", "visitor", "client", "customer", "student", "teacher", "doctor",
})
# Counted after a German possessive only (see _names_another_person).
_OTHER_PERSON_DE = frozenset({
    "freund", "freundin", "freunde", "kollege", "kollegin", "kollegen", "chef", "chefin",
    "nachbar", "nachbarin", "nachbarn", "frau", "mann", "partnerin", "mutter", "mama",
    "vater", "papa", "eltern", "bruder", "schwester", "geschwister", "sohn", "tochter",
    "kind", "kinder", "cousine", "onkel", "tante", "neffe", "nichte", "oma", "opa",
    "familie", "kunde", "kundin", "lehrer", "lehrerin", "arzt", "ärztin",
})
_POSSESSIVE_DE = frozenset({"mein", "meine", "meinen", "meinem", "meiner", "meines"})
_POSSESSIVE = frozenset({"my", "mine"}) | _POSSESSIVE_DE


def _names_another_person(possessive: str, word: str) -> bool:
    """True when *word* after *possessive* ("my friend", "mein Chef") names another
    person, so the pair says nothing about the user."""
    return word in _OTHER_PERSON or (word in _OTHER_PERSON_DE
                                     and possessive in _POSSESSIVE_DE)


# "Erzähl mir": asks for something to be told, not about the asker.
_TELL_ME_RE = re.compile(r"^\s*(?:erzähle?|hilf|sage?|zeige?|gib|nenne?|erkläre?|schreibe?)\s+mir\b",
                         re.IGNORECASE)


def _is_self_referential(text: str) -> bool:
    """True when *text* refers to the asker in the first person, i.e. the query is
    plausibly ABOUT the user rather than about the world.

    A possessive immediately followed by a word naming ANOTHER PERSON ("my friend",
    "my boss") does not count: that query is about them, not about the asker, so it
    must not pull the asker's profile facts in behind it. Nor does an "Erzähl mir" that
    opens the text."""
    toks = _tokenize(_TELL_ME_RE.sub("", text or ""))
    hits = _SELF_REF & set(toks)
    if not hits:
        return False
    # Every first-person token is a possessive introducing someone else -> not about
    # the asker. A bare "I"/"me"/"myself" anywhere still counts.
    for i, t in enumerate(toks):
        if t not in _SELF_REF:
            continue
        if (t in _POSSESSIVE and i + 1 < len(toks)
                and _names_another_person(t, toks[i + 1])):
            continue                      # "my friend ..." - about them
        return True
    return False

# ---- forgetting ----------------------------------------------------------- #
PRUNE_FLOOR = 0.02         # decayed(importance*recency) below this is forgettable
_FORGOTTEN_MAX = 1000      # forgotten-archive lines above which the oldest entries go
_CORRECTIONS_MAX = 200     # cap on pending, un-reviewed supersede proposals
_DAY = 86400.0

# Trusted (non-synth) sources: a distilled synth candidate may never silently
# rewrite these (see corrections.py / consolidate.py). Grouped identically by
# recall (recency pin) and prune (decay exemption).
TRUSTED_SOURCES = ("user", "import")
# How many TRUSTED_SOURCES facts may be promoted past a LEXICAL MISS when the
# semantic signal is degraded (no_embedder / no_vectors / low_coverage /
# dim_mismatch).
TRUST_FALLBACK_K = 2

_AGENTS = ("chat", "coder")


def _memory_root(root: Optional[Path] = None) -> Path:
    if root is not None:
        return Path(root)
    from localm.config import home_dir
    return home_dir() / "memory"


def namespace_hash(principal: str, agent: str, scope_key: str) -> str:
    """Stable 16-hex namespace id. UTF-8 encoded before hashing so a crafted
    unicode principal cannot alias another; agent + scope_key are joined with a
    delimiter that record ids never contain."""
    raw = "|".join((principal or "owner", agent, scope_key or "")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def namespace_file(principal: str, agent: str, scope_key: str,
                   root: Optional[Path] = None) -> Path:
    if agent not in _AGENTS:
        raise ValueError(f"unknown memory agent {agent!r}; expected one of {_AGENTS}")
    base = _memory_root(root).resolve()
    path = (base / agent / f"{namespace_hash(principal, agent, scope_key)}.jsonl")
    # Path-safety: the resolved file must stay under <home>/memory. agent is
    # allow-listed and the ns is a hex hash.
    #
    # Two DIFFERENT namespaces of the same agent (distinct scope_key -> distinct
    # ns_hash -> distinct per-namespace lock, so they do NOT serialise against
    # each other) can race to be the first-ever write under a shared agent
    # directory (e.g. <home>/memory/chat/) that does not exist yet: one thread's
    # _save() may create that directory mid-flight while another thread is inside
    # path.resolve() for a sibling file under it. On Windows this can make
    # path.resolve() return a \\?\-prefixed extended-length form (ntpath.realpath's
    # prefix-stripping re-validation, done via a second internal resolve, can
    # itself be caught by the same race and leave the prefix in place) while
    # base.resolve() - resolved moments earlier against a stable,
    # already-existing directory - has no prefix. Both denote the identical
    # location, so compare prefix-stripped forms; a real escape attempt is
    # unaffected since the prefix carries no path-safety information (it only
    # marks how the OS chose to resolve).
    rp = _strip_extended_prefix(path.resolve())
    base = _strip_extended_prefix(base)
    if not (rp == base or _within(rp, base)):
        raise ValueError("refusing a memory path outside the memory directory")
    return path


_EXTENDED_PREFIX = "\\\\?\\"
_EXTENDED_UNC_PREFIX = "\\\\?\\UNC\\"


def _strip_extended_prefix(path: Path) -> Path:
    """Strip Windows' \\?\\ (or \\?\\UNC\\) extended-length-path prefix, if
    present, so two resolutions of the identical location compare equal
    regardless of which one the OS chose. A no-op on POSIX and on any path that
    never had the prefix."""
    s = str(path)
    if s.startswith(_EXTENDED_UNC_PREFIX):
        return Path("\\\\" + s[len(_EXTENDED_UNC_PREFIX):])
    if s.startswith(_EXTENDED_PREFIX):
        return Path(s[len(_EXTENDED_PREFIX):])
    return path


def _within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _maxnorm(scores: list[float]) -> list[float]:
    top = max(scores) if scores else 0.0
    return [s / top for s in scores] if top > 0 else [0.0 for _ in scores]


# Per-namespace-hash locks. A fresh MemoryStore is constructed per call site -
# every HTTP request/plugin call builds its own instance (see plug.py's
# _chat_store) - so a per-INSTANCE lock cannot serialise them: two instances each
# _load() the same on-disk state, mutate their own in-memory copy, and _save(),
# and the losing write is silently lost. Keyed by namespace_hash, so the map is
# bounded by the number of active namespaces, not per-call. RLock so prune()
# calling replace(), or a caller batching several save=False mutations under
# store.lock(), does not deadlock.
_NAMESPACE_LOCKS = NamespaceLockRegistry()


def _namespace_lock(ns_hash: str):
    return _NAMESPACE_LOCKS.get(ns_hash)


# The registry above serialises writers INSIDE one process only. It cannot
# serialise `localm memory add|forget|restore|accept|clear` - its own OS process,
# its own registry - against a running server's consolidation pass: both _load()
# the same state, mutate their copy and _save(), and the CLI reports success for a
# write that is then gone. `localm setup-embeddings` writes every memory namespace
# from its own process too (cli/maintenance.py).
#
# The cross-process lock is rag's heartbeat-based collection_write_lock, NOT
# storekit.store_lock: a waiter on that one gives up after 10 s, and
# store.add()/replace() resolve the embedder INSIDE the lock, which can trigger a
# VRAM swap lasting minutes. collection_lock has no wall-clock limit and keys
# staleness on a heartbeat instead.

# How long recall's reinforcement waits for a busy namespace before skipping the
# bump. It runs on the chat turn.
_REINFORCE_LOCK_WAIT = 2.0

# Gates the FILE lock so only ONE thread per process ever contends for it: a
# sibling thread waits on this mutex instead of burning its whole budget on
# collection_write_lock's O_EXCL create against a holder in its own process.
_FILE_GATES = NamespaceLockRegistry()

_XPROC_DEPTH = threading.local()


def _namespace_lockfile(store_file: Path) -> Path:
    """The cross-process lock file for a namespace: a sibling of the store file.

    ``<ns>.jsonl.lock``, so it can never be mistaken for a namespace by
    backfill._namespaces (which globs ``*/*.jsonl``) nor for any sidecar."""
    return store_file.with_name(store_file.name + ".lock")


@contextlib.contextmanager
def _namespace_write_lock(ns_hash: str, store_file: Path, op: str,
                          timeout: Optional[float] = None):
    """The in-process lock AND the cross-process one, for a WRITE.

    Reentrant on both halves. The in-process half is an RLock already; the
    cross-process half is NOT (collection_write_lock turns a nested acquisition
    into an error), and nesting here is normal - prune() calls replace(), and
    store.lock() is public so a caller can batch several save=False mutations. So
    the file lock is taken by the OUTERMOST acquisition only, tracked per thread
    and per namespace.

    READS do NOT take the FILE lock. _save() writes through storekit.atomic_write
    (tmp + os.replace), so a concurrent reader sees the old file or the new one,
    never a mix. Reads DO take the namespace RLock (MemoryStore.__init__ does, to
    _load()), so the ordering below matters: hold that RLock across the file-lock
    wait and every read in this process waits with you.

    Never returns without the lock: a refusal raises CollectionLockedError rather
    than proceeding unprotected. *timeout* bounds the wait for callers that must
    not block (recall's reinforcement); the default budget is collection_lock's."""
    from localm.rag.collection_lock import collection_write_lock
    depth = getattr(_XPROC_DEPTH, "depth", None)
    if depth is None:
        depth = _XPROC_DEPTH.depth = {}
    if depth.get(ns_hash):
        # Nested (prune -> replace, or a store.lock() batch). This thread already
        # owns the gate and the file lock; only the RLock re-enters.
        depth[ns_hash] += 1
        try:
            with _namespace_lock(ns_hash):
                yield
        finally:
            depth[ns_hash] -= 1
        return
    # ORDER IS LOAD-BEARING: gate, then FILE lock, then the namespace RLock - and
    # the RLock is taken only AFTER the file lock is held. MemoryStore.__init__
    # takes that same RLock to _load(), so waiting for the file lock inside it
    # blocks every READ in this process for the writer's whole budget. Waiting on
    # the file lock OUTSIDE the RLock keeps a reader's block down to the short
    # load/mutate/save section.
    #
    # No deadlock: every path takes them in this one order, and the gate means a
    # sibling thread waits on a cheap mutex rather than racing for the file.
    #
    # THE GATE IS BOUNDED BY THE SAME BUDGET as the file lock: an unbounded gate
    # moves the starvation onto itself, because a writer blocked for its full
    # budget holds the gate throughout and a caller that passes a short timeout
    # (corrections(), reinforcement) queues behind it for that whole budget
    # instead of its own.
    from localm.rag.collection_lock import wait_budget
    budget = wait_budget() if timeout is None else timeout
    gate = _FILE_GATES.get(ns_hash)
    started = time.monotonic()
    if not gate.acquire(timeout=budget):
        raise CollectionLockedError(ns_hash, None, budget, same_process=True,
                                    kind="Memory namespace")
    try:
        # Whatever the gate cost comes out of the same budget, so a bounded caller
        # stays bounded overall rather than paying budget twice.
        left = max(0.5, budget - (time.monotonic() - started))
        with collection_write_lock(_namespace_lockfile(store_file),
                                   collection=ns_hash, op=op, timeout=left,
                                   kind="Memory namespace"):
            depth[ns_hash] = 1
            try:
                with _namespace_lock(ns_hash):
                    yield
            finally:
                depth[ns_hash] = 0
    finally:
        gate.release()


class MemoryFileInUse(CollectionLockedError):
    """A file of a memory cannot be opened or written right now. Nothing was deleted."""

    def __init__(self) -> None:
        RuntimeError.__init__(self, "A file of this memory cannot be opened right now, another program "
                                    "may be using it. Nothing was deleted. Try again in a moment.")


class MemoryStore:
    """JSONL-backed store for one ``(principal, agent, scope_key)`` namespace."""

    #: A delete found a damaged file of suggestions and deleted what could not be read in it.
    suggestions_lost = False

    def __init__(self, principal: str, agent: str, scope_key: str = "", *,
                 root: Optional[Path] = None) -> None:
        self.principal = principal or "owner"
        self.agent = agent
        self.scope_key = scope_key or ""
        # The key every mutating method locks on (see _namespace_lock). Computed
        # from the (principal, agent, scope_key) strings alone (no I/O), so it is
        # safe to compute before acquiring the lock below.
        self._ns_hash = namespace_hash(self.principal, agent, self.scope_key)
        self._records: list[MemoryRecord] = []
        self._vectors: dict = {}        # id -> vector (present only when embedded)
        self._vec_fp: dict = {}         # id -> fingerprint of the text its vector was made of
        self._past: dict = {}           # fingerprint of an earlier wording -> its vector
        self._dim: Optional[int] = None
        self._bm25: Optional[BM25] = None
        # User/import records evicted by the most recent prune (size cap), so a
        # caller can surface an otherwise-silent user-fact loss. See prune().
        self.last_evicted_user: list[MemoryRecord] = []
        self.last_prune_kept = 0
        # namespace_file() and _load() must BOTH hold the lock, not just _load().
        # Every real call site constructs a fresh instance per call (see plug.py's
        # _chat_store), so an unlocked read here can overlap ANOTHER thread's
        # locked _atomic_write -> tmp.replace(path). This is not only _load()'s
        # read_text(): namespace_file()'s own Path.resolve() calls can open a
        # handle to an EXISTING target file to resolve it, which can likewise
        # collide with an in-flight tmp.replace() and raise PermissionError on
        # Windows.
        with _namespace_lock(self._ns_hash):
            self._file = namespace_file(self.principal, agent, self.scope_key, root=root)
            self._load()

    # ----------------------------------------------------------------- IO -- #
    @classmethod
    def open_file(cls, path: Path) -> MemoryStore:
        """Open an EXISTING namespace file directly, without knowing the
        (principal, agent, scope_key) that produced it.

        A namespace file is named for its hash, and that hash is exactly the key
        every mutating method locks on - so a store opened this way locks
        identically to one opened the normal way, and cannot race a concurrent
        writer of the same namespace. Needed by the vector backfill, which walks
        the memory root and must reach EVERY namespace including key-scoped ones,
        whose principal is a bearer-key hash that cannot be reconstructed from
        disk.

        Not a general constructor: it does no path-safety derivation, because it
        takes an already-resolved file the caller enumerated from the memory root
        itself.
        """
        obj = cls.__new__(cls)
        obj.principal = ""
        obj.agent = path.parent.name
        obj.scope_key = ""
        obj._ns_hash = path.stem
        obj._records = []
        obj._vectors = {}
        obj._vec_fp = {}
        obj._past = {}
        obj._dim = None
        obj._bm25 = None
        obj.last_evicted_user = []
        obj.last_prune_kept = 0
        obj._file = path
        with _namespace_lock(obj._ns_hash):
            obj._load()
        return obj

    def vectorless_count(self, *, long: bool = True) -> int:
        """How many records still have no vector. The honest denominator for a
        backfill that reports what it did NOT finish; without the long ones when not *long*."""
        return sum(not self._has_vector(r) for r in (self._records if long else self._short()))

    @property
    def path(self) -> Path:
        return self._file

    def lock(self):
        """This namespace's RLock. Every mutating method below acquires it
        internally for its own single call; exposed so a caller that needs to
        batch several ``save=False`` mutations under ONE reload + save (e.g.
        plug.py's ``_migrate_legacy``) can hold it across the whole batch.

        This is the WRITE lock: every documented use of it is a batch of
        MUTATIONS, so it takes the cross-process lock too. Returns a FRESH context
        manager per call - do not stash one and reuse it."""
        return self._wlock("a batch")

    def _wlock(self, op: str, timeout: Optional[float] = None):
        """This namespace's write lock: in-process AND cross-process, reentrant."""
        return _namespace_write_lock(self._ns_hash, self._file, op,
                                     timeout=timeout)

    def _lock_held(self) -> bool:
        """True while this thread holds this namespace's write lock."""
        return bool((getattr(_XPROC_DEPTH, "depth", None) or {}).get(self._ns_hash))

    def embed_ahead(self, embed_fn: Optional[EmbedFn], texts) -> Optional[EmbeddedAhead]:
        """The vectors of *texts*, computed now, for a write that takes the lock
        afterwards. Every writer that embeds goes through here before it locks, and a
        batch under ``lock()`` calls it first: an embedder can take minutes, and no
        lock a request waits for is held that long. Called while this thread holds
        the lock it computes nothing (the records get their vector from the next
        fill, and so does every long one). An ``EmbeddedAhead`` is returned as it is; no
        *embed_fn* gives None."""
        if embed_fn is None or isinstance(embed_fn, EmbeddedAhead):
            return embed_fn
        if self._lock_held():
            from localm.debuglog import logger as _dbg
            _dbg.debug("memory: nothing embedded under the namespace lock; the records "
                       "are left for the vector fill")
            return None
        vectors = {}
        for text in dict.fromkeys(t for t in texts if len(t) <= SHORT_TEXT_LEN):
            vec = self._embed_one(text, embed_fn)
            if vec is not None:
                vectors[text] = vec
        return EmbeddedAhead(vectors)

    def _vec_file(self) -> Path:
        return self._file.with_suffix(".vec.json")

    def _leftovers(self) -> list[Path]:
        """Files of this namespace that nothing reads any more: the vectors of the
        archive and the corrections, and temporary files of a write that was cut off."""
        vectors = [self._file.with_suffix(suffix) for suffix in SIDECAR_VECTORS]
        return [*(p for p in vectors if p.is_file()), *self._file.parent.glob(f"{self._file.stem}.*.tmp")]

    def _remove(self, paths: Iterable[Path]) -> None:
        """Delete *paths*; one that cannot be deleted is logged and the others still go."""
        for path in paths:
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                from localm.debuglog import logger as _dbg
                _dbg.warning("memory store %s: could not delete %s (%s)", self._file, path, exc)

    def _load(self) -> None:
        self._records = []
        self._telling_of: dict[str, frozenset] = {}
        self._words_of: dict[str, set] = {}
        self._carried = []
        self._replaced: list[MemoryRecord] = []     # whole texts whose beginning was changed elsewhere
        if self._file.is_file():
            # split_jsonl, not splitlines(): splitlines() also breaks on
            # U+0085/U+2028/U+2029, which json.dumps(ensure_ascii=False) writes
            # RAW, so a memory whose text contains one is torn in half and
            # silently dropped on load. Bytes that are not UTF-8 are read with
            # surrogateescape, their line is carried, and _save writes it back
            # byte for byte.
            raw = self._file.read_bytes().decode("utf-8", errors="surrogateescape")
            for line in split_jsonl(raw):
                line = line.strip()
                if not line:
                    continue
                if UNDECODED_BYTE.search(line):
                    self._carried.append(line)
                    continue
                try:
                    data = json.loads(line)
                    if not isinstance(data, dict):
                        raise ValueError("memory record line is not a JSON object")
                    check_stamp(data.get("v"), FORMAT_VERSION, self._file,
                                "memory store")
                    data, old = join_line(data)
                    self._records.append(MemoryRecord.from_dict(data))
                    if old:
                        self._replaced.append(MemoryRecord.from_dict({**data, "text": old}))
                except StoreFormatTooNew:
                    raise
                except (json.JSONDecodeError, TypeError, ValueError, RecursionError):
                    self._carried.append(line)
        if self._carried:
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "memory store %s: %d unparseable line(s) kept unchanged and "
                "written back on save", self._file, len(self._carried))
        self._vectors = {}
        self._vec_fp = {}
        self._past = {}
        self._parts: dict[str, dict] = {}     # id of a long record -> {"fp", "n", "q"}
        self._parts_model = ""
        self._dim = None
        vf = self._vec_file()
        self._vec_saved = {}
        if vf.is_file():
            self._vec_saved = None
            try:
                data = json.loads(vf.read_text(encoding="utf-8"))
                # A non-object top level (a bare list/number) has no .get; treat
                # it as corrupt, like the records path treats a non-object line
                # above.
                vecs = data.get("vectors", {}) if isinstance(data, dict) else None
                if not isinstance(vecs, dict):
                    raise ValueError("vector sidecar has an unexpected structure")
                ids = {r.id for r in self._records}
                self._vectors = {k: v for k, v in vecs.items() if k in ids and _is_vector(v)}
                fps = data.get("fp") if isinstance(data, dict) else None
                if isinstance(fps, dict):
                    self._vec_fp = {k: str(fps[k]) for k in self._vectors if fps.get(k)}
                    self._vec_saved = {k: fps.get(k) for k in vecs}
                parts = data.get("parts") if isinstance(data, dict) else None
                if isinstance(parts, dict):
                    self._parts = {k: p for k, p in parts.items() if isinstance(p, dict)}
                    self._parts_model = str(data.get("parts_model") or "")
                    if self._vec_saved is not None:
                        self._vec_saved.update({(k,): p.get("fp") for k, p in parts.items() if isinstance(p, dict)})
                past = data.get("past") if isinstance(data, dict) else None
                if isinstance(past, dict):
                    self._past = {k: v for k, v in past.items() if _is_vector(v)}
                    if self._vec_saved is not None:
                        self._vec_saved.update({("past", k): "" for k in past})
                self._drop_stale_vectors()
            except (json.JSONDecodeError, OSError, ValueError, RecursionError) as exc:
                # The sidecar EXISTS but is corrupt/unreadable: degrade to no
                # vectors (recall falls back to lexical BM25) and warn - unlike an
                # absent sidecar (a normal cold start, handled by the is_file()
                # gate), a present-yet-unparseable one is an unexpected fault the
                # operator should see. The next _save() rewrites a clean file.
                self._vectors = {}
                self._vec_fp = {}
                self._past = {}
                self._parts = {}
                self._dim = None
                from localm.debuglog import logger as _dbg
                _dbg.warning(
                    "memory store %s: vector sidecar corrupt/unreadable (%s); "
                    "recall degrades to lexical until the next save rewrites it",
                    vf, exc)
        self._bm25 = None

    def _save(self) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        # The old whole text is archived before the line that still holds it is written anew.
        replaced = [] if self._archive_forgotten(self._replaced) else self._replaced
        kept = {r.id: r.text for r in replaced}
        if any(r.id in kept and len(r.text) > SHORT_TEXT_LEN for r in self._records):
            raise MemoryFileInUse                 # its line has room for one whole text
        # Each line carries the format version so a future breaking schema
        # change can migrate instead of silently skipping (see FORMAT_VERSION).
        lines = self._split(self._records, self._archived_beginnings())
        for line in lines:
            if line["id"] in kept and FULL not in line["meta"]:
                line["meta"] = {**line["meta"], FULL: kept[line["id"]]}
        body = "\n".join(json.dumps({"v": FORMAT_VERSION, **line}, ensure_ascii=False) for line in lines)
        body.encode("utf-8")      # a record is never written with undecodable bytes
        if self._carried:
            body = "\n".join(part for part in (body, *self._carried) if part)
        _storekit_atomic_write(self._file, body + ("\n" if body else ""),
                               errors="surrogateescape")
        self._replaced = replaced
        self._drop_stale_vectors()
        if self._vec_saved != self._vectors_state():
            self._save_vectors()
        self._bm25 = None

    def _split(self, records: list[MemoryRecord], taken: set) -> list[dict]:
        """*records* as they are written, no beginning of a long one like another line or *taken*."""
        taken = taken | {line_key(r.text) for r in records if len(r.text) <= SHORT_TEXT_LEN}
        return [split_line(r.to_dict(), taken) for r in records]

    def _archived_beginnings(self) -> set:
        """The ``line_key`` of the beginnings of long texts in the archive, which an older version
        can bring back beside the live ones. Empty, unread, while no record is long."""
        if not self._long():
            return set()
        out = set()
        try:
            lines = self._forgotten_lines()
        except OSError as e:
            from localm.debuglog import logger as _dbg
            _dbg.warning("memory %s: the archive cannot be read now, its texts are left out of the "
                         "numbering of equal beginnings (%s)", self._file, e)
            return out
        for line in lines:
            try:
                entry = json.loads(line)
                if FULL in entry["meta"]:
                    out.add(line_key(entry["text"]))
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                continue
        return out

    def _save_vectors(self) -> None:
        """Write the vector file, or delete it when there is no vector."""
        vf = self._vec_file()
        self._vec_saved = None
        if self._vectors or self._parts or self._past:
            self._atomic_write(vf, json.dumps({
                "dim": self._dim if self._vectors else None, "vectors": self._vectors, "fp": self._vec_fp,
                **({"past": self._past} if self._past else {}),
                **({"parts_model": self._parts_model, "parts": self._parts} if self._parts else {})}))
        else:
            vf.unlink(missing_ok=True)
        self._vec_saved = self._vectors_state()

    def _vectors_state(self) -> dict:
        """The fingerprint of the text behind each vector, those of long records under ``(id,)``
        and of earlier wordings under ``("past", fingerprint)``."""
        return {**self._vec_fp, **{(k,): p["fp"] for k, p in self._parts.items()}, **{("past", k): "" for k in self._past}}

    def _drop_stale_vectors(self) -> None:
        """Keep only the vectors whose fingerprint is that of their record's text,
        so a vector of an earlier text is neither used nor saved beside the new one.
        A vector without a fingerprint (an older sidecar) is taken as current. A text that became
        an earlier wording takes its vector along, one that is a record's text again gives it
        back, and those of wordings no record has, or of another size than the store's, go."""
        texts = {r.id: _text_fp(r.text) for r in self._short()}
        held = {**self._past, **{self._vec_fp[k]: v for k, v in self._vectors.items() if k in self._vec_fp}}
        wanted = {_text_fp(w.text) for r in self._records for w in wordings.earlier(r)}
        self._past = {fp: held[fp] for fp in wanted if fp in held}
        for k, fp in texts.items():
            if fp in held and self._vec_fp.get(k) != fp:
                self._vectors[k], self._vec_fp[k] = held[fp], fp
        long = {r.id: _text_fp(r.text) for r in self._long()} if self._parts else {}
        self._parts = {k: p for k, p in self._parts.items()
                       if k in long and p.get("fp") == long[k] and longrecall.is_whole(p)}
        self._vectors = {k: v for k, v in self._vectors.items()
                         if k in texts and self._vec_fp.get(k, texts[k]) == texts[k]}
        self._vec_fp = {k: texts[k] for k in self._vectors}
        self._dim = _first_dim(self._vectors) or self._dim
        self._past = {fp: v for fp, v in self._past.items() if self._dim in (None, len(v))}

    def _put_vector(self, record: MemoryRecord, embed_fn: Optional[EmbedFn]) -> bool:
        """Give *record* the vector *embed_fn* (an ``embed_ahead`` result or None)
        holds for its text. False, leaving it without one, when there is none, its
        dimension is not the store's, or the record is a long one."""
        if len(record.text) > SHORT_TEXT_LEN:
            return False
        vec = self._embed_one(record.text, embed_fn)
        if vec is None:
            return False
        self._vectors[record.id] = vec
        self._vec_fp[record.id] = _text_fp(record.text)
        self._vec_saved = None
        return True

    def settle_replaced(self) -> None:
        """Move the whole texts whose beginning was changed elsewhere to the archive, where they
        can be brought back. Nothing is written when there is none; while the namespace is
        busy it is left for the next write."""
        if not self._replaced:
            return
        try:
            with self._wlock('an archiving', timeout=_REINFORCE_LOCK_WAIT):
                self._load()
                if self._replaced:
                    self._save()
        except (CollectionLockedError, OSError) as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("memory: a text changed by another version is archived later (%s)", e)

    def _drop_vector(self, mem_id: str) -> None:
        self._vectors.pop(mem_id, None)
        self._vec_fp.pop(mem_id, None)
        self._parts.pop(mem_id, None)

    @staticmethod
    def _atomic_write(path: Path, content: str, *, errors: str = "strict") -> None:
        # storekit.atomic_write: a unique per-writer temp name, so tmp+replace
        # stays crash-safe even for a caller that writes a sidecar file outside
        # the namespace lock, PLUS a Windows PermissionError retry (an AV
        # real-time scan / Search Indexer can transiently hold a handle to the
        # target, which would otherwise fail a good write).
        _storekit_atomic_write(path, content, errors=errors)

    # ------------------------------------------------------------- basics -- #
    def all(self) -> list[MemoryRecord]:
        return list(self._records)

    def _short(self) -> list[MemoryRecord]:
        """The records whose text is short: they are searched among themselves, so that a long
        one changes nothing about which of them come."""
        return [r for r in self._records if len(r.text) <= SHORT_TEXT_LEN]

    def _long(self) -> list[MemoryRecord]:
        return [r for r in self._records if len(r.text) > SHORT_TEXT_LEN]

    def _has_vector(self, record: MemoryRecord) -> bool:
        return (record.id in (self._vectors if len(record.text) <= SHORT_TEXT_LEN else self._parts)
                and all(_text_fp(w.text) in self._past for w in wordings.earlier(record)))

    def _vector_of(self, record: MemoryRecord, text: str) -> Optional[list]:
        """The vector of *text*, which *record* says (when it is short) or said before, or None."""
        return self._vectors.get(record.id) if text == record.text else self._past.get(_text_fp(text))

    def __len__(self) -> int:
        return len(self._records)

    def get(self, mem_id: str) -> Optional[MemoryRecord]:
        return next((r for r in self._records if r.id == mem_id), None)

    def _embed_one(self, text: str, embed_fn: Optional[EmbedFn]) -> Optional[list]:
        """Embed *text*, honouring the single-dimensionality invariant. A vector
        of a different dim than the store's (a switched embedding model) is
        dropped, not stored, so cosine never mixes dims (best-effort, never
        raises - memory writes must not crash on an embedder hiccup, but a
        real failure is still surfaced at debug level, not swallowed silently).

        The failure log is CONTENT-GATED: *text* is a memory record (chat-derived),
        so the snippet is only written when debug_content_enabled() allows it. The
        failure itself is always logged, in every mode."""
        if embed_fn is None:
            return None
        try:
            vec = embed_fn([text])[0]
        except EmbedderUnavailable:
            return None
        except Exception as e:
            from localm.debuglog import log_content, logger as _dbg
            # The FAILURE is always reported. *text* is a memory RECORD, i.e.
            # chat-derived CONTENT, so the snippet goes through log_content();
            # that writes nothing in privacy mode even
            # when the debug log is ON, so privacy mode never persists memory
            # content to the log file. Only the length is kept when the gate is
            # closed, so an over-long record is still diagnosable.
            if not log_content("memory embed_one failed for %r: %s", text[:80], e):
                _dbg.debug("memory embed_one failed (content withheld: privacy "
                           "mode, %d chars): %s", len(text), e)
            return None
        if not vec:
            return None
        if self._dim is None:
            self._dim = len(vec)
        elif len(vec) != self._dim:
            return None
        return list(vec)

    def add(self, record: MemoryRecord, *, embed_fn: Optional[EmbedFn] = None,
            save: bool = True, any_length: bool = False) -> MemoryRecord:
        """Store *record* and return it. Raises FactTooLong for a text over
        MAX_TEXT_LEN unless *any_length*; nothing is stored then."""
        # Re-sync with the latest committed state under the lock before mutating,
        # so a concurrent add() elsewhere that finished first is not
        # read-stale-then-overwritten. save=False (a caller batching several
        # mutations, e.g. plug.py's _migrate_legacy) skips the reload - the caller
        # already loaded fresh once via store.lock() and must not have that
        # in-progress batch wiped.
        if not any_length:
            check_length(record.text)
        embed_fn = self.embed_ahead(embed_fn, [record.text])
        with self._wlock('an add'):
            if save:
                self._load()
            self._records.append(record)
            self._bm25 = None
            self._put_vector(record, embed_fn)
            if save:
                self._save()
            return record

    def update(self, mem_id: str, *, embed_fn: Optional[EmbedFn] = None,
               save: bool = True, **fields) -> Optional[MemoryRecord]:
        """Apply *fields* to the record *mem_id* and return it, or None when
        there is no such record. A changed ``text`` drops the record's vector; it
        gets one of the new text when *embed_fn* has one. Raises ValueError when ``text`` is given and is
        empty after stripping, and FactTooLong when it is another text than before, over
        MAX_TEXT_LEN and longer than before; nothing is changed then."""
        if isinstance(fields.get("text"), str) and not fields["text"].strip():
            raise ValueError("a memory cannot be empty")
        wanted = fields["text"].strip() if isinstance(fields.get("text"), str) else None
        if wanted is not None:
            known = self.get(mem_id)
            if known is None or known.text != wanted:
                if known is not None:
                    check_length(wanted, known.text)
                embed_fn = self.embed_ahead(embed_fn, [wanted])
            else:
                embed_fn = None
        with self._wlock('an update'):
            if save:
                self._load()
            rec = self.get(mem_id)
            if rec is None:
                return None
            if wanted is not None and wanted != rec.text:
                check_length(wanted, rec.text)
            text_changed = False
            for key, val in fields.items():
                if key == "text" and isinstance(val, str):
                    val = val.strip()
                    text_changed = val != rec.text
                    rec.text = val
                    self._bm25 = None
                elif key == "importance":
                    from .record import _clamp01
                    rec.importance = _clamp01(val)
                elif key in ("last_used", "created", "uses", "kind", "source", "meta"):
                    setattr(rec, key, val)
            rec.updated = time.time()
            if text_changed:
                wordings.tidy(rec)
                self._drop_vector(rec.id)
                self._put_vector(rec, embed_fn)
            if save:
                self._save()
            return rec

    def split(self, mem_id: str, text: str) -> tuple[str, Optional[MemoryRecord]]:
        """Make the earlier wording *text* of the record *mem_id* a record of its own, right
        after it; learning does not put the two together again (``wordings.SPLIT``). A record
        that says it already is taken for it. Returns ``("split", that record)``,
        ``("absent", None)`` when there is no such record or wording, or ``("full", None)``
        with nothing changed at N_MAX records."""
        with self._wlock('a split'):
            self._load()
            rec = self.get(mem_id)
            if rec is None or all(w.text != text for w in wordings.earlier(rec)):
                return "absent", None
            known = next((r for r in self._records if r is not rec and r.kind != "episodic"
                          and wordings.same_words(r.text, text)), None)
            if known is None and len(self._records) >= N_MAX:
                return "full", None
            new = wordings.take_out(rec, text, time.time())
            if new is None:
                return "absent", None
            if known is None:
                self._records.insert(self._records.index(rec) + 1, new)
            else:
                mark, before = new.meta[wordings.SPLIT], known.meta.get(wordings.SPLIT)
                for r in self._records:
                    if r is known or before and r.meta.get(wordings.SPLIT) == before:
                        r.meta[wordings.SPLIT] = mark
                known.last_used, new = new.last_used, known
            self._save()
            return "split", new

    def delete(self, mem_id: str, *, save: bool = True) -> bool:
        """Drop the record *mem_id*, and with it the suggestions about it and the temporary
        files of a write of this namespace that was cut off, which can hold its text. False
        when there is none. Raises MemoryFileInUse, with the record still there, when a file
        of the suggestions cannot be opened or written."""
        with self._wlock('a delete'):
            if save:
                self._load()
                self.drop_suggestions({mem_id})
            before = len(self._records)
            self._records = [r for r in self._records if r.id != mem_id]
            self._replaced = [r for r in self._replaced if r.id != mem_id]
            self._bm25 = None
            self._drop_vector(mem_id)
            removed = len(self._records) != before
            if removed and save:
                self._save()
                self._remove(self._file.parent.glob(f"{self._file.name}.*.tmp"))
            return removed

    def clear(self, *, include_forgotten: bool = False) -> None:
        """Erase this namespace's live records.

        The forgotten sidecar is a SEPARATE file and a plain clear() does not
        touch it, so after one, every record that prune eviction or an accepted
        correction ever archived is still readable on disk.

        ``include_forgotten`` takes the archive too, which is what any user-facing
        "erase what you remember about me" must pass: leaving the text in a sidecar
        while reporting the memory cleared is a privacy claim that is not true. It
        also erases the pending-corrections sidecar (target_text/proposed_text) and
        the corrections-dismissed sidecar (a rejected proposal's text, casefolded,
        inside its dedup key) - both hold the same verbatim user text as the
        forgotten archive.

        The default is False; the CLI passes True. A file that cannot be deleted is logged
        and named by ``remnants``.
        """
        with self._wlock('a clear'):
            self._records = []
            self._replaced = []
            self._carried = []
            self._vectors = {}
            self._past = {}
            self._parts = {}
            self._vec_fp = {}
            self._dim = None
            self._vec_saved = None                # a file another program wrote meanwhile goes, too
            self._save()
            if include_forgotten:
                # What was said up to now is not learned again.
                position.move_all(self._file)
                self._remove([self._forgotten_file(), self._corrections_file(), self._dismissed_file()])
            self._remove(self._leftovers())

    def remnants(self) -> list[str]:
        """Names of the parts of this namespace that still hold something on
        disk: any of "live records", "unreadable record lines", "forgotten
        archive", "leftover files", "pending corrections", "dismissed corrections". Empty means
        genuinely nothing
        remains.

        Checked by FILE PRESENCE for the three sidecars rather than through
        corrections()'s live-target pruning, so a pending correction whose
        target record was separately hard-deleted (forget, not archived)
        still counts as something left to erase - `corrections()` would
        report that same entry as stale and skip it.
        """
        out = []
        if self._records:
            out.append("live records")
        if self._carried:
            out.append("unreadable record lines")
        if self._forgotten_file().is_file():
            out.append("forgotten archive")
        if self._leftovers():
            out.append("leftover files")
        if self._corrections_file().is_file():
            out.append("pending corrections")
        if self._dismissed_file().is_file():
            out.append("dismissed corrections")
        return out

    def invalidate_vectors(self, ids) -> None:
        """Drop the cached vectors of *ids* so the next save/replace re-embeds
        them. Needed when record TEXT is mutated outside :meth:`update` (the
        consolidation batch): ``replace`` only embeds ids WITHOUT a vector, so
        a text change would otherwise keep serving the old text's vector
        forever. No save here; the caller's replace/save persists the result."""
        for mem_id in ids:
            self._drop_vector(mem_id)

    def semantic_nearest(self, text: str, records: list,
                         embed_fn: Optional[EmbedFn]) -> tuple:
        """The first of ``semantic_near``, or (-1, 0.0) when it is empty."""
        return next(iter(self.semantic_near(text, records, embed_fn)), (-1, 0.0))

    def semantic_near(self, text: str, records: list, embed_fn: Optional[EmbedFn]) -> list[tuple]:
        """(index into *records*, cosine) of the records with a cosine over 0 to *text*, the most
        similar first; [] when no embedder, no stored vectors, or a dim mismatch. A record counts
        by the nearest of what it says and said before. Consolidation finds with it what a new
        sentence in other words is about ('lives in Berlin' vs 'moved to Munich'). Compares
        against THIS store's cached
        vectors keyed by record id. With an English-only model two texts that are
        not in English are not compared. Long records are left out (``passage_like``)."""
        if embed_fn is None or not self._vectors:
            return []
        if isinstance(embed_fn, DeferredEmbed):
            embed_fn.ensure()
        asked = telling_words(text) if english_only(embed_fn) else None
        try:
            qvec = embed_fn([text])[0]
        except EmbedderUnavailable:
            return []
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("memory semantic_near query embed failed: %s", e)
            return []
        if not qvec:
            return []
        qdim = len(qvec)
        best: dict[int, float] = {}
        for i, r in enumerate(records):
            for text in (r.text, *(w.text for w in wordings.earlier(r))) if len(r.text) <= SHORT_TEXT_LEN else ():
                vec = self._vector_of(r, text)
                if (not vec or len(vec) != qdim
                        or (asked is not None and foreign_language(asked | self._telling(text)))):
                    continue
                best[i] = max(best.get(i, 0.0), _cosine(qvec, vec))
        return sorted(((i, s) for i, s in best.items() if s > 0), key=lambda found: -found[1])

    def passage_like(self, text: str, embed_fn: Optional[EmbedFn], bar: float) -> str:
        """What the long records say about the short *text*: the part in which its topic words
        stand together, or that is nearest in meaning with at least *bar*, with the parts before
        and after it; "" when there is none."""
        long = self._long()
        if not long:
            return ""
        whole = [r.text for r in long]
        place = longrecall.together(whole, text)
        if place is None and embed_fn is not None and self._parts:
            if isinstance(embed_fn, DeferredEmbed):
                embed_fn.ensure()
            near = self._long_cosines(text, long, embed_fn)
            place = longrecall.nearest(near, bar)
        return longrecall.around(whole, *place) if place else ""

    def lacks_vector(self, records=None) -> bool:
        """Whether any of *records* (default: every record in the store) has no
        vector yet. Side-effect free; reads the in-memory state without a reload."""
        return any(not self._has_vector(r) for r in (self._records if records is None else records))

    def backfill_vectors(self, embed_fn: EmbedFn, *, limit: int = 64,
                         allowed: Optional[Callable[[], bool]] = None,
                         failed: Optional[set] = None,
                         waiting: Optional[Callable[[], bool]] = None, long: bool = True) -> int:
        """Embed records that have no vector yet, newest first, up to *limit* per
        call, and save. Returns the number that got a vector.

        This is how semantic recall turns on RETROACTIVELY: a user who chats
        before installing an embedding model has memories with no vectors, and
        nothing else re-embeds them.

        BOUNDED per call, so a large store never stalls one caller. That means a
        single call does NOT get coverage up on its own - drive it to completion
        with ``memory.backfill.backfill_all``, which is what setup-embeddings
        uses. Best-effort: an embed failure for one record is skipped, not fatal.

        The embedding runs with no lock held. The vectors are written under the lock
        onto a fresh reload, each only when its record is still there, still has that
        text and still has no vector, so a concurrent add/update/delete is neither
        blocked nor clobbered. *allowed*, when given, is asked before each embedding
        and again before the write; a False answer ends the pass with nothing more
        written. *failed*, when given, holds the records (id and text) whose embedding
        failed: they are left out, and those that fail now are added, so a caller that
        drives several passes tries each text once. *waiting*, when given, says before each
        embedding whether somebody else waits for the model, who then goes first
        (FILL_GIVES_WAY). When every short record has its vector, a call gives one long
        record, the newest, the vectors of its parts, unless *long* is False."""
        if embed_fn is None:
            return 0
        with _namespace_lock(self._ns_hash):
            self._load()
        pending = [(r.id, r.text) for r in sorted((r for r in self._short() if r.id not in self._vectors),
                                                  key=lambda r: r.created, reverse=True)]
        pending += dict.fromkeys(("", w.text) for r in self._records for w in wordings.earlier(r)
                                 if _text_fp(w.text) not in self._past)
        vectors: dict = {}
        ready: list = []
        for mem_id, text in pending:
            if len(ready) >= limit:
                break
            if failed is not None and (mem_id, text) in failed:
                continue
            _give_way(waiting)
            if allowed is not None and not allowed():
                return 0
            vec = vectors.get(text) or self._embed_one(text, embed_fn)
            if vec is not None:
                vectors[text] = vec
                ready.append((mem_id, text))
            elif failed is not None:
                failed.add((mem_id, text))
        if not ready:
            return self._fill_long(embed_fn, allowed, failed, waiting) if long else 0
        with self._wlock('a vector backfill'):
            if allowed is not None and not allowed():
                return 0
            self._load()
            done = 0
            past = {w.text for r in self._records for w in wordings.earlier(r)}
            for mem_id, text in ready:
                if not mem_id and text in past and _text_fp(text) not in self._past:
                    vec = self._embed_one(text, EmbeddedAhead(vectors))
                    if vec is not None:
                        self._past[_text_fp(text)], self._vec_saved = vec, None
                        done += 1
                rec = self.get(mem_id)
                if rec is not None and rec.text == text and mem_id not in self._vectors:
                    done += self._put_vector(rec, EmbeddedAhead(vectors))
            if done:
                self._save()
            return done

    def lacks_parts(self, model: str, failed: Iterable = ()) -> bool:
        """Whether a long record, those in *failed* (id and text) left out, has no vectors of the
        embedding model *model*."""
        return bool(self._without_parts(model, failed))

    def _without_parts(self, model: str, failed: Iterable = ()) -> list[MemoryRecord]:
        return [r for r in self._long() if (r.id not in self._parts or self._parts_model != model)
                and (r.id, r.text) not in failed]

    def _fill_long(self, embed_fn: EmbedFn, allowed, failed: Optional[set], waiting) -> int:
        """Give the newest long record without vectors of this model those of its parts, one
        part per call of *embed_fn*, and write them together; one whose embedding fails is
        left out. Returns 1 when it did, or when somebody else changed the record meanwhile."""
        model = longrecall.model_of(embed_fn)
        for rec in sorted(self._without_parts(model, failed or ()), key=lambda r: r.created, reverse=True):
            vectors = self._part_vectors(rec, embed_fn, allowed, waiting)
            if vectors is None:
                return 0
            if vectors:
                break
            if failed is not None:
                failed.add((rec.id, rec.text))
        else:
            return 0
        made = {"fp": _text_fp(rec.text), "n": len(vectors), "d": len(vectors[0]), "q": longrecall.pack(vectors)}
        with self._wlock('a vector backfill'):
            if allowed is not None and not allowed():
                return 0
            self._load()
            now = self.get(rec.id)
            if now is None or now.text != rec.text or all(r.id != rec.id for r in self._without_parts(model)):
                return 1
            if self._parts_model != model:
                if self._parts and not self._vectors:
                    self._past = {}
                self._parts, self._parts_model = {}, model
            self._parts[rec.id] = made
            self._save_vectors()
            return 1

    def _part_vectors(self, record: MemoryRecord, embed_fn: EmbedFn, allowed, waiting) -> Optional[list]:
        """The vectors of the parts of *record*; [] when one cannot be embedded, None when
        *allowed* says no."""
        from .passages import parts
        vectors: list = []
        for a, b in parts(record.text):
            _give_way(waiting)
            if allowed is not None and not allowed():
                return None
            try:
                vector = embed_fn([record.text[a:b]])[0]
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("memory: a part of a long fact could not be embedded: %s", e)
                return []
            if not vector or vectors and len(vector) != len(vectors[0]):
                return []
            vectors.append(vector)
        return vectors

    def replace(self, records: list[MemoryRecord], *,
                embed_fn: Optional[EmbedFn] = None,
                invalidate_ids=None) -> None:
        """Overwrite the whole namespace in ONE atomic save (used by the
        consolidation batch and prune, so a crash leaves the pre-change store
        intact - never a half-consolidated state).

        Locked AND re-loaded like every other mutating method, so a
        standalone caller (e.g. the PUT /api/memory bulk-edit route) cannot
        silently clobber a concurrent add/update/delete's already-persisted
        vector. *records* (the caller's list) always overwrites ``self._records``
        regardless - that is the point of a full replace - but reloading first
        means the ``keep_ids`` filter below preserves a FRESH on-disk vector for
        any surviving id instead of a stale in-memory one.

        *invalidate_ids*: ids whose cached vector must be dropped so the
        embed-if-missing loop below re-embeds them with new text (consolidation's
        UPDATE decisions). This must be applied AFTER the reload above, or a
        reload would silently restore the stale vector straight from disk and
        undo the caller's invalidation - so it is a parameter here, not a
        separate ``invalidate_vectors()`` call the caller makes beforehand. A record
        whose text differs from the one its vector was made of loses that vector
        whether it is named there or not.

        A caller that holds ``lock()`` across the replace passes an ``embed_ahead``
        result made before it took the lock.

        Raises FactTooLong, and changes nothing, when a record that is new or has
        another text than the stored one is over MAX_TEXT_LEN and longer than that one."""
        for r in records:
            r.text = (r.text or "").strip()
        embed_fn = self.embed_ahead(embed_fn, self.texts_to_embed(records, invalidate_ids))
        with self._wlock('a replace'):
            self._load()
            known = {r.id: r.text.strip() for r in self._records}
            for r in records:
                if known.get(r.id) != r.text:
                    check_length(r.text, known.get(r.id, ""))
            if invalidate_ids:
                self.invalidate_vectors(invalidate_ids)
            self._records = list(records)
            ids = {r.id for r in records}
            self._replaced = [r for r in self._replaced if r.id in ids]
            self._drop_stale_vectors()
            for r in self._records:
                if embed_fn is not None and r.id not in self._vectors:
                    self._put_vector(r, embed_fn)
            self._save()

    def texts_to_embed(self, records, changed_ids=()) -> list[str]:
        """The texts of *records* that a ``replace`` with them will need a vector
        for: those without one here, with another text than here, or in
        *changed_ids*, but not an earlier wording that has one. A long one gets its vectors by ``backfill_vectors`` alone."""
        return [r.text for r in records if len(r.text) <= SHORT_TEXT_LEN
                if (r.id not in self._vectors or r.id in (changed_ids or ())
                    or self._vec_fp.get(r.id) != _text_fp(r.text)) and _text_fp(r.text) not in self._past]

    # --------------------------------------------------------- retrieval -- #
    def _vector_status(self, embed_fn: Optional[EmbedFn],
                       query: str = "") -> tuple[bool, Optional[str]]:
        """Whether the semantic (cosine) signal is usable for recall right now,
        and, when it is not, a short reason (surfaced to callers as the recall
        DEGRADE reason, mirroring RAG's lexical-only fallback). Single source of
        truth for ``_vector_relevance`` and ``recall``'s diagnostics, so the
        surfaced reason can never drift from the branch actually taken.

        Reasons: ``no_embedder`` (no embedding model resolved), ``no_vectors``
        (records not embedded yet, e.g. before ``setup-embeddings``),
        ``low_coverage`` (< VEC_COVERAGE of records carry a vector), ``dim_mismatch``
        (mixed vector dimensions in the sidecar), ``model_language`` (*query* is in a
        language the embedding model cannot tell apart)."""
        if embed_fn is None or getattr(embed_fn, "unavailable", False):
            return False, "no_embedder"
        n = len(self._short())
        if not self._vectors and (n or not self._past):
            return False, "no_vectors"
        if n and len(self._vectors) / n < VEC_COVERAGE:
            return False, "low_coverage"
        if len({len(v) for v in (*self._vectors.values(), *self._past.values())}) != 1:
            return False, "dim_mismatch"
        if english_only(embed_fn) and foreign_language(telling_words(query)):
            return False, "model_language"
        return True, None

    def _cosines(self, query: str, qvec: list, embed_fn: Optional[EmbedFn]) -> list[float]:
        """The cosine of *qvec*, the vector of *query*, to each of ``_lines``; 0.0 for one
        without a vector and, with an English-only model, for one that is not in English
        together with *query*."""
        asked = telling_words(query) if english_only(embed_fn) else None
        return [_cosine(qvec, vec) if (vec := self._vector_of(r, text))
                and not (asked is not None and foreign_language(asked | self._telling(text))) else 0.0
                for r, text in self._lines()]

    def _opens_profile(self, query: str, embed_fn: Optional[EmbedFn]) -> bool:
        """Whether *query* is about the asker and cannot be judged by meaning. In a language
        the embedding model does not know, only one content word at most ("wie ist mein
        name") says so."""
        usable, reason = self._vector_status(embed_fn, query)
        few = (reason != "model_language"
               or len(_content_tokens(query) - small_words(telling_words(query))) <= 1)
        return not usable and few and _is_self_referential(query)

    def _english_nearest(self, query: str, embed_fn: Optional[EmbedFn]) -> list[int]:
        """The positions of the at most TRUST_FALLBACK_K records nearest in meaning to a
        *query* in another language, among those whose own text shows no foreign word and
        that clear REL_COS_MIN. What the assistant learned is often written in English."""
        try:
            qvec = embed_fn([query])[0] if embed_fn is not None else None
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("memory query embed failed: %s", e)
            return []
        near: dict[int, float] = {}
        for i, r in enumerate(self._short()):
            for text in (r.text, *(w.text for w in wordings.earlier(r))):
                vec = self._vector_of(r, text)
                if qvec and vec and len(vec) == len(qvec) and not has_foreign_word(text):
                    near[i] = max(near.get(i, 0.0), _cosine(qvec, vec))
        best = sorted(((cos, i) for i, cos in near.items()), reverse=True)[:TRUST_FALLBACK_K]
        return [i for cos, i in best if cos >= REL_COS_MIN]

    def _telling(self, text: str) -> frozenset:
        """``telling_words`` of *text*, kept until the next load."""
        words = self._telling_of.get(text)
        if words is None:
            words = self._telling_of[text] = telling_words(text)
        return words

    def _lines(self) -> list[tuple[MemoryRecord, str]]:
        """The short texts that are searched, each with its record: what the records of
        ``_short`` say, in their order, then the earlier wordings of all records."""
        return [*((r, r.text) for r in self._short()),
                *((r, w.text) for r in self._records for w in wordings.earlier(r))]

    def _relevance(self, query: str, embed_fn: Optional[EmbedFn],
                   diagnostics: Optional[dict] = None) -> list[float]:
        """The relevance of each of ``_lines`` to *query*."""
        n, lines = len(self._short()), self._lines()
        vec_rel = self._vector_relevance(query, embed_fn, diagnostics=diagnostics)
        if n < TINY_CORPUS:
            # BM25 idf is unstable on a handful of records, so the LEXICAL signal
            # is skipped here - but the SEMANTIC (cosine) signal is not noisy on a
            # tiny corpus, so use it when an embedder is present. No vectors ->
            # no relevance signal, rank by recency+importance (transparent to
            # callers).
            return vec_rel if vec_rel is not None else [0.0] * len(lines)
        if self._bm25 is None:
            self._bm25 = BM25([text for _r, text in lines])
        rel = _maxnorm(self._bm25.scores(query))
        if vec_rel is not None:
            rel = [REL_LEX_SHARE * a + (1.0 - REL_LEX_SHARE) * b
                   for a, b in zip(rel, vec_rel, strict=True)]
        return rel

    def _vector_relevance(self, query: str, embed_fn: Optional[EmbedFn],
                          diagnostics: Optional[dict] = None) -> Optional[list[float]]:
        usable, reason = self._vector_status(embed_fn, query)
        if not usable:
            if diagnostics is not None:
                diagnostics["degrade_reason"] = reason
            return None
        # _vector_status verified a single shared dimension across all vectors.
        stored_dim = _first_dim(self._vectors or self._past)
        try:
            qvec = embed_fn([query])[0]
        except Exception:
            if diagnostics is not None:
                diagnostics["degrade_reason"] = "query_embed_failed"
            return None
        if not qvec:
            if diagnostics is not None:
                diagnostics["degrade_reason"] = "query_embed_failed"
            return None
        if len(qvec) != stored_dim:
            if diagnostics is not None:
                diagnostics["degrade_reason"] = "dim_mismatch"
            return None
        out = self._cosines(query, qvec, embed_fn)
        if diagnostics is not None:
            diagnostics["degrade_reason"] = None       # semantic signal active
        return _maxnorm(out)

    def _held(self, text: str) -> set:
        """``_content_tokens`` of *text*, kept until the next load."""
        words = self._words_of.get(text)
        if words is None:
            words = self._words_of[text] = _content_tokens(text)
        return words

    def _frequent(self) -> frozenset:
        """The words that many of the short records have."""
        return generic_tokens([self._held(r.text) for r in self._short()])

    def _eligible(self, query: str, embed_fn: Optional[EmbedFn]) -> list[str]:
        """ABSOLUTE relevance eligibility of each of ``_lines`` for the recall precision
        gate: one is eligible for injection only when the query shares a
        CONTENT word with it (lexical) OR its raw cosine to the query clears
        REL_COS_MIN (semantic, when vectors are usable). One failing BOTH is
        dropped, so recall stays SILENT when nothing is relevant. The query is
        embedded once here - a single short-string embed against the cached embedder
        singleton, negligible next to the turn's own inference. Each is told by what
        let it in, "meaning" or "word", one that is not eligible by ""."""
        lines = self._lines()
        q_tokens = _content_tokens(query)
        usable, _reason = self._vector_status(embed_fn, query)
        cos = None
        if usable:
            try:
                qv = embed_fn([query])[0]
            except Exception:
                # The SAME embed failure on the SAME embedder is surfaced as
                # diagnostics["degrade_reason"]="query_embed_failed" by
                # _vector_relevance, which recall() runs (via _relevance) on this
                # same call before _eligible. Here it just drops the semantic
                # eligibility signal; lexical eligibility still applies, so recall
                # degrades to lexical rather than erroring.
                qv = None
            stored_dim = _first_dim(self._vectors or self._past)
            if qv and len(qv) == stored_dim:
                cos = self._cosines(query, qv, embed_fn)
        # An EPISODIC synth summary must share distinctive content words with the
        # query (see relevance.lexical_match), so a generic word ("model", "local")
        # does not pull the same summaries into every turn. Trusted facts and
        # semantic records keep the single-word hit.
        rec_tokens = [self._held(text) for _r, text in lines]
        asked = telling_words(query)
        telling = [asked | self._telling(text) for _r, text in lines]
        is_episode = [r.kind == "episodic" and r.source not in TRUSTED_SOURCES
                      for r, _text in lines]
        generic = generic_tokens([t for t, e in zip(rec_tokens, is_episode, strict=True) if e])
        # A word present in many of the store's records says nothing about which one
        # a query means, so it alone does not make a fact eligible - unless the
        # query has no other content word.
        frequent = self._frequent()
        fact_tokens = (q_tokens - frequent) or q_tokens
        lex_hits = [lexical_match(q_tokens - small_words(telling[i]),
                                  rec_tokens[i], generic, query) if is_episode[i]
                    else bool(shared_words(fact_tokens, rec_tokens[i] - (frequent - fact_tokens),
                                           telling[i]))
                    for i in range(len(lines))]
        # A LEXICAL HIT RAISES THE BAR FOR EVERYTHING ELSE. When the query shares a
        # content word with what a record says now, that word says what the query is about, so
        # a cosine-only record riding in behind it must be strongly similar, not
        # merely over the floor. A cosine-only record is still eligible on a
        # strong paraphrase, so a semantic-only record can out-rank a
        # lexical-only one.
        bar = REL_COS_COMPANION if any(lex_hits[:len(self._short())]) else REL_COS_MIN
        return ["meaning" if cos is not None and cos[i] >= bar else "word" if lex_hits[i] else ""
                for i in range(len(lines))]

    def _meant_long(self, texts: list[str], embed_fn: Optional[EmbedFn],
                    diagnostics: Optional[dict]) -> dict[int, longrecall.Found]:
        """The long records that one of *texts* means, by their place in ``_long()``. Their score
        is on the scale of ``_relevance``: a cosine counts by the best one of a short record, when
        that is above 0, and can then be more than 1."""
        long = self._long()
        whole = [r.text for r in long]
        best: dict = {}
        for text in texts:
            words = longrecall.by_words(whole, text)
            near = self._long_cosines(text, long, embed_fn, diagnostics)
            meant = longrecall.by_meaning(whole, near, REL_COS_COMPANION if words else REL_COS_MIN)
            top = self._best_short_cosine(text, embed_fn)
            for n in words.keys() | meant.keys():
                found = [f for f in (meant.get(n), words.get(n), best.get(n)) if f]
                score = max(f.score for f in (meant.get(n), words.get(n)) if f)
                if top > 0:
                    cosine, word = max(near[n] or [0.0]) / top, words[n].score if n in words else 0.0
                    score = (max(cosine, word) if len(self._short()) < TINY_CORPUS
                             else REL_LEX_SHARE * word + (1.0 - REL_LEX_SHARE) * cosine)
                best[n] = longrecall.Found(max(score, best[n].score if n in best else 0.0), min(f.how for f in found),
                                           tuple(sorted({p for f in found for p in f.places})))
        return best

    def _best_short_cosine(self, text: str, embed_fn: Optional[EmbedFn]) -> float:
        """The highest cosine of a short record to *text*, 0.0 when they are not compared by meaning."""
        if embed_fn is None or not self._vector_status(embed_fn, text)[0]:
            return 0.0
        try:
            vector = embed_fn([text])[0]
        except Exception as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("memory query embed failed: %s", e)
            return 0.0
        if not vector or len(vector) != _first_dim(self._vectors or self._past):
            return 0.0
        return max(self._cosines(text, vector, embed_fn), default=0.0)

    def _with_long(self, hits: list, meant: dict, now: float, k: int) -> tuple[list, dict]:
        """*hits*, the ``(score, record)`` of the short records, with the long ones of *meant*
        among them, the best *k*, and ``(how, places)`` of the long ones by id."""
        long = self._long()
        scored = list(hits)
        for n, found in sorted(meant.items()):
            r = long[n]
            recency = 1.0 if r.source in TRUSTED_SOURCES else math.exp(-((now - r.last_used) / _DAY) / TAU_DAYS)
            scored.append((W_REL * found.score + W_REC * recency + W_IMP * r.importance, r))
        scored.sort(key=lambda t: -t[0])
        return scored[:k], {long[n].id: (found.how, found.places) for n, found in meant.items()}

    def _long_cosines(self, text: str, long: list[MemoryRecord], embed_fn: Optional[EmbedFn],
                      diagnostics: Optional[dict] = None) -> list[Optional[list[float]]]:
        """Per record of *long* the cosines of its parts to *text*, None for one without vectors
        of the model behind *embed_fn* or in a language that model does not know. Without a
        short record the outcome is the ``degrade_reason``."""
        reason, vector = "no_vectors", None
        if embed_fn is None or getattr(embed_fn, "unavailable", False):
            reason = "no_embedder"
        elif self._parts and self._parts_model == longrecall.model_of(embed_fn):
            try:
                vector, reason = embed_fn([text])[0], None
            except Exception as e:
                from localm.debuglog import logger as _dbg
                _dbg.debug("memory query embed failed: %s", e)
                reason = "query_embed_failed"
        if diagnostics is not None and len(long) == len(self._records):
            diagnostics["degrade_reason"] = reason
        if not vector:
            return [None] * len(long)
        only_english = english_only(embed_fn)
        return [longrecall.nearness(self._parts[r.id]["q"], self._parts[r.id]["n"], vector)
                if r.id in self._parts and not (only_english and not longrecall.same_language(text, r.text)) else None
                for r in long]

    def recall(self, query: str, *, also: str = "", k: int = 6, embed_fn: Optional[EmbedFn] = None,
               reinforce: bool = False, now: Optional[float] = None,
               diagnostics: Optional[dict] = None) -> list[MemoryRecord]:
        """Top-*k* records for *query* by relevance+recency+importance. *also* is a second
        text to search for: each is judged on its own, the better result counts per record.

        ``reinforce=True`` bumps last_used/uses on the returned records (a WRITE):
        the caller passes ``reinforce=gating.writes_allowed(surface)`` so privacy
        mode recalls WITHOUT any side effect. Deterministic (stable tie-break).

        ``diagnostics`` (optional): when a dict is passed it is filled with the
        recall's observability (``degrade_reason`` - why the semantic/cosine signal
        was not used, or None when it was; ``n_records``/``n_vectors``/
        ``n_recalled``) so a caller can surface "used N memories" + the degrade
        reason, with ``matches`` (record id -> passages.Match) and ``common`` (words of many
        records). Default None keeps the call side-effect-free."""
        if not (query or "").strip() or not self._records:
            if diagnostics is not None:
                diagnostics.update({"degrade_reason": None,
                                    "n_records": len(self._records),
                                    "n_vectors": len(self._vectors) + len(self._parts),
                                    "n_recalled": 0})
            return []
        k = max(1, min(int(k), K_CAP))
        now = time.time() if now is None else now
        texts = [query, also] if also.strip() and also != query else [query]
        if embed_fn is not None and not isinstance(embed_fn, _AskedTogether):
            embed_fn = _AskedTogether(embed_fn, texts)
        short = self._short()
        rel = self._relevance(query, embed_fn, diagnostics=diagnostics)
        if len(texts) > 1:
            rel = [max(pair) for pair in zip(rel, self._relevance(also, embed_fn), strict=True)]
        # A record counts by the one of its wordings that fits best.
        lines = self._lines()
        rel_of: dict[str, float] = {}
        for (r, _text), value in zip(lines, rel, strict=True):
            rel_of[r.id] = max(value, rel_of.get(r.id, 0.0))
        # Recency is RAW exponential decay (already in [0,1]), NOT max-normalised:
        # max-normalising would make the newest record always score 1.0, so recall
        # could never fall silent on a store of only stale/irrelevant memories.
        # Raw decay (Generative-Agents style) lets an old, unimportant, off-topic
        # memory score below the floor and be dropped.
        # Stable, user-authored facts (source user/import) do NOT decay in relevance:
        # a durable preference stated long ago must not be buried under recent
        # chatter. Recency decay still applies to synth memories. Mirrors prune(),
        # which already exempts user/import from decay-based eviction.
        rec = [
            1.0 if r.source in ("user", "import")
            else math.exp(-((now - r.last_used) / _DAY) / TAU_DAYS)
            for r in short
        ]
        scored = []
        for i, r in enumerate(short):
            score = W_REL * rel_of[r.id] + W_REC * rec[i] + W_IMP * r.importance
            scored.append((score, i, r))
        # Sort by score desc; ties keep insertion order (index asc) for determinism.
        scored.sort(key=lambda t: (-t[0], t[1]))
        # Absolute relevance gate: only inject records that actually relate to the
        # query (lexical content-word hit or cosine over REL_COS_MIN); an off-topic
        # turn injects nothing rather than the top-k.
        hows = [self._eligible(text, embed_fn) for text in texts]
        how_of: dict[str, str] = {}
        meant_past: dict[str, list[str]] = {}
        for i, (r, text) in enumerate(lines):
            if i >= len(short) and any(how[i] == "meaning" for how in hows):
                meant_past.setdefault(r.id, []).append(text)
            # "meaning" before "word" before "".
            how_of[r.id] = min(how_of.get(r.id, ""), *(how[i] for how in hows), key=("meaning", "word", "").index)
        eligible = [how_of[r.id] for r in short]
        # With the semantic signal degraded the gate above is LEXICAL-ONLY, and
        # exact content-word overlap misses every paraphrase ("what is my name" vs
        # "User is called Sam" share nothing). Rather than falling back to the
        # ungated top-k, promote at most TRUST_FALLBACK_K TRUSTED_SOURCES facts, in
        # score order, and only when the semantic signal is NOT available (the
        # healthy path keeps the strict gate untouched).
        #
        # This is a BOUNDED TRUSTED-FACT FALLBACK, not paraphrase recall. Degraded
        # means there is no relevance signal at all - rel is 0 for a zero-overlap
        # record and rec is pinned to 1.0 for TRUSTED_SOURCES - so this promotion
        # is effectively IMPORTANCE-ordered and can surface 2 unrelated user facts
        # while still missing the one asked about. It also applies with an embedder
        # installed: low_coverage alone degrades any store whose backfill has not
        # caught up yet.
        hits = [(s, r) for s, i, r in scored if s > FLOOR and eligible[i]][:k]
        promoted = 0
        meant = self._meant_long(texts, embed_fn, diagnostics) if len(short) < len(self._records) else {}
        for n, r in enumerate(self._long()):
            if how := how_of.get(r.id):
                found = meant.get(n)
                meant[n] = longrecall.Found(max(rel_of[r.id], found.score if found else 0.0),
                                            min(how, found.how) if found else how, found.places if found else ())
        if not hits and not meant:
            near = [i for text in texts if self._vector_status(embed_fn, text)[1] == "model_language"
                    for i in self._english_nearest(text, embed_fn)]
            for i in near:
                eligible[i] = "weak"
            hits = [(s, r) for s, i, r in scored if i in near][:k]
        # ONLY when the recall would otherwise be SILENT: an on-topic query that
        # already found a lexical hit must not have unrelated trusted facts dragged
        # in behind it. And only for a SELF-REFERENTIAL query - without that the
        # fallback cannot tell "what is my name" from "recommend a pasta recipe"
        # (identical zero-overlap inputs) and would re-inject unrelated profile
        # facts on every off-topic turn.
        if not hits and not meant and any(self._opens_profile(text, embed_fn) for text in texts):
            for _s, i, r in scored:                    # score order: best trusted first
                if promoted >= TRUST_FALLBACK_K:
                    break
                if eligible[i] or _s <= FLOOR:
                    continue                            # already in, or below the floor
                if r.source in TRUSTED_SOURCES:
                    eligible[i] = "weak"
                    promoted += 1
            if promoted:
                hits = [(s, r) for s, i, r in scored if s > FLOOR and eligible[i]][:k]
        places: dict = {}
        if meant:
            hits, places = self._with_long(hits, meant, now, k)
        results = [r for _s, r in hits]
        if reinforce and results:
            # recall() is called with reinforce=True on every chat turn
            # (_memory_inlet), making this the highest-frequency write path - a
            # plain self._save() here would persist THIS instance's whole
            # self._records, so an unlocked save could silently revert a concurrent
            # add/update/delete/replace (e.g. resurrect a record another thread
            # just deleted), not merely lose a last_used/uses bump. Lock + reload
            # fresh state, then re-apply reinforcement by id against the RELOADED
            # records (not `results`, whose objects would otherwise be orphaned by
            # the reload) before saving. The cross-process lock is taken too: an
            # unlocked save here can resurrect a record `localm memory forget` just
            # deleted in ANOTHER process.
            #
            # BOUNDED, and skipped rather than waited out, because this runs on the
            # chat turn. Reinforcement is a usage-counter bump - losing one costs a
            # little recall ordering and nothing durable - so when the namespace is
            # busy the WRITE is skipped and the records are still returned. The
            # skip is logged and reported in diagnostics, never silent.
            try:
                with self._wlock("reinforcement", timeout=_REINFORCE_LOCK_WAIT):
                    self._load()
                    by_id = {r.id: r for r in self._records}
                    reinforced = []
                    for r in results:
                        fresh = by_id.get(r.id)
                        if fresh is not None:
                            fresh.last_used = now
                            fresh.uses += 1
                            reinforced.append(fresh)
                        else:
                            # Concurrently deleted elsewhere: nothing to persist for
                            # it, but still return it (best-effort) so the caller's
                            # result count/content is not silently changed mid-call.
                            reinforced.append(r)
                    self._save()
                    results = reinforced
            except (CollectionLockedError, OSError) as e:
                from localm.debuglog import logger
                logger.debug(
                    "memory recall: skipped reinforcing %d record(s), the "
                    "namespace is being written elsewhere (%s)", len(results), e)
                if diagnostics is not None:
                    diagnostics["reinforce_skipped"] = True
        if diagnostics is not None:
            # degrade_reason was set by _vector_relevance during _relevance above.
            diagnostics.setdefault("degrade_reason", None)
            diagnostics["n_records"] = len(self._records)
            diagnostics["n_vectors"] = len(self._vectors) + len(self._parts)
            diagnostics["n_recalled"] = len(results)
            from .passages import Match
            how = {r.id: eligible[i] for _s, i, r in scored}
            diagnostics["matches"] = {}
            for _s, r in hits:
                told, spans = places.get(r.id) or (how[r.id], ())
                diagnostics["matches"][r.id] = Match(told, spans, tuple(meant_past.get(r.id, ())))
            diagnostics["common"] = self._frequent()
            # How many facts only made it in through the trust fallback, i.e.
            # because the semantic signal was unavailable. The caller already
            # surfaces degrade_reason ("keyword-only matching") alongside it.
            diagnostics["trust_fallback"] = promoted
        return results

    # --------------------------------------------------------- forgetting - #
    def _decayed(self, rec: MemoryRecord, now: float) -> float:
        recency = math.exp(-((now - rec.last_used) / _DAY) / TAU_DAYS)
        # Reinforcement lifts effective importance a little (frequently-used
        # memories resist decay), capped at 1.0.
        eff_imp = min(1.0, rec.importance + 0.05 * rec.uses)
        return eff_imp * recency

    def _forgotten_file(self) -> Path:
        return self._file.with_suffix(".forgotten.jsonl")

    def forget(self, mem_id: str) -> bool:
        """Delete record *mem_id* after archiving it to the recoverable sidecar.
        Returns False, leaving the record in place, when it is absent or the
        archive could not be written."""
        with self._wlock('a forget'):
            self._load()
            rec = self.get(mem_id)
            old = [r for r in self._replaced if r.id == mem_id]
            if rec is None or not self._archive_forgotten([*old, rec]):
                return False
            return self.delete(mem_id)

    def _forgotten_lines(self) -> list[str]:
        """The archive's non-empty lines, oldest first (``jsonl.read_lines``)."""
        return read_lines(self._forgotten_file())

    @staticmethod
    def _forgotten_key(line: str) -> Optional[tuple]:
        """``(id, text, forgotten_at)`` of an archive line, None for one that cannot
        be read."""
        try:
            entry = join_line(json.loads(line))[0]
            return entry.get("id"), entry.get("text"), entry.get("forgotten_at")
        except (ValueError, AttributeError, RecursionError):
            return None

    def _archive_forgotten(self, records: list[MemoryRecord]) -> bool:
        """Append evicted records to a ``.forgotten.jsonl`` sidecar so forgetting
        is RECOVERABLE, not a silent hard delete. Returns True when the archive is
        persisted (or there was nothing to archive), False when it failed: the
        caller must then keep the records. Past ``_FORGOTTEN_MAX`` lines the oldest
        earlier entries go; every one of *records* is always written. An earlier
        entry with the same id and text is replaced, and an earlier line that cannot
        be read is written back byte for byte."""
        if not records:
            return True
        try:
            ff = self._forgotten_file()
            again = {(r.id, r.text) for r in records}
            prior = [ln for ln in self._forgotten_lines()
                     if (self._forgotten_key(ln) or ())[:2] not in again]
            # "v": FORMAT_VERSION mirrors the main record store's stamp - same
            # forward-tolerant from_dict pattern, so a future schema change has a
            # migration hook here too, not just on the primary store.
            taken: set = set()
            if any(len(r.text) > SHORT_TEXT_LEN for r in records):
                taken = self._archived_beginnings() | {
                    line_key(line["text"]) for line in self._split(self._records, self._archived_beginnings())}
            new = [json.dumps({"v": FORMAT_VERSION, **split_line(r.to_dict(), taken),
                               "forgotten_at": time.time()}, ensure_ascii=False)
                   for r in records]
            room = max(0, _FORGOTTEN_MAX - len(new))
            lines = prior[max(0, len(prior) - room):] + new
            self._atomic_write(ff, "\n".join(lines) + "\n", errors="surrogateescape")
            return True
        except OSError as e:
            from localm.debuglog import logger
            logger.warning("memory: could not archive %d forgotten record(s): %s",
                           len(records), e)
            return False

    def _load_forgotten(self) -> list[dict]:
        """Read the ``.forgotten.jsonl`` archive sidecar as raw dicts (record fields
        plus ``forgotten_at``, and an optional ``v`` stamp tolerated like every other
        sidecar - see FORMAT_VERSION). A corrupt/partial line is skipped and warned
        about, like ``_load``/``_load_corrections`` (including a line that is not valid
        UTF-8); an absent file is simply empty; a present-but-unreadable file warns and
        reports empty (see below)."""
        ff = self._forgotten_file()
        if not ff.is_file():
            return []
        out: list[dict] = []
        skipped = 0
        try:
            raw = ff.read_bytes()
        except OSError as e:
            # Exists but unreadable (transient lock). Unlike the corrections sidecar
            # this read is NON-destructive - forgotten()/restore_forgotten only READ
            # the archive - so keep the empty return, but WARN rather than silently
            # reporting "nothing to restore" when the archive merely could not be
            # read - an absent archive and an unreadable one are not the same thing.
            # read_bytes (not read_text) so invalid-UTF-8 CONTENT is a per-line skip
            # below, not an uncaught UnicodeDecodeError that would 500 the restore route.
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "memory forgotten archive %s: unreadable, reporting no recoverable "
                "records for now: %s", ff, e)
            return []
        for raw_line in raw.split(b"\n"):
            try:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("forgotten line is not a JSON object")
                out.append(join_line(data)[0])
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError, RecursionError):
                skipped += 1
        if skipped:
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "memory forgotten archive %s: skipped %d unparseable line(s) on load",
                ff, skipped)
        return out

    def _drop_forgotten(self, entry: dict) -> None:
        """Take *entry* out of the archive. Every other line stays byte for byte, also
        one that cannot be read; the file goes with its last line."""
        ff = self._forgotten_file()
        key = (entry.get("id"), entry.get("text"), entry.get("forgotten_at"))
        lines = [ln for ln in self._forgotten_lines() if self._forgotten_key(ln) != key]
        if not lines:
            ff.unlink(missing_ok=True)
            return
        self._atomic_write(ff, "\n".join(lines) + "\n", errors="surrogateescape")

    def forgotten(self) -> list[dict]:
        """Archived (forgotten) records for THIS namespace, newest-forgotten-first,
        each an on-disk snapshot (record fields + ``forgotten_at``). The read half
        of ``_archive_forgotten``'s recoverable-not-deleted contract, used by the
        recovery route to show what can be restored."""
        with _namespace_lock(self._ns_hash):
            return list(reversed(self._load_forgotten()))

    def restore_forgotten(self, mem_id: str, *,
                          embed_fn: Optional[EmbedFn] = None) -> Optional[MemoryRecord]:
        """Recover one archived snapshot for *mem_id* back into the live store.
        Two archive shapes exist, both handled here:

          EVICTED - no live record with this id (prune's size cap, or an accepted
          DELETE correction fully removed it): the snapshot is re-added as a live
          record.

          SUPERSEDED - a live record with this id already exists: an accepted
          UPDATE correction (see ``resolve_correction``) archives the PRE-CHANGE
          snapshot under the SAME id as the record it then mutates in place, so
          the id never actually frees up. This case REVERTS the live record's text
          to the archived snapshot in place (undoing whatever changed it); a short text
          it replaces becomes an earlier wording.

        When a record has more than one archive entry (forgotten/superseded more
        than once), the MOST RECENT one is applied, so repeated restores step back
        through history one snapshot at a time - reverting a record that was
        corrected Berlin -> Munich -> Ghent first undoes to Munich, then Berlin.
        Returns None when no archive entry matches *mem_id* at all.

        Locked and reloaded like every other mutating method, so a concurrent
        add/delete/restore cannot race the read-decide-write sequence below. The
        applied entry is removed from the archive on success (the archive is a
        recovery queue, not an immutable audit log)."""
        if embed_fn is not None:
            archived = [e for e in self.forgotten() if e.get("id") == mem_id]
            embed_fn = self.embed_ahead(
                embed_fn, [MemoryRecord.from_dict(e).text for e in archived[:1]])
        with self._wlock('a restore'):
            self._load()
            entries = self._load_forgotten()
            matches = [e for e in entries if e.get("id") == mem_id]
            if not matches:
                return None
            entry = matches[-1]                  # most recent (archive is append-ordered)
            snapshot = MemoryRecord.from_dict(entry)
            live = self.get(mem_id)
            if live is None:
                snapshot.last_used = time.time()  # prune evicts by the time of the last use
                self._records.append(snapshot)    # EVICTED: re-add as a live record
                record, all_kept = snapshot, True
            else:
                # SUPERSEDED: revert in place. What it said until now becomes an earlier
                # wording; a long text, or one there is no room for, goes to the archive.
                now = time.time()
                if live.text != snapshot.text and (
                        len(live.text) > SHORT_TEXT_LEN or not wordings.put_on_top(live, snapshot.text, now)):
                    if not self._archive_forgotten([live]):
                        raise MemoryFileInUse
                    live.text = snapshot.text
                live.created, live.updated, live.last_used = snapshot.created, now, now
                all_kept = wordings.adopt(live, snapshot)
                record = live
            self._drop_stale_vectors()
            self._put_vector(record, embed_fn)
            self._save()
            try:
                if all_kept:
                    self._drop_forgotten(entry)
            except OSError as e:
                # The restore/revert above already succeeded and is persisted; only
                # the archive-trim cleanup failed, so it must NOT surface as a
                # restore failure. Logged so the stale archive entry is
                # discoverable. A later restore of the same id at worst re-applies
                # this same (already-applied) snapshot, which is idempotent.
                from localm.debuglog import logger
                logger.warning(
                    "memory: restored %s but could not trim the forgotten archive: %s",
                    mem_id, e)
            return record

    def prune(self, *, now: Optional[float] = None, n_max: int = N_MAX) -> int:
        """Forget decayed, low-value memories and enforce the size cap. User- and
        import-sourced records are never auto-dropped by decay (only the size cap
        may evict them, weakest first); synth memories below ``PRUNE_FLOOR`` are
        forgotten. A long record of the user is the last to go. Evicted records are archived to a ``.forgotten.jsonl`` sidecar
        (recoverable, not a silent hard delete) and the user-sourced evictions are
        exposed on ``last_evicted_user`` so a caller can surface them. When the
        archive could not be written nothing is removed, and ``last_prune_kept`` is
        the number of records that would have gone (0 otherwise). Returns the number
        removed."""
        # Locked and re-loaded like every other mutating method (the RLock lets the
        # nested self.replace() call below re-acquire without deadlocking), so
        # eviction is computed against the latest committed state,
        # not a stale in-memory snapshot that could re-evict an already-saved
        # record or miss one a concurrent writer just added.
        with self._wlock('a prune'):
            self._load()
            now = time.time() if now is None else now
            kept = [
                r for r in self._records
                if r.source in ("user", "import") or self._decayed(r, now) >= PRUNE_FLOOR
            ]
            if len(kept) > n_max:
                kept.sort(key=lambda r: (r.source in TRUSTED_SOURCES and len(r.text) > SHORT_TEXT_LEN,
                                         self._decayed(r, now)), reverse=True)
                kept = kept[:n_max]
            kept_ids = {r.id for r in kept}
            evicted = [r for r in self._records if r.id not in kept_ids]
            # Exposed for callers (consolidation surfaces user-fact evictions in
            # its result); reset every prune so it reflects THIS run only.
            self.last_prune_kept = 0
            gone = {r.id for r in evicted}
            if not self._archive_forgotten([*(r for r in self._replaced if r.id in gone), *evicted]):
                self.last_prune_kept = len(evicted)
                evicted = []
            self.last_evicted_user = [
                r for r in evicted if r.source in ("user", "import")]
            if evicted:
                self.replace(kept)
            return len(evicted)

    # ------------------------------------------------- pending corrections - #
    # A synth candidate may never silently rewrite a trusted (user/import) fact.
    # Consolidation records a PENDING CORRECTION here and the memory modal
    # surfaces it for the user to accept (apply, old text archived + recoverable)
    # or reject (keep + reset staleness).
    # Kept in a separate <ns>.corrections.jsonl sidecar so recall/prune/replace
    # never touch it.
    def _corrections_file(self) -> Path:
        return self._file.with_suffix(".corrections.jsonl")

    def _load_corrections(self) -> list[PendingCorrection]:
        """Read the pending-corrections sidecar. A corrupt/partial LINE is skipped
        (best-effort, like the record loader) - including a line that is not valid
        UTF-8, so a torn multibyte write corrupts only that line, not the whole file;
        an ABSENT file is simply empty; a present-but-UNREADABLE file (I/O error)
        RAISES - missing is not unreadable. Collapsing an unreadable file to []
        would let propose_corrections rewrite the sidecar with only the freshly
        proposed entries and permanently wipe every pending correction, while
        telling the caller it succeeded. The save-bearing callers here
        (propose_corrections / corrections / resolve_correction) catch the OSError,
        warn, and abort the save rather than crash."""
        cf = self._corrections_file()
        if not cf.is_file():
            return []
        out: list[PendingCorrection] = []
        skipped = 0
        # read_bytes so ONLY a real I/O failure (OSError) is "unreadable" and raises
        # for the callers to abort on; decode + parse each LINE inside the try, so a
        # bad-JSON OR invalid-UTF-8 line is skipped as corrupt content and never
        # escapes as an uncaught UnicodeDecodeError (a ValueError, NOT OSError) that
        # would 500 the memory routes. read_text() would instead decode the whole file
        # up front and raise past the callers' OSError guard on a single bad byte.
        for raw_line in cf.read_bytes().split(b"\n"):
            try:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("correction line is not a JSON object")
                out.append(PendingCorrection.from_dict(data))
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError, RecursionError):
                skipped += 1
        if skipped:
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "memory corrections %s: skipped %d unparseable line(s) on load",
                cf, skipped)
        return out

    def _save_corrections(self, corrections: list[PendingCorrection]) -> None:
        cf = self._corrections_file()
        if not corrections:
            cf.unlink(missing_ok=True)
            return
        # "v": FORMAT_VERSION mirrors the main record store's stamp.
        # PendingCorrection.from_dict already filters to known dataclass fields, so
        # an unstamped line loads unchanged - no read-side change needed for
        # tolerance, same as the main store's "v" stamp.
        body = "\n".join(json.dumps({"v": FORMAT_VERSION, **c.to_dict()},
                                    ensure_ascii=False)
                         for c in corrections)
        self._atomic_write(cf, body + "\n")

    def _dismissed_file(self) -> Path:
        return self._file.with_suffix(".corrections-dismissed.json")

    def _load_dismissed(self) -> dict:
        """The correction dedup keys the user REJECTED, as the keys of a dict in the
        order they were saved, the latest last. Consolidation skips
        re-proposing these, so a dismissed supersession does not reappear every pass
        while the contradicting session is still in the recent window. A
        corrupt/absent file is treated as empty.

        Current files are ``{"v": FORMAT_VERSION, "keys": [...]}``; a pre-stamp
        file (a bare JSON array) still loads unchanged, same forward-tolerant
        approach as the main store's "v" stamp.

        Known asymmetry: this is the one stamped sidecar whose top-level SHAPE is
        an object rather than a dict-shaped line. A build older than the stamp
        reading a file written by this version sees a dict, falls through its own
        ``isinstance(data, list)`` check, and silently treats it as an empty
        dismissed set - so a downgrade or auto-rollback (see updater.py) after a
        dismissal was saved re-surfaces corrections the user already rejected. Not
        data loss, and it self-heals on the next dismissal."""
        df = self._dismissed_file()
        if not df.is_file():
            return {}
        # A present-but-UNREADABLE file (transient lock) RAISES via read_bytes:
        # collapsing it to an empty set would let resolve_correction's reject
        # branch rewrite the file with only the new key and wipe every prior
        # dismissal. That caller catches the OSError and skips the dismissed save.
        # Corrupt CONTENT is a different case that self-heals on the next write, so it
        # stays a warned empty set. Read the raw BYTES first (only an I/O failure,
        # OSError, means "unreadable"), then decode + parse INSIDE the try so a
        # bad-JSON OR invalid-UTF-8 body is treated as corrupt content. Decoding via
        # read_text() instead would raise UnicodeDecodeError (a ValueError, NOT an
        # OSError) straight past the callers' OSError guard and 500 the reject route.
        raw_bytes = df.read_bytes()
        try:
            data = json.loads(raw_bytes.decode("utf-8"))
            if isinstance(data, dict):
                raw = data.get("keys", [])
            elif isinstance(data, list):
                raw = data                       # unstamped bare array
            else:
                return {}
            return dict.fromkeys(tuple(k) for k in raw if isinstance(k, (list, tuple)) and k)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError, RecursionError):
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "memory corrections-dismissed %s: unparseable, treating as an empty "
                "dismissed set (self-heals on the next dismissal)", df)
            return {}

    def _save_dismissed(self, keys: dict) -> None:
        """Save the latest ``_CORRECTIONS_MAX`` of *keys*, which are in the order they were made."""
        df = self._dismissed_file()
        trimmed = list(keys)[-_CORRECTIONS_MAX:]        # bounded like the sidecar
        if not trimmed:
            df.unlink(missing_ok=True)
            return
        self._atomic_write(df, json.dumps(
            {"v": FORMAT_VERSION, "keys": [list(k) for k in trimmed]}))

    def drop_suggestions(self, gone: set) -> None:
        """Take the suggestions about the records with the ids *gone*, waiting and turned
        down, off the disk: they hold the text. What cannot be read in a damaged file goes
        too, and ``suggestions_lost`` is then True. Raises MemoryFileInUse when a file
        cannot be opened or written."""
        with self._wlock('a delete'):
            try:
                waiting, rejected = self._load_corrections(), self._load_dismissed()
                cf = self._corrections_file()
                damaged = not rejected and self._dismissed_file().is_file()
                lines = sum(bool(line.strip()) for line in cf.read_bytes().split(b"\n")) if cf.is_file() else 0
                left = [c for c in waiting if c.target_id not in gone]
                if len(left) != lines:
                    self._save_corrections(left)
                kept = {key: None for key in rejected if key[0] not in gone}
                if len(kept) != len(rejected) or damaged:
                    self._save_dismissed(kept)
            except OSError as e:
                raise MemoryFileInUse from e
            if len(waiting) != lines or damaged:
                self.suggestions_lost = True
                from localm.debuglog import logger as _dbg
                _dbg.warning("memory %s: a file of the suggested changes was damaged, what could "
                             "not be read in it was deleted", self._file)

    def propose_corrections(self, proposals: list[PendingCorrection], *,
                            refused: Optional[list] = None) -> int:
        """Append *proposals* to the pending-corrections sidecar, skipping any that
        duplicate an already-pending one OR one the user already REJECTED (same
        target/action/proposed text), so the same contradiction distilled run after
        run does not stack or re-nag. Newest are kept when the cap is exceeded.
        Returns the number newly recorded. Those that cannot be kept (their record is long,
        the sidecar cannot be read now, or they are over the cap) are added to *refused*, when given.

        Locked and re-read like the record methods so a proposal from a
        consolidation pass cannot clobber a concurrent accept/reject."""
        if not proposals:
            return 0
        with self._wlock('a correction proposal'):
            try:
                existing = self._load_corrections()
                dismissed = self._load_dismissed()
            except OSError as e:
                # A sidecar exists but could not be read (transient lock). Do NOT
                # proceed: _save_corrections below would rewrite the file with only
                # the freshly proposed entries and wipe the pending ones. Skip this
                # pass (nothing added, nothing lost), warn, and let the
                # consolidation caller keep going.
                from localm.debuglog import logger as _dbg
                _dbg.warning(
                    "memory corrections %s: sidecar unreadable, skipping this "
                    "propose pass to avoid wiping pending corrections: %s",
                    self._corrections_file(), e)
                if refused is not None:
                    refused += proposals
                return 0
            seen = {c.dedup_key() for c in existing}
            self._load()
            long = {r.id for r in self._long()}
            added = 0
            for p in proposals:
                key = p.dedup_key()
                if key in seen or key in dismissed:
                    continue                          # already pending or rejected
                if p.target_id in long:
                    if refused is not None:
                        refused.append(p)
                    continue
                existing.append(p)
                seen.add(key)
                added += 1
            if added:
                if refused is not None:
                    refused += existing[:-_CORRECTIONS_MAX]
                self._save_corrections(existing[-_CORRECTIONS_MAX:])
            return added

    def corrections(self) -> list[PendingCorrection]:
        """Pending corrections whose target record still exists and is short, each with what
        that record says now as ``target_text``. One whose target was deleted, or says the
        proposed text by now, is stale and dropped (and pruned from the sidecar) so the modal
        never shows an un-actionable suggestion. The sentence of one whose target became long
        or was evicted becomes a record of its own.

        This READS but may also prune, so it wants the write lock - yet it backs
        GET /api/memory and `localm memory corrections`, and a read must not start
        failing because someone else holds the namespace. So the lock is bounded
        and OPTIONAL: on contention the answer is still returned, just without the
        opportunistic cleanup (which the next caller redoes), and the skip is
        logged."""
        try:
            with self._wlock("a stale-correction prune",
                             timeout=_REINFORCE_LOCK_WAIT):
                return self._corrections_locked(prune=True)
        except CollectionLockedError as e:
            from localm.debuglog import logger as _dbg
            _dbg.debug("memory corrections: listing without the stale-prune, the "
                       "namespace is being written elsewhere (%s)", e)
            with _namespace_lock(self._ns_hash):
                return self._corrections_locked(prune=False)

    def _corrections_locked(self, *, prune: bool) -> list[PendingCorrection]:
        """corrections()'s body, with the namespace lock already held."""
        self._load()
        try:
            corrs = self._load_corrections()
        except OSError as e:
            # Unreadable sidecar: show nothing this call rather than crash, and do
            # NOT run the stale-prune save below over a phantom-empty list (which
            # would wipe the file). Warned, not silently reported as "none".
            from localm.debuglog import logger as _dbg
            _dbg.warning(
                "memory corrections %s: unreadable, showing none for now: %s",
                self._corrections_file(), e)
            return []
        records = {r.id: r for r in self._records}
        evicted = {e.get("id") for e in self._load_forgotten()} if any(c.target_id not in records for c in corrs) else set()
        live, apart, moved = [], [], False
        for c in corrs:
            target = records.get(c.target_id)
            if target is None or len(target.text) > SHORT_TEXT_LEN:
                if c.proposed_text and (target is not None or c.target_id in evicted):
                    apart.append(c)
            elif not (c.proposed_text and wordings.same_words(target.text, c.proposed_text)):
                if c.target_text and c.target_text != target.text:
                    c.target_text, moved = target.text, True
                live.append(c)
        if prune and (moved or len(live) != len(corrs)):
            if any([self._add_apart(c, time.time()) for c in apart]):
                self._save()
            self._save_corrections(live)
        return live

    def _add_apart(self, corr: PendingCorrection, now: float) -> bool:
        """Add the sentence of *corr* as a learned record of its own, without saving. False
        when one says it already."""
        if any(wordings.same_words(r.text, corr.proposed_text) for r in self._records if r.kind != "episodic"):
            return False
        self._records.append(MemoryRecord(text=corr.proposed_text, source="synth", created=now,
                                          importance=synth_importance(corr.confidence)))
        return True

    def _correction_texts(self, correction_id: str) -> list[str]:
        """The text accepting *correction_id* gives its record, as a list of one, or
        [] when there is none to embed."""
        with _namespace_lock(self._ns_hash):
            try:
                corrs = self._load_corrections()
            except OSError:
                return []
        return [c.proposed_text.strip() for c in corrs
                if c.id == correction_id and c.action != "delete" and c.proposed_text]

    def resolve_correction(self, correction_id: str, accept: bool, *,
                           embed_fn: Optional[EmbedFn] = None,
                           now: Optional[float] = None, base: Optional[str] = None) -> Optional[dict]:
        """Apply or dismiss a pending correction. Returns a small status dict, or
        None when *correction_id* is unknown (a 404 for the route).

        accept: archive the target record to ``.forgotten.jsonl`` (recoverable),
        then apply the proposed change (replace the text, re-embedding, or delete
        the record). reject: keep the record, bump its ``updated`` so its
        last-confirmed staleness resets, and remember the dismissed suggestion so
        consolidation does not re-propose it (see ``_load_dismissed``). In BOTH
        cases the pending entry is removed. Atomic. If the target vanished
        meanwhile, the entry is simply dropped (nothing to apply). Accepting a text
        over MAX_TEXT_LEN raises FactTooLong and changes nothing. *base* is what the record
        said when the suggestion was shown (default: when it was made or last listed); when it
        says something else now, accepting changes nothing and the status is "changed". Accepted
        for a record that is long or in the archive by now, the sentence becomes a record of its
        own ("added")."""
        if embed_fn is not None:
            embed_fn = self.embed_ahead(
                embed_fn, self._correction_texts(correction_id) if accept else [])
        with self._wlock('a correction'):
            self._load()
            try:
                corrs = self._load_corrections()
            except OSError as e:
                # Cannot read the sidecar (transient lock): abort rather than crash or
                # act on a phantom-empty list. Non-destructive - the pending entry,
                # the record, and the dismissals are all left intact, so the user can
                # retry once the lock clears. Warned, not a silent 404-or-wipe.
                from localm.debuglog import logger as _dbg
                _dbg.warning(
                    "memory corrections %s: unreadable, cannot resolve %s now: %s",
                    self._corrections_file(), correction_id, e)
                return None
            corr = next((c for c in corrs if c.id == correction_id), None)
            if corr is None:
                return None
            now = time.time() if now is None else now
            target = self.get(corr.target_id)
            outcome = "target_gone"
            shown = corr.target_text if base is None else base.strip()
            long = target is not None and len(target.text) > SHORT_TEXT_LEN
            if long:
                target = None                     # a suggestion never replaces or deletes a long one
                outcome = outcome if accept else "rejected"
            if target is None and accept and corr.proposed_text and (
                    long or any(e.get("id") == corr.target_id for e in self._load_forgotten())):
                self._add_apart(corr, now)
                self._save()
                outcome = "added"
            if target is not None and accept and shown and shown != target.text:
                return {"status": "changed", "id": correction_id,
                        "target_id": corr.target_id, "action": corr.action}
            if target is not None and accept:
                if corr.action != "delete":
                    check_length((corr.proposed_text or "").strip(), target.text)
                # Archive the pre-change record so an accepted supersession is
                # recoverable, never a silent hard delete. If the archive FAILS,
                # abort: do NOT destroy the trusted record and do NOT report
                # success - leave the record and the pending correction intact so
                # the user can retry.
                if not self._archive_forgotten([target]):
                    return {"status": "archive_failed", "id": correction_id,
                            "target_id": corr.target_id, "action": corr.action}
                if corr.action == "delete":
                    self._records = [r for r in self._records if r.id != target.id]
                    self._drop_vector(target.id)
                    outcome = "deleted"
                else:
                    target.text = (corr.proposed_text or "").strip()
                    target.updated = now
                    target.last_used = now
                    wordings.tidy(target)
                    # Re-embed so semantic recall tracks the new text; if no embedder
                    # is available, invalidate the stale vector (backfill re-embeds).
                    self._drop_vector(target.id)
                    self._put_vector(target, embed_fn)
                    outcome = "updated"
                self._save()
            elif target is not None and not accept:
                # Rejected: the user confirms the existing fact. Bump updated so the
                # staleness affordance resets, and REMEMBER this exact suggestion as
                # dismissed so consolidation does not re-propose it while the
                # contradicting session is still in the recent window - the propose
                # path never reads `updated`, so bumping it alone does nothing.
                target.updated = now
                self._save()
                try:
                    dismissed = self._load_dismissed()
                    dismissed[corr.dedup_key()] = None
                    self._save_dismissed(dismissed)
                except OSError as e:
                    # Dismissed file unreadable: do NOT rewrite it (that would wipe
                    # every prior dismissal). The record is still confirmed and the
                    # pending entry is still cleared below; the only cost is this one
                    # dismissal is not recorded, so consolidation MAY re-propose it
                    # later - a bounded re-nag, not data loss. Warned rather than
                    # saved over.
                    from localm.debuglog import logger as _dbg
                    _dbg.warning(
                        "memory corrections-dismissed %s: unreadable, not recording "
                        "this dismissal to avoid wiping prior ones: %s",
                        self._dismissed_file(), e)
                outcome = "rejected"
            self._save_corrections([c for c in corrs if c.id != correction_id])
            return {"status": outcome, "id": correction_id,
                    "target_id": corr.target_id, "action": corr.action}


def _give_way(waiting: Optional[Callable[[], bool]]) -> None:
    """Return when *waiting* says that nobody waits, after FILL_GIVES_WAY seconds at most."""
    until = time.monotonic() + FILL_GIVES_WAY
    while waiting is not None and waiting() and time.monotonic() < until:
        time.sleep(0.02)


def _text_fp(text: str) -> str:
    """A short fingerprint of a record's text, stored beside its vector, so a vector
    left over from an earlier text (a save cut between the two files) is dropped on
    load and re-embedded instead of being used for the new text."""
    return hashlib.sha1((text or "").encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _is_vector(value) -> bool:
    return isinstance(value, list) and bool(value) and set(map(type, value)) <= {int, float}


def _first_dim(vectors: dict) -> Optional[int]:
    for v in vectors.values():
        if v:
            return len(v)
    return None
