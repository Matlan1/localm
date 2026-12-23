# SPDX-License-Identifier: AGPL-3.0-or-later
"""Several web lookups from one model reply, run at the same time.

A model asks for lookups with ``web_search`` (``query``: one question, or
``queries``: a list) and ``fetch_url`` (``url``, or ``urls``: a list), and a
model that can write several tool calls in one reply may do that too.
``expand_calls`` turns the calls of one reply into ``Lookup`` items in call
order; ``run_lookups`` runs them and returns one ``LookupOutcome`` per item,
in the same order.

``run_lookups``:

- runs at most ``max_parallel`` lookups at once (default ``MAX_PARALLEL``);
  the rest wait for a free slot, none is dropped. All batches of the process
  run on one pool of ``LOOKUP_WORKERS`` threads; a lookup waiting for a free
  thread has not started;
- runs every lookup on its own: one that fails does not stop the others. A
  failed lookup (a search that failed, or a page read that raised) is run
  once more on its own (not after *cancel* is set); when that fails too its outcome names the lookup,
  both attempts and the reason. A policy refusal is never run again, nor is a
  search that went through the search services (its bundle has a ``notice``);
- numbers the sources of every search ``S<n>`` from *first_source* on, in
  the order the searches finish, so ids are unique over all results of the
  batch and of earlier batches that passed the next free number on;
- does not run a lookup that refers to the result of another lookup
  (``refers_to_other_result``) while other lookups of the batch run: its
  outcome is ``deferred`` and says to ask for it in a later reply, once that
  result has been read. It runs when it is asked again;
- does not run a repeat of an earlier lookup of the same batch, or one whose
  key is in *seen* (``duplicate``), and runs at most *limit* lookups
  (``skipped`` for the rest, when *limit* is given) and never one after the
  first ``MAX_LOOKUPS``;
- stops when *cancel* is set or *check* raises: lookups that have not started
  never start (``cancelled``), and the call returns without waiting for the
  ones still running: they send nothing more (``netpolicy.RequestCancelled``)
  and their results are dropped.

Every request goes through ``localm.netpolicy`` (``retrieve`` and
``netpolicy.fetch_text``); requests to one search service share that
service's pacing in ``providers`` whichever batch or caller sends them.
Outcome text taken from the network (bundle fields, page text, error
messages quoting a response) is untrusted and NOT neutralised here.
"""

from __future__ import annotations

import concurrent.futures
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from localm import netpolicy
from localm.debuglog import logger

from .contracts import SEARCH_FAILED, EvidenceBundle
from .errors import describe_failure
from .providers import is_policy_refusal

#: Lookups one batch runs at the same time.
MAX_PARALLEL = 4
#: Lookups all batches of the process run at the same time.
LOOKUP_WORKERS = 16
#: Lookups of one reply that run; the ones after them are named as not run.
MAX_LOOKUPS = 100
#: Characters the question or URL of one lookup may have.
MAX_TARGET_CHARS = 4000
#: Characters of page text a ``fetch_url`` lookup returns.
FETCH_MAX_CHARS = 6000
#: Seconds between two checks of *cancel* / *check* while lookups run.
_POLL_S = 0.1

SEARCH = "web_search"
FETCH = "fetch_url"
WEB_TOOLS = frozenset({SEARCH, FETCH})

DONE = "done"
FAILED = "failed"
DEFERRED = "deferred"
DUPLICATE = "duplicate"
SKIPPED = "skipped"
CANCELLED = "cancelled"

# A bracketed span: {...}, ${...}, <...> or [...]. Bounded, linear-time
# patterns: the text is model output.
_BRACKETED_RE = re.compile(
    r"\$?\{\{?([^{}\n]{0,80})\}?\}"
    r"|<([^<>\n]{0,80})>"
    r"|\[([^\[\]\n]{0,80})\]")
# What another lookup gives.
_RESULT_RE = re.compile(r"\b(?:results?|answers?|urls?|links?|output)\b",
                        re.IGNORECASE)
# A source id of an earlier result.
_SOURCE_ID_RE = re.compile(r"\bS\d{1,4}\b", re.IGNORECASE)
# "from S1", "from the first search", "of the previous lookup".
_FROM_LOOKUP_RE = re.compile(
    r"\bfrom\b.{0,30}\b(?:S\d{1,4}|search|lookup|query|step|results?)\b"
    r"|\b(?:first|second|third|previous|prior|above)\s+"
    r"(?:search|lookup|query|result)\b", re.IGNORECASE)
# Which lookup it comes from.
_WHICH_RE = re.compile(
    r"\b(?:from|of|first|second|third|previous|prior|above|last|that|search"
    r"|lookup|step)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Lookup:
    """One search (``name`` ``web_search``, ``target`` the question) or page
    read (``fetch_url``, ``target`` the URL)."""

    name: str
    target: str

    @property
    def key(self) -> str:
        """The dedupe key: tool name plus target, trimmed, lower-cased and
        with runs of whitespace collapsed."""
        return f"{self.name}:{' '.join(self.target.split()).lower()}"


@dataclass
class LookupOutcome:
    """What happened to one ``Lookup``.

    ``status`` is ``done``, ``failed``, ``deferred``, ``duplicate``,
    ``skipped`` or ``cancelled``. A finished search carries ``bundle`` (its
    sources already renumbered); a finished page read ``final_url``, ``text``
    (at most ``FETCH_MAX_CHARS``) and ``truncated``. ``error`` says why a
    lookup failed or did not run; ``attempts`` counts the runs (0 when it
    did not run) and ``first_error`` the reason of a first attempt that
    failed when the second one finished."""

    lookup: Lookup
    status: str = CANCELLED
    bundle: Optional[EvidenceBundle] = None
    final_url: str = ""
    text: str = ""
    truncated: bool = False
    error: str = ""
    attempts: int = 0
    first_error: str = ""
    refused: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0
    extra: dict = field(default_factory=dict)


def _strings(value) -> list[str]:
    """*value* as a list of non-empty stripped strings: a string is one, a
    list keeps its string items, anything else gives none."""
    items = value if isinstance(value, (list, tuple)) else [value]
    return [s.strip() for s in items if isinstance(s, str) and s.strip()]


def expand_calls(calls: list) -> list[Lookup]:
    """The lookups *calls* (``{"name", "args"}`` dicts in reply order) ask
    for, in order: a ``web_search`` gives one per question in ``queries``
    and ``query`` (each a string or a list of strings), a ``fetch_url`` one
    per URL in ``urls`` and ``url``. A call naming another tool, and a
    question or URL that is empty, gives none."""
    out: list[Lookup] = []
    for call in calls or ():
        if not isinstance(call, dict):
            continue
        name = call.get("name")
        raw = call.get("args")
        args: dict = raw if isinstance(raw, dict) else {}
        if name == SEARCH:
            keys = ("queries", "query")
        elif name == FETCH:
            keys = ("urls", "url")
        else:
            continue
        for key in keys:
            for target in _strings(args.get(key)):
                out.append(Lookup(name=name, target=target))
    return out


def refers_to_other_result(lookup: Lookup) -> Optional[str]:
    """The placeholder in *lookup*'s target that stands for another lookup's
    result, or None when it has none.

    A placeholder is a bracketed span that names a result, answer, URL, link
    or output and also which one (``{url from S1}``, ``[the answer above]``),
    or is the whole target (``${url}``, ``<first result>``), or sits in
    braces or angle brackets in the URL of a page read (``https://{url}``). A
    source id (``[S1]``) counts as such a name when it is the whole target or
    part of such a URL. A bracketed span that says which lookup it comes from
    (``{city from S1}``, ``<name from the previous lookup>``) is a
    placeholder whatever it names. A ``$name`` without braces, a bracketed
    ordinary word and a square-bracketed URL parameter (``?filter[url]=a``)
    are not placeholders."""
    target = lookup.target.strip()
    for m in _BRACKETED_RE.finditer(target):
        inner = next((g for g in m.groups() if g is not None), "")
        words = re.sub(r"[_.\-]+", " ", inner)
        alone = m.group(0) == target or (
            lookup.name == FETCH and not m.group(0).startswith("["))
        if _FROM_LOOKUP_RE.search(words):
            return m.group(0)
        named = _RESULT_RE.search(words) or (alone and _SOURCE_ID_RE.search(words))
        if named and (alone or _WHICH_RE.search(words)):
            return m.group(0)
    return None


def adds_new(outcome: LookupOutcome, seen: set) -> bool:
    """True when the finished *outcome* gave something not seen yet: a search
    source URL not returned before, or the text of a page not read before.
    Records what it saw in *seen*. A lookup that did not finish and an empty
    result give nothing new."""
    if outcome.status != DONE:
        return False
    fresh = False
    if outcome.lookup.name == SEARCH:
        for source in (outcome.bundle.sources if outcome.bundle else []):
            url = (source.final_url or source.url or "").strip().lower()
            if url and "src:" + url not in seen:
                seen.add("src:" + url)
                fresh = True
    elif outcome.text.strip():
        url = (outcome.final_url or outcome.lookup.target).strip().lower()
        if "page:" + url not in seen:
            seen.add("page:" + url)
            fresh = True
    return fresh


def _search(lookup: Lookup, retrieve_fn) -> LookupOutcome:
    out = LookupOutcome(lookup)
    bundle = retrieve_fn(lookup.target)
    out.bundle = bundle
    if bundle.search_status == SEARCH_FAILED:
        out.status = FAILED
        out.error = bundle.search_error or "the search failed"
    else:
        out.status = DONE
    return out


def _fetch(lookup: Lookup, fetch_fn) -> LookupOutcome:
    out = LookupOutcome(lookup)
    final_url, text = fetch_fn(lookup.target)
    out.status = DONE
    out.final_url = final_url
    out.text = text[:FETCH_MAX_CHARS]
    out.truncated = len(text) > FETCH_MAX_CHARS
    return out


def _attempt(lookup: Lookup, retrieve_fn, fetch_fn) -> LookupOutcome:
    """Run *lookup* once. Never raises: a refusal or an exception becomes a
    ``failed`` outcome (``refused`` set for a policy refusal)."""
    try:
        if lookup.name == SEARCH:
            return _search(lookup, retrieve_fn)
        return _fetch(lookup, fetch_fn)
    except netpolicy.NetworkPolicyError as exc:
        out = LookupOutcome(lookup, status=FAILED)
        if is_policy_refusal(exc):
            out.refused = True
            out.error = f"refused by policy: {exc}"
        else:
            out.error = describe_failure(exc, lookup.target)
        return out
    except Exception as exc:
        logger.debug("web lookup failed (%s)", type(exc).__name__)
        return LookupOutcome(lookup, status=FAILED,
                             error=describe_failure(exc, lookup.target))


def _run_one(lookup: Lookup, retrieve_fn, fetch_fn,
             cancel: threading.Event) -> LookupOutcome:
    """Run *lookup*, and once more on its own when the first run failed,
    *cancel* is not set, and it was neither refused by the policy nor a search
    that went through the search services."""
    started = time.time()
    try:
        out = _attempt(lookup, retrieve_fn, fetch_fn)
        out.attempts = 1
        asked_services = out.bundle is not None and out.bundle.notice is not None
        if out.status == FAILED and not out.refused and not asked_services \
                and not cancel.is_set():
            logger.debug("web lookup: %s failed once, running it again",
                         lookup.name)
            first_error = out.error
            out = _attempt(lookup, retrieve_fn, fetch_fn)
            out.attempts = 2
            out.first_error = first_error
            if out.status == FAILED and not out.refused:
                out.error = (f"failed twice; first attempt: {first_error}; "
                             f"second attempt: {out.error}")
    except netpolicy.RequestCancelled:
        out = LookupOutcome(lookup, status=CANCELLED, attempts=1,
                            error="stopped before it finished")
    out.started_at = started
    out.finished_at = time.time()
    return out


_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
_pool_lock = threading.Lock()


def _lookup_pool() -> concurrent.futures.ThreadPoolExecutor:
    """The pool every batch runs its lookups on, created on first use.
    Nothing running on it may submit to it."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=LOOKUP_WORKERS, thread_name_prefix="web-lookup")
        return _pool


def _forget_pool_in_child() -> None:
    """In a child created by ``os.fork()``: drop the inherited pool and lock."""
    global _pool, _pool_lock
    _pool = None
    _pool_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pool_in_child)


def _default_retrieve(query: str, cancelled) -> EvidenceBundle:
    from localm import web_retrieval
    return web_retrieval.retrieve(query, cancelled=cancelled)


def _default_fetch(url: str, cancelled) -> tuple[str, str]:
    return netpolicy.fetch_text(url, cancelled=cancelled)


def run_lookups(
    lookups: list[Lookup],
    *,
    first_source: int = 1,
    max_parallel: int = MAX_PARALLEL,
    seen: Optional[set] = None,
    put_off: Optional[set] = None,
    limit: Optional[int] = None,
    cancel: Optional[threading.Event] = None,
    check: Optional[Callable[[], None]] = None,
    on_start: Optional[Callable[[int, Lookup], None]] = None,
    on_done: Optional[Callable[[int, LookupOutcome], None]] = None,
    retrieve_fn: Optional[Callable[[str], EvidenceBundle]] = None,
    fetch_fn: Optional[Callable[[str], tuple[str, str]]] = None,
) -> tuple[list[LookupOutcome], int]:
    """Run *lookups* (see the module docstring). Returns the outcomes in
    *lookups* order and the next free source number.

    *seen* holds the keys of lookups already run before this batch; the key
    of every lookup this batch hands to the pool is added to it. *put_off* holds the keys
    of lookups an earlier batch deferred; such a lookup runs when asked again,
    and the key of every lookup this batch defers is added to it. A lookup
    whose target is longer than ``MAX_TARGET_CHARS`` fails without running.
    *on_start* is called
    with the index of a lookup once a thread runs it, *on_done* with the index and
    outcome of every lookup as it ends (also for one that did not run), both
    from the calling thread. *retrieve_fn* defaults to ``retrieve``,
    *fetch_fn* to ``netpolicy.fetch_text``. *check* is called while lookups
    run; an exception from it cancels the batch and is raised."""
    seen = seen if seen is not None else set()
    put_off = put_off if put_off is not None else set()
    cancel = cancel or threading.Event()
    stopped = cancel.is_set
    retrieve_fn = retrieve_fn or (lambda q: _default_retrieve(q, stopped))
    fetch_fn = fetch_fn or (lambda u: _default_fetch(u, stopped))
    next_id = max(1, int(first_source))
    outcomes: list[Optional[LookupOutcome]] = [None] * len(lookups)

    def finish(i: int, out: LookupOutcome) -> None:
        outcomes[i] = out
        if on_done is not None:
            on_done(i, out)

    to_run: list[int] = []
    batch_keys: set = set()

    def admit(i: int) -> None:
        lookup = lookups[i]
        if lookup.key in seen or lookup.key in batch_keys:
            finish(i, LookupOutcome(lookup, status=DUPLICATE,
                                    error="the same lookup already ran"))
        elif limit is not None and len(to_run) >= limit:
            finish(i, LookupOutcome(
                lookup, status=SKIPPED,
                error=f"the limit of {limit} web lookups was reached"))
        else:
            batch_keys.add(lookup.key)
            to_run.append(i)

    held: list = []
    for i, lookup in enumerate(lookups):
        if i >= MAX_LOOKUPS:
            finish(i, LookupOutcome(
                lookup, status=SKIPPED, extra={"reply_cap": True},
                error=(f"only the first {MAX_LOOKUPS} lookups of one reply "
                       "run")))
            continue
        if len(lookup.target) > MAX_TARGET_CHARS:
            finish(i, LookupOutcome(
                lookup, status=FAILED,
                error=("its question or URL is longer than "
                       f"{MAX_TARGET_CHARS} characters")))
            continue
        placeholder = (None if lookup.key in put_off
                       else refers_to_other_result(lookup))
        if placeholder is None:
            admit(i)
        else:
            held.append((i, placeholder))
    # A lookup is held back only when another one of the batch runs.
    others_run = bool(to_run)
    for i, placeholder in held:
        if not others_run:
            admit(i)
            continue
        put_off.add(lookups[i].key)
        finish(i, LookupOutcome(
            lookups[i], status=DEFERRED,
            error=(f"it refers to the result of another lookup "
                   f"({placeholder}), so it cannot run at the same time")))

    if not to_run:
        return [o for o in outcomes if o is not None], next_id

    pool = _lookup_pool()
    pending: dict = {}
    unannounced: set = set()
    queue = list(to_run)

    def announce(fut) -> None:
        unannounced.discard(fut)
        if on_start is not None:
            on_start(pending[fut], lookups[pending[fut]])

    try:
        while queue or pending:
            if check is not None:
                try:
                    check()
                except BaseException:
                    cancel.set()
                    raise
            if cancel.is_set():
                break
            while queue and len(pending) < max(1, int(max_parallel)):
                i = queue.pop(0)
                seen.add(lookups[i].key)
                fut = pool.submit(_run_one, lookups[i], retrieve_fn,
                                  fetch_fn, cancel)
                pending[fut] = i
                unannounced.add(fut)
            concurrent.futures.wait(
                pending, timeout=_POLL_S,
                return_when=concurrent.futures.FIRST_COMPLETED)
            # Read before the finished ones, so a lookup that ran on the thread
            # another one freed is announced after that one ends.
            running = [fut for fut in unannounced if fut.running()]
            for fut in [f for f in pending if f.done()]:
                if fut in unannounced:
                    announce(fut)
                i = pending.pop(fut)
                out = fut.result()
                if out.bundle is not None and out.status == DONE:
                    next_id = out.bundle.renumber(next_id)
                finish(i, out)
            for fut in sorted((f for f in running if f in unannounced),
                              key=pending.__getitem__):
                announce(fut)
    finally:
        if pending:
            cancel.set()
        for fut in pending:
            fut.cancel()
        for i, out in enumerate(outcomes):
            if out is None and i in to_run:
                finish(i, LookupOutcome(lookups[i], status=CANCELLED,
                                        error="stopped before it finished"))
    return [o for o in outcomes if o is not None], next_id
