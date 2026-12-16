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
  the rest wait for a free slot, none is dropped;
- runs every lookup on its own: one that fails does not stop the others. A
  failed lookup (a search that failed, or a page read that raised) is run
  once more on its own; when that fails too its outcome names the lookup,
  both attempts and the reason. A policy refusal is never run again;
- numbers the sources of every search ``S<n>`` from *first_source* on, in
  the order the searches finish, so ids are unique over all results of the
  batch and of earlier batches that passed the next free number on;
- does not run a lookup that refers to the result of another lookup
  (``refers_to_other_result``): its outcome is ``deferred`` and says to ask
  for it in a later reply, once that result has been read;
- does not run a repeat of an earlier lookup of the same batch, or one whose
  key is in *seen* (``duplicate``), and runs at most *limit* lookups
  (``skipped`` for the rest, when *limit* is given);
- stops when *cancel* is set or *check* raises: lookups that have not started
  never start (``cancelled``), and the call returns without waiting for the
  ones still running, whose results are dropped.

Every request goes through ``localm.netpolicy`` (``retrieve`` and
``netpolicy.fetch_text``); requests to one search service share that
service's pacing in ``providers`` whichever batch or caller sends them.
Outcome text taken from the network (bundle fields, page text, error
messages quoting a response) is untrusted and NOT neutralised here.
"""

from __future__ import annotations

import concurrent.futures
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

# A placeholder that points at another lookup's result: a bracketed span
# ({...}, <...>, [...]) naming a result, an answer, a URL or link, an output,
# a source id (S3), or "previous"/"above"/"first"/"second"/"that". Bounded,
# linear-time pattern: the text is model output.
_REF_WORDS = (r"(?:results?|answers?|url|urls|link|links|output|previous|above"
              r"|first|second|third|that|S\d{1,4})")
_PLACEHOLDER_RE = re.compile(
    r"\{[^{}\n]{0,60}?\b" + _REF_WORDS + r"\b[^{}\n]{0,60}\}"
    r"|<[^<>\n]{0,60}?\b" + _REF_WORDS + r"\b[^<>\n]{0,60}>"
    r"|\[[^\[\]\n]{0,60}?\b" + _REF_WORDS + r"\b[^\[\]\n]{0,60}\]"
    r"|\$\{?[A-Za-z_]\w{0,40}",
    re.IGNORECASE)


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
    """The placeholder in *lookup*'s target that points at another lookup's
    result (``{url from S1}``, ``<first result>``, ``[the answer above]``,
    ``${url}``), or None when it has none."""
    m = _PLACEHOLDER_RE.search(lookup.target)
    return m.group(0) if m else None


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


def _run_one(lookup: Lookup, retrieve_fn, fetch_fn) -> LookupOutcome:
    """Run *lookup*, and once more on its own when the first run failed for
    any reason but a policy refusal."""
    started = time.time()
    out = _attempt(lookup, retrieve_fn, fetch_fn)
    out.attempts = 1
    if out.status == FAILED and not out.refused:
        logger.debug("web lookup: %s failed once, running it again",
                     lookup.name)
        first_error = out.error
        out = _attempt(lookup, retrieve_fn, fetch_fn)
        out.attempts = 2
        out.first_error = first_error
        if out.status == FAILED and not out.refused:
            out.error = (f"failed twice; first attempt: {first_error}; "
                         f"second attempt: {out.error}")
    out.started_at = started
    out.finished_at = time.time()
    return out


def _default_retrieve(query: str) -> EvidenceBundle:
    from localm import web_retrieval
    return web_retrieval.retrieve(query)


def _default_fetch(url: str) -> tuple[str, str]:
    return netpolicy.fetch_text(url)


def run_lookups(
    lookups: list[Lookup],
    *,
    first_source: int = 1,
    max_parallel: int = MAX_PARALLEL,
    seen: Optional[set] = None,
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
    of every lookup this batch starts is added to it. *on_start* is called
    with the index of a lookup as it starts, *on_done* with the index and
    outcome of every lookup as it ends (also for one that did not run), both
    from the calling thread. *retrieve_fn* defaults to ``retrieve``,
    *fetch_fn* to ``netpolicy.fetch_text``. *check* is called while lookups
    run; an exception from it cancels the batch and is raised."""
    retrieve_fn = retrieve_fn or _default_retrieve
    fetch_fn = fetch_fn or _default_fetch
    seen = seen if seen is not None else set()
    cancel = cancel or threading.Event()
    next_id = max(1, int(first_source))
    outcomes: list[Optional[LookupOutcome]] = [None] * len(lookups)

    def finish(i: int, out: LookupOutcome) -> None:
        outcomes[i] = out
        if on_done is not None:
            on_done(i, out)

    to_run: list[int] = []
    batch_keys: set = set()
    for i, lookup in enumerate(lookups):
        placeholder = refers_to_other_result(lookup)
        if placeholder is not None:
            finish(i, LookupOutcome(
                lookup, status=DEFERRED,
                error=(f"it refers to the result of another lookup "
                       f"({placeholder}), so it cannot run at the same time")))
            continue
        if lookup.key in seen or lookup.key in batch_keys:
            finish(i, LookupOutcome(lookup, status=DUPLICATE,
                                    error="the same lookup already ran"))
            continue
        if limit is not None and len(to_run) >= limit:
            finish(i, LookupOutcome(
                lookup, status=SKIPPED,
                error=f"the limit of {limit} web lookups was reached"))
            continue
        batch_keys.add(lookup.key)
        to_run.append(i)

    if not to_run:
        return [o for o in outcomes if o is not None], next_id

    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(int(max_parallel), len(to_run))),
        thread_name_prefix="web-lookup")
    pending: dict = {}
    queue = list(to_run)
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
                if on_start is not None:
                    on_start(i, lookups[i])
                pending[pool.submit(_run_one, lookups[i], retrieve_fn,
                                    fetch_fn)] = i
            done, _ = concurrent.futures.wait(
                pending, timeout=_POLL_S,
                return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                i = pending.pop(fut)
                out = fut.result()
                if out.bundle is not None and out.status == DONE:
                    next_id = out.bundle.renumber(next_id)
                finish(i, out)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        for i, out in enumerate(outcomes):
            if out is None and i in to_run:
                finish(i, LookupOutcome(lookups[i], status=CANCELLED,
                                        error="stopped before it finished"))
    return [o for o in outcomes if o is not None], next_id
