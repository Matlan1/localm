# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search providers: the search services a person switched on, and a SearXNG
instance.

``ServiceSearchProvider`` (no ``net_search_url`` configured) asks the services
named in ``web_search_services``, one at a time and in that order, then
Wikipedia when it is on the list; without a choice it asks Wikipedia only. How
one service is asked is ``localm.web_retrieval.services``. The rules:

- Each service is asked at most once per search and gets ``SERVICE_TIMEOUT``
  seconds for its whole exchange. A failure (``services.REASONS``) goes on to
  the next one. A service that found nothing is followed by one more service
  at most.
- Two searches at one service start at least its ``gap`` apart, from every
  caller and thread of this process. A service that failed rests ``REST_FIRST``
  seconds, twice as long after every further failure, up to ``REST_LONGEST``;
  an answer sets that back. A time named in a Retry-After counts instead. A
  key that was refused or is used up rests ``REST_LONGEST`` seconds or until
  the key changes. A site refused by the network policy, a missing key and an
  address no connection could be opened to cause no rest.
- A service that rests or was asked too recently is passed over while another
  one is free. When none is, the search waits for the first one to be free.
  Asking and waiting end ``_SERVICES_BUDGET`` seconds after the search
  started; the rest of ``_SEARCH_BUDGET`` is for Wikipedia.
- ``notice`` says who answered and which services got the search words.
- When the network policy refused every service and Wikipedia, the first
  ``NetworkPolicyError`` is raised; with network access off, at once.

``SearXNGProvider`` (``net_search_url`` configured) queries only that
instance: the configured URL is normalised (query, fragment and a trailing
``/search`` removed) and an instance that refuses the JSON format (HTTP 403)
is read through its HTML results page instead. A page with no results counts
as an answer only when it carries the instance's own no-results message. No
results while the instance reports search engines that failed
(``unresponsive_engines`` in its JSON, ``response-error`` rows on its HTML
page) is a failure, not an empty answer. It never falls back to another search
service. Every request is policy-checked by ``netpolicy.check_url`` and sent
through ``netpolicy.pinned_request`` with ``allow_redirects=False`` and
``max_bytes=_MAX_RESPONSE_BYTES``; any 3xx is refused
(``RedirectRefusedError``). A request that fails with a transient transport
error (``errors.is_transient``) is sent again on a fresh pinned connection, at
most ``_SEARCH_ATTEMPTS`` times in all and at most twice when the failure is a
timeout, with ``_RETRY_BACKOFF`` seconds between attempts. Requests to it are
spaced at least ``_MIN_INTERVAL`` seconds apart, and a rate-limit answer holds
the next one back for ``_RATE_LIMIT_WAIT`` seconds. No retry starts with less
than ``_MIN_TIME_FOR_ROUTE`` of the ``_SEARCH_BUDGET`` seconds left.
"""

from __future__ import annotations

import contextlib
import contextvars
import html.parser
import logging
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

from localm import netpolicy

from . import services
from .contracts import (
    SearchProvider,
    SearchProviderError,
    SearchResult,
)
from .errors import failure_kind, is_transient
from .notice import SearchNotice

logger = logging.getLogger(__name__)

_MAX_RESULTS = 10
_TITLE_CAP = 300
_SNIPPET_CAP = 500

_SEARCH_ATTEMPTS = 3
_TIMEOUT_ATTEMPTS = 2
_RETRY_BACKOFF = (1.0, 2.0)
_SEARCH_TIMEOUT = 10
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_SEARCH_BUDGET = 30.0
_MIN_TIME_FOR_ROUTE = 2.0
_MIN_INTERVAL = 1.0
_RATE_LIMIT_WAIT = 3.0
_SEARXNG_NO_RESULTS_RE = re.compile(
    r"""class\s*=\s*["'][^"']*\bdialog-error-block\b""", re.IGNORECASE)
_SEARXNG_ENGINE_ERROR_RE = re.compile(
    r"""class\s*=\s*["'][^"']*\bresponse-error\b""", re.IGNORECASE)
_ENGINES_NAMED = 5
_BROWSER_ACCEPT = ("text/html,application/xhtml+xml,application/xml;q=0.9,"
                   "*/*;q=0.8")

NO_RESULTS_MESSAGE = "The search returned no results."

#: Seconds one service gets for its whole exchange.
SERVICE_TIMEOUT = 6.0
#: Seconds after the start of a search at which asking services ends.
_SERVICES_BUDGET = 24.0
#: The least time left in which a service is still asked.
_MIN_TIME_FOR_SERVICE = 1.0
REST_FIRST = 5.0
REST_LONGEST = 3600.0

_pace_lock = threading.Lock()
_last_request: dict[str, float] = {}
# The time before which no request is sent to an address, after a rate limit.
_hold_until: dict[str, float] = {}
_sleep = time.sleep
_clock = time.monotonic
_observer: contextvars.ContextVar[Optional[Callable[[str], None]]] = \
    contextvars.ContextVar("search_request_observer", default=None)


@contextlib.contextmanager
def observe_requests(callback: Optional[Callable[[str], None]]
                     ) -> Iterator[None]:
    """While active (in this context), call *callback* with the URL of every
    search request just before it is sent, after its policy check."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def _notify(url: str) -> None:
    callback = _observer.get()
    if callback is not None:
        callback(url)


class RedirectRefusedError(netpolicy.NetworkPolicyError):
    """A search service answered with a redirect, which is refused."""


class UnreadableResultsError(SearchProviderError):
    """A search service answered with a page that has no results localm can
    read and no no-results message."""


def _checked_results(items: list[dict], text: str, max_results: int,
                     provider: str, label: str,
                     no_results: re.Pattern) -> list[SearchResult]:
    """The results parsed from *text* (see ``_results``); an empty list only
    when *no_results* matches *text*, otherwise ``UnreadableResultsError``."""
    out = _results(items, max_results, provider)
    if not out and not no_results.search(text):
        raise UnreadableResultsError(
            f"{label} answered with a page localm could not read results "
            "from.")
    return out


def _address(url: str) -> str:
    return urllib.parse.urlsplit(url).netloc.lower()


def _pace(service: str, address: str, cancelled=None) -> None:
    """Sleep out the hold-off of *address*, then until at least
    ``_MIN_INTERVAL`` seconds have passed since the previous request to
    *service* from this process. The lock is not held while sleeping, so a
    request to another service is not held up. With *cancelled*, raises
    ``netpolicy.RequestCancelled`` instead of sleeping on."""
    netpolicy.check_cancelled(cancelled)
    held = _hold_until.get(address, 0.0) - _clock()
    if held > 0:
        netpolicy.sleep_unless_cancelled(held, cancelled, _sleep)
    with _pace_lock:
        now = _clock()
        previous = _last_request.get(service, 0.0)
        start = max(now, previous + _MIN_INTERVAL)
        _last_request[service] = start
    if start > now:
        try:
            netpolicy.sleep_unless_cancelled(start - now, cancelled, _sleep)
        except netpolicy.RequestCancelled:
            with _pace_lock:
                if _last_request.get(service) == start:
                    _last_request[service] = previous
            raise


def _hold_off(address: str, seconds: float) -> None:
    """Make the next request to *address* from this process, whoever sends
    it, wait until *seconds* from now (see ``_pace``)."""
    with _pace_lock:
        _hold_until[address] = max(_hold_until.get(address, 0.0),
                                   _clock() + seconds)


def _with_retries(send: Callable[[], object], *,
                  finish_by: Optional[float] = None,
                  attempts: int = _SEARCH_ATTEMPTS, cancelled=None):
    """Call *send* until it returns, retrying a transient failure (see the
    module docstring) at most *attempts* times in all. With *finish_by* (a
    ``_clock()`` value), no retry starts when less than
    ``_MIN_TIME_FOR_ROUTE`` seconds would be left after its backoff. The last
    failure is raised unchanged."""
    attempt = 0
    while True:
        netpolicy.check_cancelled(cancelled)
        attempt += 1
        try:
            return send()
        except netpolicy.NetworkPolicyError:
            raise
        except Exception as exc:
            limit = (min(_TIMEOUT_ATTEMPTS, attempts)
                     if failure_kind(exc) in ("connect-timeout", "read-timeout")
                     else attempts)
            backoff = _RETRY_BACKOFF[min(attempt, len(_RETRY_BACKOFF)) - 1]
            if not is_transient(exc) or attempt >= limit or (
                    finish_by is not None
                    and finish_by - _clock() - backoff < _MIN_TIME_FOR_ROUTE):
                raise
            netpolicy.sleep_unless_cancelled(backoff, cancelled, _sleep)


def _refuse_redirect(resp, backend: str) -> None:
    """Raise ``RedirectRefusedError`` when *resp* is a 3xx. Search requests are
    sent with ``allow_redirects=False`` and their redirect target is never
    policy-checked, so a redirect is refused rather than followed."""
    if getattr(resp, "is_redirect", False) or \
            getattr(resp, "is_permanent_redirect", False):
        raise RedirectRefusedError(
            f"{backend} tried to redirect (to "
            f"{resp.headers.get('Location', '?')!r}); refusing - a search "
            "backend's redirect target is not policy-checked.")


def _classes(attrs) -> set:
    return set((dict(attrs).get("class") or "").split())


def _is_result_url(url: str) -> bool:
    """True for an http(s) URL with a host."""
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


class _SearXNGHTMLParser(html.parser.HTMLParser):
    """Parse a SearXNG HTML result page: each ``article.result`` holds an
    ``h3 > a[href]`` (URL and title) and a ``p.content`` (snippet)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[dict] = []
        self._in_h3 = False
        self._in_title = False
        self._in_content = False

    def handle_starttag(self, tag, attrs):
        classes = _classes(attrs)
        if tag == "article" and "result" in classes:
            self.results.append({"title": "", "url": "", "snippet": ""})
        elif not self.results:
            return
        elif tag == "h3":
            self._in_h3 = True
        elif tag == "a" and self._in_h3 and not self.results[-1]["url"]:
            self.results[-1]["url"] = dict(attrs).get("href", "")
            self._in_title = True
        elif tag == "p" and "content" in classes \
                and "empty_element" not in classes:
            self._in_content = True

    def handle_endtag(self, tag):
        if tag == "a":
            self._in_title = False
        elif tag == "h3":
            self._in_h3 = False
        elif tag == "p":
            self._in_content = False

    def handle_data(self, data):
        if self._in_title:
            self.results[-1]["title"] += data
        elif self._in_content:
            self.results[-1]["snippet"] += data


def _results(items: list[dict], max_results: int,
             provider: str) -> list[SearchResult]:
    """At most *max_results* ``SearchResult`` from parsed *items*, skipping
    URLs that ``_is_result_url`` rejects."""
    out: list[SearchResult] = []
    for item in items:
        url = str(item.get("url") or "").strip()
        if not _is_result_url(url):
            continue
        out.append(SearchResult(
            title=" ".join(str(item.get("title") or "").split())[:_TITLE_CAP],
            url=url,
            snippet=" ".join(str(item.get("snippet") or "").split())[:_SNIPPET_CAP],
            rank=len(out) + 1,
            provider=provider,
        ))
        if len(out) >= max_results:
            break
    return out


def _parse(parser: html.parser.HTMLParser, text: str) -> list[dict]:
    try:
        parser.feed(text)
    except Exception:
        # Malformed results HTML: keep whatever was parsed so far.
        pass
    return parser.results


def is_policy_refusal(exc: BaseException) -> bool:
    """True for a refusal by the network policy; a host name that did not
    resolve (``UnresolvableHost``) is a failure to connect, not a refusal."""
    return (isinstance(exc, netpolicy.NetworkPolicyError)
            and not isinstance(exc, netpolicy.UnresolvableHost))


@dataclass
class _Turn:
    """When a service may be asked next: ``free_at`` after the last search at
    it, ``rests_until`` after its ``failures`` in a row, with the ``reason`` of
    the last one, when that was (``failed_at``) and the key (fingerprint) in use
    when it failed."""

    free_at: float = 0.0
    rests_until: float = 0.0
    failed_at: float = float("-inf")
    failures: int = 0
    reason: str = ""
    key: str = ""


_turns: dict[str, _Turn] = {}
_turns_lock = threading.Lock()
#: Failures after which a service does not rest.
_NO_REST = frozenset({services.DENIED, services.NO_KEY, services.UNREACHABLE,
                      services.NO_PAGE})


def _next_free(turn: _Turn, key: str) -> float:
    """The ``_clock()`` value from which the service of *turn* may be asked
    with *key*. Caller holds ``_turns_lock``."""
    return max(turn.free_at, turn.rests_until if turn.key == key else 0.0)


def _rest(service_id: str, key: str, asked_at: float,
          failure: services.ServiceFailure) -> None:
    """Record *failure* of a search that began at *asked_at*. While a rest that
    began later runs, only a longer time that the service named itself, or that
    a refused key costs, counts."""
    named = (REST_LONGEST if failure.reason in (services.BAD_KEY, services.USED_UP)
             else failure.retry_after)
    with _turns_lock:
        turn = _turns.setdefault(service_id, _Turn())
        if turn.key != key:
            turn.key, turn.failures, turn.rests_until = key, 0, 0.0
        now = _clock()
        if turn.rests_until > asked_at:
            if named is None or now + named <= turn.rests_until:
                return
        else:
            turn.failures += 1
        turn.reason = failure.reason
        turn.failed_at = now
        turn.rests_until = now + (named if named is not None else min(
            REST_LONGEST, REST_FIRST * 2.0 ** min(turn.failures - 1, 20)))


def _key_problem(service_id: str, key: str) -> str:
    """``BAD_KEY`` or ``USED_UP`` while the service rests because of *key*,
    else ""."""
    with _turns_lock:
        turn = _turns.get(service_id)
        if turn is None or turn.key != key or turn.rests_until <= _clock():
            return ""
        return (turn.reason if turn.reason in (services.BAD_KEY, services.USED_UP)
                else "")


def _answered(service_id: str, key: str, asked_at: float) -> None:
    """Record the answer to a search that began at *asked_at*. It ends the rest
    of an earlier failure, not that of one recorded since."""
    with _turns_lock:
        turn = _turns.setdefault(service_id, _Turn())
        if turn.failed_at >= asked_at:
            return
        turn.key, turn.failures, turn.rests_until = key, 0, 0.0


class ServiceSearchProvider:
    """The switched-on search services in order, then Wikipedia (see the
    module docstring).

    *order* holds ids of ``services.SERVICE_IDS``; None or an empty list means
    that no choice was made, and only Wikipedia is asked. *language* is the
    Wikipedia asked first. With *finders* False (the caller reads no pages) a
    service with ``only_read`` is not asked. *key_of* returns the saved key of a
    credential, or None.

    One instance is one search. After ``search`` returned, ``notice`` says who
    answered, and ``finder`` is True when the results are page addresses only.
    When none of those pages could be read, ``pages_unread`` followed by
    another ``search`` goes on with the services not asked yet, in the time
    the first call left."""

    name = "services"

    def __init__(self, order: Optional[list[str]] = None, *,
                 language: str = "en", finders: bool = True,
                 key_of: Optional[Callable[[str], Optional[str]]] = None):
        chosen = [i for i in dict.fromkeys(order or ()) if i in services.SERVICE_IDS]
        self.notice = SearchNotice(chosen=bool(chosen))
        self.finder = False
        self._left = [services.SERVICES[i] for i in chosen
                      if i != services.WIKIPEDIA]
        self.notice.services = [s.id for s in self._left]
        self._wikipedia = not chosen or services.WIKIPEDIA in chosen
        self.notice.wikipedia = self._wikipedia
        self._language = language
        self._key_of = key_of or _stored_key
        self._empty = 0
        self._spent = 0.0
        self._refusal: Optional[netpolicy.NetworkPolicyError] = None
        self._not_refused = 0
        if not finders:
            for service in [s for s in self._left if s.only_read]:
                self._left.remove(service)
                self.notice.add(service.id, services.NO_PAGE, got_words=False)

    def pages_unread(self) -> None:
        """Record that no page the finder named could be read."""
        self._not_refused += 1
        self.notice.add(self.notice.answered, services.NO_PAGE, got_words=True)
        self.notice.answered = ""
        self.finder = False

    def search(self, query: str, max_results: int,
               cancelled=None) -> list[SearchResult]:
        """At most *max_results* results of the first service that has some;
        an empty list when every service that answered found nothing. Raises
        ``SearchProviderError`` with ``notice.text()`` when none answered."""
        started = _clock() - self._spent
        try:
            found = self._ask_services(query, max_results, started, cancelled)
            if not found and self._wikipedia:
                found = self._ask_wikipedia(query, max_results, started, cancelled)
        finally:
            self._spent = _clock() - started
        if found:
            return found
        if self._refusal is not None and not self._not_refused:
            raise self._refusal
        if self._empty:
            return []
        raise SearchProviderError(self.notice.text())

    def _failed(self, service_id: str, exc: BaseException,
                got_words: bool) -> services.ServiceFailure:
        """*exc* as a ``ServiceFailure``, recorded in ``notice``. Raises
        *exc* itself when network access is off."""
        if isinstance(exc, netpolicy.NetworkPolicyError):
            if exc.off:
                raise exc
            self._refusal = self._refusal or exc
            failure = services.ServiceFailure(services.DENIED)
        else:
            self._not_refused += 1
            if isinstance(exc, services.ServiceFailure):
                failure = exc
                self.notice.way_out = self.notice.way_out or exc.way_out
            else:
                logger.warning("web search: the answer of %s could not be "
                               "handled (%s)", services.label(service_id),
                               type(exc).__name__)
                failure = services.ServiceFailure(services.UNREADABLE)
        if failure.reason == services.NOTHING:
            self._empty += 1
        self.notice.add(service_id, failure.reason, got_words=got_words)
        logger.info("web search: %s gave no result (%s%s)",
                    services.label(service_id), failure.reason,
                    f", {failure.detail}" if failure.detail else "")
        return failure

    def _ask_services(self, query: str, max_results: int, started: float,
                      cancelled) -> list[SearchResult]:
        finish_by = started + _SERVICES_BUDGET
        keys: dict[str, Optional[str]] = {}
        for service in list(self._left):
            keys[service.id] = self._key_of(service.key) if service.key else None
            reason = (services.NO_KEY if service.needs_key and not keys[service.id]
                      else _key_problem(service.id,
                                        services.key_fingerprint(keys[service.id])))
            if reason:
                self._left.remove(service)
                self._failed(service.id, services.ServiceFailure(reason), False)
        while self._left and self._empty < 2:
            taken = self._take_turn(keys, finish_by)
            if taken is None:
                break
            service, start, before = taken
            wait = start - _clock()
            if wait > 0:
                try:
                    netpolicy.sleep_unless_cancelled(wait, cancelled, _sleep)
                except netpolicy.RequestCancelled:
                    with _turns_lock:
                        turn = _turns[service.id]
                        if turn.free_at == start + service.gap:
                            turn.free_at = before
                    raise
            self._left.remove(service)
            found = self._ask_one(service, query, max_results, keys[service.id],
                                  finish_by, cancelled)
            if found:
                return found
        for service in self._left:
            if self._empty < 2:
                self._not_refused += 1
                self.notice.add(service.id, services.BUSY, got_words=False)
        self._left = []
        return []

    def _take_turn(self, keys: dict, finish_by: float):
        """``(service, start, previous free_at)`` for the first service in
        order that is free now, else for the one that is free first; its next
        search is then ``gap`` seconds after *start*. None when no service is
        free early enough before *finish_by*."""
        with _turns_lock:
            now = _clock()
            free = [(max(now, _next_free(_turns.setdefault(s.id, _Turn()),
                                         services.key_fingerprint(keys[s.id]))), s)
                    for s in self._left]
            start, service = next(((at, s) for at, s in free if at <= now),
                                  None) or min(free, key=lambda pair: pair[0])
            if finish_by - start < _MIN_TIME_FOR_SERVICE:
                return None
            turn = _turns[service.id]
            before = turn.free_at
            turn.free_at = start + service.gap
            return service, start, before

    def _ask_one(self, service: services.Service, query: str, max_results: int,
                 key: Optional[str], finish_by: float,
                 cancelled) -> list[SearchResult]:
        asked_at = _clock()
        seconds = min(SERVICE_TIMEOUT, finish_by - asked_at)
        mark = services.key_fingerprint(key)
        box: list[services.Exchange] = []

        def run(stopped) -> list[SearchResult]:
            box.append(services.Exchange(time.monotonic() + seconds, stopped,
                                         _notify, ipv4_only=service.ipv4_only))
            return services.ask(service, query, max_results, key, box[0])

        try:
            found = services.in_time(run, seconds, cancelled)
            if not found:
                raise services.ServiceFailure(services.NOTHING)
        except Exception as exc:
            failure = self._failed(service.id, exc,
                                   bool(box) and box[0].words_sent)
            if failure.reason == services.NOTHING:
                _answered(service.id, mark, asked_at)
            elif failure.reason not in _NO_REST:
                _rest(service.id, mark, asked_at, failure)
            return []
        _answered(service.id, mark, asked_at)
        self.notice.answered = service.id
        self.finder = service.finder
        return found

    def _ask_wikipedia(self, query: str, max_results: int, started: float,
                       cancelled) -> list[SearchResult]:
        seconds = started + _SEARCH_BUDGET - _clock()
        if not self.notice.services:
            seconds = min(seconds, _SERVICES_BUDGET)
        if seconds < _MIN_TIME_FOR_SERVICE:
            return []
        box: list[services.Exchange] = []

        def run(stopped) -> list[SearchResult]:
            box.append(services.Exchange(time.monotonic() + seconds, stopped,
                                         _notify))
            return services.ask_wikipedia(query, max_results, self._language,
                                          box[0])

        try:
            found = services.in_time(run, seconds, cancelled)
            if not found:
                raise services.ServiceFailure(services.NOTHING)
        except Exception as exc:
            found = box[0].so_far if box else []
            if not found:
                self._failed(services.WIKIPEDIA, exc,
                             bool(box) and box[0].words_sent)
                return []
        self.notice.answered = services.WIKIPEDIA
        return found


def try_key(service: services.Service, key: str, words: str) -> str:
    """Search *words* at *service* with *key*, whatever is switched on: "" when
    the service accepted the key, else the reason (``services.REASONS``). A
    ``NetworkPolicyError`` counts as ``services.DENIED``."""
    def run(stopped):
        return services.ask(service, words, 1, key, services.Exchange(
            time.monotonic() + SERVICE_TIMEOUT, stopped, _notify,
            ipv4_only=service.ipv4_only))
    try:
        services.in_time(run, SERVICE_TIMEOUT)
    except services.ServiceFailure as exc:
        return exc.reason
    except netpolicy.NetworkPolicyError:
        return services.DENIED
    except Exception as exc:
        logger.warning("web search: the answer of %s could not be handled (%s)",
                       service.label, type(exc).__name__)
        return services.UNREADABLE
    _answered(service.id, services.key_fingerprint(key), _clock())
    return ""


def _stored_key(credential: str) -> Optional[str]:
    from localm.model_source_credentials import stored_credential
    return stored_credential(credential)


def _searxng_base(raw: str) -> str:
    """*raw* without query, fragment, trailing slashes and a trailing
    ``/search`` path segment."""
    parsed = urllib.parse.urlparse(str(raw).strip())
    path = parsed.path.rstrip("/")
    if path.endswith("/search"):
        path = path[: -len("/search")]
    return urllib.parse.urlunparse(
        (parsed.scheme, parsed.netloc, path, "", "", "")).rstrip("/")


class SearXNGProvider:
    """A SearXNG instance: its JSON API (``/search?q=...&format=json``), or
    its HTML results page when the instance refuses the JSON format (HTTP
    403)."""

    name = "searxng"
    label = "SearXNG"

    def __init__(self, base_url: str):
        self.base_url = _searxng_base(base_url)

    def _get(self, url: str, accept: str, finish_by: float, cancelled=None):
        netpolicy.check_url(url, search_backend=True)
        _pace("searxng:" + self.base_url, _address(url), cancelled)
        _notify(url)
        timeout = min(_SEARCH_TIMEOUT, max(finish_by - _clock(), 1.0))
        resp = netpolicy.pinned_request(
            "GET", url, max_bytes=_MAX_RESPONSE_BYTES, timeout=timeout,
            allow_redirects=False, search_backend=True,
            headers={"User-Agent": netpolicy._USER_AGENT, "Accept": accept},
            **({} if cancelled is None else {"cancelled": cancelled}))
        netpolicy.check_cancelled(cancelled)
        _refuse_redirect(resp, "The SearXNG search backend")
        if getattr(resp, "status_code", None) == 429:
            _hold_off(_address(url), _RATE_LIMIT_WAIT)
        resp.raise_for_status()
        return resp

    def _label(self) -> str:
        host = urllib.parse.urlparse(self.base_url).hostname or self.base_url
        return f"The search backend set in Settings > Server & network ({host})"

    def search(self, query: str, max_results: int,
               finish_by: Optional[float] = None,
               cancelled=None) -> list[SearchResult]:
        if finish_by is None:
            finish_by = _clock() + _SEARCH_BUDGET
        json_url = (f"{self.base_url}/search?"
                    f"{urllib.parse.urlencode({'q': query, 'format': 'json'})}")
        try:
            payload = _with_retries(
                lambda: self._get(json_url, "application/json",
                                  finish_by, cancelled).json(),
                finish_by=finish_by, cancelled=cancelled)
        except Exception as exc:
            if failure_kind(exc) != "http" or \
                    getattr(getattr(exc, "response", None), "status_code",
                            None) != 403:
                raise
            return self._search_html(query, max_results, finish_by, cancelled)
        if not isinstance(payload, dict):
            raise SearchProviderError(
                "The SearXNG search backend returned a non-object JSON body.")
        items = payload.get("results", [])
        if not isinstance(items, list):
            raise SearchProviderError(
                "The SearXNG search backend returned a malformed results list.")
        out: list[SearchResult] = []
        for rank, item in enumerate(items[:max_results], 1):
            if not isinstance(item, dict):
                continue
            out.append(SearchResult(
                title=str(item.get("title", ""))[:_TITLE_CAP],
                url=str(item.get("url", "")),
                snippet=str(item.get("content", ""))[:_SNIPPET_CAP],
                rank=rank,
                provider=self.name,
            ))
        failed = payload.get("unresponsive_engines")
        if not out and isinstance(failed, list) and failed:
            named = []
            for entry in failed[:_ENGINES_NAMED]:
                if isinstance(entry, (list, tuple)) and entry:
                    reason = (f" ({str(entry[1])[:60]})"
                              if len(entry) > 1 and entry[1] else "")
                    named.append(f"{str(entry[0])[:60]}{reason}")
                else:
                    named.append(str(entry)[:60])
            more = (f" and {len(failed) - _ENGINES_NAMED} more"
                    if len(failed) > _ENGINES_NAMED else "")
            raise SearchProviderError(
                f"{self._label()} returned no results, and these of its "
                f"search engines failed: {', '.join(named)}{more}.")
        return out

    def _search_html(self, query: str, max_results: int,
                     finish_by: float, cancelled=None) -> list[SearchResult]:
        html_url = (f"{self.base_url}/search?"
                    f"{urllib.parse.urlencode({'q': query})}")
        text = _with_retries(
            lambda: self._get(html_url, _BROWSER_ACCEPT, finish_by,
                              cancelled).text,
            finish_by=finish_by, cancelled=cancelled)
        items = _parse(_SearXNGHTMLParser(), text)
        errors = len(_SEARXNG_ENGINE_ERROR_RE.findall(text))
        if errors and not _results(items, max_results, self.name):
            raise SearchProviderError(
                f"{self._label()} returned no results, and {errors} of its "
                "search engines reported an error.")
        return _checked_results(items, text, max_results, self.name,
                                self._label(), _SEARXNG_NO_RESULTS_RE)


def chosen_services(config: dict) -> list[str]:
    """The ids in *config*'s ``web_search_services`` that localm knows, in
    order and without repeats; empty when no choice was made."""
    raw = config.get("web_search_services")
    return [i for i in dict.fromkeys(raw if isinstance(raw, list) else ())
            if i in services.SERVICE_IDS]


def provider_from_config(config: Optional[dict] = None, *,
                         finders: bool = True) -> SearchProvider:
    """``SearXNGProvider`` when ``net_search_url`` is set in *config* (default:
    the live config), whatever ``web_search_services`` holds; otherwise a
    ``ServiceSearchProvider`` for the chosen services."""
    cfg = config if config is not None else netpolicy._config()
    base = cfg.get("net_search_url")
    if base:
        return SearXNGProvider(str(base))
    return ServiceSearchProvider(chosen_services(cfg),
                                 language=str(cfg.get("language") or "en"),
                                 finders=finders)


def search_addresses(query: str, max_results: int = 5
                     ) -> tuple[list[SearchResult], Optional[SearchNotice]]:
    """One search for a caller that reads no pages: ``(results, notice)``. A
    service with ``only_read`` is not asked; when nothing else is switched
    on, the results are empty and the notice says why. The notice is None for
    a search at a configured SearXNG instance. Raises as ``search`` does."""
    provider = provider_from_config(finders=False)
    notice = getattr(provider, "notice", None)
    if notice is not None and notice.only_finders:
        return [], notice
    return search(query, max_results, provider), notice


def search(query: str, max_results: int = 5,
           provider: Optional[SearchProvider] = None) -> list[SearchResult]:
    """Run one search. *query* is stripped and must be non-empty
    (``ValueError``); *max_results* is clamped to 1..10. Raises
    ``SearchProviderError`` when the provider returns no results or fails
    (see the provider), and ``NetworkPolicyError`` on a policy refusal."""
    query = (query or "").strip()
    if not query:
        raise ValueError("Empty search query")
    max_results = max(1, min(int(max_results), _MAX_RESULTS))
    if provider is None:
        provider = provider_from_config()
    results = provider.search(query, max_results)
    if not results:
        notice = getattr(provider, "notice", None)
        raise SearchProviderError(notice.text() if notice is not None
                                  else NO_RESULTS_MESSAGE)
    return results
