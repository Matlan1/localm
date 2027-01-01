# SPDX-License-Identifier: AGPL-3.0-or-later
"""The web search services localm can ask: one table, and one exchange each.

``SERVICES`` holds a ``Service`` per company, keyed by id. ``ask`` sends one
search to one of them and returns its results; ``ask_wikipedia`` does the same
for Wikipedia. Which services are asked, in which order, and what happens when
one does not answer is ``localm.web_retrieval.providers``.

Every request goes through ``netpolicy.pinned_request`` (policy check, pinned
socket, byte cap) and follows no redirect, so a key in a header reaches only
the fixed address of its service. A request carries the search words, the
program's name and, for a service with a saved key, that key.

A failure is a ``ServiceFailure`` with one of the ``REASONS``. Its text is
localm's own: nothing a service wrote in a refusal is kept, logged or returned.
"""

from __future__ import annotations

import contextvars
import email.utils
import hashlib
import json
import logging
import re
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Callable, Optional

from localm import __version__, netpolicy

from .contracts import SearchProviderError, SearchResult
from .errors import failure_kind

logger = logging.getLogger(__name__)

BUSY = "busy"
SILENT = "silent"
UNREACHABLE = "unreachable"
UNREADABLE = "unreadable"
REFUSED = "refused"
DENIED = "denied"
NO_KEY = "no_key"
BAD_KEY = "bad_key"
USED_UP = "used_up"
NOTHING = "nothing"
NO_PAGE = "no_page"
#: Why a service gave no result: it takes no more searches for now, it did not
#: answer in time, no connection could be opened, its answer could not be read,
#: it answered with an error or a redirect, the lists of sites do not allow it,
#: it needs a key and none is saved, it does not accept the key, the key's
#: searches are used up, it found nothing, or no page it named could be read.
REASONS = (BUSY, SILENT, UNREACHABLE, UNREADABLE, REFUSED, DENIED, NO_KEY,
           BAD_KEY, USED_UP, NOTHING, NO_PAGE)

#: What a service may do with the search words.
WORDS_TRAIN = "train"
WORDS_IMPROVE = "improve"
WORDS_KEEP = "keep"

WIKIPEDIA = "wikipedia"
WIKIPEDIA_LABEL = "Wikipedia"

TITLE_CAP = 300
SNIPPET_CAP = 500
#: Characters of a service's own text for one page that are kept.
TEXT_CAP = 4_000
#: Characters of a Wikipedia article that are kept.
ARTICLE_CAP = 60_000
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
#: Seconds a connection to one address may take. Two of them fit inside the
#: time of one service.
CONNECT_TIMEOUT = 2.5
#: The longest wait taken from a service's Retry-After, in seconds.
MAX_RETRY_AFTER = 3600.0

_MCP_VERSION = "2025-06-18"
_CLIENT_NAME = "LocaLM"
_BUSY_RE = re.compile(r"rate.?limit|too many|\b429\b|quota|try again later",
                      re.IGNORECASE)
_KEY_RE = re.compile(r"\b401\b|\b403\b|api.?key|unauthori[sz]ed",
                     re.IGNORECASE)
_USED_UP_RE = re.compile(r"\b402\b|credits?\b.{0,40}\b(?:exhausted|used up)"
                         r"|insufficient.{0,10}credit", re.IGNORECASE)
_ERROR_CODE_RE = re.compile(r"[A-Za-z][A-Za-z_-]{2,59}")
_NO_RESULTS_RE = re.compile(r"\bno (?:search )?results?\b", re.IGNORECASE)


class ServiceFailure(SearchProviderError):
    """One service gave no result. ``reason`` is one of ``REASONS``;
    ``retry_after`` the seconds the service asked to wait, or None; ``detail``
    the HTTP status or the kind of transport failure, for the log; ``way_out``
    the sentence about the proxy that stood in the way, or "". The message
    holds the reason only."""

    def __init__(self, reason: str, retry_after: Optional[float] = None,
                 detail: str = "", way_out: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.way_out = way_out
        self.retry_after = retry_after
        self.detail = detail


@dataclass(frozen=True)
class Service:
    """One search service.

    ``tool`` names the MCP tool at ``endpoint``; empty for a plain HTTP
    service. ``gap`` is the least number of seconds between two searches at
    it. ``key`` is the credential that holds the person's key (None when
    localm takes no key for it) and ``needs_key`` says it answers no search
    without one. The results of a ``finder`` are page addresses only, which
    localm reads itself; with ``only_read`` an address leaves localm only once
    its page was read, so a search that reads no page does not ask it.
    ``words`` is what the company may do with the search words and
    ``key_page`` where a key is made. With ``ipv4_only`` no IPv6 address is
    dialled."""

    id: str
    label: str
    endpoint: str
    exchange: Callable
    read: Callable
    tool: str = ""
    arguments: Optional[Callable[[str, int], dict]] = None
    gap: float = 0.0
    key: Optional[str] = None
    needs_key: bool = False
    finder: bool = False
    only_read: bool = False
    words: str = WORDS_TRAIN
    key_page: str = ""
    ipv4_only: bool = False


class Exchange:
    """The requests of one search at one service.

    ``words_sent`` turns True when the request that carries the search words
    is handed to the transport, and back to False when no connection was
    opened for it. *finish_by* is a ``time.monotonic()`` value no request
    waits past. ``so_far`` holds results that stand when the exchange ends
    before it is complete."""

    def __init__(self, finish_by: float, cancelled, notify: Callable[[str], None],
                 *, ipv4_only: bool = False):
        self.finish_by = finish_by
        self.cancelled = cancelled
        self.words_sent = False
        self.so_far: list[SearchResult] = []
        self._notify = notify
        self._ipv4_only = ipv4_only

    def send(self, method: str, url: str, *, headers: Optional[dict] = None,
             body: Optional[dict] = None, words: bool = False):
        """One policy-checked request; returns the response with its body
        read. Raises ``ServiceFailure``, a ``NetworkPolicyError`` for a
        refusal by the network policy, or ``netpolicy.RequestCancelled``."""
        left = max(self.finish_by - time.monotonic(), 0.1)
        kwargs: dict = {
            "timeout": (min(CONNECT_TIMEOUT, left / 2), left),
            "headers": {**(headers or {}), "User-Agent": netpolicy._USER_AGENT},
            "cancelled": self.cancelled}
        if body is not None:
            kwargs["json"] = body
        if self._ipv4_only:
            kwargs["ipv4_only"] = True
        netpolicy.check_cancelled(self.cancelled)
        netpolicy.check_url(url)
        self._notify(url)
        sent_before = self.words_sent
        if words:
            self.words_sent = True
        try:
            return netpolicy.pinned_request(
                method, url, max_bytes=MAX_RESPONSE_BYTES, **kwargs)
        except netpolicy.UnresolvableHost as exc:
            if not getattr(exc, "sent", False):
                self.words_sent = sent_before
            raise ServiceFailure(UNREACHABLE, way_out=(
                netpolicy.told(exc) if isinstance(exc, netpolicy.NotReached) else "")) from None
        except netpolicy.NetworkPolicyError:
            self.words_sent = sent_before
            raise
        except netpolicy.ResponseTooLarge:
            raise ServiceFailure(UNREADABLE) from None
        except Exception as exc:
            kind = failure_kind(exc)
            if kind in ("refused", "unreachable", "connect-timeout") \
                    or _certificate_refused(exc):
                self.words_sent = sent_before
            raise ServiceFailure({
                "refused": UNREACHABLE, "unreachable": UNREACHABLE,
                "tls": UNREACHABLE, "connect-timeout": SILENT,
                "read-timeout": SILENT, "budget": SILENT,
                "incomplete": UNREADABLE,
            }.get(kind, REFUSED), detail=(
                kind if kind != "other" else type(exc).__name__)) from None


def _certificate_refused(exc: BaseException) -> bool:
    """True when *exc* comes from a certificate that did not pass the check,
    so the connection ended before anything was sent on it."""
    seen: set[int] = set()
    todo: list = [exc]
    while todo and len(seen) < 12:
        cur = todo.pop()
        if not isinstance(cur, BaseException) or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLCertVerificationError):
            return True
        todo += [getattr(cur, "reason", None), cur.__cause__, cur.__context__,
                 *cur.args]
    return False


def _retry_after(resp) -> Optional[float]:
    """The seconds the response's Retry-After header asks to wait (a number
    or an HTTP date), at most ``MAX_RETRY_AFTER``; None without a usable
    one."""
    raw = str((getattr(resp, "headers", None) or {}).get("Retry-After") or "").strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            seconds = email.utils.parsedate_to_datetime(raw).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    if not seconds > 0:
        return None
    return min(seconds, MAX_RETRY_AFTER)


def _check_status(resp, with_key: bool) -> None:
    """Raise the ``ServiceFailure`` an HTTP status stands for; return for a
    2xx status."""
    code = getattr(resp, "status_code", 0)
    if 200 <= code < 300:
        return
    detail = f"HTTP {code}"
    if code == 429:
        raise ServiceFailure(BUSY, _retry_after(resp), detail)
    if code in (402, 432, 433):
        raise ServiceFailure(USED_UP if with_key else BUSY, _retry_after(resp),
                             detail)
    if with_key and (code in (401, 403) or (
            code == 422 and "TOKEN" in (resp.text or "")[:4000].upper())):
        raise ServiceFailure(BAD_KEY, detail=detail)
    if code == 503:
        raise ServiceFailure(BUSY, _retry_after(resp), detail)
    raise ServiceFailure(REFUSED, detail=detail)


def _json_body(resp):
    try:
        return json.loads(resp.content.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        raise ServiceFailure(UNREADABLE) from None


# ---------------------------------------------------------------------------
#  MCP services
# ---------------------------------------------------------------------------

# (endpoint, key fingerprint) -> the id of the open MCP session, or "" for a
# service that opened one without an id.
_sessions: dict[tuple[str, str], str] = {}
_sessions_lock = threading.Lock()


class _SessionGone(Exception):
    """The service no longer knows the MCP session."""


def key_fingerprint(key: Optional[str]) -> str:
    """A short hash that tells two keys apart; "" without a key."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""


def _mcp_reply(resp) -> dict:
    """The JSON-RPC message in *resp*: its JSON body, or the last event of an
    event stream that carries a result or an error."""
    text = resp.content.decode("utf-8", errors="replace")
    kind = str((resp.headers or {}).get("Content-Type") or "").lower()
    found = None
    if "event-stream" in kind or text.lstrip().startswith(("event:", "data:")):
        for event in re.split(r"\r?\n\r?\n", text):
            data = "\n".join(line[5:].lstrip(" ") for line in event.splitlines()
                             if line.startswith("data:"))
            try:
                message = json.loads(data) if data else None
            except (ValueError, RecursionError):
                continue
            if isinstance(message, dict) and ("result" in message or "error" in message):
                found = message
    else:
        found = _json_body(resp)
    if not isinstance(found, dict):
        raise ServiceFailure(UNREADABLE)
    return found


def _refusal_from_text(text: str, with_key: bool) -> ServiceFailure:
    """The failure an error text stands for. The text itself is dropped."""
    if with_key and _USED_UP_RE.search(text):
        return ServiceFailure(USED_UP)
    if with_key and _KEY_RE.search(text):
        return ServiceFailure(BAD_KEY)
    return ServiceFailure(BUSY if _BUSY_RE.search(text) else REFUSED)


def _mcp(service: Service, words: str, count: int, key: Optional[str],
         ex: Exchange):
    """One tool call at an MCP address; returns the tool's text. The session
    is opened on first use and kept; a session the service no longer knows is
    opened once more."""
    where = (service.endpoint, key_fingerprint(key))
    base = {"Content-Type": "application/json",
            "Accept": "application/json, text/event-stream"}
    if key:
        base["x-api-key"] = key

    def post(body: dict, session: Optional[str], *, carries_words: bool = False):
        headers = dict(base)
        if session is not None:
            headers["MCP-Protocol-Version"] = _MCP_VERSION
        if session:
            headers["Mcp-Session-Id"] = session
        return ex.send("POST", service.endpoint, headers=headers, body=body,
                       words=carries_words)

    def start() -> str:
        resp = post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"protocolVersion": _MCP_VERSION,
                                "capabilities": {},
                                "clientInfo": {"name": _CLIENT_NAME,
                                               "version": __version__}}}, None)
        _check_status(resp, bool(key))
        if "error" in _mcp_reply(resp):
            raise ServiceFailure(REFUSED)
        session = str((resp.headers or {}).get("Mcp-Session-Id") or "")
        post({"jsonrpc": "2.0", "method": "notifications/initialized"}, session)
        with _sessions_lock:
            _sessions[where] = session
        return session

    def call(session: str) -> str:
        assert service.arguments is not None
        resp = post({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                     "params": {"name": service.tool,
                                "arguments": service.arguments(words, count)}},
                    session, carries_words=True)
        code = getattr(resp, "status_code", 0)
        if code == 404 or (code == 400 and "session" in
                           (resp.text or "")[:2000].lower()):
            raise _SessionGone()
        _check_status(resp, bool(key))
        reply = _mcp_reply(resp)
        if "error" in reply:
            message = str((reply.get("error") or {}).get("message") or "") \
                if isinstance(reply.get("error"), dict) else ""
            if "session" in message.lower():
                raise _SessionGone()
            raise _refusal_from_text(message, bool(key))
        result = reply.get("result")
        parts = result.get("content") if isinstance(result, dict) else None
        text = "\n".join(str(p.get("text") or "") for p in parts or []
                         if isinstance(p, dict) and p.get("type") == "text")
        if isinstance(result, dict) and result.get("isError"):
            raise _refusal_from_text(text, bool(key))
        return text

    with _sessions_lock:
        session = _sessions.get(where)
    if session is None:
        session = start()
    try:
        return call(session)
    except _SessionGone:
        with _sessions_lock:
            if _sessions.get(where) == session:
                del _sessions[where]
        try:
            return call(start())
        except _SessionGone:
            raise ServiceFailure(REFUSED) from None


# ---------------------------------------------------------------------------
#  Plain HTTP services
# ---------------------------------------------------------------------------

def _keenable(service: Service, words: str, count: int, key: Optional[str],
              ex: Exchange):
    url = service.endpoint if key else service.endpoint + "/public"
    headers = {"X-API-Key": key} if key else {"X-Keenable-Title": _CLIENT_NAME}
    resp = ex.send("POST", url, headers=headers, words=True,
                   body={"query": words, "max_results": count})
    _check_status(resp, bool(key))
    return _json_body(resp)


def _tavily(service: Service, words: str, count: int, key: Optional[str],
            ex: Exchange):
    resp = ex.send("POST", service.endpoint, words=True,
                   headers={"Authorization": f"Bearer {key}"},
                   body={"query": words, "max_results": count})
    _check_status(resp, True)
    return _json_body(resp)


def _brave(service: Service, words: str, count: int, key: Optional[str],
           ex: Exchange):
    query = urllib.parse.urlencode({"q": words[:400], "count": count})
    resp = ex.send("GET", f"{service.endpoint}?{query}", words=True,
                   headers={"Accept": "application/json",
                            "X-Subscription-Token": key or ""})
    _check_status(resp, True)
    return _json_body(resp)


# ---------------------------------------------------------------------------
#  Reading an answer
# ---------------------------------------------------------------------------

def _join(value) -> str:
    """A string, or the strings of a list joined with blank lines."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n\n".join(v for v in value if isinstance(v, str) and v.strip())
    return ""


def _items(rows, url: str, title: str, *texts: str) -> list[dict]:
    """``{"url", "title", "text"}`` for each dict in *rows*, the text from the
    first of the fields *texts* that has one. Raises ``ServiceFailure`` when
    *rows* is not a list."""
    if not isinstance(rows, list):
        raise ServiceFailure(UNREADABLE)
    out = []
    for row in rows:
        if isinstance(row, dict):
            out.append({"url": row.get(url), "title": row.get(title),
                        "text": next((t for t in (_join(row.get(f)) for f in texts)
                                      if t.strip()), "")})
    return out


def _parsed(text: str) -> dict:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        raise ServiceFailure(UNREADABLE) from None
    if not isinstance(data, dict):
        raise ServiceFailure(UNREADABLE)
    return data


def _read_parallel(text: str) -> list[dict]:
    return _items(_parsed(text).get("results"), "url", "title", "excerpts")


def _read_you(text: str) -> list[dict]:
    results = _parsed(text).get("results")
    if not isinstance(results, dict):
        raise ServiceFailure(UNREADABLE)
    return _items(results.get("web", []), "url", "title", "snippets", "description")


def _read_exa(text: str) -> list[dict]:
    """The page addresses alone. The answer is one text in which the words of
    a page cannot be told from the entry of another page, so titles and
    excerpts are dropped here. See test_a_page_cannot_forge_a_source_through_exa."""
    lines = text.split("\n")
    found = [{"url": line[4:].strip(), "title": "", "text": ""}
             for before, line in zip(lines, lines[1:], strict=False)
             if line.startswith("URL:") and before.startswith("Title:")]
    if not found and not _NO_RESULTS_RE.search(text[:400]):
        raise ServiceFailure(UNREADABLE)
    return found


def _read_keenable(data) -> list[dict]:
    return _items(data.get("results") if isinstance(data, dict) else None,
                  "url", "title", "snippet")


def _read_tavily(data) -> list[dict]:
    return _items(data.get("results") if isinstance(data, dict) else None,
                  "url", "title", "content")


def _read_brave(data) -> list[dict]:
    """The page addresses alone: titles and descriptions are dropped here."""
    if not isinstance(data, dict):
        raise ServiceFailure(UNREADABLE)
    web = data.get("web") or {}
    rows = web.get("results", []) if isinstance(web, dict) else None
    return [{"url": item["url"], "title": "", "text": ""}
            for item in _items(rows, "url", "")]


#: Every service, in the order the list shows them.
SERVICES: dict[str, Service] = {s.id: s for s in (
    Service("parallel", "Parallel", "https://mcp.parallel.ai/mcp",
            _mcp, _read_parallel, tool="web_search",
            arguments=lambda q, n: {"objective": q, "search_queries": [q]}),
    Service("keenable", "Keenable", "https://api.keenable.ai/v1/search",
            _keenable, _read_keenable, key="keenable_api_key",
            key_page="https://app.keenable.ai/console/api-keys"),
    Service("exa", "Exa", "https://mcp.exa.ai/mcp",
            _mcp, _read_exa, tool="web_search_exa",
            arguments=lambda q, n: {"query": q, "numResults": n},
            gap=2.0, key="exa_api_key", ipv4_only=True, finder=True,
            key_page="https://dashboard.exa.ai/api-keys"),
    Service("you", "You.com", "https://api.you.com/mcp/free",
            _mcp, _read_you, tool="you-search",
            arguments=lambda q, n: {"query": q}, gap=3.0),
    Service("tavily", "Tavily", "https://api.tavily.com/search",
            _tavily, _read_tavily, key="tavily_api_key", needs_key=True,
            words=WORDS_IMPROVE, key_page="https://app.tavily.com/home"),
    Service("brave", "Brave", "https://api.search.brave.com/res/v1/web/search",
            _brave, _read_brave, key="brave_search_api_key", needs_key=True,
            finder=True, only_read=True, words=WORDS_KEEP,
            key_page="https://api-dashboard.search.brave.com/app/keys"),
)}

#: The services that answer without an account, in the order they are asked.
NO_ACCOUNT = tuple(s.id for s in SERVICES.values() if not s.needs_key)
#: Every id ``web_search_services`` may hold.
SERVICE_IDS = (*SERVICES, WIKIPEDIA)


def label(service_id: str) -> str:
    """The name a person reads for *service_id*."""
    return (SERVICES[service_id].label if service_id in SERVICES
            else WIKIPEDIA_LABEL)


def _web_url(url) -> str:
    """*url* stripped when it is an http(s) address with a host, else ""."""
    text = url.strip() if isinstance(url, str) else ""
    try:
        parsed = urllib.parse.urlsplit(text)
        return text if parsed.scheme in ("http", "https") and parsed.hostname else ""
    except ValueError:
        return ""


def _clean(text) -> str:
    """*text* as a string that can be written as UTF-8: a lone surrogate
    becomes "?"."""
    return str(text or "").encode("utf-8", "replace").decode("utf-8")


def _to_results(service: Service, items: list[dict], count: int) -> list[SearchResult]:
    """At most *count* results from parsed *items*. Raises ``ServiceFailure``
    when there are items and none has a usable address."""
    out: list[SearchResult] = []
    for item in items:
        url = _clean(_web_url(item["url"]))
        if not url:
            continue
        text = _clean(item["text"]).strip()[:TEXT_CAP]
        out.append(SearchResult(
            title=" ".join(_clean(item["title"]).split())[:TITLE_CAP],
            url=url, snippet=" ".join(text.split())[:SNIPPET_CAP],
            rank=len(out) + 1, provider=service.id, text=text))
        if len(out) >= count:
            break
    if items and not out:
        raise ServiceFailure(UNREADABLE)
    return out


def ask(service: Service, words: str, count: int, key: Optional[str],
        ex: Exchange) -> list[SearchResult]:
    """Search *words* at *service* and return at most *count* results, or an
    empty list when it found nothing. Raises as ``Exchange.send`` does."""
    answer = service.exchange(service, words, count, key, ex)
    return _to_results(service, service.read(answer), count)


def in_time(run: Callable[[Callable[[], bool]], object], seconds: float,
            cancelled=None):
    """``run(stopped)`` on a thread of its own, and its result. When it has
    not ended after *seconds*, ``stopped()`` turns True, so it sends nothing
    more, and ``ServiceFailure`` (``SILENT``) is raised without waiting for
    it. With *cancelled*, ``netpolicy.RequestCancelled`` is raised as soon as
    it returns True."""
    given_up = threading.Event()
    done = threading.Event()
    box: dict = {}

    def stopped() -> bool:
        return given_up.is_set() or (cancelled is not None and cancelled())

    def work() -> None:
        try:
            box["value"] = run(stopped)
        except BaseException as exc:
            box["error"] = exc
        finally:
            done.set()

    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(work,), daemon=True,
                     name="web-search-service").start()
    finish_by = time.monotonic() + seconds
    while not done.wait(max(0.0, min(0.1, finish_by - time.monotonic()))):
        if stopped():
            given_up.set()
            raise netpolicy.RequestCancelled()
        if time.monotonic() >= finish_by:
            given_up.set()
            raise ServiceFailure(SILENT)
    if "error" in box:
        raise box["error"]
    return box["value"]


# ---------------------------------------------------------------------------
#  Wikipedia
# ---------------------------------------------------------------------------

#: The languages asked after the interface language.
WIKIPEDIA_LANGUAGES = ("en", "de", "es", "fr")
_WIKIPEDIA_ARTICLES = 5
_WIKIPEDIA_WHOLE = 2
_WIKIPEDIA_REQUEST_TIMEOUT = 8.0
_WIKIPEDIA_MIN_TIME = 1.0


class _Gate:
    """Lets one request to Wikipedia run at a time in this process.
    ``waiting`` counts the threads that wait for it."""

    def __init__(self):
        self._lock = threading.Lock()
        self._count_lock = threading.Lock()
        self.waiting = 0

    def enter(self, finish_by: float, cancelled) -> None:
        """Wait for the gate until *finish_by*. Raises ``ServiceFailure``
        (``BUSY``) when it did not open in time."""
        with self._count_lock:
            self.waiting += 1
        try:
            while not self._lock.acquire(
                    timeout=max(0.0, min(0.1, finish_by - time.monotonic()))):
                netpolicy.check_cancelled(cancelled)
                if time.monotonic() >= finish_by:
                    raise ServiceFailure(BUSY)
        finally:
            with self._count_lock:
                self.waiting -= 1

    def leave(self) -> None:
        self._lock.release()


_gate = _Gate()


def wikipedia_endpoint(language: str) -> str:
    return f"https://{language}.wikipedia.org/w/api.php"


def _wikipedia_pages(language: str, params: dict, ex: Exchange) -> list[dict]:
    """The pages of one MediaWiki query. A reply that holds an error instead of
    pages is asked for once more while there is time."""
    try:
        return _wikipedia_query(language, params, ex)
    except _WikipediaError as exc:
        logger.info("web search: Wikipedia answered with an error (%s), asking "
                    "once more", exc.detail)
        if ex.finish_by - time.monotonic() < 2 * _WIKIPEDIA_MIN_TIME:
            raise
        return _wikipedia_query(language, params, ex)


class _WikipediaError(ServiceFailure):
    """Wikipedia's reply holds an error; ``detail`` is its machine code."""


def _wikipedia_query(language: str, params: dict, ex: Exchange) -> list[dict]:
    """The pages of one MediaWiki query, sent through the gate. Raises
    ``_WikipediaError`` for a reply that holds an error."""
    query = urllib.parse.urlencode({
        "action": "query", "format": "json", "formatversion": 2,
        "explaintext": 1, "prop": "extracts|info", "inprop": "url", **params})
    whole = ex.finish_by
    _gate.enter(whole - _WIKIPEDIA_MIN_TIME, ex.cancelled)
    try:
        ex.finish_by = min(whole, time.monotonic() + _WIKIPEDIA_REQUEST_TIMEOUT)
        resp = ex.send("GET", f"{wikipedia_endpoint(language)}?{query}",
                       headers={"Accept": "application/json"}, words=True)
    finally:
        ex.finish_by = whole
        _gate.leave()
    _check_status(resp, False)
    data = _json_body(resp)
    if not isinstance(data, dict):
        raise ServiceFailure(UNREADABLE)
    if "error" in data:
        error = data["error"]
        code = str(error.get("code") or "") if isinstance(error, dict) else ""
        raise _WikipediaError(REFUSED, detail=(
            code if _ERROR_CODE_RE.fullmatch(code) else "API error"))
    pages = (data.get("query") or {}).get("pages", [])
    if not isinstance(pages, list):
        raise ServiceFailure(UNREADABLE)
    return [p for p in pages if isinstance(p, dict)]


def ask_wikipedia(words: str, count: int, language: str,
                  ex: Exchange) -> list[SearchResult]:
    """Search Wikipedia in *language*, then in ``WIKIPEDIA_LANGUAGES`` until
    one has results. Returns at most five articles with their opening text;
    the best two carry their whole text when nobody else waits for Wikipedia
    and there is time left. An article that came without text is asked for
    once more. An empty list means no language had a result."""
    for lang in dict.fromkeys((language, *WIKIPEDIA_LANGUAGES)):
        pages = _wikipedia_pages(lang, {
            "generator": "search", "gsrsearch": words[:300],
            "gsrlimit": min(count, _WIKIPEDIA_ARTICLES), "exintro": 1,
            "exlimit": "max"}, ex)
        pages.sort(key=lambda p: p.get("index") or 0)
        pages = [p for p in pages if _web_url(p.get("fullurl"))]
        if not pages:
            continue
        ex.so_far = _articles(pages)
        for i, page in enumerate(pages):
            empty = not str(page.get("extract") or "").strip()
            if not empty and (i >= _WIKIPEDIA_WHOLE or _gate.waiting):
                continue
            if ex.finish_by - time.monotonic() < 2 * _WIKIPEDIA_MIN_TIME:
                break
            try:
                more = _wikipedia_pages(lang, {"titles": page.get("title") or "",
                                               "exlimit": 1}, ex)
            except ServiceFailure:
                break
            text = str(more[0].get("extract") or "") if more else ""
            if text.strip():
                page["extract"] = text
            ex.so_far = _articles(pages)
        return ex.so_far
    return []


def _articles(pages: list[dict]) -> list[SearchResult]:
    """The results for the articles *pages* of a MediaWiki reply."""
    out = []
    for page in pages:
        text = _clean(page.get("extract")).strip()[:ARTICLE_CAP]
        out.append(SearchResult(
            title=_clean(page.get("title"))[:TITLE_CAP],
            url=_clean(_web_url(page.get("fullurl"))),
            snippet=" ".join(text.split())[:SNIPPET_CAP], rank=len(out) + 1,
            provider=WIKIPEDIA, text=text, whole_page=bool(text)))
    return out
