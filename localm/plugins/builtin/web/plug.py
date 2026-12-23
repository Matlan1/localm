# SPDX-License-Identifier: AGPL-3.0-or-later
"""Web plugin: search and page fetch for the chat surface.

Routes (mounted by the engine, auto-scoped to the ``web`` capability):
  POST /api/web/retrieve - search, read the top result pages and return an
                           evidence bundle (``localm.web_retrieval``)
  POST /api/web/lookups  - run several searches and page reads at the same
                           time (``localm.web_retrieval.batch``), streaming
                           each one's start and result as server-sent events
  POST /api/web/search   - run a web search, return ranked results
  POST /api/web/fetch    - fetch a URL and return readable text
  GET  /api/web/services - the names of the search services in use; for the
                           owner every service, its key state and the order
  POST /api/web/services/key - try a key of a search service and save it when
                           the service accepts it (owner only)

Every request is enforced by ``localm.netpolicy`` (net_mode, net_allow/
net_deny, and the private-address SSRF guard). "off" blocks; "allow" permits;
"ask" means each MODEL-INITIATED request must be approved by the user first.
That per-request approval is interactive, so it lives in the chat front end:
under net_mode=ask the GUI prompts before it calls these endpoints (WEB-ask).
A request that reaches here is therefore treated as already-consented (an
explicit ``/search-web`` command, the per-conversation toggle, or a
GUI-approved model request); these endpoints do not re-prompt. Domain rules and
the private-address guard always apply.

Search results and fetched page text are UNTRUSTED content: the caller approved
the REQUEST, never the bytes a remote page returns, and both callers here (the
GUI chat and the scheduled-job web tool, ``jobs/webtool.py``) splice this text
straight into the model's message list. Both backends tokenise with
special-token parsing on, so a literal chat-template control token in a
page/snippet is parsed as a REAL role delimiter and can forge a turn.
``neutralise()`` defangs that here, at the boundary, so every consumer gets
defanged content. ``jobs/webtool.py`` and the coder's ``tools/web.py`` call
``localm.web_retrieval`` and ``localm.netpolicy`` directly rather than these
HTTP endpoints, so each neutralises its own copy at that boundary.

Every response also carries ``untrusted_fields``, naming the fields whose value is
wholly remote-controlled. A caller that splices one of them into a prompt uses
that to set ``Message.untrusted_spans`` over the range it landed on, so the
backend tokenises it with special-token parsing off. Defanging is unconditional
and does not depend on a caller reading this field.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from localm.inference.errors import route_errors
from localm.netpolicy import NetworkPolicyError, UnresolvableHost
from localm.executor import get_plugin_executor
from localm.streaming_response import StreamingResponse
from localm.textguard import neutralise

_router = APIRouter()


# Response fields whose value is wholly remote-controlled text. A caller that
# splices one into a prompt must mark the range it lands on as untrusted (see
# Message.untrusted_spans). Named per response shape rather than as character
# ranges because every character of these fields is untrusted, so a caller only
# needs the offset it spliced them at.
_UNTRUSTED_SEARCH_FIELDS = ["title", "snippet"]
_UNTRUSTED_FETCH_FIELDS = ["text"]
_UNTRUSTED_RETRIEVE_FIELDS = ["prompt_text", "search_error"]
_UNTRUSTED_SOURCE_FIELDS = ["title", "snippet", "error"]
_UNTRUSTED_CHUNK_FIELDS = ["text"]


def _neutralise_fields(record: dict, fields: list) -> dict:
    """Defang chat control / frame tokens in each of *fields* that *record*
    carries as a string, and set ``record["untrusted_fields"]`` to the fields
    it carries."""
    for f in fields:
        if isinstance(record.get(f), str):
            record[f] = neutralise(record[f])
    record["untrusted_fields"] = [f for f in fields
                                  if isinstance(record.get(f), str)]
    return record


def _neutralise_results(results: list) -> list:
    """Defang chat control / frame tokens in each search result's title/snippet
    before it leaves this boundary, and declare those fields untrusted.

    A search result is UNTRUSTED content: a page author can embed a control token
    (``<|im_start|>system ...``) or a frame marker in the title/snippet, which
    both backends' tokenizers parse as a real role delimiter once spliced into
    the prompt. ``url`` is a locator, not prose, and is left untouched.

    Each result gains ``untrusted_fields``, naming the fields a caller must mark
    as an untrusted range when it splices them into a prompt.
    """
    for r in results:
        if isinstance(r, dict):
            _neutralise_fields(r, _UNTRUSTED_SEARCH_FIELDS)
    return results


def _neutralise_bundle(bundle) -> dict:
    """Serialise an ``EvidenceBundle`` with every prose field defanged: each
    source's title/snippet/error, each chunk's text, ``search_error`` and the
    ``prompt_text`` rendering, all declared in ``untrusted_fields`` at their
    level. URL fields are locators, not prose, and are left untouched.
    ``grounding_summary`` is built from states and counts only and stays
    trusted."""
    data = bundle.to_dict()
    data["prompt_text"] = bundle.to_prompt_text()
    for src in data.get("sources", []):
        _neutralise_fields(src, _UNTRUSTED_SOURCE_FIELDS)
    for chunk in data.get("chunks", []):
        _neutralise_fields(chunk, _UNTRUSTED_CHUNK_FIELDS)
    _neutralise_fields(data, _UNTRUSTED_RETRIEVE_FIELDS)
    return data


def _reason(exc: BaseException, url: str = "") -> str:
    """A plain-language reason for a failed web request to *url*."""
    from localm.web_retrieval.errors import describe_failure
    return describe_failure(exc, url)


def _search_reason(exc: BaseException) -> str:
    """A plain-language reason for a failed search, with the remedy."""
    from localm.web_retrieval.retrieve import search_failure_text
    return search_failure_text(exc)


def _search_detail(exc: BaseException) -> str:
    """The 502 text for a failed search: the search chain's own sentence when
    it already says the search failed, else "Search failed: <reason>"."""
    from localm.web_retrieval.contracts import SearchProviderError
    reason = _search_reason(exc)
    return reason if isinstance(exc, SearchProviderError) else f"Search failed: {reason}"


class WebSearchRequest(BaseModel):
    query: str
    max_results: int = 5


class WebServiceKeyRequest(BaseModel):
    service: str
    key: str = Field("", max_length=4096)
    from_environment: bool = False


class WebFetchRequest(BaseModel):
    url: str
    max_chars: int = 8000


class WebRetrieveRequest(BaseModel):
    query: str
    first_source: int = Field(1, ge=1)


#: Lookup keys a request may list as already run or put off.
_MAX_KEYS = 1000


class WebLookupsRequest(BaseModel):
    calls: list[dict] = Field(max_length=10_000)
    first_source: int = Field(1, ge=1)
    seen: list[str] = Field(default_factory=list, max_length=_MAX_KEYS)
    put_off: list[str] = Field(default_factory=list, max_length=_MAX_KEYS)
    limit: Optional[int] = Field(None, ge=0)


@_router.post("/api/web/retrieve")
@route_errors({
    UnresolvableHost: lambda e: (502, f"Retrieval failed: {_reason(e)}"),
    NetworkPolicyError: 403,
    Exception: lambda e: (502, f"Retrieval failed: {_reason(e)}"),
})
async def web_retrieve_endpoint(req: WebRetrieveRequest, request: Request):
    """Search *query*, read the top result pages and return the evidence
    bundle (``EvidenceBundle.to_dict()`` plus ``prompt_text``), every prose
    field defanged and declared in ``untrusted_fields``. A provider failure
    is reported inside the bundle (``search_status``, ``grounding``
    ``failed``); a policy refusal is 403. When the client goes away, no
    further request is sent for it and an empty body is returned."""
    from localm import netpolicy
    from localm.debuglog import logger
    from localm.inference.http_server import _resolve_disconnect_poll
    from localm.web_retrieval import retrieve
    if not req.query.strip():
        raise HTTPException(400, "Empty query")
    logger.info("web retrieve: %d-char query", len(req.query))
    loop = asyncio.get_running_loop()
    cancel = threading.Event()

    def _retrieve() -> Optional[dict]:
        try:
            bundle = retrieve(req.query, cancelled=cancel.is_set)
        except netpolicy.RequestCancelled:
            return None
        bundle.renumber(req.first_source)
        return _neutralise_bundle(bundle)

    # The retrieval and the defanging of its text both run in the executor.
    future = loop.run_in_executor(get_plugin_executor(), _retrieve)
    gone = _resolve_disconnect_poll(request)
    try:
        while not future.done():
            if gone is not None and await gone():
                cancel.set()
                break
            await asyncio.wait({future}, timeout=0.1)
        bundle_dict = await future
    finally:
        cancel.set()
    if bundle_dict is None:
        logger.info("web retrieve: the client went away, the search was stopped")
        return {}
    logger.info("web retrieve: status=%s, sources=%d, chunks=%d",
                bundle_dict.get("search_status"),
                len(bundle_dict.get("sources", [])),
                len(bundle_dict.get("chunks", [])))
    return bundle_dict


def _outcome_event(outcome) -> dict:
    """The tool-event fields for one lookup outcome (``batch.LookupOutcome``),
    in the shape the GUI stores (``chat.js``, Tool events): every prose field
    from the network defanged, times in milliseconds."""
    from localm.web_retrieval import batch
    lk = outcome.lookup
    ev: dict = {"tool": "search" if lk.name == batch.SEARCH else "fetch",
                "status": outcome.status, "attempts": outcome.attempts}
    if lk.name == batch.SEARCH:
        ev["query"] = lk.target
    else:
        ev["url"] = lk.target
    if outcome.started_at:
        ev["started_at"] = int(outcome.started_at * 1000)
        ev["finished_at"] = int(outcome.finished_at * 1000)
    if outcome.first_error:
        ev["first_error"] = neutralise(outcome.first_error)
    if outcome.status == batch.DONE and outcome.bundle is not None:
        data = _neutralise_bundle(outcome.bundle)
        data.pop("query", None)
        data.pop("untrusted_fields", None)
        ev.update(data)
    elif outcome.status == batch.DONE:
        ev["page"] = {"url": outcome.final_url, "text": neutralise(outcome.text),
                      "truncated": outcome.truncated}
    else:
        ev["error"] = neutralise(outcome.error)
        ev["refused"] = outcome.refused
        if outcome.bundle is not None and outcome.bundle.notice is not None:
            ev["notice"] = outcome.bundle.notice.to_dict()
        if outcome.extra.get("reply_cap"):
            ev["reply_cap"] = batch.MAX_LOOKUPS
    return ev


@_router.post("/api/web/lookups")
async def web_lookups_endpoint(req: WebLookupsRequest):
    """Run every lookup *calls* ask for (``batch.expand_calls``) at the same
    time and stream server-sent events: ``lookups`` (index, tool and query
    or URL of each, in call order), ``start`` (a lookup began), ``result``
    (a lookup ended: its tool-event fields, see ``_outcome_event``) and
    finally ``end`` with the next free source number, or ``error``. Sources
    are numbered from *first_source* on; *seen* holds the keys
    (``Lookup.key``) of lookups already run for this message, *put_off*
    those deferred earlier and *limit* the lookups this request may still
    start. Closing the stream stops the batch: lookups that have not started
    never start and the running ones send nothing more. Only the first
    ``batch.MAX_LOOKUPS`` lookups run. 403 with network access off, 400 with
    no question or URL."""
    from localm import netpolicy
    from localm.debuglog import logger
    from localm.web_retrieval import batch
    if netpolicy.network_mode() == "off":
        raise HTTPException(403, netpolicy.off_refusal())
    lookups = batch.expand_calls(req.calls)
    if not lookups:
        raise HTTPException(400, "No search question or URL in the calls")
    logger.info("web lookups: %d lookup(s)", len(lookups))
    loop = asyncio.get_running_loop()
    events: asyncio.Queue = asyncio.Queue()
    cancel = threading.Event()

    def put(ev: dict) -> None:
        loop.call_soon_threadsafe(events.put_nowait, ev)

    def work() -> None:
        try:
            _, next_source = batch.run_lookups(
                lookups, first_source=req.first_source, seen=set(req.seen),
                put_off=set(req.put_off), limit=req.limit, cancel=cancel,
                on_start=lambda i, _lk: put({"type": "start", "index": i,
                                             "started_at": int(time.time() * 1000)}),
                on_done=lambda i, out: put({"type": "result", "index": i,
                                            "result": _outcome_event(out)}))
            put({"type": "end", "next_source": next_source})
        except Exception as exc:
            logger.warning("web lookups: the batch failed (%s)", type(exc).__name__)
            put({"type": "error", "detail": neutralise(str(exc)) or type(exc).__name__})

    loop.run_in_executor(get_plugin_executor(), work)

    async def _stream():
        try:
            listed = [{"index": i, "tool": "search" if lk.name == batch.SEARCH else "fetch",
                       ("query" if lk.name == batch.SEARCH else "url"): lk.target}
                      for i, lk in enumerate(lookups)]
            yield f"data: {json.dumps({'type': 'lookups', 'lookups': listed})}\n\n"
            while True:
                ev = await events.get()
                yield f"data: {json.dumps(ev)}\n\n"
                if ev["type"] in ("end", "error"):
                    return
        finally:
            cancel.set()

    return StreamingResponse(_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@_router.post("/api/web/search")
@route_errors({
    UnresolvableHost: lambda e: (502, _search_detail(e)),
    NetworkPolicyError: 403,
    Exception: lambda e: (502, _search_detail(e)),
})
async def web_search_endpoint(req: WebSearchRequest):
    """Search and return ``{"query", "results", "notice"}``: titles, addresses
    and snippets, no page is read. ``notice`` says who answered and who else got
    the search words (``SearchNotice.to_dict``), or is None for a search at the
    configured SearXNG instance."""
    from localm.debuglog import logger
    from localm.web_retrieval.providers import search_addresses
    if not req.query.strip():
        raise HTTPException(400, "Empty query")
    logger.info("web search: %d-char query (max_results=%d)",
                len(req.query), req.max_results)
    loop = asyncio.get_running_loop()
    # Defanging runs INSIDE the executor with the search itself: it is unbounded
    # CPU over remote-controlled text and must not run on the event loop.
    def _search_and_defang():
        found, notice = search_addresses(req.query, req.max_results)
        return (_neutralise_results([r.to_legacy() for r in found]),
                notice.to_dict() if notice is not None else None)

    results, notice = await loop.run_in_executor(
        get_plugin_executor(), _search_and_defang)
    logger.info("web search: returned %d result(s)", len(results))
    return {"query": req.query, "results": results, "notice": notice}


#: The question a key is tried with.
_KEY_TEST_WORDS = "Wikipedia"


def _is_owner(request: Request) -> bool:
    return bool(_host is not None and _host.caller_is_owner(request))


@_router.get("/api/web/services")
def web_services_endpoint(request: Request):
    """Who gets the search words: ``own_server`` (a SearXNG address is set and
    is the only one asked), ``net_off`` (network access is off), ``chosen`` (a
    choice of services was made), ``services`` (those switched on that a search
    can ask, or, without a choice, those "Allow" would switch on), each with
    ``id``, ``label`` and ``words`` (what the company may do with the words),
    ``needs_key`` (the labels of those switched on whose key is missing),
    ``wikipedia``, and ``can_change`` (the caller is the owner). Names only: no
    address and no key.

    The owner also gets ``order`` (the saved ids, in order), ``own_address``
    (the SearXNG address, or "") and ``all``: every service with ``id``,
    ``label``, ``words``, ``takes_key``, ``needs_key``, ``key`` (``stored``,
    ``env``, ``unreadable`` or ""), ``key_setting`` (the setting that holds the
    key), ``key_variable`` (the environment variable it can stand in) and
    ``key_page`` (where a key is made). No key is in the answer."""
    from localm import netpolicy
    from localm.model_source_credentials import (credential_variable,
                                                 get_credential_source,
                                                 stored_credential)
    from localm.web_retrieval import providers, services
    cfg = netpolicy._config()
    chosen = providers.chosen_services(cfg)
    ids = chosen or [*services.NO_ACCOUNT, services.WIKIPEDIA]
    listed = [s for s in map(services.SERVICES.get, ids) if s is not None]
    no_key = [s.label for s in listed
              if s.needs_key and not stored_credential(s.key or "")]
    answer = {"own_server": bool(cfg.get("net_search_url")),
              "net_off": netpolicy.network_mode() == "off",
              "chosen": bool(chosen),
              "services": [{"id": s.id, "label": s.label, "words": s.words}
                           for s in listed if s.label not in no_key],
              "needs_key": no_key,
              "wikipedia": services.WIKIPEDIA in ids,
              "can_change": _is_owner(request)}
    if answer["can_change"]:
        answer["order"] = chosen
        answer["own_address"] = str(cfg.get("net_search_url") or "")
        answer["all"] = [
            {"id": s.id, "label": s.label, "words": s.words,
             "takes_key": s.key is not None, "needs_key": s.needs_key,
             "key": (get_credential_source(s.key) or "") if s.key else "",
             "key_setting": s.key or "",
             "key_variable": credential_variable(s.key) if s.key else "",
             "key_page": s.key_page}
            for s in services.SERVICES.values()]
    return answer


@_router.post("/api/web/services/key")
async def web_service_key_endpoint(req: WebServiceKeyRequest, request: Request):
    """Try *key* (with *from_environment*, the one in the service's environment
    variable) at *service* with one harmless search and save it when the service
    accepts it. Returns ``{"ok", "reason"}``; ``reason`` is one of
    ``services.REASONS`` when it did not. 403 for a caller who is not the
    owner and with network access off, 400 for a service that takes no key or
    a key that cannot be one."""
    from localm import netpolicy
    from localm.config import ConfigUnreadable
    from localm.model_source_credentials import (environment_credential,
                                                 provider_key_problem,
                                                 remember_secret, set_credentials)
    from localm.web_retrieval import providers, services
    if not _is_owner(request):
        raise HTTPException(403, "Only the owner can change search services.")
    if netpolicy.network_mode() == "off":
        raise HTTPException(403, netpolicy.off_refusal())
    service = services.SERVICES.get(req.service)
    if service is None or service.key is None:
        raise HTTPException(400, "This service takes no key.")
    credential = service.key
    key = (environment_credential(credential) or "" if req.from_environment
           else req.key.strip())
    remember_secret(key)
    problem = "the key is empty" if not key else provider_key_problem(key)
    if problem:
        raise HTTPException(400, problem)

    def _try_and_save() -> dict:
        reason = providers.try_key(service, key, _KEY_TEST_WORDS)
        if reason:
            return {"ok": False, "reason": reason}
        warnings = set_credentials({credential: key})
        return {"ok": True, "reason": "", "warnings": warnings}

    loop = asyncio.get_running_loop()
    try:
        return await loop.run_in_executor(get_plugin_executor(), _try_and_save)
    except ConfigUnreadable as exc:
        raise HTTPException(503, str(exc)) from exc


@_router.post("/api/web/fetch")
@route_errors({
    UnresolvableHost: lambda e: (502, f"Fetch failed: {_reason(e)}"),
    NetworkPolicyError: 403,
    Exception: lambda e: (502, f"Fetch failed: {_reason(e)}"),
})
async def web_fetch_endpoint(req: WebFetchRequest):
    from localm.debuglog import logger
    from localm.netpolicy import fetch_text
    max_chars = max(500, min(req.max_chars, 60_000))
    logger.info("web fetch: %d-char url (max_chars=%d)", len(req.url), max_chars)

    def _fetch_and_defang():
        # neutralise() runs in the SAME executor call as the fetch: both the URL
        # and the bytes are attacker-controlled, and defanging is unbounded CPU
        # over that text.
        final_url, text = fetch_text(req.url)
        return final_url, neutralise(text[:max_chars]), len(text) > max_chars

    loop = asyncio.get_running_loop()
    try:
        final_url, text, truncated = await loop.run_in_executor(
            get_plugin_executor(), _fetch_and_defang)
    except NetworkPolicyError as exc:
        if not isinstance(exc, UnresolvableHost):
            raise
        logger.info("web fetch: host did not resolve")
        raise HTTPException(
            502, f"Fetch failed: {_reason(exc, req.url)}") from exc
    except Exception as exc:
        logger.info("web fetch: failed (%s)", type(exc).__name__)
        raise HTTPException(
            502, f"Fetch failed: {_reason(exc, req.url)}") from exc
    logger.info("web fetch: retrieved %d chars (truncated=%s)", len(text), truncated)
    return {"url": final_url, "text": text, "truncated": truncated,
            "untrusted_fields": list(_UNTRUSTED_FETCH_FIELDS)}


_host = None


def register(host) -> None:
    global _host
    _host = host
    host.mount_router(_router)


def unregister() -> None:
    global _host
    _host = None
