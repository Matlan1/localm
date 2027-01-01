# SPDX-License-Identifier: AGPL-3.0-or-later
"""Network tools: ``fetch_url`` (one page through localm.netpolicy) and
``web_search`` (the shared localm.web_retrieval controller: search, read the
top result pages, select evidence). Both import lazily inside the call."""

from __future__ import annotations

from pathlib import Path

from localm.console import strip_controls as _strip

from .base import ToolResult, _truncate

def tool_fetch_url(
    cwd: Path,
    url: str,
    max_chars: int = 8000,
    _privacy: bool = False,
    _cancelled=None,
) -> ToolResult:
    """
    Fetch a URL and return its plain-text content (HTML tags stripped).

    Useful for documentation pages, GitHub raw files, Stack Overflow answers,
    and package changelogs.  Content is truncated to ``max_chars`` to avoid
    flooding the context window.

    Routed through localm.netpolicy: net_mode/net_allow/net_deny apply, every
    redirect hop is re-validated, and private/loopback targets are refused
    unless net_allow_private is set.

    In privacy mode (``_privacy=True``) a one-line network audit message is
    emitted to stderr before the request so the user can see outbound URLs,
    one more before each GitHub / Stack Exchange content endpoint it
    requests, and one naming the address the content was read from when it
    differs (a redirect, or a content endpoint).
    """
    import sys as _sys

    from localm import netpolicy
    from localm.netpolicy import NetworkPolicyError, RequestCancelled, fetch_text

    if _privacy:
        print(_strip(f"[localm privacy] fetch_url: {url}"), file=_sys.stderr, flush=True)

    on_endpoint = None
    if _privacy:
        def on_endpoint(endpoint: str) -> None:
            print(_strip(f"[localm privacy] fetch_url endpoint: {endpoint}"),
                  file=_sys.stderr, flush=True)

    try:
        final_url, text = fetch_text(
            url, on_endpoint=on_endpoint,
            **({} if _cancelled is None else {"cancelled": _cancelled}))
    except RequestCancelled:
        return ToolResult.error("Stopped: the run was cancelled before the page was read.")
    except NetworkPolicyError as e:
        return ToolResult.error(netpolicy.told(e))
    except Exception as e:
        from localm.web_retrieval.errors import describe_failure
        return ToolResult.error(
            f"Could not fetch {url}: {describe_failure(e, url)}")

    if _privacy and final_url != url:
        print(_strip(f"[localm privacy] fetch_url read: {final_url}"),
              file=_sys.stderr, flush=True)

    output, trunc = _truncate(text, max_chars)
    return ToolResult(
        ok=True,
        output=f"<url>{final_url}</url>\n<content>\n{output}\n</content>",
        summary=f"fetched {url[:60]} ({len(text):,} chars{', truncated' if trunc else ''})",
        truncated=trunc,
        shown=text if final_url == url else f"{final_url}\n\n{text}",
    )


def tool_web_search(
    cwd: Path,
    query: str,
    max_results: int = 5,
    _privacy: bool = False,
    _cancelled=None,
) -> ToolResult:
    """
    Search the web, read the top result pages and return an evidence bundle:
    a grounding label, the sources labelled S1, S2, ... (title, URL, what
    backs each) and evidence excerpts from the pages that could be read.

    ``max_results`` is the number of search candidates (1..10; the top three
    are read). Use fetch_url to read a page the evidence did not cover.
    Every request goes through localm.netpolicy like fetch_url. A provider
    failure or an empty search is a tool error. In privacy mode
    (``_privacy=True``) the query, every search service and GitHub / Stack
    Exchange content endpoint requested (as it is requested), every
    attempted page read and
    the address a page was read from when it differs are echoed to stderr
    as network audit lines.

    A search through the search services has their notice (who answered, who
    got the search words) on its own line first, a failed one too.

    The evidence text is remote-controlled: the output is built with
    ``untrusted_span``, which neutralises it and records it as an untrusted
    range; the grounding label stays trusted.
    """
    from localm import netpolicy
    from localm.netpolicy import NetworkPolicyError, RequestCancelled
    from localm.textguard import compose, neutralise, untrusted_span
    from localm.web_retrieval import retrieve
    import sys as _sys

    if _privacy:
        print(_strip(f"[localm privacy] web_search: {query}"), file=_sys.stderr, flush=True)

    on_endpoint = None
    if _privacy:
        def on_endpoint(endpoint: str) -> None:
            print(_strip(f"[localm privacy] web_search endpoint: {endpoint}"),
                  file=_sys.stderr, flush=True)

    try:
        bundle = retrieve(query, search_candidates=max_results,
                          on_endpoint=on_endpoint,
                          **({} if _cancelled is None else {"cancelled": _cancelled}))
    except RequestCancelled:
        return ToolResult.error("Stopped: the run was cancelled before the search finished.")
    except NetworkPolicyError as e:
        return ToolResult.error(netpolicy.told(e))
    except Exception as e:
        from localm.web_retrieval.errors import describe_failure
        return ToolResult.error(f"Web search failed: {describe_failure(e)}")

    if _privacy:
        # Every page read the retrieval attempted is an outbound request too.
        for address, final in bundle.page_requests:
            print(_strip(f"[localm privacy] web_search read: {address}"),
                  file=_sys.stderr, flush=True)
            if final and final != address:
                print(_strip(f"[localm privacy] web_search read from: {final}"),
                      file=_sys.stderr, flush=True)

    told = bundle.notice.to_dict() if bundle.notice is not None else None
    notice = told["text"] if told else ""
    if bundle.search_status != "ok":
        error = bundle.search_error or bundle.search_status
        # A failure with no answer at all already reads as the notice does.
        line = f"{notice}\n" if notice and error != notice else ""
        failed = ToolResult.error(f"{line}Web search failed: {neutralise(error)}")
        failed.notice = told
        return failed

    found = ToolResult.success(
        compose(f"{notice}\n" if notice else "",
                f"[{bundle.grounding_summary()}]\n",
                untrusted_span(bundle.to_prompt_text())),
        summary=(f"web_search '{query[:50]}' ({len(bundle.sources)} sources, "
                 f"{bundle.pages_read} pages read, {bundle.grounding})"),
    )
    found.notice = told
    return found
