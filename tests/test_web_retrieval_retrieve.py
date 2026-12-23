# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end retrieval through the real netpolicy path (policy check, pinned
transport seam, redirects, byte cap, charset decoding) with the socket replaced
by a URL-routed double (localm.web_retrieval.retrieve)."""

from __future__ import annotations

import json
import threading
import time

import pytest

from localm import netpolicy
from localm.web_retrieval import (
    GROUNDING_FAILED,
    GROUNDING_PAGE_BACKED,
    GROUNDING_SNIPPET_ONLY,
    SearchResult,
    retrieve,
)
from tests._web_retrieval_fixtures import (
    ANSWER,
    ONE_SERVICE,
    QUERY,
    FakeResponse,
    Transport,
    allow_public,
    html_page,
    html_response,
    nav_heavy_page,
    searx_json,
    serve,
)
from tests._net_config import set_config

_LONG = " ".join(f"Sentence number {i} about the visit." for i in range(15))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)


def _page(text: str, title: str = "Page") -> str:
    return html_page(f"<main><h1>{title}</h1><p>{text}</p></main>", title=title)


def _search_route(t: Transport, rows) -> None:
    """The one search service of ``ONE_SERVICE`` answers *rows*."""
    serve(t, "keenable", rows)


class _StubProvider:
    name = "stub"

    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, max_results):
        self.calls.append((query, max_results))
        return list(self.results)


class TestEvidenceStatesAndDuplicates:
    """Acceptance: a failed top result and a duplicate URL produce per-source
    status, no duplicate entries, and the retrieval does not fail."""

    @pytest.fixture
    def bundle(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [
            ("Broken", "https://a.example/down", "Snippet for the broken page"),
            ("Good B", "https://b.example/page", "Snippet B"),
            ("Dup of B", "http://www.b.example/page/?utm_source=x", "Snippet B2"),
            ("Good C", "https://c.example/page", "Snippet C"),
            ("Skipped D", "https://d.example/", "Snippet D"),
            ("Skipped E", "https://e.example/", ""),
        ])
        t.route("GET", "https://a.example/down", FakeResponse(status=503))
        t.route("GET", "https://b.example/page",
                html_response(_page(f"{_LONG} {ANSWER}", "Page B")))
        t.route("GET", "https://c.example/page",
                html_response(_page(_LONG, "Page C")))
        b = retrieve(QUERY)
        b._transport = t
        return b

    def test_sources_ids_ranks_and_no_duplicates(self, bundle):
        assert [s.id for s in bundle.sources] == ["S1", "S2", "S3", "S4", "S5"]
        assert [s.provider_rank for s in bundle.sources] == [1, 2, 4, 5, 6]
        assert len({s.canonical_url for s in bundle.sources}) == 5
        assert all("www.b.example" not in s.url for s in bundle.sources)

    def test_per_source_status_and_grounding(self, bundle):
        s1, s2, s3, s4, s5 = bundle.sources
        assert (s1.retrieval_status, s1.grounding) == ("failed", GROUNDING_SNIPPET_ONLY)
        assert "HTTP 503" in s1.error
        assert (s2.retrieval_status, s2.grounding) == ("fetched", GROUNDING_PAGE_BACKED)
        assert (s3.retrieval_status, s3.grounding) == ("fetched", GROUNDING_PAGE_BACKED)
        assert (s4.retrieval_status, s4.grounding) == ("skipped", GROUNDING_SNIPPET_ONLY)
        assert (s5.retrieval_status, s5.grounding) == ("skipped", GROUNDING_FAILED)
        assert s2.final_url == "https://b.example/page"
        assert s2.region == "main" and s2.text_chars > 0
        assert s4.final_url is None

    def test_only_the_top_three_were_fetched(self, bundle):
        assert sorted(bundle._transport.urls("GET")) == [
            "https://a.example/down", "https://b.example/page",
            "https://c.example/page"]

    def test_bundle_is_page_backed_with_the_answer(self, bundle):
        assert bundle.search_status == "ok"
        assert bundle.grounding == GROUNDING_PAGE_BACKED
        assert bundle.page_backed is True
        assert ANSWER in bundle.evidence_text()
        assert any(c.source_id == "S2" and ANSWER in c.text for c in bundle.chunks)

    def test_failed_source_keeps_its_snippet_as_evidence(self, bundle):
        s1 = bundle.chunks_for("S1")
        assert len(s1) == 1 and s1[0].kind == "snippet"
        assert s1[0].text == "Snippet for the broken page"

    def test_budget_caps_hold(self, bundle):
        assert bundle.total_chars <= bundle.budget_chars
        for s in bundle.sources:
            assert sum(len(c.text) for c in bundle.chunks_for(s.id)) <= \
                bundle.per_source_cap_chars

    def test_to_dict_is_json_serialisable_and_complete(self, bundle):
        d = json.loads(json.dumps(bundle.to_dict()))
        assert d["grounding"] == GROUNDING_PAGE_BACKED
        assert [s["id"] for s in d["sources"]] == ["S1", "S2", "S3", "S4", "S5"]
        assert d["sources"][0]["error"] == "a.example had a server error, HTTP 503"
        assert d["chunks"] and {"source_id", "text", "score", "offset", "kind"} \
            <= set(d["chunks"][0])

    def test_prompt_text_names_sources_and_states(self, bundle):
        text = bundle.to_prompt_text()
        assert text.startswith("Grounding: page-backed: 2 of 5 sources read\n")
        assert ("[S1] Broken - https://a.example/down (snippet-only, a.example had a "
                "server error, HTTP 503)") in text
        assert "[S2] Good B - https://b.example/page (page-backed)" in text
        assert "[S1 snippet] Snippet for the broken page" in text
        assert "[S2] " in text and ANSWER in text

    def test_grounding_summary_counts_pages_read(self, bundle):
        assert bundle.pages_read == 2
        assert bundle.grounding_summary() == "page-backed: 2 of 5 sources read"
        assert bundle.to_dict()["grounding_summary"] == bundle.grounding_summary()


class TestGroundingSummary:
    """The one-line grounding label every consumer shows: built from states
    and counts only, never from remote text."""

    def test_snippet_only_when_every_read_fails(self):
        provider = _StubProvider([
            SearchResult("A", "https://a.example/", "snippet a", 1, "stub"),
            SearchResult("B", "https://b.example/", "snippet b", 2, "stub"),
        ])

        def down(url, *, timeout):
            raise RuntimeError("HTTP 503")
        b = retrieve(QUERY, provider=provider, fetch=down)
        assert b.grounding == GROUNDING_SNIPPET_ONLY
        assert b.pages_read == 0
        assert b.grounding_summary() == \
            "snippet-only: no page was read, 2 search snippets only"
        assert b.to_prompt_text().startswith(
            "Grounding: snippet-only: no page was read, 2 search snippets only")

    def test_snippet_only_singular(self):
        provider = _StubProvider([
            SearchResult("A", "https://a.example/", "snippet a", 1, "stub")])
        b = retrieve(QUERY, provider=provider, fetch_top=0)
        assert b.grounding_summary() == \
            "snippet-only: no page was read, 1 search snippet only"

    def test_failed_search_names_the_search_status(self):
        class _Boom:
            name = "stub"

            def search(self, query, max_results):
                raise RuntimeError("rate-limited")
        b = retrieve(QUERY, provider=_Boom())
        assert b.grounding == GROUNDING_FAILED
        assert b.grounding_summary() == "failed: no evidence, search failed"
        assert "rate-limited" not in b.grounding_summary()
        assert b.to_prompt_text().startswith(
            "Grounding: failed: no evidence, search failed\nSearch failed: ")

    def test_empty_search(self):
        b = retrieve(QUERY, provider=_StubProvider([]))
        assert b.grounding_summary() == "failed: no evidence, search empty"

    def test_failed_with_no_snippet_and_no_page(self):
        provider = _StubProvider([
            SearchResult("A", "https://a.example/", "", 1, "stub")])

        def down(url, *, timeout):
            raise RuntimeError("HTTP 503")
        b = retrieve(QUERY, provider=provider, fetch=down)
        assert b.grounding == GROUNDING_FAILED
        assert b.grounding_summary() == "failed: no evidence, no page was read"

    def test_a_page_read_but_unselected_is_not_reported_as_unread(self):
        # A page-backed source whose text won the read but lost the evidence
        # selection (budget exhausted) is still a page that was read.
        from localm.web_retrieval import EvidenceBundle, EvidenceChunk, Source
        b = EvidenceBundle(query=QUERY, provider="stub", search_status="ok")
        b.sources = [
            Source(id="S1", url="https://a.example/", canonical_url="https://a.example/",
                   title="A", snippet="", provider_rank=1, retrieval_status="fetched",
                   grounding=GROUNDING_PAGE_BACKED, final_url="https://a.example/"),
            Source(id="S2", url="https://b.example/", canonical_url="https://b.example/",
                   title="B", snippet="snippet b", provider_rank=2),
        ]
        b.chunks = [EvidenceChunk(source_id="S2", text="snippet b", score=1.0,
                                  offset=0, kind="snippet")]
        assert b.grounding == GROUNDING_SNIPPET_ONLY
        assert b.grounding_summary() == (
            "snippet-only: no page text was selected from the 1 page read, "
            "1 search snippet only")
        b.chunks = []
        assert b.grounding_summary() == (
            "failed: no evidence, no page text was selected from the 1 page read")


class TestWebFunc002EndToEnd:
    """Acceptance: the 7,000-character-chrome reproduction has the answer in
    the evidence bundle."""

    @pytest.mark.parametrize("mode", ["semantic", "menus", "plain"])
    def test_answer_present_in_bundle(self, monkeypatch, mode):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("City guide", "https://city.example/guide", "guide")])
        t.route("GET", "https://city.example/guide",
                html_response(nav_heavy_page(mode)))
        b = retrieve(QUERY)
        assert b.grounding == GROUNDING_PAGE_BACKED
        assert ANSWER in b.evidence_text()
        assert b.total_chars <= b.budget_chars

    def test_legacy_prefix_would_have_missed_it(self):
        legacy = netpolicy.html_to_text(nav_heavy_page("plain"))
        assert ANSWER not in legacy[:6000]
        assert ANSWER in legacy


class TestCharset:
    """Acceptance: text declared as iso-8859-1 round-trips unchanged."""

    def test_iso_8859_1_page_text_reaches_the_bundle(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Linz", "https://linz.example/", "Linz page")])
        markup = html_page(f"<main><p>{_LONG} Grüße aus Linz, {ANSWER}</p></main>",
                           charset="iso-8859-1")
        t.route("GET", "https://linz.example/",
                html_response(markup, charset="iso-8859-1"))
        b = retrieve(QUERY)
        assert "Grüße aus Linz" in b.evidence_text()
        assert "Gr��e" not in b.evidence_text()

    def test_declared_codec_that_is_not_a_text_encoding_falls_back_to_utf8(
            self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Linz", "https://linz.example/", "Linz page")])
        markup = html_page(f"<main><p>{_LONG} Grüße aus Linz. {ANSWER}</p></main>")
        t.route("GET", "https://linz.example/",
                html_response(markup, charset="utf-8",
                              content_type="text/html; charset=base64"))
        b = retrieve(QUERY)
        assert b.sources[0].grounding == GROUNDING_PAGE_BACKED
        assert "Grüße aus Linz" in b.evidence_text()

    def test_meta_charset_used_when_header_has_none(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Linz", "https://linz.example/", "Linz page")])
        markup = html_page(f"<main><p>{_LONG} Grüße aus Linz. {ANSWER}</p></main>",
                           charset="windows-1252")
        t.route("GET", "https://linz.example/",
                html_response(markup, charset="windows-1252",
                              content_type="text/html"))
        b = retrieve(QUERY)
        assert "Grüße aus Linz" in b.evidence_text()


class TestSearchFailures:
    def test_configured_searxng_failure_is_explicit_and_uses_no_service(
            self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)
        t.route("GET", "https://searx.example/search?*",
                lambda url, **kw: (_ for _ in ()).throw(ConnectionError("down")))
        b = retrieve(QUERY)
        assert b.provider == "searxng"
        assert b.search_status == "failed"
        assert b.search_error == ("The search backend set in Settings > "
                                  "Server & network failed: could not connect to "
                                  "searx.example.")
        assert b.sources == [] and b.chunks == []
        assert b.grounding == GROUNDING_FAILED
        assert t.urls("POST") == []
        assert len(t.urls("GET")) == 3
        assert ("Search failed: The search backend set in Settings > Server & network "
                "failed: could not connect to searx.example.") in             b.to_prompt_text()

    def test_searxng_http_error_is_in_the_bundle(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        Transport().install(monkeypatch).route(
            "GET", "https://searx.example/search?*", FakeResponse(status=500))
        b = retrieve(QUERY)
        assert b.search_status == "failed"
        assert b.search_error == ("The search backend set in Settings > "
                                  "Server & network failed: searx.example had a server "
                                  "error, HTTP 500.")

    def test_searxng_empty_results_is_empty_not_failed(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        Transport().install(monkeypatch).route(
            "GET", "https://searx.example/search?*",
            FakeResponse(json_body=searx_json([])))
        b = retrieve(QUERY)
        assert b.search_status == "empty" and b.sources == []
        assert b.grounding == GROUNDING_FAILED

    def test_a_service_that_found_nothing_is_an_empty_search(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        serve(Transport().install(monkeypatch), "keenable", [])
        assert retrieve(QUERY).search_status == "empty"

    def test_an_unreadable_answer_is_not_reported_as_empty(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        serve(Transport().install(monkeypatch), "keenable",
              answer=lambda kw: FakeResponse(text="<html>captcha</html>",
                                             body="<html>captcha</html>"))
        b = retrieve(QUERY)
        assert b.search_status == "failed"
        assert b.search_error == (
            "The search services are busy right now. Try again in a few minutes. "
            "Keenable got your search words.")
    def test_policy_off_raises(self, monkeypatch):
        set_config(monkeypatch, lambda: {"net_mode": "off"})
        with pytest.raises(netpolicy.NetworkPolicyError):
            retrieve(QUERY)

    def test_empty_query_raises(self):
        with pytest.raises(ValueError):
            retrieve("   ", provider=_StubProvider([]))


class TestPageFailures:
    def test_denied_domain_is_a_per_source_policy_failure(self, monkeypatch):
        allow_public(monkeypatch, net_deny=["denied.example"],
                     **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Denied", "https://denied.example/x", "sd"),
                          ("Ok", "https://ok.example/", "so")])
        t.route("GET", "https://ok.example/", html_response(_page(_LONG)))
        b = retrieve(QUERY)
        s1, s2 = b.sources
        assert s1.grounding == GROUNDING_FAILED
        assert s1.error.startswith("refused by policy:") and "deny list" in s1.error
        assert s2.grounding == GROUNDING_PAGE_BACKED
        assert "https://denied.example/x" not in t.urls("GET")

    def test_redirect_into_private_space_is_a_per_source_failure(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Jump", "https://jump.example/", "sj"),
                          ("Ok", "https://ok.example/", "so")])
        t.route("GET", "https://jump.example/",
                FakeResponse(status=302, redirect="http://127.0.0.1/admin"))
        t.route("GET", "https://ok.example/", html_response(_page(_LONG)))
        b = retrieve(QUERY)
        assert b.sources[0].grounding == GROUNDING_SNIPPET_ONLY
        assert "refused by policy" in b.sources[0].error
        assert b.sources[1].grounding == GROUNDING_PAGE_BACKED

    def test_all_reads_fail_is_snippet_only(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("A", "https://a.example/", "snippet a"),
                          ("B", "https://b.example/", "snippet b")])
        t.route("GET", "https://a.example/", FakeResponse(status=500))
        t.route("GET", "https://b.example/",
                lambda url, **kw: (_ for _ in ()).throw(ConnectionResetError(
                    10054, "An existing connection was forcibly closed by the "
                    "remote host")))
        b = retrieve(QUERY)
        assert b.grounding == GROUNDING_SNIPPET_ONLY
        assert b.page_backed is False
        assert all(c.kind == "snippet" for c in b.chunks)
        assert all(s.retrieval_status == "failed" for s in b.sources)
        assert all(s.grounding == GROUNDING_SNIPPET_ONLY for s in b.sources)
        assert b.sources[0].error == "a.example had a server error, HTTP 500"
        assert b.sources[1].error ==             "b.example closed the connection before answering"
        assert t.urls("GET").count("https://a.example/") == 1
        assert t.urls("GET").count("https://b.example/") == 2

    def test_page_without_text_is_snippet_only(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Empty", "https://empty.example/", "the snippet")])
        t.route("GET", "https://empty.example/",
                html_response("<html><body><script>x()</script></body></html>"))
        b = retrieve(QUERY)
        s = b.sources[0]
        assert (s.retrieval_status, s.grounding) == ("fetched", GROUNDING_SNIPPET_ONLY)
        assert s.error == "page had no extractable text"
        assert [c.kind for c in b.chunks] == ["snippet"]

    def test_two_urls_resolving_to_one_final_page_keep_one(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("X", "https://a.example/x", "sx"),
                          ("Y", "https://a.example/y", "sy")])
        final = html_response(_page(f"{_LONG} {ANSWER}"))
        t.route("GET", "https://a.example/x",
                FakeResponse(status=301, redirect="https://a.example/final"))
        t.route("GET", "https://a.example/y",
                FakeResponse(status=302, redirect="https://a.example/final/"))
        t.route("GET", "https://a.example/final", final)
        t.route("GET", "https://a.example/final/", final)
        b = retrieve(QUERY)
        s1, s2 = b.sources
        assert s1.grounding == GROUNDING_PAGE_BACKED
        assert s1.final_url == "https://a.example/final"
        assert (s2.retrieval_status, s2.grounding) == ("duplicate", GROUNDING_SNIPPET_ONLY)
        assert s2.error == "same page as S1"
        assert [c.kind for c in b.chunks_for("S2")] == ["snippet"]
        assert sum(1 for c in b.chunks if c.kind == "page" and ANSWER in c.text) == 1

    def test_straggler_past_deadline_is_failed_not_blocking(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Slow", "https://slow.example/", "ss"),
                          ("Fast", "https://fast.example/", "sf")])

        def slow(url, **kw):
            time.sleep(3.0)
            return html_response(_page(_LONG))
        t.route("GET", "https://slow.example/", slow)
        t.route("GET", "https://fast.example/", html_response(_page(_LONG)))
        started = time.monotonic()
        b = retrieve(QUERY, deadline_seconds=0.4)
        assert time.monotonic() - started < 2.5
        assert b.sources[0].retrieval_status == "failed"
        assert b.sources[0].error ==             "slow.example did not finish loading within 0.4s"
        assert b.sources[1].grounding == GROUNDING_PAGE_BACKED


class TestStaleSnippetVsFreshPage:
    """A provider snippet can be stale (the search index cached it before the
    page changed). Acceptance: once a source's page is actually fetched, its
    evidence comes from the FRESH page text only - the stale snippet is never
    mixed in or left standing as evidence for that source. This is a property
    of retrieve()'s per-source if/(page)/elif(snippet) wiring (retrieve.py),
    not of chunking.select_evidence in isolation, so it is pinned here against
    the real controller rather than by constructing inputs by hand."""

    _STALE_SNIPPET = "Tickets are 12 EUR, on sale now through last spring."
    _FRESH_ANSWER = ("Tickets now cost 18 EUR as of this year; the spring "
                     "discount ended.")

    def test_fresh_page_evidence_replaces_the_stale_snippet(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Tickets", "https://tix.example/", self._STALE_SNIPPET)])
        t.route("GET", "https://tix.example/",
                html_response(_page(f"{_LONG} {self._FRESH_ANSWER}")))
        b = retrieve(QUERY)
        assert b.sources[0].grounding == GROUNDING_PAGE_BACKED
        assert self._FRESH_ANSWER in b.evidence_text()
        assert self._STALE_SNIPPET not in b.evidence_text()
        assert [c.kind for c in b.chunks_for("S1")] == ["page"]

    def test_stale_snippet_still_used_when_the_page_read_fails(self, monkeypatch):
        # The same stale snippet is legitimate evidence once the fresh page
        # could not be read at all - it is the ONLY thing left to show, not a
        # preference over fresher text. The source's read is "failed", while
        # the bundle-level grounding is snippet-only because the text the
        # service sent did make it into evidence.
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Tickets", "https://tix.example/", self._STALE_SNIPPET)])
        t.route("GET", "https://tix.example/", FakeResponse(status=503))
        b = retrieve(QUERY)
        assert b.sources[0].retrieval_status == "failed"
        assert b.grounding == GROUNDING_SNIPPET_ONLY
        assert self._STALE_SNIPPET in b.evidence_text()


class TestConcurrencyAndOptions:
    def test_top_pages_are_read_concurrently(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        urls = [f"https://p{i}.example/" for i in range(3)]
        _search_route(t, [(f"P{i}", u, f"s{i}") for i, u in enumerate(urls)])
        barrier = threading.Barrier(3, timeout=5)

        def gated(url, **kw):
            barrier.wait()
            return html_response(_page(f"{_LONG} Served from {url}."))
        for u in urls:
            t.route("GET", u, gated)
        b = retrieve(QUERY)
        assert [s.grounding for s in b.sources] == [GROUNDING_PAGE_BACKED] * 3

    def test_fetch_top_zero_reads_nothing(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("A", "https://a.example/", "sa")])
        b = retrieve(QUERY, fetch_top=0)
        assert t.urls("GET") == []
        assert b.sources[0].retrieval_status == "skipped"
        assert b.grounding == GROUNDING_SNIPPET_ONLY

    def test_non_html_body_used_verbatim(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("Txt", "https://t.example/notes.txt", "st")])
        t.route("GET", "https://t.example/notes.txt", FakeResponse(
            headers={"Content-Type": "text/plain; charset=utf-8"},
            body=f"  {_LONG}\n{ANSWER}\n"))
        b = retrieve(QUERY)
        assert b.sources[0].region == "text"
        assert b.sources[0].grounding == GROUNDING_PAGE_BACKED
        assert ANSWER in b.evidence_text()

    def test_html_sniffed_when_content_type_missing(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("H", "https://h.example/", "sh")])
        t.route("GET", "https://h.example/",
                FakeResponse(headers={}, body=_page(_LONG)))
        b = retrieve(QUERY)
        assert b.sources[0].region == "main"

    def test_page_title_fills_an_empty_provider_title(self, monkeypatch):
        allow_public(monkeypatch, **ONE_SERVICE)
        t = Transport().install(monkeypatch)
        _search_route(t, [("", "https://a.example/", "sa")])
        t.route("GET", "https://a.example/", html_response(_page(_LONG, "Real Title")))
        assert retrieve(QUERY).sources[0].title == "Real Title"

    def test_bundle_is_not_page_backed_when_no_page_chunk_fits(self):
        provider = _StubProvider([
            SearchResult("A", "https://a.example/", "", 1, "stub"),
            SearchResult("B", "https://b.example/", "x" * 60, 2, "stub"),
        ])

        def fetch(url, *, timeout):
            return url, "text/html", _page(_LONG)
        b = retrieve(QUERY, provider=provider, fetch=fetch, fetch_top=1,
                     budget_chars=100)
        assert b.sources[0].grounding == GROUNDING_PAGE_BACKED
        assert b.chunks_for("S1") == []
        assert [c.kind for c in b.chunks] == ["snippet"]
        assert b.grounding == GROUNDING_SNIPPET_ONLY
        assert b.page_backed is False

    def test_injected_provider_and_fetcher_bypass_nothing_but_the_network(self):
        provider = _StubProvider([
            SearchResult("T", "https://a.example/", "s", 1, "stub")])
        seen = {}

        def fetch(url, *, timeout):
            seen["url"], seen["timeout"] = url, timeout
            return "https://a.example/final", "text/html", _page(_LONG)
        b = retrieve(QUERY, provider=provider, fetch=fetch, fetch_timeout=7,
                     search_candidates=50)
        assert provider.calls == [(QUERY, 10)]
        assert seen == {"url": "https://a.example/", "timeout": 7}
        assert b.provider == "stub"
        assert b.sources[0].final_url == "https://a.example/final"
        assert b.grounding == GROUNDING_PAGE_BACKED
