# SPDX-License-Identifier: AGPL-3.0-or-later
"""A configured SearXNG instance is repaired (URL normalised, HTML results
when JSON is refused) and never swapped for a public service; its spacing, the
network being off, and what the coder's privacy lines name. Every request goes
through the real policy check and the ``_session_for`` transport seam
(``Transport``). The search services themselves: ``test_web_service_chain``.
"""

from __future__ import annotations

import threading
import time

import pytest

from localm import netpolicy
from localm.web_retrieval import SearXNGProvider, retrieve
from localm.web_retrieval import providers
from tests._web_retrieval_fixtures import (
    FakeResponse,
    Transport,
    allow_public,
    serve,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)


def _ok(text: str) -> FakeResponse:
    return FakeResponse(headers={"Content-Type": "text/html"}, text=text)


def _raise(exc_factory):
    return lambda url, **kw: (_ for _ in ()).throw(exc_factory())


def _reset():
    import requests
    import urllib3.exceptions
    return requests.ConnectionError(urllib3.exceptions.ProtocolError(
        "Connection aborted.", ConnectionResetError(10054, "reset")))


ROW = ("Matlan1/localm", "https://github.com/Matlan1/localm", "localm repo")


class TestNoResultsVersusUnreadable:
    def test_searxng_html_no_results_message_is_empty(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)

        def answer(url, **kw):
            if "format=json" in url:
                return FakeResponse(status=403, text="Forbidden")
            return _ok('<main><div id="urls" role="main">'
                       '<div class="dialog-error-block" role="alert"><p>'
                       "<strong>Sorry!</strong></p><p>No results were found. "
                       "You can try to:</p></div></div></main>")
        t.route("GET", "https://searx.example/search?*", answer)
        b = retrieve("q")
        assert b.search_status == "empty"

    def test_searxng_json_no_results_with_failed_engines_fails(self,
                                                              monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)
        t.route("GET", "https://searx.example/search?*", FakeResponse(
            json_body={"results": [], "unresponsive_engines": [
                ["google", "timeout"], ["duckduckgo", "Suspended: CAPTCHA"]]}))
        b = retrieve("q")
        assert b.search_status == "failed"
        assert b.search_error == (
            "The search backend set in Settings > Server & network (searx.example) "
            "returned no results, and these of its search engines failed: "
            "google (timeout), duckduckgo (Suspended: CAPTCHA).")

    def test_searxng_json_results_with_some_failed_engines_are_kept(
            self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)
        t.route("GET", "https://searx.example/search?*", FakeResponse(
            json_body={"results": [{"title": "T", "url": ROW[1],
                                    "content": "c"}],
                       "unresponsive_engines": [["google", "timeout"]]}))
        b = retrieve("q", fetch_top=0)
        assert b.search_status == "ok"

    def test_searxng_html_no_results_with_engine_errors_fails(self,
                                                              monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)

        def answer(url, **kw):
            if "format=json" in url:
                return FakeResponse(status=403, text="Forbidden")
            return _ok('<main><div id="urls" role="main">'
                       '<div class="dialog-error-block" role="alert"><p>'
                       "<strong>Sorry!</strong></p></div></div>"
                       '<table class="engine-stats"><tr>'
                       '<td class="engine-name"><a href="/stats">google</a>'
                       '</td><td class="response-error">timeout</td></tr><tr>'
                       '<td class="engine-name"><a href="/stats">bing</a></td>'
                       '<td class="response-error">CAPTCHA</td></tr></table>'
                       "</main>")
        t.route("GET", "https://searx.example/search?*", answer)
        b = retrieve("q")
        assert b.search_status == "failed"
        assert b.search_error == (
            "The search backend set in Settings > Server & network (searx.example) "
            "returned no results, and 2 of its search engines reported an "
            "error.")

    def test_searxng_html_keeps_results_on_any_host(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)

        def answer(url, **kw):
            if "format=json" in url:
                return FakeResponse(status=403, text="Forbidden")
            return _ok('<main><article class="result"><h3>'
                       '<a href="https://duckduckgo.com/about">About '
                       "DuckDuckGo</a></h3></article></main>")
        t.route("GET", "https://searx.example/search?*", answer)
        out = SearXNGProvider("https://searx.example").search("q", 5)
        assert [r.url for r in out] == ["https://duckduckgo.com/about"]

    def test_searxng_html_without_results_or_message_fails(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)

        def answer(url, **kw):
            if "format=json" in url:
                return FakeResponse(status=403, text="Forbidden")
            return _ok("<main><p>a theme localm does not know</p></main>")
        t.route("GET", "https://searx.example/search?*", answer)
        b = retrieve("q")
        assert b.search_status == "failed"
        assert b.search_error == (
            "The search backend set in Settings > Server & network (searx.example) "
            "answered with a page localm could not read results from.")
        assert all("searx.example" in u for u in t.urls())


class TestPacing:
    def test_pacing_one_service_does_not_hold_up_another(self, monkeypatch):
        entered, release = threading.Event(), threading.Event()
        monkeypatch.setattr(providers, "_last_request", {})

        def blocking_sleep(seconds):
            entered.set()
            release.wait(5)
        monkeypatch.setattr(providers, "_sleep", blocking_sleep)
        providers._pace("one", "one.example")
        waiter = threading.Thread(target=providers._pace,
                                  args=("one", "one.example"))
        waiter.start()
        try:
            assert entered.wait(2)
            started = time.monotonic()
            providers._pace("two", "two.example")
            assert time.monotonic() - started < 1.0
        finally:
            release.set()
            waiter.join(5)


class TestPolicy:
    def test_network_off_refuses_before_any_request(self, monkeypatch):
        allow_public(monkeypatch, net_mode="off")
        t = Transport().install(monkeypatch)
        with pytest.raises(netpolicy.NetworkPolicyError) as info:
            retrieve("q")
        assert info.value.off is True
        assert t.calls == []

class TestConfiguredSearXNG:
    def test_failure_never_reaches_a_public_service(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)
        t.route("GET", "https://searx.example/search?*", _raise(_reset))
        b = retrieve("q")
        assert b.search_status == "failed"
        assert b.search_error == ("The search backend set in Settings > "
                                  "Server & network failed: searx.example closed the "
                                  "connection before answering.")
        assert all("searx.example" in u for u in t.urls())

    def test_json_refused_reads_the_html_results(self, monkeypatch):
        allow_public(monkeypatch, net_search_url="https://searx.example")
        t = Transport().install(monkeypatch)

        def answer(url, **kw):
            if "format=json" in url:
                return FakeResponse(status=403, text="Forbidden")
            return _ok(
                '<main><article class="result result-default category-general">'
                '<a href="https://github.com/Matlan1/localm" class="url_header">'
                '<div class="url_wrapper">github.com</div></a>'
                '<h3><a href="https://github.com/Matlan1/localm">Matlan1/localm'
                "</a></h3><p class=\"content\">localm repo</p></article>"
                '<article class="result result-default">'
                '<h3><a href="https://pypi.org/project/localm/">PyPI</a></h3>'
                '<p class="content empty_element">This site did not provide any '
                "description.</p></article></main>")
        t.route("GET", "https://searx.example/search?*", answer)
        out = SearXNGProvider("https://searx.example").search("q", 5)
        assert [(r.title, r.url, r.snippet) for r in out] == [
            ("Matlan1/localm", "https://github.com/Matlan1/localm",
             "localm repo"),
            ("PyPI", "https://pypi.org/project/localm/", "")]
        assert len(t.urls("GET")) == 2

    @pytest.mark.parametrize("configured", [
        "https://searx.example/search?q=old",
        "https://searx.example/search/",
        "https://searx.example/#top",
        "https://searx.example//",
    ])
    def test_configured_url_is_normalised(self, monkeypatch, configured):
        allow_public(monkeypatch, net_search_url=configured)
        t = Transport().install(monkeypatch)
        t.route("GET", "https://searx.example/search?*", FakeResponse(
            json_body={"results": [{"title": "T", "url": ROW[1],
                                    "content": "c"}]}))
        b = retrieve("hello", fetch_top=0)
        assert b.search_status == "ok"
        assert t.urls("GET")[0].startswith("https://searx.example/search?q=hello")


class TestPrivacyEcho:
    def test_coder_web_search_names_every_service_asked(self, monkeypatch,
                                                        capsys, tmp_path):
        from localm.plugins.coder.tools.web import tool_web_search
        allow_public(monkeypatch, web_search_services=["keenable", "parallel"])
        t = Transport().install(monkeypatch)
        serve(t, "keenable", answer=lambda kw: FakeResponse(status=500))
        serve(t, "parallel", [ROW])
        t.route("GET", ROW[1], _ok("<html><body><main><p>"
                                   + "localm is a local tool. " * 20
                                   + "</p></main></body></html>"))
        t.route("GET", "https://raw.githubusercontent.com/*",
                FakeResponse(status=404))
        t.route("GET", "https://api.github.com/*", FakeResponse(status=404))
        tool_web_search(tmp_path, "localm", max_results=1, _privacy=True)
        err = capsys.readouterr().err
        assert ("[localm privacy] web_search endpoint: "
                "https://api.keenable.ai/v1/search/public") in err
        assert ("[localm privacy] web_search endpoint: "
                "https://mcp.parallel.ai/mcp") in err
