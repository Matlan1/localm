# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which search service is asked, and when (localm.web_retrieval.providers):
the order, going on after a failure, rests and spacing, the deadline, the
network policy, a configured SearXNG instance, a service that only finds pages,
and Wikipedia. Every request goes through the real policy check and the
``_session_for`` transport seam (``Transport``); no service is contacted, and
the waits run on a virtual clock."""

from __future__ import annotations

import email.utils
import importlib
import json
import ssl
import threading
import time

import pytest
import requests

from localm import netpolicy
from localm.web_retrieval import batch, providers, retrieve, services
from localm.web_retrieval.contracts import (
    FINDER_FETCH_TOP,
    FINDER_READ_DEADLINE,
    SearchProviderError,
)
from localm.web_retrieval.notice import NO_CHOICE_TEXT
from tests._web_retrieval_fixtures import (
    FakeResponse,
    McpStandIn,
    Transport,
    allow_public,
    asked,
    html_page,
    html_response,
    json_response,
    mcp_message,
    parallel_text,
    searx_json,
    serve,
    serve_wikipedia,
    tool_reply,
    wikipedia_page,
)

_retrieve_module = importlib.import_module("localm.web_retrieval.retrieve")

KEY = "test-key-0123456789"
ROWS = [("Orchid care", "https://orchid.example/care", "Repot after flowering.")]
EVERY = ["parallel", "keenable", "exa", "you", "tavily", "brave", "wikipedia"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)


@pytest.fixture
def net(monkeypatch):
    allow_public(monkeypatch)
    return Transport().install(monkeypatch)


class Clock:
    """The providers' clock: it moves only when a test or a wait moves it."""

    def __init__(self):
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch, net):
    value = Clock()
    monkeypatch.setattr(providers, "_clock", value)
    monkeypatch.setattr(providers, "_sleep", value.sleep)
    return value


@pytest.fixture
def release():
    """Set at teardown, so a stand-in that hangs ends."""
    event = threading.Event()
    yield event
    event.set()


def _hang(release):
    def answer(kw):
        release.wait(5)
        raise requests.exceptions.ReadTimeout("read timed out")
    return answer


def _provider(*order, keys=None, **kw):
    stored = keys if keys is not None else {}
    return providers.ServiceSearchProvider(
        list(order), key_of=lambda credential: stored.get(credential), **kw)


def _status(code, headers=None):
    return lambda kw: FakeResponse(status=code, headers=headers)


def _raising(exc):
    def answer(kw):
        raise exc
    return answer


def _search(*order, **kw):
    """One search at *order*: ``(provider, results or the error raised)``."""
    provider = _provider(*order, **kw)
    try:
        return provider, provider.search("orchid", 5)
    except SearchProviderError as exc:
        return provider, exc


def _reasons(provider):
    return [(a["service"], a["reason"], a["got_words"])
            for a in provider.notice.asked]


def _rest_left(service_id, clock):
    turn = providers._turns.get(service_id)
    return max(0.0, turn.rests_until - clock.now) if turn else 0.0


# --------------------------------------------------------------------------- #
#  Order, and no choice                                                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("order", [["you", "parallel"], ["parallel", "you"]])
def test_the_first_service_of_the_choice_that_answers_ends_the_search(net, order):
    serve(net, "parallel", ROWS)
    serve(net, "you", ROWS)
    provider, out = _search(*order)
    assert asked(net) == order[:1]
    assert {r.provider for r in out} == {order[0]}
    assert provider.notice.answered == order[0]
    assert provider.notice.asked == []


def test_the_next_service_is_asked_only_after_the_one_before_ended(net):
    seen = []

    def first(kw):
        time.sleep(0.2)
        seen.append(asked(net))
        return FakeResponse(status=500)

    serve(net, "keenable", answer=first)
    serve(net, "parallel", ROWS)
    _search("keenable", "parallel")
    assert seen == [["keenable"]]
    assert asked(net) == ["keenable", "parallel"]


def test_the_words_go_to_switched_on_services_only(net):
    for service_id in ("parallel", "keenable", "you"):
        serve(net, service_id, ROWS)
    serve(net, "exa", answer=_status(500))
    serve_wikipedia(net, ROWS)
    _provider_, out = _search("exa")
    assert isinstance(out, SearchProviderError)
    assert asked(net) == ["exa"]
    assert {u for u in net.urls()} == {"https://mcp.exa.ai/mcp"}


@pytest.mark.parametrize("order", [None, [], ["nobody"]])
def test_without_a_choice_only_wikipedia_is_asked(net, order):
    serve_wikipedia(net, ROWS)
    provider = providers.ServiceSearchProvider(order)
    out = provider.search("orchid", 5)
    assert [r.provider for r in out] == ["wikipedia"]
    assert asked(net) == ["wikipedia"]
    assert all("en.wikipedia.org" in u for u in net.urls())
    assert provider.notice.chosen is False
    assert provider.notice.text() == NO_CHOICE_TEXT


def test_wikipedia_off_the_list_is_not_asked(net):
    serve(net, "keenable", answer=_status(500))
    serve_wikipedia(net, ROWS)
    _provider_, out = _search("keenable")
    assert isinstance(out, SearchProviderError)
    assert asked(net) == ["keenable"]


def test_the_config_holds_the_choice(net, monkeypatch):
    allow_public(monkeypatch, web_search_services=["you", "nobody", "you"])
    serve(net, "you", ROWS)
    provider = providers.provider_from_config()
    assert provider.notice.services == ["you"]
    assert provider.notice.wikipedia is False


# --------------------------------------------------------------------------- #
#  Going on after a failure                                                   #
# --------------------------------------------------------------------------- #

_REFUSED_CONNECTION = requests.ConnectionError(
    ConnectionRefusedError(10061, "refused"))

# (service, has a key, answer, reason, the service got the words)
_FAILURES = {
    "429": ("keenable", False, _status(429), "busy", True),
    "401 without a key": ("keenable", False, _status(401), "refused", True),
    "401 with a key": ("keenable", True, _status(401), "bad_key", True),
    "403 with a key": ("tavily", True, _status(403), "bad_key", True),
    "422 naming the token": (
        "brave", True,
        lambda kw: FakeResponse(status=422, body="SUBSCRIPTION_TOKEN_INVALID"),
        "bad_key", True),
    "422 about something else": (
        "brave", True,
        lambda kw: FakeResponse(status=422, body="bad count"), "refused", True),
    "402 with a key": ("tavily", True, _status(402), "used_up", True),
    "432 with a key": ("tavily", True, _status(432), "used_up", True),
    "402 without a key": ("keenable", False, _status(402), "busy", True),
    "503": ("keenable", False, _status(503), "busy", True),
    "500": ("keenable", False, _status(500), "refused", True),
    "redirect": ("keenable", False, lambda kw: FakeResponse(
        status=302, redirect="https://elsewhere.example/"), "refused", True),
    "connection refused": ("keenable", False, _raising(_REFUSED_CONNECTION),
                           "unreachable", False),
    "read timeout": ("keenable", False, _raising(
        requests.exceptions.ReadTimeout("read timed out")), "silent", True),
    "certificate refused": ("keenable", False, _raising(
        requests.exceptions.SSLError(ssl.SSLCertVerificationError("bad cert"))),
        "unreachable", False),
    "tls cut off later": ("keenable", False, _raising(
        requests.exceptions.SSLError(ssl.SSLError("bad record"))),
        "unreachable", True),
    "not JSON": ("keenable", False,
                 lambda kw: FakeResponse(body="<html>hello</html>"),
                 "unreadable", True),
    "results not a list": ("keenable", False,
                           lambda kw: json_response({"results": "no"}),
                           "unreadable", True),
    "no usable address": ("keenable", False, lambda kw: json_response(
        {"results": [{"title": "t", "url": "ftp://x.example/"}]}),
        "unreadable", True),
    "tool text not JSON": ("parallel", False,
                           lambda kw: tool_reply("<html>hello</html>"),
                           "unreadable", True),
    "exa text without entries": ("exa", False,
                                 lambda kw: tool_reply("hello there"),
                                 "unreadable", True),
    "isError rate limit": ("you", False, lambda kw: tool_reply(
        "Rate limit reached", is_error=True), "busy", True),
    "isError other": ("you", False, lambda kw: tool_reply(
        "Internal trouble", is_error=True), "refused", True),
    "isError naming the key": ("exa", True, lambda kw: tool_reply(
        "Invalid API key", is_error=True), "bad_key", True),
    "isError naming the credits": ("exa", True, lambda kw: tool_reply(
        "Your credits are exhausted", is_error=True), "used_up", True),
    "rpc error": ("parallel", False, lambda kw: mcp_message(
        {"jsonrpc": "2.0", "id": 2,
         "error": {"code": -32603, "message": "broken"}}), "refused", True),
    "mcp 429": ("exa", False, _status(429), "busy", True),
}


@pytest.mark.parametrize("case", list(_FAILURES))
def test_a_failure_goes_on_to_the_next_service(net, case):
    service_id, keyed, answer, reason, got_words = _FAILURES[case]
    fallback = "you" if service_id != "you" else "parallel"
    serve(net, service_id, answer=answer)
    serve(net, fallback, ROWS)
    keys = {services.SERVICES[service_id].key: KEY} if keyed else {}
    provider, out = _search(service_id, fallback, keys=keys)
    assert [r[:2] for r in _reasons(provider)] == [(service_id, reason)]
    assert _reasons(provider)[0][2] is got_words
    assert provider.notice.answered == fallback
    assert [r.url for r in out] == [ROWS[0][1]]


@pytest.mark.parametrize("service_id", ["keenable", "parallel"])
def test_an_answer_over_the_byte_cap_is_unreadable(net, monkeypatch, service_id):
    monkeypatch.setattr(services, "MAX_RESPONSE_BYTES", 2000)
    big = [("t", "https://a.example/", "x" * 5000)]
    serve(net, service_id, big)
    serve(net, "you", ROWS)
    provider, _out = _search(service_id, "you")
    assert _reasons(provider)[0][:2] == (service_id, "unreadable")
    assert provider.notice.answered == "you"


def test_a_name_that_does_not_resolve_gets_no_words(net, monkeypatch):
    serve(net, "you", ROWS)
    real = netpolicy._session_for

    def session_for(url, **options):
        if "keenable" in url:
            raise netpolicy.UnresolvableHost("Could not resolve it.")
        return real(url, **options)

    monkeypatch.setattr("localm.netpolicy._session_for", session_for)
    provider, _out = _search("keenable", "you")
    assert _reasons(provider) == [("keenable", "unreachable", False)]


@pytest.mark.parametrize("service_id, got_words", [("keenable", True),
                                                   ("parallel", False)])
def test_no_answer_in_time_goes_on(net, monkeypatch, release, service_id,
                                   got_words):
    """The second case hangs while the MCP session is opened, before the
    request with the words."""
    monkeypatch.setattr(providers, "SERVICE_TIMEOUT", 0.3)
    if service_id == "parallel":
        net.route("POST", "https://mcp.parallel.ai/mcp",
                  lambda url, **kw: _hang(release)(kw))
    else:
        serve(net, service_id, answer=_hang(release))
    serve(net, "you", ROWS)
    started = time.monotonic()
    provider, _out = _search(service_id, "you")
    assert time.monotonic() - started < 3.0
    assert _reasons(provider) == [(service_id, "silent", got_words)]
    assert provider.notice.answered == "you"


def test_words_a_service_already_got_are_not_forgotten(net):
    answers = iter([lambda: FakeResponse(status=404),
                    lambda: _raising(_REFUSED_CONNECTION)(None)])
    serve(net, "parallel", answer=lambda kw: next(answers)())
    provider = _provider("parallel")
    with pytest.raises(SearchProviderError):
        provider.search("orchid", 5)
    assert _reasons(provider) == [("parallel", "unreachable", True)]


def test_connecting_ends_before_the_time_of_a_service_does(net):
    serve(net, "keenable", ROWS)
    _provider("keenable").search("orchid", 5)
    connect, read = net.calls[0][2]["timeout"]
    assert 2 * connect < providers.SERVICE_TIMEOUT
    assert read <= providers.SERVICE_TIMEOUT


def test_a_missing_key_passes_a_service_over(net):
    serve(net, "tavily", ROWS)
    serve(net, "you", ROWS)
    provider, _out = _search("tavily", "you")
    assert asked(net) == ["you"]
    assert _reasons(provider) == [("tavily", "no_key", False)]


def test_stopping_a_search_asks_no_further_service(net, release):
    stop = threading.Event()

    def answer(kw):
        stop.set()
        return _hang(release)(kw)

    serve(net, "keenable", answer=answer)
    serve(net, "you", ROWS)
    with pytest.raises(netpolicy.RequestCancelled):
        _provider("keenable", "you").search("q", 5, cancelled=stop.is_set)
    assert asked(net) == ["keenable"]


# --------------------------------------------------------------------------- #
#  Spacing, rests and waiting                                                 #
# --------------------------------------------------------------------------- #

def test_the_gaps_and_times_of_the_plan():
    assert {s.id: s.gap for s in services.SERVICES.values() if s.gap} == {
        "exa": 2.0, "you": 3.0}
    assert (providers.SERVICE_TIMEOUT, providers._SERVICES_BUDGET,
            providers._SEARCH_BUDGET) == (6.0, 24.0, 30.0)
    assert (providers.REST_FIRST, providers.REST_LONGEST) == (5.0, 3600.0)


@pytest.mark.parametrize("service_id, gap", [("exa", 2.0), ("you", 3.0)])
def test_two_searches_at_one_service_are_spaced(net, clock, service_id, gap):
    serve(net, service_id, ROWS)
    _search(service_id)
    clock.now += 0.5
    _search(service_id)
    assert clock.slept == [pytest.approx(gap - 0.5)]
    clock.now += gap
    _search(service_id)
    assert len(clock.slept) == 1


def test_searches_at_the_same_time_get_their_own_turns(net, monkeypatch):
    slept = []
    monkeypatch.setattr(providers, "_clock", lambda: 1000.0)
    monkeypatch.setattr(providers, "_sleep", slept.append)
    serve(net, "exa", ROWS)
    threads = [threading.Thread(target=_search, args=("exa",)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sorted(slept) == [2.0, 4.0]


def test_a_service_asked_too_recently_is_passed_over(net, clock):
    serve(net, "exa", ROWS)
    serve(net, "parallel", ROWS)
    _search("exa", "parallel")
    _search("exa", "parallel")
    assert asked(net) == ["exa", "parallel"]
    assert clock.slept == []


def test_a_failed_service_rests_twice_as_long_each_time_up_to_an_hour(net, clock):
    serve(net, "keenable", answer=_status(500))
    rests = []
    for _ in range(12):
        _search("keenable")
        rests.append(_rest_left("keenable", clock))
        clock.now += rests[-1]
    assert rests == [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 3600, 3600]
    assert len(asked(net)) == 12


def test_a_resting_service_is_passed_over(net, clock):
    serve(net, "keenable", answer=_status(500))
    serve(net, "you", ROWS)
    _search("keenable", "you")
    clock.now += 4
    provider, _out = _search("keenable", "you")
    assert asked(net) == ["keenable", "you", "you"]
    assert provider.notice.answered == "you"


@pytest.mark.parametrize("header, seconds", [
    ("120", 120), ("99999", 3600), ("0", 5), ("soon", 5)])
@pytest.mark.parametrize("status", [429, 503])
def test_a_retry_after_time_counts_instead(net, clock, header, seconds, status):
    serve(net, "keenable", answer=_status(status, {"Retry-After": header}))
    _search("keenable")
    assert _rest_left("keenable", clock) == pytest.approx(seconds)


def test_a_retry_after_date_counts_too(net, clock):
    when = email.utils.formatdate(time.time() + 300, usegmt=True)
    serve(net, "keenable", answer=_status(429, {"Retry-After": when}))
    _search("keenable")
    assert _rest_left("keenable", clock) == pytest.approx(300, abs=3)


def test_an_answer_sets_the_rest_back(net, clock):
    codes = [500, 200, 500]

    def answer(kw):
        code = codes.pop(0)
        return (json_response({"results": []}) if code == 200
                else FakeResponse(status=code))

    serve(net, "keenable", answer=answer)
    _search("keenable")
    clock.now += 5
    _search("keenable")
    _search("keenable")
    assert _rest_left("keenable", clock) == pytest.approx(5)


def _wait(seconds):
    return _status(429, {"Retry-After": str(seconds)})


@pytest.mark.parametrize("second, left", [
    (lambda kw: json_response({"results": []}), 600), (_wait(3600), 3600),
    (_wait(120), 600), (_status(500), 600)],
    ids=["answer", "longer", "shorter", "unnamed"])
def test_a_named_time_outlives_a_search_that_began_with_it(net, clock, second, left):
    both = threading.Barrier(2, timeout=5)
    answers = iter([_wait(600), second])

    def answer(kw):
        mine = next(answers)
        both.wait()
        until = time.monotonic() + 5
        while mine is second and not _rest_left("keenable", clock) \
                and time.monotonic() < until:
            time.sleep(0.01)
        return mine(kw)

    serve(net, "keenable", answer=answer)
    threads = [threading.Thread(target=_search, args=("keenable",))
               for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert len(asked(net)) == 2
    assert _rest_left("keenable", clock) == pytest.approx(left)


def test_a_named_time_replaces_a_short_rest_that_runs(clock):
    began = clock.now
    providers._rest("keenable", "", began, services.ServiceFailure(services.SILENT))
    assert _rest_left("keenable", clock) == pytest.approx(5)
    providers._rest("keenable", "", began,
                    services.ServiceFailure(services.BUSY, 3600))
    assert _rest_left("keenable", clock) == pytest.approx(3600)


def test_failures_of_one_burst_count_once(net, clock):
    both = threading.Barrier(2, timeout=5)

    def answer(kw):
        both.wait()
        return FakeResponse(status=500)

    serve(net, "keenable", answer=answer)
    threads = [threading.Thread(target=_search, args=("keenable",))
               for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert providers._turns["keenable"].failures == 1
    assert _rest_left("keenable", clock) == pytest.approx(5)


def test_when_every_service_rests_the_search_waits_for_the_first_free(net, clock):
    answers = {"keenable": [_status(429, {"Retry-After": "20"})],
               "parallel": [_status(500)]}

    def next_answer(service_id, ok):
        def answer(kw):
            queued = answers[service_id]
            return queued.pop(0)(kw) if queued else ok(kw)
        return answer

    serve(net, "keenable", answer=next_answer("keenable", None))
    serve(net, "parallel", answer=next_answer(
        "parallel", lambda kw: tool_reply(parallel_text(ROWS))))
    _search("keenable", "parallel")
    provider, _out = _search("keenable", "parallel")
    assert clock.slept == [pytest.approx(5)]
    assert provider.notice.answered == "parallel"
    assert asked(net) == ["keenable", "parallel", "parallel"]


@pytest.mark.parametrize("wikipedia", [False, True])
def test_no_wait_reaches_past_the_services_time(net, clock, wikipedia):
    serve(net, "keenable", answer=_status(429, {"Retry-After": "120"}))
    serve_wikipedia(net, ROWS)
    order = ["keenable"] + (["wikipedia"] if wikipedia else [])
    _search(*order)
    before = len(asked(net))
    provider, out = _search(*order)
    assert clock.slept == []
    assert asked(net)[before:] == (["wikipedia"] if wikipedia else [])
    assert _reasons(provider)[0] == ("keenable", "busy", False)
    if wikipedia:
        assert [r.provider for r in out] == ["wikipedia"]
    else:
        assert str(out) == ("The search services are busy right now. Try again "
                            "in a few minutes.")


def test_asking_ends_after_24_seconds_and_wikipedia_gets_the_rest(net, clock):
    timeouts = {}

    def slow(service_id):
        def answer(kw):
            timeouts[service_id] = kw["timeout"][1]
            clock.now += 9
            return FakeResponse(status=500)
        return answer

    for service_id in ("keenable", "tavily", "parallel", "exa"):
        serve(net, service_id, answer=slow(service_id))

    def handler(url, **kw):
        timeouts["wikipedia"] = kw["timeout"][1]
        return json_response({"query": {"pages": [
            wikipedia_page(1, "Orchid", "An orchid.")]}})

    net.route("GET", "https://en.wikipedia.org/w/api.php?*", handler)
    provider, out = _search("keenable", "tavily", "parallel", "exa", "wikipedia",
                            keys={"tavily_api_key": KEY})
    assert asked(net)[:4] == ["keenable", "tavily", "parallel", "wikipedia"]
    assert [timeouts[s] for s in ("keenable", "tavily", "parallel")] == [
        pytest.approx(6, abs=0.5)] * 3
    assert timeouts["wikipedia"] == pytest.approx(3, abs=0.5)
    assert ("exa", "busy", False) in _reasons(provider)
    assert [r.provider for r in out] == ["wikipedia"]


def test_the_last_service_gets_only_the_time_that_is_left(net, clock):
    timeouts = []

    def slow(kw):
        timeouts.append(kw["timeout"][1])
        clock.now += 10
        return FakeResponse(status=500)

    for service_id in ("keenable", "tavily"):
        serve(net, service_id, answer=slow)
    serve(net, "parallel", answer=slow)
    _search("keenable", "tavily", "parallel", keys={"tavily_api_key": KEY})
    assert timeouts == [pytest.approx(6, abs=0.5), pytest.approx(6, abs=0.5),
                        pytest.approx(4, abs=0.5)]


@pytest.mark.parametrize("status", [401, 402])
def test_a_refused_or_used_up_key_rests_until_it_changes(net, clock, status):
    serve(net, "tavily", answer=_status(status))
    keys = {"tavily_api_key": KEY}
    _search("tavily", keys=keys)
    assert _rest_left("tavily", clock) == pytest.approx(3600)
    clock.now += 60
    _search("tavily", keys=keys)
    assert len(asked(net)) == 1
    keys["tavily_api_key"] = "another-key-0123456789"
    _search("tavily", keys=keys)
    assert len(asked(net)) == 2


@pytest.mark.parametrize("status, sentence", [
    (401, "Tavily does not accept your key any more."),
    (402, "Your free searches at Tavily are used up.")])
def test_a_key_that_rests_is_named_in_every_search(net, clock, status, sentence):
    serve(net, "tavily", answer=_status(status))
    serve(net, "keenable", ROWS)
    for asked_so_far in (1, 1):
        provider, out = _search("tavily", "keenable", keys={"tavily_api_key": KEY})
        assert out and asked(net).count("tavily") == asked_so_far
        assert sentence in provider.notice.text()
        clock.now += 60


@pytest.mark.parametrize("case", ["no key", "unreachable", "denied"])
def test_these_failures_cause_no_rest(net, clock, monkeypatch, case):
    if case == "denied":
        allow_public(monkeypatch, net_deny=["keenable.ai"])
    service_id = "tavily" if case == "no key" else "keenable"
    serve(net, service_id, answer=_raising(_REFUSED_CONNECTION))
    provider = _provider(service_id)
    with pytest.raises((SearchProviderError, netpolicy.NetworkPolicyError)):
        provider.search("orchid", 5)
    assert _reasons(provider) == [(service_id, case.replace(" ", "_"), False)]
    assert _rest_left(service_id, clock) == 0


def test_a_stopped_wait_gives_the_turn_back(net, clock):
    serve(net, "exa", ROWS)
    _search("exa")
    with pytest.raises(netpolicy.RequestCancelled):
        _provider("exa").search("q", 5, cancelled=lambda: bool(clock.slept))
    assert providers._turns["exa"].free_at == pytest.approx(1002.0)
    assert asked(net) == ["exa"]


# --------------------------------------------------------------------------- #
#  Finding nothing                                                            #
# --------------------------------------------------------------------------- #

def test_finding_nothing_asks_one_more_service_then_wikipedia(net):
    for service_id in ("keenable", "parallel", "you"):
        serve(net, service_id, [])
    serve_wikipedia(net, ROWS)
    provider, out = _search("keenable", "parallel", "you", "wikipedia")
    assert asked(net) == ["keenable", "parallel", "wikipedia"]
    assert [r.provider for r in out] == ["wikipedia"]
    assert [r for r in _reasons(provider) if r[0] != "wikipedia"] == [
        ("keenable", "nothing", True), ("parallel", "nothing", True)]


def test_the_one_more_service_can_answer(net):
    serve(net, "keenable", [])
    serve(net, "parallel", ROWS)
    provider, _out = _search("keenable", "parallel")
    assert provider.notice.answered == "parallel"


def test_nothing_anywhere_is_an_empty_answer_not_a_failure(net):
    serve(net, "keenable", [])
    serve(net, "you", [])
    assert _provider("keenable", "you").search("q", 5) == []
    bundle = retrieve("q", provider=_provider("keenable", "you"))
    assert bundle.search_status == "empty"


def test_finding_nothing_causes_no_rest(net, clock):
    serve(net, "keenable", [])
    _search("keenable")
    _search("keenable")
    assert asked(net) == ["keenable", "keenable"]


# --------------------------------------------------------------------------- #
#  The network policy                                                         #
# --------------------------------------------------------------------------- #

def test_a_denied_service_is_passed_over_and_gets_no_words(net, monkeypatch):
    allow_public(monkeypatch, net_deny=["keenable.ai"])
    serve(net, "keenable", ROWS)
    serve(net, "you", ROWS)
    provider, _out = _search("keenable", "you")
    assert asked(net) == ["you"]
    assert not [u for u in net.urls() if "keenable" in u]
    assert _reasons(provider) == [("keenable", "denied", False)]
    assert provider.notice.answered == "you"


def test_a_denied_service_is_not_reported_as_requested(net, monkeypatch):
    allow_public(monkeypatch, net_deny=["mcp.parallel.ai"])
    serve(net, "keenable", ROWS)
    seen: list = []
    with providers.observe_requests(seen.append):
        _provider("parallel", "keenable").search("orchid", 5)
    assert seen and not [u for u in seen if "parallel" in u]


def test_a_service_missing_on_the_allow_list_is_named(net, monkeypatch):
    allow_public(monkeypatch, net_allow=["you.com"])
    serve(net, "you", ROWS)
    provider, _out = _search("keenable", "you")
    assert "Your network settings do not allow Keenable." in provider.notice.text()


def test_every_service_denied_is_a_refusal_by_the_policy(net, monkeypatch):
    allow_public(monkeypatch,
                 net_deny=["keenable.ai", "parallel.ai", "wikipedia.org"])
    with pytest.raises(netpolicy.NetworkPolicyError) as info:
        _provider("keenable", "parallel", "wikipedia").search("q", 5)
    assert info.value.off is False
    assert net.calls == []


def test_a_failure_beside_a_denial_is_a_failed_search(net, monkeypatch):
    allow_public(monkeypatch, net_deny=["keenable.ai"])
    serve(net, "you", answer=_status(500))
    _provider_, out = _search("keenable", "you")
    assert isinstance(out, SearchProviderError)


def test_network_access_off_raises_before_any_request(net, monkeypatch):
    allow_public(monkeypatch, net_mode="off")
    provider = _provider(*EVERY, keys={"tavily_api_key": KEY,
                                       "brave_search_api_key": KEY})
    with pytest.raises(netpolicy.NetworkPolicyError) as info:
        provider.search("q", 5)
    assert info.value.off is True
    assert net.calls == []


# --------------------------------------------------------------------------- #
#  A configured SearXNG instance                                              #
# --------------------------------------------------------------------------- #

def _own_server(monkeypatch):
    allow_public(monkeypatch, net_search_url="https://searx.example",
                 web_search_services=EVERY)


def test_with_a_server_address_only_that_server_is_asked(net, monkeypatch):
    _own_server(monkeypatch)
    net.route("GET", "https://searx.example/search?*", FakeResponse(
        json_body=searx_json([("T", "https://a.example/", "c")])))
    found, notice = providers.search_addresses("orchid")
    assert [r.url for r in found] == ["https://a.example/"]
    assert notice is None
    assert retrieve("orchid", fetch_top=0).notice is None
    assert all(u.startswith("https://searx.example/") for u in net.urls())


def test_a_failing_server_is_never_followed_by_wikipedia(net, monkeypatch):
    _own_server(monkeypatch)
    net.route("GET", "https://searx.example/search?*", FakeResponse(status=500))
    bundle = retrieve("orchid")
    assert bundle.search_status == "failed"
    assert net.urls()
    assert all(u.startswith("https://searx.example/") for u in net.urls())


def _lookup_once():
    (outcome,), _next = batch.run_lookups([batch.Lookup(batch.SEARCH, "orchid")])
    return outcome


def test_a_failed_search_through_services_is_run_once(net, monkeypatch):
    allow_public(monkeypatch, web_search_services=["keenable"])
    serve(net, "keenable", answer=_status(500))
    outcome = _lookup_once()
    assert (outcome.status, outcome.attempts) == (batch.FAILED, 1)


def test_a_failed_search_at_the_own_server_is_run_again(net, monkeypatch):
    _own_server(monkeypatch)
    net.route("GET", "https://searx.example/search?*", FakeResponse(status=500))
    outcome = _lookup_once()
    assert (outcome.status, outcome.attempts) == (batch.FAILED, 2)


# --------------------------------------------------------------------------- #
#  A service that only finds pages                                            #
# --------------------------------------------------------------------------- #

_FOUND = [(f"BRAVE-TITLE-{i}", f"https://p{i}.example/", f"BRAVE-TEXT-{i}")
          for i in range(8)]
_PAGE_URLS = [u for _t, u, _x in _FOUND]


def _finder(*order):
    return _provider(*order, keys={"brave_search_api_key": KEY})


def _pages(net, *, unreadable=()):
    for i, url in enumerate(_PAGE_URLS):
        net.route("GET", url, FakeResponse(status=404) if url in unreadable
                  else html_response(html_page(
                      f"<main><p>{'The orchid museum opens daily. ' * 8}"
                      f"Number {i}.</p></main>", title=f"Page {i}")))


def _page_reads(net):
    return sorted(u for u in net.urls("GET") if u in _PAGE_URLS)


def _everything(bundle):
    return json.dumps(bundle.to_dict()) + bundle.to_prompt_text()


def test_a_finders_text_reaches_nothing_and_unread_pages_are_left_out(net):
    serve(net, "brave", _FOUND)
    _pages(net, unreadable={"https://p1.example/"})
    bundle = retrieve("orchid museum", provider=_finder("brave"))
    assert bundle.search_status == "ok"
    assert [s.url for s in bundle.sources] == [
        "https://p0.example/", "https://p2.example/", "https://p3.example/",
        "https://p4.example/"]
    assert [s.id for s in bundle.sources] == ["S1", "S2", "S3", "S4"]
    assert [s.title for s in bundle.sources] == ["Page 0", "Page 2", "Page 3",
                                                 "Page 4"]
    assert {c.source_id for c in bundle.chunks} <= {"S1", "S2", "S3", "S4"}
    assert any("Number 2." in c.text for c in bundle.chunks_for("S2"))
    everything = _everything(bundle)
    assert "BRAVE-" not in everything
    assert "p1.example" not in everything


def test_five_pages_of_a_finder_are_read(net):
    assert FINDER_FETCH_TOP == 5
    serve(net, "brave", _FOUND)
    _pages(net)
    retrieve("orchid museum", provider=_finder("brave"))
    assert _page_reads(net) == _PAGE_URLS[:5]


def test_a_finders_pages_are_waited_for_8_seconds(net, monkeypatch, release):
    assert FINDER_READ_DEADLINE == 8
    monkeypatch.setattr(_retrieve_module, "FINDER_READ_DEADLINE", 0.4)
    serve(net, "brave", _FOUND[:2])
    _pages(net)
    fast = net.routes[("GET", "https://p1.example/")]

    def slow(url, **kw):
        release.wait(4)
        return fast

    net.route("GET", "https://p0.example/", slow)
    started = time.monotonic()
    bundle = retrieve("orchid museum", provider=_finder("brave"))
    assert time.monotonic() - started < 3.0
    assert [s.url for s in bundle.sources] == ["https://p1.example/"]


def test_every_page_request_is_kept_for_the_audit_lines_only(net):
    serve(net, "brave", _FOUND[:3])
    _pages(net, unreadable={"https://p1.example/"})
    bundle = retrieve("orchid museum", provider=_finder("brave"))
    assert sorted(u for u, _final in bundle.page_requests) == _PAGE_URLS[:3]
    assert "p1.example" not in _everything(bundle)


def test_no_page_read_goes_on_to_the_next_service(net):
    serve(net, "brave", _FOUND)
    _pages(net, unreadable=set(_PAGE_URLS))
    serve(net, "keenable", ROWS)
    net.route("GET", ROWS[0][1], FakeResponse(status=404))
    bundle = retrieve("orchid", provider=_finder("brave", "keenable"))
    assert asked(net) == ["brave", "keenable"]
    assert [s.url for s in bundle.sources] == [ROWS[0][1]]
    assert bundle.provider == "keenable"
    assert bundle.notice.answered == "keenable"
    assert bundle.notice.asked == [{"service": "brave", "label": "Brave",
                                    "reason": "no_page", "got_words": True}]
    assert bundle.notice.text() == (
        "Answered by Keenable. LocaLM could not read the pages Brave found. "
        "Brave gave no result; it got your search words too.")
    everything = _everything(bundle)
    assert "BRAVE-" not in everything
    assert not [u for u in _PAGE_URLS if u in everything]


def test_no_page_read_and_no_other_service_is_a_failed_search(net):
    serve(net, "brave", _FOUND)
    _pages(net, unreadable=set(_PAGE_URLS))
    bundle = retrieve("orchid", provider=_finder("brave"))
    assert bundle.search_status == "failed"
    assert bundle.sources == []
    assert "LocaLM could not read the pages Brave found." in bundle.search_error
    assert "p0.example" not in _everything(bundle)


def test_no_page_read_and_the_next_service_denied_is_a_failed_search(net, monkeypatch):
    allow_public(monkeypatch, net_deny=["api.keenable.ai"])
    serve(net, "brave", _FOUND)
    _pages(net, unreadable=set(_PAGE_URLS))
    bundle = retrieve("orchid", provider=_finder("brave", "keenable"))
    assert bundle.search_status == "failed"
    assert [(a["service"], a["reason"], a["got_words"]) for a in bundle.notice.asked] == [
        ("brave", "no_page", True), ("keenable", "denied", False)]


def test_a_finder_is_not_asked_by_a_search_that_reads_no_page(net, monkeypatch):
    allow_public(monkeypatch, web_search_services=["brave", "wikipedia"])
    serve(net, "brave", _FOUND)
    serve_wikipedia(net, ROWS)
    found, notice = providers.search_addresses("orchid")
    assert [r.provider for r in found] == ["wikipedia"]
    assert asked(net) == ["wikipedia"]
    assert notice.only_finders is False


def test_only_a_finder_gives_no_result_and_no_error(net, monkeypatch):
    allow_public(monkeypatch, web_search_services=["brave"])
    serve(net, "brave", _FOUND)
    found, notice = providers.search_addresses("orchid")
    assert found == [] and notice.only_finders is True
    assert net.calls == []


# --------------------------------------------------------------------------- #
#  Wikipedia                                                                  #
# --------------------------------------------------------------------------- #

_ARTICLES = ["Alpha", "Beta", "Gamma"]


def _wikipedia(net, extracts, *, language="en"):
    """A Wikipedia that answers a search with ``extracts["intro"]`` and a
    request for one article with ``extracts[title]`` (a list is used up from
    the front). Returns the parameters of every request."""
    seen = []

    def answer(params):
        seen.append(params)
        if "titles" in params:
            text = extracts.get(params["titles"], "")
            if isinstance(text, list):
                text = text.pop(0) if text else ""
            return json_response({"query": {"pages": [
                wikipedia_page(1, params["titles"], text)]}})
        return json_response({"query": {"pages": [
            wikipedia_page(i, t, extracts["intro"].get(t, ""), language)
            for i, t in reversed(list(enumerate(_ARTICLES, 1)))]}})

    serve_wikipedia(net, language=language, answer=answer)
    return seen


def test_the_best_two_articles_carry_their_whole_text(net):
    seen = _wikipedia(net, {"intro": {t: f"intro {t}" for t in _ARTICLES},
                            "Alpha": "whole Alpha", "Beta": "whole Beta"})
    out = providers.ServiceSearchProvider().search("orchid", 5)
    assert [(r.title, r.text, r.whole_page) for r in out] == [
        ("Alpha", "whole Alpha", True), ("Beta", "whole Beta", True),
        ("Gamma", "intro Gamma", True)]
    assert [p.get("titles") for p in seen] == [None, "Alpha", "Beta"]
    assert seen[0]["exintro"] == "1" and "exintro" not in seen[1]


def test_an_article_without_text_is_asked_for_once_more(net):
    seen = _wikipedia(net, {"intro": {"Alpha": "intro", "Beta": "intro"},
                            "Alpha": "whole", "Beta": "whole",
                            "Gamma": ["second try"]})
    out = providers.ServiceSearchProvider().search("orchid", 5)
    assert out[2].text == "second try"
    assert [p.get("titles") for p in seen].count("Gamma") == 1


def test_an_article_that_stays_empty_is_kept_without_text(net):
    seen = _wikipedia(net, {"intro": {"Alpha": "intro", "Beta": "intro"}})
    out = providers.ServiceSearchProvider().search("orchid", 5)
    assert (out[2].text, out[2].whole_page) == ("", False)
    assert [p.get("titles") for p in seen].count("Gamma") == 1


def test_the_languages_are_asked_in_order_until_one_has_results(net, monkeypatch):
    allow_public(monkeypatch, language="fr")
    for language in ("fr", "en", "es"):
        serve_wikipedia(net, [], language=language)
    serve_wikipedia(net, ROWS, language="de")
    out = providers.provider_from_config().search("orchid", 5)
    hosts = [u.split("/")[2].split(".")[0] for u in net.urls()
             if "gsrsearch=" in u]
    assert hosts == ["fr", "en", "de"]
    assert out[0].url.startswith("https://de.wikipedia.org/")


def test_no_language_with_results_is_an_empty_answer(net):
    for language in ("en", "de", "es", "fr"):
        serve_wikipedia(net, [], language=language)
    assert providers.ServiceSearchProvider(language="en").search("q", 5) == []
    assert asked(net) == ["wikipedia"] * 4


@pytest.mark.parametrize("errors, found", [(1, True), (2, False)])
def test_an_error_reply_from_wikipedia_is_asked_for_once_more(net, errors,
                                                              found):
    replies = []

    def answer(params):
        replies.append(params)
        if len(replies) <= errors:
            return json_response({"error": {"code": "internal_api_error",
                                            "info": "words of the reply"}})
        return json_response({"query": {"pages": [
            wikipedia_page(1, "Orchid", "An orchid.")]}})

    serve_wikipedia(net, answer=answer)
    provider = providers.ServiceSearchProvider()
    if found:
        assert [r.title for r in provider.search("q", 5)] == ["Orchid"]
    else:
        with pytest.raises(SearchProviderError) as info:
            provider.search("q", 5)
        assert "words of the reply" not in str(info.value)
        assert len(replies) == 2
        assert _reasons(provider) == [("wikipedia", "refused", True)]


def test_wikipedia_gets_one_request_at_a_time(net):
    lock = threading.Lock()
    running = []
    most = []

    def answer(params):
        with lock:
            running.append(1)
            most.append(len(running))
        time.sleep(0.05)
        with lock:
            running.pop()
        return json_response({"query": {"pages": [
            wikipedia_page(1, "Orchid", "An orchid.")]}})

    serve_wikipedia(net, answer=answer)
    threads = [threading.Thread(
        target=lambda: providers.ServiceSearchProvider().search("q", 5))
        for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(20)
    assert len(most) >= 3
    assert max(most) == 1


def test_no_whole_text_while_another_waits_for_wikipedia(net, monkeypatch):
    monkeypatch.setattr(services, "_gate", services._Gate())
    services._gate.waiting = 1
    seen = _wikipedia(net, {"intro": {t: f"intro {t}" for t in _ARTICLES}})
    out = providers.ServiceSearchProvider().search("orchid", 5)
    assert [r.text for r in out] == ["intro Alpha", "intro Beta", "intro Gamma"]
    assert len(seen) == 1


def test_a_slow_whole_article_does_not_cost_the_opening_texts(net, monkeypatch, release):
    monkeypatch.setattr(providers, "_SERVICES_BUDGET", 2.6)

    def answer(params):
        if "titles" in params:
            release.wait(6)
        return json_response({"query": {"pages": [
            wikipedia_page(1, "Orchid", "An orchid.")]}})

    serve_wikipedia(net, answer=answer)
    provider = providers.ServiceSearchProvider()
    assert [r.text for r in provider.search("orchid", 5)] == ["An orchid."]
    assert provider.notice.answered == "wikipedia"


def test_a_wikipedia_that_stays_taken_is_busy(net, monkeypatch):
    gate = services._Gate()
    gate._lock.acquire()
    monkeypatch.setattr(services, "_gate", gate)
    monkeypatch.setattr(providers, "_SERVICES_BUDGET", 1.3)
    provider = providers.ServiceSearchProvider()
    with pytest.raises(SearchProviderError) as info:
        provider.search("q", 5)
    assert str(info.value) == (
        "Wikipedia is busy because of other searches of this LocaLM. Try again "
        "in a moment.")
    assert _reasons(provider) == [("wikipedia", "busy", False)]
    assert net.calls == []


# --------------------------------------------------------------------------- #
#  Text a service sent for a page                                             #
# --------------------------------------------------------------------------- #

_SENT = "The orchid museum is large. " * 30 + "ENDMARK orchid museum hours."


def _excerpt_bundle(net, url):
    serve(net, "parallel", [("Museum", url, _SENT)])
    net.route("GET", url, FakeResponse(status=503))
    return retrieve("orchid museum hours", provider=_provider("parallel"))


def test_the_sent_text_stands_in_for_a_page_that_cannot_be_read(net):
    bundle = _excerpt_bundle(net, "https://news.example/a")
    assert "ENDMARK" not in bundle.sources[0].snippet
    assert "ENDMARK" in bundle.evidence_text()
    assert [c.kind for c in bundle.chunks] == ["snippet"] * len(bundle.chunks)


def test_the_sent_text_of_a_denied_address_is_not_used(net, monkeypatch):
    allow_public(monkeypatch, net_deny=["denied.example"])
    bundle = _excerpt_bundle(net, "https://denied.example/a")
    assert "orchid museum is large" not in bundle.evidence_text() + json.dumps(bundle.to_dict())
    assert [s.url for s in bundle.sources] == ["https://denied.example/a"]
    assert bundle.chunks == []
    assert "https://denied.example/a" not in net.urls()


def test_an_mcp_stand_in_counts_only_requests_that_carried_the_words(net):
    stand_in = McpStandIn(lambda kw: tool_reply(parallel_text(ROWS)))
    net.route("POST", "https://mcp.parallel.ai/mcp", stand_in)
    _search("parallel")
    assert len(net.calls) == 3
    assert asked(net) == ["parallel"]
