# SPDX-License-Identifier: AGPL-3.0-or-later
"""scripts/check_web_search_canary.py searches each service that needs no
account, and Wikipedia, on its own, so a failure of one is reported while
another still answers."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tests._web_retrieval_fixtures import (
    FakeResponse,
    Transport,
    allow_public,
    serve,
    serve_wikipedia,
)

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_web_search_canary.py"

ROW = ("T", "https://github.com/Matlan1/localm", "text")
NAMES = ["parallel", "keenable", "exa", "you", "wikipedia"]


@pytest.fixture
def canary(monkeypatch):
    monkeypatch.delenv("LOCALM_NET_MODE", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    spec = importlib.util.spec_from_file_location("check_web_search_canary",
                                                  _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stand_ins(monkeypatch) -> Transport:
    """Every service that needs no account, and Wikipedia, with one result."""
    allow_public(monkeypatch)
    t = Transport().install(monkeypatch)
    for service in NAMES[:-1]:
        serve(t, service, [ROW])
    serve_wikipedia(t, [ROW])
    return t


def _not_json(kw) -> FakeResponse:
    return FakeResponse(body="<html>not json</html>")


def test_every_service_answering_is_ok(canary, monkeypatch, capsys):
    _stand_ins(monkeypatch)
    assert canary.main([]) == 0
    out = capsys.readouterr().out
    assert "WEB SEARCH CANARY: OK" in out
    for name in NAMES:
        assert f"{name}: OK, 1 result(s)" in out


def test_a_broken_service_is_reported_while_others_answer(canary, monkeypatch):
    t = _stand_ins(monkeypatch)
    serve(t, "keenable", answer=_not_json)
    services = canary.run_canary("q")
    assert [(r["provider"], r["ok"]) for r in services] == [
        (name, name != "keenable") for name in NAMES]
    assert services[1]["error"] == "unreadable"
    assert services[1]["busy"] is False


def test_a_broken_service_makes_the_run_degraded(canary, monkeypatch, capsys):
    t = _stand_ins(monkeypatch)
    serve(t, "keenable", answer=_not_json)
    assert canary.main([]) == 0
    out = capsys.readouterr().out
    assert "WEB SEARCH CANARY: DEGRADED" in out
    assert "keenable: DEGRADED - unreadable" in out


def test_a_busy_service_is_a_limit_not_a_break(canary, monkeypatch, capsys):
    t = _stand_ins(monkeypatch)
    serve(t, "keenable", answer=lambda kw: FakeResponse(status=429))
    assert canary.main([]) == 0
    out = capsys.readouterr().out
    assert "WEB SEARCH CANARY: OK" in out
    assert "keenable: busy" in out


def test_configured_searxng_is_the_only_service_checked(canary, monkeypatch):
    allow_public(monkeypatch, net_search_url="https://searx.example")
    t = Transport().install(monkeypatch)
    t.route("GET", "https://searx.example/search?*", FakeResponse(
        json_body={"results": [{"title": "T", "url": ROW[1], "content": "c"}]}))
    assert canary.run_canary("q") == [
        {"provider": "searxng", "ok": True, "count": 1}]
    assert all("searx.example" in u for u in t.urls())
