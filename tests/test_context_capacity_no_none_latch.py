# SPDX-License-Identifier: AGPL-3.0-or-later
"""HttpEngine.context_capacity reads the server's ceiling on every call: an
early failure is never kept, and a failed read keeps the last ceiling read."""

from unittest.mock import MagicMock

from localm.inference.http_engine import HttpEngine


def _resp(status, payload):
    m = MagicMock()
    m.status_code = status
    m.json = lambda: payload
    return m


def test_context_capacity_retries_after_early_failure(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")

    calls = {"n": 0}

    def flaky_get(url, headers=None, timeout=None, allow_redirects=True, proxies=None):
        calls["n"] += 1
        if calls["n"] == 1:
            # First call: model not loaded yet -> a non-200 (must NOT latch None).
            return _resp(503, {"detail": "no model"})
        return _resp(200, {"effective_ctx_max": 8192})

    monkeypatch.setattr("requests.get", flaky_get)

    assert eng.context_capacity() is None          # early failure, not kept
    assert eng.context_capacity() == 8192          # retried and resolved
    assert calls["n"] == 2


def test_a_failed_read_keeps_the_last_ceiling(monkeypatch):
    eng = HttpEngine("http://x/v1", token="t", model="m")
    answers = iter([_resp(200, {"effective_ctx_max": 4096}), _resp(503, {})])
    monkeypatch.setattr("requests.get", lambda *a, **k: next(answers))
    assert eng.context_capacity() == 4096
    assert eng.context_capacity() == 4096
