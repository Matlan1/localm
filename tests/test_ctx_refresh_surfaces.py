# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every surface that compacts or refuses a prompt against the context window
asks the model to recompute its ceiling from the memory available now first:
the /v1/config route (?refresh=1), the coding agent's HTTP and in-process
backends and localm run."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from localm.inference.http_server import create_app
from tests.test_context_capacity_guard import _EngineWithBackend
from tests.test_context_window_growth import _LiveCeilingBackend


class TestConfigRoute:
    def test_refresh_recomputes_the_ceiling_before_it_is_reported(self):
        backend = _LiveCeilingBackend(capacity=4096, ceiling=98304)
        app = create_app(_EngineWithBackend(backend))
        client = TestClient(app)
        client.headers["Authorization"] = f"Bearer {app.state.shell_token}"
        assert client.get("/v1/config").json()["effective_ctx_max"] == 4096
        assert backend.refreshes == 0
        assert client.get("/v1/config?refresh=1").json()["effective_ctx_max"] == 98304
        assert backend.refreshes == 1


class TestCoderBackends:
    def test_the_http_backend_asks_the_server_for_a_fresh_window(self):
        from localm.plugins.coder.backends.http import HTTPBackend
        backend = HTTPBackend("http://127.0.0.1:9/v1", "m")
        backend._is_local_server = True
        backend._ctx_capacity, backend._ctx_capacity_cached = 16384, True
        urls = []

        def get(url, **_kw):
            urls.append(url)
            resp = MagicMock(ok=True, status_code=200)
            resp.json.return_value = {"effective_ctx_max": 65536, "effective_ctx_model": "m"}
            return resp
        backend._get = get
        assert backend.refresh_context_capacity() == 65536
        assert backend.context_capacity() == 65536
        assert urls == ["http://127.0.0.1:9/v1/config?refresh=1"]

    def test_another_models_window_is_not_taken(self):
        from localm.plugins.coder.backends.http import HTTPBackend
        backend = HTTPBackend("http://127.0.0.1:9/v1", "m")
        backend._is_local_server = True
        backend._ctx_capacity, backend._ctx_capacity_cached = 16384, True

        def get(url, **_kw):
            resp = MagicMock(ok=True, status_code=200)
            resp.json.return_value = {"effective_ctx_max": 65536, "effective_ctx_model": "other"}
            return resp
        backend._get = get
        assert backend.refresh_context_capacity() == 16384

    def test_the_in_process_backend_refreshes_its_engine(self):
        from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
        state = {"cap": 16384, "refreshes": 0}

        def refresh():
            state["refreshes"] += 1
            state["cap"] = 65536
            return state["cap"]
        engine = SimpleNamespace(context_capacity=lambda: state["cap"],
                                 refresh_context_capacity=refresh)
        backend = SharedEngineBackend(engine, "m")
        assert backend.context_capacity() == 16384
        assert backend.refresh_context_capacity() == 65536
        assert state["refreshes"] == 1


class TestLocalmRun:
    def test_compaction_reads_the_refreshed_capacity(self):
        from localm.cli.chat import _capacity_now
        engine = SimpleNamespace(context_capacity=lambda: 4096,
                                 refresh_context_capacity=lambda: 98304)
        assert _capacity_now(engine) == 98304

    def test_an_engine_without_a_refresh_reports_its_capacity(self):
        from localm.cli.chat import _capacity_now
        assert _capacity_now(SimpleNamespace(context_capacity=lambda: 4096)) == 4096

    def test_a_failed_refresh_falls_back_to_the_capacity(self):
        from localm.cli.chat import _capacity_now

        def boom():
            raise RuntimeError("worker gone")
        engine = SimpleNamespace(context_capacity=lambda: 4096, refresh_context_capacity=boom)
        assert _capacity_now(engine) == 4096


class TestWindowShortReachesTheCoder:
    def test_the_in_process_backend_notes_a_window_short_status(self):
        from localm.plugins.coder.backends.shared_engine import SharedEngineBackend
        backend = SharedEngineBackend(SimpleNamespace(context_capacity=lambda: 4096), "m")
        seen = []
        watch = backend._status_watch(lambda text, code=None: seen.append(code))
        assert backend.last_window_short is False
        watch("The context window could not grow", "window_short")
        assert backend.last_window_short is True and seen == ["window_short"]
        backend._status_watch(None)
        assert backend.last_window_short is False

    def test_the_http_backend_notes_a_window_short_status(self, monkeypatch):
        import json
        from localm.plugins.coder.backends.http import HTTPBackend
        backend = HTTPBackend("http://127.0.0.1:9/v1", "m")
        lines = [
            "data: " + json.dumps({"choices": [{"delta": {
                "status": "The context window could not grow", "status_code": "window_short",
                "status_args": {"have": "4096", "wanted": "8192"}}}]}),
            "data: " + json.dumps({"choices": [{"delta": {"content": "hi"},
                                                "finish_reason": "length"}]}),
            "data: [DONE]"]
        resp = MagicMock(status_code=200, ok=True, headers={})
        resp.iter_lines.return_value = [line.encode() for line in lines]
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        monkeypatch.setattr("localm.plugins.coder.backends.http._post_with_retry",
                            lambda *a, **k: resp)
        out = "".join(backend.chat_stream([{"role": "user", "content": "x"}]))
        assert out == "hi"
        assert backend.last_window_short is True and backend.last_finish_reason == "length"
