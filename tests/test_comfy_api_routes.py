# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every request localm sends to ComfyUI goes to its ``/api`` routes: with the address
as users enter it, with ``/api`` already at its end, behind a proxy path, and to a
ComfyUI that has only the routes without the prefix."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localm.media import comfy_client as c

_ROUTES = ("/system_stats", "/object_info", "/queue", "/history", "/free", "/interrupt",
           "/jobs/p1/cancel")


@pytest.fixture
def comfy(monkeypatch):
    """A loopback ComfyUI that answers its routes under ``srv.prefix`` only and records
    every path it is asked for in ``srv.asked``."""
    monkeypatch.setattr(c, "_unprefixed_urls", set())

    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            srv.asked.append(self.path)
            if self.path in srv.odd:
                self.send_response(srv.odd[self.path])
                self.send_header("Location", "http://127.0.0.1:9/")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            known = self.path in {srv.prefix + r for r in _ROUTES}
            body = json.dumps({"cancelled": True, "queue_running": [], "queue_pending": []}
                              if known else {}).encode()
            self.send_response(200 if known else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = _answer

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.prefix, srv.asked, srv.odd = "/api", [], {}
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _use(url) -> list:
    """What each kind of call answers, in the order of ``_ROUTES``."""
    return [c._comfy_alive(url), c.comfy_object_info(url) is not None,
            c._comfy_queue_lists(url, "p1") == (False, False), c.clear_comfy_history(url, "p1"),
            c.free_comfy_vram(url), c._comfy_post(url, "/interrupt", {}),
            c.cancel_comfy_prompt(url, "p1")]


@pytest.mark.parametrize("entered, prefix", [
    ("", "/api"), ("/api", "/api"), ("/comfy", "/comfy/api")])
def test_every_call_goes_to_the_api_routes(comfy, entered, prefix):
    comfy.prefix = prefix
    assert _use(comfy.url + entered) == [True] * len(_ROUTES)
    assert comfy.asked == [prefix + r for r in _ROUTES]


def test_a_comfyui_without_api_routes_is_used_without_the_prefix(comfy):
    comfy.prefix = ""
    assert _use(comfy.url) == [True] * len(_ROUTES)
    assert comfy.asked == ["/api/system_stats", *_ROUTES]


def test_an_updated_comfyui_at_the_same_address_is_asked_under_api_again(comfy):
    comfy.prefix = ""
    assert c._comfy_alive(comfy.url) and c._unprefixed_urls
    comfy.prefix = "/api"
    assert c._comfy_alive(comfy.url)
    comfy.asked.clear()
    assert c.comfy_object_info(comfy.url) is not None
    assert comfy.asked == ["/api/object_info"]


def test_a_server_that_is_no_comfyui_is_not_reachable(comfy):
    comfy.prefix = "/elsewhere"
    assert c._comfy_alive(comfy.url) is False
    assert c.comfy_failure_detail(comfy.url) == "it answers HTTP 404"
    assert c._unprefixed_urls == set()


@pytest.mark.parametrize("status, says", [
    (500, "it answers HTTP 500"), (302, "it answers with a redirect, which localm refuses")])
def test_what_the_old_route_answers_is_the_reason_given(comfy, status, says):
    comfy.prefix, comfy.odd = "/elsewhere", {"/system_stats": status}
    assert c._comfy_alive(comfy.url) is False
    assert c.comfy_failure_detail(comfy.url).startswith(says)
    assert (c._redirect_detail(comfy.url) is not None) == (status == 302)


def test_no_request_is_built_past_the_route_function():
    """The generation calls (``/prompt``, ``/view``, ``/upload/image``) are not driven
    above; this reads that they build no address by hand. The probe asks the old and the
    new address itself."""
    import ast
    import inspect
    names = {"api_url", "url", "base"}
    probe = inspect.getsource(c._open_system_stats)
    by_hand = [ast.unparse(n) for n in ast.walk(ast.parse(inspect.getsource(c).replace(probe, "")))
               if isinstance(n, ast.JoinedStr) and len(n.values) > 1
               and isinstance(n.values[0], ast.FormattedValue)
               and getattr(n.values[0].value, "id", "") in names
               and isinstance(n.values[1], ast.Constant) and str(n.values[1].value).startswith("/")]
    assert by_hand == ["f'{url}/models/unload'"], by_hand


def test_only_a_missing_api_route_leads_to_the_old_ones(comfy):
    """An ``/api`` route that is there and fails keeps its answer, also while the old
    route would work."""
    comfy.prefix, comfy.odd = "", {"/api/system_stats": 503}
    assert c._comfy_alive(comfy.url) is False
    assert comfy.asked == ["/api/system_stats"] and c._unprefixed_urls == set()
    assert c.comfy_failure_detail(comfy.url).startswith("it answers HTTP 503")
