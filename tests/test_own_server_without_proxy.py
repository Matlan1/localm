# SPDX-License-Identifier: AGPL-3.0-or-later
"""With a proxy set, LocaLM still reaches its own server and other programs of this machine."""

import ast
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from localm.bindhost import is_this_machine

LOCALM = Path(__file__).resolve().parents[1] / "localm"
VERBS = {"get", "post", "put", "patch", "delete", "head", "request"}


class _Server:
    def __init__(self, status: int):
        self.asked = asked = []

        class Answer(BaseHTTPRequestHandler):
            def _answer(self):
                asked.append(self.path)
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.dumps({"app": "localm", "instance_id": "x", "status": "loaded", "model": "m",
                                   "data": [{"id": "m", "active": True}], "effective_ctx_max": 4096}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = _answer

            def log_message(self, *_a):
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Answer)
        self.port = self.http.server_address[1]
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def own_and_proxy(monkeypatch):
    own, proxy = _Server(200), _Server(502)
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
        monkeypatch.setenv(name.upper(), f"http://127.0.0.1:{proxy.port}")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    yield own, proxy
    for server in (own, proxy):
        server.http.shutdown()
        server.http.server_close()


def _whoami(port, root):
    from localm.instances import fetch_any_whoami
    return fetch_any_whoami("http", port, 3)["instance_id"] == "x"


def _status(port, root):
    from localm.gpu_registry import _get_status
    _get_status("http", port, 3, "127.0.0.1")
    return True


def _post_json(port, root):
    from localm.gpu_registry import _post_json as post
    return post(f"{root}/v1/x", {}, 3).status_code == 200


def _model_status(port, root):
    from localm.inference.http_engine import remote_model_status
    return remote_model_status(f"{root}/v1") == ("loaded", "m")


def _model_identity(port, root):
    from localm.inference.http_engine import remote_model_identity
    return "file" in remote_model_identity(f"{root}/v1", None, "m")


def _capacity(port, root):
    from localm.inference.http_engine import HttpEngine
    return HttpEngine(f"{root}/v1", model="m").context_capacity() == 4096


def _chat(port, root):
    from localm.inference.http_engine import HttpEngine
    return list(HttpEngine(f"{root}/v1", model="m").chat_stream([{"role": "user", "content": "hi"}])) == []


def _switch(port, root):
    from localm.inference.server_switch import switch_server_model
    return switch_server_model(f"{root}/v1", None, "m") == ("m", None)


def _local_request(port, root):
    from localm.loopback_http import local_request
    return all(local_request(verb, f"{root}/x", timeout=3).status_code == 200 for verb in ("GET", "POST"))


def _send(port, root):
    from localm.http_ssl import send
    return (send("GET", f"{root}/x", timeout=3).status_code == 200
            and send("POST", f"{root}/x", timeout=3, generic=True).status_code == 200)


def _urlopen(port, root):
    from localm.http_ssl import verified_urlopen
    with verified_urlopen(f"{root}/x", timeout=3) as first:
        with verified_urlopen(urllib.request.Request(f"{root}/x"), timeout=3) as second:
            return first.status == second.status == 200


def _coder(port, root):
    from localm.plugins.coder.backends.http import HTTPBackend
    return HTTPBackend(base_url=f"{root}/v1", model="m").probe(timeout=3)["status"] == 200


@pytest.mark.parametrize("call", [_whoami, _status, _post_json, _model_status, _model_identity, _capacity, _chat,
                                  _switch, _local_request, _send, _urlopen, _coder],
                         ids=lambda f: f.__name__.strip("_"))
def test_a_call_to_this_machine_reaches_it_and_not_the_proxy(own_and_proxy, call):
    own, proxy = own_and_proxy
    assert call(own.port, f"http://127.0.0.1:{own.port}")
    assert own.asked
    assert proxy.asked == []


def test_an_address_elsewhere_still_goes_through_the_proxy(own_and_proxy):
    from localm.http_ssl import send
    _own, proxy = own_and_proxy
    assert send("GET", "http://elsewhere.example/x", timeout=3).status_code == 502
    assert proxy.asked == ["http://elsewhere.example/x"]


def test_a_redirect_from_this_machine_to_elsewhere_takes_the_proxy(own_and_proxy, monkeypatch):
    from localm.http_ssl import verified_urlopen
    own, proxy = own_and_proxy
    handler = own.http.RequestHandlerClass

    def away(self):
        self.send_response(302)
        self.send_header("Location", "http://elsewhere.example/x")
        self.send_header("Content-Length", "0")
        self.end_headers()

    monkeypatch.setattr(handler, "do_GET", away)
    with pytest.raises(urllib.error.HTTPError) as answer:
        verified_urlopen(f"http://127.0.0.1:{own.port}/x", timeout=3)
    assert answer.value.code == 502
    assert proxy.asked == ["http://elsewhere.example/x"]


@pytest.mark.parametrize("url", ["http://127.0.0.1:1/", "https://localhost/", "http://api.localhost:3/", "http://[::1]:1/",
                                 "http://127.5.6.7/", "http://0.0.0.0:8642/"])
def test_this_machine(url):
    assert is_this_machine(url)


@pytest.mark.parametrize("url", ["https://huggingface.co/", "http://localhost.example/", "http://127.0.0.1.example/",
                                 "http://198.51.100.7:8/", "http://[bad", ""])
def test_not_this_machine(url):
    assert not is_this_machine(url)


def test_every_requests_call_says_how_it_treats_this_machine():
    """A ``requests.<verb>(...)`` in ``localm/`` passes ``**direct(url)``."""
    missing = []
    for path in LOCALM.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "requests." not in text or path.name == "loopback_http.py":
            continue
        for node in ast.walk(ast.parse(text)):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in VERBS
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "requests"
                    and not any(k.arg is None and isinstance(k.value, ast.Call)
                                and getattr(k.value.func, "id", "") == "direct" for k in node.keywords)):
                missing.append(f"{path.relative_to(LOCALM).as_posix()}:{node.lineno}")
    assert missing == []
