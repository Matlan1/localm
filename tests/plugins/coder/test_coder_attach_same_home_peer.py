# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coder run for one project folder attaches to the localm of the same home
that serves ANOTHER folder and already has the requested model loaded, instead
of starting a server that loads a second copy.

A real local HTTP listener stands in for the other instance (identity,
model list and settings routes, recording every request) and is registered in
a throwaway home through ``instances.register_instance``; the real
``_build_backend`` runs with only the spawn stubbed."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import click
import pytest

import localm.config as lconfig
import localm.instances as instances
import localm.plugins.coder.cli as ccli
from localm.plugins.coder.cli import _main

IID = "peer0000aaaa"


class _Peer:
    def __init__(self, model="Big-Model", window=65536):
        self.requests = []
        peer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, body):
                raw = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                peer.requests.append(("GET", self.path,
                                      self.headers.get("Authorization")))
                if self.path == "/whoami":
                    self._send({"app": "localm", "instance_id": IID, "mode": "full"})
                elif self.path == "/v1/models":
                    self._send({"data": [{"id": model, "loaded": True,
                                          "active": True}]})
                elif self.path == "/v1/config":
                    self._send({"effective_ctx_max": window,
                                "effective_ctx_model": model})
                else:
                    self.send_error(404)

            def do_POST(self):
                peer.requests.append(("POST", self.path, None))
                self.send_error(500)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    mine = tmp_path / "mine"
    other = tmp_path / "other"
    mine.mkdir()
    other.mkdir()
    monkeypatch.setattr(lconfig, "home_dir", lambda: home)
    monkeypatch.setattr("time.sleep", lambda s: None)
    made = []

    def start(model="Big-Model", window=65536, root=None):
        peer = _Peer(model, window)
        made.append(peer)
        instances.register_instance(
            home, instance_id=IID, port=peer.port, host="127.0.0.1",
            root_dir=str(root or other), mode="full", token="peer-token")
        return peer

    yield start, home, mine
    for p in made:
        p.close()


def _no_spawn(monkeypatch):
    spawned = []

    class _P:
        returncode = None

        def poll(self):
            return None

    monkeypatch.setattr("subprocess.Popen",
                        lambda cmd, **kw: spawned.append(cmd) or _P())
    monkeypatch.setattr(instances, "attach_target", _own_root_up_after_spawn())
    return spawned


def _own_root_up_after_spawn():
    calls = {"n": 0}

    def attach_target(*a, **k):
        calls["n"] += 1
        return ({"base_url": "http://127.0.0.1:1/v1", "token": None, "port": 1,
                 "mode": "api"} if calls["n"] > 1 else None)

    return attach_target


def _build(mine, *, force_new=False):
    from click.core import ParameterSource
    with click.Context(ccli.main) as ctx:
        ctx.set_parameter_source("api_key", ParameterSource.DEFAULT)
        return _main._build_backend(None, None, "Big-Model", "k", False, None,
                                    False, force_new, str(mine), False)


def test_peer_with_the_model_is_found_and_only_read(world):
    start, home, mine = world
    peer = start()
    found = _main._same_home_peer_with_model(home, mine, "Big-Model", "k", False)
    assert found and found["port"] == peer.port
    assert found["active"] == "Big-Model"
    assert found["token"] == "peer-token"
    assert {m for m, _p, _a in peer.requests} == {"GET"}


def test_another_model_is_not_a_match(world):
    start, home, mine = world
    start(model="Other-Model")
    assert _main._same_home_peer_with_model(home, mine, "Big-Model", "k", False) is None


def test_the_project_own_instance_is_not_a_foreign_peer(world):
    start, home, mine = world
    start(root=mine)
    assert _main._same_home_peer_with_model(home, mine, "Big-Model", "k", False) is None


def test_run_attaches_without_spawning_or_changing_the_peer(world, monkeypatch):
    start, home, mine = world
    peer = start()
    spawned = _no_spawn(monkeypatch)
    backend = _build(mine)
    assert not spawned
    assert f":{peer.port}/v1" in backend._base_url
    assert all(m == "GET" for m, _p, _a in peer.requests)
    assert ("GET", "/v1/models", "Bearer peer-token") in peer.requests


def test_new_forces_its_own_server(world, monkeypatch):
    start, home, mine = world
    peer = start()
    spawned = _no_spawn(monkeypatch)
    _build(mine, force_new=True)
    assert spawned
    assert not [r for r in peer.requests if r[1].startswith("/v1")]


def test_attached_backend_asks_the_peer_for_no_larger_window(world, monkeypatch):
    start, home, mine = world
    start()
    _no_spawn(monkeypatch)
    assert _build(mine).AGENT_CONTEXT_RESERVE is None


def test_declining_the_offer_loads_its_own_copy(world, monkeypatch):
    start, home, mine = world
    peer = start()
    spawned = _no_spawn(monkeypatch)
    monkeypatch.setattr(_main.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(_main.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: True)
    asked = []
    monkeypatch.setattr(click, "confirm",
                        lambda text, default=None: asked.append(text) or False)
    _build(mine)
    assert spawned
    assert str(peer.port) in asked[0] and "other" in asked[0]
    assert not [r for r in peer.requests if r[2]], "no credential before the answer"


def test_credential_is_sent_only_after_the_user_agreed(world, monkeypatch):
    start, home, mine = world
    peer = start()
    _no_spawn(monkeypatch)
    monkeypatch.setattr(_main.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(_main.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("localm.bugreport.stdin_is_interactive", lambda: True)
    seen_at_question = []
    monkeypatch.setattr(
        click, "confirm",
        lambda text, default=None: seen_at_question.append(
            [r for r in peer.requests if r[2]]) or True)
    backend = _build(mine)
    assert seen_at_question == [[]]
    assert f":{peer.port}/v1" in backend._base_url
    assert ("GET", "/v1/models", "Bearer peer-token") in peer.requests


def test_attached_backend_pins_the_peer_model(world, monkeypatch):
    start, home, mine = world
    start()
    _no_spawn(monkeypatch)
    backend = _build(mine)
    assert backend.attached_to_other_folder is True
    backend.model_pinned = False
    _main._apply_backend_pin(backend, False)
    assert backend.model_pinned is True, "the run's own pin setting cannot unpin it"


def test_a_backend_for_the_own_folder_follows_the_pin_option(monkeypatch):
    from localm.plugins.coder.backends.http import HTTPBackend
    backend = HTTPBackend("http://127.0.0.1:1/v1", "m", localm_server=True)
    _main._apply_backend_pin(backend, False)
    assert backend.model_pinned is False
    _main._apply_backend_pin(backend, True)
    assert backend.model_pinned is True


def test_a_listener_run_by_another_user_gets_no_credential(world, monkeypatch):
    import localm.listeners as listeners
    start, home, mine = world
    peer = start()
    monkeypatch.setattr(listeners, "port_owned_by_current_user",
                        lambda port, dial="127.0.0.1", **kw: False)
    assert _main._same_home_peer_with_model(home, mine, "Big-Model", "k", False) is None
    assert peer.requests == []


def _spawn_only(monkeypatch):
    spawned = []

    class _P:
        returncode = None

        def poll(self):
            return None

    monkeypatch.setattr("subprocess.Popen",
                        lambda cmd, **kw: spawned.append(cmd) or _P())
    return spawned


def test_same_root_attach_uses_an_instance_whose_listener_is_ours(world, monkeypatch):
    start, home, mine = world
    peer = start(root=mine)
    spawned = _spawn_only(monkeypatch)
    backend = _build(mine)
    assert not spawned
    assert f":{peer.port}/v1" in backend._base_url


def test_same_root_attach_sends_no_token_to_a_listener_not_ours(world, monkeypatch):
    import localm.listeners as listeners
    start, home, mine = world
    peer = start(root=mine)
    monkeypatch.setattr(listeners, "port_owned_by_current_user",
                        lambda port, dial="127.0.0.1", **kw: False)
    spawned = []

    def stop_at_spawn(cmd, **kw):
        spawned.append(cmd)
        raise SystemExit(0)

    monkeypatch.setattr("subprocess.Popen", stop_at_spawn)
    with pytest.raises(SystemExit):
        _build(mine)
    assert spawned, "its own server is started instead"
    assert not [r for r in peer.requests if r[2]], "no credential reached it"
