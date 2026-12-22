# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the server tells and does about files the app window is saving, and what
`localm stop` does with it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from localm import appface
from localm import scopes as S
from localm.cli import saving
from localm.inference.http_server import create_app


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALM_HOME", str(tmp_path / ".localm"))
    monkeypatch.delenv("LOCALM_API_KEY", raising=False)
    monkeypatch.setattr(appface, "_saving", {"x": "a.png", "y": "b.wav"})
    monkeypatch.setattr(appface, "_save_failures", 3)


def _key(scopes):
    from localm import auth
    return auth.create_key("k", scopes, allow_privileged=True)["key"]


def _bearer(key):
    return {"Authorization": f"Bearer {key}"}


def test_a_caller_that_may_stop_the_server_gets_the_names():
    admin = _key([S.ADMIN])
    client = TestClient(create_app(None))
    reply = client.get("/v1/server/saving", headers=_bearer(admin))
    assert reply.json() == {"count": 2, "failed": 3, "files": ["a.png", "b.wav"]}


def test_a_caller_that_may_not_stop_the_server_gets_only_the_number():
    _key([S.ADMIN])
    reader = _key([S.CONFIG_READ])
    client = TestClient(create_app(None))
    reply = client.get("/v1/server/saving", headers=_bearer(reader))
    assert reply.json() == {"count": 2, "failed": 3}
    assert client.post("/v1/server/saving/cancel", headers=_bearer(reader)).status_code == 403
    assert client.get("/v1/server/saving").status_code == 401


def test_a_caller_that_may_stop_but_not_read_settings_still_gets_the_answer():
    _key([S.ADMIN])
    writer = _key([S.CONFIG_WRITE])
    client = TestClient(create_app(None))
    reply = client.get("/v1/server/saving", headers=_bearer(writer))
    assert reply.json() == {"count": 2, "failed": 3, "files": ["a.png", "b.wav"]}


def test_cancel_answers_how_many_are_still_being_saved(monkeypatch):
    admin = _key([S.ADMIN])
    monkeypatch.setattr(appface, "cancel_saving", lambda: 1)
    client = TestClient(create_app(None))
    reply = client.post("/v1/server/saving/cancel", headers=_bearer(admin))
    assert reply.json() == {"count": 1}


def test_another_instance_that_cannot_be_asked_counts_as_saving_nothing():
    from localm.plugins.engine import attach_engine
    from localm.plugins.gui.web import attach_gui
    app = FastAPI()
    attach_engine(app)
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: None, active_model=lambda: "")
    client = TestClient(app)
    assert client.get("/api/instances/none-such/saving").json() == {"count": 0, "failed": 0}
    assert client.post("/api/instances/none-such/saving/cancel").json() == {
        "count": 0, "failed": 0}


# ---------------------------------------------------------------- localm stop

class _Console:
    def __init__(self):
        self.lines = []

    def print(self, text):
        self.lines.append(text)


class _Server:
    """The two saving routes of a server, answering the states in turn."""

    def __init__(self, monkeypatch, *states, tty, answer="wait"):
        self.states = list(states)
        self.cancelled = 0
        self.prompts = []
        import requests

        def get(url, **kwargs):
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            return SimpleNamespace(status_code=200, json=lambda: state)

        def post(url, **kwargs):
            self.cancelled += 1
            return SimpleNamespace(status_code=200, json=lambda: {"count": 0})

        monkeypatch.setattr(requests, "get", get)
        monkeypatch.setattr(requests, "post", post)
        monkeypatch.setattr(saving, "_POLL_S", 0.001)
        monkeypatch.setattr(saving.sys, "stdin", SimpleNamespace(isatty=lambda: tty))
        monkeypatch.setattr(saving.click, "prompt",
                            lambda text, **kw: self.prompts.append(text) or answer)
        self.console = _Console()

    def may_stop(self, timeout=None, default_timeout=10.0, gone=lambda: False):
        return saving.may_stop("http://127.0.0.1:8642", {}, True, timeout,
                               default_timeout, self.console, gone)


ONE = {"count": 1, "failed": 0, "files": ["a.png"]}
NONE = {"count": 0, "failed": 0}


@pytest.mark.parametrize("tty", [True, False])
def test_stop_asks_nothing_when_nothing_is_being_saved(monkeypatch, tty):
    server = _Server(monkeypatch, NONE, tty=tty)
    assert server.may_stop() is True
    assert server.prompts == [] and server.console.lines == [] and server.cancelled == 0


def test_stop_waits_at_the_terminal_until_the_file_is_saved(monkeypatch):
    server = _Server(monkeypatch, ONE, ONE, ONE, NONE, tty=True)
    assert server.may_stop(timeout=0.0) is True
    assert server.prompts == ["a.png is still being saved. Wait or quit anyway?"]
    assert server.states == [NONE] and server.cancelled == 0


def test_quit_anyway_at_the_terminal_cancels_the_file(monkeypatch):
    server = _Server(monkeypatch, ONE, tty=True, answer="quit")
    assert server.may_stop() is True
    assert server.cancelled == 1


@pytest.mark.parametrize("tty", [True, False])
def test_stop_does_not_stop_when_the_save_fails(monkeypatch, tty):
    server = _Server(monkeypatch, ONE, {"count": 0, "failed": 1}, tty=tty)
    assert server.may_stop() is False
    assert any("could not be saved" in line for line in server.console.lines)
    assert server.cancelled == 0


def test_a_script_waits_for_the_save_without_asking(monkeypatch):
    server = _Server(monkeypatch, ONE, ONE, NONE, tty=False)
    assert server.may_stop() is True
    assert server.prompts == [] and server.cancelled == 0


@pytest.mark.parametrize("timeout,default", [(0.01, 60.0), (None, 0.01)])
def test_a_script_cancels_after_the_timeout_and_stops(monkeypatch, timeout, default):
    server = _Server(monkeypatch, ONE, tty=False)
    assert server.may_stop(timeout=timeout, default_timeout=default) is True
    assert server.cancelled == 1
    assert any("Stopping anyway" in line for line in server.console.lines)


def test_a_server_that_cannot_be_asked_is_stopped(monkeypatch):
    import requests

    def refuse(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "get", refuse)
    assert saving.may_stop("http://127.0.0.1:1", {}, True, None, 10.0, _Console(),
                           lambda: False) is True


def _lost(monkeypatch, server, times):
    """Make the looks after the first fail *times* times, then answer again."""
    import requests
    answered, count = requests.get, [0]

    def get(url, **kwargs):
        count[0] += 1
        if 1 < count[0] <= 1 + times:
            raise requests.ConnectionError("dropped")
        return answered(url, **kwargs)

    monkeypatch.setattr(requests, "get", get)
    return count


@pytest.mark.parametrize("tty", [True, False])
def test_a_look_that_fails_during_the_wait_is_repeated(monkeypatch, tty):
    server = _Server(monkeypatch, ONE, ONE, NONE, tty=tty)
    looks = _lost(monkeypatch, server, 5)
    assert server.may_stop() is True
    assert looks[0] == 8 and server.states == [NONE] and server.cancelled == 0


def test_a_server_whose_process_has_ended_ends_the_wait(monkeypatch):
    server = _Server(monkeypatch, ONE, tty=True)
    looks = _lost(monkeypatch, server, 1000)
    assert server.may_stop(gone=lambda: looks[0] >= 4) is True
    assert looks[0] == 4 and server.cancelled == 0


def test_what_a_live_instance_answers_is_passed_on(monkeypatch):
    from localm import instances, selfclient
    from localm.plugins.engine import attach_engine
    from localm.plugins.gui.web import attach_gui
    app = FastAPI()
    attach_engine(app)
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: None, active_model=lambda: "")
    entry = {"instance_id": "abc123", "pid": 4242, "host": "127.0.0.1", "port": 1}
    monkeypatch.setattr(instances, "list_entries", lambda home: [entry])
    monkeypatch.setattr(instances, "pid_alive", lambda pid: True)
    monkeypatch.setattr(instances, "default_probe", lambda e, timeout=None: True)
    asked = []
    answer = {"count": 1, "failed": 0, "files": ["x.png"]}

    def self_request(method, path, **kwargs):
        asked.append((method, path))
        return SimpleNamespace(status_code=200, json=lambda: answer)

    monkeypatch.setattr(selfclient, "self_request", self_request)
    client = TestClient(app)
    assert client.get("/api/instances/abc123/saving").json() == answer
    assert client.post("/api/instances/abc123/saving/cancel").json() == answer
    assert asked == [("GET", "/server/saving"), ("POST", "/server/saving/cancel")]


def test_a_live_instance_that_does_not_answer_is_not_taken_for_saved(monkeypatch):
    from localm import instances
    from localm.plugins.engine import attach_engine
    from localm.plugins.gui.web import attach_gui
    app = FastAPI()
    attach_engine(app)
    attach_gui(app, self_url="http://127.0.0.1:9/v1",
               switch_model=lambda name: None, active_model=lambda: "")
    entry = {"instance_id": "abc123", "pid": 4242, "host": "127.0.0.1", "port": 1}
    monkeypatch.setattr(instances, "list_entries", lambda home: [entry])
    monkeypatch.setattr(instances, "pid_alive", lambda pid: True)
    monkeypatch.setattr(instances, "default_probe", lambda e, timeout=None: False)
    client = TestClient(app)
    assert client.get("/api/instances/abc123/saving").status_code == 502
    assert client.post("/api/instances/abc123/saving/cancel").status_code == 502
    monkeypatch.setattr(instances, "pid_alive", lambda pid: False)
    assert client.get("/api/instances/abc123/saving").json() == {"count": 0, "failed": 0}
