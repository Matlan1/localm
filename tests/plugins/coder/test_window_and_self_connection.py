# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's own-server connections: the credential they present, how a
``--url`` server is recognised as a localm, and what the agent does while a
model's context window is not known yet.

Driven against a real HTTP stub that answers the way a localm server does
(``/whoami``, ``/v1/config`` with the open-mode refusal, chat replies carrying
``usage.context_capacity``), so the requests the backend really sends are what
the assertions read.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock, patch

import pytest

from localm.plugins.coder.audit import SessionMode
from localm.plugins.coder.backends.http import HTTPBackend

TOKEN = "instance-token-for-this-test"
WINDOW = 12288


class _Stub:
    """A localm-shaped server: *localm* answers /whoami as one; *token*, when
    set, is the only credential /v1/config accepts (the open-mode gate);
    *loaded* says whether a model is resident (its window is reported)."""

    def __init__(self, *, localm=True, token=None, loaded=True, whoami_pad=0,
                 whoami_delay=0.0, whoami_drip=0.0, ctx_limit=None, ctx_model="m"):
        self.localm, self.token, self.loaded = localm, token, loaded
        self.ctx_limit, self.ctx_model = ctx_limit, ctx_model
        self.counted_tokens = 4321
        self.count_exact = True
        self.whoami_pad = whoami_pad
        self.whoami_delay, self.whoami_drip = whoami_delay, whoami_drip
        self.seen: list[tuple[str, str, str | None, dict | None]] = []
        self.refusals = 0
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, payload):
                raw = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                auth = self.headers.get("Authorization")
                stub.seen.append(("GET", self.path, auth, None))
                if self.path == "/whoami":
                    time.sleep(stub.whoami_delay)
                    if stub.localm and stub.whoami_drip:
                        raw = json.dumps({"app": "localm", "version": "0"}).encode()
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        try:
                            for i in range(len(raw)):
                                self.wfile.write(raw[i:i + 1])
                                self.wfile.flush()
                                time.sleep(stub.whoami_drip)
                        except OSError:
                            pass
                        return None
                    if stub.localm:
                        return self._send(200, {"app": "localm", "version": "0",
                                                "pad": "x" * stub.whoami_pad})
                    return self._send(404, {"detail": "not found"})
                if self.path == "/v1/config":
                    if stub.token is not None and auth != f"Bearer {stub.token}":
                        stub.refusals += 1
                        return self._send(403, {"detail": "open-mode management "
                                                          "without the shell token"})
                    return self._send(200, {
                        "effective_ctx_max": WINDOW if stub.loaded else None,
                        "effective_ctx_limit": stub.ctx_limit if stub.loaded else None,
                        "effective_ctx_model": stub.ctx_model if stub.loaded else None,
                        "effective_ctx_model_key": stub.ctx_model if stub.loaded else None})
                return self._send(404, {"detail": "not found"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                stub.seen.append(("POST", self.path,
                                  self.headers.get("Authorization"), body))
                if self.path == "/v1/messages/count_tokens":
                    return self._send(200, {"input_tokens": stub.counted_tokens,
                                            "localm_exact": stub.count_exact})
                usage = {"prompt_tokens": 10, "completion_tokens": 2,
                         "total_tokens": 12}
                if stub.localm:
                    usage["context_capacity"] = WINDOW
                self._send(200, {"model": "m", "usage": usage, "choices": [
                    {"message": {"role": "assistant", "content": "hi"},
                     "finish_reason": "stop"}]})

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/v1"
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()

    def close(self):
        self._srv.shutdown()
        self._srv.server_close()

    def posts(self):
        return [s for s in self.seen if s[0] == "POST"]


@pytest.fixture
def stub_factory():
    made: list[_Stub] = []

    def make(**kw):
        s = _Stub(**kw)
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


@pytest.fixture
def keyless(monkeypatch):
    monkeypatch.setattr("localm.auth.get_api_key", lambda: None)


# --------------------------------------------------------------------------- #
#  The GUI's self-connection presents the instance token in open mode          #
# --------------------------------------------------------------------------- #

def _self_backend(stub, **kw):
    from localm.plugins.builtin.coder.plug import (CreateSessionRequest,
                                                   _resolve_backend)
    backend, _info, _notes = _resolve_backend(
        CreateSessionRequest(cwd="."), self_url=stub.url, model_name="m",
        restricted=False, session_mode="log", **kw)
    return backend


def test_the_gui_self_connection_reads_the_window_with_the_instance_token(
        stub_factory, keyless):
    stub = stub_factory(token=TOKEN)
    backend = _self_backend(stub, instance_token=TOKEN)
    assert backend.context_capacity() == WINDOW
    assert stub.refusals == 0


def test_a_configured_owner_key_still_wins_over_the_instance_token(
        stub_factory, monkeypatch):
    monkeypatch.setattr("localm.auth.get_api_key", lambda: "owner-key")
    stub = stub_factory(token="owner-key")
    backend = _self_backend(stub, instance_token=TOKEN)
    assert backend.context_capacity() == WINDOW
    assert stub.refusals == 0


def test_the_self_connection_without_any_token_keeps_the_placeholder(
        stub_factory, keyless):
    stub = stub_factory(token=TOKEN)
    backend = _self_backend(stub)
    assert backend.context_capacity() is None
    assert stub.refusals == 1


# --------------------------------------------------------------------------- #
#  --url: a localm server is recognised                                       #
# --------------------------------------------------------------------------- #

def _url_backend(stub, api_key="user-key"):
    backend = HTTPBackend(stub.url, "m", api_key=api_key)
    backend.assume_ctx_window = True
    return backend


def test_a_url_to_a_localm_server_is_treated_as_one(stub_factory):
    stub = stub_factory(token=TOKEN)
    backend = _url_backend(stub)
    assert backend.supports_grammar is True
    assert backend.assume_ctx_window is False
    assert backend.ctx_window_pending is True
    backend.chat([{"role": "user", "content": "hi"}], grammar="root ::= x")
    (_m, _p, _auth, body), = stub.posts()
    assert body["grammar"] == "root ::= x"
    assert "context_reserve" in body
    assert backend.context_capacity() == WINDOW
    assert backend.ctx_window_pending is False


def test_an_off_machine_url_backend_contacts_nothing_until_first_use(monkeypatch):
    monkeypatch.setattr("localm.netpolicy.check_url", lambda url, **kw: None)
    dialled: list[str] = []

    def _get(url, **kw):
        dialled.append(url)
        raise OSError("test: off-machine connect blocked")

    monkeypatch.setattr("requests.get", _get)
    backend = HTTPBackend("http://192.0.2.10:9/v1", "m", api_key="k",
                          gate_mode="full", user_typed_remote=True)
    backend.assume_ctx_window = True
    assert backend.supports_grammar is False
    assert dialled == []
    backend.context_capacity()
    assert dialled[0] == "http://192.0.2.10:9/whoami"


def test_the_identity_probe_sends_no_credential(stub_factory):
    stub = stub_factory()
    backend = _url_backend(stub, api_key="secret-key")
    assert backend.supports_grammar is True
    probes = [s for s in stub.seen if s[1] == "/whoami"]
    assert len(probes) == 1 and probes[0][2] is None


def test_the_identity_probe_is_asked_once(stub_factory):
    stub = stub_factory()
    backend = _url_backend(stub)
    for _ in range(3):
        assert backend.supports_grammar is True
    assert len([s for s in stub.seen if s[1] == "/whoami"]) == 1


def test_a_server_that_is_not_a_localm_gets_no_localm_fields(stub_factory):
    stub = stub_factory(localm=False)
    backend = _url_backend(stub)
    assert backend.supports_grammar is False
    assert backend.assume_ctx_window is True
    assert backend.ctx_window_pending is False
    backend.chat([{"role": "user", "content": "hi"}])
    (_m, _p, _auth, body), = stub.posts()
    assert "grammar" not in body
    assert "context_reserve" not in body and "pin_model" not in body


def test_a_backend_not_reached_by_an_explicit_url_never_probes(stub_factory):
    stub = stub_factory()
    backend = HTTPBackend(stub.url, "m", api_key="k")
    assert backend.supports_grammar is False
    assert not [s for s in stub.seen if s[1] == "/whoami"]


def test_an_oversized_identity_answer_is_not_a_localm(stub_factory):
    stub = stub_factory(whoami_pad=200_000)
    backend = _url_backend(stub)
    assert backend.supports_grammar is False
    assert backend.assume_ctx_window is True


def test_a_dripping_identity_answer_is_cut_off_at_the_total_deadline(
        stub_factory, monkeypatch):
    monkeypatch.setattr(
        "localm.plugins.coder.backends.http._IDENTIFY_TIMEOUT_S", 0.5)
    stub = stub_factory(whoami_drip=0.2)
    started = time.monotonic()
    backend = _url_backend(stub)
    assert backend.identify() is False
    assert time.monotonic() - started < 3.0


def test_an_interrupted_identity_probe_leaves_the_server_unclassified(
        stub_factory, monkeypatch):
    stub = stub_factory()
    backend = HTTPBackend(stub.url, "m", api_key="k")
    real = HTTPBackend._read_identity
    calls = []

    def interrupted(self, url):
        calls.append(url)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real(self, url)

    monkeypatch.setattr(HTTPBackend, "_read_identity", interrupted)
    with pytest.raises(KeyboardInterrupt):
        backend.assume_ctx_window = True
    assert backend.identify() is True
    assert len(calls) == 2


def test_setting_is_local_server_disarms_the_probe(stub_factory):
    stub = stub_factory()
    backend = HTTPBackend(stub.url, "m", api_key="k")
    backend._explicit_url = True
    backend._identify_armed = True
    backend._is_local_server = False
    assert backend.identify() is False
    assert stub.seen == []
    backend._is_local_server = True
    assert backend.identify() is True


def test_concurrent_first_reads_send_one_probe_and_all_see_its_answer(
        stub_factory):
    stub = stub_factory(whoami_delay=0.5)
    backend = HTTPBackend(stub.url, "m", api_key="k")
    backend._explicit_url = True
    backend._identify_armed = True
    answers: list[bool] = []
    gate = threading.Barrier(3)

    def read():
        gate.wait()
        answers.append(backend.identify())

    threads = [threading.Thread(target=read) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert answers == [True, True, True]
    assert len([s for s in stub.seen if s[1] == "/whoami"]) == 1


def test_coder_doctor_warns_before_contacting_an_off_machine_url_in_privacy_mode(
        tmp_path, monkeypatch):
    import socket

    from click.testing import CliRunner

    from localm.plugins.coder.cli._main import main

    home = tmp_path / "home"
    monkeypatch.setenv("LOCALM_HOME", str(home))
    monkeypatch.setenv("LOCALM_MODE", "privacy")
    monkeypatch.delenv("LOCALCODER_URL", raising=False)
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", home)
    monkeypatch.setattr(cfg, "MODELS_DIR", home / "models")
    monkeypatch.setattr(cfg, "CONFIG_FILE", home / "config.json")
    monkeypatch.setattr(cfg, "REGISTRY_FILE", home / "registry.json")
    from localm.plugins.engine import PluginManager
    PluginManager(None).set_installed_state("coder", True)
    monkeypatch.setattr("localm.netpolicy.check_url", lambda url, **kw: None)
    proj = tmp_path / "proj"
    proj.mkdir()
    events: list[str] = []
    real_connect = socket.socket.connect

    def _connect(sock, address):
        if isinstance(address, tuple) and address and address[0] == "192.0.2.10":
            events.append("dial")
            raise OSError("test: off-machine connect blocked")
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", _connect)
    with patch("localm.plugins.coder.privacy.err_console") as console:
        console.print.side_effect = lambda *a, **k: events.append(
            "warn" if "off-machine model server" in str(a[0]) else "other")
        CliRunner().invoke(
            main, ["--cwd", str(proj), "-m", "stub", "--url",
                   "http://192.0.2.10:9/v1", "doctor"], catch_exceptions=True)
    assert "warn" in events
    assert events.index("warn") < (events.index("dial") if "dial" in events
                                   else len(events))


def test_a_native_tools_request_is_not_overridden_by_the_probe(stub_factory):
    stub = stub_factory()
    backend = HTTPBackend(stub.url, "m", api_key="k", native_tools=True)
    backend.assume_ctx_window = True
    assert backend.supports_grammar is False
    assert not [s for s in stub.seen if s[1] == "/whoami"]


def test_a_refused_window_probe_names_the_missing_credential(stub_factory):
    stub = stub_factory(token=TOKEN)
    backend = _url_backend(stub)
    log = MagicMock()
    with patch("localm.debuglog.logger", log):
        assert backend.context_capacity() is None
    lines = [c.args[0] % c.args[1:] for c in log.debug.call_args_list]
    assert any("refused (HTTP 403)" in t and "API key" in t for t in lines)


# --------------------------------------------------------------------------- #
#  The agent while the window is not known yet                                 #
# --------------------------------------------------------------------------- #

def _agent(cwd, backend):
    from localm.plugins.coder.agent import Agent
    with patch("localm.plugins.coder.agent.ProjectMap") as PM, \
         patch("localm.plugins.coder.agent.make_audit_log"), \
         patch("localm.plugins.coder.agent.load_memory", return_value=""):
        PM.build.return_value.file_count.return_value = 0
        PM.build.return_value.truncated = False
        events: list = []
        agent = Agent(backend, cwd=cwd, self_verify=False, mode=SessionMode.LOG,
                      auto_approve=True, on_event=events.append)
    agent.events = events
    return agent


def test_the_first_turn_on_an_unloaded_model_assumes_no_window(
        stub_factory, tmp_path):
    stub = stub_factory(token=TOKEN, loaded=False)
    backend = _url_backend(stub)
    agent = _agent(tmp_path, backend)
    agent._system_prompt = "x" * 12000
    agent._messages = [{"role": "user", "content": "go"},
                       {"role": "assistant", "content": "ok"},
                       {"role": "user", "content": "more"}]
    before = [dict(m) for m in agent._messages]
    with patch("localm.config.load_config", return_value={"n_ctx": 4096}):
        agent._maybe_compact(interactive=False)
        assert agent._fill_ratio() == 0.0
    assert agent._messages == before
    assert not [e for e in agent.events if "assumes n_ctx" in e.get("text", "")]

    backend.chat([{"role": "user", "content": "hi"}])
    assert agent._known_ctx_window() == WINDOW
    assert agent._fill_ratio() > 0.0


# --------------------------------------------------------------------------- #
#  coder doctor and /doctor                                                    #
# --------------------------------------------------------------------------- #

def test_doctor_names_a_window_that_is_not_known_yet_and_a_known_one(
        stub_factory, tmp_path):
    from localm.plugins.coder.doctor import check_context

    project_map = MagicMock()
    project_map.to_context_string.return_value = "x" * 400
    project_map.file_count.return_value = 3
    pending = check_context(_url_backend(stub_factory(token=TOKEN, loaded=False)),
                            tmp_path, project_map)
    assert "not known yet" in pending.detail
    not_loaded = check_context(
        _url_backend(stub_factory(loaded=False)), tmp_path, project_map)
    assert "model is not loaded yet" in not_loaded.detail
    refused_backend = _url_backend(stub_factory(token=TOKEN, loaded=False))
    refused = check_context(refused_backend, tmp_path, project_map)
    assert "refused the window request (HTTP 403)" in refused.detail
    assert "not loaded" not in refused.detail
    unreachable_backend = _url_backend(stub_factory())
    unreachable_backend._base_url = "http://127.0.0.1:1/v1"
    unreachable_backend._local_server = True
    unreachable = check_context(unreachable_backend, tmp_path, project_map)
    assert "did not answer the window request" in unreachable.detail
    known = check_context(_url_backend(stub_factory(loaded=True)),
                          tmp_path, project_map)
    assert f"window {WINDOW} tokens" in known.detail


def test_coder_doctor_and_the_repl_doctor_run_the_same_checks():
    import inspect

    from localm.plugins.coder.cli import _main, repl
    assert "run_doctor(work_dir, backend" in inspect.getsource(_main._run_doctor)
    assert "run_doctor(" in inspect.getsource(repl)


# --------------------------------------------------------------------------- #
#  The window the model grows to, and asking for it                            #
# --------------------------------------------------------------------------- #

def test_the_backend_reads_the_window_its_model_grows_to(stub_factory):
    stub = stub_factory(ctx_limit=65536)
    backend = _url_backend(stub)
    assert backend.context_limit() == 65536
    stub.ctx_limit = 32768
    assert backend.context_limit() == 65536, "kept until the next reply"
    backend.chat([{"role": "user", "content": "hi"}])
    assert backend.context_limit() == 32768, "read again after a reply: a failed grow lowers it"
    reads = [s for s in stub.seen if s[1] == "/v1/config"]
    assert len(reads) <= 3


def test_a_limit_reported_for_another_model_is_not_this_ones(stub_factory):
    stub = stub_factory(ctx_limit=65536, ctx_model="other")
    assert _url_backend(stub).context_limit() is None


def test_a_server_that_is_not_a_localm_reports_no_limit(stub_factory):
    stub = stub_factory(localm=False, ctx_limit=65536)
    assert _url_backend(stub).context_limit() is None


def test_an_asked_window_rides_every_later_request_and_never_shrinks(stub_factory):
    stub = stub_factory(ctx_limit=65536)
    backend = _url_backend(stub)
    backend.reserve_context(40000)
    backend.reserve_context(36000)
    backend.chat([{"role": "user", "content": "hi"}])
    backend.chat([{"role": "user", "content": "again"}])
    assert [b["context_reserve"] for _m, _p, _a, b in stub.posts()] == [40000, 40000]
    backend.set_model("m")
    backend.chat([{"role": "user", "content": "new model"}])
    assert stub.posts()[-1][3]["context_reserve"] == HTTPBackend.AGENT_CONTEXT_RESERVE


def test_an_attached_backend_never_asks_the_peer_for_a_window(stub_factory):
    stub = stub_factory(ctx_limit=65536)
    backend = _url_backend(stub)
    backend.AGENT_CONTEXT_RESERVE = None
    assert backend.context_limit() is None
    backend.reserve_context(40000)
    backend.chat([{"role": "user", "content": "hi"}])
    assert "context_reserve" not in stub.posts()[-1][3]


def test_another_server_never_gets_the_asked_window(stub_factory):
    stub = stub_factory(localm=False)
    backend = _url_backend(stub)
    backend.reserve_context(40000)
    backend.chat([{"role": "user", "content": "hi"}])
    assert "context_reserve" not in stub.posts()[-1][3]


def test_the_backend_counts_the_prompt_with_the_servers_tokenizer(stub_factory):
    stub = stub_factory()
    backend = _url_backend(stub)
    n = backend.count_prompt_tokens([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"}])
    assert n == 4321
    (_m, path, _auth, body), = [s for s in stub.posts() if "count_tokens" in s[1]]
    assert path == "/v1/messages/count_tokens"
    assert body["system"] == "be brief"
    assert [m["role"] for m in body["messages"]] == ["user", "assistant"]


def test_a_server_that_is_not_a_localm_cannot_count(stub_factory):
    stub = stub_factory(localm=False)
    assert _url_backend(stub).count_prompt_tokens(
        [{"role": "user", "content": "hello"}]) is None
    assert not [s for s in stub.posts() if "count_tokens" in s[1]]


def test_a_refused_count_is_none(stub_factory):
    stub = stub_factory()
    stub.counted_tokens = None
    assert _url_backend(stub).count_prompt_tokens(
        [{"role": "user", "content": "hello"}]) is None


def test_a_count_the_server_says_is_an_estimate_is_not_used(stub_factory):
    stub = stub_factory()
    stub.count_exact = False
    assert _url_backend(stub).count_prompt_tokens(
        [{"role": "user", "content": "hello"}]) is None


def test_a_count_from_a_server_that_does_not_say_is_not_used(stub_factory):
    stub = stub_factory()
    stub.count_exact = None
    assert _url_backend(stub).count_prompt_tokens(
        [{"role": "user", "content": "hello"}]) is None
