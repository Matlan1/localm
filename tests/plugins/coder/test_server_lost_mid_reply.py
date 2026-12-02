# SPDX-License-Identifier: AGPL-3.0-or-later
"""A model server that goes away while the coder waits for its reply is
reported as a CoderServerError that names the server and says how to go on,
not as a crash with a bug report. A refused connection keeps its own message."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import requests

from localm.plugins.coder.backends import http as coder_http
from localm.plugins.coder.backends.http import CoderServerError, HTTPBackend

REPO = Path(__file__).resolve().parents[3]


class _Cutter(BaseHTTPRequestHandler):
    """Answers a chat POST with one stream chunk, then drops the socket
    without the closing chunk."""

    protocol_version = "HTTP/1.1"
    mode = "stream"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(n)
        if self.mode == "plain":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "100000")
            self.end_headers()
            self.wfile.write(b'{"choices": [')
            self.wfile.flush()
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            body = ("data: " + json.dumps(
                {"choices": [{"delta": {"content": "hel"}}]}) + "\n\n").encode()
            self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n")
            self.wfile.flush()
        self.connection.shutdown(socket.SHUT_RDWR)
        self.connection.close()
        self.close_connection = True


@pytest.fixture
def cutting_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Cutter)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _backend(port: int) -> HTTPBackend:
    return HTTPBackend(f"http://127.0.0.1:{port}/v1", "stub-model")


def test_stream_cut_mid_reply_is_a_coder_server_error(cutting_server):
    port = cutting_server.server_address[1]
    be = _backend(port)
    with pytest.raises(CoderServerError) as ei:
        list(be.chat_stream([{"role": "user", "content": "hi"}]))
    msg = str(ei.value)
    assert f"http://127.0.0.1:{port}/v1/chat/completions" in msg
    assert f"port {port}" in msg
    assert "stopped answering" in msg
    assert "was stopped" not in msg
    assert "localm coder --resume" in msg
    assert isinstance(ei.value.__cause__, requests.exceptions.RequestException)
    # Callers that treat a dropped connection as "this server cannot be used"
    # (the peer fallback, a cancelled run) keep recognising it.
    assert isinstance(ei.value, requests.exceptions.ConnectionError)


def test_plain_reply_cut_mid_body_is_a_coder_server_error(cutting_server):
    _Cutter.mode = "plain"
    try:
        port = cutting_server.server_address[1]
        with pytest.raises(CoderServerError) as ei:
            _backend(port).chat([{"role": "user", "content": "hi"}])
    finally:
        _Cutter.mode = "stream"
    assert "localm coder --resume" in str(ei.value)


def test_refused_connection_stays_a_connection_error():
    port = _closed_port()
    be = _backend(port)
    with pytest.raises(requests.exceptions.ConnectionError) as ei:
        be.chat([{"role": "user", "content": "hi"}])
    assert not isinstance(ei.value, CoderServerError)
    with pytest.raises(requests.exceptions.ConnectionError):
        list(be.chat_stream([{"role": "user", "content": "hi"}]))


def test_stop_recorded_in_the_registry_says_was_stopped(tmp_path, monkeypatch):
    from localm import instances
    import localm.config as cfg
    monkeypatch.setattr(cfg, "HOME_DIR", tmp_path)
    port = _closed_port()
    path = instances.register_instance(
        tmp_path, instance_id="abc123", port=port, host="127.0.0.1",
        root_dir=str(tmp_path), mode="full", token="t")
    coder_http._SERVER_ENTRY_IDS.pop(port, None)
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    coder_http._note_server_entry(url)
    assert coder_http._SERVER_ENTRY_IDS.get(port) == "abc123"
    monkeypatch.setattr(coder_http, "_STOP_RECORD_GRACE_S", 0.2)
    exc = requests.exceptions.ChunkedEncodingError("cut")
    # The entry is still there and its process (this one) is alive: not stopped.
    assert "stopped answering" in str(
        coder_http._lost_server_error(exc, url, mid_reply=True))
    instances.unregister_instance(path)
    assert "was stopped" in str(
        coder_http._lost_server_error(exc, url, mid_reply=True))
    coder_http._SERVER_ENTRY_IDS.pop(port, None)


def _run_coder(port: int, home: Path, proj: Path):
    env = dict(os.environ, LOCALM_HOME=str(home), PYTHONUTF8="1",
               PYTHONPATH=str(REPO))
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.json").write_text(json.dumps(
        {"mode": "full", "update_url": "", "bugreport_upload_url": ""}), encoding="utf-8")
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    installed = subprocess.run(
        [sys.executable, "-m", "localm", "plugin", "install", "coder"],
        env=env, capture_output=True, text=True, timeout=120, input="",
        creationflags=flags)
    assert installed.returncode == 0, installed.stdout + installed.stderr
    return subprocess.run(
        [sys.executable, "-m", "localm", "coder", "--no-server", "--url",
         f"http://127.0.0.1:{port}/v1", "-m", "stub-model", "--cwd", str(proj),
         "say hello"],
        env=env, capture_output=True, text=True, timeout=120, input="",
        creationflags=flags)


def test_coder_command_exits_1_without_a_bug_report(cutting_server, tmp_path):
    home, proj = tmp_path / "home", tmp_path / "proj"
    proj.mkdir()
    r = _run_coder(cutting_server.server_address[1], home, proj)
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "localm coder --resume" in out, out
    assert "unexpected error" not in out, out
    reports = [p for p in home.rglob("*")
               if p.is_file() and "report" in p.name.lower()
               and p.suffix in (".json", ".txt", ".md", ".zip")]
    assert not reports, reports
    saved = [p for p in (home / "checkpoints").rglob("*.json")
             if p.name != "projectmap.json"]
    assert saved, "the interrupted run left no checkpoint for --resume"
