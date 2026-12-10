# SPDX-License-Identifier: AGPL-3.0-or-later
"""The coder's HTTP backend waits for a model server on this machine however
long its reply takes; a server elsewhere keeps the read timeout."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from localm.plugins.coder.backends.http import HTTPBackend


class _SlowChat(BaseHTTPRequestHandler):
    delay = 1.5

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        time.sleep(self.delay)
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {"choices": [{"delta": {"content": "slow reply"}, "finish_reason": None}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            done = {"choices": [{"delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode())
            return
        payload = json.dumps({"choices": [{"message": {"role": "assistant",
                                                       "content": "slow reply"},
                                           "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 1, "completion_tokens": 2,
                                        "total_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *a):
        pass


@pytest.fixture
def slow_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowChat)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_reply_slower_than_the_timeout_from_a_local_server_arrives(slow_server):
    backend = HTTPBackend(slow_server, "stub", timeout=1)
    assert "slow reply" in backend.chat([{"role": "user", "content": "hi"}])


def test_a_stream_slower_than_the_timeout_from_a_local_server_arrives(slow_server):
    backend = HTTPBackend(slow_server, "stub", timeout=1)
    text = "".join(backend.chat_stream([{"role": "user", "content": "hi"}]))
    assert "slow reply" in text


def test_a_server_elsewhere_keeps_the_read_timeout():
    backend = HTTPBackend("http://192.0.2.10:8080/v1", "stub", timeout=7,
                          trusted_peer=True)
    assert backend._call_timeout() == 7


def test_a_local_server_has_a_connect_timeout_and_no_read_timeout():
    backend = HTTPBackend("http://localhost:8080/v1", "stub", timeout=7)
    assert backend._call_timeout() == (7, None)
