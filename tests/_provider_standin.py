# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loopback server that answers like the Anthropic and OpenAI APIs and records
what it got: method, path, headers and JSON body."""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAT_REPLY = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
MESSAGES_REPLY = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
CHAT_EVENTS = [
    {"choices": [{"delta": {"content": "ok"}}]},
    {"choices": [{"delta": {}, "finish_reason": "stop"}]},
]
MESSAGES_EVENTS = [
    {"type": "message_start", "message": {"usage": {"input_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0,
     "delta": {"type": "text_delta", "text": "ok"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
     "usage": {"output_tokens": 1}},
    {"type": "message_stop"},
]


class Standin:
    def __init__(self):
        self.requests: list[dict] = []
        self.status = 200
        self.reply = None
        self.reply_headers: dict = {}
        self.url = ""

    @property
    def keys_seen(self) -> list:
        """The credential of each request: the bearer token or the x-api-key."""
        out = []
        for request in self.requests:
            headers = request["headers"]
            bearer = headers.get("authorization", "")
            out.append(headers.get("x-api-key") or bearer.removeprefix("Bearer "))
        return out


@contextmanager
def serving():
    """Yields a :class:`Standin` listening on 127.0.0.1; ``url`` ends in ``/v1``."""
    standin = Standin()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _answer(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            standin.requests.append({
                "method": self.command,
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": json.loads(raw) if raw else None,
            })
            body = standin.requests[-1]["body"]
            if standin.reply is None and standin.status == 200 and (body or {}).get("stream"):
                self._stream()
                return
            reply = standin.reply
            if reply is None:
                if self.path.endswith("/models"):
                    reply = {"data": []}
                elif self.path.endswith("/messages"):
                    reply = MESSAGES_REPLY
                else:
                    reply = CHAT_REPLY
            data = json.dumps(reply).encode("utf-8")
            self.send_response(standin.status)
            for name, value in standin.reply_headers.items():
                self.send_header(name, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self):
            """The same "ok" reply as server-sent events, as each API streams it."""
            events = (MESSAGES_EVENTS if self.path.endswith("/messages")
                      else CHAT_EVENTS)
            data = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
            data = (data + "data: [DONE]\n\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = _answer
        do_POST = _answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    standin.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield standin
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
