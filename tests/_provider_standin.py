# SPDX-License-Identifier: AGPL-3.0-or-later
"""A loopback server that answers like the Anthropic and OpenAI APIs and records
what it got: method, path, headers and JSON body.

A request to ``/messages`` or ``/responses`` that breaks a documented rule of
that API (an unanswered tool call, a misplaced system message, a refused field,
reasoning whose conversation changed) is answered 400 and listed in
:attr:`Standin.violations`. :attr:`Standin.script` holds the replies to give, one
per request; when it is empty the reply is the text "ok"."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote

from localm.plugins.coder import providers

CHAT_REPLY = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
MESSAGES_REPLY = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
RESPONSES_REPLY = {"status": "completed", "output": [
    {"type": "message", "role": "assistant",
     "content": [{"type": "output_text", "text": "ok"}]}]}
# Models that refuse sampling settings.
_NO_SAMPLING = ("claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "gpt-6")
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
        self.script: list[dict] = []
        self.violations: list[str] = []
        #: OpenAI reasoning items dropped because what preceded them changed.
        self.dropped_reasoning = 0
        #: What ``GET /models/{id}`` answers, None for the ``model_rows`` row
        #: of that id, else 404.
        self.model_entry = None
        #: A status ``GET /models/{id}`` answers with instead, None for none.
        self.model_status = None
        #: What ``GET /models`` lists, ``page_size`` rows to a page.
        self.model_rows: list = []
        self.page_size = 1000

    def page(self, query: dict) -> dict:
        """One page of ``model_rows``, starting after ``after_id``."""
        ids = [r.get("id") if isinstance(r, dict) else None for r in self.model_rows]
        after = (query.get("after_id") or query.get("after") or [None])[0]
        start = ids.index(after) + 1 if after and after in ids else 0
        rows = self.model_rows[start:start + self.page_size]
        more = start + self.page_size < len(self.model_rows)
        return {"data": rows, "has_more": more,
                "last_id": ids[start + len(rows) - 1] if rows else None}

    @property
    def keys_seen(self) -> list:
        """The credential of each request, the lookups of models aside: the
        bearer token or the x-api-key."""
        out = []
        for request in (r for r in self.requests if "/models" not in r["path"]):
            headers = request["headers"]
            bearer = headers.get("authorization", "")
            out.append(headers.get("x-api-key") or bearer.removeprefix("Bearer "))
        return out


def _digest(*parts) -> str:
    text = json.dumps(parts, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def _without_thinking(messages: list) -> list:
    out = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            content = [b for b in content if b.get("type") != "thinking"]
        out.append({"role": message.get("role"), "content": content})
    return out


def _blocks(message: dict) -> list:
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content or []


def check_messages(body: dict, betas: str, refuse: tuple) -> str:
    """What rule of the Messages API *body* breaks, or ""."""
    messages, tools = body.get("messages") or [], body.get("tools") or []
    model = str(body.get("model", ""))
    if not body.get("max_tokens"):
        return "max_tokens: field required"
    for field in ("temperature", "top_p", "top_k"):
        if field in body and model.startswith(_NO_SAMPLING):
            return f"`{field}` is not supported for this model"
    for word in refuse:
        if word in body or word in json.dumps(messages) or word in betas:
            return f"{word}: not supported"
    if not messages or messages[0].get("role") != "user":
        return "messages: the first message must be a user message"
    if tools and all(t.get("defer_loading") for t in tools):
        return "at least one tool must not be deferred"
    if body.get("context_management") and "context-management" not in betas:
        return "context_management requires its beta header"
    declared = {t["name"] for t in tools}
    waiting: set = set()
    for i, message in enumerate(messages):
        role = message.get("role")
        blocks = _blocks(message)
        if role == "system":
            if i == 0 or messages[i - 1].get("role") != "user":
                return "a system message must follow a user turn"
            if i + 1 < len(messages) and messages[i + 1].get("role") != "assistant":
                return "a system message must end the array or precede an assistant turn"
            for block in blocks:
                if block.get("type") not in ("tool_addition", "tool_removal"):
                    continue
                if "inline-tools" not in betas:
                    return "tool_addition requires the inline-tools beta header"
                tool = block["tool"]
                if tool["type"] == "tool_definition":
                    declared.add(tool["definition"]["name"])
                elif tool["name"] not in declared:
                    return f"tool_reference_unresolved: {tool['name']}"
        elif role == "assistant":
            if waiting:
                return f"tool_use ids without a tool_result: {sorted(waiting)}"
            for block in blocks:
                if block.get("type") == "tool_use":
                    if not isinstance(block.get("input"), dict):
                        return "tool_use.input: must be an object"
                    waiting.add(block["id"])
                if block.get("type") == "text" and not block.get("text"):
                    return "text content blocks must be non-empty"
                if block.get("type") == "thinking":
                    expected = _digest(body.get("system"), tools,
                                       _without_thinking(messages[:i]))
                    if block.get("signature") != expected:
                        return "thinking block is bound to a different conversation"
        else:
            results = [b for b in blocks if b.get("type") == "tool_result"]
            if results and blocks[:len(results)] != results:
                return "tool_result blocks must come first"
            ids = {b["tool_use_id"] for b in results}
            if ids - waiting:
                return f"unexpected tool_use_id: {sorted(ids - waiting)}"
            waiting -= ids
            if waiting:
                return f"tool_use ids without a tool_result: {sorted(waiting)}"
    return ""


def check_responses(body: dict, refuse: tuple) -> str:
    """What rule of the Responses API *body* breaks, or ""."""
    items = body.get("input") or []
    if body.get("store") is not False:
        return "store must be false here"
    for field in ("temperature", "top_p"):
        if field in body and str(body.get("model", "")).startswith(_NO_SAMPLING):
            return f"Unsupported parameter: {field}"
    for word in refuse:
        if word in body or word in json.dumps(items):
            return f"{word}: not supported"
    waiting: set = set()
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            waiting.add(item["call_id"])
        elif kind == "function_call_output":
            if item["call_id"] not in waiting:
                return f"No tool call found for call_id {item['call_id']}"
            waiting.discard(item["call_id"])
        elif waiting and item.get("role") in ("user", "assistant"):
            return f"No tool output found for {sorted(waiting)}"
    if waiting:
        return f"No tool output found for {sorted(waiting)}"
    return ""


def _claude_reply(body: dict, turn: dict, number: int) -> dict:
    blocks: list = []
    if turn.get("thinking", True):
        blocks.append({"type": "thinking", "thinking": "hmm", "signature": _digest(
            body.get("system"), body.get("tools") or [],
            _without_thinking(body["messages"]))})
    if turn.get("text"):
        blocks.append({"type": "text", "text": turn["text"]})
    for k, (name, args) in enumerate(turn.get("calls") or []):
        blocks.append({"type": "tool_use", "id": f"toolu_{number}_{k}", "name": name,
                       "input": args})
    stop = turn.get("stop") or ("tool_use" if turn.get("calls") else "end_turn")
    return {"content": blocks, "stop_reason": stop,
            "usage": {"input_tokens": 5, "cache_read_input_tokens": 3,
                      "output_tokens": 2}}


def _claude_events(reply: dict) -> list:
    events: list = [{"type": "message_start", "message": {"usage": {
        k: v for k, v in reply["usage"].items() if k != "output_tokens"}}}]
    for i, block in enumerate(reply["content"]):
        kind = block["type"]
        start = dict(block)
        deltas = []
        if kind == "thinking":
            start.update(thinking="", signature="")
            deltas = [{"type": "thinking_delta", "thinking": block["thinking"]},
                      {"type": "signature_delta", "signature": block["signature"]}]
        elif kind == "text":
            start["text"] = ""
            deltas = [{"type": "text_delta", "text": block["text"]}]
        elif kind == "tool_use":
            start["input"] = {}
            written = block["input"] if isinstance(block["input"], str) \
                else json.dumps(block["input"])
            deltas = [{"type": "input_json_delta", "partial_json": written}]
        events.append({"type": "content_block_start", "index": i, "content_block": start})
        events.extend({"type": "content_block_delta", "index": i, "delta": d}
                      for d in deltas)
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta", "delta": {"stop_reason": reply["stop_reason"]},
                   "usage": {"output_tokens": reply["usage"]["output_tokens"]}})
    events.append({"type": "message_stop"})
    return events


def _openai_reply(body: dict, turn: dict, number: int) -> dict:
    output: list = []
    if turn.get("thinking", True):
        output.append({"type": "reasoning", "id": f"rs_{number}", "summary": [],
                       "encrypted_content": _digest(
                           body.get("instructions"), body.get("tools") or [],
                           body["input"])})
    if turn.get("text"):
        output.append({"type": "message", "role": "assistant", "phase": "final",
                       "content": [{"type": "output_text", "text": turn["text"]}]})
    for k, (name, args) in enumerate(turn.get("calls") or []):
        output.append({"type": "function_call", "id": f"fc_{number}_{k}",
                       "call_id": f"call_{number}_{k}", "name": name,
                       "arguments": args if isinstance(args, str) else json.dumps(args)})
    return {"status": "completed", "output": output, "usage": {
        "input_tokens": 8, "input_tokens_details": {"cached_tokens": 3},
        "output_tokens": 2}}


def _openai_events(reply: dict) -> list:
    events: list = []
    for item in reply["output"]:
        if item["type"] == "message":
            events.append({"type": "response.output_text.delta",
                           "delta": item["content"][0]["text"]})
        events.append({"type": "response.output_item.done", "item": item})
    events.append({"type": "response.completed",
                   "response": {k: v for k, v in reply.items() if k != "output"}})
    return events


def point_at(server, monkeypatch):
    """Make both providers' base URLs *server*'s."""
    for name, provider in list(providers.PROVIDERS.items()):
        monkeypatch.setitem(providers.PROVIDERS, name,
                            dataclasses.replace(provider, base_url=f"{server.url}/{name}"))


@contextmanager
def serving(refuse: tuple = ()):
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
            if (standin.reply is None and standin.status == 200
                    and self.command == "POST"
                    and self.path.endswith(("/messages", "/responses"))):
                self._provider(body)
                return
            if (self.command == "GET" and "/models/" in self.path
                    and standin.status == 200 and standin.reply is None):
                wanted = unquote(self.path.split("?")[0].rsplit("/models/", 1)[1])
                entry = None if standin.model_status else standin.model_entry or next(
                    (r for r in standin.model_rows
                     if isinstance(r, dict) and r.get("id") == wanted), None)
                self._json(standin.model_status or (200 if entry else 404),
                           entry or {"error": {"message": "no"}})
                return
            path, _, query = self.path.partition("?")
            if (self.command == "GET" and path.endswith("/models")
                    and standin.status == 200 and standin.reply is None):
                self._json(200, standin.page(parse_qs(query)))
                return
            if standin.reply is None and standin.status == 200 and (body or {}).get("stream"):
                self._stream()
                return
            reply = standin.reply
            if reply is None:
                if self.path.endswith("/messages"):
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

        def _json(self, status, payload):
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _events(self, events):
            data = "".join(f"data: {json.dumps(e)}\n\n" for e in events)
            data = data.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _provider(self, body):
            claude = self.path.endswith("/messages")
            betas = self.headers.get("anthropic-beta", "")
            problem = (check_messages(body, betas, refuse) if claude
                       else check_responses(body, refuse))
            if problem:
                standin.violations.append(problem)
                self._json(400, {"type": "error", "error": {
                    "type": "invalid_request_error", "message": problem}})
                return
            if not claude:
                seen: list = []
                for item in body["input"]:
                    if item.get("type") == "reasoning" and item["encrypted_content"] != _digest(
                            body.get("instructions"), body.get("tools") or [], seen):
                        standin.dropped_reasoning += 1
                    seen.append(item)
            number = len(standin.requests)
            turn = standin.script.pop(0) if standin.script else {"text": "ok",
                                                                "thinking": False}
            make = _claude_reply if claude else _openai_reply
            reply = make(body, turn, number)
            if not body.get("stream"):
                self._json(200, reply)
                return
            self._events((_claude_events if claude else _openai_events)(reply))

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
