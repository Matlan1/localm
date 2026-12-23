# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Anthropic Messages API: the items of a request, the request body and
the reading of a reply, whole or streamed."""
from __future__ import annotations

import json
from typing import Optional

from .provider_reply import ProviderError, ProviderReply

# Tokens of reply asked for when the model's entry does not say how many it takes.
DEFAULT_MAX_TOKENS = 16_000
TOOL_CHANGE_BETA = "inline-tools-2026-09-15"
CONTEXT_EDIT_BETA = "context-management-2025-06-27"
# Declared tools whose results the API never clears.
KEPT_TOOLS = ("project_notes",)
_CLEAR_TRIGGER_SHARE = 0.6
_CLEAR_KEEP_CALLS = 8
_CLEAR_AT_LEAST = 10_000


def model_facts(entry: object) -> dict:
    """The facts a ``GET /models/{id}`` entry states: ``max_tokens``,
    ``window``, ``adaptive`` and ``context_editing``. A fact the entry does not
    state is absent."""
    facts: dict = {}
    if not isinstance(entry, dict):
        return facts
    for key, name in (("max_tokens", "max_tokens"), ("max_input_tokens", "window")):
        value = entry.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            facts[name] = value
    caps = entry.get("capabilities")
    if not isinstance(caps, dict):
        return facts
    for path, name in ((("thinking", "types", "adaptive"), "adaptive"),
                       (("context_management", "clear_tool_uses_20250919"),
                        "context_editing")):
        node: object = caps
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, dict) and isinstance(node.get("supported"), bool):
            facts[name] = node["supported"]
    return facts


def body(model: str, system: str, items: list, tools: list, *, stream: bool,
         max_tokens: int, settings: dict, thinking: bool,
         clear_window: Optional[int]) -> tuple[dict, list]:
    """``(request body, anthropic-beta values)``. *clear_window* is the model's
    window when the API is to clear old tool results, else None."""
    out: dict = {"model": model, "messages": items, "stream": stream,
                 "max_tokens": max_tokens, "cache_control": {"type": "ephemeral"},
                 **settings}
    betas = []
    if system:
        out["system"] = system
    if tools:
        out["tools"] = tools
    changes = any(
        item.get("role") == "system" and isinstance(item.get("content"), list)
        and any(b.get("type") in ("tool_addition", "tool_removal") for b in item["content"])
        for item in items)
    if changes or any(t.get("defer_loading") for t in tools):
        betas.append(TOOL_CHANGE_BETA)
    if thinking:
        out["thinking"] = {"type": "adaptive", "display": "summarized"}
    if clear_window and tools:
        edit: dict = {
            "type": "clear_tool_uses_20250919",
            "trigger": {"type": "input_tokens",
                        "value": int(clear_window * _CLEAR_TRIGGER_SHARE)},
            "keep": {"type": "tool_uses", "value": _CLEAR_KEEP_CALLS},
            "clear_at_least": {"type": "input_tokens", "value": _CLEAR_AT_LEAST}}
        kept = [t["name"] for t in tools if t.get("name") in KEPT_TOOLS]
        if kept:
            edit["exclude_tools"] = kept
        out["context_management"] = {"edits": [edit]}
        betas.append(CONTEXT_EDIT_BETA)
    return out, betas


def _usage(usage: dict, output: int = 0) -> dict:
    prompt = sum(int(usage.get(k) or 0) for k in (
        "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    done = int(usage.get("output_tokens") or output)
    return {"prompt_tokens": prompt, "completion_tokens": done,
            "total_tokens": prompt + done,
            "cached_tokens": int(usage.get("cache_read_input_tokens") or 0)}


def _reply(blocks: list, stop: object, usage: dict, details: object,
           broken: set) -> ProviderReply:
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    reasoning = "".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking")
    calls = [(b.get("id", ""), b.get("name", ""),
              None if b.get("id", "") in broken else b.get("input"))
             for b in blocks if b.get("type") == "tool_use"]
    finish = stop if isinstance(stop, str) else ""
    refusal = ""
    if finish == "refusal":
        category = details.get("category") if isinstance(details, dict) else None
        refusal = str(category or "no category given")
    keep = not refusal and (bool(text) or any(i not in broken for i, _n, _a in calls))
    return ProviderReply(
        raw=blocks, text=text, reasoning=reasoning, calls=calls,
        finish="length" if finish == "max_tokens" else finish,
        usage=usage, keep=keep, refusal=refusal, cut=broken)


def read_reply(data: dict) -> ProviderReply:
    """A whole (not streamed) reply."""
    blocks = [b for b in data.get("content") or [] if isinstance(b, dict)]
    return _reply(blocks, data.get("stop_reason"), _usage(data.get("usage") or {}),
                  data.get("stop_details"), set())


class StreamReader:
    """Builds the reply from the stream's events."""

    def __init__(self) -> None:
        self.done = False
        self._blocks: dict[int, dict] = {}
        self._partial: dict[int, str] = {}
        self._usage: dict = {}
        self._output = 0
        self._stop: object = None
        self._details: object = None
        #: Context edits the API reported applying.
        self.applied_edits: list = []

    def feed(self, event: dict) -> tuple[str, str]:
        """``(visible text, reasoning text)`` that *event* adds. Raises
        :class:`ProviderError` for an error event."""
        kind = event.get("type")
        index = event.get("index", 0)
        if kind == "message_start":
            self._usage = dict((event.get("message") or {}).get("usage") or {})
        elif kind == "content_block_start":
            self._blocks[index] = dict(event.get("content_block") or {})
            return str(self._blocks[index].get("text") or ""), ""
        elif kind == "content_block_delta":
            return self._delta(index, event.get("delta") or {})
        elif kind == "message_delta":
            delta = event.get("delta") or {}
            self._stop = delta.get("stop_reason") or self._stop
            self._details = delta.get("stop_details") or self._details
            self._output = int((event.get("usage") or {}).get("output_tokens") or 0)
            managed = event.get("context_management")
            if isinstance(managed, dict):
                self.applied_edits = managed.get("applied_edits") or []
        elif kind == "message_stop":
            self.done = True
        elif kind == "error":
            error = event.get("error") or {}
            raise ProviderError(str(error.get("type") or ""), str(error.get("message") or ""))
        return "", ""

    def _delta(self, index: int, delta: dict) -> tuple[str, str]:
        block = self._blocks.setdefault(index, {"type": "text", "text": ""})
        kind = delta.get("type")
        if kind == "text_delta":
            piece = str(delta.get("text") or "")
            block["text"] = block.get("text", "") + piece
            return piece, ""
        if kind == "thinking_delta":
            piece = str(delta.get("thinking") or "")
            block["thinking"] = block.get("thinking", "") + piece
            return "", piece
        if kind == "signature_delta":
            block["signature"] = block.get("signature", "") + str(delta.get("signature") or "")
        elif kind == "input_json_delta":
            self._partial[index] = self._partial.get(index, "") + str(
                delta.get("partial_json") or "")
        elif kind == "citations_delta":
            block.setdefault("citations", []).append(delta.get("citation"))
        return "", ""

    def reply(self) -> ProviderReply:
        broken: set[str] = set()
        blocks = []
        raw_arguments: dict[str, str] = {}
        for index in sorted(self._blocks):
            block = self._blocks[index]
            if block.get("type") == "tool_use":
                written = self._partial.get(index, "")
                try:
                    block["input"] = json.loads(written) if written else block.get("input") or {}
                except (ValueError, RecursionError):
                    broken.add(block.get("id", ""))
                    raw_arguments[block.get("id", "")] = written
                    block["input"] = {}
            blocks.append(block)
        usage = _usage(self._usage, self._output)
        usage["completion_tokens"] = self._output or usage["completion_tokens"]
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        out = _reply(blocks, self._stop, usage, self._details, broken)
        out.raw_arguments = raw_arguments
        return out


def _definition(tool: dict) -> dict:
    fn = tool.get("function", tool)
    return {"name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}})}


def _reference(name: str) -> dict:
    return {"type": "tool_reference", "name": name}


class _Api:
    name = "anthropic"

    def user(self, text: str) -> list:
        return [{"role": "user", "content": text}]

    def assistant(self, text: str) -> list:
        return [{"role": "assistant", "content": text}]

    def reply(self, blocks: list) -> list:
        return [{"role": "assistant", "content": blocks}]

    def results(self, pairs: list, after: str) -> list:
        content: list = [{"type": "tool_result", "tool_use_id": call_id, "content": text}
                         for call_id, text in pairs]
        if after:
            content.append({"type": "text", "text": after})
        return [{"role": "user", "content": content}]

    def notes(self, tool: str, text: str) -> list:
        """A call of *tool* and its result *text*."""
        return [{"role": "assistant", "content": [
            {"type": "tool_use", "id": f"toolu_{tool}", "name": tool, "input": {}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"toolu_{tool}", "content": text}]}]

    def tool_name(self, tool: dict) -> str:
        return tool.get("name", "")

    def offers(self, tools: list, offered: set) -> set:
        return {t["function"]["name"] for t in tools} & set(offered)

    def declare(self, tools: list, offered: set) -> list:
        """Every enabled tool; one the model may not call yet is declared with
        ``defer_loading``, unless none would be left loaded."""
        out = []
        for tool in tools:
            entry = _definition(tool)
            if entry["name"] not in offered:
                entry["defer_loading"] = True
            out.append(entry)
        if out and all(t.get("defer_loading") for t in out):
            for entry in out:
                del entry["defer_loading"]
        return out

    def change(self, instructions: list, definitions: list, references: list,
               removed: list) -> list:
        """One ``system`` message holding the changes, or nothing."""
        content: list = [{"type": "text", "text": text} for text in instructions]
        content.extend({"type": "tool_addition",
                        "tool": {"type": "tool_definition", "definition": _definition(t)}}
                       for t in definitions)
        content.extend({"type": "tool_addition", "tool": _reference(n)} for n in references)
        content.extend({"type": "tool_removal", "tool": _reference(n)} for n in removed)
        return [{"role": "system", "content": content}] if content else []

    def merge(self, earlier: dict, change: list) -> list:
        return [{"role": "system",
                 "content": [*earlier["content"], *change[0]["content"]]}]

    def is_change(self, item: dict) -> bool:
        return item.get("role") == "system"

    def is_reply_tail(self, item: dict) -> bool:
        """Whether a change may not follow *item*."""
        return item.get("role") == "assistant"


API = _Api()
