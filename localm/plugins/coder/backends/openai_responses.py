# SPDX-License-Identifier: AGPL-3.0-or-later
"""The OpenAI Responses API: the items of a request, the request body and the
reading of a reply, whole or streamed."""
from __future__ import annotations

import json
from typing import Optional

from .provider_reply import ProviderError, ProviderReply

# Context windows by model name prefix, the longest match first.
_WINDOWS = (("gpt-6", 1_050_000), ("gpt-5.4", 1_050_000), ("gpt-5", 400_000),
            ("gpt-4.1", 1_047_576), ("gpt-4o", 128_000), ("o3", 200_000),
            ("o4", 200_000))


def window(model: str) -> Optional[int]:
    """The context window of *model*, or None for a model not listed."""
    return next((size for prefix, size in _WINDOWS if model.startswith(prefix)), None)


def body(model: str, system: str, items: list, tools: list, *, stream: bool,
         max_tokens: Optional[int], settings: dict, offered: set) -> dict:
    """The request body. A declared or added tool outside *offered* is kept
    from the model through ``tool_choice``."""
    out: dict = {"model": model, "input": items, "stream": stream, "store": False,
                 "include": ["reasoning.encrypted_content"], **settings}
    if system:
        out["instructions"] = system
    if max_tokens:
        out["max_output_tokens"] = max_tokens
    names = [t["name"] for t in tools]
    for item in items:
        if item.get("type") == "additional_tools":
            names.extend(t["name"] for t in item.get("tools") or [])
    if tools:
        out["tools"] = tools
    if names:
        out["tool_choice"] = "auto" if set(names) <= offered else {
            "type": "allowed_tools", "mode": "auto",
            "tools": [{"type": "function", "name": n} for n in names if n in offered]}
    return out


def _usage(usage: dict) -> dict:
    prompt = int(usage.get("input_tokens") or 0)
    done = int(usage.get("output_tokens") or 0)
    details = usage.get("input_tokens_details") or {}
    return {"prompt_tokens": prompt, "completion_tokens": done,
            "total_tokens": prompt + done,
            "cached_tokens": int(details.get("cached_tokens") or 0)}


def _reply(response: dict, output: list) -> ProviderReply:
    text, reasoning, calls, refusal = [], [], [], ""
    raw_arguments: dict[str, str] = {}
    broken: set[str] = set()
    for item in output:
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if part.get("type") == "output_text":
                    text.append(str(part.get("text") or ""))
                elif part.get("type") == "refusal":
                    refusal = str(part.get("refusal") or "no reason given")
        elif kind == "reasoning":
            reasoning.extend(str(p.get("text") or "") for p in item.get("summary") or [])
        elif kind == "function_call":
            written = str(item.get("arguments") or "")
            try:
                arguments = json.loads(written or "{}")
            except (ValueError, RecursionError):
                arguments = None
                broken.add(str(item.get("call_id")))
                raw_arguments[str(item.get("call_id"))] = written
            calls.append((str(item.get("call_id")), str(item.get("name")), arguments))
    details = response.get("incomplete_details") or {}
    if response.get("status") == "incomplete":
        finish = ("length" if details.get("reason") == "max_output_tokens"
                  else str(details.get("reason") or "incomplete"))
    else:
        finish = "refusal" if refusal else "tool_calls" if calls else "stop"
    keep = not refusal and (bool("".join(text)) or any(i not in broken for i, _n, _a in calls))
    removed = [t for t in response.get("input_transformations") or [] if isinstance(t, dict)]
    return ProviderReply(
        raw=output, text="".join(text), reasoning="".join(reasoning), calls=calls,
        finish=finish, usage=_usage(response.get("usage") or {}), keep=keep,
        refusal=refusal, raw_arguments=raw_arguments, removed_reasoning=removed,
        cut=broken)


def read_reply(data: dict) -> ProviderReply:
    """A whole (not streamed) reply."""
    error = data.get("error")
    if isinstance(error, dict) and error:
        raise ProviderError(str(error.get("code") or ""), str(error.get("message") or ""))
    return _reply(data, [i for i in data.get("output") or [] if isinstance(i, dict)])


class StreamReader:
    """Builds the reply from the stream's events."""

    def __init__(self) -> None:
        self.done = False
        self._items: list = []
        self._response: dict = {}

    def feed(self, event: dict) -> tuple[str, str]:
        """``(visible text, reasoning text)`` that *event* adds. Raises
        :class:`ProviderError` for a failed reply."""
        kind = event.get("type")
        if kind == "response.output_text.delta":
            return str(event.get("delta") or ""), ""
        if kind == "response.reasoning_summary_text.delta":
            return "", str(event.get("delta") or "")
        if kind == "response.output_item.done":
            item = event.get("item")
            if isinstance(item, dict):
                self._items.append(item)
        elif kind in ("response.completed", "response.incomplete"):
            self._response = event.get("response") or {}
            self.done = True
        elif kind in ("response.failed", "error"):
            holder = event.get("response") if kind == "response.failed" else event
            error = (holder or {}).get("error") or holder or {}
            raise ProviderError(str(error.get("code") or ""), str(error.get("message") or ""))
        return "", ""

    def reply(self) -> ProviderReply:
        return _reply(self._response, self._items)


def _definition(tool: dict) -> dict:
    fn = tool.get("function", tool)
    return {"type": "function", "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
            "strict": False}


class _Api:
    name = "openai"

    def user(self, text: str) -> list:
        return [{"role": "user", "content": text}]

    def assistant(self, text: str) -> list:
        return [{"role": "assistant", "content": text}]

    def reply(self, output: list) -> list:
        return list(output)

    def results(self, pairs: list, after: str) -> list:
        items: list = [{"type": "function_call_output", "call_id": call_id, "output": text}
                       for call_id, text in pairs]
        if after:
            items.extend(self.user(after))
        return items

    def notes(self, tool: str, text: str) -> list:
        """A call of *tool* and its result *text*."""
        call_id = f"call_{tool}"
        return [{"type": "function_call", "call_id": call_id, "name": tool,
                 "arguments": "{}"},
                {"type": "function_call_output", "call_id": call_id, "output": text}]

    def tool_name(self, tool: dict) -> str:
        return tool.get("name", "")

    def offers(self, tools: list, offered: set) -> set:
        """Every enabled tool is declared from the start."""
        return {t["function"]["name"] for t in tools}

    def declare(self, tools: list, offered: set) -> list:
        return [_definition(t) for t in tools]

    def change(self, instructions: list, definitions: list, references: list,
               removed: list) -> list:
        """Items for the new instructions and the tools not declared yet. A
        removed tool is kept out through ``tool_choice``."""
        items: list = [{"role": "developer", "content": text} for text in instructions]
        if definitions:
            items.append({"type": "additional_tools", "role": "developer",
                          "tools": [_definition(t) for t in definitions]})
        return items

    def merge(self, earlier: dict, change: list) -> list:
        return [earlier, *change]

    def is_change(self, item: dict) -> bool:
        return item.get("type") == "additional_tools" or item.get("role") == "developer"

    def is_reply_tail(self, item: dict) -> bool:
        """Whether a change may not follow *item*."""
        return False


API = _Api()
