# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Anthropic Messages API: the items of a request."""
from __future__ import annotations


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
