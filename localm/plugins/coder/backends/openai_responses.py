# SPDX-License-Identifier: AGPL-3.0-or-later
"""The OpenAI Responses API: the items of a request."""
from __future__ import annotations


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
