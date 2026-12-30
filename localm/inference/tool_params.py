# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the JSON schema of a tool says about its parameters, read once for every form
its calls are asked in: the names, the required ones, and the fixed values of one.

Pure Python: no engine, no web framework."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from localm.inference.tool_formats import resolved_schema

# The most parts of a choice that are read for its fixed values.
MAX_FIXED = 64


@dataclass(frozen=True)
class Params:
    """What a tool's schema says about its parameters: those it names, the required
    ones, the schema of any other (None when there is no other) and the whole schema,
    which each ``$ref`` starts from."""

    named: dict[str, Any]
    required: list[str]
    other: Any
    root: Any

    def schema(self, key: str) -> Any:
        return self.named.get(key, self.other)


def params_of(parameters: Any, root: Any = None) -> Optional[Params]:
    """The parameters of a tool's schema, or the keys of an object schema inside *root*;
    None when it does not name them as one object (``anyOf``, ``oneOf``, ``allOf``, or no
    object at all)."""
    root = parameters if root is None else root
    top = resolved_schema(parameters, root)
    if not isinstance(top, dict) or any(k in top for k in ("anyOf", "oneOf", "allOf", "enum", "const")):
        return None
    if top.get("type", "object") != "object":
        return None
    named = top.get("properties")
    named = dict(named) if isinstance(named, dict) else {}
    found = top.get("required")
    required = [r for r in found if isinstance(r, str)] if isinstance(found, list) else []
    for key in required:
        named.setdefault(key, True)
    extra = top.get("additionalProperties")
    if extra is True or extra is None and not named:
        extra = {}
    return Params(named, required, extra if isinstance(extra, dict) else None, root)


def fixed_values(schema: Any, root: Any) -> Optional[list[Any]]:
    """The values *schema* allows when it names each of them (``enum``, ``const``, the
    type ``null``, or a choice between such), else None, also when it has more than
    ``MAX_FIXED`` parts."""
    out: list[Any] = []
    parts = [schema]
    for part in parts:
        part = resolved_schema(part, root)
        if not isinstance(part, dict):
            return None
        choice = next((part[k] for k in ("anyOf", "oneOf") if isinstance(part.get(k), list)), None)
        if "const" in part:
            out.append(part["const"])
        elif isinstance(part.get("enum"), list) and part["enum"]:
            out += part["enum"]
        elif part.get("type") == "null":
            out.append(None)
        elif choice and len(parts) + len(choice) <= MAX_FIXED:
            parts += choice
        else:
            return None
    return out or None
