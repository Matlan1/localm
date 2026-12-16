# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gemma 4's native tool-call syntax: ``call:NAME{key:value,...}``.

A call is written between the model's own ``<|tool_call>`` and ``<tool_call|>``
tokens. Keys are bare; a string value stands between two ``<|"|>`` tokens and
holds its text as is (no escaping, so code keeps its quotes and backslashes);
a number, ``true``, ``false`` and ``null`` are bare; a list is ``[a,b]`` and a
mapping ``{key:value}``.

Pure Python: no engine, no web framework. Every scan is linear in the text."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

__all__ = [
    "QUOTE", "OPEN", "CLOSE", "GemmaSyntaxError", "object_end", "read_object",
    "read_call", "render_value", "render_args", "render_call", "is_faithful",
]

QUOTE = '<|"|>'
OPEN = "<|tool_call>"
CLOSE = "<tool_call|>"

_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_CALL_RE = re.compile(r"call:([A-Za-z0-9_.-]{1,64})")
_BARE_RE = re.compile(r"[^,}\]\s]+")
_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_WORDS = {"true": True, "false": False, "null": None, "none": None}
_MAX_DEPTH = 64


class GemmaSyntaxError(ValueError):
    """The text is not a Gemma call object; the message says where it broke."""


def _skip(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in " \t\r\n":
        i += 1
    return i


def object_end(text: str, i: int) -> int:
    """Index just past the brace-balanced ``{...}`` that starts at *i*, or -1.
    A ``<|"|>`` string is skipped whole, so a brace or quote inside it counts
    for nothing; a JSON ``"`` string is skipped with its escapes."""
    n = len(text)
    if i >= n or text[i] != "{":
        return -1
    depth = 0
    j = i
    while j < n:
        c = text[j]
        if c == "<" and text.startswith(QUOTE, j):
            close = text.find(QUOTE, j + len(QUOTE))
            if close < 0:
                return -1
            j = close + len(QUOTE)
            continue
        if c == '"':
            j += 1
            while j < n and text[j] != '"':
                if text[j] == "\\":
                    j += 1
                elif text[j] == "\n":
                    break
                j += 1
            j += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return -1


def _string(text: str, i: int) -> tuple[str, int]:
    if text.startswith(QUOTE, i):
        close = text.find(QUOTE, i + len(QUOTE))
        if close < 0:
            raise GemmaSyntaxError(f"a string opened at {i} is never closed")
        return text[i + len(QUOTE):close], close + len(QUOTE)
    j = i + 1
    n = len(text)
    while j < n and text[j] != '"':
        j += 2 if text[j] == "\\" else 1
    if j >= n:
        raise GemmaSyntaxError(f'a string opened at {i} is never closed')
    try:
        return json.loads(text[i:j + 1], strict=False), j + 1
    except (ValueError, RecursionError) as e:
        raise GemmaSyntaxError(f"the string at {i} is not valid: {e}") from None


def _value(text: str, i: int, depth: int) -> tuple[Any, int]:
    if depth > _MAX_DEPTH:
        raise GemmaSyntaxError("values nest too deep")
    i = _skip(text, i)
    if i >= len(text):
        raise GemmaSyntaxError("a value is missing at the end of the text")
    c = text[i]
    if text.startswith(QUOTE, i) or c == '"':
        return _string(text, i)
    if c == "{":
        return _object(text, i, depth + 1)
    if c == "[":
        items: list[Any] = []
        i = _skip(text, i + 1)
        while True:
            if i >= len(text):
                raise GemmaSyntaxError("a list is never closed")
            if text[i] == "]":
                return items, i + 1
            item, i = _value(text, i, depth + 1)
            items.append(item)
            i = _skip(text, i)
            if i < len(text) and text[i] == ",":
                i = _skip(text, i + 1)
    m = _BARE_RE.match(text, i)
    if m is None:
        raise GemmaSyntaxError(f"no value at {i}")
    word = m.group(0)
    if word.lower() in _WORDS:
        return _WORDS[word.lower()], m.end()
    if _NUMBER_RE.match(word):
        return (float(word) if any(ch in word for ch in ".eE") else int(word)), m.end()
    return word, m.end()


def _key(text: str, i: int) -> tuple[str, int]:
    if text.startswith(QUOTE, i) or text.startswith('"', i):
        return _string(text, i)
    m = _KEY_RE.match(text, i)
    if m is None:
        raise GemmaSyntaxError(f"no key at {i}")
    return m.group(0), m.end()


def _object(text: str, i: int, depth: int) -> tuple[dict, int]:
    out: dict[str, Any] = {}
    i = _skip(text, i + 1)
    while True:
        if i >= len(text):
            raise GemmaSyntaxError("an object is never closed")
        if text[i] == "}":
            return out, i + 1
        key, i = _key(text, i)
        i = _skip(text, i)
        if i >= len(text) or text[i] != ":":
            raise GemmaSyntaxError(f"no ':' after the key {key!r}")
        if key in out:
            raise GemmaSyntaxError(f"the key {key!r} is written twice")
        out[key], i = _value(text, i + 1, depth)
        i = _skip(text, i)
        if i < len(text) and text[i] == ",":
            i = _skip(text, i + 1)
        elif i < len(text) and text[i] != "}":
            raise GemmaSyntaxError(f"no ',' or '}}' after the value of {key!r}")


def read_object(text: str, i: int = 0) -> tuple[dict, int]:
    """``(arguments, end)`` of the object that starts at *i* (a ``{``), *end*
    just past its ``}``. Raises :class:`GemmaSyntaxError` when the text there
    is not one."""
    if i >= len(text) or text[i] != "{":
        raise GemmaSyntaxError(f"no '{{' at {i}")
    return _object(text, i, 0)


def read_call(text: str, i: int = 0) -> Optional[tuple[str, dict, int]]:
    """``(name, arguments, end)`` of the ``call:NAME{...}`` that starts at *i*
    (white space before it is skipped), or None when there is none or its
    object is not valid."""
    i = _skip(text, i)
    m = _CALL_RE.match(text, i)
    if m is None:
        return None
    j = _skip(text, m.end())
    try:
        args, end = read_object(text, j)
    except GemmaSyntaxError:
        return None
    return m.group(1), args, end


def is_faithful(value: Any) -> bool:
    """Whether :func:`render_value` of *value* reads back as *value*: no string
    in it holds a ``<|"|>`` token, which would end the string early."""
    if isinstance(value, str):
        return QUOTE not in value
    if isinstance(value, dict):
        return all(isinstance(k, str) and QUOTE not in k and is_faithful(v)
                   for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(is_faithful(v) for v in value)
    return True


def _render_key(key: Any) -> str:
    text = str(key)
    return text if _KEY_RE.fullmatch(text) else QUOTE + text + QUOTE


def render_value(value: Any) -> str:
    """*value* as the Gemma 4 chat template writes an argument: strings between
    ``<|"|>`` tokens, mappings with their keys sorted, bare numbers."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if isinstance(value, dict):
        return "{" + ",".join(f"{_render_key(k)}:{render_value(v)}"
                              for k, v in sorted(value.items())) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(render_value(v) for v in value) + "]"
    return str(value)


def render_args(args: dict) -> str:
    """The arguments object of a call: ``{key:value,...}``, keys sorted."""
    return render_value(args)


def render_call(name: str, args: dict) -> str:
    """The whole call as history shows it: ``<|tool_call>call:NAME{...}<tool_call|>``."""
    return f"{OPEN}call:{name}{render_args(args)}{CLOSE}"
