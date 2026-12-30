# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenAI-style tool calling for any chat model.

The model is told about the tools in its system prompt and asked to answer a
call as ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``; the
reply is parsed back into calls. A grammar built from the tools' JSON schemas
guarantees the call is well formed: a lazy one for ``tool_choice: "auto"`` (free
text until the model opens a ``<tool_call>``), a forced one for ``"required"``
or a named function. Earlier calls and their results in the conversation are
rendered in the same format.

A call the model leaves unfinished, or whose JSON it breaks, is a *broken* call: it
keeps its arguments as far as they were written, and ends the reply. The grammar of a
request (``tool_grammar`` with *way_out*) lets the model break it instead of
closing it early.

Pure Python: no engine, no web framework."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from localm.inference.gbnf import TOOL_CALL_TRIGGER, check_grammar_structure
from localm.inference.json_schema_grammar import (
    SchemaGrammarError, literal, loosen_schema, schema_to_grammar,
)
from localm.textguard import compose, untrusted_span

MAX_TOOLS = 64
MAX_TOOLS_BYTES = 65536
OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"
FUNCTION_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_RESPONSE_TAG = re.compile(r"<((?:\s*/)?\s*tool_response)", re.IGNORECASE)


class ToolsError(ValueError):
    """The tools or tool_choice of a request are malformed."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolChoice:
    kind: str                      # "auto", "none", "required" or "function"
    name: Optional[str] = None


@dataclass
class ParsedCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    index: int = 0
    # A broken call: its arguments as written, which are no JSON object, and the text
    # after its opening tag. None for a whole call.
    raw: Optional[str] = None
    body: str = ""

    @property
    def broken(self) -> bool:
        return self.raw is not None

    def arguments_json(self) -> str:
        """The arguments as JSON; those of a broken call as far as written."""
        if self.raw is not None:
            return self.raw
        return json.dumps(self.arguments, ensure_ascii=False, separators=(",", ":"))

    def as_openai(self, with_index: bool = False) -> dict[str, Any]:
        """The call as an OpenAI ``tool_calls`` entry (with ``index`` in a stream delta)."""
        out: dict[str, Any] = {"id": self.id, "type": "function", "function": {
            "name": self.name, "arguments": self.arguments_json()}}
        if with_index:
            out = {"index": self.index, **out}
        return out

    def block(self) -> str:
        """The call written the way the model writes it; a broken one as the model
        wrote it, without a closing tag."""
        if self.broken:
            return OPEN_TAG + self.body
        return _call_text({"name": self.name, "arguments": self.arguments})


# ------------------------------------------------------------------ request


def validate_tools(tools: Any) -> list[Tool]:
    """The request's ``tools`` as :class:`Tool` objects; raises :class:`ToolsError`."""
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ToolsError("tools must be a list")
    if len(tools) > MAX_TOOLS:
        raise ToolsError(f"at most {MAX_TOOLS} tools are supported")
    out: list[Tool] = []
    for i, item in enumerate(tools):
        if not isinstance(item, dict) or item.get("type", "function") != "function":
            raise ToolsError(f"tools[{i}] must be a function tool")
        fn = item.get("function")
        if not isinstance(fn, dict):
            raise ToolsError(f"tools[{i}].function must be an object")
        name = fn.get("name")
        if not isinstance(name, str) or not FUNCTION_NAME.match(name):
            raise ToolsError(
                f"tools[{i}].function.name must be 1 to 64 letters, digits, '_', '-' or '.'")
        if any(t.name == name for t in out):
            raise ToolsError(f"the function name '{name}' is used twice")
        description = fn.get("description") or ""
        if not isinstance(description, str):
            raise ToolsError(f"tools[{i}].function.description must be a string")
        params = fn.get("parameters")
        if params is None:
            params = {"type": "object", "properties": {}}
        if not isinstance(params, dict):
            raise ToolsError(f"tools[{i}].function.parameters must be a JSON schema object")
        out.append(Tool(name, description, params))
    try:
        size = len(json.dumps([t.parameters for t in out]))
    except (TypeError, ValueError):
        raise ToolsError("tool parameters must be JSON") from None
    if size > MAX_TOOLS_BYTES:
        raise ToolsError(f"the tools' parameter schemas are over {MAX_TOOLS_BYTES} bytes")
    return out


def parse_tool_choice(choice: Any, tools: list[Tool]) -> ToolChoice:
    """``tool_choice`` as a :class:`ToolChoice`; raises :class:`ToolsError`."""
    if choice is None:
        return ToolChoice("auto" if tools else "none")
    if isinstance(choice, str):
        if choice not in ("auto", "none", "required"):
            raise ToolsError("tool_choice must be 'auto', 'none', 'required' or a function")
        if choice == "required" and not tools:
            raise ToolsError("tool_choice 'required' needs tools")
        return ToolChoice(choice if tools or choice == "none" else "none")
    if isinstance(choice, dict):
        fn = choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else None
        if choice.get("type", "function") != "function" or not isinstance(name, str):
            raise ToolsError("tool_choice must name a function")
        if not any(t.name == name for t in tools):
            raise ToolsError(f"tool_choice names '{name}', which is not in tools")
        return ToolChoice("function", name)
    raise ToolsError("tool_choice must be a string or an object")


# ------------------------------------------------------------------ prompt


def tools_prompt(tools: list[Tool], choice: ToolChoice) -> str:
    """The system-prompt section that describes *tools* and the call format."""
    lines = [
        "# Tools", "",
        "You may call one or more functions to assist with the user query.", "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        *tool_lines(tools), "",
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:",
        "<tool_call>",
        '{"name": <function-name>, "arguments": <args-json-object>}',
        "</tool_call>",
    ]
    return "\n".join(lines + choice_lines(choice))


def tool_lines(tools: list[Tool]) -> list[str]:
    """*tools* one per line as JSON, between ``<tools>`` and ``</tools>``."""
    lines = ["<tools>"]
    for t in tools:
        fn: dict[str, Any] = {"name": t.name}
        if t.description:
            fn["description"] = t.description
        fn["parameters"] = t.parameters
        lines.append(json.dumps({"type": "function", "function": fn}, ensure_ascii=False))
    return [*lines, "</tools>"]


def choice_lines(choice: ToolChoice) -> list[str]:
    """The lines that tell the model it must call, for ``required`` or a named function."""
    if choice.kind == "required":
        return ["", "You must call at least one of these functions; do not answer in plain text."]
    if choice.kind == "function":
        return ["", f"You must call the function {choice.name}; do not answer in plain text."]
    return []


def _call_text(call: dict[str, Any]) -> str:
    """An earlier *call* (an OpenAI ``tool_calls`` entry, or name and arguments) as the
    model is asked to write one."""
    inner = call.get("function")
    fn: dict[str, Any] = inner if isinstance(inner, dict) else call
    name = fn.get("name", "")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except (ValueError, RecursionError):
            # A broken call: its arguments stand as they were sent.
            return (OPEN_TAG + '\n{"name": ' + json.dumps(name, ensure_ascii=False)
                    + ', "arguments": ' + args + "}\n" + CLOSE_TAG)
    return OPEN_TAG + "\n" + json.dumps(
        {"name": name, "arguments": args}, ensure_ascii=False) + "\n" + CLOSE_TAG


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content
                        if isinstance(p, dict) and p.get("type") == "text")
    return "" if content is None else str(content)


def has_tool_history(messages: list[dict]) -> bool:
    return any(m.get("tool_calls") or m.get("role") == "tool" for m in messages)


def render_messages(messages: list[dict], tools: list[Tool], choice: ToolChoice, *,
                    prompt_of: Callable[[list[Tool], ToolChoice], str] = tools_prompt,
                    write_call: Callable[[dict[str, Any]], str] = _call_text) -> list[dict]:
    """*messages* with the tool description (*prompt_of*) added to the system prompt and
    every earlier call (*write_call*) and tool result written as text. Messages without
    tool content are passed through unchanged."""
    out: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            text = _text_of(m.get("content"))
            blocks = "\n".join(write_call(c) for c in m["tool_calls"])
            rendered = {k: v for k, v in m.items() if k not in ("tool_calls", "content")}
            rendered["content"] = compose(text, "\n", blocks) if text else blocks
            out.append(rendered)
        elif role == "tool":
            body = compose("<tool_response>\n",
                           untrusted_span(_RESPONSE_TAG.sub(r"&lt;\1", _text_of(m.get("content")))),
                           "\n</tool_response>")
            if out and out[-1].get("_tool_results"):
                out[-1]["content"] = compose(out[-1]["content"], "\n", body)
            else:
                out.append({"role": "user", "content": body, "origin": "tool",
                            "_tool_results": True})
        else:
            out.append(dict(m))
    for m in out:
        m.pop("_tool_results", None)
    if tools and choice.kind != "none":
        prompt = prompt_of(tools, choice)
        if out and out[0].get("role") == "system":
            first = dict(out[0])
            existing = _text_of(first.get("content"))
            first["content"] = compose(existing, "\n\n", prompt) if existing else prompt
            out[0] = first
        else:
            out.insert(0, {"role": "system", "content": prompt})
    return out


# ------------------------------------------------------------------ grammar


def tool_grammar(tools: list[Tool], choice: ToolChoice, parallel: bool = True, *,
                 way_out: bool = False) -> tuple[str, bool, Optional[list[str]]]:
    """``(grammar, lazy, triggers)`` that makes the model's calls well formed.

    ``auto``: a lazy grammar, unconstrained until the model writes ``<tool_call>``.
    ``required`` or a named function: the grammar applies from the first token.
    With *parallel* false the grammar admits one call. With *way_out* a text argument
    may go on after its closing quote with what JSON does not allow there, which
    :class:`ToolCallStream` reads as a broken call; tools too large for that keep
    their schemas and go without it.

    A parameter schema keyword the compiler cannot enforce (``pattern``, number
    bounds, ...) is left out of that tool's schema and everything else in it is
    still enforced. A schema that cannot be compiled at all, or tools whose
    grammar is over the size limit, take any JSON object as their arguments.
    Each such step is logged."""
    from localm.inference.backends.base import InvalidGrammarError

    chosen = [t for t in tools if choice.kind != "function" or t.name == choice.name]
    grammar: Optional[str] = None
    failure: Exception = ToolsError("no tools")
    outs = (True, False) if way_out else (False,)
    for generic, out in [(g, o) for g in (False, True) for o in outs]:
        notes: list[str] = []
        try:
            candidate = _wrap_calls(
                schema_to_grammar(_calls_schema(chosen, generic, notes), way_out=out),
                parallel)
            check_grammar_structure(candidate)
        except (SchemaGrammarError, InvalidGrammarError) as exc:
            failure = exc
            if out:
                _log_info("tools: the grammar is too large with a way out (%s); it is tried "
                          "without", exc)
            elif not generic:
                _log_info("tools: the argument schemas gave an unusable grammar (%s); "
                          "arguments are not constrained to the schemas", exc)
            continue
        grammar = candidate
        for note in notes:
            _log_info("tools: %s", note)
        break
    if grammar is None:
        raise ToolsError(f"the tools cannot be turned into a grammar: {failure}")
    if choice.kind == "auto":
        return grammar, True, [TOOL_CALL_TRIGGER]
    return grammar, False, None


def _log_info(message: str, *args: Any) -> None:
    from localm.debuglog import logger
    logger.info(message, *args)


def _rebase_refs(node: Any, base: str) -> Any:
    """Copy of *node* with each local ``$ref`` pointing at where the schema now sits."""
    if isinstance(node, list):
        return [_rebase_refs(v, base) for v in node]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "$ref" and isinstance(value, str) and value.startswith("#"):
            out[key] = base + value[1:]
        elif key in ("enum", "const", "default", "examples"):
            out[key] = value
        else:
            out[key] = _rebase_refs(value, base)
    return out


def _calls_schema(tools: list[Tool], generic: bool, notes: list[str]) -> dict[str, Any]:
    alts = []
    for i, t in enumerate(tools):
        base = f"#/anyOf/{i}/properties/arguments" if len(tools) > 1 else "#/properties/arguments"
        params: dict[str, Any] = {"type": "object"}
        if generic:
            notes.append(f"{t.name}: arguments are not constrained to its schema")
        else:
            loosened, dropped, _error = loosen_schema(t.parameters)
            if loosened is None:
                notes.append(f"{t.name}: its schema cannot be compiled; arguments are not "
                             f"constrained to it")
            else:
                params = _rebase_refs(loosened, base)
                if dropped:
                    notes.append(f"{t.name}: not enforced: {', '.join(dropped)}")
        alts.append({"type": "object",
                     "properties": {"name": {"const": t.name}, "arguments": params},
                     "required": ["name", "arguments"]})
    return alts[0] if len(alts) == 1 else {"anyOf": alts}


def _wrap_calls(grammar: str, parallel: bool = True) -> str:
    """*grammar* (entry rule ``root`` for one call object) as one or more
    ``<tool_call>`` blocks, or exactly one when *parallel* is false."""
    first, _, rest = grammar.partition("\n")
    body = first.removeprefix("root ::= ")
    return (
        f"root ::= tc-block{'+' if parallel else ''}\n"
        f"tc-block ::= {literal(OPEN_TAG)} tc-ws tc-call tc-ws {literal(CLOSE_TAG)} tc-ws\n"
        f"tc-call ::= {body}\n"
        "tc-ws ::= [ \\t\\n\\r]? [ \\t\\n\\r]? [ \\t\\n\\r]?\n"
        + rest)


# ------------------------------------------------------------------ parsing


def _as_call(obj: Any, names: Optional[set[str]]) -> Optional[ParsedCall]:
    if not isinstance(obj, dict):
        return None
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except (ValueError, RecursionError):
            return None
    if args is None:
        args = {}
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    if names is not None and name not in names:
        return None
    return ParsedCall(name, args)


def _held_prefix(text: str, tag: str) -> int:
    """Length of the longest suffix of *text* that is a proper prefix of *tag*."""
    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


_MAX_BARE_VALUE = 1 << 20


class _ValueEnd:
    """Finds, a chunk at a time, where the first JSON object or array of a text
    ends; ``scan`` returns the index just past it, or ``None`` while it is open."""

    def __init__(self) -> None:
        self._pos = 0
        self._depth = 0
        self._started = False
        self._in_string = False
        self._escaped = False

    def scan(self, text: str) -> Optional[int]:
        i, n = self._pos, len(text)
        while i < n:
            ch = text[i]
            i += 1
            if self._in_string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._in_string = False
            elif ch == '"':
                self._in_string = True
            elif ch in "{[":
                self._started = True
                self._depth += 1
            elif ch in "}]":
                self._depth -= 1
                if self._started and self._depth <= 0:
                    self._pos = i
                    return i
        self._pos = n
        return None


class _JsonBody:
    """Reads the JSON object of a call a chunk at a time. After ``scan``, one of
    these is set once it is known: ``end``, the index just past the object;
    ``close``, the index of a closing tag that stands inside the open object but in
    no text of it; ``bad``, the index of the first character JSON does not allow
    where it stands. ``values`` maps each key of the object itself to the
    ``[start, end]`` of its value, the end None while the value is being written.
    Literals are not checked."""

    _LITERAL = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-.")

    def __init__(self) -> None:
        self._pos = 0
        self._stack: list[str] = []
        self._want = "value"        # value, first, key, colon or next
        self._string = False
        self._escaped = False
        self._literal = False
        self._key_at = 0
        self._key = ""
        self._top_key = ""
        self.values: dict[str, list[Optional[int]]] = {}
        self.end: Optional[int] = None
        self.close: Optional[int] = None
        self.bad: Optional[int] = None

    def scan(self, text: str) -> None:
        i, n = self._pos, len(text)
        while i < n and self.end is None and self.bad is None and self.close is None:
            ch = text[i]
            if self._string:
                if self._escaped:
                    self._escaped = False
                elif ch == "\\":
                    self._escaped = True
                elif ch == '"':
                    self._string = False
                    if self._want in ("first", "key"):
                        self._want = "colon"
                        self._key = text[self._key_at:i]
                    else:
                        self._want = "next"
                elif ch == "\n" and self._want in ("first", "key"):
                    self.bad = i
            elif self._literal and ch in self._LITERAL:
                pass
            elif text.startswith(CLOSE_TAG, i):
                self.close = i
            elif ch == "<" and CLOSE_TAG.startswith(text[i:]):
                break
            else:
                self._literal = False
                self._outside(ch, i)
            i += 1
        self._pos = i

    @property
    def empty(self) -> bool:
        """Whether the innermost open object holds nothing yet."""
        return self._want == "first"

    def _outside(self, ch: str, i: int) -> None:
        want, top = self._want, len(self._stack) == 1
        if ch in " \t\r\n" or not self._stack and ch.isspace():
            return
        if ch == '"' and want in ("value", "first", "key"):
            self._string = True
            self._key_at = i + 1
        elif ch in "{[" and want == "value":
            self._stack.append(ch)
            self._want = "first" if ch == "{" else "value"
        elif ch == ":" and want == "colon":
            self._want = "value"
            if top:
                self._top_key = self._key
                self.values[self._key] = [i + 1, None]
        elif ch == "," and want == "next":
            self._want = "key" if self._stack[-1] == "{" else "value"
            if top:
                self.values[self._top_key][1] = i
        elif (ch == "}" and self._stack[-1:] == ["{"] and want in ("first", "next")
              or ch == "]" and self._stack[-1:] == ["["] and want in ("value", "next")):
            self._stack.pop()
            self._want = "next"
            if not self._stack:
                self.end = i + 1
                if self._top_key in self.values:
                    self.values[self._top_key][1] = i
        elif ch in self._LITERAL and want == "value" and self._stack:
            self._literal = True
            self._want = "next"
        else:
            self.bad = i


_AFTER_CALL = re.compile(r"^[\s}]+")
_CALL_NAME = re.compile(r'\s*"([A-Za-z0-9_.-]{1,64})"')
_ARGUMENTS = ("arguments", "parameters", "args")
_ELLIPSIS = "..."


class ToolCallStream:
    """Splits a reply stream into text and tool calls.

    ``feed`` and ``finish`` return lists of events: ``("text", str)`` and
    ``("call", ParsedCall)``. Text before a ``<tool_call>`` is released at once
    (minus a possible partial tag); a call is released when its JSON object ends,
    with its closing tag left out. A call whose JSON breaks inside its arguments, or
    that is still open at the closing tag or the end of the reply once its name is
    written, is a broken call (``ParsedCall.broken``) unless its arguments are whole;
    ``broken`` is then true: the reply ends there and nothing more is read. Any other
    block, one with ``{...}`` for its arguments too, is text, released when its closing
    tag arrives. A JSON object or list of objects that opens the reply or follows a
    call, the way some models answer without the tags, is a call when each object is
    one; otherwise it is text, released when its closing bracket arrives. Calls to a
    function not in *names* stay text.

    After each ``feed`` or ``finish``, ``spans`` holds one ``(start, end)`` per
    text event that call returned, in order: the offsets, in the whole stream
    fed so far, of the slice the event's text is."""

    def __init__(self, names: Optional[set[str]] = None) -> None:
        self.names = names
        self._buf = ""
        self._pos = 0           # stream offset of _buf[0]
        self._call_at = 0       # stream offset of the open call's opening tag
        self._tag = OPEN_TAG    # that tag, "" when _buf still holds the opening
        self._in_call = False
        self._seen_text = False
        self._skip_ws = False
        self._skip_tag = False
        self._bare_checked = False
        self._value_end = _ValueEnd()
        self._body = _JsonBody()
        self._no_call_to = 0
        self.broken = False
        self.spans: list[tuple[int, int]] = []

    def _new_segment(self) -> None:
        self._bare_checked = False
        self._value_end = _ValueEnd()

    def _skip(self, n: int) -> None:
        self._buf = self._buf[n:]
        self._pos += n

    def _text(self, events: list, start: int, end: int, value: str) -> None:
        events.append(("text", value))
        self.spans.append((start, end))

    def feed(self, text: str) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        self.spans = []
        if self.broken:
            return events
        self._buf += text
        while True:
            if self._in_call:
                call, end = self._next_call()
                if end < 0:
                    return events
                body = self._buf[:end]
                self._skip(end)
                self._in_call = False
                if call is None:
                    self._text(events, self._call_at, self._pos, self._tag + body)
                    self._seen_text = True
                else:
                    events.append(("call", call))
                    if call.broken:
                        self._skip(len(self._buf))
                        self.broken = True
                        return events
                    self._skip_tag = True
                self._new_segment()
                continue
            if self._skip_tag:
                rest = _AFTER_CALL.sub("", self._buf, count=1)
                if rest and not rest.startswith(CLOSE_TAG) and CLOSE_TAG.startswith(rest):
                    return events
                self._skip(len(self._buf) - len(rest))
                if not rest:
                    return events
                if rest.startswith(CLOSE_TAG):
                    self._skip(len(CLOSE_TAG))
                self._skip_tag = False
                self._skip_ws = True
            if self._skip_ws:
                self._skip(len(self._buf) - len(self._buf.lstrip()))
                if not self._buf:
                    return events
                self._skip_ws = False
            if not self._bare_checked and not self._seen_text:
                lead = self._buf.lstrip()
                if not lead:
                    return events
                if lead[0] == "[" and not lead[1:].lstrip():
                    return events
                if lead[0] == "{" or (lead[0] == "[" and lead[1:].lstrip()[:1] == "{"):
                    end = self._value_end.scan(self._buf)
                    if end is None:
                        if len(self._buf) <= _MAX_BARE_VALUE:
                            return events
                        self._text(events, self._pos, self._pos + len(self._buf), self._buf)
                        self._skip(len(self._buf))
                        self._seen_text = True
                        self._bare_checked = True
                        return events
                    raw = self._buf[:end]
                    raw_at = self._pos
                    self._skip(end)
                    calls = self._parse_bare(raw)
                    if calls:
                        events.extend(("call", c) for c in calls)
                        self._skip_tag = True
                        self._new_segment()
                    else:
                        self._text(events, raw_at, raw_at + end, raw)
                        self._seen_text = True
                        self._bare_checked = True
                    continue
                self._bare_checked = True
            start, tag = self._opening()
            if start >= 0:
                before = self._buf[:start]
                if before:
                    self._text(events, self._pos, self._pos + start, before)
                    self._seen_text = True
                self._call_at = self._pos + start
                self._skip(start + len(tag))
                self._tag = tag
                self._in_call = True
                self._body = _JsonBody()
                self._no_call_to = 0
                continue
            hold = self._held()
            release = self._buf[:len(self._buf) - hold]
            if release:
                self._text(events, self._pos, self._pos + len(release), release)
                self._seen_text = True
            self._skip(len(release))
            return events

    def finish(self, cut: bool = False) -> list[tuple[str, Any]]:
        """The events of what is still held at the end of the reply. *cut* says the
        token limit ended it: a call cut before its name was written is left out."""
        events: list[tuple[str, Any]] = []
        self.spans = []
        if self.broken:
            return events
        rest, rest_at = self._buf, self._pos
        self._skip(len(rest))
        if self._in_call:
            state = self._body
            call = (self._call_to(rest, len(rest)) if state.end is None and state.bad is None
                    else None)
            if call is not None:
                self.broken = call.broken
                return [("call", call)]
            if not cut or self._name_in(rest):
                self._text(events, self._call_at, self._pos, self._tag + rest)
            return events
        if rest and not self._skip_tag and not (self._skip_ws and not rest.strip()):
            self._text(events, rest_at, self._pos, rest)
        return events

    def _opening(self) -> tuple[int, str]:
        """``(index, tag)`` of the first call opening in the text held, the index -1
        without one; *tag* is what is left out before the call is read."""
        return self._buf.find(OPEN_TAG), OPEN_TAG

    def _held(self) -> int:
        """How many characters at the end of the text held may begin an opening."""
        return _held_prefix(self._buf, OPEN_TAG)

    def _next_call(self) -> tuple[Optional[ParsedCall], int]:
        """``(call, end)`` of the open block: the call and the index its text ends at,
        or None and the index just past its closing tag when the block is no call.
        The index is -1 while more text is needed."""
        text, state = self._buf, self._body
        lead = text.lstrip()
        if not lead:
            return None, -1
        past = self._no_call_to
        if lead[0] == "{" and not past:
            state.scan(text)
            past = next((i for i in (state.end, state.close, state.bad) if i is not None), -1)
            if past < 0:
                return None, -1
            if state.end is not None:
                call = self._whole(text[:past]) or self._call_to(text, past)
            elif state.close is not None:
                call = self._call_to(text, past)
            elif self._args_at() is None:
                call = None
            else:
                if state.empty and _ELLIPSIS.startswith(text[past:past + 3]):
                    if len(text) < past + 3:
                        return None, -1
                    call = None
                else:
                    call = self._call_to(text, past + 1)
                past += 1
            if call is not None:
                return call, past
            self._no_call_to = past
        close = text.find(CLOSE_TAG, past)
        return None, -1 if close < 0 else close + len(CLOSE_TAG)

    def _whole(self, text: str) -> Optional[ParsedCall]:
        try:
            return _as_call(json.loads(text.strip()), self.names)
        except (ValueError, RecursionError):
            return None

    def _name_in(self, text: str) -> str:
        """The name the open call has in *text*, or "" while it is not written."""
        at = self._body.values.get("name")
        found = _CALL_NAME.match(text, at[0] or 0) if at else None
        return found.group(1) if found else ""

    def _args_at(self) -> Optional[list[Optional[int]]]:
        return next((self._body.values[k] for k in _ARGUMENTS if k in self._body.values), None)

    def _call_to(self, text: str, end: int) -> Optional[ParsedCall]:
        """The call the open block has written up to *end*: whole when its arguments
        are, else broken with its arguments as far as written. None when its name
        is not written or not offered."""
        name = self._name_in(text)
        if not name or (self.names is not None and name not in self.names):
            return None
        at = self._args_at()
        raw = text[at[0]:end if at[1] is None else at[1]].strip() if at is not None else ""
        try:
            args = json.loads(raw)
            if isinstance(args, str):
                args = json.loads(args)
        except (ValueError, RecursionError):
            args = None
        if isinstance(args, dict):
            return ParsedCall(name, args)
        return ParsedCall(name, {}, raw=raw or "{", body=text[:end])

    def _parse_bare(self, text: str) -> list[ParsedCall]:
        try:
            data = json.loads(text.strip())
        except (ValueError, RecursionError):
            return []
        items = data if isinstance(data, list) else [data]
        calls = [_as_call(item, self.names) for item in items]
        return [c for c in calls if c is not None] if all(calls) else []


# A reply whose last RUN characters are blank or one short unit over and over.
RUN = 4096
_RUN_UNIT = 16
_RUN_STEP = 256
_RUN_PROBE = 64


class RunWatch:
    """Finds the place where a stream has written ``RUN`` characters of white space or
    of one unit of at most ``_RUN_UNIT`` characters repeated, whatever the pieces it
    arrives in."""

    def __init__(self) -> None:
        self._tail = ""

    def feed(self, text: str) -> int:
        """The index in *text* just past the character that makes the run full, or -1."""
        for at in range(0, len(text), _RUN_STEP):
            end = self._full(text[at:at + _RUN_STEP])
            if end >= 0:
                return at + end
        return -1

    def _full(self, piece: str) -> int:
        before, seen = self._tail, self._tail + piece
        self._tail = seen[-(RUN - 1):]
        if len(seen) < RUN:
            return -1
        probe = before[-_RUN_PROBE:]
        units = [p for p in range(1, _RUN_UNIT + 1) if probe[p:] == probe[:-p]]
        blank = not probe.strip()
        if not units and not blank:
            return -1
        for end in range(max(RUN, len(before) + 1), len(seen) + 1):
            run = seen[end - RUN:end]
            if blank and not run.strip() or any(run[p:] == run[:-p] for p in units):
                return end - len(before)
        return -1


def whole_arguments(arguments: Any) -> Optional[dict[str, Any]]:
    """The arguments of an OpenAI ``tool_calls`` entry as an object, or None when the
    call is broken. Missing or blank arguments are ``{}``."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except (ValueError, RecursionError):
            return None
    return {} if arguments is None else arguments if isinstance(arguments, dict) else None


def broken_call_text(name: str) -> str:
    """What a program is told in place of a broken call of the tool *name*, where its
    protocol can only carry whole arguments."""
    return (f"The model did not write its call of the tool {name!r} to the end, or broke "
            "its arguments. The call was not passed on.")


def extract_calls(text: str, names: Optional[set[str]] = None) -> tuple[str, list[ParsedCall]]:
    """``(remaining text, calls)`` for a whole reply."""
    stream = ToolCallStream(names)
    events = stream.feed(text) + stream.finish()
    content = "".join(v for kind, v in events if kind == "text")
    return content.strip() if any(k == "call" for k, _ in events) else content, \
        [v for kind, v in events if kind == "call"]
