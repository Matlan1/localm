# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gemma 4's calls of a request's tools: the reader of a reply stream and the grammar.
The syntax is that of ``localm.inference.gemma_call``; ``tool_request.GemmaToolRequest``
puts both to work.

Pure Python: no engine, no web framework."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

from localm.inference import gbnf
from localm.inference.gemma_call import CLOSE, OPEN, QUOTE, render_value
from localm.inference.json_schema_grammar import _FORMATS, SchemaGrammarError, literal
from localm.inference.tool_calling import (
    CLOSE_TAG, OPEN_TAG, ParsedCall, Tool, ToolCallStream, ToolsError, _held_prefix, _log_info,
)
from localm.inference.tool_formats import _GEMMA4_KEY_RE, _GEMMA4_RULES, resolved_schema
from localm.inference.tool_params import Params, fixed_values, params_of

_WS = " \t\r\n"
_HEAD_RE = re.compile(r"\s*call:([A-Za-z0-9_.-]{1,64})\s*(?=\{)")
_HEAD_PART_RE = re.compile(r"\s*(?:c|ca|cal|call|call:[A-Za-z0-9_.-]{0,64}\s*)?")
_WORD_RE = re.compile(r"[^,:{}\[\]\s<\"]+")
_NUMBER_RE = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")
# The text of a JSON string up to its closing quote or an escape not yet whole.
_JSON_TEXT_RE = re.compile(r'[^"\\]*(?:\\.[^"\\]*)*', re.DOTALL)
_BARE_WORDS = {"true": "true", "false": "false", "null": "null", "none": "null"}
_MAX_DEPTH = 64
_MAX_DIGITS = 400


# ------------------------------------------------------------------ reading


def _bare(word: str) -> str:
    """A bare value as JSON: a number JSON can carry, true, false or null, else a text."""
    if _NUMBER_RE.fullmatch(word) and len(word) <= _MAX_DIGITS and math.isfinite(float(word)):
        return word
    return _BARE_WORDS.get(word.lower()) or json.dumps(word, ensure_ascii=False)


class GemmaArguments:
    """Reads the ``{key:value,...}`` that starts at *start* a chunk at a time, and writes
    it as JSON. After ``scan``, ``end`` is the index just past the object once it is
    whole, and ``bad`` the index of the first character that cannot stand where it does
    or of a key written twice; both are None while more text is needed."""

    def __init__(self, start: int) -> None:
        self._at = start
        self._open: list[tuple[str, set[str]]] = []     # the brackets, each with its keys
        self._want = "value"    # value, item, first, key, colon or next
        self._text_at = -1      # where the open text starts
        self._quote = QUOTE     # what ends it
        self._word_to = 0       # the open bare word reaches at least up to here
        self._out: list[str] = []
        self.end: Optional[int] = None
        self.bad: Optional[int] = None

    def scan(self, text: str) -> None:
        while self.end is None and self.bad is None and self._at < len(text):
            if not (self._in_text(text) if self._text_at >= 0 else self._step(text)):
                return

    def _in_text(self, text: str) -> bool:
        """Read on in the open text; False when its end is not there yet."""
        if self._quote == QUOTE:
            close = text.find(QUOTE, self._at)
            if close < 0:
                self._at = max(self._at, len(text) - len(QUOTE) + 1)
                return False
            value = text[self._text_at:close]
        else:
            found = _JSON_TEXT_RE.match(text, self._at)
            close = found.end() if found else self._at
            if not text.startswith(self._quote, close):
                self._at = close
                return False
            try:
                value = json.loads(text[self._text_at - 1:close + 1], strict=False)
            except (ValueError, RecursionError):
                self._at = self.bad = close
                return True
        start, self._text_at, self._at = self._text_at, -1, close + len(self._quote)
        self._put(value, json.dumps(value, ensure_ascii=False), start)
        return True

    def _step(self, text: str) -> bool:
        """Read one mark or bare word; False when it is not whole yet."""
        i, want = self._at, self._want
        ch = text[i]
        takes = want in ("value", "item", "first", "key")
        if ch in _WS:
            self._at += 1
        elif ch in '<"' and takes:
            quote = QUOTE if ch == "<" else ch
            if not text.startswith(quote, i):
                if quote.startswith(text[i:]):
                    return False
                self.bad = i
                return True
            self._quote = quote
            self._text_at = self._at = i + len(quote)
        elif ch in "{[" and want in ("value", "item") and len(self._open) < _MAX_DEPTH:
            self._open.append((ch, set()))
            self._mark(ch, "first" if ch == "{" else "item")
        elif ch == ":" and want == "colon":
            self._mark(ch, "value")
        elif ch == "," and want == "next":
            self._mark(ch, "key" if self._open[-1][0] == "{" else "value")
        elif ch == "}" and want in ("first", "next") and self._open[-1][0] == "{" or (
                ch == "]" and want in ("item", "next") and self._open[-1][0] == "["):
            self._open.pop()
            self._mark(ch, "next")
            if not self._open:
                self.end = self._at
        else:
            more = _WORD_RE.match(text, max(i, self._word_to)) if takes else None
            end = self._word_to = more.end() if more else max(i, self._word_to)
            if end == i:
                self.bad = i
            elif end == len(text):
                return False
            else:
                self._at, word = end, text[i:end]
                key = want in ("first", "key")
                self._put(word, json.dumps(word, ensure_ascii=False) if key else _bare(word), i)
        return True

    def _mark(self, ch: str, want: str) -> None:
        self._out.append(ch)
        self._want = want
        self._at += 1

    def _put(self, value: str, written: str, at: int) -> None:
        if self._want in ("first", "key"):
            keys = self._open[-1][1]
            if value in keys:
                self.bad = at
                return
            keys.add(value)
            self._want = "colon"
        else:
            self._want = "next"
        self._out.append(written)

    def written(self, text: str) -> str:
        """The JSON as far as *text* goes, an open text or bare word at its end without a
        closing quote."""
        rest = ""
        if self._text_at >= 0:
            rest = json.dumps(text[self._text_at:], ensure_ascii=False)[:-1]
            if self._quote != QUOTE:
                rest = '"' + text[self._text_at:self._at]
        elif self.end is None and self.bad is None and self._want in ("value", "item"):
            word = _WORD_RE.match(text, self._at)
            if word is not None:
                rest = _bare(word.group()).removesuffix('"')
        return "".join(self._out) + rest


class GemmaCallStream(ToolCallStream):
    """A ``ToolCallStream`` that also reads Gemma 4's own calls,
    ``<|tool_call>call:NAME{key:value,...}<tool_call|>``.

    A call is whole when its object ends, with or without the closing token. One whose
    object breaks, or is still open at the end of the reply, is a broken call: its
    arguments are JSON as far as written. A call of a function that is not offered, and
    a block that holds no call, are text."""

    def __init__(self, names: Optional[set[str]] = None) -> None:
        super().__init__(names)
        self._start_own()

    def _start_own(self) -> None:
        self._name = ""
        self._args: Optional[GemmaArguments] = None
        self._seek = 0          # the block that is no call does not close before here
        self._blank = 0         # white space after the call reaches at least up to here

    def _opening(self) -> tuple[int, str]:
        self._start_own()
        start, tag = super()._opening()
        own = self._buf.find(OPEN)
        return (own, OPEN) if own >= 0 and (start < 0 or own < start) else (start, tag)

    def _held(self) -> int:
        return max(super()._held(), _held_prefix(self._buf, OPEN))

    def _next_call(self) -> tuple[Optional[ParsedCall], int]:
        text = self._buf
        if self._args is None:
            head = _HEAD_RE.match(text)
            if head is None and _HEAD_PART_RE.fullmatch(text):
                return None, -1
            if head is None or self.names is not None and head.group(1) not in self.names:
                if self._tag == OPEN_TAG:
                    return super()._next_call()
                close = text.find(CLOSE, self._seek)
                self._seek = max(0, len(text) - len(CLOSE) + 1)
                return None, -1 if close < 0 else close + len(CLOSE)
            self._name, self._args = head.group(1), GemmaArguments(head.end())
        args = self._args
        args.scan(text)
        if args.bad is not None:
            return self._broken_to(text, args.bad + 1), args.bad + 1
        if args.end is None:
            return None, -1
        at = max(args.end, self._blank)
        while at < len(text) and text[at] in _WS:
            at += 1
        self._blank = at
        rest = text[at:at + len(CLOSE)]
        for tag in (CLOSE, CLOSE_TAG):
            if rest.startswith(tag):
                return self._own_call(text), at + len(tag)
            if tag.startswith(rest):
                return None, -1
        return self._own_call(text), args.end

    def _own_call(self, text: str) -> ParsedCall:
        assert self._args is not None
        try:
            return ParsedCall(self._name, json.loads(self._args.written(text)))
        except (ValueError, RecursionError):
            return self._broken_to(text, len(text))

    def _broken_to(self, text: str, end: int) -> ParsedCall:
        assert self._args is not None
        return ParsedCall(self._name, {}, raw=self._args.written(text), body=text[:end])

    def finish(self, cut: bool = False) -> list[tuple[str, Any]]:
        args = self._args
        if not self._in_call or args is None or self.broken:
            return super().finish(cut)
        self.spans = []
        rest = self._buf
        self._skip(len(rest))
        if args.end is not None:
            return [("call", self._own_call(rest))]
        self.broken = True
        return [("call", self._broken_to(rest, len(rest)))]


# ------------------------------------------------------------------ grammar


_TYPE_RULES = {"string": "g-str", "integer": "gx-int", "number": "gx-num", "boolean": "g-bool",
               "null": '"null"'}
# The numbers JSON can carry.
_NUMBER_RULES = """gx-int ::= "-"? ("0" | [1-9] [0-9]{0,17})
gx-num ::= gx-int ("." [0-9]{1,18})? ([eE] [-+]? [0-9]{1,2})?
"""
# What a schema may say that asks for nothing, or that the rules below hold.
_KEPT = frozenset({
    "$ref", "$defs", "definitions", "$schema", "$id", "title", "description", "default", "examples",
    "deprecated", "readOnly", "writeOnly", "type", "enum", "const", "properties", "required",
    "additionalProperties", "items", "anyOf", "oneOf",
})
_MAX_RULES = 2000
_MAX_NESTING = 32


def carries(tool: Tool) -> bool:
    """Whether Gemma's form can carry the parameters of *tool*: they are one object, and
    no text of the schema holds the token that ends a text."""
    return (params_of(tool.parameters) is not None
            and json.dumps(QUOTE)[1:-1] not in json.dumps(tool.parameters))


class _Rules:
    """The rules of the values of one tool, in a grammar that has ``_GEMMA4_RULES``."""

    def __init__(self, prefix: str, root: Any) -> None:
        self.prefix = prefix
        self.root = root
        self.lines: list[str] = []
        self.dropped: set[str] = set()
        self._known: dict[int, str] = {}
        self._count = 0
        self._depth = 0
        # The rules open around the value being written with no bracket between.
        self._around: set[str] = set()

    def _add(self, body: str, name: str = "") -> str:
        name = name or self._name()
        self.lines.append(f"{name} ::= {body}")
        return name

    def _name(self) -> str:
        self._count += 1
        if self._count > _MAX_RULES:
            raise SchemaGrammarError(f"the schema needs more than {_MAX_RULES} grammar rules")
        return f"{self.prefix}-{self._count}"

    def value(self, schema: Any) -> str:
        """The expression of a value of *schema*. A choice that leads back to itself with
        no bracket between takes any value there."""
        node = resolved_schema(schema, self.root)
        if not isinstance(node, dict) or not node:
            return "g-val"
        self.dropped |= {k for k in node if k not in _KEPT and k != "format"}
        known = self._known.get(id(node))
        if known is not None:
            return "g-val" if known in self._around else known
        fixed = fixed_values(node, self.root)
        if fixed is not None:
            return "(" + " | ".join(dict.fromkeys(literal(render_value(v)) for v in fixed)) + ")"
        self._depth += 1
        if self._depth > _MAX_NESTING:
            raise SchemaGrammarError(f"the schema nests more than {_MAX_NESTING} levels deep")
        value = self._visited(node)
        self._depth -= 1
        return value

    def _visited(self, node: dict[str, Any]) -> str:
        choice = next((node[k] for k in ("anyOf", "oneOf") if isinstance(node.get(k), list)), None)
        types = node.get("type")
        types = types if isinstance(types, list) else []
        if not choice and not types:
            return self._typed(node, id(node))
        name = self._known[id(node)] = self._name()
        self._around.add(name)
        parts = [self.value(c) for c in choice] if choice else [
            self._typed({**node, "type": t}) for t in types]
        self._around.discard(name)
        return self._add(" | ".join(dict.fromkeys(parts)), name)

    def _typed(self, node: dict[str, Any], known: Optional[int] = None) -> str:
        """The expression of *node*, whose ``type`` is one; a rule it needs is kept under
        *known*, so a schema that names itself ends."""
        kind = node.get("type", "object" if isinstance(node.get("properties"), dict) else None)
        if kind == "string" and "format" in node:
            body = _FORMATS.get(str(node["format"]))
            if body is None:
                self.dropped.add("format")
            else:
                quote = '"\\""'
                return (literal(QUOTE) + " " + body.removeprefix(quote).removesuffix(quote)
                        + " " + literal(QUOTE))
        if kind == "array":
            if not node.get("items"):
                return "g-arr"
            name = self._name()
            if known is not None:
                self._known[known] = name
            around, self._around = self._around, set()
            item = self.value(node["items"])
            self._around = around
            return self._add(f'"[" g-ws ({item} g-ws ("," g-ws {item} g-ws)*)? "]"', name)
        if kind == "object":
            params = params_of(node, self.root)
            if params is None:
                return "g-obj"
            name = self._name()
            if known is not None:
                self._known[known] = name
            around, self._around = self._around, set()
            body = self.object(params)
            self._around = around
            return self._add(body, name)
        return _TYPE_RULES.get(str(kind), "g-val")

    def object(self, params: Params) -> str:
        """The expression of an object with *params*, any keys when it names none: those it names in the order of the
        schema or of the alphabet, the optional ones left out at will, then any other."""
        if not params.named and params.other == {}:
            return "g-obj"
        pairs = {}
        for key, sub in params.named.items():
            bare = _GEMMA4_KEY_RE.match(key)
            pairs[key] = self._add(f'{literal(key if bare else QUOTE + key + QUOTE)} ":" g-ws '
                                   f"{self.value(sub)} g-ws")
        other = ""
        if params.other is not None:
            other = self._add(f'g-key ":" g-ws {self.value(params.other)} g-ws')
        orders = dict.fromkeys((tuple(pairs), tuple(sorted(pairs))))
        return ('"{" g-ws (' + " | ".join(
            self._in_order([(pairs[k], k in params.required) for k in order], other)
            for order in orders) + ') "}"')

    def _in_order(self, pairs: list[tuple[str, bool]], other: str) -> str:
        """*pairs*, each ``(rule, required)``, one after another with commas between."""
        more = f'("," g-ws {other})*' if other else '""'
        first = f"({other} {more})?" if other else '""'
        for i, (rule, required) in reversed(list(enumerate(pairs))):
            alone = f"{rule} {more}"
            first = alone if required else f"{alone} | {first}"
            after = f'"," g-ws {alone}'
            if i:
                first = self._add(first)
                more = self._add(after if required else f"{after} | {more}")
        return first


def grammar(tools: list[Tool], parallel: bool) -> str:
    """The grammar of one or more calls of *tools* (exactly one when *parallel* is
    false). A tool whose schema gives no usable rules takes any arguments; it is logged,
    and so is what the rules do not hold. Raises ``ToolsError``."""
    from localm.inference.backends.base import InvalidGrammarError

    failure: Exception = ToolsError("no tools")
    for by_schema in (True, False):
        calls: list[str] = []
        lines: list[str] = []
        notes: list[str] = []
        for i, tool in enumerate(tools):
            body = "g-obj"
            if by_schema:
                rules = _Rules(f"gx-{i}", tool.parameters)
                rules.dropped |= {k for k in tool.parameters if k not in _KEPT}
                try:
                    params = params_of(tool.parameters)
                    if params is not None:
                        body = rules.object(params)
                        lines += rules.lines
                except (SchemaGrammarError, RecursionError) as exc:
                    body = "g-obj"
                    notes.append(f"{tool.name}: its schema cannot be compiled ({exc}); any "
                                 "arguments are accepted")
                if rules.dropped:
                    notes.append(f"{tool.name}: not enforced: {', '.join(sorted(rules.dropped))}")
            else:
                notes.append(f"{tool.name}: arguments are not constrained to its schema")
            calls.append(f"gx-{i}-call")
            lines.append(f"gx-{i}-call ::= {literal('call:' + tool.name)} g-ws {body}")
        text = "\n".join([
            "root ::= gx-call " + ("(g-ws gx-call)* g-ws" if parallel else "g-ws"),
            f"gx-call ::= {literal(OPEN)} g-ws ({' | '.join(calls)}) g-ws {literal(CLOSE)}",
            *lines, _NUMBER_RULES + _GEMMA4_RULES])
        try:
            gbnf.check_grammar_structure(text)
        except InvalidGrammarError as exc:
            failure = exc
            _log_info("tools: the argument schemas gave an unusable grammar (%s)", exc)
            continue
        for note in notes:
            _log_info("tools: %s", note)
        return text
    raise ToolsError(f"the tools cannot be turned into a grammar: {failure}")
