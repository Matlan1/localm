# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tools of one request in the form its model writes calls in.

A model whose chat template teaches a call format of its own is told about the tools
in that format, sees its earlier calls in it, is held to it by the grammar and is read
in it. Every other model gets the JSON form of ``tool_calling``. :func:`tool_request`
picks the form; :class:`ToolRequest` is what the routes work with.

Pure Python: no engine, no web framework."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from localm.inference import gbnf
from localm.inference.json_schema_grammar import (
    _PRIMITIVES, SchemaGrammarError, _Compiler, literal, loosen_schema,
)
from localm.inference.tool_calling import (
    CLOSE_TAG, OPEN_TAG, ParsedCall, Tool, ToolCallStream, ToolChoice, ToolsError,
    _call_text, _log_info, choice_lines, render_messages, tool_grammar,
    tool_lines, tools_prompt, whole_arguments,
)
from localm.inference.tool_formats import (
    QWEN3_CODER_XML, _param_schemas, _permutations, _render_value, _typed_value,
    resolved_schema, value_types,
)
from localm.model_manager.capabilities import (
    TOOL_FORMAT_QWEN3_CODER_XML, engine_tool_format,
)

_FN_OPEN = "<function="
_FN_CLOSE = "</function>"
_PARAM_OPEN = "<parameter="
_PARAM_CLOSE = "</parameter>"
_WS = " \t\r\n"
_IDENT = r"[A-Za-z0-9_.-]{1,64}"
_IDENT_RE = re.compile(_IDENT)
_FN_HEAD_RE = re.compile(rf"<function=({_IDENT})>")
_PARAM_HEAD_RE = re.compile(rf"<parameter=({_IDENT})>")
# The longest opening of a function or parameter that is still incomplete.
_MAX_HEAD = len(_PARAM_OPEN) + 65


class ToolRequest:
    """The tools a request offers and how its model writes a call of them."""

    def __init__(self, tools: list[Tool], choice: ToolChoice, parallel: bool = True) -> None:
        self.tools = tools
        self.choice = choice
        self.parallel = parallel

    @property
    def names(self) -> set[str]:
        """The functions the model may call."""
        if self.choice.kind == "none":
            return set()
        if self.choice.kind == "function" and self.choice.name:
            return {self.choice.name}
        return {t.name for t in self.tools}

    def render(self, messages: list[dict]) -> list[dict]:
        """*messages* with the tools described in the system prompt and every earlier
        call and result written as text (``tool_calling.render_messages``)."""
        return render_messages(messages, self.tools, self.choice,
                               prompt_of=self.prompt, write_call=self.write_call)

    def prompt(self, tools: list[Tool], choice: ToolChoice) -> str:
        return tools_prompt(tools, choice)

    def write_call(self, call: dict[str, Any]) -> str:
        return _call_text(call)

    def grammar(self) -> tuple[str, bool, Optional[list[str]]]:
        """``(grammar, lazy, triggers)`` as of ``tool_calling.tool_grammar``; raises
        ``ToolsError``."""
        return tool_grammar(self.tools, self.choice, self.parallel, way_out=True)

    def reader(self) -> ToolCallStream:
        """A new reader for one reply."""
        return ToolCallStream(self.names)


class QwenToolRequest(ToolRequest):
    """Calls as ``<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nvalue\\n
    </parameter>\\n</function>\\n</tool_call>``: a text value stands as it is, any
    other as JSON. *opener* also starts the grammar of an ``auto`` request at a
    ``<function=NAME>`` without the tag in front of it."""

    def __init__(self, tools: list[Tool], choice: ToolChoice, parallel: bool = True, *,
                 opener: bool = False) -> None:
        super().__init__(tools, choice, parallel)
        self.opener = opener

    def prompt(self, tools: list[Tool], choice: ToolChoice) -> str:
        return "\n".join([
            "# Tools", "",
            "These functions can be called, one JSON object per line:",
            *tool_lines(tools), "",
            "To call one, write exactly this, with a parameter block for each argument:", "",
            QWEN3_CODER_XML.placeholder("FUNCTION_NAME", filled=True).replace("PARAM>", "NAME>"),
            "",
            "A value stands on its own lines between its tags, just as it is: no quotes "
            "around it, nothing escaped. Lists and objects are written as JSON. Required "
            "parameters must be there. Several calls follow one another, each in its own "
            "<tool_call> block.",
            *choice_lines(choice)])

    def write_call(self, call: dict[str, Any]) -> str:
        inner = call.get("function")
        fn: dict[str, Any] = inner if isinstance(inner, dict) else call
        name, args = fn.get("name"), whole_arguments(fn.get("arguments"))
        if (isinstance(name, str) and args is not None and _IDENT_RE.fullmatch(name)
                and all(_IDENT_RE.fullmatch(k) for k in args)):
            text = QWEN3_CODER_XML.render_call(name, args)
            events = QwenCallStream([Tool(name, "", {})]).feed(text)
            want = {k: _render_value(v) for k, v in args.items()}
            if (len(events) == 1 and events[0][0] == "call" and not events[0][1].broken
                    and events[0][1].arguments == want):
                return text
        return _call_text(call)

    def grammar(self) -> tuple[str, bool, Optional[list[str]]]:
        grammar = _qwen_grammar([t for t in self.tools if t.name in self.names], self.parallel)
        if self.choice.kind != "auto":
            return grammar, False, None
        triggers = [gbnf.TOOL_CALL_TRIGGER]
        opener = gbnf.native_opener_trigger(self.names) if self.opener else None
        return grammar, True, triggers + ([opener] if opener is not None else [])

    def reader(self) -> ToolCallStream:
        return QwenCallStream([t for t in self.tools if t.name in self.names])


def tool_request(tools: list[Tool], choice: ToolChoice, parallel: bool = True, *,
                 tool_format: Optional[str] = None,
                 reasoning: Optional[bool] = None) -> ToolRequest:
    """The request's tools in the form of a model whose template teaches *tool_format*
    (``capabilities.TOOL_FORMATS``) and has the *reasoning* signal of that template.
    Tools with a name that form cannot carry are described in JSON; that is logged."""
    if tool_format == TOOL_FORMAT_QWEN3_CODER_XML:
        odd = next((f"{t.name}.{key}" for t in tools
                    for key in {*_param_schemas(t.parameters)[0], *_required(t.parameters)}
                    if not _IDENT_RE.fullmatch(key)), None)
        if odd is None:
            return QwenToolRequest(tools, choice, parallel, opener=reasoning is False)
        _log_info("tools: the model's own call form cannot carry the parameter name %r; "
                  "the calls of this request are JSON", odd)
    return ToolRequest(tools, choice, parallel)


def engine_tool_request(engine: Any, tools: list[Tool], choice: ToolChoice,
                        parallel: bool = True) -> ToolRequest:
    """:func:`tool_request` for the model of *engine*. Reads the model file's header (kept
    per file), so it runs off the event loop."""
    tool_format, reasoning = engine_tool_format(engine)
    return tool_request(tools, choice, parallel, tool_format=tool_format, reasoning=reasoning)


def _required(parameters: dict[str, Any]) -> list[str]:
    found = parameters.get("required")
    return [r for r in found if isinstance(r, str)] if isinstance(found, list) else []


# ------------------------------------------------------------------ reading


class QwenCallStream(ToolCallStream):
    """A ``ToolCallStream`` that also reads the calls of :class:`QwenToolRequest`, with
    or without the ``<tool_call>`` in front.

    A value ends at the first ``</parameter>`` on a line of its own, or at one that
    the next parameter or the ``</function>`` follows. After a value only one of those
    may stand; anything else, and a parameter written twice, breaks the call:
    its arguments then are JSON as far as written, the open value with all that
    follows it. A ``<function=NAME>`` that no parameter and no ``</function>`` follows,
    or whose name is not offered, is text. Values are typed by the tool's schema."""

    def __init__(self, tools: list[Tool]) -> None:
        super().__init__({t.name for t in tools})
        self._schemas = {t.name: t.parameters for t in tools}
        self._start_own()

    def _start_own(self) -> None:
        self._name = ""
        self._args: list[tuple[str, int, int]] = []
        self._key = ""          # the parameter whose value is open
        self._from = 0          # where that value starts
        self._at = 0            # read up to here
        self._seek = 0          # no closing tag before here ends the open value

    def _opening(self) -> tuple[int, str]:
        start, tag = super()._opening()
        head = next((m for m in _FN_HEAD_RE.finditer(self._buf)
                     if self.names is None or m.group(1) in self.names), None)
        if head is not None and (start < 0 or head.start() < start):
            start, tag = head.start(), ""
        self._start_own()
        return start, tag

    def _held(self) -> int:
        held = super()._held()
        at = self._buf.rfind("<", max(0, len(self._buf) - _MAX_HEAD))
        if at >= 0 and _may_be_head(self._buf[at:], _FN_OPEN):
            held = max(held, len(self._buf) - at)
        return held

    def _next_call(self) -> tuple[Optional[ParsedCall], int]:
        text = self._buf
        lead = _past_ws(text, 0)
        if not self._name:
            if lead == len(text) or _may_be_head(text[lead:], _FN_OPEN):
                return None, -1
            head = _FN_HEAD_RE.match(text, lead)
            if head is None or self.names is not None and head.group(1) not in self.names:
                return super()._next_call()
            self._name, self._at = head.group(1), head.end()
        while True:
            if self._key:
                end = self._close_value(text)
                if end < 0:
                    return None, -1
                self._args.append((self._key, self._from, end))
                self._key = ""
            at = _past_ws(text, self._at)
            rest = text[at:at + _MAX_HEAD]
            if rest.startswith(_FN_CLOSE):
                return self._own_call(text), at + len(_FN_CLOSE)
            if self._args and rest.startswith(CLOSE_TAG):
                return self._own_call(text), at
            head = _PARAM_HEAD_RE.match(text, at)
            if head is not None and all(head.group(1) != key for key, _a, _b in self._args):
                self._key, self._from = head.group(1), head.end()
                if text.startswith("\n", self._from):
                    self._from += 1
                elif self._from == len(text):
                    self._key = ""
                    return None, -1
                self._seek = self._from
                continue
            if head is None and (not rest or _FN_CLOSE.startswith(rest)
                                 or CLOSE_TAG.startswith(rest)
                                 or _may_be_head(rest, _PARAM_OPEN)):
                return None, -1
            if not self._args:
                return None, at
            return self._broken_to(text, at + 1), at + 1

    def _close_value(self, text: str) -> int:
        """The index the open value ends at, with ``_at`` then past its closing tag;
        -1 while more text is needed."""
        while True:
            tag = text.find(_PARAM_CLOSE, self._seek)
            if tag < 0:
                self._seek = max(self._seek, len(text) - len(_PARAM_CLOSE) + 1)
                return -1
            after = tag + len(_PARAM_CLOSE)
            line = text[tag - 1] == "\n"
            follows = _past_ws(text, after)
            rest = text[follows:follows + len(_PARAM_OPEN)]
            if (line and text.startswith("\n", after)
                    or rest.startswith((_PARAM_OPEN, _FN_CLOSE))):
                self._at = after
                return tag - 1 if line and tag > self._from else tag
            if follows == len(text) or _PARAM_OPEN.startswith(rest) or _FN_CLOSE.startswith(rest):
                return -1
            self._seek = tag + 1

    def _typed(self, text: str) -> dict[str, Any]:
        root = self._schemas.get(self._name)
        props, _req = _param_schemas(root)
        return {key: _fixed_or_typed(text[a:b], props.get(key), root)
                for key, a, b in self._args}

    def _own_call(self, text: str) -> ParsedCall:
        return ParsedCall(self._name, self._typed(text))

    def _broken_to(self, text: str, end: int) -> ParsedCall:
        """The call as far as written up to *end*, its last value left open."""
        if self._args and not self._key:
            key, start, _end = self._args.pop()
        else:
            key, start = self._key, self._from
        raw = json.dumps(self._typed(text), ensure_ascii=False, separators=(",", ":"))[:-1]
        if key:
            raw += (("," if self._args else "") + json.dumps(key) + ":"
                    + json.dumps(text[start:end], ensure_ascii=False)[:-1])
        return ParsedCall(self._name, {}, raw=raw, body=text[:end])

    def finish(self, cut: bool = False) -> list[tuple[str, Any]]:
        if not self._in_call or not self._name or self.broken:
            return super().finish(cut)
        self.spans = []
        rest = self._buf
        self._skip(len(rest))
        if not self._key and not self._args and not self._tag:
            events: list[tuple[str, Any]] = []
            self._text(events, self._call_at, self._pos, rest)
            return events
        call = self._broken_to(rest, len(rest))
        self.broken = True
        return [("call", call)]


def _past_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def _may_be_head(text: str, head: str) -> bool:
    """Whether *text* is the beginning of ``<head>NAME>``, not yet whole."""
    if len(text) <= len(head):
        return bool(text) and head.startswith(text)
    name = text[len(head):]
    return text.startswith(head) and _IDENT_RE.fullmatch(name) is not None


def _fixed_values(schema: Any, root: Any) -> Optional[list[Any]]:
    """The fixed values (``enum``, ``const``) *schema* names, or None."""
    schema = resolved_schema(schema, root)
    if not isinstance(schema, dict):
        return None
    found = [schema["const"]] if "const" in schema else schema.get("enum")
    return found if isinstance(found, list) and found else None


def _fixed_or_typed(text: str, schema: Any, root: Any) -> Any:
    for value in _fixed_values(schema, root) or ():
        if _render_value(value) == text:
            return value
    return _typed_value(text, schema, root)


# ------------------------------------------------------------------ grammar


# A value ends as ``QwenCallStream`` ends one, so its text never holds such an end. After
# a closing tag on a line of its own the model may go on with what is neither a
# parameter nor the end of the call, which the reader reads as a broken call.
_LINE_END = tuple((c, False, "1") for c in "\n" + _PARAM_CLOSE + "\n")
_VALUE_RULES = (
    gbnf.avoiding_rules((*gbnf.QWEN_LOOSE_VALUE_ENDS, _LINE_END), prefix="QX")
    + 'QX-END ::= "\\n"? "</parameter>" [ \\t\\r\\n]* | "\\n</parameter>\\n" [ \\t\\r\\n]* QX-OUT\n'
    + 'QX-OUT ::= ([^< \\t\\r\\n\\x00] | "<" [^/p\\x00] | "<p" [^a\\x00] | "</" [^f\\x00]) [^\\x00]*\n'
    + "QX-WS ::= [ \\t\\n\\r]{0,8}\n")


def _qwen_grammar(tools: list[Tool], parallel: bool) -> str:
    """The grammar of one or more calls of *tools* (exactly one when *parallel* is
    false). A schema that cannot be compiled leaves its tool's values free, tools whose
    grammar passes the size limit are held to their names; each is logged."""
    from localm.inference.backends.base import InvalidGrammarError

    failure: Exception = ToolsError("no tools")
    for by_schema in (True, False):
        notes: list[str] = []
        try:
            grammar = _qwen_rules(tools, parallel, by_schema, notes)
            gbnf.check_grammar_structure(grammar)
        except (SchemaGrammarError, InvalidGrammarError) as exc:
            failure = exc
            _log_info("tools: the argument schemas gave an unusable grammar (%s)", exc)
            continue
        for note in notes:
            _log_info("tools: %s", note)
        return grammar
    raise ToolsError(f"the tools cannot be turned into a grammar: {failure}")


def _qwen_rules(tools: list[Tool], parallel: bool, by_schema: bool, notes: list[str]) -> str:
    comp = _Compiler(None)
    lines: list[str] = []
    for i, tool in enumerate(tools):
        head = literal(f"{_FN_OPEN}{tool.name}>\n")
        body = '(QX-WS "<parameter=" [A-Za-z0-9_.-]{1,64} ">\\n" QX-0 QX-END)*'
        if by_schema:
            body = _params_rule(comp, i, tool, lines, notes)
        else:
            notes.append(f"{tool.name}: arguments are not constrained to its schema")
        lines.append(f'x-call-{i} ::= {head} {body} QX-WS "</function>"'.replace("  ", " "))
    more = "+" if parallel else ""
    rendered = comp.render(f"(x-block | x-bare){more}")
    root, _, rest = rendered.partition("\n")
    plain = f"string ::= {_PRIMITIVES['string']}"
    rest = "\n".join(gbnf.literal_free_string_rules(_PARAM_CLOSE).rstrip("\n") if line == plain
                     else line for line in rest.split("\n"))
    return "\n".join([
        root,
        f'x-block ::= {literal(OPEN_TAG)} QX-WS x-call QX-WS {literal(CLOSE_TAG)} QX-WS',
        f'x-bare ::= x-call (QX-WS {literal(CLOSE_TAG)})? QX-WS',
        "x-call ::= " + " | ".join(f"x-call-{i}" for i in range(len(tools))),
        *lines, _VALUE_RULES.rstrip("\n"), rest])


def _params_rule(comp: _Compiler, i: int, tool: Tool, lines: list[str], notes: list[str]) -> str:
    """The parameters of *tool* in the order of its schema, the optional ones left out
    at will; or, with up to three required ones, those first in any order. The rule of
    each parameter is added to *lines*."""
    root, dropped, _error = loosen_schema(tool.parameters)
    if root is None:
        notes.append(f"{tool.name}: its schema cannot be compiled; only the names of its "
                     "parameters are enforced")
    elif dropped:
        notes.append(f"{tool.name}: not enforced: {', '.join(dropped)}")
    comp.root, comp.refs = root, {}
    schema = tool.parameters if root is None else root
    top = resolved_schema(schema, schema)
    props = dict(_param_schemas(top)[0])
    required = _required(top) if isinstance(top, dict) else []
    for key in required:
        props.setdefault(key, True)
    if not props:
        return ""
    rules: dict[str, str] = {}
    for j, (key, sub) in enumerate(props.items()):
        rules[key] = f"x-p-{i}-{j}"
        lines.append(f'{rules[key]} ::= QX-WS {literal(f"{_PARAM_OPEN}{key}>" + chr(10))} '
                     f'{_value_rule(comp, sub, schema, f"p-{i}-{j}", root is not None)} QX-END')
    declared = " ".join(r if key in required else r + "?" for key, r in rules.items())
    first = [rules[key] for key in rules if key in required]
    if not 0 < len(first) <= 3:
        return declared
    rest = "".join(f" {r}?" for key, r in rules.items() if key not in required)
    orders = dict.fromkeys([declared, *(" ".join(o) + rest for o in _permutations(first))])
    return "(" + " | ".join(orders) + ")"


def _value_rule(comp: _Compiler, schema: Any, root: Any, hint: str, compiled: bool) -> str:
    fixed = _fixed_values(schema, root)
    if fixed is not None:
        texts = [_render_value(v) for v in fixed]
        if not any(_PARAM_CLOSE in t or "\x00" in t for t in texts):
            return "(" + " | ".join(literal(t) for t in dict.fromkeys(texts)) + ")"
    types = value_types(schema, root)
    if not types or "string" in types or not compiled:
        return "QX-0"
    return comp.visit(schema, hint)
