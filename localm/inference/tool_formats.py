# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tool-call dialects a model can be prompted and parsed in, one
:class:`ToolFormat` per dialect.

``json``             ``<tool_call>\\n{"name": ..., "args": {...}}\\n</tool_call>``,
                     localm's own format, for every model whose template teaches
                     no other.
``qwen3_coder_xml``  ``<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nraw
                     value\\n</parameter>\\n</function>\\n</tool_call>``, the
                     format Qwen3-Coder, Qwen3.5 and Nanbeige templates teach. A
                     value is written as is, with no quotes and no escaping.
``harmony``          a message ``<|channel|>commentary to=functions.NAME
                     <|constrain|>json<|message|>{...}``, the format gpt-oss
                     templates teach, read as the engine writes it into the
                     reply (a ``<tool_call>`` block with ``"arguments"``).
``llama3_json``      ``{"name": ..., "parameters": {...}}`` as the whole reply,
                     optionally after ``<|python_tag|>``, the format Llama 3.1,
                     3.2 and 3.3 templates teach.
``gemma4``           ``<|tool_call>call:NAME{key:<|"|>text<|"|>,...}<tool_call|>``,
                     the format Gemma 4 templates teach: bare keys, and a string
                     between two ``<|"|>`` tokens with no escaping.
``kimi_k2``          a tool-call section ``<|tool_calls_section_begin|>
                     <|tool_call_begin|>functions.NAME:0<|tool_call_argument_begin|>
                     {...}<|tool_call_end|>...<|tool_calls_section_end|>`` ending
                     the reply, the format Kimi K2 and Kimi-Linear templates
                     teach, read as the engine writes it into the reply (a
                     ``<tool_call>`` block with ``"arguments"`` per call).

Each format supplies the tool-use prompt block, example calls, the lazy and
forced grammars, the rendering of a call for history, the progress labels and
the shortening of long arguments. :func:`parse_native_calls` reads native calls
out of any reply, whatever format the session teaches.

Detection from the chat template lives in
``localm.model_manager.capabilities.chat_template_tool_format``;
:func:`resolve_tool_format` combines it with the ``coder_tool_format`` setting.

Pure Python: no engine, no web framework."""

from __future__ import annotations

import ast
import bisect
import contextlib
import contextvars
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator, Optional, Sequence

from localm.inference import gbnf, gemma_call
from localm.inference.json_schema_grammar import _PRIMITIVES as _JSON_PRIMITIVES
from localm.inference.json_schema_grammar import (
    SchemaGrammarError, _Compiler, literal, loosen_schema,
)
from localm.inference.tool_calling import Tool
from localm.textnorm import HARMONY_RESERVED_MARKERS, KIMI_RESERVED_MARKERS
from localm.model_manager.capabilities import (
    TOOL_FORMAT_GEMMA4, TOOL_FORMAT_HARMONY, TOOL_FORMAT_JSON, TOOL_FORMAT_KIMI_K2,
    TOOL_FORMAT_LLAMA3_JSON, TOOL_FORMAT_QWEN3_CODER_XML, TOOL_FORMATS,
)

__all__ = [
    "TOOL_FORMAT_JSON", "TOOL_FORMAT_QWEN3_CODER_XML", "TOOL_FORMAT_HARMONY",
    "TOOL_FORMAT_LLAMA3_JSON", "TOOL_FORMAT_KIMI_K2", "TOOL_FORMAT_GEMMA4", "TOOL_FORMATS",
    "SETTING_AUTO", "SETTING_VALUES", "ResolvedFormat", "resolve_tool_format",
    "ToolFormat", "JsonFormat", "QwenXmlFormat", "HarmonyFormat", "Llama3JsonFormat", "KimiFormat",
    "Gemma4Format", "JSON", "QWEN3_CODER_XML", "HARMONY", "LLAMA3_JSON", "KIMI_K2", "GEMMA4",
    "Llama3Reading", "read_llama3_call",
    "get_format", "NativeParam", "NativeReading", "NativeCall", "NativeParse",
    "parse_native_calls", "native_attempt", "needs_choice", "covered_by", "choice_message",
    "read_choice", "apply_choice", "ambiguity_note", "loose_end_note", "overrun_at", "typed_json_open",
    "atomic_edit_groups", "rerender_calls",
]

# ``coder_tool_format`` values: "auto" follows the model's template, "json"
# keeps localm's own format for every model.
SETTING_AUTO = "auto"
SETTING_VALUES = (SETTING_AUTO, TOOL_FORMAT_JSON)

SOURCE_OVERRIDE = "override"
SOURCE_TEMPLATE = "template"
SOURCE_UNKNOWN = "unknown"

# How a native prompt asks for several edits in one reply: BATCH_EDIT_FILE
# (several edit_file calls), BATCH_EDIT_FILES (one edit_files call) or
# BATCH_BOTH.
BATCH_BOTH = "both"
BATCH_EDIT_FILE = "edit_file"
BATCH_EDIT_FILES = "edit_files"
# The model families with a native format, each by the markers its model names
# carry (lower case, matched as substrings of ``model_family.family_text``),
# and how its native prompt asks for several edits. A model of no family listed
# here asks BATCH_BOTH.
NATIVE_FAMILIES: dict[str, tuple[tuple[str, ...], str]] = {
    "qwen3-coder": (("qwen3-coder", "qwen3_coder", "qwen3coder"), BATCH_BOTH),
    "qwen3.5": (("qwen3.5", "qwen3_5", "qwen35"), BATCH_BOTH),
    "nanbeige": (("nanbeige",), BATCH_BOTH),
    "gpt-oss": (("gpt-oss", "gpt_oss", "gptoss"), BATCH_BOTH),
    "llama3": (("llama-3", "llama3", "llama_3"), BATCH_EDIT_FILES),
    "kimi": (("kimi",), BATCH_BOTH),
}


def native_family(model: str) -> Optional[str]:
    """The family of ``NATIVE_FAMILIES`` *model* (a model name) belongs to,
    or None."""
    from localm.inference.model_family import family_text
    try:
        text = family_text(model).lower()
    except Exception as e:
        from localm.debuglog import logger
        logger.debug("tool format: the first name of %r could not be read (%s: %s); "
                     "its family is read from the name as given", model,
                     type(e).__name__, e)
        text = (model or "").lower()
    for family, (markers, _batch) in NATIVE_FAMILIES.items():
        if any(m in text for m in markers):
            return family
    return None


@dataclass(frozen=True)
class ResolvedFormat:
    """The format a session runs in and where it came from.

    ``source`` is ``"override"`` (the setting asked for json), ``"template"``
    (the model's template named the format) or ``"unknown"`` (nothing was
    detected, so json). ``note`` is a sentence for the log when the setting held
    a value that is not one of ``SETTING_VALUES``, else ``""``."""

    name: str
    source: str
    note: str = ""
    batch: str = BATCH_BOTH


def resolve_tool_format(setting: Any, detected: Optional[str],
                        model: Optional[str] = None) -> ResolvedFormat:
    """The format for a session from the ``coder_tool_format`` *setting* and the
    format *detected* from the model's template (``None`` when unknown).

    ``"json"`` always wins. ``"auto"`` takes *detected* whenever it is one of
    ``TOOL_FORMATS``, each a format localm reads natively, else json. Any other
    setting value is read as ``"auto"`` and named in ``note``.

    ``batch`` is the way the native prompt of *model*'s family
    (:func:`native_family`, ``NATIVE_FAMILIES``) asks for several edits;
    ``BATCH_BOTH`` for a model of no listed family, or with no *model*."""
    note = ""
    if setting == TOOL_FORMAT_JSON:
        return ResolvedFormat(TOOL_FORMAT_JSON, SOURCE_OVERRIDE)
    if setting != SETTING_AUTO:
        note = (f"coder_tool_format is {setting!r}, which is not one of "
                f"{', '.join(SETTING_VALUES)}; it is read as {SETTING_AUTO!r}")
    if detected in TOOL_FORMATS:
        family = (native_family(model)
                  if model is not None and detected != TOOL_FORMAT_JSON else None)
        batch = NATIVE_FAMILIES[family][1] if family else BATCH_BOTH
        return ResolvedFormat(str(detected), SOURCE_TEMPLATE, note, batch)
    return ResolvedFormat(TOOL_FORMAT_JSON, SOURCE_UNKNOWN, note)


#  Shared text

_RULE = "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
_HEAD = f"{_RULE}\nTOOL USE\n{_RULE}\n"
_RESULT_LINES = ("You will receive the result in a <tool_result> block, then continue.\n"
                 "You may call multiple tools in sequence across turns.")

# An identifier the grammars accept as a tool or parameter name.
_IDENT = r"[A-Za-z0-9_.-]{1,64}"
_IDENT_RE = re.compile(rf"^{_IDENT}$")
_ROOT_RULE_RE = re.compile(r"^root\s*::=\s*")


def _log_info(message: str, *args: Any) -> None:
    from localm.debuglog import logger
    logger.info(message, *args)


_TOKEN_ROUTE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "localm_grammar_token_route", default=False)


@contextlib.contextmanager
def token_route(enabled: bool) -> Iterator[None]:
    """Build the Kimi and harmony grammars on the token route in this block: their
    marker tokens named in token rules (``grammar_route.opaque_marker_tokens``
    says whether the runtime keeps them out of character rules). Off by default,
    which is the text route that every runtime takes correctly."""
    handle = _TOKEN_ROUTE.set(bool(enabled))
    try:
        yield
    finally:
        _TOKEN_ROUTE.reset(handle)


class ToolFormat:
    """One tool-call dialect. Subclasses fill in every member; the base holds
    what both share."""

    name: str = ""
    # Text that opens a call, and text that closes one.
    openers: tuple[str, ...] = ()
    closers: tuple[str, ...] = ()
    # The exit marker of a call started inside a <think> block (see
    # gbnf.think_exit_marker).
    think_marker: str = "<tool_call>"
    # Whether lazy_grammar holds calls to the session's tools' schemas.
    lazy_reads_tools: bool = False

    def prompt_block(self, family: str) -> str:
        """The TOOL USE section of the system prompt for the model *family*
        ("gemma", "small", "thinking" or "default")."""
        raise NotImplementedError

    def catalogue_example(self, name: str, args: dict) -> str:
        """The example call shown under one tool in the tool catalogue."""
        raise NotImplementedError

    def example(self, name: str, args: dict) -> str:
        """One whole call of *name* with *args*, as the model writes it."""
        return self.render_call(name, args)

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        """A call skeleton for a format reminder: *name* with ``{...}`` for its
        arguments, or with one ``PARAM`` set to ``VALUE`` when *filled*."""
        raise NotImplementedError

    def value_rule(self) -> str:
        """One sentence on how an argument value is written in this format."""
        raise NotImplementedError

    def args_place(self) -> str:
        """Where the arguments of a call go, for "Every argument goes ..."."""
        raise NotImplementedError

    def inline_example(self) -> str:
        """A call skeleton for a sentence of a format reminder."""
        raise NotImplementedError

    def likely_fault(self) -> str:
        """What most likely broke an unreadable call written in this format."""
        raise NotImplementedError

    def args_phrase(self) -> str:
        """How the arguments of a call are written, for "Use one of the
        available tools by its exact name, with ..."."""
        raise NotImplementedError

    def call_rule(self) -> str:
        """The reminder, after the model said a call written as plain JSON was
        meant to run, of how a call is written so that it runs without that
        check."""
        return ("Write every call inside <tool_call> and </tool_call> tags, as "
                + self.inline_example()
                + ": a call written as bare JSON is only run after an extra "
                "check, and its quotes are not enforced.")

    def render_call(self, name: str, args: dict) -> str:
        """The call as it is stored in, and sent back as, conversation history."""
        raise NotImplementedError

    def renders_faithfully(self, name: str, args: dict) -> bool:
        """Whether :meth:`render_call` of *name* and *args* reads back as that
        call with those arguments. True unless the format says otherwise."""
        return True

    def join_calls(self, first: str, then: str) -> Optional[str]:
        """*first* and *then*, two calls rendered by :meth:`render_call` with
        only white space between them, as the one text the template writes for
        both; None when the format writes them apart (the white space between
        them stays)."""
        return None

    def owns(self, raw: str) -> bool:
        """Whether the call text *raw* is already written in this format."""
        raise NotImplementedError

    def wrap_result(self, text: str) -> str:
        """A tool result as it is sent to the model. Unchanged in both formats."""
        return text

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        """The grammar that holds a call to this format once a trigger fires,
        for a session with *tools* (a format whose lazy grammar holds no
        schema does not read them)."""
        raise NotImplementedError

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        """The lazy-grammar trigger patterns for a session with *tool_names*.
        *reasoning* is the template's reasoning signal (``None`` unknown)."""
        return [gbnf.TOOL_CALL_TRIGGER]

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        """The grammar of a turn that must be a call of one of *tools*: an
        optional reasoning block, then calls held to each tool's schema. A
        static any-name grammar when the schemas give no usable grammar (logged).
        Never raises."""
        raise NotImplementedError

    def choice_grammar(self, tools: Sequence[Tool], *, with_b: bool = True) -> str:
        """:meth:`forced_grammar` that also takes the bare answer ``A``, and
        ``B`` when *with_b*, after an optional reasoning block: the reply to
        :func:`choice_message`. Pass ``with_b=False`` for an ``unchecked`` call,
        which has no second reading."""
        grammar = self.forced_grammar(tools)
        root, _, rest = grammar.partition("\n")
        expr = _ROOT_RULE_RE.sub("", root, count=1)
        answers = '("A" | "B")' if with_b else '"A"'
        return (f"root ::= opt-think choice-ws {answers} choice-ws | {expr}\n"
                + rest.rstrip("\n") + "\n"
                + r"choice-ws ::= [ \t\n\r]? [ \t\n\r]?" + "\n")

    def progress_name(self, pending: str) -> str:
        """The tool name of the call being written in *pending*, or ""."""
        raise NotImplementedError

    def progress_target(self, pending: str) -> str:
        """The first path, command, pattern, url or task value of the call being
        written in *pending* (at most 48 characters), or ""."""
        raise NotImplementedError

    def progress_value(self, pending: str, key: str) -> tuple[Optional[str], bool]:
        """The value of argument *key* of the last call written in *pending*,
        as far as it was written, and whether it is complete. ``(None, False)``
        when no such argument was begun. This base reads a JSON string value
        (``"key": "..."``) with its escapes decoded; an escape cut in the middle
        is left out. Never raises."""
        return _json_string_progress(pending, key)

    def targets(self, text: str) -> list[str]:
        """Every path, command, pattern, url or task value in *text*, in order,
        each at most 48 characters."""
        raise NotImplementedError

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        """*text* with every call argument string longer than *limit* cut to its
        first *keep* characters and a note of how many were dropped; *schemas*
        types the values of a native call."""
        raise NotImplementedError


def _drop_note(count: int) -> str:
    return f" ...[{count:,} characters dropped from the context]"


#  The json format

_JSON_TOOL_BLOCK_SMALL = f"""\
{_HEAD}Call a tool using this EXACT format:

<tool_call>
{{"name": "TOOL_NAME", "args": {{...}}}}
</tool_call>

Result arrives in <tool_result>, then continue."""

_JSON_TOOL_BLOCK = f"""\
{_HEAD}Call a tool by writing EXACTLY this format - nothing else:

<tool_call>
{{"name": "TOOL_NAME", "args": {{...}}}}
</tool_call>

{_RESULT_LINES}"""

_JSON_NAME_PROGRESS_RE = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_]+)"')
_JSON_TARGET_PROGRESS_RE = re.compile(
    r'"(?:path|command|pattern|url|task)"\s*:\s*"([^"\\]{1,48})')
# The key the arguments of one call object stand under in tool_grammar's output.
_RE_ARGUMENTS_KEY = re.compile(
    r'^(root-body(?:-\d+)?-arguments-kv ::= )"\\"arguments\\""', re.MULTILINE)
_JSON_BODY_START_RE = re.compile(r"<tool_call>\s*\{")
_JSON_OBJECT_START_RE = re.compile(r"<tool_call>\s*(\{)\s*\"")


# The model's own call openings and closings the coder reads as call markers
# where they stand (parser._RE_TOOL_MARKER), so a held call may keep them.
_READ_MARKER_RE = re.compile(r"<\|?/?tool_call\|?>|\[/?tool_call\]", re.IGNORECASE)


class JsonFormat(ToolFormat):
    """``<tool_call>\\n{"name": ..., "args": {...}}\\n</tool_call>``.

    :meth:`holding` gives the format of a model whose template teaches a call
    syntax localm does not read: its lazy grammar also starts at each of the
    model's own call openings and holds what follows to a json call."""

    name = TOOL_FORMAT_JSON
    openers = ("<tool_call>",)
    closers = ("</tool_call>",)
    # The model's own call openings and closings this format holds to json.
    own_openers: tuple[str, ...] = ()
    own_closers: tuple[str, ...] = ()

    def holding(self, openers: Sequence[str], closers: Sequence[str] = ()) -> JsonFormat:
        """This format, holding a call the model starts with one of its own
        *openers* to a json call (:meth:`lazy_grammar`, :meth:`triggers`).
        Where the coder reads the opening as a call marker (``<|tool_call>``),
        the held call is the json object after it, closed by one of the
        model's own *closers* or ``</tool_call>``; after any other opening it
        is a whole ``<tool_call>`` block. Itself when *openers* is empty."""
        if not openers:
            return self
        held = JsonFormat()
        held.own_openers = tuple(openers)
        held.own_closers = tuple(closers)
        return held

    def prompt_block(self, family: str) -> str:
        if family == "small":
            return _JSON_TOOL_BLOCK_SMALL
        return _JSON_TOOL_BLOCK

    def catalogue_example(self, name: str, args: dict) -> str:
        return json.dumps({"name": name, "args": args}, ensure_ascii=False)

    def example(self, name: str, args: dict) -> str:
        return f"<tool_call>\n{self.catalogue_example(name, args)}\n</tool_call>"

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        args = '{"PARAM": "VALUE"}' if filled else "{...}"
        return f'<tool_call>\n{{"name": "{name}", "args": {args}}}\n</tool_call>'

    def args_place(self) -> str:
        return 'inside "args"'

    def inline_example(self) -> str:
        return self.placeholder().replace("\n", "")

    def likely_fault(self) -> str:
        return "the JSON body was likely malformed"

    def args_phrase(self) -> str:
        return "valid JSON args"

    def value_rule(self) -> str:
        return ('The args must be valid JSON: use a single double-quoted string with '
                '\\n escapes for multi-line "content" - NOT a Python triple-quoted '
                'string.')

    def render_call(self, name: str, args: dict) -> str:
        return f'<tool_call>\n{json.dumps({"name": name, "args": args})}\n</tool_call>'

    def owns(self, raw: str) -> bool:
        return _JSON_BODY_START_RE.match(raw) is not None

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        if not self.own_openers:
            return gbnf.TOOL_CALLS_ONLY
        read = [o for o in self.own_openers if _READ_MARKER_RE.fullmatch(o)]
        wrapped = [o for o in self.own_openers if o not in read]
        held: list[str] = []
        rules: list[str] = []
        if read:
            closes = [c for c in self.own_closers if _READ_MARKER_RE.fullmatch(c)]
            rules.append("own-block ::= (" + " | ".join(literal(o) for o in read)
                         + ") opt-ws json-obj opt-ws ("
                         + " | ".join(literal(c) for c in (*closes, "</tool_call>"))
                         + ") opt-ws")
            held.append("own-block")
        if wrapped:
            rules.append("own-wrapped ::= (" + " | ".join(literal(o) for o in wrapped)
                         + ") opt-ws tool-block")
            held.append("own-wrapped")
        _root, _, rest = gbnf.TOOL_CALLS_ONLY.partition("\n")
        return (f"root       ::= opt-ws (tool-block | {' | '.join(held)})* "
                f"(last-block | {' | '.join(held)})\n" + rest + "\n" + "\n".join(rules))

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        return [gbnf.TOOL_CALL_TRIGGER,
                *(f"({re.escape(o)}[\\s\\S]*)" for o in self.own_openers)]

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        from localm.inference.backends.base import InvalidGrammarError
        from localm.inference.tool_calling import ToolChoice, ToolsError, tool_grammar
        if not tools:
            return gbnf.TOOL_CALLS_AFTER_THINK
        try:
            grammar, _lazy, _triggers = tool_grammar(list(tools), ToolChoice(kind="required"))
            grammar = _RE_ARGUMENTS_KEY.sub(r'\1"\\"args\\""', grammar)
            root, _, rest = grammar.partition("\n")
            if not root.startswith("root ::= "):
                return gbnf.TOOL_CALLS_AFTER_THINK
            grammar = (f"root ::= opt-think tc-ws {root.removeprefix('root ::= ')}\n"
                       + gbnf.OPT_THINK_RULES + rest)
            gbnf.check_grammar_structure(grammar)
        except (ToolsError, InvalidGrammarError) as e:
            _log_info("coder: the tools' schemas gave no usable grammar (%s); a "
                      "forced call is not held to them", e)
            return gbnf.TOOL_CALLS_AFTER_THINK
        return grammar

    def progress_name(self, pending: str) -> str:
        m = _JSON_NAME_PROGRESS_RE.search(pending)
        return m.group(1) if m else ""

    def progress_target(self, pending: str) -> str:
        m = _JSON_TARGET_PROGRESS_RE.search(pending)
        return m.group(1) if m else ""

    def targets(self, text: str) -> list[str]:
        return _JSON_TARGET_PROGRESS_RE.findall(text)

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        pattern = re.compile(
            r'("[A-Za-z_][A-Za-z0-9_]{0,63}"\s*:\s*")((?:[^"\\]|\\.){%d,})"' % (limit + 1))
        return pattern.sub(
            lambda mo: f'{mo.group(1)}{mo.group(2)[:keep]}{_drop_note(len(mo.group(2)))}"',
            text)


#  The qwen3_coder_xml format

_NATIVE_TOOL_BLOCK = f"""\
{_HEAD}Call a tool by writing EXACTLY this format - nothing else after it:

<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>
value
</parameter>
<parameter=OTHER_PARAM>
a value can span
several lines
</parameter>
</function>
</tool_call>

Write each value exactly as it is between its tags, with no quotes around it
and no escaping inside it: code, quotes, backslashes and newlines are written
as they are. A list or object value is written as JSON.
{{batch}}

{_RESULT_LINES}"""

_NATIVE_BATCH_TEXT = {
    "both": ("To change several places at once, write several edit_file calls one after\n"
             "another in one reply: they are applied together, all of them or none. edit_files\n"
             "takes its edits as a JSON list and suits short edits."),
    "edit_file": ("To change several places at once, write several edit_file calls one\n"
                  "after another in one reply: they are applied together, all of them or none."),
    "edit_files": ("To change several places at once, use one edit_files call: its edits\n"
                   "are a JSON list, applied together, all of them or none."),
}

_NATIVE_TOOL_BLOCK_SMALL = f"""\
{_HEAD}Call a tool using this EXACT format:

<tool_call>
<function=TOOL_NAME>
<parameter=PARAM_NAME>
value
</parameter>
</function>
</tool_call>

Write each value as it is, with no quotes and no escaping.
Result arrives in <tool_result>, then continue."""

_NATIVE_NAME_PROGRESS_RE = re.compile(r"<function=([A-Za-z0-9_]+)>")
_NATIVE_TARGET_PROGRESS_RE = re.compile(
    r"<parameter=(?:path|command|pattern|url|task)>\n?([^\n]{1,48})")

_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
_FN_CLOSE = "</function>"
_PARAM_OPEN = "<parameter="
_PARAM_CLOSE = "</parameter>"
_TAGGED_OPENER_RE = re.compile(rf"<tool_call>[ \t]*\n\s*<function=({_IDENT})>")
_BARE_OPENER_RE = re.compile(rf"<function=({_IDENT})>")
_PARAM_HEAD_RE = re.compile(rf"<parameter=({_IDENT})>")
_WS = " \t\r\n"
# Spaces or tabs the grammars allow before a parameter or </function>.
_MAX_ITEM_INDENT = 8

# Backtracks after a locally valid value end that later leads nowhere, per
# parse_native_calls call. A rejected end that is not followed by the rest of a
# call is not counted.
MAX_SPLIT_RETRIES = 32
# Parameters one call may carry, and calls one strict chain is followed through.
MAX_PARAMS = 64
MAX_STRICT_CHAIN = 128
# Calls searched for a later split, per parse_native_calls call.
_MAX_ALTERNATIVE_SEARCHES = 4 * MAX_SPLIT_RETRIES
# Longest value read with ast.literal_eval.
_MAX_LITERAL_CHARS = 65536


_JSON_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n",
                 "r": "\r", "t": "\t"}


def _without_partial_closer(text: str, closer: str) -> str:
    """*text* without the longest start of *closer* it ends with."""
    for k in range(len(closer), 0, -1):
        if text.endswith(closer[:k]):
            return text[:-k]
    return text


def _json_string_progress(pending: str, key: str) -> tuple[Optional[str], bool]:
    """The JSON string value after the last ``"key":`` in *pending*, decoded as
    far as it is written, and whether its closing quote came."""
    found = list(re.finditer(r'"%s"\s*:\s*"' % re.escape(key), pending))
    if not found:
        return None, False
    out: list[str] = []
    i, n = found[-1].end(), len(pending)
    while i < n:
        ch = pending[i]
        if ch == '"':
            return "".join(out), True
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        if i + 1 >= n:
            break
        esc = pending[i + 1]
        if esc == "u":
            digits = pending[i + 2:i + 6]
            if len(digits) < 4 or not re.fullmatch(r"[0-9a-fA-F]{4}", digits):
                break
            code = int(digits, 16)
            if 0xD800 <= code < 0xDC00:
                low = pending[i + 6:i + 12]
                if len(low) < 6 or not re.fullmatch(r"\\u[dD][c-fC-F][0-9a-fA-F]{2}", low):
                    break
                code = 0x10000 + ((code - 0xD800) << 10) + (int(low[2:], 16) - 0xDC00)
                i += 6
            out.append(chr(code))
            i += 6
            continue
        out.append(_JSON_ESCAPES.get(esc, esc))
        i += 2
    return "".join(out), False


def _render_value(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


class QwenXmlFormat(ToolFormat):
    """``<tool_call>\\n<function=NAME>\\n<parameter=KEY>\\nvalue\\n</parameter>\\n
    </function>\\n</tool_call>``. String values are raw text; other values are
    JSON."""

    name = TOOL_FORMAT_QWEN3_CODER_XML
    openers = (_TC_OPEN, gbnf.NATIVE_OPENER)
    closers = (_TC_CLOSE, _FN_CLOSE)

    def __init__(self, batch: str = BATCH_BOTH) -> None:
        self.batch = batch if batch in _NATIVE_BATCH_TEXT else BATCH_BOTH

    def prompt_block(self, family: str) -> str:
        if family == "small":
            return _NATIVE_TOOL_BLOCK_SMALL
        return _NATIVE_TOOL_BLOCK.replace("{batch}", _NATIVE_BATCH_TEXT[self.batch])

    def catalogue_example(self, name: str, args: dict) -> str:
        return self.render_call(name, args)

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        param = "<parameter=PARAM>\nVALUE\n</parameter>\n" if filled else (
            "<parameter=PARAM>\n...\n</parameter>\n")
        return f"<tool_call>\n<function={name}>\n{param}</function>\n</tool_call>"

    def args_place(self) -> str:
        return "in its own <parameter=NAME> tag"

    def inline_example(self) -> str:
        return "\n" + self.placeholder() + "\n"

    def likely_fault(self) -> str:
        return "a tag of the call was likely missing or misspelled"

    def args_phrase(self) -> str:
        return "each argument value written as is between its tags"

    def value_rule(self) -> str:
        return ("Write each value exactly as it is between its <parameter=...> and "
                "</parameter> tags, with no quotes and no escaping; a list or object "
                "value is JSON.")

    def render_call(self, name: str, args: dict) -> str:
        parts = [f"<tool_call>\n<function={name}>\n"]
        for key, value in args.items():
            parts.append(f"<parameter={key}>\n{_render_value(value)}\n</parameter>\n")
        parts.append("</function>\n</tool_call>")
        return "".join(parts)

    def renders_faithfully(self, name: str, args: dict) -> bool:
        """Whether :meth:`render_call` of *name* and *args* reads back as that one
        call with those values and no other reading (``parse_native_calls``): a
        value holding the format's own tags may not."""
        text = self.render_call(name, args)
        found = parse_native_calls(text).calls
        if len(found) != 1:
            return False
        call = found[0]
        return (call.name == name and call.end == len(text) and not call.open_reading
                and {p.key: p.value for p in call.params}
                == {k: _render_value(v) for k, v in args.items()})

    def owns(self, raw: str) -> bool:
        return (_TAGGED_OPENER_RE.match(raw) is not None
                or _BARE_OPENER_RE.match(raw) is not None)

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        return gbnf.TOOL_CALLS_QWEN_XML

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        """``[TOOL_CALL_TRIGGER]``, plus the ``<function=NAME>`` opener trigger
        when the template is known to have no reasoning block (*reasoning* is
        False) and *tool_names* give a usable pattern."""
        out = [gbnf.TOOL_CALL_TRIGGER]
        if reasoning is False:
            opener = gbnf.native_opener_trigger(tool_names)
            if opener is not None:
                out.append(opener)
        return out

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        from localm.inference.backends.base import InvalidGrammarError
        usable = [t for t in tools if _IDENT_RE.match(t.name)]
        if not usable:
            return gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK
        try:
            grammar = _native_forced_grammar(usable)
            gbnf.check_grammar_structure(grammar)
        except (SchemaGrammarError, InvalidGrammarError) as e:
            _log_info("coder: the tools' schemas gave no usable native grammar (%s); "
                      "a forced call is not held to them", e)
            return gbnf.TOOL_CALLS_QWEN_XML_AFTER_THINK
        return grammar

    def progress_name(self, pending: str) -> str:
        m = _NATIVE_NAME_PROGRESS_RE.search(pending)
        return m.group(1) if m else ""

    def progress_target(self, pending: str) -> str:
        m = _NATIVE_TARGET_PROGRESS_RE.search(pending)
        return m.group(1) if m else ""

    def progress_value(self, pending: str, key: str) -> tuple[Optional[str], bool]:
        """The raw text after the last ``<parameter=key>`` (one newline after
        the tag left out) up to its ``</parameter>``, which makes it complete
        (with one newline before the closing tag left out)."""
        head = f"{_PARAM_OPEN}{key}>"
        start = pending.rfind(head)
        if start < 0:
            return None, False
        body = pending[start + len(head):]
        if body.startswith("\n"):
            body = body[1:]
        end = body.find(_PARAM_CLOSE)
        if end < 0:
            return _without_partial_closer(body, "\n" + _PARAM_CLOSE), False
        value = body[:end]
        return (value[:-1] if value.endswith("\n") else value), True

    def targets(self, text: str) -> list[str]:
        return _NATIVE_TARGET_PROGRESS_RE.findall(text)

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        cuts: list[tuple[int, int, str]] = []
        for call in parse_native_calls(text, None, schemas).calls:
            for p in call.params:
                if len(p.value) > limit:
                    cuts.append((p.start, p.end, p.value[:keep] + _drop_note(len(p.value))))
        for start, end, new in sorted(cuts, reverse=True):
            text = text[:start] + new + text[end:]
        return text


def _schema_types(schema: Any) -> list[str]:
    if not isinstance(schema, dict):
        return []
    declared = schema.get("type")
    if isinstance(declared, str):
        return [declared]
    if isinstance(declared, list):
        return [t for t in declared if isinstance(t, str)]
    return []


_JSON_TYPE_NAMES = {str: "string", bool: "boolean", int: "integer", float: "number",
                    list: "array", dict: "object", type(None): "null"}
# How many $ref in a row, and how many nested parts of a schema, are followed.
MAX_SCHEMA_STEPS = 32
MAX_SCHEMA_PARTS = 200


def resolved_schema(schema: Any, root: Any) -> Any:
    """*schema* with a local ``$ref`` (``#/...`` into *root*) followed to what it
    names; None when it names nothing or only leads to further ones."""
    for _ in range(MAX_SCHEMA_STEPS):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if ref is None:
            return schema
        if not isinstance(ref, str) or not ref.startswith("#"):
            return None
        node = root
        for part in filter(None, ref[1:].split("/")):
            key = part.replace("~1", "/").replace("~0", "~")
            if isinstance(node, dict):
                node = node.get(key)
            elif isinstance(node, list) and key.isdigit() and int(key) < len(node):
                node = node[int(key)]
            else:
                return None
        schema = node
    return None


def value_types(schema: Any, root: Any = None) -> list[str]:
    """The JSON types a value of *schema* may have, in the order the schema names
    them: its ``type``, those of its fixed values (``enum``, ``const``), or those of
    its alternatives (``anyOf``, ``oneOf``, the first of ``allOf`` that names any), a
    ``$ref`` followed in *root*. An alternative that leads back to itself adds none.
    Empty when any type may stand there. Each part of the schema is read once."""
    known: dict[int, Optional[list[str]]] = {}

    def types_of(node: Any) -> Optional[list[str]]:
        node = resolved_schema(node, root)
        if not isinstance(node, dict):
            return []
        if id(node) not in known:
            known[id(node)] = None
            known[id(node)] = read(node) if len(known) <= MAX_SCHEMA_PARTS else []
        return known[id(node)]

    def read(node: dict) -> list[str]:
        declared = _schema_types(node)
        if declared:
            return declared
        fixed = [node["const"]] if "const" in node else node.get("enum")
        if isinstance(fixed, list):
            return list(dict.fromkeys(_JSON_TYPE_NAMES.get(type(v), "string") for v in fixed))
        for key in ("anyOf", "oneOf"):
            if isinstance(node.get(key), list):
                each = [found for found in map(types_of, node[key]) if found is not None]
                return list(dict.fromkeys(t for types in each for t in types)) if all(each) else []
        if isinstance(node.get("allOf"), list):
            return next(filter(None, map(types_of, node["allOf"])), [])
        return []

    return types_of(schema) or []


def _param_schemas(parameters: Any) -> tuple[dict[str, Any], list[str]]:
    """``(properties, required)`` of a tool's parameters schema."""
    if not isinstance(parameters, dict):
        return {}, []
    props = parameters.get("properties")
    req = parameters.get("required")
    props = props if isinstance(props, dict) else {}
    req = [r for r in req if isinstance(r, str) and r in props] if isinstance(req, list) else []
    return props, req


def _native_forced_grammar(tools: Sequence[Tool]) -> str:
    """The forced native grammar for *tools* (each name an identifier). String
    parameters take any text without a loose value end
    (``gbnf.QWEN_LOOSE_VALUE_ENDS``); other parameters take their schema's JSON
    value, whose unbounded strings never spell ``</parameter>``
    (``gbnf.literal_free_string_rules``; it stays writable escaped). Every
    value ends as ``gbnf.QWEN_VALUE_RULES`` ends one.
    Up to three required parameters in any order, more in any order and number;
    the optional ones after them, each at most once, in declared order; with
    more than three required, every declared parameter in any order and number
    (a missing or repeated one is left to the parser and the argument check). Raises
    SchemaGrammarError when the compiled schemas pass the grammar size limit."""
    comp = _Compiler(None)
    lines: list[str] = []
    calls: list[str] = []
    notes: list[str] = []
    for i, tool in enumerate(tools):
        props, required = _param_schemas(tool.parameters)
        rule_of: dict[str, str] = {}
        for j, (key, schema) in enumerate(props.items()):
            if not _IDENT_RE.match(key):
                notes.append(f"{tool.name}.{key}: not a name the format can carry")
                continue
            types = _schema_types(schema)
            value = "QV-0"
            if types and "string" not in types:
                loosened, dropped, error = loosen_schema(schema)
                if loosened is None:
                    notes.append(f"{tool.name}.{key}: its schema cannot be compiled "
                                 f"({error}); any text is accepted")
                else:
                    try:
                        value = comp.visit(loosened, f"p-{i}-{j}")
                    except SchemaGrammarError as exc:
                        notes.append(f"{tool.name}.{key}: {exc}; any text is accepted")
                        value = "QV-0"
                    if dropped:
                        notes.append(f"{tool.name}.{key}: not enforced: {', '.join(dropped)}")
            rule = f"x-p-{i}-{j}"
            lines.append(f'{rule} ::= item-ws {literal(f"<parameter={key}>" + chr(10))} '
                         f'{value} QV-END')
            rule_of[key] = rule
        req = [rule_of[k] for k in required if k in rule_of]
        opt = [rule_of[k] for k in rule_of if k not in required]
        if len(req) <= 3:
            body = ("(" + " | ".join(" ".join(o) for o in _permutations(req)) + ")"
                    if req else "")
            params = " ".join(part for part in (body, " ".join(f"{r}?" for r in opt))
                              if part)
        else:
            params = "(" + " | ".join(rule_of.values()) + ")+"
        call = f"x-call-{i}"
        head = literal(f"<function={tool.name}>\n")
        lines.append(f'{call} ::= {head} {params} item-ws "</function>"' if params
                     else f'{call} ::= {head} item-ws "</function>"')
        calls.append(call)
    for note in notes:
        _log_info("tools: %s", note)
    top = [
        'x-block ::= "<tool_call>\\n" x-call "\\n</tool_call>" tc-ws',
        "x-call ::= " + " | ".join(calls),
        *lines,
        gbnf.QWEN_VALUE_RULES.rstrip("\n"),
        r"item-ws ::= [ \t]{0,8}",
        r"tc-ws ::= [ \t\n\r]? [ \t\n\r]? [ \t\n\r]?",
    ]
    rendered = comp.render("opt-think tc-ws x-block+")
    root, _, rest = rendered.partition("\n")
    plain = f"string ::= {_JSON_PRIMITIVES['string']}"
    rest = "\n".join(gbnf.literal_free_string_rules(_PARAM_CLOSE).rstrip("\n") if line == plain
                     else line for line in rest.split("\n"))
    return root + "\n" + "\n".join(top) + "\n" + gbnf.OPT_THINK_RULES + rest


def _permutations(items: list[str]) -> list[list[str]]:
    if len(items) <= 1:
        return [list(items)]
    out = []
    for k, item in enumerate(items):
        for rest in _permutations(items[:k] + items[k + 1:]):
            out.append([item, *rest])
    return out


#  The harmony format

_HARMONY_TOOL_BLOCK = f"""\
{_HEAD}The tools below are functions in the namespace functions. Calls to these
tools must go to the commentary channel: 'functions'.

To call a tool, send a message on the commentary channel addressed
to=functions.TOOL_NAME, constrained to json, whose content is the arguments as
one JSON object and nothing else. Each tool below shows its call as
to=functions.TOOL_NAME followed by its arguments.

Only such a message is a call. A call written as text in your final answer, in
a code block or in your reasoning does not run.

You will receive the result, then continue. You may call tools in sequence
across turns."""

_HARMONY_TOOL_BLOCK_SMALL = f"""\
{_HEAD}Call a tool with a message on the commentary channel addressed
to=functions.TOOL_NAME, constrained to json, whose content is the arguments as
one JSON object. Result arrives in <tool_result>, then continue."""

# The opening of a call as the engine writes a harmony call into the reply text
# (``textnorm``): a <tool_call> block whose object holds "name" and then
# "arguments".
_HARMONY_BODY_START_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"\\]*"\s*,\s*"arguments"\s*:')
# Distinct tool sets whose harmony grammars are kept.
_MAX_HARMONY_GRAMMARS = 16


class HarmonyFormat(ToolFormat):
    """Harmony (gpt-oss): a call is its own message on the commentary channel,
    ``<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>{...}``,
    which ends the reply (``<|call|>``).

    The engine rewrites each such message into the reply text as
    ``<tool_call>\\n{"name": NAME, "arguments": {...}}\\n</tool_call>``
    (``textnorm``), and only one that starts a message: a header written inside
    a message stays text. That rewritten form is what this format reads, renders
    and shortens; the grammars hold what the model writes before the rewrite."""

    name = TOOL_FORMAT_HARMONY
    openers = (_TC_OPEN,)
    closers = (_TC_CLOSE,)
    lazy_reads_tools = True

    def __init__(self) -> None:
        self._grammars: dict[tuple, str] = {}

    def prompt_block(self, family: str) -> str:
        if family == "small":
            return _HARMONY_TOOL_BLOCK_SMALL
        return _HARMONY_TOOL_BLOCK

    def catalogue_example(self, name: str, args: dict) -> str:
        return f"to=functions.{name} {json.dumps(args, ensure_ascii=False)}"

    def example(self, name: str, args: dict) -> str:
        return self.catalogue_example(name, args)

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        args = '{"PARAM": "VALUE"}' if filled else "{...}"
        return f"to=functions.{name} {args}"

    def args_place(self) -> str:
        return "inside the one JSON object of arguments"

    def inline_example(self) -> str:
        return self.placeholder()

    def likely_fault(self) -> str:
        return "its arguments were likely not one valid JSON object"

    def args_phrase(self) -> str:
        return "its arguments as one valid JSON object"

    def call_rule(self) -> str:
        return ("Send every call as its own message on the commentary channel, as "
                + self.inline_example()
                + ": a call written as JSON in your reply text is only run after an "
                "extra check, and its arguments are not held to the tool's schema.")

    def value_rule(self) -> str:
        return ('The arguments must be one valid JSON object: write a multi-line '
                '"content" as a single double-quoted string with \\n escapes.')

    def render_call(self, name: str, args: dict) -> str:
        return f'<tool_call>\n{json.dumps({"name": name, "arguments": args})}\n</tool_call>'

    def owns(self, raw: str) -> bool:
        return _HARMONY_BODY_START_RE.match(raw) is not None

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        """The grammar from a harmony call header on (``gbnf.HARMONY_CALL_TRIGGERS``):
        the header of a call of one of *tools*, then that tool's arguments held
        to its schema, then the end of the reply. ``gbnf.TOOL_CALLS_HARMONY``
        (any name, any JSON object) when *tools* is empty or their schemas give
        no usable grammar (logged)."""
        return self._grammar(tools, forced=False)

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        return list(gbnf.HARMONY_CALL_TRIGGERS)

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        return self._grammar(tools, forced=True)

    def choice_grammar(self, tools: Sequence[Tool], *, with_b: bool = True) -> str:
        """An optional analysis message, then the bare answer ``A`` (and ``B``
        when *with_b*) as the final message, or a call as in
        :meth:`forced_grammar`."""
        grammar = self.forced_grammar(tools)
        _root, _, rest = grammar.partition("\n")
        answers = '("A" | "B")' if with_b else '"A"'
        final = gbnf.HARMONY_TOKEN_FINAL if _TOKEN_ROUTE.get() else '"<|channel|>final<|message|>"'
        return (f"root ::= h-analysis? ({final} h-sp {answers} "
                f"| h-call-c)\n" + rest)

    def _grammar(self, tools: Sequence[Tool], *, forced: bool) -> str:
        from localm.inference.backends.base import InvalidGrammarError
        usable = [t for t in tools if _IDENT_RE.match(t.name)]
        tokens = _TOKEN_ROUTE.get()
        if tokens:
            fallback = (gbnf.TOOL_CALLS_HARMONY_AFTER_ANALYSIS_TOKENS if forced
                        else gbnf.TOOL_CALLS_HARMONY_TOKENS)
        else:
            fallback = (gbnf.TOOL_CALLS_HARMONY_AFTER_ANALYSIS if forced
                        else gbnf.TOOL_CALLS_HARMONY)
        if not usable:
            return fallback
        try:
            key = (forced, tokens, tuple((t.name, json.dumps(t.parameters, sort_keys=True,
                                                             default=str)) for t in usable))
        except (TypeError, ValueError, RecursionError):
            key = None
        kept = self._grammars.get(key) if key is not None else None
        if kept is not None:
            return kept
        try:
            grammar = _harmony_grammar(usable, forced=forced, tokens=tokens)
            gbnf.check_grammar_structure(grammar)
        except (SchemaGrammarError, InvalidGrammarError) as e:
            _log_info("coder: the tools' schemas gave no usable harmony grammar (%s); "
                      "a call's arguments are not held to them", e)
            return fallback
        if key is not None:
            if len(self._grammars) >= _MAX_HARMONY_GRAMMARS:
                self._grammars.clear()
            self._grammars[key] = grammar
        return grammar

    def progress_name(self, pending: str) -> str:
        return JsonFormat.progress_name(JSON, pending)

    def progress_target(self, pending: str) -> str:
        return JsonFormat.progress_target(JSON, pending)

    def targets(self, text: str) -> list[str]:
        return JsonFormat.targets(JSON, text)

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        return JsonFormat.shorten_args(JSON, text, limit, keep)


def _harmony_grammar(tools: Sequence[Tool], *, forced: bool, tokens: bool = False) -> str:
    """The harmony call grammar for *tools* (each name an identifier): after
    the header of a call of one tool, an arguments object held to that tool's
    schema, loosened of what the compiler cannot enforce. A tool whose schema
    cannot be compiled takes any JSON object (logged). Lazy (*forced* False):
    the header in either form; forced: an optional analysis message, then the
    header on the commentary channel. Raises SchemaGrammarError when the
    compiled schemas pass the grammar size limit. On the token route (*tokens*)
    the markers are token rules and strings and reasoning are plain."""
    markers = () if tokens else HARMONY_RESERVED_MARKERS
    comp = _Compiler(None, markers)
    alts_c: list[str] = []
    alts_r: list[str] = []
    notes: list[str] = []
    for i, tool in enumerate(tools):
        args = ""
        params = tool.parameters
        if isinstance(params, dict) and params:
            loosened, dropped, error = loosen_schema(params)
            if loosened is not None:
                try:
                    _Compiler(None, markers).visit(loosened, "h-try")
                except SchemaGrammarError as exc:
                    loosened, error = None, exc
            if loosened is None:
                notes.append(f"{tool.name}: its schema cannot be compiled ({error}); "
                             "any JSON object is accepted")
            else:
                comp.unrefused = []
                args = comp.visit(loosened, f"h-args-{i}")
                if dropped:
                    notes.append(f"{tool.name}: not enforced: {', '.join(dropped)}")
                if comp.unrefused:
                    notes.append(f"{tool.name}: control marker text is not refused in "
                                 f"strings with {', '.join(comp.unrefused)}")
        if not args:
            args = comp.prim("object-any")
        name = literal(tool.name)
        alts_c.append(f"{name} h-tail-c {args}")
        alts_r.append(f"{name} h-tail-r {args}")
    for note in notes:
        _log_info("tools: %s", note)
    head_c, head_r = ((gbnf.HARMONY_TOKEN_HEAD_C, gbnf.HARMONY_TOKEN_HEAD_R) if tokens
                      else (gbnf.HARMONY_HEAD_C, gbnf.HARMONY_HEAD_R))
    tail_c, tail_r = ((gbnf.HARMONY_TOKEN_TAIL_C, gbnf.HARMONY_TOKEN_TAIL_R) if tokens
                      else (gbnf.HARMONY_TAIL_C, gbnf.HARMONY_TAIL_R))
    top = [f"h-call-c ::= {head_c} ({' | '.join(alts_c)})",
           f"h-tail-c ::= {tail_c}"]
    if not forced:
        top += [f"h-call-r ::= {head_r} ({' | '.join(alts_r)})",
                f"h-tail-r ::= {tail_r}"]
    rendered = comp.render("h-analysis? h-call-c" if forced else "h-call-c | h-call-r")
    root, _, rest = rendered.partition("\n")
    rules = gbnf.HARMONY_TOKEN_RULES if tokens else gbnf.HARMONY_RULES
    return root + "\n" + "\n".join(top) + "\n" + rules + rest


#  The llama3_json format

_LLAMA3_TOOL_BLOCK = f"""\
{_HEAD}To call a tool, reply with one JSON object and nothing else:

{{"name": "TOOL_NAME", "parameters": {{...}}}}

The object is your whole reply: no text, heading, tag or code fence before or
after it. One call per reply; to change several places at once, use one
edit_files call. Only such a reply is a call: an object written after other
text, in a code block or in your reasoning does not run without an extra check.

{_RESULT_LINES}"""

_LLAMA3_TOOL_BLOCK_SMALL = f"""\
{_HEAD}To call a tool, reply with only this JSON object:

{{"name": "TOOL_NAME", "parameters": {{...}}}}

Result arrives in <tool_result>, then continue."""

# Every special token of the Llama 3 vocabularies that ends or starts a message,
# and the tag of a call: one of them inside a call's object means a message
# boundary or another call cut into it.
_LLAMA3_SPECIAL_RE = re.compile(
    r"<\|(?:start_header_id|end_header_id|eot_id|eom_id|python_tag|begin_of_text"
    r"|end_of_text|finetune_right_pad_id|reserved_special_token_\d{1,3})\|>")
_LLAMA3_TAG_TOKEN = "<|python_tag|>"
_LLAMA3_THINK_OPEN = "<think>"
_LLAMA3_THINK_CLOSE = "</think>"
# The opening of a call as the model writes it: the optional tag, then an
# object whose first key is "name" and second "parameters".
_LLAMA3_BODY_START_RE = re.compile(
    r'\s*(?:<\|python_tag\|>\s*)?\{\s*"name"\s*:\s*"[^"\\]*"\s*,\s*"parameters"\s*:')
# The head of a call object, with the name it gives (empty when not readable).
_LLAMA3_NAME_HEAD_RE = re.compile(r'\{\s*"name"\s*:\s*(?:"([A-Za-z0-9_.-]{1,64})")?')
# The head as the lazy grammar's triggers fire on it (gbnf.llama3_call_triggers).
_LLAMA3_TRIGGER_HEAD_RE = re.compile(
    r'\{' + gbnf.LLAMA3_HEAD_WS_RE + r'"name"' + gbnf.LLAMA3_HEAD_WS_RE + ":"
    + gbnf.LLAMA3_HEAD_WS_RE + '"')
# White space the grammar allows after <|python_tag|> (l3-ws).
_LLAMA3_TAG_WS = 3
# Distinct tool sets whose Llama 3 grammars are kept.
_MAX_LLAMA3_GRAMMARS = 16


class Llama3JsonFormat(ToolFormat):
    """Llama 3.1, 3.2 and 3.3: a call is the whole assistant message, one JSON
    object ``{"name": NAME, "parameters": {...}}``, optionally after the
    ``<|python_tag|>`` token, and the turn ends after it. One call per reply.

    :func:`read_llama3_call` reads such a call where the reply starts; a call
    object anywhere else in the reply is read by the json passes of
    ``parser.parse_tool_calls`` and asked about every time."""

    name = TOOL_FORMAT_LLAMA3_JSON
    openers = (_LLAMA3_TAG_TOKEN, "{")
    closers = ("}",)
    lazy_reads_tools = True

    def __init__(self) -> None:
        self._grammars: dict[tuple, str] = {}

    def prompt_block(self, family: str) -> str:
        if family == "small":
            return _LLAMA3_TOOL_BLOCK_SMALL
        return _LLAMA3_TOOL_BLOCK

    def catalogue_example(self, name: str, args: dict) -> str:
        return json.dumps({"name": name, "parameters": args}, ensure_ascii=False)

    def example(self, name: str, args: dict) -> str:
        return self.catalogue_example(name, args)

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        args = '{"PARAM": "VALUE"}' if filled else "{...}"
        return f'{{"name": "{name}", "parameters": {args}}}'

    def args_place(self) -> str:
        return 'inside "parameters"'

    def inline_example(self) -> str:
        return self.placeholder()

    def likely_fault(self) -> str:
        return "the JSON object was likely malformed"

    def args_phrase(self) -> str:
        return 'valid JSON "parameters"'

    def call_rule(self) -> str:
        return ("Write every call as your whole reply, one JSON object "
                + self.inline_example()
                + " and nothing else: a call written after other text or in a code "
                "block is only run after an extra check, and its quotes are not "
                "enforced.")

    def value_rule(self) -> str:
        return ('The "parameters" must be valid JSON: use a single double-quoted '
                'string with \\n escapes for multi-line "content" - NOT a Python '
                'triple-quoted string.')

    def render_call(self, name: str, args: dict) -> str:
        return json.dumps({"name": name, "parameters": args})

    def owns(self, raw: str) -> bool:
        return _LLAMA3_BODY_START_RE.match(raw) is not None

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        """The grammar from a call opening on (:meth:`triggers`): the
        optional ``<|python_tag|>``, then the object of a call of one of *tools*
        whose parameters are held to that tool's schema, then the end of the
        reply. ``gbnf.TOOL_CALLS_LLAMA3`` (any name, any object) when *tools*
        is empty or their schemas give no usable grammar (logged)."""
        return self._grammar(tools, forced=False)

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        """``gbnf.llama3_call_triggers(tool_names)``: *tool_names* must be the
        names :meth:`lazy_grammar` was given, so a call the triggers hand over
        names a tool the grammar holds."""
        return list(gbnf.llama3_call_triggers(tool_names))

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        return self._grammar(tools, forced=True)

    def _grammar(self, tools: Sequence[Tool], *, forced: bool) -> str:
        from localm.inference.backends.base import InvalidGrammarError
        usable = [t for t in tools if _IDENT_RE.match(t.name)]
        fallback = gbnf.TOOL_CALLS_LLAMA3_AFTER_THINK if forced else gbnf.TOOL_CALLS_LLAMA3
        if not usable:
            return fallback
        try:
            key = (forced, tuple((t.name, json.dumps(t.parameters, sort_keys=True,
                                                     default=str)) for t in usable))
        except (TypeError, ValueError, RecursionError):
            key = None
        kept = self._grammars.get(key) if key is not None else None
        if kept is not None:
            return kept
        try:
            grammar = _llama3_grammar(usable, forced=forced)
            gbnf.check_grammar_structure(grammar)
        except (SchemaGrammarError, InvalidGrammarError) as e:
            _log_info("coder: the tools' schemas gave no usable Llama 3 grammar (%s); "
                      "a call's parameters are not held to them", e)
            return fallback
        if key is not None:
            if len(self._grammars) >= _MAX_LLAMA3_GRAMMARS:
                self._grammars.clear()
            self._grammars[key] = grammar
        return grammar

    def progress_name(self, pending: str) -> str:
        return JsonFormat.progress_name(JSON, pending)

    def progress_target(self, pending: str) -> str:
        return JsonFormat.progress_target(JSON, pending)

    def targets(self, text: str) -> list[str]:
        return JsonFormat.targets(JSON, text)

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        return JsonFormat.shorten_args(JSON, text, limit, keep)


def _llama3_grammar(tools: Sequence[Tool], *, forced: bool) -> str:
    """The Llama 3 call grammar for *tools* (each name an identifier): the
    optional ``<|python_tag|>``, then an object naming one tool whose
    parameters are held to that tool's schema, loosened of what the compiler
    cannot enforce, then only white space. A tool whose schema cannot be
    compiled takes any JSON object (logged). Lazy (*forced* False): from the
    trigger on; forced: an optional reasoning block first. Raises
    SchemaGrammarError when the compiled schemas pass the grammar size limit."""
    comp = _Compiler(None)
    alts: list[str] = []
    notes: list[str] = []
    comp.prim("ws")
    for i, tool in enumerate(tools):
        args = ""
        params = tool.parameters
        if isinstance(params, dict) and params:
            loosened, dropped, error = loosen_schema(params)
            if loosened is not None:
                try:
                    _Compiler(None).visit(loosened, "l3-try")
                except SchemaGrammarError as exc:
                    loosened, error = None, exc
            if loosened is None:
                notes.append(f"{tool.name}: its schema cannot be compiled ({error}); "
                             "any JSON object is accepted")
            else:
                args = comp.visit(loosened, f"l3-args-{i}")
                if dropped:
                    notes.append(f"{tool.name}: not enforced: {', '.join(dropped)}")
        if not args:
            args = comp.prim("object-any")
        name = literal(json.dumps(tool.name))
        alts.append(f"{name} {gbnf.LLAMA3_ARGS} {args}")
    for note in notes:
        _log_info("tools: %s", note)
    top = [f"l3-call ::= {gbnf.LLAMA3_HEAD} ({' | '.join(alts)}) {gbnf.LLAMA3_TAIL}"]
    rendered = comp.render("opt-think l3-ws l3-tag? l3-call" if forced else "l3-tag? l3-call")
    root, _, rest = rendered.partition("\n")
    return (root + "\n" + "\n".join(top) + "\n" + gbnf.LLAMA3_RULES
            + (gbnf.OPT_THINK_RULES if forced else "") + rest)


@dataclass(frozen=True)
class Llama3Reading:
    """What :func:`read_llama3_call` found where a reply starts.

    ``start``       where the call opening stands (its ``<|python_tag|>`` or its
                    brace), -1 when the reply starts with none.
    ``body``        where the opening's object starts (its brace), else -1.
    ``end``         just past the opening's object when it is complete and
                    decodes, else -1.
    ``name``        the tool the opening names ("" when that is not readable).
    ``args``        the call's parameters; None when the opening is not the call
                    the template writes.
    ``unfinished``  the object is still open where the text ends.
    ``broken``      the object holds a special token of the vocabulary (a
                    message boundary, or another call, was cut into it), or it
                    does not decode.
    ``other``       the object decodes but is not the call the grammar writes:
                    it has other keys or a key twice, text follows it, or its
                    head is spaced in a way the grammar's triggers do not fire
                    on."""

    start: int = -1
    body: int = -1
    end: int = -1
    name: str = ""
    args: Optional[dict] = None
    unfinished: bool = False
    broken: bool = False
    other: bool = False

    @property
    def call(self) -> bool:
        return self.args is not None


def _past_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    return i


def read_llama3_call(text: str) -> Llama3Reading:
    """The Llama 3 call that starts the reply *text*, as the model's template
    writes one: after white space (and a complete leading ``<think>`` block,
    which a server may leave in the text), the optional ``<|python_tag|>`` and
    one JSON object holding exactly ``"name"`` (a string) and then
    ``"parameters"`` (an object), with only white space after it to the end of
    the text.

    An opening is the optional tag and an object whose first key is
    ``"name"``. One whose object is still open at the end of the text is
    ``unfinished``. One whose object holds a special token of the vocabulary
    (``<|eot_id|>``, a role header, another ``<|python_tag|>``...), or that
    does not decode, is ``broken``: its text is not a call the model wrote
    whole. One whose object decodes but is not the call the grammar writes
    (other keys, a key twice, text after it, more than three white space
    characters after the tag, or a head spaced unlike the grammar's) is
    ``other``. A reply that starts with no opening has no reading."""
    i = _past_ws(text, 0)
    if text.startswith(_LLAMA3_THINK_OPEN, i):
        close = text.find(_LLAMA3_THINK_CLOSE, i)
        if close < 0:
            return Llama3Reading()
        i = _past_ws(text, close + len(_LLAMA3_THINK_CLOSE))
    start = i
    tag_ws_ok = True
    if text.startswith(_LLAMA3_TAG_TOKEN, i):
        j = i + len(_LLAMA3_TAG_TOKEN)
        i = _past_ws(text, j)
        tag_ws_ok = i - j <= _LLAMA3_TAG_WS
    head = _LLAMA3_NAME_HEAD_RE.match(text, i)
    if head is None:
        return Llama3Reading()
    opening = Llama3Reading(start=start, body=i, name=head.group(1) or "")
    end = _json_object_end(text, i)
    if _LLAMA3_SPECIAL_RE.search(text, i, len(text) if end < 0 else end):
        return replace(opening, broken=True)
    if end < 0:
        return replace(opening, unfinished=True)
    repeated: list[bool] = []

    def _pairs(pairs: list) -> dict:
        keys = [k for k, _v in pairs]
        if len(set(keys)) != len(keys):
            repeated.append(True)
        return dict(pairs)

    try:
        obj, obj_end = json.JSONDecoder(strict=False, object_pairs_hook=_pairs).raw_decode(
            text, i)
    except (ValueError, RecursionError):
        return replace(opening, broken=True)
    if not (_past_ws(text, obj_end) == len(text) and isinstance(obj, dict)
            and list(obj) == ["name", "parameters"] and not repeated
            and tag_ws_ok and _LLAMA3_TRIGGER_HEAD_RE.match(text, i) is not None
            and isinstance(obj["name"], str) and isinstance(obj["parameters"], dict)):
        return replace(opening, end=obj_end, other=True)
    return replace(opening, end=obj_end, name=obj["name"], args=obj["parameters"])


#  The kimi_k2 format

_KIMI_TOOL_BLOCK = f"""\
{_HEAD}To call tools, end your reply with your tool-call section. Each call in
it is functions.TOOL_NAME:INDEX followed by its arguments as one JSON object,
INDEX counting the calls of the reply from 0. Each tool below shows its call
that way.

Only calls in that section run. A call written as text in your answer, in a
code block or in your reasoning does not run without an extra check.

You will receive each result, then continue. You may call several tools in one
section, and more tools in later turns."""

_KIMI_TOOL_BLOCK_SMALL = f"""\
{_HEAD}Call tools in the tool-call section at the end of your reply: each call
is functions.TOOL_NAME:INDEX and its arguments as one JSON object. Result
arrives in <tool_result>, then continue."""

# Distinct tool sets whose Kimi grammars are kept.
_MAX_KIMI_GRAMMARS = 16
_KIMI_SECTION_BEGIN = "<|tool_calls_section_begin|>"
_KIMI_SECTION_END = "<|tool_calls_section_end|>"
_KIMI_CALL_BEGIN = "<|tool_call_begin|>"
_KIMI_ARGS_BEGIN = "<|tool_call_argument_begin|>"
_KIMI_CALL_END = "<|tool_call_end|>"
# The id of the call that starts a rendered section, up to its index.
_KIMI_CALL_INDEX_RE = re.compile(r"^(<\|tool_call_begin\|>functions\.[A-Za-z0-9_.-]{1,64}):\d+")


class KimiFormat(ToolFormat):
    """Kimi K2 and Kimi-Linear: the calls of a reply stand in a tool-call
    section that ends it, ``<|tool_calls_section_begin|><|tool_call_begin|>
    functions.NAME:0<|tool_call_argument_begin|>{...}<|tool_call_end|>...
    <|tool_calls_section_end|>``, after the reply's text.

    The engine rewrites each call of a section into the reply text as
    ``<tool_call>\\n{"name": NAME, "arguments": {...}}\\n</tool_call>``
    (``textnorm``), and only one where a call of the section starts; a call
    written without its section becomes a bare call object. That rewritten
    form is what this format reads and shortens; history renders each call
    back as a section, as the template writes it; the grammars hold what the
    model writes before the rewrite. A session in this format reads replies
    with ``parse_tool_calls(..., kimi=True)``."""

    name = TOOL_FORMAT_KIMI_K2
    openers = (_TC_OPEN,)
    closers = (_TC_CLOSE,)
    lazy_reads_tools = True

    def __init__(self) -> None:
        self._grammars: dict[tuple, str] = {}

    def prompt_block(self, family: str) -> str:
        if family == "small":
            return _KIMI_TOOL_BLOCK_SMALL
        return _KIMI_TOOL_BLOCK

    def catalogue_example(self, name: str, args: dict) -> str:
        return f"functions.{name}:0 {json.dumps(args, ensure_ascii=False)}"

    def example(self, name: str, args: dict) -> str:
        return self.catalogue_example(name, args)

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        args = '{"PARAM": "VALUE"}' if filled else "{...}"
        return f"functions.{name}:0 {args}"

    def args_place(self) -> str:
        return "inside the one JSON object of arguments"

    def inline_example(self) -> str:
        return self.placeholder()

    def likely_fault(self) -> str:
        return "its arguments were likely not one valid JSON object"

    def args_phrase(self) -> str:
        return "its arguments as one valid JSON object"

    def call_rule(self) -> str:
        return ("Write every call in the tool-call section at the end of your reply, as "
                + self.inline_example()
                + ": a call written as JSON in your reply text is only run after an "
                "extra check, and its arguments are not held to the tool's schema.")

    def value_rule(self) -> str:
        return ('The arguments must be one valid JSON object: write a multi-line '
                '"content" as a single double-quoted string with \\n escapes.')

    def render_call(self, name: str, args: dict) -> str:
        """The call as the template writes it, a section of one call: history
        shows the model its own calls in its own format. A ``<|`` inside the
        arguments is written ``<\\u007c``, so no value forms a marker."""
        body = json.dumps(args).replace("<|", "<\\u007c")
        return (f"{_KIMI_SECTION_BEGIN}{_KIMI_CALL_BEGIN}functions.{name}:0"
                f"{_KIMI_ARGS_BEGIN}{body}{_KIMI_CALL_END}{_KIMI_SECTION_END}")

    def owns(self, raw: str) -> bool:
        return raw.startswith(_KIMI_SECTION_BEGIN)

    def join_calls(self, first: str, then: str) -> Optional[str]:
        """One section holding the calls of the sections *first* and *then*,
        each call numbered in it from 0."""
        if not (first.endswith(_KIMI_SECTION_END) and then.startswith(_KIMI_SECTION_BEGIN)
                and then.endswith(_KIMI_SECTION_END)):
            return None
        index = first.count(_KIMI_CALL_BEGIN)
        inner = _KIMI_CALL_INDEX_RE.sub(rf"\g<1>:{index}",
                                        then[len(_KIMI_SECTION_BEGIN):-len(_KIMI_SECTION_END)],
                                        count=1)
        return first[:-len(_KIMI_SECTION_END)] + inner + _KIMI_SECTION_END

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        """The grammar from a section or call opening on
        (``gbnf.KIMI_CALL_TRIGGERS``): calls of *tools*, each one's arguments
        held to its schema, then the end of the section and of the reply.
        ``gbnf.TOOL_CALLS_KIMI`` (any name, any JSON object) when *tools* is
        empty or their schemas give no usable grammar (logged)."""
        return self._grammar(tools, forced=False)

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        return list(gbnf.KIMI_CALL_TRIGGERS)

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        return self._grammar(tools, forced=True)

    def _grammar(self, tools: Sequence[Tool], *, forced: bool) -> str:
        from localm.inference.backends.base import InvalidGrammarError
        usable = [t for t in tools if _IDENT_RE.match(t.name)]
        tokens = _TOKEN_ROUTE.get()
        if tokens:
            fallback = (gbnf.TOOL_CALLS_KIMI_AFTER_THINK_TOKENS if forced
                        else gbnf.TOOL_CALLS_KIMI_TOKENS)
        else:
            fallback = gbnf.TOOL_CALLS_KIMI_AFTER_THINK if forced else gbnf.TOOL_CALLS_KIMI
        if not usable:
            return fallback
        try:
            key = (forced, tokens, tuple((t.name, json.dumps(t.parameters, sort_keys=True,
                                                             default=str)) for t in usable))
        except (TypeError, ValueError, RecursionError):
            key = None
        kept = self._grammars.get(key) if key is not None else None
        if kept is not None:
            return kept
        try:
            grammar = _kimi_grammar(usable, forced=forced, tokens=tokens)
            gbnf.check_grammar_structure(grammar)
        except (SchemaGrammarError, InvalidGrammarError) as e:
            _log_info("coder: the tools' schemas gave no usable Kimi grammar (%s); "
                      "a call's arguments are not held to them", e)
            return fallback
        if key is not None:
            if len(self._grammars) >= _MAX_KIMI_GRAMMARS:
                self._grammars.clear()
            self._grammars[key] = grammar
        return grammar

    def progress_name(self, pending: str) -> str:
        return JsonFormat.progress_name(JSON, pending)

    def progress_target(self, pending: str) -> str:
        return JsonFormat.progress_target(JSON, pending)

    def targets(self, text: str) -> list[str]:
        return JsonFormat.targets(JSON, text)

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        return JsonFormat.shorten_args(JSON, text, limit, keep)


def _kimi_grammar(tools: Sequence[Tool], *, forced: bool, tokens: bool = False) -> str:
    """The Kimi call grammar for *tools* (each name an identifier): calls in a
    section, or written without one, each naming one tool with its arguments
    held to that tool's schema, loosened of what the compiler cannot enforce.
    A tool whose schema cannot be compiled takes any JSON object (logged).
    Lazy (*forced* False): from the trigger on; forced: an optional reasoning
    block, then a section. Raises SchemaGrammarError when the compiled
    schemas pass the grammar size limit. On the token route (*tokens*) the markers
    are token rules and strings are plain."""
    markers = () if tokens else KIMI_RESERVED_MARKERS
    comp = _Compiler(None, markers)
    kimi_head, kimi_args, kimi_tail, kimi_rules = (
        (gbnf.KIMI_TOKEN_HEAD, gbnf.KIMI_TOKEN_ARGS, gbnf.KIMI_TOKEN_TAIL,
         gbnf.KIMI_TOKEN_RULES) if tokens else
        (gbnf.KIMI_HEAD, gbnf.KIMI_ARGS, gbnf.KIMI_TAIL, gbnf.KIMI_RULES))
    alts: list[str] = []
    notes: list[str] = []
    for i, tool in enumerate(tools):
        args = ""
        params = tool.parameters
        if isinstance(params, dict) and params:
            loosened, dropped, error = loosen_schema(params)
            if loosened is not None:
                try:
                    _Compiler(None, markers).visit(loosened, "k-try")
                except SchemaGrammarError as exc:
                    loosened, error = None, exc
            if loosened is None:
                notes.append(f"{tool.name}: its schema cannot be compiled ({error}); "
                             "any JSON object is accepted")
            else:
                comp.unrefused = []
                args = comp.visit(loosened, f"k-args-{i}")
                if dropped:
                    notes.append(f"{tool.name}: not enforced: {', '.join(dropped)}")
                if comp.unrefused:
                    notes.append(f"{tool.name}: control marker text is not refused in "
                                 f"strings with {', '.join(comp.unrefused)}")
        if not args:
            args = comp.prim("object-any")
        alts.append(f"{literal(tool.name)} {kimi_args} {args}")
    for note in notes:
        _log_info("tools: %s", note)
    top = [f"k-call ::= {kimi_head} ({' | '.join(alts)}) {kimi_tail}"]
    rendered = comp.render("opt-think k-ws k-section" if forced else "k-section | k-bare")
    root, _, rest = rendered.partition("\n")
    return (root + "\n" + "\n".join(top) + "\n" + kimi_rules
            + (gbnf.OPT_THINK_RULES if forced else "") + rest)


#  The gemma4 format

_GEMMA4_TOOL_BLOCK = f"""\
{_HEAD}To call a tool, write exactly this and nothing else after it:

<|tool_call>call:TOOL_NAME{{key:<|"|>text value<|"|>,count:3,flag:true}}<tool_call|>

Keys are bare names; a key with other characters (a header such as Content-Type, a
path) is written like a text value. A text value stands between <|"|> and <|"|> and is written
exactly as it is: no escaping, no backslashes before quotes or newlines, so code
and multi-line text are copied in as they are. Numbers, true and false are bare.
A list is [a,b]. Only a call written this way runs.

{_RESULT_LINES}"""

_GEMMA4_TOOL_BLOCK_SMALL = f"""\
{_HEAD}Call a tool by writing exactly:

<|tool_call>call:TOOL_NAME{{key:<|"|>text<|"|>,count:3}}<tool_call|>

Text goes between <|"|> and <|"|> as it is, with no escaping. Result arrives in
<tool_result>, then continue."""

_GEMMA4_NAME_PROGRESS_RE = re.compile(r"call:([A-Za-z0-9_.-]{1,64})\{")
_GEMMA4_TARGET_PROGRESS_RE = re.compile(
    r'(?:path|command|pattern|url|task):(?:<\|"\|>)?([^<>{}\[\],"\\]{1,48})')
_GEMMA4_STRING_RE = re.compile(r'<\|"\|>(.*?)<\|"\|>', re.DOTALL)
_GEMMA4_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_MAX_GEMMA4_GRAMMARS = 16

# The grammar of one Gemma string: between two <|"|> tokens, any text that holds
# no <|"|>. Each g-sN rule is the state after the characters of the token read so far.
_GEMMA4_RULES = r"""g-ws ::= [ \t\r\n]{0,64}
g-str ::= "<|\"|>" g-s0 "<|\"|>"
g-s0 ::= [^<] g-s0 | "<" g-s1 | ""
g-s1 ::= [^<|] g-s0 | "<" g-s1 | "|" g-s2 | ""
g-s2 ::= [^<"] g-s0 | "<" g-s1 | "\"" g-s3 | ""
g-s3 ::= [^<|] g-s0 | "<" g-s1 | "|" g-s4 | ""
g-s4 ::= [^<>] g-s0 | "<" g-s1 | ""
g-int ::= "-"? [0-9]{1,18}
g-num ::= "-"? [0-9]{1,18} ("." [0-9]{1,18})? ([eE] [+-]? [0-9]{1,4})?
g-bool ::= "true" | "false"
g-key ::= [A-Za-z_] [A-Za-z0-9_.-]{0,63} | g-str
g-name ::= [A-Za-z0-9_.-]{1,64}
g-val ::= g-str | g-num | g-bool | "null" | g-arr | g-obj
g-arr ::= "[" g-ws (g-val g-ws ("," g-ws g-val g-ws)*)? "]"
g-pair ::= g-key ":" g-ws g-val
g-obj ::= "{" g-ws (g-pair g-ws ("," g-ws g-pair g-ws)*)? "}"
"""

_GEMMA4_TYPE_RULES = {
    "string": "g-str", "integer": "g-int", "number": "g-num", "boolean": "g-bool",
    "array": "g-arr", "object": "g-obj",
}


def _gemma4_key_literal(key: str) -> str:
    """The grammar literal of a declared parameter name: bare when it is
    identifier-shaped, else between two ``<|"|>`` tokens."""
    return literal(key if _GEMMA4_KEY_RE.match(key) else gemma_call.QUOTE + key + gemma_call.QUOTE)


def _gemma4_value_rule(schema: Any) -> str:
    types = _schema_types(schema)
    if len(types) == 1 and types[0] in _GEMMA4_TYPE_RULES:
        return _GEMMA4_TYPE_RULES[types[0]]
    return "g-val"


def _gemma4_grammar(tools: Sequence[Tool], *, forced: bool) -> str:
    """The Gemma 4 call grammar for *tools* (each name an identifier): calls
    ``<|tool_call>call:NAME{...}<tool_call|>`` whose keys are the parameters
    the tool declares, each value of its declared type (any value when the
    schema names none), then the end of the reply. A tool that declares no
    parameters takes any bare key. With no *tools* any tool name is accepted.
    Lazy (*forced* False): from the call opening on; forced: an optional
    reasoning block first."""
    alts: list[str] = []
    rules: list[str] = []
    for i, tool in enumerate(tools):
        props, _required = _param_schemas(tool.parameters)
        pairs = [f'{_gemma4_key_literal(k)} ":" g-ws {_gemma4_value_rule(v)}'
                 for k, v in props.items() if gemma_call.QUOTE not in k]
        pair = f"g-pair-{i}" if pairs else "g-pair"
        if pairs:
            rules.append(f"g-pair-{i} ::= " + " | ".join(pairs))
        alts.append(f'{literal(tool.name)} "{{" g-ws ({pair} g-ws ("," g-ws {pair} g-ws)*)? "}}"')
    if not alts:
        alts.append('g-name "{" g-ws (g-pair g-ws ("," g-ws g-pair g-ws)*)? "}"')
    call = ('g-call ::= "<|tool_call>" g-ws "call:" (' + " | ".join(alts)
            + ') g-ws "<tool_call|>"')
    head = "opt-think g-ws g-call (g-ws g-call)* g-ws" if forced else "g-call (g-ws g-call)* g-ws"
    return (f"root ::= {head}\n{call}\n" + "".join(r + "\n" for r in rules)
            + _GEMMA4_RULES + (gbnf.OPT_THINK_RULES if forced else ""))


class Gemma4Format(ToolFormat):
    """Gemma 4: ``<|tool_call>call:NAME{key:value,...}<tool_call|>``. A key is
    bare and a string stands between two ``<|"|>`` tokens, written as it is,
    so code needs no escaping. Read by ``localm.inference.gemma_call``."""

    name = TOOL_FORMAT_GEMMA4
    openers = (gemma_call.OPEN,)
    closers = (gemma_call.CLOSE,)
    think_marker = gemma_call.OPEN
    lazy_reads_tools = True

    def __init__(self) -> None:
        self._grammars: dict[tuple, str] = {}

    def prompt_block(self, family: str) -> str:
        if family == "small":
            return _GEMMA4_TOOL_BLOCK_SMALL
        return _GEMMA4_TOOL_BLOCK

    def catalogue_example(self, name: str, args: dict) -> str:
        return gemma_call.render_call(name, args)

    def placeholder(self, name: str = "TOOL_NAME", *, filled: bool = False) -> str:
        args = '{PARAM:<|"|>VALUE<|"|>}' if filled else "{...}"
        return f"{gemma_call.OPEN}call:{name}{args}{gemma_call.CLOSE}"

    def args_place(self) -> str:
        return "inside the braces of the call"

    def inline_example(self) -> str:
        return self.placeholder()

    def likely_fault(self) -> str:
        return ('a text value was likely not closed with <|"|>, or a key was not '
                "followed by a colon")

    def args_phrase(self) -> str:
        return "its arguments as key:value pairs in braces"

    def call_rule(self) -> str:
        return ("Write every call as " + self.placeholder(filled=True)
                + ": a call written as JSON is only run after an extra check, and "
                "its arguments are not held to the tool's schema.")

    def value_rule(self) -> str:
        return ('Write each text value between <|"|> and <|"|> exactly as it is, '
                "with no escaping: a multi-line content is copied in as it stands.")

    def render_call(self, name: str, args: dict) -> str:
        return gemma_call.render_call(name, args)

    def renders_faithfully(self, name: str, args: dict) -> bool:
        return gemma_call.is_faithful(args)

    def owns(self, raw: str) -> bool:
        return raw.lstrip().startswith(gemma_call.OPEN + "call:")

    def lazy_grammar(self, tools: Sequence[Tool] = ()) -> str:
        """The grammar from a call opening on (:meth:`triggers`): calls of
        *tools*, each argument held to its declared type, then the end of the
        reply. Any tool name and any arguments when *tools* is empty or the
        grammar does not pass the structure check (logged)."""
        return self._grammar(tools, forced=False)

    def triggers(self, tool_names: Sequence[str] = (), *,
                 reasoning: Optional[bool] = None) -> list[str]:
        return [r"(<\|tool_call>[\s\S]*)"]

    def forced_grammar(self, tools: Sequence[Tool]) -> str:
        return self._grammar(tools, forced=True)

    def _grammar(self, tools: Sequence[Tool], *, forced: bool) -> str:
        from localm.inference.backends.base import InvalidGrammarError
        usable = [t for t in tools if _IDENT_RE.match(t.name)]
        try:
            key = (forced, tuple((t.name, json.dumps(t.parameters, sort_keys=True,
                                                     default=str)) for t in usable))
        except (TypeError, ValueError, RecursionError):
            key = None
        kept = self._grammars.get(key) if key is not None else None
        if kept is not None:
            return kept
        try:
            grammar = _gemma4_grammar(usable, forced=forced)
            gbnf.check_grammar_structure(grammar)
        except (SchemaGrammarError, InvalidGrammarError) as e:
            _log_info("coder: the tools' schemas gave no usable Gemma 4 grammar (%s); "
                      "a call's arguments are not held to them", e)
            grammar = _gemma4_grammar([], forced=forced)
        if key is not None:
            if len(self._grammars) >= _MAX_GEMMA4_GRAMMARS:
                self._grammars.clear()
            self._grammars[key] = grammar
        return grammar

    def progress_name(self, pending: str) -> str:
        found = _GEMMA4_NAME_PROGRESS_RE.findall(pending)
        return found[-1] if found else ""

    def progress_target(self, pending: str) -> str:
        m = _GEMMA4_TARGET_PROGRESS_RE.search(pending)
        return m.group(1) if m else ""

    def progress_value(self, pending: str, key: str) -> tuple[Optional[str], bool]:
        """The text after the last ``key:<|"|>`` up to its closing ``<|"|>``,
        which makes it complete; text values have no escaping."""
        quote = '<|"|>'
        start = -1
        for m in re.finditer(r"(?:^|[{,])\s*%s:%s" % (re.escape(key), re.escape(quote)),
                             pending):
            start = m.end()
        if start < 0:
            return None, False
        end = pending.find(quote, start)
        if end < 0:
            return _without_partial_closer(pending[start:], quote), False
        return pending[start:end], True

    def targets(self, text: str) -> list[str]:
        return _GEMMA4_TARGET_PROGRESS_RE.findall(text)

    def shorten_args(self, text: str, limit: int = 400, keep: int = 120, *,
                     schemas: Optional[dict] = None) -> str:
        return _GEMMA4_STRING_RE.sub(
            lambda mo: (mo.group(0) if len(mo.group(1)) <= limit else
                        f'{gemma_call.QUOTE}{mo.group(1)[:keep]}'
                        f'{_drop_note(len(mo.group(1)))}{gemma_call.QUOTE}'),
            text)


JSON = JsonFormat()
QWEN3_CODER_XML = QwenXmlFormat()
HARMONY = HarmonyFormat()
LLAMA3_JSON = Llama3JsonFormat()
KIMI_K2 = KimiFormat()
GEMMA4 = Gemma4Format()
_FORMATS: dict[str, ToolFormat] = {f.name: f for f in (JSON, QWEN3_CODER_XML, HARMONY,
                                                        LLAMA3_JSON, KIMI_K2, GEMMA4)}


_NATIVE_BY_BATCH = {b: (QWEN3_CODER_XML if b == BATCH_BOTH else QwenXmlFormat(b))
                    for b in _NATIVE_BATCH_TEXT}


def get_format(name: Optional[str], batch: str = BATCH_BOTH) -> ToolFormat:
    """The :class:`ToolFormat` named *name*; the json format for any other name.
    *batch* picks how the native prompt asks for several edits (``BATCH_*``)."""
    if name == TOOL_FORMAT_QWEN3_CODER_XML:
        return _NATIVE_BY_BATCH.get(batch, QWEN3_CODER_XML)
    return _FORMATS.get(name or "", JSON)


#  Parsing native calls

@dataclass(frozen=True)
class NativeParam:
    """One parameter of a native call: its key, its raw text value, and the span
    of that value in the parsed text."""

    key: str
    value: str
    start: int
    end: int


@dataclass(frozen=True)
class NativeReading:
    """One way to split a native call into parameters: the typed arguments, the
    parameters, the end of the call in the parsed text and the call's text."""

    args: dict[str, Any]
    params: tuple[NativeParam, ...]
    end: int
    raw: str


@dataclass
class NativeCall:
    """A native call read out of a reply.

    ``args`` are typed by the tool's schema (see :func:`parse_native_calls`).
    ``tagged`` is True when the call opened with ``<tool_call>``.
    ``alternative`` is set when this call can also be read as ending past a
    closing tag of the format that its earliest split leaves behind, or past the
    opening of a call in another format that follows it before any further
    native call: its next valid split that does. ``args`` then
    hold the earliest split. More than one call of a reply can carry one.
    ``contingent_on`` is the index of an earlier ambiguous call this call stands
    inside of under that call's alternative reading: the call exists only when
    the earlier call is read with its earliest split.
    ``unchecked`` is True when a later split was to be searched for but the
    retry budget ran out first, or when a closing tag of the format follows the
    call that no reading of it reaches because a value ended at a
    ``</parameter>`` spelt other than as the template writes it: the call may
    have been read too short.
    ``stopped`` is True when the reply was stopped after this call, its last
    native call (by the token limit or by the harness), so its last value may
    go on past where the text ends, over every call after it, and the call may
    have been read too short.
    ``overrun`` is the key of the first value that holds the head of another
    call or parameter (:func:`overrun_at`), else "": a closing tag may be
    missing before it, so the value may run on over what was meant to follow.
    ``loose_ends`` are the keys, under a strict reading, whose text values ended
    at a ``</parameter>`` spelt other than as the template writes it (a newline
    before it, one after it), which the native grammar never lets a value
    hold.
    ``repeated`` is the key of a parameter the call writes again right after a
    value that ended at a loose ``</parameter>``, else "". Such a call is read
    two ways: ``args`` hold the call as first read (the parameters before
    the repeat, or the earliest split of a call whose later split repeats),
    and ``alternative`` each parameter as last written. Its ``overrun`` is the key
    of the first value it was read with, in either reading or written over,
    that holds such a head, and ``repeat_note`` the sentence that tells the
    model so, else ""."""

    name: str
    args: dict[str, Any]
    raw: str
    start: int
    end: int
    tagged: bool
    params: tuple[NativeParam, ...]
    alternative: Optional[NativeReading] = None
    contingent_on: Optional[int] = None
    unchecked: bool = False
    stopped: bool = False
    overrun: str = ""
    loose_ends: tuple[str, ...] = ()
    repeated: str = ""
    repeat_note: str = ""

    @property
    def ambiguous(self) -> bool:
        return self.alternative is not None

    @property
    def open_reading(self) -> bool:
        """Whether the call may be read another way: it is ambiguous,
        ``unchecked``, ``stopped`` or ``overrun``."""
        return (self.alternative is not None or self.unchecked or self.stopped
                or bool(self.overrun))


@dataclass
class NativeParse:
    """What :func:`parse_native_calls` found.

    ``calls``       complete calls, in order.
    ``unfinished``  the name of a call the text ends inside of (no closing
                    ``</tool_call>``, or ``</function>`` for a call without the
                    wrapper; under *strict*, a first call with no reading; under
                    *cut*, a last call that text follows), else "".
                    ``unfinished_at`` is its start, else -1.
    ``malformed``   the start offset of a call that has its closing tag but no
                    valid reading (reading stops there), else empty.
    ``exhausted``   the retry budget ran out: splits past that point were not
                    searched, so a call may lack its alternative or its
                    reading."""

    calls: list[NativeCall] = field(default_factory=list)
    unfinished: str = ""
    unfinished_at: int = -1
    malformed: list[int] = field(default_factory=list)
    exhausted: bool = False


@dataclass(frozen=True)
class _Split:
    """One split of a call. ``alt`` holds the second reading of a call that
    writes a parameter again after a value that ended at a loose
    ``</parameter>`` (``repeated`` is that key): each parameter of the call as
    last written, and ``lost`` the values written over; ``params`` are the
    ones before the repeat."""

    name: str
    start: int
    end: int
    tagged: bool
    params: tuple[tuple[str, int, int], ...]
    alt: Optional[tuple[tuple[str, int, int], ...]] = None
    repeated: str = ""
    lost: tuple[tuple[str, int, int], ...] = ()


def _last_written(params: Sequence[tuple[str, int, int]]
                  ) -> tuple[tuple[tuple[str, int, int], ...], tuple[tuple[str, int, int], ...]]:
    """``(kept, lost)`` of *params* (key and value span, in order): each key
    once, with its last value, in the order the keys first appear; and every
    value a later one of the same key writes over."""
    last: dict[str, tuple[str, int, int]] = {}
    for p in params:
        last[p[0]] = p
    kept = tuple(last.values())
    return kept, tuple(p for p in params if last[p[0]] is not p)


class _Frame:
    """One parameter being split: its key, the value ends still to try, the
    chosen value span, and whether an end was chosen before."""

    __slots__ = ("key", "ends", "a", "b", "chosen")

    def __init__(self, key: str, ends: Iterator[tuple[int, int, int]]) -> None:
        self.key = key
        self.ends = ends
        self.a = 0
        self.b = 0
        self.chosen = False


class _Budget:
    def __init__(self, retries: int) -> None:
        self.left = retries
        self.exhausted = False

    def spend(self) -> bool:
        if self.left <= 0:
            self.exhausted = True
            return False
        self.left -= 1
        return True


def _skip_ws(text: str, i: int) -> int:
    n = len(text)
    while i < n and text[i] in _WS:
        i += 1
    return i


class _Parser:
    def __init__(self, text: str, names: Optional[set], strict: bool,
                 skip: Sequence[tuple[int, int]] = (),
                 bare_skip: Sequence[tuple[int, int]] = (),
                 schemas: Optional[dict] = None) -> None:
        self.text = text
        self.names = names
        self.strict = strict
        self.schemas = schemas or {}
        self.skip = sorted((s, e) for s, e in skip if e > s)
        self.bare_skip = sorted((s, e) for s, e in bare_skip if e > s)
        self.budget = _Budget(MAX_SPLIT_RETRIES)
        self._valid_from: dict[int, bool] = {}
        self._json_ends: dict[int, int] = {}
        self._depth = 0

    def owner_end(self, i: int) -> int:
        """End of the *skip* span that *i* stands strictly inside of, else -1."""
        for s, e in self.skip:
            if s >= i:
                break
            if i < e:
                return e
        return -1

    def next_owned(self, i: int) -> int:
        """Start of the first *skip* span that starts at or after *i*, else -1."""
        return next((s for s, _e in self.skip if s >= i), -1)

    def past_other_call(self, i: int) -> int:
        """Where to look for the next call opening after an opening at *i* that
        is not a native one: past the *skip* span *i* stands in; past the JSON
        object of a ``<tool_call>`` whose body is one, outside the code spans of
        *bare_skip* (a span then added to *skip*: a native opening inside its
        strings is text of that call), when the object is still open at the end
        of the text or closes as valid JSON; else one character on."""
        end = self.owner_end(i)
        if end >= 0:
            return end
        m = _JSON_OBJECT_START_RE.match(self.text, i)
        if m is None or any(s <= i < e for s, e in self.bare_skip):
            return i + 1
        brace = m.start(1)
        end = _json_object_end(self.text, brace)
        if end < 0:
            end = len(self.text)
        else:
            try:
                json.loads(self.text[brace:end], strict=False)
            except (ValueError, RecursionError):
                return i + 1
        bisect.insort(self.skip, (i, end))
        return end

    def opener_at(self, i: int) -> Optional[tuple[str, bool, int]]:
        """``(name, tagged, position after the head)`` of a call opening at *i*:
        a head that a ``<parameter=`` or ``</function>`` follows, past white
        space, or that the text ends after with the start of one of them. A
        head that other text follows, such as a head quoted in prose, and an
        opening inside a *skip* span, or a bare one inside a *bare_skip* span,
        are none."""
        text = self.text
        if self.skip and self.owner_end(i) >= 0:
            return None
        if text.startswith(_TC_OPEN, i):
            m = _TAGGED_OPENER_RE.match(text, i)
            if m is None:
                return None
            if self.strict and text[i + len(_TC_OPEN):m.start(1) - len("<function=")] != "\n":
                return None
            tagged = True
        else:
            m = _BARE_OPENER_RE.match(text, i)
            if m is None or (self.names is not None and m.group(1) not in self.names):
                return None
            if any(s <= i < e for s, e in self.bare_skip):
                return None
            tagged = False
        j = _skip_ws(text, m.end())
        if not (text.startswith((_PARAM_OPEN, _FN_CLOSE), j) or (
                len(text) - j < len(_PARAM_OPEN)
                and (_PARAM_OPEN.startswith(text[j:]) or _FN_CLOSE.startswith(text[j:])))):
            return None
        return m.group(1), tagged, m.end()

    def _item_at(self, pos: int) -> int:
        """Position of the next parameter or close after *pos*: past at most
        ``_MAX_ITEM_INDENT`` spaces and tabs under *strict*, as the grammars
        allow, past any white space otherwise."""
        if self.strict:
            end = min(len(self.text), pos + _MAX_ITEM_INDENT)
            while pos < end and self.text[pos] in " \t":
                pos += 1
            return pos
        return _skip_ws(self.text, pos)

    def _finish(self, at: int, tagged: bool) -> Optional[int]:
        """End of the call whose ``</function>`` stands at *at*. A call written
        without its wrapper also takes a ``</tool_call>`` that follows it (on the
        next line under *strict*, as the lazy grammar allows)."""
        text = self.text
        fe = at + len(_FN_CLOSE)
        if not tagged:
            if self.strict:
                return fe + 1 + len(_TC_CLOSE) if text.startswith("\n" + _TC_CLOSE, fe) else fe
            j = _skip_ws(text, fe)
            return j + len(_TC_CLOSE) if text.startswith(_TC_CLOSE, j) else fe
        if self.strict:
            return fe + 1 + len(_TC_CLOSE) if text.startswith("\n" + _TC_CLOSE, fe) else None
        j = _skip_ws(text, fe)
        return j + len(_TC_CLOSE) if text.startswith(_TC_CLOSE, j) else None

    def _json_typed(self, name: str, key: str) -> bool:
        """Whether the schema of tool *name* gives parameter *key* only types
        other than string, so its value is JSON."""
        root = self.schemas.get(name)
        props, _req = _param_schemas(root)
        types = value_types(props.get(key), root)
        return bool(types) and "string" not in types

    def _value_ends(self, vs: int, typed: bool = False) -> Iterator[tuple[int, int, int]]:
        """``(value start, value end, position after the delimiter)`` for each
        ``</parameter>`` after *vs* that can end the value, nearest first. One
        newline before it, and under *strict* the white space after it, belong
        to the delimiter (under *strict* the value starts after the newline that
        follows its head). A ``</parameter>`` that the rest of a call follows
        past white space, spelt other than as the template writes it
        (``_template_end``), is the last end given: a value never runs across
        one (``gbnf.QWEN_LOOSE_VALUE_ENDS``). For a *typed* value that opens
        with a whole JSON array or object (``_json_end``), a ``</parameter>``
        inside it is text of one of its strings and no end."""
        text = self.text
        if self.strict and not text.startswith("\n", vs):
            return
        a = vs + 1 if text.startswith("\n", vs) else vs
        json_end = self._json_end(a) if typed else -1
        i = vs
        while True:
            d = text.find(_PARAM_CLOSE, i)
            if d < 0:
                return
            i = d + 1
            if d < json_end:
                continue
            e = d + len(_PARAM_CLOSE)
            b = d - 1 if text[d - 1] == "\n" and d - 1 >= a else d
            j = _past_end_space(text, e)
            yield a, b, j if self.strict else e
            if text.startswith((_PARAM_OPEN, _FN_CLOSE), j) and not _template_end(text, d, j):
                return

    def call_splits(self, start: int,
                    cont: Optional[tuple[str, bool]] = None) -> Iterator[_Split]:
        """Every valid split of the call opening at *start*, earliest value ends
        first. A value end is tried only where the call goes on after it; taking
        a later end for a value that already had one costs one retry. When a
        value that ended at a loose ``</parameter>`` (``_ended_loose``) is
        followed by a parameter the call already has, each split of the rest
        of the call from that parameter on is a split of this call too, with
        both readings (``_Split.alt``: each parameter as last written, and
        ``_Split.lost``: the values a later one writes over). With *cont*
        ``(name, tagged)``, the call starts at the parameter at *start*, with
        no head of its own, and such a repeat inside it starts a further part
        of that rest at the repeat; the split's parameters are those of every
        part, in order."""
        text = self.text
        carried: list[tuple[str, int, int]] = []
        if cont is not None:
            name, tagged = cont
            after = start
        else:
            head = self.opener_at(start)
            if head is None:
                return
            name, tagged, after = head
            if self.strict:
                if not text.startswith("\n", after):
                    return
                after += 1
        frames: list[_Frame] = []
        pos = after
        while True:
            at = self._item_at(pos)
            if text.startswith(_FN_CLOSE, at):
                end = self._finish(at, tagged)
                if end is not None:
                    yield _Split(name, start, end, tagged,
                                 (*carried, *((f.key, f.a, f.b) for f in frames)))
            else:
                m = _PARAM_HEAD_RE.match(text, at)
                if (m is not None and len(frames) < MAX_PARAMS
                        and m.group(1) not in {f.key for f in frames}):
                    frames.append(_Frame(m.group(1), self._value_ends(
                        m.end(), self._json_typed(name, m.group(1)))))
            while True:
                if not frames:
                    return
                top = frames[-1]
                nxt = next(top.ends, None)
                if nxt is None:
                    frames.pop()
                    continue
                top.a, top.b, pos = nxt
                keys = {f.key for f in frames}
                if self._continues(pos, keys):
                    if top.chosen and not self.budget.spend():
                        return
                    top.chosen = True
                    break
                repeat = self._repeat_at(pos, keys)
                if repeat < 0 or not _ended_loose(text, top.b):
                    continue
                if cont is not None:
                    carried.extend((f.key, f.a, f.b) for f in frames)
                    frames.clear()
                    pos = repeat
                    break
                before = tuple((f.key, f.a, f.b) for f in frames)
                m = _PARAM_HEAD_RE.match(text, repeat)
                key = m.group(1) if m else ""
                for rest in self.call_splits(repeat, (name, tagged)):
                    alt, lost = _last_written((*before, *rest.params))
                    yield _Split(name, start, rest.end, tagged, before,
                                 alt=alt, repeated=key, lost=lost)

    def _json_end(self, a: int) -> int:
        """Where the JSON array or object that a value starting at *a* opens
        with (past white space) ends, when it decodes whole, else -1."""
        if a in self._json_ends:
            return self._json_ends[a]
        s = _skip_ws(self.text, a)
        end = -1
        if self.text.startswith(("[", "{"), s):
            try:
                end = _JSON_DECODER.raw_decode(self.text, s)[1]
            except (ValueError, RecursionError):
                end = -1
        self._json_ends[a] = end
        return end

    def _repeat_at(self, pos: int, keys: set) -> int:
        """Where a parameter whose key is one of *keys* opens at *pos* (past the
        indent the call allows), else -1."""
        at = self._item_at(pos)
        m = _PARAM_HEAD_RE.match(self.text, at)
        return at if m is not None and m.group(1) in keys else -1

    def _continues(self, pos: int, keys: set) -> bool:
        """Whether a call goes on at *pos* with a new parameter or its close."""
        at = self._item_at(pos)
        if self.text.startswith(_FN_CLOSE, at):
            return True
        m = _PARAM_HEAD_RE.match(self.text, at)
        return m is not None and m.group(1) not in keys

    def valid_from(self, pos: int) -> bool:
        """Strict mode: whether the text from *pos* is white space, or calls
        with valid splits and white space to the end. Past ``MAX_STRICT_CHAIN``
        calls in a chain the answer is False and the budget is ``exhausted``;
        a False that rests on that limit is not kept for a later question."""
        if pos in self._valid_from:
            return self._valid_from[pos]
        j = _skip_ws(self.text, pos)
        if j >= len(self.text):
            ok = True
        elif self._depth >= MAX_STRICT_CHAIN:
            self.budget.exhausted = True
            return False
        elif self.opener_at(j) is None:
            ok = False
        else:
            self._depth += 1
            try:
                ok = any(self.valid_from(s.end) for s in self.call_splits(j))
            finally:
                self._depth -= 1
        if ok or not self.budget.exhausted:
            self._valid_from[pos] = ok
        return ok

    def readings(self, start: int) -> Iterator[_Split]:
        """The splits of the call at *start* that a full parse accepts."""
        for s in self.call_splits(start):
            if not self.strict or self.valid_from(s.end):
                yield s


_JSON_DECODER = json.JSONDecoder()


def _typed_value(value: str, schema: Any, root: Any = None) -> Any:
    """*value* converted to the type its *schema* declares (:func:`value_types`,
    with *root* for its ``$ref``). A string schema, or none, keeps the text. Integer, number and boolean values are read from the
    trimmed text, arrays and objects as JSON and then as a Python literal,
    ``null`` and ``None`` as None. A value that converts to no declared type
    stays the text."""
    types = value_types(schema, root)
    if not types or types == ["string"]:
        return value
    t = value.strip()
    for kind in types:
        if kind == "integer" and re.fullmatch(r"-?\d{1,19}", t):
            return int(t)
        if kind == "number":
            try:
                num = json.loads(t)
            except (ValueError, RecursionError):
                num = None
            if (isinstance(num, (int, float)) and not isinstance(num, bool)
                    and (isinstance(num, int) or math.isfinite(num))):
                return num
        if kind == "boolean" and t.lower() in ("true", "false"):
            return t.lower() == "true"
        if kind == "null" and t in ("null", "None"):
            return None
        if kind in ("array", "object"):
            want = list if kind == "array" else dict
            got = _structured(t)
            if isinstance(got, want):
                return got
    if "string" not in types and t in ("null", "None"):
        return None
    return value


def _structured(t: str) -> Any:
    if not t or t[0] not in "[{(":
        return None
    try:
        return json.loads(t)
    except (ValueError, RecursionError):
        pass
    if len(t) > _MAX_LITERAL_CHARS:
        return None
    try:
        got = ast.literal_eval(t)
    except (ValueError, SyntaxError, TypeError, RecursionError, MemoryError):
        return None
    return list(got) if isinstance(got, tuple) else got


def _reading(text: str, split: _Split, schemas: Optional[dict]) -> NativeReading:
    root = schemas.get(split.name) if schemas is not None else None
    props, _req = _param_schemas(root)
    params = tuple(NativeParam(k, text[a:b], a, b) for k, a, b in split.params)
    args = {p.key: _typed_value(p.value, props.get(p.key), root) for p in params}
    return NativeReading(args, params, split.end, text[split.start:split.end])


_OPENER_SCAN_RE = re.compile(r"<tool_call>|<function=")


def parse_native_calls(text: str, tool_names: Optional[set] = None,
                       schemas: Optional[dict] = None, *, strict: bool = False,
                       bare_trigger: bool = False, cut: bool = False,
                       skip: Sequence[tuple[int, int]] = (),
                       bare_skip: Sequence[tuple[int, int]] = ()) -> NativeParse:
    """Every native call in *text*, left to right.

    *tool_names* gates a call written without its ``<tool_call>`` wrapper: such a
    ``<function=NAME>`` is a call only when NAME is one of them (any name when
    None) and a parameter or ``</function>`` follows it. *schemas* maps a tool
    name to its JSON-schema ``parameters`` and types the values (see
    ``_typed_value``); without it every value is text. A value its schema
    types as JSON only (no string type) that opens with ``[`` or ``{`` is read
    by its JSON when it decodes whole: a ``</parameter>`` inside it does not
    end it. A call that writes a parameter again right after a value that
    ended at a loose ``</parameter>`` is read two ways (``NativeCall.repeated``):
    the parameters before the repeat, and, as its ``alternative``, the ones
    from the repeat to the call's end.

    A value ends at a ``</parameter>`` that the rest of the call follows: a new
    parameter or ``</function>`` (and ``</tool_call>`` for a wrapped call). One
    newline on each side of a value is part of the format and removed. A value
    never runs across a ``</parameter>`` that a ``<parameter=`` or
    ``</function>`` follows past white space, spelt other than as the template
    writes it (``gbnf.QWEN_LOOSE_VALUE_ENDS``); under *strict* the call carries
    the keys of its text values that ended at one as ``loose_ends``. A call
    whose value holds the head of another call or parameter is ``overrun``
    (:func:`overrun_at`). A call
    with no valid split is never returned and nothing after its opening is read
    as a call: it is ``unfinished`` when its closing tag (``</tool_call>``, or
    ``</function>`` without the wrapper) does not follow it, else
    ``malformed``.

    *strict* is for a reply generated under the lazy native grammar: the calls
    start at the first ``<tool_call>`` (or the first ``<function=NAME>`` when
    *bare_trigger*, the opener trigger, was armed too), text before it is free
    text, every value starts after the newline that follows its head and ends
    as the grammar ends one (``gbnf.QWEN_VALUE_RULES``: ``</parameter>``, with
    or without the newline before it, and any white space before what
    follows), and from that start only calls and white space
    may follow to the end. When no such reading exists the first call is
    ``unfinished``.

    A call whose earliest split leaves a closing tag behind it, or that a call
    in another format (a *skip* span) follows before any further native call,
    carries its next valid split that ends past that tag or past that call's
    opening as its ``alternative`` (see :class:`NativeCall`): its last value
    may hold the rest. A native call read as a call is never offered as part
    of an earlier call's value only because it follows it, so a reply of
    several clean calls runs as written. A strict reading never leaves a tag
    behind. The search backtracks at most
    ``MAX_SPLIT_RETRIES`` times; past that, ``exhausted`` is set and a call
    whose later split was not searched for is ``unchecked``.

    *cut* says the reply was stopped by the token limit: a call with no valid
    split is ``unfinished`` (never ``malformed``); a last call that text other
    than white space or an unfinished call opening follows is reported as
    unfinished instead of returned, since the reply may have been cut inside
    its value; and a last call that is returned is ``stopped``.

    *skip* holds ``(start, end)`` spans of calls written in another format: an
    opening strictly inside one is not a call opening, and a closing tag inside
    one is not left behind by a native call. Outside *strict*, a call opening
    without its ``<tool_call>`` wrapper inside a *bare_skip* span (such as a
    code block or inline code, where a quoted call stands) is not one either.

    Never raises."""
    if not text or gbnf.NATIVE_OPENER not in text:
        return NativeParse()
    parser = _Parser(text, tool_names, strict, skip, () if strict else bare_skip, schemas)
    if not strict:
        return _apply_cut(text, _parse(parser, schemas, 0), cut)
    start = _strict_start(parser, bare_trigger)
    if start is None:
        return NativeParse()
    if not parser.valid_from(start):
        head = parser.opener_at(start)
        return NativeParse(unfinished=head[0] if head else "", unfinished_at=start,
                           exhausted=parser.budget.exhausted)
    return _apply_cut(text, _parse(parser, schemas, start), cut)


def _strict_start(parser: _Parser, bare_trigger: bool) -> Optional[int]:
    """Where the lazy grammar took over: the first wrapped call opening, or the
    first call opening of either kind when *bare_trigger*."""
    pos = 0
    while True:
        m = _OPENER_SCAN_RE.search(parser.text, pos)
        if m is None:
            return None
        head = parser.opener_at(m.start())
        if head is not None and (head[1] or bare_trigger):
            return m.start()
        pos = parser.past_other_call(m.start())


_JSON_SCAN_RE = re.compile(r'[{}"\\]')


def _json_object_end(text: str, i: int) -> int:
    """End of the JSON object whose ``{`` stands at *i*: just past its closing
    ``}``, reading strings and escapes, or -1 when it is still open at the end
    of *text*."""
    depth = 0
    in_str = False
    skip_to = -1
    for m in _JSON_SCAN_RE.finditer(text, i):
        j = m.start()
        if j < skip_to:
            continue
        c = m.group()
        if c == "\\":
            skip_to = j + 2
        elif c == '"':
            in_str = not in_str
        elif in_str:
            continue
        elif c == "{":
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


_JSON_NEST_RE = re.compile(r'[\\"\[\]{}]')


def _json_open_at_end(text: str, i: int) -> bool:
    """Whether the JSON array or object that opens at *i* is still open where
    *text* ends: inside a string, or with a bracket not yet closed."""
    depth = 0
    in_str = False
    skip_to = -1
    for m in _JSON_NEST_RE.finditer(text, i):
        j = m.start()
        if j < skip_to:
            continue
        c = m.group()
        if c == "\\":
            skip_to = j + 2
        elif c == '"':
            in_str = not in_str
        elif in_str:
            continue
        elif c in "[{":
            depth += 1
        else:
            depth -= 1
            if depth <= 0:
                return False
    return True


def typed_json_open(call: NativeCall, text: str, schemas: Optional[dict]) -> bool:
    """Whether a value of *call* in either reading (read from *text*) that its
    tool's *schemas* type as JSON opens an array or object that *text* ends
    inside of: more text may make that JSON whole, and a ``</parameter>`` read
    as its end then stands inside one of its strings (the stream may not end
    the call there)."""
    root = (schemas or {}).get(call.name)
    props, _req = _param_schemas(root)
    alt = call.alternative.params if call.alternative is not None else ()
    for p in (*call.params, *alt):
        types = value_types(props.get(p.key), root)
        if not types or "string" in types:
            continue
        s = _skip_ws(text, p.start)
        if text.startswith(("[", "{"), s) and _json_open_at_end(text, s):
            return True
    return False


_OVERRUN_RE = re.compile(
    rf"<function={_IDENT}>[ \t\r\n]*(?:<parameter=|</function>)"
    rf"|<parameter={_IDENT}>\n")


def overrun_at(value: str) -> int:
    """Where *value* holds the head of a native call (``<function=NAME>`` that
    a ``<parameter=`` or ``</function>`` follows past white space) or of a
    parameter (``<parameter=NAME>`` and a newline), else -1."""
    m = _OVERRUN_RE.search(value)
    return m.start() if m else -1


def _overrun_head(call: NativeCall) -> str:
    """The ``<function=NAME>`` or ``<parameter=NAME>`` head that the
    ``overrun`` value of *call* holds."""
    value = next((p.value for p in call.params if p.key == call.overrun), "")
    at = overrun_at(value)
    return value[at:value.index(">", at) + 1] if at >= 0 else "a tag"


def _repeat_overrun(text: str, spans: Sequence[tuple[str, int, int]],
                    a_end: int) -> tuple[str, str]:
    """``(key, sentence)`` for a call read two ways by a repeated parameter:
    the first of the value *spans* it was read with that holds the head of
    another call or parameter (:func:`overrun_at`), and the sentence that tells
    the model so, which says whether a call written there runs in neither
    reading (the head stands before *a_end*, where reading A ends) or only not
    in B; else ``("", "")``."""
    for key, a, b in spans:
        at = overrun_at(text[a:b])
        if at < 0:
            continue
        pos = a + at
        head = text[pos:text.index(">", pos) + 1]
        where = ("does NOT run in either reading" if pos < a_end
                 else "does NOT run with B")
        return key, (f"\nA {key} value of this call holds {head}, the head of another "
                     "call or parameter, so a closing tag such as </parameter> may be "
                     f"missing before it: a call written there {where}. Write it again "
                     "if it is still needed.")
    return "", ""


_END_SPACE = " \t\r\n"


def _past_end_space(text: str, e: int) -> int:
    """The position past the spaces, tabs, carriage returns and newlines at *e*."""
    n = len(text)
    while e < n and text[e] in _END_SPACE:
        e += 1
    return e


def _template_end(text: str, d: int, j: int) -> bool:
    """Whether the ``</parameter>`` at *d*, with the white space after it up to
    *j*, is spelt as the template writes a value end: a newline before it, and
    after it one newline and then only spaces or tabs."""
    e = d + len(_PARAM_CLOSE)
    return (text[d - 1] == "\n" and text.startswith("\n", e)
            and all(c in " \t" for c in text[e + 1:j]))


def _ended_loose(text: str, b: int) -> bool:
    """Whether the value that ends at *b* ended at a ``</parameter>`` spelt
    other than as the template writes it (``_template_end``)."""
    d = b if text.startswith(_PARAM_CLOSE, b) else b + 1
    return not _template_end(text, d, _past_end_space(text, d + len(_PARAM_CLOSE)))


_CLOSER_RE = re.compile(r"</parameter>|</function>|</tool_call>")


def _closer_between(text: str, pos: int, end: int) -> int:
    """Position of the first closing tag of the format in ``text[pos:end]``,
    else -1: what a call read too short leaves behind."""
    m = _CLOSER_RE.search(text, pos, end)
    return m.start() if m else -1


def _parse(parser: _Parser, schemas: Optional[dict], pos: int) -> NativeParse:
    text = parser.text
    out = NativeParse()
    n = len(text)
    while pos < n:
        m = _OPENER_SCAN_RE.search(text, pos)
        if m is None:
            break
        start = m.start()
        head = parser.opener_at(start)
        if head is None:
            pos = parser.past_other_call(start)
            continue
        found = parser.readings(start)
        first = next(found, None)
        if first is None:
            closer = _TC_CLOSE if head[1] else _FN_CLOSE
            if text.find(closer, head[2]) < 0:
                out.unfinished, out.unfinished_at = head[0], start
            else:
                out.malformed.append(start)
            break
        a = _reading(text, first, schemas)
        loose = (tuple(k for k, _a, b in first.params
                       if _ended_loose(text, b) and isinstance(a.args.get(k), str))
                 if parser.strict else ())
        alt = (None if first.alt is None else _reading(
            text, _Split(first.name, first.start, first.end, first.tagged, first.alt), schemas))
        note = ""
        if first.alt is None:
            overrun = next((p.key for p in a.params if overrun_at(p.value) >= 0), "")
        else:
            overrun, note = _repeat_overrun(
                text, (*first.params, *first.alt, *first.lost), first.end)
        out.calls.append(NativeCall(first.name, a.args, a.raw, start, first.end,
                                    first.tagged, a.params, alternative=alt,
                                    overrun=overrun, loose_ends=loose,
                                    repeated=first.repeated, repeat_note=note))
        pos = first.end
    _mark_ambiguous(parser, schemas, out.calls)
    out.exhausted = parser.budget.exhausted
    return out


def _mark_ambiguous(parser: _Parser, schemas: Optional[dict], calls: list[NativeCall]) -> None:
    """Give every call that can be read as ending further on its
    ``alternative``. First, for each call followed by a closing tag its
    earliest split leaves behind (before the next call that was read, the next
    *skip* span or the end of the text), each call up to and including it
    whose first later split ends past that tag. Then each other call that a
    call in another format (a *skip* span) follows before any further native
    call: its last value can run over that call's opening, and its alternative
    is its first later split that ends past that opening. A native call that
    was read as a call is never taken into an earlier call's alternative by
    this second pass: a reply of several clean calls runs as written.
    A call whose search the retry budget cut short is ``unchecked``, and so is
    a call up to and including such a tag that has no later split and a value
    that ended at a ``</parameter>`` spelt other than as the template writes it
    (``_ended_loose``): no reading runs that value across that end, so the tag
    may be where the value was meant to end. A call inside an alternative's
    span is ``contingent_on`` the first call whose alternative covers it.
    A call read two ways by a ``repeated`` parameter is searched the same way
    once. When the first later split that ends past the tag or opening is read
    two ways by a repeated parameter, the call takes that split's second
    reading (each parameter as last written) and its ``repeated`` key; a
    ``repeated`` call that no later split reaches past the tag is
    ``unchecked``."""
    text = parser.text
    searches = 0
    widened: set[int] = set()

    def _open(call: NativeCall) -> bool:
        return not call.unchecked and (
            call.alternative is None or (bool(call.repeated) and id(call) not in widened))

    def _search(call: NativeCall, past: int) -> None:
        nonlocal searches
        searches += 1
        if searches > _MAX_ALTERNATIVE_SEARCHES or parser.budget.exhausted:
            parser.budget.exhausted = True
            call.unchecked = True
            return
        later = next((s for s in parser.readings(call.start) if s.end > past), None)
        if later is None:
            if parser.budget.exhausted:
                call.unchecked = True
            return
        if later.alt is not None:
            widened.add(id(call))
            call.repeated = later.repeated
            call.alternative = _reading(text, _Split(later.name, later.start, later.end,
                                                     later.tagged, later.alt), schemas)
            call.overrun, call.repeat_note = _repeat_overrun(
                text, (*((p.key, p.start, p.end) for p in call.params), *later.params,
                       *later.alt, *later.lost), call.end)
            return
        call.repeated = ""
        call.alternative = _reading(text, later, schemas)

    for k, call in enumerate(calls):
        nxt = calls[k + 1].start if k + 1 < len(calls) else len(text)
        bound = min(p for p in (nxt, parser.next_owned(call.end), len(text)) if p >= 0)
        tag = _closer_between(text, call.end, bound)
        if tag < 0:
            continue
        for cj in calls[:k + 1]:
            if _open(cj):
                _search(cj, tag)
            if cj.repeated and id(cj) not in widened:
                cj.unchecked = True
            if (cj.alternative is None and not cj.unchecked
                    and any(_ended_loose(text, p.end) for p in cj.params)):
                cj.unchecked = True
    for k, call in enumerate(calls):
        native_next = calls[k + 1].start if k + 1 < len(calls) else -1
        owned_next = parser.next_owned(call.end)
        if owned_next < 0 or 0 <= native_next < owned_next:
            continue
        if _open(call):
            _search(call, owned_next)
    for i, call in enumerate(calls):
        alt = call.alternative
        if alt is None:
            continue
        for later_call in calls[i + 1:]:
            if later_call.start < alt.end and later_call.contingent_on is None:
                later_call.contingent_on = i


def _apply_cut(text: str, parsed: NativeParse, cut: bool) -> NativeParse:
    if cut and parsed.malformed:
        start = parsed.malformed[0]
        head = _Parser(text, None, False).opener_at(start)
        return replace(parsed, malformed=[], unfinished=head[0] if head else "",
                       unfinished_at=start)
    if not cut or not parsed.calls:
        return parsed
    last = parsed.calls[-1]
    after = parsed.unfinished_at if parsed.unfinished_at >= 0 else len(text)
    if text[last.end:after].strip():
        return replace(parsed, calls=parsed.calls[:-1], unfinished=last.name,
                       unfinished_at=last.start)
    last.stopped = True
    return parsed


def native_attempt(text: str, tool_names: Optional[set] = None,
                   bare_skip: Sequence[tuple[int, int]] = ()) -> bool:
    """Whether *text* tries a native call: a ``<tool_call>`` followed by
    ``<function=``, or a ``<function=NAME>`` (NAME one of *tool_names* when
    given, outside the spans of *bare_skip*) followed by ``<parameter=`` or
    ``</function>``."""
    if not text or gbnf.NATIVE_OPENER not in text:
        return False
    parser = _Parser(text, tool_names, strict=False, bare_skip=bare_skip)
    for m in re.finditer(r"<tool_call>|<function=", text):
        if parser.opener_at(m.start()) is not None:
            return True
    return False


#  Ambiguous calls

def needs_choice(call: NativeCall, read_only_tools: Sequence[str] | frozenset,
                 covered: Sequence[str] = ()) -> bool:
    """Whether *call* must not run before the model picks a reading: it may be
    read another way (``open_reading``), and its tool, or one of the tools of
    *covered* (the calls that exist only under its earliest reading, see
    :func:`covered_by`), is not one of *read_only_tools*. Otherwise its earliest
    split runs with :func:`ambiguity_note` in its result."""
    if not call.open_reading:
        return False
    free = set(read_only_tools)
    return call.name not in free or any(name not in free for name in covered)


def covered_by(call: NativeCall, later: Sequence[Any]) -> list[Any]:
    """The items of *later* (calls of the reply after *call*, each with a
    ``start``) that exist only when *call* is read with its earliest split:
    those that start inside its alternative reading, and every one of them
    when the reply was stopped after *call* (``stopped``: its last value may
    run on over all of them)."""
    if call.stopped:
        return list(later)
    alt = call.alternative
    if alt is None:
        return []
    return [c for c in later if c.start < alt.end]


def _tail(value: str, size: int = 400) -> str:
    return value if len(value) <= size else "..." + value[-size:]


def _params_shown(params: Sequence[NativeParam]) -> str:
    return "\n".join(f"{p.key} ({len(p.value):,} characters): {_tail(p.value)}"
                     for p in params)


def _values_as_read(call: NativeCall) -> str:
    return _params_shown(call.params)


def _unreached(call: NativeCall) -> str:
    """For an ``unchecked`` *call* read two ways by a repeated parameter, the
    sentence that says a closing tag follows that neither reading may reach."""
    if not (call.repeated and call.unchecked):
        return ""
    return ("\nIt is followed by a closing tag such as </parameter> that neither reading "
            "may reach, so a value may have been read too short.")


def choice_message(call: NativeCall, covered: Sequence[str] = ()) -> str:
    """The message that shows the model both readings of an ambiguous *call*
    and asks for ``A``, ``B`` or the call written again. The parameter values
    that differ are shown side by side, each by its length and its end, and the
    names of *covered*, the calls B takes in, are listed. A call
    with one reading that may have been read too short (``unchecked`` or
    ``stopped``) or too long (``overrun``) is shown as read, with ``A`` or the
    call written again."""
    alt = call.alternative
    if alt is None:
        if call.stopped:
            after = ("" if not covered else
                     "\nThe call(s) written after it (" + ", ".join(covered)
                     + ") run only if you answer A.")
            return (f"[ambiguous call] Nothing ran. Your reply was stopped after your "
                    f"{call.name} call, so its last value may go on past where it was "
                    "read. As read, its values end:\n" + _values_as_read(call) + after
                    + "\nAnswer with exactly A to run it as read, or write the call "
                    "again.")
        if call.overrun and not call.unchecked:
            return (f"[ambiguous call] Nothing ran. The {call.overrun} value of your "
                    f"{call.name} call holds {_overrun_head(call)}, the head of another "
                    "call or parameter, so a closing tag such as </parameter> may be "
                    "missing before it: the value may run on over what you meant to "
                    "write after it, and a call written there does not run. As read, "
                    "its values end:\n" + _values_as_read(call)
                    + "\nAnswer with exactly A to run it as read, or write the call "
                    "again (and any call after it).")
        if not call.unchecked:
            return ""
        return (f"[ambiguous call] Nothing ran. Your {call.name} call is followed by "
                "a closing tag such as </parameter> or by another call, so a value may "
                "have been read too short. As read, its values end:\n"
                + _values_as_read(call)
                + "\nAnswer with exactly A to run it as read, or write the call again.")
    a = {p.key: p.value for p in call.params}
    b = {p.key: p.value for p in alt.params}
    if call.repeated:
        takes = ("" if not covered else "\nB also takes in the call(s) written after it ("
                 + ", ".join(covered) + "), which then do not run.")
        return (f"[ambiguous call] Nothing ran. Your {call.name} call writes the "
                f"{call.repeated} parameter again after a </parameter> not written on a "
                "line of its own, so it can be read two ways. A is the call as first "
                f"read:\n{_params_shown(call.params)}\nB is the "
                "call with each parameter as last written:\n"
                f"{_params_shown(alt.params)}{call.repeat_note}{_unreached(call)}{takes}"
                "\nAnswer with exactly A or B, or write the call (or calls) again.")
    lines = [
        f"[ambiguous call] Nothing ran. Your {call.name} call can be read two ways: "
        "a value contains the closing sequence </parameter> followed by more of a "
        "call, so it is not clear where that value ends.",
    ]
    for key in list(dict.fromkeys([*a, *b])):
        if a.get(key) == b.get(key):
            continue
        for label, values in (("A", a), ("B", b)):
            if key in values:
                lines.append(f"{label}: {key} is {len(values[key]):,} characters and "
                             f"ends with:\n{_tail(values[key])}")
            else:
                lines.append(f"{label}: no {key}")
    if covered:
        lines.append("B also takes in the call(s) written after it ("
                     + ", ".join(covered) + "), which then do not run.")
    lines.append("A reads the value up to the first closing sequence, B up to the "
                 "next one. Answer with exactly A or B, or write the call again.")
    return "\n".join(lines)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)


def read_choice(reply: str) -> Optional[str]:
    """``"A"`` or ``"B"`` when *reply*, without its reasoning block (and
    anything up to a ``</think>`` left without its opening), is that one
    letter; else None (the reply is a rewritten call, or no answer)."""
    thought, end, rest = (reply or "").rpartition("</think>")
    answer = (_THINK_BLOCK_RE.sub("", thought + end) + rest).rpartition("</think>")[2].strip()
    return answer if answer in ("A", "B") else None


def apply_choice(calls: list[NativeCall], index: int, choice: str) -> list[NativeCall]:
    """*calls* with the ambiguous call at *index* read as *choice*: ``"A"`` keeps
    its earliest split; ``"B"`` takes its alternative and drops every later
    call that starts inside the alternative's span. The chosen call carries
    no alternative and is neither ``unchecked``, ``stopped`` nor ``overrun``.
    Raises ValueError for another *choice*, a call with no such reading
    (``"B"`` needs an alternative), or a call that may not be read another
    way."""
    call = calls[index]
    readable = call.alternative is not None or (
        (call.unchecked or call.stopped or bool(call.overrun)) and choice == "A")
    if not readable or choice not in ("A", "B"):
        raise ValueError(f"no reading {choice!r} for call {index}")
    if choice == "A":
        chosen = replace(call, alternative=None, unchecked=False, stopped=False,
                         overrun="", repeated="")
        return [*calls[:index], chosen, *calls[index + 1:]]
    alt = call.alternative
    if alt is None:
        raise ValueError(f"no reading {choice!r} for call {index}")
    chosen = replace(call, args=alt.args, params=alt.params, end=alt.end,
                     raw=alt.raw, alternative=None, unchecked=False, stopped=False,
                     overrun="", loose_ends=(), repeated="")
    rest = [c for c in calls[index + 1:] if c.start >= alt.end]
    return [*calls[:index], chosen, *rest]


def ambiguity_note(call: NativeCall) -> str:
    """The line a read-only ambiguous *call*'s result carries: which value was
    read up to its first closing sequence, and how long it is."""
    alt = call.alternative
    if alt is None:
        if call.stopped:
            return (f"[note] Your reply was stopped after this {call.name} call, "
                    "so its last value may have been read too short. If so, call "
                    f"{call.name} again.")
        if call.overrun and not call.unchecked:
            return (f"[note] The {call.overrun} value of this {call.name} call holds "
                    f"{_overrun_head(call)}, the head of another call or parameter, so a "
                    "closing tag may have been missing before it and the value may have "
                    "run on too far; a call written there did NOT run. If so, call "
                    f"{call.name} again, and write that call again.")
        if not call.unchecked:
            return ""
        return (f"[note] This {call.name} call was followed by a closing tag such as "
                "</parameter> or by another call, so a value may have been read too "
                f"short. If so, call {call.name} again.")
    if call.repeated:
        return (f"[note] Your {call.name} call wrote the {call.repeated} parameter again "
                "after a </parameter> not written on a line of its own; it ran as first "
                f"read ({', '.join(p.key for p in call.params)}). "
                f"If you meant the later ones, call {call.name} again."
                + call.repeat_note + _unreached(call))
    b = {p.key: p.value for p in alt.params}
    keys = [p.key for p in call.params if b.get(p.key) != p.value]
    key = keys[0] if keys else (call.params[-1].key if call.params else "")
    value = next((p.value for p in call.params if p.key == key), "")
    return (f"[note] The {key} value of this {call.name} call contained the closing "
            f"sequence </parameter> followed by more of a call, so it was read up to "
            f"the first one ({len(value):,} characters). If that cut it short, call "
            f"{call.name} again.")


def loose_end_note(call: NativeCall) -> str:
    """The line the result of a *call* with ``loose_ends`` carries: which
    values ended at a ``</parameter>`` not written on a line of its own, else
    ""."""
    if not call.loose_ends:
        return ""
    keys = ", ".join(call.loose_ends)
    return (f"[note] In your {call.name} call, the {keys} value ended at a </parameter> "
            "not written on a line of its own, so it was read as the end of that "
            "value: a value cannot hold that text. If the value was meant to go on, "
            f"call {call.name} again.")


#  Edit groups and history

def atomic_edit_groups(calls: Sequence[Any], *, tool: str = "edit_file",
                       is_native: Callable[[Any], bool] = lambda c: True) -> list[list[int]]:
    """Index lists of the calls of one reply to apply as one all-or-none group
    each: every run of two or more native calls of *tool* (by ``.name``) that
    stand next to each other in *calls*. Any other call between them ends a
    run, so no call moves past another."""
    groups: list[list[int]] = []
    run: list[int] = []
    for i, c in enumerate(calls):
        if getattr(c, "name", None) == tool and is_native(c):
            run.append(i)
            continue
        if len(run) >= 2:
            groups.append(run)
        run = []
    if len(run) >= 2:
        groups.append(run)
    return groups


def rerender_calls(text: str, calls: Sequence[tuple[int, int, str, dict]],
                   fmt: ToolFormat) -> str:
    """*text* with each call ``(start, end, name, args)`` that *fmt* does not
    own replaced by ``fmt.render_call(name, args)``; two such calls with only
    white space between them become ``fmt.join_calls`` of both when the format
    joins them. A call already written in *fmt*, and one that *fmt* does not
    render faithfully (``fmt.renders_faithfully``), stays byte-identical. Spans
    must not overlap."""
    out: list[str] = []
    pos = 0
    last = -1       # out index of the last call rendered here, -1 when owned
    for start, end, name, args in sorted(calls, key=lambda c: c[0]):
        raw = text[start:end]
        gap = text[pos:start]
        pos = end
        if fmt.owns(raw) or not fmt.renders_faithfully(name, args):
            out += [gap, raw]
            last = -1
            continue
        new = fmt.render_call(name, args)
        joined = fmt.join_calls(out[last], new) if last >= 0 and not gap.strip() else None
        if joined is not None:
            out[last] = joined
            continue
        out += [gap, new]
        last = len(out) - 1
    out.append(text[pos:])
    return "".join(out)
