# SPDX-License-Identifier: AGPL-3.0-or-later
"""
GBNF grammar strings for constrained sampling.

These grammars are passed to ``llama_sampler_init_grammar`` so the sampler
masks any token that would violate the grammar at the current parse position.
The result is structurally valid output without post-hoc repair.

Usage example::

    from localm.inference.gbnf import JSON_OBJECT
    tokens = engine.chat_stream(messages, grammar=JSON_OBJECT)

All grammars use ``root`` as the entry rule, which is what
``llama_sampler_init_grammar`` expects.
"""

from __future__ import annotations

import re
from typing import Optional

from localm.textnorm import HARMONY_RESERVED_MARKERS, KIMI_RESERVED_MARKERS

#  JSON strings that refuse a marker's text

_STRING_CLASS_EXCLUDED = r'"\\\x7F\x00-\x1F'
_STRING_ESCAPE = r'"\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])'


def _class_char(ch: str) -> str:
    return "\\" + ch if ch in "\\]^-" else ch


def _quoted_char(ch: str) -> str:
    return '"\\""' if ch == '"' else '"\\\\"' if ch == "\\" else f'"{ch}"'


def marker_string_rules(markers, *, name: str = "string", prefix: str = "sx") -> str:
    """The rules of a JSON string (entry rule *name*, quotes included) whose
    text never contains one of *markers*, each a special-token text starting
    ``<|``: a grammar that accepts any character accepts the text of a control
    token too, so the model could end a call from inside a string. A ``<`` or
    ``<|`` that does not begin a marker, and one that ends the string, stay
    allowed. One rule per prefix of a marker, named ``<prefix>-N`` (a prefix
    is a state of the match); ``<prefix>-0`` is the state after any character
    and ``<prefix>-lt`` the state after ``<``."""
    texts = sorted({m for m in markers if isinstance(m, str)})
    for text in texts:
        if not text.startswith("<|") or len(text) < 3:
            raise ValueError(f"a marker must start with '<|': {text!r}")
    prefixes: dict[str, int] = {}
    for text in texts:
        for n in range(2, len(text)):
            prefixes.setdefault(text[:n], len(prefixes) + 1)
    esc, zero, lt = f"{prefix}-esc", f"{prefix}-0", f"{prefix}-lt"
    tail = f'"\\"" | {esc} {zero}'
    base = _STRING_CLASS_EXCLUDED + "<"
    lt_alts = [tail, f'"<" {lt}']
    if "<|" in prefixes:
        lt_alts.append(f'"|" {prefix}-{prefixes["<|"]}')
    lt_alts.append(f"[^{base}|] {zero}")
    lines = [f'{name} ::= "\\"" {zero}',
             f"{esc} ::= {_STRING_ESCAPE}",
             f'{zero} ::= {tail} | "<" {lt} | [^{base}] {zero}',
             f"{lt} ::= " + " | ".join(lt_alts)]
    for pre, index in prefixes.items():
        children = sorted({t[len(pre)] for t in texts if t.startswith(pre) and len(t) > len(pre) + 1})
        ending = sorted({t[len(pre)] for t in texts if t.startswith(pre) and len(t) == len(pre) + 1})
        alts = [tail, f'"<" {lt}']
        alts += [f"{_quoted_char(ch)} {prefix}-{prefixes[pre + ch]}" for ch in children]
        skip = "".join(_class_char(c) for c in sorted({*children, *ending}))
        alts.append(f"[^{base}{skip}] {zero}")
        lines.append(f"{prefix}-{index} ::= " + " | ".join(alts))
    return "\n".join(lines) + "\n"

def marker_unit_rules(markers, *, prefix: str = "h-u", steps: int = 1900, depth: int = 3) -> str:
    """The rules of a run of at most *steps* units of free text (entry rule
    ``<prefix>-body``) that never holds the text of one of *markers*, each a
    special-token text starting ``<|``. A unit is one character, or a ``<``
    with what follows it up to the first character that leaves every marker
    prefix, so the count of units is the count of characters except around a
    ``<``. A ``<`` or ``<|`` that does not begin a marker stays allowed, and so
    does a partial marker at the end of the run. A run of ``<`` takes at most 16,
    and a partial marker that restarts on a ``<`` takes *depth* restarts in a
    row."""
    texts = sorted({m for m in markers if isinstance(m, str)})
    prefixes: dict[str, int] = {}
    for text in texts:
        if not text.startswith("<|") or len(text) < 3:
            raise ValueError(f"a marker must start with '<|': {text!r}")
        for n in range(2, len(text)):
            prefixes.setdefault(text[:n], len(prefixes) + 1)

    def split(pre: str) -> tuple[list[str], list[str]]:
        children = sorted({t[len(pre)] for t in texts if t.startswith(pre) and len(t) > len(pre) + 1})
        ending = sorted({t[len(pre)] for t in texts if t.startswith(pre) and len(t) == len(pre) + 1})
        return children, ending

    lines = [f"{prefix}-body ::= {prefix}-unit{{0,{steps}}} {prefix}-tail",
             f'{prefix}-unit ::= [^<] | "<" {prefix}0-lt']
    for level in range(depth):
        lines.append(f'{prefix}{level}-lt ::= "<"{{0,15}} ([^<|] | "|" {prefix}{level}-{prefixes["<|"]})')
        for pre, index in prefixes.items():
            children, ending = split(pre)
            alts = [f"{_quoted_char(ch)} {prefix}{level}-{prefixes[pre + ch]}" for ch in children]
            if level + 1 < depth:
                alts.append(f'"<" {prefix}{level + 1}-lt')
            skip = "".join(_class_char(c) for c in sorted({*children, *ending}))
            alts.append(f"[^<{skip}]")
            lines.append(f"{prefix}{level}-{index} ::= " + " | ".join(alts))
    lines.append(f'{prefix}-tail ::= "<"{{0,16}} ("|" {prefix}t-{prefixes["<|"]})?')
    for pre, index in prefixes.items():
        children, _ = split(pre)
        alts = [f"{_quoted_char(ch)} {prefix}t-{prefixes[pre + ch]}" for ch in children]
        lines.append(f"{prefix}t-{index} ::= " + (f"({' | '.join(alts)})?" if alts else '""'))
    return "\n".join(lines) + "\n"


#  JSON grammars

# Any valid JSON value at the root. Nothing follows the root value in these three.
JSON_VALUE = r"""
root   ::= ws value
value  ::= object | array | string | number | "true" | "false" | "null"
object ::= "{" ws (string ws ":" ws value ws ("," ws string ws ":" ws value ws)*)? "}"
array  ::= "[" ws (value ws ("," ws value ws)*)? "]"
string ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws     ::= ([ \t\n\r])*
""".strip()

# Root must be a JSON object (dict)
JSON_OBJECT = r"""
root   ::= ws object
object ::= "{" ws (member ws ("," ws member ws)*)? "}"
member ::= string ws ":" ws value
value  ::= object | array | string | number | "true" | "false" | "null"
array  ::= "[" ws (value ws ("," ws value ws)*)? "]"
string ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws     ::= ([ \t\n\r])*
""".strip()

# Root must be a JSON array
JSON_ARRAY = r"""
root   ::= ws array
array  ::= "[" ws (value ws ("," ws value ws)*)? "]"
value  ::= object | array | string | number | "true" | "false" | "null"
object ::= "{" ws (member ws ("," ws member ws)*)? "}"
member ::= string ws ":" ws value
string ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws     ::= ([ \t\n\r])*
""".strip()


#  Tool-call grammar (coder XML format)

# Constrains the whole response to one or more <tool_call>...</tool_call> blocks
# separated by optional whitespace. Alone it forces tool-only output from the
# first token; with grammar_lazy=True and TOOL_CALL_TRIGGER, free text and
# <think> flow unconstrained until the model starts a <tool_call>, from where
# the call must be valid JSON. A <tool_call> started inside <think> also ends
# the reasoning, since the grammar then allows nothing else, </think> included
# (see think_exit_marker). The last block may end the reply right after its JSON
# object, without its closing tag; a block followed by another must be closed.
# The call object names its arguments "args" or "arguments".
TOOL_CALLS_ONLY = r"""
root       ::= opt-ws tool-block* last-block
tool-block ::= "<tool_call>" opt-ws json-obj opt-ws "</tool_call>" opt-ws
last-block ::= "<tool_call>" opt-ws json-obj opt-ws ("</tool_call>" opt-ws)?
json-obj   ::= "{" ws "\"name\"" ws ":" ws string ws "," ws args-key ws ":" ws object ws "}"
args-key   ::= "\"args\"" | "\"arguments\""
object     ::= "{" ws (member ws ("," ws member ws)*)? "}"
member     ::= string ws ":" ws value
value      ::= object | array | string | number | "true" | "false" | "null"
array      ::= "[" ws (value ws ("," ws value ws)*)? "]"
string     ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number     ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws         ::= ([ \t\n\r])*
opt-ws     ::= [ \t\n\r]? [ \t\n\r]? [ \t\n\r]?
""".strip()

# One or more closed <tool_call> blocks separated by optional whitespace; after
# the last one closes, only trailing whitespace and end of generation are
# legal. For the chat and jobs web loops, which run every call of a reply,
# used lazily with TOOL_CALL_TRIGGER.
TOOL_CALL_MULTI = r"""
root       ::= opt-ws tool-block (opt-ws tool-block)* opt-ws
tool-block ::= "<tool_call>" opt-ws json-obj opt-ws "</tool_call>"
json-obj   ::= "{" ws "\"name\"" ws ":" ws string ws "," ws "\"args\"" ws ":" ws object ws "}"
object     ::= "{" ws (member ws ("," ws member ws)*)? "}"
member     ::= string ws ":" ws value
value      ::= object | array | string | number | "true" | "false" | "null"
array      ::= "[" ws (value ws ("," ws value ws)*)? "]"
string     ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number     ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws         ::= ([ \t\n\r])*
opt-ws     ::= [ \t\n\r]? [ \t\n\r]? [ \t\n\r]?
""".strip()

# Used alone (no trigger, grammar_lazy off). Requires at least one structurally
# valid tool call, with a bounded reasoning prelude allowed in front of it. The
# opening "<think>" is required when that prelude is used; a model that does not
# open one is held to a tool call from its first token.
#
# think-char withholds only the byte sequence "</t", so reasoning text may
# contain '<' freely. A literal "</td>" inside reasoning ends the block early.
#
# The {0,1900} bound caps the prelude: past 1900 prelude characters the only
# legal continuation is "</think>". The count must stay under llama.cpp's own
# repeat-count ceiling, and moves together with MAX_GRAMMAR_REPEAT_COUNT below.
TOOL_CALLS_AFTER_THINK = r"""
root        ::= opt-think opt-ws tool-block+ opt-ws
opt-think   ::= ("<think>" think-body "</think>")?
think-body  ::= think-char{0,1900}
think-char  ::= [^<] | "<" [^/] | "</" [^t]
tool-block  ::= "<tool_call>" opt-ws json-obj opt-ws "</tool_call>" opt-ws
json-obj    ::= "{" ws "\"name\"" ws ":" ws string ws "," ws "\"args\"" ws ":" ws object ws "}"
object      ::= "{" ws (member ws ("," ws member ws)*)? "}"
member      ::= string ws ":" ws value
value       ::= object | array | string | number | "true" | "false" | "null"
array       ::= "[" ws (value ws ("," ws value ws)*)? "]"
string      ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number     ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws          ::= ([ \t\n\r])*
opt-ws      ::= [ \t\n\r]? [ \t\n\r]? [ \t\n\r]?
""".strip()

# Lazy-grammar trigger for TOOL_CALLS_ONLY, in the full-match-with-capture-group
# form llama.cpp's trigger_patterns contract expects. The grammar is fed from
# capture group 1, so the tag must stay INSIDE group 1 or enforcement never
# matches. The pattern must not begin with a lazy wildcard.
TOOL_CALL_TRIGGER = r"(<tool_call>[\s\S]*)"
# The same for Gemma 4's own call opening.
GEMMA_CALL_TRIGGER = r"(<\|tool_call>[\s\S]*)"


#  Tool-call grammars (Qwen3-Coder XML format)

def _class_text(chars) -> str:
    return "".join({"\n": "\\n", "\t": "\\t", "\r": "\\r"}.get(c, _class_char(c)) for c in chars)


def avoiding_rules(patterns, *, prefix: str) -> str:
    """The rules of a run of free text (entry rule ``<prefix>-0``) that never
    holds a match of one of *patterns*. A pattern is a sequence of
    ``(chars, negated, quantifier)`` atoms: one character of *chars* (any other
    character when *negated*), taken once (``"1"``), at most once (``"?"``) or
    any number of times (``"*"``). The run may end anywhere, and its start
    counts as following a newline. One rule per state of the search for a
    match."""
    patterns = [tuple(p) for p in patterns]
    explicit = sorted({c for p in patterns for chars, _neg, _q in p for c in chars})
    classes: list[Optional[str]] = [*explicit, None]

    def has(atom, cls) -> bool:
        chars, negated, _q = atom
        return (cls is not None and cls in chars) != negated

    def closure(states) -> frozenset:
        out = set(states)
        stack = list(states)
        while stack:
            p, i = stack.pop()
            if i < len(patterns[p]) and patterns[p][i][2] in "?*" and (p, i + 1) not in out:
                out.add((p, i + 1))
                stack.append((p, i + 1))
        return frozenset(out)

    starts = closure((p, 0) for p in range(len(patterns)))

    def step(state, cls) -> frozenset:
        moved = set(starts)
        for p, i in state:
            if i < len(patterns[p]) and has(patterns[p][i], cls):
                moved.add((p, i) if patterns[p][i][2] == "*" else (p, i + 1))
        return closure(moved)

    def matched(state) -> bool:
        return any(i == len(patterns[p]) for p, i in state)

    first = step(starts, "\n" if "\n" in explicit else None)
    index = {first: 0}
    order = [first]
    lines = []
    for k, state in enumerate(order):
        targets: dict[int, list[Optional[str]]] = {}
        for cls in classes:
            nxt = step(state, cls)
            if matched(nxt):
                continue
            if nxt not in index:
                index[nxt] = len(order)
                order.append(nxt)
            targets.setdefault(index[nxt], []).append(cls)
        alts = []
        for target, group in sorted(targets.items()):
            if None in group:
                left = [c for c in explicit if c not in group]
                cls_text = f"[^{_class_text(left)}]" if left else "."
            else:
                cls_text = f"[{_class_text(group)}]"
            alts.append(f"{cls_text} {prefix}-{target}")
        lines.append(f"{prefix}-{k} ::= ({' | '.join(alts)})?")
    return "\n".join(lines) + "\n"


def literal_free_string_rules(text: str, *, name: str = "string", prefix: str = "QJ") -> str:
    """The rules of a JSON string (entry rule *name*, quotes included) whose
    characters never spell *text*, which starts with ``<`` and holds no other
    ``<``. An escape (``\\u003c`` included) counts as another character, so
    the same text stays writable escaped. One rule per prefix of *text*."""
    if not text.startswith("<") or "<" in text[1:] or len(text) < 2:
        raise ValueError(f"the text must start with its only '<': {text!r}")
    base = _STRING_CLASS_EXCLUDED + "<"
    esc = f"{prefix}-esc"
    lines = [f'{name} ::= "\\"" {prefix}-0', f"{esc} ::= {_STRING_ESCAPE}"]
    for i in range(len(text)):
        nxt = text[i]
        alts = ['"\\""', f"{esc} {prefix}-0", f'"<" {prefix}-1']
        if i > 0 and i + 1 < len(text):
            alts.append(f"{_quoted_char(nxt)} {prefix}-{i + 1}")
        skip = "" if i == 0 else _class_char(nxt)
        alts.append(f"[^{base}{skip}] {prefix}-0")
        lines.append(f"{prefix}-{i} ::= " + " | ".join(alts))
    return "\n".join(lines) + "\n"


def _literal_atoms(text: str) -> list[tuple[str, bool, str]]:
    return [(c, False, "1") for c in text]


# The value ends a qwen3_coder_xml value never holds: a "</parameter>" that the
# rest of a call follows past white space (a further <parameter= or the
# </function> close), unless it is spelt as the template writes it: a newline
# before it, and after it one newline and then only spaces or tabs. That
# spelling may stand in a value; llama.cpp keeps both readings of it.
_WS_ANY = (" \t\r\n", False, "*")
_WS_LINE = (" \t\r", False, "*")
QWEN_LOOSE_VALUE_ENDS = tuple(
    head + _literal_atoms("</parameter>") + tail + _literal_atoms(nxt)
    for head, tail in (
        ([("\n", True, "1")], [_WS_ANY]),
        ([], [_WS_LINE]),
        ([], [(" \t\r", False, "1"), _WS_LINE, ("\n", False, "1"), _WS_ANY]),
        ([], [("\n", False, "1"), (" \t", False, "*"), ("\r\n", False, "1"), _WS_ANY]))
    for nxt in ("<parameter=", "</function>"))

# The rules of a parameter value (entry rule QV-0) and of its end (QV-END), with
# upper-case names; the rules a schema compiles to have lower-case names.
QWEN_VALUE_RULES = (avoiding_rules(QWEN_LOOSE_VALUE_ENDS, prefix="QV")
                    + 'QV-END ::= "\\n"? "</parameter>" [ \\t\\r\\n]*\n')

# A parameter value is any text without a loose value end (see
# QWEN_LOOSE_VALUE_ENDS). The value ends at "</parameter>" only where the next
# text continues the call (a further <parameter= or the </function> close). The
# root also takes a call written without its <tool_call> wrapper, for the opener
# trigger of native_opener_trigger, and the </tool_call> a model can write after
# such a call.
TOOL_CALLS_QWEN_XML = r"""
root       ::= opt-ws (tool-block+ | bare-call+) opt-ws
tool-block ::= "<tool_call>\n" fn-call "\n</tool_call>" opt-ws
bare-call  ::= fn-call ("\n</tool_call>")? opt-ws
fn-call    ::= "<function=" ident ">\n" param* item-ws "</function>"
param      ::= item-ws "<parameter=" ident ">\n" QV-0 QV-END
item-ws    ::= [ \t]{0,8}
ident      ::= [A-Za-z0-9_.-]{1,64}
opt-ws     ::= [ \t\n\r]? [ \t\n\r]? [ \t\n\r]?
""".strip() + "\n" + QWEN_VALUE_RULES.rstrip("\n")

# An optional reasoning block, bounded as in TOOL_CALLS_AFTER_THINK.
OPT_THINK_RULES = r"""opt-think ::= ("<think>" think-body "</think>")?
think-body ::= think-char{0,1900}
think-char ::= [^<] | "<" [^/] | "</" [^t]
"""

# TOOL_CALLS_QWEN_XML used alone (no trigger): an optional reasoning block, then
# at least one wrapped call of any name. The fallback of a forced native call
# when the tools' schemas give no usable grammar.
TOOL_CALLS_QWEN_XML_AFTER_THINK = (r"""
root       ::= opt-think opt-ws tool-block+ opt-ws
tool-block ::= "<tool_call>\n" fn-call "\n</tool_call>" opt-ws
fn-call    ::= "<function=" ident ">\n" param* item-ws "</function>"
param      ::= item-ws "<parameter=" ident ">\n" QV-0 QV-END
item-ws    ::= [ \t]{0,8}
ident      ::= [A-Za-z0-9_.-]{1,64}
opt-ws     ::= [ \t\n\r]? [ \t\n\r]? [ \t\n\r]?
""".strip() + "\n" + QWEN_VALUE_RULES + OPT_THINK_RULES)

# The opening of a native call written without its <tool_call> wrapper.
NATIVE_OPENER = "<function="
_NATIVE_OPENER_TRIGGER_HEAD = "(<function=(?:"
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def native_opener_trigger(tool_names) -> Optional[str]:
    """The lazy-grammar trigger that fires on ``<function=NAME>`` for one of
    *tool_names*, in the capture-group form TOOL_CALL_TRIGGER uses, or None when
    no name is usable (each must match ``[A-Za-z0-9_.-]{1,64}``) or the pattern
    would pass MAX_TRIGGER_PATTERN_BYTES. Names are sorted, so one tool set gives
    one pattern."""
    names = sorted({n for n in tool_names if isinstance(n, str) and _TOOL_NAME_RE.match(n)})
    if not names:
        return None
    pattern = (_NATIVE_OPENER_TRIGGER_HEAD
               + "|".join(n.replace(".", r"\.") for n in names) + r")>[\s\S]*)")
    if len(pattern) > MAX_TRIGGER_PATTERN_BYTES:
        return None
    return pattern


#  Tool-call grammars (harmony, gpt-oss)

# A harmony call is its own message: <|channel|>commentary to=functions.NAME
# <|constrain|>json<|message|>ARGS, or with the recipient in the role section,
# <|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>ARGS.
# A message addressed to a recipient on the analysis channel is held the same
# way, so it names one of the session's functions. The triggers fire only where
# a message starts: at the start of the reply, or after the <|end|> of the
# message before it. A header written inside a message (in prose, a code block
# or reasoning) fires none. The grammar starts at the channel or role marker
# (capture group 1); the arguments are one JSON object, after which only the end
# of generation (<|call|>) is allowed.
# The start of the reply is a pattern anchored at both ends, which llama.cpp
# matches against the whole text so far: an unanchored "^" also matches after a
# line break in the Windows runtime's regex, where a header quoted in a code
# block stands.
_HARMONY_HEAD_C_RE = r"(<\|channel\|>(?:commentary|analysis)[ \t]{0,4}to=[\s\S]*)"
_HARMONY_HEAD_R_RE = r"(<\|start\|>assistant[ \t]{0,4}to=[\s\S]*)"
HARMONY_CALL_TRIGGERS = (
    r"^[ \t\r\n]*" + _HARMONY_HEAD_C_RE + "$",
    r"^[ \t\r\n]*" + _HARMONY_HEAD_R_RE + "$",
    r"<\|end\|>[ \t\r\n]*<\|start\|>assistant" + _HARMONY_HEAD_C_RE,
    r"<\|end\|>[ \t\r\n]*" + _HARMONY_HEAD_R_RE,
)

# The header of a harmony call in its two forms, for one tool: HARMONY_HEAD_C or
# HARMONY_HEAD_R, then the tool's name, then HARMONY_TAIL_C or HARMONY_TAIL_R.
HARMONY_HEAD_C = r'"<|channel|>" ("commentary" | "analysis") h-sp "to=functions."'
HARMONY_HEAD_R = r'"<|start|>assistant" h-sp "to=functions."'
HARMONY_TAIL_C = r'h-sp ("<|constrain|>" h-sp)? "json" h-sp "<|message|>"'
HARMONY_TAIL_R = r'"<|channel|>commentary" h-sp ("<|constrain|>" h-sp)? "json" h-sp "<|message|>"'
HARMONY_RULES = (
    'h-sp ::= [ \\t]{0,4}\n'
    'h-analysis ::= "<|channel|>analysis<|message|>" h-u-body "<|end|><|start|>assistant"\n'
    + marker_unit_rules(HARMONY_RESERVED_MARKERS))

# The lazy harmony grammar when the tools' schemas give no usable grammar: a
# call of any name whose arguments are any JSON object.
_HARMONY_ANY_CALL = r"""
h-call-c   ::= """ + HARMONY_HEAD_C + r""" ident """ + HARMONY_TAIL_C + r""" object
h-call-r   ::= """ + HARMONY_HEAD_R + r""" ident """ + HARMONY_TAIL_R + r""" object
ident      ::= [A-Za-z0-9_.-]{1,64}
object     ::= "{" ws (member ws ("," ws member ws)*)? "}"
member     ::= string ws ":" ws value
value      ::= object | array | string | number | "true" | "false" | "null"
array      ::= "[" ws (value ws ("," ws value ws)*)? "]"
number     ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws         ::= ([ \t\n\r])*
""".strip() + "\n" + HARMONY_RULES + marker_string_rules(HARMONY_RESERVED_MARKERS)

TOOL_CALLS_HARMONY = "root ::= h-call-c | h-call-r\n" + _HARMONY_ANY_CALL

# TOOL_CALLS_HARMONY used alone (no trigger): an optional analysis message, then
# one call on the commentary channel. The fallback of a forced harmony call.
TOOL_CALLS_HARMONY_AFTER_ANALYSIS = "root ::= h-analysis? h-call-c\n" + _HARMONY_ANY_CALL

# The same grammars on a runtime that keeps the tokens named in a token rule out
# of every character rule (see ``localm.inference.grammar_route``): the five
# harmony markers a message holds are written as token rules, so no string and no
# reasoning text can hold one, and the reasoning text is plain characters. The
# first marker a trigger can fire on also takes its spelled-out text, because a
# trigger fires on text and the runtime then replays the pieces it matched.
HARMONY_TOKEN_HEAD_C = r'(<|channel|> | "<|channel|>") ("commentary" | "analysis") h-sp "to=functions."'
HARMONY_TOKEN_HEAD_R = r'(<|start|> | "<|start|>") "assistant" h-sp "to=functions."'
HARMONY_TOKEN_TAIL_C = r'h-sp (<|constrain|> h-sp)? "json" h-sp <|message|>'
HARMONY_TOKEN_TAIL_R = r'<|channel|> "commentary" h-sp (<|constrain|> h-sp)? "json" h-sp <|message|>'
HARMONY_TOKEN_RULES = r"""h-sp ::= [ \t]{0,4}
h-analysis ::= <|channel|> "analysis" <|message|> h-body <|end|> <|start|> "assistant"
h-body ::= h-char{0,1900}
h-char ::= .
"""
HARMONY_TOKEN_FINAL = r'<|channel|> "final" <|message|>'

_PLAIN_JSON_STRING = (r'string ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] '
                      r'[0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""')

_HARMONY_TOKEN_ANY_CALL = r"""
h-call-c   ::= """ + HARMONY_TOKEN_HEAD_C + r""" ident """ + HARMONY_TOKEN_TAIL_C + r""" object
h-call-r   ::= """ + HARMONY_TOKEN_HEAD_R + r""" ident """ + HARMONY_TOKEN_TAIL_R + r""" object
ident      ::= [A-Za-z0-9_.-]{1,64}
object     ::= "{" ws (member ws ("," ws member ws)*)? "}"
member     ::= string ws ":" ws value
value      ::= object | array | string | number | "true" | "false" | "null"
array      ::= "[" ws (value ws ("," ws value ws)*)? "]"
number     ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws         ::= ([ \t\n\r])*
""".strip() + "\n" + _PLAIN_JSON_STRING + "\n" + HARMONY_TOKEN_RULES

TOOL_CALLS_HARMONY_TOKENS = "root ::= h-call-c | h-call-r\n" + _HARMONY_TOKEN_ANY_CALL
TOOL_CALLS_HARMONY_AFTER_ANALYSIS_TOKENS = "root ::= h-analysis? h-call-c\n" + _HARMONY_TOKEN_ANY_CALL


#  Tool-call grammars (Llama 3.1, 3.2, 3.3)

# A Llama 3 call is the whole assistant message: one JSON object
# {"name": NAME, "parameters": {...}}, optionally after the <|python_tag|>
# token, and then the end of the turn. The triggers fire only where the message
# starts: on <|python_tag|> or on an object that opens with "name" and a tool
# name, at the start of the reply or after a reasoning block that starts it
# (every pattern is anchored at both ends, which llama.cpp matches against the
# whole text so far). An object written after prose or in a code block fires
# none. The grammar starts at the tag or the brace (capture group 1); after the
# object only white space and the end of generation are allowed. The white
# space inside the object's head is the grammar's own (ws), so the text a
# trigger hands the grammar is text the grammar takes.
LLAMA3_HEAD_WS_RE = r"(?: |\n[ \t]{0,20})?"
_LLAMA3_HEAD_RE = r'\{' + LLAMA3_HEAD_WS_RE + r'"name"'
_LLAMA3_START_RE = r"^[ \t\r\n]*"
_LLAMA3_AFTER_THINK_RE = r"^[ \t\r\n]*<think>[\s\S]*?</think>[ \t\r\n]*"
_LLAMA3_TAG_TRIGGERS = (_LLAMA3_START_RE + r"(<\|python_tag\|>[\s\S]*)$",
                        _LLAMA3_AFTER_THINK_RE + r"(<\|python_tag\|>[\s\S]*)$")


def _llama3_object_triggers(head: str) -> tuple[str, str]:
    obj = "(" + head + r"[\s\S]*)$"
    return (_LLAMA3_START_RE + obj, _LLAMA3_AFTER_THINK_RE + obj)


# Any name: the triggers of a session with no tool, whose grammar takes any name.
LLAMA3_CALL_TRIGGERS = _LLAMA3_TAG_TRIGGERS + _llama3_object_triggers(_LLAMA3_HEAD_RE)


def llama3_call_triggers(tool_names) -> tuple[str, ...]:
    """The Llama 3 triggers for a session whose lazy grammar names exactly
    *tool_names*: an object fires only once it names one of them, so a JSON
    answer whose first key is "name" stays free text. The names are split over
    as many patterns as MAX_TRIGGER_PATTERN_BYTES needs. LLAMA3_CALL_TRIGGERS
    when no name is usable (each must match ``[A-Za-z0-9_.-]{1,64}``); only the
    ``<|python_tag|>`` triggers when the names need more patterns than
    MAX_TRIGGER_PATTERNS allows, so no object is forced into a call it does
    not name."""
    names = sorted({n for n in tool_names if isinstance(n, str) and _TOOL_NAME_RE.match(n)})
    if not names:
        return LLAMA3_CALL_TRIGGERS
    head = (_LLAMA3_HEAD_RE + LLAMA3_HEAD_WS_RE + ":" + LLAMA3_HEAD_WS_RE + '"(?:')
    fixed = len(_llama3_object_triggers(head + ')"')[1])
    out: list[str] = list(_LLAMA3_TAG_TRIGGERS)
    chunk: list[str] = []
    for name in names + [""]:
        piece = name.replace(".", r"\.")
        if name and fixed + len("|".join(chunk + [piece])) <= MAX_TRIGGER_PATTERN_BYTES:
            chunk.append(piece)
            continue
        if chunk:
            out.extend(_llama3_object_triggers(head + "|".join(chunk) + ')"'))
        chunk = [piece]
    if len(out) > MAX_TRIGGER_PATTERNS:
        return _LLAMA3_TAG_TRIGGERS
    return tuple(out)


# The parts of a Llama 3 call around one tool's name and arguments.
LLAMA3_RULES = r"""l3-tag ::= "<|python_tag|>" l3-ws
l3-ws ::= [ \t\r\n]{0,3}
"""
LLAMA3_HEAD = r'"{" ws "\"name\"" ws ":" ws'
LLAMA3_ARGS = r'ws "," ws "\"parameters\"" ws ":" ws'
LLAMA3_TAIL = r'ws "}" l3-ws'

_LLAMA3_ANY_CALL = r"""
l3-call ::= """ + LLAMA3_HEAD + r""" string """ + LLAMA3_ARGS + r""" object """ + LLAMA3_TAIL + "\n" + r"""object  ::= "{" ws (member ws ("," ws member ws)*)? "}"
member  ::= string ws ":" ws value
value   ::= object | array | string | number | "true" | "false" | "null"
array   ::= "[" ws (value ws ("," ws value ws)*)? "]"
string  ::= "\"" ([^\"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\""
number  ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws      ::= | " " | "\n" [ \t]{0,20}
""".strip() + "\n" + LLAMA3_RULES

# The lazy Llama 3 grammar when the tools' schemas give no usable grammar: a
# call of any name whose parameters are any JSON object.
TOOL_CALLS_LLAMA3 = "root ::= l3-tag? l3-call\n" + _LLAMA3_ANY_CALL

# TOOL_CALLS_LLAMA3 used alone (no trigger): an optional reasoning block, then
# one call. The fallback of a forced Llama 3 call.
TOOL_CALLS_LLAMA3_AFTER_THINK = ("root ::= opt-think l3-ws l3-tag? l3-call\n"
                                 + _LLAMA3_ANY_CALL + OPT_THINK_RULES)


#  Tool-call grammars (Kimi K2, Kimi-Linear)

# Kimi calls stand in a tool-call section that ends the assistant message:
# <|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:0
# <|tool_call_argument_begin|>{...}<|tool_call_end|>...<|tool_calls_section_end|>.
# The template writes the message's text before the section, so the section
# trigger fires wherever the section begins; the call trigger takes a call
# written without its section. From the trigger on (capture group 1), every
# call names a tool and holds its arguments to that tool's schema, and after
# the section only the end of generation is allowed.
KIMI_CALL_TRIGGERS = (r"(<\|tool_calls_section_begin\|>[\s\S]*)",
                      r"(<\|tool_call_begin\|>[\s\S]*)")

# The parts of a Kimi call around one tool's name and arguments.
KIMI_HEAD = r'"<|tool_call_begin|>functions."'
KIMI_ARGS = r'":" k-idx "<|tool_call_argument_begin|>"'
KIMI_TAIL = r'"<|tool_call_end|>"'
KIMI_RULES = r"""k-section ::= "<|tool_calls_section_begin|>" k-ws k-call (k-ws k-call)* k-ws "<|tool_calls_section_end|>" k-ws
k-bare ::= k-call (k-ws k-call)* k-ws ("<|tool_calls_section_end|>" k-ws)?
k-idx ::= [0-9]{1,4}
k-ws ::= [ \t\r\n]{0,3}
"""

_KIMI_ANY_CALL = r"""
k-call ::= """ + KIMI_HEAD + r""" ident """ + KIMI_ARGS + r""" object """ + KIMI_TAIL + "\n" + r"""ident  ::= [A-Za-z0-9_.-]{1,64}
object ::= "{" ws (member ws ("," ws member ws)*)? "}"
member ::= string ws ":" ws value
value  ::= object | array | string | number | "true" | "false" | "null"
array  ::= "[" ws (value ws ("," ws value ws)*)? "]"
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws     ::= ([ \t\n\r])*
""".strip() + "\n" + KIMI_RULES + marker_string_rules(KIMI_RESERVED_MARKERS)

# The Kimi grammars on a runtime that keeps the tokens named in a token rule out
# of every character rule: the call markers are token rules, and the role markers
# are named in a rule nothing reaches, so no string can hold the text of one.
KIMI_TOKEN_HEAD = r'(<|tool_call_begin|> | "<|tool_call_begin|>") "functions."'
KIMI_TOKEN_ARGS = r'":" k-idx <|tool_call_argument_begin|>'
KIMI_TOKEN_TAIL = r'<|tool_call_end|>'
KIMI_TOKEN_RULES = r"""k-section ::= (<|tool_calls_section_begin|> | "<|tool_calls_section_begin|>") k-ws k-call (k-ws k-call)* k-ws <|tool_calls_section_end|> k-ws
k-bare ::= k-call (k-ws k-call)* k-ws (<|tool_calls_section_end|> k-ws)?
k-idx ::= [0-9]{1,4}
k-ws ::= [ \t\r\n]{0,3}
k-reserved ::= <|im_user|> | <|im_assistant|> | <|im_system|> | <|im_middle|>
"""

_KIMI_TOKEN_ANY_CALL = r"""
k-call ::= """ + KIMI_TOKEN_HEAD + r""" ident """ + KIMI_TOKEN_ARGS + r""" object """ + KIMI_TOKEN_TAIL + "\n" + r"""ident  ::= [A-Za-z0-9_.-]{1,64}
object ::= "{" ws (member ws ("," ws member ws)*)? "}"
member ::= string ws ":" ws value
value  ::= object | array | string | number | "true" | "false" | "null"
array  ::= "[" ws (value ws ("," ws value ws)*)? "]"
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws     ::= ([ \t\n\r])*
""".strip() + "\n" + _PLAIN_JSON_STRING + "\n" + KIMI_TOKEN_RULES

# The lazy Kimi grammar when the tools' schemas give no usable grammar: calls
# of any name whose arguments are any JSON object.
TOOL_CALLS_KIMI = "root ::= k-section | k-bare\n" + _KIMI_ANY_CALL

# TOOL_CALLS_KIMI used alone (no trigger): an optional reasoning block, then
# one section. The fallback of a forced Kimi call.
TOOL_CALLS_KIMI_AFTER_THINK = ("root ::= opt-think k-ws k-section\n"
                               + _KIMI_ANY_CALL + OPT_THINK_RULES)

TOOL_CALLS_KIMI_TOKENS = "root ::= k-section | k-bare\n" + _KIMI_TOKEN_ANY_CALL
TOOL_CALLS_KIMI_AFTER_THINK_TOKENS = ("root ::= opt-think k-ws k-section\n"
                                      + _KIMI_TOKEN_ANY_CALL + OPT_THINK_RULES)


_TRIGGER_TAIL = r"[\s\S]*)"


def _literal_trigger(trigger: str) -> Optional[str]:
    """The text a trigger ``(LITERAL[\\s\\S]*)`` starts with, LITERAL written
    with ``re.escape``; None for any other pattern."""
    if not (trigger.startswith("(") and trigger.endswith(_TRIGGER_TAIL)):
        return None
    body = trigger[1:-len(_TRIGGER_TAIL)]
    literal = re.sub(r"\\(.)", r"\1", body, flags=re.DOTALL)
    return literal if literal and re.escape(literal) == body else None


def think_exit_marker(grammar_lazy, grammar_triggers) -> Optional[str | tuple[str, ...]]:
    """The ``exit_marker`` for textnorm's think splitting of a request whose lazy
    grammar has *grammar_triggers*: ``"<tool_call>"`` when TOOL_CALL_TRIGGER is
    among them, else ``"<function="`` when a native_opener_trigger pattern is, else
    ``"<|tool_call>"`` when GEMMA_CALL_TRIGGER is, else None. Beside TOOL_CALL_TRIGGER, a trigger that starts at a literal
    text (a model's own call opening the json format holds,
    ``tool_formats.JsonFormat.holding``) adds that text: several markers come
    as a tuple, the first one found ends the reasoning. None also when the
    grammar is not lazy.

    llama.cpp matches the trigger anywhere in the generated text, a <think>
    block included, and from the trigger on the grammar allows only tool calls
    and the end of generation. A call started while thinking therefore ends
    the reply with the think block still open, and without the marker the
    whole call is split off as reasoning instead of reaching the content."""
    if not grammar_lazy:
        return None
    triggers = tuple(t for t in (grammar_triggers or ()) if isinstance(t, str))
    markers: list[str] = []
    if TOOL_CALL_TRIGGER in triggers:
        markers.append("<tool_call>")
    elif any(t.startswith(_NATIVE_OPENER_TRIGGER_HEAD) for t in triggers):
        markers.append(NATIVE_OPENER)
    elif GEMMA_CALL_TRIGGER in triggers:
        markers.append("<|tool_call>")
    for t in triggers if TOOL_CALL_TRIGGER in triggers else ():
        literal = None if t == TOOL_CALL_TRIGGER else _literal_trigger(t)
        if literal is not None and literal not in markers:
            markers.append(literal)
    if not markers:
        return None
    return markers[0] if len(markers) == 1 else tuple(markers)


#  Structural pre-validation

# Bounds on a grammar string, checked before any of it reaches llama.cpp's
# recursive-descent GBNF parser.
MAX_GRAMMAR_BYTES = 65536
MAX_GRAMMAR_NESTING_DEPTH = 128

# Ceiling on a {n,m} repeat count in any grammar. Must stay below llama.cpp's
# own native repeat-count ceiling. Shares its value with
# TOOL_CALLS_AFTER_THINK's think-body bound above.
MAX_GRAMMAR_REPEAT_COUNT = 1900

_REPEAT_COUNT_RE = re.compile(r"\{(\d+)(?:,(\d+))?\}")


def _repeat_count_exceeds_limit(digits: str) -> bool:
    """True when the decimal *digits* are above MAX_GRAMMAR_REPEAT_COUNT. A run
    wider than the limit is over it without being converted: int() refuses a
    string past Python's integer-conversion digit limit."""
    significant = digits.lstrip("0")
    if len(significant) > len(str(MAX_GRAMMAR_REPEAT_COUNT)):
        return True
    return bool(significant) and int(significant) > MAX_GRAMMAR_REPEAT_COUNT


def check_grammar_structure(grammar: str) -> None:
    """Reject a grammar whose size or structural complexity could drive the
    native GBNF parser into stack overflow, BEFORE any of it reaches that
    parser. Pure Python, no native call, so it is safe to run unconditionally
    on every grammar-bearing request.

    Raises :class:`InvalidGrammarError`, the same typed error the native
    validation path raises for a malformed grammar."""
    from localm.inference.backends.base import InvalidGrammarError

    if len(grammar) > MAX_GRAMMAR_BYTES:
        raise InvalidGrammarError(
            f"grammar is {len(grammar)} bytes, over the {MAX_GRAMMAR_BYTES}-byte limit")

    depth = 0
    max_depth = 0
    for ch in grammar:
        if ch in "([":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch in ")]":
            depth = max(0, depth - 1)
    if max_depth > MAX_GRAMMAR_NESTING_DEPTH:
        raise InvalidGrammarError(
            f"grammar nests {max_depth} levels deep, over the "
            f"{MAX_GRAMMAR_NESTING_DEPTH}-level limit (a common shape behind a "
            "native parser stack overflow)")

    for m in _REPEAT_COUNT_RE.finditer(grammar):
        for group in m.groups():
            if group is not None and _repeat_count_exceeds_limit(group):
                shown = m.group(0)
                if len(shown) > 24:
                    shown = shown[:21] + "..."
                raise InvalidGrammarError(
                    f"grammar repeat count {{{shown}}} exceeds the "
                    f"{MAX_GRAMMAR_REPEAT_COUNT} limit (llama.cpp's native "
                    "GBNF parser rejects repeat counts above roughly 2000 "
                    "as unreasonable; reduce this repeat count)")


#  Trigger-pattern validation

# Every caller-supplied grammar_triggers pattern is validated here before it
# reaches llama.cpp's native std::regex path. Validation is empirical: the
# candidate is run against fixed adversarial probe strings in a long-lived
# daemon subprocess (inference/_trigger_probe.py), and the caller's own timeout
# on the round trip is what detects a hang.

import queue
import threading as _threading

# Size cap on a caller-supplied trigger pattern, checked FIRST in
# _static_shape_rejection, before any other scan.
MAX_TRIGGER_PATTERN_BYTES = 4096

# Most trigger patterns one request may carry, checked before any is validated.
# Equal to tool_calling.MAX_TOOLS, so one trigger per tool always fits.
MAX_TRIGGER_PATTERNS = 64

# Wall-clock budget for validating one request's whole trigger list, checked
# before each pattern that needs a probe.
_TRIGGER_LIST_BUDGET_SECONDS = 10.0

# How many probes may run at once, and how long a caller may wait for its turn.
# Slots are spawned lazily and handed out LIFO, so a server serving one caller
# at a time keeps exactly one daemon alive.
_TRIGGER_PROBE_POOL_SIZE = 4
_TRIGGER_PROBE_SLOT_WAIT = 5.0

# How many callers may queue for a slot at once, a different bound from how long
# each one queues. A caller served from a free slot never takes a waiter permit,
# so this bounds the QUEUE and never the throughput. Must stay >=
# _TRIGGER_PROBE_POOL_SIZE. The ceiling on default-executor threads held by this
# module is _TRIGGER_PROBE_POOL_SIZE + _TRIGGER_PROBE_MAX_WAITERS.
_TRIGGER_PROBE_MAX_WAITERS = 2 * _TRIGGER_PROBE_POOL_SIZE


class _ProbeSlot:
    """One probe daemon plus the state needed to replace it.

    ``lock`` guards ``proc`` against the background pre-warm thread ONLY, and is
    held just long enough to install or claim a process - NEVER across a spawn
    or a probe round trip. Exclusive use of the daemon comes from having CHECKED
    THE SLOT OUT of _PROBE_SLOTS_FREE, not from holding the lock.
    """

    __slots__ = ("lock", "proc", "prewarm")

    def __init__(self) -> None:
        self.lock = _threading.Lock()
        self.proc = None
        self.prewarm = None


# Free slots, LIFO: the most-recently-returned (and so already-spawned) slot is
# re-handed to the next caller.
_PROBE_SLOTS_FREE: queue.LifoQueue = queue.LifoQueue()
for _ in range(_TRIGGER_PROBE_POOL_SIZE):
    _PROBE_SLOTS_FREE.put(_ProbeSlot())


class _WaiterGate:
    """How many callers are QUEUEING for a probe slot right now, and a
    non-blocking way to join them. ``waiting`` reports the current count.

    The limit is passed to try_enter rather than stored at construction, so a
    changed _TRIGGER_PROBE_MAX_WAITERS takes effect immediately.
    """

    __slots__ = ("_lock", "_waiting")

    def __init__(self) -> None:
        self._lock = _threading.Lock()
        self._waiting = 0

    @property
    def waiting(self) -> int:
        with self._lock:
            return self._waiting

    def try_enter(self, limit: int) -> bool:
        """Take a waiter permit, or return False immediately. Never blocks."""
        with self._lock:
            if self._waiting >= limit:
                return False
            self._waiting += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self._waiting -= 1


_PROBE_WAITER_GATE = _WaiterGate()

# The three outcomes of a probe. SAFE and UNSAFE describe the PATTERN;
# UNDETERMINED describes the VALIDATOR and is never cached. UNSAFE and
# UNDETERMINED both reject the request.
_PROBE_SAFE = "safe"
_PROBE_UNSAFE = "unsafe"
_PROBE_UNDETERMINED = "undetermined"

# validate_trigger_patterns's per-process cache.
_VALIDATED_TRIGGER_PATTERNS: dict[str, str | None] = {}
_MAX_CACHED_TRIGGER_PATTERNS = 1024

# Per-check timeout against an already-running daemon.
_TRIGGER_PROBE_TIMEOUT = 2.0
# Timeout for the first check after a (re)spawn, which also pays Python
# interpreter and module-import cold-start cost.
_TRIGGER_PROBE_SPAWN_TIMEOUT = 10.0


def _spawn_trigger_probe_daemon():
    """Start the long-lived trigger-pattern-probe daemon. Caller must NOT hold
    any slot lock. Line-buffered text pipes (bufsize=1), so one
    print()/readline() on either side is exactly one protocol message; see
    _trigger_probe.py for the request/response contract. stderr is discarded."""
    import subprocess

    from localm import selfcmd
    from localm._mp_spawn import interpreter_for_localm_children
    return subprocess.Popen(
        selfcmd.module_argv("localm.inference._trigger_probe",
                            python=interpreter_for_localm_children(), flags=("-u",)),
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, bufsize=1)


def _readline_with_timeout(stream, timeout: float):
    """stream.readline() with a timeout: the read runs in a daemon thread and
    this waits on it via a queue, since Windows pipes offer no select()-style
    wait. On timeout the reader thread is abandoned, not joined, so this never
    blocks past *timeout*; the thread exits once the read unblocks or the pipe
    closes. Returns None on timeout, EOF, or any read error."""
    import queue

    q: queue.Queue = queue.Queue(maxsize=1)

    def _reader():
        try:
            q.put(stream.readline())
        except Exception:
            q.put(None)

    t = _threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        line = q.get(timeout=timeout)
    except queue.Empty:
        return None
    if not line:
        return None
    return line


def _slot_kill_and_prewarm(slot: _ProbeSlot) -> None:
    """Best-effort kill of *slot*'s dead/hung daemon, then hand off to a
    BACKGROUND thread to pre-spawn its replacement, so the respawn cost usually
    lands on nobody's request instead of on whichever caller happens to check
    this slot out next.

    Caller OWNS *slot* (it checked it out of _PROBE_SLOTS_FREE) and must not
    hold slot.lock.

    The background pre-warm thread spawns OUTSIDE any lock and acquires
    slot.lock only to install its finished result. The main thread also spawns
    outside the lock and JOINS an in-flight pre-warm rather than starting a
    duplicate."""
    with slot.lock:
        proc, slot.proc = slot.proc, None
    if proc is not None:
        try:
            proc.kill()
        except Exception:
            pass

    def _prewarm_replacement() -> None:
        try:
            replacement = _spawn_trigger_probe_daemon()
        except Exception:
            return   # best-effort; the next caller spawns one synchronously
        with slot.lock:
            if slot.proc is None or slot.proc.poll() is not None:
                slot.proc = replacement
                return
        # Another thread already spawned one; kill the unused spare. Killed
        # OUTSIDE the lock: no lock is held while a process teardown runs.
        try:
            replacement.kill()
        except Exception:
            pass

    t = _threading.Thread(target=_prewarm_replacement, daemon=True,
                          name="localm-trigger-probe-prewarm")
    slot.prewarm = t
    t.start()


def _static_shape_rejection(pattern: str) -> str | None:
    """Cheap, in-process rejection of KNOWN catastrophic-backtracking shapes,
    run BEFORE the daemon probe. Returns a rejection reason string, or None if
    the pattern passes - which does NOT mean the pattern is safe, only that it
    does not match a shape this function recognizes.

    A pattern recognized here never takes a probe slot and never spawns a
    subprocess.

    A length check runs first (see MAX_TRIGGER_PATTERN_BYTES above), before
    either shape check below scans the pattern.

    Two shapes are recognized:

    1. A leading unanchored variable-length wildcard (``.*``, ``.*?``,
       ``.+``, ``.+?``, or a character-class equivalent like ``[\\s\\S]*``)
       at the START of an unanchored pattern. llama.cpp matches any pattern
       that does not begin with ``^`` and end with ``$`` using
       std::regex_search, which already tries every start position, so such a
       wildcard cannot change what matches. A pattern anchored with ``^`` is
       not touched.
    2. A group containing its own unescaped, top-level quantifier
       (``*``/``+``/``{m,n}``), itself immediately followed by another
       quantifier - e.g. ``(a+)+``, ``(a*)*``, ``(x{2,})+``. Detected with a
       linear paren-depth scan, not a full regex parser, so it can miss an
       exotic construction of the same danger and can rarely flag a benign
       pattern using literal unescaped braces. A heuristic, not a proof."""
    if len(pattern) > MAX_TRIGGER_PATTERN_BYTES:
        return (
            f"pattern is {len(pattern)} bytes, over the "
            f"{MAX_TRIGGER_PATTERN_BYTES}-byte limit for a trigger pattern")

    if re.match(r"^(?!\^)(\.\*\??|\.\+\??|\[[^\]]*\][*+]\??)", pattern):
        return ("leading unanchored wildcard (.*, .+, or a character-class "
                 "equivalent) - redundant under search() and the exact shape "
                 "of the historical #928 defect; anchor with ^ if literal "
                 "leading-wildcard semantics are genuinely needed")

    depth = 0
    in_class = False
    group_has_quantifier_at: dict[int, bool] = {}
    i, n = 0, len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            i += 1
            continue
        if ch == "[":
            in_class = True
            i += 1
            continue
        if ch == "(":
            depth += 1
            group_has_quantifier_at[depth] = False
            i += 1
            continue
        if ch == ")":
            had_quantifier = group_has_quantifier_at.pop(depth, False)
            depth -= 1
            if had_quantifier and i + 1 < n and pattern[i + 1] in "*+{":
                return (
                    f"nested quantifier at position {i} - a group containing "
                    "its own top-level */+/{n,m} immediately followed by "
                    "another quantifier is the textbook catastrophic-"
                    "backtracking shape")
            i += 1
            continue
        if ch in "*+{" and depth in group_has_quantifier_at:
            group_has_quantifier_at[depth] = True
        i += 1
    return None


def _probe_pattern_is_safe(pattern: str) -> tuple[str, str]:
    """(verdict, reason) where verdict is _PROBE_SAFE / _PROBE_UNSAFE /
    _PROBE_UNDETERMINED. Never raises.

    Admission control lives here. Checking a slot out of _PROBE_SLOTS_FREE
    grants the right to run a probe. _TRIGGER_PROBE_SLOT_WAIT bounds how long
    one caller may queue for a slot; a caller that cannot get one in that time
    is refused as _PROBE_UNDETERMINED. _TRIGGER_PROBE_MAX_WAITERS bounds how
    many may be in that queue at once; a caller arriving on a full queue is
    refused in microseconds.

    _PROBE_UNDETERMINED is NOT a verdict about the pattern and is never cached
    as one. It says the validator could not answer: the pool was saturated, the
    queue for it was full, or the daemon could not be spawned or reached. The
    request is still REJECTED, but an identical retry a second later can
    succeed."""
    # Bind the pool reference ONCE and return the slot to THAT queue, never to
    # whatever _PROBE_SLOTS_FREE names by the time this finishes.
    pool = _PROBE_SLOTS_FREE
    gate = _PROBE_WAITER_GATE
    try:
        # Fast path: a caller the pool can serve right now never becomes a
        # waiter and takes no permit.
        slot = pool.get_nowait()
    except queue.Empty:
        if not gate.try_enter(_TRIGGER_PROBE_MAX_WAITERS):
            # Refusal because the queue for the pool is full, distinct from the
            # timeout refusal below.
            return _PROBE_UNDETERMINED, (
                f"the trigger-pattern validator is busy (all "
                f"{_TRIGGER_PROBE_POOL_SIZE} probe slots in use and the "
                f"{_TRIGGER_PROBE_MAX_WAITERS}-caller queue for them is "
                "full); this pattern was not checked, so it was not accepted "
                "- retry shortly")
        try:
            slot = pool.get(timeout=_TRIGGER_PROBE_SLOT_WAIT)
        except queue.Empty:
            return _PROBE_UNDETERMINED, (
                f"the trigger-pattern validator is busy (all "
                f"{_TRIGGER_PROBE_POOL_SIZE} probe slots in use for more than "
                f"{_TRIGGER_PROBE_SLOT_WAIT:.1f}s); this pattern was not checked, "
                "so it was not accepted - retry shortly")
        finally:
            # The permit covers the WAIT and nothing else, so it is released as
            # soon as this caller stops waiting, including on the refusal path.
            gate.leave()
    try:
        return _probe_on_slot(slot, pattern)
    finally:
        # Unconditional: an unreturned slot is leaked from the pool permanently.
        pool.put(slot)


def _probe_on_slot(slot: _ProbeSlot, pattern: str) -> tuple[str, str]:
    """One probe round trip on a slot the caller OWNS. Never raises.

    No lock is held across the round trip: exclusive access to this daemon comes
    from having checked the slot out of _PROBE_SLOTS_FREE. slot.lock is taken
    only to claim or install a process, never around a spawn and never around
    _readline_with_timeout."""
    first_spawn = False

    with slot.lock:
        if slot.proc is not None and slot.proc.poll() is None:
            proc = slot.proc
        else:
            if slot.proc is not None:
                try:
                    slot.proc.kill()
                except Exception:
                    pass
                slot.proc = None
            proc = None

    if proc is None:
        # slot.prewarm is read outside slot.lock; joining a finished thread is
        # a no-op.
        prewarm = slot.prewarm
        if prewarm is not None and prewarm.is_alive():
            prewarm.join(timeout=_TRIGGER_PROBE_SPAWN_TIMEOUT)

        with slot.lock:
            if slot.proc is not None and slot.proc.poll() is None:
                proc = slot.proc
                first_spawn = True

        if proc is None:
            try:
                new_proc = _spawn_trigger_probe_daemon()
            except Exception as e:
                return (_PROBE_UNDETERMINED,
                        f"trigger-pattern probe could not be started ({e})")

            with slot.lock:
                if slot.proc is None or slot.proc.poll() is not None:
                    slot.proc = new_proc
                    proc = new_proc
                    first_spawn = True
                else:
                    try:
                        new_proc.kill()
                    except Exception:
                        pass
                    proc = slot.proc

    if proc.poll() is not None:
        return (_PROBE_UNDETERMINED,
                "trigger-pattern probe process is no longer valid")
    try:
        import json
        proc.stdin.write(json.dumps({"pattern": pattern}) + "\n")
        proc.stdin.flush()
    except Exception as e:
        _slot_kill_and_prewarm(slot)
        return (_PROBE_UNDETERMINED,
                f"trigger-pattern probe could not be reached ({e})")
    timeout = _TRIGGER_PROBE_SPAWN_TIMEOUT if first_spawn else _TRIGGER_PROBE_TIMEOUT
    line = _readline_with_timeout(proc.stdout, timeout)
    if line is None:
        # No reply within the timeout: the pattern is treated as unsafe, and the
        # daemon is killed so a fresh one serves the next caller of this slot.
        _slot_kill_and_prewarm(slot)
        return (_PROBE_UNSAFE,
                f"pattern did not pass the safety probe within {timeout:.1f}s - "
                "likely catastrophic regex backtracking")
    line = line.strip()
    if line == "OK":
        return _PROBE_SAFE, ""
    return _PROBE_UNSAFE, (line[4:] if line.startswith("BAD ") else line)


def validate_trigger_patterns(patterns: list[str]) -> None:
    """Reject a caller-supplied lazy-grammar trigger pattern list that is
    invalid or unsafe to run, BEFORE any of it reaches
    llama_sampler_init_grammar_lazy_patterns.

    Raises the same typed InvalidGrammarError as check_grammar_structure for a
    rejected pattern, and TriggerValidatorUnavailableError when the validator
    itself could not answer.

    Two layers, cheapest first: _static_shape_rejection (in-process,
    microseconds, catches KNOWN catastrophic shapes; a pattern it recognizes
    never occupies a probe slot at all), then _probe_pattern_is_safe (the daemon
    round trip) for whatever survives. Neither layer is complete: a NOVEL
    catastrophic pattern that matches no known static shape AND is not slow
    against _trigger_probe.py's adversarial corpus passes both layers and
    reaches the native sampler.

    This function BLOCKS for up to a few seconds when a pattern survives the
    static filter but is genuinely dangerous. Callers on an asyncio route MUST
    run it via loop.run_in_executor, never directly from an async handler.

    A list longer than ``MAX_TRIGGER_PATTERNS`` is rejected before any pattern
    is looked at. A list whose validation has run past
    ``_TRIGGER_LIST_BUDGET_SECONDS`` is refused with
    TriggerValidatorUnavailableError before the next uncached pattern is
    probed, so one request's total cost is that budget plus one pattern's worst
    case.

    Concurrent callers do not queue behind each other: up to
    _TRIGGER_PROBE_POOL_SIZE probes run at once, a caller that cannot get a slot
    within _TRIGGER_PROBE_SLOT_WAIT is refused outright, and no more than
    _TRIGGER_PROBE_MAX_WAITERS may be in that wait at any moment. The ordinary
    bad-pattern cost is _TRIGGER_PROBE_TIMEOUT; the per-caller worst case is
    _TRIGGER_PROBE_SLOT_WAIT plus two _TRIGGER_PROBE_SPAWN_TIMEOUTs (25.0s),
    which needs all three worst cases at once. At most
    _TRIGGER_PROBE_POOL_SIZE + _TRIGGER_PROBE_MAX_WAITERS threads of the shared
    default executor are held by this function at any moment.

    Each unique pattern's final verdict (from either layer) is cached for this
    process's lifetime, keyed on the exact pattern string. The cache is not
    itself a safety mechanism: a caller sending a fresh pattern on every request
    bypasses it, and the static filter plus the probe still run on every pattern
    this process has not already validated."""
    import time

    from localm.inference.backends.base import (
        InvalidGrammarError,
        TriggerValidatorUnavailableError,
    )

    if len(patterns) > MAX_TRIGGER_PATTERNS:
        raise InvalidGrammarError(
            f"{len(patterns)} grammar trigger patterns, over the limit of "
            f"{MAX_TRIGGER_PATTERNS}")
    deadline = time.monotonic() + _TRIGGER_LIST_BUDGET_SECONDS
    for pattern in patterns:
        if pattern in _VALIDATED_TRIGGER_PATTERNS:
            if _VALIDATED_TRIGGER_PATTERNS[pattern] is not None:
                raise InvalidGrammarError(
                    f"grammar trigger pattern rejected: {_VALIDATED_TRIGGER_PATTERNS[pattern]}")
            continue
        static_reason = _static_shape_rejection(pattern)
        if static_reason is not None:
            verdict, reason = _PROBE_UNSAFE, static_reason
        elif time.monotonic() > deadline:
            raise TriggerValidatorUnavailableError(
                f"validating the grammar trigger patterns took more than "
                f"{_TRIGGER_LIST_BUDGET_SECONDS:.0f}s; the rest were not checked, so "
                "they were not accepted")
        else:
            verdict, reason = _probe_pattern_is_safe(pattern)

        if verdict == _PROBE_UNDETERMINED:
            # Not cached. Still a rejection, and a distinct type so the route
            # answers 503 rather than 400.
            raise TriggerValidatorUnavailableError(
                f"grammar trigger pattern could not be validated: {reason}")

        # Bounded so a flood of distinct patterns cannot grow this dict without
        # limit.
        if len(_VALIDATED_TRIGGER_PATTERNS) >= _MAX_CACHED_TRIGGER_PATTERNS:
            _VALIDATED_TRIGGER_PATTERNS.clear()
        _VALIDATED_TRIGGER_PATTERNS[pattern] = None if verdict == _PROBE_SAFE else reason
        if verdict != _PROBE_SAFE:
            raise InvalidGrammarError(f"grammar trigger pattern rejected: {reason}")

