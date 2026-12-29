# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Parse tool calls from model response text.

Supported formats (in priority order):

1. XML wrapper with JSON body - primary:
   <tool_call>
   {"name": "read_file", "args": {"path": "src/main.py"}}
   </tool_call>

2. XML wrapper with name attr + JSON body:
   <tool_call name="read_file">
   {"path": "src/main.py"}
   </tool_call>

3. Gemma4 native format:
   <|tool_call>call:read_file{"path": "utils.py"}<tool_call|>
   Also handles <|"|> special quote tokens in args.

4. Fenced code block:
   ```tool_call        (also ```tool_code)
   {"name": "read_file", "args": {"path": "src/main.py"}}
   ```

5. Name-gated forms (only when the caller passes the set of real tool names,
   and only when the parsed name is one of them - so a JSON example in prose
   is never mistaken for a call):
     - a ```json fence, or a bare ``` fence, wrapping the JSON above
     - a bare top-level JSON object with no wrapper at all:
       {"name": "read_file", "args": {"path": "src/main.py"}}
   These are LENIENT (ToolCall.lenient is True), with one exception that is
   trusted like the explicit forms: when every name-gated call in the
   response is an EXACT call object (one JSON object that decodes with no
   repair and carries only a string "name" plus an object "args",
   "arguments" or "parameters") AND the whole response consists of nothing but recognised
   calls and whitespace. Prose, a heading, a wrapper tag or a thinking block
   around the call keeps it lenient.

Returns a list of (tool_name, args_dict, raw_match) tuples so the caller
can reconstruct the text with results inserted in-place.
"""

from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from localm.inference import gemma_call

_GEMMA_QUOTE = gemma_call.QUOTE


@dataclass
class ToolCall:
    name:  str
    args:  dict
    raw:   str      # the original matched text (for replacement)
    start: int      # char offset in the full response
    end:   int
    # True when this call was recovered ONLY via a name-gated fallback path (a
    # bare top-level JSON object, or a ```json / bare ``` fence) carrying no
    # marker that the model meant to call a tool, and accepted purely because
    # its shape matches a real tool name, unless the response is nothing but
    # exact call objects (see parse_tool_calls). False for every path that
    # does carry such a marker, however mangled: the canonical <tool_call> XML
    # wrapper, an explicit ```tool_call/```tool_code fence, and marker-variant
    # dialects like <|tool_call>. execution.py's confirmation gate keys on
    # this flag.
    lenient: bool = False
    # Keys the call object carried beside its args instead of inside them.
    # argnorm.normalize_args uses the ones the tool declares.
    beside: dict = field(default_factory=dict)
    # True when the call stands inside the reply's reasoning text.
    in_reasoning: bool = False
    # The native reading (tool_formats.NativeCall) of a call written in the
    # model's own <function=NAME> format, else None. Its ``alternative`` and
    # ``unchecked`` say whether the call can be read another way.
    native: Optional[Any] = None
    # True when the model is asked about this lenient call every time, never
    # answered for by an earlier [run]: a native call written without its
    # wrapper, or a call after a native call that is broken off.
    always_ask: bool = False
    # True for the call that starts the reply and names a tool that does not
    # exist (invented_opening): read as a call so it is answered as one.
    invented: bool = False
    # The error the call is answered with instead of being run ("" to run it).
    refused: str = ""
    # The path key of the kept lines of a cut write_file this call was joined to.
    kept_key: str = ""
    # True for a write_file whose text ran without the line numbers it was sent with.
    numbers_off: bool = False
    # The step the agent loop opened for this call before executing it
    # (agent.execution.open_step), else None.
    step: Optional[tuple] = None


# ---------------------------------------------------------------------------
#  Patterns
# ---------------------------------------------------------------------------

# Primary: <tool_call>...</tool_call>, matched as an OPENER paired with the next
# CLOSER rather than as one opener-body-closer regex, which keeps the scan linear
# (see _iter_xml_tool_calls).
_RE_XML_OPEN = re.compile(
    r"(?:\[TOOL_CALLS\][ \t\r\n]*)?"
    r"(?:<tool_call(?:\s+name=['\"](?P<name_attr>[^'\"]+)['\"])?>|\[tool_call\])",
    re.IGNORECASE,
)
_RE_XML_CLOSE = re.compile(r"</tool_call>|\[/tool_call\]", re.IGNORECASE)

# Mistral's native form: the [TOOL_CALLS] token followed by a JSON list of call
# objects (or one object), with no closing tag.
_RE_MISTRAL_OPEN = re.compile(r"\[TOOL_CALLS\][ \t\r\n]*")
_RE_MISTRAL_ATTEMPT = re.compile(r"\[TOOL_CALLS\]\s*(?:\[\s*)?\{")
# A closing wrapper tag with no opener of its own.
_RE_CLOSER = re.compile(r"<\|?/tool_call\|?>|<tool_call\|>|\[/tool_call\]", re.IGNORECASE)
# A closing tag alone on its line.
_RE_CLOSER_LINE = re.compile(
    r"^[ \t]*(?:<\|?/tool_call\|?>|<tool_call\|>|\[/tool_call\])[ \t]*(?:\r?\n|$)",
    re.IGNORECASE | re.MULTILINE)

# Marker-variant wrapper. Finetunes mangle the canonical <tool_call> tags in the
# wild: <|tool_call>, <|tool_call|>, closing as <tool_call|> or <|/tool_call>, an
# optional "call:NAME" prefix (sometimes the literal "call:tool_call"), and
# whitespace before the JSON. The JSON body itself is usually valid, so any
# delimiter variant is accepted and the call recovered from the body. There is no
# regex for it: the body is brace-matched instead, in _iter_marker_variant_calls.
#
# Fenced code block, matched as an OPENER paired with the next CLOSER rather than
# as one opener-body-closer regex. The optional language tag tells an explicit
# tool fence (```tool_call / ```tool_code) from an ambiguous one (```json or a
# bare ```), which is treated as a call only when its name matches a real tool
# (the tool_names gate in parse_tool_calls).
_RE_FENCE_OPEN = re.compile(r"```[ \t]*(?:(?P<lang>[A-Za-z_][\w+.-]*)[ \t]*)?\r?\n")
_RE_FENCE_CLOSE = re.compile(r"\r?\n[ \t]*```")

# Fence languages that explicitly signal a tool call (no name gate needed).
_EXPLICIT_FENCE_LANGS = frozenset({"tool_call", "tool_code", "tool"})

# The only key sets an exact call object may carry (see _exact_call_object).
_EXACT_CALL_KEY_SETS = (frozenset({"name", "args"}), frozenset({"name", "arguments"}),
                        frozenset({"name", "parameters"}))

# Keys of a call object that are not arguments of the call.
_CALL_ENVELOPE_KEYS = frozenset({"name", "args", "arguments", "parameters", "id", "type"})

# Signals that the model TRIED to call a tool even when nothing parsed. Fires a
# one-shot repair turn instead of printing the broken call as the final answer.
_RE_TOOL_MARKER = re.compile(r"<\|?/?tool_call\|?>|\[/?tool_call\]", re.IGNORECASE)
# The optional "call:NAME" prefix some finetunes put before the JSON body.
_RE_CALL_PREFIX = re.compile(r"call:(\w+)")
# The head of a Gemma 4 call, up to and including the "{" that opens its object.
_RE_GEMMA_HEAD = re.compile(r"<\|tool_call>\s*call:([A-Za-z0-9_.-]{1,64})\s*\{")
_RE_TOOL_FENCE = re.compile(r"```[ \t]*(?:tool_call|tool_code)\b", re.IGNORECASE)
_RE_NAME_KEY = re.compile(r"""["']name["']\s*:""")
_RE_ARGS_KEY = re.compile(r"""["'](?:args|arguments|parameters)["']\s*:""")


_RE_HEAD_FRAGMENT = re.compile(
    r'\{\s*"(?:n(?:a(?:m(?:e(?:"\s*(?::\s*(?:"[A-Za-z0-9_.-]{0,64})?)?)?)?)?)?)?\Z'
    r"|<function=[A-Za-z0-9_.-]{0,64}\Z"
    r"|(?:(?<=\n)|^)functions\.[A-Za-z0-9_.-]{0,64}(?::\d{0,4})?\Z")


def call_head_fragment_start(text: str) -> int:
    """Where *text* ends in the first part of a tool call's head that has not
    reached the tool's name (``{"nam``, ``{"name": "wri``, ``<function=wr``, or
    a reply that is only ``{``), else -1. Outside code, so a call shown in an
    answer is not one."""
    stripped = (text or "").rstrip()
    if stripped.lstrip() == "{":
        return stripped.index("{")
    m = _RE_HEAD_FRAGMENT.search(stripped)
    if m is None or _in_spans(_code_spans(stripped), m.start()):
        return -1
    if m.group()[1:].strip() == '"' and stripped[stripped.rfind("\n", 0, m.start()) + 1:m.start()].count('"') % 2:
        return -1       # the quote closes one that was opened before the brace
    return m.start()


def call_head_fragment(text: str) -> bool:
    """Whether *text* ends in a call head that has not reached the tool's name
    (:func:`call_head_fragment_start`)."""
    return call_head_fragment_start(text) >= 0


def looks_like_tool_attempt(text: str, tool_names: Optional[set] = None) -> bool:
    """True when *text* looks like a botched tool call - a tool-call marker or
    fence, or a JSON object carrying both a name and an args field - even
    though :func:`parse_tool_calls` recovered nothing. Lets the caller
    re-prompt for the correct format rather than show the broken call.

    When *tool_names* is supplied, ALSO recognises an XML-ish open tag naming
    one of those tools - ``<read_file``, ``<edit_file ...>`` - even with none
    of the markers above, which is the shape some finetunes emit instead of
    this project's ``<tool_call>`` wrapper, and a tool written as a function
    called with an object (``read_file({...})``). Like a native
    ``<function=NAME>`` call (``tool_formats.native_attempt``) written without
    its wrapper, neither of these is an attempt inside a code block or inline
    code (:func:`_code_spans`): there it is a call shown, as an answer that
    tells the user how to use a tool does. A false hit costs one repair
    re-prompt, which tells the model to give its plain-text final answer if it
    did not mean to call a tool."""
    if (_RE_TOOL_MARKER.search(text) or _RE_TOOL_FENCE.search(text)
            or _RE_MISTRAL_ATTEMPT.search(text)):
        return True
    from localm.inference.tool_formats import native_attempt
    if "<function=" in text and native_attempt(text, tool_names, _code_spans(text)):
        return True
    if _RE_NAME_KEY.search(text) and _RE_ARGS_KEY.search(text):
        return True
    if call_head_fragment(text):
        return True
    if tool_names:
        names = "|".join(re.escape(n) for n in tool_names)
        code: Optional[list[tuple[int, int]]] = None
        for pattern, flags in ((r"<\s*(?:" + names + r")\b", re.IGNORECASE),
                               (r"\b(?:" + names + r")\s*\(\s*[{\[]", 0)):
            for m in re.finditer(pattern, text, flags):
                if code is None:
                    code = _code_spans(text)
                if not _in_spans(code, m.start()):
                    return True
    return False


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
# The longest name a call of a tool that does not exist is read with.
_MAX_INVENTED_NAME = 128


def _reply_start(text: str) -> int:
    """Where a call may open in the reply *text*: past white space and a
    complete leading ``<think>`` block; -1 when that block is still open."""
    i = len(text) - len(text.lstrip())
    if text.startswith(_THINK_OPEN, i):
        close = text.find(_THINK_CLOSE, i)
        if close < 0:
            return -1
        rest = text[close + len(_THINK_CLOSE):]
        i = len(text) - len(rest.lstrip())
    return i


def invented_opening(text: str, tool_names: Optional[set]) -> Optional[ToolCall]:
    """The call that opens the reply *text* when it names a tool that is none of
    *tool_names*, as a ToolCall with ``invented`` set; else None.

    The opening stands where a call starts in every format (:func:`_reply_start`)
    and is written as a format writes a call: an exact call object
    (:func:`_exact_call_object`, read by ``tool_formats.read_llama3_call``, with
    or without ``<|python_tag|>`` before it and text after it), or a native
    ``<function=NAME>`` call without its wrapper. Neither form is read with a
    name that is not a tool otherwise (the name gate keeps a JSON example in
    prose from being a call), so such a reply would pass as answer text. Read as
    a call, not lenient, it gets the answer every call of an unknown tool gets,
    as a call in a marked form (a ``<tool_call>`` wrapper, a tool fence) already
    does. An object with other keys (a JSON answer such as a package.json) and
    an opening after any text are not read. None without *tool_names*."""
    if not tool_names:
        return None
    start = _reply_start(text)
    if start < 0 or start >= len(text):
        return None
    from localm.inference.gbnf import NATIVE_OPENER
    if text.startswith(NATIVE_OPENER, start):
        from localm.inference.tool_formats import parse_native_calls
        found = parse_native_calls(text, None, bare_skip=_code_spans(text))
        nc = found.calls[0] if found.calls else None
        if (nc is None or nc.start != start or nc.tagged or nc.name in tool_names
                or not 0 < len(nc.name) <= _MAX_INVENTED_NAME):
            return None
        return ToolCall(name=nc.name, args=dict(nc.args), raw=nc.raw, start=nc.start,
                        end=nc.end, invented=True)
    from localm.inference.tool_formats import read_llama3_call
    reading = read_llama3_call(text)
    if reading.start != start or reading.end < 0 or reading.broken:
        return None
    exact = _exact_call_object(text[reading.body:reading.end])
    if exact is None or exact[0] in tool_names:
        return None
    name, args = exact
    if not 0 < len(name.strip()) <= _MAX_INVENTED_NAME:
        return None
    return ToolCall(name=name, args=args, raw=text[reading.start:reading.end],
                    start=reading.start, end=reading.end, invented=True)


def _in_spans(spans: list[tuple[int, int]], i: int) -> bool:
    """Whether *i* stands in one of the sorted, non-overlapping *spans*."""
    k = bisect.bisect_right(spans, (i, float("inf"))) - 1
    return k >= 0 and spans[k][0] <= i < spans[k][1]


# A reply that ends right after the line that opens a JSON or tool-call block.
_RE_DANGLING_FENCE = re.compile(r"```[ \t]*(?:json|tool_call|tool_code)\s*\Z")


def ends_in_call_opener(text: str) -> bool:
    """True when *text* ends right after the line that opens a JSON or
    tool-call block: what it was about to write is not there to show."""
    return _RE_DANGLING_FENCE.search(text) is not None


def names_a_tool_as_command(text: str, tool_names: set) -> bool:
    """True when *text* holds a fenced block that starts with one of *tool_names*
    as a command or a function call (``run_tests`` alone, ``edit_file(path=...)``,
    ``write_file -args ...``), or ends where a JSON or tool-call block opens.

    Comment lines at the start of a block are skipped. Only names with an
    underscore count: ``grep`` and ``tree`` are commands of their own. Weaker
    than :func:`looks_like_tool_attempt`: such a block can be part of an answer."""
    if ends_in_call_opener(text):
        return True
    names = "|".join(re.escape(n) for n in sorted(tool_names) if "_" in n)
    if not names:
        return False
    head = re.compile(r"(?:" + names + r")[ \t]*(?:\(|\{|-|\w+=|$)")
    for _start, _end, _lang, body in _iter_fenced_blocks(text):
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "//")):
                continue
            if head.match(line):
                return True
            break
    return False


def strip_orphan_closers(text: str) -> str:
    """*text* with every closing tool-call tag that stands alone on its line
    removed (``</tool_call>``, ``<|/tool_call>``, ``[/tool_call]``). The leftover
    of a response whose calls were consumed can hold such a tag; it is not an
    attempt at a call. A closing tag that ends other text on its line stays."""
    return _RE_CLOSER_LINE.sub("", text)


# The closing tags a call's remnant may hold (see ``call_remnant_end``).
_REMNANT_CLOSERS = ("</tool_call>", "<|/tool_call>", "</tool_call|>",
                    "<|/tool_call|>", "<tool_call|>", "[/tool_call]")
# The end of a call object written into the text right after its closing tag:
# an escaped or plain quote and closing braces, as in ``...main()\\"}}</tool_call>"}``.
_RE_REMNANT_JSON = re.compile(r"[\\\"']*[}\]][\\\"'}\],]*")


def call_remnant_end(text: str, pos: int = 0, *, final: bool = True) -> tuple[int, bool]:
    """``(end, more)``: where the remnant of a tool call that ended at *pos* in
    *text* ends. The remnant is what a model writes after a call's last
    character and is still part of the call and not of the answer: further
    closing tags (``<tool_call|></tool_call>``), one on a line of its own
    included, and the closing quote and braces of the call object glued to a
    closing tag (``</tool_call>"}``). A quote with no brace, or any other text,
    is prose and ends it. *end* is *pos* when there is none.

    With ``final=False`` (a stream that has not ended) *more* says the text
    ends in something that may still grow into a remnant, so the caller waits
    for the next piece; the one shared rule of the live feed
    (``_stream_hiding_tool_calls``), :func:`split_response` and
    :func:`strip_xml_tool_calls`."""
    i, n = pos, len(text)
    while True:
        j = i
        while j < n and text[j] in " \t\r\n":
            j += 1
        m = _RE_CLOSER.match(text, j)
        if m:
            i = m.end()
            continue
        if j == i:
            m = _RE_REMNANT_JSON.match(text, i)
            if m:
                i = m.end()
                if i == n and not final:
                    return i, True
                continue
        tail = text[j:]
        if not final and (j == n or any(c.startswith(tail) for c in _REMNANT_CLOSERS)
                          or (j == i and set(tail) <= set("\\\"'"))):
            return i, True
        return i, False


def _detriple_quoted(s: str) -> str:
    """Convert Python triple-quoted string VALUES into valid JSON strings.

    Local models frequently emit multi-line ``content`` as a Python triple-quoted
    string (``"content": \"\"\"...\"\"\"``), which is NOT valid JSON. Each
    ``\"\"\"...\"\"\"`` run is replaced with a properly escaped JSON string.
    Best-effort: a wrong guess just fails json.loads and the caller moves on.
    """
    return re.sub(r'"""(.*?)"""',
                  lambda m: json.dumps(m.group(1)), s, flags=re.DOTALL)


# A double-quoted JSON string, its escapes included; one left open runs to the end.
_RE_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*(?:"|\Z)', re.DOTALL)


def _outside_strings(s: str, pattern: re.Pattern[str], repl: str) -> str:
    """*s* with *pattern* replaced by *repl* in the text outside its
    double-quoted strings (:data:`_RE_JSON_STRING`); a string's text is never
    changed."""
    out: list[str] = []
    pos = 0
    for m in _RE_JSON_STRING.finditer(s):
        out.append(pattern.sub(repl, s[pos:m.start()]))
        out.append(m.group())
        pos = m.end()
    out.append(pattern.sub(repl, s[pos:]))
    return "".join(out)


_RE_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_RE_SINGLE_KEY = re.compile(r"'([^'\"]+)':")


def _strip_trailing_commas(s: str) -> str:
    """Remove trailing commas before } or ] (common LLM JSON mistake), outside
    every string."""
    return _outside_strings(s, _RE_TRAILING_COMMA, r"\1")


def _quote_single_keys(s: str) -> str:
    """Write single-quoted keys (``'path':``) double-quoted, outside every
    string."""
    return _outside_strings(s, _RE_SINGLE_KEY, r'"\1":')


# A backslash escape: a \uXXXX escape or a backslash and the character after it.
_RE_BACKSLASH_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{4}|.)", re.DOTALL)
# The escapes whose JSON meaning differs from the two characters written.
_MEANINGFUL_ESCAPES = frozenset("\\/bfnrtu")


def _fix_unescaped_backslashes(s: str) -> Optional[str]:
    """*s* with every backslash that starts no valid JSON escape doubled, so it
    reads as a literal backslash (a Windows path the model did not escape).
    None when *s* also holds an escape whose meaning is not the text written
    (``\\n``, ``\\b``, ``\\\\``, ``\\u0041``...): once one backslash is raw, the
    others may be raw too, so the text has two readings. ``\\"`` is read as a
    quote in either case. *s* as it is when it needs no repair."""
    bad = False
    meaningful = False
    for m in _RE_BACKSLASH_ESCAPE.finditer(s):
        if _valid_escape(m.group()):
            meaningful = meaningful or m.group()[1] != '"'
        else:
            bad = True
    if not bad:
        return s
    if meaningful:
        return None
    return _RE_BACKSLASH_ESCAPE.sub(
        lambda m: m.group() if _valid_escape(m.group()) else "\\" + m.group(), s)


def _valid_escape(escape: str) -> bool:
    """Whether *escape*, a match of ``_RE_BACKSLASH_ESCAPE``, is a JSON escape."""
    ch = escape[1]
    return ch == '"' or (ch in _MEANINGFUL_ESCAPES and (ch != "u" or len(escape) == 6))


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict:
    """``object_pairs_hook`` that refuses an object writing a key twice: which
    value was meant cannot be told."""
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r}")
        obj[key] = value
    return obj


def _loads(s: str) -> Any:
    """``json.loads`` with control characters allowed inside strings and a
    duplicate key refused (:func:`_no_duplicate_keys`)."""
    return json.loads(s, strict=False, object_pairs_hook=_no_duplicate_keys)


def _lenient_json(body: str) -> Optional[dict]:
    """
    JSON parse tolerating the mangles local finetunes actually produce:

    - literal newlines/tabs inside string values (strict=False) - models
      write multi-line file content without escaping it
    - a doubled outer brace:  call:write_file{{"path": "x"}}
    - single-quoted keys:  {'path': "x"}
    - Python triple-quoted string VALUES:  {"content": \"\"\"...\"\"\"}
    - trailing commas before } or ]
    - unescaped backslashes in Windows file paths, when no other escape
      makes the text read two ways (:func:`_fix_unescaped_backslashes`)

    No repair changes the text inside a string but the backslash one. An
    object that writes a key twice is refused (None), whatever the repair.
    """
    candidates = [body]
    if body.startswith("{{") and body.endswith("}}"):
        candidates.append(body[1:-1])
    # Each transform is a recovery layer; the last applies all of them, so a body
    # with several mangles at once still parses.
    transforms = (
        lambda s: s,
        _quote_single_keys,
        _detriple_quoted,
        _strip_trailing_commas,
        _fix_unescaped_backslashes,
        lambda s: _fix_unescaped_backslashes(_strip_trailing_commas(_detriple_quoted(_quote_single_keys(s)))),
    )
    for cand in candidates:
        for fix in transforms:
            try:
                fixed = fix(cand)
                if fixed is None:
                    continue
                obj = _loads(fixed)
                if isinstance(obj, dict):
                    return obj
            except (ValueError, re.error, RecursionError):
                continue
    return None


def _parse_gemma_args(body: str) -> Optional[dict]:
    """
    Parse Gemma4's native tool-call argument format.

    Gemma4 may produce either standard JSON  {"key": "val"}
    or its special quote-token form  {key:<|"|>val<|"|>}.
    Both forms are handled here.
    """
    body = body.strip()
    if body.startswith("{"):
        try:
            args, end = gemma_call.read_object(body)
        except gemma_call.GemmaSyntaxError:
            pass
        else:
            if not body[end:].strip():
                return args
    body = body.replace(_GEMMA_QUOTE, '"')
    obj = _lenient_json(body)
    if obj is not None:
        return obj
    # Try bare-key form:  {key: "value", key2: 123}
    # Convert bare keys to quoted keys
    repaired = re.sub(r'(\{|,)\s*([A-Za-z_]\w*)\s*:', r'\1"\2":', body)
    return _lenient_json(repaired)


def _exact_call_object(body: str) -> Optional[tuple[str, dict]]:
    """``(name, args)`` when *body* is exactly one JSON object that decodes
    with no repair transform (plain ``json.loads``, control characters allowed
    inside strings) and whose keys are exactly ``name`` plus ``args``,
    ``arguments`` or ``parameters``, with a string name and an object of args. None for
    anything else, including every body only :func:`_lenient_json` recovers.
    See test_json_fence_needing_a_repair_is_lenient."""
    try:
        obj = _loads(body.strip())
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict) or frozenset(obj) not in _EXACT_CALL_KEY_SETS:
        return None
    name = obj["name"]
    args = next(obj[k] for k in ("args", "arguments", "parameters") if k in obj)
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return name, args


def _try_parse_body(body: str, name_attr: Optional[str]) -> Optional[tuple[str, dict]]:
    """
    Try to extract (tool_name, args) from the body text.

    Handles both:
    - Full JSON: {"name": "...", "args": {...}}
    - Args-only JSON (when name_attr is provided): {"path": "..."}

    SECOND CONSUMER, outside this module: agent/context.py's
    ``_stream_hiding_tool_calls`` (the live streaming hider shared by the CLI
    and the GUI) imports and calls this directly, so it decides whether a
    name-gated fence is a real call by the same rule ``parse_tool_calls``
    uses. A change to this function's contract (return shape, what counts as
    a match) reaches that consumer too.
    """
    body = body.strip()
    obj = _lenient_json(body)
    if obj is None:
        return None

    # Full format: {"name": "...", "args": {...}}, with "arguments" (OpenAI) and
    # "parameters" (Llama 3) accepted as aliases for "args".
    if "name" in obj:
        name = obj["name"]
        args = next((obj[k] for k in ("args", "arguments", "parameters")
                     if obj.get(k) is not None), {})
        # A non-string name is a malformed call, treated like malformed JSON. An
        # unhashable one would raise TypeError at the set/dict lookups downstream.
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        return name, args

    # Args-only format: {"path": "..."} - requires name_attr
    if name_attr:
        return name_attr, obj

    return None


def _beside_args(body: str) -> dict:
    """The keys of a full call object in *body* written beside its ``args``
    (or ``arguments`` / ``parameters``) instead of inside it; ``{}`` for any
    other body."""
    obj = _lenient_json(body.strip())
    if not isinstance(obj, dict) or "name" not in obj:
        return {}
    return {k: v for k, v in obj.items() if k not in _CALL_ENVELOPE_KEYS}


def _pair_delimited(text: str, opener_re, closer_re, min_body: int = 1):
    """Yield ``(opener_match, closer_match)`` for each opener paired with the next
    closer after it, left to right and non-overlapping - exactly the spans a
    single ``OPEN (?P<body>.+?) CLOSE`` regex would have matched, at linear cost.

    The second ``return`` is what keeps the scan linear: a closer search that
    fails from one opener can never succeed from a LATER one (a later opener ends
    further right, so it would search a suffix of the range that just came up
    empty), so the scan stops instead of re-walking the tail once per opener.

    ``pos = closer.end()`` reproduces finditer's non-overlapping advance.

    ``min_body`` is the minimum body length to accept, and callers do NOT agree on
    it: the two patterns behind parse_tool_calls need 1 (at least one character),
    the transcript splitter needs 0. With the wrong value a zero-length
    ``<tool_call></tool_call>`` is skipped, the opener pairs with a LATER closer,
    and everything between - prose and any real tool call - is swallowed into one
    unparseable body.
    """
    pos = 0
    while True:
        opener = opener_re.search(text, pos)
        if opener is None:
            return
        closer = closer_re.search(text, opener.end() + min_body)
        if closer is None:
            return
        yield opener, closer
        pos = closer.end()


def _iter_xml_tool_calls(text: str):
    """Yield ``(start, end, name_attr, body)`` for each ``<tool_call>`` block."""
    for opener, closer in _pair_delimited(text, _RE_XML_OPEN, _RE_XML_CLOSE):
        yield (opener.start(), closer.end(), opener.group("name_attr"),
               text[opener.end():closer.start()])


_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
# The white space the JSON call grammar's opt-ws allows around a block's object.
_GRAMMAR_OPT_WS = 3


def _reject_constant(name: str):
    raise ValueError(name)


_GRAMMAR_DECODER = json.JSONDecoder(parse_constant=_reject_constant,
                                    object_pairs_hook=_no_duplicate_keys)


def _skip_opt_ws(text: str, i: int) -> int:
    """*i* past at most ``_GRAMMAR_OPT_WS`` characters of white space."""
    end = min(len(text), i + _GRAMMAR_OPT_WS)
    while i < end and text[i] in " \t\n\r":
        i += 1
    return i


def _grammar_ended_block(text: str):
    """``(start, end, name, args, body)`` of the last ``<tool_call>`` block of
    *text* when the text from its first ``<tool_call>`` on is a sequence of
    blocks exactly as the JSON call grammar (``gbnf.TOOL_CALLS_ONLY``) writes
    them, and that last block ends the text without its closing tag; else None.

    Each block is ``<tool_call>``, an object of a string ``"name"`` and then an
    object ``"args"`` or ``"arguments"``, and ``</tool_call>``, with at most three
    characters of white space around the object and after the tag; only the last
    block may end after its object. A text any other way is not one the grammar
    wrote, so its unclosed block keeps the reading of loose text."""
    i = text.find(_TC_OPEN)
    if i < 0:
        return None
    n = len(text)
    while True:
        j = _skip_opt_ws(text, i + len(_TC_OPEN))
        if j >= n or text[j] != "{":
            return None
        try:
            obj, obj_end = _GRAMMAR_DECODER.raw_decode(text, j)
        except (ValueError, RecursionError):
            return None
        keys = list(obj) if isinstance(obj, dict) else []
        if keys not in (["name", "args"], ["name", "arguments"]):
            return None
        name, args = obj["name"], obj[keys[1]]
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
        k = _skip_opt_ws(text, obj_end)
        if k == n:
            return i, n, name, args, text[j:obj_end]
        if not text.startswith(_TC_CLOSE, k):
            return None
        k = _skip_opt_ws(text, k + len(_TC_CLOSE))
        if not text.startswith(_TC_OPEN, k):
            return None
        i = k


def strip_xml_tool_calls(text: str, remnants: bool = False
                         ) -> tuple[list[tuple[Optional[str], str]], str]:
    """Split *text* into its ``<tool_call>`` calls and the text around them.

    Returns ``([(name_attr, body), ...], text_without_the_blocks)``. The coder's
    session transcript and the resume recap both consume those halves.

    ``min_body=0``, so an empty ``<tool_call></tool_call>`` is a match.

    ``name_attr`` is returned rather than discarded, so a caller rendering the
    stripped transcript can still name the tool.
    """
    calls: list[tuple[Optional[str], str]] = []
    kept: list[str] = []
    pos = 0
    for opener, closer in _pair_delimited(text, _RE_XML_OPEN, _RE_XML_CLOSE,
                                          min_body=0):
        calls.append((opener.group("name_attr"),
                      text[opener.end():closer.start()].strip()))
        kept.append(text[pos:opener.start()])
        pos = call_remnant_end(text, closer.end())[0] if remnants else closer.end()
    kept.append(text[pos:])
    return calls, "".join(kept)


def _iter_fenced_blocks(text: str):
    """Yield ``(start, end, lang, body)`` for each fenced block."""
    for opener, closer in _pair_delimited(text, _RE_FENCE_OPEN, _RE_FENCE_CLOSE):
        yield (opener.start(), closer.end(), opener.group("lang"),
               text[opener.end():closer.start()])


def _object_end_from(text: str, i: int, last_close: int) -> int:
    r"""Index just past the brace-balanced ``{...}`` starting at *i*, or -1.

    Scanned LOCALLY from *i*, with string state local to this object, so an
    unmatched ``{`` or stray quote in the surrounding prose cannot void the
    braces of a later object.

    *last_close* is the index of the final ``}`` in the whole text, computed once
    by the caller. It bounds the scan, so a text containing no closing brace
    after *i* costs nothing.
    """
    if i >= len(text) or text[i] != "{" or last_close < i:
        return -1
    depth = 0
    in_str = False
    esc = False
    j = i
    while j <= last_close:
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            elif c == chr(10):
                # JSON forbids a raw newline inside a string, so this was never a
                # string: recover instead of consuming the rest of the text.
                in_str = False
        elif c == "<" and text.startswith(_GEMMA_QUOTE, j):
            # A Gemma string stands between two <|"|> tokens and holds any text.
            close = text.find(_GEMMA_QUOTE, j + len(_GEMMA_QUOTE))
            if close < 0:
                return -1
            j = close + len(_GEMMA_QUOTE)
            continue
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return -1


def _iter_top_level_json_objects(text: str, last_close: int = None):
    """Yield ``(start, end, substring)`` for each brace-balanced top-level
    ``{...}`` region. Used to recover a bare JSON tool call written with no
    wrapper at all."""
    if last_close is None:
        last_close = text.rfind("}")
    i, n = 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        end = _object_end_from(text, i, last_close)
        if end < 0:
            # Unbalanced from here, so stop.
            return
        yield i, end, text[i:end]
        i = end


# Cap on how many EXPENSIVE retries one _iter_marker_variant_calls call gets. A
# failed brace-balance scan, or a balanced body with no closing marker after it,
# is retried from the very next marker, which is the only correct recovery: a
# scan started at a LATER marker resets its own depth to 0, so it can balance at
# a position an earlier scan never reached. Once the budget is spent a failed
# scan skips past the last closing brace and an unclosed body is skipped whole,
# which is fast but lossy, and bounds the cost of many markers that never close.
_MAX_EXPENSIVE_MARKER_RESCANS = 32


def _iter_marker_variant_calls(text: str, last_close: int = None):
    r"""Yield ``(start, end, name, body)`` for the mangled ``<|tool_call>`` dialects.

    Finetunes emit ``<|tool_call>``, ``<tool_call|>``, ``<|/tool_call>`` and an
    optional ``call:NAME`` prefix. Structured as marker -> balanced body ->
    marker rather than one regex: each marker is visited once, the body scan is
    bounded by the object itself, and because the scan is brace-balanced and
    string-aware a marker INSIDE the body (a write_file whose content contains
    ``<tool_call>``) does not terminate it.

    Also the safety net for a well-formed canonical ``<tool_call>...</tool_call>``
    that pass 1's strict opener/closer PAIRING (``_iter_xml_tool_calls``) mis-reads
    because an EARLIER, unclosed ``<tool_call>`` stole its closing tag.
    ``_RE_TOOL_MARKER`` matches plain ``<tool_call>``/``</tool_call>`` too (not
    just the ``<|...|>`` finetune dialects), so this pass gets a second,
    independent try at the later call by brace-matching FROM ITS OWN MARKER.
    """
    if last_close is None:
        last_close = text.rfind("}")
    pos = 0
    expensive_retries_left = _MAX_EXPENSIVE_MARKER_RESCANS
    while True:
        opener = _RE_TOOL_MARKER.search(text, pos)
        if opener is None:
            return
        i = opener.end()
        while i < len(text) and text[i].isspace():
            i += 1
        name = None
        prefix = _RE_CALL_PREFIX.match(text, i)
        if prefix is not None:
            name = prefix.group(1)
            i = prefix.end()
            while i < len(text) and text[i].isspace():
                i += 1
        body_end = _object_end_from(text, i, last_close)
        if body_end < 0:
            if i < len(text) and text[i] == "{" and i <= last_close:
                # A real (expensive) failed scan. Retry from the very next marker
                # until the retry budget for this call runs out, then fall back to
                # the fast skip.
                if expensive_retries_left > 0:
                    expensive_retries_left -= 1
                    pos = opener.end()
                else:
                    pos = last_close + 1
            else:
                # No object could ever start here (text[i] is not a brace, or
                # there is no closing brace left to reach), so keep looking for
                # the next marker.
                pos = opener.end()
            continue
        j = body_end
        while j < len(text) and text[j].isspace():
            j += 1
        closer = _RE_TOOL_MARKER.match(text, j)
        if closer is None:
            if expensive_retries_left > 0:
                expensive_retries_left -= 1
                pos = opener.end()
            else:
                pos = body_end
            continue
        yield opener.start(), closer.end(), name, text[i:body_end]
        pos = closer.end()


# Cap on the failed list scans one _iter_mistral_calls call may make. A list that
# never closes is rescanned from the next [TOOL_CALLS]; past the budget the scan
# stops, which bounds the cost of a flood of unbalanced markers.
_MAX_MISTRAL_SCANS = 32


def _list_end_from(text: str, i: int) -> int:
    """Index just past the bracket-balanced JSON list starting at *i*, or -1."""
    depth = 0
    in_str = False
    esc = False
    for j in range(i, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def _iter_mistral_calls(text: str):
    """Yield ``(start, end, [(name, args), ...])`` for each ``[TOOL_CALLS]``
    token followed by a JSON list of call objects, or by one call object. A
    closing ``</tool_call>`` / ``[/tool_call]`` after the body is part of the
    span. A list with an element that does not parse yields nothing, so the
    caller's leftover check still sees the broken element."""
    pos = 0
    scans_left = _MAX_MISTRAL_SCANS
    last_close = text.rfind("}")
    while True:
        opener = _RE_MISTRAL_OPEN.search(text, pos)
        if opener is None:
            return
        i = opener.end()
        if i >= len(text) or text[i] not in "[{":
            pos = opener.end()
            continue
        if text[i] == "[":
            body_end = _list_end_from(text, i)
            inner_from, inner_to = i + 1, body_end - 1
        else:
            body_end = _object_end_from(text, i, last_close)
            inner_from, inner_to = i, body_end
        if body_end < 0:
            if scans_left <= 0:
                return
            scans_left -= 1
            pos = opener.end()
            continue
        items = []
        chunks = list(_iter_top_level_json_objects(text[inner_from:inner_to]))
        for _s, _e, chunk in chunks:
            parsed = _try_parse_body(chunk, None)
            if parsed is not None:
                items.append(parsed)
        if len(items) != len(chunks):
            pos = opener.end()
            continue
        end = body_end
        j = end
        while j < len(text) and text[j].isspace():
            j += 1
        closer = _RE_CLOSER.match(text, j)
        if closer is not None:
            end = closer.end()
        if items:
            yield opener.start(), end, items
        pos = max(end, opener.end())


_RE_INLINE_CODE = re.compile(r"`[^`\n]+`")


def _code_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every fenced code block of *text* and every inline
    code span outside them: where a quoted call stands."""
    fences = [(s, e) for s, e, _lang, _body in _iter_fenced_blocks(text)]
    spans = list(fences)
    for m in _RE_INLINE_CODE.finditer(text):
        if not any(s <= m.start() < e for s, e in fences):
            spans.append((m.start(), m.end()))
    return sorted(spans)


def _blank_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """*text* with each of the sorted, non-overlapping *spans* replaced by as
    many spaces. Offsets are unchanged."""
    parts: list[str] = []
    pos = 0
    for start, end in spans:
        parts.append(text[pos:start])
        parts.append(" " * (end - start))
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _native_pass(text: str, tool_names: Optional[set], schemas: Optional[dict],
                 strict: bool, bare_trigger: bool, cut: bool, outer: list[ToolCall]):
    """``(native parse, text the other passes read)`` for *text*, which holds a
    native call opening.

    *outer* is what the other passes read in *text* as it is. A call of those
    owns its span: a native opening strictly inside it is text of that call.
    The native calls found are blanked in the text returned, so no other pass
    sees inside them; so is everything from the opening of a native call that
    is unfinished or has no valid reading on, but the spans of *outer* there.
    Offsets are unchanged. Returns ``(native parse, text, broken)``: the text is
    None when there is nothing to blank (*outer* is then the answer), and
    *broken* is that opening, else -1."""
    from localm.inference.tool_formats import parse_native_calls
    owned = sorted((c.start, c.end) for c in outer if c.end > c.start)
    found = parse_native_calls(text, tool_names, schemas, strict=strict,
                               bare_trigger=bare_trigger, cut=cut, skip=owned,
                               bare_skip=_code_spans(text))
    broken = found.unfinished_at if found.unfinished_at >= 0 else (
        found.malformed[0] if found.malformed else -1)
    if not found.calls and broken < 0:
        return found, None, -1
    spans = [(nc.start, nc.end) for nc in found.calls]
    if broken < (spans[-1][1] if spans else 0):
        broken = -1
    if broken >= 0:
        start = broken
        for s, e in owned:
            if s < broken:
                continue
            if s > start:
                spans.append((start, s))
            start = max(start, e)
        if start < len(text):
            spans.append((start, len(text)))
    return found, _blank_spans(text, spans), broken


def parse_tool_calls(text: str, tool_names: Optional[set] = None, *,
                     schemas: Optional[dict] = None, strict: bool = False,
                     bare_trigger: bool = False, cut: bool = False,
                     grammar_closed: bool = False, llama3: bool = False,
                     kimi: bool = False) -> list[ToolCall]:
    """Extract all tool calls from a model response string.

    With *kimi* (the session writes calls in a Kimi tool-call section, which
    the engine writes into the reply text as ``<tool_call>`` blocks,
    ``textnorm``), the calls are read as without it, and then only the
    ``<tool_call>`` blocks that end the reply, with nothing but white space
    after and between them, run as they are: that is where the template
    writes its section. Every other call is lenient and ``always_ask``: one
    with text after it, one written without its section (a bare call object),
    one in a fence (also one left open) or another wrapper.

    With *llama3* (the session writes calls in the Llama 3 format), the call
    that starts the reply as that template writes one
    (``tool_formats.read_llama3_call``) is read first and owns its text, and
    every other call is lenient and ``always_ask``, whatever wrapper or fence it
    stands in: in that format a call is the whole message written as the
    template writes it, so a call anywhere else, or written another way, is
    what quoting one looks like. A call object that starts the reply but is
    not the template's call (other keys, text after it, a name that is not one
    of *tool_names*), or that the reply's token limit cut right after, owns its
    text too, and is read as such a call. A
    call opening at the start of the reply that is unfinished or broken (a
    special token cut into it, or an object that does not decode) runs
    nothing: from that opening on, no pass reads a call.

    With *grammar_closed* (the reply was written under the JSON call grammar,
    ``gbnf.TOOL_CALLS_ONLY``, and was not cut), a last ``<tool_call>`` block
    that ends the reply without its closing tag, as that grammar allows, is a
    call like a closed one, when the text from the first ``<tool_call>`` on is
    exactly what the grammar writes (:func:`_grammar_ended_block`).

    Calls in the model's own native format (``<tool_call>\\n<function=NAME>\\n
    <parameter=KEY>\\nvalue\\n</parameter>...``, and a bare ``<function=NAME>``
    block when NAME is one of *tool_names*) are read in every session, by
    ``tool_formats.parse_native_calls`` with *schemas*, *strict*,
    *bare_trigger* and *cut* (see there). The call whose opening comes first
    owns the text inside it: a native opening inside a call the passes below
    read in the text as it is (such as a JSON string value) is not a call, and
    the passes below never read inside a native call. From the opening of a
    native call that is unfinished or has no valid reading on (see
    :func:`unfinished_call` and :func:`looks_like_tool_attempt`), they read
    only the calls they read in the text as it is, and each of those is
    ``lenient``: it may stand inside that call's value, so the model is asked
    before it runs. A text with no native call is read exactly as by the passes
    below. A native call carries its native reading in ``ToolCall.native``. A
    native call written without its ``<tool_call>`` wrapper is ``lenient``
    and ``always_ask``, as a bare JSON call object is lenient, unless *strict*
    (the native grammar wrote it) and no code fence or backtick left open
    before it: such a call is also what quoting one in prose or a string looks
    like, so the model is asked before it runs. Outside *strict*, one in a
    code block or inline code is no call at all. The calls read after a broken
    native call are lenient and ``always_ask`` too.

    Recognised unconditionally (the wrapper itself signals intent):
      - ``<tool_call>...</tool_call>`` (with or without a ``name=`` attribute)
      - mangled ``<|tool_call>`` marker dialects from finetunes
      - ```` ```tool_call ```` / ```` ```tool_code ```` fenced blocks

    Recognised only when *tool_names* is supplied, and only when the parsed
    name is one of those tools (so a JSON example in prose is not mistaken for
    a call):
      - ```` ```json ```` (or a bare ```` ``` ````) fenced blocks
      - a bare top-level JSON object: ``{"name": "...", "args": {...}}``

    One exception to that name gate, in every session: a call of a tool that
    does not exist that opens the reply (:func:`invented_opening`) is a call,
    not lenient, with ``ToolCall.invented`` set.

    Passing *tool_names* is how the agent opts into the name-gated formats;
    callers that omit it get only the explicit wrappers. A call recovered via
    one of those two name-gated formats has ``ToolCall.lenient`` set True,
    with one exception that is trusted like the explicit wrappers: when every
    name-gated call in the response is an exact, repair-free
    ``{"name": ..., "args": {...}}`` object (see :func:`_exact_call_object`)
    and the whole response is nothing but recognised calls and whitespace.
    Prose, a heading, a wrapper tag or a thinking block anywhere in the
    response keeps every name-gated call lenient.

    A call that cannot be read one way only is no call, and nothing inside
    it is one either: an object that writes a key twice, a string whose
    backslashes may be raw or escapes (:func:`_fix_unescaped_backslashes`), a
    call found inside the body of a ``<tool_call>`` block that does not read
    that stops before the body's end, and a Gemma 4 call whose object never
    closes, has no closing marker, does not read, or is followed by a closing
    marker that closes nothing (the call's strings may run on to it): such a
    Gemma call owns its text, unless it stands inside a call read in the text.
    """
    if llama3:
        return _with_llama3_call(text, tool_names, schemas=schemas, strict=strict,
                                 bare_trigger=bare_trigger, cut=cut,
                                 grammar_closed=grammar_closed)
    if kimi:
        calls = parse_tool_calls(text, tool_names, schemas=schemas, strict=strict,
                                 bare_trigger=bare_trigger, cut=cut,
                                 grammar_closed=grammar_closed)
        calls = sorted(calls + _kimi_text_calls(text, tool_names, calls),
                       key=lambda c: c.start)
        return _kimi_section_calls(text, calls)
    from localm.inference.gbnf import NATIVE_OPENER
    invented = invented_opening(text, tool_names)
    pre = [invented] if invented is not None else []
    outer = _parse_passes(text, tool_names, pre, grammar_closed=grammar_closed)
    if NATIVE_OPENER not in text:
        return outer
    native, rest, broken = _native_pass(text, tool_names, schemas, strict, bare_trigger,
                                        cut, outer)
    if rest is None:
        return outer
    natives = list(pre)
    for nc in native.calls:
        ask = not nc.tagged and (not strict or _in_open_code(text, nc.start))
        natives.append(ToolCall(name=nc.name, args=nc.args, raw=nc.raw, start=nc.start,
                                end=nc.end, native=nc, lenient=ask, always_ask=ask))
    calls = _parse_passes(rest, tool_names, natives, grammar_closed=grammar_closed)
    if broken >= 0:
        for c in calls:
            if c.start >= broken:
                c.lenient = c.always_ask = True
    return calls


_RE_WRAPPED_CALL = re.compile(r"<tool_call>\s*\{")
# A Kimi call written as plain text, the way the tool catalogue names it:
# functions.NAME:INDEX and its arguments' object (a leading "<" taken along).
_RE_KIMI_TEXT_CALL = re.compile(
    r"(?<![\w.])<?functions\.([A-Za-z0-9_.-]{1,64}):\d{1,8}[ \t]{0,4}(?=\{)")
_MAX_KIMI_TEXT_CALLS = 8


def _kimi_text_calls(text: str, tool_names: Optional[set],
                     calls: list[ToolCall]) -> list[ToolCall]:
    """The Kimi calls *text* writes as plain text (``_RE_KIMI_TEXT_CALL``),
    outside code, reasoning and every one of *calls*, that name one of
    *tool_names* and carry a JSON object: each lenient and ``always_ask``,
    as a call written without its section."""
    if tool_names is None or "functions." not in text:
        return []
    owned = [(c.start, c.end) for c in calls]
    taken = owned + _code_spans(text) + reasoning_spans(text, owned)
    found: list[ToolCall] = []
    decoder = json.JSONDecoder(object_pairs_hook=_no_duplicate_keys)
    tries = 0
    for m in _RE_KIMI_TEXT_CALL.finditer(text):
        if m.group(1) not in tool_names or any(s <= m.start() < e for s, e in taken):
            continue
        tries += 1
        if tries > _MAX_KIMI_TEXT_CALLS:
            break
        try:
            args, end = decoder.raw_decode(text, m.end())
        except (ValueError, RecursionError):
            continue
        if text.startswith(">", end):
            end += 1
        found.append(ToolCall(name=m.group(1), args=args, raw=text[m.start():end],
                              start=m.start(), end=end, lenient=True, always_ask=True))
        taken.append((m.start(), end))
    return found


def _kimi_section_calls(text: str, calls: list[ToolCall]) -> list[ToolCall]:
    """*calls*, read in *text*, with every call that is not one of the
    ``<tool_call>`` blocks ending *text* lenient and ``always_ask``
    (:func:`parse_tool_calls` with *kimi*)."""
    section: set[int] = set()
    tail = len(text)
    prose = _blank_spans(text, sorted((c.start, c.end) for c in calls if c.end > c.start))
    for c in sorted(calls, key=lambda c: c.start, reverse=True):
        if (c.lenient or c.native is not None or c.end > tail or text[c.end:tail].strip()
                or _RE_WRAPPED_CALL.match(text, c.start) is None
                or _in_open_code(prose, c.start)):
            break
        section.add(id(c))
        tail = c.start
    for c in calls:
        if id(c) not in section and not c.invented:
            c.lenient = c.always_ask = True
    return calls


def _with_llama3_call(text: str, tool_names: Optional[set], **options) -> list[ToolCall]:
    """:func:`parse_tool_calls` with *llama3* (see there)."""
    from localm.inference.tool_formats import read_llama3_call
    reading = read_llama3_call(text)
    found: list[ToolCall] = []
    rest = text
    if reading.call and (tool_names is None or reading.name in tool_names):
        cut = bool(options.get("cut"))
        found.append(ToolCall(name=reading.name, args=dict(reading.args or {}),
                              raw=text[reading.start:reading.end],
                              start=reading.start, end=reading.end,
                              lenient=cut, always_ask=cut))
        rest = _blank_spans(text, [(reading.start, reading.end)])
    elif reading.call or reading.other:
        body = text[reading.body:reading.end]
        parsed = _try_parse_body(body, None)
        invented = invented_opening(text, tool_names)
        if invented is not None:
            found.append(invented)
        elif parsed is not None and (tool_names is None or parsed[0] in tool_names):
            found.append(ToolCall(name=parsed[0], args=parsed[1], raw=body, start=reading.body,
                                  end=reading.end, lenient=True, always_ask=True,
                                  beside=_beside_args(body)))
        rest = _blank_spans(text, [(reading.start, reading.end)])
    elif reading.start >= 0:
        rest = _blank_spans(text, [(reading.start, len(text))])
    calls = parse_tool_calls(rest, tool_names, **options) if rest.strip() else []
    for c in calls:
        if not c.invented:
            c.lenient = c.always_ask = True
    if reading.other and found:
        spans = [(c.start, c.end) for c in found + calls]
        found[0].in_reasoning = any(s <= reading.body < e
                                    for s, e in reasoning_spans(text, spans))
    return sorted(found + calls, key=lambda c: c.start)


def _in_open_code(text: str, i: int) -> bool:
    """Whether *i* stands after an opening code fence that no fence closes
    before it, or after an unmatched backtick on its own line."""
    if text.count("```", 0, i) % 2:
        return True
    line = text.rfind("\n", 0, i) + 1
    return text.count("`", line, i) % 2 == 1


# What may follow a call inside the body of a <tool_call> block that does not
# read: white space and stray closing braces or brackets.
_RE_CLOSING_ONLY = re.compile(r"[\s}\]]*")


def _gemma_stray_close(text: str, pos: int) -> int:
    """The end of a Gemma call's closing marker that stands in *text* after
    *pos* and before the next Gemma call opening, else -1. After a Gemma
    call that ends at *pos*, such a marker closes nothing: the call's text
    may go on up to it, past a ``<|"|>}<tool_call|>`` written inside one of
    its strings."""
    close = text.find(gemma_call.CLOSE, pos)
    if close < 0:
        return -1
    opening = text.find(gemma_call.OPEN, pos, close)
    return -1 if opening >= 0 else close + len(gemma_call.CLOSE)


def _parse_passes(text: str, tool_names: Optional[set],
                  natives: list[ToolCall], *, grammar_closed: bool = False) -> list[ToolCall]:
    """The calls of *text* read by every pass but the native one, with the
    already read *natives* holding their spans (see :func:`parse_tool_calls`,
    also for *grammar_closed*)."""
    calls: list[ToolCall] = list(natives)
    seen_spans: list[tuple[int, int]] = [(c.start, c.end) for c in natives]

    def _overlaps(start: int, end: int) -> bool:
        return any(s < end and e > start for s, e in seen_spans)

    def _accept(name: str, args: dict, raw: str, start: int, end: int,
                lenient: bool = False, body: str = "") -> None:
        calls.append(ToolCall(name=name, args=args, raw=raw, start=start,
                               end=end, lenient=lenient,
                               beside=_beside_args(body) if body else {}))
        seen_spans.append((start, end))

    # 0. Gemma 4 calls: their strings hold any text, call syntax included. A
    #    head whose call cannot be read owns its text (gemma_owned) unless it
    #    stands inside a call read in the text: its object, or the rest of
    #    the text when the object never closes.
    gemma_owned: list[tuple[int, int]] = []
    gemma_budget = _MAX_UNFINISHED_SCANS
    for head in _RE_GEMMA_HEAD.finditer(text):
        if _overlaps(head.start(), head.end()):
            continue
        if gemma_budget <= 0:
            break
        gemma_budget -= 1
        open_at = head.end() - 1
        body_end = gemma_call.object_end(text, open_at)
        if body_end < 0:
            if _GEMMA_QUOTE not in text[open_at:]:
                continue
            gemma_owned.append((head.start(), len(text)))
            break
        if _GEMMA_QUOTE not in text[open_at:body_end]:
            continue
        j = body_end
        while j < len(text) and text[j].isspace():
            j += 1
        closer = _RE_TOOL_MARKER.match(text, j)
        if closer is None:
            gemma_owned.append((head.start(), body_end))
            continue
        args = _parse_gemma_args(text[open_at:body_end])
        if args is None:
            gemma_owned.append((head.start(), closer.end()))
            continue
        stray = _gemma_stray_close(text, closer.end())
        if stray >= 0:
            gemma_owned.append((head.start(), stray))
            continue
        _accept(head.group(1), args, text[head.start():closer.end()],
                head.start(), closer.end())

    # 1. Canonical XML wrapper. The body of a block that does not read
    #    (broken) is read by the later passes only as a whole: a call they
    #    find in it must run to the body's end, only closing braces or
    #    brackets after it.
    broken: list[tuple[int, int]] = []
    for start, end, name_attr, body in _iter_xml_tool_calls(text):
        if _overlaps(start, end):
            continue
        parsed = _try_parse_body(body, name_attr)
        if parsed is not None:
            _accept(parsed[0], parsed[1], text[start:end], start, end, body=body)
        else:
            broken.append((end - len(_TC_CLOSE) - len(body), end - len(_TC_CLOSE)))

    def _cuts_body(start: int, end: int) -> bool:
        return any(bs <= start < be and end < be
                   and _RE_CLOSING_ONLY.fullmatch(text, end, be) is None
                   for bs, be in broken)
    ended = _grammar_ended_block(text) if grammar_closed else None
    if ended is not None and not _overlaps(ended[0], ended[1]):
        start, end, name, args, body = ended
        _accept(name, args, text[start:end], start, end, body=body)

    # Name-gated calls (a ```json / bare ``` fence, or a bare object) with
    # whether each body is an exact call object; resolved after pass 4.
    gated: list[tuple[ToolCall, bool]] = []

    # 2. Fenced blocks: ```tool_call/```tool_code are explicit; ```json and a
    #    bare ``` are accepted only when the name matches a real tool.
    for start, end, lang, body in _iter_fenced_blocks(text):
        if _overlaps(start, end) or _cuts_body(start, end):
            continue
        parsed = _try_parse_body(body, None)
        if parsed is None:
            continue
        explicit = (lang or "").lower() in _EXPLICIT_FENCE_LANGS
        if explicit or (tool_names is not None and parsed[0] in tool_names):
            _accept(parsed[0], parsed[1], text[start:end], start, end,
                    lenient=not explicit, body=body)
            if not explicit:
                gated.append((calls[-1], _exact_call_object(body) is not None))

    # The final "}" in the response, computed once and shared by passes 3 and 4:
    # it bounds every body scan, so text with no closing brace costs nothing.
    _last_close = text.rfind("}")

    # 3. Marker-variant wrappers (mangled <|tool_call> dialects)
    for start, end, prefix_name, raw_body in _iter_marker_variant_calls(text, _last_close):
        if _overlaps(start, end) or _cuts_body(start, end):
            continue
        # "call:tool_call" is wrapper noise, not a tool name
        if prefix_name and prefix_name.lower() == "tool_call":
            prefix_name = None
        body = raw_body
        parsed = None
        if _GEMMA_QUOTE in raw_body and prefix_name:
            args = _parse_gemma_args(raw_body)
            parsed = (prefix_name, args) if args is not None else None
            body = raw_body.replace(_GEMMA_QUOTE, '"')
        if parsed is None:
            body = raw_body.replace(_GEMMA_QUOTE, '"')
            parsed = _try_parse_body(body, prefix_name)
        if parsed is None and prefix_name:
            # Bare-key args form: {path: "x"} with the name in the prefix
            args = _parse_gemma_args(body)
            parsed = (prefix_name, args) if args is not None else None
        if parsed is not None:
            _accept(parsed[0], parsed[1], text[start:end], start, end, body=body)

    # 3b. Mistral [TOOL_CALLS] token followed by a JSON list or object. The
    #     calls after the first sit at the end of the wrapper with no span.
    for start, end, items in _iter_mistral_calls(text):
        if _overlaps(start, end) or _cuts_body(start, end):
            continue
        _accept(items[0][0], items[0][1], text[start:end], start, end)
        for name, args in items[1:]:
            calls.append(ToolCall(name=name, args=args, raw="", start=end, end=end))

    # 4. Bare top-level JSON object - name-gated, opt-in via tool_names
    if tool_names is not None:
        for start, end, chunk in _iter_top_level_json_objects(text, _last_close):
            if _overlaps(start, end) or _cuts_body(start, end):
                continue
            parsed = _try_parse_body(chunk, None)
            if parsed is not None and parsed[0] in tool_names:
                _accept(parsed[0], parsed[1], chunk, start, end, lenient=True,
                        body=chunk)
                gated.append((calls[-1], _exact_call_object(chunk) is not None))

    for s, e in gemma_owned:
        if any(c.start < s < c.end for c in calls):
            continue
        calls[:] = [c for c in calls if not s <= c.start < e]
        gated[:] = [(c, exact) for c, exact in gated if not s <= c.start < e]
        seen_spans.append((s, e))

    # A name-gated call is trusted only when every name-gated call in the
    # response is an exact call object AND the response holds nothing but the
    # recognised calls and whitespace. See test_json_fence_inside_prose_is_lenient.
    if gated and all(exact for _call, exact in gated):
        leftover = text
        for c_start, c_end in sorted(seen_spans, reverse=True):
            leftover = leftover[:c_start] + leftover[c_end:]
        if not leftover.strip(" " + chr(9) + chr(13) + chr(10) + "[],"):
            for call, _exact in gated:
                call.lenient = False

    for start, end in reasoning_spans(text, seen_spans):
        for call in calls:
            if start <= call.start < end:
                call.in_reasoning = True

    # Sort by position in the response
    calls.sort(key=lambda c: c.start)
    return calls


_REASONING_WORDS = r"(?:think|thinking|reasoning|thought|reflection)"
_RE_REASONING_TAG = re.compile(
    r"(?P<open><[ \t]{0,4}" + _REASONING_WORDS + r"[ \t]{0,4}>|\[THINK\]"
    r"|<\|?[ \t]{0,4}channel[ \t]{0,4}\|?>"
    r"(?:thought|thinking|analysis|reasoning|commentary|reflection))"
    r"|(?P<close><[ \t]{0,4}/[ \t]{0,4}" + _REASONING_WORDS + r"[ \t]{0,4}>|\[/THINK\]"
    r"|<[ \t]{0,4}channel[ \t]{0,4}\|>|<\|?[ \t]{0,4}channel[ \t]{0,4}\|?>final)",
    re.IGNORECASE)


def reasoning_spans(text: str, inside=()) -> list[tuple[int, int]]:
    """The ``(start, end)`` ranges of *text*, a model's reply, that are
    reasoning: between an opening and a closing tag, from an opening tag that is
    never closed to the end, and before a closing tag that was never opened. A
    tag inside one of the *inside* ranges (a call) is content, not a tag."""
    spans = []
    opened = None
    last = 0
    for m in _RE_REASONING_TAG.finditer(text):
        if any(s <= m.start() < e for s, e in inside):
            continue
        if m.group("open"):
            if opened is None:
                opened = m.start()
        else:
            spans.append((last if opened is None else opened, m.end()))
            opened = None
            last = m.end()
    if opened is not None:
        spans.append((opened, len(text)))
    return spans


# A "name" key and its value, either also spelled with JSON string escapes.
_RE_NAME_VALUE = re.compile(
    r"""(?:["'](?:n|\\u006[eE])(?:a|\\u0061)(?:m|\\u006[dD])(?:e|\\u0065)["']|\bname)"""
    r"""\s*:\s*["']{1,3}((?:[\w.-]|\\u[0-9a-fA-F]{4}){1,128})["']""")
_RE_JSON_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
_RE_BARE_KEY = re.compile(r"([{,]\s{0,200})([A-Za-z_]\w{0,64})(?=\s{0,40}:)")
# What a tool or a viewer puts in front of each line of a text it shows: a line
# number, a path and line number, a diff or quote sign, a comment sign.
_RE_LINE_PREFIX = re.compile(
    r"^[ \t]*(?:(?:[^\s{}\"']{1,200}[:-])?\d{1,7}[ \t]*[:|\t-]?[ \t]?|[+\-][ \t]?"
    r"|[>#|*]{1,6}[ \t]?|//+[ \t]?)", re.MULTILINE)
# The line number of a read or a search of LocaLM's own, and the sign a search puts before it.
_RE_SHOWN_NUMBER = re.compile(r"^(?:\u2192 )? *\d{1,7}(?:\t|: )", re.MULTILINE)
_MAX_STANDING_CALLS = 200
# Characters looked at to find the objects around the names in one text.
_MAX_STANDING_SCAN = 1_000_000


def _readings_of(text: str) -> list[str]:
    """*text* as it is and as it reads without the line numbers LocaLM shows,
    each of the two also without line prefixes, string escapes, HTML escapes
    and a model's own call markers (Kimi and harmony call headers written as
    call objects, ``textnorm.call_headers_as_objects``)."""
    readings = []
    for one in dict.fromkeys((_RE_SHOWN_NUMBER.sub("", text), text)):
        readings.append(one)
        if "<|" in one:
            from localm.textnorm import call_headers_as_objects
            objects = call_headers_as_objects(one)
            if objects != one:
                readings.append(objects)
        plain = _RE_LINE_PREFIX.sub("", one)
        if plain != one:
            readings.append(plain)
    if "&quot;" in text or "&#" in text:
        import html
        readings += [html.unescape(r) for r in list(readings)]
    if '\\"' in text:
        readings += [r.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\")
                     for r in list(readings)]
    return readings


def _standing_call(body: str) -> Optional[tuple[str, dict]]:
    """``(name, args)`` of the call object *body*, also when it is a Python
    literal, has unquoted keys or carries its arguments as a JSON string."""
    obj = _lenient_json(body)
    if not isinstance(obj, dict):
        import ast
        for spelled in (body, _RE_BARE_KEY.sub(r'\1"\2"', body)):
            try:
                obj = ast.literal_eval(spelled)
                break
            except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
                continue
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = next((obj[k] for k in ("args", "arguments", "parameters")
                 if obj.get(k) is not None), {})
    if isinstance(args, str):
        args = _lenient_json(args)
    if not isinstance(args, dict):
        return None
    beside = {k: v for k, v in obj.items() if k not in _CALL_ENVELOPE_KEYS}
    return obj["name"], {**beside, **args}


def calls_standing_in(text: str, tool_names: set,
                      schemas: Optional[dict] = None) -> tuple[list[ToolCall], set]:
    """``(calls, unread)``: every call of one of *tool_names* that stands in
    *text*, however it is written there: in every notation
    :func:`parse_tool_calls` reads (with the tools' *schemas*), and nested in
    other JSON, numbered line by line or escaped. *unread* holds the tools named
    in a part of *text* that was not read to its end: more calls, markers or
    braces than are looked at."""
    found: list[ToolCall] = []
    unread: set = set()
    if not isinstance(text, str) or not text or not tool_names:
        return found, unread
    left = _MAX_STANDING_SCAN
    for reading in _readings_of(text):
        names = [(m, _unescaped(m.group(1))) for m in _RE_NAME_VALUE.finditer(reading)]
        names = [(m, name) for m, name in names if name in tool_names]
        if (len(names) > _MAX_STANDING_CALLS
                or sum(1 for _ in _RE_TOOL_MARKER.finditer(reading))
                > _MAX_EXPENSIVE_MARKER_RESCANS
                or reading.count("[TOOL_CALLS]") > _MAX_MISTRAL_SCANS):
            plain = _unescaped(reading)
            unread |= {name for name in tool_names if name in plain}
            continue
        found += [c for c in parse_tool_calls(reading, tool_names=tool_names, schemas=schemas)
                  if c.name in tool_names]
        last_close = reading.rfind("}")
        for m, name in names:
            at = m.start()
            while left > 0:
                at = reading.rfind("{", 0, at)
                if at < 0:
                    break
                end = _object_end_from(reading, at, last_close)
                left -= max(1, (end if end >= 0 else last_close) - at)
                if end <= m.start():
                    continue
                parsed = _standing_call(reading[at:end])
                left -= end - at
                if parsed is not None and parsed[0] == name:
                    found.append(ToolCall(name=name, args=parsed[1], raw=reading[at:end],
                                          start=at, end=end, lenient=True))
                    break
            else:
                unread.add(name)
    return found, unread


def _unescaped(text: str) -> str:
    return _RE_JSON_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)


def split_response(text: str, calls: list[ToolCall]) -> list[str | ToolCall]:
    """
    Split the response into alternating text and ToolCall segments.

    Returns a list where each element is either a str (plain text) or a
    ToolCall.  Useful for rendering the response in the terminal.
    """
    parts: list[str | ToolCall] = []
    pos = 0
    for k, call in enumerate(calls):
        if call.start > pos:
            parts.append(text[pos:call.start])
        parts.append(call)
        pos = call.end
        # What the model wrote after the call and is still the call's (a second
        # closing tag, the closing quote and braces of its object) is not text.
        limit = calls[k + 1].start if k + 1 < len(calls) else len(text)
        pos = max(pos, min(call_remnant_end(text, pos)[0], limit))
    if pos < len(text):
        parts.append(text[pos:])
    return parts


_RE_INVENTED_RESULT = re.compile(r"^[ \t]*<tool_res(?:ult|ponse)\b", re.MULTILINE)


def invented_result_at(text: str, tool_names: Optional[set] = None, *,
                       strict: bool = False, bare_trigger: bool = False,
                       llama3: bool = False, schemas: Optional[dict] = None) -> int:
    """Where *text*, a model's reply, starts to invent the result of a call it
    makes: the first ``<tool_result`` (or the Qwen template's
    ``<tool_response``) at the start of a line after at least one recognised
    call and outside every call; -1 when there is none. Only the harness writes
    results, so nothing after that point rests on one. *strict* and
    *bare_trigger* read native calls as :func:`parse_tool_calls` does: a reply
    made under the native grammar has nothing outside its calls. *llama3* reads
    the reply as a Llama 3 session does: a call object that starts the reply
    owns its text. *schemas* reads typed native values by their JSON, as
    :func:`parse_tool_calls` does."""
    first = _RE_INVENTED_RESULT.search(text)
    if first is None:
        return -1
    calls = parse_tool_calls(text, tool_names=tool_names, strict=strict,
                             bare_trigger=bare_trigger, llama3=llama3, schemas=schemas)
    for m in _RE_INVENTED_RESULT.finditer(text):
        at = m.start()
        if any(c.start <= at < c.end for c in calls):
            continue
        before = [c for c in calls if c.end <= at]
        if before and not unfinished_call(text[:at], tool_names, llama3=llama3,
                                          schemas=schemas):
            return at
        if not before:
            continue
        return -1
    return -1


_RE_RESULT_NEXT = re.compile(r"\s*<tool_result\b")


def invented_result_without_call(text: str) -> int:
    """Where a reply that makes no call starts to invent a result: a
    ``<tool_result`` it opens with, or the first one that directly follows a code
    block, as if the block had been run; -1 when there is none."""
    if _RE_RESULT_NEXT.match(text or ""):
        return 0
    for _start, end, _lang, _body in _iter_fenced_blocks(text or ""):
        m = _RE_RESULT_NEXT.match(text, end)
        if m:
            return text.index("<tool_result", end)
    return -1


_RE_ANY_OPENER = re.compile(
    r"<\|?tool_call(?:\s+name=['\"][^'\"]+['\"])?\|?>|\[tool_call\]"
    r"|```[ \t]*+(?:[\w+.-]++[ \t]*+)?\r?\n",
    re.IGNORECASE)
_RE_CALL_NAME_HEAD = re.compile(r"""(?:(?:#|//)[^\n]*\n\s*)*\{\s*["']name["']\s*:\s*["'](\w+)["']""")
# Openers unfinished_call scans the body of; bounds a text that is all openers.
_MAX_UNFINISHED_SCANS = 32


def _unfinished_native(text: str, tool_names: Optional[set], cut: bool,
                       schemas: Optional[dict] = None) -> str:
    """The name of the native call *text* ends inside of, or "" (see
    :func:`unfinished_call`)."""
    from localm.inference.gbnf import NATIVE_OPENER
    from localm.inference.tool_formats import NativeParse, parse_native_calls
    if NATIVE_OPENER not in text:
        return ""
    ended = text.rstrip().endswith(("</tool_call>", "</function>"))
    code = _code_spans(text)

    def _name(found: NativeParse) -> str:
        if found.unfinished:
            return found.unfinished
        if found.malformed and not ended:
            m = _RE_NATIVE_HEAD.match(text, found.malformed[0])
            return m.group(1) if m else ""
        return ""

    if not _name(parse_native_calls(text, tool_names, schemas, cut=cut, bare_skip=code)):
        return ""
    owned = [(c.start, c.end) for c in _parse_passes(text, tool_names, []) if c.end > c.start]
    return _name(parse_native_calls(text, tool_names, schemas, cut=cut, skip=owned,
                                    bare_skip=code))


_RE_NATIVE_HEAD = re.compile(r"(?:<tool_call>\s*)?<function=([A-Za-z0-9_.-]{1,64})>")


def unfinished_call(text: str, tool_names: Optional[set] = None, *,
                    cut: bool = False, llama3: bool = False,
                    schemas: Optional[dict] = None) -> str:
    """The name of the tool whose call *text* ends in the middle of, or "".

    That is a call opener (a ``<tool_call>`` tag or a code fence) followed by the start of one JSON object that names a tool
    (one of *tool_names* when given) and whose braces or last string are still
    open at the end of the text. A complete object is not unfinished, whatever
    follows it, and neither is a body that some closing tag follows.

    A native call (``<tool_call>\\n<function=NAME>`` or a bare
    ``<function=NAME>`` with NAME one of *tool_names*) is unfinished when the
    text ends inside it: ``tool_formats.parse_native_calls`` reports it
    ``unfinished``, or reports it ``malformed`` while the text does not end with
    a closing tag (a ``</tool_call>`` inside the value being written does not
    make the call complete). With *cut* (the reply was stopped by the token
    limit), a last native call that text follows is unfinished too
    (``parse_native_calls`` with ``cut``). A native opening inside a call that
    :func:`parse_tool_calls` reads in another format, such as a JSON string
    value, is text of that call, not a call.

    With *llama3*, a Llama 3 call object that starts the reply
    (``tool_formats.read_llama3_call``) and is still open where the text ends
    is unfinished too. *schemas* reads typed native values by their JSON, as
    :func:`parse_tool_calls` does."""
    scans = 0
    text = text or ""
    if llama3:
        from localm.inference.tool_formats import read_llama3_call
        reading = read_llama3_call(text)
        if reading.unfinished and reading.name and (
                tool_names is None or reading.name in tool_names):
            return reading.name
    native = _unfinished_native(text, tool_names, cut, schemas)
    if native and (tool_names is None or native in tool_names):
        return native
    for m in _RE_GEMMA_HEAD.finditer(text):
        if tool_names is not None and m.group(1) not in tool_names:
            continue
        if scans >= _MAX_UNFINISHED_SCANS:
            return ""
        scans += 1
        if gemma_call.object_end(text, m.end() - 1) < 0:
            return m.group(1)
    for m in _RE_ANY_OPENER.finditer(text):
        start = m.end()
        while start < len(text) and text[start].isspace():
            start += 1
        head = _RE_CALL_NAME_HEAD.match(text, start)
        if head is None or (tool_names is not None and head.group(1) not in tool_names):
            continue
        if scans >= _MAX_UNFINISHED_SCANS:
            return ""
        scans += 1
        if not text.startswith("`", m.start()) and _RE_CLOSER.search(text, start):
            continue
        if _open_at_end(text, text.index("{", start)):
            return head.group(1)
    return ""


def _open_at_end(text: str, start: int) -> bool:
    """True when the JSON object at *start* is still open at the end of *text*.
    A raw newline does not end a string: a multi-line value is the usual
    content of a call that was cut off."""
    depth = 0
    in_str = False
    esc = False
    for j in range(start, len(text)):
        c = text[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return False
    return True


def strip_tool_calls(text: str, tool_names: Optional[set] = None,
                     schemas: Optional[dict] = None) -> tuple[list[ToolCall], str, int]:
    """Split *text* into every tool call parse_tool_calls recognises (all 5
    shapes) and the prose around them, plus a count of malformed leftovers.

    Returns ``(calls, clean_text, malformed_count)``. ``calls`` is exactly what
    :func:`parse_tool_calls` returns, so passing *tool_names* opts into the same
    name-gated fenced/bare-JSON forms it does, and *schemas* types the values of
    a native call as it does there; ``clean_text`` is *text* with every
    one of those spans removed via :func:`split_response`.

    ``malformed_count`` counts ``<tool_call>...</tool_call>`` blocks whose JSON
    body never parsed, so parse_tool_calls returned no call for them. After every
    parseable call is removed, a second pass with strip_xml_tool_calls (a pure
    delimiter match, no JSON validation) clears those out of the remainder and
    reports how many there were, so a caller can render a generic placeholder
    instead of raw tag soup.

    That second pass only understands the XML wrapper: a malformed marker-variant
    (``<|tool_call>...``) or a malformed explicit fence is NOT cleaned up here and
    still surfaces raw.
    """
    return strip_calls_made(text, True, tool_names=tool_names, schemas=schemas)


def results_follow(messages: list, index: int) -> bool:
    """True when the message after ``messages[index]`` carries tool results."""
    if index + 1 >= len(messages):
        return False
    after = messages[index + 1]
    content = after.get("content", "")
    return (after.get("role") == "user" and isinstance(content, str)
            and content.lstrip().startswith("<tool_result"))


def strip_calls_made(text: str, followed: bool, tool_names: Optional[set] = None,
                     schemas: Optional[dict] = None) -> tuple[list[ToolCall], str, int]:
    """:func:`strip_tool_calls` of a stored reply, for a summary of what that
    reply did; *followed* says whether tool results follow it in the
    conversation (:func:`results_follow`).

    A loosely written call (``ToolCall.lenient``) runs only once the model said
    it meant it, and its result then follows the reply. With *followed* False
    such a call did not run: it is not among the calls returned and stays in
    the text as the model wrote it."""
    calls = parse_tool_calls(text, tool_names=tool_names, schemas=schemas)
    if not followed:
        calls = [c for c in calls if not c.lenient]
    clean = "".join(s for s in split_response(text, calls) if isinstance(s, str))
    leftover, clean = strip_xml_tool_calls(clean, remnants=True)
    return calls, clean, len(leftover)
