# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared scrubbing of model-internal control markers in chat output.

Some finetunes emit their training-format control markers as plain text:
harmony-style channel tags (``<|channel|>analysis <|message|>``), the Gemma 4
turn/tool dialect (``<|turn>model``, ``<|"|>`` quote tokens), a turn-open marker
together with its role word (``<start_of_turn>model``, ``<|im_start|>assistant``),
or reserved vocabulary placeholders (``<unused7>``). These are model internals,
not content.

Thinking-channel markers are not dropped but normalised to canonical
``<think> ... </think>`` so every frontend handles reasoning one way, a harmony
function call (``to=functions.NAME``) and each call of a Kimi tool-call section
become a canonical ``<tool_call>`` block, and the rest are removed. This lives in one place and is applied once at the engine boundary
(:meth:`localm.inference.engine.Engine.chat_stream`) so every backend - GGUF, HF,
or any future one - inherits it instead of each re-implementing (or forgetting)
it. The functions are idempotent: a second pass over already-scrubbed text is a
no-op, so a backend that also scrubs internally is safe.
"""

from __future__ import annotations

import bisect
import functools
import re
from re import _constants as _sre_constants
from re import _parser as _sre_parser
from typing import Iterator, Optional

# Reasoning-channel openers/closers -> canonical think tags. Up to four
# whitespace characters inside the tag are tolerated.
# Harmony: <|channel|>analysis<|message|>REASONING ... <|channel|>final<|message|>ANSWER
# Gemma 4: <|channel>thought / REASONING / <channel|>ANSWER
_THINK_OPEN_RE = re.compile(
    r"<\|?\s{0,4}channel\s{0,4}\|?>"
    r"(thought|thinking|analysis|reasoning|commentary|reflection)"
    r"\n?(<\|?\s{0,4}message\s{0,4}\|?>)?"
)
_THINK_CLOSE_RE = re.compile(
    r"<\s{0,4}channel\s{0,4}\|>"                                      # gemma4 close
    r"|<\|?\s{0,4}channel\s{0,4}\|?>final\n?(<\|?\s{0,4}message\s{0,4}\|?>)?"  # harmony final-channel switch
)

# Harmony tool-call header, with the recipient in the role or the channel
# section: <|start|>assistant<|channel|>commentary to=functions.NAME <|constrain|>json<|message|>
# or <|start|>assistant to=functions.NAME<|channel|>commentary json<|message|>, the
# "functions." prefix optional. The call's JSON arguments follow until <|call|>
# (or the next harmony boundary).
_HARMONY_CALL_RE = re.compile(
    r"(?:<\|start\|>assistant\s{0,4}to=(?:functions\.)?[A-Za-z0-9_.-]{1,64}\s{0,4}"
    r"<\|channel\|>(?:commentary|analysis)"
    r"|<\|channel\|>(?:commentary|analysis)\s{0,4}to=(?:functions\.)?[A-Za-z0-9_.-]{1,64})"
    r"\s{0,4}(?:<\|constrain\|>\s{0,4})?(?:json)?\s{0,4}<\|message\|>"
)
_HARMONY_CALL_NAME_RE = re.compile(r"to=(functions\.)?([A-Za-z0-9_.-]{1,64})")
# Recipients of harmony's built-in tools; a header addressed to one is not a
# function call.
_HARMONY_BUILTIN_RE = re.compile(r"python|(?:browser|container)\.[A-Za-z0-9_.-]*")
# Markers that end an open harmony call message.
_HARMONY_BOUNDARY_RE = re.compile(r"<\|(?:call|end|return|start)\|>|<\|?\s{0,4}channel")
# Markers that end a harmony message; a <|start|> after one starts the next.
_HARMONY_END_RE = re.compile(r"<\|(?:call|end|return)\|>")
# The special markers of a header written inside a message, removed when that
# header is kept as text.
_HARMONY_SPECIAL_RE = re.compile(r"<\|[a-z_]{1,16}\|>")
_CALL_CLOSE = "}\n</tool_call>"
_NATIVE_CALL_END_RE = re.compile(r"</parameter>\s*</function>\s*</tool_call>")
_NATIVE_END_HOLD = 96
# The harmony markers whose text ends a message or switches its channel.
HARMONY_RESERVED_MARKERS = ("<|start|>", "<|end|>", "<|call|>", "<|return|>", "<|channel|>",
                            "<|message|>", "<|constrain|>")

# The Kimi tool-call section (Kimi K2, Kimi-Linear):
# <|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:0
# <|tool_call_argument_begin|>{...}<|tool_call_end|>...<|tool_calls_section_end|>.
# A backend that drops its special tokens from the reply text keeps these.
KIMI_CALL_MARKERS = ("<|tool_calls_section_begin|>", "<|tool_calls_section_end|>",
                     "<|tool_call_begin|>", "<|tool_call_argument_begin|>",
                     "<|tool_call_end|>")
# The header of one call of a section, up to its arguments.
_KIMI_CALL_RE = re.compile(
    r"<\|tool_call_begin\|>\s{0,4}(?:functions\.)?[A-Za-z0-9_.-]{1,64}(?::\d{1,8})?"
    r"\s{0,4}<\|tool_call_argument_begin\|>")
_KIMI_CALL_NAME_RE = re.compile(r"<\|tool_call_begin\|>\s{0,4}(?:functions\.)?([A-Za-z0-9_.-]{1,64})")
# Every other marker of a section.
_KIMI_MARK_RE = re.compile(
    r"<\|tool_calls_section_(?:begin|end)\|>|<\|tool_call_(?:begin|end|argument_begin)\|>")
_KIMI_SECTION_BEGIN = "<|tool_calls_section_begin|>"
_KIMI_SECTION_END = "<|tool_calls_section_end|>"
_KIMI_CALL_END = "<|tool_call_end|>"
_KIMI_SPECIAL_RE = re.compile(r"<\|[a-z_]{1,24}\|>")
# The end of a Kimi role header: inside an open Kimi call, a message boundary.
_KIMI_ROLE_END = "<|im_middle|>"
# The Kimi role markers that open a turn, and every Kimi marker whose text ends
# or redirects the reply: the call markers and the role markers.
KIMI_TURN_MARKERS = ("<|im_user|>", "<|im_assistant|>", "<|im_system|>")
KIMI_RESERVED_MARKERS = (*KIMI_CALL_MARKERS, *KIMI_TURN_MARKERS, _KIMI_ROLE_END,
                         "<|im_start|>", "<|im_end|>")

# Turn openers (any role) that this module removes wherever they stand, in the
# first marker pass or, before an inert marker, a later one. A backend that drops
# its special tokens from the reply text keeps these, so they reach this module.
TURN_OPENERS = ("<|im_start|>", "<start_of_turn>", "<|turn>")

# Scrubbed markers that end the model's turn in some chat format: a role header
# or a turn opener (any role), a turn close, a harmony message start that does
# not name the assistant, the end of a harmony reply, a Kimi role marker. One
# inside an open call's arguments leaves that call unfinished (_ScrubState).
_TURN_RE = re.compile(
    "|".join(re.escape(m) for m in TURN_OPENERS)
    + r"|<\|start_header_id\|>|<turn\|>|<\|start\|>(?!assistant)|<\|return\|>|"
    + "|".join(re.escape(m) for m in KIMI_TURN_MARKERS))
# A turn opener, or a harmony message start, that the first marker pass leaves
# in the text (an inert marker follows it) for a later pass to remove.
_DEFERRED_TURN_RE = re.compile("|".join(re.escape(m) for m in (*TURN_OPENERS, "<|start|>")))

# The opening of a call the model writes itself, matched where it ends: a call
# wrapper tag (then the arguments' object, or a native <function=NAME> call,
# whose values may hold its closing tags, so it is open to the end of the text),
# the Llama 3 tag, an object whose first key is a call key, or a Gemma 4
# "call:NAME{".
_OPENER_RE = re.compile(
    r"(?:(?P<wrap><\|(?i:tool_call)\|?>|<(?i:tool_call)(?:\s{1,8}name=['\"][^'\"<>]{1,64}['\"])?>"
    r"|\[(?i:tool_call)\]|<\|python_tag\|>)"
    r"|(?P<obj>\{\s{0,32}[\"'](?:name|args|arguments|parameters)[\"']\s{0,32}:)"
    r"|(?P<gemma>call:[A-Za-z0-9_.-]{1,64}\s{0,8}\{))\Z")
_OPENER_END_RE = re.compile(r"[>\]:{]")
_OPENER_HOLD = _sre_parser.parse(_OPENER_RE.pattern).getwidth()[1]

# Native reasoning tags emitted without the harmony/Gemma channel wrapper.
# "think" alone is excluded so canonical <think>/</think> tags pass through
# untouched and the transform stays idempotent.
_THINK_BARE_OPEN_RE = re.compile(
    r"<\s{0,4}(?:reasoning|thinking|thought|reflection)\s{0,4}>", re.IGNORECASE)
_THINK_BARE_CLOSE_RE = re.compile(
    r"<\s{0,4}/\s{0,4}(?:reasoning|thinking|thought|reflection)\s{0,4}>", re.IGNORECASE)

# The same tags before the blanks and the visible character that can show
# that the line names the tag (_Line.names_tag). A square bracket, a brace and "<" are
# left out: they can open a marker or a call, or end one.
_AFTER_A_NAME = (r"(?=[ \t]{0,8}[!-/:;=?@\\^_`|~\u00a1-\u167f\u1681-\u1fff\u200b-\u2027"
                 r"\u202a-\u202e\u2030-\u205e\u2060-\u2fff\u3001-\U0010ffff]"
                 r"|[ \t]{1,8}[0-9A-Za-z])")
_NAMED_OPEN_RE = re.compile(_THINK_BARE_OPEN_RE.pattern + _AFTER_A_NAME, re.IGNORECASE)
_NAMED_CLOSE_RE = re.compile(_THINK_BARE_CLOSE_RE.pattern + _AFTER_A_NAME, re.IGNORECASE)

# Markers that scrub to nothing wherever they sit. A turn-open marker followed by
# one of these is left for the next pass, so the role word the marker owns is
# adjacent to it once the inert marker is gone.
_INERT_AHEAD = (
    r"<\|\s{0,4}channel\s{0,4}\|?>(?!thought|thinking|analysis|reasoning|commentary"
    r"|reflection|final)"
    r"|<\s{0,4}channel\s{0,4}>(?!thought|thinking|analysis|reasoning|commentary"
    r"|reflection|final)"
    r"|<\|?\s{0,4}message\s{0,4}\|?>"
    r"|<\|return\|>"
    r"|<\|end\|>"
    r"|<turn\|>"
    r"|<\|tool>|<tool\|>"
    r"|<\|think\|>|<think\|>"
    r"|<unused\d{1,8}>?"
    r"|\[TOOL_CALLS\]"
    r"|<\|start_header_id\|>(?:user|model|assistant|system|tool|ipython)?<\|end_header_id\|>"
)

_MARKER_RE = re.compile(
    r"<\|?\s{0,4}channel\s{0,4}\|?>"                                  # leftover channel tag
    r"|<\s{0,4}channel\s{0,4}\|>"                                     # leftover gemma4 close
    r"|<\|?\s{0,4}message\s{0,4}\|?>"                                 # stray harmony separator
    r"|<\|start\|>(?:(?:assistant|user|system)|(?!" + _INERT_AHEAD + r"))"
    r"|<\|return\|>"
    r"|<\|call\|>"                                             # harmony tool-call end
    r"|<\|end\|>"                                              # harmony message end
    r"|<\|turn>(?:(?:user|model|assistant|system)\n?|(?!" + _INERT_AHEAD + r")\n?)"  # Gemma 4 turn open
    r"|<turn\|>"                                              # Gemma 4 turn close
    # <|tool_call> / <|tool_response> are not scrubbed: the coder agent parses
    # them out of this same stream.
    r"|<\|tool>|<tool\|>"                                     # Gemma 4 tool declarations
    r"|<\|think\|>|<think\|>"                                 # Gemma 4 thinking enable token
    r"|<unused\d{1,8}>?"                                          # Gemma reserved tokens
    r"|\[TOOL_CALLS\]"                                        # Mistral tool-call token
    # A turn-OPEN marker carries the role word, so the role suffix is matched
    # with it - removing the marker alone leaves a bare "model" / "assistant" at
    # the head of the reply. The matching turn-CLOSE markers are not listed
    # here: the backend handles those as stop strings, ending the turn rather
    # than editing the text.
    r"|<start_of_turn>(?:(?:user|model|assistant|system|tool)\n?|(?!" + _INERT_AHEAD + r")\n?)"
    r"|<\|im_start\|>(?:(?:user|model|assistant|system|tool)\n?|(?!" + _INERT_AHEAD + r")\n?)"
    r"|<\|start_header_id\|>"
    r"(?:user|model|assistant|system|tool|ipython)?"
    r"<\|end_header_id\|>\n?"                                 # Llama 3 role header
    r"|<\|im_(?:user|assistant|system)\|>(?:[A-Za-z0-9_.-]{0,64}<\|im_middle\|>)?"  # Kimi role
    r"|<\|im_middle\|>"                                       # Kimi role end
)

# Longest text a partial marker could span across two stream pieces. Stays at or
# above the longest string _SCRUB_RE can match, or scrub_stream commits a cut
# inside a marker and leaks its tail as text.
# See test_marker_hold_covers_the_longest_possible_match.
_MARKER_HOLD = 168


# Every substitution scrub_text makes, first listed wins at a position. Each
# pattern starts with a character in _MARKER_START, which scrub_stream relies on
# to release text early. A ``None`` replacement is computed per match by
# _ScrubState.marker.
# See test_every_scrub_pattern_starts_with_a_marker_start_character.
_SCRUB_SUBS = (
    (re.compile(re.escape('<|"|>')), '"'),            # Gemma 4 quote token
    (_HARMONY_CALL_RE, None),                          # harmony function call
    (_KIMI_CALL_RE, None),                             # Kimi call header
    (_KIMI_MARK_RE, None),                             # Kimi section markers
    (_THINK_OPEN_RE, "<think>\n"),
    (_THINK_CLOSE_RE, "\n</think>\n"),
    (_NAMED_OPEN_RE, "<think>"), (_NAMED_CLOSE_RE, "</think>"),   # or kept, see _Line.names_tag
    (_THINK_BARE_OPEN_RE, "<think>"),                  # native <reasoning> etc.
    (_THINK_BARE_CLOSE_RE, "</think>"),
    (_MARKER_RE, ""),
)
_MARKER_START = "<["

# _SCRUB_SUBS as one alternation: scrub_text rewrites every marker in a single
# left-to-right pass, and a rewrite's output is never matched again.
# See test_adjacent_markers_stream_like_one_shot.
_SCRUB_RE = re.compile("|".join(
    f"(?P<s{i}>{'(?i:' + rx.pattern + ')' if rx.flags & re.IGNORECASE else rx.pattern})"
    for i, (rx, _replacement) in enumerate(_SCRUB_SUBS)))
_SCRUB_REPLACEMENTS = {f"s{i}": replacement
                       for i, (_rx, replacement) in enumerate(_SCRUB_SUBS)
                       if replacement is not None}
# _SCRUB_RE without the harmony call header, for a header addressed to a
# built-in tool.
_SCRUB_NO_CALL_RE = re.compile("|".join(
    f"(?P<s{i}>{'(?i:' + rx.pattern + ')' if rx.flags & re.IGNORECASE else rx.pattern})"
    for i, (rx, _replacement) in enumerate(_SCRUB_SUBS) if rx is not _HARMONY_CALL_RE))
_G_QUOTE = "s0"
_ESCAPED_QUOTE = chr(92) + chr(34)
_G_CALL, _G_KIMI_CALL, _G_KIMI_MARK, _G_THINK_OPEN, _G_THINK_CLOSE = (
    f"s{i}" for i, (rx, _r) in enumerate(_SCRUB_SUBS)
    if rx in (_HARMONY_CALL_RE, _KIMI_CALL_RE, _KIMI_MARK_RE, _THINK_OPEN_RE, _THINK_CLOSE_RE))
_G_NAMED_OPEN, _G_NAMED_CLOSE = (
    f"s{i}" for i, (rx, _r) in enumerate(_SCRUB_SUBS) if rx in (_NAMED_OPEN_RE, _NAMED_CLOSE_RE))
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def call_headers_as_objects(text: str) -> str:
    """*text* with every Kimi and harmony call header written as the opening of
    a call object ``{"name": NAME, "arguments": `` and the marker that ends
    such a call as the object's close; other Kimi section markers removed. For
    a reader that looks for calls written anywhere in a text (quoted in a file
    or a tool result), whatever the notation; the scrub rules do not apply."""
    def head(m: re.Match[str], name_rx: re.Pattern[str], group: int) -> str:
        found = name_rx.search(m.group())
        return '{"name": "' + (found.group(group) if found else "") + '", "arguments": '

    text = _KIMI_CALL_RE.sub(lambda m: head(m, _KIMI_CALL_NAME_RE, 1), text)
    text = _HARMONY_CALL_RE.sub(lambda m: head(m, _HARMONY_CALL_NAME_RE, 2), text)
    text = text.replace("<|tool_call_end|>", "}").replace("<|call|>", "}")
    return _KIMI_MARK_RE.sub("", text)


def _kimi_header_text(source: str) -> str:
    """A Kimi call header kept as text: its markers removed."""
    return " ".join(_KIMI_SPECIAL_RE.sub(" ", source).split()) + " "


def _inert_replacement(m: re.Match[str]) -> str:
    """The replacement for scrub match *m* in a pass that rewrites no call: a
    Kimi call header or section marker stays as it is."""
    group = str(m.lastgroup)
    if group in (_G_KIMI_CALL, _G_KIMI_MARK, _G_QUOTE):
        return m.group()
    return _SCRUB_REPLACEMENTS.get(group, "")


class _ScrubState:
    """What scrubbing has read and written so far, as far as the next rewrite
    depends on it: whether the output has an open ``<think>`` block (the last
    think tag in it is an opening one), whether a harmony call is open, and how
    far its JSON arguments have been read.

    A harmony call header is rewritten to the opening of a ``<tool_call>``
    block whose JSON is ``{"name": NAME, "arguments": `` followed by the
    model's arguments; an open think block is closed first. The block is closed
    right after the arguments' JSON object or array ends, or at the next harmony
    boundary marker. A think-close marker after a call header closed the think
    block is rewritten to a line break. A harmony final-channel switch at the
    start of the text closes nothing, so it leaves no lone close. Every output
    character depends only on the text before it.

    A call header is a call only where a harmony message starts: at the start of
    the text, or at a ``<|start|>`` that follows the end marker of the message
    before it (``<|end|>``, ``<|call|>``, ``<|return|>``) with only white space
    between. A header written inside a message (in prose, a code block or the
    analysis text) is kept as text, its special markers removed, and is no
    call. A marker that ends a call, standing inside the arguments of an open
    call (in a string, or before the object closes), is removed and the call is
    never closed, so it never runs.

    Calls the model writes itself are followed too: from an opening
    (``_OPENER_RE``) to the end of its object; a native ``<function=NAME>``
    call after a wrapper tag to the end of the text, as its values may hold its
    closing tags. A turn marker (``_TURN_RE``, or a turn opener this pass leaves
    for a later one) ends every call: one inside such a call's arguments (in a
    string, before the object closes, or between the wrapper tag and the
    object) leaves that call unfinished. As the model writes that call's close
    itself, the text ends at the marker: it and everything after it are
    removed (``dead``).

    A Kimi tool-call section is rewritten the same way: each call of the
    section becomes a ``<tool_call>`` block with ``"arguments"``, closed right
    after its arguments' object, and the section's markers are removed. A call
    header is a call only where a call of an open section starts: right after
    ``<|tool_calls_section_begin|>``, or after the ``<|tool_call_end|>`` of
    the call before it, with only white space between. A section opens at a
    ``<|tool_calls_section_begin|>`` that stands outside code (a code fence or
    an inline code span of the answer text written so far, reasoning left
    out) and outside a call the model writes itself; like a harmony call
    header, it closes an open think block. Once text, or a header that is not
    at a call start, stands in a section, no later header of it is at a call
    start. A header anywhere else outside code and reasoning (a call written
    without its section) becomes a bare call object ``{"name": NAME,
    "arguments": {...}}`` with no wrapper, which is read as a lenient call; a
    header in code or reasoning is kept as text, its markers removed. Inside a
    call the model writes itself, Kimi markers stay as they are: they are text
    of that call's values. A section marker inside an open call's arguments
    leaves that call unfinished, and every later header of that section is
    removed: none of them is a call.

    Every other marker inside an open call's arguments (:meth:`keeps`: not
    a call the model writes in a think block, which is reasoning and runs
    nothing) is text of that call and stays as it is, so the arguments arrive
    byte for byte as the model wrote them. The one exception is the Gemma ``<|"|>``
    quote token outside a native ``<function=NAME>`` call: it delimits a
    string of a Gemma call, and inside a JSON string it is written as an
    escaped quote."""

    __slots__ = ("think", "call", "_tail", "_scan", "_depth", "_quote", "_escape",
                 "_call_ended_think", "_msg_start", "_ended", "_tainted",
                 "_stopped", "_xml", "_otail", "dead", "_section", "_sect_start",
                 "_sect_dead", "_sect_ok", "_kimi", "_bare", "_split", "_gstr", "_gemma",
                 "_in_think", "_xtail", "_xdone")

    def __init__(self) -> None:
        self.think = False
        self.call = False
        self._tail = ""
        self._scan = False       # reading an open call's JSON arguments
        self._depth = 0
        self._quote = False
        self._escape = False
        self._call_ended_think = False   # a call header closed the last think block
        self._msg_start = True   # a harmony message may start here
        self._ended = False      # a message end marker, then only white space
        self._tainted = False    # a marker stood inside the open call's arguments
        self._stopped = -1       # where _args_end found no arguments' object
        self._xml = False        # reading a <function=NAME> call the model writes
        self._otail = ""         # text written since the last call, for an opening
        self.dead = False        # a turn marker stood inside a call the model writes
        self._section = False    # a Kimi tool-call section is open
        self._sect_start = False  # a call of the open section may start here
        self._sect_dead = False  # a marker stood inside a call of the open section
        self._sect_ok = False    # the open section holds only calls so far
        self._kimi = False       # the open call is a Kimi call
        self._bare = False       # the open Kimi call was written without its section
        self._gstr = False       # inside a <|"|> string of a Gemma call's arguments
        self._gemma = False      # the open call the model writes is a Gemma call:NAME{...}
        self._in_think = False   # the open call the model writes opened in a think block
        self._xtail = ""         # the end of the text of a native call, for its closing tags
        self._xdone = False      # the native call's closing tags were written
        # The text written outside calls, split into reasoning and answer, for
        # the code spans of the answer (ThinkSplitter._code).
        self._split = ThinkSplitter(calls=False)

    def copy(self) -> _ScrubState:
        other = _ScrubState()
        for slot in self.__slots__:
            setattr(other, slot, getattr(self, slot))
        other._split = self._split.copy()
        return other

    def assign(self, other: _ScrubState) -> None:
        """Take *other*'s state, as if the text it read had been read here."""
        for slot in self.__slots__:
            setattr(self, slot, getattr(other, slot))
        self._split = other._split.copy()

    def see(self, out: str) -> None:
        """Note *out*, the next text written."""
        if not out:
            return
        if not self.call:
            self._split.feed(out)
        window = self._tail + out
        opened, closed = window.rfind(_THINK_OPEN), window.rfind(_THINK_CLOSE)
        if opened > closed:
            self.think = True
            self._call_ended_think = False
        elif closed > opened:
            self.think = False
        self._tail = window[-(len(_THINK_CLOSE) - 1):]

    def text(self, seg: str) -> int:
        """Note *seg*, the next text copied unchanged, up to the end of an open
        harmony call's arguments. Returns how many characters that is (call
        :meth:`close` next) or -1 when all of *seg* was noted. Once
        :attr:`dead`, the text is removed instead of copied."""
        end = -1
        in_call = self.call
        if self.call:
            end = self._args_end(seg) if self._scan else -1
        elif not self.dead:
            end = self._written(seg)
        noted = seg if end < 0 else seg[:end]
        self.see(noted)
        if not noted.isspace() and noted:
            self._msg_start = self._ended = self._sect_start = False
            if not in_call:
                self._sect_ok = False
        return end

    def _written(self, seg: str) -> int:
        """Follow the calls the model writes itself through *seg*, the next
        text written outside a harmony call. Returns where a turn opener left in
        the text for a later pass (``_DEFERRED_TURN_RE``) cuts *seg* inside an
        open call (the state is then :attr:`dead`), or -1. Reads one character
        past a ``<``: a caller cutting the text in pieces never cuts after a
        ``<`` it could still read on from (see :meth:`ScrubMap.spans`)."""
        pos, n = 0, len(seg)
        while pos < n:
            if self._scan or self._xml:
                turn = _DEFERRED_TURN_RE.search(seg, pos)
                if self._scan:
                    self._stopped = -1
                    end = self._args_end(seg, pos, n if turn is None else turn.start())
                    if end < 0 and not self._scan:
                        end = self._stopped
                        self._xml = (seg[end] == "<"
                                     and seg[end + 1:end + 2] not in ("", "/"))
                        self._xtail = ""
                        self._xdone = False
                    if end >= 0:
                        self._otail = ""
                        pos = end
                        continue
                if self._xml and not self._scan and not self._xdone:
                    end = self._xml_end(seg, pos)
                    if end >= 0 and (turn is None or end <= turn.start()):
                        pos = end
                        continue
                if turn is None:
                    return -1
                self.dead = True
                return turn.start()
            end, kind = self._ending(seg, pos, _OPENER_RE, _OPENER_END_RE, _OPENER_HOLD)
            if end < 0:
                return -1
            window = self._tail + seg[:end]
            opened, closed = window.rfind(_THINK_OPEN), window.rfind(_THINK_CLOSE)
            self._in_think = self.think if opened == closed else opened > closed
            self._scan = True
            self._gemma = kind == "gemma"
            self._depth = 0 if kind == "wrap" else 1
            self._quote = self._escape = False
            self._otail = ""
            pos = end
        return -1

    def _xml_end(self, seg: str, pos: int) -> int:
        """Where the closing tags (``</parameter></function></tool_call>``) of
        the open native call end in *seg* (from *pos*; they may start in the text
        written before), after which no marker is inside its arguments (a turn
        marker still ends the reply); -1 while it stays open, the end of its text
        then kept for the next segment."""
        window = self._xtail + seg[pos:]
        m = _NATIVE_CALL_END_RE.search(window)
        if m is None:
            self._xtail = window[-_NATIVE_END_HOLD:]
            return -1
        end = pos + m.end() - len(self._xtail)
        self._xdone = True
        self._xtail = ""
        return end

    def _ending(self, seg: str, pos: int, rx: re.Pattern[str], end_rx: re.Pattern[str],
                hold: int) -> tuple[int, Optional[str]]:
        """``(end, group)`` of the first match of *rx* (anchored at its end by
        ``\\Z``, at most *hold* characters long) that ends in ``seg[pos:]`` and
        starts at or after *pos*, or in the text written before *seg* since the
        last call (``_otail``, only when *pos* is 0); *group* is the match's
        last named group. ``(-1, None)`` when there is none, and the end of the
        text is kept in ``_otail`` for the next segment."""
        tail = self._otail if pos == 0 else ""
        for m in end_rx.finditer(seg, pos):
            e = m.end()
            if tail and e < hold:
                window = tail + seg[:e]
                found = rx.search(window, max(0, len(window) - hold), len(window))
            else:
                found = rx.search(seg, max(pos, e - hold), e)
            if found is not None:
                return e, found.lastgroup
        rest = seg[max(pos, len(seg) - hold):]
        self._otail = (tail + rest)[-hold:]
        return -1, None

    def _args_end(self, seg: str, start: int = 0, stop: Optional[int] = None) -> int:
        if self._gstr:
            return -1
        for i in range(start, len(seg) if stop is None else stop):
            ch = seg[i]
            if self._quote:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._quote = False
            elif self._depth == 0:
                if ch in "{[":
                    self._depth = 1
                elif not ch.isspace():
                    self._scan = False
                    self._stopped = i
                    return -1
            elif ch == '"':
                self._quote = True
            elif ch in "{[":
                self._depth += 1
            elif ch in "}]":
                self._depth -= 1
                if self._depth == 0:
                    self._scan = False
                    return i + 1
        return -1

    def in_args(self) -> bool:
        """True when the next character stands inside the arguments of an open
        call: in a string or a nested value of a harmony or Kimi call's JSON
        arguments, or, for a call the model writes itself, in its arguments'
        object, in a ``<|"|>`` string of a Gemma call, or anywhere after the
        opening of a native ``<function=NAME>`` call. False once :attr:`dead`."""
        if self.dead:
            return False
        if self.call:
            return self._scan and (self._quote or self._depth > 0)
        return (self._xml and not self._xdone) or (
            self._scan and (self._depth > 0 or self._quote or self._gstr))

    def keeps(self) -> bool:
        """True when a marker that comes next is kept as it is: it stands
        inside an open call's arguments (:meth:`in_args`), of a call that did
        not open in a think block."""
        return self.in_args() and (self.call or not self._in_think)

    def _kept(self, source: str) -> str:
        """*source*, a marker inside an open call's arguments, kept as it is
        and noted as written."""
        if self._scan:
            self._args_end(source)
        self.see(source)
        self._msg_start = self._ended = self._sect_start = False
        return source

    def close(self) -> str:
        """The close of the open call, noted as written; nothing for a call
        whose arguments held a marker, and after :attr:`dead`."""
        if self.dead:
            return ""
        self.call = self._scan = False
        self._otail = ""
        bare, self._bare, self._kimi = self._bare, False, False
        if self._tainted:
            self._tainted = False
            return ""
        out = "}" if bare else _CALL_CLOSE
        self.see(out)
        return out

    def marker(self, m: re.Match[str]) -> str:
        """The replacement for scrub match *m*, noted as written. A marker that
        ends a call, inside the arguments of an open call, is removed, and that
        call is never closed (:meth:`close`): its arguments are unfinished."""
        if self.dead:
            return ""
        group = str(m.lastgroup)
        if (group == _G_QUOTE and self._scan and not self.call and self._gemma
                and not self._quote):
            self._gstr = not self._gstr
            self.see(m.group())
            self._msg_start = self._ended = self._sect_start = False
            return m.group()
        if group == _G_QUOTE and self._scan and not self.call and self._quote:
            self.see(_ESCAPED_QUOTE)
            self._msg_start = self._ended = self._sect_start = False
            return _ESCAPED_QUOTE
        turn = _TURN_RE.match(m.group()) is not None
        kimi = group in (_G_KIMI_CALL, _G_KIMI_MARK)
        ends_call = (group in (_G_CALL, _G_THINK_OPEN, _G_THINK_CLOSE) or kimi
                     or (self._kimi and m.group() == _KIMI_ROLE_END)
                     or _HARMONY_BOUNDARY_RE.match(m.group()) is not None)
        if self.call:
            if (ends_call or turn) and self._scan and (self._quote or self._depth > 0):
                self._tainted = True
                if self._kimi:
                    self._sect_dead = True
                return ""
            if group != _G_QUOTE and self.keeps():
                return self._kept(m.group())
        elif turn and (self._scan or self._xml):
            self.dead = True
            return ""
        elif (group != _G_QUOTE or self._xml) and self.keeps():
            return self._kept(m.group())
        quoted = not self.call and (self._scan or self._xml)
        out = ""
        if self.call and ends_call:
            out = self.close()
        if kimi:
            replacement = self._kimi_marker(m.group(), group, quoted)
            if not self.call:
                self._written(replacement)
            self.see(replacement)
            self._msg_start = self._ended = False
            return out + replacement
        name_match = _HARMONY_CALL_NAME_RE.search(m.group()) if group == _G_CALL else None
        name = name_match.group(2) if name_match else ""
        builtin = (name_match is not None and not name_match.group(1)
                   and _HARMONY_BUILTIN_RE.fullmatch(name) is not None)
        source = m.group()
        opens = self._msg_start or (self._ended and source.startswith("<|start|>"))
        if builtin:
            replacement = _SCRUB_NO_CALL_RE.sub(
                _inert_replacement, m.group())
        elif group == _G_CALL and not opens:
            replacement = " ".join(_HARMONY_SPECIAL_RE.sub(" ", source).split()) + " "
        elif group == _G_CALL:
            replacement = "\n" + _THINK_CLOSE if self.think else ""
            self._split.feed(replacement)
            self._call_ended_think = self.think
            replacement += '<tool_call>\n{"name": "' + name + '", "arguments": '
            self.call = self._scan = True
            self._xml = False
            self._depth = 0
            self._quote = self._escape = False
        elif group == _G_THINK_CLOSE and not self.think and self._call_ended_think:
            replacement = "\n"
            self._call_ended_think = False
        elif (group == _G_THINK_CLOSE and not self.think and "final" in source
              and not self._tail):
            replacement = ""
        elif (group in (_G_NAMED_OPEN, _G_NAMED_CLOSE)
              and self._split.names_tag(m.string[m.end():m.end() + _NAME_GAP])):
            replacement = source
        else:
            replacement = _SCRUB_REPLACEMENTS[group]
        if not self.call:
            self._written(replacement)
        self.see(replacement)
        if _HARMONY_END_RE.fullmatch(source):
            self._msg_start, self._ended = False, True
        elif source.startswith("<|start|>") and group != _G_CALL:
            self._msg_start, self._ended = self._msg_start or self._ended, False
        else:
            self._msg_start = self._ended = False
        return out + replacement

    def _kimi_marker(self, source: str, group: str, quoted: bool) -> str:
        """The replacement for the Kimi section marker or call header *source*
        (scrub group *group*), with no call open; *quoted* when it stands inside
        a call the model writes itself."""
        if quoted:
            return source
        if group == _G_KIMI_CALL:
            if self._section and self._sect_dead:
                return ""
            if self.think or self._split.in_code():
                return _kimi_header_text(source)
            name_match = _KIMI_CALL_NAME_RE.match(source)
            name = name_match.group(1) if name_match else ""
            wrapped = self._section and self._sect_start
            self._sect_start = False
            self._sect_ok = wrapped
            self.call = self._scan = self._kimi = True
            self._bare = not wrapped
            self._xml = False
            self._depth = 0
            self._quote = self._escape = False
            head = '{"name": "' + name + '", "arguments": '
            return "<tool_call>\n" + head if wrapped else head
        if source == _KIMI_SECTION_BEGIN:
            if self._split.in_code():
                return ""
            replacement = "\n" + _THINK_CLOSE if self.think else ""
            self._call_ended_think = self.think
            self._section = self._sect_start = self._sect_ok = True
            self._sect_dead = False
            return replacement
        if source == _KIMI_SECTION_END:
            self._section = self._sect_start = False
        elif source == _KIMI_CALL_END:
            self._sect_start = self._section and self._sect_ok and not self._sect_dead
        else:
            self._sect_start = False
        return ""


def _scrub_part(text: str, state: _ScrubState, rx: re.Pattern[str] = _SCRUB_RE,
                seams: Optional[list[int]] = None) -> str:
    """*text* scrubbed in one marker pass, continuing from *state* (which is
    advanced). With *seams*, the output offsets where a marker outside every
    call's arguments was removed or rewritten (both ends of its replacement)
    are appended to it, in order."""
    out: list[str] = []
    size = 0

    def emit(s: str) -> None:
        nonlocal size
        if s:
            out.append(s)
            size += len(s)

    def copied(seg: str) -> None:
        while seg and not state.dead:
            k = state.text(seg)
            if k < 0:
                emit(seg)
                return
            emit(seg[:k])
            emit(state.close())
            seg = seg[k:]

    pos = 0
    for m in rx.finditer(text):
        copied(text[pos:m.start()])
        inside = state.keeps()
        replacement = state.marker(m)
        if seams is not None and not inside and replacement != m.group():
            seams.append(size)
            if replacement:
                seams.append(size + len(replacement))
        emit(replacement)
        pos = m.end()
    copied(text[pos:])
    return "".join(out)


def _scrub_seams(text: str, seams: list[int]) -> tuple[str, list[int]]:
    """``(text, seams)`` after one marker pass after the first: every match of
    ``_SCRUB_NO_CALL_RE`` that a seam (an offset where an earlier pass removed
    or rewrote a marker, *seams* in order) stands in, after its first
    character and up to its end, is rewritten as :func:`_inert_replacement`
    gives it; every other match is left as it is. The seams returned are those
    of the text returned: the ones kept, moved with the text, and both ends of
    each rewrite."""
    out: list[str] = []
    new: list[int] = []
    size = 0
    pos = 0
    at = 0
    k = 0
    n = len(seams)
    while True:
        m = _SCRUB_NO_CALL_RE.search(text, at)
        if m is None:
            break
        i = bisect.bisect_right(seams, m.start())
        if i >= n or seams[i] > m.end():
            at = m.start() + 1
            continue
        while k < n and seams[k] <= m.start():
            new.append(size + seams[k] - pos)
            k += 1
        size += m.start() - pos
        out.append(text[pos:m.start()])
        while k < n and seams[k] <= m.end():
            k += 1
        replacement = _inert_replacement(m)
        new.append(size)
        if replacement:
            out.append(replacement)
            size += len(replacement)
            new.append(size)
        pos = at = m.end()
    if not out:
        return text, seams
    while k < n:
        new.append(size + seams[k] - pos)
        k += 1
    out.append(text[pos:])
    return "".join(out), sorted(set(new))

# The same alternation with every turn-open marker matched bare, as one marker
# pass matched it before a turn-open marker waited out the inert markers after
# it. ScrubMap maps this one pass.
_ONE_PASS_RE = re.compile(_SCRUB_RE.pattern.replace("(?!" + _INERT_AHEAD + ")", ""))


_MAX_SCRUB_PASSES = 32


def _scrub_once(text: str) -> str:
    """*text* with every match rewritten as a pass after the first rewrites a
    marker an earlier pass exposed (:func:`_scrub_seams`): a harmony call
    header is scrubbed like one addressed to a built-in tool, and Kimi markers
    stay as they are."""
    return _SCRUB_NO_CALL_RE.sub(_inert_replacement, text)


_QUOTE_TOKEN = '<|"|>'


def _settled(out: str, start: _ScrubState, state: _ScrubState) -> str:
    """*out* once more from *start*, the state the scrub began in. A later pass
    keeps a Gemma quote token as it is, and one that removing a nested marker
    exposed was never read by a pass that knows whether a Gemma call is open;
    reading the result again does, so scrubbing twice equals scrubbing once.
    *state* ends as that last reading leaves it."""
    for _ in range(_MAX_SCRUB_PASSES):
        if _QUOTE_TOKEN not in out:
            return out
        again = start.copy()
        text = _scrub_part(out, again)
        if text == out:
            return out
        out = text
        state.assign(again)
    return out


def _scrub_all(text: str, state: _ScrubState) -> str:
    """*text* scrubbed to a fixed point: the first pass continues from *state*
    (which is advanced), the later passes are :func:`_scrub_seams`, so they
    rewrite only a marker that an earlier pass exposed, never one the first
    pass kept inside a call's arguments."""
    start = state.copy()
    seams: list[int] = []
    out = _scrub_part(text, state, seams=seams)
    for _ in range(_MAX_SCRUB_PASSES - 1):
        if out is text or out == text:
            return _settled(out, start, state)
        text = out
        out, seams = _scrub_seams(text, seams)
    if out is text or out == text:
        return _settled(out, start, state)
    from localm.debuglog import logger
    logger.warning(
        "scrub_text still changed the text after %d passes; markers nested that "
        "deep were left in the reply", _MAX_SCRUB_PASSES)
    return out


def scrub_text(text: str) -> str:
    """Apply marker normalisation/removal to a complete text chunk.

    Repeats the single marker pass until the text stops changing, so removing a
    marker that sat inside another one (``<|start_header_id|><|message|>
    <|end_header_id|>``) also removes the marker it exposed, and the result is
    a fixed point. Gives up after ``_MAX_SCRUB_PASSES`` passes and logs a
    warning; the text returned then still holds markers nested that deep."""
    return _scrub_all(text, _ScrubState())


class ScrubMap:
    """Where each part of :func:`scrub_text`'s output came from, for a text
    that only grows.

    Maps one marker pass in which a turn-open marker is matched bare. For a text
    that needs another pass (a marker nested inside another marker, or a
    turn-open marker followed by inert markers and then its role word) the
    spans rebuild the first pass's output, which differs from
    :func:`scrub_text`'s; LogprobAligner then refuses the reply with
    LogprobAlignmentError instead of aligning against the wrong text.

    :meth:`spans` takes the text so far (each call's text must extend the
    previous call's) and returns ``(src_start, src_end, out_start, out_end,
    replacement)`` tuples covering the text and ``scrub_text(text)`` end to end,
    in order: ``replacement`` is None for text copied unchanged and the
    replacement string for a rewritten marker. Text within ``_MARKER_HOLD``
    characters of the end is mapped as if the text ended there; a marker it
    turns into once more text arrives is mapped on a later call. The close of
    a harmony call is a replacement span with ``src_start == src_end``."""

    def __init__(self) -> None:
        self._final: list[tuple[int, int, int, int, Optional[str]]] = []
        self._src = 0
        self._out = 0
        self._state = _ScrubState()
        self._spans: list[tuple[int, int, int, int, Optional[str]]] = []
        self._seen = -1

    def spans(self, text: str) -> list[tuple[int, int, int, int, Optional[str]]]:
        n = len(text)
        if n == self._seen:
            return self._spans
        tail: list[tuple[tuple[int, int, int, int, Optional[str]], _ScrubState, _ScrubState]] = []
        state = self._state.copy()
        src, out = self._src, self._out

        def copied(s0: int, s1: int) -> int:
            o = out
            while s0 < s1:
                if state.dead:
                    tail.append(((s0, s1, o, o, ""), state.copy(), state.copy()))
                    break
                before = state.copy()
                k = state.text(text[s0:s1])
                stop = s1 if k < 0 else s0 + k
                tail.append(((s0, stop, o, o + stop - s0, None), before, state.copy()))
                o += stop - s0
                if k < 0:
                    break
                before = state.copy()
                close = state.close()
                tail.append(((stop, stop, o, o + len(close), close), before, state.copy()))
                o += len(close)
                s0 = stop
            return o

        for m in _ONE_PASS_RE.finditer(text, src):
            out = copied(src, m.start())
            before = state.copy()
            replacement = state.marker(m)
            tail.append(((m.start(), m.end(), out, out + len(replacement), replacement),
                         before, state.copy()))
            out += len(replacement)
            src = m.end()
        copied(src, n)
        settled = n - _MARKER_HOLD
        rest: list[tuple[int, int, int, int, Optional[str]]] = []
        for i, (span, before, after) in enumerate(tail):
            s0, s1, o0, o1, replacement = span
            if ((s1 <= settled) if replacement is None
                    else (s0 <= settled) if s0 == s1 else (s0 < settled)):
                _join_span(self._final, span)
                self._state = after
            elif replacement is None and s0 < (split := _split_point(text, s0, settled)):
                cut = split - s0
                _join_span(self._final, (s0, split, o0, o0 + cut, None))
                before.text(text[s0:split])
                self._state = before
                rest = [(split, s1, o0 + cut, o1, None)] + [t[0] for t in tail[i + 1:]]
                break
            else:
                rest = [t[0] for t in tail[i:]]
                break
        if self._final:
            self._src, self._out = self._final[-1][1], self._final[-1][3]
        spans = list(self._final)
        for span in rest:
            _join_span(spans, span)
        self._spans = spans
        self._seen = n
        return self._spans


_DEFERRED_TURN_HOLD = _sre_parser.parse(_DEFERRED_TURN_RE.pattern).getwidth()[1]


def _split_point(text: str, s0: int, settled: int) -> int:
    """Where copied text ``text[s0:]`` can be cut at or before *settled* so
    that the piece before the cut is read as it is read inside the whole
    text: before a ``<`` that a deferred turn opener or the character after it
    could still follow (:meth:`_ScrubState._written`)."""
    if settled <= s0:
        return settled
    lt = text.find("<", max(s0, settled - _DEFERRED_TURN_HOLD), settled)
    cut = settled if lt < 0 else lt
    while cut > s0 and text[cut - 1] == "<":
        cut -= 1
    return cut


def _join_span(spans: list, span: tuple[int, int, int, int, Optional[str]]) -> None:
    """Append *span* to *spans*, merged into the last one when both are copied
    text and *span* continues it."""
    if spans and span[4] is None and spans[-1][4] is None and spans[-1][1] == span[0]:
        s0, _s1, o0, _o1, _r = spans[-1]
        spans[-1] = (s0, span[1], o0, span[3], None)
    else:
        spans.append(span)


def _tagged(items, ignorecase: bool) -> list:
    return [(op, av, ignorecase) for op, av in items]


# _SCRUB_RE's parse tree, read by _prefix_fits.
_SCRUB_TREE = _tagged(_sre_parser.parse(_SCRUB_RE.pattern, _SCRUB_RE.flags), False)


def _char_in_class(ch: str, members, ignorecase: bool) -> bool:
    c = _sre_constants
    for op, value in members:
        if op == c.LITERAL:
            if ch == chr(value) or (ignorecase and ch.lower() == chr(value).lower()):
                return True
        elif op == c.CATEGORY and value == c.CATEGORY_SPACE:
            if ch.isspace():
                return True
        elif op == c.CATEGORY and value == c.CATEGORY_DIGIT:
            if ch.isdecimal():
                return True
        elif op == c.RANGE:
            if value[0] <= ord(ch) <= value[1]:
                return True
        else:
            raise ValueError(f"unsupported character class member {op} {value}")
    return False


def _prefix_fits(items: list, s: str, k: int) -> bool:
    """True when ``s[k:]`` is a prefix of some string the parsed pattern
    *items* matches, i.e. more text could still complete a match there.

    Supports the constructs _SCRUB_RE uses (literals, ``\\s`` / ``\\d``
    classes, alternation, groups, bounded repeats, a lookahead at the end); raises
    ValueError on any other."""
    c = _sre_constants
    if k == len(s):
        return True
    if not items:
        return False
    (op, av, ignorecase), rest = items[0], items[1:]
    if op == c.LITERAL:
        ch = s[k]
        if ch == chr(av) or (ignorecase and ch.lower() == chr(av).lower()):
            return _prefix_fits(rest, s, k + 1)
        return False
    if op == c.IN:
        return _char_in_class(s[k], av, ignorecase) and _prefix_fits(rest, s, k + 1)
    if op == c.BRANCH:
        return any(_prefix_fits(_tagged(alt, ignorecase) + rest, s, k) for alt in av[1])
    if op == c.ASSERT_NOT:
        return _prefix_fits(rest, s, k)
    if op == c.ASSERT:
        return _prefix_fits(_tagged(av[1], ignorecase) + rest, s, k)
    if op == c.SUBPATTERN:
        _group, add_flags, _del_flags, sub = av
        inner = ignorecase or bool(add_flags & re.IGNORECASE)
        return _prefix_fits(_tagged(sub, inner) + rest, s, k)
    if op == c.MAX_REPEAT or op == c.MIN_REPEAT:
        lo, hi, sub = av
        if lo == 0 and _prefix_fits(rest, s, k):
            return True
        if hi == 0:
            return False
        again = (op, (max(lo - 1, 0), hi - 1, sub), ignorecase)
        return _prefix_fits(_tagged(sub, ignorecase) + [again] + rest, s, k)
    raise ValueError(f"unsupported regex construct {op}")


@functools.lru_cache(maxsize=4096)
def _could_become_marker(text: str) -> bool:
    """True when *text* is a prefix of some string scrub_text would rewrite."""
    return _prefix_fits(_SCRUB_TREE, text, 0)


_CODE_TOKEN_RE = re.compile(r"`+|\n[ \t]*\n")
# A line break with only blanks after it at the end of the text.
_OPEN_LINE_RE = re.compile(r"\n[ \t]*\Z")


class _CodeState:
    """Whether the visible reply text fed so far ends inside a markdown code
    span or fence, so a ``<think>`` written there is text and not a reasoning
    opener.

    A run of three or more backticks opens a fence that a run at least as long
    closes, unless a word follows that run (an info string, as in a fence
    opened with ``python``, closes none: ``_fence_close``); a shorter run
    opens an inline span that a run of the same length
    closes, and a blank line ends an unclosed span. A backtick run at the end of
    the text fed, and a line break with only blanks after it, are held until the
    next text settles them, so the state does not depend on how the text is cut
    into pieces."""

    __slots__ = ("fence", "span", "run", "line")

    def __init__(self) -> None:
        self.fence = 0
        self.span = 0
        self.run = 0
        self.line = False       # the text fed ends in a line break and blanks

    def copy(self) -> _CodeState:
        other = _CodeState()
        other.fence, other.span, other.run, other.line = (
            self.fence, self.span, self.run, self.line)
        return other

    def _settle(self, n: int, word: bool = False) -> None:
        if self.fence:
            if n >= self.fence and not word:
                self.fence = 0
        elif self.span:
            if n == self.span:
                self.span = 0
        elif n >= 3:
            self.fence = n
        else:
            self.span = n

    def advance(self, text: str) -> None:
        """Note *text*, the next visible text."""
        if not text:
            return
        data = ("\n" if self.line else "") + "`" * self.run + text
        self.run = 0
        self.line = _OPEN_LINE_RE.search(data) is not None
        for m in _CODE_TOKEN_RE.finditer(data):
            tok = m.group()
            if tok[0] != "`":
                self.span = 0
            elif m.end() == len(data):
                self.run = len(tok)
            else:
                after = data[m.end()]
                self._settle(len(tok), after.isascii() and (after.isalnum() or after == "_"))

    def in_code(self) -> bool:
        """True when the next character, which is not a backtick, is in code."""
        if self.run:
            self._settle(self.run)
            self.run = 0
        return bool(self.fence or self.span)


@functools.lru_cache(maxsize=16)
def _fence_close_re(fence: int) -> re.Pattern:
    return re.compile(r"(?<!`)`{%d,}(?![`\w])" % fence, re.ASCII)


def _fence_close(text: str, start: int, fence: int) -> Optional[re.Match]:
    """The first run of at least *fence* backticks after *start* in *text* that
    closes a fence open at *start* (``_CodeState``'s rule), or None. A run a
    word follows (an info string, as in a fence opened with ``python``) closes
    none."""
    return _fence_close_re(fence).search(text, start)


class _Line:
    """The line of answer text written last: whether something visible stands in it,
    and its last character."""

    __slots__ = ("visible", "last")

    def __init__(self) -> None:
        self.visible = False
        self.last = ""

    def copy(self) -> _Line:
        other = _Line()
        other.visible, other.last = self.visible, self.last
        return other

    def advance(self, text: str) -> None:
        if text:
            _head, brk, tail = text.rpartition("\n")
            self.visible = (bool(_DEFERRED_TURN_RE.sub("", tail).strip())
                            or (self.visible and not brk))
            self.last = text[-1]

    def names_tag(self, after: str) -> Optional[bool]:
        """Whether a tag that comes next, followed by *after*, is a word of the line
        (``the <think> tag``, ``"<think>"``) and opens no block: text stands before it
        with a space, a quote or a bracket, and behind it comes neither a line break
        nor, at once, the first word of a thought, nor ``_NAME_GAP`` blanks. None while
        *after* does not say."""
        if not self.visible or self.last not in _BEFORE_A_WORD:
            return False
        after = after[:_NAME_GAP]
        rest = after.lstrip(" \t")
        if not rest:
            return None if len(after) < _NAME_GAP else False
        return rest[0] not in "\r\n<" and (len(rest) < len(after) or not rest[0].isalnum())


_NAME_GAP = 64
_BEFORE_A_WORD = " \t\"'`\u201c\u2018([{*_"


def _exit_markers(exit_marker) -> tuple[str, ...]:
    """*exit_marker* (a text, several texts, or None) as a tuple of texts."""
    if isinstance(exit_marker, str):
        return (exit_marker,) if exit_marker else ()
    return tuple(m for m in (exit_marker or ()) if isinstance(m, str) and m)


def _find_exit(text: str, markers: tuple[str, ...], start: int = 0) -> int:
    """Where the first of *markers* in *text* from *start* begins, or -1."""
    found = [i for i in (text.find(m, start) for m in markers) if i != -1]
    return min(found) if found else -1


_CALL_HOLD_TAGS = (_QUOTE_TOKEN, *TURN_OPENERS, "<|start|>")


class _CallFollower:
    """Follows the calls the model writes itself (``_ScrubState``) through
    scrubbed answer text fed piece by piece, to tell whether the next
    character stands inside a call's arguments (:meth:`_ScrubState.in_args`).
    A ``<|"|>`` quote token, which opens and closes a string of a Gemma call,
    and a turn opener (:data:`_DEFERRED_TURN_RE`), which ends the reply inside a
    call's arguments, are read whole however the pieces cut them."""

    __slots__ = ("_state", "_held")

    def __init__(self) -> None:
        self._state = _ScrubState()
        self._held = ""

    def copy(self) -> _CallFollower:
        other = _CallFollower()
        other._state = self._state.copy()
        other._held = self._held
        return other

    def feed(self, text: str) -> None:
        """Note *text*, the next answer text."""
        text = self._held + text
        hold = max(_held_tag_suffix(text, tag) for tag in _CALL_HOLD_TAGS)
        self._held = text[len(text) - hold:] if hold else ""
        self._read(text[:len(text) - hold])

    def _read(self, text: str) -> None:
        state = self._state
        for i, part in enumerate(text.split(_QUOTE_TOKEN)):
            if state.dead:
                return
            if i:
                if state._scan and state._gemma and not state._quote:
                    state._gstr = not state._gstr
                else:
                    state._written(_QUOTE_TOKEN)
            if part and not state.dead:
                state._written(part)

    def in_args(self) -> bool:
        """True when the next character, which starts a ``<think>`` tag, stands
        inside the arguments of a call fed so far."""
        if self._held:
            self._read(self._held)
            self._held = ""
        return self._state.in_args()


# Blanks and the character behind them.
_NEXT_WORD_RE = re.compile(r"[ \t]{0,%d}[\s\S]?" % _NAME_GAP)


def split_think(text: str, exit_marker=None) -> tuple[str, str]:
    """Split *text* (already scrubbed to canonical ``<think>...</think>``) into
    ``(content, reasoning)``: the visible answer with the think block(s) removed,
    and the concatenated reasoning with the tags removed. An unclosed ``<think>``
    runs to the end, except that with *exit_marker* set (a text or several), an
    unclosed block that contains a marker ends where the first one begins and
    the rest is content (see ``gbnf.think_exit_marker``). Multiple blocks are
    concatenated. A ``<think>`` in a code span, or in a fence that a later
    run of backticks closes (``_fence_close``), is text of that code;
    in a fence nothing closes it opens a block: a model that left its fence
    open writes its reasoning there. A ``<think>`` inside the arguments of a
    call the model writes itself (:class:`_CallFollower`) is text of that
    call, and one that a line names (:meth:`_Line.names_tag`) is text of that line.

    Linear single pass: scans with ``str.find`` and slices each segment exactly
    once, and looks for the close of an open fence once per fence, so it stays
    O(n) even on pathologically interleaved tags.
    ThinkSplitter, which re-slices its whole buffer per tag, is used for the
    streaming path, where each piece is small."""
    content: list[str] = []
    reasoning: list[str] = []
    i, n, in_think = 0, len(text), False
    code = _CodeState()
    markers = _exit_markers(exit_marker)
    close_at = -1         # where the run that closes the open fence starts
    never = False         # nothing after it closes the open fence
    calls = _CallFollower()
    line = _Line()
    while i < n:
        if in_think:
            j = text.find(_THINK_CLOSE, i)
            if j == -1:
                m = _find_exit(text, markers, i)
                if m != -1:
                    reasoning.append(text[i:m])
                    content.append(text[m:])
                    break
                reasoning.append(text[i:])          # unclosed think runs to the end
                break
            reasoning.append(text[i:j])
            i = j + len(_THINK_CLOSE)
            in_think = False
        else:
            j = text.find(_THINK_OPEN, i)
            if j == -1:
                content.append(text[i:])
                break
            code.advance(text[i:j])
            calls.feed(text[i:j])
            line.advance(text[i:j])
            if calls.in_args():
                content.append(text[i:j + len(_THINK_OPEN)])
                code.advance(_THINK_OPEN)
                calls.feed(_THINK_OPEN)
                line.advance(_THINK_OPEN)
                i = j + len(_THINK_OPEN)
                continue
            opens = not code.in_code()
            if code.fence and not never and close_at < j + len(_THINK_OPEN):
                found = _fence_close(text, j + len(_THINK_OPEN), code.fence)
                close_at = found.start() if found else -1
                never = found is None
            if code.fence and never:
                opens = True
            elif opens:
                after = _NEXT_WORD_RE.match(text, j + len(_THINK_OPEN))
                opens = not line.names_tag(after.group() if after else "")
            if not opens:
                content.append(text[i:j + len(_THINK_OPEN)])
                code.advance(_THINK_OPEN)
                calls.feed(_THINK_OPEN)
                line.advance(_THINK_OPEN)
                i = j + len(_THINK_OPEN)
                continue
            content.append(text[i:j])
            i = j + len(_THINK_OPEN)
            in_think = True
    return "".join(content), "".join(reasoning)


_THINK_TAG_RE = re.compile(r"</?think>")


class LoneThinkClose:
    """Finds, in an answer text streamed piece by piece (its think blocks
    already split off), each ``</think>`` that no ``<think>`` opened, that
    starts its line and that stands outside code: a model whose template opens
    its reasoning for it, or that left its opening marker out, ends its
    reasoning with such a close (Gemma 4's ``<channel|>`` scrubs to one on a
    line of its own), so the answer text before it is reasoning. A close
    written within a line of text is a mention of the tag.

    :meth:`feed` returns the piece as ``(text, lone)`` parts in order: text
    parts with ``lone`` False, and each lone close as its tag with ``lone``
    True. A tail that may begin a tag is held until the next piece settles it;
    :meth:`flush` releases it at the end. The parts do not depend on how the
    text is cut into pieces."""

    def __init__(self) -> None:
        self._buf = ""
        self._code = _CodeState()
        self._open = False
        self._line_start = True   # only blanks since the last line break

    def _text(self, text: str, out: list[tuple[str, bool]]) -> None:
        if text:
            out.append((text, False))
            self._code.advance(text)
            rest = text.rstrip(" \t")
            if rest:
                self._line_start = rest.endswith("\n")

    def feed(self, piece: str) -> list[tuple[str, bool]]:
        self._buf += piece
        out: list[tuple[str, bool]] = []
        while True:
            m = _THINK_TAG_RE.search(self._buf)
            if m is None:
                hold = max(_held_tag_suffix(self._buf, _THINK_OPEN),
                           _held_tag_suffix(self._buf, _THINK_CLOSE))
                self._text(self._buf[:len(self._buf) - hold], out)
                self._buf = self._buf[len(self._buf) - hold:]
                return out
            self._text(self._buf[:m.start()], out)
            tag, self._buf = m.group(), self._buf[m.end():]
            if self._code.in_code():
                self._text(tag, out)
            elif tag == _THINK_OPEN:
                self._open = True
                self._text(tag, out)
            elif self._open or not self._line_start:
                self._open = False
                self._text(tag, out)
            else:
                out.append((tag, True))
                self._line_start = False

    def flush(self) -> list[tuple[str, bool]]:
        out: list[tuple[str, bool]] = []
        self._text(self._buf, out)
        self._buf = ""
        return out


def lone_think_end(text: str) -> int:
    """Where the answer starts in *text*, an answer text with its think blocks
    already split off: the end of its last lone ``</think>``
    (:class:`LoneThinkClose`), or 0 when it has none."""
    finder = LoneThinkClose()
    end = pos = 0
    for part, lone in finder.feed(text) + finder.flush():
        pos += len(part)
        if lone:
            end = pos
    return end


ASR_MARKER = "<asr_text>"
_ASR_LANGUAGE_RE = re.compile(r"language [^<\n]{0,40}" + re.escape(ASR_MARKER))


# A reasoning block at the start of a reply in marks that scrub_text leaves as they are.
_OTHER_THINKING = re.compile(r"\s*(?:\[THINK\].*\[/THINK\]|<\|START_THINKING\|>.*<\|END_THINKING\|>"
                             r"|\u25c1think\u25b7.*\u25c1/think\u25b7)", re.IGNORECASE | re.DOTALL)
_OTHER_OPENING = re.compile(r"\s*(?:\[THINK\]|<\|START_THINKING\|>|\u25c1think\u25b7)", re.IGNORECASE)


def has_thinking(text: str) -> Optional[bool]:
    """Whether the raw reply *text* has a reasoning block in it. None when it starts with
    an opening mark that never ends."""
    answer, reasoning = split_think(scrub_text(text))
    if reasoning.strip() or lone_think_end(answer) or _OTHER_THINKING.match(text):
        return True
    return None if _OTHER_OPENING.match(text) else False


def strip_asr_header(text: str) -> str:
    """*text* without the ``language <name>`` and ``<asr_text>`` header a
    Qwen3-ASR model opens each transcript with (``language None`` for a clip
    with no speech)."""
    return _ASR_LANGUAGE_RE.sub("", text).replace(ASR_MARKER, "")


def strip_think(text: str) -> str:
    """Visible content of *text* with every reasoning channel removed.

    Scrubs dialect markers to canonical ``<think>`` tags first (idempotent on
    already-scrubbed text), then drops the think channel, including an UNCLOSED
    trailing block (a truncated thinking reply must never leak scratchpad).

    This is the helper every INTERNAL consumer of model output runs before
    storing or parsing a reply (memory consolidation, episodic summaries, job
    results, compaction summaries, coder reflection). The /v1 routes already
    split reasoning for clients; this covers everything that never passes
    through them."""
    return split_think(scrub_text(text or ""))[0]


def _held_tag_suffix(s: str, tag: str) -> int:
    """Length of the longest proper prefix of *tag* that is a suffix of *s* -
    how much of the tail must be held back because it might begin *tag*."""
    k = min(len(s), len(tag) - 1)
    while k > 0:
        if s.endswith(tag[:k]):
            return k
        k -= 1
    return 0


class ThinkSplitter:
    """Stateful splitter for a token stream of already-scrubbed text.

    Feed each piece; get ``(content, reasoning)`` for that piece with the
    ``<think>`` / ``</think>`` tags removed and the reasoning routed out of the
    visible content. Tags split across pieces are handled by holding back a short
    tail until the next piece arrives; call :meth:`flush` at end of stream to
    release any held tail (an unterminated think block flushes as reasoning).

    With *exit_marker* set (a text or several), a marker inside a think block
    starts a held stretch: if the block then closes, the stretch was reasoning; if the stream
    ends with the block still open, it flushes as content. The result always
    equals ``split_think(text, exit_marker)`` over the whole stream: a
    ``<think>`` in an open fence is held, with all that follows it, until the
    fence closes (it was text of the code) or the stream ends (it opened a
    block). With *calls* (the default), a ``<think>`` inside the arguments of
    a call the model writes itself is text of that call, as in
    :func:`split_think`; without it, a call is text like any other. A
    ``<think>`` within a line is held until the next visible character or the end
    of the line says whether the line names it.

    After each :meth:`feed` or :meth:`flush`, ``spans`` holds the
    ``(start, end)`` offsets, in the whole stream fed so far, of the slices that
    call's content was cut from, in order.
    """

    def __init__(self, exit_marker=None, *, calls: bool = True) -> None:
        self._calls: Optional[_CallFollower] = _CallFollower() if calls else None
        self._buf = ""
        self._pos = 0            # stream offset of _buf[0]
        self._in_think = False
        self._exit_marker = exit_marker or None
        self._exits = _exit_markers(exit_marker)
        self._marked = False     # holding from exit_marker until </think> or the end
        self._scan = 0           # where the next </think> search in a held stretch starts
        self._code = _CodeState()
        self._fence_scan = 0     # where the search for the close of a held fence resumes
        self._close_at = -1      # stream offset where the run that closes the open fence starts
        self._never = False      # nothing after it closes the open fence
        self._final = False      # the stream has ended: nothing more can close a fence
        self._line = _Line()
        self.spans: list[tuple[int, int]] = []

    def copy(self) -> ThinkSplitter:
        other = ThinkSplitter(self._exit_marker, calls=False)
        other._calls = self._calls.copy() if self._calls is not None else None
        other._buf, other._pos, other._in_think = self._buf, self._pos, self._in_think
        other._marked, other._scan = self._marked, self._scan
        other._fence_scan, other._final = self._fence_scan, self._final
        other._close_at, other._never = self._close_at, self._never
        other._code = self._code.copy()
        other._line = self._line.copy()
        return other

    @property
    def in_thinking(self) -> bool:
        """True when the text fed so far ends inside a think block, and not in a
        stretch held from an exit marker."""
        return self._in_think and not self._marked

    def in_code(self) -> bool:
        """True when the next character of the answer text fed so far, which is
        not a backtick, stands in code. Reasoning is no answer text, so it
        never opens code. Text held from a ``<think>`` in an open fence counts
        as the code it is while that fence may still close."""
        if self._fence_scan:
            code = self._code.copy()
            code.advance(self._buf)
            return code.in_code()
        return self._code.in_code()

    def names_tag(self, after: str) -> bool:
        """Whether a reasoning tag that comes next, followed by *after*, is a word of the
        answer: in a code span, or named by its line (:meth:`_Line.names_tag`)."""
        if self._in_think or self._buf:
            return False
        return bool(self._code.copy().in_code() and not self._code.fence or self._line.names_tag(after))

    def _fence_opens(self) -> Optional[bool]:
        """Whether the ``<think>`` the buffer starts with, in an open fence,
        opens a block: False when a later run closes the fence, True when the
        stream ended with none, None while that is not settled."""
        start = self._pos + len(_THINK_OPEN)
        if self._never:
            return True
        if self._close_at >= start:
            return False
        found = _fence_close(self._buf, max(len(_THINK_OPEN), self._fence_scan),
                             self._code.fence)
        if found is not None and (found.end() < len(self._buf) or self._final):
            self._close_at = self._pos + found.start()
            return False
        if self._final:
            self._never = True
            return True
        return None

    def _skip(self, n: int) -> None:
        self._buf = self._buf[n:]
        self._pos += n

    def _take(self, n: int, out: list[str], content: bool) -> None:
        if n:
            out.append(self._buf[:n])
            if content:
                self.spans.append((self._pos, self._pos + n))
                self._code.advance(self._buf[:n])
                self._line.advance(self._buf[:n])
                if self._calls is not None:
                    self._calls.feed(self._buf[:n])
        self._skip(n)

    def feed(self, piece: str) -> tuple[str, str]:
        self._buf += piece
        self.spans = []
        out_c: list[str] = []
        out_r: list[str] = []
        while True:
            if self._in_think and self._marked:
                i = self._buf.find(_THINK_CLOSE, self._scan)
                if i == -1:
                    self._scan = max(0, len(self._buf) - len(_THINK_CLOSE) + 1)
                    break
                self._take(i, out_r, False)
                self._skip(len(_THINK_CLOSE))
                self._in_think = self._marked = False
                self._scan = 0
            elif self._in_think:
                i = self._buf.find(_THINK_CLOSE)
                m = _find_exit(self._buf, self._exits)
                if m != -1 and (i == -1 or m < i):
                    self._take(m, out_r, False)
                    self._marked = True
                    self._scan = 0
                    continue
                if i == -1:
                    hold = _held_tag_suffix(self._buf, _THINK_CLOSE)
                    for marker in self._exits:
                        hold = max(hold, _held_tag_suffix(self._buf, marker))
                    self._take(len(self._buf) - hold, out_r, False)
                    break
                self._take(i, out_r, False)
                self._skip(len(_THINK_CLOSE))
                self._in_think = False
            else:
                i = self._buf.find(_THINK_OPEN)
                if i == -1:
                    hold = _held_tag_suffix(self._buf, _THINK_OPEN)
                    self._take(len(self._buf) - hold, out_c, True)
                    break
                self._take(i, out_c, True)
                if self._calls is not None and self._calls.in_args():
                    self._take(len(_THINK_OPEN), out_c, True)
                    continue
                opens: Optional[bool] = not self._code.in_code()
                if self._code.fence:
                    opens = self._fence_opens()
                if opens is None:
                    self._fence_scan = max(len(_THINK_OPEN), len(self._buf.rstrip("`")))
                    break
                self._fence_scan = 0
                if opens and not self._code.fence:
                    named = self._line.names_tag(self._buf[len(_THINK_OPEN):])
                    if named is None and not self._final:
                        break
                    opens = not named
                if not opens:
                    self._take(len(_THINK_OPEN), out_c, True)
                    continue
                self._skip(len(_THINK_OPEN))
                self._in_think = True
        return "".join(out_c), "".join(out_r)

    def flush(self) -> tuple[str, str]:
        """Release the held tail at end of stream. A still-open think block
        flushes its remainder as reasoning, unless it is held from the exit
        marker; otherwise as content. A ``<think>`` held in a fence that never
        closed opens a block."""
        self._final = True
        content, reasoning = self.feed("")
        out: list[str] = []
        if self._in_think and not self._marked:
            self._take(len(self._buf), out, False)
            return content, reasoning + "".join(out)
        self._take(len(self._buf), out, True)
        return content + "".join(out), reasoning


# How many ``[TOOL_CALLS]`` tokens one reply may emit before the stream is cut.
_MARKER_FLOOD_LIMIT = 16
_TOOL_CALLS_RE = re.compile(r"\[TOOL_CALLS\]")


def _cut_marker_flood(chunk: str, seen: int) -> tuple[str, int, bool]:
    """``(chunk, seen, flooded)``: *chunk* cut before the marker that exceeds
    ``_MARKER_FLOOD_LIMIT`` (counting the *seen* markers of earlier chunks)."""
    for m in _TOOL_CALLS_RE.finditer(chunk):
        seen += 1
        if seen > _MARKER_FLOOD_LIMIT:
            return chunk[:m.start()], seen, True
    return chunk, seen, False


def _close_source(pieces: Iterator[str]) -> None:
    """Close *pieces* when it is a generator, which stops its generation."""
    close = getattr(pieces, "close", None)
    if close is not None:
        close()


def _note_marker_flood() -> None:
    from localm.debuglog import logger
    logger.warning(
        "model emitted [TOOL_CALLS] more than %d times in one reply; "
        "the reply was cut", _MARKER_FLOOD_LIMIT)


# A reply that only repeats itself: one text of at most _REPEAT_UNIT characters, over and
# over at the end of what was written, whatever running number opens its lines. In the thinking it ends the reply once it stands there
# _REPEAT_TIMES times and fills _REPEAT_THINKING characters, in the answer once it fills
# _REPEAT_ANSWER characters.
_REPEAT_UNIT = 4000
_REPEAT_TIMES = 5
_REPEAT_THINKING = 1000
_REPEAT_ANSWER = 20_000
# New characters between two looks, and how much of the end is searched for to find the text.
_REPEAT_LOOK = 200
_REPEAT_PROBE = 48


def _repeated_unit(tail: str, answer: Optional[int] = None) -> int:
    """The length of the text that the end of *tail* repeats often enough to end the
    reply: by the rule for thinking, or over *answer* characters for an answer; 0 when
    there is none."""
    size = len(tail)
    probe = tail[-_REPEAT_PROBE:]
    at = tail.rfind(probe, 0, size - 1) if size >= _REPEAT_THINKING else -1
    while at >= 0:
        unit = size - len(probe) - at
        if unit > _REPEAT_UNIT:
            return 0
        least = max(_REPEAT_THINKING, _REPEAT_TIMES * unit)
        if size >= least and tail[unit - least:] == tail[-least:-unit]:
            need = least if answer is None else max(least, answer)
            whole = size >= need and tail[unit - need:] == tail[-need:-unit]
            return unit if whole else 0
        at = tail.rfind(probe, 0, at + len(probe) - 1)
    return 0


# The number that opens a line of a list, also behind a quote, bullet, heading or bold mark.
_BOLD = r"(?:\*\*|__)?"
_BEFORE_NUMBER = r"[ \t]{0,40}(?:>[ \t]{0,9})?(?:[-*+][ \t]{1,9})?(?:#{1,6}[ \t]{1,9})?" + _BOLD
_LINE_NUMBER = re.compile(rf"(?m)^({_BEFORE_NUMBER})\d{{1,9}}({_BOLD}[.)]{_BOLD}[ \t])")
# A last line that was cut before its opening was whole.
_LINE_NUMBER_BEGUN = re.compile(rf"{_BEFORE_NUMBER}\d{{1,9}}{_BOLD}[.)]?{_BOLD}")
# A line longer than this has its opening behind it: longer than any _LINE_NUMBER.
_LINE_OPENING = 200


class _Unnumbered:
    """The end of a text that arrives in pieces, without the number that opens a line."""

    def __init__(self) -> None:
        self._tail = ""
        self._line = ""        # the current line, while its opening is not certain
        self._inside = False   # the opening of the current line is in _tail

    def feed(self, text: str) -> str:
        """Note *text*; the last ``_REPEAT_ANSWER`` characters so far."""
        if self._inside:
            head, end, text = text.partition("\n")
            self._tail += head + end
            self._inside = not end
        text = self._line + text
        start = text.rfind("\n") + 1
        self._tail = (self._tail + _LINE_NUMBER.sub(r"\1\2", text[:start]))[-_REPEAT_ANSWER:]
        self._line = text[start:]
        if len(self._line) > _LINE_OPENING:
            self._tail += _LINE_NUMBER.sub(r"\1\2", self._line)
            self._line, self._inside = "", True
        return (self._tail + _LINE_NUMBER.sub(r"\1\2", self._line))[-_REPEAT_ANSWER:]


class RepeatWatch:
    """Finds the place where a reply only repeats itself, whatever the pieces it arrives
    in. *thinking* says whether the text fed is thinking (True) or an answer (False); None
    for a reply that holds both, which is then told apart as :class:`ThinkSplitter` does
    with *exit_marker*."""

    def __init__(self, exit_marker=None, *, thinking: Optional[bool] = None) -> None:
        self._exit_marker = exit_marker
        self._thinking = thinking
        self._parts: list[str] = []
        self._tail = ""
        self._unnumbered = _Unnumbered()
        self._new: list[str] = []
        self._new_size = 0
        self._answer = False     # the repeated text at the end was seen to be no thinking

    def feed(self, piece: str) -> bool:
        """Note *piece*, the next text. True when the reply only repeats itself at its
        end now; looked at once in ``_REPEAT_LOOK`` characters."""
        if self._thinking is None:
            self._parts.append(piece)
        self._new.append(piece)
        self._new_size += len(piece)
        if self._new_size < _REPEAT_LOOK:
            return False
        new = "".join(self._new)
        self._tail = (self._tail + new)[-_REPEAT_ANSWER:]
        looks = (self._tail, self._unnumbered.feed(new))
        self._new, self._new_size = [], 0
        if self._thinking is not False and any(_repeated_unit(end) for end in looks):
            if self._thinking or not self._answer and self._ends_in_thinking():
                return True
            self._answer = True
        else:
            self._answer = False
        return not self._thinking and any(_repeated_unit(end, _REPEAT_ANSWER) for end in looks)

    def _ends_in_thinking(self) -> bool:
        text = "".join(self._parts)
        self._parts = [text]
        splitter = ThinkSplitter(self._exit_marker)
        splitter.feed(text)
        return splitter.in_thinking or bool(_OTHER_OPENING.match(text) and not _OTHER_THINKING.match(text))


def first_round(text: str) -> str:
    """*text* up to the end of the first round when it only repeats itself at its end
    (``_REPEAT_TIMES`` times and ``_REPEAT_THINKING`` characters or more), also when only
    the number that opens its lines changes; else *text*."""
    end = _first_round_end(text)
    if end is not None:
        return text[:end]
    last = text.rfind("\n") + 1
    whole = text[:last] if _LINE_NUMBER_BEGUN.fullmatch(text, last) else text
    numbers = [(m.end(1), m.start(2) - m.end(1)) for m in _LINE_NUMBER.finditer(whole)]
    end = _first_round_end(_LINE_NUMBER.sub(r"\1\2", whole)) if numbers else None
    if end is None:
        return text
    for at, size in numbers:
        if at >= end:
            break
        end += size
    return text[:end]


def _first_round_end(text: str) -> Optional[int]:
    """Where the first round of the text that *text* repeats at its end is over; None
    when it repeats none."""
    unit = _repeated_unit(text[-_REPEAT_ANSWER:])
    if not unit:
        return None
    start = len(text) - unit
    while start >= unit and text[start - unit:start] == text[start:start + unit]:
        start -= unit
    while start and text[start - 1] == text[start - 1 + unit]:
        start -= 1
    return start + unit


def _marker_end(buf: str, at: int) -> int:
    """End of the scrub_text match starting at *at* in *buf*, or *at* when
    none starts there."""
    m = _SCRUB_RE.match(buf, at)
    return at if m is None else m.end()


def _commit_point(buf: str) -> int:
    """How much of *buf* scrub_stream can scrub and release now.

    Holds from the first marker-start character whose text so far could still
    grow into a marker (only possible within the last ``_MARKER_HOLD``
    characters), then backs up to the start of any complete marker that would
    straddle the cut. Everything else is released."""
    n = len(buf)
    cut = n
    for i in range(max(0, n - _MARKER_HOLD), n):
        if buf[i] in _MARKER_START and _could_become_marker(buf[i:]):
            cut = i
            break
    moved = True
    while moved:
        moved = False
        for q in range(max(0, cut - _MARKER_HOLD), cut):
            if buf[q] in _MARKER_START and _marker_end(buf, q) > cut:
                cut = q
                moved = True
                break
    return cut


def _scrub_released(chunk: str, state: _ScrubState) -> Optional[tuple[str, _ScrubState]]:
    """``(_scrub_all(chunk, state), the advanced state)`` with *state* left as
    it was, or None when text that follows *chunk* could still change it: the
    end of the text is held back (:func:`_commit_point`) before the first marker
    pass or after any pass, as a marker removed in one pass can leave the end of
    the text open to a marker in the next."""
    if _commit_point(chunk) < len(chunk):
        return None
    after = state.copy()
    seams: list[int] = []
    text, out = chunk, _scrub_part(chunk, after, seams=seams)
    for _ in range(_MAX_SCRUB_PASSES - 1):
        if out is text or out == text:
            return _settled(out, state, after), after
        text = out
        if _commit_point(text) < len(text):
            return None
        out, seams = _scrub_seams(text, seams)
    after = state.copy()
    return _scrub_all(chunk, after), after


def scrub_stream(pieces: Iterator[str]) -> Iterator[str]:
    """Normalise/remove internal model markers in a text stream.

    Each piece is scrubbed and yielded as soon as it arrives, except text from
    a ``<`` or ``[`` that could still grow into a marker: a marker (or its
    optional role suffix, e.g. ``<|turn>model``) starting there can straddle
    two pieces, and scrubbing it early would strip the marker head and leak its
    tail as text. That tail stays buffered until the text from it can no
    longer grow into a longer marker match, or the stream ends. The cut never
    lands inside a marker.

    A stream that emits ``[TOOL_CALLS]`` more than ``_MARKER_FLOOD_LIMIT`` times
    is cut at that marker and the source iterator is closed, ending the
    generation.

    The scrubbing state (an open think block, an open harmony call) carries
    from piece to piece, so the output equals ``scrub_text`` of the whole
    stream.
    """
    buf = ""
    seen = 0
    state = _ScrubState()
    for piece in pieces:
        buf += piece
        cut = _commit_point(buf)
        if cut <= 0:
            continue
        chunk, counted, flooded = _cut_marker_flood(buf[:cut], seen)
        if flooded:
            out = _scrub_all(chunk, state)
        else:
            released = _scrub_released(chunk, state)
            if released is None:
                continue
            out, state = released
        buf = buf[cut:]
        seen = counted
        if out:
            yield out
        if flooded:
            _note_marker_flood()
            _close_source(pieces)
            return
    chunk, seen, flooded = _cut_marker_flood(buf, seen)
    buf = _scrub_all(chunk, state)
    if buf:
        yield buf
    if flooded:
        _note_marker_flood()
