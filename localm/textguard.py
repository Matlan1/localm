# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Text-guard: defang untrusted text so it cannot forge a prompt boundary.

``neutralise()`` escapes the LEADING delimiter of two dangerous token classes so
the literal token no longer exists while the text stays human-readable:

  1. localm frame markers (``<tool_result>``, ``<untrusted_content>``) - stops a
     body from ending / forging the fence it is wrapped in.
  2. chat-template CONTROL TOKENS (``<|im_start|>``, ``</s>``, ``[INST]``,
     ``<start_of_turn>`` ...) - stops ROLE forgery via the model's own
     delimiters, which both backends parse as special tokens.

This was originally the coder's indirect-prompt-injection defense
(``localm/plugins/coder/provenance.py``). It is HOISTED here because more than
one KERNEL consumer needs it now: the agent-memory layer (``localm/memory``)
neutralises every recalled memory before injecting it as trusted context, and a
kernel library importing from a *plugin* (coder) would be backwards - a plugin
may be disabled, and coder will later depend on memory, not the reverse. Coder
re-exports ``neutralise`` from here so its existing call sites and tests are
unchanged; the escaping is byte-for-byte identical to the original.

It BLOCKS nothing and adds no policy - it only hardens a text boundary. Apply it
ONLY to untrusted / laundering-path content (fetched pages, tool output, stored
memory), never to trusted file reads that legitimately contain these strings.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Optional

# Frame markers localm owns. The body of untrusted content must not be able to
# contain a literal one (or it could end / forge the frame). Match an opening or
# closing tag, tolerant of case and stray whitespace (``</ tool_result >``,
# ``<TOOL_RESULT>`` ...). Only the leading ``<`` is rewritten, so the rest of the
# text stays legible to the model.
# The whitespace tolerance is DE-AMBIGUATED, not bounded. ``\s*/?\s*`` is two
# adjacent unbounded quantifiers whenever ``/?`` matches empty, and both can claim
# the same whitespace, so a hostile ``'<' + ' ' * n`` costs O(n^2): measured 0.49s
# / 6.19s / 46.6s at 5,000 / 20,000 / 60,000 spaces (a repeat of the 60,000 case
# under the box-wide lock, on a box loaded to 100% CPU by other work, read 66.3s -
# both are upper bounds and the conclusion is the same), and 60,000 is exactly what
# POST /api/web/fetch accepts via max_chars, on remote-fetched page text.
# Moving the slash INSIDE the optional group removes the ambiguity: when the group
# does not participate there is only ONE ``\s*``, so there is only one way to match
# a whitespace run. Same language as the original (0 divergences over 200,000
# adversarial strings), and linear - the same 60,000-space input costs 0.0026s.
#
# Deliberately NOT bounded (an earlier revision used ``\s{0,8}``). This is an
# anti-evasion control: nothing in the codebase parses the closing fence, so its
# only consumer is the MODEL, a fuzzy reader. Any finite bound hands an attacker a
# trivial bypass by typing one more space, and here the bound bought nothing -
# the unbounded form is equally linear. ``_SPECIAL_RE`` below is bounded
# ({0,200}?) because it matches a token whose length is genuinely bounded, which
# is a different situation.
_FRAME_RE = re.compile(
    r"<((?:\s*/)?\s*(?:tool_result|untrusted_content|remembered_facts))",
    re.IGNORECASE,
)

# Chat-template CONTROL TOKENS for the model families localm serves. Both backends
# tokenise the templated prompt with special-token parsing ON (GGUF llama_tokenize
# parse_special=True; HF tokenizer without split_special_tokens), so a literal
# control token in an untrusted body is parsed as a REAL role delimiter and can
# forge a system/assistant turn. We defang the leading delimiter so the byte
# sequence no longer matches the tokenizer's special-token trie, keeping the text
# legible. Best-effort and family-aware, covering ChatML, Llama-2/3, Mistral,
# Gemma, Qwen, Phi, GPT-style, EXAONE and GLM markers; the general fix is
# tokenising untrusted spans with special parsing off (a backend-level change).
# The pipe delimiter is matched as a CLASS of the ASCII bar (U+007C) and the
# FULLWIDTH bar (U+FF5C) that DeepSeek-R1 uses (the fullwidth <|Assistant|>).
# Requiring a pipe right after "<" and right before ">" precisely targets the
# <|...|> family (ChatML, Llama-3, Qwen, GPT, Phi, Cohere, DeepSeek) WITHOUT
# matching generics like Map<string, A|B>. An exotic pipe confusable or a
# non-pipe special token of a future family would need adding here.
_PIPE = r"[|｜]"   # ASCII bar U+007C and fullwidth bar U+FF5C (DeepSeek)
_SPECIAL_RE = re.compile(
    r"<" + _PIPE + r"[^<>\n]{0,200}?" + _PIPE + r">"  # <|...|> incl fullwidth pipe
    r"|<\|?/?tool_call\|?>"                  # Gemma native tool-call markers
    r"|<\|(?:turn|channel|tool|tool_response|image|audio)>"   # Gemma 4 opening markers
    r"|<(?:turn|channel|tool|tool_response|image|audio)\|>"   # Gemma 4 closing markers
    r"|<</?SYS>>"                            # <<SYS>>  <</SYS>>  (Llama-2 / Mistral)
    r"|</?s>"                                # <s>  </s>          (Llama-2 / Mistral BOS/EOS)
    r"|<(?:start|end)_of_turn>"              # Gemma turn markers
    r"|<(?:sop|eop)>"                        # GLM / ChatGLM turn-prefix markers
    r"|<(?:bos|eos|pad|unk|mask|cls|sep)>"   # sentinel tokens
    # Bracket control tokens. Each is an allowlist of literal role/tool names, so
    # ordinary [INFO]-style log lines and OCaml [|array|] literals are left alone.
    # Mistral: a forged [TOOL_CALLS] / [AVAILABLE_TOOLS] can fake a tool call.
    r"|\[/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_CALLS|TOOL_RESULTS?)\]"
    # EXAONE role delimiters, the bracket-pipe counterpart of the <|...|> family.
    r"|\[\|(?:system|user|assistant|tool|endofturn)\|\]"
    # GLM / ChatGLM mask tokens, which open a templated conversation.
    r"|\[[gs]?MASK\]",
    re.IGNORECASE,
)


def _defang_special(m: re.Match) -> str:
    """Escape the leading delimiter of a matched control token so it is inert."""
    s = m.group(0)
    if s.startswith("["):
        return "&#91;" + s[1:]
    return "&lt;" + s[1:]


def neutralise(text: str) -> str:
    """Defang frame markers AND chat-template control tokens in untrusted content.

    Two passes, both escaping only the leading delimiter so the literal token no
    longer exists while the text stays readable:
      1. tool_result / untrusted_content frame tags  (``</tool_result>`` ->
         ``&lt;/tool_result>``) - stops textual fence forgery / escape.
      2. model control tokens (``<|im_start|>``, ``</s>``, ``[INST]``,
         ``<start_of_turn>`` ...) - stops ROLE forgery via the model's real
         delimiters, which both backends would otherwise parse as special tokens.
    Ordinary ``<`` in fetched code (``a < b``, ``vector<int>``) is left alone, and
    existing ``&lt;`` is untouched. Apply only to untrusted / laundering-path
    content, never to trusted file reads.
    """
    if not text:
        return text
    text = _FRAME_RE.sub(r"&lt;\1", text)
    text = _SPECIAL_RE.sub(_defang_special, text)
    return text


def _normalise_spans(spans, length: int) -> tuple[tuple[int, int], ...]:
    """Clamp *spans* to ``[0, length]``, drop empties, sort and merge overlaps."""
    cleaned = []
    for item in spans or ():
        start, end = int(item[0]), int(item[1])
        start = max(0, min(start, length))
        end = max(0, min(end, length))
        if end > start:
            cleaned.append((start, end))
    cleaned.sort()
    merged: list[tuple[int, int]] = []
    for start, end in cleaned:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


class GuardedText(str):
    """A ``str`` that records which of its character ranges came from untrusted input.

    It IS a ``str``: every existing consumer keeps working unchanged.
    ``untrusted_spans`` holds non-overlapping ``(start, end)`` character offsets
    into this string, ascending, marking text that a backend must tokenise with
    special-token parsing OFF.

    The annotation is dropped by anything that produces a plain ``str`` (an
    f-string, ``+``, ``.strip()``, a JSON round trip). A consumer that finds no
    annotation must read that as "no ranges are known", which degrades to the
    text-level ``neutralise()`` defence, never as "this text is safe to parse".
    Build annotated text with :func:`compose`, which is why an f-string is not
    used at a converted call site.
    """

    __slots__ = ("untrusted_spans",)

    def __new__(cls, text: str = "", untrusted_spans=()) -> GuardedText:
        obj = super().__new__(cls, text)
        obj.untrusted_spans = _normalise_spans(untrusted_spans, len(obj))
        return obj


class _Untrusted:
    """A ``compose()`` part whose text is untrusted. Built by :func:`untrusted_span`."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


_RE_NOT_UNICODE = re.compile("[\ud800-\udfff]")


def untrusted_span(text) -> _Untrusted:
    """Mark *text* as untrusted for :func:`compose`, defanging it via ``neutralise()``.

    ``neutralise()`` is applied here so that marking a span untrusted and
    defanging it cannot drift apart. It is idempotent, so a call site that
    already neutralised its text may pass the result in unchanged.
    """
    return _Untrusted(neutralise("" if text is None else str(text)))


# A word of a chat template that can be a mark: anything like ``<think>``, ``<|user|>`` or ``[INST]``.
_TEMPLATE_WORD_RE = re.compile(r"<[|/]{0,2}[A-Za-z_][\w.:-]{0,60}\|?>|\[/?[A-Z_]{2,40}\]")
# The marks the models' vocabularies hold, in a text; other tags (``<div>``, ``[ERROR]``) are none.
_MARK_RE = re.compile(
    r"<[|\uff5c][^\s<>|\uff5c]{1,60}[|\uff5c]?>|</?[A-Za-z_]\w{0,60}\|>"
    r"|</?(?:think|tools?|tool_calls?|tool_response|arg_key|arg_value|(?:start|end)_of_\w{1,20}|begin_of_\w{1,20}"
    r"|image_soft_token|image|video|audio|s|bos|eos|pad|unk|mask|unused\d{1,4})>"
    r"|\[/?(?:INST|THINK|TOOL_[A-Z]{1,20}|AVAILABLE_TOOLS|SYSTEM_PROMPT|MODEL_SETTINGS|ARGS|CALL_ID|IMG(?:_[A-Z]{1,8})?"
    r"|(?:BEGIN_)?AUDIO)\]")
_KNOWN_MARKS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def as_text(text: str) -> str:
    """*text* as content in which no word is a mark for the model, such as a file it
    reads: one whole range of a :class:`GuardedText`, the text itself unchanged. Text
    that holds no such word is returned as it is."""
    if untrusted_spans_of(text) or not _MARK_RE.search(text):
        return text
    return GuardedText(text, ((0, len(text)),))


def whole_marks(template: Optional[str], encode: Callable[[str], list[int]],
                decode: Callable[[list[int]], str]) -> tuple[str, ...]:
    """The marks of the chat *template* that *encode*, which parses no special token,
    still turns into one token, and that :func:`cut_marks` turns into several with the
    same text."""
    found = []
    for mark in dict.fromkeys([*_KNOWN_MARKS, *_TEMPLATE_WORD_RE.findall(template or "")]):
        if len(encode(mark)) == 1:
            cut = _cut_of(mark)
            parts = [encode(mark[:cut]), encode(mark[cut:])]
            ids = [*parts[0], *parts[1]]
            if all(parts) and decode(ids) == mark:
                found.append(mark)
    return tuple(found)


def _cut_of(mark: str) -> int:
    """How many characters of *mark* stand before its name: 2 for ``</think>``."""
    return max(1, len(mark) - len(mark.lstrip("<[|/")))


def cut_marks(text: str, marks: Iterable[str]) -> list[str]:
    """*text* in pieces that join to it, cut before the name of each of *marks* in it."""
    words = sorted(marks, key=len, reverse=True)
    if not words:
        return [text]
    pieces, at = [], 0
    for m in re.finditer("|".join(map(re.escape, words)), text):
        cut = m.start() + _cut_of(m[0])
        pieces.append(text[at:cut])
        at = cut
    return [*pieces, text[at:]]


def compose(*parts) -> GuardedText:
    """Concatenate *parts* into one :class:`GuardedText`, recording untrusted ranges.

    A plain ``str`` part is trusted. A part from :func:`untrusted_span` is recorded as
    an untrusted range. A :class:`GuardedText` part contributes its own ranges,
    shifted into the result, so composed blocks nest.
    """
    chunks: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for part in parts:
        if isinstance(part, _Untrusted):
            piece = part.text
            if piece:
                spans.append((pos, pos + len(piece)))
        elif isinstance(part, GuardedText):
            piece = str(part)
            spans.extend((pos + a, pos + b) for a, b in part.untrusted_spans)
        elif part is None:
            piece = ""
        else:
            piece = str(part)
        chunks.append(piece)
        pos += len(piece)
    return GuardedText("".join(chunks), spans)


def compose_join(separator: str, parts) -> GuardedText:
    """``separator.join(parts)`` as a :func:`compose`, preserving untrusted ranges."""
    interleaved: list = []
    for i, part in enumerate(parts):
        if i:
            interleaved.append(separator)
        interleaved.append(part)
    return compose(*interleaved)


def written_out(value: Any) -> Any:
    """*value* with every character that is not valid Unicode written out, such as
    ``caf\\xe9.py`` for a file name in another encoding.

    A string without such a character is returned as it is, any other keeps its
    untrusted ranges. The strings in a dict, a list or a tuple are written out in a
    copy of it; anything else is returned as it is."""
    if isinstance(value, dict):
        return {written_out(k): written_out(v) for k, v in value.items()}
    if isinstance(value, list):
        return [written_out(v) for v in value]
    if isinstance(value, tuple):
        return tuple(written_out(v) for v in value)
    if not isinstance(value, str) or not _RE_NOT_UNICODE.search(value):
        return value
    if spans := untrusted_spans_of(value):
        return compose(*(_Untrusted(written_out(piece)) if untrusted else written_out(piece)
                         for piece, untrusted in split_by_trust(str(value), spans)))
    return _RE_NOT_UNICODE.sub(lambda m: (
        f"\\x{ord(m[0]) - 0xdc00:02x}" if 0xdc80 <= ord(m[0]) <= 0xdcff
        else f"\\u{ord(m[0]):04x}"), str(value))


def untrusted_spans_of(value) -> tuple[tuple[int, int], ...]:
    """The untrusted ranges recorded on *value*, or ``()`` when it carries none."""
    spans = getattr(value, "untrusted_spans", ())
    if not isinstance(spans, tuple):
        return ()
    return spans


# Private-use bracketing keeps a probe sentinel out of any real chat template's
# own vocabulary; the uuid4 nonce keeps it unguessable by message content.
_SENTINEL_OPEN = "\ue000"
_SENTINEL_CLOSE = "\ue001"


# The whitespace a chat template's trim strips from both ends of a message
# (C isspace() in llama.cpp's built-in formatters, Jinja's |trim). ASCII only.
_TRIM_CHARS = " \t\n\r\v\f"


def content_spans_via_sentinels(contents, render, rendered) -> Optional[list[tuple[int, int, int]]]:
    """Locate each of *contents* inside *rendered*, or return ``None``.

    *render* takes a list of replacement contents and returns the template's
    output for them. This calls it once with a unique sentinel per content,
    substitutes the real contents back into that skeleton, and requires the
    result to EQUAL *rendered*. Offsets are only returned when that holds, so a
    template that escapes, reorders, drops or duplicates content yields
    ``None`` instead of a wrong offset, and nothing is ever searched for inside
    the rendered output.

    A template that TRIMS a content's leading and trailing whitespace
    (llama.cpp's built-in llama3 and gemma formatters, Jinja's ``|trim``) is
    located too: for each content the verbatim text is tried first and the
    ``_TRIM_CHARS``-stripped text second, whichever the rendered text continues
    with at that position (followed by the template's next wrapper, so trailing
    whitespace the template emitted itself is not mistaken for the content's).
    The equality check at the end still gates the result.

    Each returned item is ``(start, end, lead)``: the rendered range holding
    the content as it survived, and the number of leading characters the
    template stripped (0 when the content is verbatim). :func:`map_untrusted_ranges`
    uses *lead* to shift a content's own ranges and clips them to the range.
    """
    import uuid

    nonce = uuid.uuid4().hex
    sentinels = [
        _SENTINEL_OPEN + str(i) + "-" + nonce + _SENTINEL_CLOSE
        for i in range(len(contents))
    ]
    try:
        skeleton = render(sentinels)
    except Exception:
        return None
    if not isinstance(skeleton, str):
        return None

    positions: list[int] = []
    pos = 0
    for sentinel in sentinels:
        found = skeleton.find(sentinel, pos)
        if found < 0:
            return None
        positions.append(found)
        pos = found + len(sentinel)
    wrappers = [skeleton[:positions[0]]] if sentinels else [skeleton]
    for i in range(1, len(sentinels)):
        wrappers.append(skeleton[positions[i - 1] + len(sentinels[i - 1]):positions[i]])
    if sentinels:
        wrappers.append(skeleton[positions[-1] + len(sentinels[-1]):])

    rebuilt: list[str] = []
    spans: list[tuple[int, int, int]] = []
    out_len = 0
    for i, content in enumerate(contents):
        wrapper = wrappers[i]
        rebuilt.append(wrapper)
        out_len += len(wrapper)
        following = wrappers[i + 1]
        if rendered.startswith(content + following, out_len):
            piece, lead = content, 0
        else:
            stripped = content.strip(_TRIM_CHARS)
            if stripped == content or not rendered.startswith(stripped + following, out_len):
                return None
            piece = stripped
            lead = len(content) - len(content.lstrip(_TRIM_CHARS))
        spans.append((out_len, out_len + len(piece), lead))
        rebuilt.append(piece)
        out_len += len(piece)
    rebuilt.append(wrappers[-1])

    if "".join(rebuilt) != rendered:
        return None
    return spans


def map_untrusted_ranges(content_spans, per_content_spans) -> tuple[tuple[int, int], ...]:
    """Shift each content's own untrusted ranges into rendered-text coordinates.

    A content span is ``(start, end)`` or ``(start, end, lead)`` as returned by
    :func:`content_spans_via_sentinels`. A range is shifted by *lead* (the
    characters a trimming template stripped from the front) and clipped to the
    span, so a range over stripped whitespace maps to nothing rather than to
    the template's own text.
    """
    ranges: list[tuple[int, int]] = []
    for span, local in zip(content_spans, per_content_spans, strict=True):
        start, end = span[0], span[1]
        lead = span[2] if len(span) > 2 else 0
        for a, b in local:
            lo = start + max(a - lead, 0)
            hi = start + max(min(b - lead, end - start), 0)
            if hi > lo:
                ranges.append((lo, hi))
    return tuple(ranges)


def slice_guarded(value, start: int, end: int) -> GuardedText:
    """``value[start:end]`` as a :class:`GuardedText`, with its ranges remapped.

    Ranges that only partly overlap the slice are clipped to it, so a call site
    that truncates annotated text keeps the annotation over whatever survives
    instead of dropping it the way plain slicing does.
    """
    text = str(value)
    length = len(text)
    start = max(0, min(start, length))
    end = max(start, min(end, length))
    kept = [
        (max(a, start) - start, min(b, end) - start)
        for a, b in untrusted_spans_of(value)
        if min(b, end) > max(a, start)
    ]
    return GuardedText(text[start:end], kept)


def split_by_trust(text: str, spans) -> list[tuple[str, bool]]:
    """Split *text* into ``(segment, is_untrusted)`` pairs that concatenate back to it."""
    out: list[tuple[str, bool]] = []
    pos = 0
    for start, end in _normalise_spans(spans, len(text)):
        if start > pos:
            out.append((text[pos:start], False))
        out.append((text[start:end], True))
        pos = end
    if pos < len(text) or not out:
        out.append((text[pos:], False))
    return out


# The fence localm writes around untrusted content in what the model reads
# (coder provenance.build_result_block, the jobs web tool). It is markup for the
# model, never part of an answer.
PROVENANCE_TAGS = ("<untrusted_content>", "</untrusted_content>")
_TAG_KEEP = max(len(t) for t in PROVENANCE_TAGS) - 1
_RE_PROVENANCE_TAG = re.compile(r"</?untrusted_content>", re.IGNORECASE)


class ProvenanceTagScrubber:
    """Removes the provenance fence tags (``PROVENANCE_TAGS``, any case) from a
    model's answer, given whole or as a stream of pieces: the text they wrap
    stays. A tag that stands in code, after a code fence no fence has closed
    yet or after an unmatched backtick on its line, is text the answer shows
    and stays. :meth:`feed` returns the text that can be shown so far, holding
    back at most the start of one tag; :meth:`finish` returns the rest."""

    def __init__(self) -> None:
        self._pending = ""
        self._fences = 0          # code fences before the pending text
        self._line_ticks = 0      # backticks on the pending text's line before it

    def _count(self, seg: str) -> None:
        self._fences += seg.count("```")
        nl = seg.rfind("\n")
        if nl >= 0:
            self._line_ticks = seg.count("`", nl + 1)
        else:
            self._line_ticks += seg.count("`")

    def _in_code(self) -> bool:
        return self._fences % 2 == 1 or self._line_ticks % 2 == 1

    def feed(self, piece: str) -> str:
        text = self._pending + piece
        out: list[str] = []
        pos = 0
        for m in _RE_PROVENANCE_TAG.finditer(text):
            seg = text[pos:m.start()]
            self._count(seg)
            out.append(seg)
            if self._in_code():
                out.append(m.group(0))
                self._count(m.group(0))
            pos = m.end()
        rest = text[pos:]
        # A code fence is counted in a run of backticks three at a time, so the
        # rest of a run at the end waits for the next piece, as does the start
        # of a tag.
        keep = (len(rest) - len(rest.rstrip("`"))) % 3
        lt = rest.rfind("<", max(0, len(rest) - _TAG_KEEP))
        if lt >= 0 and any(t.startswith(rest[lt:].lower()) for t in PROVENANCE_TAGS):
            keep = len(rest) - lt
        shown = rest[:len(rest) - keep]
        self._count(shown)
        out.append(shown)
        self._pending = rest[len(rest) - keep:]
        return "".join(out)

    def finish(self) -> str:
        rest, self._pending = self._pending, ""
        self._count(rest)
        return rest


def strip_provenance_tags(text: str) -> str:
    """*text*, a model's answer, without the provenance fence tags outside code
    (:class:`ProvenanceTagScrubber`)."""
    if not isinstance(text, str) or "untrusted_content" not in text.lower():
        return text
    scrubber = ProvenanceTagScrubber()
    return scrubber.feed(text) + scrubber.finish()
