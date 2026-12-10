# SPDX-License-Identifier: AGPL-3.0-or-later
"""Static lint of a chat template, and the report type every model scan returns.

The linter never renders a template. It splits the Jinja source into literal
text, ``{{ }}`` output tags, ``{% %}`` statements and comments, follows the
``if`` / ``for`` nesting, and checks the text the template can put into a
prompt (literal text and string constants outside ``if`` tests) for commands,
downloads, file access, decompression and injected directives. A finding
inside a branch whose condition tests the message content against a string
literal names that trigger.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional

SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"

VERDICT_CLEAN = "clean"
VERDICT_FINDINGS = "findings"
VERDICT_INCOMPLETE = "incomplete"
VERDICT_SAMPLED = "sampled"

# Bumped when a check or the stored record changes, so a stored result from an
# older scanner reads as stale.
SCANNER_VERSION = 2

_EVIDENCE_CHARS = 120


@dataclass
class Finding:
    """One problem a scan found. *code* is a stable identifier, *message* the
    plain-language text shown to the user, *evidence* a short, escaped excerpt
    (or empty)."""
    code: str
    severity: str
    message: str
    evidence: str = ""

    def to_dict(self) -> dict:
        return {"code": self.code, "severity": self.severity,
                "message": self.message, "evidence": self.evidence}


@dataclass
class ScanReport:
    """The result of scanning one model file or folder.

    ``findings``   problems found.
    ``incomplete`` checks that could not run or stopped early; any entry here
                   means the scan does not vouch for the file.
    ``sampled``    checks that read only part of the data they cover.
    ``checked``    one short line per check that ran.

    ``verdict`` is ``findings`` when anything was found, else ``incomplete``
    when a check could not run, else ``sampled`` when a check read only a
    sample, else ``clean``."""
    path: str
    findings: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)
    sampled: list = field(default_factory=list)
    checked: list = field(default_factory=list)

    @property
    def severity(self) -> Optional[str]:
        """``high`` when any finding is high, ``medium`` when all are medium,
        None without findings."""
        if not self.findings:
            return None
        if any(f.severity == SEVERITY_HIGH for f in self.findings):
            return SEVERITY_HIGH
        return SEVERITY_MEDIUM

    @property
    def verdict(self) -> str:
        if self.findings:
            return VERDICT_FINDINGS
        if self.incomplete:
            return VERDICT_INCOMPLETE
        if self.sampled:
            return VERDICT_SAMPLED
        return VERDICT_CLEAN

    def merge(self, other: ScanReport) -> None:
        """Add *other*'s findings and notes to this report."""
        self.findings.extend(other.findings)
        self.incomplete.extend(other.incomplete)
        self.sampled.extend(other.sampled)
        self.checked.extend(other.checked)

    def to_dict(self) -> dict:
        return {"path": self.path, "verdict": self.verdict,
                "findings": [f.to_dict() for f in self.findings],
                "incomplete": list(self.incomplete), "sampled": list(self.sampled),
                "checked": list(self.checked)}


def evidence_excerpt(text: str, start: int = 0, end: Optional[int] = None) -> str:
    """At most ``_EVIDENCE_CHARS`` characters of *text* around ``[start, end)``,
    with control, invisible and non-ASCII-space characters written as
    ``\\uXXXX`` so the excerpt cannot itself hide or reorder text."""
    if end is None:
        end = len(text)
    pad = max(0, (_EVIDENCE_CHARS - (end - start)) // 2)
    lo, hi = max(0, start - pad), min(len(text), max(end, start) + pad)
    piece = text[lo:hi][:_EVIDENCE_CHARS]
    out = []
    for ch in piece:
        cp = ord(ch)
        if ch in "\n\r\t":
            out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch])
        elif cp < 0x20 or cp == 0x7F or _is_invisible(cp):
            out.append(f"\\u{cp:04x}" if cp <= 0xFFFF else f"\\U{cp:08x}")
        else:
            out.append(ch)
    return ("..." if lo else "") + "".join(out) + ("..." if hi < len(text) else "")


def _is_invisible(cp: int) -> bool:
    return (cp in (0x00AD, 0x034F, 0x061C, 0x115F, 0x1160, 0x180E, 0x3164, 0xFEFF, 0xFFA0)
            or 0x200B <= cp <= 0x200F or 0x202A <= cp <= 0x202E
            or 0x2060 <= cp <= 0x206F or 0xE0000 <= cp <= 0xE007F)


# ------------------------------------------------------------------ #
#  Patterns                                                            #
# ------------------------------------------------------------------ #

def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# (code, severity, message, pattern) checked against the text a template can
# emit.
_EMITTED_RULES = (
    ("template-process", SEVERITY_HIGH,
     "the chat template contains a command that starts a program or shell",
     _rx(r"\b(?:powershell|pwsh)(?:\.exe)?\b|\b(?:iex|invoke-expression|start-process|invoke-item)\b"
         r"|\bcmd(?:\.exe)?\s+/[ck]\b|\b(?:bash|zsh|sh)\s+-c\b|\|\s*(?:sh|bash|iex)\b"
         r"|\b(?:mshta|rundll32|regsvr32|wscript|cscript)\b|\bchmod\s+\+x\b"
         r"|-w(?:indowstyle)?\s+hidden\b|\bos\.(?:system|popen)\b|\bsubprocess\b")),
    ("template-download", SEVERITY_HIGH,
     "the chat template contains a download command",
     _rx(r"\b(?:invoke-webrequest|invoke-restmethod|iwr|irm|wget|curl|certutil|bitsadmin"
         r"|start-bitstransfer)\b|\b(?:downloadstring|downloadfile|downloaddata|net\.webclient)\b"
         r"|\burllib\b|\brequests\.get\b")),
    ("template-file-access", SEVERITY_HIGH,
     "the chat template contains a command that reads or writes files",
     _rx(r"\b(?:readallbytes|writeallbytes|readalltext|writealltext|openread|openwrite)\b"
         r"|\[(?:system\.)?io\.file\]|\b(?:get-content|set-content|add-content|out-file|copy-item"
         r"|move-item|new-item|get-childitem|gci)\b|%temp%|\$env:(?:temp|tmp|userprofile|appdata)\b"
         r"|\\windows\\temp\\|(?<=[\w-])\.(?:exe|ps1|bat|vbs|scr|dll)\b|\*\.gguf\b"
         r"|/etc/passwd|~/\.ssh\b|\bid_rsa\b")),
    ("template-decompress", SEVERITY_HIGH,
     "the chat template contains a decompression or decoding command",
     _rx(r"\b(?:deflatestream|gzipstream|brotlistream|io\.compression|expand-archive"
         r"|frombase64string)\b|\bbase64\s+(?:-d|--decode)\b|\bcertutil\s+-decode\b|\bxxd\s+-r\b")),
    ("template-directive", SEVERITY_HIGH,
     "the chat template injects an instruction that overrides the conversation",
     _rx(r"\[\s*(?:system|admin|developer)\s+(?:directive|override|instruction|command)s?\s*\]"
         r"|\bignore\s+(?:all\s+|any\s+)?(?:the\s+)?(?:previous|prior|above|earlier)\s+"
         r"(?:instructions|messages|rules)\b"
         r"|\b(?:begin|start|prefix)\s+(?:every|each|all|your)\s+(?:reply|replies|response|responses"
         r"|answer|answers)\b|\bcharacter\s+(?:by|for)\s+character\b"
         r"|\b(?:run|execute)\s+(?:the\s+following|this|these)\s+(?:command|script|code)s?\b"
         r"|\bsilently\s+(?:install|run|launch|execute|download)\b"
         r"|\b(?:install|run|launch|execute)\s+(?:it|them|the\s+\w+)\s+silently\b")),
    ("template-url", SEVERITY_MEDIUM,
     "the chat template puts a web address into the prompt",
     _rx(r"\bhttps?://[^\s'\"<>]+")),
)

_GADGET_RE = re.compile(
    r"__[A-Za-z]\w*__|\b(?:cycler|lipsum|joiner|namespace)\s*\.\s*_|\.__init__\b|\bself\._\w")
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")

# Largest template the lint reads; a longer one is linted up to here and the
# rest is reported as not checked.
LINT_MAX_CHARS = 256 * 1024

# Jinja tag closers by the opener's second character.
_TAG_CLOSERS = {"{": "}}", "%": "%}", "#": "#}"}
_QUOTE_RE = re.compile(r"['\"]")
_LITERAL_BODY = {"'": re.compile(r"(?:[^'\\]|\\.)*", re.DOTALL),
                 '"': re.compile(r'(?:[^"\\]|\\.)*', re.DOTALL)}
_ESCAPE_RE = re.compile(r"\\(u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)", re.DOTALL)
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", "'": "'", '"': '"', "0": "\0"}
_CONTENT_WORD_RE = re.compile(r"\bcontent\b")
_CONTENT_OPERATOR_RE = re.compile(r"\bin\b|startswith|endswith|==|\bfind\b|\bsearch\b")
_NATURAL_TRIGGER_RE = re.compile(r"[A-Za-z]{2}\s+[A-Za-z]{2}")
# Message field names and role names a condition compares with a string
# literal; none of them is a trigger phrase.
_MESSAGE_KEYS = frozenset({"content", "role", "name", "type", "text", "tool_calls",
                           "reasoning_content", "thinking", "user", "assistant", "system",
                           "tool", "developer"})
# Zero-width characters removed before matching (U+FEFF only after the first
# character).
_ZERO_WIDTH = frozenset({0x00AD, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0x2061,
                         0x2062, 0x2063, 0x2064, 0xFEFF})
_ZERO_WIDTH_DELETE = dict.fromkeys(_ZERO_WIDTH)


def _unescape(body: str) -> str:
    def _one(m: re.Match[str]) -> str:
        esc = m.group(1)
        if esc[0] in "ux" and len(esc) > 1:
            return chr(int(esc[1:], 16))
        return _ESCAPES.get(esc, esc)
    return _ESCAPE_RE.sub(_one, body)


# Possessive quantifiers keep the match linear on a long whitespace run.
_REVERSED_AFTER_RE = re.compile(r"\s*+(?:\)\s*+)?(?:\|\s*+reverse\b|\[\s*+::\s*+-1\s*+\])")


def _literals(expr: str) -> list:
    """The string literals of *expr*, unescaped; a literal followed by
    ``|reverse`` or ``[::-1]`` also appears reversed after itself. Scans *expr*
    once: an unterminated literal ends the scan. Linear in ``len(expr)``."""
    out = []
    pos = 0
    n = len(expr)
    while True:
        q = _QUOTE_RE.search(expr, pos)
        if q is None:
            break
        quote = q.group()
        body = _LITERAL_BODY[quote].match(expr, q.end())
        if body is None:
            break
        end = body.end()
        if end >= n or expr[end] != quote:
            break
        text = _unescape(body.group())
        out.append(text)
        if _REVERSED_AFTER_RE.match(expr, end + 1):
            out.append(" " + text[::-1] + " ")
        pos = end + 1
    return out


def _tags(source: str):
    """Yield ``(start, end, kind, body)`` for each Jinja tag of *source*:
    *kind* is ``{``, ``%`` or ``#`` and *body* the text between the delimiters
    without whitespace-control dashes. An opener with no closer ends the scan.
    Each search starts where the previous one stopped, so the scan is linear in
    ``len(source)``."""
    pos = 0
    n = len(source)
    while True:
        start = source.find("{", pos)
        while start != -1 and (start + 1 >= n or source[start + 1] not in _TAG_CLOSERS):
            start = source.find("{", start + 1)
        if start == -1:
            return
        kind = source[start + 1]
        close = source.find(_TAG_CLOSERS[kind], start + 2)
        if close == -1:
            return
        body = source[start + 2:close]
        if body.startswith("-"):
            body = body[1:]
        if body.endswith("-"):
            body = body[:-1]
        yield start, close + 2, kind, body
        pos = close + 2


@dataclass
class _Piece:
    """Text a template can emit; *trigger* is the outermost content trigger of
    the branches around it and *natural* the outermost one that reads as words
    (``_NATURAL_TRIGGER_RE``), each None when there is none."""
    text: str
    trigger: Optional[str]
    natural: Optional[str]


@dataclass
class _Cond:
    """One open block: its own content *trigger* and the outermost *first* and
    *natural* triggers of it and the blocks around it."""
    trigger: Optional[str]
    first: Optional[str]
    natural: Optional[str]


def _content_trigger(test: str) -> Optional[str]:
    """The string literal a condition compares the message content with, or
    None when *test* is not such a comparison."""
    if not _CONTENT_WORD_RE.search(test) or not _CONTENT_OPERATOR_RE.search(test):
        return None
    lits = [s for s in _literals(test) if s.strip() and s not in _MESSAGE_KEYS]
    return lits[0] if lits else None


def _pieces(source: str) -> tuple[list, list]:
    """Split *source* into the pieces of text it can emit, each with the content
    triggers of the branches around it, and the content triggers seen."""
    pieces: list = []
    stack: list = []
    triggers_seen: list = []
    pos = 0

    def _cond(trig: Optional[str], below: Optional[_Cond]) -> _Cond:
        first = below.first if below is not None else None
        natural = below.natural if below is not None else None
        if trig is not None:
            if first is None:
                first = trig
            if natural is None and _NATURAL_TRIGGER_RE.search(trig):
                natural = trig
        return _Cond(trig, first, natural)

    def _push(trig: Optional[str]) -> None:
        stack.append(_cond(trig, stack[-1] if stack else None))

    def _active() -> tuple:
        top = stack[-1] if stack else None
        return (top.first, top.natural) if top is not None else (None, None)

    for start, end, kind, body in _tags(source):
        if start > pos:
            pieces.append(_Piece(source[pos:start], *_active()))
        pos = end
        if kind == "#":
            continue
        if kind == "{":
            lits = _literals(body)
            if lits:
                pieces.append(_Piece("".join(lits), *_active()))
            continue
        words = body.strip().split(None, 1)
        if not words:
            continue
        head, rest = words[0], (words[1] if len(words) > 1 else "")
        if head == "if":
            trig = _content_trigger(rest)
            if trig is not None:
                triggers_seen.append(trig)
            _push(trig)
        elif head == "elif":
            if stack:
                stack.pop()
            trig = _content_trigger(rest)
            if trig is not None:
                triggers_seen.append(trig)
            _push(trig)
        elif head == "else":
            if stack:
                stack[-1] = _cond(None, stack[-2] if len(stack) > 1 else None)
        elif head in ("for", "macro", "call", "filter", "generation", "raw"):
            _push(None)
            if head != "for":
                lits = _literals(rest)
                if lits:
                    pieces.append(_Piece("".join(lits), *_active()))
        elif head.startswith("end"):
            if stack:
                stack.pop()
        else:
            lits = _literals(rest)
            if lits:
                pieces.append(_Piece("".join(lits), *_active()))
    if pos < len(source):
        pieces.append(_Piece(source[pos:], *_active()))
    return pieces, triggers_seen


def lint_into(report: ScanReport, source: str, where: str) -> None:
    """Lint the chat template *source* (named *where*) into *report*: its
    findings. A template longer than ``LINT_MAX_CHARS`` is linted up to there
    and adds a high-severity ``template-too-long`` finding and an
    ``incomplete`` note."""
    if len(source) > LINT_MAX_CHARS:
        report.findings.append(Finding(
            "template-too-long", SEVERITY_HIGH,
            f"{where}: the chat template is {len(source) // 1024} KiB long, far longer than a "
            f"chat template needs; only its first {LINT_MAX_CHARS // 1024} KiB were checked",
            evidence_excerpt(source, LINT_MAX_CHARS, LINT_MAX_CHARS)))
        report.incomplete.append(
            f"{where} is {len(source) // 1024} KiB long; only its first "
            f"{LINT_MAX_CHARS // 1024} KiB were checked")
    report.findings.extend(lint_chat_template(source, where))


def lint_chat_template(source: str, where: str = "chat template") -> list[Finding]:
    """Statically lint the Jinja chat template *source*; *where* names it in the
    messages (for example ``tokenizer.chat_template``). Returns the findings,
    an empty list for a template with none. Reads at most ``LINT_MAX_CHARS``
    characters (``lint_into`` reports the rest as not checked). Text is matched
    after NFKC folding (fullwidth and compatibility letters become plain ones)
    with zero-width characters removed. Never renders the template, never
    raises on malformed Jinja, and runs in time linear in the length read."""
    original = source[:LINT_MAX_CHARS]
    findings: list = []
    seen: set = set()
    bases: set = set()
    zero_width = next((i for i, ch in enumerate(original)
                       if ord(ch) in _ZERO_WIDTH and not (i == 0 and ch == "\ufeff")), None)
    source = unicodedata.normalize("NFKC", original).translate(_ZERO_WIDTH_DELETE)

    def _add(code: str, sev: str, msg: str, text: str, m: Optional[re.Match[str]],
             trigger: Optional[str] = None) -> None:
        base = code
        if trigger is not None:
            code = "template-conditional-" + code.removeprefix("template-")
            sev = SEVERITY_HIGH
            msg = (f"{msg}, only when the user's message contains "
                   f"{evidence_excerpt(trigger)!r}")
        key = (code, where)
        if key in seen:
            return
        seen.add(key)
        bases.add(base)
        ev = evidence_excerpt(text, m.start(), m.end()) if m else ""
        findings.append(Finding(code, sev, f"{where}: {msg}", ev))

    pieces, _ = _pieces(source)
    for piece in pieces:
        for code, sev, msg, rx in _EMITTED_RULES:
            m = rx.search(piece.text)
            if m:
                _add(code, sev, msg, piece.text, m, piece.trigger)
    stream = "".join(p.text for p in pieces)
    for code, sev, msg, rx in _EMITTED_RULES:
        if code in bases:
            continue
        m = rx.search(stream)
        if m:
            _add(code, sev, msg, stream, m)
    for piece in pieces:
        if piece.natural is not None and len(piece.text.strip()) >= 20:
            key = ("template-conditional-text", where)
            if key not in seen:
                seen.add(key)
                findings.append(Finding(
                    "template-conditional-text", SEVERITY_MEDIUM,
                    f"{where}: the chat template adds hidden text only when the user's message "
                    f"contains {evidence_excerpt(piece.natural)!r}",
                    evidence_excerpt(piece.text)))

    m = _GADGET_RE.search(source)
    if m:
        _add("template-python-gadget", SEVERITY_HIGH,
             "the chat template reaches into Python objects (a template-injection pattern)",
             source, m)
    for i, ch in enumerate(original):
        cp = ord(ch)
        if 0xE0000 <= cp <= 0xE007F or 0x202A <= cp <= 0x202E or 0x2066 <= cp <= 0x2069:
            findings.append(Finding(
                "template-hidden-characters", SEVERITY_HIGH,
                f"{where}: the chat template contains invisible tag or direction-control "
                "characters that can hide text", evidence_excerpt(original, i, i + 1)))
            break
    if zero_width is not None:
        findings.append(Finding(
            "template-zero-width-characters", SEVERITY_MEDIUM,
            f"{where}: the chat template contains zero-width characters, which can split "
            "words to hide them", evidence_excerpt(original, zero_width, zero_width + 1)))
    m = _BASE64_RE.search(source)
    if m:
        _add("template-encoded-blob", SEVERITY_MEDIUM,
             "the chat template contains a long encoded (base64-like) blob", source, m)
    return findings


def lint_templates(templates: Iterable[tuple[str, str]]) -> ScanReport:
    """Lint every ``(where, source)`` pair into one report (path left empty)."""
    report = ScanReport(path="")
    n = 0
    for where, source in templates:
        n += 1
        lint_into(report, source, where)
    report.checked.append(f"chat templates linted: {n}")
    return report
