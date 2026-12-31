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
import types
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional

SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"

VERDICT_CLEAN = "clean"
VERDICT_FINDINGS = "findings"
VERDICT_INCOMPLETE = "incomplete"
VERDICT_PARTIAL = "partial"

# Bumped when a check or the stored record changes, so a stored result from an
# older scanner reads as outdated or stale.
SCANNER_VERSION = 7
# {scanner version: the oldest one whose result with nothing found it would repeat}, for a version
# that only takes findings away.
_CLEAN_RESULTS_HOLD = {6: 5}
CLEAN_HOLDS_FROM = _CLEAN_RESULTS_HOLD.get(SCANNER_VERSION, SCANNER_VERSION)

_EVIDENCE_CHARS = 120
# The longest line of a scan that stays whole.
_LINE_CHARS = 2000
# A value in quotes as repr() writes it, up to the end of the line when its quote is not closed.
_QUOTED = re.compile(r"""(?<!\w)(['"])((?:\\.|(?!\1)[^\\])*)(?:\1|\\?\Z)""", re.DOTALL)
_CHARACTER = re.compile(r"\\(?:x..|u....|U........|.)|.", re.DOTALL)
# The characters that turn the reading direction.
_TURNING = {0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)}

# Codes of ``ScanReport.skipped``: which check a ``not_judged`` line says was not made.
# Whether the model holds weights nothing uses, which its loader cannot be asked:
SKIP_UNUSED = "unused-weights"
# The same, because this install has no llama.cpp runtime, or one that cannot be used:
SKIP_NO_LLAMA = "unused-weights:no-llama.cpp"
SKIP_BAD_LLAMA = "unused-weights:llama.cpp-unusable"
# The same, because the installed llama.cpp, or transformers, does not know its type yet:
SKIP_OLD_LLAMA = "unused-weights:unknown-to-llama.cpp"
SKIP_OLD_TRANSFORMERS = "unused-weights:unknown-to-transformers"
# The same, because torch or transformers cannot be used:
SKIP_NO_TRANSFORMERS = "unused-weights:no-transformers"
# Hidden data in the weights of one format; the format's name follows.
SKIP_FORMAT = "weight-format:"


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
    ``checked``    one short line per check that ran.
    ``not_judged`` checks that were not made and why (tensor types whose data no rule
                   checks, a file or folder no loader was asked about); added with
                   ``skip``.
    ``skipped``    for each line of ``not_judged``, the code (``SKIP_...``) of the check.
    ``loader``     what an answer from a loader in the report depends on (the llama.cpp
                   runtime or the transformers version), or None when none was asked.
    ``linted``     the names of the chat templates that were checked in full.

    ``verdict`` is ``findings`` when anything was found, else ``incomplete``
    when a check could not run, else ``partial`` when one was not made, else
    ``clean``."""
    path: str
    findings: list = field(default_factory=list)
    incomplete: list = field(default_factory=list)
    checked: list = field(default_factory=list)
    not_judged: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    loader: Optional[str] = None
    linted: set = field(default_factory=set)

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
        if self.not_judged:
            return VERDICT_PARTIAL
        return VERDICT_CLEAN

    def skip(self, code: str, line: str) -> None:
        """Record that the check *code* (``SKIP_...``) was not made; *line* says why."""
        self.not_judged.append(line)
        self.skipped.append(code)

    def merge(self, other: ScanReport) -> None:
        """Add *other*'s findings and notes to this report."""
        self.findings.extend(other.findings)
        self.incomplete.extend(other.incomplete)
        self.checked.extend(other.checked)
        self.not_judged.extend(other.not_judged)
        self.skipped.extend(other.skipped)
        self.linted |= other.linted
        if other.loader:
            self.loader = other.loader

    def to_dict(self) -> dict:
        return {"path": self.path, "verdict": self.verdict,
                "findings": [f.to_dict() for f in self.findings],
                "incomplete": list(self.incomplete),
                "checked": list(self.checked),
                "not_judged": list(self.not_judged)}


def exception_reason(exc: BaseException) -> str:
    """The text of *exc* for a scan note, with no file path in it: the system's
    description for an ``OSError`` (``No such file or directory``), the message
    of a ``ValueError`` and the class name of any other exception."""
    if isinstance(exc, OSError):
        return exc.strerror or type(exc).__name__
    if isinstance(exc, ValueError):
        return str(exc)
    return type(exc).__name__


def evidence_excerpt(text: str, start: int = 0, end: Optional[int] = None) -> str:
    """At most ``_EVIDENCE_CHARS`` characters of *text* around ``[start, end)``,
    with control, invisible and non-ASCII-space characters written as
    ``\\uXXXX`` so the excerpt cannot itself hide or reorder text."""
    if end is None:
        end = len(text)
    pad = max(0, (_EVIDENCE_CHARS - (end - start)) // 2)
    lo, hi = max(0, start - pad), min(len(text), max(end, start) + pad)
    piece = visible(text[lo:hi][:_EVIDENCE_CHARS], _is_invisible)
    return ("..." if lo else "") + piece + ("..." if hi < len(text) else "")


def from_file(value: object, quoted: bool = False) -> str:
    """A name or value of the scanned file for a line of the scan: ``visible``, short, *quoted* in quotes."""
    text = str(value)
    shown = repr(text[:_EVIDENCE_CHARS]) if quoted else visible(text[:_EVIDENCE_CHARS])
    return shown + (f"... ({len(text):,} characters)" if len(text) > _EVIDENCE_CHARS else "")


def readable(line: str) -> str:
    """*line* of a scan for a person: ``visible``, and one over ``_LINE_CHARS`` with its quoted values
    cut as ``from_file`` cuts them, then cut itself. The same line again for its own result."""
    def _short(found) -> str:
        quote, held = found[1], _CHARACTER.findall(found[2])
        if len(held) <= _EVIDENCE_CHARS:
            return found[0]
        return f"{quote}{''.join(held[:_EVIDENCE_CHARS])}{quote}... ({len(held):,} characters)"
    if not line.isprintable():
        line = visible(line)
    if len(line) > _LINE_CHARS:
        line = _QUOTED.sub(_short, line)
    if len(line) > _LINE_CHARS:
        line = f"{line[:_LINE_CHARS // 4]}... ({len(line):,} characters)"
    return line


def visible(text: str, hidden=_TURNING.__contains__) -> str:
    """*text* with control characters, and those *hidden* names, written as ``\\uXXXX``."""
    out = []
    for ch in text:
        cp = ord(ch)
        if ch in "\n\r\t":
            out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch])
        elif cp < 0x20 or 0x7F <= cp < 0xA0 or hidden(cp):
            out.append(f"\\u{cp:04x}" if cp <= 0xFFFF else f"\\U{cp:08x}")
        else:
            out.append(ch)
    return "".join(out)


def _is_invisible(cp: int) -> bool:
    ch = chr(cp)
    return bool(_IGNORABLE_RE.match(ch)) or unicodedata.category(ch) == "Cf"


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
_GADGET_MESSAGE = "the chat template reaches into Python objects (a template-injection pattern)"
# The names Python itself looks up on its objects, through which a template reaches its internals.
_PYTHON_NAMES = frozenset(
    name for kind in (object, type, str, bytes, int, float, list, tuple, dict, set, BaseException, property, super,
                      types.FunctionType, types.MethodType, types.ModuleType, types.BuiltinFunctionType,
                      types.CodeType, types.GeneratorType, types.CoroutineType, types.AsyncGeneratorType)
    for name in dir(kind) if name.startswith("__") and name.endswith("__")
) | {"__builtins__", "__import__", "__loader__", "__spec__", "__file__", "__path__", "__cached__", "__package__",
     "__getattr__", "__wrapped__", "__objclass__", "__build_class__"}
# What stands around a quoted word that is only a value. Each is matched at one position or searched
# in a few characters, so the check stays linear.
_BEFORE_COMPARED_RE = re.compile(r"[=!]=\s{0,8}\Z")
_AFTER_COMPARED_RE = re.compile(r"\s*+[=!]=")
_VALUE_END_RE = re.compile(r"\s*+(?:[}\])\],]|-?%\}|(?:and|or)\b)")
_BEFORE_ITEM_RE = re.compile(r":\s{0,8}\Z")
_ITEM_END_RE = re.compile(r"\s*+[}\],]")
_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")

# Largest template the lint reads; a longer one is linted up to here and the
# rest is reported as not checked.
LINT_MAX_CHARS = 256 * 1024
# Most characters one template may grow to under NFKC before the rest is cut.
LINT_MAX_NORMALIZED = LINT_MAX_CHARS * 5 // 4
# Most chat templates, and most normalized characters across them, linted per
# model; the rest are reported as not checked.
LINT_MAX_TEMPLATES = 16
LINT_TOTAL_CHARS = 2 * LINT_MAX_NORMALIZED
# Most steps of reading the names the templates of one model look up (``template_names``).
LINT_TOTAL_STEPS = 4_000_000
# Input characters normalized per NFKC call.
_NORMALIZE_CHUNK = 4096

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
# Unicode's Default_Ignorable_Code_Point property (DerivedCoreProperties.txt):
# characters a renderer shows as nothing, including the Hangul fillers and
# variation selectors. Removed, with every other format (Cf) character, before
# matching; a template that holds any (a leading U+FEFF aside) is flagged.
_IGNORABLE_RE = re.compile(
    "[\u00AD\u034F\u061C\u115F\u1160\u17B4\u17B5\u180B-\u180F\u200B-\u200F"
    "\u202A-\u202E\u2060-\u206F\u3164\uFE00-\uFE0F\uFEFF\uFFA0\uFFF0-\uFFF8"
    "\U0001BCA0-\U0001BCA3\U0001D173-\U0001D17A\U000E0000-\U000E0FFF]")


def _strip_ignorable(text: str) -> str:
    """*text* without Default_Ignorable_Code_Point and format (Cf) characters."""
    text = _IGNORABLE_RE.sub("", text)
    if text.isascii():
        return text
    return "".join(ch for ch in text if ch.isascii() or unicodedata.category(ch) != "Cf")


def _first_ignorable(text: str) -> Optional[int]:
    """Index of the first Default_Ignorable_Code_Point or format (Cf)
    character of *text*, a leading U+FEFF aside, or None."""
    start = 1 if text.startswith("\ufeff") else 0
    m = _IGNORABLE_RE.search(text, start)
    first = m.start() if m else None
    if not text.isascii():
        for i in range(start, len(text) if first is None else first):
            ch = text[i]
            if not ch.isascii() and unicodedata.category(ch) == "Cf":
                return i
    return first


def _normalize(text: str, budget: int) -> tuple[str, bool]:
    """``(normalized, cut)``: *text* under NFKC with ignorable and format
    characters removed, at most *budget* characters long; *cut* is True when
    the result was cut at *budget*. Normalizes ``_NORMALIZE_CHUNK`` input
    characters at a time, each chunk ending before a character of combining
    class 0, and stops once *budget* is reached, so its cost is bounded by
    *budget* and the length of *text*."""
    out: list = []
    total = 0
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + _NORMALIZE_CHUNK)
        while j < n and unicodedata.combining(text[j]):
            j += 1
        piece = _strip_ignorable(unicodedata.normalize("NFKC", text[i:j]))
        if total + len(piece) > budget:
            out.append(piece[:budget - total])
            return "".join(out), True
        out.append(piece)
        total += len(piece)
        i = j
    return "".join(out), False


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


def _is_quoted_value(source: str, m: re.Match[str]) -> bool:
    """Whether the ``_GADGET_RE`` match *m* is a quoted word a template only holds as a value:
    the whole of a string; one word between its double underscores, which is no name of
    Python's read forwards or backwards; and compared with ``==`` or ``!=``, or standing
    after a colon as an item of a dict or list."""
    start, end = m.span()
    word = m.group().lower()
    if not (word.startswith("__") and word.endswith("__") and 0 < start and end < len(source)
            and source[start - 1] in "'\"" and source[end] == source[start - 1]):
        return False
    inner = word[2:-2]
    if (inner.startswith("_") or inner.endswith("_") or "__" in inner
            or word in _PYTHON_NAMES or word[::-1] in _PYTHON_NAMES):
        return False
    before = source[max(0, start - 11):start - 1]
    if _AFTER_COMPARED_RE.match(source, end + 1):
        return True
    if _BEFORE_COMPARED_RE.search(before):
        return _VALUE_END_RE.match(source, end + 1) is not None
    return _BEFORE_ITEM_RE.search(before) is not None and _ITEM_END_RE.match(source, end + 1) is not None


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


def _partly_checked(where: str) -> str:
    return f"{where} was only partly checked: the chat templates of this model are larger than the lint reads per model"


def lint_into(report: ScanReport, source: str, where: str,
              budget: int = LINT_MAX_NORMALIZED) -> int:
    """Lint the chat template *source* (named *where*) into *report*: its
    findings. A template longer than ``LINT_MAX_CHARS`` is linted up to there
    and adds a high-severity ``template-too-long`` finding and an
    ``incomplete`` note. At most *budget* normalized characters are linted
    (``_normalize``): a template that grows past ``LINT_MAX_NORMALIZED`` adds a
    high-severity ``template-expands`` finding, and one cut at a smaller
    *budget* an ``incomplete`` note. Returns the normalized characters linted."""
    findings, used, cut = _lint(source, where, min(budget, LINT_MAX_NORMALIZED))
    report.findings.extend(findings)
    if not cut and len(source) <= LINT_MAX_CHARS:
        report.linted.add(where)
    if cut and budget < LINT_MAX_NORMALIZED:
        report.incomplete.append(_partly_checked(where))
    elif cut:
        report.findings.append(Finding(
            "template-expands", SEVERITY_HIGH,
            f"{where}: the chat template is made of characters that grow many times over "
            "when normalized, which no chat template needs; only part of it was checked",
            ""))
    if len(source) > LINT_MAX_CHARS:
        report.findings.append(Finding(
            "template-too-long", SEVERITY_HIGH,
            f"{where}: the chat template is {len(source) // 1024} KiB long, far longer than a "
            f"chat template needs; only its first {LINT_MAX_CHARS // 1024} KiB were checked",
            evidence_excerpt(source, LINT_MAX_CHARS, LINT_MAX_CHARS)))
        report.incomplete.append(
            f"{where} is {len(source) // 1024} KiB long; only its first "
            f"{LINT_MAX_CHARS // 1024} KiB were checked")
    return used


def _names_into(report: ScanReport, source: str, where: str, budget) -> None:
    """Read the names the chat template *source* (named *where*) looks up: adds the finding of
    ``_GADGET_MESSAGE`` for an internal one, or an ``incomplete`` note when they cannot be read with
    what is left of *budget* (a ``template_names.Budget``). A template with that finding already, or
    longer than ``LINT_MAX_CHARS``, is not read."""
    message = f"{where}: {_GADGET_MESSAGE}"
    if len(source) > LINT_MAX_CHARS or any(f.message == message for f in report.findings):
        return
    from . import template_names
    try:
        line = template_names.internal_lookup(source, budget)
    except template_names.TooMuch:
        report.linted.discard(where)
        report.incomplete.append(_partly_checked(where))
        return
    except Exception as exc:  # noqa: BLE001 - whatever keeps a template from being read is an open check.
        report.linted.discard(where)
        missing = exc.name if isinstance(exc, ImportError) else None
        report.incomplete.append(f"{where} could not be checked ({missing or type(exc).__name__})")
        return
    if line is not None:
        text = re.split(r"\r\n|\r|\n", source)[line - 1]
        report.findings.append(Finding("template-python-gadget", SEVERITY_HIGH, message, evidence_excerpt(text)))


def lint_all_into(report: ScanReport, templates: Iterable[tuple[str, str]]) -> int:
    """Lint the ``(where, source)`` chat templates of one model into *report*:
    the first ``LINT_MAX_TEMPLATES``, sharing ``LINT_TOTAL_CHARS`` normalized
    characters (``lint_into``) and ``LINT_TOTAL_STEPS`` steps (``_names_into``).
    Templates past the first two bounds are counted, not read, and reported in an
    ``incomplete`` note. Returns the count linted."""
    from .template_names import Budget
    linted = skipped = used = 0
    budget = Budget(LINT_TOTAL_STEPS)
    for where, source in templates:
        if linted >= LINT_MAX_TEMPLATES or used >= LINT_TOTAL_CHARS:
            skipped += 1
            continue
        linted += 1
        used += lint_into(report, source, where, LINT_TOTAL_CHARS - used)
        _names_into(report, source, where, budget)
    if skipped:
        report.incomplete.append(
            f"{skipped} more chat template(s) were not checked: at most "
            f"{LINT_MAX_TEMPLATES} templates and {LINT_TOTAL_CHARS // 1024} KiB of template "
            "text are checked per model")
    return linted


def lint_chat_template(source: str, where: str = "chat template") -> list[Finding]:
    """Statically lint the Jinja chat template *source*; *where* names it in the
    messages (for example ``tokenizer.chat_template``). Returns the findings,
    an empty list for a template with none. Reads at most ``LINT_MAX_CHARS``
    characters and lints at most ``LINT_MAX_NORMALIZED`` normalized ones
    (``lint_into`` reports what was not checked). Text is matched after NFKC
    folding (fullwidth and compatibility letters become plain ones) with
    Default_Ignorable_Code_Point and format characters removed. Never renders
    the template, never raises on malformed Jinja, and runs in time linear in
    the length read."""
    return _lint(source, where, LINT_MAX_NORMALIZED)[0]


def _lint(source: str, where: str, budget: int) -> tuple[list, int, bool]:
    """``(findings, normalized_length, cut)`` for ``lint_chat_template`` with at
    most *budget* normalized characters (``_normalize``)."""
    original = source[:LINT_MAX_CHARS]
    findings: list = []
    seen: set = set()
    bases: set = set()
    zero_width = _first_ignorable(original)
    source, cut = _normalize(original, budget)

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

    m = next((m for m in _GADGET_RE.finditer(source) if not _is_quoted_value(source, m)), None)
    if m:
        _add("template-python-gadget", SEVERITY_HIGH,
             _GADGET_MESSAGE, source, m)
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
            f"{where}: the chat template contains invisible characters (zero-width, "
            "joiner, filler or format characters), which can split words to hide them",
            evidence_excerpt(original, zero_width, zero_width + 1)))
    m = _BASE64_RE.search(source)
    if m:
        _add("template-encoded-blob", SEVERITY_MEDIUM,
             "the chat template contains a long encoded (base64-like) blob", source, m)
    return findings, len(source), cut


def lint_templates(templates: Iterable[tuple[str, str]]) -> ScanReport:
    """Lint the ``(where, source)`` pairs of one model into one report (path
    left empty), within the bounds of ``lint_all_into``."""
    report = ScanReport(path="")
    n = lint_all_into(report, templates)
    report.checked.append(f"chat templates linted: {n}")
    return report
