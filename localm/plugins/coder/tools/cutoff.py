# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detects text that ends cut off: a bracket, brace or parenthesis opened and
never closed, a string left open, or a block comment left open at the end.

``unclosed_end(path, text)`` picks a scanner by file suffix and returns a short
description of what is open, or None. None means balanced, a suffix without a
scanner (markdown, plain text, anything unknown), or text the scanner cannot
read with certainty (an unusual string form, a stray closer, a template
language). A scanner that is unsure returns None; it never reports a guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


class _Unreadable(Exception):
    """The text uses a construct the scanner cannot follow."""


def _line(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


@dataclass(frozen=True)
class _Lang:
    line_comments: tuple = ("//",)
    comment_needs_space: bool = False
    nested_comments: bool = False
    squote: str = "char"
    backtick: str = ""
    triple: bool = False
    preproc: bool = False
    regex: bool = False
    jsx: bool = False
    bail: Optional[re.Pattern] = None


_C_BAIL = re.compile(
    r"(?m)^[ \t]*#[ \t]*(?:else|elif|elifdef|elifndef)\b|(?<![\w])(?:u8|u|U|L)?R\"")
_RUST_BAIL = re.compile(r"(?<![\w])b?r#*\"")
_CS_BAIL = re.compile(
    r"(?m)^[ \t]*#[ \t]*(?:else|elif)\b|@\"|\$@\"|@\$\"")
_SWIFT_BAIL = re.compile(r"#+\"")
_PHP_BAIL = re.compile(r"\?>|<<<")

_JS = _Lang(squote="string", backtick="template", regex=True)
_LANGS: dict[str, _Lang] = {
    **{s: _JS for s in (".js", ".mjs", ".cjs", ".ts", ".mts", ".cts")},
    **{s: _Lang(squote="string", backtick="template", regex=True, jsx=True)
       for s in (".jsx", ".tsx")},
    ".go": _Lang(backtick="raw"),
    ".java": _Lang(triple=True),
    **{s: _Lang(preproc=True, bail=_C_BAIL)
       for s in (".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh", ".hxx")},
    ".rs": _Lang(nested_comments=True, bail=_RUST_BAIL),
    ".cs": _Lang(preproc=True, triple=True, bail=_CS_BAIL),
    ".kt": _Lang(nested_comments=True, triple=True),
    ".kts": _Lang(nested_comments=True, triple=True),
    ".swift": _Lang(nested_comments=True, triple=True, bail=_SWIFT_BAIL),
    ".php": _Lang(line_comments=("//", "#"), squote="string", bail=_PHP_BAIL),
    ".json": _Lang(squote="none"),
    ".jsonc": _Lang(squote="none"),
    ".css": _Lang(line_comments=(), squote="string"),
    ".scss": _Lang(comment_needs_space=True, squote="string"),
    ".less": _Lang(comment_needs_space=True, squote="string"),
}

_QUOTED_RUN = {
    '"': re.compile(r'[^"\\\n]*'),
    "'": re.compile(r"[^'\\\n]*"),
}
_CHAR = re.compile(
    r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^\\'\n])'",
    re.DOTALL)
_CODE_TOKEN = re.compile(r"[/\"'`#()\[\]{}]")
_TEMPLATE_TOKEN = re.compile(r"[\\`$]")
_BLOCK_TOKEN = re.compile(r"/\*|\*/")
_REGEX_KEYWORDS = frozenset((
    "return", "typeof", "case", "in", "of", "delete", "void", "throw", "new",
    "else", "do", "yield", "await", "instanceof"))
_PAIRS = {")": "(", "]": "[", "}": "{"}


def _skip_quoted(text: str, j: int) -> tuple[int, int]:
    """Scan the single-line string whose opening quote is at *j* (a backslash
    escapes any character). Returns ``(end, stop)``: *end* is the index after
    the closing quote, or -1 when it does not close on its own line; *stop* is
    where the scan ended. When *end* is -1, a later quote of the same kind
    before *stop* cannot close either, because it lies inside the same escape
    pairs."""
    quote = text[j]
    run = _QUOTED_RUN[quote]
    n = len(text)
    k = j + 1
    while True:
        m = run.match(text, k)
        assert m is not None
        k = m.end()
        if k >= n:
            return -1, n
        c = text[k]
        if c == quote:
            return k + 1, k
        if c != "\\":
            return -1, k
        k += 2


def _only_blank_before(text: str, j: int) -> bool:
    """True when nothing but whitespace sits between the start of *j*'s line
    and *j*."""
    k = j - 1
    while k >= 0 and text[k] != "\n" and text[k].isspace():
        k -= 1
    return k < 0 or text[k] == "\n"


def _trailing_identifier(text: str, k: int) -> str:
    """The identifier that ends at index *k* (inclusive), looking back at most
    17 characters; "" when none."""
    lo = max(0, k - 16)
    s = k
    while s >= lo and (text[s].isalnum() or text[s] in "_$"):
        s -= 1
    s += 1
    while s <= k and not (text[s] in "_$" or ("A" <= text[s] <= "Z")
                          or ("a" <= text[s] <= "z")):
        s += 1
    return text[s:k + 1]


def _regex_allowed(text: str, i: int) -> bool:
    k = i - 1
    while k >= 0 and text[k] in " \t\r\n":
        k -= 1
    if k < 0:
        return True
    ch = text[k]
    if ch in "(,=:[!&|?{};~":
        return True
    if ch == ">":
        return k > 0 and text[k - 1] == "="
    if ch.isalpha() or ch in "_$":
        return _trailing_identifier(text, k) in _REGEX_KEYWORDS
    return False


def _skip_regex_literal(text: str, i: int) -> int:
    n = len(text)
    j = i + 1
    in_class = False
    while j < n:
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if c == "\n":
            raise _Unreadable
        if c == "[":
            in_class = True
        elif c == "]":
            in_class = False
        elif c == "/" and not in_class:
            j += 1
            while j < n and (text[j].isalpha()):
                j += 1
            return j
        j += 1
    raise _Unreadable


def _skip_directive(text: str, i: int) -> int:
    n = len(text)
    while True:
        eol = text.find("\n", i)
        if eol == -1:
            return n
        k = eol - 1
        while k >= 0 and text[k] == "\r":
            k -= 1
        if k >= 0 and text[k] == "\\":
            i = eol + 1
            continue
        return eol


def _scan_clike(text: str, lang: _Lang) -> Optional[str]:
    if lang.bail is not None and lang.bail.search(text):
        return None
    n = len(text)
    stack: list[tuple[str, int]] = []
    i = 0
    unclosed_squote_before = 0
    while i < n:
        top = stack[-1][0] if stack else ""
        if top == "`":
            m = _TEMPLATE_TOKEN.search(text, i)
            if m is None:
                break
            j = m.start()
            c = text[j]
            if c == "\\":
                i = j + 2
            elif c == "`":
                stack.pop()
                i = j + 1
            elif text.startswith("${", j):
                stack.append(("${", j))
                i = j + 2
            else:
                i = j + 1
            continue
        m = _CODE_TOKEN.search(text, i)
        if m is None:
            break
        j = m.start()
        c = text[j]
        if c == "/":
            nxt = text[j + 1:j + 2]
            if nxt == "/" and "//" in lang.line_comments and (
                    not lang.comment_needs_space or j == 0 or text[j - 1] in " \t\n"):
                eol = text.find("\n", j)
                i = n if eol == -1 else eol
                continue
            if nxt == "*":
                depth = 1
                k = j + 2
                while depth:
                    mb = _BLOCK_TOKEN.search(text, k)
                    if mb is None:
                        return f"a block comment opened on line {_line(text, j)}"
                    if mb.group(0) == "*/":
                        depth -= 1
                    elif lang.nested_comments:
                        depth += 1
                    k = mb.end()
                i = k
                continue
            if lang.regex and _regex_allowed(text, j):
                i = _skip_regex_literal(text, j)
                continue
            i = j + 1
            continue
        if c == "#":
            if lang.preproc and _only_blank_before(text, j):
                i = _skip_directive(text, j)
                continue
            if "#" in lang.line_comments and text[j + 1:j + 2] != "[":
                eol = text.find("\n", j)
                i = n if eol == -1 else eol
                continue
            i = j + 1
            continue
        if c == '"':
            if lang.triple and text.startswith('"""', j):
                k = text.find('"""', j + 3)
                if k == -1:
                    return f"a string opened on line {_line(text, j)}"
                i = k + 3
                continue
            end, _ = _skip_quoted(text, j)
            if end >= 0:
                i = end
                continue
            if "\n" not in text[j:]:
                return f"a string opened on line {_line(text, j)}"
            raise _Unreadable
        if c == "'":
            if lang.squote == "string":
                if j >= unclosed_squote_before:
                    end, stop = _skip_quoted(text, j)
                    if end >= 0:
                        i = end
                        continue
                    unclosed_squote_before = stop
                if lang.jsx:
                    i = j + 1
                    continue
                if "\n" not in text[j:]:
                    return f"a string opened on line {_line(text, j)}"
                raise _Unreadable
            ms = _CHAR.match(text, j) if lang.squote == "char" else None
            i = ms.end() if ms else j + 1
            continue
        if c == "`":
            if lang.backtick == "template":
                stack.append(("`", j))
                i = j + 1
                continue
            if lang.backtick == "raw":
                k = text.find("`", j + 1)
                if k == -1:
                    return f"a raw string opened on line {_line(text, j)}"
                i = k + 1
                continue
            i = j + 1
            continue
        if c in "([{":
            stack.append((c, j))
            i = j + 1
            continue
        want = _PAIRS[c]
        if not stack:
            raise _Unreadable
        opener = stack[-1][0]
        if opener == "${" and c == "}" or opener == want:
            stack.pop()
        else:
            raise _Unreadable
        i = j + 1
    return _describe(text, stack)


def _describe(text: str, stack: list[tuple[str, int]]) -> Optional[str]:
    if not stack:
        return None
    char, at = stack[-1]
    if char == "`":
        return f"a template literal opened on line {_line(text, at)}"
    if char == "${":
        return f"a `${{` opened on line {_line(text, at)}"
    return f"a `{char}` opened on line {_line(text, at)}"


_SHELL_START = " \t\n;&|("


def _scan_shell(text: str) -> Optional[str]:
    if re.search(r"<<-?[ \t]*['\"\\]?\w", text):
        return None
    n = len(text)
    stack: list[tuple[str, int]] = []
    i = 0
    token = re.compile(r"[\\#'\"$(){}]")
    while i < n:
        m = token.search(text, i)
        if m is None:
            break
        j = m.start()
        c = text[j]
        if c == "\\":
            i = j + 2
        elif c == "#":
            if j == 0 or text[j - 1] in _SHELL_START:
                eol = text.find("\n", j)
                i = n if eol == -1 else eol
            else:
                i = j + 1
        elif c == "'":
            k = text.find("'", j + 1)
            if k == -1:
                return f"a string opened on line {_line(text, j)}"
            i = k + 1
        elif c == '"':
            k = j + 1
            while k < n and text[k] != '"':
                k += 2 if text[k] == "\\" else 1
            if k >= n:
                return f"a string opened on line {_line(text, j)}"
            i = k + 1
        elif c == "$":
            nxt = text[j + 1:j + 2]
            if nxt == "'":
                k = j + 2
                while k < n and text[k] != "'":
                    k += 2 if text[k] == "\\" else 1
                if k >= n:
                    return f"a string opened on line {_line(text, j)}"
                i = k + 1
            elif nxt == "(":
                stack.append(("(", j))
                i = j + 2
            elif nxt == "{":
                stack.append(("{", j))
                i = j + 2
            else:
                i = j + 1
        elif c in "({":
            stack.append((c, j))
            i = j + 1
        else:
            if not stack:
                if c == "}":
                    raise _Unreadable
                i = j + 1
                continue
            if stack[-1][0] == _PAIRS[c]:
                stack.pop()
            elif c == ")":
                pass
            else:
                raise _Unreadable
            i = j + 1
    return _describe(text, stack)


_YAML_TEMPLATE = re.compile(r"(?<!\$)\{\{|\{%|\{#|<%")


def _block_scalar_header_end(text: str, i: int) -> int:
    """End index of a YAML block scalar header (``|`` or ``>``, optional
    indicators, optional comment) starting at *i* and ending its line, or -1."""
    n = len(text)
    if i >= n or text[i] not in "|>":
        return -1
    k = i + 1
    while k < n and text[k] in "+-0123456789":
        k += 1
    while k < n and text[k] in " \t":
        k += 1
    if k < n and text[k] == "#":
        eol = text.find("\n", k)
        k = n if eol == -1 else eol
    if k < n and text[k] != "\n":
        return -1
    return k


def _scan_yaml(text: str) -> Optional[str]:
    if _YAML_TEMPLATE.search(text) or "\t" in text:
        return None
    n = len(text)
    stack: list[tuple[str, int]] = []
    i = 0
    at_start = True
    while i < n:
        c = text[i]
        if c == "\n":
            i += 1
            if not stack:
                at_start = True
            continue
        if c in " \t\r":
            i += 1
            continue
        if c == "#" and (i == 0 or text[i - 1] in " \t\n"):
            eol = text.find("\n", i)
            i = n if eol == -1 else eol
            continue
        if at_start and c == "-" and text[i + 1:i + 2] in (" ", "\n", ""):
            i += 1
            continue
        if at_start and c in "\"'":
            if c == '"':
                k = i + 1
                while k < n and text[k] != '"':
                    k += 2 if text[k] == "\\" else 1
            else:
                k = i + 1
                while k < n:
                    if text[k] == "'":
                        if text[k + 1:k + 2] == "'":
                            k += 2
                            continue
                        break
                    k += 1
            if k >= n:
                return f"a quoted value opened on line {_line(text, i)}"
            i = k + 1
            at_start = False
            continue
        if at_start and c in "[{":
            stack.append((c, i))
            i += 1
            continue
        if stack and c in "]}":
            if stack[-1][0] != _PAIRS[c]:
                raise _Unreadable
            stack.pop()
            i += 1
            at_start = False
            continue
        if stack and c == ",":
            at_start = True
            i += 1
            continue
        if c == ":" and text[i + 1:i + 2] in (" ", "\n", "\r", ""):
            at_start = True
            i += 1
            end = _block_scalar_header_end(text, _skip_ws(text, i))
            if end >= 0:
                i = _skip_block_scalar(text, text.rfind("\n", 0, i) + 1, end)
            continue
        if c in "|>" and at_start:
            end = _block_scalar_header_end(text, i)
            if end >= 0:
                i = _skip_block_scalar(text, text.rfind("\n", 0, i) + 1, end)
                at_start = True
                continue
        at_start = False
        i += 1
    return _describe(text, stack)


def _skip_ws(text: str, i: int) -> int:
    while i < len(text) and text[i] in " \t":
        i += 1
    return i


def _skip_block_scalar(text: str, key_line_start: int, from_index: int) -> int:
    n = len(text)
    first = text[key_line_start:from_index]
    indent = len(first) - len(first.lstrip(" "))
    eol = text.find("\n", from_index)
    if eol == -1:
        return n
    i = eol + 1
    while i < n:
        end = text.find("\n", i)
        line = text[i:n if end == -1 else end]
        if line.strip() and len(line) - len(line.lstrip(" ")) <= indent:
            return i
        i = n if end == -1 else end + 1
    return n


_HTML_TEMPLATE = re.compile(r"\{\{|\{%|\{#|<%|<\?|<#|\$\{|@\{|\{\$")
_TAG_START = re.compile(r"<(/?)([A-Za-z][A-Za-z0-9:_.-]*)|<![A-Za-z]")
_RAW_TEXT_ELEMENTS = ("script", "style", "textarea", "title")
_RAW_TEXT_END = {
    name: re.compile(r"</" + name + r"\b", re.IGNORECASE)
    for name in _RAW_TEXT_ELEMENTS}
_HTML_VOID = frozenset((
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
    "param", "source", "track", "wbr"))


def _has_internal_subset(text: str) -> bool:
    """True when a ``<!DOCTYPE`` declaration opens a ``[`` before its ``>``."""
    p = text.find("<!DOCTYPE")
    while p >= 0:
        start = p + len("<!DOCTYPE")
        gt = text.find(">", start)
        if text.find("[", start, len(text) if gt < 0 else gt) >= 0:
            return True
        if gt < 0:
            return False
        p = text.find("<!DOCTYPE", gt)
    return False


def _scan_markup(text: str, xml: bool) -> Optional[str]:
    if not xml and _HTML_TEMPLATE.search(text):
        return None
    if xml and _has_internal_subset(text):
        return None
    n = len(text)
    stack: list[tuple[str, int]] = []
    i = 0
    while True:
        j = text.find("<", i)
        if j < 0:
            break
        if text.startswith("<!--", j):
            k = text.find("-->", j + 4)
            if k < 0:
                return f"a comment opened on line {_line(text, j)}"
            i = k + 3
            continue
        if text.startswith("<![CDATA[", j):
            k = text.find("]]>", j + 9)
            if k < 0:
                return f"a CDATA section opened on line {_line(text, j)}"
            i = k + 3
            continue
        if text.startswith("<?", j):
            k = text.find("?>", j + 2)
            if k < 0:
                return f"a processing instruction opened on line {_line(text, j)}"
            i = k + 2
            continue
        m = _TAG_START.match(text, j)
        if m is None:
            i = j + 1
            continue
        k = m.end()
        while k < n:
            c = text[k]
            if c in "\"'":
                e = text.find(c, k + 1)
                if e < 0:
                    return f"a tag opened on line {_line(text, j)}"
                k = e + 1
                continue
            if c == ">":
                break
            k += 1
        else:
            return f"a tag opened on line {_line(text, j)}"
        closing, name = m.group(1), (m.group(2) or "")
        self_closing = text[k - 1] == "/"
        i = k + 1
        if not name:
            continue
        lname = name if xml else name.lower()
        if closing:
            if xml:
                if not stack or stack[-1][0] != lname:
                    raise _Unreadable
                stack.pop()
            continue
        if xml:
            if not self_closing:
                stack.append((lname, j))
            continue
        if lname in _RAW_TEXT_ELEMENTS and not self_closing:
            e = _RAW_TEXT_END[lname].search(text, i)
            if e is None:
                return f"a <{lname}> element opened on line {_line(text, j)}"
            i = e.end()
    if stack:
        name, at = stack[-1]
        return f"the element <{name}> opened on line {_line(text, at)}"
    return None


_XML_SUFFIXES = (".xml", ".svg", ".xsl", ".xslt", ".xsd", ".plist", ".rss",
                 ".atom", ".xaml", ".csproj", ".props", ".targets")


def unclosed_end(path: Path, text: str) -> Optional[str]:
    """What is still open where *text*, the contents of *path*, ends, or None
    (balanced, a suffix without a scanner, or text the scanner cannot read).
    Python and TOML are judged by their parsers, not here."""
    suffix = path.suffix.lower()
    try:
        lang = _LANGS.get(suffix)
        if lang is not None:
            return _scan_clike(text, lang)
        if suffix in (".sh", ".bash", ".zsh"):
            return _scan_shell(text)
        if suffix in (".yml", ".yaml"):
            return _scan_yaml(text)
        if suffix in (".html", ".htm"):
            return _scan_markup(text, xml=False)
        if suffix in _XML_SUFFIXES:
            return _scan_markup(text, xml=True)
    except (_Unreadable, RecursionError):
        return None
    return None
