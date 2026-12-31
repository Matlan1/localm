# SPDX-License-Identifier: AGPL-3.0-or-later
"""Structural file outlines: the classes, functions and methods a source file
declares, each with the exact line span it occupies.

Python is parsed with ``ast``, every other language (and a Python file that
does not parse) with its tree-sitter grammar, so spans are exact. What the
parser could not read, and a file without a grammar or one that takes too
long, goes through a regex scan that finds declaration lines by shape and
estimates each end line from indentation; the result says so.

Line numbers are 1-based and follow ``str.splitlines`` - the same line
breaking ``read_file`` uses for its offset/limit - so a span can be passed to
``read_file`` as is.

The result feeds the ``outline_file`` coder tool (tools/outline.py), which
lets the model read a large file's shape first and then ``read_file`` just the
span it needs.
"""

from __future__ import annotations

import ast
import re
import time
import warnings
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional

from . import grammars, languages, uses


@dataclass(frozen=True)
class OutlineEntry:
    kind:  str      # "class", "function", "method", "struct", ...
    text:  str      # the declaration as written, e.g. "def area(self) -> float"
    start: int      # 1-based first line (a decorated Python def starts at its first decorator)
    end:   int      # 1-based last line, inclusive
    depth: int      # 0 = top level, 1 = member of a depth-0 entry, ...
    name:  str = ""             # "" for a macro that stands like a function
    outer: bool = True          # no member of a class; what a namespace or module holds is outer too
    inner: bool = False         # inside of a function
    by_pattern: bool = False    # found by the regex scan in a parsed file
    column: int = 0             # where the name stands in its line, from the regex scan


@dataclass(frozen=True)
class Outline:
    entries: list[OutlineEntry]
    method:  str        # "ast", "parsed", "regex", or "unsupported" (no outline for this file type)
    lang:    str
    lines:   int        # total lines, counted the way read_file reports them
    why:     str = ""   # why a file of a language with a grammar was not parsed


@dataclass(frozen=True)
class FormattedOutline:
    body:      str
    shown:     int           # entries rendered
    total:     int           # entries that matched (end line >= from_line)
    next_from: int | None    # from_line that continues after a cut, None when nothing was cut


_MAX_DECL_CHARS = 110   # a declaration longer than this is shown cut short

# Every extension that can be outlined, with its language.
_EXT_LANG: dict[str, str] = languages.of_ending()


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_DECL_CHARS else text[:_MAX_DECL_CHARS - 3] + "..."


# ---------------------------------------------------------------------------
#  Python: exact, via ast
# ---------------------------------------------------------------------------

def _py_signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases]
        bases += [f"{k.arg}={ast.unparse(k.value)}" for k in node.keywords if k.arg]
        return f"class {node.name}" + (f"({', '.join(bases)})" if bases else "")
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){ret}"


def _py_start(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


_Match: Any = getattr(ast, "Match", None)
_TryStar: Any = getattr(ast, "TryStar", None)


def _py_collect_try(node: Any, depth: int, in_class: bool, out: list[OutlineEntry]) -> None:
    """A ``try`` / ``try*`` statement's body, handlers, else and finally blocks."""
    _py_collect(node.body, depth, in_class, out)
    for handler in node.handlers:
        _py_collect(handler.body, depth, in_class, out)
    _py_collect(node.orelse, depth, in_class, out)
    _py_collect(node.finalbody, depth, in_class, out)


def _py_collect_match(node: Any, depth: int, in_class: bool, out: list[OutlineEntry]) -> None:
    for case in node.cases:
        _py_collect(case.body, depth, in_class, out)


def _py_collect(body: list[ast.stmt], depth: int, in_class: bool,
                out: list[OutlineEntry]) -> None:
    """Declarations in *body*, descending into class bodies and into the
    compound statements (``if``, ``try``, ``with``, ``match``) that wrap
    declarations at module or class level. A function body is not descended:
    its nested helpers are implementation detail, not structure."""
    for node in body:
        if isinstance(node, ast.ClassDef):
            out.append(OutlineEntry("class", _clip(_py_signature(node)),
                                    _py_start(node), node.end_lineno or node.lineno, depth))
            _py_collect(node.body, depth + 1, True, out)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "method" if in_class else "function"
            out.append(OutlineEntry(kind, _clip(_py_signature(node)),
                                    _py_start(node), node.end_lineno or node.lineno, depth))
        elif isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
            _py_collect(node.body, depth, in_class, out)
            _py_collect(node.orelse, depth, in_class, out)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            _py_collect(node.body, depth, in_class, out)
        elif isinstance(node, ast.Try) or (_TryStar is not None and isinstance(node, _TryStar)):
            _py_collect_try(node, depth, in_class, out)
        elif _Match is not None and isinstance(node, _Match):
            _py_collect_match(node, depth, in_class, out)


_AST_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def _line_translator(text: str):
    """A function mapping an ``ast`` line number to the line number
    ``str.splitlines`` (and so ``read_file``) gives the same position, or None
    when the two agree for this text.

    ``ast`` breaks lines only at \\n, \\r and \\r\\n; ``splitlines`` also breaks
    at form feed, vertical tab, the file/group/record separators, NEL and the
    Unicode line and paragraph separators."""
    ast_starts = [0] + [m.end() for m in _AST_LINE_BREAK.finditer(text)]
    split_starts = [0]
    for piece in text.splitlines(keepends=True):
        split_starts.append(split_starts[-1] + len(piece))
    split_starts.pop()
    if ast_starts[:len(split_starts)] == split_starts and \
            len(ast_starts) - len(split_starts) <= 1:
        return None

    def translate(lineno: int) -> int:
        offset = ast_starts[min(lineno, len(ast_starts)) - 1]
        return bisect_right(split_starts, offset)

    return translate


def _outline_python_ast(text: str) -> list[OutlineEntry] | None:
    """Exact outline, or None when *text* does not parse as Python."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    out: list[OutlineEntry] = []
    try:
        _py_collect(tree.body, 0, False, out)
    except RecursionError:
        return None
    translate = _line_translator(text)
    if translate is None:
        return out
    return [OutlineEntry(e.kind, e.text, translate(e.start), translate(e.end), e.depth)
            for e in out]


# ---------------------------------------------------------------------------
#  Everything else: regex declaration scan, estimated end lines
# ---------------------------------------------------------------------------

_NOT_A_DECLARATION: frozenset[str] = frozenset({
    "if", "else", "elif", "for", "foreach", "while", "switch", "case", "catch",
    "return", "do", "try", "finally", "with", "synchronized", "sizeof", "typeof",
    "new", "throw", "using", "lock", "fixed", "unless", "until", "when",
})

# One (kind, pattern) list per language. Each pattern's group 1 is the leading
# indentation and group 2 the declared name; matching is per physical line.
_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    lang.name: [(kind, re.compile(rx)) for kind, rx in lang.outline]
    for lang in languages.ALL if lang.outline}

_MAX_REGEX_LINE = 400   # a longer line (minified code) is not scanned


def supported_suffixes() -> list[str]:
    """Extensions outline_source() can outline, sorted."""
    return sorted(_EXT_LANG)


def _regex_declarations(lines: list[str], lang: str) -> list[tuple[int, int, str, str, str, int]]:
    """(1-based line, indent width, kind, declaration text, name, column of the name) per declaration line."""
    patterns = _PATTERNS.get(lang, [])
    found: list[tuple[int, int, str, str, str, int]] = []
    for lineno, line in enumerate(lines, start=1):
        if len(line) > _MAX_REGEX_LINE or not line.strip():
            continue
        stripped = line.lstrip()
        if stripped.startswith(("//", "#", "*", "/*", "--")):
            continue
        for kind, rx in patterns:
            m = rx.match(line)
            if m is None:
                continue
            name = m.group(2)
            if name in _NOT_A_DECLARATION and (kind == "method" or lang in ("c", "cpp")):
                continue
            indent = len(m.group(1).expandtabs(4))
            decl = stripped.rstrip().rstrip("{").rstrip(":").rstrip()
            found.append((lineno, indent, kind, _clip(decl), name, m.start(2)))
            break
    return found


def _outline_regex(text: str, lang: str) -> list[OutlineEntry]:
    lines = text.splitlines()
    decls = _regex_declarations(lines, lang)
    out: list[OutlineEntry] = []
    stack: list[int] = []        # indentation of each enclosing declaration
    for i, (lineno, indent, kind, decl, name, column) in enumerate(decls):
        while stack and stack[-1] >= indent:
            stack.pop()
        depth = len(stack)
        stack.append(indent)
        end = len(lines)
        for later in range(i + 1, len(decls)):
            next_line, next_indent, *_rest = decls[later]
            if next_indent <= indent:
                end = next_line - 1
                break
        while end > lineno and not lines[end - 1].strip():
            end -= 1
        if depth > 0 and kind == "function":
            kind = "method"
        out.append(OutlineEntry(kind, decl, lineno, max(end, lineno), depth, name, depth == 0,
                                column=column))
    return out


# ---------------------------------------------------------------------------
#  Every language with a grammar
# ---------------------------------------------------------------------------

_PARSE_S = 5.0          # seconds for one file
_TYPE = re.compile(r"class|struct(?!or)|union|enum|interface|trait|protocol(?!_f)|record|object|type(?!_element)|namespace|module|concept"
                   r"|^(?:impl|mod)(?:_|$)|^(?:alias|delegate|exception|given)_")
_HOLDER = re.compile(r"namespace|module|^mod_item$")       # what it holds is outer
_UNSAID = re.compile(r"impl|namespace")                    # gives no name to the map
_ABOVE = re.compile(r"^(?:decorator|attribute_item|attributes)$")      # stands beside its declaration, before it
_NO_NESTING = frozenset({"c", "cpp"})                      # no function lies in a function there


class _Found(NamedTuple):
    """A declaration by its bytes; *kind* is the type of its node, "value" or a kind of the regex scan."""
    start: int
    end: int
    kind: str
    text: str
    name: str
    by_pattern: bool = False


def _declaration_text(declaration: Any, at: int, data: bytes, starts: list[int]) -> str:
    """The *declaration* of the name at byte *at* as written, from the line of the name up to its body."""
    line, body, head = bisect_right(starts, at), declaration.child_by_field_name("body"), b""
    begin, start = starts[line - 1], declaration.start_byte
    if start > begin and (at - begin > _MAX_REGEX_LINE or re.search(rb"[{};]", data[begin:start])):
        begin = start           # another statement stands before it in the line
    elif start < begin and data[begin:at].lstrip().startswith(b"}"):      # the name stands behind the body
        head = data[start:starts[bisect_right(starts, start)]].rstrip() + b" ... "
    # To its body, or to the end of the line without the brace that closes what it lies in.
    end = (body.start_byte if body is not None and body.start_byte > at
           else declaration.end_byte if b"}" in data[declaration.end_byte:starts[line]] else starts[line])
    return _clip((head + data[begin:min(end, begin + 1000)]).decode("utf-8", "replace").rstrip("{:= \r\n\t"))


def _end(node: Any, ends: dict[int, int]) -> int:
    """Where the last code of *node* ends, without the comments and the blank space behind it; *ends* keeps it for each node."""
    way = [node.id]
    while node.id not in ends and (last := next((c for c in reversed(node.children) if c.end_byte > c.start_byte
                                                 and "comment" not in c.type and c.type != "xml_doc"), None)):
        node = last
        way.append(node.id)
    ends.update(dict.fromkeys(way, ends.get(node.id, node.end_byte)))
    return ends[node.id]


def _begin(declaration: Any, data: bytes) -> int:
    """Where *declaration* begins with what belongs to it above: a C++ template line, and the decorators or attributes a
    grammar puts beside it instead of into it."""
    node = declaration
    while True:
        before = node.start_byte
        while before and data[before - 1] in b" \t\r\n\f":
            before -= 1
        if before and data[before - 1] not in b"{};":
            above = node.prev_named_sibling
            while above is not None and (_ABOVE.match(above.type) or "comment" in above.type):
                node = above if _ABOVE.match(above.type) else node
                above = above.prev_named_sibling
        if node.parent is None or node.parent.type != "template_declaration":
            return node.start_byte
        node = node.parent


def _by_grammar(key: str, root: Any, data: bytes, starts: list[int], values: bool,
                late: Callable[[], bool]) -> dict[int, _Found]:
    """What the queries of the grammar *key* find under *root*, by the place of the name; with *values*
    also the constants a module exports."""
    found: dict[int, _Found] = {}
    ends: dict[int, int] = {}
    for which in ("definitions", "listed", *(["values"] if values else [])):
        for node, declaration in uses._named(key, which, root, late):
            around = declaration.parent and declaration.parent.parent
            if which == "values" and (around is None or around.type != "export_statement"):
                continue
            name, kind = uses.last_name(node), declaration.type
            at = (name or node).start_byte
            macro = key in _NO_NESTING and name is not None and uses._is_macro(declaration, name, data)
            if macro and kind != "function_definition" or kind == "token_tree":
                continue
            unnamed = (name is None or not name.is_named or bool(_UNSAID.match(kind))
                       or macro and declaration.child_by_field_name("type") is None)
            found.setdefault(at, _Found(
                _begin(declaration, data), _end(declaration, ends), "value" if which == "values" else kind,
                _declaration_text(declaration, at, data, starts),
                "" if unnamed or name is None else data[at:name.end_byte].decode("utf-8", "replace")))
    rows: dict[tuple[int, int], set[int]] = {}                  # the lines of the names of one declaration
    for at, f in found.items():
        rows.setdefault((f.start, f.end), set()).add(bisect_right(starts, at))
    for at, f in found.items():
        lines = sorted(rows[f.start, f.end])                    # each from its line to that of the next
        here = bisect_right(lines, bisect_right(starts, at))
        found[at] = f._replace(start=starts[lines[here - 1] - 1] if here > 1 else f.start,
                               end=starts[lines[here] - 1] if here < len(lines) else f.end)
    return found


def _by_pattern(text: str, lang: str, root: Any, rows: set[int], starts: list[int], read: dict[int, _Found],
                late: Callable[[], bool]) -> dict[int, _Found]:
    """What the regex scan finds outside of the lines of *read*, where the parser does not know what
    stands there: a line it could not read (*rows*), a macro, or in a file with errors text or a mere name."""
    lines, known, found = text.splitlines(), {bisect_right(starts, at) for at in read}, {}
    for e in _outline_regex(text, lang):
        if late():
            raise TimeoutError
        if e.start in known:
            continue
        at = starts[e.start - 1] + len(lines[e.start - 1][:e.column].encode("utf-8", "replace"))
        kind, word = uses._place(root, at, at + len(e.name.encode("utf-8", "replace")), rows)
        if kind == uses.UNREAD or word == "macro" or root.has_error and (kind == uses.TEXT or word == "read"):
            node = root.descendant_for_byte_range(at, at)
            while node.parent is not None and not node.type.startswith("macro_"):      # its end is the last one possible
                node = node.parent
            found[at] = _Found(starts[e.start - 1], min(starts[e.end], node.end_byte), e.kind, e.text, "" if _UNSAID.match(e.kind) else e.name, True)
    return found


def _in_order(found: dict[int, _Found], key: str, starts: list[int], late: Callable[[], bool]) -> list[OutlineEntry]:
    """*found* in file order, each entry with its lines and what it lies in."""
    out: list[OutlineEntry] = []
    around: list[tuple[int, int, bool, bool]] = [(-1, starts[-1] + 1, False, True)]    # start, end, in a function, outer
    for _at, f in sorted(found.items(), key=lambda one: (one[1].start, -one[1].end, one[0])):
        if late():
            raise TimeoutError
        while around[-1][1] <= f.start or around[-1][:2] == (f.start, f.end):
            around.pop()
        inner, outer = around[-1][2:]
        is_type = bool(_TYPE.search(f.kind))
        if inner and key in _NO_NESTING:        # the function around it has an unmatched brace
            if not is_type and not f.name:
                continue
            inner, outer = False, True
        kind = "value" if f.kind == "value" else "class" if is_type else "function" if outer or inner else "method"
        out.append(OutlineEntry(kind, f.text, bisect_right(starts, f.start), bisect_right(starts, max(f.start, f.end - 1)),
                                len(around) - 1, f.name, outer, inner, f.by_pattern))
        around.append((f.start, f.end, around[-1][2] or not is_type, around[-1][3] and bool(_HOLDER.search(f.kind))))
    return out


def _parsed_entries(text: str, suffix: str, lang: str, seconds: float, values: bool) -> Optional[list[OutlineEntry]]:
    """The declarations the grammar of *suffix* finds in *text*, with what the regex scan finds where the parser
    could not read, in file order; with *values* also the constants a module exports. None without a grammar whose
    queries load. Raises TimeoutError after *seconds*."""
    end = time.monotonic() + seconds

    def late() -> bool:
        return time.monotonic() > end

    data = text.encode("utf-8", "replace")
    key, root, rows = uses.read_code(data, suffix, late, seconds)
    if root is None or grammars.query(key, "definitions") is None:
        return None
    starts = uses.line_starts(text)
    found = _by_grammar(key, root, data, starts, values, late)
    return _in_order(found | _by_pattern(text, lang, root, rows, starts, found, late), key, starts, late)


def _outline_code(text: str, suffix: str, lang: str, seconds: float, values: bool = False) -> Outline:
    """The outline of a file whose language is known, from its grammar within *seconds*, else from the regex scan."""
    lines, why = text.count("\n") + 1, ""
    if suffix in uses.GRAMMARS:
        try:
            entries = _parsed_entries(text, suffix, lang, seconds, values)
            if entries is not None:
                return Outline(entries, "parsed", lang, lines)
            why = f"the {uses.GRAMMARS[suffix][0]} grammar cannot be used"
        except TimeoutError:
            why = "reading it took too long"
    return Outline(_outline_regex(text, lang), "regex", lang, lines, why)


# A name of letters, digits and the marks that stand in names.
_PLAIN = re.compile(r"[$@#]?[^\W\d][\w$]{0,100}[!?]?")
# Names of members the map leaves out.
_EVERY = frozenset({"constructor", "initialize", "__init__", "__construct"})
_NAMES_S = 1.0          # seconds the map gives one file
_NAMES_CHARS = 1_000_000  # and of how much of it


def names(text: str, suffix: str, most: int) -> list[str]:
    """Up to *most* names for the project map: outer types, outer functions, what is exported, then members."""
    entries = _outline_code(text.removeprefix(chr(0xFEFF))[:_NAMES_CHARS], suffix, _EXT_LANG[suffix], _NAMES_S, values=True).entries
    ranked = sorted((e for e in entries if not e.inner),
                    key=lambda e: (not e.outer, e.kind == "value", not _TYPE.search(e.kind)))
    said = dict.fromkeys(re.split(r"[.:]+", e.name)[-1] for e in ranked)
    return [name for name in said if _PLAIN.fullmatch(name) and name not in _EVERY][:most]


# ---------------------------------------------------------------------------
#  Public entry points
# ---------------------------------------------------------------------------

def outline_source(text: str, suffix: str) -> Outline:
    """Outline *text*, a source file with extension *suffix* (e.g. ``".py"``).

    The result's method is "unsupported" (and entries empty) for a file type
    with no outline support, so a caller can tell that apart from a file that
    declares nothing."""
    text, suffix = text.removeprefix(chr(0xFEFF)), suffix.lower()
    lang = _EXT_LANG.get(suffix, "unknown")
    if lang == "unknown":
        return Outline([], "unsupported", lang, text.count("\n") + 1)
    if lang == "python":
        entries = _outline_python_ast(text)
        if entries is not None:
            return Outline(entries, "ast", lang, text.count("\n") + 1)
    return _outline_code(text, suffix, lang, _PARSE_S)


def format_outline(outline: Outline, max_chars: int, from_line: int = 1) -> FormattedOutline:
    """Render the entries of *outline* that end at or after *from_line*, as text
    of at most *max_chars* characters, in file order.

    An enclosing class whose span covers *from_line* is included, so a page that
    starts inside a class still shows which class it is. When the entries do not
    all fit, the rest are cut from the end and ``next_from`` is the *from_line*
    that continues from the first one left out."""
    rows = [e for e in outline.entries if e.end >= from_line]
    used = 0
    lines: list[str] = []
    next_from: int | None = None
    for e in rows:
        line = f"{'  ' * e.depth}L{e.start}-{e.end}  {e.text}" + ("  [by pattern]" if e.by_pattern else "")
        cost = len(line) + (1 if lines else 0)
        if lines and used + cost > max_chars:
            next_from = e.start
            break
        lines.append(line)
        used += cost
    return FormattedOutline("\n".join(lines), len(lines), len(rows), next_from)
