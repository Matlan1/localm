# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where a file uses a name, each place with what it is there: a declaration, a call,
another use, text, a comment, or not known because the parser could not read it. Every
loop asks *late* whether it has to stop, and none goes by recursion."""

from __future__ import annotations

import re
import time
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate, islice
from typing import Any, Callable, Iterator, Optional

from localm import textfile

from . import grammars, languages
from .languages.queries import QUERIES

# The kinds of a place, in the order an answer shows them.
DECLARED, CALLED, OTHER, TEXT, UNREAD, COMMENT = "declared", "called", "other", "text", "unread", "comment"

GRAMMARS = languages.grammars()
_DOLLAR = frozenset(languages.endings("syntax", "js"))

# A name stands in one of these nodes ...
_LEAF = re.compile(r"identifier$|^name$|^constant$|^metavariable$|^operator|^op_identifier|^destructor_name"
                   r"|^simple_symbol$|^setter$|^active_pattern$")
# The nodes of bash and PowerShell that hold a name, when no named node is inside.
_BARE = re.compile(r"^(?:word|variable_name|variable|simple_name|function_name|command_name|path_command_name_token)$")
# ... never inside one of these, when looked for from the outside.
_ASIDE = re.compile(r"type_argument|template_argument|^arguments$|parameter|call_suffix|comment|^types$|attribute"
                    r"|modifier|_qualifier$|^array_rank|^size|_type$|^annotated_lambda|^value_arguments"
                    r"|^type_projection|number_literal|initializer_list|argument_list")
_NO_NAME = frozenset({"parenthesized_expression", "call_expression", "invocation_expression", "call",
                      "lambda_expression", "lambda_literal", "func_literal", "subscript_expression"})
_FIELDS = ("declarator", "field", "suffix", "property", "method", "name")

_COMMENT = re.compile(r"comment|xml_doc")
_STRING = re.compile(r"string|char_lit|regex|heredoc|nowdoc|encapsed|\btext\b|jsx_text")
_BASE = re.compile(r"base_list|base_class|base_clause|interface_clause|superclass|super_interfaces|extends|heritage"
                   r"|inheritance|delegation")
# What another use is called, by the node around it; the first that fits.
_WORDS = (
    ("attribute", re.compile(r"^attribute$")),
    ("import", re.compile(r"import|use_|using|include|package|require")),
    ("base", _BASE),
    ("macro", re.compile(r"preproc|macro|token_tree")),
    ("type", re.compile(r"type|generic")),
    ("passed on", re.compile(r"argument")),
)
# Places find() returns at most.
MOST = 20_000
# The word of a declaration that only announces a function, and of one that is no function.
NO_BODY, VALUE = "no body", "value"
_ANNOUNCED = frozenset({"declaration", "field_declaration", "function_signature", "method_signature",
                        "abstract_method_signature", "function_signature_item"})
# Endings whose names count in capital and small letters alike.
_ANY_CASE = re.compile(r"\.(?:ph(?:p\d?|tml)|sql|ps[md]?1)$")
# A mark at a declaration, and those that only describe what they stand at.
_MARK = re.compile(r"^(?:decorator|annotation|marker_annotation|attribute|attribute_list|attribute_item)$")
_DESCRIBES = re.compile(r"staticmethod|classmethod|(?:cached_)?property|setter|getter|deleter|dataclass|(?:lru_)?cache"
                        r"|wraps|(?:async)?contextmanager|abstractmethod|overload|final|deprecated|obsolete|inline|must_use"
                        r"|derive|allow|warn|deny|doc|cfg|repr|suppress\w*|null\w*|notnull|nonnull|jvm\w+|serializable|serial"
                        r"|available|discardableresult|mainactor|flags|safevarargs|functionalinterface", re.I)
_CLASS_LIKE = re.compile(r"^(?!class_(?:method|property)_)(?:class|struct|impl|object|interface|enum|trait|protocol|record)\w*(?<!body)(?<!list)$|_type_defn$")
# A header that is C++ and no C.
_CPP = re.compile(rb"^[ \t]*(?:class|namespace|template|public|private|protected|using)\b[^=\n]*[{<:;]|^[ \t]*(?:class|namespace)[ \t]+\w+", re.M)
# A declaration that only its own body can use.
_FUNCTION = re.compile(r"function|method|constructor|arrow|lambda|^init_declaration$|^func")
# What gives a value to the name that stands first in it.
_GIVES = re.compile(r"parameter|declarator$|variable_declaration|let_declaration|short_var|^assignment|keyword_argument|name_colon"
                    r"|^for|foreach|^enhanced_for|binding|^pair$|^arrow_function$|^lambda_expression$|^named_expression$|^(?:if|guard)_statement$"
                    r"|^declaration|^instanceof_expression$|^lambda_capture_initializer$|^catch_block$|^keyed_element$|^field_initializer$|^initializer_pair$")
# What gives one to every name that stands right in it.
_GIVES_ALL = re.compile(r"^(?:implicit_parameter|parenthesized_variable_designation|catch_declaration|inferred_parameters|resource|value_argument_label"
                        r"|case_class_pattern|typed_pattern|enumerator|exception_variable|keyword_pattern|field_designator|as_pattern_target"
                        r"|case_pattern|jsx_attribute|property_signature|pair_pattern|enum_body|pattern|list_pattern|tuple_pattern)$")
_FIRST = ("name", "pattern", "left", "declarator", "bound_identifier", "parameter", "parameters", "key")
# What a C or C++ function cannot be declared in.
_INSIDE = re.compile(r"_statement$|^else_clause$")
# A module of Ruby or a trait of PHP that a class takes in, looked for in the first bytes of its body.
_MIXED = re.compile(rb"^[ \t]*(?:include|extend|prepend|use)[ \t]+([A-Z\\][\w:\\, ]*+)\s*[;\n{]", re.M)
# What a type of F# takes over or implements, looked for there as well.
_TAKES = re.compile(rb"^[ \t]*(?:inherit|interface(?=[^\n{]*\bwith\b))[ \t]+([\w.]+)", re.M)
_BODY = 20_000
_NO_BASE = frozenset({"extends", "implements", "public", "private", "virtual", "object", "ABC", "Protocol"})
# A string or comment longer than this in a file with errors is taken for unread code.
_RUNAWAY_LINES = 40


@dataclass(frozen=True)
class Use:
    """One place: its *line* as read_file counts, the *kind*, one *word* for another use,
    *where* it stands (the definitions around it), the *line_text* and what is written
    right *before* the name there (``cart`` in ``cart->total()``). *binds*: what gives the name a
    value of its own there, a parameter, a variable, an argument or the ``pair`` of an object; "" for nothing."""
    line: int
    kind: str
    word: str
    where: str
    line_text: str
    before: str
    binds: str = ""


def _written(name: str, ending: str) -> tuple[str, str]:
    """*name* as files with *ending* write it, and the short form C# allows for an
    attribute class ("" elsewhere)."""
    if ending not in _DOLLAR:
        name = name.lstrip("$") or name
    return name, name.removesuffix("Attribute") if ending == ".cs" and name.endswith("Attribute") else ""


def needle(name: str, ending: str) -> tuple[str, bool]:
    """A text every file with *ending* that uses *name* holds, and whether its case does not count."""
    whole, short = _written(name, ending)
    return short or whole, bool(_ANY_CASE.search(ending))


# A hyphen between a letter and a name, before it or behind it, as in ``apt-get`` and ``Get-Item``.
_HYPHEN_BEFORE = re.compile(rb"[A-Za-z0-9_]-")
_HYPHEN_BEHIND = re.compile(rb"-[A-Za-z_]")
# The kind of a place in a script that is only a part of a longer name, which is no use.
_PART = "part"
# What may stand in a node of a script's name before the name, and behind it.
_BEFORE_NAME = re.compile(rb"(?:.*[$:\\/{])?", re.S)
_BEHIND_NAME = re.compile(rb"\}?(?:\.(?:sh|bash|ps1|psm1))?")


def _pattern(name: str, ending: str) -> re.Pattern[bytes]:
    """*name* in UTF-8 text where no ASCII letter goes on with it, or behind ``\\n``, ``\\r`` or ``\\t``; ``save!`` and ``empty?`` end
    where they are written, and are other names than ``save`` in Ruby. ``$`` is a letter of a name in
    JavaScript and TypeScript."""
    whole, short = _written(name, ending)
    letter = rb"[\w" + (b"$" if ending in _DOLLAR else b"") + b"]"
    end = b""
    if whole[-1].isalnum() or whole[-1] in "_$":
        end = b"(?!" + letter + (rb"|[!?](?!=)" if ending == ".rb" else b"") + b")"
    words = b"|".join(re.escape(word.encode("utf-8")) for word in (whole, short) if word)
    return re.compile(b"(?:(?<!" + letter + rb")|(?<=\\[nrt]))(?:" + words + b")" + end, re.I if _ANY_CASE.search(ending) else 0)


# Letters of the scripts that put no space between a word and the next or what is added to it: Thai, Lao, Burmese, Khmer, Japanese,
# Chinese, Korean.
_NO_SPACES = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff]")


def hits(data: bytes, name: str, ending: str = "") -> Iterator[tuple[int, int, bool]]:
    """Where the UTF-8 text *data* has the whole word *name*: start, end, and whether it is one only in text and
    comments: beside a letter of a script without spaces, or behind ``\\n``, ``\\r`` or ``\\t``."""
    for m in _pattern(name, ending).finditer(data):
        start, stop = m.span()
        before, after = data[max(0, start - 4):start].decode("utf-8", "ignore")[-1:], data[stop:stop + 4].decode("utf-8", "ignore")[:1]
        ahead = data[max(0, start - 60):max(0, start - 1)]
        escaped = before in ("n", "r", "t") and (len(ahead) - len(ahead.rstrip(b"\\"))) % 2 == 1
        if before in ("n", "r", "t") and not escaped:
            continue
        beside = [one for one in ("" if escaped else before, after)
                  if one and not one.isascii() and (one.isalnum() or unicodedata.category(one)[0] == "M")]
        if all(map(_NO_SPACES.match, beside)):
            yield start, stop, escaped or bool(beside)


# Pages that take a value from Java or PHP by the name of its getter without "get".
_TEMPLATES = (".html", ".twig", ".jsp", ".ftl")


def other_spellings(name: str, ending: str, declared: Optional[str]) -> list[tuple[str, str, str]]:
    """How another file may write *name* that :func:`find` does not look for, when a file
    with *ending* declares it with the word *declared* (None: no declaration was found):
    the spelling, a pattern for it, and the ending of the files it stands in ("" for all)."""
    key = GRAMMARS.get(ending, ("",))[0]
    big, humps = name[:1].upper() + name[1:], re.split(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", name)
    prop = re.sub(r"^(?:get|set|is)(?=[A-Z])", "", name)
    prop, tag, file = prop[0].lower() + prop[1:], "-".join(humps).lower(), "_".join(humps).lower()
    value, kind = declared in (None, VALUE), len(humps) > 1 and name[0].isupper()
    reads, sets, at = re.match("(?:get|is)[A-Z]", name), re.match("set[A-Z]", name), rf"\.{re.escape(prop)}\b(?!\s*\()"
    symbol = file.removesuffix("_controller") if name[0].isupper() and (len(humps) == 1 or humps[-1] == "Controller") else ""
    ways = {
        "getter": [(f"{get}{big}", rf"\b{get}{re.escape(big)}\b", "") for get in ("get", "set", "is") if value]
        + ([(f"set{name[2:]}", rf"\bset{re.escape(name[2:])}\b", "")] if value and re.match("is[A-Z]", name) else []),
        "setter": [(f"{name}_=", rf"\b{re.escape(name)}_=", ".scala")],
        "property": ([(prop, at, ".kt"), *((prop, r"(?:\{\{|\{%|[$#*]\{|<[#@][\w.]*+[ \t(])[^{}\n]{0,200}" + at, page) for page in _TEMPLATES)] if reads
                     else [(prop, rf"{at}|\b{re.escape(prop)}\s*=(?!=)", ".kt")] if sets else []),
        "tag": [(tag, rf"<{re.escape(tag)}\b", "")] if kind else [],
        "file": ([(file, rf"\b{re.escape(file)}s?\b", "")] if kind else [])
        + ([(symbol, rf"(?<![\w:]):{re.escape(symbol)}s?\b", ".rb")] if symbol else []),
        "attribute": [(f"{name}Attribute", rf"\b{re.escape(name)}Attribute\b", ".cs")] if declared is None else [],
        "private": [(f"_ClassName{name}", rf"\b_\w+{re.escape(name)}\b", ".py")] if name.startswith("__") else []}
    return [way for which in (QUERIES[key].also if key else ()) for way in ways[which]]


def _mark_at(node: Any, data: bytes) -> str:
    """Through what the declaration *node* may be called without its name (``@router.get``, ``override``,
    ``default export``, ``base Model``); "" for nothing, and for a mark that only describes."""
    near = [*node.children, *(child for part in node.children if part.type == "modifiers" for child in part.children)]
    before = node
    while (before := before.prev_named_sibling) is not None and (_MARK.search(before.type) or _COMMENT.search(before.type)):
        near.append(before)
    for one in near:
        if _MARK.search(one.type):
            text = data[one.start_byte:min(one.end_byte, one.start_byte + 200)].decode("utf-8", "replace")
            for name in re.sub(r"\([^()]*\)|\(.*", "", text, flags=re.S).strip("@#[]! \r\n").split(","):
                if name.strip() and not _DESCRIBES.fullmatch(re.split(r"\.|::", name.strip())[-1]):
                    return f"@{name.strip()}" if text[0] == "@" else f"[{name.strip()}]"
    declarator = node.child_by_field_name("declarator") or node
    if b"override" in (data[child.start_byte:child.end_byte] for child in (*near, *declarator.children)):
        return "override"
    parent = node.parent
    if parent is not None and _exports_default(parent):
        return "default export"
    for _level in range(3):
        if parent is None:
            break
        if _CLASS_LIKE.search(parent.type):
            return " ".join(["base", *named[:5]]) if (named := _bases(parent, data)) else ""
        parent = parent.parent
    return ""


def _bases(node: Any, data: bytes) -> list[str]:
    """The names in the head of the class *node*: what it extends, implements or is an ``impl`` of."""
    bases = [node.child_by_field_name("superclasses"), node.child_by_field_name("trait"),
             *(child for child in node.children if _BASE.search(child.type))]
    named = re.findall(r"[A-Za-z_]\w*", b" ".join(data[b.start_byte:b.end_byte] for b in bases if b).decode("utf-8", "replace"))
    end = min(node.end_byte, node.start_byte + _BODY)
    for mixed in (*_MIXED.findall(data, node.start_byte, end), *_TAKES.findall(data, node.start_byte, end)):
        named += re.findall(r"[A-Za-z_]\w*", mixed.decode("utf-8", "replace"))
    return [name for name in named if name not in _NO_BASE]


def _exports_default(node: Any) -> bool:
    return node.type == "export_statement" and any(child.type == "default" for child in node.children)


def _is_macro(node: Any, name: Any, data: bytes) -> bool:
    """Whether the C or C++ "declaration" *node* of *name* stands in a function, or has a body and no type."""
    around = outer = node.parent
    while around is not None and re.match(r"template_declaration|preproc_", around.type):
        around = around.parent
    while outer is not None and outer.type != "function_definition":
        outer = outer.parent
    inside = (around is not None and bool(_INSIDE.search(around.type))
              and (outer is None or b"(" in data[outer.start_byte:node.start_byte].split(b"{")[0]))   # no class read as C
    if node.type != "function_definition":
        return inside and node.type == "declaration"
    return inside or (node.child_by_field_name("type") is None and b"::" not in data[node.start_byte:name.start_byte]
                      and (around is None or around.type != "field_declaration_list"))


def last_name(node: Any) -> Any:
    """The node of the last name in a declared name or a called expression *node*
    (``b`` of ``a->b<int>``); None when there is none."""
    while node is not None:
        kind = node.type
        if (not node.is_named or kind in ("operator_cast", "destructor_name", "operator_name")
                or (_LEAF.search(kind) and not any(c.type.endswith("identifier") for c in node.named_children))
                or _BARE.search(kind) and not node.named_children):
            return node
        if kind in _NO_NAME:
            return None
        inner = next((c for f in _FIELDS if (c := node.child_by_field_name(f)) is not None), None)
        if inner is None:
            inner = next((c for c in reversed(node.named_children) if not _ASIDE.search(c.type)), None)
        node = inner
    return None


def _named(key: str, which: str, root: Any, late: Callable[[], bool]) -> Iterator[tuple[Any, Any]]:
    """The name nodes the query *which* of the grammar *key* finds under *root*, each
    with its declaration (itself for a call). Raises TimeoutError when *late*."""
    from tree_sitter import QueryCursor
    query = grammars.query(key, which)
    if query is None:
        return
    for _pattern, found in QueryCursor(query).matches(root, progress_callback=lambda *_at: late()):
        if late():
            break
        for node in found.get("name") or found.get("f") or ():
            yield node, (found["t"][0] if "t" in found else node)
    if late():
        raise TimeoutError("the search took too long")


def unread_lines(root: Any, late: Callable[[], bool]) -> set[int]:
    """The rows (from 0) the parser skipped: text directly under an error, not what it
    did read inside one."""
    rows: set[int] = set()
    stack = [root]
    while stack:
        if late():
            raise TimeoutError("the search took too long")
        node = stack.pop()
        if node.is_missing or (node.is_error and not node.child_count):
            rows.update(range(node.start_point.row, node.end_point.row + 1))
        for child in node.children:
            if node.is_error and not child.child_count and not _COMMENT.search(child.type):
                rows.update(range(child.start_point.row, child.end_point.row + 1))
            elif child.has_error or child.is_missing:
                stack.append(child)
    return rows


def _parsed(key: str, data: bytes, late: Callable[[], bool], seconds: float) -> tuple[Any, set[int]]:
    """The root of *data* read with the grammar *key* and its unread rows; (None, set())
    when the grammar cannot be loaded."""
    tree = grammars.parse(key, data, seconds, late)
    root = tree and tree.root_node
    return root, unread_lines(root, late) if root is not None and root.has_error else set()


def read_code(data: bytes, ending: str, late: Callable[[], bool], seconds: float) -> tuple[str, Any, set[int]]:
    """The grammar a file with *ending* is read with (C as C++ where that leaves fewer lines unread, and
    ``.h`` where it holds words of C++), the root of *data* and its unread rows; no root without a grammar that loads."""
    key = GRAMMARS.get(ending, ("",))[0]
    if ending == ".h" and _CPP.search(data):
        key = "cpp"
    root, rows = _parsed(key, data, late, seconds) if key else (None, set())
    if key == "c" and rows:
        other, fewer = _parsed("cpp", data, late, seconds)
        if other is not None and len(fewer) < len(rows):
            return "cpp", other, fewer
    return key, root, rows


def line_starts(text: str) -> list[int]:
    """Where each line of *text* begins in its UTF-8 bytes, and the end; lines as read_file counts them."""
    return [0, *accumulate(len(line.encode("utf-8", "replace")) for line in textfile.lines(text, keepends=True))]


def _word(node: Any) -> str:
    """What another use at *node* is called."""
    if node.parent is not None and _exports_default(node.parent):
        return "default export"
    around = [node, node.parent, node.parent and node.parent.parent]
    return next((word for word, rx in _WORDS for one in around if one and rx.search(one.type)), "read")


def _binds(node: Any) -> str:
    """What gives the name *node* a value of its own: a parameter, a variable, an argument, the pair of an object."""
    if node.type == "implicit_parameter" or node.parent and node.parent.type == "value_argument" and node.next_sibling and node.next_sibling.type == "=":
        return node.type
    for around in (node.parent, node.parent and node.parent.parent):
        if around is not None and (_GIVES.search(around.type) or _GIVES_ALL.search(around.type)):
            kind = around.child_by_field_name("type")
            if kind is not None and kind.start_byte <= node.start_byte < kind.end_byte:
                return ""
            if _GIVES_ALL.search(around.type) and around == node.parent:
                return around.type
            first = next((c for field in _FIRST if (c := around.child_by_field_name(field)) is not None), around.named_children[0])
            if first.start_byte <= node.start_byte < first.end_byte:
                return around.type
    return ""


def _place(root: Any, start: int, end: int, rows: set[int]) -> tuple[str, str]:
    """Kind and word of the name at *start* that is neither declared nor called there."""
    node = root.descendant_for_byte_range(start, end)
    if node is None:
        return UNREAD, ""
    if node.type == "variable" and node.parent is not None and node.parent.type.startswith("expandable"):
        return OTHER, _word(node)                                    # PowerShell reads a variable inside its text
    kinds = " ".join(n.type for n in (node, node.parent) if n is not None)
    long = root.has_error and node.end_point.row - node.start_point.row > _RUNAWAY_LINES
    for kind, rx in ((COMMENT, _COMMENT), (TEXT, _STRING)):
        if rx.search(kinds):
            return (UNREAD if long else kind), ""
    if node.type == "preproc_else" or node.is_error or node.start_point.row in rows:
        return UNREAD, ""
    return OTHER, _word(node)


def _owner(text: str) -> str:
    """The name in *text* without type arguments, parameters and pointer marks."""
    return re.sub(r"<[^<>]*>|\[[^\[\]]*\]", "", text).split("(")[0].strip("*& \t\r\n")


def _places(ending: str, data: bytes, hits: list[tuple[int, int]], late: Callable[[], bool],
            seconds: float) -> Optional[list[tuple[str, str, str, str]]]:
    """Kind, word, the definitions around it and what :func:`_binds` it for each of *hits*
    (start and end in *data*, in order), or None when *ending* has no grammar that loads."""
    key, root, rows = read_code(data, ending, late, seconds)
    if root is None:
        return None
    starts = [start for start, _end in hits]
    kinds: dict[int, tuple[str, str]] = {}
    around: list[tuple[int, int, int, str]] = []       # start, end, start of the name, name

    def mark(node: Any, kind: str, word: str = "", declaration: Any = None) -> None:
        if bisect_left(starts, node.start_byte) < bisect_right(starts, node.end_byte):
            name = last_name(node)
            at = bisect_left(starts, name.start_byte) if name is not None else 0
            if name is not None and key in ("bash", "powershell"):      # the whole name, not a word of a path or a longer name
                while at < len(hits) and hits[at][1] <= name.end_byte and not (
                        _BEFORE_NAME.fullmatch(data, name.start_byte, hits[at][0]) and _BEHIND_NAME.fullmatch(data, hits[at][1], name.end_byte)):
                    at += 1
            if name is not None and at < len(hits) and hits[at][1] <= name.end_byte:
                if word != VALUE and declaration and key in ("c", "cpp") and _is_macro(declaration, name, data):
                    kinds[starts[at]] = OTHER, "macro"
                else:
                    kinds[starts[at]] = kind, word or (_mark_at(declaration, data) if declaration else "")

    for node, _call in _named(key, "calls", root, late):
        mark(node, CALLED)
    for which in ("owners", "values", "definitions"):
        for node, declaration in _named(key, which, root, late):
            announced = which == "definitions" and declaration.type in _ANNOUNCED
            if which != "owners":
                mark(node, DECLARED, VALUE if which == "values" else NO_BODY if announced else "", declaration)
            if which != "values":
                name = last_name(node) if which == "definitions" else None
                around.append((declaration.start_byte, declaration.end_byte, name.start_byte if name is not None else -1,
                               data[node.start_byte:min(node.end_byte, node.start_byte + 120)].decode("utf-8", "replace")))
    around.sort(key=lambda d: (d[0], -d[1]))
    found: list[tuple[str, str, str, str]] = []
    inside: list[tuple[int, int, int, str]] = []       # the definitions open at this place, the outer first
    at = 0
    for start, end in hits:
        if late():
            raise TimeoutError("the search took too long")
        while at < len(around) and around[at][0] <= start and not late():
            while inside and inside[-1][1] <= around[at][0]:
                inside.pop()
            inside.append(around[at])
            at += 1
        while inside and inside[-1][1] <= start:
            inside.pop()
        kind, word = kinds.get(start) or _place(root, start, end, rows)
        names = [_owner(d[3]) for d in inside[-3:] if d[2] != start]
        node = root.descendant_for_byte_range(start, end) if kind == OTHER else None
        if node is not None and key in ("bash", "powershell") and node.type not in ("variable", "variable_name") and (
                _HYPHEN_BEFORE.fullmatch(data, max(0, start - 2), start) or _HYPHEN_BEHIND.fullmatch(data, end, min(len(data), end + 2))):
            kind = _PART
        found.append((kind, word, ".".join(n for n in names[-2:] if n), _binds(node) if node is not None else ""))
    return found


def declared(data: bytes, ending: str, late: Callable[[], bool], seconds: float) -> Optional[tuple[Counter, int, dict[str, set[str]]]]:
    """How often the file text *data* declares each name, as (the class around it, name, whether it is only
    announced), without what lies in a function, how many lines could not be read, and the names in the
    head of each class. None for a file that is not read as code or takes too long."""
    end = time.monotonic() + seconds
    try:
        key, root, rows = read_code(data, ending, late, seconds)
        if root is None:
            return None
        spans, names, heads = [], [], {}
        announces = "announces" in QUERIES[key].traits
        for which in ("owners", "definitions", "values"):
            for node, declaration in _named(key, which, root, lambda: late() or time.monotonic() > end):
                name = last_name(node)
                text = data[node.start_byte:node.end_byte].decode("utf-8", "replace")
                if which != "values":
                    if _CLASS_LIKE.search(declaration.type):
                        heads.setdefault(_owner(text), set()).update(_bases(declaration, data))
                    spans.append((declaration.start_byte, declaration.end_byte, name.start_byte if name and which != "owners" else -1,
                                  "(" if which != "owners" and _FUNCTION.search(declaration.type) else _owner(text)))
                if which != "owners" and name:
                    ahead = data[node.start_byte:name.start_byte].decode("utf-8", "replace").rstrip(": ")
                    said = data[name.start_byte:name.end_byte].decode("utf-8", "replace")
                    names += [(name.start_byte, re.split(r"\W+", ahead)[-1], word, announces or which == "definitions" and declaration.type in _ANNOUNCED)
                              for word in (re.findall(r"[^\W\d_]\w*", said) if name.type == "active_pattern" else [said])]
    except TimeoutError:
        return None
    found: Counter = Counter()
    waiting = sorted(spans, key=lambda span: (-span[0], span[1]))      # the outer first from the end
    inside: list[tuple[int, int, int, str]] = []
    for at, ahead, name, head in sorted(set(names)):
        while waiting and waiting[-1][0] <= at:
            inside.append(waiting.pop())
        inside = [span for span in inside if span[1] > at]
        around = next((span[3] for span in reversed(inside) if span[2] != at), "")
        if around != "(":
            found[ahead or around, name, head] += 1
    return found, len(rows), heads


# The name before the one that was found: ``cart`` in ``cart->``, ``cart().`` or ``Cart<T>::``.
_BEFORE = re.compile(r"([\w$]+)\s*(?:\(\s*\)|<[^<>]*>)?\s*(?:\?\.|!\.|\.|(->)|\?->|::|\\)\s*$")
_ARROWS = frozenset({"", "c", "cpp", "php"})


def find(data: bytes, ending: str, name: str, late: Callable[[], bool], seconds: float,
         as_code: bool = True) -> tuple[list[Use], bool]:
    """The places where the file text *data* (its name ends in *ending*) has the word
    *name*, and whether it was read as code; without that (or *as_code*) all are ``TEXT``. Raises
    TimeoutError when *late* or after *seconds*. Of more than ``MOST`` places one more
    than that is returned."""
    end = time.monotonic() + seconds

    def over() -> bool:
        return time.monotonic() > end or late()

    text = data.decode("utf-8", "replace").removeprefix("\ufeff")
    data = text.encode("utf-8")
    found = list(islice(hits(data, name, ending), MOST + 1))
    if not found:
        return [], True
    key = GRAMMARS.get(ending, ("",))[0] if as_code else ""
    places = _places(ending, data, [(start, stop) for start, stop, _text in found], over, seconds) if as_code else None
    short = _written(name, ending)[1].encode("utf-8")
    ends = line_starts(text)[1:]
    uses = []
    for i, (start, stop, only_text) in enumerate(found):
        if over():
            raise TimeoutError("the search took too long")
        at = bisect_right(ends, start)
        begin = ends[at - 1] if at else 0
        prefix = data[max(begin, start - 120):start].decode("utf-8", "replace")
        before = _BEFORE.search(prefix) if prefix.rstrip().endswith((".", ">", ":", "\\")) else None
        if before and before.group(2) and key not in _ARROWS:
            before = None
        kind, word, where, binds = places[i] if places else (TEXT, "", "", "")
        if kind == _PART or only_text and kind not in (TEXT, COMMENT):
            continue
        if kind == DECLARED and "selves" in QUERIES[key].traits:
            before = None
        if short and data[start:stop] == short and word != "attribute":
            continue
        uses.append(Use(at + 1, kind, word, where, _shown_part(data, begin, ends[at], start),
                        before.group(1).lstrip("$") if before else "", binds))
    if len(found) > MOST >= len(uses):
        raise TimeoutError("more places than are looked at")
    return uses, places is not None


# Characters shown of one line.
_LINE_CHARS = 160


def _shown_part(data: bytes, begin: int, end: int, at: int) -> str:
    """The line from *begin* to *end* of *data* without its margins, of a long one the
    part around *at*."""
    if end - begin <= 4 * _LINE_CHARS:
        line = data[begin:end].decode("utf-8", "replace")
        if len(line) <= _LINE_CHARS:
            return line.strip()
    first = max(begin, at - 50)
    text = data[first:min(end, first + 4 * _LINE_CHARS)].decode("utf-8", "ignore")
    more = len(text) > _LINE_CHARS or first + 4 * _LINE_CHARS < end
    return ("... " if first > begin else "") + text[:_LINE_CHARS].strip() + (" ..." if more else "")
