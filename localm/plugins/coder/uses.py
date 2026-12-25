# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where a file uses a name, each place with what it is there: a declaration, a call,
another use, text, a comment, or not known because the parser could not read it.

Every loop asks *late* whether it has to stop, and none goes by recursion: the file may
come from a stranger."""

from __future__ import annotations

import re
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

from . import grammars, languages

# The kinds of a place, in the order an answer shows them.
DECLARED, CALLED, OTHER, TEXT, UNREAD, COMMENT = "declared", "called", "other", "text", "unread", "comment"

_GRAMMARS = languages.grammars()
_DOLLAR = frozenset(languages.endings("syntax", "js"))

# A name stands in one of these nodes ...
_LEAF = re.compile(r"identifier$|^name$|^constant$|^metavariable$|^operator|^op_identifier|^destructor_name"
                   r"|^simple_symbol$|^setter$")
# ... never inside one of these, when looked for from the outside.
_ASIDE = re.compile(r"type_argument|template_argument|^arguments$|parameter|call_suffix|comment|^types$|attribute"
                    r"|modifier|_qualifier$|^array_rank|^size|_type$|^annotated_lambda|^value_arguments"
                    r"|^type_projection|number_literal|initializer_list|argument_list")
_NO_NAME = frozenset({"parenthesized_expression", "call_expression", "invocation_expression", "call",
                      "lambda_expression", "lambda_literal", "func_literal", "subscript_expression"})
_FIELDS = ("declarator", "field", "suffix", "property", "method", "name")

_COMMENT = re.compile(r"comment|xml_doc")
_STRING = re.compile(r"string|char_lit|regex|heredoc|nowdoc|encapsed|^text$|jsx_text")
# What another use is called, by the node around it; the first that fits.
_WORDS = (
    ("import", re.compile(r"import|use_|using|include|package|require")),
    ("base", re.compile(r"base_list|base_class|superclass|super_interfaces|extends|heritage|inheritance|delegation")),
    ("macro", re.compile(r"preproc|macro|token_tree")),
    ("type", re.compile(r"type|generic")),
    ("passed on", re.compile(r"argument")),
)
# A string or comment longer than this in a file with errors is taken for unread code.
_RUNAWAY_LINES = 40


@dataclass(frozen=True)
class Use:
    """One place: its *line* as read_file counts, the *kind*, one *word* for another use,
    *where* it stands (the definitions around it), the *line_text* and what is written
    right *before* the name there (``cart`` in ``cart->total()``)."""
    line: int
    kind: str
    word: str
    where: str
    line_text: str
    before: str


def pattern(name: str, ending: str = "") -> re.Pattern[bytes]:
    """The whole word *name* in UTF-8 text; ``save!`` and ``empty?`` end where they are
    written. ``$`` is a letter of a name in JavaScript and TypeScript (*ending*)."""
    letter = rb"[\w\x80-\xff" + (b"$" if ending in _DOLLAR else b"") + b"]"
    end = b"(?!" + letter + b")" if name[-1].isalnum() or name[-1] == "_" else b""
    return re.compile(b"(?<!" + letter + b")" + re.escape(name.encode("utf-8")) + end)


def last_name(node: Any) -> Any:
    """The node of the last name in a declared name or a called expression *node*
    (``b`` of ``a->b<int>``); None when there is none."""
    while node is not None:
        kind = node.type
        if (not node.is_named or kind in ("operator_cast", "destructor_name", "operator_name")
                or (_LEAF.search(kind) and not any(c.type.endswith("identifier") for c in node.named_children))):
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
    if tree is None:
        return None, set()
    root = tree.root_node
    return root, unread_lines(root, late) if root.has_error else set()


def _word(node: Any) -> str:
    """What another use at *node* is called."""
    around = []
    while node is not None and len(around) < 4:
        around.append(node.type)
        node = node.parent
    return next((word for word, rx in _WORDS for kind in around[:3] if rx.search(kind)), "read")


def _place(root: Any, start: int, end: int, rows: set[int]) -> tuple[str, str]:
    """Kind and word of the name at *start* that is neither declared nor called there."""
    node = root.descendant_for_byte_range(start, end)
    if node is None:
        return UNREAD, ""
    kinds = [n.type for n in (node, node.parent) if n is not None]
    long = root.has_error and node.end_point.row - node.start_point.row > _RUNAWAY_LINES
    if any(_COMMENT.search(kind) for kind in kinds):
        return (UNREAD if long else COMMENT), ""
    if any(_STRING.search(kind) for kind in kinds):
        return (UNREAD if long else TEXT), ""
    if node.type == "preproc_else" or node.is_error or node.start_point.row in rows:
        return UNREAD, ""
    return OTHER, _word(node)


def _places(key: str, data: bytes, hits: list[tuple[int, int]], late: Callable[[], bool],
            seconds: float) -> Optional[list[tuple[str, str, str]]]:
    """Kind, word and the definitions around it for each of *hits* (start and end in
    *data*, in order), or None when the grammar *key* cannot be loaded."""
    root, rows = _parsed(key, data, late, seconds)
    if root is not None and key == "c" and rows:
        other, fewer = _parsed("cpp", data, late, seconds)
        if other is not None and len(fewer) < len(rows):
            key, root, rows = "cpp", other, fewer
    if root is None:
        return None
    starts = [start for start, _end in hits]
    kinds: dict[int, str] = {}
    around: list[tuple[int, int, str]] = []

    def mark(node: Any, kind: str) -> None:
        if bisect_left(starts, node.start_byte) < bisect_right(starts, node.end_byte):
            name = last_name(node)
            if name is not None:
                at = bisect_left(starts, name.start_byte)
                if at < len(hits) and hits[at][1] <= name.end_byte:
                    kinds[starts[at]] = kind

    for node, _call in _named(key, "calls", root, late):
        mark(node, CALLED)
    for which in ("values", "definitions"):
        for node, declaration in _named(key, which, root, late):
            mark(node, DECLARED)
            if which == "definitions":
                around.append((declaration.start_byte, declaration.end_byte,
                               data[node.start_byte:min(node.end_byte, node.start_byte + 60)].decode("utf-8", "replace")))
    around.sort(key=lambda d: (d[0], -d[1]))
    found, inside, at = [], [], 0
    for start, end in hits:
        if late():
            raise TimeoutError("the search took too long")
        while at < len(around) and around[at][0] <= start:
            inside = [d for d in inside if d[1] > around[at][0]] + [around[at]]
            at += 1
        inside = [d for d in inside if d[1] > start]
        kind, word = (kinds[start], "") if start in kinds else _place(root, start, end, rows)
        names = [d[2].split("(")[0].strip() for d in inside if not (kind == DECLARED and d is inside[-1])]
        found.append((kind, word, ".".join(n for n in names[-2:] if n)))
    return found


_BEFORE = re.compile(r"([\w$]+)\s*(?:\(\s*\))?\s*(?:\?\.|!\.|\.|->|::|\\)\s*$")


def find(data: bytes, ending: str, name: str, late: Callable[[], bool], seconds: float) -> tuple[list[Use], bool]:
    """The places where the file text *data* (its name ends in *ending*) has the word
    *name*, and whether it was read as code; without that all are ``TEXT``. Raises
    TimeoutError when *late* or after *seconds*."""
    end = time.monotonic() + seconds

    def over() -> bool:
        return time.monotonic() > end or late()

    text = data.decode("utf-8", "replace").removeprefix("\ufeff")
    data = text.encode("utf-8")
    hits = [(m.start(), m.end()) for m in pattern(name, ending).finditer(data)]
    if not hits:
        return [], True
    key = _GRAMMARS.get(ending, ("",))[0]
    places = _places(key, data, hits, over, seconds) if key else None
    lines = text.splitlines(keepends=True)
    ends, total = [], 0
    for line in lines:
        total += len(line.encode("utf-8"))
        ends.append(total)
    uses = []
    for i, (start, _end) in enumerate(hits):
        if over():
            raise TimeoutError("the search took too long")
        at = bisect_right(ends, start)
        begin = ends[at - 1] if at else 0
        prefix = data[max(begin, start - 120):start].decode("utf-8", "replace")
        before = _BEFORE.search(prefix)
        kind, word, where = places[i] if places else (TEXT, "", "")
        uses.append(Use(at + 1, kind, word, where, _around(lines[at], start - begin), before.group(1) if before else ""))
    return uses, places is not None


# Characters shown of one line.
_LINE_CHARS = 160


def _around(line: str, at: int) -> str:
    """*line* without its margins, of a long one the part around byte *at*."""
    if len(line) <= _LINE_CHARS:
        return line.strip()
    middle = len(line.encode("utf-8")[:at].decode("utf-8", "ignore"))
    begin = max(0, min(middle - 50, len(line) - _LINE_CHARS))
    part = line[begin:begin + _LINE_CHARS].strip()
    return ("... " if begin else "") + part + (" ..." if begin + _LINE_CHARS < len(line) else "")
