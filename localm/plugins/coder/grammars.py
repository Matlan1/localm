# SPDX-License-Identifier: AGPL-3.0-or-later
"""The tree-sitter grammars: loaded once, parsed with a time limit.

Every parse gets a parser of its own, so parses run side by side in any number of
threads. Only loading a grammar takes the lock."""

from __future__ import annotations

import importlib
import threading
import time
from typing import Any, Callable, Optional

from localm.debuglog import logger

from . import languages
from .languages.queries import QUERIES

# Seconds one parse may take.
PARSE_S = 5.0
# Bytes handed to the parser at a time; it asks for the time in between.
_PIECE = 65536

# Grammar -> its package, and the function that returns it where that is not ``language``.
_PACKAGES = {
    "bash": ("tree_sitter_bash",), "c": ("tree_sitter_c",), "cpp": ("tree_sitter_cpp",), "csharp": ("tree_sitter_c_sharp",),
    "fsharp": ("tree_sitter_fsharp",), "fsharp_signature": ("tree_sitter_fsharp", "language_signature"),
    "go": ("tree_sitter_go",), "java": ("tree_sitter_java",), "javascript": ("tree_sitter_javascript",),
    "kotlin": ("tree_sitter_kotlin",), "php": ("tree_sitter_php", "language_php"), "powershell": ("tree_sitter_powershell",),
    "python": ("tree_sitter_python",), "ruby": ("tree_sitter_ruby",), "rust": ("tree_sitter_rust",),
    "scala": ("tree_sitter_scala",), "swift": ("tree_sitter_swift",),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "typescript": ("tree_sitter_typescript", "language_typescript"),
}

_loaded: dict[str, Any] = {}
_queries: dict[tuple[str, str], Any] = {}
_loading = threading.Lock()
# The grammars that failed to load, with the reason.
_load_errors: dict[str, str] = {}


def _grammar(key: str) -> Any:
    """The grammar *key* as its package gives it. Raises ImportError when the
    package is not installed."""
    package, function = (*_PACKAGES[key], "language")[:2]
    return getattr(importlib.import_module(package), function)()


# What stops working when a grammar cannot be loaded.
_LOST = {
    "python": ("a Python edit that neither an interpreter of the project's version nor "
               "localm's own Python can parse is no longer refused when no such "
               "interpreter is installed, and the newest-grammar note is gone"),
}


def lost(key: str) -> str:
    """What stops working without the grammar *key*."""
    note = f"{key} files get no syntax note after an edit, " if key in dict(languages.grammars("syntax").values()) else ""
    return _LOST.get(key, f"{note}find_references searches {key} files as text and their outline is made by pattern")


def language(key: str) -> Any:
    """The tree-sitter ``Language`` of the grammar *key*, or None when tree-sitter
    or the grammar cannot be loaded: logged once per grammar as a warning that says
    what stops working (:func:`lost`)."""
    with _loading:
        if key not in _loaded:
            try:
                import tree_sitter
                _loaded[key] = tree_sitter.Language(_grammar(key))
            except (ImportError, OSError, ValueError, TypeError, AttributeError) as e:
                _loaded[key] = None
                _load_errors[key] = f"{type(e).__name__}: {e}"
                logger.warning("coder: the tree-sitter grammar for %s cannot be loaded "
                               "(%s): %s. Reinstall localm to restore it.", key,
                               _load_errors[key], lost(key))
        return _loaded[key]


def query(key: str, which: str) -> Any:
    """The query *which* (a field of ``Queries``) of the grammar *key*, or None when the
    grammar cannot be loaded or does not know a node of the query: logged once."""
    known = language(key)
    if known is None:
        return None
    with _loading:
        if (key, which) not in _queries:
            import tree_sitter
            try:
                _queries[key, which] = tree_sitter.Query(known, getattr(QUERIES[key], which))
            except (tree_sitter.QueryError, ValueError) as e:
                _queries[key, which] = None
                logger.warning("coder: the search for %s in %s files does not work: %s", which, key, e)
        return _queries[key, which]


def load_error(key: str) -> str:
    """Why the grammar *key* could not be loaded, "" when it was not tried or loaded."""
    return _load_errors.get(key, "")


def parse(key: str, data: bytes, seconds: Optional[float] = None,
          stop: Optional[Callable[[], bool]] = None) -> Any:
    """The tree of *data* read with the grammar *key*, or None when the grammar cannot
    be loaded (:func:`language`). Raises TimeoutError after *seconds* (default
    ``PARSE_S``) and when *stop* says so."""
    known = language(key)
    if known is None:
        return None
    import tree_sitter
    seconds = PARSE_S if seconds is None else seconds
    end = time.monotonic() + seconds

    def late(*_where: Any) -> bool:
        return time.monotonic() > end or (stop is not None and stop())

    try:
        return tree_sitter.Parser(known).parse(
            lambda at, _point: data[at:at + _PIECE], progress_callback=late)
    except SystemError as e:
        first: BaseException = e
        while isinstance(first, SystemError) and first.__cause__ is not None:
            first = first.__cause__
        raise first from None                  # Ctrl+C inside the parser comes out wrapped
    except ValueError:
        if late():
            raise TimeoutError(f"parsing was stopped, or took longer than {seconds:g} s") from None
        raise
