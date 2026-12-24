# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Project map / codebase index.

Scans the working directory at agent startup and produces a compact,
human+LLM-readable summary of the codebase.  This is injected into the
agent's context so it knows what files exist and what they contain -
without having to ``list_dir`` or ``read_file`` every turn.

The map includes:
  - A file tree (git-ignored paths skipped)
  - Per-file: path, language, line count
  - Per-source-file: top-level symbol names (functions, classes, exports)

The whole thing is kept under ~3 000 characters so it doesn't dominate
context.  A project that fits is listed file by file.  A larger one is
rendered in two tiers: a directory summary that counts every file the walk
found (up to _MAX_WALK_FILES), then per-file detail for the shallowest indexed
files that fit; only _MAX_FILE_COUNT files are read and indexed in detail.
When the agent writes/edits a file, the map is refreshed for
that file only (cheap incremental update).

Alongside the forward index (what a file defines) each file also carries a
best-effort reverse-reference index: call-shaped occurrences of any
identifier, keyed by name (see _extract_call_sites, FileSummary.refs). This
is NOT injected into the context string - it would blow the char budget on
any real codebase - but is queryable on demand via ProjectMap.find_references
(surfaced as the coder tool find_references), giving blast-radius awareness
("who else calls this") without a grep round-trip. It rides the exact same
per-file build()/refresh_file()/_rescan_if_dirty() lifecycle as the forward
index, so it goes stale and self-heals on the same cadence.

run_shell can write anything a `command` string cannot resolve to a `path`
arg ahead of time, so it cannot get the same eager per-file refresh - see
mark_dirty(). Instead it flags the whole map dirty, and the next read
(to_context_string / file_count) reconciles it against the filesystem with a
bounded stat-diff (see _rescan_if_dirty): every currently-tracked file is
stat()-ed for a moved mtime/size, and - unless build() already left files
uncounted on a repo bigger than max_files (files_capped) - every directory
that already has a tracked file is listdir()-ed once for names not yet
tracked there. No git, no subprocess, no full re-walk - and no cost at all
when nothing is dirty.
"""

from __future__ import annotations

import heapq
import json
import logging
import os
import re
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from localm.debuglog import logger


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

# Directories that are never interesting
_SKIP_DIRS: frozenset[str] = frozenset({
    ".git", ".hg", ".svn",
    "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache",
    "node_modules", ".next", ".nuxt", "dist", "build", ".dist",
    "venv", ".venv", "env", ".env",
    ".tox", ".eggs", "*.egg-info",
    "target",          # Rust / Maven
    ".idea", ".vscode",
})

# File extensions we can extract symbols from
_SYMBOL_LANGS: dict[str, str] = {
    ".py":   "python",
    ".js":   "javascript",
    ".ts":   "typescript",
    ".jsx":  "javascript",
    ".tsx":  "typescript",
    ".go":   "go",
    ".rs":   "rust",
    ".java": "java",
    ".cs":   "csharp",
    ".cpp":  "cpp",
    ".c":    "c",
    ".rb":   "ruby",
    ".php":  "php",
    ".swift":"swift",
    ".kt":   "kotlin",
    ".lua":  "lua",
    ".sh":   "shell",
    ".bash": "shell",
}

# Extensions that are source/text but we don't extract symbols from
_TEXT_EXTS: frozenset[str] = frozenset({
    ".md", ".txt", ".rst", ".toml", ".yaml", ".yml", ".json", ".xml",
    ".html", ".css", ".scss", ".sass", ".less", ".sql", ".graphql",
    ".proto", ".tf", ".hcl", ".dockerfile", ".gitignore", ".env.example",
    ".lock", ".cfg", ".ini", ".conf",
})

_MAX_MAP_CHARS  = 3_000   # cap on the whole map string
_MAX_FILE_COUNT = 300     # files indexed in detail (symbols, line counts, call sites)
_MAX_WALK_FILES = 20_000  # files the directory walk counts before it stops
_MAX_SYMBOLS    = 12      # max symbol names shown per file

# Share of _MAX_MAP_CHARS the directory tier of a two-tier map may use; the file
# tier gets whatever the directory tier leaves.
_DIR_TIER_SHARE = 0.5
# Characters kept free at the end of a two-tier map for its closing line.
_FOOTER_RESERVE = 160

# Wall-clock cap (seconds) on the startup scan. When it is hit, the map is marked
# truncated. Overridable per call and via the coder_index_timeout config key;
# pass deadline_s=None to disable.
_BUILD_DEADLINE_S = 20.0

# How old a cached map (see load_cached_and_reconcile/save_cache) may be before a
# session ignores it and does a full build() instead. On a CAPPED project,
# reconciling a cached map catches edits and deletions to already-tracked files
# exactly, but a brand-new file stays invisible until the next FULL build; this
# age cap bounds how long that lasts.
_MAX_CACHE_AGE_S = 7 * 24 * 3600

# Version of the cached map. A map saved under another version is not used.
_CACHE_VERSION = 2


def _lang_for_ext(ext: str) -> str:
    """Map a lowercased suffix to its language tag, or "text" / "unknown".

    Shared by build(), refresh_file() and _rescan_if_dirty() so the three
    per-file passes can never drift out of sync with each other.
    """
    return _SYMBOL_LANGS.get(ext) or ("text" if ext in _TEXT_EXTS else "unknown")


def _is_indexable_ext(ext: str) -> bool:
    """Whether a file with lowercased suffix *ext* is counted in the map: a known
    language or text type, or no suffix at all, or a lock file."""
    return _lang_for_ext(ext) != "unknown" or ext in ("", ".lock")


def _breadth_order(items, path_of) -> list:
    """*items* ordered shallowest first; within one depth, round-robin across
    directories (every directory's first file before any directory's second), ties
    by path. *path_of* maps an item to its path relative to the project root.

    Spreads a limited number of detail slots over the whole tree instead of
    spending them all on the alphabetically first directories."""
    by_path = sorted(items, key=lambda it: (len(path_of(it).parts), path_of(it)))
    taken: dict[Path, int] = {}
    ranked: list[tuple[int, int, int]] = []
    for idx, it in enumerate(by_path):
        rel = path_of(it)
        rank = taken.get(rel.parent, 0)
        taken[rel.parent] = rank + 1
        ranked.append((len(rel.parts), rank, idx))
    ranked.sort()
    return [by_path[idx] for _depth, _rank, idx in ranked]


def _dir_key(rel_parent: Path) -> str:
    """The key a file's parent directory is filed under: a POSIX path relative to
    the project root, "" for the root itself."""
    key = rel_parent.as_posix()
    return "" if key == "." else key


# ---------------------------------------------------------------------------
#  Symbol extractors (regex-based, best-effort)
# ---------------------------------------------------------------------------

def _extract_symbols_python(text: str) -> list[str]:
    """Top-level def and class names in Python source."""
    return re.findall(r"^(?:def|class|async def)\s+(\w+)", text, re.MULTILINE)


def _extract_symbols_js(text: str) -> list[str]:
    """Top-level function / class / exported const names."""
    patterns = [
        r"^(?:export\s+)?(?:async\s+)?function\s+(\w+)",
        r"^(?:export\s+)?class\s+(\w+)",
        r"^export\s+(?:const|let|var)\s+(\w+)",
        r"^(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?\(",
    ]
    syms: list[str] = []
    for p in patterns:
        syms.extend(re.findall(p, text, re.MULTILINE))
    return syms


def _extract_symbols_go(text: str) -> list[str]:
    return re.findall(r"^func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)", text, re.MULTILINE)


# A Rust function up to its name, within one line (blanks and tabs, never \s).
_RUST_FN = (r"(?:pub(?:\([^)\n]*\))?[ \t]+)?"
            r"(?:(?:const|async|unsafe|extern(?:[ \t]+\"[^\"\n]*\")?)[ \t]+)*fn[ \t]+")


def _extract_symbols_rust(text: str) -> list[str]:
    return re.findall(rf"^{_RUST_FN}(\w+)", text, re.MULTILINE)


def _extract_symbols_java_cs(text: str) -> list[str]:
    return re.findall(
        r"(?:public|private|protected|static|void|int|String|bool)\s+(\w+)\s*\(", text
    )


def _extract_symbols_generic(text: str) -> list[str]:
    """Fallback: grab anything that looks like a top-level identifier."""
    return re.findall(r"^(?:def|fn|func|function|class|sub|proc)\s+(\w+)", text, re.MULTILINE)


def _extract_symbols(text: str, lang: str) -> list[str]:
    extractors = {
        "python":     _extract_symbols_python,
        "javascript": _extract_symbols_js,
        "typescript": _extract_symbols_js,
        "go":         _extract_symbols_go,
        "rust":       _extract_symbols_rust,
        "java":       _extract_symbols_java_cs,
        "csharp":     _extract_symbols_java_cs,
    }
    fn = extractors.get(lang, _extract_symbols_generic)
    syms = fn(text)
    # deduplicate + filter empty strings
    seen: set[str] = set()
    result: list[str] = []
    for s in syms:
        if s and s not in seen:
            seen.add(s)
            result.append(s)
    return result[:_MAX_SYMBOLS]


# ---------------------------------------------------------------------------
#  Reverse-reference (call-site) extractor - regex-based, best-effort
# ---------------------------------------------------------------------------

# Definition-line patterns, used only to keep a definition's own line out of
# the call-site scan below (so `def foo():` never registers "foo" as a call
# to itself). Mirrors the language grouping _extract_symbols already uses;
# a language without its own entry falls back to _GENERIC_DEF_LINE_RE, the
# same grouping _extract_symbols_generic covers.
_DEF_LINE_PATTERNS: dict[str, re.Pattern[str]] = {
    "python":     re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+\w"),
    "javascript": re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+\w"),
    "typescript": re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class)\s+\w"),
    "go":         re.compile(r"^\s*func\s"),
    "rust":       re.compile(rf"^\s*{_RUST_FN}\w"),
    "java":       re.compile(r"^\s*(?:public|private|protected|static|final|abstract|synchronized)\s"),
    "csharp":     re.compile(r"^\s*(?:public|private|protected|internal|static|virtual|override|sealed)\s"),
}
_GENERIC_DEF_LINE_RE = re.compile(r"^\s*(?:def|fn|func|function|class|sub|proc)\s+\w")

# `identifier(` anywhere on a line. \w* and \s* range over disjoint character
# classes (word chars vs whitespace), so there is no quantifier overlap for a
# backtracking engine to explore - linear in the line's length regardless of
# content (verified against a pathological long line in test_indexer.py).
_CALL_SITE_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")

# Control-flow / declaration keywords that precede "(" in the languages above
# without being a call - filtered so the reverse index is not swamped by
# "if(", "for(", "catch(" noise. Not exhaustive (best-effort, like every other
# extractor in this module).
_CALL_SITE_KEYWORDS: frozenset[str] = frozenset({
    "if", "elif", "else", "for", "foreach", "while", "switch", "case", "catch",
    "with", "except", "return", "yield", "assert", "del", "raise", "lambda",
    "def", "class", "async", "await", "function", "fn", "func", "new", "super",
    "sizeof", "typeof", "instanceof", "throw", "try", "finally", "do", "using",
})

# Bound on how many call sites one file can contribute to the reverse index -
# same purpose as _MAX_SYMBOLS above (a pathological/generated file, e.g.
# minified JS, must not make the in-memory index grow without limit).
_MAX_REFS_PER_FILE = 500


def _extract_call_sites(text: str, lang: str) -> list[tuple[str, int]]:
    """Best-effort reverse-reference scan: every `identifier(` found outside
    its own definition line, as (name, 1-based line number).

    Runs per physical line (enumerate(), no second pass to compute line
    numbers from a byte offset) so a pathological single line costs at most
    one line's worth of matching; _CALL_SITE_RE itself has no nested
    quantifiers, so it is linear in the line's length regardless of content.

    A whole definition line is skipped rather than just the defined name, so
    `def foo(a, b=bar()):` also drops the "bar" call on that line - a
    deliberate simplification (this is a best-effort, single-repo textual
    index, not a parser) that trades a rare same-line miss for never
    double-counting a definition as its own first call site.
    """
    if lang not in _SYMBOL_LANGS.values():
        return []
    def_re = _DEF_LINE_PATTERNS.get(lang, _GENERIC_DEF_LINE_RE)
    hits: list[tuple[str, int]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if def_re.match(line):
            continue
        for m in _CALL_SITE_RE.finditer(line):
            name = m.group(1)
            if name in _CALL_SITE_KEYWORDS:
                continue
            hits.append((name, lineno))
            if len(hits) >= _MAX_REFS_PER_FILE:
                return hits
    return hits


# ---------------------------------------------------------------------------
#  FileSummary
# ---------------------------------------------------------------------------

@dataclass
class FileSummary:
    path:    Path          # relative to project root
    lang:    str           # "python", "markdown", "unknown", …
    lines:   int           # -1: the file could not be read
    symbols: list[str] = field(default_factory=list)
    # mtime/size captured from the same stat() call build()/refresh_file() already
    # make: the staleness baseline _rescan_if_dirty() compares against after a
    # run_shell command. Defaulted, so callers that predate the field still work.
    mtime:   float = 0.0
    size:    int = 0
    # Best-effort call sites found in this file: (identifier, 1-based line).
    # See _extract_call_sites(). Rides along with the rest of this file's data
    # through build()/refresh_file()/_rescan_if_dirty(), so the reverse index
    # (ProjectMap.find_references) is replaced wholesale whenever this file is,
    # with no separate incremental bookkeeping to keep in sync. Defaulted, so
    # callers/cache entries that predate the field still work.
    refs:    list[tuple[str, int]] = field(default_factory=list)

    def one_line(self) -> str:
        """Compact one-liner for the map."""
        lang_tag = f"[{self.lang}]" if self.lang not in ("unknown", "text") else ""
        sym_str  = ""
        if self.symbols:
            syms = ", ".join(self.symbols[:8])
            if len(self.symbols) > 8:
                syms += f", +{len(self.symbols) - 8}"
            sym_str = f"  - {syms}"
        lines_str = " (not read)" if self.lines < 0 else f" ({self.lines}L)" if self.lines else ""
        return f"  {self.path}{lines_str} {lang_tag}{sym_str}"


# ---------------------------------------------------------------------------
#  .gitignore parser (minimal)
# ---------------------------------------------------------------------------

def _load_gitignore_patterns(root: Path, level: int = logging.DEBUG) -> list[str]:
    """The patterns of the root's .gitignore. One that cannot be read counts as
    empty, with a line in the log at *level*."""
    gi = root / ".gitignore"
    try:
        if not gi.is_file():
            return []
        text = gi.read_text(encoding="utf-8", errors="ignore")
    except OSError as e:
        logger.log(level, "coder: .gitignore could not be read (%s); the project map "
                   "may list files it names", type(e).__name__)
        return []
    patterns: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            patterns.append(line.rstrip("/"))
    return patterns


def _is_ignored(rel: Path, patterns: list[str]) -> bool:
    """Very simple gitignore check - handles exact names and * globs."""
    name = rel.name
    parts = rel.parts
    for pat in patterns:
        # exact name match anywhere in the path
        if pat == name or pat in parts:
            return True
        # simple wildcard suffix: *.pyc
        if pat.startswith("*"):
            if name.endswith(pat[1:]):
                return True
    return False


def _inside(path: Path, root_resolved: Path) -> bool:
    """Whether *path* resolves to a location inside *root_resolved*. False for a
    link that points to itself.

    ``os.walk`` skips a directory SYMLINK but descends a Windows JUNCTION,
    which is not ``islink``. See
    test_project_map_does_not_index_through_a_directory_link.
    """
    try:
        return path.resolve().is_relative_to(root_resolved)
    except (OSError, RuntimeError):
        return False


def _summarize(abs_path: Path, rel: Path, root_resolved: Path) -> Optional[FileSummary]:
    """Read and index one file; never raises. None for a path that is gone, is no
    regular file, or lies outside the root. A file that cannot be read or indexed
    is listed by name only, with a line in the log."""
    lang = _lang_for_ext(abs_path.suffix.lower())
    unread = FileSummary(path=rel, lang=lang, lines=-1)
    try:
        if not _inside(abs_path, root_resolved):
            return None
        st = abs_path.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
        unread.mtime, unread.size = st.st_mtime, st.st_size
        text = abs_path.read_text(encoding="utf-8", errors="ignore")
        known = lang in _SYMBOL_LANGS.values()
        summary = FileSummary(
            path=rel, lang=lang,
            lines=text.count("\n") + (1 if text and not text.endswith("\n") else 0),
            symbols=_extract_symbols(text, lang) if known else [],
            mtime=st.st_mtime, size=st.st_size,
            refs=_extract_call_sites(text, lang) if known else [])
        summary.one_line()   # raises here when the file's line cannot be written
        return summary
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as e:
        unread.mtime = 0.0   # the next _rescan_if_dirty() tries it again
        logger.debug("coder: project map: %a could not be read (%s)",
                     str(rel), type(e).__name__)
    except Exception as e:                                     # noqa: BLE001
        logger.warning("coder: project map: %a could not be indexed (%s: %s)",
                       str(rel), type(e).__name__, e)
    return unread


# ---------------------------------------------------------------------------
#  ProjectMap
# ---------------------------------------------------------------------------

@dataclass
class ProjectMap:
    root:   Path
    files:  list[FileSummary] = field(default_factory=list)
    truncated: bool = False   # True if we hit _MAX_FILE_COUNT or _MAX_MAP_CHARS
    # True ONLY when build() itself left matching files on disk uncounted (the
    # candidate cap, max_files, or the deadline cut the WALK short). Narrower than
    # `truncated`, which to_context_string() also sets for a too-long rendered
    # STRING even when every file WAS indexed. _rescan_if_dirty() needs the narrow
    # signal, because a listdir sweep cannot tell a never-a-candidate file apart
    # from one run_shell just created.
    files_capped: bool = False
    # True when the directory walk itself stopped early (the wall-clock deadline or
    # _MAX_WALK_FILES), so even the per-directory counts are a lower bound.
    walk_capped: bool = False
    # Files the walk counted but build() did not index in detail because
    # max_files was reached, as POSIX paths relative to the root. They appear in
    # the directory tier of to_context_string() and nowhere else; refresh_file()
    # removes a path from here when it indexes that file.
    unindexed_paths: set[str] = field(default_factory=set)
    # Set by mark_dirty() after a tool that can write files with no resolvable
    # `path` arg (run_shell). Consumed by _rescan_if_dirty(), which every read
    # (to_context_string / file_count) calls first, so N shell calls before the
    # next read cost one rescan, not N.
    dirty: bool = False
    # Set by build() when *cache_path* was given AND a usable cache was reconciled
    # instead of a full walk. Never serialised by to_cache_dict(): like `dirty` it
    # describes how THIS instance was obtained, not a property of the project.
    # persistence.py reads it to log whether the map came from cache.
    from_cache: bool = False

    # ------------------------------------------------------------------
    #  Build
    # ------------------------------------------------------------------

    @classmethod
    def build(cls, root: Path, max_files: int = _MAX_FILE_COUNT, *,
              deadline_s: float | None = _BUILD_DEADLINE_S,
              on_progress=None,
              cache_path: Path | None = None) -> ProjectMap:
        """Scan *root*: index up to *max_files* files in detail and count the rest.

        Walks with ``os.walk`` and PRUNES uninteresting directories in place
        (hidden, ``_SKIP_DIRS``, gitignored) so it never descends into
        ``node_modules`` / ``.git`` or a huge root like ``C:\\``. Up to
        ``_MAX_WALK_FILES`` candidates are collected by name alone (no read), and
        the first *max_files* of them in ``_breadth_order`` (shallowest first,
        round-robin across directories) are read and indexed in detail; every
        other candidate is only recorded (``unindexed_paths``). A wall-clock *deadline_s* (None to disable) caps even a
        pathological walk; *on_progress*, if given, is called with the running
        candidate count. Indexing fewer files than were found sets ``truncated``
        and ``files_capped``; a walk cut short also sets ``walk_capped``.

        When *cache_path* is given, this is ALSO the entry point for the
        cross-session cache: a usable cache is reconciled and returned directly,
        skipping the walk below entirely, and either way (cache hit or full
        walk) the result is saved back to *cache_path* before returning, ready
        for the next call to reconcile from. build() therefore stays the ONE
        call production code makes into ProjectMap.
        """
        gi_patterns = _load_gitignore_patterns(root, logging.WARNING)
        if cache_path is not None:
            cached = cls.load_cached_and_reconcile(root, cache_path)
            if cached is not None:
                cached.from_cache = True
                cached.save_cache(cache_path)
                return cached

        pm = cls(root=root)
        start = time.monotonic()
        # Collect a bounded set of candidate files, then sort only those. Headroom
        # over max_files because some candidates are dropped below (gone, no file).
        candidate_cap = max(_MAX_WALK_FILES, max_files * 4, max_files + 50)
        candidates: list[Path] = []
        hit_cap = False
        root_resolved = root.resolve()

        def _unopened(e: OSError) -> None:
            logger.debug("coder: project map: folder %a could not be opened (%s)",
                         e.filename, type(e).__name__)

        for dirpath, dirnames, filenames in os.walk(root, onerror=_unopened):
            if deadline_s is not None and (time.monotonic() - start) > deadline_s:
                pm.truncated = pm.files_capped = pm.walk_capped = True
                break
            # Prune in place so os.walk never DESCENDS into these dirs. Sorted for
            # a deterministic traversal, so the candidate subset is stable.
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".")
                and d not in _SKIP_DIRS
                and not _is_ignored((Path(dirpath) / d).relative_to(root), gi_patterns)
                and _inside(Path(dirpath) / d, root_resolved)
            )
            for name in sorted(filenames):
                if name.startswith("."):           # skip hidden files
                    continue
                abs_path = Path(dirpath) / name
                try:
                    rel = abs_path.relative_to(root)
                except ValueError:
                    continue
                if _is_ignored(rel, gi_patterns):
                    continue
                if not _is_indexable_ext(abs_path.suffix.lower()):
                    continue                       # binary: counted nowhere
                candidates.append(abs_path)
                if len(candidates) >= candidate_cap:
                    pm.truncated = pm.files_capped = pm.walk_capped = True
                    hit_cap = True
                    break
            if on_progress is not None:
                try:
                    on_progress(len(candidates))
                except Exception:
                    pass
            if hit_cap:
                break

        count = 0
        ordered = _breadth_order(candidates, lambda p: p.relative_to(root))
        for pos, abs_path in enumerate(ordered):
            if count >= max_files:
                if pm._tally_unindexed(ordered[pos:]):
                    pm.truncated = pm.files_capped = True
                break
            try:
                rel = abs_path.relative_to(root)
            except ValueError:
                continue
            summary = _summarize(abs_path, rel, root_resolved)
            if summary is None:
                continue
            pm.files.append(summary)
            count += 1

        pm.files.sort(key=lambda f: f.path)
        if cache_path is not None:
            pm.save_cache(cache_path)
        return pm

    def _tally_unindexed(self, abs_paths) -> int:
        """Record the files at *abs_paths* in ``unindexed_paths`` without reading
        them, and return how many were recorded. A symbolic link (including a
        dangling one or one leaving the root) is not recorded: the files build()
        indexes in detail are checked for that, and the count must not include
        what detail indexing would have dropped."""
        added = 0
        for abs_path in abs_paths:
            if os.path.islink(abs_path):
                continue
            self.unindexed_paths.add(abs_path.relative_to(self.root).as_posix())
            added += 1
        return added

    # ------------------------------------------------------------------
    #  Cross-session cache: persist the built map, reconcile it against the
    #  filesystem on load instead of re-walking the whole tree from scratch.
    # ------------------------------------------------------------------

    def to_cache_dict(self) -> dict:
        """Serialisable snapshot for save_cache(). ``root`` is recorded (and
        checked on load) as a cheap belt-and-suspenders guard against a
        project-digest collision handing this map to the wrong project - see
        checkpoint.py's _project_digest, whose 16-hex-char sha256 truncation
        makes an actual collision astronomically unlikely, but the check
        costs one string compare either way."""
        return {
            "version": _CACHE_VERSION,
            "root": str(self.root),
            "cached_at": time.time(),
            "truncated": self.truncated,
            "files_capped": self.files_capped,
            "walk_capped": self.walk_capped,
            "unindexed": sorted(self.unindexed_paths),
            "files": [
                {"path": str(f.path), "lang": f.lang, "lines": f.lines,
                 "symbols": f.symbols, "size": f.size,
                 # 0: the next session tries a file that could not be read again.
                 "mtime": f.mtime if f.lines >= 0 else 0.0,
                 # json.dumps renders each (name, lineno) tuple as a 2-element
                 # array; _from_cache_dict() below reverses that on load.
                 "refs": f.refs}
                for f in self.files
            ],
        }

    @classmethod
    def _from_cache_dict(cls, root: Path, data: dict) -> Optional[ProjectMap]:
        """Reconstruct a ProjectMap from to_cache_dict()'s shape, or None for
        anything that does not look right - a corrupt/foreign/future-version
        cache file must fall back to a full build(), never raise and never be
        silently trusted."""
        if not isinstance(data, dict) or data.get("version") != _CACHE_VERSION:
            return None
        if data.get("root") != str(root):
            return None
        try:
            files = [
                FileSummary(path=Path(f["path"]), lang=f["lang"], lines=f["lines"],
                            symbols=list(f.get("symbols") or []),
                            mtime=f["mtime"], size=f["size"],
                            # A cache written before this field existed has no
                            # "refs" key; that reindexes as empty rather than
                            # rejecting the whole (otherwise-usable) cache.
                            refs=[(name, lineno) for name, lineno in (f.get("refs") or [])])
                for f in data["files"]
            ]
            for f in files:
                f.one_line()
        except (KeyError, TypeError, ValueError):
            return None
        files_capped = bool(data.get("files_capped", False))
        unindexed = data.get("unindexed")
        if unindexed is None:
            # A capped map written before the directory tier existed does not
            # record the files it left out: rebuild rather than present it as whole.
            if files_capped:
                return None
            unindexed = []
        if not isinstance(unindexed, list) or not all(isinstance(p, str) for p in unindexed):
            return None
        return cls(root=root, files=files,
                   truncated=bool(data.get("truncated", False)),
                   files_capped=files_capped,
                   walk_capped=bool(data.get("walk_capped", False)),
                   unindexed_paths=set(unindexed))

    @classmethod
    def load_cached_and_reconcile(cls, root: Path, cache_path: Path,
                                  max_age_s: float = _MAX_CACHE_AGE_S,
                                  ) -> Optional[ProjectMap]:
        """Load a map cached by save_cache() and bring it up to date against
        the CURRENT filesystem via the existing _rescan_if_dirty() machinery -
        NOT a raw cache hit. Returns None (never raises) when there is no
        usable cache to reconcile: absent, unreadable, wrong shape/version,
        for a different root, or older than *max_age_s* (see that constant's
        docstring for why a capped project needs this backstop). The caller's
        job on None is the same as if caching did not exist: call build()."""
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return None
        cached_at = raw.get("cached_at") if isinstance(raw, dict) else None
        if not isinstance(cached_at, (int, float)):
            return None
        if (time.time() - cached_at) > max_age_s:
            return None
        pm = cls._from_cache_dict(root, raw)
        if pm is None:
            return None
        # Force exactly one reconciliation pass regardless of the loaded dirty
        # value: a cache is a snapshot from an earlier point in time, so it is
        # always treated as dirty on load.
        pm.dirty = True
        pm._rescan_if_dirty()
        return pm

    def save_cache(self, cache_path: Path) -> None:
        """Best-effort persist for the NEXT session's load_cached_and_reconcile()
        call. Never raises: a caching failure must not break indexing for the
        session that hit it. Written atomically (tmp file + os.replace), so a
        crash or a second concurrent coder session in the same project can never
        leave a torn/corrupt file for the next reader - the project-map cache is
        shared across every session in a project, unlike per-session
        checkpoints."""
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps(self.to_cache_dict()),
                encoding="utf-8")
            os.replace(tmp_path, cache_path)
        except OSError:
            pass

    # ------------------------------------------------------------------
    #  Incremental update for a single file
    # ------------------------------------------------------------------

    def refresh_file(self, abs_path: Path) -> None:
        """Re-index one file after a write or edit (or, via _rescan_if_dirty,
        a run_shell command). Also the removal path: a path that no longer
        exists is dropped from the map and nothing is re-added; a path not
        previously tracked is simply added (the filter below is a no-op)."""
        try:
            rel  = abs_path.relative_to(self.root)
        except ValueError:
            return

        self.files = [f for f in self.files if f.path != rel]
        self.unindexed_paths.discard(rel.as_posix())

        summary = _summarize(abs_path, rel, self.root.resolve())
        if summary is None:
            return
        self.files.append(summary)
        self.files.sort(key=lambda f: f.path)

    # ------------------------------------------------------------------
    #  Deferred refresh after a run_shell command
    # ------------------------------------------------------------------

    def mark_dirty(self) -> None:
        """Flag that files may have changed outside the write/edit tools.

        run_shell can write anything - unlike write_file/edit_file it has no
        `path`-shaped arg a caller can resolve ahead of time - so instead of a
        per-file refresh_file() call, the whole map is marked dirty. Cheap: one
        bool, no stat, no subprocess. The actual reconciliation is deferred to
        the next read (see _rescan_if_dirty), so however many run_shell calls
        happen before that next read, they cost one rescan, not one each.
        """
        self.dirty = True

    def _rescan_if_dirty(self) -> None:
        """Reconcile the map against the filesystem if mark_dirty() was called
        since the last read. Two bounded passes, no subprocess and no full
        re-walk of the tree:

          1. Stat every currently-tracked file. refresh_file() whatever is
             gone (deleted) or whose mtime/size moved (edited) - a changed
             stat is treated as "moved" without re-reading the content first,
             since reading it IS the refresh. Always runs, regardless of
             files_capped: a tracked file's own stat is meaningful either way.
          1b. Drop every ``unindexed_paths`` entry whose file is gone, so a
             deleted file past the detail limit stops being counted.
          2. listdir() every directory that has at least one tracked file, for
             names not already tracked there (created) - exact, unlike a
             coarser dir-mtime heuristic. SKIPPED when files_capped is True:
             on a repo bigger than max_files, a known directory can hold many
             files that were never candidates at all, and listdir cannot tell
             those apart from one a shell command genuinely just created, so
             treating every one as "new" would grow the map past max_files on
             every dirty read. A file inside a brand-new directory (no
             previously-tracked file at all) is not discovered this way either,
             capped or not; only a full reindex() picks up either case.

        Runs once per dirty period regardless of how many files actually
        changed: bounded by O(tracked files [+ tracked dirs, when pass 2
        runs] + unindexed paths), never O(whole tree). A file past the detail
        limit that was renamed is dropped from the count and not re-added.
        """
        if not self.dirty:
            return
        self.dirty = False

        known_dirs: dict[Path, set[str]] = {}
        stale: list[Path] = []
        for f in self.files:
            abs_path = self.root / f.path
            known_dirs.setdefault(abs_path.parent, set()).add(f.path.name)
            try:
                st = abs_path.stat()
            except OSError:
                stale.append(abs_path)                      # deleted
                continue
            if st.st_mtime != f.mtime or st.st_size != f.size:
                stale.append(abs_path)                       # edited

        # Gate: when build() left files uncounted, a known dir can hold many that
        # were never candidates at all, and listdir cannot tell one of those apart
        # from a file run_shell just created, so new-file discovery is skipped.
        if not self.files_capped:
            gi_patterns = _load_gitignore_patterns(self.root)
            for abs_dir, known_names in known_dirs.items():
                try:
                    entries = os.listdir(abs_dir)
                except OSError:
                    continue                                 # directory itself is gone
                for name in entries:
                    if name in known_names or name.startswith("."):
                        continue
                    abs_path = abs_dir / name
                    try:
                        rel = abs_path.relative_to(self.root)
                    except ValueError:
                        continue
                    if _is_ignored(rel, gi_patterns):
                        continue
                    ext  = abs_path.suffix.lower()
                    lang = _lang_for_ext(ext)
                    if lang == "unknown" and ext not in ("", ".lock"):
                        continue                              # binary - build() skips these too
                    stale.append(abs_path)

        for abs_path in stale:
            self.refresh_file(abs_path)

        self.unindexed_paths = {
            rel for rel in self.unindexed_paths
            if os.path.lexists(self.root / rel)}

    # ------------------------------------------------------------------
    #  Render
    # ------------------------------------------------------------------

    def to_context_string(self) -> str:
        """
        Produce the block injected into the agent's system prompt.
        Capped at _MAX_MAP_CHARS to avoid dominating context. A file name that is
        not valid Unicode is shown with "?" in place of the characters at fault.
        """
        return self._render().encode("utf-8", "replace").decode("utf-8")

    def _render(self) -> str:
        self._rescan_if_dirty()
        # Home-anchored: this block lands in the same system prompt as the
        # identity line, so the raw root is never printed. Imported inside the
        # method because prompts.py imports this module for ProjectMap.
        from .prompts import _display_cwd
        shown_root = _display_cwd(self.root)
        if not self.files:
            return f"Working directory: {shown_root}\n(empty or no source files found)"

        lines: list[str] = [f"## Codebase map  ({shown_root})"]
        chars_used = len(lines[0])
        flat_fits = not self.unindexed_paths

        if flat_fits:
            for f in self.files:
                line = f.one_line()
                if chars_used + len(line) + 1 > _MAX_MAP_CHARS:
                    flat_fits = False
                    break
                lines.append(line)
                chars_used += len(line) + 1

        if flat_fits:
            if self.truncated:
                lines.append("  (index truncated - some files not shown)")
            return "\n".join(lines)

        self.truncated = True
        return self._render_two_tier(shown_root)

    # ------------------------------------------------------------------
    #  Two-tier render: a directory summary of EVERY counted file, then
    #  per-file detail for as many indexed files as the budget allows.
    # ------------------------------------------------------------------

    def _dir_rollup(self):
        """Per-directory totals over indexed and unindexed files.

        Returns ``(total, langs, children)``: for each directory key (see
        ``_dir_key``; "" is the root) the recursive file count, the recursive
        {language: count}, and the set of its immediate subdirectory keys."""
        total: dict[str, int] = {}
        langs: dict[str, dict[str, int]] = {}
        children: dict[str, set[str]] = {}

        def add(dir_key: str, by_lang: dict[str, int]) -> None:
            key = dir_key
            while True:
                tot_langs = langs.setdefault(key, {})
                for lang, n in by_lang.items():
                    tot_langs[lang] = tot_langs.get(lang, 0) + n
                    total[key] = total.get(key, 0) + n
                if key == "":
                    return
                parent = key.rpartition("/")[0]
                children.setdefault(parent, set()).add(key)
                key = parent

        own: dict[str, dict[str, int]] = {}
        for f in self.files:
            by_lang = own.setdefault(_dir_key(f.path.parent), {})
            by_lang[f.lang] = by_lang.get(f.lang, 0) + 1
        for rel_path in self.unindexed_paths:
            by_lang = own.setdefault(rel_path.rpartition("/")[0], {})
            lang = _lang_for_ext(os.path.splitext(rel_path)[1].lower())
            by_lang[lang] = by_lang.get(lang, 0) + 1
        for dir_key, by_lang in own.items():
            add(dir_key, by_lang)
        return total, langs, children

    @staticmethod
    def _dir_row(key: str, count: int, by_lang: dict[str, int], hidden: int) -> str:
        depth = key.count("/")
        name = key.rpartition("/")[2]
        top = sorted(by_lang.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        mix = ", ".join(f"{lang} {n}" for lang, n in top)
        more = f"  (+{hidden} subdirs)" if hidden else ""
        return f"{'  ' * (depth + 1)}{name}/  {count} files  [{mix}]{more}"

    def _render_two_tier(self, shown_root: str) -> str:
        total, langs, children = self._dir_rollup()
        n_files = total.get("", 0)
        n_dirs = len(total) - (1 if "" in total else 0)
        partial = (" The directory walk stopped early, so counts are a lower bound."
                   if self.walk_capped else "")
        out: list[str] = [
            f"## Codebase map  ({shown_root})",
            f"{n_files} files in {n_dirs} directories; {len(self.files)} indexed in "
            f"detail (shallowest first).{partial} Go deeper with tree(path), "
            "outline_file(path), grep, find_references.",
            "Directories (recursive file counts):",
        ]
        used = sum(len(line) + 1 for line in out)

        # Greedy: largest directories first, a directory only once its parent is
        # shown, until the directory tier's share of the budget is spent.
        dir_budget = used + int((_MAX_MAP_CHARS - used) * _DIR_TIER_SHARE)
        shown: set[str] = set()
        heap = [(-total[c], c) for c in children.get("", ())]
        heapq.heapify(heap)
        while heap:
            _neg, key = heapq.heappop(heap)
            row_len = len(self._dir_row(key, total[key], langs[key],
                                        len(children.get(key, ())))) + 16
            if used + row_len > dir_budget:
                continue
            shown.add(key)
            used += row_len
            for child in children.get(key, ()):
                heapq.heappush(heap, (-total[child], child))

        dir_lines: list[str] = []
        for key in sorted(shown, key=lambda k: k.split("/")):
            hidden = len(children.get(key, set()) - shown)
            dir_lines.append(self._dir_row(key, total[key], langs[key], hidden))
        top_hidden = len(children.get("", set()) - shown)
        if top_hidden:
            dir_lines.append(f"  (+{top_hidden} more top-level directories)")
        out.extend(dir_lines)
        used = sum(len(line) + 1 for line in out)

        out.append("Files:")
        used += len("Files:") + 1
        listed = 0
        for f in _breadth_order(self.files, lambda f: f.path):
            line = f.one_line()
            if used + len(line) + 1 > _MAX_MAP_CHARS - _FOOTER_RESERVE:
                break
            out.append(line)
            used += len(line) + 1
            listed += 1

        unlisted = len(self.files) - listed
        unindexed_n = len(self.unindexed_paths)
        parts = []
        if unlisted:
            parts.append(f"{unlisted} indexed file(s) not listed")
        if unindexed_n:
            parts.append(f"{unindexed_n} file(s) not indexed in detail")
        if parts:
            out.append(f"  … {'; '.join(parts)} - use tree / outline_file / grep")
        return "\n".join(out)

    def file_count(self) -> int:
        self._rescan_if_dirty()
        return len(self.files)

    # ------------------------------------------------------------------
    #  Reverse-reference query
    # ------------------------------------------------------------------

    def find_references(self, symbol: str) -> list[tuple[Path, int]]:
        """Call sites of *symbol* across the indexed project.

        Each hit is (relative path, 1-based line number) from a best-effort
        regex scan (_extract_call_sites) - a textual `symbol(` match outside
        its own definition line, not a real call graph: a shadowed local of
        the same name, or a call reached only through an alias or attribute
        access, is not distinguished from a genuine hit. Single-repo only.

        Reconciles first via _rescan_if_dirty(), exactly like
        to_context_string()/file_count(), so a caller never reads a stale
        answer after a run_shell write.
        """
        self._rescan_if_dirty()
        hits = [(f.path, lineno) for f in self.files for name, lineno in f.refs
                if name == symbol]
        hits.sort(key=lambda h: (str(h[0]), h[1]))
        return hits
