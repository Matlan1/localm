# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Project map / codebase index.

Scans the working directory at agent startup and produces a compact,
human+LLM-readable summary of the codebase.  This is injected into the
agent's context so it knows what files exist and what they contain -
without having to ``list_dir`` or ``read_file`` every turn.

The map includes:
  - A file tree (git-ignored paths skipped; in a git project git lists the files)
  - Per-file: path, language, line count
  - Per-source-file: top-level symbol names (functions, classes, exports)

The whole thing is kept under ~3 000 characters so it doesn't dominate
context.  A project that fits is listed file by file.  A larger one is
rendered in two tiers: a directory summary that counts every file the walk
found (up to _MAX_WALK_FILES), then per-file detail for the shallowest indexed
files that fit; only _MAX_FILE_COUNT files are read and indexed in detail.
Names of files come first, names of functions fill the room that is left. When
the agent writes/edits a file, the map is refreshed for that file only (cheap incremental update).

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
bounded look (see _rescan_if_dirty): the files are looked for as at the start,
with a short limit and a rest after a slow look, and every currently-tracked
file is stat()-ed for a moved mtime/size. No cost at all when nothing is dirty.
"""

from __future__ import annotations

import heapq
import json
import logging
import os
import re
import stat
import sys
import tempfile
import time
from bisect import bisect_left
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from localm.debuglog import logger
from localm.textguard import neutralise

from . import languages
from .languages.rust import FUNCTION as _RUST_FN


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

# Directories that are never interesting
_SKIP_DIRS: frozenset[str] = languages.folders()

# Of the folders above, those of version control: the map does not name them
_HISTORY_DIRS: frozenset[str] = frozenset({".git", ".hg", ".svn"})

# Every file extension of a programming language, with the language
_SYMBOL_LANGS: dict[str, str] = languages.of_ending()

# Those whose files are text without a look at them
_PLAIN_EXTS: frozenset[str] = frozenset(languages.endings("text"))

# Extensions that are source/text but we don't extract symbols from
_TEXT_EXTS: frozenset[str] = frozenset({
    ".md", ".txt", ".rst", ".toml", ".yaml", ".yml", ".json", ".xml",
    ".html", ".css", ".scss", ".sass", ".less", ".sql", ".graphql",
    ".proto", ".tf", ".hcl", ".dockerfile", ".gitignore", ".env.example",
    ".lock", ".cfg", ".ini", ".conf", ".bat", ".cmd", ".ps1", ".psm1", ".zsh", ".fish",
})

_MAX_MAP_CHARS  = 3_000   # cap on the whole map string
_MAX_FILE_COUNT = 300     # files indexed in detail (symbols, line counts, call sites)
_MAX_WALK_FILES = 20_000  # files the directory walk counts before it stops
_MAX_SYMBOLS    = 12      # max symbol names kept per file
_MAX_NAMES      = 8       # max symbol names shown per file

# Share of _MAX_MAP_CHARS the directory tier of a two-tier map may use; the file
# tier gets whatever the directory tier leaves.
_DIR_TIER_SHARE = 0.5
# Characters kept free at the end of a two-tier map for its closing line.
_FOOTER_RESERVE = 160

# Wall-clock cap (seconds) on the startup scan. When it is hit, the map is marked
# truncated. Overridable per call and via the coder_index_timeout config key;
# pass deadline_s=None to disable. Finding the files may use _FIND_SHARE of it,
# reading them the rest.
_BUILD_DEADLINE_S = 20.0
_FIND_SHARE = 0.75
# Seconds git may take to list the files; after that the folders are walked.
_GIT_LIST_S = 5.0
# Seconds a look for new files after a command may take: twice what the look before it
# took, within these two. One that took longer than _QUICK_S is followed by a rest of
# _REST times its length.
_LOOK_AGAIN_S = 3.0
_LOOK_AGAIN_MAX_S = 10.0
_QUICK_S = 0.5
_REST = 10

# How old a cached map (see load_cached_and_reconcile/save_cache) may be before a
# session ignores it and does a full build() instead, counted from the last full
# build. Reconciling a cached map finds no new file when the walk was cut short;
# this age cap bounds how long that lasts.
_MAX_CACHE_AGE_S = 7 * 24 * 3600

# Version of the cached map. A map saved under another version is not used.
_CACHE_VERSION = 3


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


# Characters that end a line, move the cursor or cannot be seen.
_UNSEEN_RE = re.compile(
    "[\x00-\x1f\x7f-\x9f\xad\u034f\u061c\u115f\u1160\u180b-\u180f\u200b-\u200f\u2028-\u202e\u2060-\u2069\u3164"
    "\ufe00-\ufe0f\ufeff\uffa0\U000e0000-\U000e0fff]")


def _shown(line: str) -> str:
    """*line* of the map, made from names of files: a control or unseen character
    becomes "?", a control mark of a model is written out so that it is none."""
    return neutralise(_UNSEEN_RE.sub("?", line))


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
    lang.name: re.compile(lang.definition_line) for lang in languages.ALL if lang.definition_line}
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

    def one_line(self, names: int = _MAX_NAMES) -> str:
        """Compact one-liner for the map, with up to *names* symbol names."""
        lang_tag = f"[{self.lang}]" if self.lang not in ("unknown", "text") else ""
        sym_str  = ""
        if self.symbols and names:
            syms = ", ".join(self.symbols[:names])
            if len(self.symbols) > names:
                syms += f", +{len(self.symbols) - names}"
            sym_str = f"  - {syms}"
        lines_str = " (not read)" if self.lines < 0 else f" ({self.lines}L)" if self.lines else ""
        return _shown(f"  {self.path.as_posix()}{lines_str} {lang_tag}{sym_str}")


# ---------------------------------------------------------------------------
#  .gitignore parser (minimal)
# ---------------------------------------------------------------------------

def _load_gitignore_patterns(root: Path, level: int = logging.DEBUG) -> list[str]:
    """The patterns of the root's .gitignore. One that cannot be read counts as
    empty, with a line in the log at *level*."""
    try:
        text = _text_of(os.path.join(root, ".gitignore"), str(root))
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


def _is_ignored(name: str, patterns: list[str]) -> bool:
    """Very simple gitignore check of one file or folder name - handles exact names
    and * at the start (``*.pyc``)."""
    return any(pat == name or (pat.startswith("*") and name.endswith(pat[1:])) for pat in patterns)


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
    """Read and index one file; never raises. None for a path that is gone, is a link, no
    regular file or a binary one, or lies outside the root. A file that cannot be read or indexed
    is listed by name only, with a line in the log."""
    lang = _lang_for_ext(abs_path.suffix.lower())
    unread = FileSummary(path=rel, lang=lang, lines=-1)
    try:
        if os.path.islink(abs_path) or not _inside(abs_path, root_resolved):
            return None
        st = abs_path.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
        unread.mtime, unread.size = st.st_mtime, st.st_size
        ending = abs_path.suffix.lower()
        if ending in _SYMBOL_LANGS and ending not in _PLAIN_EXTS:      # .mts is a film as well
            with abs_path.open("rb") as fh:
                head = fh.read(8192)
            if b"\0" in head and head[:2] not in (b"\xff\xfe", b"\xfe\xff"):
                return None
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
#  Finding the files
# ---------------------------------------------------------------------------

_ENDING_RE = re.compile(r"\.[a-z0-9_+-]{1,12}")


@dataclass
class _Found:
    """The files of a project the map knows, by name alone (nothing is read)."""
    root:     Path
    cap:      int                      # stop after this many files
    late:     Callable[[], bool]       # whether the time is up
    files:    list[str] = field(default_factory=list)        # below the root, with "/"
    others:   dict[str, int] = field(default_factory=dict)   # ending ("" for an odd one) -> files not known
    left_out: set[str] = field(default_factory=set)          # names of folders not entered
    capped:   bool = False             # stopped early
    by_git:   bool = False             # git listed the files
    unopened: list[str] = field(default_factory=list)        # folders that could not be opened

    def add(self, name: str) -> bool:
        """Take the file *name* in when the map knows its kind; False once the cap is reached."""
        ending = os.path.splitext(name)[1].lower()
        if _is_indexable_ext(ending):
            self.files.append(name)
            if len(self.files) >= self.cap:
                self.capped = True
                return False
        else:
            kind = ending if _ENDING_RE.fullmatch(ending) else ""
            self.others[kind] = self.others.get(kind, 0) + 1
        return True


def _enters(name: str) -> bool:
    """Whether the map looks into a folder of this *name*."""
    return not name.startswith(".") and name not in _SKIP_DIRS


def _walk(found: _Found, git: Optional[_Git], level: int = logging.DEBUG, on_progress=None) -> None:
    """Add the files of the project by walking its folders, the shallowest first. Hidden
    folders, those of ``_SKIP_DIRS`` and those that are ignored are not entered. Links and
    junctions are not followed, only counted in ``others``. *git* says what is ignored; without it, and in a project
    inside this one, the ``.gitignore`` there and that of the root do. *level* is that
    of the line in the log when that ``.gitignore`` cannot be read. Raises OSError when
    git gives no answer."""
    def take(seen: list[tuple[str, bool, Optional[list[str]]]]) -> list[tuple[str, Optional[list[str]]]]:
        """Add the files of *seen* (name, is a folder, patterns); return its folders to look into."""
        ignored = git.ignored([name for name, _folder, patterns in seen if patterns is None]) if git else set()
        inside = []
        for name, is_folder, patterns in seen:
            if patterns and found.late():
                found.capped = True
                continue
            last = name.rpartition("/")[2]
            if name in ignored or (patterns and _is_ignored(last, patterns)):
                if is_folder and patterns:
                    found.left_out.add(last)
            elif is_folder:
                inside.append((name, patterns))
            elif not found.add(name):
                break
        return inside

    folders = [("", None if git else _load_gitignore_patterns(found.root, level))]
    while folders and not found.capped:
        seen: list[tuple[str, bool, Optional[list[str]]]] = []
        below: list[tuple[str, Optional[list[str]]]] = []
        for folder, patterns in folders:
            if found.late():
                found.capped = True                    # what this level gave so far is taken in
            if found.capped:
                break
            try:
                with os.scandir(found.root / folder) as listing:
                    entries = sorted(listing, key=lambda entry: entry.name)
            except OSError as e:
                logger.debug("coder: project map: folder %a could not be opened (%s)",
                             folder, type(e).__name__)
                found.unopened.append(folder)
                continue
            if git and folder and any(entry.name == ".git" for entry in entries):
                patterns = _load_gitignore_patterns(found.root / folder) + _load_gitignore_patterns(found.root)
            for entry in entries:
                if entry.is_symlink() or entry.is_junction():
                    if git and entry.name == ".gitignore":
                        raise OSError("a .gitignore is a link")
                    if _enters(entry.name):
                        found.others["links"] = found.others.get("links", 0) + 1
                    continue
                is_folder = entry.is_dir(follow_symlinks=False)
                if is_folder and not _enters(entry.name):
                    found.left_out.update({entry.name} - _HISTORY_DIRS)
                elif is_folder or not entry.name.startswith("."):
                    seen.append((f"{folder}/{entry.name}" if folder else entry.name, is_folder, patterns))
            if not git:
                below += take(seen)
                seen = []
        folders = below + take(seen)
        if on_progress is not None:
            try:
                on_progress(len(found.files))
            except Exception:
                pass


def _real_local(path: str, root: str) -> Optional[str]:
    """*path* with every link on the way replaced by its target, each read before
    anything follows it. None when one leads in a circle, to a network path or to a
    mapped network drive, other than the one the project at *root* is on."""
    from .data_guard import _MAX_LINK_HOPS, _first_link_target, _is_network_path
    own = os.path.splitdrive(os.path.abspath(root))[0].lower() or None      # None: a system without drives
    for _hop in range(_MAX_LINK_HOPS):
        path = os.path.abspath(path)
        if _is_network_path(path) and os.path.splitdrive(path)[0].lower() != own:
            return None
        target = _first_link_target(path)
        if target is None:
            return path
        path = target
    return None


def _text_of(path: str, root: str) -> str:
    """The text of the file *path* of the project at *root*, "" when there is none. Raises
    OSError when it is larger than the coder reads such a file or not on this machine
    (:func:`_real_local`)."""
    from .tools.base import _GIT_POINTER_MAX_BYTES     # tools import this module
    real = _real_local(path, root)
    if real is None:
        raise OSError("a link or a path leads to the network")
    if not os.path.isfile(real):
        return ""
    with open(real, "rb") as fh:
        data = fh.read(_GIT_POINTER_MAX_BYTES + 1)
    if len(data) > _GIT_POINTER_MAX_BYTES:
        raise OSError(f"{os.path.basename(path)} is too large")
    return data.decode("utf-8", "replace")


def _git_folders(root: str) -> tuple[str, str]:
    """The git folder of the project at *root* and the one its worktrees share, the same
    for an ordinary project. Raises OSError when one is not on this machine
    (:func:`_real_local`); none is opened then."""
    dot_git = os.path.join(root, ".git")
    pointer = _text_of(dot_git, root).strip().removeprefix("gitdir:").strip()
    folder = _real_local(os.path.join(root, pointer or ".git"), root)
    if folder is not None:
        common = _text_of(os.path.join(folder, "commondir"), root).strip()
        shared = _real_local(os.path.join(folder, common), root)
        if shared is not None:
            return folder, shared
    raise OSError("the git folder is on the network")


@contextmanager
def _own_git_folder(root: str):
    """The environment for a git that lists the files of the project at *root* from a new
    empty git folder of localm's, with the project's index and its ``info/exclude``. git
    then reads no setting, no object and no remote of the project. Raises OSError when the
    project has no git folder on this machine."""
    folder, common = _git_folders(root)
    index = _real_local(os.path.join(folder, "index"), root)
    if index is None:
        raise OSError("the index is on the network")
    config = _text_of(os.path.join(common, "config"), root)
    exclude = _text_of(os.path.join(common, "info", "exclude"), root)
    sha256 = re.search(r"(?im)^[ \t]*objectformat[ \t]*=[ \t]*\"?sha256", config) is not None
    with tempfile.TemporaryDirectory(prefix="localm-git-", ignore_cleanup_errors=True) as own:
        for name in ("objects", "refs", "info"):
            os.mkdir(os.path.join(own, name))
        any_case = "true" if sys.platform in ("win32", "darwin") else "false"
        for name, text in (
                ("HEAD", "ref: refs/heads/none\n"), ("info/exclude", exclude),
                ("config", f"[core]\n\trepositoryformatversion = {int(sha256)}\n\tbare = false\n\tignorecase = {any_case}\n"
                           "\tlongpaths = true\n\tprecomposeunicode = true\n"
                           + ("[extensions]\n\tobjectformat = sha256\n" if sha256 else ""))):
            Path(own, name).write_text(text, encoding="utf-8", newline="\n")
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_") or key.startswith("GIT_CONFIG")}
        yield {**env, "GIT_DIR": own, "GIT_WORK_TREE": root, "GIT_INDEX_FILE": index,
               "GIT_OPTIONAL_LOCKS": "0"}


def _unquoted(name: str) -> str:
    """A file name as git prints it (``"gr\\303\\266n.py"``), read back."""
    if not name.startswith('"'):
        return name
    raw = name[1:-1].encode("ascii").decode("unicode_escape").encode("latin-1")
    return raw.decode("utf-8", "surrogateescape")


class _Git:
    """What git says about the files of the project at *root* (an absolute path): only its index, its
    ``info/exclude`` and its ``.gitignore`` files are read (:func:`_own_git_folder`), so
    no program starts, nothing is fetched and no network path is opened. The calls
    may take *seconds* together. Raises TimeoutError when git is slower, another OSError
    when it is missing or refuses."""

    def __init__(self, root: Path, env: dict, seconds: float):
        self.root, self.env, self.left = root, env, seconds
        said = self._ask("ls-files", "--cached")
        self.tracked = {_unquoted(line) for line in said.split("\n") if line}
        self.in_order = sorted(self.tracked)

    def _ask(self, *args: str, given: bytes = b"") -> str:
        from .tools.git import run_git     # tools import this module
        with tempfile.TemporaryFile(dir=self.env["GIT_DIR"]) as stdin:
            stdin.write(given)
            stdin.seek(0)
            start = time.monotonic()
            result = run_git(args, self.root, timeout=max(0.0, self.left), env=self.env,
                             config=("core.quotePath=true",), stdin=stdin)
            self.left -= time.monotonic() - start
        if result.timed_out:
            raise TimeoutError("git was too slow")
        out, said = str(result.stdout or ""), str(result.stderr or "")
        # A sparse index names folders that only the project's own objects could open.
        if result.returncode not in (0, 1) or "error:" in said or " bytes not kept] ..." in out:
            raise OSError(f"git ended with {result.returncode}")
        return out

    def _holds(self, folder: str) -> bool:
        """Whether git tracks a file below *folder*."""
        at = bisect_left(self.in_order, f"{folder}/")
        return at < len(self.in_order) and self.in_order[at].startswith(f"{folder}/")

    def ignored(self, names: list[str]) -> set[str]:
        """Those of *names* that git ignores: none that it tracks or that holds a tracked file."""
        asked = [name for name in names if name not in self.tracked and not self._holds(name)]
        if not asked:
            return set()
        said = self._ask("check-ignore", "--no-index", "--stdin", "-z", "--verbose", "--non-matching",
                         given=b"".join(os.fsencode(f"./{name}") + b"\0" for name in asked)).split("\0")
        patterns = said[2::4]                     # source, line, pattern, name
        if len(patterns) != len(asked):
            raise OSError("git gave another number of answers")
        return {name for name, pattern in zip(asked, patterns, strict=True)
                if pattern and not pattern.startswith("!")}


def _find_files(root: Path, cap: int, limit_s: Optional[float], on_progress=None, *,
                again: bool = False, level: int = logging.WARNING) -> _Found:
    """The files of the project at *root*, at most *cap* of them, looked for no
    longer than *limit_s* seconds (None: no limit). git says what is ignored when
    *root* is the top folder of a git project. When git gives no answer the folders
    are walked without it; a git that is only too slow for a second look (*again*)
    gives no files, with ``capped`` set."""
    start = time.monotonic()

    def late() -> bool:
        return limit_s is not None and time.monotonic() - start > limit_s

    top = os.path.realpath(root)
    if os.path.lexists(os.path.join(top, ".git")):
        found = _Found(root, cap, late, by_git=True)
        try:
            with _own_git_folder(top) as env:
                seconds = _GIT_LIST_S if limit_s is None else min(_GIT_LIST_S, limit_s if again else limit_s / 2)
                _walk(found, _Git(root, env, seconds), level, on_progress)
            return found
        except (OSError, ValueError) as e:
            logger.debug("coder: project map: walking the folders without git (%s)", e)
            if again and isinstance(e, TimeoutError):
                return _Found(root, cap, late, capped=True)
    found = _Found(root, cap, late)
    _walk(found, None, level, on_progress)
    return found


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
    # signal, because a second look cannot tell a never-a-candidate file apart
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
    # Ending -> number of files of a kind the map does not know.
    others: dict[str, int] = field(default_factory=dict)
    # Names of the folders whose files are not in the map.
    left_out: set[str] = field(default_factory=set)
    # True when git listed the files.
    by_git: bool = False
    # True when the last look for new files was cut short, so that some may be missing.
    look_cut: bool = False
    # Seconds the last look for the files took.
    look_s: float = 0.0
    # True when a look for new files waits for ``next_look`` (time.monotonic).
    look_due: bool = False
    next_look: float = 0.0
    # When build() walked the project, in seconds since the epoch.
    built_at: float = field(default_factory=lambda: time.time())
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

        In a git project the files come from git, elsewhere from a walk that never
        descends into uninteresting directories (hidden, ``_SKIP_DIRS``,
        gitignored); see ``_find_files``. Up to
        ``_MAX_WALK_FILES`` candidates are collected by name alone (no read), and
        the first *max_files* of them in ``_breadth_order`` (shallowest first,
        round-robin across directories) are read and indexed in detail; every
        other candidate is only recorded (``unindexed_paths``). A wall-clock
        *deadline_s* (None to disable) covers finding and reading the files; one
        file is read whatever the clock says. *on_progress*, if given, is called with the running
        candidate count. Indexing fewer files than were found sets ``truncated``
        and ``files_capped``; a walk cut short also sets ``walk_capped``.

        When *cache_path* is given, this is ALSO the entry point for the
        cross-session cache: a usable cache is reconciled and returned directly,
        skipping the walk below entirely, and either way (cache hit or full
        walk) the result is saved back to *cache_path* before returning, ready
        for the next call to reconcile from. build() therefore stays the ONE
        call production code makes into ProjectMap.
        """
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
        found = _find_files(root, max(_MAX_WALK_FILES, max_files * 4, max_files + 50),
                            None if deadline_s is None else deadline_s * _FIND_SHARE, on_progress)
        pm.look_s = time.monotonic() - start
        pm.others, pm.left_out, pm.by_git = found.others, found.left_out, found.by_git
        pm.truncated = pm.files_capped = pm.walk_capped = found.capped
        root_resolved = root.resolve()
        ordered = _breadth_order(map(Path, found.files), lambda rel: rel)
        late = False
        for pos, rel in enumerate(ordered):
            late = bool(pm.files) and deadline_s is not None and time.monotonic() - start > deadline_s
            if late or len(pm.files) >= max_files:
                if pm._tally_unindexed(rest.as_posix() for rest in ordered[pos:]):
                    pm.truncated = pm.files_capped = True
                break
            summary = _summarize(root / rel, rel, root_resolved)
            if summary is not None:
                pm.files.append(summary)

        pm.files.sort(key=lambda f: f.path)
        if cache_path is not None and not late:
            pm.save_cache(cache_path)
        return pm

    def _tally_unindexed(self, names) -> int:
        """Record the files *names* (below the root, with "/") in ``unindexed_paths`` without reading
        them, and return how many were recorded. A symbolic link (including a
        dangling one or one leaving the root) is not recorded: the files build()
        indexes in detail are checked for that, and the count must not include
        what detail indexing would have dropped."""
        added = 0
        for name in names:
            if os.path.islink(self.root / name):
                continue
            self.unindexed_paths.add(name)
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
            "cached_at": self.built_at,
            "truncated": self.truncated,
            "files_capped": self.files_capped,
            "walk_capped": self.walk_capped,
            "look_s": self.look_s,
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
            "others": self.others, "left_out": sorted(self.left_out), "by_git": self.by_git,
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
        others, left_out, look_s = data.get("others") or {}, data.get("left_out") or [], data.get("look_s") or 0.0
        if not (isinstance(look_s, (int, float)) and isinstance(others, dict) and isinstance(left_out, list)
                and all(isinstance(n, int) for n in others.values())
                and all(isinstance(name, str) for name in left_out)):
            return None
        return cls(root=root, files=files, others=others, left_out=set(left_out),
                   by_git=bool(data.get("by_git", False)),
                   truncated=bool(data.get("truncated", False)),
                   files_capped=files_capped,
                   walk_capped=bool(data.get("walk_capped", False)), look_s=look_s,
                   unindexed_paths=set(unindexed), built_at=data.get("cached_at") or 0.0)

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
        try:
            if not 0 <= time.time() - cached_at <= max_age_s:
                return None
        except OverflowError:
            return None
        pm = cls._from_cache_dict(root, raw)
        if pm is None:
            return None
        # Force exactly one reconciliation pass regardless of the loaded dirty
        # value: a cache is a snapshot from an earlier point in time, so it is
        # always treated as dirty on load.
        pm.dirty = True
        pm._rescan_if_dirty(logging.WARNING)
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

    def _rescan_if_dirty(self, level: int = logging.DEBUG) -> None:
        """Reconcile the map against the filesystem if mark_dirty() was called
        since the last read. Two bounded passes:

          1. Look for the files as build() does (``_find_files``), for at most
             _LOOK_AGAIN_MAX_S seconds: new ones are indexed in detail, or only recorded
             in ``unindexed_paths`` when _MAX_FILE_COUNT are read already or
             files_capped is True; in a git project those git no longer lists are
             dropped. A look cut short takes in what it found and sets ``look_cut``.
             SKIPPED when walk_capped is True: build() stopped before it had seen
             every file, so an unknown name may have been there all along; and
             put off to a later read while a slow look is followed by a rest.
          2. Stat every currently-tracked file. refresh_file() whatever is
             gone (deleted) or whose mtime/size moved (edited) - a changed
             stat is treated as "moved" without re-reading the content first,
             since reading it IS the refresh. Drop every ``unindexed_paths``
             entry whose file is gone.

        *level* is that of the line in the log when the ``.gitignore`` cannot be read.
        """
        start = time.monotonic()
        look = (self.dirty or self.look_due) and not self.walk_capped
        self.look_due = look and start < self.next_look
        look = look and not self.look_due
        if not self.dirty and not look:
            return
        self.dirty = False
        created: list[str] = []
        if look:
            known = {f.path.as_posix() for f in self.files} | self.unindexed_paths
            limit = min(max(_LOOK_AGAIN_S, 2 * self.look_s), _LOOK_AGAIN_MAX_S)
            found = _find_files(self.root, _MAX_WALK_FILES, limit, again=True, level=level)
            took = self.look_s = time.monotonic() - start
            self.next_look = time.monotonic() + _REST * took if took > _QUICK_S else 0.0
            below = tuple(f"{folder}/" if folder else "" for folder in found.unopened)
            unseen = {name for name in known if below and name.startswith(below)}
            self.look_cut = found.capped or bool(unseen)
            if not found.capped:
                self.others, self.left_out, self.by_git = found.others, found.left_out, found.by_git
                if found.by_git:
                    listed = unseen.union(found.files)
                    self.files = [f for f in self.files if f.path.as_posix() in listed]
                    self.unindexed_paths &= listed
            created = [name for name in found.files if name not in known]

        stale: list[Path] = []
        for f in self.files:
            abs_path = self.root / f.path
            try:
                st = abs_path.lstat()
            except OSError:
                stale.append(abs_path)                      # deleted
                continue
            if st.st_mtime != f.mtime or st.st_size != f.size:
                stale.append(abs_path)                       # edited

        room = 0 if self.files_capped else max(0, _MAX_FILE_COUNT - len(self.files))
        for abs_path in [*stale, *(self.root / name for name in created[:room])]:
            self.refresh_file(abs_path)
        if self._tally_unindexed(created[room:]):
            self.truncated = self.files_capped = True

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
        notes = self._notes()
        if not self.files and not self.unindexed_paths:
            why = "no source files of a language localm knows" if self.others else "empty or no source files found"
            return "\n".join([f"Working directory: {shown_root}", f"({why})", *notes])

        if (self.truncated or self.look_cut) and not self.unindexed_paths:
            notes.append("  (index truncated - some files not shown)")
        header = f"## Codebase map  ({shown_root})"
        room = _MAX_MAP_CHARS - sum(len(line) + 1 for line in (header, *notes))
        if not self.unindexed_paths:
            listed = self._file_lines(self.files, room)
            if len(listed) == len(self.files):
                return "\n".join([header, *listed, *notes])

        self.truncated = True
        return self._render_two_tier(shown_root, notes)

    def _other_files(self) -> list[str]:
        """The line that says how many files are of a kind the map does not know, with
        the four most frequent endings, if there are any."""
        if not self.others:
            return []
        most = sorted((kv for kv in self.others.items() if kv[0]), key=lambda kv: (-kv[1], kv[0]))[:4]
        rest = sum(self.others.values()) - sum(n for _ending, n in most)
        kinds = [f"{n} {ending}" for ending, n in most] + ([f"{rest} of other kinds"] if rest else [])
        least = "at least " if self.walk_capped or self.look_cut else ""
        return [f"  (also here, not listed: {least}{', '.join(kinds)}; list_dir shows them)"]

    def _notes(self) -> list[str]:
        """The lines that say which files and folders are not in the map, if any."""
        return self._other_files() + self._folders_left_out()

    def _folders_left_out(self) -> list[str]:
        """The line that says which folders are not in the map, if any."""
        names = sorted(self.left_out, key=lambda name: (name.startswith("."), name))
        if not names:
            return ["  (not listed: what git ignores)"] if self.by_git else []
        more = f" and {len(names) - 6} more" if len(names) > 6 else ""
        ignored = "; also not what git ignores" if self.by_git else ""
        return [_shown("  (folders not listed: " + ", ".join(
            f"{name[:40]}/" for name in names[:6]) + f"{more}{ignored})")]

    @staticmethod
    def _file_lines(files: list[FileSummary], room: int) -> list[str]:
        """The lines of the first *files* that fit into *room* characters. What is
        left of the room goes to the names they define, one more per file in turn."""
        lines: list[str] = []
        for f in files:
            line = f.one_line(0)
            if len(line) + 1 > room:
                break
            lines.append(line)
            room -= len(line) + 1
        for count in range(1, _MAX_NAMES + 1):
            for at, f in enumerate(files[:len(lines)]):
                if len(f.symbols) < count:
                    continue
                line = f.one_line(count)
                if len(line) - len(lines[at]) <= room:
                    room -= len(line) - len(lines[at])
                    lines[at] = line
        return lines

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
        return _shown(f"{'  ' * (depth + 1)}{name}/  {count} files  [{mix}]{more}")

    def _render_two_tier(self, shown_root: str, notes: list[str]) -> str:
        total, langs, children = self._dir_rollup()
        n_files = total.get("", 0)
        n_dirs = len(total) - (1 if "" in total else 0)
        partial = (" The directory walk stopped early, so counts are a lower bound."
                   if self.walk_capped or self.look_cut else "")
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
        used += len("Files:") + 1 + sum(len(line) + 1 for line in notes)
        rows = self._file_lines(_breadth_order(self.files, lambda f: f.path),
                                       _MAX_MAP_CHARS - _FOOTER_RESERVE - used)
        out.extend(rows)

        unlisted = len(self.files) - len(rows)
        unindexed_n = len(self.unindexed_paths)
        parts = []
        if unlisted:
            parts.append(f"{unlisted} indexed file(s) not listed")
        if unindexed_n:
            parts.append(f"{unindexed_n} file(s) not indexed in detail")
        if parts:
            out.append(f"  … {'; '.join(parts)} - use tree / outline_file / grep")
        return "\n".join([*out, *notes])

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
