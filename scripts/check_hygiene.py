#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repository hygiene check.

Scans tracked files and fails on:
  1. The em-dash (U+2014) or en-dash (U+2013) in any text file.
  2. Personal or machine-specific disclosure: a local username used as a path
     component, a leaked secret (token / key / private key), or a known private
     external path. NOTE: the maintainer's contact email is intentionally
     published for bug reports (see localm/bugreport/_common.py) and is NOT flagged.
     Searched in every tracked file, vendored and binary ones too; what a file
     holds in compressed form or as UTF-16 text is not seen. Checks 1 and 3 leave
     out vendored folders, files with a binary suffix and files that are no UTF-8
     text.
  3. An absolute or machine-specific path used in code/config (not docs), which
     a default must never assume.
  4. A CHANGELOG.md that is not append-only: a shipped entry line removed or
     rewritten (vs the published-record baseline) instead of new entries added on
     top. The [Unreleased] draft stays exempt from that hard gate, but a draft
     line that existed at the baseline and is gone from the working copy is
     reported as a WARNING (check 4b below). --strict (or
     LOCALM_HYGIENE_STRICT=1) escalates warnings to failures for CI-style use.
  5. A raw call to a single-resource accessor from outside its designated
     aggregate-capacity wrapper (see _RAW_ACCESSOR_GUARDS below). When a feature's
     whole value is "combine capacity across N resources" (multi-GPU VRAM split is
     the first case; the same shape applies to any future multi-disk,
     multi-model-instance, or multi-connection-pool feature), every "does this
     fit" decision must go through the wrapper.
  6. sw.js's SHELL precache array names a file that doesn't exist, or misses an
     app/*.js or pages/*.js module it promises to precache; or sw.js's CACHE
     constant line is no longer in the shape localm/plugins/gui/web.py's GET
     /sw.js route expects to substitute a computed value into on every request.
  7. A module-level import CYCLE between top-level units under localm/ (e.g.
     inference <-> plugins). An entry point (__main__ -> cli) is a source node,
     and peers (image_gen / music_gen / video_gen -> media) are unordered, so
     neither can form a cycle and neither needs an allowlist. Function-local
     imports are ignored: only eager module-level edges count.
  8. A console.print call site inside a module that runs in an isolated child
     process (a spawned worker returns facts as data; the parent renders them).
  9. A module-level import that goes UP the layering declared in
     docs/layering.toml, or between two peers in the same tier. Every top-level
     unit under localm/ must be placed in exactly one tier; a unit missing from
     the map, a stale entry and a duplicate placement fail too. Function-local
     imports are not counted, as in check 7.
 10. A test that reads a top-level JSON key from a route's response when the
     route's handler builds that response from dict literals and none of them
     carries the key. A removed or renamed response field is caught at the
     assertion that still names it, without running the test. A handler whose
     response shape cannot be read statically is not judged.
 11. A module under localm/ that imports a CodeQL barrier accessor (see
     _CODEQL_BARRIER_NAMES) with a RELATIVE import and calls it. The barriers in
     .github/codeql/extensions/ apply only to calls reached through an absolute
     import.
 12. A function-local import that goes UP the declared layering or between
     peers, counted per unit pair against .github/hygiene-import-baseline.json.
 13. An import of localm.plugins.builtin.<name> from a file outside that
     plugin's own folder, counted per file against the same baseline. For both,
     a count above the baseline fails and a count below it fails until the
     baseline is lowered (--write-import-baseline rewrites it).

It also runs the release-file manifest gate (scripts/check_manifest.py): every
tracked file must be classified release-include or release-exclude, nothing
local-only may be committed, and no manifest pattern may go stale. Folding it in
here keeps the ONE CI "Hygiene gate" step and the --install-hook pre-push hook
covering both - WHEN scripts/check_manifest.py is present. That file is itself
gitignored, so it is absent from a fresh CI checkout and from most external
contributors' clones; when it cannot be imported this reports a WARNING
(escalated to a failure only under --strict / LOCALM_HYGIENE_STRICT=1), never a
silent pass - see _release_manifest_gate().

Check everything:         python scripts/check_hygiene.py
Install as a git hook:    python scripts/check_hygiene.py --install-hook
                          (runs before every git push)
Warnings as failures:     python scripts/check_hygiene.py --strict
                          (equivalently: set LOCALM_HYGIENE_STRICT=1)
Worker processes:         python scripts/check_hygiene.py --jobs N
                          (default: half the logical CPUs, at most 8; 1 runs
                          every check in this process, one after another)

At an upload:             the hook passes --push and git's list of commits. Then
                          only what the uploaded commits change is checked, as
                          it stands in them, compared with the point of
                          origin/master the branch starts from: added lines
                          where a check judges a line, the changed files where
                          it judges a file. The files and the message of every
                          one of the commits, and the message of a tag, are
                          searched for secrets and internal files.
Not seen by --push, but by a run without it: two changes that are clean alone
and not together on origin/master, and what was wrong there before. An import
circle shows as an import that goes up. The release manifest and .gitignore
are those of the working folder. git push --no-verify checks nothing.
Seen by --push only: secrets and internal files in earlier commits, and secrets in
the messages of commits and tags.

A line that genuinely needs an absolute-looking example (help text, a doc
sample) can carry a trailing  hygiene-ok  marker to be skipped by check 3.
Checks 1 and 2 have no escape: those are never acceptable.

Stdlib only, so it runs in any environment without installing anything.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ---- check 1: dashes -------------------------------------------------------
# Em-dash and en-dash, referenced by codepoint. Plain ASCII hyphen-minus only.
_EM_DASH = chr(0x2014)
_EN_DASH = chr(0x2013)
_DASHES = (_EM_DASH, _EN_DASH)

# ---- check 2: disclosure (no escape) ---------------------------------------
# The maintainer username is assembled from fragments. Flagged: a local username
# used as a filesystem path, and real secrets (API token, access key, private
# key). The maintainer's contact email is not scanned for.
_MAINT_USER = "Mat" + "lan"
_DISCLOSURE = [
    re.compile(r"[A-Za-z]:[\\/]Users[\\/]" + _MAINT_USER + r"\b", re.I),  # user dir
    re.compile(r"[\\/]Users[\\/]" + _MAINT_USER + r"\b"),                 # unix-style
    # actual secrets
    re.compile(r"\bghp_[A-Za-z0-9]{20,}"),                 # classic GitHub PAT
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),         # fine-grained GitHub PAT
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
]

# ---- check 3: absolute paths in code/config (escapable) --------------------
_CODE_EXTS = {".py", ".pyw", ".bat", ".cmd", ".ps1", ".sh", ".toml",
              ".json", ".cfg", ".ini", ".html", ".js", ".mjs", ".yaml", ".yml"}
_ABS_PATH = re.compile(
    r"""(["'(]|\br['"])\s*          # opening quote / r-string
        (?:[A-Za-z]:[\\/]           # Windows drive path
         | /home/ | /Users/ | /mnt/[a-z]/ | /opt/[A-Za-z] )""",
    re.X,
)

# directories only check 2 reads
_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__", "vendor",
              "lib"}  # runtime binaries live in lib/ and are gitignored anyway

_BINARY_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".zip",
                ".dll", ".exe", ".so", ".dylib", ".bin", ".gguf", ".woff",
                ".woff2", ".ttf"}


class _GitFailed(Exception):
    """git did not answer. No OSError, so that no check takes it for a missing file."""


class _CommitFiles:
    """The files of one commit, read from git. ``blobs`` maps each repo-relative
    POSIX path to (mode, blob id). Raises _GitFailed when git cannot answer. Not
    thread-safe."""

    def __init__(self, commit: str) -> None:
        self.commit = commit
        self.blobs: dict[str, tuple[str, str]] = {}
        for entry in _git_text("ls-tree", "-r", "-z", commit).split("\0"):
            if entry:
                meta, _, rel = entry.partition("\t")
                mode, _kind, blob = meta.split()
                self.blobs[rel] = (mode, blob)
        self._reader: subprocess.Popen | None = None
        self._owner = os.getpid()

    def read_blob(self, blob: str) -> bytes:
        """The content of *blob*. Raises _GitFailed when git does not deliver it."""
        try:
            if self._reader is None or self._owner != os.getpid():
                # A forked worker must not share the pipes of its parent.
                self._reader, self._owner = subprocess.Popen(
                    ["git", "--no-replace-objects", "cat-file", "--batch"], cwd=REPO,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE), os.getpid()
            self._reader.stdin.write(blob.encode() + b"\n")
            self._reader.stdin.flush()
            header = self._reader.stdout.readline().split()
            size = int(header[2]) if len(header) == 3 and header[0] == blob.encode() else -1
            data = self._reader.stdout.read(size + 1)
        except OSError as e:
            raise _GitFailed(f"git cat-file: {e}") from e
        if size < 0 or len(data) != size + 1:
            raise _GitFailed(f"git cat-file did not deliver {blob}")
        return data[:-1]

    def read(self, rel: str, errors: str = "strict") -> str:
        """The text of *rel* with the line ends Path.read_text() gives. Raises OSError
        when it is not there or a submodule."""
        mode, blob = self.blobs.get(rel, ("160000", ""))
        if mode == "160000":
            raise FileNotFoundError(f"{rel} is no file in {self.commit}")
        text = self.read_blob(blob).decode("utf-8", errors)
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def close(self) -> None:
        if self._reader is not None:
            self._reader.stdin.close()
            self._reader.stdout.close()
            self._reader.wait()
            self._reader = None


def _git_text(*args: str, given: str = "", none_found: int = 0) -> str:
    """The output of a git command with *given* as its input. Raises _GitFailed on an
    exit code that is neither 0 nor *none_found*."""
    try:
        r = subprocess.run(["git", "--no-replace-objects", *args], cwd=REPO, input=given.encode(),
                           capture_output=True)
    except OSError as e:
        raise _GitFailed(f"git {args[0]}: {e}") from e
    if r.returncode not in (0, none_found):
        raise _GitFailed(f"git {args[0]}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "surrogateescape")


# The commit whose files the checks read; None: the working folder.
_COMMIT: _CommitFiles | None = None


def _read(path: Path, errors: str = "strict") -> str:
    """The text of *path*, from _COMMIT or the working folder. Raises OSError when
    it is not there and UnicodeDecodeError when it is not UTF-8 and *errors* is
    ``strict``."""
    if _COMMIT is None:
        return path.read_text(encoding="utf-8", errors=errors)
    return _COMMIT.read(path.relative_to(REPO).as_posix(), errors)


def _is_file(path: Path) -> bool:
    if _COMMIT is None:
        return path.is_file()
    return path.relative_to(REPO).as_posix() in _COMMIT.blobs


def _is_dir(path: Path) -> bool:
    return path.is_dir() if _COMMIT is None else bool(_commit_paths(path))


def _commit_paths(root: Path) -> list[Path]:
    """Every file under *root* in _COMMIT, no folder left out."""
    prefix = root.relative_to(REPO).as_posix() + "/"
    return [REPO / rel for rel in _COMMIT.blobs if rel.startswith(prefix)]


def _tracked_names() -> list[str] | None:
    """Every tracked path, from _COMMIT or the index; None when git cannot answer."""
    if _COMMIT is not None:
        return list(_COMMIT.blobs)
    r = _git("ls-files", "-z")
    if r is None or r.returncode != 0:
        return None
    return [p for p in r.stdout.split("\0") if p]


def _scannable(rel: str) -> bool:
    """False for a path in one of _SKIP_DIRS and for a binary file."""
    p = REPO / rel
    return (not any(part in _SKIP_DIRS for part in p.parts)
            and p.suffix.lower() not in _BINARY_EXTS)


def _tracked_files() -> list[Path]:
    if _COMMIT is not None:
        return [REPO / rel for rel in _COMMIT.blobs if _scannable(rel)]
    try:
        # -z, and decode git's UTF-8 output explicitly rather than by locale
        # codepage. Without -z, core.quotePath renders a non-ASCII path as an
        # escaped, quoted string ("caf\303\251.py"), which names no file on
        # disk, so _scan's OSError guard drops it and every check below reports
        # clean on a file it never opened.
        # See test_non_ascii_tracked_path_is_scanned.
        raw = subprocess.run(["git", "ls-files", "-z"], cwd=REPO,
                             capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    out = raw.decode("utf-8", "surrogateescape")
    return [REPO / rel for rel in out.split("\0") if rel and _scannable(rel)]


def _left_out_files() -> list[Path]:
    """The tracked files _tracked_files leaves out; only check 2 reads them."""
    return [REPO / rel for rel in _tracked_names() or [] if not _scannable(rel)]


def _disclosed(line: str) -> list[str]:
    """The patterns of check 2 that *line*, or a line of a longer text, matches."""
    return [rx.pattern for rx in _DISCLOSURE if rx.search(line)]


def _scan(path: Path) -> list[str]:
    """Check 2 over *path* and, in a text file of our own, checks 1 and 3. Of a symbolic
    link the target is read, as git stores it."""
    rel = path.relative_to(REPO).as_posix()
    own_text = _scannable(rel)
    try:
        link = _COMMIT is None and path.is_symlink()
        text = os.readlink(path).replace("\\", "/") if link else _read(path)
    except UnicodeDecodeError:
        text, own_text = _read(path, errors="replace"), False
    except OSError:
        return []   # unreadable: not our concern here
    if not own_text and not _disclosed(text):
        return []
    # Test files skip the absolute-path heuristic only; the dash and disclosure
    # checks still apply. Covers Python tests/test_*.py plus the frontend
    # tests-js/ and tests-e2e/ *.test.mjs / *.spec.mjs naming.
    fname = Path(rel).name
    is_test = (rel.startswith("tests/") or rel.startswith("tests-js/")
               or rel.startswith("tests-e2e/") or "/test_" in "/" + rel
               or fname.startswith("test_")
               or fname.endswith((".test.js", ".test.mjs", ".spec.js", ".spec.mjs")))
    is_code = Path(rel).suffix.lower() in _CODE_EXTS and not is_test
    problems = []
    for i, line in enumerate(text.splitlines(), 1):
        for d in _DASHES if own_text else ():
            if d in line:
                name = "em-dash" if d == _EM_DASH else "en-dash"
                problems.append(f"{rel}:{i}: {name} (U+{ord(d):04X}) not allowed")
        problems.extend(f"{rel}:{i}: disclosure: {found}" for found in _disclosed(line))
        if own_text and is_code and "hygiene-ok" not in line and _ABS_PATH.search(line):
            problems.append(f"{rel}:{i}: absolute/machine path in code "
                            "(use a relative path or user config, or mark "
                            "hygiene-ok if it is a documented example)")
    return problems


# ---- check 4: CHANGELOG is append-only -------------------------------------
# Freezes every PUBLISHED (versioned "## [x.y.z]") section: its entry lines, its
# version header and any "### " subsection headers within it. The pending release
# (VERSION's own section, before its tag exists - see _pending_release_version),
# the "## [Unreleased]" draft and any intro text before the first version header
# stay rewritable. Enforced by diffing the working CHANGELOG against the baseline
# (the merge-base with origin/master, else the last commit) and failing if a
# published entry line disappeared. The "## [Unreleased]" header itself and
# link-reference definitions ("[label]: url") are exempt. Compared as a multiset,
# so MOVING an entry from [Unreleased] under a new version header passes.
_CHANGELOG = "CHANGELOG.md"
_CHANGELOG_LINKREF = re.compile(r"\[[^\]]+\]:\s")
# An H2 section header opening a version section, e.g. "## [0.1.1] - date"; group 1
# is the version. "## [Unreleased]" does not match (no leading digit).
_CHANGELOG_VERSION_HEADER = re.compile(r"^##\s+\[(\d[^\]]*)\]")


def _pending_release_version(version_text: str | None = None) -> str | None:
    """The one version whose changelog section is still an editable DRAFT: the version
    the VERSION file names, when no release tag exists for it yet. None => freeze every
    version section (the old, unconditional behavior).

    A ``## [x.y.z]`` header alone does NOT mean x.y.z shipped. The release ritual bumps
    VERSION and cuts the section BEFORE the tag and GitHub release exist, so between the
    cut and the publish the section is a versioned-but-unshipped draft, and stays
    editable: re-dating it on the day it actually ships, or folding newer [Unreleased]
    work into a prep that was never published, both pass.

    Narrow, so a MISSING tag can never unfreeze real history:
      - a section whose version != VERSION is ALWAYS frozen, even in a clone with no
        tags at all, and
      - the VERSION-matching section re-freezes the moment its tag exists.
    So at most ONE section - the pending release - is ever editable, and every genuinely
    published section stays frozen regardless of local tag state. Any uncertainty (no
    VERSION file, git unavailable, git error) fails SAFE by freezing everything.

    *version_text* is the content of a VERSION file to judge instead of the working
    tree's (the baseline's VERSION, read from git)."""
    if version_text is None:
        try:
            version_text = _read(REPO / "VERSION")
        except OSError:
            return None                 # no VERSION file: freeze every version section
    version = version_text.strip()
    if not version:
        return None
    tag = _git("tag", "--list", f"v{version}")
    if tag is None or tag.returncode != 0:
        return None                     # cannot tell: fail safe, freeze everything
    if tag.stdout.strip():
        return None                     # already tagged => really shipped => frozen
    return version


# Versions carrying a git tag that were never published; their sections stay
# editable alongside the pending release.
_NEVER_PUBLISHED_VERSIONS = frozenset({"0.1.5rc1"})


def _changelog_protected_lines(text: str, pending_version: str | None = None) -> list[str]:
    """Lines of the PUBLISHED (versioned) changelog sections whose loss would rewrite
    history: the ``## [x.y.z]`` header line itself, plus every non-blank, non-link-
    reference line sitting under it - INCLUDING a ``### Added``-style subsection
    header, not just its bullet entries. Lines under ``## [Unreleased]`` (or before
    the first version header) are the in-progress draft and are NOT protected - they
    may be rewritten freely until the release is cut. rstrip()'d so a CRLF/LF or
    trailing-space difference is not mistaken for a real change.

    Both the version header line AND subsection headers within a published section
    are protected, not just bullet entries: a version header carries the version
    number and ship date, and a subsection header carries WHICH CATEGORY an entry
    shipped under (e.g. distinguishing "Added" from "Removed" for the same bullet
    text).

    *pending_version* (see _pending_release_version) names the ONE version that is cut
    but not yet released; its section is still a draft and is NOT protected. None (the
    default) protects every version section."""
    out = []
    published = False   # intro + [Unreleased] (before the first version header) are editable
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.lstrip()
        # An H2 header ("## ...") switches zones: a versioned header opens the
        # published record, any other H2 closes it. A deeper header ("### Added")
        # does not change the zone and is appended as protected content.
        if stripped.startswith("## "):
            m = _CHANGELOG_VERSION_HEADER.match(stripped)
            ver = m.group(1).strip() if m else ""
            # The pending version's section and never-published versions stay drafts.
            published = bool(m) and ver not in _NEVER_PUBLISHED_VERSIONS and not (
                pending_version is not None and ver == pending_version
            )
            if published:
                out.append(line)   # the header itself is part of the published record
            continue
        if not published:
            continue
        if not stripped or _CHANGELOG_LINKREF.match(stripped):
            continue
        out.append(line)
    return out


def _changelog_removed_lines(old_text: str, new_text: str,
                             pending_version: str | None = None,
                             old_pending_version: str | None = None) -> list[str]:
    """Protected content lines present in *old_text* but no longer present (with
    multiplicity) in *new_text*: shipped changelog entries that were DELETED or
    REWRITTEN rather than left intact with new entries added above them.

    *pending_version* exempts the cut-but-unreleased section (see
    _changelog_protected_lines); None protects every version section.
    *old_pending_version* is the pending release at the baseline: its section in
    *old_text* is a draft too, so a version change may rename or re-cut it. It
    defaults to *pending_version*."""
    from collections import Counter
    if old_pending_version is None:
        old_pending_version = pending_version
    old = Counter(_changelog_protected_lines(old_text, old_pending_version))
    new = Counter(_changelog_protected_lines(new_text, pending_version))
    removed = []
    for line, count in old.items():
        removed.extend([line] * (count - new.get(line, 0)))
    return removed


def _git(*args: str) -> subprocess.CompletedProcess | None:
    """Run a git subcommand under REPO; None if git is unavailable at all.

    Decodes git's output as UTF-8 explicitly, NOT the platform default. The
    working tree is read with encoding="utf-8" (see the CHANGELOG check), and the
    baseline read here must match it.
    """
    try:
        return subprocess.run(["git", *args], cwd=REPO,
                              capture_output=True, text=True, encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None


# The baseline sha, resolved at most once per process, per REPO and commit checked.
_BASELINE_REF_CACHE: dict[tuple[Path, str], str | None] = {}


def _changelog_baseline_ref() -> str | None:
    """The commit whose CHANGELOG the working tree must not delete entries from.

    Prefer the merge-base with ``origin/master`` - the published record at THIS
    branch's point. Comparing against it means the guard bites in BOTH places:
    pre-commit (working tree vs the base) AND in CI on a clean checkout (the
    committed HEAD vs the base, so a deletion sneaked past the hook / committed via
    a web edit is still caught). It also never false-positives on new releases that
    landed on master AFTER this branch (those are not in the merge-base). Falls back
    to HEAD when origin/master is unavailable (offline, a fresh clone), which is the
    plain "vs the last commit" pre-commit check. None => no git at all.

    PINNED (resolved once per process): three separate checks call this - the
    append-only gate, the [Unreleased] warn-only checks, and the service-worker
    cache-bump gate. ``origin/master`` is a MOVING ref (worktrees share one ref
    store, so a sibling session's fetch or a merge landing mid-run can advance it
    between two calls), so it is resolved to an immutable sha once and reused,
    making every check in a run agree on one baseline."""
    checked = "HEAD" if _COMMIT is None else _COMMIT.commit
    if (REPO, checked) in _BASELINE_REF_CACHE:
        return _BASELINE_REF_CACHE[REPO, checked]
    mb = _git("merge-base", checked, "origin/master")
    if mb is None:
        ref = None
    elif mb.returncode == 0 and mb.stdout.strip():
        ref = mb.stdout.strip()
    else:
        head = _git("rev-parse", checked)       # no origin/master: last commit
        ref = head.stdout.strip() if head and head.returncode == 0 else None
    _BASELINE_REF_CACHE[REPO, checked] = ref
    return ref


def _changelog_append_only() -> list[str]:
    """CHANGELOG.md must be APPEND-ONLY: report every shipped entry line removed or
    rewritten relative to the baseline (see _changelog_baseline_ref). A CHANGELOG
    not yet in the baseline (never committed) or a repo without git has nothing to
    compare against, so it passes."""
    ref = _changelog_baseline_ref()
    if ref is None:
        return []                       # no git available: nothing to diff against
    base = _git("show", f"{ref}:{_CHANGELOG}")
    if base is None or base.returncode != 0:
        return []                       # CHANGELOG not in the baseline yet: no record
    try:
        working = _read(REPO / _CHANGELOG)
    except OSError:
        working = ""                    # deleted from the tree: every entry is gone
    pending = _pending_release_version()
    base_version = _git("show", f"{ref}:VERSION")
    base_pending = (_pending_release_version(base_version.stdout)
                    if base_version is not None and base_version.returncode == 0 else None)
    removed = _changelog_removed_lines(base.stdout, working, pending, base_pending or pending)
    if not removed:
        return []
    shown = "; ".join(repr(x.strip()) for x in removed[:4])
    more = f" (+{len(removed) - 4} more)" if len(removed) > 4 else ""
    return [f"{_CHANGELOG}: append-only violation - {len(removed)} shipped entry "
            "line(s) removed or rewritten. The changelog is the permanent public "
            "record: add new entries ABOVE, never delete or rewrite existing ones. "
            f"Removed: {shown}{more}"]


# ---- check 4b: [Unreleased] draft corruption (warn-only) --------------------
# Two checks over the [Unreleased] section only, against the merge-base baseline
# (_changelog_baseline_ref):
#   DROP      - a baseline [Unreleased] content line missing from the working copy.
#   DUPLICATE - a draft bullet now appearing more than once, and not already
#               duplicated at the baseline.
# Matching is exact (rstrip'd) line equality, so a reworded draft line reports too.
# The working side is the whole file, not just its [Unreleased] section, so cutting
# a release does not read as a mass drop. Occurrences are counted on both sides.
# Only bullet/continuation content lines are watched; headers, blank lines and
# link-reference definitions are ignored. Warnings by default; --strict /
# LOCALM_HYGIENE_STRICT=1 escalates them to failures.
_CHANGELOG_UNRELEASED_HEADER = re.compile(r"^##\s+\[unreleased\]", re.I)


def _changelog_unreleased_lines(text: str) -> list[str]:
    """Content lines of the ``## [Unreleased]`` draft section: bullets and their
    wrapped continuation lines, rstrip()'d. Headers, blank lines and
    link-reference definitions are excluded (see the block comment above)."""
    out = []
    in_draft = False
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.lstrip()
        if stripped.startswith("## "):
            in_draft = bool(_CHANGELOG_UNRELEASED_HEADER.match(stripped))
            continue
        if not in_draft:
            continue
        if not stripped or stripped.startswith("#") or _CHANGELOG_LINKREF.match(stripped):
            continue
        out.append(line)
    return out


def _changelog_dropped_unreleased_lines(old_text: str, new_text: str) -> list[str]:
    """Baseline [Unreleased] content lines missing (with multiplicity) from
    *new_text* AS A WHOLE, in baseline order. Whole-file counting on both sides
    is what keeps a release cut (a move) clean while still catching a deleted
    draft copy of a line whose text is duplicated in a published section."""
    from collections import Counter
    draft = Counter(_changelog_unreleased_lines(old_text))
    if not draft:
        return []
    old_all = Counter(line.rstrip() for line in old_text.splitlines())
    new_all = Counter(line.rstrip() for line in new_text.splitlines())
    dropped = []
    for line, in_draft in draft.items():
        lost = min(in_draft, old_all[line] - new_all.get(line, 0))
        if lost > 0:
            dropped.extend([line] * lost)
    return dropped


def _changelog_new_duplicate_unreleased_bullets(
        old_text: str, new_text: str) -> list[tuple[str, int]]:
    """Top-level [Unreleased] bullets that occur MORE often in *new_text* than in
    *old_text* and now occur at least twice: (line, count-in-working-copy) pairs,
    in working-copy order.

    Only top-level bullets (a raw line starting with "- ") are counted, not their
    wrapped continuations. Baseline-relative, so a duplicate that already exists
    on master is not reported (see the block comment above)."""
    from collections import Counter
    old = Counter(line for line in _changelog_unreleased_lines(old_text)
                  if line.startswith("- "))
    new = Counter(line for line in _changelog_unreleased_lines(new_text)
                  if line.startswith("- "))
    seen = set()
    out = []
    for line in _changelog_unreleased_lines(new_text):
        if not line.startswith("- ") or line in seen:
            continue
        seen.add(line)
        count = new[line]
        if count >= 2 and count > old.get(line, 0):
            out.append((line, count))
    return out


# Baseline CHANGELOG text, cached per (REPO, ref); the ref is an immutable SHA.
_BASELINE_TEXT_CACHE: dict[tuple[Path, str], str | None] = {}


def _changelog_baseline_pair() -> tuple[str, str, str] | None:
    """(ref, baseline CHANGELOG text, working CHANGELOG text), or None when there
    is nothing to compare against (no git, or no CHANGELOG in the baseline yet).
    Shared by the warn-only checks so they cannot drift apart on which baseline
    they read (see the block comment above).

    The BASELINE side is cached (immutable sha => immutable content); the WORKING
    side is re-read every call."""
    ref = _changelog_baseline_ref()
    if ref is None:
        return None                     # no git available: nothing to diff against
    key = (REPO, ref)
    if key not in _BASELINE_TEXT_CACHE:
        base = _git("show", f"{ref}:{_CHANGELOG}")
        _BASELINE_TEXT_CACHE[key] = (
            base.stdout if base is not None and base.returncode == 0 else None)
    base_text = _BASELINE_TEXT_CACHE[key]
    if base_text is None:
        return None                     # CHANGELOG not in the baseline yet: no record
    try:
        working = _read(REPO / _CHANGELOG)
    except OSError:
        working = ""                    # deleted from the tree: every draft line is gone
    return ref, base_text, working


def _changelog_unreleased_drops() -> list[str]:
    """Warn-only companion to _changelog_append_only: [Unreleased] draft lines
    present at the baseline but gone from the working copy."""
    pair = _changelog_baseline_pair()
    if pair is None:
        return []
    ref, base_text, working = pair
    dropped = _changelog_dropped_unreleased_lines(base_text, working)
    if not dropped:
        return []
    listing = "\n".join(f"    lost: {x!r}" for x in dropped)
    return [
        f"{_CHANGELOG}: {len(dropped)} [Unreleased] draft line(s) present at the "
        f"baseline ({ref[:8]}) are missing from the working copy:\n{listing}\n"
        "    Rewording or removing your OWN draft entries is fine. What this "
        "catches is the other case: a SIBLING branch's bullet lost around a "
        "rebase (observed after a conflicted rebase resolved bulk-take-mine; "
        "resolve those additively, keeping BOTH sides' bullets).\n"
        "    Attribute a line before acting on it - `git log -S \"<line>\" -- "
        f"{_CHANGELOG}` - then restore only what you actually dropped. Do NOT "
        "reset the section to master and do NOT hand-copy a bullet back in "
        "blind: re-importing a bullet that was never lost is how duplicates get "
        "created."
    ]


def _changelog_added_unreleased_bullets(old_text: str, new_text: str) -> list[str]:
    """Top-level [Unreleased] bullets in *new_text* that were not in *old_text* -
    this branch's own additions, as far as the text can tell."""
    from collections import Counter
    old = Counter(line for line in _changelog_unreleased_lines(old_text)
                  if line.startswith("- "))
    seen = Counter()
    out = []
    for line in _changelog_unreleased_lines(new_text):
        if not line.startswith("- "):
            continue
        seen[line] += 1
        if seen[line] > old.get(line, 0):
            out.append(line)
    return out


def _changelog_unreleased_duplicates() -> list[str]:
    """Warn-only: an [Unreleased] bullet that is newly duplicated in the working
    copy."""
    pair = _changelog_baseline_pair()
    if pair is None:
        return []
    _ref, base_text, working = pair
    dupes = _changelog_new_duplicate_unreleased_bullets(base_text, working)
    if not dupes:
        return []
    listing = "\n".join(f"    x{count} now: {line!r}" for line, count in dupes)
    return [
        f"{_CHANGELOG}: {len(dupes)} [Unreleased] bullet(s) appear MORE OFTEN than "
        f"at the baseline, and more than once:\n{listing}\n"
        "    A duplicate is usually a bullet that was restored but never actually "
        "lost (a stale-ref drop report false-positives on every sibling bullet "
        "merged after your branch point). Delete the EXTRA copies so only the one "
        "you meant to have is left - deleting every copy is how the entry "
        "disappears for real."
    ]


def _changelog_unreleased_added_note() -> list[str]:
    """REPORT-ONLY context: the [Unreleased] bullets this branch adds relative to
    the baseline. Not a warning and never escalated by --strict, and emitted ONLY
    alongside a real warning - never on a clean run."""
    pair = _changelog_baseline_pair()
    if pair is None:
        return []
    _ref, base_text, working = pair
    added = _changelog_added_unreleased_bullets(base_text, working)
    if not added:
        return [f"    for context: this branch adds no new {_CHANGELOG} "
                "[Unreleased] bullets."]
    shown = "\n".join(f"    added: {x!r}" for x in added[:6])
    more = f"\n    (+{len(added) - 6} more)" if len(added) > 6 else ""
    return [f"    for context, this branch adds {len(added)} [Unreleased] "
            f"bullet(s) - confirm they are all yours:\n{shown}{more}"]


# ---- check 5: raw single-resource accessor guard ----------------------------
# Each entry maps a raw single-resource function name to the wrapper that must be
# used instead, plus the file(s) still allowed to call the raw function directly.
# `tests/` is exempt everywhere; every other consumer must go through the wrapper.
_RAW_ACCESSOR_GUARDS = {
    "vram_info": {
        "wrapper": "localm/discover.py's vram_capacity()",
        "allowed": {
            # home module: the definition plus vram_capacity()'s fallback call.
            "localm/discover.py",
        },
    },
}


# Maximum real disk a test may allocate in one call.
_MAX_TEST_FILE_BYTES = 100_000_000


def _const_bytes(node: ast.AST) -> int | None:
    r"""Byte size of a literal size expression, or None when not resolvable.

    A tiny constant-folder, not ast.literal_eval: it understands only the shapes a
    size argument actually takes - `9_000_000_000`, `b"\0" * 4096`, `2 * 1024 ** 3`
    - and uses no eval-family call.
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return None
        if isinstance(node.value, int):
            return node.value
        if isinstance(node.value, (bytes, str)):
            return len(node.value)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Pow)):
        left = _const_bytes(node.left)
        right = _const_bytes(node.right)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Mult):
                return left * right
            if right > 64 or left > 1 << 20:
                return None          # refuse a silly exponent, never hang the gate
            return left ** right
        except (OverflowError, ValueError):
            return None
    return None


def _big_test_write_violations(files: list[Path]) -> list[str]:
    r"""Fail when a TEST allocates >= _MAX_TEST_FILE_BYTES of real disk.

    truncate() is NOT sparse on Windows/NTFS, pytest gives each test its own
    tmp_path and keeps the last 3 basetemps, and xdist multiplies that by the
    worker count, so a GB-scale allocation in a test costs real disk many times
    over.

    The fix a violation wants is never "write fewer bytes" - it is to stop writing
    them at all: create a tiny real file and FAKE the size the code reads back
    (`b._model_bytes = lambda: size_bytes`).

    Two shapes are caught:
      1. a direct literal:            fh.truncate(9_000_000_000)
      2. a helper truncating a NAME (`fh.truncate(size_bytes)`) that is CALLED
         with a big literal anywhere in the same module.
    """
    problems = []
    for path in files:
        if path.suffix != ".py":
            continue
        rel = path.relative_to(REPO).as_posix()
        if not (rel.startswith("tests/") or "/tests/" in rel):
            continue
        try:
            tree = ast.parse(_read(path), filename=rel)
        except (UnicodeDecodeError, OSError, SyntaxError) as e:
            problems.append(f"{rel}: could not parse for the big-write guard ({e})")
            continue

        truncates_a_name = False
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            fname = node.func.attr
            if fname not in ("truncate", "write_bytes") or not node.args:
                continue
            size = _const_bytes(node.args[0])
            if size is not None and size >= _MAX_TEST_FILE_BYTES:
                problems.append(
                    f"{rel}:{node.lineno}: {fname}() allocates {size/1e9:.2f} GB of "
                    f"REAL disk (truncate/write is NOT sparse on NTFS). Write a tiny "
                    f"real file and fake the size the code reads back instead - see "
                    f"test_auto_gpu_layers.py's _model()."
                )
            elif size is None and fname == "truncate" and isinstance(node.args[0], ast.Name):
                truncates_a_name = True

        if not truncates_a_name:
            continue
        # A helper truncates a variable: any big literal handed to a size-ish
        # kwarg or default in this module reaches real disk through it.
        for node in ast.walk(tree):
            for kw in getattr(node, "keywords", None) or []:
                if kw.arg not in ("size", "size_bytes", "n_bytes"):
                    continue
                size = _const_bytes(kw.value)
                if size is not None and size >= _MAX_TEST_FILE_BYTES:
                    problems.append(
                        f"{rel}:{kw.value.lineno}: {kw.arg}={size/1e9:.2f} GB is passed "
                        f"to a helper that truncate()s it to real disk. Fake the size "
                        f"instead of allocating it."
                    )
            if isinstance(node, ast.arguments):
                for d in node.defaults:
                    size = _const_bytes(d)
                    if size is not None and size >= _MAX_TEST_FILE_BYTES:
                        problems.append(
                            f"{rel}:{d.lineno}: a default size of {size/1e9:.2f} GB is "
                            f"truncate()d to real disk. Fake the size instead."
                        )
    return problems


def _raw_accessor_violations(files: list[Path]) -> list[str]:
    problems = []
    for name, spec in _RAW_ACCESSOR_GUARDS.items():
        allowed = spec["allowed"]
        for path in files:
            if path.suffix != ".py":
                continue
            rel = path.relative_to(REPO).as_posix()
            if rel.startswith("tests/") or rel in allowed:
                continue
            try:
                text = _read(path)
                tree = ast.parse(text, filename=rel)
            except (UnicodeDecodeError, OSError, SyntaxError) as e:
                # A tracked .py the guard cannot read or parse was not checked, so
                # it is reported rather than skipped.
                problems.append(
                    f"{rel}: could not read/parse to check the raw-accessor guard "
                    f"({type(e).__name__}: {e}) - not checked. A .py the guard cannot "
                    "parse must not silently pass; fix the file or exclude it explicitly.")
                continue
            # Local names this module binds the raw accessor to: the literal name
            # plus any `from ... import <name> as <alias>`. A bare module-attribute
            # call (`disc.vram_info()`) is caught regardless of the module alias,
            # since ast.Attribute.attr is still the literal accessor name.
            bound_names = {name}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for imp_alias in node.names:
                        if imp_alias.name == name:
                            bound_names.add(imp_alias.asname or imp_alias.name)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                called = (func.id if isinstance(func, ast.Name) else
                          func.attr if isinstance(func, ast.Attribute) else None)
                if called in bound_names:
                    via = f" (imported as {called!r})" if called != name else ""
                    problems.append(
                        f"{rel}:{node.lineno}: calls {name}(){via} directly - use "
                        f"{spec['wrapper']} instead (or add {rel!r} to "
                        f"_RAW_ACCESSOR_GUARDS in check_hygiene.py with a "
                        f"documented reason if this really is a legitimate "
                        f"single-resource exception)")
    return problems


# ---- check 6: PWA service-worker cache derivation --------------------------
# The GUI's service worker (sw.js) serves static assets cache-first. Its CACHE
# constant is not checked into git: localm/plugins/gui/web.py's GET /sw.js route
# computes it per request from a content digest of the static assets it serves
# (see web.py's _compute_sw_cache_value).
#
# This check enforces SHELL precache coverage (every listed entry names a real
# file, every app/*.js and pages/*.js module is listed) and that the CACHE
# placeholder line the route substitutes into is still in the expected shape.
_SW_STATIC = "localm/plugins/gui/static"
_SW_JS = f"{_SW_STATIC}/sw.js"

# sw.js's SHELL comment promises to precache "every app/* and pages/* module (the
# import graph)". Matched with globs, not a copied file list. i18n/*.json is on
# the list for the same reason: an interface language whose catalog is not
# precached cannot be selected offline.
_SW_SHELL_MODULE_GLOBS = ("app/*.js", "pages/*.js", "i18n/*.json")


def _sw_shell_files(sw_js_text: str) -> set[str]:
    """The SHELL precache array's asset URL paths, parsed out of sw.js's own
    source (a plain regex over the fixed, hand-maintained JS array literal -
    not a real JS parser, but sufficient for this one array).

    An EMPTY result means the array could not be parsed - the real SHELL is never
    empty - so callers must treat empty as a failure, never as "nothing is
    precached". See _sw_cache_derivation_violations."""
    m = re.search(r"const SHELL = \[(.*?)\];", sw_js_text, re.S)
    if not m:
        return set()
    return set(re.findall(r'"(/[^"]+)"', m.group(1)))


def _sw_cache_version(sw_js_text: str) -> str | None:
    """sw.js's CACHE constant (a placeholder that web.py's route substitutes at
    request time - see check 6's block comment). None => unparseable; callers
    must fail loud, not skip."""
    m = re.search(r'const CACHE = "([^"]+)"', sw_js_text)
    return m.group(1) if m else None


def _sw_cache_derivation_violations() -> list[str]:
    """SHELL precache coverage, plus a sanity check that sw.js's CACHE placeholder
    line is still in the shape localm/plugins/gui/web.py's GET /sw.js route expects
    to substitute into (see check 6's block comment).

    Every failure path here is LOUD: the regexes below match one exact
    hand-maintained format, so a reformat of sw.js reports a failure rather than a
    silent `return []`."""
    sw_path = REPO / _SW_JS
    try:
        working_sw = _read(sw_path)
    except FileNotFoundError:
        # A checkout with no GUI service worker has nothing to gate; one where the
        # rest of the static tree is present means sw.js moved, which is an error.
        names = _tracked_names() or []
        if any(rel.startswith(_SW_STATIC + "/") for rel in names):
            return [f"{_SW_JS}: missing, but {_SW_STATIC}/ still ships assets - the PWA "
                    "cache-derivation gate is pointed at a file that no longer exists "
                    "and just checked NOTHING. Update _SW_JS in this script to the new "
                    "path (and web.py's route, which reads the same file)."]
        # Falls through on no output (a checkout with no GUI) and on a failed git
        # call (REPO is not a git tree). main() already fails loud on a tree git
        # cannot enumerate.
        return []
    except OSError as e:
        return [f"{_SW_JS}: exists but could not be read ({e}) - the PWA "
                "cache-derivation gate could not run."]

    shell = _sw_shell_files(working_sw)
    working_cache = _sw_cache_version(working_sw)
    if not shell:
        return [f"{_SW_JS}: could not parse the SHELL precache array (expected "
                '`const SHELL = [ "/asset", ... ];`). The PWA cache-derivation gate '
                "reads it to check precache coverage, so it just checked NOTHING. "
                "Restore that format or update _sw_shell_files in this script."]
    if working_cache is None:
        return [f"{_SW_JS}: could not parse the CACHE constant (expected "
                '`const CACHE = "...";`). localm/plugins/gui/web.py\'s GET /sw.js '
                "route substitutes this line's value on every request - if it cannot "
                "find it either, every client gets a 500 instead of the service "
                "worker. Restore that format or update _sw_cache_version in this "
                "script AND SW_CACHE_LINE_RE in web.py together."]

    return _sw_shell_coverage_problems(shell, sw_path.parent)


def _sw_shell_coverage_problems(shell: set[str], static_root: Path) -> list[str]:
    """SHELL must name real files, and must name every shell module - sw.js promises
    "every app/* and pages/* module", plus every i18n/*.json language catalog. A SHELL
    entry with no file behind it is silently dropped at install time
    (Promise.allSettled), and a module missing from SHELL is not precached at all, so
    the installed PWA cannot open it offline."""
    problems = []
    for url_path in sorted(shell):
        if not _is_file(static_root / url_path.lstrip("/")):
            problems.append(
                f"{_SW_JS}: SHELL precaches {url_path!r}, but no such file exists under "
                f"{_SW_STATIC}/ - install() drops it silently (Promise.allSettled). Fix "
                "the path or remove the entry.")
    for glob in _SW_SHELL_MODULE_GLOBS:
        folder, suffix = (static_root / glob).parent, Path(glob).suffix
        for mod in sorted(static_root.glob(glob) if _COMMIT is None else
                          (p for p in _commit_paths(folder)
                           if p.parent == folder and p.suffix == suffix)):
            url = "/" + mod.relative_to(static_root).as_posix()
            if url not in shell:
                problems.append(
                    f"{_SW_STATIC}{url}: ships but is NOT listed in {_SW_JS}'s SHELL, "
                    "which promises every app/* and pages/* module and every i18n "
                    "catalog - so it is never precached and the installed PWA cannot "
                    "open it offline. Add it to SHELL.")
    return problems


def _install_hook() -> int:
    # Resolve the hooks dir through git: in a worktree .git is a FILE pointing at
    # the main checkout, so REPO/".git"/"hooks" does not exist. --git-common-dir
    # gives the shared .git for both a normal checkout and a worktree.
    base = REPO / ".git"
    try:
        # Decode the checkout path as UTF-8 rather than by locale codepage.
        out = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=REPO,
                             capture_output=True, text=True, encoding="utf-8",
                             timeout=30)
        if out.returncode == 0 and out.stdout.strip():
            base = Path(out.stdout.strip())
            if not base.is_absolute():
                base = (REPO / base).resolve()
    except (OSError, subprocess.SubprocessError):
        pass        # fall back to REPO/.git below; the is_dir() check reports it
    hook = base / "hooks" / "pre-push"
    if not hook.parent.is_dir():
        print(f"No hooks directory found at {hook.parent}.", file=sys.stderr)
        return 1
    looked_in = _git("rev-parse", "--git-path", "hooks")
    if looked_in is not None and looked_in.returncode == 0 and (
            REPO / looked_in.stdout.strip()).resolve() != hook.parent.resolve():
        print(f"core.hooksPath is set: git looks for hooks in {looked_in.stdout.strip()} and "
              f"would never run {hook}. Nothing was changed.", file=sys.stderr)
        return 1
    if hook.exists() and not _is_our_hook(hook):
        print(f"{hook} is there already and is not this project's; nothing was changed.",
              file=sys.stderr)
        return 1
    # Run this project's own interpreter, never a bare PATH `python`: on Windows a
    # bare `python` hits the Store app-execution alias.
    #
    # Resolved from the git COMMON dir's parent, not --show-toplevel: in a worktree
    # --show-toplevel is the worktree, which has no .venv of its own. Every path is
    # derived at hook run time. A branch whose script does not know --push is checked by
    # the script of the main checkout, or by its own, which then checks everything.
    hook.write_text(
        "#!/bin/sh\n"
        '# Lines of git: <local ref> <local id> <remote ref> <remote id>\n'
        'lines=$(cat)\n'
        '# Nothing to upload, or only deletions.\n'
        "printf '%s\\n' \"$lines\" | grep -Eqv '^$|^\\(delete\\) ' || exit 0\n"
        'root=$(git rev-parse --show-toplevel)\n'
        'main=$(cd "$(git rev-parse --git-common-dir)/.." 2>/dev/null && pwd) || main=$root\n'
        'script=$root/scripts/check_hygiene.py\n'
        """grep -qs '"--push"' "$script" || ! grep -qs '"--push"' "$main/scripts/check_hygiene.py" ||\n"""
        '    script=$main/scripts/check_hygiene.py\n'
        'check() {\n'
        "    printf '%s\\n' \"$lines\" | \"$1\" \"$script\" --jobs 2 --push\n"
        '    exit $?\n'
        '}\n'
        'for py in "$main/.venv/Scripts/python.exe" "$main/.venv/bin/python" \\\n'
        '          "$root/.venv/Scripts/python.exe" "$root/.venv/bin/python"; do\n'
        '    [ -x "$py" ] && check "$py"\n'
        'done\n'
        '# No venv yet (a fresh clone before setup): fall back to PATH.\n'
        'for py in python3 python; do\n'
        '    command -v "$py" >/dev/null 2>&1 && check "$py"\n'
        'done\n'
        'echo "pre-push: no usable Python found (tried this project\'s .venv, then'
        ' python3/python on PATH)." >&2\n'
        'echo "Run setup, or reinstall the hook with:'
        '  <venv-python> scripts/check_hygiene.py --install-hook" >&2\n'
        'exit 1\n',
        encoding="utf-8", newline="\n",
    )
    try:
        hook.chmod(0o755)
    except OSError:
        pass
    print(f"Installed pre-push hook at {hook}")
    old, aside = hook.with_name("pre-commit"), hook.with_name("pre-commit.old")
    if old.exists() and _is_our_hook(old) and not aside.exists():
        old.rename(aside)
        print(f"Renamed {old} to {aside.name}: the check runs before an upload now, not at "
              "every commit.")
    return 0


def _is_our_hook(hook: Path) -> bool:
    return "check_hygiene.py --install-hook" in hook.read_text(encoding="utf-8", errors="replace")


# ---- check 7: no module-level import cycles between packages ---------------
#
# Flags mutual dependencies in the module-level import graph. Function-local
# imports are not counted: they are the intended way to break a cycle here.
#
# "MODULE-LEVEL" means "runs during import", not "unindented". A ``def``/``async
# def`` body is deferred; a module-level ``if``/``try``/``with``/``for``/``while``/
# ``match``/``class`` body is not, so all of those are walked (both branches of an
# ``if``/``try``, the ``else`` of a loop, every ``match`` case, a class body),
# while ``def`` bodies nested inside any of them are still skipped. An
# ``if TYPE_CHECKING:`` body is excluded (that guard is False at runtime) and its
# ``else`` branch is walked.
#
# RELATIVE IMPORTS (``from . import x``, ``from ..config import y``, ...) are
# resolved to their absolute ``localm.x.y`` target the way Python does at runtime,
# anchored on the importing module's ``__package__``.
#
# Granularity is the top-level unit under localm/ (the package name, or the module
# name for a top-level .py). Intra-package cycles are out of scope.


def _import_unit(module: str) -> str:
    """The top-level unit under ``localm`` that *module* belongs to."""
    parts = module.split(".")
    return parts[1] if len(parts) > 1 else "<root>"


def _is_localm_module(name: str) -> bool:
    """True for ``localm`` and ``localm.<anything>``; False for a foreign package
    that merely shares the prefix (``localm_llama_runtime``)."""
    return name == "localm" or name.startswith("localm.")


def _units_on_disk(pkg_root: Path) -> set[str]:
    """Top-level units under *pkg_root*: a top-level module other than
    ``__init__.py``, or a directory with a ``.py`` file anywhere beneath it
    (with or without ``__init__.py``: a namespace package imports too). With
    _COMMIT set, its units and those of the working folder."""
    units: set[str] = set()
    if _COMMIT is not None:
        units = _layering_units(pkg_root, _commit_paths(pkg_root))
        if not pkg_root.is_dir():
            return units
    units |= {p.stem for p in pkg_root.glob("*.py") if p.name != "__init__.py"}
    units |= {p.name for p in pkg_root.iterdir()
              if p.is_dir() and p.name != "__pycache__" and any(p.rglob("*.py"))}
    return units


def _import_targets(node: ast.stmt, own_module: str, is_package: bool,
                    units: set[str]) -> list[str]:
    """Absolute ``localm...`` modules that import statement *node* names.
    ``from localm import x`` names the unit ``x`` when ``x`` is a unit on disk
    and the package root otherwise."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names if _is_localm_module(a.name)]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level == 0:
        module = node.module
    else:
        module = _resolve_relative_import(node, own_module, is_package)
    if module is None or not _is_localm_module(module):
        return []
    if module == "localm":
        return [f"localm.{a.name}" if a.name in units else "localm"
                for a in node.names]
    return [module]


def _module_name(path: Path, pkg_root: Path) -> str:
    rel = path.relative_to(pkg_root).as_posix()[: -len(".py")]
    if rel == "__init__":
        rel = ""
    elif rel.endswith("/__init__"):
        rel = rel[: -len("/__init__")]
    return "localm" + ("." + rel.replace("/", ".") if rel else "")


def _is_type_checking_guard(test: ast.expr) -> bool:
    """True for ``if TYPE_CHECKING:`` or ``if typing.TYPE_CHECKING:`` - the
    conventional name either way, never True at runtime, so the body never
    executes."""
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


def _type_checking_branches(test: ast.expr) -> tuple[bool, bool]:
    """``(body can run, else can run)`` for an ``if`` whose test involves
    ``TYPE_CHECKING``: ``if TYPE_CHECKING:`` and ``if TYPE_CHECKING and x:``
    never run their body; ``if not TYPE_CHECKING:`` always does and never runs
    its ``else``. Any other test can run either branch."""
    if _is_type_checking_guard(test):
        return False, True
    if (isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And)
            and any(_is_type_checking_guard(v) for v in test.values)):
        return False, True
    if (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
            and _is_type_checking_guard(test.operand)):
        return True, False
    return True, True


def _eager_module_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """Statements in *body* that run EAGERLY at module-import time: direct
    statements plus, recursively, anything inside a module-level ``if``/
    ``elif``/``else``, ``try``/``except``/``else``/``finally``, ``with``,
    ``for``/``while`` (body and ``else``), ``match`` case or ``class`` body.
    Both branches of an ``if``/``try`` are included - either can run depending
    on the runtime condition or exception. ``def``/``async def`` bodies are
    never recursed into (deferred, regardless of what encloses them). A branch
    that ``TYPE_CHECKING`` makes unreachable at runtime is skipped (see
    ``_type_checking_branches``)."""
    out: list[ast.stmt] = []
    for stmt in body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            out.append(stmt)
        elif isinstance(stmt, ast.If):
            body_runs, else_runs = _type_checking_branches(stmt.test)
            if body_runs:
                out.extend(_eager_module_statements(stmt.body))
            if else_runs:
                out.extend(_eager_module_statements(stmt.orelse))
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            out.extend(_eager_module_statements(stmt.body))
            for handler in stmt.handlers:
                out.extend(_eager_module_statements(handler.body))
            out.extend(_eager_module_statements(stmt.orelse))
            out.extend(_eager_module_statements(stmt.finalbody))
        elif isinstance(stmt, (ast.With, ast.AsyncWith, ast.ClassDef)):
            out.extend(_eager_module_statements(stmt.body))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            out.extend(_eager_module_statements(stmt.body))
            out.extend(_eager_module_statements(stmt.orelse))
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                out.extend(_eager_module_statements(case.body))
        # def/async def: deferred; do not recurse.
    return out


def _resolve_relative_import(node: ast.ImportFrom, own_module: str,
                              is_package: bool) -> str | None:
    """The absolute ``localm...`` module a relative ``ImportFrom`` resolves to,
    mirroring ``importlib._bootstrap._resolve_name``: a level-N import is
    anchored at the importing module's ``__package__``, then walked up (N-1)
    more components. ``__package__`` for a package's ``__init__.py`` IS the
    package's own name; for a plain module it is the module's PARENT - one
    relative level shallower inside an ``__init__.py`` than in a sibling
    module of that same package.

    None when the level walks past *own_module*'s own components (an invalid
    relative import that would fail at runtime with "attempted relative
    import beyond top-level package")."""
    package = own_module if is_package else own_module.rsplit(".", 1)[0]
    parts = package.split(".")
    if node.level > len(parts):
        return None
    base = ".".join(parts[: len(parts) - node.level + 1])
    if not base:
        return None
    return f"{base}.{node.module}" if node.module else base


def _module_level_import_edges(pkg_root: Path, only: set[Path] | None = None
                               ) -> dict[str, dict[str, str]]:
    """unit -> {imported unit: "file:line of one eager import that creates it"}, of the
    files in *only* when given.

    A parse failure is REPORTED by the caller, never skipped: treating an
    unreadable file as edge-free would let a cycle hide behind a syntax error."""
    edges: dict[str, dict[str, str]] = {}
    units = _units_on_disk(pkg_root)
    for path in sorted(pkg_root.rglob("*.py") if _COMMIT is None else
                       (p for p in _commit_paths(pkg_root) if p.suffix == ".py")):
        if only is not None and path not in only:
            continue
        own_module = _module_name(path, pkg_root)
        unit = _import_unit(own_module)
        is_package = path.name == "__init__.py"
        try:
            tree = ast.parse(_read(path, errors="replace"))
        except SyntaxError as e:
            edges.setdefault(unit, {})["<unparseable>"] = f"{path}: {e}"
            continue
        for node in _eager_module_statements(tree.body):
            for target in _import_targets(node, own_module, is_package, units):
                other = _import_unit(target)
                if other != unit:
                    rel = path.relative_to(REPO).as_posix()
                    edges.setdefault(unit, {}).setdefault(
                        other, f"{rel}:{node.lineno}")
    return edges


def _strongly_connected(edges: dict[str, dict[str, str]]) -> list[list[str]]:
    """Tarjan's SCC, iterative so a deep graph cannot blow the recursion limit."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    result: list[list[str]] = []
    counter = 0
    nodes = sorted(set(edges) | {v for d in edges.values() for v in d})
    for root in nodes:
        if root in index:
            continue
        work: list[tuple[str, list[str]]] = [(root, sorted(edges.get(root, {})))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            node, pending = work[-1]
            if pending:
                nxt = pending.pop(0)
                if nxt not in index:
                    index[nxt] = low[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, sorted(edges.get(nxt, {}))))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                component = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    component.append(w)
                    if w == node:
                        break
                result.append(component)
    return result


def _import_cycle_violations() -> list[str]:
    """Module-level import cycles between top-level units under localm/."""
    pkg_root = REPO / "localm"
    if not _is_dir(pkg_root):
        return []          # not a localm checkout; other gates report that
    edges = _module_level_import_edges(pkg_root)
    problems = [f"could not parse {detail}"
                for targets in edges.values()
                for other, detail in targets.items() if other == "<unparseable>"]
    for component in _strongly_connected(edges):
        if len(component) < 2:
            continue
        members = set(component)
        involved = sorted(
            f"{u} -> {v} ({edges[u][v]})"
            for u in component for v in edges.get(u, {}) if v in members)
        problems.append(
            "module-level import cycle between localm packages: "
            + " <-> ".join(sorted(component))
            + "\n      closed by: " + "\n                 ".join(involved)
            + "\n      Break it by moving the shared code to a lower unit both can "
              "import (a dependency-free leaf usually belongs at the root), NOT by "
              "deferring the import into a function - that hides the cycle rather "
              "than removing it.")
    return problems


# ---- check 8: no console.print reaching an isolated child process ----------
#
# localm isolates crash-prone native calls into a spawned child
# (multiprocessing.get_context("spawn").Process). A child must never call
# console.print; it returns facts as data and the parent renders them.
#
# This catches console.print(...) call sites, a static property of the code. It
# does NOT catch a debug-mode log record (logger.info/.warning/.debug, or
# _dbg.info/.warning) reaching the terminal through debuglog.py's console-mirror
# handler, because whether that record is mirrored depends on runtime state
# (whether attach_child_logging()'s _add_console_handler() ran in this process).
# A new debug-mode-visible write from inside a child must be wrapped in
# debuglog.suppress_console_mirror() or routed through return data instead.
#
# THE MODULE LIST is every module reachable (transitively, including
# function-local imports) from one of the four isolated-child entry points (GGUF
# chat, embedder, whisper/STT, HF-transformers), traced through each runner's own
# _runner_main/_worker_main. Hand-maintained, not derived from the import graph.
_CHILD_PROCESS_MODULES: tuple[str, ...] = (
    # GGUF chat backend (localm/inference/backends/llamacpp/_runner.py::_runner_entry)
    "localm/inference/backends/llamacpp/_runner.py",
    "localm/inference/backends/llamacpp/_worker.py",
    "localm/inference/backends/llamacpp/llama.py",
    "localm/inference/backends/llamacpp/_loader.py",
    "localm/inference/backends/llamacpp/_api.py",
    "localm/inference/backends/llamacpp/_abi.py",
    "localm/inference/backends/llamacpp/_structs.py",
    "localm/inference/backends/llamacpp/mtmd.py",
    "localm/inference/backends/llamacpp/_sizing.py",
    "localm/inference/backends/base.py",
    # GGUF embedder (localm/inference/_embedder_runner.py::_runner_main)
    "localm/inference/_embedder_runner.py",
    "localm/inference/embedder.py",
    # Whisper/STT worker (localm/voice.py::_worker_main, self-contained)
    "localm/voice.py",
    # HuggingFace-transformers backend (localm/inference/backends/_hf_runner.py::_runner_entry)
    "localm/inference/backends/_hf_runner.py",
    "localm/inference/backends/_hf_worker.py",
    # Shared by more than one of the above.
    "localm/debuglog.py",
    "localm/_mp_spawn.py",
    "localm/textnorm.py",
    "localm/inference/media.py",
    "localm/discover.py",
    "localm/model_manager/gguf.py",
    "localm/model_meta.py",
    "localm/gpu_usage.py",
    "localm/config.py",
    "localm/vram.py",
)

# file -> {ClassName.method_name or bare function name} permitted to call
# console.print despite the module being on the child-process list above.
# _sizing.py's VramSizingMixin is inherited by both a parent-side proxy
# (GgufBackend/IsolatedEmbedder, the only callers of these) and the
# child-side GgufWorker; GgufWorker only reaches _check_context_fit, which logs
# instead of printing. localm/inference/backends/gguf.py is the sole caller of
# each (_placement_gpu_layers through _effective_gpu_layers), before
# _load_native's ModelRunner().spawn_and_load(...), _say_ctx_window after it.
_CHILD_PROCESS_CONSOLE_PRINT_ALLOWLIST: dict[str, frozenset[str]] = {
    "localm/inference/backends/llamacpp/_sizing.py": frozenset({
        "VramSizingMixin._check_vram",
        "VramSizingMixin._effective_gpu_layers",
        "VramSizingMixin._placement_gpu_layers",
        "VramSizingMixin._say_ctx_window",
    }),
}


class _ConsolePrintFinder(ast.NodeVisitor):
    """Collects (lineno, dotted qualname) for every ``console.print(...)`` call
    in a module, tracking class/function nesting to build the qualname. Matches
    on the literal name ``console`` (this codebase's one spelling for the shared
    rich Console - see localm/console.py); it walks the syntax and does not
    resolve the symbol."""

    def __init__(self) -> None:
        self.hits: list[tuple[int, str]] = []
        self._stack: list[str] = []

    def _qualname(self) -> str:
        return ".".join(self._stack) if self._stack else "<module level>"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._stack.append(node.name)
        self.generic_visit(node)
        self._stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._stack.append(node.name)
        self.generic_visit(node)
        self._stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if (isinstance(func, ast.Attribute) and func.attr == "print"
                and isinstance(func.value, ast.Name) and func.value.id == "console"):
            self.hits.append((node.lineno, self._qualname()))
        self.generic_visit(node)


def _child_process_console_print_violations(only: set[Path] | None = None) -> list[str]:
    """console.print(...) call sites in a child-process module (see the block
    comment above), of the files in *only* when given, that are not covered by the
    allowlist. A parse failure is reported, never skipped."""
    problems: list[str] = []
    for rel in _CHILD_PROCESS_MODULES:
        path = REPO / rel
        if only is not None and path not in only:
            continue
        if not _is_file(path):
            if _is_dir(REPO / "localm"):
                problems.append(f"{rel}: named in _CHILD_PROCESS_MODULES and not there "
                                "(renamed or removed?); correct the list")
            continue
        try:
            tree = ast.parse(_read(path, errors="replace"))
        except SyntaxError as e:
            problems.append(f"could not parse {rel}: {e}")
            continue
        finder = _ConsolePrintFinder()
        finder.visit(tree)
        allowed = _CHILD_PROCESS_CONSOLE_PRINT_ALLOWLIST.get(rel, frozenset())
        for lineno, qualname in finder.hits:
            if qualname in allowed:
                continue
            problems.append(
                f"{rel}:{lineno}: console.print(...) in {qualname} - this module "
                "runs inside an isolated child process (see check 8's block "
                "comment above); a child must report facts as return data and "
                "let the PARENT render them, never print directly. If this "
                "call is genuinely parent-side (e.g. it always runs before "
                "the child spawns), add it to "
                "_CHILD_PROCESS_CONSOLE_PRINT_ALLOWLIST with a verified reason. "
                "(Note: this check only catches console.print - a debug-mode "
                "logger.*/_dbg.* call that reaches the terminal via "
                "debuglog.py's console mirror is a real, separate way to hit "
                "the same bug and this check cannot see it; see check 8's "
                "block comment 'KNOWN LIMIT' paragraph.)")
    return problems


# ---- check 9: module-level imports never go UP the declared layering -------
#
# docs/layering.toml lists the tiers top to bottom and places every top-level
# unit under localm/ in exactly one of them. A module-level import may target
# only a unit in a LOWER tier. Units that share a tier are peers and do not
# import each other at module level. The package's own __init__ sits below every
# tier; it may import only _ROOT_IMPORTS: procs, and procs_repair, which repairs
# procs when it cannot be imported, and debuglog, which logs when that repair cannot
# be loaded; each imports nothing of localm at module level.
# Function-local imports are not counted, as in check 7.
#
# A tier carries exactly the keys name, role and units. An unknown key, a
# repeated tier name, a unit placed twice, a placed unit that is not on disk and
# an on-disk unit that is not placed each fail.

_LAYERING_MAP = "docs/layering.toml"
_LAYERING_TIER_KEYS = {"name", "role", "units"}
_ROOT_IMPORTS = ("procs", "procs_repair", "debuglog")


def _layering_tiers(text: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
    """Parse the layering map: ``([(tier name, units), ...] top to bottom,
    problems)``. Any problem yields an EMPTY tier list."""
    try:
        import tomllib
    except ImportError:
        return [], ["tomllib is unavailable (Python 3.11+ is required); the "
                    "layering map was not read"]
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        return [], [f"not valid TOML: {e}"]
    if set(data) != {"tier"} or not isinstance(data["tier"], list) or not data["tier"]:
        return [], ["expected a non-empty [[tier]] list and nothing else at the "
                    f"top level (got {sorted(data)})"]
    tiers: list[tuple[str, list[str]]] = []
    problems: list[str] = []
    seen_names: set[str] = set()
    seen_units: set[str] = set()
    for i, tier in enumerate(data["tier"], start=1):
        if not isinstance(tier, dict) or set(tier) != _LAYERING_TIER_KEYS:
            got = sorted(tier) if isinstance(tier, dict) else type(tier).__name__
            problems.append(f"tier #{i} must carry exactly the keys name, role, "
                            f"units (got {got})")
            continue
        name, role, units = tier["name"], tier["role"], tier["units"]
        if not isinstance(name, str) or not name:
            problems.append(f"tier #{i}: name must be a non-empty string")
            continue
        if name in seen_names:
            problems.append(f"tier {name!r} is declared twice")
            continue
        seen_names.add(name)
        if not isinstance(role, str) or not role:
            problems.append(f"tier {name!r}: role must be a non-empty string")
        if (not isinstance(units, list) or not units
                or not all(isinstance(u, str) and u for u in units)):
            problems.append(f"tier {name!r}: units must be a non-empty list of "
                            "unit names")
            continue
        for u in units:
            if u in seen_units:
                problems.append(f"unit {u!r} is placed twice (again in tier {name!r})")
            seen_units.add(u)
        tiers.append((name, list(units)))
    return ([], problems) if problems else (tiers, [])


def _tracked_localm_files(pkg_root: Path) -> list[Path] | None:
    """Every git-tracked file under *pkg_root*, with no directory filtered out.
    None when git cannot answer (no checkout, no git) or tracks nothing there."""
    if _COMMIT is not None:
        return _commit_paths(pkg_root) or None
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--", pkg_root.name],
                             cwd=REPO, capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None
    files = [REPO / rel for rel in out.decode("utf-8").split("\0") if rel]
    return files or None


def _layering_units(pkg_root: Path, tracked: list[Path] | None) -> set[str]:
    """The units the map must place: from the tracked file list when given
    (a generated, untracked module is not one), else from disk. A directory
    counts when any tracked ``.py`` sits beneath it, ``__init__.py`` or not."""
    if tracked is None:
        return _units_on_disk(pkg_root)
    units: set[str] = set()
    for path in tracked:
        if path.suffix != ".py":
            continue
        try:
            parts = path.relative_to(pkg_root).parts
        except ValueError:
            continue
        if len(parts) == 1:
            if path.name != "__init__.py":
                units.add(path.stem)
        elif len(parts) >= 2:
            units.add(parts[0])
    return units


def _import_direction_violations(tracked: list[Path] | None = None,
                                 only: set[Path] | None = None) -> list[str]:
    """Module-level imports that go up the declared layering or between peers,
    and a layering map that is malformed, incomplete, stale or duplicated.

    *tracked* is the file list the unit inventory is taken from; None means
    the unfiltered git-tracked files under localm/, or the disk when git cannot
    answer. An untracked top-level unit's own imports are not judged (a
    module inside a tracked unit is walked whether tracked or not); a placed
    unit that imports an untracked one is. With *only*, the imports of these files."""
    pkg_root = REPO / "localm"
    if not _is_dir(pkg_root):
        return []          # not a localm checkout; other gates report that
    if tracked is None:
        tracked = _tracked_localm_files(pkg_root)
    map_path = REPO / _LAYERING_MAP
    try:
        text = _read(map_path)
    except OSError as e:
        return [f"{_LAYERING_MAP} could not be read ({e}); the import-direction "
                "check did not run"]
    tiers, problems = _layering_tiers(text)
    if problems:
        return [f"{_LAYERING_MAP}: {p}" for p in problems]
    names = [name for name, _ in tiers]
    index = {u: i for i, (_, units) in enumerate(tiers) for u in units}
    root_index = len(tiers)
    present = _layering_units(pkg_root, tracked)
    for u in sorted(present - set(index)):
        problems.append(
            f"localm/{u} is not placed in {_LAYERING_MAP}; every top-level unit "
            "under localm/ sits in exactly one tier")
    for u in sorted(set(index) - present):
        problems.append(
            f"{_LAYERING_MAP} places {u!r}, which is not a unit under localm/ "
            "(renamed or removed?); drop or correct the entry")
    edges = _module_level_import_edges(pkg_root, only)
    for u in sorted(edges):
        for v, loc in sorted(edges[u].items()):
            if v == "<unparseable>":
                problems.append(f"could not parse {loc}")
                continue
            if u == "<root>" and v in _ROOT_IMPORTS:
                for w, at in sorted(edges.get(v, {}).items()):
                    problems.append(
                        f"{v}, which the package root imports, imports {w} ({at}); it "
                        "runs before anything else of localm and imports none of it")
                continue
            if v == "<root>":
                continue
            if u != "<root>" and u not in index:
                continue
            iu = root_index if u == "<root>" else index[u]
            iv = index.get(v)
            if iv is None:
                if v not in present:
                    problems.append(
                        f"module-level import of an unplaced unit: {u} -> {v} ({loc})"
                        f"\n      localm/{v} is not tracked and not in {_LAYERING_MAP}; "
                        "import a generated or local-only module inside a function, "
                        "never at module level")
                continue
            if iv > iu:
                continue
            if iv == iu:
                problems.append(
                    f"module-level import between peers: {u} -> {v} ({loc})"
                    f"\n      both sit in tier {names[iu]!r} of {_LAYERING_MAP}; peers "
                    f"never import each other at module level. If {u} genuinely "
                    f"depends on {v}, {u} belongs in a higher tier.")
            else:
                where = ("the package root" if u == "<root>"
                         else f"tier {names[iu]!r}")
                problems.append(
                    f"module-level import goes UP the declared layering: {u} -> {v} "
                    f"({loc})\n      {u} sits in {where}, {v} in tier {names[iv]!r} "
                    f"above it ({_LAYERING_MAP}). Move the shared code down to a "
                    "unit both can import, or re-tier in the map and say why in the "
                    "pull request. Deferring the import into a function hides it "
                    "from this check; do that only to break a genuine import cycle.")
    return problems


# ---- check 12 and 13: deferred up-imports and first-party plugin imports ----
#
# Check 12 counts the function-local imports that check 9 does not judge: an
# import inside a function body that goes UP the layering or between peers.
# Check 13 counts every import (module-level or function-local) of
# localm.plugins.builtin.<name> from a file outside localm/plugins/builtin/<name>/.
# Both are compared with .github/hygiene-import-baseline.json: a count above its
# baseline (or a pair the baseline does not list) fails, and a count below its
# baseline fails until the baseline is lowered, so the numbers only go down.
# `python scripts/check_hygiene.py --write-import-baseline` rewrites the file
# from the tree. Imports through importlib or __import__ are not seen.

_IMPORT_BASELINE = ".github/hygiene-import-baseline.json"
_IMPORT_BASELINE_KEYS = ("deferred_up_imports", "builtin_plugin_imports")
_BUILTIN_PLUGINS = "localm.plugins.builtin"


def _runtime_import_nodes(body: list[ast.stmt]) -> list[ast.stmt]:
    """Every import statement in *body* at any depth, function bodies included,
    except one inside a branch that ``TYPE_CHECKING`` makes unreachable."""
    out: list[ast.stmt] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out.append(node)
            return
        if isinstance(node, ast.If):
            body_runs, else_runs = _type_checking_branches(node.test)
            for child in (node.body if body_runs else []):
                visit(child)
            for child in (node.orelse if else_runs else []):
                visit(child)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in body:
        visit(stmt)
    return out


def _builtin_plugin_targets(node: ast.stmt, own_module: str, is_package: bool,
                            units: set[str]) -> list[str]:
    """First-party plugin names that import statement *node* reaches:
    ``localm.plugins.builtin.<name>...`` and
    ``from localm.plugins.builtin import <name>``."""
    names: list[str] = []
    prefix = _BUILTIN_PLUGINS + "."
    for target in _import_targets(node, own_module, is_package, units):
        if target.startswith(prefix):
            names.append(target[len(prefix):].split(".")[0])
        elif target == _BUILTIN_PLUGINS and isinstance(node, ast.ImportFrom):
            names.extend(a.name for a in node.names if a.name != "*")
    return names


def _import_counts(only: set[Path] | None = None) -> tuple[dict[str, dict[str, int]], list[str]]:
    """``({baseline key: {pair: count}}, problems)`` for checks 12 and 13 over
    the tracked ``localm/`` tree, or its files in *only*. A pair in ``deferred_up_imports`` is
    ``"<unit> -> <unit>"``; in ``builtin_plugin_imports`` it is
    ``"<file> -> <plugin>"``. A layering map that cannot be read is a problem,
    and check 12 then counts nothing."""
    counts: dict[str, dict[str, int]] = {k: {} for k in _IMPORT_BASELINE_KEYS}
    problems: list[str] = []
    pkg_root = REPO / "localm"
    if not _is_dir(pkg_root):
        return counts, problems
    index: dict[str, int] = {}
    root_index = 0
    try:
        text = _read(REPO / _LAYERING_MAP)
    except OSError as e:
        problems.append(f"{_LAYERING_MAP} could not be read ({e}); check 12 "
                        "did not run")
    else:
        tiers, map_problems = _layering_tiers(text)
        if map_problems:
            problems.append(f"{_LAYERING_MAP} is malformed; check 12 did not run")
        index = {u: i for i, (_, us) in enumerate(tiers) for u in us}
        root_index = len(tiers)
    tracked = _tracked_localm_files(pkg_root)
    if tracked is None:
        paths = sorted(pkg_root.rglob("*.py"))
    else:
        paths = sorted(p for p in tracked if p.suffix == ".py")
    units = _units_on_disk(pkg_root)
    for path in paths:
        if only is not None and path not in only:
            continue
        own_module = _module_name(path, pkg_root)
        unit = _import_unit(own_module)
        is_package = path.name == "__init__.py"
        rel = path.relative_to(REPO).as_posix()
        try:
            tree = ast.parse(_read(path, errors="replace"))
        except (SyntaxError, OSError) as e:
            problems.append(f"could not parse {rel}: {e}")
            continue
        eager = {id(n) for n in _eager_module_statements(tree.body)}
        own_plugin = None
        if own_module.startswith(_BUILTIN_PLUGINS + "."):
            own_plugin = own_module[len(_BUILTIN_PLUGINS) + 1:].split(".")[0]
        for node in _runtime_import_nodes(tree.body):
            for plugin in _builtin_plugin_targets(node, own_module, is_package, units):
                if plugin != own_plugin:
                    key = f"{rel} -> {plugin}"
                    bucket = counts["builtin_plugin_imports"]
                    bucket[key] = bucket.get(key, 0) + 1
            if id(node) in eager or not index:
                continue
            iu = root_index if unit == "<root>" else index.get(unit)
            if iu is None:
                continue
            for target in _import_targets(node, own_module, is_package, units):
                other = _import_unit(target)
                iv = index.get(other)
                if other == unit or iv is None or iv > iu:
                    continue
                key = f"{unit} -> {other}"
                bucket = counts["deferred_up_imports"]
                bucket[key] = bucket.get(key, 0) + 1
    return counts, problems


def _read_import_baseline() -> tuple[dict[str, dict[str, int]] | None, str | None]:
    """``(baseline, None)`` or ``(None, problem)``."""
    path = REPO / _IMPORT_BASELINE
    try:
        data = json.loads(_read(path))
    except OSError as e:
        return None, f"{_IMPORT_BASELINE} could not be read ({e})"
    except ValueError as e:
        return None, f"{_IMPORT_BASELINE} is not valid JSON ({e})"
    if not isinstance(data, dict) or set(data) != set(_IMPORT_BASELINE_KEYS):
        return None, (f"{_IMPORT_BASELINE} must hold exactly the keys "
                      f"{', '.join(_IMPORT_BASELINE_KEYS)}")
    for key in _IMPORT_BASELINE_KEYS:
        section = data[key]
        if not isinstance(section, dict) or not all(
                isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
                and v > 0 for k, v in section.items()):
            return None, (f"{_IMPORT_BASELINE}: {key} must map each pair to a "
                          "positive integer count")
    return data, None


def _import_baseline_violations() -> list[str]:
    """Checks 12 and 13: counts above or below the committed baseline."""
    if not _is_dir(REPO / "localm"):
        return []
    counts, problems = _import_counts()
    baseline, problem = _read_import_baseline()
    if problem:
        return problems + [problem + "; checks 12 and 13 did not run"]
    what = {
        "deferred_up_imports":
            "function-local import goes UP the declared layering or between peers",
        "builtin_plugin_imports":
            "import of a first-party plugin from outside its own folder",
    }
    for key in _IMPORT_BASELINE_KEYS:
        have, allowed = counts[key], baseline[key]
        for pair in sorted(set(have) | set(allowed)):
            n, cap = have.get(pair, 0), allowed.get(pair, 0)
            if n > cap:
                problems.append(
                    f"{what[key]}: {pair} ({n}, baseline {cap} in {_IMPORT_BASELINE})"
                    "\n      import through a lower unit or the plugin's public "
                    "surface instead; the baseline only goes down")
            elif n < cap:
                problems.append(
                    f"{_IMPORT_BASELINE} is stale: {key} {pair!r} is {n}, baseline "
                    f"{cap}; lower it (python scripts/check_hygiene.py "
                    "--write-import-baseline)")
    return problems


def _write_import_baseline() -> int:
    counts, problems = _import_counts()
    if problems:
        for p in problems:
            print("  " + p, file=sys.stderr)
        print("Import baseline NOT written.", file=sys.stderr)
        return 1
    data = {k: dict(sorted(counts[k].items())) for k in _IMPORT_BASELINE_KEYS}
    path = REPO / _IMPORT_BASELINE
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    total = {k: sum(v.values()) for k, v in data.items()}
    print(f"Wrote {_IMPORT_BASELINE}: {total}")
    return 0


# ---- check 10: a test never reads a JSON key a route cannot produce ---------
#
# For every route whose handler builds its JSON response from dict literals
# (a CLOSED shape), each test assertion that reads a top-level key from that
# route's response must name a key the handler can return. A handler whose
# response is built any other way (a value returned from another module, a
# pydantic model, a file or stream, a dict merged from a non-literal) has an
# OPEN shape and is not judged. "detail" and "errors" are allowed for every
# route.
#
# On the test side a response is recognised through a straight-line chain in
# one function: a name bound to `<anything>.get|post|put|delete|patch(<path>)`,
# a name bound to `.json()` of such a value, or the chain written inline. The
# path may be a literal, an f-string, or a concatenation; a formatted part
# bound to a literal in the same function is substituted, any other formatted
# part matches one path segment, and a path whose first part is not a literal
# is not resolved. Only a first-level string subscript read (`body["k"]`) and a
# positive `"k" in body` test are judged; `.get("k")`, `"k" not in body`, a
# write (`body["k"] = v`), a name shadowed by a comprehension or lambda, and a
# `with pytest.raises(...)` body are not. A path matching a route or a router
# prefix the test file registers itself is skipped for that file, a route
# matched by two templates is skipped, a read is skipped when the function
# mentions a helper the route's keys came from, and a line carrying the
# `hygiene-ok` marker is skipped like check 3.

_JSON_ROUTE_METHODS = {"get", "post", "put", "delete", "patch"}
_JSON_ROUTE_ALWAYS_KEYS = {"detail", "errors"}
_JSON_ROUTE_SEGMENT = "\x00"
_JSON_ROUTE_DECORATOR = re.compile(r"@\w+\.(get|post|put|delete|patch)\(")


class _OpenShape(Exception):
    """Raised inside the handler walk when a response shape cannot be read."""


def _dict_literal_keys(node: ast.AST) -> set[str]:
    """Top-level string keys of a dict literal; _OpenShape for any other node,
    a non-string key, or a ** spread."""
    if not isinstance(node, ast.Dict):
        raise _OpenShape
    keys: set[str] = set()
    for k in node.keys:
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
            raise _OpenShape
        keys.add(k.value)
    return keys


def _is_json_response_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id == "JSONResponse") or \
        (isinstance(f, ast.Attribute) and f.attr == "JSONResponse")


def _json_response_content(call: ast.Call) -> ast.AST:
    """The content argument of a JSONResponse(...) call."""
    for kw in call.keywords:
        if kw.arg == "content":
            return kw.value
        if kw.arg is None:
            raise _OpenShape
    if call.args:
        return call.args[0]
    raise _OpenShape


def _same_module_helper_keys(call: ast.AST, index: dict, seen: frozenset,
                             helpers: set) -> set[str]:
    """Keys returned by a helper called as a plain name and defined exactly once
    in the same module; _OpenShape otherwise or on a recursive call. The
    helper's name is added to *helpers*."""
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
        raise _OpenShape
    defs = index.get(call.func.id) or []
    if len(defs) != 1 or call.func.id in seen:
        raise _OpenShape
    keys = _route_json_keys(defs[0], index, seen | {call.func.id}, helpers)
    if keys is None:
        raise _OpenShape
    helpers.add(call.func.id)
    return keys


def _route_json_keys(fn, index: dict, seen: frozenset = frozenset(),
                     helpers: set | None = None) -> set[str] | None:
    """The union of top-level keys over every return of *fn*, or None when the
    shape is open.

    A local name assigned a dict literal (or a JSONResponse of one) is tracked
    through `name["k"] = v`, `name.update({...})`, `name.update(k=v)`,
    `name.update(helper())` for a same-module helper, and `name.setdefault("k",
    ...)`, each as a statement of its own. Every other use of the name (a read
    inside an expression, an argument to a call, an alias, `|=`, `del`, a
    method not listed, a mention inside a nested function, lambda or class)
    makes the shape open, as does a non-literal assignment and a return of
    anything but a tracked name, a dict literal, a JSONResponse of either, or a
    same-module helper call. Same-module helpers whose keys were folded in are
    added to *helpers*."""
    helpers = set() if helpers is None else helpers
    tracked: dict = {}
    returns: list[ast.Return] = []
    closure_names: set[str] = set()
    for nested in ast.walk(fn):
        if nested is not fn and isinstance(
                nested, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            closure_names.update(n.id for n in ast.walk(nested) if isinstance(n, ast.Name))

    def open_uses(st: ast.AST, allowed: set[int]) -> None:
        for node in ast.walk(st):
            if (isinstance(node, ast.Name) and tracked.get(node.id) is not None
                    and id(node) not in allowed):
                tracked[node.id] = None

    def note_assign(st: ast.AST, target: ast.AST, value: ast.AST) -> None:
        if isinstance(target, ast.Name):
            open_uses(value, set())
            try:
                if _is_json_response_call(value):
                    value = _json_response_content(value)
                tracked[target.id] = _dict_literal_keys(value)
            except _OpenShape:
                tracked[target.id] = None
            if target.id in closure_names:
                tracked[target.id] = None
        elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
              and tracked.get(target.value.id) is not None
              and isinstance(target.slice, ast.Constant)
              and isinstance(target.slice.value, str)):
            open_uses(st, {id(target.value)})
            if tracked.get(target.value.id) is not None:
                tracked[target.value.id].add(target.slice.value)
        else:
            open_uses(st, set())

    def note_method_call(st: ast.AST, c: ast.Call) -> None:
        f = c.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and tracked.get(f.value.id) is not None):
            open_uses(st, set())
            return
        name = f.value.id
        open_uses(st, {id(f.value)})
        if tracked.get(name) is None:
            return
        if f.attr == "update" and len(c.args) == 1 and not c.keywords:
            try:
                tracked[name] |= _dict_literal_keys(c.args[0])
            except _OpenShape:
                try:
                    tracked[name] |= _same_module_helper_keys(c.args[0], index, seen, helpers)
                except _OpenShape:
                    tracked[name] = None
        elif f.attr == "update" and not c.args and all(kw.arg for kw in c.keywords):
            tracked[name] |= {kw.arg for kw in c.keywords}
        elif (f.attr == "setdefault" and c.args and isinstance(c.args[0], ast.Constant)
              and isinstance(c.args[0].value, str)):
            tracked[name].add(c.args[0].value)
        else:
            tracked[name] = None

    def walk(stmts) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(st, ast.Return):
                returns.append(st)
                v = st.value
                if _is_json_response_call(v):
                    v = _json_response_content_or_none(v)
                open_uses(st, {id(v)} if isinstance(v, ast.Name) else set())
            elif isinstance(st, ast.Assign) and len(st.targets) == 1:
                note_assign(st, st.targets[0], st.value)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                note_assign(st, st.target, st.value)
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                note_method_call(st, st.value)
            else:
                open_uses(_statement_head(st), set())
            for field in ("body", "orelse", "finalbody"):
                sub = getattr(st, field, None)
                if isinstance(sub, list):
                    walk(sub)
            for h in getattr(st, "handlers", ()):
                walk(h.body)
            for case in getattr(st, "cases", ()):
                walk(case.body)

    walk(fn.body)
    if not returns:
        return None
    keys: set[str] = set()
    try:
        for r in returns:
            v = r.value
            if v is None:
                raise _OpenShape
            if _is_json_response_call(v):
                v = _json_response_content(v)
            if isinstance(v, ast.Name):
                got = tracked.get(v.id)
                if got is None:
                    raise _OpenShape
                keys |= got
            elif isinstance(v, ast.Dict):
                keys |= _dict_literal_keys(v)
            else:
                keys |= _same_module_helper_keys(v, index, seen, helpers)
    except _OpenShape:
        return None
    return keys


def _json_response_content_or_none(call: ast.Call) -> ast.AST | None:
    try:
        return _json_response_content(call)
    except _OpenShape:
        return None


def _route_template_regex(template: str) -> re.Pattern[str]:
    """A regex matching a concrete path for a FastAPI path template: `{name}`
    matches one segment, `{name:path}` the rest of the path."""
    out = "^"
    for part in re.split(r"(\{[^}]*\})", template):
        if part.startswith("{"):
            out += ".+" if part.endswith(":path}") else "[^/]+"
        else:
            out += re.escape(part)
    return re.compile(out + "$")


def _decorated_route(dec: ast.AST) -> tuple[str, str, bool] | None:
    """(METHOD, path template, opened) for an `@x.get("/path", ...)`-shaped
    decorator with a literal path, else None. *opened* is True when the
    decorator carries response_model or response_class."""
    if not (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute)
            and dec.func.attr in _JSON_ROUTE_METHODS and dec.args):
        return None
    p = dec.args[0]
    if not (isinstance(p, ast.Constant) and isinstance(p.value, str)
            and p.value.startswith("/")):
        return None
    opened = any(kw.arg in ("response_model", "response_class") for kw in dec.keywords)
    return dec.func.attr.upper(), p.value, opened


def _collect_json_routes(files: list[Path]) -> dict:
    """{(METHOD, template): [(relative path, lineno, handler name, keys,
    helpers)]} over every decorated handler in *files*; keys is None for an
    open shape, helpers the same-module helper names its keys came from."""
    routes: dict = {}
    for py in files:
        try:
            source = _read(py)
            if not _JSON_ROUTE_DECORATOR.search(source):
                continue
            tree = ast.parse(source, filename=str(py))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        index: dict = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                index.setdefault(node.name, []).append(node)
        rel = py.relative_to(REPO).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                found = _decorated_route(dec)
                if found is None:
                    continue
                method, template, opened = found
                helpers: set = set()
                keys = None if opened else _route_json_keys(node, index, helpers=helpers)
                routes.setdefault((method, template), []).append(
                    (rel, node.lineno, node.name, keys, helpers))
    return routes


def _own_route_paths(tree: ast.AST) -> set[str]:
    """Literal paths a test file registers on an app of its own: a route
    decorator, an `add_api_route("/p", ...)` call, or `app.get("/p")(fn)`."""
    paths: set[str] = set()

    def literal(call: ast.Call) -> str | None:
        if (isinstance(call.func, ast.Attribute) and call.args
                and isinstance(call.args[0], ast.Constant)
                and isinstance(call.args[0].value, str)
                and call.args[0].value.startswith("/")):
            return call.args[0].value
        return None

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and (p := literal(dec)):
                    paths.add(p)
        elif isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("add_api_route", "add_route", "api_route")
                    and (p := literal(node))) or isinstance(node.func, ast.Call) and (p := literal(node.func)):
                paths.add(p)
    return paths


def _path_text(node: ast.AST, strings: dict) -> str | None:
    """A path expression as text: a literal, an f-string, or a concatenation,
    with a name bound in *strings* substituted and every other non-literal part
    replaced by one placeholder segment; None when the node is not
    string-shaped."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
            elif isinstance(v, ast.FormattedValue) and isinstance(v.value, ast.Name):
                parts.append(strings.get(v.value.id, _JSON_ROUTE_SEGMENT))
            else:
                parts.append(_JSON_ROUTE_SEGMENT)
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _path_text(node.left, strings)
        right = _path_text(node.right, strings)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.Name):
        return strings.get(node.id, _JSON_ROUTE_SEGMENT)
    return _JSON_ROUTE_SEGMENT


def _request_path(text: str) -> str | None:
    """The request path of *text*: the query string dropped and a scheme and
    host stripped; None unless the remainder starts with '/'. A text starting
    with a placeholder (a base URL that is not a literal) is None."""
    text = text.split("?", 1)[0]
    if "://" in text:
        text = text.split("://", 1)[1]
        text = text[text.find("/"):] if "/" in text else ""
    return text if text.startswith("/") else None


def _request_call(call: ast.Call, strings: dict) -> tuple[str, str] | None:
    """(METHOD, path) for `<x>.get|post|...(<path>, ...)`, else None."""
    if not (isinstance(call.func, ast.Attribute) and call.func.attr in _JSON_ROUTE_METHODS
            and call.args):
        return None
    text = _path_text(call.args[0], strings)
    path = _request_path(text) if text is not None else None
    return None if path is None else (call.func.attr.upper(), path)


def _unwrap_await(node: ast.AST) -> ast.AST:
    return node.value if isinstance(node, ast.Await) else node


def _is_raises_block(st: ast.AST) -> bool:
    return isinstance(st, (ast.With, ast.AsyncWith)) and any(
        isinstance(it.context_expr, ast.Call)
        and isinstance(it.context_expr.func, ast.Attribute)
        and it.context_expr.func.attr == "raises" for it in st.items)


def _shadowed_names(node: ast.AST) -> set[str]:
    """Names bound by a comprehension target or a lambda parameter anywhere
    inside *node*."""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.comprehension):
            names.update(n.id for n in ast.walk(sub.target) if isinstance(n, ast.Name))
        elif isinstance(sub, ast.Lambda):
            args = sub.args
            names.update(a.arg for a in args.args + args.posonlyargs + args.kwonlyargs)
            if args.vararg:
                names.add(args.vararg.arg)
            if args.kwarg:
                names.add(args.kwarg.arg)
    return names


def _mentioned_names(node: ast.AST) -> set[str]:
    """Every string constant and attribute name inside *node*, plus the last
    dotted segment of each string constant."""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            names.add(sub.value)
            names.add(sub.value.rsplit(".", 1)[-1])
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
    return names


class _JsonKeyReads:
    """Walks one test function in source order and reports every top-level
    key read from a response whose route is known.

    *resolve(method, path)* returns (template, closed key set, helper names)
    for the matching route, or None when the route is unknown, ambiguous or
    open. *is_own(path)* says whether the test file serves the path itself.
    *mentioned* holds the string constants and attribute names of the function;
    a read is skipped when one of them names a helper the route's keys came
    from. *report(lineno, key, shapes)* receives each read of a key absent from
    every candidate shape, *shapes* being a list of (method, path, template,
    keys)."""

    def __init__(self, resolve, is_own, mentioned: set[str], report) -> None:
        self.resolve = resolve
        self.is_own = is_own
        self.mentioned = mentioned
        self.report = report
        self.responses: dict = {}     # name -> set of (METHOD, path)
        self.bodies: dict = {}        # name -> set of (METHOD, path)
        self.strings: dict = {}       # name -> path text

    def _routes_of_body(self, node: ast.AST) -> set | None:
        node = _unwrap_await(node)
        if isinstance(node, ast.Name):
            return self.bodies.get(node.id)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "json" and not node.args):
            recv = _unwrap_await(node.func.value)
            if isinstance(recv, ast.Name):
                return self.responses.get(recv.id)
            if isinstance(recv, ast.Call):
                found = _request_call(recv, self.strings)
                return {found} if found else None
        return None

    def _check(self, key: str, routes: set, lineno: int) -> None:
        if key in _JSON_ROUTE_ALWAYS_KEYS:
            return
        shapes = []
        for method, path in routes:
            if self.is_own(path):
                return
            found = self.resolve(method, path)
            if found is None or found[2] & self.mentioned:
                return
            shapes.append((method, path, found[0], found[1]))
        if shapes and not any(key in keys for _, _, _, keys in shapes):
            self.report(lineno, key, shapes)

    def _reads(self, node: ast.AST) -> None:
        shadowed = _shadowed_names(node)

        def bound(expr: ast.AST) -> set | None:
            base = _unwrap_await(expr)
            if isinstance(base, ast.Name) and base.id in shadowed:
                return None
            return self._routes_of_body(expr)

        for sub in ast.walk(node):
            if (isinstance(sub, ast.Subscript) and isinstance(sub.ctx, ast.Load)
                    and isinstance(sub.slice, ast.Constant)
                    and isinstance(sub.slice.value, str)):
                routes = bound(sub.value)
                if routes:
                    self._check(sub.slice.value, routes, sub.lineno)
            elif (isinstance(sub, ast.Compare) and len(sub.ops) == 1
                  and isinstance(sub.ops[0], ast.In)
                  and isinstance(sub.left, ast.Constant) and isinstance(sub.left.value, str)):
                routes = bound(sub.comparators[0])
                if routes:
                    self._check(sub.left.value, routes, sub.lineno)

    def _bind(self, target: ast.AST, value: ast.AST) -> None:
        if not isinstance(target, ast.Name):
            return
        name = target.id
        value = _unwrap_await(value)
        text = response = body = None
        if isinstance(value, (ast.Constant, ast.JoinedStr, ast.BinOp)):
            text = _path_text(value, self.strings)
        elif isinstance(value, ast.Call):
            response = _request_call(value, self.strings)
            if response is None:
                body = self._routes_of_body(value)
        for env in (self.responses, self.bodies, self.strings):
            env.pop(name, None)
        if text is not None:
            self.strings[name] = text
        elif response is not None:
            self.responses[name] = {response}
        elif body:
            self.bodies[name] = body

    def _snapshot(self) -> tuple:
        return dict(self.responses), dict(self.bodies), dict(self.strings)

    def _restore(self, saved: tuple) -> None:
        self.responses, self.bodies, self.strings = (dict(saved[0]), dict(saved[1]),
                                                     dict(saved[2]))

    def _merge(self, other: tuple) -> None:
        for env, saved in ((self.responses, other[0]), (self.bodies, other[1])):
            for name, routes in saved.items():
                env[name] = env.get(name, set()) | routes
        for name in set(self.strings) | set(other[2]):
            if self.strings.get(name) != other[2].get(name):
                self.strings.pop(name, None)

    def walk(self, stmts) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) \
                    or _is_raises_block(st):
                continue
            self._reads(_statement_head(st))
            if isinstance(st, ast.Assign) and len(st.targets) == 1:
                self._bind(st.targets[0], st.value)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                self._bind(st.target, st.value)
            if isinstance(st, ast.If):
                before = self._snapshot()
                self.walk(st.body)
                taken = self._snapshot()
                self._restore(before)
                self.walk(st.orelse)
                self._merge(taken)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                before = self._snapshot()
                self.walk(st.body)
                self.walk(st.orelse)
                self._merge(before)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                self.walk(st.body)
            elif isinstance(st, (ast.Try, ast.TryStar)):
                before = self._snapshot()
                self.walk(st.body)
                for h in st.handlers:
                    self.walk(h.body)
                self.walk(st.orelse)
                self.walk(st.finalbody)
                self._merge(before)
            elif isinstance(st, ast.Match):
                before = self._snapshot()
                for case in st.cases:
                    self.walk(case.body)
                self._merge(before)


def _statement_head(st: ast.AST) -> ast.AST:
    """The part of a statement evaluated before any nested body: the whole
    statement for a simple one, the test / iterable / subject / context
    expressions for a compound one."""
    if isinstance(st, (ast.If, ast.While)):
        return st.test
    if isinstance(st, (ast.For, ast.AsyncFor)):
        return st.iter
    if isinstance(st, (ast.With, ast.AsyncWith)):
        return ast.Module(body=[ast.Expr(it.context_expr) for it in st.items], type_ignores=[])
    if isinstance(st, ast.Match):
        return st.subject
    if isinstance(st, (ast.Try, ast.TryStar)):
        return ast.Module(body=[], type_ignores=[])
    return st


def _own_route_matcher(tree: ast.AST):
    """A predicate over request paths for the routes a test file serves
    itself: the templates of `_own_route_paths` and every prefix given to an
    `APIRouter(prefix=...)` call."""
    templates = [_route_template_regex(t) for t in _own_route_paths(tree)]
    prefixes: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "APIRouter"):
            for kw in node.keywords:
                if (kw.arg == "prefix" and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str) and kw.value.value):
                    prefixes.append(kw.value.value)

    def is_own(path: str) -> bool:
        return any(rx.match(path) for rx in templates) or \
            any(path.startswith(p) for p in prefixes)

    return is_own


def _response_key_violations(tracked: list[Path]) -> list[str]:
    """Reads, in tracked test files, of a top-level JSON key that the matching
    route's closed response shape never produces."""
    pkg_root = REPO / "localm"
    tests_root = REPO / "tests"
    if not _is_dir(pkg_root) or not _is_dir(tests_root):
        return []
    def under(root: Path) -> list[Path]:
        return [p for p in tracked if p.suffix == ".py" and root in p.parents]
    routes = _collect_json_routes(under(pkg_root))
    compiled = [(method, template, _route_template_regex(template), handlers)
                for (method, template), handlers in routes.items()]

    def resolve(method: str, path: str) -> tuple[str, set[str], set[str]] | None:
        matches = [(t, hs) for m, t, rx, hs in compiled if m == method and rx.match(path)]
        if len(matches) != 1:
            return None
        template, handlers = matches[0]
        keys: set[str] = set()
        helpers: set[str] = set()
        for _, _, _, handler_keys, handler_helpers in handlers:
            if handler_keys is None:
                return None
            keys |= handler_keys
            helpers |= handler_helpers
        return template, keys, helpers

    problems: list[str] = []
    for py in sorted(under(tests_root)):
        try:
            source = _read(py)
            if ".json(" not in source:
                continue
            tree = ast.parse(source, filename=str(py))
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        lines = source.splitlines()
        rel = py.relative_to(REPO).as_posix()
        is_own = _own_route_matcher(tree)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            def report(lineno: int, key: str, shapes, fn=node.name, lines=lines, rel=rel) -> None:
                if lineno - 1 < len(lines) and "hygiene-ok" in lines[lineno - 1]:
                    return
                method, path, _, _ = shapes[0]
                path = path.replace(_JSON_ROUTE_SEGMENT, "{...}")
                handlers = [h for m, _, t, _ in shapes for h in routes[(m, t)]]
                keys = sorted(set().union(*(k for _, _, _, k in shapes)))
                problems.append(
                    f"{rel}:{lineno} ({fn}) reads key {key!r} from the JSON of "
                    f"{method} {path}, which never produces it\n      "
                    + "; ".join(f"{r}:{ln} {name}" for r, ln, name, _, _ in handlers)
                    + f" can return only: {', '.join(keys) if keys else '(no keys)'}."
                    " Update the assertion, or the route.")

            _JsonKeyReads(resolve, is_own, _mentioned_names(node), report).walk(node.body)
    return problems


def _strict_env() -> bool:
    """CI-style escalation knob: LOCALM_HYGIENE_STRICT set to anything but a
    recognized OFF value behaves like passing --strict (an env knob because a CI
    step or a hook cannot always edit the command line it invokes).

    "off" is in the off-set alongside 0/false/no. Anything unrecognized means ON,
    so a typo fails toward MORE checking, never less."""
    return os.environ.get("LOCALM_HYGIENE_STRICT", "").strip().lower() not in (
        "", "0", "false", "no", "off")


# Files and directories that must never be published. .gitignore only stops an
# UNTRACKED file being added, so this is a TRACKED-state check: it asks git what is
# in the index, which is what decides what reaches GitHub.
_NEVER_TRACKED = (
    "AGENTS.md",
    "CLAUDE.md",
    "RELEASE.md",
    "release-manifest.toml",
    "scripts/codeql/",
    "scripts/tier2_gpu_split/",
)


def _never_tracked_violations() -> list[str]:
    """Fail if anything in _NEVER_TRACKED is tracked by git.

    Uses `git ls-files` directly, not the filtered _tracked_files() list, which
    drops binaries and _SKIP_DIRS; the question here is only "is it in the index".
    """
    tracked = _tracked_names()
    if tracked is None:
        # Distinguish "nothing tracked" (benign) from "could not ask": a
        # publication gate that cannot see the index does not pass.
        return ["could not run 'git ls-files' to verify no internal file is "
                "tracked - this gate cannot be assumed clean, so it fails"]
    out = []
    for entry in _NEVER_TRACKED:
        if entry.endswith("/"):
            hits = [p for p in tracked if p.startswith(entry)]
        else:
            hits = [p for p in tracked if p == entry]
        for h in sorted(hits):
            out.append(
                f"{h}: internal file is TRACKED and would be published to "
                f"GitHub. It is in .gitignore, but .gitignore does not untrack "
                f"something already in the index. Run: git rm --cached '{h}'")
    return out


def _read_or_none(rel: str) -> str | None:
    try:
        return _read(REPO / rel)
    except (OSError, UnicodeDecodeError):
        return None


def _release_manifest_gate() -> tuple[list[str], list[str]]:
    """Run the full release-manifest gate (check_manifest.check_manifest()) and
    return (failures, warnings).

    scripts/check_manifest.py is itself gitignored, so it is ABSENT from a fresh CI
    checkout and from most external contributors' clones. When it cannot be
    imported this returns a WARNING (escalated to a failure only under
    --strict/LOCALM_HYGIENE_STRICT=1), never a silent skip."""
    try:
        # Path(__file__).parent, not the module-level REPO global: check_manifest.py
        # lives next to this file regardless of what tree is under test, while REPO
        # is monkeypatched to a scratch tmp_path by tests.
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import check_manifest as cm
    except ModuleNotFoundError:
        # The file is absent, the common case.
        return [], [
            "release-manifest gate SKIPPED: scripts/check_manifest.py is not present "
            "in this checkout. Expected on CI and most external clones - it is "
            "intentionally gitignored. This checkout's hygiene "
            "pass does NOT mean the release-manifest classification is clean; run "
            "'python scripts/check_manifest.py' by hand on a checkout that has it "
            "(e.g. the maintainer's own) before cutting a release."]
    except ImportError as e:
        # The file is present but failed to import (a broken internal import, a
        # syntax-level import error, a half-finished edit). Reported separately from
        # absence: the gate cannot run.
        return [], [
            "release-manifest gate COULD NOT RUN: scripts/check_manifest.py IS "
            f"present but failed to import ({type(e).__name__}: {e}). This is NOT "
            "the expected gitignored-and-absent case - the checker is there and "
            "broken, so the release-manifest classification is UNCHECKED. Fix the "
            "import before cutting a release."]
    if _COMMIT is None:
        return list(cm.check_manifest()), []
    from_disk = cm.tracked_files, cm._read_member
    cm.tracked_files = lambda repo: _tracked_names()
    cm._read_member = lambda repo: _read_or_none
    try:
        return list(cm.check_manifest()), []
    finally:
        cm.tracked_files, cm._read_member = from_disk


# ---- check 11: CodeQL barrier accessors are imported absolutely -----------
# The path-injection barriers in .github/codeql/extensions/ are models-as-data
# rows. CodeQL applies them only to a call reached through an absolute import
# (``from localm.config import load_registry``, ``import localm.model_manager as
# _mm``); a relative import of the same name leaves its calls outside the barrier.
_CODEQL_BARRIER_NAMES = frozenset({
    "load_registry", "update_registry", "_is_valid_plugin_name", "_check_plugin_name",
    "confined_name", "confined_file",
})
# Barriers only as storekit's: another module may name a function of its own the same.
_CODEQL_STOREKIT_BARRIERS = frozenset({"read_json", "read_json_checked", "read_json_state"})


def _codeql_barrier_import_violations(files: list[Path]) -> list[str]:
    """``rel:line`` problems for each call under localm/ to a barrier accessor
    bound by a relative import: ``from ..config import load_registry`` then
    ``load_registry()``, or ``from .. import config`` then
    ``config.load_registry()``. A relative import that is never called (a
    package re-export) is not a problem."""
    problems = []
    localm_root = REPO / "localm"
    for path in files:
        if path.suffix != ".py" or localm_root not in path.parents:
            continue
        rel = path.relative_to(REPO).as_posix()
        try:
            tree = ast.parse(_read(path), filename=rel)
        except (UnicodeDecodeError, OSError, SyntaxError) as e:
            problems.append(
                f"{rel}: could not read/parse to check CodeQL barrier imports "
                f"({type(e).__name__}: {e}) - not checked.")
            continue
        relative_names: dict[str, str] = {}   # local name -> imported name
        storekit_reads: dict[str, str] = {}   # the same, for storekit's read functions
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                from_storekit = (node.module or "").split(".")[-1] == "storekit"
                for imp in node.names:
                    local = imp.asname or imp.name
                    relative_names[local] = imp.name
                    if from_storekit and imp.name in _CODEQL_STOREKIT_BARRIERS:
                        storekit_reads[local] = imp.name
        if not relative_names:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            called = None
            if isinstance(func, ast.Name) and \
                    relative_names.get(func.id) in _CODEQL_BARRIER_NAMES:
                called = relative_names[func.id]
            elif isinstance(func, ast.Name) and func.id in storekit_reads:
                called = storekit_reads[func.id]
            elif isinstance(func, ast.Attribute) and func.attr in _CODEQL_STOREKIT_BARRIERS \
                    and isinstance(func.value, ast.Name) \
                    and relative_names.get(func.value.id) == "storekit":
                called = func.attr
            elif isinstance(func, ast.Attribute) and func.attr in _CODEQL_BARRIER_NAMES \
                    and isinstance(func.value, ast.Name) \
                    and func.value.id in relative_names:
                called = func.attr
            if called:
                problems.append(
                    f"{rel}:{node.lineno}: calls {called}() through a relative "
                    f"import - import it absolutely (from localm... import "
                    f"{called}) so the CodeQL path-injection barrier in "
                    f".github/codeql/extensions/ applies to this call")
    return problems


def _scan_all(files: list[Path]) -> list[str]:
    return [p for f in files for p in _scan(f)]


# ---- check 13: a child Python takes no module from the folder it starts in ----
#
# Python puts the working folder first on sys.path for -m and -c, so a package
# lying there runs instead of the installed one. A launch in a shipped file is
# built by localm/selfcmd.py, or carries -P or -I itself. The files below start a
# Python without either; the count is pinned, so a new launch in one is refused.
_CHILD_START_BY_HAND = {
    "hatch_build.py": (1, "its child runs in the install folder"),
    "installer/gui.py": (9, "setup runs these in the install folder, some before localm is installed"),
    "localm.bat": (1, "runs after pushd into the install folder"),
    "localm/plugins/coder/predone_checks.py": (2, "runs the user's tool on the user's project"),
    "localm/plugins/coder/pycheck.py": (1, "its flags variable holds -I"),
    "localm/plugins/coder/tools/shell.py": (2, "runs the user's tests, which import from their folder"),
    "localm/selfcmd.py": (1, "its -c code takes the working folder off the path itself"),
    "localm/updater_runtime.py": (1, "the tail of a probe's command line that is matched, not run"),
    "setup.bat": (28, "setup changes into the install folder first"),
    "setup.sh": (29, "setup changes into the install folder first"),
}
# Modules that localm runs with -m for itself.
_OWN_CHILD_MODULES = frozenset({"localm", "pip", "venv", "playwright"})
# Names that mark the first element of a sequence as a Python interpreter.
_PYTHON_MARKS = ("python", "exe", "interpreter", "program", "branded")
_SHIPPED_PY_SCRIPTS = frozenset({
    "launcher.pyw", "hatch_build.py", "localm.py", "scripts/crash_recovery_watchdog.py",
    "scripts/report_issue.py", "scripts/rollback_update.py", "scripts/update_gate.pyw",
    "scripts/update_watchdog.py", "scripts/verify_release.py"})
_SHELL_SUFFIXES = (".bat", ".cmd", ".sh", ".ps1")
# An interpreter word, its options, then -c or a -m run of a module of localm's own.
_SHELL_PY_START = re.compile(
    r"""(?:python[0-9.]*w?(?:\.exe)?|%(?:PY|PYBIN|CAND)%|\$\{?(?:PYBIN|PY|py|c)\}?|%~1)["']?"""
    r"""(?P<options>(?:[ \t]+(?!-c\b|-m\b)[-%][^ \t"']*(?:[ \t]+[0-9.]+)?)*)"""
    r"""[ \t]+(?:-c\b|-m[ \t]+(?:localm|pip|venv|playwright)\b)""")
_SAFE_PATH_OPTION = re.compile(r"(?<![\w-])-[PI]\b")


def unsafe_python_launches(tree) -> list[int]:
    """Line numbers of the list and tuple displays in *tree* that start a Python on
    ``-m <module>`` or ``-c <code>`` without ``-P`` or ``-I``: a module of localm's own after
    any first element, another module or code right after an interpreter, or a sequence
    that begins with the switch and is handed to an interpreter elsewhere."""
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 2:
            continue
        words = [e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None
                 for e in node.elts]
        if "-P" in words or "-I" in words:
            continue
        python = any(mark in ast.unparse(node.elts[0]).lower() for mark in _PYTHON_MARKS)
        for i, word in enumerate(words[:-1]):
            own = word == "-m" and (words[i + 1] or "").split(".")[0] in _OWN_CHILD_MODULES
            other = word == "-m" and python and i == 1
            code = word == "-c" and python and words[i - 1] != "sh"
            handed = (i == 0 and word == "-c" and isinstance(node.elts[1], ast.Name)
                      and node.elts[1].id.isupper())
            if own or other or code or handed:
                found.append(node.lineno)
                break
    return found


def unsafe_shell_launches(text: str) -> list[int]:
    """Line numbers of the lines of a shell or batch script that start a Python on ``-c`` or
    on a module of localm's own without ``-P`` or ``-I``. Comments and echoed text are
    left out."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        words = line.strip().lower()
        if words.startswith(("#", "rem ", "rem\t", "::", "echo", "say ", "info ",
                             "call :offer_report", "offer_report ")):
            continue
        hit = _SHELL_PY_START.search(line)
        if hit and not _SAFE_PATH_OPTION.search(hit.group("options")):
            found.append(number)
    return found


def _child_python_start_violations(tracked: list[Path]) -> list[str]:
    """Launches of a Python without -P or -I in shipped files, beyond the pinned ones."""
    found: dict[str, list[int]] = {}
    scanned: set[str] = set()
    for path in tracked:
        rel = path.relative_to(REPO).as_posix() if path.is_absolute() else path.as_posix()
        python = rel in _SHIPPED_PY_SCRIPTS or (
            rel.startswith(("localm/", "installer/")) and rel.endswith(".py"))
        shell = rel.endswith(_SHELL_SUFFIXES) and (
            "/" not in rel or rel.startswith(("docker/", "scripts/")))
        if not (python or shell) or not _is_file(REPO / rel):
            continue
        scanned.add(rel)
        text = _read(REPO / rel, errors="replace")
        if shell:
            lines = unsafe_shell_launches(text)
        else:
            try:
                lines = unsafe_python_launches(ast.parse(text))
            except SyntaxError as e:
                found[rel] = [e.lineno or 0]
                continue
        if lines:
            found[rel] = lines
    problems = []
    for rel, (count, _why) in sorted(_CHILD_START_BY_HAND.items()):
        if rel in scanned and len(found.get(rel, ())) < count:
            problems.append(f"{rel}: _CHILD_START_BY_HAND allows {count} launches without -P "
                            f"or -I and {len(found.get(rel, ()))} are there; lower the count")
    for rel, lines in sorted(found.items()):
        if len(lines) > _CHILD_START_BY_HAND.get(rel, (0, ""))[0]:
            problems.append(
                f"{rel}: line(s) {', '.join(map(str, lines))} start a Python on -m or -c "
                "without -P or -I, so a module lying in the working folder runs instead of "
                "the installed one. Build the command with localm.selfcmd, or add -P")
    return problems


# Every check main() runs, in the order it has always run them and prints their
# problems. The last one returns (failures, warnings); the others a problem list.
_CHECK_ORDER = (
    "_never_tracked_violations", "_scan_all", "_changelog_append_only",
    "_raw_accessor_violations", "_big_test_write_violations",
    "_sw_cache_derivation_violations", "_import_cycle_violations",
    "_import_direction_violations", "_import_baseline_violations",
    "_child_process_console_print_violations", "_response_key_violations",
    "_codeql_barrier_import_violations", "_child_python_start_violations",
    "_release_manifest_gate",
)

# The checks that each walk the whole tree, longest first so a worker pool starts
# the long poles early. True: the check takes the tracked file list.
_TREE_CHECKS = (
    ("_big_test_write_violations", True),
    ("_response_key_violations", True),
    ("_scan_all", True),
    ("_child_python_start_violations", True),
    ("_raw_accessor_violations", True),
    ("_codeql_barrier_import_violations", True),
    ("_import_baseline_violations", False),
    ("_import_direction_violations", False),
    ("_import_cycle_violations", False),
)


def _default_workers() -> int:
    """Half the logical CPUs, at most one per tree check."""
    return max(1, min(len(_TREE_CHECKS), (os.cpu_count() or 1) // 2))


def _parse_jobs(argv: list[str]) -> int | None | str:
    """--jobs N / --jobs=N as an int >= 1, None when absent, or an error text."""
    for i, arg in enumerate(argv):
        if arg == "--jobs" or arg.startswith("--jobs="):
            value = arg.partition("=")[2] if "=" in arg else (
                argv[i + 1] if i + 1 < len(argv) else "")
            if value.isascii() and value.isdigit() and int(value) >= 1:
                return int(value)
            return f"--jobs needs a whole number of at least 1, got {value!r}"
    return None


def _captured(fn, args: tuple) -> tuple:
    """Run fn(*args) with its stderr (a parser's SyntaxWarning, say) held back, so
    the caller can write it out in check order. Returns (stderr text, result,
    exception or None, formatted traceback or None)."""
    import contextlib
    import io
    import traceback
    buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf):
            result = fn(*args)
    except Exception as e:
        return buf.getvalue(), None, e, traceback.format_exc()
    return buf.getvalue(), result, None, None


def _run_check_in_worker(name: str, repo: str, args: tuple, commit: str | None = None) -> tuple:
    global REPO, _COMMIT
    REPO = Path(repo)
    if commit is not None and (_COMMIT is None or _COMMIT.commit != commit):
        _COMMIT = _CommitFiles(commit)
    return _captured(globals()[name], args)


def _run_checks(tracked: list[Path], workers: int) -> dict:
    """Every check in _CHECK_ORDER, as {name: result}.

    With workers above 1 the _TREE_CHECKS run in that many processes and the rest
    in this one meanwhile, each with its stderr held back; then, in _CHECK_ORDER,
    each check's stderr is written and the first check that raised re-raises. So
    the output, and which exception ends the run, are those of the one-by-one run.
    A worker pool that cannot start or breaks is named on stderr and the affected
    checks run here instead."""
    tree_args = {name: (tracked,) if takes_tracked else ()
                 for name, takes_tracked in _TREE_CHECKS}
    tree_args["_scan_all"] = (tracked + _left_out_files(),)

    def call(name: str):
        return globals()[name](*tree_args.get(name, ()))

    workers = min(workers, len(_TREE_CHECKS))
    if workers <= 1:
        return {name: call(name) for name in _CHECK_ORDER}
    futures = {}
    pool = None
    broken: type[BaseException] = RuntimeError
    try:
        from concurrent.futures import ProcessPoolExecutor
        from concurrent.futures.process import BrokenProcessPool
        broken = BrokenProcessPool
        pool = ProcessPoolExecutor(max_workers=workers)
        for name, _ in _TREE_CHECKS:
            futures[name] = pool.submit(_run_check_in_worker, name, str(REPO), tree_args[name],
                                        _COMMIT.commit if _COMMIT is not None else None)
    except (OSError, RuntimeError, ImportError, NotImplementedError, ValueError) as e:
        print(f"Hygiene: could not start worker processes ({type(e).__name__}: {e}); "
              "running the remaining checks in this process.", file=sys.stderr)
    found: dict = {}
    try:
        outcomes = {name: _captured(globals()[name], ())
                    for name in _CHECK_ORDER if name not in tree_args}
        for name in _CHECK_ORDER:
            if name in outcomes:
                outcome = outcomes[name]
            elif name in futures:
                try:
                    outcome = futures[name].result()
                except broken as e:
                    print(f"Hygiene: the worker pool broke while running {name} ({e}); "
                          "running it in this process.", file=sys.stderr)
                    found[name] = call(name)
                    continue
            else:
                found[name] = call(name)
                continue
            text, result, exc, tb = outcome
            sys.stderr.write(text)
            if exc is not None:
                if name in futures:
                    exc.add_note(f"Raised in a worker process by {name}:\n{tb}")
                raise exc
            found[name] = result
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    return found


# ---- --push: only what an upload changes -----------------------------------
# T is the uploaded commit, M its merge-base with origin/master. Without an M, or when
# this script differs between them, every check runs over the whole of T.
_SCRIPT = "scripts/check_hygiene.py"
_DIFF = ("diff-tree", "-r", "-c", "--root", "--no-renames", "--diff-filter=d")


def _added(*args: str, given: str = "") -> list[tuple[str, str, str]]:
    """(commit, path, added lines) for each file the commits in *args*, or in *given*
    with --stdin, add lines to. The commit is empty without --stdin. A merge adds what
    none of its parents has; of a file with a NUL byte, or one git calls binary, all."""
    def path(name: str) -> str:
        if name.startswith('"'):
            return ast.literal_eval("b" + name).decode("utf-8", "surrogateescape")
        return name.rstrip("\t")

    out = _git_text(*_DIFF, "-p", "-U0", "--text", *args, given=given)
    added: dict[tuple[str, str], list[str]] = {}
    commit, rel, body, parents, in_hunk = "", "", "", 1, False
    for line in out.split("\n"):
        if line.startswith("@@"):
            parents, in_hunk = len(line) - len(line.lstrip("@")) - 1, True
        elif in_hunk and line[:1] in ("+", "-", " ", "\\"):
            if line[:parents] == "+" * parents:
                added.setdefault((commit, rel), []).append(line[parents:])
        elif line.startswith("diff --"):
            in_hunk = False
            if line.startswith("diff --combined "):
                rel = path(line.removeprefix("diff --combined "))
                body = _git_text("cat-file", "blob", f"{commit}:{rel}")
                if "\0" in body:
                    added[commit, rel] = [body]
        elif line.startswith("+++ "):
            rel = path(line[4:])[2:]
        elif line == "Binary files differ":
            added[commit, rel] = [body]
        elif "--stdin" in args and re.fullmatch("[0-9a-f]{40,64}", line):
            commit, in_hunk = line, False
    return [(commit, rel, "\n".join(lines)) for (commit, rel), lines in added.items()]


def _in_commit(source: _CommitFiles, fn, *args):
    """fn(*args) with the files of *source*."""
    global _COMMIT
    before, _COMMIT = _COMMIT, source
    try:
        return fn(*args)
    finally:
        _COMMIT = before


def _route_shapes(path: Path) -> list[str]:
    """The routes in *path* without their line numbers; none when it is not there."""
    return sorted(repr((route, name, None if keys is None else sorted(keys), sorted(helpers)))
                  for route, handlers in _collect_json_routes([path]).items()
                  for _, _, name, keys, helpers in handlers)


def _paths_with(pattern: str, folder: str) -> list[Path]:
    """The .py files of _COMMIT under *folder* with a line that matches the extended
    regular expression *pattern*."""
    out = _git_text("grep", "--no-color", "-l", "-z", "-a", "-E", pattern, _COMMIT.commit, "--",
                    folder + "/*.py", none_found=1)
    names = [name.split(":", 1)[1] for name in out.split("\0") if name]
    return [REPO / name for name in names if _scannable(name)]


def _changed_route_reads(base: _CommitFiles, modules: set[Path], changed: set[Path]) -> list[str]:
    """Check 10 over the tests that differ, over all when the routes in *modules* do."""
    tests = _paths_with(r"\.json\(", "tests")
    if not any(_route_shapes(p) != _in_commit(base, _route_shapes, p) for p in modules):
        tests = [p for p in tests if p in changed]
    routes = _paths_with(r"@.*\.(get|post|put|delete|patch)\(", "localm") if tests else []
    return _response_key_violations(routes + tests)


def _changed_import_counts(base: _CommitFiles, changed: set[Path]) -> list[str]:
    """Checks 12 and 13: the counts of the files that differ have to change as the
    baseline does. Where they do not, all files are counted and decide."""
    counts, problems = _import_counts(changed)
    before, _ = _in_commit(base, _import_counts, changed)
    allowed, unread = _read_import_baseline()
    earlier, unread_before = _in_commit(base, _read_import_baseline)
    if not (problems or unread or unread_before) and all(
            counts[key].get(pair, 0) - before[key].get(pair, 0)
            == allowed[key].get(pair, 0) - earlier[key].get(pair, 0)
            for key in _IMPORT_BASELINE_KEYS
            for pair in {*counts[key], *before[key], *allowed[key], *earlier[key]}):
        return []
    return _import_baseline_violations()


def _check_changes(base: _CommitFiles) -> dict:
    """{check name: result} as _run_checks gives it, for what _COMMIT changes in *base*."""
    new, old = _COMMIT.blobs, base.blobs
    names = {rel for rel in new.keys() | old.keys() if new.get(rel) != old.get(rel)}
    changed = {REPO / rel for rel in names}
    files = [p for p in _tracked_files() if p in changed]
    localm = REPO / "localm"
    modules = {p for p in changed if p.suffix == ".py" and localm in p.parents}
    imports = bool(modules) or bool(names & {_LAYERING_MAP, _IMPORT_BASELINE})
    whole = _LAYERING_MAP in names or any(
        _import_unit(_module_name(p, localm)) in ("<root>", *_ROOT_IMPORTS) for p in modules)
    manifest = new.keys() != old.keys() or any(
        rel.lower().endswith((".md", ".gitignore")) for rel in names)
    return {
        "_never_tracked_violations": _never_tracked_violations(),
        "_scan_all": _scan_all(sorted({
            REPO / rel for _, rel, text in _added(base.commit, _COMMIT.commit)
            if _disclosed(text) or _scannable(rel) and (
                _EM_DASH in text or _EN_DASH in text or _ABS_PATH.search(text))})),
        "_changelog_append_only":
            _changelog_append_only() if names & {_CHANGELOG, "VERSION"} else [],
        "_raw_accessor_violations": _raw_accessor_violations(files),
        "_big_test_write_violations": _big_test_write_violations(files),
        "_sw_cache_derivation_violations":
            _sw_cache_derivation_violations()
            if any(rel.startswith(_SW_STATIC + "/") for rel in names) else [],
        # A circle has an import that goes up, which the next check names.
        "_import_cycle_violations": [],
        "_import_direction_violations":
            _import_direction_violations(None, None if whole else modules) if imports else [],
        "_import_baseline_violations":
            [] if not imports else _import_baseline_violations() if whole
            else _changed_import_counts(base, modules),
        "_child_process_console_print_violations":
            _child_process_console_print_violations(changed),
        "_response_key_violations": _changed_route_reads(base, modules, changed),
        "_codeql_barrier_import_violations": _codeql_barrier_import_violations(files),
        "_child_python_start_violations": _child_python_start_violations(files),
        "_release_manifest_gate": _release_manifest_gate() if manifest else ([], []),
    }


def _disclosed_in_message(obj: str) -> list[str]:
    """The patterns of check 2 in the message (or the names) of a commit or tag."""
    text = _COMMIT.read_blob(obj).decode("utf-8", "replace")
    return [f"its message: disclosure: {hit}" for hit in _disclosed(text)]


def _published_by_tag(obj: str) -> list[str]:
    """Check 2 over the message of the tag *obj* and of the tags it points at, down to
    _COMMIT. Empty when *obj* is the commit. Raises _GitFailed."""
    problems = []
    while obj != _COMMIT.commit:
        # object <id>, type <type>, tag <name>, tagger, an empty line, the message
        fields = _COMMIT.read_blob(obj).decode("utf-8", "replace").split("\n", 3)
        target, name = fields[0].split()[1], fields[2].removeprefix("tag ")
        problems += [f"tag {name}: {hit}\n      Make it anew without it: git tag -d {name}, "
                     f"git tag -a {name} {target[:9]}. Replace a real key."
                     for hit in _disclosed_in_message(obj)]
        obj = target
    return problems


def _published_by_commits(commits: str) -> list[str]:
    """Check 2 over the messages and the added lines, and the never-tracked list over
    the added names, of each of *commits*, one id a line. Raises _GitFailed."""
    found = [(where, hit) for where in commits.split() for hit in _disclosed_in_message(where)]
    found += [(where, f"{rel}: disclosure: {hit}")
              for where, rel, text in _added("--stdin", given=commits)
              for hit in _disclosed(text)]
    where = ""
    for entry in _git_text(*_DIFF, "--name-only", "-z", "--stdin", given=commits).split("\0"):
        if re.fullmatch("[0-9a-f]{40,64}", entry):
            where = entry
        elif any(entry.startswith(n) if n.endswith("/") else entry == n for n in _NEVER_TRACKED):
            found.append((where, f"{entry}: internal file"))
    problems = [f"commit {where[:9]}: {what}" for where, what in dict.fromkeys(found)]
    if problems:
        problems[-1] += (
            "\n      A later commit does not take it back. Make the commits that are not uploaded"
            f"\n      yet anew: git reset --soft {commits.split()[-1][:9]}~1, take it out, commit again."
            "\n      Replace a real key.")
    return problems


def _check_upload(lines: str, workers: int, strict: bool) -> int:
    """Check each commit named in *lines*, the input git gives a pre-push hook
    (``<local ref> <local id> <remote ref> <remote id>``). A deletion has nothing to
    check, and of a commit a branch of origin has already only its tag is new. 1 with a
    problem or when git cannot answer, else 0."""
    global _COMMIT
    result = 0
    uploads = {line.rsplit(" ", 3)[1]: line.rsplit(" ", 3)[0]
               for line in lines.splitlines() if line.strip()}
    for sent, name in uploads.items():
        if not sent.strip("0"):
            continue
        if len(uploads) > 1:
            print(f"Hygiene: {name}", flush=True)
        base = None
        try:
            _COMMIT = _CommitFiles(_git_text("rev-parse", "--verify", sent + "^{commit}").strip())
            new = _git_text("rev-list", _COMMIT.commit, "--not", "--remotes=origin")
            in_tag = _published_by_tag(sent)
            if not new:
                if in_tag:
                    nothing = {**dict.fromkeys(_CHECK_ORDER, []), "_release_manifest_gate": ([], [])}
                    result |= _verdict(nothing, strict, in_tag, False)
                continue
            tracked = _tracked_files()
            if not tracked:
                raise _GitFailed("it has no files")
            start = _git("merge-base", _COMMIT.commit, "origin/master")
            if start is not None and start.returncode == 0:
                base = _CommitFiles(start.stdout.strip())
            why = ("it has no common start with origin/master" if base is None else
                   "the branch changes the check itself"
                   if base.blobs.get(_SCRIPT) != _COMMIT.blobs.get(_SCRIPT) else "")
            if why:
                print(f"Hygiene: checking the whole tree of {sent[:9]}: {why}.", file=sys.stderr)
                found = _run_checks(tracked, workers)
            else:
                found = _check_changes(base)
            failures, warnings = found["_release_manifest_gate"]
            if failures and base is not None:
                # The manifest is no file of the commit and can be ahead of both.
                before = _in_commit(base, _release_manifest_gate)[0]
                found["_release_manifest_gate"] = [f for f in failures if f not in before], warnings
            changelog = base is None or base.blobs.get(_CHANGELOG) != _COMMIT.blobs.get(_CHANGELOG)
            result |= _verdict(found, strict, in_tag + _published_by_commits(new), changelog)
        except _GitFailed as e:
            print(f"Hygiene check FAILED: could not check {sent[:9]} ({e}); nothing is "
                  "uploaded.", file=sys.stderr)
            result = 1
        finally:
            for source in (base, _COMMIT):
                if source is not None:
                    source.close()
            _COMMIT = None
    return result


def main(argv: list[str], default_workers: int = 1) -> int:
    """default_workers is the process count for the tree checks when --jobs is not
    given. In-process callers keep 1, so a monkeypatched check is the one that runs;
    the command line passes _default_workers()."""
    if "--install-hook" in argv:
        return _install_hook()
    if "--write-import-baseline" in argv:
        return _write_import_baseline()
    jobs = _parse_jobs(argv)
    if isinstance(jobs, str):
        print(f"Hygiene check: {jobs}", file=sys.stderr)
        return 2
    strict = "--strict" in argv or _strict_env()
    if "--push" in argv:
        return _check_upload(sys.stdin.read(), jobs or default_workers, strict)
    tracked = _tracked_files()
    if not tracked:
        # `git ls-files` failed or returned nothing, so every scan below would run
        # over zero files and report clean without scanning anything. Fail loud.
        print("Hygiene check FAILED: could not enumerate tracked files via 'git ls-files' "
              "- nothing was scanned. Run this from a git checkout.",
              file=sys.stderr)
        return 1
    return _verdict(_run_checks(tracked, jobs or default_workers), strict)


def _verdict(found: dict, strict: bool, also: list[str] | None = None,
             changelog: bool = True) -> int:
    """Print the problems in *also* and *found* ({check name: result}) and, with
    *changelog*, its warnings; 1 with a problem, else 0."""
    problems: list[str] = list(also or [])
    for name in _CHECK_ORDER[:-1]:
        problems.extend(found[name])
    manifest_failures, manifest_warnings = found["_release_manifest_gate"]
    problems.extend(manifest_failures)
    # Check 4b is warn-only by default; --strict / LOCALM_HYGIENE_STRICT=1 folds the
    # warnings into the failures.
    changelog_warnings = (_changelog_unreleased_drops() + _changelog_unreleased_duplicates()
                          if changelog else [])
    if changelog_warnings:
        # Report-only context, folded into the last CHANGELOG warning rather than
        # appended as its own entry, so --strict does not count it as an issue.
        # Gated on changelog_warnings specifically so it is never attached to an
        # unrelated warning.
        note = _changelog_unreleased_added_note()
        if note:
            changelog_warnings[-1] = changelog_warnings[-1] + "\n" + "\n".join(note)
    # manifest_warnings join the same escalation path: on a machine that has
    # check_manifest.py, --strict fails rather than accepting a checkout missing it.
    warnings = changelog_warnings + manifest_warnings
    if strict and warnings:
        problems.extend(warnings)
        warnings = []
    if warnings:
        print("Hygiene WARNING(S) - not failures; pass --strict or set "
              "LOCALM_HYGIENE_STRICT=1 to escalate them:\n", file=sys.stderr)
        for w in warnings:
            print("  " + w, file=sys.stderr)
        print(file=sys.stderr)
    if problems:
        print("Hygiene check FAILED:\n", file=sys.stderr)
        for p in problems:
            print("  " + p, file=sys.stderr)
        print(f"\n{len(problems)} hygiene issue(s).", file=sys.stderr)
        return 1
    print("Hygiene check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], default_workers=_default_workers()))
