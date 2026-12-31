# SPDX-License-Identifier: AGPL-3.0-or-later
"""GGUF file-format helpers: split-part detection, the gguf magic check,
safe model filenames, and SHA256 hashing. Leaf utilities, no registry/pull deps."""

import localm.model_manager as _mm  # read package-patchable names at call time

import hashlib
import os
import queue
import re
import stat
import struct
import threading
import time
from pathlib import Path
from typing import Callable
from typing import cast
from typing import Collection
from typing import NamedTuple
from typing import Optional
from rich.progress import BarColumn
from rich.progress import DownloadColumn
from rich.progress import Progress
from rich.progress import TextColumn
from rich.progress import TimeRemainingColumn
from rich.table import Column
from ..debuglog import logger
from ..kv_cache import kv_bytes_for_type
from . import gguf_dead_bytes as _dead_bytes
from . import placing
from ._shared import console
from .media_parts import ACE_STEP, part_words
from .unsupported import GGUF_IMATRIX_REFUSAL, gguf_file_refusal, gguf_header_refusal, gguf_version_supported




# ------------------------------------------------------------------ #
#  Quantization label in a file name                                  #
# ------------------------------------------------------------------ #

# Quantization label inside a GGUF filename, e.g. Q4_K_M, Q8_0, IQ4_XS,
# Q6_K, F16, BF16, MXFP4_MOE, TQ1_0. Matched case-insensitively on word-ish
# boundaries.
QUANT_LABEL_RE = re.compile(
    r"(?i)(?<![A-Z0-9])(IQ\d+_[A-Z0-9]+|Q\d+_K(?:_[SML])?|Q\d+_\d+|TQ[12]_0"
    r"|MXFP4(?:_MOE)?|BF16|F16|F32|FP16|FP32)(?![A-Z0-9])")


def quant_label(name: str) -> str:
    """The single quant label for *name* (upper case), or ``""``. An
    MXFP4/MXFP4_MOE match wins over an earlier one: a mixed-precision MoE export
    names the non-expert tensor precision first ('...-bf16_MXFP4_MOE.gguf')."""
    matches = QUANT_LABEL_RE.findall(name)
    if not matches:
        return ""
    for m in matches:
        if m.upper().startswith("MXFP4"):
            return m.upper()
    return matches[0].upper()


# ------------------------------------------------------------------ #
#  Split GGUF (multi-part *-00001-of-00003.gguf files)                 #
# ------------------------------------------------------------------ #

# llama.cpp split naming convention: <stem>-00001-of-00003.gguf
_SPLIT_GGUF_RE = re.compile(
    r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)




def split_gguf_parts(filename: str) -> Optional[list[str]]:
    """
    If *filename* follows the llama.cpp split convention
    (``model-00001-of-00003.gguf``), return the full ordered list of part
    filenames. Returns None for regular single-file GGUFs.
    """
    m = _SPLIT_GGUF_RE.match(Path(filename).name)
    if not m:
        return None
    total = int(m.group("total"))
    if total < 2:
        return None
    stem = m.group("stem")
    ext = Path(filename).name[-5:]
    return [f"{stem}-{i:05d}-of-{total:05d}{ext}" for i in range(1, total + 1)]




def first_split_part(filename: str) -> str:
    """Return the first-part filename for a split GGUF (llama.cpp wants this one)."""
    parts = split_gguf_parts(filename)
    return parts[0] if parts else filename




def missing_split_parts(first_part: Path) -> list[Path]:
    """
    Given the path of any part of a split GGUF, return sibling part paths
    that are missing on disk. Empty list means all parts present (or the
    file is not a split GGUF at all).
    """
    parts = split_gguf_parts(first_part.name)
    if not parts:
        return []
    return [first_part.parent / p for p in parts
            if not (first_part.parent / p).is_file()]




# Block size a model file is read in while hashing it.
_HASH_BLOCK_BYTES = 4 * 1024 * 1024

# How many blocks the reader may run ahead. Bounds peak memory at roughly
# _HASH_BLOCK_BYTES * (_HASH_READAHEAD_BLOCKS + 1).
_HASH_READAHEAD_BLOCKS = 4

# Below this, hash inline instead of spawning a reader thread.
_HASH_THREAD_MIN_BYTES = 32 * 1024 * 1024


def _iter_file_blocks(path: Path):
    """Yield *path*'s bytes in ``_HASH_BLOCK_BYTES`` chunks.

    Large files are read by a background thread one block ahead of the consumer
    so the read and whatever the consumer does with the block overlap; small
    ones are read inline. An error in the reader is re-raised in the CONSUMER's
    thread, so a caller sees the same exception it would have seen from a plain
    ``open()``/``read()`` and nothing is swallowed."""
    # Read through _mm so a monkeypatched threshold takes effect.
    block_bytes = _mm._HASH_BLOCK_BYTES
    try:
        size = path.stat().st_size
    except OSError:
        size = 0

    if size < _mm._HASH_THREAD_MIN_BYTES:
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(block_bytes), b""):
                yield block
        return

    q: queue.Queue = queue.Queue(maxsize=_mm._HASH_READAHEAD_BLOCKS)
    eof = object()

    def _reader() -> None:
        try:
            with open(path, "rb") as f:
                for block in iter(lambda: f.read(block_bytes), b""):
                    q.put(block)
        except BaseException as exc:   # handed to the consumer, never swallowed
            q.put(exc)
        else:
            q.put(eof)

    t = threading.Thread(target=_reader, daemon=True,
                         name="localm-sha256-reader")
    t.start()
    try:
        while True:
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                if not t.is_alive():
                    # The reader exited without posting eof OR an exception.
                    # Unreachable while every _reader exit path posts one of the
                    # two; the timed get() raises here rather than hanging
                    # forever should that stop holding.
                    raise RuntimeError(
                        f"the reader thread for '{path.name}' exited without "
                        "delivering data or an error; the digest would be "
                        "incomplete, so it is not returned") from None
                continue
            if item is eof:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        # Drain until the reader exits, so a consumer that abandons this
        # generator does not leave the reader parked forever on a full queue.
        # On the normal path the reader has already finished here.
        while t.is_alive():
            try:
                q.get(timeout=0.05)
            except queue.Empty:
                pass
        t.join()


def _sha256_file(
    path: Path,
    progress: Optional[Callable[[int, int], None]] = None,
) -> str:
    """Return the hex SHA256 digest of a file.

    When *progress* is given it is called ``progress(bytes_done, total_bytes)``
    after each block so a caller can drive a progress bar; *total_bytes* is the
    file size (0 if it cannot be stat'd). The callback must not raise.

    *progress* is invoked on the CALLER's own thread, not on the reader thread,
    which is what ``_hash_with_progress`` relies on: it calls this from a worker
    thread and drives a rich progress bar from the callback."""
    h = hashlib.sha256()
    total = 0
    if progress is not None:
        try:
            total = path.stat().st_size
        except OSError:
            total = 0
    done = 0
    for block in _iter_file_blocks(path):
        h.update(block)
        if progress is not None:
            done += len(block)
            progress(done, total)
    return h.hexdigest()




def _sha256_file_bytes(data: bytes) -> str:
    """Return the hex SHA256 digest of an in-memory byte string."""
    return hashlib.sha256(data).hexdigest()




# Every character Windows itself refuses to let a real filename contain
# (docs.microsoft.com/windows/win32/fileio/naming-a-file - "Naming Conventions"),
# plus the C0 control range. ':' is included: it does not fail file creation at
# all - it opens an NTFS Alternate Data Stream instead, so
# 'somefile.exe:mmproj.gguf' passes a naive "no separators" check AND lands
# INSIDE base_dir, while writing its content into a stream hidden from a normal
# directory listing behind an innocuous, zero-byte 'somefile.exe'.
_WINDOWS_RESERVED_CHARS = frozenset('<>:"/\\|?*') | frozenset(chr(c) for c in range(32))

# Windows treats these as reserved DEVICE names regardless of extension - the
# part of a filename before its FIRST '.', compared case-insensitively (so
# "con.mmproj.gguf" is reserved, matching Windows's own rule, not just a bare
# "CON").
_WINDOWS_RESERVED_STEMS = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})


def _safe_models_filename(filename: str, base_dir: Optional[Path] = None) -> Optional[str]:
    """Return a single-component filename confined to *base_dir* (``MODELS_DIR``
    by default).

    ``filename`` is derived from untrusted input (a URL path, an
    ``owner/repo:file`` spec, or a remote HF repo's own file listing), so a
    value like ``../../evil.gguf`` or ``sub/dir/evil.gguf`` is rejected rather
    than used as a destination. Returns the bare filename when it is a single,
    non-traversing, non-hazardous path component, else ``None``. *base_dir*
    lets a caller routing a download to a non-default destination (e.g. a
    ComfyUI models subfolder) validate against the REAL destination instead of
    always against ``MODELS_DIR``.

    Beyond directory escape, this also rejects the Windows filename-CONFUSION
    hazards: any reserved character (notably ':' - an NTFS Alternate Data
    Stream name, which stays confined to *base_dir* and so is invisible to a
    pure escape check, but hides its content behind an innocuous-looking,
    apparently-empty sibling file - see ``_WINDOWS_RESERVED_CHARS``), a
    reserved device stem (``_WINDOWS_RESERVED_STEMS``), a name localm keeps its
    own data under (:func:`placing.reserved`), and a trailing '.' or
    ' ' (Windows silently strips these when resolving a path, so
    ``evil.gguf.`` and ``evil.gguf`` name the SAME file).
    """
    base_dir = base_dir if base_dir is not None else _mm.MODELS_DIR
    if not filename:
        return None
    if any(c in _WINDOWS_RESERVED_CHARS for c in filename):
        return None
    if filename[-1] in (".", " "):
        return None
    stem = filename.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_STEMS:
        return None
    # Reject anything that is not a single path component (no separators, no
    # drive/absolute prefixes, no '.'/'..'). '/'/'\\' are already excluded by
    # the reserved-character check above; this additionally catches a lone
    # '.'/'..' and any OS-specific separator quirk Path.name normalises away.
    name = Path(filename).name
    if name != filename or name in ("", ".", "..") or placing.reserved(name):
        return None
    try:
        dest = (base_dir / name).resolve()
        if dest.parent != base_dir.resolve():
            return None
        if dest.exists() and dest.name.lower() != name.lower():
            # An OS-level alias (an NTFS 8.3 short name: on a volume with
            # short-name generation enabled, a candidate like "LONGMO~1.GGU"
            # passes every check above yet resolves to a pre-existing,
            # differently-named file). The write stays confined to base_dir,
            # so it is not a directory escape, but "download the file named X"
            # would act on an unrelated file Y instead. Case-insensitive:
            # Windows path resolution returns the ON-DISK casing regardless
            # of the requested casing, so re-requesting an existing
            # 'model.gguf' as 'MODEL.GGUF' is still the same file, not an
            # alias.
            return None
    except (OSError, ValueError):
        # ValueError also covers a null/odd path that slipped past the check
        # above; either way, an unresolvable name is not safe.
        return None
    return name




# Files at or below this size hash inline (silently); larger ones get the
# off-main-thread progress bar.
_HASH_PROGRESS_MIN_BYTES = 512 * 1024 * 1024




_IMPORT_HASH_EMIT_INTERVAL_S = 0.7

# A hashing speed is reported only once the hash has run this long: the first
# chunk read divided by the few microseconds since the start is not a speed.
_IMPORT_HASH_MIN_RATE_WINDOW_S = 1.0


def _hash_reporting(path: Path, size: int, text: str) -> str:
    """SHA256 *path* for a folder import, streaming byte progress for *text* on
    the GUI's progress channel (throttled)."""
    start = time.monotonic()
    last = 0.0

    def _report(done: int, total: int) -> None:
        nonlocal last
        now = time.monotonic()
        if now - last < _IMPORT_HASH_EMIT_INTERVAL_S:
            return
        last = now
        elapsed = now - start
        _mm._emit_progress(done, total, phase="import", detail=text,
                           rate=done / elapsed if elapsed >= _IMPORT_HASH_MIN_RATE_WINDOW_S else None,
                           zero_is_unknown=True)

    digest = _mm._sha256_file(path, progress=_report)
    _mm._emit_progress(size, size, phase="import", detail=text)
    return digest


_HASH_BAR_RESERVED_COLUMNS = 42


def _hash_bar_label(name: str, purpose: str, width: int) -> str:
    """The hashing bar's label, cut to fit *width* columns beside the spinner,
    a bar, the size and the time left: the whole ``Hashing <name> <purpose>``
    when it fits, else without *purpose*, else with *name* ending in an
    ellipsis."""
    budget = max(20, width - _HASH_BAR_RESERVED_COLUMNS)
    full = f"Hashing {name} {purpose}"
    if len(full) <= budget:
        return full
    short = f"Hashing {name}"
    if len(short) <= budget:
        return short
    keep = max(1, budget - len("Hashing ") - 1)
    return f"Hashing {name[:keep]}…"


def _hash_with_progress(path: Path,
                        *, purpose: str = "for duplicate detection",
                        label: Optional[str] = None) -> Optional[str]:
    """SHA256 a model file, showing live progress for large files.

    For files larger than ``_HASH_PROGRESS_MIN_BYTES`` the hash runs in a
    background worker thread so the main thread stays responsive and can render a
    progress bar (a one-time cost stored in the registry for duplicate
    detection); smaller files hash inline without any UI. Returns None for
    directories (HF models are identified by path only).

    *purpose* completes the bar's label ("Hashing <file> <purpose>"). *label*,
    given by a folder import, names the file's place in the batch ("2 of 5"): the
    hash is then announced on the console and, under the GUI runner, streamed as
    byte progress whatever the file's size."""
    if not path.is_file():
        return None
    try:
        size = path.stat().st_size
    except OSError:
        size = 0

    if label is not None:
        text = f"Hashing {path.name} {purpose} ({label}, {size / 1e6:,.0f} MB)"
        _mm._import_status(text, total=size)
        if os.environ.get("LOCALM_PROGRESS_JSON") == "1":
            return _hash_reporting(path, size, text)

    if size <= _mm._HASH_PROGRESS_MIN_BYTES:
        return _mm._sha256_file(path)

    from rich.progress import (SpinnerColumn)

    result: dict = {}

    def _worker(report):
        try:
            result["digest"] = _mm._sha256_file(path, progress=report)
        except Exception as exc:                      # surface on the main thread
            result["error"] = exc

    with Progress(
        SpinnerColumn(),
        TextColumn("[dim]{task.description}[/dim]", table_column=Column(no_wrap=True)),
        BarColumn(bar_width=None),
        DownloadColumn(table_column=Column(no_wrap=True)),
        TimeRemainingColumn(table_column=Column(no_wrap=True)),
        transient=True,
        console=console,
    ) as prog:
        from rich.markup import escape
        task = prog.add_task(escape(_hash_bar_label(path.name, purpose, console.width)),
                             total=size)
        worker = threading.Thread(
            target=_worker,
            args=(lambda done, total: prog.update(task, completed=done),),
            daemon=True,
        )
        worker.start()
        worker.join()

    if "error" in result:
        raise result["error"]
    return result.get("digest")




# Size floor for a plausible GGUF. The fixed header alone (magic + version +
# tensor count + KV count) is 24 bytes, and every real model carries a metadata
# KV block (general.architecture, tokenizer, ...) plus tensor infos well past
# 1 KiB before the first weight byte.
_GGUF_MIN_BYTES = 1024


def _has_gguf_magic(path: Path) -> bool:
    """True when *path* begins with the GGUF magic ``b"GGUF"``, declares a GGUF
    version that loads (2 or 3), is at least
    ``_GGUF_MIN_BYTES`` long, and - when its header can be parsed - is not
    shorter than what that header's own tensor-info section declares it must
    be (see ``_gguf_declared_min_size`` for exactly what that check does and
    does not catch).

    Auto-registration (sync_models_dir) keys on the ``.gguf`` extension alone, so
    a foreign file renamed ``.gguf``, a 0-byte placeholder, or a partial copy that
    never received its header would otherwise be registered and then crash a later
    load - in the worst case wedging the app if it became the active model. A
    real GGUF always starts with this 4-byte magic; an unreadable file is
    treated as not-a-GGUF and skipped. The size floor additionally rejects a
    header-only truncated copy or placeholder that got just the magic, which
    would pass the magic check and then fail a later load with an opaque ggml
    error.

    Both the magic and the floor live at/near the start of the file, so a
    truncation that only removes the TAIL survives both. The declared-size check
    below catches that whenever the header itself parses; when it does not
    (or the truncation lands inside the last tensor's own data), this stays a
    best-effort gap."""
    floor = _mm._GGUF_MIN_BYTES
    try:
        with open(path, "rb") as fh:
            head = fh.read(24)
        size = path.stat().st_size
    except OSError:
        return False
    if head[:4] != b"GGUF":
        return False
    version_refusal = gguf_header_refusal(head)
    if version_refusal is not None:
        logger.debug("skipping %s: %s", path.name, version_refusal)
        return False
    if size < floor:
        logger.debug(
            "skipping %s: GGUF magic but only %d bytes (< %d) - truncated or "
            "placeholder, not a usable model",
            path.name, size, floor,
        )
        return False
    declared_min = _gguf_declared_min_size(path)
    if declared_min is not None and size < declared_min:
        logger.debug(
            "skipping %s: GGUF header declares its last tensor starting at "
            "byte %d but the file is only %d bytes - truncated",
            path.name, declared_min, size,
        )
        return False
    return True


# How long a file's mtime must be untouched before auto-registration treats it
# as finished rather than still being written. An in-progress external copy
# (Explorer, robocopy, a browser download, an `scp`) keeps touching mtime on
# every write, so a file whose mtime is this fresh cannot yet be trusted to be
# complete - a mid-copy of a valid GGUF clears the magic+size floor above long
# before the copy finishes, since that floor only needs ~1KiB to have landed.
# This is a best-effort quiet-period heuristic, not a lock: a copy that itself
# pauses for longer than this window (e.g. a stalled network share) is read as
# settled mid-transfer. sync_models_dir runs on every launch and every
# `models list`, so a file that fails this check is picked up on a later call
# once writes have stopped.
_GGUF_SETTLE_SECONDS = 5.0


def _gguf_recently_written(path: Path) -> bool:
    """True when *path*'s mtime is within ``_GGUF_SETTLE_SECONDS`` of now, i.e.
    it may still be mid-copy. An unreadable file is treated as NOT recently
    written so it falls through to whatever check runs next (fails safe: this
    function only ever defers registration, never blocks it outright)."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return False
    return (time.time() - mtime) < _mm._GGUF_SETTLE_SECONDS


def _is_non_first_split_part(name: str) -> bool:
    """True for ``stem-0000N-of-0000M.gguf`` with N != 1, in any filename case."""
    m = _SPLIT_GGUF_RE.match(name)
    return bool(m and split_gguf_parts(name) and int(m.group("idx")) != 1)


def _is_hf_model_dir(folder: Path) -> bool:
    """True for a HuggingFace model directory the HF backend can load: the
    loader's own ``_is_hf_dir`` (config.json plus weights or a tokenizer), except
    a folder that holds ``.gguf`` files and none of the HF weight files, which is
    a GGUF repository download that ships its config.json and tokenizer."""
    from localm.inference.engine import _HF_WEIGHT_GLOBS, _is_hf_dir

    if not _is_hf_dir(str(folder)):
        return False
    try:
        has_gguf = any(c.name.lower().endswith(".gguf") and c.is_file()
                       for c in folder.iterdir())
        has_weights = any(next(folder.glob(g), None) is not None
                          for g in _HF_WEIGHT_GLOBS)
    except OSError:
        return True
    return not has_gguf or has_weights


TRANSFER_TEMP_PREFIX = ".localm-incoming-"


LOOSE_MEDIA_SUFFIXES = (".safetensors", ".sft", ".pth", ".pt")


def _find_model_units(d: Path, max_depth: int = 3, *,
                      skip_hidden: bool = False,
                      skip_dirs: Collection[str] = ()) -> tuple[list[Path], list[Path]]:
    """``(gguf_first_parts, hf_model_dirs)`` found inside *d*; see
    :func:`_scan_model_units`, whose walk this is, minus the loose files."""
    ggufs, hf_dirs, _media = _scan_model_units(
        d, max_depth, skip_hidden=skip_hidden, skip_dirs=skip_dirs)
    return ggufs, hf_dirs


def _scan_model_units(d: Path, max_depth: int = 3, *,
                      skip_hidden: bool = False,
                      skip_dirs: Collection[str] = ()
                      ) -> tuple[list[Path], list[Path], list[Path]]:
    """``(gguf_first_parts, hf_model_dirs, loose_media_files)`` found inside *d*, up to *max_depth*
    folder levels (*d* itself is level 1, so a model sitting directly in *d* or
    a subfolder two levels down - LM Studio's ``<publisher>/<repo>/<file>`` -
    is within the default of 3).

    A GGUF is any ``*.gguf`` file (extension in any case); a split set
    contributes only its first part. A HuggingFace model directory
    (``_is_hf_model_dir``) is ONE unit: the walk does not descend into it, so its
    files and any folders inside it are never reported separately. *d* itself is
    never reported as an HF dir - the caller decides what *d* is. A folder named
    with ``TRANSFER_TEMP_PREFIX`` (an import still copying, or its leftover) is
    never walked into either.

    Never walked into and never reported: a diffusers pipeline (a folder holding
    ``model_index.json``, whose component folders are not models of their own,
    *d* included) and any folder whose resolved path is in *skip_dirs* (folders
    that are already registered models). *skip_hidden* leaves out folders whose
    name starts with a dot (staging and cache folders).

    *loose_media_files* are the files with a ``LOOSE_MEDIA_SUFFIXES`` extension
    that sit outside any model directory; they are candidates only (the caller
    decides which are image or video models).

    Breadth-first, and never opens a folder past *max_depth*, so an unrelated
    deep or wide subtree is never traversed. An unreadable folder is skipped.
    All three lists are sorted."""
    ggufs: list[Path] = []
    hf_dirs: list[Path] = []
    media: list[Path] = []
    frontier: list[Path] = [d]
    level = 0
    while frontier and level < max_depth:
        level += 1
        next_frontier: list[Path] = []
        for folder in frontier:
            try:
                if (folder / "model_index.json").is_file():
                    continue
                if folder != d:
                    if skip_dirs and str(folder.resolve()) in skip_dirs:
                        continue
                    if _is_hf_model_dir(folder):
                        hf_dirs.append(folder)
                        continue
                for child in folder.iterdir():
                    if child.is_dir():
                        if (not (skip_hidden and child.name.startswith("."))
                                and not child.name.startswith(TRANSFER_TEMP_PREFIX)):
                            next_frontier.append(child)
                    elif (child.name.lower().endswith(".gguf") and child.is_file()
                          and not _is_non_first_split_part(child.name)):
                        ggufs.append(child)
                    elif child.name.lower().endswith(LOOSE_MEDIA_SUFFIXES) and child.is_file():
                        media.append(child)
            except OSError:
                continue
        frontier = next_frontier
    ggufs.sort()
    hf_dirs.sort()
    media.sort()
    return ggufs, hf_dirs, media


_HUB_REPO_PREFIX = "models--"


class HubCacheUnit(NamedTuple):
    """One repository of a Hugging Face hub cache: its id (``org/name``) and the
    snapshot folder (one revision's files) to register."""

    repo_id: str
    snapshot: Path


class HubCacheScan(NamedTuple):
    """Result of :func:`scan_hub_cache`: the repositories with downloaded files
    and the count of repository folders that hold none."""

    units: list[HubCacheUnit]
    empty_repos: int


def hub_repo_id(folder_name: str) -> Optional[str]:
    """The repository id a hub-cache repo folder name encodes (``models--org--name``
    -> ``org/name``, ``models--name`` -> ``name``); None for any other name."""
    if not folder_name.startswith(_HUB_REPO_PREFIX):
        return None
    parts = folder_name[len(_HUB_REPO_PREFIX):].split("--")
    if not all(parts):
        return None
    return "/".join(parts)


def is_hub_blob(path: Path) -> bool:
    """True when *path* is a file inside a hub-cache repo's ``blobs`` folder."""
    return (path.parent.name == "blobs"
            and hub_repo_id(path.parent.parent.name) is not None)


def is_hub_blob_link(path: Path) -> bool:
    """True when *path* is a symlink that points into a hub-cache repo's ``blobs``
    folder: either its fully resolved target is a blob, or its one-hop target,
    taken without resolving the folders on the way, is (a ``blobs`` folder that is
    itself a link to another drive resolves to a path outside the cache)."""
    try:
        if not path.is_symlink():
            return False
        if is_hub_blob(path.resolve()):
            return True
        hop = Path(os.path.normpath(path.parent.resolve() / os.readlink(path)))
        return is_hub_blob(hop)
    except (OSError, ValueError):
        return False


def hub_snapshot_repo_id(path: Path) -> Optional[str]:
    """The repository id when *path* is ``<models--repo>/snapshots/<revision>``
    (a snapshot folder of a hub cache, its path left unresolved); else None."""
    if path.parent.name != "snapshots":
        return None
    return hub_repo_id(path.parent.parent.name)


def logical_model_path(path: Path) -> Path:
    """*path* made absolute with every symlink resolved except a final component
    that links into a hub cache's ``blobs`` folder.

    A file in a hub-cache snapshot is a symlink named after the real file
    (``model.Q4_K_M.gguf``) pointing at a content-hash blob that has no
    extension; resolving it fully would register the blob. That final link is
    kept, with its parent folder resolved. Any other path resolves normally."""
    path = Path(path)
    if is_hub_blob_link(path):
        return path.parent.resolve() / path.name
    return path.resolve()


def _hub_revision(repo_dir: Path) -> Optional[Path]:
    """The snapshot folder to register for a hub-cache repo folder: the revision
    ``refs/main`` names when that snapshot exists, otherwise the most recently
    modified snapshot; None when the repo has no snapshot folder."""
    snapshots = repo_dir / "snapshots"
    try:
        revisions = [c for c in snapshots.iterdir() if c.is_dir()]
    except OSError:
        return None
    if not revisions:
        return None
    try:
        wanted = (repo_dir / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        wanted = ""
    for rev in revisions:
        if wanted and rev.name == wanted:
            return rev
    return max(revisions, key=lambda r: (_mtime(r), r.name))


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _is_hub_repo_dir(folder: Path) -> bool:
    """True for a hub-cache repo folder: a ``models--*`` name holding at least
    one of the ``snapshots``, ``refs`` or ``blobs`` folders."""
    if hub_repo_id(folder.name) is None:
        return False
    try:
        return any((folder / sub).is_dir() for sub in ("snapshots", "refs", "blobs"))
    except OSError:
        return False


def _hub_cache_root(d: Path) -> Optional[Path]:
    """The hub-cache root *d* denotes: *d* itself when it holds repo folders,
    ``d/hub`` when that does (an ``HF_HOME`` folder); else None."""
    for cand in (d, d / "hub"):
        try:
            if any(c.is_dir() and _is_hub_repo_dir(c) for c in cand.iterdir()):
                return cand
        except OSError:
            continue
    return None


def scan_hub_cache(d: Path) -> Optional[HubCacheScan]:
    """Scan *d* as a Hugging Face hub cache; None when *d* is not one.

    *d* is a cache when it is a ``models--*`` repo folder, holds ``models--*``
    folders, or is a folder whose ``hub`` child does. One unit per repository:
    the snapshot ``refs/main`` points at (newest snapshot when absent), sorted by
    repo id. ``blobs``, ``refs`` and ``.no_exist`` are never entered, so partial
    ``*.incomplete`` downloads are never seen. A repo folder with no snapshot is
    counted in ``empty_repos`` and left out."""
    if _is_hub_repo_dir(d):
        repos = [d]
    else:
        root = _hub_cache_root(d)
        if root is None:
            return None
        try:
            repos = [c for c in root.iterdir()
                     if c.is_dir() and _is_hub_repo_dir(c)]
        except OSError:
            return None
    units: list[HubCacheUnit] = []
    empty = 0
    for repo in sorted(repos, key=lambda r: r.name):
        snapshot = _hub_revision(repo)
        if snapshot is None:
            empty += 1
            continue
        units.append(HubCacheUnit(hub_repo_id(repo.name) or repo.name, snapshot))
    return HubCacheScan(units, empty)


# ------------------------------------------------------------------ #
#  GGUF embedding-model detection (hard metadata, not a filename guess) #
# ------------------------------------------------------------------ #

# llama.cpp's own LLM_ARCH_NAMES entries for encoder/embedding-only
# architectures - a GGUF whose general.architecture is one of these is an
# embedding/encoder model, never a causal-chat LLM.
#
# SECOND CONSUMER: localm.discover.classify_hf_metadata also reads this set, to
# badge a HuggingFace SEARCH result from HF's server-side gguf.architecture
# expand field, so an edit here changes what the search page reports as well as
# local detection.
_GGUF_EMBEDDING_ARCHITECTURES = frozenset({
    "bert", "modern-bert", "nomic-bert", "nomic-bert-moe", "neo-bert",
    "jina-bert-v2", "jina-bert-v3", "eurobert", "gemma-embedding",
    "llama-embed", "gemma-embedding2",
})

# Encoder-only architectures that are the text encoder of an image, video or
# music model unless the file also carries a pooling configuration, which marks
# a retrieval embedder (see gguf_embedding_signal). Read by
# localm.discover.classify_hf_metadata as well.
GGUF_TEXT_ENCODER_ARCHITECTURES = frozenset({"t5encoder"})

# llama.cpp's diffusion language models: chat models that denoise a whole reply
# canvas with bidirectional attention instead of decoding token by token, and
# keep no KV cache.
GGUF_DIFFUSION_ARCHITECTURES = frozenset({"dream", "llada", "llada-moe", "rnd1"})


def gguf_is_diffusion_architecture(architecture: Optional[str]) -> bool:
    """True when ``general.architecture`` names a diffusion language model."""
    return architecture in GGUF_DIFFUSION_ARCHITECTURES


# Architectures llama.cpp loads that are not chat models, each with the
# user-facing description of what the file is.
_GGUF_NON_CHAT_ARCHITECTURES = {
    "eagle3": "a speculative-decoding draft head",
    "dflash": "a speculative-decoding draft head",
    "gemma4-assistant": "a speculative-decoding draft head",
    "wavtokenizer-dec": "an audio codec decoder",
    "qwen3tts": "a text-to-speech model",
    "pockettts": "a text-to-speech model",
    "kokoro": "a text-to-speech model",
    "tiny-voca": "a text-to-speech model",
    "zonos3": "a text-to-speech model",
    "moshi": "a speech-to-speech model",
}

# Text-to-speech architectures localm synthesizes speech with (registry type
# 'tts'). Each needs its mmproj, which holds the speech generation stages.
GGUF_TTS_ARCHITECTURES = frozenset({"qwen3tts"})


def gguf_is_tts_architecture(architecture: Optional[str]) -> bool:
    """True when ``general.architecture`` names a text-to-speech model localm can
    synthesize speech with."""
    return architecture in GGUF_TTS_ARCHITECTURES

# llama.cpp architectures with an encoder and a decoder stack. They register as
# chat models; gguf_kv_bytes_per_token sizes their decoder stack and reads a
# missing attention.head_count_kv as attention.head_count.
_GGUF_ENCODER_DECODER_ARCHITECTURES = frozenset({"t5"})

# general.architecture values ComfyUI-GGUF's converter writes for image and
# video generation checkpoints; none is a llama.cpp architecture.
_GGUF_IMAGE_ARCHITECTURES = frozenset({
    "flux", "sd3", "aura", "hidream", "cosmos", "hyvid", "wan", "ltxv",
    "sdxl", "sd1", "lumina2", "qwen_image", "qwen_image21",
})
_GGUF_NON_CHAT_ARCHITECTURES.update(
    {arch: "an image or video generation model" for arch in _GGUF_IMAGE_ARCHITECTURES})
_GGUF_NON_CHAT_ARCHITECTURES.update(
    {arch: "a text encoder for image, video and music generation"
     for arch in GGUF_TEXT_ENCODER_ARCHITECTURES})

# general.architecture values of the ACE-Step music generation components
# (acestep.cpp's converter), each with its registry type.
_GGUF_MUSIC_ARCHITECTURES = {
    "acestep-dit": "diffusion-unet",
    "acestep-vae": "vae",
    "acestep-text-enc": "text-encoder",
    "acestep-lm": "planner",
}
_GGUF_NON_CHAT_ARCHITECTURES.update(
    {arch: part_words(kind, ACE_STEP) for arch, kind in _GGUF_MUSIC_ARCHITECTURES.items()})


# llama.cpp's own errors when a GGUF needs something the runtime does not have:
# an architecture with no model class, a tokenizer or pre-tokenizer the vocab
# loader does not know, a tensor type the gguf reader does not know (outside the
# type range, or inside it with no block size: gguf.cpp:725-741 at b13683). Each
# pairs a pattern with the text naming what is missing.
_NEWER_RUNTIME_NEEDS = (
    (re.compile(r"unknown model architecture: '([^'\r\n]{1,64})'"), "the '{}' architecture"),
    (re.compile(r"unknown pre-tokenizer type: '([^'\r\n]{1,64})'"), "the '{}' pre-tokenizer"),
    (re.compile(r"unknown tokenizer: '([^'\r\n]{1,64})'"), "the '{}' tokenizer"),
    (re.compile(r"has invalid ggml type (\d{1,10})"), "tensor type {}"),
    (re.compile(r"of type (\d{1,10}) \([^\r\n]{0,48}?\) has \d{1,20} elements per row, "
                r"not a multiple of block size \(0\)"), "tensor type {}"),
)


def newer_runtime_need(reason: str) -> Optional[str]:
    """What the model needs that this llama.cpp runtime lacks, named for the
    user ("the 'qwen4' pre-tokenizer"), when *reason* (a load error's text)
    shows the runtime is too old for the model, else None."""
    for pattern, what in _NEWER_RUNTIME_NEEDS:
        match = pattern.search(reason)
        if match:
            return what.format(match.group(1))
    return None


def gguf_other_loader(architecture: Optional[str]) -> Optional[str]:
    """What a GGUF file with this ``general.architecture`` is when another runtime than
    llama.cpp loads it (stable-diffusion.cpp, ComfyUI, KoboldCpp, acestep.cpp), in words
    that follow the file's name; None for an architecture llama.cpp may load.
    A file with no architecture at all is the format stable-diffusion.cpp reads."""
    if architecture is None:
        return "does not say what kind of model it is (no general.architecture)"
    if architecture in _GGUF_IMAGE_ARCHITECTURES or architecture in _GGUF_MUSIC_ARCHITECTURES:
        return f"is {_GGUF_NON_CHAT_ARCHITECTURES[architecture]}"
    return None


def gguf_non_chat_model_type(architecture: Optional[str]) -> Optional[str]:
    """The registry type for a GGUF whose ``general.architecture`` is not a chat
    model (``diffusion-unet`` for image/video checkpoints, the component's type
    for ACE-Step music components, ``tts`` for the text-to-speech models localm
    synthesizes with, ``text-encoder`` for an encoder-only T5/UMT5 text encoder,
    ``planner`` for the ACE-Step planner, ``unknown`` for the other non-chat
    roles), or None when it may be a chat
    model. A text-encoder architecture that carries a pooling configuration is an
    embedding model: callers check ``gguf_embedding_signal`` first."""
    if architecture in _GGUF_IMAGE_ARCHITECTURES:
        return "diffusion-unet"
    if architecture in GGUF_TEXT_ENCODER_ARCHITECTURES:
        return "text-encoder"
    if architecture in _GGUF_MUSIC_ARCHITECTURES:
        return _GGUF_MUSIC_ARCHITECTURES[architecture]
    if architecture in GGUF_TTS_ARCHITECTURES:
        return "tts"
    return "unknown" if architecture in _GGUF_NON_CHAT_ARCHITECTURES else None


def gguf_is_music_architecture(architecture: Optional[str]) -> bool:
    """True when *architecture* is a ``general.architecture`` of an ACE-Step
    music generation component."""
    return isinstance(architecture, str) and architecture in _GGUF_MUSIC_ARCHITECTURES


def speech_route_available() -> bool:
    """True when the tts plugin, which mounts POST /v1/audio/speech, is active."""
    from localm.plugins.engine import PluginManager
    try:
        return PluginManager(None).is_active("tts")
    except Exception as e:
        logger.debug("could not tell whether the tts plugin is active: %s", e)
        return False


def gguf_chat_refusal(architecture: Optional[str],
                      path: Optional[Path] = None) -> Optional[str]:
    """The reason a GGUF with this ``general.architecture`` cannot be chatted
    with, or None when it can (including an unknown or missing architecture,
    which the native loader judges for itself). With *path*, a file whose own
    header marks it as an embedding or reranker model (``gguf_embedding_signal``)
    is refused too, which the architecture alone cannot tell for a decoder-based
    embedding model."""
    what = _GGUF_NON_CHAT_ARCHITECTURES.get(architecture or "")
    if what is None:
        if path is not None and gguf_embedding_signal(path):
            if gguf_reranker_state(path):
                return ("This model's header marks it as a reranker, which scores "
                        "query and document pairs, not a chat model, so localm "
                        "cannot chat with it. Use it with 'localm rerank' or "
                        "POST /v1/rerank.")
            return ("This model's header marks it as an embedding model, which "
                    "turns text into vectors, not a chat model, so localm cannot "
                    "chat with it. Use it with POST /v1/embeddings.")
        return None
    if architecture in GGUF_TTS_ARCHITECTURES:
        use = ("'localm speak' or POST /v1/audio/speech" if speech_route_available()
               else "'localm speak'")
        return (f"This model's architecture ('{architecture}') is {what}, not a "
                f"chat model: use it with {use}.")
    return (f"This model's architecture ('{architecture}') is {what}, not a chat "
            "model, so localm cannot chat with it.")

# GGUF metadata value types (ggml gguf.h `enum gguf_type`). STRING(8) and
# ARRAY(9) are variable-length and handled specially; every other type here
# maps to its fixed byte width.
_GGUF_FIXED_TYPE_SIZES = {
    0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
}
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_INT32_TYPES = (_GGUF_TYPE_UINT32, _GGUF_TYPE_INT32)

# llama.cpp's LLAMA_POOLING_TYPE_RANK: the value a reranker / classifier GGUF
# writes under "<architecture>.pooling_type".
_GGUF_POOLING_RANK = 4

# struct formats for the same fixed-width types, keyed identically to
# _GGUF_FIXED_TYPE_SIZES so the two tables cannot drift apart.
_GGUF_SCALAR_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}

# The keys that make llama.cpp run a range of layers more than once
# (inkling2_loop): the layers from start to end - 1 run count times.
_GGUF_CORE_LOOP_SUFFIXES = (".loop.count", ".loop.start", ".loop.end")

# The "<architecture>."-prefixed keys describing the attention shape, i.e. what
# the KV cache costs per token. Stored as suffixes because llama.cpp namespaces
# them under general.architecture ("llama.block_count",
# "qwen3moe.attention.head_count_kv", ...). No expert/MoE key belongs here:
# expert weights cost VRAM but contribute nothing to KV.
_GGUF_KV_SHAPE_SUFFIXES = (
    ".block_count",
    ".decoder_block_count",
    ".num_loops",
    *_GGUF_CORE_LOOP_SUFFIXES,
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.indexer.key_length",
)

# Architectures whose attending layers keep a sparse-attention indexer key cache
# beside the KV cache (llama.cpp's llama_memory_hybrid_idx), and the key whose
# per-layer ratios say the indexer also caches a pooled key per token.
_GGUF_INDEXER_CACHE_ARCHITECTURES = frozenset({"qwen4exp"})
_GGUF_COMPRESS_RATIOS_SUFFIX = ".attention.compress_ratios"


def _indexer_bytes_per_layer(architecture: str, key_length: int,
                             compress_ratios: Optional[list]) -> int:
    """f16 bytes per token one attending layer's indexer key cache takes:
    ``key_length`` values, twice that when any of *compress_ratios* is above
    zero (the raw key and the pooled key side by side), at 2 bytes each. 0 for
    an architecture not in ``_GGUF_INDEXER_CACHE_ARCHITECTURES`` or a
    *key_length* of 0."""
    if architecture not in _GGUF_INDEXER_CACHE_ARCHITECTURES or key_length <= 0:
        return 0
    rows = 2 if any(r > 0 for r in compress_ratios or ()) else 1
    return key_length * rows * 2

# The one shape key a hybrid architecture states PER LAYER rather than once for
# the whole stack, so it needs an array read the others do not.
_GGUF_KV_HEADS_SUFFIX = ".attention.head_count_kv"

# Integer element types a per-layer array may use, keyed identically to
# _GGUF_FIXED_TYPE_SIZES. Real files write int32 (type 5); the smaller widths
# are accepted too. Floats, bools and strings are ABSENT: an array of those is
# not a head count, and it is refused rather than read as one.
_GGUF_INT_ARRAY_FORMATS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q",
}

# Upper bound on a per-layer array, as a mis-parse guard. llama.cpp's own
# LLAMA_MAX_LAYERS is 512, so anything past this many entries is a wrong offset
# rather than a real model, and no list is allocated from such a count.
_GGUF_MAX_LAYER_ARRAY = 4096

# Mis-parse guards for the tensor-info walk, generous against any real model.
_GGUF_MAX_TENSOR_COUNT = 1_000_000
_GGUF_MAX_TENSOR_DIMS = 8

# Key families that mark an architecture as keeping a FIXED-size recurrent state
# (state-space / linear attention / short convolution) in place of a growing KV
# cache on some layers. Matched as "<arch>" + infix so an mmproj's or another
# tower's keys can never vote, exactly like the shape keys above. An
# architecture this does not mark simply keeps the non-hybrid behaviour.
# ".ssm." alone is NOT sufficient: lfm2 is hybrid via short convolution and
# declares no ssm.* key at all.
_GGUF_RECURRENT_KEY_INFIXES = (".ssm.", ".shortconv.")

# Bounded read for the metadata probe: real GGUF writers put general.* and
# <arch>.pooling_type keys before the (often large) tokenizer vocab arrays and
# all tensor data, so a few MB is always enough; this guarantees the probe
# never reads a multi-GB model file just to classify it.
_GGUF_META_PROBE_BYTES = 4 * 1024 * 1024

# A SECOND, larger bound used only for the tensor-name pass below. The tensor
# list sits after the whole metadata block (tokenizer vocab included), so it is
# past the budget above. Read ONLY by a hybrid that states a single head count,
# never on the common path, and still a bounded prefix rather than a multi-GB
# model read.
_GGUF_TENSOR_PROBE_BYTES = 32 * 1024 * 1024


def _gguf_read_string(buf: bytes, off: int):
    """Read a GGUF length-prefixed string at *off*; returns (value, new_offset).
    Raises struct.error/UnicodeDecodeError/IndexError on malformed input -
    callers catch and treat that as 'no signal', never crash."""
    (n,) = struct.unpack_from("<Q", buf, off)
    off += 8
    if n > len(buf) - off or n > 1_000_000:
        # No real GGUF key or architecture NAME is anywhere near 1 MB; a huge
        # length here means we're mis-parsing (or past our bounded read), not
        # that this is a legitimately giant string - bail out cleanly.
        raise struct.error("gguf string length implausible or out of bounds")
    return buf[off:off + n].decode("utf-8"), off + n


def _gguf_skip_value(buf: bytes, off: int, vtype: int) -> int:
    """Advance past one GGUF metadata VALUE of type *vtype* at *off*, returning
    the new offset. Raises on an unsupported/malformed type (caught by the
    caller) rather than silently mis-parsing the rest of the file."""
    if vtype == _GGUF_TYPE_STRING:
        _, off = _gguf_read_string(buf, off)
        return off
    if vtype == _GGUF_TYPE_ARRAY:
        (elem_type,) = struct.unpack_from("<I", buf, off)
        off += 4
        (count,) = struct.unpack_from("<Q", buf, off)
        off += 8
        if elem_type == _GGUF_TYPE_STRING:
            for _ in range(count):
                _, off = _gguf_read_string(buf, off)
            return off
        size = _GGUF_FIXED_TYPE_SIZES.get(elem_type)
        if size is None:
            raise struct.error(f"unsupported gguf array element type {elem_type}")
        if size * count > len(buf) - off:
            raise struct.error("gguf array runs past the end of the buffer")
        return off + size * count
    size = _GGUF_FIXED_TYPE_SIZES.get(vtype)
    if size is None:
        raise struct.error(f"unsupported gguf value type {vtype}")
    return off + size


def _gguf_read_scalar(buf: bytes, off: int, vtype: int):
    """Read one FIXED-WIDTH GGUF scalar at *off*; returns (value, new_offset).

    Raises struct.error for a string/array/unknown type rather than guessing, so
    a key whose value is not a plain number (e.g. a per-layer head_count_kv
    ARRAY) can never be silently read as one. Callers catch and treat that as
    'no signal'."""
    fmt = _GGUF_SCALAR_FORMATS.get(vtype)
    if fmt is None:
        raise struct.error(f"gguf value type {vtype} is not a fixed-width scalar")
    (val,) = struct.unpack_from(fmt, buf, off)
    return val, off + _GGUF_FIXED_TYPE_SIZES[vtype]


def _gguf_read_int_array(buf: bytes, off: int):
    """Read a GGUF array of FIXED-WIDTH INTEGERS at *off*; returns (list, new_offset).

    A hybrid architecture states ``attention.head_count_kv`` as one entry PER
    LAYER, and those entries are the exact per-layer truth - a 0 marks a layer
    that keeps a fixed-size recurrent state and holds no KV cache at all.
    ``_gguf_read_scalar`` REFUSES an array, so a per-layer value can never be
    read as a whole-stack one.

    Raises struct.error for a non-integer element type, an implausible length, or
    a count running past the bounded read, rather than guessing. Callers catch and
    treat that as 'no signal'."""
    (elem_type,) = struct.unpack_from("<I", buf, off)
    (count,) = struct.unpack_from("<Q", buf, off + 4)
    off += 12
    fmt = _GGUF_INT_ARRAY_FORMATS.get(elem_type)
    if fmt is None:
        raise struct.error(f"gguf array element type {elem_type} is not an integer")
    size = _GGUF_FIXED_TYPE_SIZES[elem_type]
    # Bounds BEFORE building the list, so a bogus count can never allocate.
    if count > _GGUF_MAX_LAYER_ARRAY or size * count > len(buf) - off:
        raise struct.error("gguf array implausibly long or out of bounds")
    return ([struct.unpack_from(fmt, buf, off + i * size)[0] for i in range(count)],
            off + size * count)


def _gguf_core_loop(n_layers: int, get: "Callable[[str], int]") -> "tuple[int, int, int]":
    """``(start, end, extra)`` of a model that runs the layers ``start`` to
    ``end - 1`` of its *n_layers* layers ``extra`` more times, from
    ``<arch>.loop.count``, ``.loop.start`` and ``.loop.end``; ``(0, 0, 0)`` when
    it declares no such loop or an invalid one. *get* returns the positive
    integer under a key suffix, or 0.

    llama.cpp expands such a stack to ``n_layers + extra * (end - start)``
    layers. The extra ones share the weights of the layers they repeat and each
    keeps its own KV entry."""
    count, start, end = (get(suffix) for suffix in _GGUF_CORE_LOOP_SUFFIXES)
    if count > 1 and 0 < start < end <= n_layers:
        return start, end, count - 1
    return 0, 0, 0


def _gguf_attending_layers(path: Path, n_layers: int) -> "frozenset[int]":
    """Which of *n_layers* blocks actually hold a KV cache, read from the
    file's TENSOR NAMES. Returns an empty set - never raises - when that cannot
    be determined, which callers treat as 'no signal'.

    A hybrid that states ONE head_count_kv for a stack whose layers differ does
    not record which layers attend anywhere in its metadata. The tensor list
    does record it, unambiguously and with NO architecture table: an attending
    layer carries blk.<i>.attn_k / attn_v weights, and a linear-attention,
    state-space or short-convolution layer does not.

    Keyed on attn_k/attn_v SPECIFICALLY, never on a bare "attn": a hybrid
    carries blk.<i>.attn_norm.weight on every layer whether it attends or not,
    so matching the norm tensor would count the whole stack.

    For a split GGUF the tensor names of every part are read; empty when a part
    is missing or does not parse."""
    if split_gguf_parts(Path(path).name):
        parts = _gguf_all_parts_entries(path)
        if parts is None:
            return frozenset()
        names = [name for entries, _size, _start in parts for name, _off in entries]
        return _attending_layers_in(names, n_layers)
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_TENSOR_PROBE_BYTES)
    except OSError:
        return frozenset()
    try:
        if buf[:4] != b"GGUF":
            return frozenset()
        tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        if tensor_count > _GGUF_MAX_TENSOR_COUNT:
            return frozenset()  # a mis-parse, not a real model
        off = 24
        for _ in range(kv_count):           # skip the whole metadata block
            _key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off = _gguf_skip_value(buf, off + 4, vtype)
        names = []
        for _ in range(tensor_count):
            name, off = _gguf_read_string(buf, off)
            (n_dims,) = struct.unpack_from("<I", buf, off)
            if n_dims > _GGUF_MAX_TENSOR_DIMS:
                return frozenset()
            # n_dims (u32) + dims (u64 each) + ggml type (u32) + offset (u64)
            off += 4 + 8 * n_dims + 4 + 8
            names.append(name)
    except (struct.error, IndexError, UnicodeDecodeError):
        # Ran past the bounded read, or a malformed layout. Unlike the metadata
        # walk this CANNOT answer from a partial result: a truncated tensor list
        # under-counts attending layers, which would UNDER-charge the KV cache
        # and let it overflow VRAM. Refusing is the only safe partial answer.
        return frozenset()
    return _attending_layers_in(names, n_layers)


def _attending_layers_in(names, n_layers: int) -> "frozenset[int]":
    """The distinct blocks among the tensor *names* that carry
    ``blk.<i>.attn_k`` or ``blk.<i>.attn_v``; empty when a block index does not
    parse, when none does, or when there are more than *n_layers*."""
    attending = set()
    for name in names:
        if not name.startswith("blk."):
            continue
        if ".attn_k." not in name and ".attn_v." not in name:
            continue
        try:
            attending.add(int(name.split(".")[1]))
        except ValueError:
            return frozenset()  # an unexpected layout - refuse rather than guess
    # More attending layers than the stack has means the two disagree about what
    # they describe, so neither can be trusted.
    return frozenset(attending) if len(attending) <= n_layers else frozenset()


def gguf_kv_bytes_per_token(path: Path, kv_cache_type: Optional[str] = None) -> int:
    """KV-cache bytes per token for *path* with the cache stored as
    *kv_cache_type* (``localm.kv_cache.KV_CACHE_TYPES``; None means f16), read
    from the file's GGUF header. 0 under the same conditions as
    :func:`_gguf_f16_kv_bytes_per_token`. Raises ValueError for a
    *kv_cache_type* that is not a known type."""
    return kv_bytes_for_type(_gguf_f16_kv_bytes_per_token(path), kv_cache_type)


def _gguf_f16_kv_bytes_per_token(path: Path) -> int:
    """f16 KV-cache bytes per token, computed from *path*'s own GGUF header.

    Same formula as ``LlamaCpp._read_kv_bytes_per_token``, but read from the
    FILE rather than from a loaded model, so the offload decision (how many
    layers fit in VRAM) can be made BEFORE the model is loaded.

    K and V cache = (total KV heads across all layers) * head_dim, times 2 (K and
    V) and times 2 bytes/element (llama.cpp's default f16 type_k/type_v).

    "Across all layers" is the part a plain n_layers * n_head_kv gets wrong on a
    HYBRID architecture (Qwen3-Next, Granite 4 H, LFM2, Jamba, Falcon-H1 ...),
    where most layers use linear attention / a state-space model / a short
    convolution and keep a FIXED-size recurrent state instead of a KV cache that
    grows with the context. Those layers cost no per-token KV at all, so charging
    every layer over-charges by the ratio of attention layers to total layers.

    Such a file states head_count_kv one entry PER LAYER, and that array is the
    exact truth rather than an estimate, zeros included, so it is summed. When a
    hybrid instead states a single scalar (Qwen3-Next does) the file simply does
    not record which layers attend, so this returns 0 rather than a number that
    is confidently wrong.

    head_dim comes from
    the explicit ``attention.key_length``/``value_length`` keys when present
    (several architectures set a head_dim that is NOT n_embd/n_head) and falls
    back to n_embd // n_head otherwise.

    An encoder-decoder architecture (``_GGUF_ENCODER_DECODER_ARCHITECTURES``) is
    sized for its decoder stack, ``decoder_block_count`` (defaulting to
    ``block_count``), with a missing ``attention.head_count_kv`` read as
    ``attention.head_count``, as llama.cpp reads it.

    A looped model (Nanbeige4.2) runs its stack ``<arch>.num_loops`` times
    (default 1) and llama.cpp keeps one KV entry per loop and layer, so the
    total is multiplied by it. One that repeats only a range of its layers
    (inkling2_loop, :func:`_gguf_core_loop`) adds that range once per extra run.

    Returns 0 - never raises - when the file is not a readable GGUF, or the
    shape keys are absent, non-scalar, or non-positive. 0 means 'no signal', and
    the caller keeps its previous heuristic."""
    return _gguf_f16_kv_shape(path)[0]


def gguf_kv_largest_layer(path: Path) -> "tuple[float, bool]":
    """``(share, indexed)`` of the KV cache of *path*'s model, from its header:
    the part of a token's KV bytes that the layer with the most of them keeps
    (0.0 when the header does not give the shape, under the same conditions as
    :func:`_gguf_f16_kv_bytes_per_token`), and whether its attention picks the
    cells it reads by an index of its own. Never raises."""
    _total, share, indexed = _gguf_f16_kv_shape(path)
    return share, indexed


def _gguf_f16_kv_shape(path: Path) -> "tuple[int, float, bool]":
    """``(bytes, share, indexed)``: :func:`_gguf_f16_kv_bytes_per_token` and
    :func:`gguf_kv_largest_layer` of *path*, read once."""
    none = 0, 0.0, False
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return none

    architecture = None
    vals: dict = {}
    per_layer_kv: dict = {}
    compress: dict = {}
    recurrent_keys: set = set()
    try:
        if buf[:4] != b"GGUF":
            return none
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return none            # v1's 32-bit counts predate every arch we size
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            # Collect by FULL key and resolve against the architecture at the
            # end, so key order does not matter and an mmproj's parallel
            # "clip.*" attention block can never be mistaken for the LLM's.
            # A hybrid stack states head_count_kv once PER LAYER; that array is
            # read here rather than skipped.
            if key.endswith(_GGUF_KV_HEADS_SUFFIX) and vtype == _GGUF_TYPE_ARRAY:
                try:
                    per_layer_kv[key], off = _gguf_read_int_array(buf, off)
                    continue
                except struct.error:
                    pass        # not an integer array - skip it normally
            if key.endswith(_GGUF_COMPRESS_RATIOS_SUFFIX) and vtype == _GGUF_TYPE_ARRAY:
                try:
                    compress[key], off = _gguf_read_int_array(buf, off)
                    continue
                except struct.error:
                    pass        # not an integer array - skip it normally
            if any(key.endswith(s) for s in _GGUF_KV_SHAPE_SUFFIXES):
                try:
                    vals[key], off = _gguf_read_scalar(buf, off, vtype)
                    continue
                except struct.error:
                    pass        # not a scalar (array/string) - skip it normally
            # Note (by NAME only, no value read) that this file declares a
            # recurrent-state layer family, resolved against the architecture at
            # the end like everything else here.
            if any(infix in key for infix in _GGUF_RECURRENT_KEY_INFIXES):
                recurrent_keys.add(key)
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        # Truncated inside the bounded read, or a malformed layout. Fall through
        # and answer from whatever resolved cleanly; if that is not enough the
        # arithmetic below returns 0 and the caller falls back.
        pass

    if not architecture:
        return none

    def _get(suffix: str) -> int:
        v = vals.get(f"{architecture}{suffix}")
        return int(v) if isinstance(v, int) and v > 0 else 0

    n_layers = _get(".block_count")
    encoder_decoder = architecture in _GGUF_ENCODER_DECODER_ARCHITECTURES
    if encoder_decoder:
        # The KV cache holds the decoder stack, which defaults to block_count.
        n_layers = _get(".decoder_block_count") or n_layers

    start, end, extra = _gguf_core_loop(n_layers, _get)
    # Total KV heads summed over the whole stack. Every layer contributes on a
    # uniform architecture; on a hybrid only the attending layers do.
    per_layer = per_layer_kv.get(f"{architecture}{_GGUF_KV_HEADS_SUFFIX}")
    if per_layer is not None:
        # The array is the per-layer truth, so this is exact. It must describe
        # the same stack block_count does: a length mismatch means one of the
        # two is not what it appears to be, so refuse instead.
        if not n_layers or len(per_layer) != n_layers:
            return none
        total_kv_heads = (sum(v for v in per_layer if v > 0)
                          + extra * sum(v for v in per_layer[start:end] if v > 0))
        attending_layers = (sum(1 for v in per_layer if v > 0)
                            + extra * sum(1 for v in per_layer[start:end] if v > 0))
        largest = max(per_layer, default=0)
    else:
        n_head_kv = _get(_GGUF_KV_HEADS_SUFFIX)
        if not n_head_kv and encoder_decoder:
            n_head_kv = _get(".attention.head_count")
        if not n_layers or not n_head_kv:
            return none
        if any(k.startswith(f"{architecture}{infix}")
               for infix in _GGUF_RECURRENT_KEY_INFIXES for k in recurrent_keys):
            # Hybrid, but stated as ONE number for a stack whose layers differ,
            # so n_layers is the wrong multiplier and the metadata block does not
            # say what the right one is. The TENSOR NAMES do, so they are read
            # instead.
            attending = _gguf_attending_layers(path, n_layers)
            if not attending:
                return none        # could not tell - no signal, caller falls back
            repeated = sum(1 for il in attending if start <= il < end)
            attending_layers = len(attending) + extra * repeated
        else:
            attending_layers = n_layers + extra * (end - start)
        total_kv_heads = attending_layers * n_head_kv
        largest = n_head_kv
    if total_kv_heads <= 0:
        return none                # e.g. a fully recurrent stack: no KV cache
    loops = _get(".num_loops") or 1
    total_kv_heads *= loops
    share = largest / total_kv_heads
    indexer = attending_layers * loops * _indexer_bytes_per_layer(
        architecture, _get(".attention.indexer.key_length"),
        compress.get(f"{architecture}{_GGUF_COMPRESS_RATIOS_SUFFIX}"))

    k_len = _get(".attention.key_length")
    v_len = _get(".attention.value_length")
    if k_len and v_len:
        return total_kv_heads * (k_len + v_len) * 2 + indexer, share, bool(indexer)
    n_embd = _get(".embedding_length")
    n_head = _get(".attention.head_count")
    if not n_embd or not n_head:
        return none
    head_dim = n_embd // n_head
    if head_dim <= 0:
        return none
    return total_kv_heads * head_dim * 2 * 2 + indexer, share, bool(indexer)


# The same four key spellings llamacpp/_api.py's _MTP_META_KEYS checks for MTP
# eligibility, in the same priority order. Kept as its own tuple here rather
# than imported: model_manager/gguf.py is a dependency-light leaf module and
# llamacpp/_api.py sits a layer above it. See
# test_key_templates_stay_in_sync_with_api_py.
_MTP_NEXTN_KEY_TEMPLATES = (
    "{arch}.nextn_predict_layers",
    "{arch}.mtp_head_count",
    "nextn_predict_layers",
    "general.mtp_head_count",
)


def gguf_nextn_predict_layers(path: Path) -> "tuple[str, int]":
    """(architecture, nextn_predict_layers) read from *path*'s own GGUF header,
    before the model is loaded - the metadata half of the two-part check
    llama_model_mtp_support (llamacpp/_api.py) makes on an already-loaded
    model, so a VRAM preflight can answer the same question before one exists.

    Checks the same four key spellings llama_model_mtp_support's own
    _MTP_META_KEYS does (_MTP_NEXTN_KEY_TEMPLATES above), in the same
    priority order - the real upstream key first, then the tolerated
    alternates seen on third-party conversions - so a GGUF whose MTP metadata
    only carries an alternate spelling is not silently under-charged here
    while still getting a real draft context at load.

    Returns ("", 0) - never raises - when the file is not a readable GGUF or
    declares no architecture; (architecture, 0) when none of the four keys
    resolve to a positive integer for that architecture."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return "", 0

    architecture = None
    raw: dict = {}
    try:
        if buf[:4] != b"GGUF":
            return "", 0
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return "", 0
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if key in ("nextn_predict_layers", "general.mtp_head_count") or \
                    key.endswith((".nextn_predict_layers", ".mtp_head_count")):
                try:
                    raw[key], off = _gguf_read_scalar(buf, off, vtype)
                    continue
                except struct.error:
                    pass        # not a scalar - skip it normally
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        # Truncated within the bounded read, or a malformed layout. Fall
        # through and answer from whatever resolved cleanly.
        pass

    if not architecture:
        return "", 0
    for template in _MTP_NEXTN_KEY_TEMPLATES:
        key = template.replace("{arch}", architecture)
        val = raw.get(key)
        if isinstance(val, int) and val > 0:
            return architecture, val
    return architecture, 0


def gguf_mtp_draft_kv_bytes_per_token(path: Path, nextn_layers: int,
                                      kv_cache_type: Optional[str] = None) -> int:
    """MTP draft-context KV bytes per token for *nextn_layers* layers of *path*,
    with the cache stored as *kv_cache_type* (None means f16). 0 under the same
    conditions as :func:`_gguf_f16_mtp_draft_kv_bytes_per_token`. Raises
    ValueError for a *kv_cache_type* that is not a known type."""
    return kv_bytes_for_type(
        _gguf_f16_mtp_draft_kv_bytes_per_token(path, nextn_layers), kv_cache_type)


def _gguf_f16_mtp_draft_kv_bytes_per_token(path: Path, nextn_layers: int) -> int:
    """f16 KV-cache bytes per token for *nextn_layers* MTP/draft layers only -
    the rate llama.py's separate, smaller MTP draft context (its own KV cache,
    not the main model's) actually pays per token - read from *path*'s own
    GGUF header before the model is loaded.

    Same per-attending-layer shape formula as gguf_kv_bytes_per_token
    (head_count_kv heads * (key_length + value_length), or the
    embedding_length/head_count fallback, times 2 bytes/element for K and V),
    multiplied by *nextn_layers* instead of summed across the whole stack. A
    hybrid architecture's PER-LAYER head_count_kv array is reduced by its
    MAXIMUM entry rather than matched to a specific layer index: which
    physical layer(s) host the nextn head(s) is not stated anywhere in the
    file's metadata, and the maximum is the conservative direction for a VRAM
    preflight estimate.

    Returns 0 - never raises - when *nextn_layers* is <= 0, the file is not a
    readable GGUF, or the shape keys needed are absent, non-scalar, or
    non-positive."""
    if nextn_layers <= 0:
        return 0
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return 0

    architecture = None
    vals: dict = {}
    per_layer_kv: dict = {}
    compress: dict = {}
    try:
        if buf[:4] != b"GGUF":
            return 0
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return 0
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if key.endswith(_GGUF_KV_HEADS_SUFFIX) and vtype == _GGUF_TYPE_ARRAY:
                try:
                    per_layer_kv[key], off = _gguf_read_int_array(buf, off)
                    continue
                except struct.error:
                    pass        # not an integer array - skip it normally
            if key.endswith(_GGUF_COMPRESS_RATIOS_SUFFIX) and vtype == _GGUF_TYPE_ARRAY:
                try:
                    compress[key], off = _gguf_read_int_array(buf, off)
                    continue
                except struct.error:
                    pass        # not an integer array - skip it normally
            if any(key.endswith(s) for s in _GGUF_KV_SHAPE_SUFFIXES):
                try:
                    vals[key], off = _gguf_read_scalar(buf, off, vtype)
                    continue
                except struct.error:
                    pass        # not a scalar (array/string) - skip it normally
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        pass

    if not architecture:
        return 0

    def _get(suffix: str) -> int:
        v = vals.get(f"{architecture}{suffix}")
        return int(v) if isinstance(v, int) and v > 0 else 0

    per_layer = per_layer_kv.get(f"{architecture}{_GGUF_KV_HEADS_SUFFIX}")
    if per_layer is not None:
        positive = [v for v in per_layer if v > 0]
        n_head_kv = max(positive) if positive else 0
    else:
        n_head_kv = _get(_GGUF_KV_HEADS_SUFFIX)
    if n_head_kv <= 0:
        return 0

    k_len = _get(".attention.key_length")
    v_len = _get(".attention.value_length")
    if k_len and v_len:
        per_head_bytes = (k_len + v_len) * 2
    else:
        n_embd = _get(".embedding_length")
        n_head = _get(".attention.head_count")
        if not n_embd or not n_head:
            return 0
        head_dim = n_embd // n_head
        if head_dim <= 0:
            return 0
        per_head_bytes = head_dim * 2 * 2
    indexer = _indexer_bytes_per_layer(
        architecture, _get(".attention.indexer.key_length"),
        compress.get(f"{architecture}{_GGUF_COMPRESS_RATIOS_SUFFIX}"))
    return (n_head_kv * per_head_bytes + indexer) * nextn_layers


def gguf_attention_head_count(path: Path) -> int:
    """``<architecture>.attention.head_count`` read from *path*'s own GGUF
    header before the model is loaded. Returns 0 - never raises - when the
    file is not a readable GGUF, declares no architecture, or the key is
    absent or not a positive integer."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return 0
    architecture = None
    vals: dict = {}
    try:
        if buf[:4] != b"GGUF":
            return 0
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return 0
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if key.endswith(".attention.head_count"):
                try:
                    vals[key], off = _gguf_read_scalar(buf, off, vtype)
                    continue
                except struct.error:
                    pass        # not a scalar - skip it normally
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        pass
    if not architecture:
        return 0
    v = vals.get(f"{architecture}.attention.head_count")
    return int(v) if isinstance(v, int) and v > 0 else 0


def gguf_expert_count(path: Path) -> int:
    """Number of EXPERTS in *path*, or 0 when it is not a Mixture-of-Experts model.

    Read from the header's ``<arch>.expert_count`` before the model is loaded, so
    a placement decision that only makes sense for an MoE can tell the difference
    rather than silently doing nothing on a dense model.

    Separate from ``gguf_kv_bytes_per_token``: expert weights cost VRAM but
    contribute NOTHING to the KV cache. Returns 0 - never raises - on an
    unreadable or non-GGUF file, the same 'no signal' contract as the other
    probes here."""
    return gguf_expert_counts(path)[0]


def gguf_expert_counts(path: Path) -> "tuple[int, int]":
    """``(expert_count, expert_used_count)`` from *path*'s header: how many
    experts each MoE layer has and how many the router selects per token.
    ``(0, 0)`` for a dense model; ``expert_used_count`` is 0 when the header
    does not declare it. Never raises; an unreadable or non-GGUF file reads as
    ``(0, 0)``."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return 0, 0

    architecture = None
    counts: dict = {}
    try:
        if buf[:4] != b"GGUF":
            return 0, 0
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return 0, 0
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if key.endswith((".expert_count", ".expert_used_count")):
                try:
                    counts[key], off = _gguf_read_scalar(buf, off, vtype)
                    continue
                except struct.error:
                    pass
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        pass

    if not architecture:
        return 0, 0

    def _positive(key: str) -> int:
        value = counts.get(architecture + key)
        return int(value) if isinstance(value, int) and value > 0 else 0

    n_expert = _positive(".expert_count")
    return n_expert, (_positive(".expert_used_count") if n_expert else 0)


# The FUSED per-layer expert weight tensors, exactly as llama.cpp's converters
# name them: blk.<i>.ffn_gate_exps / ffn_down_exps / ffn_up_exps (and the fused
# ffn_gate_up_exps, and the ffn_*_chexps variants) - one tensor PER PROJECTION
# with every expert fused into it, not one tensor per expert. The same pattern
# as llama.cpp's own --n-cpu-moe (common.h LLM_FFN_EXPS_REGEX). The router
# (ffn_gate_inp) and any SHARED expert are excluded: they are read every token
# and are tiny, so llama.cpp never moves them.
#
# SINGLE SOURCE OF TRUTH: llamacpp/llama.py's _apply_cpu_moe builds its native
# tensor_buft_overrides regex from these SAME _MOE_TENSOR_PREFIX/_SUFFIX
# constants (imported from here), and gguf_moe_pinned_expert_bytes below sums
# exactly the tensors this pattern matches for its VRAM preflight estimate, so
# the two cannot disagree about what n_cpu_moe pins.
_MOE_TENSOR_PREFIX = r"blk\."
_MOE_TENSOR_SUFFIX = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"
# General matcher (not tied to one layer index) with the index as a capture
# group, derived from the SAME prefix/suffix so it can never drift from what
# _apply_cpu_moe actually builds per-layer.
_MOE_EXPERT_TENSOR_RE = re.compile(_MOE_TENSOR_PREFIX + r"(\d+)" + _MOE_TENSOR_SUFFIX)

# Tensor names llama.cpp keeps on the CPU for every load, regardless of
# n_gpu_layers or architecture. EXACT match required (the regex below anchors
# on the full ".weight" suffix): token_embd_norm is a different,
# GPU-offloadable tensor. See test_excludes_the_similarly_named_token_embd_norm.
_INPUT_LAYER_TENSOR_NAMES = (
    "token_embd", "position_embd", "token_types", "per_layer_token_embd",
    "masked_embd_centroids", "masked_embd_ordering",
)
_INPUT_LAYER_TENSOR_RE = re.compile(
    r"^(?:" + "|".join(_INPUT_LAYER_TENSOR_NAMES) + r")\.weight$")


def _gguf_tensor_offset_entries(
        path: Path) -> "Optional[tuple[list[tuple[str, int]], int, int]]":
    """Parse *path*'s GGUF header and tensor-info section into ``(entries,
    file_size, data_start)`` - *entries* is every tensor's ``(name, offset)``
    pair, sorted by offset (*offset* relative to *data_start*, the
    alignment-padded byte at which the tensor DATA section begins).

    The shared parse behind every by-name, offset-delta byte-accounting probe
    in this module (``gguf_moe_pinned_expert_bytes``,
    ``gguf_input_layer_bytes``): each only needs to filter *entries* by its
    own tensor-name pattern and sum ``next_offset - this_offset`` per match
    (the last entry's size comes from ``file_size - data_start`` instead, as
    it has no next tensor to diff against) - EXACT regardless of quantization
    scheme, with no per-type block-size table, as long as tensors are laid
    out contiguously in offset order, which every llama.cpp-produced GGUF is.

    A file that declares no tensors (the metadata-only first part of a split
    GGUF written with ``--no-tensor-first-split``) parses to an empty
    *entries* list.

    Returns ``None`` - never raises - on any parse failure: not a GGUF, GGUF
    v1, a truncated/malformed KV or tensor-info section, an implausible
    dims/string length, or a hostile KV array whose declared element count
    seeks past what Python's file API can address (``f.seek`` raising
    ``ValueError``, not ``OSError``, for an offset outside a ``Py_ssize_t``)."""
    try:
        file_size = path.stat().st_size
        with open(path, "rb") as f:
            return _gguf_offset_entries_from(f, file_size, path.name)
    except OSError as exc:
        logger.debug("gguf tensor-offset probe: could not read %s (%s)",
                     path.name, type(exc).__name__)
        return None


def _gguf_offset_entries_from(
        f, file_size: int, label: str) -> "Optional[tuple[list[tuple[str, int]], int, int]]":
    """``_gguf_tensor_offset_entries`` over *f*, a binary stream positioned at
    the start of a GGUF file of *file_size* bytes; *label* names it in the
    debug log. *f* may hold only a leading part of the file (a downloaded
    header): the parse needs the bytes up to the end of the tensor-info
    section and returns ``None`` when they are not all there. Never raises."""
    try:
        if f.read(4) != b"GGUF":
            return None
        (version,) = struct.unpack("<I", f.read(4))
        if not gguf_version_supported(version):
            return None
        tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
        for _ in range(kv_count):
            _gguf_read_string_stream(f)          # key (value unused here)
            (vtype,) = struct.unpack("<I", f.read(4))
            _gguf_skip_value_stream(f, vtype)
        entries = []
        for _ in range(tensor_count):
            name = _gguf_read_string_stream(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            if n_dims > _GGUF_MAX_TENSOR_DIMS:
                raise struct.error(f"implausible tensor n_dims {n_dims}")
            f.seek(8 * n_dims, 1)   # dims[] - unneeded for offset-delta sizing
            f.seek(4, 1)            # ggml_type - unneeded too
            (offset,) = struct.unpack("<Q", f.read(8))
            entries.append((name, offset))
        data_start = f.tell()
    # ValueError: an out-of-range seek from a hostile KV array count.
    except (OSError, struct.error, IndexError, UnicodeDecodeError,
            ValueError) as exc:
        logger.debug("gguf tensor-offset probe: could not parse %s (%s)",
                     label, type(exc).__name__)
        return None

    remainder = data_start % _GGUF_DEFAULT_ALIGNMENT
    if remainder:
        # Only the LAST tensor's size below depends on this: every other
        # tensor's size comes from the delta to the NEXT tensor's offset,
        # which cancels alignment padding out entirely. A file that overrides
        # the default alignment skews the last tensor's size by at most one
        # alignment unit.
        data_start += _GGUF_DEFAULT_ALIGNMENT - remainder
    entries.sort(key=lambda e: e[1])
    return entries, file_size, data_start


def _gguf_all_parts_entries(
        path: Path) -> "Optional[list[tuple[list[tuple[str, int]], int, int]]]":
    """``_gguf_tensor_offset_entries`` of every part of the model at *path*: one
    item for a single-file GGUF, one per part, in part order, for a split GGUF
    (any part's path may be given). ``None`` - never raises - when a part is
    missing or does not parse."""
    parts = split_gguf_parts(Path(path).name)
    paths = [Path(path).parent / p for p in parts] if parts else [Path(path)]
    out = []
    for part in paths:
        if not part.is_file():
            return None
        parsed = _gguf_tensor_offset_entries(part)
        if parsed is None:
            return None
        out.append(parsed)
    return out


def _gguf_read_string_stream(f) -> str:
    """Read a length-prefixed GGUF string from an open, positioned file
    handle, advancing past it. Streaming counterpart to ``_gguf_read_string``
    (which reads from an in-memory buffer): tensor-info parsing (see
    ``gguf_moe_pinned_expert_bytes``) must read PAST the entire metadata KV
    block, including whatever tokenizer vocabulary array it contains (routinely
    several MB for a 100k+-token vocab), so it cannot use the bounded 4 MB
    slurp ``gguf_kv_bytes_per_token``/``gguf_expert_count`` use."""
    (n,) = struct.unpack("<Q", f.read(8))
    if n > 10_000_000:
        # No real GGUF tensor/key name is anywhere near 10 MB; a huge length
        # here means the stream is misaligned or corrupt.
        raise struct.error("gguf string length implausible")
    data = f.read(n)
    if len(data) != n:
        raise struct.error("gguf string truncated")
    return data.decode("utf-8")


def _gguf_skip_value_stream(f, vtype: int) -> None:
    """Streaming counterpart to ``_gguf_skip_value`` - advance *f* past one
    GGUF metadata VALUE of type *vtype* by seeking, not by reading array/blob
    bytes into memory that nothing here needs."""
    if vtype == _GGUF_TYPE_STRING:
        _gguf_read_string_stream(f)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        (elem_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if elem_type == _GGUF_TYPE_STRING:
            for _ in range(count):
                _gguf_read_string_stream(f)
            return
        size = _GGUF_FIXED_TYPE_SIZES.get(elem_type)
        if size is None:
            raise struct.error(f"unsupported gguf array element type {elem_type}")
        try:
            f.seek(size * count, 1)
        except (OSError, ValueError, OverflowError) as exc:
            raise struct.error("gguf array runs past the end of the file") from exc
        return
    size = _GGUF_FIXED_TYPE_SIZES.get(vtype)
    if size is None:
        raise struct.error(f"unsupported gguf value type {vtype}")
    f.seek(size, 1)


# GGUF pads the tensor-info section to this many bytes before tensor DATA
# begins (the format's default; a file may override it via a general.alignment
# KV key). gguf_moe_pinned_expert_bytes does not read that key.
_GGUF_DEFAULT_ALIGNMENT = 32

# Largest general.alignment _gguf_header_layout accepts. The padding the
# rewriter appends is at most one alignment unit, so this bounds it.
_GGUF_MAX_ALIGNMENT = 1 << 20

# Sanity ceiling on a single tensor's dimension count, generous against
# GGML_MAX_DIMS (4 in every real ggml build) - guards against a corrupt/
# misaligned stream being read as an implausibly large dims array.
_GGUF_MAX_TENSOR_DIMS = 8


# Sentinel default for the *_parsed* override on gguf_moe_pinned_expert_bytes
# and gguf_input_layer_bytes below - distinct from a real, already-parsed
# ``None`` (a failed parse the caller already knows about), which must skip
# a second parse attempt rather than trigger one.
_UNSET = object()


def gguf_moe_pinned_expert_bytes(
        path: Path, n_pinned_layers: int,
        *, _parsed: object = _UNSET) -> Optional[int]:
    """Bytes occupied by the routed-expert weight tensors of the FIRST
    *n_pinned_layers* transformer layers - the exact tensors ``_apply_cpu_moe``
    (llamacpp/llama.py) pins to system RAM for an ``n_cpu_moe=N`` load (see
    ``_MOE_EXPERT_TENSOR_RE`` above for which tensors).

    Computed from each matching tensor's OFFSET DELTA in the file's own
    tensor-info section (see ``_gguf_tensor_offset_entries``) rather than
    decoding ggml's per-quantization-type block format - EXACT regardless of
    quantization scheme, with no per-type size table.

    *_parsed*, if given, is used instead of reading *path* again - an
    already-computed ``_gguf_tensor_offset_entries(path)`` result, or its
    ``None`` failure. Left unset (the default), *path* is parsed here exactly
    as before. For a split GGUF every part is read (``gguf_block_bytes``) and
    *_parsed* is not used.

    Returns ``None`` - never raises - when the file cannot be parsed as a
    GGUF, a part of a split GGUF is missing or does not parse, or
    *n_pinned_layers* is <= 0; the caller then falls back to charging
    the whole file. Returns ``0`` (a real answer, not a failure) when parsing
    succeeds but nothing in the pinned layer range matches - e.g. a dense
    model, where ``_apply_cpu_moe`` already treats ``n_cpu_moe`` as a no-op via
    its own ``gguf_expert_count() == 0`` guard."""
    if n_pinned_layers <= 0:
        return None
    if split_gguf_parts(Path(path).name):
        blocks = gguf_block_bytes(Path(path))
        if blocks is None:
            return None
        return sum(experts for layer, (_total, experts) in blocks.items()
                   if layer < n_pinned_layers)
    parsed = _gguf_tensor_offset_entries(path) if _parsed is _UNSET else _parsed
    if parsed is None:
        return None
    entries, file_size, data_start = parsed
    total = 0
    for idx, (name, offset) in enumerate(entries):
        m = _MOE_EXPERT_TENSOR_RE.search(name)
        if not m or int(m.group(1)) >= n_pinned_layers:
            continue
        nxt = entries[idx + 1][1] if idx + 1 < len(entries) else (file_size - data_start)
        size = nxt - offset
        if size > 0:
            total += size
    return total


def gguf_block_bytes(
        path: Path, *, _parsed: object = _UNSET) -> "Optional[dict[int, tuple[int, int]]]":
    """``{block index: (all tensor bytes, routed-expert tensor bytes)}`` for
    every ``blk.<i>.`` tensor, summed over every part of a split GGUF. The
    routed-expert tensors are the ones an ``n_cpu_moe`` load pins to system
    RAM for that block (see ``_MOE_EXPERT_TENSOR_RE``). Sizes are offset
    deltas, as in ``_gguf_tensor_offset_entries``.

    *_parsed*, if given, is used for a single-file model instead of reading
    *path* again (an already-computed ``_gguf_tensor_offset_entries(path)``
    result, or its ``None`` failure); a split model reads every part.

    ``None`` - never raises - when any part does not parse or a part of a
    split model is missing."""
    parts = split_gguf_parts(path.name)
    paths = [path.parent / p for p in parts] if parts else [path]
    blocks: dict = {}
    for part in paths:
        if not parts and _parsed is not _UNSET:
            parsed = _parsed
        elif not part.is_file():
            return None
        else:
            parsed = _gguf_tensor_offset_entries(part)
        if parsed is None:
            return None
        entries, file_size, data_start = parsed
        for idx, (name, offset) in enumerate(entries):
            if not name.startswith("blk."):
                continue
            head, _, _rest = name[4:].partition(".")
            if not head.isdigit():
                continue
            nxt = entries[idx + 1][1] if idx + 1 < len(entries) else (file_size - data_start)
            size = nxt - offset
            if size <= 0:
                continue
            total, experts = blocks.get(int(head), (0, 0))
            if _MOE_EXPERT_TENSOR_RE.search(name):
                experts += size
            blocks[int(head)] = (total + size, experts)
    return blocks


def gguf_moe_expert_bytes_by_layer(
        path: Path, *, _parsed: object = _UNSET) -> "Optional[dict[int, int]]":
    """Routed-expert weight bytes per transformer layer, ``{layer index:
    bytes}``, for the layers that have any (``gguf_block_bytes``). ``{}`` for
    a model with no expert tensors. ``None`` - never raises - when any part
    does not parse or a part of a split model is missing."""
    blocks = gguf_block_bytes(path, _parsed=_parsed)
    if blocks is None:
        return None
    return {layer: experts for layer, (_total, experts) in blocks.items() if experts > 0}


def gguf_input_layer_bytes(
        path: Path, *, _parsed: object = _UNSET) -> Optional[int]:
    """Bytes occupied by *path*'s input-layer tensors (see
    ``_INPUT_LAYER_TENSOR_NAMES`` above for exactly which ones and why) -
    llama.cpp keeps these on the CPU UNCONDITIONALLY, regardless of
    n_gpu_layers, so they never draw on a GPU load's VRAM budget.

    Computed from each matching tensor's OFFSET DELTA in the file's own
    tensor-info section (see ``_gguf_tensor_offset_entries``), the same exact,
    quantization-agnostic technique ``gguf_moe_pinned_expert_bytes`` uses.

    *_parsed*, if given, is used instead of reading *path* again - an
    already-computed ``_gguf_tensor_offset_entries(path)`` result, or its
    ``None`` failure. Left unset (the default), *path* is parsed here exactly
    as before.

    For a split GGUF, *path*'s sibling parts are read too, so an input tensor
    stored in a later part counts; a sibling part that is missing or does not
    parse adds nothing.

    Returns ``None`` - never raises - when the file cannot be parsed as a
    GGUF; the caller then falls back to charging the whole file. In practice
    every real LLM GGUF has at least a ``token_embd.weight``, so a successful
    parse returning ``0`` would itself be unusual - an embedding-only file, or
    a naming convention this probe does not yet know - but is returned as a
    real answer rather than raised, matching every other probe in this
    module's contract."""
    parsed = cast(
        "Optional[tuple[list[tuple[str, int]], int, int]]",
        _gguf_tensor_offset_entries(path) if _parsed is _UNSET else _parsed)
    if parsed is None:
        return None
    total = _input_layer_bytes_of(parsed)
    for part in split_gguf_parts(Path(path).name) or ():
        if part == Path(path).name:
            continue
        sibling = _gguf_tensor_offset_entries(Path(path).parent / part)
        if sibling is not None:
            total += _input_layer_bytes_of(sibling)
    return total


# Input-layer tensors llama.cpp only reads with GGML_OP_GET_ROWS (one row per
# token), so a token touches a row of each, never the whole table.
_ROW_LOOKUP_TENSOR_NAMES = ("token_embd", "position_embd", "token_types",
                            "per_layer_token_embd")


def gguf_row_lookup_bytes(path: Path, output_on_cpu: bool,
                          *, _parsed: object = _UNSET) -> Optional[int]:
    """Bytes of *path*'s row-lookup input tensors (``_ROW_LOOKUP_TENSOR_NAMES``),
    summed over every part of a split GGUF.

    ``token_embd.weight`` is left out when *output_on_cpu* is True and the model
    has no ``output.weight``: llama.cpp then uses it as the output matrix, which
    the CPU reads in full for every token.

    *_parsed*, if given, is used for a single-file model instead of reading
    *path* again (an already-computed ``_gguf_tensor_offset_entries(path)``
    result, or its ``None`` failure).

    ``None`` - never raises - when any part does not parse or a part of a
    split model is missing."""
    sizes = _tensor_sizes_by_name(Path(path), _parsed)
    if sizes is None:
        return None
    names = [n for n in _ROW_LOOKUP_TENSOR_NAMES
             if not (n == "token_embd" and output_on_cpu and "output.weight" not in sizes)]
    return sum(sizes.get(f"{n}.weight", 0) for n in names)


def _tensor_sizes_by_name(path: Path, _parsed: object = _UNSET) -> Optional[dict]:
    """Bytes of every tensor of *path* by tensor name, summed over every part of
    a split GGUF. *_parsed* is used for a single-file model instead of reading
    *path* again. ``None`` - never raises - when any part does not parse or a
    part of a split model is missing."""
    if split_gguf_parts(Path(path).name):
        all_parts = _gguf_all_parts_entries(Path(path))
    else:
        parsed = _gguf_tensor_offset_entries(path) if _parsed is _UNSET else _parsed
        all_parts = None if parsed is None else [
            cast("tuple[list[tuple[str, int]], int, int]", parsed)]
    if all_parts is None:
        return None
    sizes: dict[str, int] = {}
    for entries, file_size, data_start in all_parts:
        data_size = max(0, file_size - data_start)
        for idx, (name, offset) in enumerate(entries):
            nxt = entries[idx + 1][1] if idx + 1 < len(entries) else data_size
            start, end = min(offset, data_size), min(nxt, data_size)
            sizes[name] = sizes.get(name, 0) + max(0, end - start)
    return sizes


# Tensors the llama.cpp runtime keeps file-mapped (read on demand) whatever the
# load mode: a tensor an architecture creates with TENSOR_READ_LAZY that is
# larger than LAZY_TENSOR_MIN_BYTES (lazy_read::add, llama-model-loader.cpp:1192-1201).
# LAZY_PER_LAYER_EMBD_ARCHES create per_layer_token_embd that way (qwen4exp.cpp:257,
# gemma4.cpp:66, deepseek41.cpp:163, hy-v4-flash.cpp:236 at LAZY_TENSOR_SOURCE_TAG).
# LAZY_CHECKED_BUILDS are the provisioned runtime builds that rule and list hold
# for, each read at its own source: b13800, b13683, b13361, the Intel Mac build b13170 and the
# AMD ROCm build b1404 made from b13170's commit, b13029 with the ROCm build
# b1400 made from it, the AMD ROCm build b1415 made from b13614's commit, and
# the AMD ROCm build b1422 made from b13800's.
LAZY_TENSOR_SOURCE_TAG = "b13800"
LAZY_CHECKED_BUILDS = frozenset({"b13800", "b13683", "b13361", "b13170", "b1404", "b1404-cpu-b13170",
                                 "b13029", "b1400", "b1400-cpu-b13029",
                                 "b1415", "b1415-cpu-b13614",
                                 "b1422", "b1422-cpu-b13800"})
LAZY_TENSOR_MIN_BYTES = 4 * 1024 ** 3
LAZY_PER_LAYER_EMBD_ARCHES = frozenset({"qwen4exp", "gemma4", "deepseek41", "hy_v4_flash"})


def gguf_lazy_mapped_bytes(path: Path, *, min_bytes: int = LAZY_TENSOR_MIN_BYTES,
                           _parsed: object = _UNSET) -> Optional[int]:
    """Bytes of *path*'s tensors the runtime keeps file-mapped whatever the load
    mode: ``per_layer_token_embd.weight`` (summed over every part of a split
    GGUF) when ``general.architecture`` is in ``LAZY_PER_LAYER_EMBD_ARCHES`` and
    the tensor is larger than *min_bytes*, else 0.

    Offsets are clamped to the file's data section, so a damaged or crafted file
    cannot name a tensor larger than the file. ``None`` - never raises - when any
    part does not parse or a part of a split model is missing."""
    sizes = _tensor_sizes_by_name(Path(path), _parsed)
    if sizes is None:
        return None
    if gguf_architecture(Path(path)) not in LAZY_PER_LAYER_EMBD_ARCHES:
        return 0
    size = sizes.get("per_layer_token_embd.weight", 0)
    return size if size > min_bytes else 0


def gguf_head_input_layer_bytes(head: bytes, file_size: int) -> Optional[int]:
    """Bytes of the input-layer tensors (``_INPUT_LAYER_TENSOR_NAMES``) in the
    GGUF file of *file_size* bytes whose leading bytes are *head* (a header
    downloaded without the tensor data). ``None`` - never raises - when *head*
    does not hold the whole header and tensor-info section, or does not parse."""
    import io
    parsed = _gguf_offset_entries_from(io.BytesIO(head), file_size, "downloaded header")
    return None if parsed is None else _input_layer_bytes_of(parsed)


def gguf_head_summary(head: bytes) -> dict:
    """What the leading bytes *head* of a GGUF file say about the model, read
    as far as *head* reaches: ``architecture`` and ``type`` (``general.*``,
    str), ``tensor_count`` (int), and ``block_count`` and ``expert_count`` of
    that architecture (int). A key not read is absent; a buffer that is not a
    GGUF gives ``{}``. Never raises."""
    out: dict = {}
    off = 0
    try:
        if head[:4] != b"GGUF":
            return out
        (version,) = struct.unpack_from("<I", head, 4)
        if not gguf_version_supported(version):
            return out
        tensor_count, kv_count = struct.unpack_from("<QQ", head, 8)
        out["tensor_count"] = tensor_count
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(head, off)
            (vtype,) = struct.unpack_from("<I", head, off)
            off += 4
            arch = out.get("architecture")
            if key in ("general.architecture", "general.type") and vtype == _GGUF_TYPE_STRING:
                value, off = _gguf_read_string(head, off)
                out["architecture" if key == "general.architecture" else "type"] = value
            elif arch and key in (f"{arch}.block_count", f"{arch}.expert_count"):
                value, off = _gguf_read_scalar(head, off, vtype)
                out[key.rsplit(".", 1)[1]] = int(value)
            else:
                off = _gguf_skip_value(head, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError, ValueError) as exc:
        logger.debug("gguf header summary: read stops at byte %d of %d (%s)",
                     off, len(head), type(exc).__name__)
    return out


def _input_layer_bytes_of(parsed: "tuple[list[tuple[str, int]], int, int]") -> int:
    """Bytes of the input-layer tensors in one file's ``_gguf_tensor_offset_entries``
    result."""
    entries, file_size, data_start = parsed
    total = 0
    for idx, (name, offset) in enumerate(entries):
        if not _INPUT_LAYER_TENSOR_RE.match(name):
            continue
        nxt = entries[idx + 1][1] if idx + 1 < len(entries) else (file_size - data_start)
        size = nxt - offset
        if size > 0:
            total += size
    return total


# The metadata keys of the Mamba-family recurrent state, as "<arch>" + suffix.
_GGUF_SSM_SUFFIXES = (
    ".ssm.conv_kernel",
    ".ssm.state_size",
    ".ssm.inner_size",
    ".ssm.group_count",
)

# Tensor that marks a layer as keeping a recurrent state: a linear-attention,
# state-space or gated-delta-net layer carries it and an attending layer does not.
_RECURRENT_LAYER_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ssm_conv1d\.")

# llama.cpp stores both recurrent tensors (conv and ssm state) as f32.
_RECURRENT_STATE_ELEMENT_BYTES = 4


def gguf_recurrent_state_bytes(path: Path, *, _parsed: object = _UNSET) -> int:
    """Bytes of ONE copy of *path*'s recurrent state across every layer that
    keeps one, read from the file's own header before the model is loaded.

    Per recurrent layer llama.cpp holds a conv state of
    ``(conv_kernel - 1) * (inner_size + 2 * group_count * state_size)`` and an
    ssm state of ``state_size * inner_size`` elements, both f32. The layers that
    keep one are those carrying a ``blk.<i>.ssm_conv1d`` tensor, so a hybrid's
    attending layers and its MTP/nextn layer add nothing.

    A hybrid stack keeps this state at a FIXED size however long the context is;
    the context allocates it once per sequence slot (see the caller for the copy
    count). Returns 0 - never raises - when the file is not a readable GGUF,
    declares no conv_kernel/state_size/inner_size, or has no recurrent layer; 0
    means 'no signal' and the caller charges nothing for it.

    *_parsed*, if given, is a precomputed ``_gguf_tensor_offset_entries(path)``
    result (or its ``None`` failure), used instead of parsing *path* again for
    a single-file GGUF. A split GGUF reads the tensor names of every part, and
    answers 0 when a part is missing or does not parse."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return 0

    architecture = None
    vals: dict = {}
    try:
        if buf[:4] != b"GGUF":
            return 0
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return 0
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if any(key.endswith(s) for s in _GGUF_SSM_SUFFIXES):
                try:
                    vals[key], off = _gguf_read_scalar(buf, off, vtype)
                    continue
                except struct.error:
                    pass        # not a scalar - skip it normally
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        # Truncated inside the bounded read, or a malformed layout. Answer from
        # whatever resolved cleanly; a missing key returns 0 below.
        pass

    if not architecture:
        return 0

    def _get(suffix: str) -> int:
        v = vals.get(f"{architecture}{suffix}")
        return int(v) if isinstance(v, int) and v > 0 else 0

    conv_kernel = _get(".ssm.conv_kernel")
    state_size = _get(".ssm.state_size")
    inner_size = _get(".ssm.inner_size")
    group_count = _get(".ssm.group_count")
    if not (conv_kernel and state_size and inner_size):
        return 0

    if split_gguf_parts(Path(path).name):
        parts = _gguf_all_parts_entries(path)
    else:
        parsed = cast(
            "Optional[tuple[list[tuple[str, int]], int, int]]",
            _gguf_tensor_offset_entries(path) if _parsed is _UNSET else _parsed)
        parts = None if parsed is None else [parsed]
    if parts is None:
        return 0
    recurrent_layers = {int(m.group(1)) for entries, _size, _start in parts
                        for name, _off in entries
                        if (m := _RECURRENT_LAYER_TENSOR_RE.match(name))}
    if not recurrent_layers:
        return 0

    conv = (conv_kernel - 1) * (inner_size + 2 * group_count * state_size)
    ssm = state_size * inner_size
    return len(recurrent_layers) * (conv + ssm) * _RECURRENT_STATE_ELEMENT_BYTES


_LLAMA_MAX_LAYERS = 512


def _gguf_split_layout_meta(path: Path) -> "Optional[tuple[int, int]]":
    """``(block_count, n_vocab)`` from *path*'s GGUF metadata, or ``None`` when
    either is missing or the header does not parse. ``n_vocab`` is the length
    of the ``tokenizer.ggml.tokens`` array. Never raises.

    ``block_count`` is llama.cpp's LOGICAL layer count: a looped model
    (``<arch>.num_loops`` > 1, or a repeated range, :func:`_gguf_core_loop`) is
    expanded to ``block_count * num_loops`` layers, or by the range once per
    extra run, each with its own KV entry, and ``llama_model_n_layer`` reports
    that count after load. A count above llama.cpp's LLAMA_MAX_LAYERS (512) is
    a load llama.cpp aborts, so it reads as ``None``."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            (version,) = struct.unpack("<I", f.read(4))
            if not gguf_version_supported(version):
                return None
            _tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            architecture = None
            scalars: dict = {}
            n_vocab = 0
            for _ in range(kv_count):
                key = _gguf_read_string_stream(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                    architecture = _gguf_read_string_stream(f)
                    continue
                if key == "tokenizer.ggml.tokens" and vtype == _GGUF_TYPE_ARRAY:
                    (elem_type,) = struct.unpack("<I", f.read(4))
                    (count,) = struct.unpack("<Q", f.read(8))
                    if elem_type != _GGUF_TYPE_STRING:
                        return None
                    n_vocab = count
                    for _ in range(count):
                        _gguf_read_string_stream(f)
                    continue
                if (key.endswith((".block_count", ".num_loops", *_GGUF_CORE_LOOP_SUFFIXES))
                        and vtype in _GGUF_SCALAR_FORMATS):
                    fmt = _GGUF_SCALAR_FORMATS[vtype]
                    (scalars[key],) = struct.unpack(fmt, f.read(_GGUF_FIXED_TYPE_SIZES[vtype]))
                    continue
                _gguf_skip_value_stream(f, vtype)
    except (OSError, struct.error, IndexError, UnicodeDecodeError,
            ValueError) as exc:
        logger.debug("gguf split-layout probe: could not parse %s (%s)",
                     path.name, type(exc).__name__)
        return None
    block_count = scalars.get(f"{architecture}.block_count") if architecture else None
    if not isinstance(block_count, int) or block_count <= 0 or n_vocab <= 0:
        return None

    def _get(suffix: str) -> int:
        v = scalars.get(f"{architecture}{suffix}")
        return int(v) if isinstance(v, int) and v > 0 else 0

    start, end, extra = _gguf_core_loop(block_count, _get)
    logical = (block_count + extra * (end - start)) * (_get(".num_loops") or 1)
    if logical > block_count and logical > _LLAMA_MAX_LAYERS:
        return None
    return logical, n_vocab


_VOCAB_SIGNATURE_KEYS = {
    "tokenizer.ggml.model": "model",
    "tokenizer.ggml.add_bos_token": "add_bos",
    "tokenizer.ggml.add_eos_token": "add_eos",
    "tokenizer.ggml.bos_token_id": "bos",
    "tokenizer.ggml.eos_token_id": "eos",
}


def gguf_file_bytes(path: Path) -> int:
    """Bytes of the GGUF at *path* on disk, every part of a split GGUF summed;
    0 when no part exists. Never raises."""
    try:
        path = Path(path)
        parts = split_gguf_parts(path.name)
        if parts:
            return sum((path.parent / part).stat().st_size
                       for part in parts if (path.parent / part).is_file())
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def gguf_vocab_signature(path: Path) -> Optional[dict]:
    """The vocabulary a GGUF declares, from its metadata, without loading it:
    ``{"model", "tokens", "add_bos", "add_eos", "bos", "eos"}`` where
    ``model`` is ``tokenizer.ggml.model``, ``tokens`` the
    ``tokenizer.ggml.tokens`` list and the rest the matching ``tokenizer.ggml.*``
    values, None for a key the file does not carry. None when the file has no
    token list or the header does not parse. Never raises."""
    out: dict = {name: None for name in _VOCAB_SIGNATURE_KEYS.values()}
    out["tokens"] = None
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            (version,) = struct.unpack("<I", f.read(4))
            if version < 2:
                return None
            _tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            for _ in range(kv_count):
                key = _gguf_read_string_stream(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key == "tokenizer.ggml.tokens" and vtype == _GGUF_TYPE_ARRAY:
                    (elem_type,) = struct.unpack("<I", f.read(4))
                    (count,) = struct.unpack("<Q", f.read(8))
                    if elem_type != _GGUF_TYPE_STRING:
                        return None
                    out["tokens"] = [_gguf_read_string_stream(f) for _ in range(count)]
                    continue
                name = _VOCAB_SIGNATURE_KEYS.get(key)
                if name == "model" and vtype == _GGUF_TYPE_STRING:
                    out[name] = _gguf_read_string_stream(f)
                    continue
                if name is not None and vtype in _GGUF_SCALAR_FORMATS:
                    fmt = _GGUF_SCALAR_FORMATS[vtype]
                    (out[name],) = struct.unpack(fmt, f.read(_GGUF_FIXED_TYPE_SIZES[vtype]))
                    continue
                _gguf_skip_value_stream(f, vtype)
    except (OSError, struct.error, IndexError, UnicodeDecodeError, ValueError) as exc:
        logger.debug("gguf vocab probe: could not parse %s (%s)", Path(path).name,
                     type(exc).__name__)
        return None
    if not out["tokens"]:
        return None
    return out


def gguf_split_layout(path: Path) -> Optional[dict]:
    """What llama.cpp's layer split places, read from *path*'s own GGUF
    header(s): ``{"block_count", "n_vocab", "tensor_bytes"}``, where
    ``tensor_bytes`` maps every tensor name to its size in bytes, summed over
    every part of a split GGUF.

    ``block_count`` includes any MTP / nextn layers and is llama.cpp's
    ``n_layer_all`` for a looped model (see :func:`_gguf_split_layout_meta`):
    the loops' extra layers share the weights of the ones they repeat, so only
    ``blk.0`` to ``blk.<physical block_count - 1>`` appear in ``tensor_bytes``.
    Sizes are offset deltas, as in
    ``_gguf_tensor_offset_entries``. Returns ``None`` - never raises - when
    the metadata or any part's tensor section does not parse, or a part of a
    split model is missing."""
    meta = _gguf_split_layout_meta(path)
    if meta is None:
        return None
    parts = split_gguf_parts(path.name)
    paths = [path.parent / p for p in parts] if parts else [path]
    tensor_bytes: dict = {}
    for part in paths:
        if not part.is_file():
            return None
        parsed = _gguf_tensor_offset_entries(part)
        if parsed is None:
            return None
        entries, file_size, data_start = parsed
        for idx, (name, offset) in enumerate(entries):
            nxt = entries[idx + 1][1] if idx + 1 < len(entries) else (file_size - data_start)
            tensor_bytes[name] = max(0, nxt - offset)
    return {"block_count": meta[0], "n_vocab": meta[1], "tensor_bytes": tensor_bytes}


def _gguf_declared_min_size(path: Path) -> Optional[int]:
    """The smallest *path* could possibly be and still hold every tensor its
    own GGUF header declares: the byte offset, from the start of the file, at
    which the LAST tensor's data begins. Tensor-info offsets are relative to
    the start of the tensor-data section (right after the KV+tensor-info
    block, padded to the header's ``general.alignment``, else 32) - the same layout gguf_moe_pinned_expert_bytes
    above walks, and this mirrors its parsing.

    NOT the full expected file size: that needs each tensor's exact byte
    length, which depends on its ggml quantization type's block size. So a file
    truncated INSIDE its last tensor's own data - past where that tensor starts
    but before it ends - still passes this check; only truncation before the
    last tensor's data even starts is caught.

    Returns None - never raises - for a header that declares no tensor (there is
    no tensor data to cut) and whenever the header cannot be parsed this
    way (a GGUF v1 file, an implausible tensor/kv count, a truncation inside
    the KV or tensor-info section itself, a corrupt/hostile KV array whose
    declared element count seeks past what Python's file API can address, or
    any other parse failure): the caller must treat that as no signal, never
    as proof of truncation."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            (version,) = struct.unpack("<I", f.read(4))
            if not gguf_version_supported(version):
                return None
            tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
            if tensor_count > _GGUF_MAX_TENSOR_COUNT:
                return None
            alignment = _GGUF_DEFAULT_ALIGNMENT
            for _ in range(kv_count):
                key = _gguf_read_string_stream(f)
                (vtype,) = struct.unpack("<I", f.read(4))
                if key == "general.alignment" and vtype == _GGUF_TYPE_UINT32:
                    (declared_alignment,) = struct.unpack("<I", f.read(4))
                    if declared_alignment > 0:
                        alignment = declared_alignment
                else:
                    _gguf_skip_value_stream(f, vtype)
            max_offset = 0
            for _ in range(tensor_count):
                _gguf_read_string_stream(f)          # name (unused here)
                (n_dims,) = struct.unpack("<I", f.read(4))
                if n_dims > _GGUF_MAX_TENSOR_DIMS:
                    raise struct.error(f"implausible tensor n_dims {n_dims}")
                f.seek(8 * n_dims, 1)   # dims[] - unneeded for a min-size check
                f.seek(4, 1)            # ggml_type - unneeded too
                (offset,) = struct.unpack("<Q", f.read(8))
                if offset > max_offset:
                    max_offset = offset
            data_start = f.tell()
    # ValueError: an out-of-range seek from a hostile KV array count.
    except (OSError, struct.error, IndexError, UnicodeDecodeError, ValueError):
        return None

    if tensor_count == 0:
        return None
    remainder = data_start % alignment
    if remainder:
        data_start += alignment - remainder
    return data_start + max_offset


_GGUF_DECISION_KEY_PREFIX = "pplx_decider."
_GGUF_DECISION_KEY_INFIX = ".decision."


def _is_decision_key(key: str) -> bool:
    """True for a metadata key only a decision model's converter writes: the
    ``pplx_decider.*`` block of Perplexity's decider, or an
    ``"<architecture>.decision.*"`` key (``qwen35.decision.type`` of Bespoke
    Nimble and JEV)."""
    if key.startswith(_GGUF_DECISION_KEY_PREFIX):
        return True
    head, sep, rest = key.partition(".")
    return bool(head) and sep == "." and ("." + rest).startswith(_GGUF_DECISION_KEY_INFIX)


def _gguf_metadata_probe(path: Path) -> dict:
    """Best-effort read of the GGUF header metadata needed for model-role
    detection: ``general.architecture``, ``general.type``, ``adapter.type`` and
    whether any ``*.pooling_type`` key is present. The result carries the keys
    ``architecture``, ``general_type``, ``adapter_type``, ``has_pooling_type``
    ``has_decision_keys`` and ``non_causal``; a string key the file does not declare is None. Reads
    only a bounded prefix of the file (see
    ``_GGUF_META_PROBE_BYTES`` - real metadata always precedes the large
    tokenizer vocab arrays and tensor data), never the whole model. Returns
    ``{}`` on any parse failure or truncation within that bound; it never
    raises, and the caller falls back to its pre-existing classification. A
    truncation or malformed key AFTER a definitive signal was already resolved
    (e.g. a huge multilingual tokenizer vocab array following an early
    general.architecture="bert" key) returns that already-resolved signal
    rather than discarding it."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return {}
    architecture = None
    general_type = None
    adapter_type = None
    has_pooling_type = False
    pooling_type = None
    has_classifier_labels = False
    has_decision_keys = False
    non_causal = False
    try:
        if buf[:4] != b"GGUF":
            return {}
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            # v1 used 32-bit tensor/kv counts and predates every architecture
            # this detector cares about; no signal rather than mis-parsing it
            # with the v2+ 64-bit layout.
            return {}
        tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            # The classification is decided (an embedding architecture or a
            # pooling_type key was seen), so only the model-parameter keys that
            # precede the tokenizer arrays remain worth reading.
            if (key.startswith("tokenizer.ggml.")
                    and (has_pooling_type or has_decision_keys
                         or architecture in _GGUF_EMBEDDING_ARCHITECTURES
                         or architecture in GGUF_TEXT_ENCODER_ARCHITECTURES)):
                break
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
            elif key == "general.type" and vtype == _GGUF_TYPE_STRING:
                general_type, off = _gguf_read_string(buf, off)
            elif key == "adapter.type" and vtype == _GGUF_TYPE_STRING:
                adapter_type, off = _gguf_read_string(buf, off)
            else:
                if key.endswith(".pooling_type"):
                    has_pooling_type = True
                    if (architecture is not None
                            and key == f"{architecture}.pooling_type"
                            and vtype in _GGUF_INT32_TYPES):
                        pooling_type = struct.unpack_from(
                            "<i" if vtype == _GGUF_TYPE_INT32 else "<I",
                            buf, off)[0]
                elif key.endswith(".classifier.output_labels"):
                    has_classifier_labels = True
                elif _is_decision_key(key):
                    has_decision_keys = True
                elif key.endswith(".attention.causal") and vtype == _GGUF_TYPE_BOOL:
                    non_causal = not struct.unpack_from("<?", buf, off)[0]
                off = _gguf_skip_value(buf, off, vtype)
            if pooling_type == _GGUF_POOLING_RANK:
                break
    except (struct.error, IndexError, UnicodeDecodeError):
        # Truncated within our bounded read, or a malformed/unexpected layout -
        # fall through and report whatever was already resolved before the
        # failure, rather than discarding a signal found earlier in the walk.
        pass
    return {"architecture": architecture, "has_pooling_type": has_pooling_type,
            "pooling_type": pooling_type,
            "has_classifier_labels": has_classifier_labels,
            "has_decision_keys": has_decision_keys,
            "non_causal": non_causal, "general_type": general_type,
            "adapter_type": adapter_type}


_GGUF_PRE_TOKENIZER_KEY = "tokenizer.ggml.pre"


def gguf_pretokenizer(path: Path) -> Optional[str]:
    """The ``tokenizer.ggml.pre`` string a GGUF declares, or ``None`` when the
    file declares none within the bounded read or the header could not be
    read or parsed.

    Reads only ``_GGUF_META_PROBE_BYTES`` and stops at the key, so a file whose
    metadata puts the key after a large array reports ``None`` rather than the
    value. Never raises.
    """
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return None
    try:
        if buf[:4] != b"GGUF":
            return None
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return None
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == _GGUF_PRE_TOKENIZER_KEY and vtype == _GGUF_TYPE_STRING:
                value, _off = _gguf_read_string(buf, off)
                return value
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        pass
    return None


_GGUF_GENERAL_TYPE_KEY = "general.type"


def gguf_general_type(path: Path) -> Optional[str]:
    """The ``general.type`` string a GGUF declares, or ``None`` when it declares
    none within the bounded read or the header could not be read or parsed.
    Never raises."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return None
    try:
        if buf[:4] != b"GGUF":
            return None
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return None
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == _GGUF_GENERAL_TYPE_KEY and vtype == _GGUF_TYPE_STRING:
                value, _off = _gguf_read_string(buf, off)
                return value
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        pass
    return None


# (path, mtime_ns, size) of the files gguf_damaged_reason found complete.
_COMPLETE: set = set()
_COMPLETE_LOCK = threading.Lock()
_COMPLETE_MAX = 256


class _PastEndOfFile(Exception):
    """A GGUF header reaches past the end of its file."""


def _gguf_header_damage(path: Path, size: int) -> Optional[str]:
    """The reason the header of the GGUF file *path* (*size* bytes) is damaged:
    the file does not start with the GGUF signature, declares GGUF version 0, or
    ends before its own header does. None for anything else, including a header
    this cannot follow (an unknown value type) and an unreadable file."""
    try:
        with open(path, "rb") as f:
            def take(n: int) -> bytes:
                data = f.read(n)
                if len(data) != n:
                    raise _PastEndOfFile
                return data

            def skip(n: int) -> None:
                if n > size - f.tell():
                    raise _PastEndOfFile
                f.seek(n, 1)

            def number(fmt: str) -> int:
                return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

            def skip_string() -> None:
                skip(number("<Q"))

            if size == 0:
                return "the file is empty"
            if f.read(4) != b"GGUF":
                return "it does not start with the GGUF file signature"
            version = number("<I")
            if version == 0:
                return "its header declares GGUF version 0"
            if not gguf_version_supported(version):
                return None
            tensors, pairs = number("<Q"), number("<Q")
            for _ in range(pairs):
                skip_string()
                kind, count = number("<I"), 1
                if kind == _GGUF_TYPE_ARRAY:
                    kind, count = number("<I"), number("<Q")
                if kind == _GGUF_TYPE_STRING:
                    for _ in range(count):
                        skip_string()
                    continue
                width = _GGUF_FIXED_TYPE_SIZES.get(kind)
                if width is None:
                    return None
                skip(width * count)
            for _ in range(tensors):
                skip_string()
                skip(8 * number("<I") + 4 + 8)
    except _PastEndOfFile:
        return f"the file ends after {size} bytes, inside its own header"
    except OSError:
        return None
    return None


def gguf_damaged_reason(path: Path) -> Optional[str]:
    """The reason the GGUF file *path* is damaged, or None when nothing shows it:
    a damaged header (:func:`_gguf_header_damage`), or a file shorter than the
    byte its own header says its last tensor starts at. A truncation inside the
    last tensor's own data gives None, and so does a file whose header declares a
    version this does not read. A file found complete is not read again while its
    path, modification time and size stay the same. Never raises."""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns, st.st_size)
    with _COMPLETE_LOCK:
        if key in _COMPLETE:
            return None
    size = st.st_size
    declared = _gguf_declared_min_size(path)
    if declared is None:
        return _gguf_header_damage(path, size) if stat.S_ISREG(st.st_mode) else None
    if size >= declared:
        with _COMPLETE_LOCK:
            if len(_COMPLETE) >= _COMPLETE_MAX:
                _COMPLETE.clear()
            _COMPLETE.add(key)
        return None
    return (f"the file is {size} bytes but its header says its last tensor starts at "
            f"byte {declared}")


def gguf_unusable_reason(path: Path) -> Optional[str]:
    """The sentence explaining why the GGUF file *path* cannot be registered or
    loaded as a model (unsupported GGUF version, byte-swapped file, importance
    matrix), or None when nothing is wrong with it. Never raises."""
    reason = gguf_file_refusal(path)
    if reason is not None:
        return reason
    if gguf_general_type(path) == "imatrix":
        return GGUF_IMATRIX_REFUSAL
    return None


def gguf_decision_signal(path: Path, meta: Optional[dict] = None) -> bool:
    """True when *path*'s own GGUF metadata marks it as a decision model: it
    carries a ``pplx_decider.*`` key or an ``"<architecture>.decision.*"`` key.
    Such a model answers typed questions with per-option probabilities and has
    no chat head, although its ``general.architecture`` is a chat one
    (``qwen35``). *meta*, when given, is an already-computed
    ``_gguf_metadata_probe(path)`` result."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    return bool(meta.get("has_decision_keys"))


def gguf_embedding_signal(path: Path, meta: Optional[dict] = None) -> bool:
    """True when *path*'s own GGUF metadata marks it as an embedding/pooling
    model rather than a causal-chat LLM: either its ``general.architecture`` is
    one of llama.cpp's dedicated encoder/embedding architectures
    (``_GGUF_EMBEDDING_ARCHITECTURES``), or it carries a
    ``"<architecture>.pooling_type"`` key at all - llama.cpp's converter only
    writes that key for a pooling-configured export (e.g. Qwen3-Embedding,
    gte-Qwen2, e5-mistral all reuse a decoder architecture whose
    general.architecture is unchanged from the chat variant, so the pooling-type
    key is the only signal that catches them), or it declares
    ``"<architecture>.attention.causal"`` false. A diffusion language model
    (``GGUF_DIFFUSION_ARCHITECTURES``) is never an embedding model, whatever it
    declares. All are hard metadata baked
    into the file itself - never a filename guess. Used by
    ``_detect_local_model_type`` (local add + folder auto-sync) and by
    ``pull.py`` (a freshly-downloaded remote GGUF).

    *meta*, when given, is an already-computed ``_gguf_metadata_probe(path)``
    result, so a caller that already has one (``_detect_local_model_type``,
    which also needs the architecture string) passes it in rather than reading
    the same bytes a second time. Defaults to None (reads *path* itself)."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    arch = meta.get("architecture")
    if arch in GGUF_DIFFUSION_ARCHITECTURES:
        return False
    if arch in _GGUF_EMBEDDING_ARCHITECTURES:
        return True
    if meta.get("has_pooling_type") or meta.get("has_classifier_labels"):
        return True
    # llama.cpp reads "<arch>.attention.causal"; a file declaring it false is
    # an encoder, not a text generator.
    return (bool(meta.get("non_causal")) and arch not in _GGUF_NON_CHAT_ARCHITECTURES
            and arch not in _GGUF_ENCODER_DECODER_ARCHITECTURES)


# The tensors llama.cpp loads as the classification head of a reranker or
# classifier ("cls" and "cls.output" in its tensor table). A model with either
# one produces a score; a model with neither pools to a plain embedding.
_GGUF_CLASSIFIER_HEAD_TENSORS = frozenset({"cls.weight", "cls.output.weight"})


def gguf_classifier_head_tensors(path: Path) -> Optional[frozenset]:
    """The classification-head tensors (``cls.weight`` / ``cls.output.weight``)
    present in the GGUF at *path*, as a possibly empty frozenset.

    None - "could not tell" - when the tensor list cannot be read in full: an
    unreadable or malformed header, a header that lists no tensors, or one part
    of a split GGUF (the head may sit in another part). An empty frozenset is a confirmed answer: the complete
    tensor list was read and holds no head."""
    if _SPLIT_GGUF_RE.match(Path(path).name):
        return None
    parsed = _gguf_tensor_offset_entries(Path(path))
    if parsed is None or not parsed[0]:
        return None
    return frozenset(name for name, _offset in parsed[0]
                     if name in _GGUF_CLASSIFIER_HEAD_TENSORS)


_GGUF_SD_TENSOR_PREFIXES = ("model.diffusion_model.", "first_stage_model.")


# families.FileInfo kind -> the registry type an image/video model file of that
# kind registers as.
MEDIA_KIND_TYPES = {
    "diffusion": "diffusion-unet", "checkpoint": "diffusion-unet", "vae": "vae",
    "lora": "lora", "clip_l": "text-encoder", "clip_g": "text-encoder",
    "clip_h": "text-encoder", "t5xxl": "text-encoder", "umt5": "text-encoder",
    "byt5": "text-encoder", "clip_vision": "text-encoder",
    "controlnet": "controlnet", "textual_inversion": "textual-inversion",
    "upscaler": "upscaler", "music": "diffusion-unet",
}


def gguf_media_component_type(path: Path, meta: Optional[dict] = None) -> Optional[str]:
    """The registry type of the GGUF at *path* when it declares no
    ``general.architecture`` and its tensors are an image or video model file:
    ``diffusion-unet`` for a UNet/DiT or full checkpoint (tensors under
    ``model.diffusion_model.``, a VAE under ``first_stage_model.``, or a
    diffusion transformer ``localm.media.sdcpp.families`` recognises by its
    bare tensor names, such as a FLUX.1 transformer's ``double_blocks.``),
    ``text-encoder`` for a CLIP/T5 text encoder, ``vae`` for a VAE and ``lora``
    for an image-model LoRA. None when it declares an architecture, is one
    part of a split GGUF, its tensors cannot be read or it lists none, or they
    are none of these (an LLM's tensors included).

    *meta* is an already-computed ``_gguf_metadata_probe(path)`` result."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    if not meta or meta.get("architecture"):
        return None
    if _SPLIT_GGUF_RE.match(Path(path).name):
        return None
    parsed = _gguf_tensor_offset_entries(Path(path))
    if parsed is None or not parsed[0]:
        return None
    if any(name.startswith(_GGUF_SD_TENSOR_PREFIXES) for name, _offset in parsed[0]):
        return "diffusion-unet"
    from localm.media.sdcpp.families import classify_tensors, read_tensors
    read = read_tensors(Path(path))
    if read is None:
        return None
    info = classify_tensors(read[0], read[1])
    if info.kind == "lora" and info.family == "llm":
        return None
    return MEDIA_KIND_TYPES.get(info.kind)


def gguf_sd_checkpoint(path: Path, meta: Optional[dict] = None) -> bool:
    """True when :func:`gguf_media_component_type` types the GGUF at *path* as
    ``diffusion-unet``: it declares no ``general.architecture`` and carries
    image or video diffusion model tensors.

    *meta* is an already-computed ``_gguf_metadata_probe(path)`` result."""
    return gguf_media_component_type(path, meta) == "diffusion-unet"


def gguf_reranker_state(path: Path, meta: Optional[dict] = None) -> Optional[bool]:
    """Whether *path*'s own GGUF marks it as a reranker / classifier: it declares
    ``<architecture>.pooling_type`` = rank, or carries
    ``<architecture>.classifier.output_labels``, or - for an embedding-style
    file that declares neither, as community conversions often do - carries a
    classification-head tensor. All hard header facts, never a filename guess.

    None when the answer depends on a tensor list that could not be read in full
    (see :func:`gguf_classifier_head_tensors`): "could not tell", which a caller
    must not record as "not a reranker".

    *meta* is an already-computed ``_gguf_metadata_probe(path)`` result. The
    tensor list is read only for a file that already classifies as an
    embedding model."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    if (meta.get("pooling_type") == _GGUF_POOLING_RANK
            or meta.get("has_classifier_labels")):
        return True
    if not gguf_embedding_signal(path, meta=meta):
        return False
    heads = gguf_classifier_head_tensors(path)
    return None if heads is None else bool(heads)


def gguf_reranker_signal(path: Path, meta: Optional[dict] = None) -> bool:
    """True when :func:`gguf_reranker_state` is True; an undecidable file reads as
    False."""
    return gguf_reranker_state(path, meta) is True


def gguf_architecture(path: Path, meta: Optional[dict] = None) -> Optional[str]:
    """``general.architecture`` of the GGUF at *path*, or None when it cannot be
    read. *meta* is an already-computed ``_gguf_metadata_probe`` result."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    return meta.get("architecture")


# llama.cpp writes this exact general.architecture value for every
# vision-projector (mmproj) GGUF it exports - llava, idefics3, siglip and every
# other projector variant share it, distinguished instead by a
# "clip.projector_type" key. Current converters also write general.type="mmproj";
# legacy converters write no general.type. The metadata block is "clip.*"-prefixed,
# never "<arch>.*"-prefixed, so it cannot collide with gguf_embedding_signal's
# architecture check above.
_GGUF_MMPROJ_ARCHITECTURE = "clip"


def gguf_is_mmproj(path: Path, meta: Optional[dict] = None) -> bool:
    """True when *path*'s own GGUF metadata marks it as a vision projector
    (mmproj) rather than a standalone text LLM: its ``general.architecture`` is
    ``"clip"``. Hard metadata baked into the file itself by every llama.cpp
    mmproj export - never a filename guess (contrast ``find_sibling_mmproj``
    in registry.py, which only pairs a model with a co-located projector file
    and is a filename heuristic by necessity). Used by
    ``_detect_local_model_type`` (local add + folder auto-sync) and by
    ``pull.py`` (a freshly-downloaded remote GGUF), the same two call sites as
    ``gguf_embedding_signal``.

    *meta*, when given, is an already-computed ``_gguf_metadata_probe(path)``
    result (see ``gguf_embedding_signal``). Defaults to None (reads *path*
    itself)."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    return meta.get("architecture") == _GGUF_MMPROJ_ARCHITECTURE


_CLIP_HAS_VISION_KEY = "clip.has_vision_encoder"
_CLIP_HAS_AUDIO_KEY = "clip.has_audio_encoder"


def gguf_mmproj_modalities(path: Path) -> Optional[dict]:
    """The input modalities the projector (mmproj) GGUF at *path* encodes, as
    ``{"vision": bool, "audio": bool}``, read from its ``clip.has_vision_encoder``
    and ``clip.has_audio_encoder`` keys. An absent key reads as False, as the
    runtime reads it.

    Returns None when *path* cannot be read, is not a clip projector, or its
    metadata section is malformed or extends past the bounded prefix read
    (``_GGUF_META_PROBE_BYTES``) before both keys were found. Never raises."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except (OSError, ValueError):
        return None
    found: dict[str, Optional[bool]] = {_CLIP_HAS_VISION_KEY: None, _CLIP_HAS_AUDIO_KEY: None}
    architecture = None
    try:
        if buf[:4] != b"GGUF":
            return None
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return None
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if key in found and vtype == _GGUF_TYPE_BOOL:
                found[key] = struct.unpack_from("<?", buf, off)[0]
            off = _gguf_skip_value(buf, off, vtype)
    except (struct.error, IndexError, UnicodeDecodeError):
        if architecture != _GGUF_MMPROJ_ARCHITECTURE or None in found.values():
            return None
    if architecture != _GGUF_MMPROJ_ARCHITECTURE:
        return None
    return {"vision": bool(found[_CLIP_HAS_VISION_KEY]),
            "audio": bool(found[_CLIP_HAS_AUDIO_KEY])}


_GGUF_ADAPTER_GENERAL_TYPE = "adapter"
GGUF_LORA_ADAPTER_KIND = "lora"


def _starts_with_gguf_magic(path: Path) -> bool:
    """True when *path* is a readable file that begins with the GGUF magic. A
    folder, a missing file or an unreadable one is False. The name's extension
    is not consulted: an Ollama blob is a GGUF with no extension."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def gguf_adapter_kind(path: Path, meta: Optional[dict] = None) -> Optional[str]:
    """The ``adapter.type`` of a GGUF adapter file (``"lora"`` for a LoRA), or
    None when *path* is not an adapter, i.e. its ``general.type`` is not
    ``"adapter"``. An adapter that declares no ``adapter.type`` reports
    ``"unknown"``. Hard metadata from the file's own header, never a filename
    guess.

    *meta*, when given, is an already-computed ``_gguf_metadata_probe(path)``
    result (see ``gguf_embedding_signal``)."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    if meta.get("general_type") != _GGUF_ADAPTER_GENERAL_TYPE:
        return None
    return meta.get("adapter_type") or "unknown"


def gguf_adapter_chat_refusal(path: Path) -> Optional[str]:
    """The reason the GGUF at *path* cannot be chatted with because it is an
    adapter rather than a model, or None when it is not an adapter."""
    kind = gguf_adapter_kind(path)
    if kind is None:
        return None
    return (f"{Path(path).name} is a GGUF {kind} adapter, not a chat model, so localm "
            "cannot load it on its own. Attach it to its base model with "
            "'localm adapter attach <adapter> <base>' and run the base model.")


def gguf_adapter_incompatibility(adapter_path: Path, base_path: Path) -> Optional[str]:
    """Why the GGUF adapter at *adapter_path* cannot be applied to the model at
    *base_path*, or None when no certain reason exists. Refuses only on a
    certain signature: a file that is not a GGUF LoRA adapter, a base that is
    not a GGUF file, or two declared ``general.architecture`` values that
    differ (both are named). A header that cannot be read yields no refusal
    here; the native loader judges tensor shapes itself."""
    adapter_path, base_path = Path(adapter_path), Path(base_path)
    if not _starts_with_gguf_magic(base_path):
        return (f"{base_path.name} is not a GGUF file; GGUF adapters apply to "
                "GGUF base models only.")
    adapter_meta = _gguf_metadata_probe(adapter_path)
    kind = gguf_adapter_kind(adapter_path, meta=adapter_meta)
    if kind is None:
        found = adapter_meta.get("general_type")
        what = f"general.type '{found}'" if found else "no general.type"
        return f"{adapter_path.name} is not a GGUF adapter (it declares {what})."
    if kind != GGUF_LORA_ADAPTER_KIND:
        return (f"{adapter_path.name} is a GGUF adapter of type '{kind}'; only "
                f"'{GGUF_LORA_ADAPTER_KIND}' adapters are supported.")
    adapter_arch = adapter_meta.get("architecture")
    base_arch = _gguf_metadata_probe(base_path).get("architecture")
    if adapter_arch and base_arch and adapter_arch != base_arch:
        return (f"{adapter_path.name} was made for the '{adapter_arch}' architecture "
                f"but {base_path.name} is '{base_arch}'.")
    return None


# Projector types whose output width llama.cpp's clip_n_mmproj_embd reads from
# a tensor dimension rather than from clip.vision.projection_dim. These are the
# types the legacy llava image-encoder converter writes, and that converter
# stores the CLIP vision model's own projection_dim (e.g. 768) under that key,
# not the text model's width. A missing projector-type key is read as "mlp".
# See test_legacy_llava_projector_width_comes_from_its_output_tensor.
_CLIP_TENSOR_WIDTH_PROJECTOR_TYPES = frozenset({"mlp", "ldp", "ldpv2"})
_CLIP_MLP_OUT_WEIGHT = "mm.2.weight"
_CLIP_MLP_NORM_WEIGHT = "mm.3.weight"
_CLIP_MLP_NORM_BIAS = "mm.3.bias"
_CLIP_LDP_OUT_BIAS = "mm.model.mb_block.1.block.2.1.bias"
_CLIP_LDPV2_OUT_BIAS = "mm.model.peg.0.bias"
_CLIP_WIDTH_TENSORS = frozenset({
    _CLIP_MLP_OUT_WEIGHT, _CLIP_MLP_NORM_WEIGHT, _CLIP_MLP_NORM_BIAS,
    _CLIP_LDP_OUT_BIAS, _CLIP_LDPV2_OUT_BIAS})


def _gguf_tensor_dims(buf: bytes, off: int, tensor_count: int,
                      names: frozenset) -> dict:
    """Map each tensor in *names* to its dims tuple (``ne[0]`` first), parsing
    every entry of the tensor-info section of *buf* that starts at *off*. A
    tensor absent from the file is left out of the result. Raises
    struct.error/UnicodeDecodeError/IndexError on malformed input or when the
    section runs past the end of *buf*."""
    found = {}
    if tensor_count > _GGUF_MAX_TENSOR_COUNT:
        raise struct.error(f"implausible tensor count {tensor_count}")
    for _ in range(tensor_count):
        name, off = _gguf_read_string(buf, off)
        (n_dims,) = struct.unpack_from("<I", buf, off)
        off += 4
        if n_dims > _GGUF_MAX_TENSOR_DIMS:
            raise struct.error(f"implausible tensor n_dims {n_dims}")
        dims = struct.unpack_from(f"<{n_dims}Q", buf, off)
        off += 8 * n_dims + 4          # dims, ggml_type
        struct.unpack_from("<Q", buf, off)
        off += 8                       # data offset
        if name in names:
            found[name] = dims
    return found


def _clip_tensor_output_width(projector_type: Optional[str], dims: dict) -> Optional[int]:
    """The projector output width ``clip_n_mmproj_embd`` reports for a
    projector type in ``_CLIP_TENSOR_WIDTH_PROJECTOR_TYPES`` (or a missing
    type), from the tensor *dims* collected by ``_gguf_tensor_dims``. None
    when the tensor that type reads is absent."""
    def dim(name: str, index: int) -> Optional[int]:
        d = dims.get(name)
        return int(d[index]) if d and len(d) > index and d[index] > 0 else None

    if projector_type == "ldp":
        return dim(_CLIP_LDP_OUT_BIAS, 0)
    if projector_type == "ldpv2":
        return dim(_CLIP_LDPV2_OUT_BIAS, 0)
    if _CLIP_MLP_NORM_WEIGHT in dims:
        return dim(_CLIP_MLP_NORM_BIAS, 0)
    return dim(_CLIP_MLP_OUT_WEIGHT, 1)


def gguf_n_embd(path: Path) -> Optional[int]:
    """The embedding width a llama.cpp load would compare for compatibility:
    a text model's own ``"<architecture>.embedding_length"``, or - for a clip
    mmproj (``general.architecture == "clip"``) - the projector's OUTPUT
    width, which must equal the paired text model's ``embedding_length`` for
    ``mtmd_init_from_file`` to accept the pair (its error reads
    ``mismatch between text model (n_embd = 3584) and mmproj (n_embd =
    5120)``).

    The projector width follows llama.cpp's ``clip_n_mmproj_embd``:

    - projector type ``mlp`` (or no ``clip.projector_type`` /
      ``clip.vision.projector_type`` key at all): ``mm.2.weight``'s second
      dimension, or ``mm.3.bias``'s length when an ``mm.3.weight`` tensor is
      present;
    - ``ldp``: ``mm.model.mb_block.1.block.2.1.bias``'s length;
    - ``ldpv2``: ``mm.model.peg.0.bias``'s length;
    - every other projector type: ``clip.vision.projection_dim``.

    Returns ``None`` on any parse failure, truncation, missing key or missing
    tensor - never a guessed number - so a caller comparing two of these must
    treat ``None`` as "unknown" and never as a mismatch."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_META_PROBE_BYTES)
    except OSError:
        return None
    architecture = None
    projection_dim = None
    projector_type = None
    vision_projector_type = None
    try:
        if buf[:4] != b"GGUF":
            return None
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return None
        tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if architecture == _GGUF_MMPROJ_ARCHITECTURE:
                if (key in ("clip.projector_type", "clip.vision.projector_type")
                        and vtype == _GGUF_TYPE_STRING):
                    value, off = _gguf_read_string(buf, off)
                    if key == "clip.projector_type":
                        projector_type = value
                    else:
                        vision_projector_type = value
                    continue
                if key == "clip.vision.projection_dim":
                    try:
                        v, off = _gguf_read_scalar(buf, off, vtype)
                        projection_dim = int(v) if v and v > 0 else None
                        continue
                    except struct.error:
                        pass
            elif architecture and key == f"{architecture}.embedding_length":
                try:
                    v, _ = _gguf_read_scalar(buf, off, vtype)
                    return int(v) if v and v > 0 else None
                except struct.error:
                    pass
            off = _gguf_skip_value(buf, off, vtype)
        if architecture != _GGUF_MMPROJ_ARCHITECTURE:
            return None
        ptype = projector_type or vision_projector_type
        if ptype is not None and ptype not in _CLIP_TENSOR_WIDTH_PROJECTOR_TYPES:
            return projection_dim
        dims = _gguf_tensor_dims(buf, off, tensor_count, _CLIP_WIDTH_TENSORS)
        return _clip_tensor_output_width(ptype, dims)
    except (struct.error, IndexError, UnicodeDecodeError):
        return None


_CLIP_PROJECTOR_TYPE_KEYS = ("clip.projector_type", "clip.vision.projector_type")
_CLIP_MLP_TENSORS = frozenset({"mm.0.weight", "mm.2.weight", _CLIP_MLP_NORM_WEIGHT})
# Projector types whose picture or audio llama.cpp decodes in causal order, so it
# may be split over micro batches, and gemma3, whose picture is 256 tokens.
_CLIP_SPLIT_MEDIA_TYPES = frozenset(
    "adapter cogvlm cohere2v deepseek41v deepseekocr deepseekocr2 dots_ocr exaone4_5 gemma3 "
    "gemma3na gemma3nv gemma4a gemma4ua glm4v glm5v glma granite4_vision granite_speech "
    "hunyuanvl idefics3 internvl janus_pro kimik25 kimik31 kimivl ldp ldpv2 lfm2 lfm2a lfm3a "
    "lfm3vl lightonocr ling3vl llama4 magevl meralion mimo_audio mimovl minicpm_ocr_1_0 "
    "minicpmv4_6 minicpmv4_7 minimax_m3 mlp musicflamingo nemotron_omni nemotron_v2_vl "
    "paddleocr phi4 pixtral qwen2.5o qwen2.5vl_merger qwen2a qwen2vl_merger qwen3a "
    "qwen3vl_merger resampler step3vl ultravox voxtral yasa2 youtuvl".split())
_CLIP_LDP_PREFIX = "mm.model.mb_block."
_CLIP_LDPV2_PREFIX = "mm.model.peg."


class _GgufLayout(NamedTuple):
    """Where a GGUF file's header sections end, and what they hold."""
    version: int
    kv_count: int
    kv_end: int
    info_end: int
    alignment: int
    architecture: Optional[str]
    keys: frozenset
    tensor_names: tuple
    projector_types: frozenset


def _gguf_header_layout(f) -> _GgufLayout:
    """Parse the GGUF header of the open file *f* (positioned at 0) through the
    end of its tensor-info section. ``kv_end`` and ``info_end`` are file offsets;
    ``alignment`` is ``general.alignment`` or the format default. Raises
    struct.error, UnicodeDecodeError or ValueError on anything that is not a
    parseable GGUF v2+ header."""
    if f.read(4) != b"GGUF":
        raise struct.error("not a GGUF file")
    (version,) = struct.unpack("<I", f.read(4))
    if not gguf_version_supported(version):
        raise struct.error(f"unsupported GGUF version {version}")
    tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
    if tensor_count > _GGUF_MAX_TENSOR_COUNT:
        raise struct.error(f"implausible tensor count {tensor_count}")
    keys = set()
    projector_types = set()
    alignment = _GGUF_DEFAULT_ALIGNMENT
    architecture = None
    for _ in range(kv_count):
        key = _gguf_read_string_stream(f)
        (vtype,) = struct.unpack("<I", f.read(4))
        keys.add(key)
        if key == "general.alignment" and vtype == 4:
            (alignment,) = struct.unpack("<I", f.read(4))
            if not alignment or alignment & (alignment - 1):
                raise struct.error(f"general.alignment {alignment} is not a power of 2")
            if alignment > _GGUF_MAX_ALIGNMENT:
                raise struct.error(f"implausible general.alignment {alignment}")
            continue
        if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
            architecture = _gguf_read_string_stream(f)
            continue
        if (key in (*_CLIP_PROJECTOR_TYPE_KEYS, "clip.audio.projector_type")
                and vtype == _GGUF_TYPE_STRING):
            projector_types.add(_gguf_read_string_stream(f))
            continue
        _gguf_skip_value_stream(f, vtype)
    kv_end = f.tell()
    names = []
    for _ in range(tensor_count):
        names.append(_gguf_read_string_stream(f))
        (n_dims,) = struct.unpack("<I", f.read(4))
        if n_dims > _GGUF_MAX_TENSOR_DIMS:
            raise struct.error(f"implausible tensor n_dims {n_dims}")
        f.seek(8 * n_dims + 4 + 8, 1)       # dims, ggml_type, data offset
    return _GgufLayout(version, kv_count, kv_end, f.tell(), alignment,
                       architecture, frozenset(keys), tuple(names), frozenset(projector_types))


def gguf_mmproj_inferred_projector_type(path: Path) -> Optional[str]:
    """For a clip mmproj that records no projector type (neither
    ``clip.projector_type`` nor ``clip.vision.projector_type``), the type older
    llama.cpp builds loaded it as, read from its tensor names: ``"ldp"`` for
    ``mm.model.mb_block.*`` tensors, ``"ldpv2"`` for ``mm.model.peg.*``, and
    ``"mlp"`` for ``mm.0.weight`` / ``mm.2.weight`` / ``mm.3.weight``.

    Returns None when the file records a projector type, is not a clip mmproj,
    cannot be parsed, or has none of those tensors. Never raises."""
    try:
        with open(path, "rb") as f:
            layout = _gguf_header_layout(f)
    except (OSError, struct.error, IndexError, UnicodeDecodeError, ValueError):
        return None
    if layout.architecture != _GGUF_MMPROJ_ARCHITECTURE:
        return None
    if layout.keys.intersection(_CLIP_PROJECTOR_TYPE_KEYS):
        return None
    names = layout.tensor_names
    if any(n.startswith(_CLIP_LDP_PREFIX) for n in names):
        return "ldp"
    if any(n.startswith(_CLIP_LDPV2_PREFIX) for n in names):
        return "ldpv2"
    if _CLIP_MLP_TENSORS.intersection(names):
        return "mlp"
    return None


def gguf_projector_splits_media(path: Path) -> bool:
    """True when every projector type the clip mmproj at *path* records, else
    the inferred one, is in ``_CLIP_SPLIT_MEDIA_TYPES``; False for any other
    type and for a file that cannot be read. Never raises."""
    try:
        with open(path, "rb") as f:
            types = _gguf_header_layout(f).projector_types
    except (OSError, struct.error, IndexError, UnicodeDecodeError, ValueError):
        return False
    return (types or {gguf_mmproj_inferred_projector_type(path)}) <= _CLIP_SPLIT_MEDIA_TYPES


_GGUF_COPY_CHUNK_BYTES = 16 * 1024 * 1024


def write_gguf_with_string_kv(src: Path, dst: Path, key: str, value: str) -> None:
    """Write a copy of the GGUF *src* to *dst* with the string metadata key
    *key* = *value* appended. Every other metadata entry, every tensor info and
    the tensor data are copied unchanged; the tensor-info section is padded to
    the file's alignment, so the data section starts aligned and the tensors'
    relative offsets stay valid.

    Raises ValueError when *src* already has *key* or is not a parseable GGUF v2+
    file, and OSError on an I/O failure. *dst* may be partly written when it
    raises."""
    with open(src, "rb") as f:
        try:
            layout = _gguf_header_layout(f)
        except (struct.error, IndexError, UnicodeDecodeError) as exc:
            raise ValueError(f"{src.name} is not a readable GGUF file: {exc}") from exc
        if key in layout.keys:
            raise ValueError(f"{src.name} already has {key}")
        data_start = layout.info_end + (-layout.info_end % layout.alignment)
        f.seek(24)
        kvs = f.read(layout.kv_end - 24)
        infos = f.read(layout.info_end - layout.kv_end)
        kb, vb = key.encode("utf-8"), value.encode("utf-8")
        added = (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", _GGUF_TYPE_STRING)
                 + struct.pack("<Q", len(vb)) + vb)
        head = (b"GGUF" + struct.pack("<I", layout.version)
                + struct.pack("<QQ", len(layout.tensor_names), layout.kv_count + 1)
                + kvs + added + infos)
        head += b"\x00" * (-len(head) % layout.alignment)
        f.seek(data_start)
        with open(dst, "wb") as out:
            out.write(head)
            while chunk := f.read(_GGUF_COPY_CHUNK_BYTES):
                out.write(chunk)


def gguf_registry_metadata(path: Path, meta: Optional[dict] = None) -> dict:
    """Architecture family and MoE expert count for a GGUF file, to persist on
    its registry entry at registration time - the same real header the
    HuggingFace SEARCH page reads to badge a remote repo's architecture and
    MoE-ness, captured here for a LOCAL file.

    Returns ``{"architecture": Optional[str], "expert_count": Optional[int]}``.
    Both are None together when the header could not be read/parsed at all
    (unreadable file, bad magic, a v1 GGUF, or a truncated read that never
    reached ``general.architecture``) - genuinely UNKNOWN, never coerced to a
    false "0 experts" that would misreport a real MoE model as confirmed
    dense the moment a caller trusted it. ``expert_count`` is 0 (not None)
    only once ``architecture`` was actually resolved, since that is the one
    condition under which "no expert_count key" is a real, confirmed answer
    rather than a guess about a read that did not get far enough to know.

    *meta*, when given, is an already-computed ``_gguf_metadata_probe(path)``
    result (see ``gguf_embedding_signal``), avoiding a THIRD read of the same
    header when the caller already ran mmproj/embedding detection.
    ``gguf_expert_count`` still does its own separate, equally-bounded read
    regardless (a different key scan, not captured by the shared probe)."""
    if meta is None:
        meta = _gguf_metadata_probe(path)
    architecture = meta.get("architecture")
    expert_count = gguf_expert_count(path) if architecture is not None else None
    return {"architecture": architecture, "expert_count": expert_count}



# ------------------------------------------------------------------ #
#  Static capability metadata (tool-use, context length)               #
# ------------------------------------------------------------------ #

# A THIRD read bound, larger than _GGUF_META_PROBE_BYTES and smaller than
# _GGUF_TENSOR_PROBE_BYTES. llama.cpp's converter writes tokenizer.chat_template
# AFTER the tokenizer vocabulary arrays, not before them: measured on a real
# 151k-token-vocab export, general.architecture sits at byte 24 and
# <arch>.context_length at byte 833, while the chat template lands at 5.66 MiB
# behind 5.9 MiB of tokens/token_type/merges arrays. The 4 MiB probe therefore
# cannot reach it. This covers roughly 2.5x that vocabulary size; a file whose
# metadata runs past it reports the truncation as "unknown" rather than a guess.
_GGUF_CAPABILITY_PROBE_BYTES = 16 * 1024 * 1024

_GGUF_CONTEXT_LENGTH_SUFFIX = ".context_length"
_GGUF_EMBEDDING_LENGTH_SUFFIX = ".embedding_length"
_GGUF_BLOCK_COUNT_SUFFIX = ".block_count"

_GGUF_CHAT_TEMPLATE_KEY = "tokenizer.chat_template"

# Substrings that mark a chat template as rendering STRUCTURED tool calls.
# Every one is a Jinja control construct or an OpenAI message field that only a
# tool-aware template contains, never ordinary prose about tools: the tools
# variable used in a conditional or a loop, the assistant tool_calls field, the
# tool-result tool_call_id field, the literal <tool_call> tag several families
# emit, and the older function-calling spelling.
_GGUF_TOOL_TEMPLATE_MARKERS = (
    "tool_calls", "tool_call_id", "<tool_call", "if tools", "in tools",
    "tools is defined", "tools %}", "function_call", "if functions",
)


def chat_template_tool_signal(template: Optional[str]) -> Optional[bool]:
    """Whether a chat template renders STRUCTURED tool calls - a TRI-STATE.

    ``True``  the template drives tool-call formatting (see
              ``_GGUF_TOOL_TEMPLATE_MARKERS``).
    ``False`` the template was read and drives none.
    ``None``  no template was read, so there is nothing to judge.

    Shared by the GGUF reader below and by the HuggingFace-directory reader in
    registry.py, so one template answers the same way whichever format carried
    it."""
    if template is None:
        return None
    low = template.lower()
    return any(m in low for m in _GGUF_TOOL_TEMPLATE_MARKERS)


def _gguf_capability_probe(path: Path) -> dict:
    """Best-effort read of the GGUF header metadata behind the tool-use and
    context-length capability signals.

    Returns ``{"chat_template": Optional[str], "context_length": Optional[int],
    "complete": bool}``, plus ``"architecture"`` (``general.architecture`` or
    None) once the header has been opened as a GGUF. ``complete`` is True only when the KV walk visited
    every declared entry without truncating or hitting a malformed value, and it
    is the whole point of this return shape: with it, a ``chat_template`` of
    None means the file DECLARES no template (a real answer), and without it the
    same None means the read never got that far (no answer at all). Collapsing
    the two would report every big-vocabulary model as confirmed tool-incapable.

    Reads one bounded prefix (see ``_GGUF_CAPABILITY_PROBE_BYTES``), never the
    whole model, and never raises.

    Keys are collected by FULL name and resolved against ``general.architecture``
    at the end, so key order does not matter and an mmproj's parallel
    ``clip.*`` metadata block can never be read as the LLM's own."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_CAPABILITY_PROBE_BYTES)
    except OSError:
        return {"chat_template": None, "context_length": None, "complete": False}

    architecture = None
    general_type = None
    chat_template = None
    ctx_by_key: dict = {}
    complete = False
    try:
        if buf[:4] != b"GGUF":
            return {"chat_template": None, "context_length": None,
                    "complete": False}
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return {"chat_template": None, "context_length": None,
                    "complete": False}
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key == "general.architecture" and vtype == _GGUF_TYPE_STRING:
                architecture, off = _gguf_read_string(buf, off)
                continue
            if key == "general.type" and vtype == _GGUF_TYPE_STRING:
                general_type, off = _gguf_read_string(buf, off)
                continue
            if key == _GGUF_CHAT_TEMPLATE_KEY and vtype == _GGUF_TYPE_STRING:
                chat_template, off = _gguf_read_string(buf, off)
                continue
            if key.endswith((_GGUF_CONTEXT_LENGTH_SUFFIX, _GGUF_EMBEDDING_LENGTH_SUFFIX,
                             _GGUF_BLOCK_COUNT_SUFFIX)):
                try:
                    val, off = _gguf_read_scalar(buf, off, vtype)
                    ctx_by_key[key] = val
                    continue
                except struct.error:
                    # A non-scalar value under this key is not a context length;
                    # skip it like any other unread value rather than abandoning
                    # the walk.
                    pass
            off = _gguf_skip_value(buf, off, vtype)
        complete = True
    except (struct.error, IndexError, UnicodeDecodeError):
        pass

    context_length = embedding_length = block_count = None
    if architecture is not None:
        def _positive(suffix):
            raw = ctx_by_key.get(f"{architecture}{suffix}")
            return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None
        context_length = _positive(_GGUF_CONTEXT_LENGTH_SUFFIX)
        embedding_length = _positive(_GGUF_EMBEDDING_LENGTH_SUFFIX)
        block_count = _positive(_GGUF_BLOCK_COUNT_SUFFIX)
    return {"chat_template": chat_template, "context_length": context_length,
            "complete": complete, "architecture": architecture, "general_type": general_type,
            "embedding_length": embedding_length, "block_count": block_count}


# llama.cpp's token types (``llama_token_type``) of the tokens a tokenizer keeps
# whole: CONTROL and USER_DEFINED.
_GGUF_SPECIAL_TOKEN_TYPES = (3, 4)
_GGUF_TOKENS_KEY = "tokenizer.ggml.tokens"
_GGUF_TOKEN_TYPE_KEY = "tokenizer.ggml.token_type"


def gguf_special_tokens(path: Path, keep: Callable[[str], bool]) -> Optional[frozenset]:
    """The texts of the special tokens (CONTROL or USER_DEFINED) of the GGUF
    model at *path* for which *keep* is true, read from the same bounded header
    prefix as :func:`_gguf_capability_probe`. None when the vocabulary or its
    token types cannot be read there. Never raises."""
    try:
        with open(path, "rb") as f:
            buf = f.read(_GGUF_CAPABILITY_PROBE_BYTES)
    except OSError:
        return None
    kept: dict[int, str] = {}
    types: Optional[tuple] = None
    have_tokens = False
    try:
        if buf[:4] != b"GGUF":
            return None
        (version,) = struct.unpack_from("<I", buf, 4)
        if not gguf_version_supported(version):
            return None
        _tensor_count, kv_count = struct.unpack_from("<QQ", buf, 8)
        off = 24
        for _ in range(kv_count):
            key, off = _gguf_read_string(buf, off)
            (vtype,) = struct.unpack_from("<I", buf, off)
            off += 4
            if key in (_GGUF_TOKENS_KEY, _GGUF_TOKEN_TYPE_KEY) and vtype == _GGUF_TYPE_ARRAY:
                (elem_type, count) = struct.unpack_from("<IQ", buf, off)
                start = off + 12
                if key == _GGUF_TOKENS_KEY and elem_type == _GGUF_TYPE_STRING:
                    pos = start
                    for i in range(count):
                        (n,) = struct.unpack_from("<Q", buf, pos)
                        raw = buf[pos + 8:pos + 8 + n]
                        if len(raw) != n:
                            raise struct.error("gguf token runs past the end of the buffer")
                        text = raw.decode("utf-8", errors="replace")
                        if keep(text):
                            kept[i] = text
                        pos += 8 + n
                    have_tokens = True
                    off = pos
                    continue
                if key == _GGUF_TOKEN_TYPE_KEY and elem_type in _GGUF_INT32_TYPES:
                    if 4 * count > len(buf) - start:
                        raise struct.error("gguf array runs past the end of the buffer")
                    types = struct.unpack_from(f"<{count}i", buf, start)
                    off = start + 4 * count
                    continue
            off = _gguf_skip_value(buf, off, vtype)
            if have_tokens and types is not None:
                break
    except (struct.error, IndexError, UnicodeDecodeError, MemoryError):
        return None
    if not have_tokens or types is None:
        return None
    return frozenset(text for i, text in kept.items()
                     if i < len(types) and types[i] in _GGUF_SPECIAL_TOKEN_TYPES)


def gguf_tool_use_signal(path: Path, meta: Optional[dict] = None) -> Optional[bool]:
    """Whether a GGUF model is known to support STRUCTURED tool calls, read from
    its own baked-in chat template - a TRI-STATE.

    ``True``  its template renders tool calls.
    ``False`` its template was read and renders none, OR the header was walked
              in full and declares no template at all, OR the file is a
              diffusion language model, which writes its whole reply at once
              and is not driven by a tool-call grammar.
    ``None``  the header could not be read far enough to tell.

    llama.cpp's converter copies the source model's HuggingFace chat template
    into ``tokenizer.chat_template`` verbatim, so a tool-calling fine-tune
    carries its own ``{% if tools %}`` branch and ``<tool_call>`` formatting in
    the file itself - hard metadata, never a filename guess.

    This answers "known to reliably emit structured tool calls", NOT "can be used
    for tool work at all": localm's coder drives tools by PROMPTING for
    ``<tool_call>`` XML and parsing the reply, which works against any
    instruction-following model. A ``False`` here is a fitness signal, never a
    refusal.

    *meta*, when given, is an already-computed ``_gguf_capability_probe(path)``
    result, so a caller reading both capabilities pays one read."""
    if meta is None:
        meta = _gguf_capability_probe(path)
    if meta.get("architecture") in GGUF_DIFFUSION_ARCHITECTURES:
        return False
    template = meta.get("chat_template")
    if template is None:
        return False if meta.get("complete") else None
    return chat_template_tool_signal(template)


def gguf_context_length(path: Path, meta: Optional[dict] = None) -> Optional[int]:
    """The trained context window of a GGUF model, from its own
    ``<architecture>.context_length`` header key. ``None`` when the header could
    not be read or states no positive context length.

    The pre-load counterpart to ``llama_model_n_ctx_train()``, which needs the
    model already resident and so cannot inform a decision about WHICH model to
    load.

    *meta*, when given, is an already-computed ``_gguf_capability_probe(path)``
    result (see ``gguf_tool_use_signal``)."""
    if meta is None:
        meta = _gguf_capability_probe(path)
    return meta.get("context_length")


# The window each official Qwen (first generation) size was trained on
# (``seq_length`` in its ``config.json``), by ``(embedding_length, block_count)``.
# Past it the original code rescales positions and attention per prompt length;
# llama.cpp cannot, so a GGUF of such a model is only exact up to this window.
QWEN_V1_WINDOWS: dict[tuple, int] = {(2048, 24): 8192, (4096, 32): 8192, (5120, 40): 2048, (8192, 80): 32768}


def gguf_window_limit(path: Path, meta: Optional[dict] = None) -> Optional[tuple]:
    """``(tokens, plain-words reason)`` when the GGUF model at *path* is only
    correct up to a window, else None (also None when the header cannot be read).
    The one case is a Qwen (first generation) model: its GGUF declares the longer
    ``max_position_embeddings``, but llama.cpp has no per-prompt NTK scaling and
    log-n attention scaling, so output past ``seq_length`` tokens is wrong.
    *tokens* is the trained window of an official size smaller than the declared
    context; it is None for a Qwen file of another shape, whose window the file does
    not say (the reason then says so and the context is not capped).

    *meta*, when given, is an already-computed ``_gguf_capability_probe(path)``
    result. Never raises."""
    if meta is None:
        meta = _gguf_capability_probe(path)
    if meta.get("architecture") != "qwen":
        return None
    declared = meta.get("context_length")
    window = QWEN_V1_WINDOWS.get((meta.get("embedding_length"), meta.get("block_count")))
    if declared and not window:
        return None, (
            "This Qwen model's file does not say what length it was trained on. Its original "
            "code stretches the position scale and attention for longer prompts, which llama.cpp "
            "does not do, so text past the trained length (often 2048 to 8192 tokens) can be "
            "wrong. The Hugging Face version of this model handles longer prompts.")
    if not declared or window >= declared:
        return None
    return window, (
        f"This Qwen model was trained on {window} tokens. Its original code stretches the "
        f"position scale and attention for longer prompts, which llama.cpp does not do, so "
        f"localm keeps the context at {window} tokens (the file declares {declared}). "
        f"The Hugging Face version of this model handles longer prompts.")


def gguf_capability_metadata(path: Path) -> dict:
    """``{"tool_use": Optional[bool], "context_length": Optional[int]}`` for a
    GGUF file, to persist on its registry entry at registration time - the same
    one-read-at-registration shape as ``gguf_registry_metadata``.

    Both are None together when the header could not be read at all: genuinely
    UNKNOWN, never coerced to a false "no tools" that would rule a real
    tool-calling model out of routing the moment a caller trusted it. Callers
    persist a value only when it ``is not None``, so a stored ``False`` (a real
    template that renders no tool calls) stays distinct from a key never
    written."""
    meta = _gguf_capability_probe(path)
    return {"tool_use": gguf_tool_use_signal(path, meta=meta),
            "context_length": gguf_context_length(path, meta=meta)}


# ------------------------------------------------------------------ #
#  Integrity scan: hidden data and the chat template                  #
# ------------------------------------------------------------------ #

# ggml tensor types: id -> (name, elements per block, bytes per block), for
# every type a runtime localm loads can hold. Ids 142 to 145 are PrismML's
# llama.cpp build's; the others missing from the table are types ggml removed.
GGML_TYPE_BLOCKS = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18), 43: ("F8_E4M3", 1, 1),
    142: ("PQ2_0", 128, 34), 143: ("PTQ1_0", 128, 28), 144: ("PQ1_0", 64, 10),
    145: ("PQ2_0M", 128, 36),
}
# The ggml types PrismML's llama.cpp build defines; not every llama.cpp runtime reads them.
PRISMML_TYPES = frozenset({142, 143, 144, 145})
GGML_TYPE_Q8_0 = 8
_Q8_0_BLOCK = 34

# Most dimensions a tensor may have: stable-diffusion.cpp's ggml (video models such as
# Wan store 5-D tensors) allows 5, llama.cpp's 4.
_GGML_MAX_DIMS = 5

# Bytes read at a time.
_SCAN_READ_CHUNK = _Q8_0_BLOCK * 64 * 1024
# Bytes of trailing data read to name what it is.
_SCAN_TAIL_SNIFF = 64 * 1024

_CHAT_TEMPLATE_KEY_PREFIX = "tokenizer.chat_template"


class GgufTensorInfo(NamedTuple):
    """One tensor-info record: *offset* is relative to the data section."""
    name: str
    dims: tuple
    ggml_type: int
    offset: int


class GgufScanLayout(NamedTuple):
    """A GGUF header read for the integrity scan. ``kv_spans`` holds each KV
    entry's ``(key, start, end)`` file offsets; ``kv_values`` holds ``(key,
    size, head, raw)`` for every string value and every array of fixed-width
    elements (other than the chat templates): the value's byte size, its first
    8 data bytes, and whether it holds raw bytes (a string, or an array of u8 or
    i8). ``alignment_ok`` is False when ``general.alignment`` is
    present but not a usable u32 power of two."""
    version: int
    alignment: int
    alignment_ok: bool
    kv_spans: tuple
    kv_values: tuple
    templates: tuple
    tensors: tuple
    info_end: int


def gguf_tensor_nbytes(info: GgufTensorInfo) -> Optional[int]:
    """Bytes the tensor *info* occupies in the data section, or None when its
    type is not in ``GGML_TYPE_BLOCKS`` or its first dimension is not a whole
    number of blocks."""
    spec = GGML_TYPE_BLOCKS.get(info.ggml_type)
    if spec is None:
        return None
    _name, blk, nbytes = spec
    n = 1
    for d in info.dims:
        n *= d
    if not info.dims or info.dims[0] % blk:
        return None
    return n // blk * nbytes


def _gguf_scan_layout(f) -> GgufScanLayout:
    """Parse the GGUF header of the open file *f* (at offset 0) for the scan:
    every KV entry's span, every chat template, every tensor info. Raises
    struct.error, UnicodeDecodeError or ValueError on a header that cannot be
    parsed."""
    if f.read(4) != b"GGUF":
        raise struct.error("not a GGUF file")
    (version,) = struct.unpack("<I", f.read(4))
    if not gguf_version_supported(version):
        raise struct.error(f"unsupported GGUF version {version}")
    tensor_count, kv_count = struct.unpack("<QQ", f.read(16))
    if tensor_count > _GGUF_MAX_TENSOR_COUNT or kv_count > _GGUF_MAX_TENSOR_COUNT:
        raise struct.error("implausible tensor or metadata count")
    alignment = _GGUF_DEFAULT_ALIGNMENT
    alignment_ok = True
    spans = []
    values = []
    templates = []
    for _ in range(kv_count):
        start = f.tell()
        key = _gguf_read_string_stream(f)
        (vtype,) = struct.unpack("<I", f.read(4))
        if key == "general.alignment":
            if vtype == _GGUF_TYPE_UINT32:
                (value,) = struct.unpack("<I", f.read(4))
                if value and not value & (value - 1):
                    alignment = value
                else:
                    alignment_ok = False
            else:
                alignment_ok = False
                _gguf_skip_value_stream(f, vtype)
        elif key.startswith(_CHAT_TEMPLATE_KEY_PREFIX) and vtype == _GGUF_TYPE_STRING:
            templates.append((key, _gguf_read_string_stream(f)))
        else:
            value_start = f.tell()
            head_at = None
            raw = False
            if vtype == _GGUF_TYPE_STRING:
                head_at = value_start + 8
                raw = True
            elif vtype == _GGUF_TYPE_ARRAY:
                (elem_type,) = struct.unpack("<I", f.read(4))
                f.seek(value_start)
                if elem_type != _GGUF_TYPE_STRING:
                    head_at = value_start + 12
                    raw = elem_type in (_GGUF_TYPE_UINT8, _GGUF_TYPE_INT8)
            _gguf_skip_value_stream(f, vtype)
            if head_at is not None:
                end = f.tell()
                f.seek(head_at)
                head = f.read(min(8, max(0, end - head_at)))
                f.seek(end)
                values.append((key, end - value_start, head, raw))
        spans.append((key, start, f.tell()))
    tensors = []
    for _ in range(tensor_count):
        name = _gguf_read_string_stream(f)
        (n_dims,) = struct.unpack("<I", f.read(4))
        if n_dims > _GGML_MAX_DIMS:
            raise struct.error(f"implausible tensor n_dims {n_dims}")
        dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)) if n_dims else ()
        ggml_type, offset = struct.unpack("<IQ", f.read(12))
        tensors.append(GgufTensorInfo(name, tuple(dims), ggml_type, offset))
    return GgufScanLayout(version, alignment, alignment_ok, tuple(spans), tuple(values),
                          tuple(templates), tuple(tensors), f.tell())


# File signatures that mark a metadata value as an embedded file.
_KV_FILE_MAGIC = ((b"MZ", "a Windows program"), (b"PK\x03\x04", "a ZIP archive"),
                  (b"\x7fELF", "a Linux program"), (b"\x1f\x8b", "gzip-compressed data"),
                  (b"7z\xbc\xaf", "a 7-Zip archive"), (b"Rar!", "a RAR archive"))
# Smallest metadata value checked for a file signature.
_KV_MAGIC_MIN_BYTES = 64
# A metadata value larger than this under a key outside _KV_LARGE_KEYS is
# reported.
_KV_LARGE_BYTES = 4 * 1024 * 1024
_KV_LARGE_KEYS = frozenset({
    "tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type",
    "tokenizer.ggml.scores", "tokenizer.ggml.precompiled_charsmap", "tokenizer.huggingface.json",
})


def gguf_suspicious_metadata(layout: GgufScanLayout) -> "dict[str, str]":
    """``{key: reason}`` for the metadata values of *layout* that look like an
    embedded file: a raw-bytes value (a string, or an array of u8 or i8) of at
    least ``_KV_MAGIC_MIN_BYTES`` that starts with a file signature, or one larger than ``_KV_LARGE_BYTES`` under a key outside
    ``_KV_LARGE_KEYS``."""
    out = {}
    for key, size, head, raw in layout.kv_values:
        for magic, what in _KV_FILE_MAGIC:
            if raw and head.startswith(magic) and size >= _KV_MAGIC_MIN_BYTES:
                out[key] = f"starts like {what}"
                break
        else:
            if size > _KV_LARGE_BYTES and key not in _KV_LARGE_KEYS:
                out[key] = f"holds {_fmt_bytes(size)}"
    return out


def _align_up(value: int, alignment: int) -> int:
    return value + (-value % alignment)


def _read_nonzero(f, start: int, end: int, advance) -> int:
    """The count of non-zero bytes in ``[start, end)`` of *f*. *advance* is
    called with the number of bytes of each chunk read."""
    nonzero = 0
    f.seek(start)
    remaining = end - start
    while remaining > 0:
        chunk = f.read(min(remaining, _SCAN_READ_CHUNK))
        if not chunk:
            raise OSError("the file ended early")
        nonzero += len(chunk) - chunk.count(0)
        remaining -= len(chunk)
        advance(len(chunk))
    return nonzero


def _q8_0_hidden_offsets(chunk: bytes) -> "list[int]":
    """Byte offsets in *chunk* (whole Q8_0 blocks from a block boundary) of the
    blocks that hold data behind a zero scale in a form no quantizer writes.

    A quantizer stores ``d = amax / 127`` as f16 and the quants as
    ``round(x * 127 / amax)``, so a block whose f16 scale underflowed to +0.0
    still has quants whose largest magnitude is exactly 127 and none equal to
    -128. A zero-scale block is listed when its scale is -0.0 with any non-zero
    quant, or when its quants are non-zero but break that rule."""
    n = len(chunk) // _Q8_0_BLOCK
    if not n or chunk.count(0) == len(chunk):
        return []
    span = n * _Q8_0_BLOCK
    lo = chunk[0:span:_Q8_0_BLOCK]
    hi = chunk[1:span:_Q8_0_BLOCK]
    out = []
    i = lo.find(0)
    while i != -1:
        if not hi[i] & 0x7F:
            b = i * _Q8_0_BLOCK
            qs = chunk[b + 2:b + _Q8_0_BLOCK]
            if qs.count(0) != 32 and (hi[i] or b"\x80" in qs
                                      or (b"\x7f" not in qs and b"\x81" not in qs)):
                out.append(b)
        i = lo.find(0, i + 1)
    return out


def q8_0_hidden_blocks(chunk: bytes) -> int:
    """The number of blocks ``_q8_0_hidden_offsets`` lists in *chunk*."""
    return len(_q8_0_hidden_offsets(chunk))


def _sniff_trailing(f, start: int, file_size: int) -> str:
    """A short description of the data in ``[start, file_size)`` of *f*."""
    f.seek(start)
    head = f.read(min(16, file_size - start))
    tail_from = max(start, file_size - _SCAN_TAIL_SNIFF)
    f.seek(tail_from)
    tail = f.read(file_size - tail_from)
    if head.startswith(b"MZ"):
        kind = "it starts like a Windows program (MZ header)"
    elif head.startswith(b"PK\x03\x04"):
        kind = "it starts like a ZIP archive"
    elif head.startswith(b"\x7fELF"):
        kind = "it starts like a Linux program (ELF header)"
    elif head.startswith(b"\x1f\x8b"):
        kind = "it starts like gzip-compressed data"
    elif head.startswith((b"7z\xbc\xaf", b"Rar!")):
        kind = "it starts like a 7-Zip or RAR archive"
    elif head.startswith(b"GGUF"):
        kind = "it starts like another GGUF file"
    elif not head.strip(b"\x00"):
        kind = "it starts with zero bytes"
    else:
        kind = "its format is not recognised (it may be compressed or encrypted)"
    if b"PK\x05\x06" in tail and not head.startswith(b"PK\x03\x04"):
        kind += "; the file ends with a ZIP directory, so it also opens as a ZIP archive"
    return kind


def _fmt_bytes(n: int) -> str:
    for unit, size in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{n} bytes"


def scan_gguf(path: Path, progress=None):
    """Scan the GGUF file *path* (one file; a split model's parts are scanned
    one by one by the caller) for hidden data and a poisoned chat template.

    Checks: bytes after the true end of the tensor data, non-zero alignment
    padding (before the data section, between tensors, after the last one),
    non-zero data in an unreferenced region between tensors, Q8_0 blocks with a
    zero scale and non-zero quants, and a static lint of every
    ``tokenizer.chat_template*`` string. Reads the header, all padding and
    unreferenced regions, every Q8_0 block and the first bytes of any trailing
    data; never hashes the file.

    *progress*, if given, is called as ``(bytes_read, bytes_to_read)`` while the
    data is read.

    Returns a ``template_lint.ScanReport``. Never raises for the file: one that
    cannot be read or parsed gives a report whose ``incomplete`` says why."""
    from .template_lint import (SEVERITY_HIGH, SEVERITY_MEDIUM, Finding, ScanReport,
                                exception_reason, from_file, lint_all_into)

    report = ScanReport(path=str(path))
    try:
        file_size = path.stat().st_size
        with open(path, "rb", buffering=1 << 20) as f:
            try:
                layout = _gguf_scan_layout(f)
            except (struct.error, UnicodeDecodeError, ValueError, OverflowError) as exc:
                report.incomplete.append(f"the GGUF header could not be parsed ({exc})")
                return report
            linted = lint_all_into(report, layout.templates)
            report.checked.append(f"chat templates linted: {linted}")
            for key, why in gguf_suspicious_metadata(layout).items():
                report.findings.append(Finding(
                    "gguf-metadata-payload", SEVERITY_HIGH,
                    f"the metadata value {from_file(key, True)} {why}; no loader needs it"))
            report.checked.append(f"metadata values checked: {len(layout.kv_values)}")
            _scan_gguf_data(f, layout, file_size, progress, report,
                            Finding, SEVERITY_HIGH, SEVERITY_MEDIUM)
    except OSError as exc:
        report.incomplete.append(f"the file could not be read ({exception_reason(exc)})")
    return report


def _scan_gguf_data(f, layout: GgufScanLayout, file_size: int, progress, report,
                    Finding, HIGH: str, MEDIUM: str) -> None:
    """The data-section half of ``scan_gguf``: fills *report*."""
    from .template_lint import from_file
    align = layout.alignment
    if not layout.alignment_ok:
        report.findings.append(Finding(
            "gguf-bad-alignment", MEDIUM,
            "general.alignment is not a power-of-two u32; llama.cpp refuses this file"))
        report.incomplete.append("the data layout was not checked (unusable general.alignment)")
        return
    data_start = _align_up(layout.info_end, align)
    padding: list = [(layout.info_end, min(data_start, file_size))]
    holes: list = []
    unknown = []
    sized = []
    for t in layout.tensors:
        n = gguf_tensor_nbytes(t)
        if n is None:
            unknown.append(t)
        else:
            sized.append((t, n))
        if t.offset % align:
            report.findings.append(Finding(
                "gguf-unaligned-tensor", MEDIUM,
                f"tensor {from_file(t.name, True)} starts at an offset that is not a multiple of the "
                f"alignment ({align}); llama.cpp refuses this file"))
    unknown_types = sorted({str(t.ggml_type) for t in unknown
                            if t.ggml_type not in GGML_TYPE_BLOCKS})
    unsized = sorted(t.name for t in unknown if t.ggml_type in GGML_TYPE_BLOCKS)
    if unknown_types:
        report.incomplete.append(
            "tensor type(s) " + ", ".join(unknown_types) + " are not known to this localm, so "
            "the true end of the tensor data could not be computed")
    if unsized:
        report.incomplete.append(
            f"{len(unsized)} tensor(s) could not be sized (no dimensions, or a first dimension "
            f"that is not a whole number of blocks), for example {from_file(unsized[0], True)}, so the true end "
            "of the tensor data could not be computed")
    ordered = sorted(sized, key=lambda e: e[0].offset)
    if unknown:
        known_end = None
    else:
        pos = data_start
        overlap = False
        for t, n in ordered:
            start = data_start + t.offset
            if start < pos:
                overlap = True
            elif start > pos:
                gap_start = pos
                pad_end = min(_align_up(pos, align), start)
                padding.append((gap_start, pad_end))
                if start > pad_end:
                    holes.append((pad_end, start))
            pos = max(pos, start + n)
        known_end = pos
        if overlap:
            report.findings.append(Finding(
                "gguf-overlapping-tensors", MEDIUM, "two tensors overlap in the data section"))
    if known_end is not None:
        report.checked.append(f"tensor data ends at byte {known_end} of {file_size}")
        if known_end > file_size:
            report.findings.append(Finding(
                "gguf-truncated", MEDIUM,
                f"the file is {_fmt_bytes(known_end - file_size)} shorter than its tensors "
                "(an incomplete download or a damaged file)"))
            report.incomplete.append("the data checks did not run on a truncated file")
            return
        pad_end = min(_align_up(known_end, align), file_size)
        padding.append((known_end, pad_end))
        if file_size > pad_end:
            extra = file_size - pad_end
            report.findings.append(Finding(
                "gguf-trailing-data", HIGH,
                f"{_fmt_bytes(extra)} of data follow the last tensor, where no loader reads; "
                + _sniff_trailing(f, pad_end, file_size),
                f"bytes {pad_end}-{file_size}"))
    # Padding, unreferenced regions and tensor data.
    padding = [(s, e) for s, e in padding if e > s]
    regions = [(data_start + t.offset, data_start + t.offset + nbytes, t) for t, nbytes in ordered]
    rules = {t.ggml_type: _dead_bytes.rules_for(t.ggml_type, GGML_TYPE_BLOCKS[t.ggml_type][0],
                                                GGML_TYPE_BLOCKS[t.ggml_type][2])
             for _s, _e, t in regions}
    pad_total = sum(e - s for s, e in padding)
    hole_total = sum(e - s for s, e in holes)
    data_total = sum(e - s for s, e, t in regions
                     if rules[t.ggml_type].high or rules[t.ggml_type].notes)
    total = pad_total + hole_total + data_total
    done = 0

    def _advance(n: int) -> None:
        nonlocal done
        done += n
        if progress is not None:
            progress(done, total)

    pad_nonzero = pad_gaps_bad = 0
    for s, e in padding:
        nz = _read_nonzero(f, s, e, _advance)
        if nz:
            pad_nonzero += nz
            pad_gaps_bad += 1
    if pad_nonzero:
        report.findings.append(Finding(
            "gguf-nonzero-padding", HIGH,
            f"{_fmt_bytes(pad_nonzero)} of non-zero data hide in the alignment padding "
            f"({pad_gaps_bad} gap(s); alignment {align})"))
    report.checked.append(f"alignment padding read in full ({_fmt_bytes(pad_total)})")
    hole_nonzero = sum(_read_nonzero(f, s, e, _advance) for s, e in holes)
    if hole_nonzero:
        report.findings.append(Finding(
            "gguf-unreferenced-data", HIGH,
            f"{_fmt_bytes(hole_nonzero)} of non-zero data sit between tensors where no "
            "tensor points"))
    _scan_tensor_data(f, regions, rules, report, _advance, Finding, HIGH)


def _scan_tensor_data(f, regions, rules, report, advance, Finding, HIGH: str) -> None:
    """Read the tensors of *regions* (``(start, end, info)``) that have a rule in
    *rules* and add to *report* what the rules find, what was read, and the types
    that were not judged. *advance* is called with the bytes of each chunk read."""
    from .template_lint import SKIP_FORMAT, from_file
    cap = _dead_bytes.MAX_HITS_PER_TENSOR
    stats: dict = {}
    for start, end, t in regions:
        rule = rules[t.ggml_type]
        entry = stats.setdefault(t.ggml_type, {"bytes": 0, "found": {}, "capped": False,
                                               "notes": 0})
        entry["bytes"] += end - start
        if not (rule.high or rule.notes):
            continue
        size = _dead_bytes.chunk_size(GGML_TYPE_BLOCKS[t.ggml_type][2])
        f.seek(start)
        remaining = end - start
        listed = 0
        while remaining > 0:
            chunk = f.read(min(remaining, size))
            if not chunk:
                raise OSError("the file ended early")
            at = end - remaining
            if rule.high and listed < cap:
                for hit in rule.high(chunk):
                    listed += 1
                    count, first = entry["found"].get(hit.severity, (0, None))
                    entry["found"][hit.severity] = (
                        count + 1, first or (t.name, at + hit.offset, hit.reason))
                if listed >= cap:
                    entry["capped"] = True
            if rule.notes:
                entry["notes"] += rule.notes(chunk)
            remaining -= len(chunk)
            advance(len(chunk))
    for type_id in sorted(stats):
        entry, rule = stats[type_id], rules[type_id]
        label = f"{rule.name} ({_fmt_bytes(entry['bytes'])})"
        if _dead_bytes.HIGH in entry["found"]:
            count, (tensor, offset, reason) = entry["found"][_dead_bytes.HIGH]
            if rule.code == "gguf-q8-zero-scale-data":
                text = (f"{count} Q8_0 block(s) carry data behind a zero scale "
                        f"({_fmt_bytes(count * 32)} that dequantize to zero)")
            else:
                more = "at least " if entry["capped"] else ""
                text = (f"{more}{count} {rule.name} block(s) hold {reason}; the first is in "
                        f"tensor {from_file(tensor, True)} at byte {offset}")
            report.findings.append(Finding(rule.code, HIGH, text))
        if _dead_bytes.MEDIUM in entry["found"]:
            count = entry["found"][_dead_bytes.MEDIUM][0]
            more = "at least " if entry["capped"] else ""
            report.checked.append(
                f"{label}: {more}{count} block(s) hold content behind a zero scale, as quantizers "
                "also write for weights too small for their scale; the scan cannot tell that "
                "from hidden data, so it is counted, not a finding")
        if rule.high or rule.notes:
            line = f"{label} read in full: {rule.describe}" if rule.describe else f"{label} read in full"
            if entry["notes"]:
                line += f"; {entry['notes']} counted, not a finding"
            report.checked.append(line)
        elif rule.every_bit_live:
            report.checked.append(f"{label}: {rule.describe}")
        else:
            report.skip(SKIP_FORMAT + rule.name, f"{label}: {rule.not_judged}")


def write_gguf_sanitized(src: Path, dst: Path, *, chat_template: "Optional[str]",
                         replace_template: bool) -> None:
    """Write a sanitized copy of the single-file GGUF *src* to *dst*: the same
    metadata and tensors with alignment 32, zero padding, nothing after the last
    tensor, no metadata value ``gguf_suspicious_metadata`` reports, and every
    Q8_0 block with a zero scale stored as all zero bytes (identical dequantized
    weights). With *replace_template*, every
    ``tokenizer.chat_template*`` entry is dropped and *chat_template*, when not
    None, is written as ``tokenizer.chat_template``.

    The copy is written to an unfinished file beside *dst* and put in place without
    replacing anything. Raises ValueError when *src* cannot be parsed, has an unusable
    ``general.alignment``, holds a tensor this localm cannot size, or *dst* exists,
    FileExistsError when a file appears at *dst* while the copy is written, and OSError
    on any other I/O failure."""
    from . import placing
    from .gguf_repack import _TMP_SUFFIX

    if dst.exists():
        raise ValueError(f"{dst.name} already exists")
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}{_TMP_SUFFIX}")
    with open(src, "rb", buffering=1 << 20) as f:
        try:
            layout = _gguf_scan_layout(f)
        except (struct.error, UnicodeDecodeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{src.name} is not a readable GGUF file: {exc}") from exc
        if not layout.alignment_ok:
            raise ValueError(f"{src.name} has an unusable general.alignment, so where its "
                             "tensor data starts is not known")
        sizes = []
        for t in layout.tensors:
            n = gguf_tensor_nbytes(t)
            if n is None:
                why = (f"has type {t.ggml_type}, which this localm does not know"
                       if t.ggml_type not in GGML_TYPE_BLOCKS else
                       "could not be sized (no dimensions, or a first dimension that is not a "
                       "whole number of blocks)")
                raise ValueError(f"tensor {t.name!r} {why}")
            sizes.append(n)
        data_start = _align_up(layout.info_end, layout.alignment)
        file_size = os.fstat(f.fileno()).st_size
        if any(data_start + t.offset + n > file_size for t, n in zip(layout.tensors, sizes, strict=True)):
            raise ValueError(f"{src.name} is shorter than its tensors")
        out_align = _GGUF_DEFAULT_ALIGNMENT
        kvs = bytearray()
        kv_count = 0
        dropped = gguf_suspicious_metadata(layout)
        for key, start, end in layout.kv_spans:
            if key == "general.alignment" or key in dropped:
                continue
            if replace_template and key.startswith(_CHAT_TEMPLATE_KEY_PREFIX):
                continue
            f.seek(start)
            kvs += f.read(end - start)
            kv_count += 1
        if replace_template and chat_template is not None:
            kb, vb = _CHAT_TEMPLATE_KEY_PREFIX.encode(), chat_template.encode("utf-8")
            kvs += (struct.pack("<Q", len(kb)) + kb + struct.pack("<I", _GGUF_TYPE_STRING)
                    + struct.pack("<Q", len(vb)) + vb)
            kv_count += 1
        infos = bytearray()
        new_off = 0
        for t, n in zip(layout.tensors, sizes, strict=True):
            nb = t.name.encode("utf-8")
            infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(t.dims))
            infos += struct.pack(f"<{len(t.dims)}Q", *t.dims)
            infos += struct.pack("<IQ", t.ggml_type, new_off)
            new_off += _align_up(n, out_align)
        head = (b"GGUF" + struct.pack("<I", layout.version)
                + struct.pack("<QQ", len(layout.tensors), kv_count) + bytes(kvs) + bytes(infos))
        head += b"\x00" * (-len(head) % out_align)
        try:
            with open(tmp, "xb") as out:
                out.write(head)
                for t, n in zip(layout.tensors, sizes, strict=True):
                    f.seek(data_start + t.offset)
                    remaining = n
                    while remaining > 0:
                        step = min(remaining, _SCAN_READ_CHUNK)
                        chunk = f.read(step)
                        if len(chunk) != step:
                            raise OSError(f"{src.name} ended inside tensor {t.name!r}")
                        if t.ggml_type == GGML_TYPE_Q8_0:
                            chunk = _q8_0_clear_hidden(chunk)
                        out.write(chunk)
                        remaining -= step
                    out.write(b"\x00" * (-n % out_align))
            placing.move_new(tmp, dst)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                logger.warning("could not remove the unfinished copy %s", tmp, exc_info=True)
            raise


def _q8_0_clear_hidden(chunk: bytes) -> bytes:
    """*chunk* (whole Q8_0 blocks) with every block whose scale is +0.0 or -0.0
    and whose quants are not all zero set to all zero bytes; returns *chunk*
    itself when there is none."""
    n = len(chunk) // _Q8_0_BLOCK
    span = n * _Q8_0_BLOCK
    lo = chunk[0:span:_Q8_0_BLOCK]
    hi = chunk[1:span:_Q8_0_BLOCK]
    buf = None
    i = lo.find(0)
    while i != -1:
        b = i * _Q8_0_BLOCK
        if not hi[i] & 0x7F and (hi[i] or chunk.count(0, b + 2, b + _Q8_0_BLOCK) != 32):
            if buf is None:
                buf = bytearray(chunk)
            buf[b:b + _Q8_0_BLOCK] = bytes(_Q8_0_BLOCK)
        i = lo.find(0, i + 1)
    return chunk if buf is None else bytes(buf)
