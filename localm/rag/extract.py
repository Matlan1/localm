# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plain-text extraction from document files. Stdlib wherever possible."""

from __future__ import annotations

import codecs
import itertools
import json
import re
import time
import unicodedata
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from typing import Callable, NamedTuple, Optional, Union
import io

from localm.cancellation import Cancelled

# Seam for tests: patch extract._monotonic, never time.monotonic globally.
_monotonic = time.monotonic

# Hard cap on extracted text per document.
MAX_TEXT_CHARS = 8_000_000

# Hard cap on the DECOMPRESSED bytes read out of a zip container (.docx),
# enforced with a bounded stream read rather than the zip header's self-reported
# size.
MAX_ARCHIVE_MEMBER_BYTES = 80_000_000
# Largest LZMA dictionary a zip member may ask for (that of LZMA's strongest preset).
_MAX_LZMA_DICT_BYTES = 64 * 1024 * 1024

# Hard cap on how many members an archive extractor will process, and the note
# emitted when either that cap or the whole-archive text budget is reached.
MAX_ARCHIVE_MEMBERS = 5_000
_ARCHIVE_TRUNCATED_NOTE = "[archive truncated: content budget reached]"
_ARCHIVE_NOT_READ_NOTE = "[{} archive member(s) not read: packed in a way localm does not unpack]"
_ARCHIVE_PICTURES_NOTE = "[{} image(s) in this archive not read: no model that reads images]"

# Hard caps on PDF extraction: a page count and a wall-clock deadline,
# checked between pages (a single page's own extract_text() call is not
# interruptible).
MAX_PDF_PAGES = 5_000
MAX_PDF_EXTRACT_SECONDS = 30.0
MAX_PDF_DESCRIBED_PAGES = 200
SCANNED_PDF_REASON = "scanned PDF, no text layer (needs a vision model)"

# Hard cap on the total bytes an archive extractor may INFLATE, across every
# member, whether or not that member yielded any text.
MAX_ARCHIVE_INFLATED_BYTES = 500_000_000

# Hard cap on how deeply extraction may descend into nested containers. The
# single-stream fallback (a bare .gz/.bz2/.xz that is not a tarball) re-enters
# extract_bytes on its decompressed inner bytes, so the descent is bounded here.
MAX_EXTRACT_DEPTH = 8

# Tar-family containers (plain tar plus single-stream gzip/bzip2/xz, which may be
# a compressed tarball or a single compressed file). All route to the tar-or-
# stream handler, which falls back to single-stream decompression when the
# payload is not actually a tar.
_TAR_LIKE_SUFFIXES = {".tar", ".gz", ".bz2", ".xz", ".tgz", ".tbz", ".txz"}

# Suffixes handled by extract_text. Anything not listed is refused.
_PLAIN_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".h", ".cpp",
    ".hpp", ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt",
    ".sh", ".ps1", ".bat", ".sql", ".r", ".lua", ".xml", ".css",
}

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".ogg", ".oga", ".opus", ".flac", ".m4a", ".aac"}
MAX_TRANSCRIBE_BYTES = 25 * 1024 * 1024
AUDIO_NO_TRANSCRIBER_REASON = "audio, not transcribed here (needs a speech model)"
PICTURE_NOT_READ_REASON = "image, not read here (needs a model that reads images)"
AUDIO_TOO_LARGE_REASON = ("audio over 25 MB (reading it in parts needs the voice plugin: "
                          "install it with its packages on the Plugins page)")
AUDIO_NO_SPEECH_REASON = "audio with no speech"
AUDIO_NO_SPEECH_MODEL_REASON = "audio (no speech model installed)"
AUDIO_DECODER_BROKEN_REASON = ("audio (PyAV, which reads sound files, is installed but does "
                               "not start: start setup-gui in LocaLM's folder and choose \"Repair or reinstall\")")
AUDIO_SPEECH_MODEL_NOT_DOWNLOADED_REASON = (
    "audio (the speech model is not downloaded: download it in Settings under Voice)")
DESCRIPTION_CUT_NOTE = "[description cut short: the vision model's output limit was reached]"
_ARCHIVE_SUFFIXES = {".zip", ".tar", ".gz", ".bz2", ".xz", ".tgz", ".tbz", ".txz"}

EXTRACTABLE_SUFFIXES = _PLAIN_SUFFIXES | {".pdf", ".docx", ".html", ".htm", ".ipynb"} | _IMAGE_SUFFIXES | _ARCHIVE_SUFFIXES

# Suffixes of files that look like keys, passwords or certificates: PEM keys and
# certs, PKCS bundles, keystores, and formats that hold a private key inline
# (OpenVPN configs, Terraform state). The local owner chooses such a file by
# itself; any other caller never indexes one (confine_index_path).
#
# Separate from UNINDEXABLE_SUFFIXES below: a key file is listed by name and can
# be added, an unindexable file has no text to index.
SECRET_SUFFIXES = {
    ".pem", ".key", ".crt", ".cer", ".der", ".p12", ".pfx",
    ".keystore", ".jks", ".asc", ".gpg", ".kdbx",
    ".ppk", ".p8", ".pk8", ".pkcs12", ".p7b", ".p7c", ".ovpn",
    ".kdb", ".jceks", ".bks", ".truststore", ".pvk",
    ".token", ".tfstate", ".tfvars",
}

# NON-SECRET files with no extractable text. Not a refusal: such a file is
# reported as an individual failure and the rest of the batch still indexes.
UNINDEXABLE_SUFFIXES = {
    # Executables / Binaries
    ".exe", ".dll", ".so", ".dylib", ".bin", ".out", ".app", ".msi",
    # Unsupported Images (non-standard / non-multimodal target)
    ".bmp", ".ico", ".tiff",
    # Video
    ".mp4", ".mkv", ".avi", ".mov", ".wmv",
    # Archives we don't want to expand as files directly (unsupported formats)
    ".7z", ".rar",
    # Fonts
    ".ttf", ".otf", ".woff", ".woff2",
    # Other binary data
    ".pyc", ".pyd", ".db", ".sqlite",
    # Model weights / large ML binaries, refused before the file is read.
    ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".ckpt", ".h5",
    ".pb", ".tflite", ".npz", ".npy", ".pkl",
}

# Whole file names of key and password files that no suffix tells.
SECRET_INDEX_NAMES = {
    ".netrc", "_netrc", ".pgpass", ".htpasswd", ".git-credentials",
    ".npmrc", ".pypirc", ".dockercfg", ".s3cfg", ".boto", "auth.json",
    ".envrc",   # direnv: a shell script that routinely exports secrets, like .env
}


# Config-doc TEMPLATES that are indexed rather than treated as secret. An
# allowlist: any .env* name not listed here is treated as secret.
SAFE_ENV_TEMPLATE_NAMES = {
    ".env.example",     # canonical; the one name upstream gitignore un-ignores
    ".env.template",
    ".env.sample",
    ".env.dist",
}


# A file called nothing but one of these words is a key or password file when its
# suffix is in _SECRET_WORD_SUFFIXES. Spaces, "-" and "_" are left out of the
# comparison.
_SECRET_WORDS = {
    "password", "passwords", "passwd", "secret", "secrets", "credential",
    "credentials", "kubeconfig",
    "passwort", "passw\u00f6rter", "passwoerter", "kennwort", "kennw\u00f6rter",
    "kennwoerter", "zugangsdaten",
    "contrase\u00f1a", "contrase\u00f1as", "contrasena", "contrasenas", "credenciales",
    "motdepasse", "motsdepasse", "identifiants",
}
_SECRET_WORD_SUFFIXES = {"", ".txt", ".csv", ".json", ".yaml", ".yml", ".toml",
                         ".ini", ".cfg", ".conf", ".xml"}
_SSH_KEY_RE = re.compile(r"id_(?:rsa|dsa|ecdsa|ed25519)(?:[._-].*)?", re.DOTALL)
_SERVICE_KEY_RE = re.compile(r"(?:client_secret|service[-_]?account).*\.json", re.DOTALL)
_TEMPLATE_WORDS = {"example", "sample", "template", "dist"}
_KEY_HEAD_BYTES = 4096


def is_secret_index_name(name: str) -> bool:
    """True for the name of a file that looks like it holds keys, passwords or
    certificates. A compression suffix (.gz, .bz2, .xz) does not count.

    A name in SAFE_ENV_TEMPLATE_NAMES is not one; every other name that is
    ".env" or starts with ".env." is.
    """
    low = unicodedata.normalize("NFC", name).lower()
    while low.endswith((".gz", ".bz2", ".xz")):
        low = low.rpartition(".")[0]
    if low in SAFE_ENV_TEMPLATE_NAMES:
        return False
    if (low == ".env" or low.startswith((".env.", "model_source_credentials.json"))
            or low in SECRET_INDEX_NAMES):
        return True
    stem, dot, end = low.rpartition(".")
    suffix = dot + end if stem else ""
    if suffix in SECRET_SUFFIXES or low.endswith((".tfstate.backup", ".tfvars.json")):
        return True
    is_document = (suffix in EXTRACTABLE_SUFFIXES
                   and suffix not in _SECRET_WORD_SUFFIXES)
    if low.endswith(".env") or ".env." in low:
        return not is_document and not (
            _TEMPLATE_WORDS & set(re.split(r"[._\- ]", low)))
    if _SSH_KEY_RE.fullmatch(low):
        return not is_document and suffix != ".pub"
    if _SERVICE_KEY_RE.fullmatch(low):
        return True
    word = re.sub(r"[ _-]", "", (stem or low).lstrip("."))
    return word in _SECRET_WORDS and suffix in _SECRET_WORD_SUFFIXES


def holds_no_key(name: str, text: str) -> bool:
    """Whether a file named *name* with the first *text* is a ``.asc`` text document
    (AsciiDoc) and not a PGP or PEM file: *text* does not start with a
    "-----BEGIN" line, and no line of it starts a PGP private key."""
    return (name.lower().endswith(".asc")
            and not text.lstrip("\ufeff \t\r\n").startswith("-----BEGIN ")
            and not re.search(r"^-----BEGIN PGP PRIVATE KEY", text, re.MULTILINE))


def is_key_file(path: Path) -> bool:
    """Whether the file at *path* looks like it holds keys, passwords or
    certificates: ``is_secret_index_name``, except for a ``.asc`` file that can be
    read and ``holds_no_key``. localm's own files with keys count too, by place."""
    from ._store.confine import is_own_secret
    if not is_secret_index_name(path.name):
        return is_own_secret(path)
    if path.suffix.lower() != ".asc":
        return True
    try:
        with open(path, "rb") as fh:
            return not holds_no_key(path.name, _decode_text(fh.read(_KEY_HEAD_BYTES)))
    except OSError:
        return True


class ArchiveKeys(NamedTuple):
    """The key files inside one archive, by member name: the ones its text
    includes and the ones it leaves out. With *only*, these members are read and
    no other."""
    taken: frozenset = frozenset()
    left: frozenset = frozenset()
    only: Optional[frozenset] = None


# Directories to skip when processing ZIP files (mirrors rag/_store/indexing.py _SKIP_DIRS)
_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__",
              ".pytest_cache", ".mypy_cache", "dist", "build", ".idea",
              ".vscode"}

# Cache for the LLM format tie-break, keyed by unknown extension, so a corpus of
# same-extension files classifies at most once per process. An attempt that gave
# no label is cached as "text" until the time.monotonic() deadline recorded in
# _EXT_CLASSIFICATION_RETRY_AT, then tried again.
_EXT_CLASSIFICATION_CACHE: dict[str, str] = {}
_EXT_CLASSIFICATION_RETRY_AT: dict[str, float] = {}
_FAILED_TIEBREAK_RETRY_S = 600.0

# Canonical, lowercase format labels for the file types localm indexes. A known
# extension decides; the structural sniff below runs only for an unknown
# extension whose bytes decoded as text. The label feeds retrieval-filtering and
# display, not parsing.
_SUFFIX_FORMAT = {
    ".txt": "text", ".log": "text", ".rst": "text",
    ".md": "markdown", ".markdown": "markdown",
    ".csv": "csv", ".tsv": "csv",
    ".json": "json", ".jsonl": "json",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    ".ini": "ini", ".cfg": "ini",
    ".xml": "xml", ".html": "html", ".htm": "html", ".css": "css",
    ".py": "python", ".js": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".java": "java", ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".go": "go", ".rs": "rust", ".rb": "ruby",
    ".php": "php", ".swift": "swift", ".kt": "kotlin",
    ".sh": "shell", ".ps1": "powershell", ".bat": "batch",
    ".sql": "sql", ".r": "r", ".lua": "lua",
    ".pdf": "pdf", ".docx": "docx", ".ipynb": "notebook",
    ".png": "image", ".jpg": "image", ".jpeg": "image",
    ".webp": "image", ".gif": "image",
    ".zip": "archive", ".tar": "archive", ".gz": "archive", ".bz2": "archive",
    ".xz": "archive", ".tgz": "archive", ".tbz": "archive", ".txz": "archive",
}


# The structural sniff reads a bounded prefix only; JSON larger than
# _JSON_PARSE_MAX is confirmed by matching the closing bracket instead of parsed.
_SNIFF_PREFIX = 65_536
_JSON_PARSE_MAX = 1_000_000
# Tag names that mark HTML rather than generic XML. Single-letter/ambiguous names
# are excluded, so a real XML element does not read as HTML.
_HTML_TAG_RE = re.compile(
    r"</?(?:div|span|body|table|tr|td|th|ul|ol|li|h[1-6]|section|article|"
    r"head|title|nav|header|footer|button|form|input|img|p)\b")


def sniff_text_format(text: str) -> Optional[str]:
    """Best-effort STRUCTURAL format label for already-decoded text, using only
    cheap deterministic shape over a bounded prefix - no model call, no network,
    no stall. Returns a lowercase label when the structure is unambiguous, or
    ``None`` when unsure so the caller can fall back (to the extension, a gated
    LLM tie-break, or "text").
    """
    s = text.lstrip()
    if not s:
        return None
    head = s[:1]

    # JSON: parse when the document is small; for a large one, match the closing
    # bracket instead.
    if head in "{[":
        if len(s) <= _JSON_PARSE_MAX:
            try:
                json.loads(s)
                return "json"
            except Exception:
                pass
        else:
            close = "}" if head == "{" else "]"
            if s.rstrip()[-1:] == close:
                return "json"

    prefix = s[:_SNIFF_PREFIX]

    # HTML / XML: a leading angle bracket. An explicit XML declaration is
    # definitive; otherwise recognisable HTML tag names (incl. bare fragments)
    # beat the generic-tag fall-through to XML.
    if head == "<":
        low = prefix.lower()
        if low.startswith("<?xml"):
            return "xml"
        if "<!doctype html" in low or "<html" in low or _HTML_TAG_RE.search(low):
            return "html"
        if re.match(r"<[a-z][\w:.-]*[\s/>]", low):
            return "xml"

    # The remaining line-shape heuristics look at the first handful of non-blank
    # lines of the prefix only.
    lines = [ln for ln in prefix.splitlines() if ln.strip()][:20]

    # INI / TOML: a "[section]" header plus at least one "key = value" line.
    if head == "[" and any(re.match(r"\[[^\]]+\]\s*$", ln.strip()) for ln in lines[:5]):
        if any("=" in ln for ln in lines):
            return "ini"

    # CSV: a consistent, non-zero comma count across the first rows, plus either
    # >=3 columns or >=3 rows, and no code/prose punctuation in a row.
    if len(lines) >= 2 and "," in lines[0]:
        rows = lines[:10]
        counts = [ln.count(",") for ln in rows]
        looks_code = any(ch in ln for ln in rows for ch in "(){};")
        if (counts[0] >= 1 and len(set(counts)) == 1
                and (counts[0] >= 2 or len(rows) >= 3) and not looks_code):
            return "csv"

    # Markdown: an ATX heading at the very top, corroborated by another markdown
    # marker.
    if lines and re.match(r"#{1,6}\s+\S", lines[0]):
        corroborated = (
            any(re.match(r"#{1,6}\s+\S", ln) for ln in lines[1:])
            or any(ln.lstrip().startswith(("- ", "* ", "```", "> ")) for ln in lines)
            or "](" in prefix
        )
        if corroborated:
            return "markdown"

    # YAML: "key: value" block-mapping lines must be the dominant shape and carry
    # no assignment/call punctuation.
    kv = [ln for ln in lines
          if re.match(r"[A-Za-z0-9_.-]+\s*:(\s+\S|\s*$)", ln)
          and not any(ch in ln for ch in "={(")]
    if len(kv) >= 2 and len(kv) >= 0.6 * len(lines):
        return "yaml"

    return None


def _normalise_label(guess: str) -> str:
    """Reduce a raw LLM classification to a single clean lowercase token."""
    g = (guess or "").strip().lower().replace("`", "")
    parts = g.split()
    g = parts[0] if parts else ""
    return re.sub(r"[^a-z0-9_+#.-]", "", g)[:32]


def classify_format(text: str, filename: str = "", *,
                    classify_fn: Optional[Callable[[str], Optional[str]]] = None) -> str:
    """Return a short, lowercase format label for an already-extracted document.

    Free and deterministic first: a KNOWN extension is authoritative, then a
    structural content sniff (:func:`sniff_text_format`). Only when BOTH are
    inconclusive is *classify_fn* (an LLM tie-break) consulted - and only when the
    user left ``rag_classify_unknown_files`` on. *classify_fn* must itself be a
    no-op when no chat model is loaded (see the rag plugin's ``_make_self_classify``),
    so an embedding-only index never stalls on a chat call; an optional
    ``classify_fn.ready()`` returning False skips the attempt. Always returns a label
    (falling back to "text") so every chunk can carry one for filtering / display.
    """
    if not text.strip():
        return "text"
    suffix = Path(filename).suffix.lower()
    known = _SUFFIX_FORMAT.get(suffix)
    if known:
        return known
    sniffed = sniff_text_format(text)
    if sniffed:
        return sniffed
    # Unknown extension and inconclusive structure: the only place a model is
    # consulted, and only when the toggle is on. A real guess is cached per
    # extension for the process; an attempt that failed or gave no label answers
    # "text" for _FAILED_TIEBREAK_RETRY_S, then is tried again. With the toggle off
    # the cache is not read. A *classify_fn* whose ``ready()`` is false makes no
    # attempt and nothing is cached.
    if classify_fn is not None:
        try:
            from localm.config import load_config
            enabled = bool(load_config().get("rag_classify_unknown_files", True))
        except Exception as e:
            # Config unreadable: fall back to the default (feature on) and log it.
            from localm.debuglog import logger as _dbg
            _dbg.debug("rag classify_format: could not load config, assuming "
                       "rag_classify_unknown_files=on: %s", e)
            enabled = True
        if enabled:
            retry_at = _EXT_CLASSIFICATION_RETRY_AT.get(suffix)
            if retry_at is not None and time.monotonic() >= retry_at:
                _EXT_CLASSIFICATION_CACHE.pop(suffix, None)
                _EXT_CLASSIFICATION_RETRY_AT.pop(suffix, None)
            cached = _EXT_CLASSIFICATION_CACHE.get(suffix)
            if cached is not None:
                return cached
            ready = getattr(classify_fn, "ready", None)
            if ready is not None and not ready():
                return "text"
            label = _normalise_label(classify_fn(text[:1000]) or "")
            if label:
                _EXT_CLASSIFICATION_RETRY_AT.pop(suffix, None)
            else:
                label = "text"
                _EXT_CLASSIFICATION_RETRY_AT[suffix] = (
                    time.monotonic() + _FAILED_TIEBREAK_RETRY_S)
            _EXT_CLASSIFICATION_CACHE[suffix] = label
            return label
    return "text"


def sniff_format(data: bytes, filename: str) -> Optional[str]:
    """Sniff the format of a file based on its magic bytes/content.
    Returns the mapped extension (e.g. '.pdf', '.docx', '.html', '.ipynb', '.txt', '.zip')
    or None if it appears to be binary and unsupported.
    """
    return _sniff_bytes(data)


def _sniff_bytes(data: bytes) -> Optional[str]:
    """:func:`sniff_format` of *data*."""
    if not data:
        return ".txt"  # empty file behaves as text

    # 1. Signature checks
    if data.startswith(b"%PDF-"):
        return ".pdf"

    if data.startswith(b"PK\x03\x04"):
        # Could be .docx or a general .zip
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = zf.namelist()
                if "word/document.xml" in names:
                    return ".docx"
                return ".zip"
        except Exception:
            return None  # corrupt zip

    # Images
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpeg"
    if data.startswith(b"GIF8"):
        return ".gif"
    if data.startswith(b"RIFF") and len(data) >= 12 and data[8:12] == b"WEBP":
        return ".webp"

    # Tar archives (uncompressed, or compressed with gzip/bzip2/xz)
    if len(data) >= 262 and data[257:262] == b"ustar":
        return ".tar"
    if data.startswith(b"\x1f\x8b"):
        return ".tar"
    if data.startswith(b"BZh"):
        return ".tar"
    if data.startswith(b"\xfd7zXZ\x00"):
        return ".tar"

    # HTML sniff
    sample_len = min(len(data), 1024)
    sample = data[:sample_len]
    sample_lower = sample.lower()
    if b"<html" in sample_lower or b"<!doctype html" in sample_lower:
        return ".html"

    # JSON / ipynb sniff
    stripped = sample.strip()
    if stripped.startswith((b"{", b"[")):
        try:
            parsed = json.loads(data.decode("utf-8", errors="ignore"))
            if isinstance(parsed, dict) and "cells" in parsed:
                return ".ipynb"
            return ".json"
        except Exception:
            pass

    # 2. Text check (avoid binary files)
    return ".txt" if _text_codec(data) is not None else None


# Control characters that do not occur in text. Bell, backspace, vertical tab,
# form feed and escape do (terminal titles, overstruck man pages, page breaks,
# colour codes in logs).
_NON_TEXT_CONTROLS = frozenset(range(32)) - {7, 8, 9, 10, 11, 12, 13, 27}

# Characters frequent in running text of each legacy multi-byte encoding's
# language, used to pick between encodings that all decode a file.
_LEGACY_MARKERS = {
    "gb18030": frozenset("的一是不了在人有我他这个们中来上大为和国地到以说时要就出会也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实"),
    "big5": frozenset("的一是不了在人有我他這個們中來上大為和國地到以說時要就出會也你對生能而子那得於著下自之年過發後作裡用道行所然家種事成方多經麼去法學如都同現當沒動面起看定天分還進好小部其些主樣理心她本前開但因只從想實"),
    "cp949": frozenset("이다는의에가을하고지를기한서도사로리으나자들수대그것인게일어있해시정주전보적라면요까부상니마"),
}

# Legacy encodings tried after UTF-8, in order of preference when no marker
# decides between them.
_LEGACY_CODECS = ("cp1252", "cp932", "gb18030", "big5", "cp949")

# The bytes the encoding detection looks at.
_DETECT_BYTES = 65536


def _controls_ok(chars) -> bool:
    """True when at most 2% of *chars* (byte values or one-character strings)
    are control characters that do not occur in text."""
    chars = list(chars)
    bad = sum(1 for c in chars
              if (c if isinstance(c, int) else ord(c)) in _NON_TEXT_CONTROLS)
    return bad <= len(chars) * 0.02


def _kana_share(text: str) -> float:
    """Hiragana and katakana per non-ASCII character of *text*, less the share
    of half-width katakana (what other CJK encodings decode to under cp932)."""
    wide = sum(1 for c in text if "\u3041" <= c <= "\u30ff")
    narrow = sum(1 for c in text if "\uff61" <= c <= "\uff9f")
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return (wide - narrow) / non_ascii if non_ascii else 0.0


def _legacy_codec(data: bytes) -> Optional[str]:
    """The legacy encoding *data* decodes with, or None when none of
    ``_LEGACY_CODECS`` decodes it. Bytes with runs of two or more non-ASCII
    bytes (double-byte text) go to the multi-byte encoding whose language's
    frequent characters, or kana for cp932, make up the largest share of the
    decoded text; otherwise the first encoding in ``_LEGACY_CODECS`` that
    decodes the bytes is used."""
    head = data[:_DETECT_BYTES]
    decoded: dict = {}
    for codec in _LEGACY_CODECS:
        try:
            decoded[codec] = codecs.getincrementaldecoder(codec)("strict").decode(
                head, final=len(head) == len(data))
        except UnicodeDecodeError:
            continue
    if not decoded:
        return None
    runs = re.findall(rb"[\x80-\xff]+", head)
    if runs and sum(map(len, runs)) / len(runs) >= 1.8:
        scores = {}
        for codec, text in decoded.items():
            if codec == "cp932":
                scores[codec] = _kana_share(text)
            elif codec in _LEGACY_MARKERS:
                non_ascii = [c for c in text if ord(c) > 127]
                if non_ascii:
                    hits = sum(1 for c in non_ascii if c in _LEGACY_MARKERS[codec])
                    scores[codec] = hits / len(non_ascii)
        best = max(scores, key=lambda c: scores[c], default=None)
        if best is not None and scores[best] > 0:
            return best
    return next(iter(decoded))


def _text_codec(data: bytes) -> Optional[str]:
    """The codec *data* reads as text with, or None when it is not text.

    A byte-order mark names UTF-8 or UTF-16. A first block more than a quarter
    NUL bytes is BOM-less UTF-16 when it decodes as UTF-16 of the matching
    endianness with no NUL character and few control characters; otherwise it
    is binary. Any other block holding a NUL byte, or more than 2% control
    characters that do not occur in text, is binary. The rest is UTF-8 when it
    decodes as UTF-8, else the encoding ``_legacy_codec`` picks."""
    if not data:
        return "utf-8"
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    if data.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    sample = data[:512]
    if sample.count(0) > len(sample) // 4:
        codec = "utf-16-be" if sample[0:1] == b"\x00" else "utf-16-le"
        try:
            text = codecs.getincrementaldecoder(codec)("strict").decode(
                sample, final=len(sample) == len(data))
        except UnicodeDecodeError:
            return None
        if "\x00" in text or not _controls_ok(text):
            return None
        return codec
    if b"\x00" in sample or not _controls_ok(sample):
        return None
    try:
        data.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return _legacy_codec(data)


def _binary_in_text_file(data: bytes) -> Optional[str]:
    """What a file with a plain-text suffix holds instead of text ("a PNG image",
    "binary data"), or None when its bytes read as text (see ``_text_codec``) and
    carry no document or image signature."""
    kind = {".pdf": "a PDF document", ".docx": "a Word document", ".zip": "a ZIP archive",
            ".tar": "an archive", ".png": "a PNG image", ".jpeg": "a JPEG image",
            ".gif": "a GIF image", ".webp": "a WebP image"}.get(_sniff_bytes(data) or "")
    if kind is not None:
        return kind
    return None if _text_codec(data) is not None else "binary data"


class ExtractError(Exception):
    """A document could not be converted to text. The message says why and,
    where applicable, what to install. *remember* is set when the outcome
    depends only on the file's content, so an index may record it and not
    read the unchanged file again."""

    def __init__(self, message: str = "", *, remember: bool = False):
        super().__init__(message)
        self.remember = remember


class NoTextToIndex(ExtractError):
    """A document holds no text to read: an empty file, binary data, or a
    format no extractor reads. Not a failure of the reader: indexing counts it
    as skipped. *reason* is a short label shared by every file skipped for the
    same cause ("empty file", "binary or unsupported format (.opus)"); the
    message is the full explanation. *remember*: see ``ExtractError``."""

    def __init__(self, message: str, reason: str, *, remember: bool = False):
        super().__init__(message, remember=remember)
        self.reason = reason


class PictureNotRead(NoTextToIndex):
    """A picture, or an archive holding nothing else, read without a function that
    describes pictures."""

    def __init__(self, filename: str):
        super().__init__(f"No text in {filename}: it is an image, and nothing here reads "
                         "images.", PICTURE_NOT_READ_REASON)


class PartialDescription(str):
    """An image description a model's output limit cut short."""


class ExtractedText(str):
    """Extracted text with ``cut_short``: the parts of the document ("page 3",
    "the image", "notes.zip, page 2") whose description a model's output limit
    cut short. Each such part carries ``DESCRIPTION_CUT_NOTE`` in the text.
    ``pictures_left`` counts the pictures of an archive that nothing read."""

    cut_short: tuple = ()
    pictures_left: int = 0

    def __new__(cls, text: str, cut_short=(), pictures_left: int = 0):
        obj = super().__new__(cls, text)
        obj.cut_short = tuple(cut_short)
        obj.pictures_left = pictures_left
        return obj


def _with_cut(text: str, cut: list, pictures: int = 0) -> str:
    """*text* as ``ExtractedText`` carrying *cut* and *pictures* unread ones, or
    *text* unchanged when there are neither."""
    return ExtractedText(text, cut, pictures) if cut or pictures else text


def binary_skip_reason(suffix: str) -> str:
    """The ``NoTextToIndex.reason`` for a binary or unsupported file whose
    extension is *suffix* (lower-cased, with its dot, or empty)."""
    return f"binary or unsupported format ({suffix or 'no extension'})"


def _decode_text(data: bytes) -> str:
    """
    Decode a plain-text file without trusting it to be UTF-8.

    Windows editors routinely save "text files" as UTF-16; blindly decoding
    those as UTF-8 yields NUL-interleaved mojibake that an LLM cannot read -
    the attachment then looks present but carries no information.
    """
    codec = _text_codec(data)
    if codec is None:
        # Not text by ``_text_codec``: cp1252 maps every byte.
        codec = "cp1252"
    return data.decode(codec, errors="replace")


# A terminal control sequence: CSI (colours, cursor moves), OSC (titles,
# links) up to its terminator and never past the end of its line, or a two-byte
# escape.
_TERMINAL_ESCAPE_RE = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b\n]*(?:\x07|\x1b\\)?|\x1b[@-_]?")


def _strip_terminal_escapes(text: str) -> str:
    """*text* without terminal control sequences (an ANSI-coloured log)."""
    return _TERMINAL_ESCAPE_RE.sub("", text) if "\x1b" in text else text


def extract_text(path: Path,
                 describe_image_fn: Optional[Callable[[bytes, str], Optional[str]]] = None,
                 transcribe_audio_fn: Optional[Callable[[bytes, str], str]] = None, *,
                 on_progress: Optional[Callable[[str], None]] = None) -> str:
    """Return the plain text of *path*. Raises ExtractError on failure. An
    audio file is never read whole: it is decoded as a stream and transcribed
    in pieces (see ``_transcribe``). *on_progress*: see ``extract_bytes``."""
    path = Path(path)
    if not path.is_file():
        raise ExtractError(f"Not a file: {path}")
    if path.suffix.lower() in AUDIO_SUFFIXES:
        return _transcribe(path, path.name, transcribe_audio_fn, on_progress)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise ExtractError(f"Cannot read {path.name}: {e}") from e
    return extract_bytes(data, path.name, describe_image_fn=describe_image_fn,
                         transcribe_audio_fn=transcribe_audio_fn, on_progress=on_progress)


def _clock(seconds: float) -> str:
    """*seconds* as "h:mm:ss" or "m:ss"."""
    s = int(seconds)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _transcribe(source: Union[Path, bytes], filename: str,
                transcribe_audio_fn: Optional[Callable[[bytes, str], str]],
                on_progress: Optional[Callable[[str], None]]) -> str:
    """The transcript of audio *source* (a path or the file's bytes).

    With PyAV installed the audio is decoded as a stream into WAV pieces of
    ``audio_split.PIECE_SECONDS`` and each piece goes to *transcribe_audio_fn*,
    so the file's length and size do not matter. Without PyAV the file goes
    whole, and one over ``MAX_TRANSCRIBE_BYTES`` raises ``NoTextToIndex`` with
    ``AUDIO_TOO_LARGE_REASON`` without being read. *on_progress* is called
    before each piece: with a line naming the piece when the recording is
    longer than one piece, else with "".

    Raises ``NoTextToIndex`` with no transcriber, with
    ``AUDIO_DECODER_BROKEN_REASON`` when PyAV is installed but cannot load, with
    what the transcriber raises itself, and (remembered) for an empty
    transcript; ``ExtractError``, remembered when the audio cannot be decoded
    and not remembered when the transcriber fails, so a later add tries the file
    again; ``Cancelled`` as raised."""
    from . import audio_split
    name = Path(filename).name
    if transcribe_audio_fn is None:
        raise NoTextToIndex(f"{name} is audio; it is indexed by its transcript "
                            "when a speech model can transcribe it.",
                            AUDIO_NO_TRANSCRIBER_REASON)
    if audio_split.can_split():
        broken = audio_split.decoder_error()
        if broken is not None:
            raise NoTextToIndex(f"{name} was not transcribed: PyAV cannot load ({broken}).",
                                AUDIO_DECODER_BROKEN_REASON)
        pieces = audio_split.wav_pieces(source)
        piece_name = f"{Path(name).stem}.wav"
    else:
        try:
            size = source.stat().st_size if isinstance(source, Path) else len(source)
            if size > MAX_TRANSCRIBE_BYTES:
                raise NoTextToIndex(f"{name} is audio over 25 MB; transcribing it in "
                                    "parts needs PyAV.", AUDIO_TOO_LARGE_REASON)
            data = source.read_bytes() if isinstance(source, Path) else source
        except OSError as e:
            raise ExtractError(f"Cannot read {name}: {e}") from e
        pieces = iter([(data, 0.0, None)])
        piece_name = name
    texts = []
    try:
        for wav, start, total in pieces:
            if on_progress is not None:
                if total is not None and total > audio_split.PIECE_SECONDS:
                    on_progress(f"{name}: transcribing from {_clock(start)} of {_clock(total)}")
                else:
                    on_progress("")
            try:
                texts.append((transcribe_audio_fn(wav, piece_name) or "").strip())
            except (NoTextToIndex, Cancelled):
                raise
            except Exception as e:
                raise ExtractError(f"Transcription of {name} failed: {e}") from e
    except audio_split.AudioUndecodable as e:
        raise ExtractError(f"Transcription of {name} failed: {e}", remember=True) from e
    text = "\n".join(t for t in texts if t)
    if not text:
        raise NoTextToIndex(f"No speech was heard in {name}", AUDIO_NO_SPEECH_REASON,
                            remember=True)
    return text


def extract_bytes(data: bytes, filename: str,
                  describe_image_fn: Optional[Callable[[bytes, str], Optional[str]]] = None,
                  *, transcribe_audio_fn: Optional[Callable[[bytes, str], str]] = None,
                  on_progress: Optional[Callable[[str], None]] = None,
                  archive_keys: Optional[ArchiveKeys] = None,
                  _depth: int = 0) -> str:
    """Extract plain text from in-memory file content (chat attachments) -
    nothing is written to disk, so privacy mode stays trace-free.

    An audio file (``AUDIO_SUFFIXES``) is indexed by its transcript, see
    ``_transcribe``. Audio inside an archive is not transcribed.

    *on_progress*, when given, is called with a line before each scanned PDF
    page is described and before each piece of audio is transcribed; an
    exception it raises ends the extraction. A description cut short by the
    model's output limit (``PartialDescription``) is marked in the text and
    named in the returned ``ExtractedText.cut_short``. ``Cancelled`` raised by
    a describer, a transcriber or *on_progress* passes through unchanged.

    *archive_keys*, when given, names the members of an archive that are left
    out (``left``) and the dot files that are read although dot files are
    skipped (``taken``), or the only ones to read (``only``).

    ``_depth`` is an INTERNAL recursion counter: the archive/compression handlers
    re-enter this function on contained or decompressed bytes with ``_depth + 1``,
    and a value past ``MAX_EXTRACT_DEPTH`` is refused (a nested-container bomb).
    Callers never pass it."""
    if _depth > MAX_EXTRACT_DEPTH:
        raise ExtractError(
            f"{filename}: nested containers/compression too deep "
            f"(>{MAX_EXTRACT_DEPTH}); refusing to extract (possible "
            "decompression bomb).")
    suffix = Path(filename).suffix.lower()

    inferred_ext = _read_as(data, filename)
    if not inferred_ext:
        listed = (EXTRACTABLE_SUFFIXES if describe_image_fn is not None
                  else EXTRACTABLE_SUFFIXES - _IMAGE_SUFFIXES)
        raise NoTextToIndex(
            f"Unsupported or binary file format for '{suffix}' ({filename}). Supported: "
            + ", ".join(sorted(listed)), binary_skip_reason(suffix))

    cut: tuple = ()
    if inferred_ext == ".zip":
        text = _extract_zip(data, filename, describe_image_fn,
                            archive_keys=archive_keys, _depth=_depth)
    elif inferred_ext in _TAR_LIKE_SUFFIXES:
        text = _extract_tar_or_stream(data, filename, describe_image_fn,
                                      archive_keys=archive_keys, _depth=_depth)
    elif inferred_ext in _IMAGE_SUFFIXES:
        if not describe_image_fn:
            raise PictureNotRead(filename)
        mime_type = "image/png"
        if inferred_ext == ".jpg" or inferred_ext == ".jpeg":
            mime_type = "image/jpeg"
        elif inferred_ext == ".gif":
            mime_type = "image/gif"
        elif inferred_ext == ".webp":
            mime_type = "image/webp"

        try:
            desc = describe_image_fn(data, mime_type)
        except Cancelled:
            raise
        except Exception as e:
            raise ExtractError(f"Image description failed: {e}") from e
        if not desc or not desc.strip():
            raise ExtractError(f"Active model returned empty description for {filename}")
        text = desc
        if isinstance(desc, PartialDescription):
            text = f"{desc.strip()}\n{DESCRIPTION_CUT_NOTE}"
            cut = ("the image",)
    elif suffix in AUDIO_SUFFIXES:
        text = _transcribe(data, filename, transcribe_audio_fn, on_progress)
    elif inferred_ext in _PLAIN_SUFFIXES:
        # The format label is derived separately by classify_format() at index
        # time and carried into chunk metadata.
        binary = _binary_in_text_file(data)
        if binary:
            raise NoTextToIndex(
                f"{filename} is named as a text file but holds {binary}; it was "
                "not read as text.", f"{binary} under a text name ({suffix})")
        text = _strip_terminal_escapes(_decode_text(data))
    elif inferred_ext in (".html", ".htm"):
        from localm.netpolicy import html_to_text
        text = html_to_text(_decode_text(data))
    elif inferred_ext == ".docx":
        text = _extract_docx(data, filename)
    elif inferred_ext == ".ipynb":
        text = _extract_ipynb(data, filename)
    elif inferred_ext == ".pdf":
        text = _extract_pdf(data, filename, describe_image_fn, on_progress)
    else:
        raise NoTextToIndex(
            f"Unsupported file type '{suffix}' ({filename}). Supported: "
            + ", ".join(sorted(EXTRACTABLE_SUFFIXES)), binary_skip_reason(suffix))

    cut = cut or getattr(text, "cut_short", ())
    pictures = getattr(text, "pictures_left", 0)
    text = text.strip()
    if not text and pictures:
        raise PictureNotRead(filename)
    if not text:
        raise NoTextToIndex(f"No extractable text in {filename}",
                            "empty file" if not data.strip() else "no extractable text")
    return _with_cut(text[:MAX_TEXT_CHARS], list(cut), pictures)


def _archive_log():
    from localm.debuglog import logger as _dbg
    return _dbg


def _archive_identity_debug(msg: str, *args) -> None:
    """Log an archive-member or document identity detail at DEBUG.

    Verbatim, as debug-log content (``debuglog.log_content``) under the
    ``rag extract identity:`` prefix, when the debug log may hold content;
    otherwise a fixed line with the identity withheld. DEBUG records never
    enter the always-on activity ring (INFO and above only)."""
    from localm.debuglog import log_content
    if not log_content("rag extract identity: " + msg, *args):
        _archive_log().debug("rag extract identity withheld")


def _archive_budget() -> int:
    """How many chars an archive extractor may accumulate before stopping. Leaves
    room for the truncation note so it survives the outer MAX_TEXT_CHARS cap."""
    return max(0, MAX_TEXT_CHARS - len(_ARCHIVE_TRUNCATED_NOTE) - 4)


def _join_archive(texts: list, truncated: bool, not_read: int = 0, pictures: int = 0) -> str:
    """The merged text of an archive, ending with a note when it was truncated, when
    *not_read* members could not be unpacked or when *pictures* of them were not read.
    With no text at all the last two notes are left out, so the archive counts as having
    no extractable text."""
    out = "\n\n".join(texts)
    for count, words in ((not_read, _ARCHIVE_NOT_READ_NOTE), (pictures, _ARCHIVE_PICTURES_NOTE)):
        if count and out:
            note = words.format(count)
            out = out[:_archive_budget() - len(note) - 2] + "\n\n" + note
    if truncated:
        cap = _archive_budget()
        if len(out) > cap:
            out = out[:cap]
        out = (out + "\n\n" + _ARCHIVE_TRUNCATED_NOTE) if out else _ARCHIVE_TRUNCATED_NOTE
    return out


def member_parts(member: str) -> tuple:
    """The folders and the file name of an archive member, whichever slash it is
    written with."""
    return PurePosixPath(member.replace("\\", "/")).parts or ("",)


def _in_skipped_dir(member: str) -> bool:
    """Whether an archive member lies in a folder archives are not read in."""
    return any(part in _SKIP_DIRS or part.startswith(".") for part in member_parts(member)[:-1])


def _member_left_out(member: str, archive_keys: Optional[ArchiveKeys]) -> bool:
    """Whether an archive member is not read: in a tool or dot folder, a dot
    file, or left out by *archive_keys*. A dot file named in
    ``archive_keys.taken`` is read."""
    keys = archive_keys or ArchiveKeys()
    if keys.only is not None:
        return member not in keys.only
    if member in keys.left or _in_skipped_dir(member):
        return True
    name = member_parts(member)[-1]
    return (name in _SKIP_DIRS or name.startswith(".")) and member not in keys.taken


def _read_as(data: bytes, filename: str) -> Optional[str]:
    """The suffix *data* is read as: *filename*'s own when that is a supported
    one, else the one its content looks like, None for binary data."""
    suffix = Path(filename).suffix.lower()
    if suffix in EXTRACTABLE_SUFFIXES or suffix in AUDIO_SUFFIXES:
        return suffix
    return sniff_format(data, filename)


def archive_key_members(data: bytes, filename: str, *, _depth: int = 0) -> Optional[frozenset]:
    """The members of the archive *data* that look like keys, passwords or
    certificates, by name, or None when *data* is not read as an archive. Members
    in folders archives are not read in are left out, and only the first
    ``MAX_ARCHIVE_MEMBERS`` of a tar are looked at, as when its text is read.
    Raises ``ExtractError`` when the archive cannot be opened."""
    import tarfile
    kind = _read_as(data, filename)
    if kind == ".zip":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = [m for m in zf.namelist() if not m.endswith("/")]
                return _own_members(names) | {m for m in names if _is_key_member(
                    m, lambda m=m: _read_member_capped(zf, m, filename, _KEY_HEAD_BYTES))}
        except Exception as e:
            raise ExtractError(f"Cannot parse {filename} as zip: {e}") from e
    if kind not in _TAR_LIKE_SUFFIXES:
        return None
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data))
    except (tarfile.ReadError, EOFError, zlib.error):
        # One compressed file, not a tar: it can be an archive itself.
        if _depth >= MAX_EXTRACT_DEPTH:
            return frozenset()
        return archive_key_members(_decompress_single_stream(data, filename),
                                   _strip_compression_suffix(filename),
                                   _depth=_depth + 1) or frozenset()
    try:
        with tf:
            files = [m for m in itertools.islice(tf, MAX_ARCHIVE_MEMBERS) if m.isfile()]
            return _own_members([m.name for m in files]) | {m.name for m in files if _is_key_member(
                m.name, lambda m=m: (tf.extractfile(m) or io.BytesIO()).read(_KEY_HEAD_BYTES))}
    except Exception as e:
        raise ExtractError(f"Cannot parse {filename} as tar archive: {e}") from e


def _own_members(names: list) -> frozenset:
    """The files of *names* that hold localm's own keys (``secret_entries_in``)."""
    from localm.models_folder import secret_entries_in
    return frozenset(m for m in secret_entries_in(names) if not _in_skipped_dir(m))


def _is_key_member(member: str, read_head: Callable[[], bytes]) -> bool:
    """``is_key_file`` for an archive member. *read_head* reads its first bytes."""
    name = member_parts(member)[-1]
    if _in_skipped_dir(member) or not is_secret_index_name(name):
        return False
    if not name.lower().endswith(".asc"):
        return True
    try:
        return not holds_no_key(name, _decode_text(read_head()))
    except Exception:
        return True


def _extract_zip(data: bytes, filename: str,
                 describe_image_fn: Optional[Callable[[bytes, str], Optional[str]]] = None,
                 *, archive_keys: Optional[ArchiveKeys] = None, _depth: int = 0) -> str:
    """Extract and merge text from a ZIP archive, BOUNDED in total output and
    member count so a many-member archive cannot amplify into a RAM DoS.
    Per-member read failures are logged, not folded into the indexed text; a member
    packed in a way localm does not unpack is logged at WARNING and counted in a note
    at the end of the text."""
    import io
    texts: list = []
    cut: list = []
    total = 0
    processed = 0
    inflated = 0
    not_read = 0
    pictures = 0
    truncated = False
    limit = MAX_ARCHIVE_MEMBER_BYTES
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or _member_left_out(member, archive_keys):
                    continue
                if total >= _archive_budget() or processed >= MAX_ARCHIVE_MEMBERS:
                    truncated = True
                    break
                processed += 1
                try:
                    # Clamped to what is left of the whole-archive inflation
                    # budget, so the final member cannot overshoot it.
                    member_data = _read_member_capped(
                        zf, member, filename, min(limit, MAX_ARCHIVE_INFLATED_BYTES - inflated) + 1)
                    # Charge and break BEFORE the per-member limit check below,
                    # which skips an oversized member that was already inflated.
                    inflated += len(member_data)
                    if inflated >= MAX_ARCHIVE_INFLATED_BYTES:
                        truncated = True
                        _archive_log().warning(
                            "rag: an archive exceeded the whole-archive "
                            "decompressed-size budget (%d MB); stopped early "
                            "and truncated the text",
                            MAX_ARCHIVE_INFLATED_BYTES // 1_000_000)
                        _archive_identity_debug(
                            "%s exceeded the whole-archive decompressed-size budget",
                            filename)
                        break
                    if len(member_data) > limit:
                        _archive_log().warning("rag: an archive member exceeded the "
                                               "decompressed-size limit; skipped")
                        _archive_identity_debug(
                            "archive member %s in %s exceeds the decompressed-size limit",
                            member, filename)
                        continue
                    inferred = sniff_format(member_data, member)
                    # Skip nested archives (zip / tar-family) to avoid loops.
                    if inferred and inferred != ".zip" and inferred not in _TAR_LIKE_SUFFIXES:
                        txt = extract_bytes(member_data, member, describe_image_fn,
                                            _depth=_depth + 1)
                        if txt.strip():
                            block = f"[file: {member}]\n{txt}"
                            texts.append(block)
                            total += len(block)
                            cut.extend(f"{member}, {c}" for c in getattr(txt, "cut_short", ()))
                except Cancelled:
                    raise
                except PictureNotRead:
                    pictures += 1
                except _MemberNotUnpacked as e:
                    not_read += 1
                    _archive_log().warning("rag: an archive member is packed in a way localm "
                                           "does not unpack; skipped")
                    _archive_identity_debug("%s", e)
                except Exception as e:
                    _archive_log().debug("rag: could not read archive member %s in %s: %s",
                                         member, filename, e)
    except Cancelled:
        raise
    except Exception as e:
        raise ExtractError(f"Cannot parse {filename} as zip: {e}") from e
    return _with_cut(_join_archive(texts, truncated, not_read, pictures), cut, pictures)


def _extract_tar_or_stream(data: bytes, filename: str,
                           describe_image_fn: Optional[Callable[[bytes, str], Optional[str]]] = None,
                           *, archive_keys: Optional[ArchiveKeys] = None,
                           _depth: int = 0) -> str:
    """Extract a tar-family payload. Handles plain and compressed TARBALLS
    (.tar/.tgz/.tbz/.txz/.tar.gz) via tarfile; when the payload is a SINGLE
    gzip/bzip2/xz-compressed file rather than a tar, decompresses that one
    stream and extracts its inner content.

    The single-stream branch RECURSES into extract_bytes on the decompressed
    bytes, so it passes ``_depth + 1`` - a nested .gz.gz.gz... is bounded by
    MAX_EXTRACT_DEPTH instead of recursing until RecursionError."""
    import tarfile
    import io
    import zlib
    try:
        tf = tarfile.open(fileobj=io.BytesIO(data))
    except (tarfile.ReadError, EOFError, zlib.error):
        # ReadError, EOFError and zlib.error all mean "unreadable as a tar" and
        # take the same fallback: _decompress_single_stream re-reads the bytes as
        # a single stream and raises a per-file ExtractError if that fails too.
        # Anything else propagates.
        inner = _decompress_single_stream(data, filename)
        return extract_bytes(inner, _strip_compression_suffix(filename),
                             describe_image_fn, archive_keys=archive_keys,
                             _depth=_depth + 1)
    try:
        return _extract_tar_members(tf, filename, describe_image_fn,
                                    archive_keys=archive_keys, _depth=_depth)
    finally:
        tf.close()


def _extract_tar_members(tf, filename: str, describe_image_fn, *,
                         archive_keys: Optional[ArchiveKeys] = None,
                         _depth: int = 0) -> str:
    texts: list = []
    cut: list = []
    total = 0
    inflated = 0
    pictures = 0
    truncated = False
    limit = MAX_ARCHIVE_MEMBER_BYTES
    # Collect at most MAX_ARCHIVE_MEMBERS headers by iterating the tar LAZILY, so
    # header parsing stops at the cap; only that bounded subset is sorted, for
    # deterministic order.
    members: list = []
    try:
        for member in tf:
            if len(members) >= MAX_ARCHIVE_MEMBERS:
                truncated = True
                break
            members.append(member)
    except Exception as e:
        raise ExtractError(f"Cannot parse {filename} as tar archive: {e}") from e
    members.sort(key=lambda m: m.name)
    try:
        for member in members:
            if not member.isfile():
                continue
            if _member_left_out(member.name, archive_keys):
                continue
            if total >= _archive_budget():
                truncated = True
                break
            try:
                f = tf.extractfile(member)
                if f is None:
                    continue
                # Same whole-archive inflation budget as _extract_zip, charged and
                # broken on BEFORE the per-member check below, which skips a
                # member that was already inflated.
                member_data = f.read(min(limit, MAX_ARCHIVE_INFLATED_BYTES - inflated) + 1)
                inflated += len(member_data)
                if inflated >= MAX_ARCHIVE_INFLATED_BYTES:
                    truncated = True
                    _archive_log().warning(
                        "rag: an archive exceeded the whole-archive "
                        "decompressed-size budget (%d MB); stopped early "
                        "and truncated the text",
                        MAX_ARCHIVE_INFLATED_BYTES // 1_000_000)
                    _archive_identity_debug(
                        "%s exceeded the whole-archive decompressed-size budget",
                        filename)
                    break
                if len(member_data) > limit:
                    _archive_log().warning("rag: an archive member exceeded the "
                                           "decompressed-size limit; skipped")
                    _archive_identity_debug(
                        "archive member %s in %s exceeds the decompressed-size limit",
                        member.name, filename)
                    continue
                inferred = sniff_format(member_data, member.name)
                if inferred and inferred != ".zip" and inferred not in _TAR_LIKE_SUFFIXES:
                    txt = extract_bytes(member_data, member.name, describe_image_fn,
                                        _depth=_depth + 1)
                    if txt.strip():
                        block = f"[file: {member.name}]\n{txt}"
                        texts.append(block)
                        total += len(block)
                        cut.extend(f"{member.name}, {c}"
                                   for c in getattr(txt, "cut_short", ()))
            except Cancelled:
                raise
            except PictureNotRead:
                pictures += 1
            except Exception as e:
                _archive_log().debug("rag: could not read archive member %s in %s: %s",
                                     member.name, filename, e)
    except Cancelled:
        raise
    except Exception as e:
        raise ExtractError(f"Cannot parse {filename} as tar archive: {e}") from e
    return _with_cut(_join_archive(texts, truncated, pictures=pictures), cut, pictures)


def _decompress_single_stream(data: bytes, filename: str) -> bytes:
    """Decompress a single gzip/bzip2/xz stream with a BOUNDED read (bomb guard)."""
    import io
    import gzip
    import bz2
    import lzma
    limit = MAX_ARCHIVE_MEMBER_BYTES
    if data.startswith(b"\x1f\x8b"):
        fh = gzip.GzipFile(fileobj=io.BytesIO(data))
    elif data.startswith(b"BZh"):
        fh = bz2.BZ2File(io.BytesIO(data))
    elif data.startswith(b"\xfd7zXZ\x00"):
        fh = lzma.LZMAFile(io.BytesIO(data))
    else:
        raise ExtractError(f"{filename}: not a tar and not a recognised compressed stream")
    try:
        with fh:
            raw = fh.read(limit + 1)
    except Exception as e:
        raise ExtractError(f"{filename}: could not decompress: {e}") from e
    if len(raw) > limit:
        raise ExtractError(f"{filename}: decompressed content exceeds "
                           f"{limit // 1_000_000} MB limit (possible bomb); refusing to extract.")
    return raw


def _strip_compression_suffix(filename: str) -> str:
    low = filename.lower()
    for ext in (".tgz", ".tbz", ".txz"):
        if low.endswith(ext):
            return filename[:-len(ext)] + ".tar"
    for ext in (".gz", ".bz2", ".xz"):
        if low.endswith(ext):
            return filename[:-len(ext)]
    return filename


class _MemberNotUnpacked(ExtractError):
    """A zip member is encrypted, packed with a method localm has no decompressor
    for, has LZMA parameters the decompressor does not take, or asks for an LZMA
    dictionary over :data:`_MAX_LZMA_DICT_BYTES`."""


def _zip_lzma_decompressor(header: bytes, member: str, filename: str):
    """The raw LZMA1 decompressor for a zip member's 9-byte LZMA header (version, the
    size of the properties, then lc/lp/pb and the dictionary size). Raises
    :class:`_MemberNotUnpacked` over the dictionary limit, since the decompressor
    allocates the whole dictionary when it starts, or on parameters it does not take,
    and ``zipfile.BadZipFile`` on a header of another shape."""
    import lzma
    import struct
    if len(header) != 9 or struct.unpack("<H", header[2:4])[0] != 5:
        raise zipfile.BadZipFile(f"bad LZMA header in {member}")
    dict_size = struct.unpack("<I", header[5:9])[0]
    if dict_size > _MAX_LZMA_DICT_BYTES:
        raise _MemberNotUnpacked(f"{filename}: embedded '{member}' asks for a {dict_size >> 20} "
                                 "MiB LZMA dictionary; refusing to extract.")
    rest, lc = divmod(header[4], 9)
    pb, lp = divmod(rest, 5)
    try:
        return lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[{
            "id": lzma.FILTER_LZMA1, "dict_size": dict_size, "lc": lc, "lp": lp, "pb": pb}])
    except (lzma.LZMAError, ValueError) as e:
        raise _MemberNotUnpacked(f"{filename}: embedded '{member}' has LZMA parameters localm "
                                 f"does not unpack: {e}") from None


def _read_member_capped(zf: zipfile.ZipFile, member: str, filename: str, max_bytes: int) -> bytes:
    """At most *max_bytes* decompressed bytes of *member*, whatever its header declares.

    Stored and deflated members are read through :mod:`zipfile`, whose output stops at
    the size a read asks for. It has no such stop for bzip2 and LZMA, so those are fed
    to a decompressor in small pieces with ``max_length``. Raises
    :class:`_MemberNotUnpacked`, and ``zipfile.BadZipFile`` when a member read to its
    end does not match its CRC."""
    import zlib
    info = zf.getinfo(member)
    packed = info.compress_type in (zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA)
    if info.flag_bits & 0x1 or not (packed or info.compress_type in (zipfile.ZIP_STORED,
                                                                     zipfile.ZIP_DEFLATED)):
        raise _MemberNotUnpacked(f"{filename}: embedded '{member}' is encrypted or packed with "
                                 "a method localm does not unpack; refusing to extract.")
    if not packed:
        with zf.open(member) as fh:
            return fh.read(max_bytes)
    fp = zf.fp
    if fp is None:
        raise zipfile.BadZipFile("the archive is closed")
    fp.seek(info.header_offset)
    local = fp.read(30)
    if len(local) != 30 or local[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"bad local header for {member}")
    fp.seek(int.from_bytes(local[26:28], "little") + int.from_bytes(local[28:30], "little"), 1)
    left = info.compress_size
    if info.compress_type == zipfile.ZIP_LZMA:
        header = fp.read(9)
        left -= len(header)
        decomp = _zip_lzma_decompressor(header, member, filename)
    else:
        import bz2
        decomp = bz2.BZ2Decompressor()
    out, crc, size = io.BytesIO(), 0, 0
    while size < max_bytes and not decomp.eof:
        piece = b""
        if decomp.needs_input:
            piece = fp.read(min(64 * 1024, max(left, 0)))
            left -= len(piece)
            if not piece:
                break
        chunk = decomp.decompress(piece, max_length=max_bytes - size)
        out.write(chunk)
        size += len(chunk)
        crc = zlib.crc32(chunk, crc)
    if size < max_bytes and crc != info.CRC:
        raise zipfile.BadZipFile(f"bad CRC-32 for {member}")
    return out.getvalue()


def _read_zip_member(zf: zipfile.ZipFile, member: str, filename: str) -> str:
    """Read one zip member as UTF-8 text with a HARD cap on the DECOMPRESSED
    size (zip-bomb guard). The compressed upload is capped upstream, but a
    zip's deflate ratio is ~1000x, so a 1 MB upload can decompress to
    gigabytes; a bounded STREAM read - not trusting the header's self-reported
    ZipInfo.file_size, which an attacker controls - is what prevents the
    amplification from exhausting RAM."""
    limit = MAX_ARCHIVE_MEMBER_BYTES
    raw = _read_member_capped(zf, member, filename, limit + 1)
    if len(raw) > limit:
        raise ExtractError(
            f"{filename}: embedded '{member}' exceeds the "
            f"{limit // 1_000_000} MB decompressed-size limit "
            "(possible zip bomb); refusing to extract.")
    return raw.decode("utf-8", errors="replace")


def _extract_docx(data: bytes, filename: str) -> str:
    """.docx is a zip; the body lives in word/document.xml. Paragraph tags
    (<w:p>) become newlines, text runs (<w:t>) are concatenated - no
    python-docx needed."""
    import io
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            xml = _read_zip_member(zf, "word/document.xml", filename)
    except ExtractError:
        raise
    except Exception as e:
        raise ExtractError(f"Cannot parse {filename} as .docx: {e}") from e
    # Tabs and explicit breaks inside runs. The attribute span excludes both < and
    # >, so a match stops at the next tag instead of scanning past it.
    xml = re.sub(r"<w:(?:tab|br|cr)\b[^<>]*/?>", "\t", xml)
    # Split on the paragraph END tag with str.split; the inner <w:t> match is then
    # bounded to a single paragraph chunk.
    paragraphs = []
    for para in xml.split("</w:p>"):
        # Run extraction. The content group excludes <, and the attribute span
        # excludes both < and >, so each match stops at the next tag.
        runs = re.findall(r"<w:t\b[^<>]*>([^<]*)</w:t>", para)
        if runs:
            paragraphs.append(_unescape_xml("".join(runs)))
    return "\n\n".join(paragraphs)


def _unescape_xml(s: str) -> str:
    import html
    return html.unescape(s)


def _extract_ipynb(data: bytes, filename: str) -> str:
    try:
        nb = json.loads(data.decode("utf-8", errors="replace"))
    except (json.JSONDecodeError, ValueError, RecursionError) as e:
        # RecursionError from deeply-nested JSON is folded into ExtractError too:
        # it is a RuntimeError, not a JSONDecodeError.
        raise ExtractError(f"Cannot parse {filename} as a notebook: {type(e).__name__}") from e
    # A notebook is a JSON object with a "cells" list. Validate the shape and
    # coerce, so a malformed file raises ExtractError rather than TypeError.
    if not isinstance(nb, dict):
        raise ExtractError(f"{filename} is not a valid notebook (expected a JSON object)")
    cells = nb.get("cells", [])
    if not isinstance(cells, list):
        raise ExtractError(f"{filename} is not a valid notebook ('cells' is not a list)")
    parts = []
    for i, cell in enumerate(cells):
        if not isinstance(cell, dict):
            continue                      # skip a malformed cell, do not crash
        source = cell.get("source", "")
        # "source" is normally a list of line strings; a bare string or other JSON
        # is coerced.
        if isinstance(source, list):
            src = "".join(str(s) for s in source)
        else:
            src = str(source)
        if src.strip():
            parts.append(f"[cell {i} - {cell.get('cell_type', '?')}]\n{src}")
    return "\n\n".join(parts)


def _join_pdf(pages: list, note: Optional[str]) -> str:
    """Same budget-reserving shape as _join_archive: the joined text is
    trimmed to leave room for *note* so the note survives the outer
    text[:MAX_TEXT_CHARS] cut. *note* is None when extraction was not
    truncated."""
    out = "\n\n".join(pages)
    if note:
        cap = max(0, MAX_TEXT_CHARS - len(note) - 4)
        if len(out) > cap:
            out = out[:cap]
        out = (out + "\n\n" + note) if out else note
    return out


def _page_image(page) -> Optional[tuple[bytes, str]]:
    """``(bytes, mime type)`` of the largest image drawn on PDF *page*: JPEG
    bytes as stored, any other format converted to PNG. None when the page
    has no image. Raises ``ValueError`` when that image cannot be decoded."""
    import io
    best = None
    for img in page.images:
        pic = img.image
        area = pic.width * pic.height if pic is not None else 0
        if best is None or area > best[0]:
            best = (area, img, pic)
    if best is None:
        return None
    _, img, pic = best
    if img.name.lower().endswith((".jpg", ".jpeg")):
        return img.data, "image/jpeg"
    if pic is None:
        raise ValueError(f"the page image {img.name} could not be decoded")
    buf = io.BytesIO()
    pic.save(buf, "PNG")
    return buf.getvalue(), "image/png"


def _extract_pdf(data: bytes, filename: str,
                 describe_image_fn: Optional[Callable[[bytes, str], Optional[str]]] = None,
                 on_progress: Optional[Callable[[str], None]] = None) -> str:
    """Text of PDF *data*, page by page. A page with no text layer and an image
    is read through *describe_image_fn* when given (up to
    ``MAX_PDF_DESCRIBED_PAGES`` pages; time spent describing does not count
    against ``MAX_PDF_EXTRACT_SECONDS``), else it is left out and named in a
    note. After the first failed description no further page is described and
    the note names the failure. Raises ``NoTextToIndex`` with
    ``SCANNED_PDF_REASON`` when no page has text, no description was tried or
    every one came back empty, and at least one page is an image; raises
    ``ExtractError`` when the PDF cannot be read or no page has text and a
    description failed.

    *on_progress* is called with "<filename>: describing page N of M" before
    each page is described; an exception it raises ends the extraction. A
    page whose description was cut short carries ``DESCRIPTION_CUT_NOTE`` and
    is named in the returned ``ExtractedText.cut_short``."""
    import io
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ExtractError(
            "PDF support needs the pypdf package. Install it with: "
            "pip install \"localm[rag]\"  (or: pip install pypdf)") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        total_chars = 0
        deadline = _monotonic() + MAX_PDF_EXTRACT_SECONDS
        note = None
        unread_scans: list[int] = []
        described = 0
        describe_error: Optional[str] = None
        cut: list[str] = []
        # enumerate() calls len(reader.pages) once, up front, which walks
        # pypdf's whole page tree (capped by its own page_tree_maximum_entries,
        # raising past it - caught below). deadline is taken before this call
        # so that walk counts against it rather than adding to it. See
        # test_a_pathological_page_tree_is_caught_not_crashed.
        n_pages = len(reader.pages)
        for i, page in enumerate(reader.pages):
            if i >= MAX_PDF_PAGES:
                note = f"[pdf truncated: page cap of {MAX_PDF_PAGES} pages reached]"
                break
            if _monotonic() >= deadline:
                note = (f"[pdf truncated: time limit of "
                        f"{MAX_PDF_EXTRACT_SECONDS:.0f}s reached after {i} pages]")
                break
            if total_chars >= _archive_budget():
                note = "[pdf truncated: content budget reached]"
                break
            txt = (page.extract_text() or "").strip()
            if not txt:
                try:
                    picture = _page_image(page)
                except Exception as e:
                    _archive_log().debug("rag: could not read the image on a PDF page: %s", e)
                    unread_scans.append(i + 1)
                    continue
                if picture is None:
                    continue
                if (describe_image_fn is None or describe_error is not None
                        or described >= MAX_PDF_DESCRIBED_PAGES):
                    unread_scans.append(i + 1)
                    continue
                if on_progress is not None:
                    on_progress(f"{filename}: describing page {i + 1} of {n_pages}")
                started = _monotonic()
                partial = False
                try:
                    raw = describe_image_fn(*picture) or ""
                    partial = isinstance(raw, PartialDescription)
                    txt = raw.strip()
                except Cancelled:
                    raise
                except Exception as e:
                    describe_error = str(e) or type(e).__name__
                    txt = ""
                deadline += _monotonic() - started
                described += 1
                if not txt:
                    unread_scans.append(i + 1)
                    continue
                if partial:
                    txt = f"{txt}\n{DESCRIPTION_CUT_NOTE}"
                    cut.append(f"page {i + 1}")
            entry = f"[page {i + 1}]\n{txt}"
            pages.append(entry)
            total_chars += len(entry) + 2   # + the "\n\n" join separator
        if describe_error is not None and not pages:
            raise _PageDescribeError(f"{filename} is a scanned PDF and reading its pages "
                                     f"with a vision model failed: {describe_error}")
        if unread_scans and not pages:
            raise NoTextToIndex(f"{filename} is a scanned PDF with no text layer; "
                                "it can be read with a vision model loaded.",
                                SCANNED_PDF_REASON)
        if note:
            _archive_log().warning("rag: PDF extraction stopped early (%s)", note)
            _archive_identity_debug("%s PDF extraction stopped early (%s)", filename, note)
        if unread_scans:
            scans = (f"[pdf: {len(unread_scans)} scanned page(s) without a text layer "
                     f"were not read: {_page_list(unread_scans)}"
                     + (f"; reading them failed: {describe_error}" if describe_error else "")
                     + "]")
            _archive_log().warning("rag: PDF has scanned pages that were not read (%s)", scans)
            _archive_identity_debug("%s has scanned pages that were not read (%s)", filename, scans)
            note = scans if note is None else f"{note}\n{scans}"
        return _with_cut(_join_pdf(pages, note), cut)
    except (NoTextToIndex, _PageDescribeError, Cancelled):
        raise
    except Exception as e:
        raise ExtractError(f"Cannot extract text from {filename}: {e}") from e


class _PageDescribeError(ExtractError):
    """A scanned PDF page whose image description failed."""


def _page_list(numbers: list[int], limit: int = 20) -> str:
    """*numbers* as "1, 2, 3", the first *limit* of them, with "and N more"."""
    shown = ", ".join(str(n) for n in numbers[:limit])
    rest = len(numbers) - limit
    return f"{shown} and {rest} more" if rest > 0 else shown
