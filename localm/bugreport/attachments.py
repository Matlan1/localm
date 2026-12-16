# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files a person attaches to a bug report: a picture, or a text, JSON, YAML, log,
Markdown or CSV file. Every file is sanitised before it can be shown or sent: a
picture is decoded and rebuilt from its pixels (no metadata survives), text is
scrubbed of personal paths, addresses and secret-named values. A file that cannot be
sanitised is refused with the reason and is never passed on as it is.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
import re
import secrets
import sys
import threading
import time
import unicodedata
import warnings
from pathlib import Path
from typing import Callable, Optional, Sequence

#: Files on one report.
MAX_FILES = 5
#: A text, JSON, YAML, log, Markdown or CSV file as it is read.
MAX_TEXT_BYTES = 1_048_576
#: A picture as it is read.
MAX_IMAGE_BYTES = 5_242_880
#: A picture after it is rebuilt.
MAX_IMAGE_OUT_BYTES = 4_194_304
#: All files of one report after sanitising.
MAX_TOTAL_BYTES = 8_388_608
#: The longest side of a picture; a larger one is scaled down.
MAX_EDGE_PX = 4096
#: Width times height of a picture that is decoded at all.
MAX_PIXELS = 50_000_000
#: Characters of file text one report carries inside its own text, all files together.
INLINE_BUDGET_CHARS = 24_000
#: Characters of a report the bug-report server keeps; the rest is cut.
REPORT_MAX_CHARS = 60_000
#: Seconds a file stays staged without being saved into a report.
STAGE_TTL_S = 1800.0

#: The text a replaced value is changed to.
REDACTED = "<redacted>"

_TEXT_EXTS = frozenset({".json", ".txt", ".log", ".md", ".yaml", ".yml", ".csv"})

_BINARY_MAGIC = (
    (b"PK\x03\x04", "an archive"), (b"PK\x05\x06", "an archive"), (b"\x1f\x8b", "an archive"),
    (b"Rar!", "an archive"), (b"7z\xbc\xaf", "an archive"), (b"%PDF", "a PDF"),
    (b"MZ", "a program"), (b"\x7fELF", "a program"), (b"\xca\xfe\xba\xbe", "a program"),
    (b"SQLite format 3", "a database"),
)

_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)})


class AttachmentRefused(ValueError):
    """A file that cannot be attached. ``reason`` is the sentence shown to the person."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclasses.dataclass(frozen=True)
class Attachment:
    """One sanitised file. ``data`` is exactly what is shown and sent, ``sha256`` its
    digest, ``redactions`` how many values were replaced, ``note`` a short sentence
    about what was done to it."""

    name: str
    kind: str
    mime: str
    data: bytes
    sha256: str
    redactions: int
    note: str


def safe_name(name: str) -> str:
    """*name* reduced to a base name of 1 to 64 letters, digits, ``.``, ``_`` and
    ``-`` that never starts with a dot and is never a reserved device name."""
    base = re.split(r"[\\/]", str(name or ""))[-1]
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._-")
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    if stem.upper() in _RESERVED_NAMES:
        stem = "file_" + stem
    ext = ext[:10]
    stem = stem[: 64 - (len(ext) + 1 if ext else 0)] or "attachment"
    return f"{stem}.{ext}" if ext else stem


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------- secret-named keys -------------------------------

_SECRET_WORDS = frozenset({
    "password", "passwd", "pwd", "pass", "passphrase", "secret", "secrets", "token", "tokens",
    "apikey", "credential", "credentials", "auth", "authorization", "cookie", "cookies",
    "bearer", "signature", "sig", "jwt", "sessionid", "pin"})
#: Names that are secret only as the name of a URL query parameter.
_QUERY_ONLY_WORDS = frozenset({"code"})
_SECRET_PAIRS = frozenset({("api", "key"), ("private", "key"), ("access", "key"),
                           ("session", "id"), ("client", "id")})
_BENIGN_KEY_PREFIXES = frozenset({"primary", "foreign", "sort", "partition", "cache", "hot",
                                  "json", "dict", "map", "lookup", "row", "unique", "index",
                                  "object", "state"})
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----.*?"
    r"(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\Z)", re.DOTALL)
_TOKEN_SHAPES = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{40,}"
    r"|\b(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA)[A-Z0-9]{16}\b"
    r"|\bxox[abeprs]-[A-Za-z0-9-]{10,}"
    r"|\bAIza[0-9A-Za-z_-]{35}"
    r"|\b[sr]k_(?:live|test)_[0-9A-Za-z]{16,}"
    r"|\bhf_[A-Za-z0-9]{30,}"
    r"|\bnpm_[A-Za-z0-9]{36}\b"
    r"|\bglpat-[A-Za-z0-9_-]{20,}"
    r"|\bdop_v1_[a-f0-9]{64}\b"
    r"|https://hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9/_-]{20,}"
    r"|https://(?:ptb\.|canary\.)?discord(?:app)?\.com/api/(?:v\d+/)?webhooks/[0-9]{10,}/[A-Za-z0-9_-]{20,}")
_SECRET_FLAG = re.compile(
    r"(?<![\w-])(?P<flag>--?[A-Za-z][A-Za-z0-9_-]{0,40})(?P<sep>[ \t]+|=)(?!<redacted>)"
    r"(?P<value>\"[^\"\n]{0,300}\"|'[^'\n]{0,300}'|[^\s\"']+)")
_QUOTED_FLAG_PAIR = re.compile(
    r"(?P<lq>[\"'])(?P<flag>--?[A-Za-z][A-Za-z0-9_-]{0,40})(?P=lq)[ \t]*,[ \t]*"
    r"(?P<q>[\"'])(?P<value>[^\"'\n]{0,300})(?P=q)")
_CURL_USER = re.compile(
    r"(?<![\w-])(?P<flag>-u|--user|--proxy-user)(?P<sep>[ \t]+|=)"
    r"(?P<user>[^\s:\"']{1,64}):(?P<password>[^\s\"']+)")
_QUERY_PARAM = re.compile(
    r"(?P<lead>[?&;])(?P<name>[A-Za-z0-9_.\-]{1,40})=(?P<value>[^&\s#\"'<>]+)")
_WSL_HOME = re.compile(
    r"(?P<lead>(?:\\{2,4}|//)wsl(?:\.localhost|\$)(?P<sep>\\{1,2}|/)[^\\/\s\"']{1,64}(?P=sep)home(?P=sep))"
    r"(?P<user>[^\\/\s\"'<>]+)")
_PERCENT_SPLIT = re.compile(r"([\s\"'<>]+)")
_PERCENT_ESCAPE = re.compile(r"%[0-9A-Fa-f]{2}")
_FLAG_ONLY = re.compile(r"--?[A-Za-z][A-Za-z0-9_-]{0,40}")
_NAME_KEYS = frozenset({"name", "key", "variable", "var", "env", "field", "property", "setting",
                        "param", "parameter", "id", "label"})
_VALUE_KEYS = frozenset({"value", "val", "default", "data"})
_NAME_LIKE = re.compile(r"[A-Za-z0-9_.\-/ ]{1,80}")
_FLAG_IN_KEY = re.compile(r"(?:^|\s)--?[A-Za-z]")
_FLAG_VALUES = frozenset({"true", "false", "none", "null", "nil", "yes", "no", "on", "off",
                          "enabled", "disabled", "0", "1", ""})
#: Words that, beside ``token``, make a name a count or a rate (``token count``, ``token
#: limit``), not a credential.
_COUNT_WORDS = frozenset({
    "count", "counts", "limit", "limits", "max", "min", "per", "usage", "used", "total",
    "remaining", "budget", "left", "length", "len", "num", "number", "size", "rate", "sec",
    "second", "seconds", "ms", "avg", "mean", "cached", "prompt", "completion", "input", "output",
    "eval", "generated", "batch", "context", "ctx"})
_FIGURE = re.compile(r"[+-]?\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?%?|true|false|none|null|nil",
                     re.IGNORECASE)
_CLIENTS = (r"(?:mysql|mysqldump|mysqladmin|mysqlimport|mysqlcheck|mysqlpump|mariadb|mariadb-dump"
            r"|mariadb-admin|7z|7za|7zr|rar|unrar)")
_PATH_PREFIX = r"(?:[A-Za-z]:)?(?:[\w.~-]*[\\/])*"
_QUOTED_OR_WORD = r"(?:\"[^\"\n]{0,200}\"|'[^'\n]{0,200}'|[^\s\"'-][^\s\"']{0,200})"
_CLIENT_PASSWORD = re.compile(
    r"(?P<cmd>(?<![\w.~\\/-])" + _PATH_PREFIX + _CLIENTS + r"(?:\.exe)?(?![\w.-]))"
    r"(?P<mid>(?:[ \t]+(?:\"[^\"\n]{0,200}\"|'[^'\n]{0,200}'|[^\s\"']{1,200})){0,12}?[ \t]+)"
    r"-p(?P<pw>" + _QUOTED_OR_WORD + r")", re.IGNORECASE)
_ARGV_PASSWORD = re.compile(
    r"(?P<head>[\"'](?:[^\"'\n]*[\\/])?" + _CLIENTS + r"(?:\.exe)?[\"']"
    r"(?:[ \t]*,[ \t]*[\"'][^\"'\n]{0,200}[\"']){0,12}?[ \t]*,[ \t]*[\"']-p)"
    r"(?P<pw>[^\"'\s-][^\"'\n]{0,200})(?=[\"'])", re.IGNORECASE)
_SPACED_PASSWORDS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"(?P<head>(?<![\w.~\\/-])" + _PATH_PREFIX + r"sshpass(?:\.exe)?(?:[ \t]+-[A-Za-z])*[ \t]+-p[ \t]+)"
    r"(?P<pw>" + _QUOTED_OR_WORD + r")",
    r"(?P<head>(?<![\w.~\\/-])" + _PATH_PREFIX + r"(?:zip|unzip)(?:\.exe)?(?:[ \t]+-[A-Za-z])*[ \t]+-P[ \t]+)"
    r"(?P<pw>" + _QUOTED_OR_WORD + r")",
    r"(?P<head>(?<![\w.~\\/-])" + _PATH_PREFIX + r"docker(?:\.exe)?[ \t]+login\b[^\n]{0,300}?[ \t]-p[ \t]+)"
    r"(?P<pw>" + _QUOTED_OR_WORD + r")",
    r"(?P<head>(?<![\w.~\\/-])" + _PATH_PREFIX + r"redis-cli(?:\.exe)?\b[^\n]{0,300}?[ \t]-a[ \t]+)"
    r"(?P<pw>" + _QUOTED_OR_WORD + r")",
))
_SETX = re.compile(
    r"(?P<head>(?<![\w.-])setx(?:\.exe)?[ \t]+(?:/[A-Za-z][ \t]+)*(?P<name>[A-Za-z0-9_.-]+)[ \t]+)"
    r"(?P<pw>\"[^\"\n]{0,300}\"|'[^'\n]{0,300}'|[^\s\"']+)", re.IGNORECASE)
_SECURE_STRING = re.compile(
    r"(?P<head>ConvertTo-SecureString[ \t]+(?:-String[ \t]+)?)(?P<pw>\"[^\"\n]{0,300}\"|'[^'\n]{0,300}')",
    re.IGNORECASE)
_CLIENT_NAME = re.compile(
    r"(?<![\w.~\\/-])" + _PATH_PREFIX + _CLIENTS + r"(?:\.exe)?(?![\w.-])", re.IGNORECASE)
_FIELD_SPLIT = re.compile(r",[ \t]*(?=[A-Za-z_][\w.-]{0,40}(?:[ \t]+[\w.-]{1,20}){0,3}[ \t]*[:=])")
_FIELD_PAIR = re.compile(r"(?P<name>[A-Za-z_][\w.-]{0,40}(?:[ \t]+[\w.-]{1,20}){0,3})(?P<sep>[ \t]*[:=][ \t]*)(?P<value>.*)", re.DOTALL)
_MODEL_LIKE = re.compile(r"[a-z][a-z0-9]{0,15}(?:[-.][a-z0-9]{1,10}){1,3}", re.IGNORECASE)
_DESCRIPTOR_WORDS = frozenset({"type", "expires", "expiry", "ttl", "lifetime", "kind", "scheme"})
#: Suffixes of a name written as one word (``PGPASSWORD``, ``OPENAIAPIKEY``) that make it secret.
_JOINED_SUFFIXES = ("password", "passwd", "passphrase", "secret", "token", "apikey", "secretkey",
                    "accesskey", "privatekey", "authkey", "credential", "credentials")


def _key_words(key: str) -> list:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", key)
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def _is_secret_key(key: str) -> bool:
    """True when *key* names a secret: a secret word, a secret word pair, a name ending in
    ``key`` other than the database and cache kinds (a bare ``key`` too), ``pat`` as the last
    word, or a name written as one word that ends in a secret word (``PGPASSWORD``)."""
    words = _key_words(key)
    if any(w in _SECRET_WORDS for w in words):
        return True
    if words and words[-1] == "key" and (len(words) == 1 or words[-2] not in _BENIGN_KEY_PREFIXES):
        return True
    if len(words) > 1 and words[-1] == "pat":
        return True
    if any(w.endswith(_JOINED_SUFFIXES) for w in words):
        return True
    return any(pair in _SECRET_PAIRS for pair in zip(words, words[1:], strict=False))


def _is_count_name(key: str) -> bool:
    """True when *key* names a count or a rate of tokens (``max_tokens``, ``prompt_tokens``,
    ``token count``, ``tokens per second``), not a credential, and holds no other secret word."""
    words = _key_words(key)
    if any(w in _SECRET_WORDS and w not in ("token", "tokens") for w in words):
        return False
    if any(pair in _SECRET_PAIRS for pair in zip(words, words[1:], strict=False)):
        return False
    if "tokens" in words:
        return True
    return "token" in words and any(w in _COUNT_WORDS for w in words)


def _is_figure(value) -> bool:
    """True when *value* is a plain number or a true/false/none literal."""
    return bool(_FIGURE.fullmatch(str(value).strip().strip("\"',")))


def _is_descriptor_name(key: str) -> bool:
    """True when *key* describes a token (``token_type``, ``token_expires_in``), not holds one."""
    words = _key_words(key)
    if any(w in _SECRET_WORDS and w not in ("token", "tokens") for w in words):
        return False
    return "token" in words and any(w in _DESCRIPTOR_WORDS for w in words)


def _plain_model_value(value) -> bool:
    """True when *value* is a plain number or literal, or a short model-like name that has a
    digit and a separator (``gpt-4``, ``llama-3.1-8b``): no credential."""
    v = str(value).strip().strip("\"',")
    return _is_figure(v) or (len(v) <= 24 and bool(_MODEL_LIKE.fullmatch(v)) and any(c.isdigit() for c in v))


def _redacts(key: str, value) -> bool:
    """True when the value of *key* is to be replaced: *key* is secret-named, unless it names
    a count of tokens and the value is a plain number or literal, it describes a token and the
    value is a number or one plain word, or it is a bare ``key`` and the value is plainly no
    credential."""
    if not _is_secret_key(key):
        return False
    if _is_count_name(key) and _is_figure(value):
        return False
    if _is_descriptor_name(key) and (_is_figure(value) or re.fullmatch(r"[A-Za-z]{1,16}", str(value).strip().strip("\"',"))):
        return False
    return not (_key_words(key) == ["key"] and _plain_model_value(value))


def _redact_fields(key: str, value: str) -> tuple:
    """(value, replaced) for a line ``key: a, name: b, ...`` that holds several fields: each
    field is judged by its own name, the first by *key*."""
    parts = _FIELD_SPLIT.split(value)
    out = []
    count = 0
    for i, part in enumerate(parts):
        if i == 0:
            name, sep, val = key, "", part
        else:
            m = _FIELD_PAIR.fullmatch(part)
            if m is None:
                out.append(part)
                continue
            name, sep, val = m.group("name"), m.group("sep"), m.group("value")
        if _redacts(name, val) and _redactable_value(val):
            count += 1
            val = REDACTED
        out.append(val if i == 0 else f"{name}{sep}{val}")
    return ", ".join(out), count


def _flag_core(flag: str) -> str:
    """The name of a command-line flag: the camelCase of a ``--`` flag splits into words, a
    single-dash flag such as ``-pSECRET`` does not."""
    core = flag.lstrip("-")
    return core if flag.startswith("--") else core.lower()


def _redactable_value(value: str) -> bool:
    """True when *value* (a flag's or a sibling's value) is something to replace: not empty,
    not already replaced, not a flag literal and not another flag."""
    v = value.strip().strip("\"'")
    return (bool(v) and v != REDACTED and v != "\\" and v.lower() not in _FLAG_VALUES
            and not (len(v) > 1 and v[0] == "-"))


def _is_secret_flag(token: str) -> bool:
    """True when *token* is one command-line flag whose name is a secret name."""
    t = token.strip().strip("\"'")
    return bool(_FLAG_ONLY.fullmatch(t)) and _is_secret_key(_flag_core(t))


def _flag_sub(m) -> str:
    if _redacts(_flag_core(m.group("flag")), m.group("value")) and _redactable_value(m.group("value")):
        return m.group("flag") + m.group("sep") + REDACTED
    return m.group(0)


def _quoted_flag_sub(m) -> str:
    if _redacts(_flag_core(m.group("flag")), m.group("value")) and _redactable_value(m.group("value")):
        return m.string[m.start():m.start("value")] + REDACTED + m.string[m.end("value"):m.end()]
    return m.group(0)


def _query_sub(m) -> str:
    name = m.group("name")
    if ((_redacts(name, m.group("value")) or name.lower() in _QUERY_ONLY_WORDS)
            and _redactable_value(m.group("value"))):
        return f"{m.group('lead')}{name}={REDACTED}"
    return m.group(0)


def _scrub_encoded(text: str, clean: Callable[[str], str]) -> str:
    """*text* with every whitespace-free run that holds percent escapes replaced by *clean*
    of its decoded form when cleaning changes it, so ``C%3A%5CUsers%5Cname`` is cleaned like
    ``C:\\Users\\name``."""
    if "%" not in text:
        return text
    from urllib.parse import unquote
    parts = _PERCENT_SPLIT.split(text)
    for i in range(0, len(parts), 2):
        run = parts[i]
        if "%" in run and _PERCENT_ESCAPE.search(run):
            decoded = unquote(run)
            cleaned = clean(decoded)
            if cleaned != decoded:
                parts[i] = cleaned
    return "".join(parts)


def _wsl_home_sub(m) -> str:
    return m.group(0) if m.group("user").startswith("<") else m.group("lead") + REDACTED


def _scrub_string(text: str, scrub: Optional[Callable[[str], str]]) -> str:
    from localm.bugreport import scrub as _s
    text = _PRIVATE_KEY_BLOCK.sub(REDACTED, text)
    text = _TOKEN_SHAPES.sub(REDACTED, text)
    text = _CURL_USER.sub(
        lambda m: f"{m.group('flag')}{m.group('sep')}{m.group('user')}:{REDACTED}"
        if m.group("password") != REDACTED else m.group(0), text)
    text = _SECURE_STRING.sub(lambda m: m.group("head") + REDACTED, text)
    text = _SETX.sub(lambda m: m.group("head") + REDACTED
                     if _is_secret_key(m.group("name")) and _redactable_value(m.group("pw")) else m.group(0), text)
    text = _ARGV_PASSWORD.sub(
        lambda m: m.group("head") + REDACTED if not m.group("pw").startswith("<") else m.group(0), text)
    text = _CLIENT_PASSWORD.sub(
        lambda m: m.group(0)[:m.start("pw") - m.start()] + REDACTED
        if not m.group("pw").startswith("<") else m.group(0), text)
    for pattern in _SPACED_PASSWORDS:
        text = pattern.sub(
            lambda m: m.group("head") + REDACTED if not m.group("pw").startswith("<") else m.group(0), text)
    text = _QUOTED_FLAG_PAIR.sub(_quoted_flag_sub, text)
    text = _SECRET_FLAG.sub(_flag_sub, text)
    text = _QUERY_PARAM.sub(_query_sub, text)
    text = _WSL_HOME.sub(_wsl_home_sub, text)
    text = _scrub_encoded(text, lambda t: _WSL_HOME.sub(_wsl_home_sub, _s._scrub_secrets(t)))
    text = _s._scrub_secrets(text)
    return scrub(text) if scrub is not None else text


# ------------------------------- text files -------------------------------

_KV_LINE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<lead>(?:[-*][ \t]+)?)"
    r"(?P<key>[\"']?[A-Za-z0-9_.\-](?:[A-Za-z0-9_.\- ]{0,78}[A-Za-z0-9_.\-])?[\"']?)"
    r"(?P<sep>[ \t]*[:=][ \t]*)(?P<value>.*)$")


def _sibling_value_lines(lines: list) -> set:
    """Indexes of the lines whose key is a value key (``value``, ``default``, ...) inside a
    YAML mapping that also holds a name key (``name``, ``key``, ...) whose value is a secret
    name, in either order: the shape of a Kubernetes, Compose or Actions variable. One pass
    over the lines."""
    marked: set = set()
    open_maps: dict = {}
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" \t"))
        for col in [c for c in open_maps if c > indent]:
            del open_maps[col]
        m = _KV_LINE.match(line)
        if m is None:
            continue
        lead = m.group("lead")
        col = indent + len(lead)
        if lead or col not in open_maps:
            open_maps[col] = {"secret": False, "values": []}
        group = open_maps[col]
        key = m.group("key").strip("\"'").lower()
        value = m.group("value").strip().strip("\"'")
        if key in _NAME_KEYS and _NAME_LIKE.fullmatch(value) and _is_secret_key(value):
            group["secret"] = True
            marked.update(group["values"])
            group["values"] = []
        elif key in _VALUE_KEYS:
            if group["secret"]:
                marked.add(number)
            else:
                group["values"].append(number)
    return marked


_BLOCK_INDICATOR = re.compile(r"^[|>][+-]?[0-9]?[+-]?\s*(?:#.*)?$")
_FLOW_PAIR = re.compile(
    r"(?P<key>[\"']?[A-Za-z0-9_.\-]{1,80}[\"']?)(?P<sep>\s*:\s*)"
    r"(?P<value>\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^,}\]{\[\s][^,}\]]*)")


def _redact_flow_pairs(line: str) -> tuple:
    """(line, replaced) with the value of every secret-named ``key: value`` pair of a
    line that holds a ``{...}`` mapping replaced."""
    count = 0

    def sub(m):
        nonlocal count
        value = m.group("value").strip()
        if (_redacts(m.group("key").strip("\"'"), value.rstrip(",")) and value != REDACTED
                and value.rstrip(",").strip("\"'").lower() not in _FLAG_VALUES):
            count += 1
            return f"{m.group('key')}{m.group('sep')}{REDACTED}"
        return m.group(0)

    return _FLOW_PAIR.sub(sub, line), count


def _quote_is_open(value: str) -> Optional[str]:
    """The quote character that *value* opens and does not close on its line, else None."""
    if value[:1] not in ("'", '"'):
        return None
    quote = value[0]
    body = value[1:]
    i = 0
    while i < len(body):
        if quote == '"' and body[i] == "\\":
            i += 2
            continue
        if body[i] == quote:
            return None
        i += 1
    return quote


def _scrub_lines(text: str, scrub: Optional[Callable[[str], str]]) -> tuple[str, int]:
    """(text, replaced) for a YAML, log, config or plain text file: private key blocks are
    replaced; lines whose key is secret-named lose their value, including a block scalar
    (``|``, ``>``), a quoted value that runs over several lines, the lines nested under a
    key with no value and a ``-`` list at the key's own indent; secret-named pairs inside
    a ``{...}`` mapping lose their value; then every line is scrubbed of personal paths,
    addresses and URL credentials."""
    replaced = 0
    out = []
    block_indent: Optional[int] = None
    list_at_indent = False
    open_quote: Optional[str] = None
    text, keys = _PRIVATE_KEY_BLOCK.subn(REDACTED, text)
    replaced += keys
    all_lines = text.split("\n")
    marked = _sibling_value_lines(all_lines)
    value_follows_flag = False
    continued = False
    flag_ends_line = False
    client_continues = False
    for number, line in enumerate(all_lines):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" \t"))
        after_client = client_continues
        client_continues = stripped.endswith("\\") and (after_client or bool(_CLIENT_NAME.search(stripped)))
        if after_client and stripped:
            first, _, rest = stripped.partition(" ")
            if first[:2].lower() == "-p" and len(first) > 2 and first[2] not in "-<":
                out.append(line[:indent] + "-p" + REDACTED + (" " + rest if rest else ""))
                replaced += 1
                continue
        if continued:
            continued = stripped.endswith("\\")
            if stripped:
                out.append(" " * indent + REDACTED)
                replaced += 1
                continue
        if flag_ends_line and stripped:
            flag_ends_line = False
            first, _, rest = stripped.partition(" ")
            if _redactable_value(first):
                out.append(line[:indent] + REDACTED + (" " + rest if rest else ""))
                replaced += 1
                continue
        if stripped.endswith("\\"):
            last = stripped[:-1].rstrip().rpartition(" ")[2]
            flag_ends_line = _is_secret_flag(last)
        if open_quote is not None:
            out.append(" " * indent + REDACTED if stripped else line)
            if open_quote in line:
                open_quote = None
            continue
        if block_indent is not None:
            if stripped and (indent > block_indent
                             or (list_at_indent and indent == block_indent
                                 and stripped.startswith("- "))):
                out.append(" " * indent + REDACTED)
                replaced += 1
                continue
            if not stripped:
                out.append(line)
                continue
            block_indent = None
            list_at_indent = False
        if stripped and value_follows_flag:
            value_follows_flag = False
            if stripped.startswith("- ") and _redactable_value(stripped[2:]):
                out.append(line[:indent] + "- " + REDACTED)
                replaced += 1
                continue
        if stripped.startswith("- ") and _is_secret_flag(stripped[2:]):
            value_follows_flag = True
        m = _KV_LINE.match(line)
        if (m and number not in marked and _is_count_name(m.group("key"))
                and _FIELD_SPLIT.search(m.group("value"))):
            fields, count = _redact_fields(m.group("key"), m.group("value").strip())
            out.append(f"{m.group('indent')}{m.group('lead')}{m.group('key')}{m.group('sep')}{fields}")
            replaced += count
            continue
        if (m and (_redacts(m.group("key"), m.group("value").strip()) or number in marked)
                and not _FLAG_IN_KEY.search(m.group("key"))):
            value = m.group("value").strip()
            if _BLOCK_INDICATOR.match(value):
                block_indent, list_at_indent = indent, False
                out.append(line)
                continue
            if value.rstrip(",").strip("\"'").lower() in _FLAG_VALUES or value == REDACTED:
                if not value:
                    block_indent, list_at_indent = indent, True
                out.append(line)
                continue
            open_quote = _quote_is_open(value)
            continued = value.endswith("\\")
            out.append(f"{m.group('indent')}{m.group('lead')}{m.group('key')}"
                       f"{m.group('sep')}{REDACTED}")
            replaced += 1
            continue
        if "{" in line:
            line, count = _redact_flow_pairs(line)
            replaced += count
        out.append(line)
    text = "\n".join(out)
    scrubbed = _scrub_string(text, scrub)
    if scrubbed != text:
        replaced += sum(1 for a, b in zip(text.split("\n"), scrubbed.split("\n"), strict=False) if a != b) or 1
    return scrubbed, replaced


def _scrub_csv(text: str) -> Optional[tuple]:
    """(text, replaced) for a CSV file with the cells of every secret-named column, and the
    cell after a secret-named cell, replaced; None when the file cannot be read as CSV or
    holds nothing to replace."""
    import csv
    import io
    try:
        rows = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error:
        return None
    if not rows:
        return None
    secret_columns = {i for i, head in enumerate(rows[0]) if head.strip().lower() != "key"
                      and _is_secret_key(head)}
    replaced = 0
    for row in rows[1:]:
        for i, cell in enumerate(row):
            named = _is_secret_key(cell) and len(cell.strip()) <= 60 and " " not in cell.strip()
            if named and i + 1 < len(row) and row[i + 1].strip().lower() not in _FLAG_VALUES \
                    and row[i + 1] != REDACTED:
                row[i + 1] = REDACTED
                replaced += 1
        for i in secret_columns:
            if (i < len(row) and row[i].strip().lower() not in _FLAG_VALUES and row[i] != REDACTED
                    and _redacts(rows[0][i], row[i])):
                row[i] = REDACTED
                replaced += 1
    if not replaced:
        return None
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue(), replaced


# ------------------------------- JSON -------------------------------

def _scrub_json(value, scrub: Optional[Callable[[str], str]]) -> tuple:
    """(value, replaced): *value* with every string and key scrubbed and the value of
    every secret-named key replaced, walked without recursion. Raises
    AttachmentRefused when two keys of one object become the same key."""
    replaced = 0
    root = [value]
    stack: list = [(root, 0)]
    while stack:
        holder, index = stack.pop()
        node = holder[index]
        if isinstance(node, str):
            new = _scrub_string(node, scrub)
            if new != node:
                replaced += 1
            holder[index] = new
        elif isinstance(node, list):
            for i in range(len(node)):
                if (i and isinstance(node[i], str) and isinstance(node[i - 1], str)
                        and _is_secret_flag(node[i - 1]) and _redactable_value(node[i])):
                    node[i] = REDACTED
                    replaced += 1
                stack.append((node, i))
        elif isinstance(node, dict):
            fresh: dict = {}
            names = [v for k, v in node.items()
                     if isinstance(v, str) and str(k).lower() in _NAME_KEYS]
            names_a_secret = any(_NAME_LIKE.fullmatch(v) and _is_secret_key(v) for v in names)
            for key, child in node.items():
                new_key = _scrub_string(key, scrub)
                if new_key != key:
                    replaced += 1
                if new_key in fresh:
                    raise AttachmentRefused(
                        "two keys in this JSON file become the same key once personal "
                        "details are removed, so the file cannot be cleaned without losing data")
                if ((_redacts(key, child) or (names_a_secret and str(key).lower() in _VALUE_KEYS))
                        and child is not None and not isinstance(child, bool)):
                    fresh[new_key] = REDACTED
                    replaced += 1
                else:
                    fresh[new_key] = child
            node.clear()
            node.update(fresh)
            for key in node:
                stack.append((node, key))
    return root[0], replaced


def _reject_constant(name: str):
    raise ValueError(name)


def _sanitize_text(name: str, data: bytes, scrub) -> Attachment:
    if len(data) > MAX_TEXT_BYTES:
        raise AttachmentRefused(
            f"{name} is larger than {MAX_TEXT_BYTES // 1024} KB, the limit for a text file")
    ext = os.path.splitext(name)[1].lower()
    if ext not in _TEXT_EXTS:
        raise AttachmentRefused(
            f"{name} is not a type that can be attached: pictures (png, jpg, gif, webp) and "
            "json, txt, log, md, yaml, yml or csv files")
    for magic, what in _BINARY_MAGIC:
        if data.startswith(magic):
            raise AttachmentRefused(f"{name} looks like {what}, not a text file")
    utf16 = data.startswith((b"\xff\xfe", b"\xfe\xff"))
    try:
        text = data.decode("utf-16" if utf16 else "utf-8-sig")
    except UnicodeDecodeError:
        raise AttachmentRefused(f"{name} is not UTF-8 or UTF-16 text") from None
    if "\x00" in text:
        raise AttachmentRefused(f"{name} contains binary data, not text")
    replaced = 0
    cleaned: Optional[str] = None
    if ext == ".json" or text.lstrip()[:1] in ("{", "["):
        try:
            value = json.loads(text, parse_constant=_reject_constant)
        except RecursionError:
            raise AttachmentRefused(f"{name} is nested too deeply to be cleaned") from None
        except ValueError:
            value = None
        else:
            value, replaced = _scrub_json(value, scrub)
            try:
                cleaned = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                cleaned.encode("utf-8")
            except UnicodeEncodeError:
                cleaned = json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False)
            except (ValueError, RecursionError):
                raise AttachmentRefused(f"{name} could not be cleaned as JSON") from None
    if cleaned is None:
        csv_cells = 0
        if ext == ".csv":
            done = _scrub_csv(text)
            if done is not None:
                text, csv_cells = done
        cleaned, replaced = _scrub_lines(text, scrub)
        replaced += csv_cells
    out = cleaned.encode("utf-8")
    note = ("secret-named values, personal paths and addresses were replaced"
            if replaced else "nothing needed replacing")
    if utf16:
        note += "; read as UTF-16 and kept as UTF-8"
    return Attachment(safe_name(name), "text", "text/plain", out, _digest(out), replaced, note)


# ------------------------------- pictures -------------------------------

_IMAGE_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")


def _is_image(data: bytes) -> bool:
    return (data.startswith(_IMAGE_MAGIC) or (data[:4] == b"RIFF" and data[8:12] == b"WEBP"))


def _zero_hidden_colour(pic):
    """*pic* with the colour of every fully transparent pixel set to black, so the PNG
    does not carry what was hidden behind the transparency."""
    if pic.mode not in ("RGBA", "LA"):
        return pic
    from PIL import Image
    *colour, alpha = pic.split()
    clear = alpha.point(lambda v: 255 if v == 0 else 0)
    for band in colour:
        band.paste(0, mask=clear)
    return Image.merge(pic.mode, [*colour, alpha])


def _sanitize_image(name: str, data: bytes) -> Attachment:
    from PIL import Image, UnidentifiedImageError
    if len(data) > MAX_IMAGE_BYTES:
        raise AttachmentRefused(
            f"{name} is larger than {MAX_IMAGE_BYTES // 1048576} MB, the limit for a picture")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            src = Image.open(io.BytesIO(data))
            width, height = src.size
            fmt = src.format
            if width * height > MAX_PIXELS:
                raise AttachmentRefused(
                    f"{name} is {width} by {height} pixels, more than the "
                    f"{MAX_PIXELS // 1_000_000} million pixels a picture may have")
            if fmt not in ("PNG", "JPEG", "GIF", "WEBP", "MPO"):
                raise AttachmentRefused(f"{name} is not a picture type that can be attached")
            if fmt != "MPO" and getattr(src, "n_frames", 1) > 1:
                raise AttachmentRefused(f"{name} is an animated picture, which cannot be attached")
            src.seek(0)
            src.load()
    except AttachmentRefused:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise AttachmentRefused(
            f"{name} has too many pixels to be opened safely (more than "
            f"{MAX_PIXELS // 1_000_000} million)") from None
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError):
        raise AttachmentRefused(f"{name} is not a picture that can be read") from None
    try:
        return _rebuild_image(name, src, fmt)
    except AttachmentRefused:
        raise
    except (OSError, ValueError, SyntaxError, EOFError, MemoryError, TypeError, KeyError) as e:
        raise AttachmentRefused(f"{name} could not be cleaned as a picture: {type(e).__name__}") from e


def _rebuild_image(name: str, src, fmt) -> Attachment:
    from PIL import Image, ImageOps
    pic = ImageOps.exif_transpose(src)
    has_alpha = pic.mode in ("RGBA", "LA", "PA") or "transparency" in pic.info
    if "transparency" in pic.info and pic.mode in ("L", "RGB"):
        pic = pic.convert("RGBA")
    if pic.mode not in ("RGB", "RGBA", "L", "LA"):
        target = "RGBA" if has_alpha else "RGB"
        try:
            pic = pic.convert(target)
        except ValueError:
            pic = pic.convert("I").point(lambda v: v / 256).convert("L").convert(target)
    note = "picture details such as location and camera were removed"
    if max(pic.size) > MAX_EDGE_PX:
        pic = pic.copy()
        pic.thumbnail((MAX_EDGE_PX, MAX_EDGE_PX))
        note += f"; scaled down to {MAX_EDGE_PX} pixels on the longest side"
    pic = _zero_hidden_colour(pic)
    fresh = Image.frombytes(pic.mode, pic.size, pic.tobytes())
    as_jpeg = fmt in ("JPEG", "MPO") and fresh.mode in ("RGB", "L")
    buf = io.BytesIO()
    if as_jpeg:
        fresh.save(buf, "JPEG", quality=90)
        mime, ext = "image/jpeg", ".jpg"
    else:
        fresh.save(buf, "PNG")
        mime, ext = "image/png", ".png"
    out = buf.getvalue()
    if len(out) > MAX_IMAGE_OUT_BYTES:
        raise AttachmentRefused(f"{name} is too large once it is cleaned; use a smaller picture")
    base = safe_name(os.path.splitext(name)[0] or "picture")
    return Attachment(safe_name(base + ext), "image", mime, out, _digest(out), 0, note)


# ------------------------------- entry points -------------------------------

def sanitize(name: str, data: bytes, *,
             scrub: Optional[Callable[[str], str]] = None) -> Attachment:
    """The sanitised form of the file *name* holding *data*. The type is decided by
    the content: a picture is rebuilt from its pixels, anything else must be one of
    the text types. *scrub*, when given, is applied to every string of a text file
    after the built-in scrubbing, before the digest is taken. Raises
    AttachmentRefused with a sentence for the person when the file cannot be
    attached."""
    shown = safe_name(_scrub_string(os.path.basename(str(name or "").replace("\\", "/")), scrub))
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise AttachmentRefused(f"{shown} is empty")
    data = bytes(data)
    if _is_image(data):
        return _sanitize_image(shown, data)
    ext = os.path.splitext(shown)[1].lower()
    if ext == ".svg" or data.lstrip()[:4].lower() == b"<svg":
        raise AttachmentRefused(
            f"{shown} is an SVG picture, which can hold scripts and cannot be attached; "
            "take a screenshot of it instead")
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
        raise AttachmentRefused(f"{shown} is not a picture that can be read")
    return _sanitize_text(shown, data, scrub)


def check_batch(items: Sequence[Attachment]) -> None:
    """Raise AttachmentRefused when *items* are more than ``MAX_FILES`` files, more
    than ``MAX_TOTAL_BYTES`` together, or two files share a name."""
    if len(items) > MAX_FILES:
        raise AttachmentRefused(f"A report can carry at most {MAX_FILES} files")
    if sum(len(i.data) for i in items) > MAX_TOTAL_BYTES:
        raise AttachmentRefused(
            f"The files of one report may total at most {MAX_TOTAL_BYTES // 1048576} MB")
    names = [i.name for i in items]
    if len(set(names)) != len(names):
        raise AttachmentRefused("Two of the files have the same name")


# ------------------------------- what can be sent -------------------------------

def image_capability() -> tuple:
    """``(sendable, reason)``: whether the bug-report server can store the pictures of a
    report, asked of the server (``transport.attachments_supported``, cached for a
    minute). ``reason`` says why not when ``sendable`` is False."""
    from localm.bugreport import transport
    return transport.attachments_supported()


def text_chars(items: Sequence[Attachment]) -> int:
    """Characters of file text *items* put inside the report."""
    return sum(len(i.data.decode("utf-8")) for i in items if i.kind == "text")


def _over_budget_reason() -> str:
    return (f"The text files of one report may total {INLINE_BUDGET_CHARS // 1000} KB "
            "between them.")


def unsendable_reason(item: Attachment, staged: Sequence[Attachment] = (), *,
                      ask_server: bool = True) -> Optional[str]:
    """Why *item* cannot be sent in a report that also carries the *staged* files, or
    None when it can: a picture while pictures cannot be sent, or file text that
    passes ``INLINE_BUDGET_CHARS`` with the text of *staged*. A picture is checked by
    asking the bug-report server (a blocking request, so call this off the event loop);
    with *ask_server* False no request is made and only the local limits are checked."""
    if item.kind == "image":
        if not ask_server:
            return None
        sendable, reason = image_capability()
        return None if sendable else reason
    if text_chars([item, *staged]) > INLINE_BUDGET_CHARS:
        return _over_budget_reason()
    return None


def ensure_sendable(items: Sequence[Attachment]) -> None:
    """Raise AttachmentRefused when *items* cannot all be sent: a limit of
    ``check_batch``, a picture while pictures cannot be sent, or more file text than
    ``INLINE_BUDGET_CHARS`` in all."""
    check_batch(items)
    for item in items:
        if item.kind == "image":
            reason = unsendable_reason(item)
            if reason:
                raise AttachmentRefused(f"{item.name}: {reason}")
    if text_chars(items) > INLINE_BUDGET_CHARS:
        raise AttachmentRefused(_over_budget_reason())


# ------------------------------- staging -------------------------------

class Staging:
    """Sanitised files waiting to be saved into a report. They live in memory only,
    each for ``ttl`` seconds. The files of one group (one card's report) are at most
    ``MAX_FILES`` and ``MAX_TOTAL_BYTES`` together; groups do not share limits. Nothing is
    written anywhere. Thread-safe."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic,
                 ttl: float = STAGE_TTL_S) -> None:
        self._clock = clock
        self._ttl = ttl
        self._lock = threading.Lock()
        self._items: dict = {}

    def _purge(self) -> None:
        now = self._clock()
        for key in [k for k, (_, until, _g, _o) in self._items.items() if until <= now]:
            del self._items[key]

    def stage(self, item: Attachment, group: str = "", replaces: Optional[str] = None,
              owner: Optional[str] = None, allowed: Optional[Callable] = None) -> tuple:
        """``(id, item)``: *item* staged under a new 128-bit random id in *group* (the
        files of one report; each card has its own), with a numeral added to its name when
        a file of the group already has it, the name staying within 64 characters. With
        *replaces*, the id of a file staged in the same group, that file is dropped in the
        same step and does not count against the limits or the names; when the new file is
        refused the old one stays staged. Raises AttachmentRefused when it would pass a
        limit of the group or *replaces* is not staged in the group. *owner* is who stages the
        file (the caller's principal, None in open mode); the limits count the files of that
        owner in the group, and *replaces* must be a file *allowed* (a callable on a file's
        owner) accepts."""
        with self._lock:
            self._purge()
            if replaces is not None:
                old = self._items.get(replaces)
                if old is None or old[2] != group or (allowed is not None and not allowed(old[3])):
                    raise AttachmentRefused(
                        "The file you are replacing is no longer here; add it again.")
            held = [a for k, (a, _, g, o) in self._items.items()
                    if g == group and o == owner and k != replaces]
            names = {a.name for a in held}
            name, n = item.name, 1
            while name in names:
                n += 1
                stem, dot, ext = item.name.rpartition(".")
                tail = f"-{n}.{ext}" if dot else f"-{n}"
                name = (stem if dot else item.name)[: 64 - len(tail)] + tail
            item = dataclasses.replace(item, name=name)
            check_batch([*held, item])
            key = secrets.token_hex(16)
            if replaces is not None:
                del self._items[replaces]
            self._items[key] = (item, self._clock() + self._ttl, group, owner)
            return key, item

    def get(self, key: str, allowed: Optional[Callable] = None) -> Attachment:
        """The staged file *key*; raises AttachmentRefused when it is unknown, expired or
        its owner is not *allowed* (a callable on the owner)."""
        with self._lock:
            self._purge()
            entry = self._items.get(key) if isinstance(key, str) else None
            if entry is None or (allowed is not None and not allowed(entry[3])):
                raise AttachmentRefused("A file you attached is no longer here; add it again.")
            return entry[0]

    def items(self, group: Optional[str] = None, allowed: Optional[Callable] = None) -> list:
        """``(id, file)`` of every staged file, oldest first; only those of *group* when
        it is given, and only those whose owner *allowed* (a callable on the owner) accepts
        when it is given."""
        with self._lock:
            self._purge()
            return [(k, a) for k, (a, _, g, o) in self._items.items()
                    if (group is None or g == group) and (allowed is None or allowed(o))]

    def take(self, keys: Sequence[str], allowed: Optional[Callable] = None) -> list:
        """The staged files *keys* in order, left staged; AttachmentRefused when one is
        unknown, expired, not *allowed*, repeated, or the set passes a limit."""
        if len(set(keys)) != len(keys):
            raise AttachmentRefused("The same file is attached twice.")
        items = [self.get(k, allowed) for k in keys]
        check_batch(items)
        return items

    def drop(self, key: str, allowed: Optional[Callable] = None) -> None:
        """Forget the staged file *key*; nothing happens when it is not staged or its owner
        is not *allowed*."""
        with self._lock:
            entry = self._items.get(key)
            if entry is not None and (allowed is None or allowed(entry[3])):
                del self._items[key]

    def release(self, keys: Sequence[str]) -> None:
        """Forget the staged files *keys*, once their report is saved."""
        with self._lock:
            for key in keys:
                self._items.pop(key, None)

    def clear(self) -> None:
        """Forget every staged file."""
        with self._lock:
            self._items.clear()


#: The files staged in this process.
STAGED = Staging()


# ------------------------------- the report section -------------------------------

_LANG = {".json": "json", ".yaml": "yaml", ".yml": "yaml", ".md": "markdown", ".csv": "csv"}


def _fence(text: str) -> str:
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _picture_line(name: str, mime: str, size: int, digest: str) -> str:
    return f"- {name} ({mime}, {size} bytes, sha256 {digest}, picture uploaded when the report is sent)"


def picture_line(item: Attachment) -> str:
    """The line a report carries for the picture *item*."""
    return _picture_line(item.name, item.mime, len(item.data), item.sha256)


_PICTURE_LINE = re.compile(
    r"^- .+ \(image/(?:png|jpeg), \d+ bytes, sha256 [0-9a-f]{64}, "
    r"picture uploaded when the report is sent\)$")


def picture_lines(text: str) -> list:
    """The lines of *text* that list a picture to upload, in order."""
    return [line for line in text.splitlines() if _PICTURE_LINE.match(line)]


def report_section(items: Sequence[Attachment]) -> list:
    """The ``## Attachments`` lines of a report: one line per file (name, type, size,
    sha256; a picture's line ends ``picture uploaded when the report is sent``), then each text file under
    its own heading inside a code fence longer than any run of backticks in the text.
    Raises AttachmentRefused through ``ensure_sendable`` when the files cannot be sent."""
    ensure_sendable(items)
    lines = ["## Attachments"]
    for item in items:
        lines.append(picture_line(item) if item.kind == "image"
                     else f"- {item.name} ({item.mime}, {len(item.data)} bytes, sha256 {item.sha256})")
    for item in items:
        if item.kind == "image":
            continue
        text = item.data.decode("utf-8").rstrip("\n")
        fence = _fence(text)
        lang = _LANG.get(os.path.splitext(item.name)[1].lower(), "text")
        lines += ["", f"### {item.name}", f"{fence}{lang}", text, fence]
    return lines


# ------------------------------- pictures saved beside a report -------------------------------

_MANIFEST = "manifest.json"
_PICTURE_FILE = re.compile(r"^\d{2}-[A-Za-z0-9._-]{1,64}$")


def sidecar_dir(report_path) -> Path:
    """The folder that holds the pictures of the saved report *report_path*: the report's
    path with ``.attachments`` in place of ``.md``."""
    return report_path.with_suffix(".attachments")


def _restrict(path: Path, mode: int) -> None:
    """Give *path* the permissions *mode*, as the saved report has its own, on Linux and
    macOS. On Windows nothing is changed and the path keeps the rights of the folder it is in.
    A filesystem without per-file permissions (a FAT or network mount) keeps the folder's own;
    the failure is logged at debug level."""
    if sys.platform == "win32":
        return
    try:
        path.chmod(mode)
    except OSError as e:
        from localm.debuglog import logger
        logger.debug("permissions of %s not set: %s", path.name, e)


def save_sidecar(report_path, items: Sequence[Attachment]) -> None:
    """Write the pictures among *items* into ``sidecar_dir(report_path)``, one file each
    and a manifest last, the folder readable by its owner only (0700) and each file 0600
    like the report (on Linux and macOS; on Windows they keep the rights of the folder). Does nothing when there is no picture. Raises OSError when a file
    cannot be written; the folder is removed first in that case."""
    pictures = [i for i in items if i.kind == "image"]
    if not pictures:
        return
    folder = sidecar_dir(report_path)
    try:
        folder.mkdir(parents=True, exist_ok=False)
        _restrict(folder, 0o700)
        entries = []
        for n, item in enumerate(pictures, 1):
            file = f"{n:02d}-{item.name}"
            (folder / file).write_bytes(item.data)
            _restrict(folder / file, 0o600)
            entries.append({"name": item.name, "mime": item.mime, "sha256": item.sha256,
                            "bytes": len(item.data), "file": file})
        (folder / _MANIFEST).write_text(json.dumps(entries), encoding="utf-8")
        _restrict(folder / _MANIFEST, 0o600)
    except OSError:
        remove_sidecar(report_path)
        raise


def remove_sidecar(report_path) -> Optional[str]:
    """Delete the pictures saved beside *report_path*. Returns None when none remain,
    else the reason a file was left."""
    import shutil
    folder = sidecar_dir(report_path)
    if not folder.exists():
        return None
    try:
        shutil.rmtree(folder)
    except OSError as e:
        return f"the pictures could not be deleted: {e}"
    return None


def _unmatched_picture_lines(report_text: str, loaded: Sequence[Attachment]) -> list:
    """The picture lines of *report_text* that no picture of *loaded* belongs to."""
    have = {picture_line(p) for p in loaded}
    return [line for line in picture_lines(report_text) if line not in have]


def load_pictures(report_path, report_text: str, *, require_all: bool = False) -> list:
    """The pictures saved beside *report_path* whose line is still in *report_text*, as
    ``Attachment`` objects in the order they were saved. A picture whose line was removed
    from the report is not returned. With *require_all*, every picture line of the report
    must belong to a returned picture. Raises AttachmentRefused, naming the file, when the
    manifest cannot be read or a picture is missing, unreadable, or no longer has the
    digest it was saved with, and, with *require_all*, when the report lists a picture
    that is not saved with it."""
    out = _load_listed_pictures(report_path, report_text)
    if require_all:
        missing = _unmatched_picture_lines(report_text, out)
        if missing:
            raise AttachmentRefused(
                f"The report lists {len(missing)} picture(s) that are not saved with it, so it "
                "was not sent. Attach the pictures again, or remove their lines from the report.")
    return out


def _load_listed_pictures(report_path, report_text: str) -> list:
    folder = sidecar_dir(report_path)
    if not folder.is_dir():
        return []
    try:
        entries = json.loads((folder / _MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as e:
        raise AttachmentRefused(
            "The pictures saved with this report cannot be read. Attach them again.") from e
    if not isinstance(entries, list):
        raise AttachmentRefused("The pictures saved with this report cannot be read. Attach them again.")
    lines = set(report_text.splitlines())
    out = []
    for entry in entries:
        try:
            name, mime, digest, size, file = (entry["name"], entry["mime"], entry["sha256"],
                                              entry["bytes"], entry["file"])
        except (KeyError, TypeError):
            raise AttachmentRefused("The pictures saved with this report cannot be read. Attach them again.") from None
        ok = all(isinstance(v, str) for v in (name, mime, digest, file)) and isinstance(size, int)
        if not ok or not _PICTURE_FILE.match(file):
            raise AttachmentRefused("The pictures saved with this report cannot be read. Attach them again.")
        shown = Attachment(name=name, kind="image", mime=mime, data=b"", sha256=digest,
                           redactions=0, note="")
        expected = _picture_line(name, mime, size, digest)
        if expected not in lines:
            continue
        try:
            data = (folder / file).read_bytes()
        except OSError as e:
            raise AttachmentRefused(f"{name} is missing from this report's saved pictures. "
                                    "Attach it again.") from e
        if _digest(data) != digest or len(data) != size:
            raise AttachmentRefused(f"{name} changed after it was saved. Attach it again.")
        out.append(dataclasses.replace(shown, data=data))
    return out
