#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone bug reporter for when localm will not start.

This is the fallback the ``report-issue`` entry (and the setup scripts' failure
paths) use when the normal ``localm bug-report`` cannot run because the install is
broken or not there yet. It depends ONLY on the Python standard library and on
sitting inside a localm clone: it reads the bug-report proxy URL + token straight
out of ``localm/config.py`` (no duplicated secret, picks up any rotation), collects
a minimal, username-scrubbed diagnostic snapshot, asks for a one-line description,
PREVIEWS the exact text alongside the destination host, and only files it - as an
account-less GitHub issue via the proxy - after the user confirms. Only http/https
endpoints are accepted, so an overridden proxy is visible rather than silent. A
failed or declined send never reports success: it saves the report to a file and
points at the maintainer email. It honours localm's Network access setting: with
``net_mode`` off (``LOCALM_NET_MODE`` or the data dir's ``config.json``) nothing is
sent unless the user sends that one report anyway (asked at a terminal, default no,
or ``--send-anyway``), and when the setting cannot be read the user is asked before
anything is sent.

What it NEVER collects: environment variables (which can hold a key), config
secrets, or chat/transcript content. Only OS / arch / Python, a few version
markers, whether a venv exists, and a digest of the most recent log built by
localm/_log_digest.py (records that carry chat content are dropped) - all
username-scrubbed before it is shown or sent.

Run it directly:  python scripts/report_issue.py
Optional flags used by the setup wiring:
  --summary TEXT    one-line title (else you are prompted)
  --detail  TEXT    prefilled "what happened" (e.g. the failing setup step)
  --log     PATH    a specific log file to attach a digest of (else newest found)
  --yes             SEND immediately, skipping the confirm prompt (the preview
                    still prints to the console first, but does not gate the
                    send); for scripted/automated sends
  --send-anyway     SEND immediately, also while Network access is off (one
                    connection to the bug-report server for this report only;
                    the setting stays off)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Maintainer contact for bug reports; kept in sync by hand with localm/bugreport/_common.py.
MAINTAINER_EMAIL = "theilige@gmail.com"


# --------------------------------------------------------------------------- #
#  Network access (net_mode): read from the data dir with the stdlib only      #
# --------------------------------------------------------------------------- #

NET_MODES = ("off", "ask", "allow")

#: A copy of localm.config.NET_OFF_REMEDY. See test_the_reporters_copy_the_net_off_remedy.
NET_OFF_REMEDY = ("Turn it on in Settings > Server & network > Network access, "
                  "or run: localm config net_mode ask")

NET_OFF_REFUSAL = ("Network access is off (net_mode=off), so the report was not sent. "
                   f"{NET_OFF_REMEDY}.")

#: What sending anyway does, said wherever it is offered.
SEND_ANYWAY_EFFECT = ("Sending anyway makes one connection to the bug-report server to "
                      "send this report only. Network access stays off.")

#: Names the flag after a refusal made with no one to ask.
SEND_ANYWAY_OFFER = ("To send this one report anyway, run report-issue again with "
                     f"--send-anyway. {SEND_ANYWAY_EFFECT}")

#: The exit code of --send-saved when Network access is off and --send-anyway
#: was not given.
NET_OFF_EXIT = 3


def _load_home_cfg():
    """The clone's ``localm/_home_cfg.py`` loaded by file path (it imports only
    the standard library). Raises OSError when it is missing or fails to load."""
    import importlib.util
    path = REPO_ROOT / "localm" / "_home_cfg.py"
    try:
        spec = importlib.util.spec_from_file_location("_localm_report_issue_home_cfg", path)
        if spec is None or spec.loader is None:
            raise ImportError(path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:
        raise OSError(f"{path} could not be loaded ({e.__class__.__name__})") from e
    return mod


def localm_home() -> Path:
    """The data dir localm uses: LOCALM_HOME, else (in a clone) the first line of
    localm-home.cfg (a relative line taken relative to the clone), else the
    clone's ./home. Raises OSError when localm-home.cfg exists but its reader,
    ``localm/_home_cfg.py``, cannot be loaded."""
    env = os.environ.get("LOCALM_HOME", "").strip()
    if env:
        return Path(env).expanduser().absolute()
    marker = REPO_ROOT / "localm-home.cfg"
    if (REPO_ROOT / "pyproject.toml").is_file() and marker.is_file():
        reader = _load_home_cfg()
        try:
            line = reader.read_line(marker)
        except (OSError, ValueError, LookupError):
            line = ""
        if line:
            return reader.data_dir(line, REPO_ROOT)
    return REPO_ROOT / "home"


#: The deepest JSON nesting a settings file may have and still be read.
MAX_JSON_DEPTH = 512


def _nesting_depth(value) -> int:
    """How deeply *value* nests lists and objects (a scalar is 0)."""
    deepest = 0
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, (list, dict)):
            deepest = max(deepest, depth)
            stack.extend((v, depth + 1) for v in (item.values() if isinstance(item, dict) else item))
    return deepest


def read_home_config() -> tuple:
    """``(cfg, why)``: the data dir's config.json (or its ``.bak`` when config.json
    is absent) parsed the way localm reads it (strict UTF-8 JSON, with or without
    a BOM). *why* is empty when it was read; otherwise *cfg* is None and *why* says
    that neither file exists or that one could not be read."""
    try:
        main = localm_home() / "config.json"
        bak = main.with_name("config.json.bak")
        present = [p for p in (main, bak) if p.is_file()]
    except OSError as e:
        return None, f"the data directory could not be read ({e or e.__class__.__name__})"
    if not present:
        return None, f"{main} does not exist"
    path = present[0]
    try:
        with open(path, encoding="utf-8-sig") as f:
            cfg = json.load(f)
    except (ValueError, OSError, RecursionError) as e:
        return None, f"{path} could not be read ({e.__class__.__name__})"
    if _nesting_depth(cfg) > MAX_JSON_DEPTH:
        return None, f"{path} could not be read (nested too deeply)"
    return cfg, ""


def network_mode() -> tuple:
    """``(mode, why)``: *mode* is ``off``, ``ask`` or ``allow`` as localm reads it
    (``LOCALM_NET_MODE``, else ``net_mode`` in the data dir's config.json, or its
    ``.bak`` when config.json is absent; an unset or unknown value, or a file that
    is not a JSON object, means ``ask``). None when neither file exists, or when
    one is present and cannot be read the way localm reads it (strict UTF-8 JSON,
    with or without a BOM), where localm itself turns network access off; *why*
    says which."""
    env = os.environ.get("LOCALM_NET_MODE", "").strip().lower()
    if env in NET_MODES:
        return env, ""
    cfg, why = read_home_config()
    if why:
        return None, why
    mode = str(cfg.get("net_mode", "ask")).strip().lower() if isinstance(cfg, dict) else "ask"
    return (mode if mode in NET_MODES else "ask"), ""


# --------------------------------------------------------------------------- #
#  Proxy config: read the shipped constants from localm/config.py             #
# --------------------------------------------------------------------------- #

#: Schemes accepted for a bug-report endpoint.
ALLOWED_ENDPOINT_SCHEMES = ("http", "https")


def endpoint_is_allowed(url: str | None) -> bool:
    """True if *url* is a POST-able http(s) endpoint with a host.

    The URL's only producers are the process environment and localm's own source
    (read_proxy), so this makes the accepted scheme explicit rather than trusting
    whatever urlopen() would dispatch on.
    """
    if not url:
        return False
    try:
        parts = urllib.parse.urlsplit(url.strip())
    except ValueError:      # malformed authority, e.g. a bad IPv6 literal
        return False
    return parts.scheme.lower() in ALLOWED_ENDPOINT_SCHEMES and bool(parts.netloc)


def endpoint_host(url: str) -> str:
    """The 'host:port' of *url*, for showing the user where a report is going."""
    try:
        return urllib.parse.urlsplit(url.strip()).netloc or url
    except ValueError:
        return url


def read_proxy(config_path: Path | None = None) -> tuple:
    """(url, token) for the bug-report proxy. LOCALM_BUGREPORT_URL /
    LOCALM_BUGREPORT_TOKEN override per value (a custom proxy, or a test double);
    otherwise the shipped constants are read as TEXT from localm/config.py so the
    account-less GitHub-issue channel works with NO import of a possibly-broken
    localm/venv, and a ``bugreport_upload_url`` or ``bugreport_upload_token``
    string in the data dir's config.json replaces the shipped value (a blank one
    means none, as localm itself reads it). Returns (None, None) if nothing is
    configured or readable."""
    import os
    url_cfg = token_cfg = None
    if config_path is None:
        config_path = REPO_ROOT / "localm" / "config.py"
    try:
        text = config_path.read_text(encoding="utf-8")
    except OSError:
        text = ""
    if text:
        def _grab(key: str) -> str | None:
            m = re.search(
                r'["\']' + re.escape(key) + r'["\']\s*:\s*["\']([^"\']+)["\']', text)
            return m.group(1) if m else None
        url_cfg, token_cfg = _grab("bugreport_upload_url"), _grab("bugreport_upload_token")
    home_cfg, why = read_home_config()
    if not why and isinstance(home_cfg, dict):
        if isinstance(home_cfg.get("bugreport_upload_url"), str):
            url_cfg = home_cfg["bugreport_upload_url"].strip() or None
        if isinstance(home_cfg.get("bugreport_upload_token"), str):
            token_cfg = home_cfg["bugreport_upload_token"].strip() or None
    url = os.environ.get("LOCALM_BUGREPORT_URL") or url_cfg
    token = os.environ.get("LOCALM_BUGREPORT_TOKEN") or token_cfg
    if url:
        url = url.strip()
        if not endpoint_is_allowed(url):
            # Drop a disallowed endpoint and say so; nothing is sent.
            print(f"  Ignoring bug-report endpoint {scrub(str(url))!r}: only "
                  f"{' and '.join(s + '://' for s in ALLOWED_ENDPOINT_SCHEMES)} "
                  f"are allowed. Nothing will be sent.")
            url = None
    return url, token


# --------------------------------------------------------------------------- #
#  Privacy scrub (mirrors localm/bugreport/scrub.py _scrub_home /              #
#  _scrub_secrets)                                                             #
# --------------------------------------------------------------------------- #

_BEARER_RE = re.compile(r"(?i)(bearer\s+)(?![A-Za-z0-9_-]+(?:\s*:|[ \t]*=[ \t]*[^=\s]))[A-Za-z0-9._~+/=\-]{8,}")
_APIKEY_RE = re.compile(r"(?i)\b(?:sk|localm[_-]sk)-[A-Za-z0-9._\-]{12,}")

# llama.cpp's line naming a model's special token: its number follows a name
# ending in "token" and is followed by the token's text in quotes.
_MODEL_TOKEN_HEAD_RE = re.compile(r"print_info: [A-Z]+(?: [A-Z]+)* token[ \t]*= \Z")
_MODEL_TOKEN_VALUE_RE = re.compile(r"\d+ '")


def _query_secret_replacement(m):
    """The replacement for a ``_QUERY_SECRET_RE`` match: the name with
    ``<redacted>`` for the value, or the match as it is when it is a model's
    special token number on a ``print_info:`` line."""
    line_start = m.string.rfind("\n", 0, m.start()) + 1
    if (_MODEL_TOKEN_VALUE_RE.match(m.string, m.end(1))
            and _MODEL_TOKEN_HEAD_RE.search(m.string[line_start:m.end(1)])):
        return m.group(0)
    return m.group(1) + "<redacted>"


# Credential-named URL query parameters and pasted header lines. Kept
# byte-identical to the counterparts in localm/bugreport/scrub.py.
_QUERY_SECRET_RE = re.compile(
    r"(?i)((?:"
    # 1. Immediately after a query delimiter.
    r"(?<=[?&])(?:api[_-]?key|key|token|secret|password|passwd|pwd|auth"
    r"|access[_-]?token|sig|signature)"
    # 2. Anywhere else, unprefixed.
    r"|(?<![A-Za-z0-9])(?:api[_-]?key|token|secret|password|passwd|pwd"
    r"|access[_-]?token|signature)"
    # 3. Anywhere else, prefixed by a separator that must stay MANDATORY:
    #    [_-] and never [_-]?. The names begin with an alnum, so an optional
    #    separator lets the prefix split more than one way and makes matching
    #    superlinear on hostile pasted text.
    r"|(?<=[A-Za-z0-9])[_-](?:api[_-]?key|token|secret|password|passwd|pwd"
    r"|access[_-]?token|signature|key|auth|sig)"
    r")[ \t]*=[ \t]*(?![ \t]))"
    # Leave a value that cannot be a secret alone (true/false/none/0/1/...);
    # the literal must be the whole value, closing markup aside.
    r"(?![\"']?(?:true|false|none|null|nil|yes|no|on|off|enabled|disabled|[01])"
    r"[`\"'\)\]\}]{0,4}(?:[\s&#]|$))"
    r"(?:\"[^\"\r\n]*\"?|'[^'\r\n]*'?|[^&\s#\"'\)\]\}]*)"
)
_HEADER_SECRET_RE = re.compile(
    r"(?i)((?:x-)?(?:api[_-]key|api[_-]token|auth[_-]token)\s*:\s*)"
    r"(?:(?:bearer|basic|digest|negotiate|ntlm)\s+)?\S+"
)
# Byte-identical to _LINE_SECRET_RE and _COOKIE_SECRET_RE in localm/bugreport/scrub.py.
_LINE_SECRET_RE = re.compile(
    r"(?i)((?<![A-Za-z0-9])(?:(?:password|passwd|x-subscription-token|ocp-apim-subscription-key)[ \t]*:[ \t]*(?=\S)"
    r"|--api-key[ \t]+(?!--[a-z]|-[a-z](?!\S))(?=\S))(?!<redacted>))"
    r"(?:\"[^\"\r\n]*\"?|'[^'\r\n]*'?|\S+)"
)
_COOKIE_SECRET_RE = re.compile(r"(?i)((?<![A-Za-z0-9])(?:set-)?cookie[ \t]*:[ \t]*)(?!<redacted>)(?=\S)[^\r\n]+")
# An Authorization value under any scheme. Byte-identical to _AUTH_HEADER_RE
# in localm/bugreport/scrub.py.
_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization[\"']?\s*:\s*)(?=\S)(?!<redacted>)"
    r"(?![\"']?(?:true|false|none|null|nil|yes|no|on|off|enabled|disabled|[01])"
    r"[\"']?\s*(?:[,}\]]|$))"
    r"(?:[A-Za-z]?\"(?:[^\"\\\r\n]|\\.)*\"?|[A-Za-z]?'(?:[^'\\\r\n]|\\.)*'?"
    r"|\[[^\]\r\n]*\]?"
    r"|(?:(?:bearer|basic|digest|negotiate|ntlm|token|apikey)\s+"
    r"|[A-Za-z][A-Za-z0-9_-]*[ \t]+(?=[^\s,]))?"
    r"(?![A-Za-z0-9_-]+[\"']?:(?:\s|$))"
    r"(?:[A-Za-z][A-Za-z0-9_-]*[ \t]*=[ \t]*(?:\"(?:[^\"\\\r\n]|\\.)*\"?|\\\"(?:[^\"\\\r\n]|\\[^\"\r\n])*(?:\\\")?|[^\s,]*)"
    r"|[^\s,]+)"
    r"(?:,[ \t]*[A-Za-z][A-Za-z0-9_-]*[ \t]*=[ \t]*(?:\"(?:[^\"\\\r\n]|\\.)*\"?|\\\"(?:[^\"\\\r\n]|\\[^\"\r\n])*(?:\\\")?|[^\s,]*))*)"
)
# Credential-named JSON object keys ("api_key": "..."). Byte-identical to
# _JSON_SECRET_RE in localm/bugreport/scrub.py.
_JSON_SECRET_RE = re.compile(
    r"(?i)([\"'](?:"
    r"(?:[A-Za-z0-9_-]*[_-])?(?:api[_-]?key|token|secret|password|passwd|pwd"
    r"|access[_-]?token|signature)"
    r"|[A-Za-z0-9_-]*[A-Za-z0-9][_-](?:key|auth|sig)"
    r")[\"']\s*:\s*)"
    r"(?=\S)(?!<redacted>)(?![\"']<redacted>[\"'](?=[\s,}\]]|$))"
    r"(?!\s*[\"']?(?:true|false|none|null|nil|yes|no|on|off|enabled|disabled|[01])"
    r"[\"']?\s*(?:[,}\]]|$))"
    r"(?:[A-Za-z]?\"(?:[^\"\\\r\n]|\\.)*\"?|[A-Za-z]?'(?:[^'\\\r\n]|\\.)*'?"
    r"|\[[^\]\r\n]*\]?"
    r"|(?:(?:bearer|basic|digest|negotiate|ntlm)[ \t]+)?[^,}\]\s]*)"
)
# The account segment under a well-known home root. The Windows separator is
# one OR two backslashes, so a repr()'d or JSON-encoded path is matched too.
# Byte-identical to _USER_ROOT_PATTERN in localm/pathscrub.py.
_USER_ROOT_PATTERN = r"([A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)|/home/|/Users/)[^\\/\r\n]+"
# A whole token that contains an email address. Byte-identical to _EMAIL_RE in
# localm/bugreport/scrub.py, where the token rules are described.
_EMAIL_TOKEN_END = r"\x00-\x20\x7f-\xa0\x22<>()\[\],;:/\\\x60=?&*"
_EMAIL_RE = re.compile(
    "(?<![^" + _EMAIL_TOKEN_END + "])"
    "[^" + _EMAIL_TOKEN_END + "]*?"
    "[^@" + _EMAIL_TOKEN_END + "](?:@|%40)"
    "[^@.%+" + _EMAIL_TOKEN_END + "]+"
    r"(?:\.[^@.%+" + _EMAIL_TOKEN_END + "]+)*"
    r"\.[^\x00-\x40\x5b-\x60\x7b-\xa0]{2,}"
    "[^" + _EMAIL_TOKEN_END + "]*"
)


def _email_replacement(m: re.Match) -> str:
    """``<redacted-email>`` between the token's leading single quotes and its
    trailing single quotes and periods, or the token unchanged when what is
    between them is MAINTAINER_EMAIL (ASCII, case-insensitive, ``%40`` read as
    ``@``). Mirrors localm/bugreport/scrub.py."""
    token = m.group(0)
    core = token.lstrip("'")
    lead = token[:len(token) - len(core)]
    core = core.rstrip("'.")
    trail = token[len(lead) + len(core):]
    address = core.replace("%40", "@")
    if address.isascii() and address.lower() == MAINTAINER_EMAIL.lower():
        return token
    return lead + "<redacted-email>" + trail


# Machine names. _UNC_HOST_RE is byte-identical to localm/bugreport/scrub.py and
# the local-network functions are the same code; the rules are described there.
_UNC_HOST_RE = re.compile(
    r"(?:(?<![^\s\x22\x27(\[{=,;|\x60<*])|(?<=[A-Za-z0-9_]{2}:))"
    r"(\\{1,2}\\{1,2}(?:\?\\{1,2}UNC\\{1,2})?)"
    r"(?!(?:wsl\$|wsl\.localhost|localhost)(?![A-Za-z0-9._$-]))"
    r"[A-Za-z0-9][A-Za-z0-9._$-]*",
    re.IGNORECASE)
_LAN_SUFFIXES = (("home", "arpa"), ("local",), ("lan",), ("internal",), ("localdomain",))
_LAN_KEEP = ("localm.local", "host.docker.internal", "gateway.docker.internal",
             "kubernetes.docker.internal")
_LAN_TOKEN_RE = re.compile(r"[A-Za-z0-9.-]+")


def _lan_boundary(rest: str) -> bool:
    """Whether *rest* (the first two characters after a candidate name inside
    its token) ends the name: empty, or a dot not followed by a letter or
    digit."""
    return not rest or (rest[0] == "." and not rest[1:2].isalnum())


def _lan_token(token: str, after: str) -> str:
    """*token*, a maximal run of letters, digits, dots and hyphens, with a host
    name under a local-network suffix at its start replaced by ``<host>`` (the
    suffix kept). *after* is the character following the token. The longest
    such name wins; a name followed inside the token by a dot and a letter or
    digit, or followed by ``(`` at the token's end, is not one, and a token
    starting with one of ``_LAN_KEEP`` is kept whole."""
    lowered = token.lower()
    for keep in _LAN_KEEP:
        if lowered.startswith(keep) and _lan_boundary(token[len(keep):len(keep) + 2]):
            return token
    parts = token.split(".")
    labels = parts.index("") if "" in parts else len(parts)
    ends = []
    pos = -1
    for part in parts[:labels]:
        pos += len(part) + 1
        ends.append(pos)
    for k in range(labels, 1, -1):
        end = ends[k - 1]
        if end < len(token):
            if not _lan_boundary(token[end:end + 2]):
                continue
        elif after == "(":
            continue
        tail = (parts[k - 2].lower(), parts[k - 1].lower())
        for suffix in _LAN_SUFFIXES:
            if k > len(suffix) and tail[-len(suffix):] == suffix:
                return "<host>." + ".".join(parts[k - len(suffix):k]) + token[end:]
    return token


def _scrub_lan_hosts(text: str) -> str:
    """Every host name under a local-network suffix replaced by ``<host>``
    (``_lan_token``). A token right after an underscore is part of a longer
    identifier and is kept."""
    def replace(match):
        start, end = match.start(), match.end()
        if start and text[start - 1] == "_":
            return match.group(0)
        return _lan_token(match.group(0), text[end:end + 1])
    return _LAN_TOKEN_RE.sub(replace, text)


_WORD_NAME_RE = re.compile(r"[A-Za-z]+")
_HOST_KEY = r"(?:host|computer|machine|node|device|pc)(?:[ _-]?name)?"


def _own_host_names() -> list:
    """This machine's names (``socket.gethostname()``, its first label, and
    ``COMPUTERNAME``), longest first. Names shorter than three characters and
    ``localhost`` are left out. Empty when none can be read."""
    raw = []
    try:
        raw.append(socket.gethostname())
    except OSError:
        pass
    raw.append(os.environ.get("COMPUTERNAME", ""))
    names = set()
    for name in raw:
        name = (name or "").strip().rstrip(".")
        if name:
            names.add(name)
            names.add(name.split(".")[0])
    return sorted((n for n in names if len(n) >= 3 and n.lower() != "localhost"),
                  key=lambda n: (-len(n), n))


def _scrub_own_names(text: str, names: list) -> str:
    """Replace this machine's *names* with ``<host>``, case-insensitively.
    Every name is replaced where it stands as a machine name: right after
    ``//`` or ``@``, right before ``:<digit>``, or as the value of a host,
    computer, machine, node, device or pc key, each optionally followed by
    ``name`` (``key=name``, ``Key Name: name``). A name holding anything but
    letters is also replaced wherever else it stands as a whole word (not
    inside a dotted name or a path); a name of letters only, which can be an
    ordinary word, is not."""
    marked = [n for n in names if not _WORD_NAME_RE.fullmatch(n)]
    if marked:
        own = re.compile(r"(?<![A-Za-z0-9_./\\-])(?:"
                         + "|".join(re.escape(n) for n in marked)
                         + r")(?![A-Za-z0-9_-]|[./\\][A-Za-z0-9_])",
                         re.IGNORECASE)
        text = own.sub("<host>", text)
    if names:
        alt = "(?:" + "|".join(re.escape(n) for n in names) + ")"
        end = r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9])"
        text = re.sub(r"(?:(?<=//)|(?<=@))" + alt + end, "<host>", text,
                      flags=re.IGNORECASE)
        text = re.sub(r"(?<![A-Za-z0-9_./\\@<-])" + alt + r"(?=:\d)", "<host>", text,
                      flags=re.IGNORECASE)
        text = re.sub(r"(?<![A-Za-z0-9_])(" + _HOST_KEY + r"[\"']?[ \t]*[:=][ \t]*[\"']?)"
                      + alt + end, r"\1<host>", text, flags=re.IGNORECASE)
    return text


def _scrub_hosts(text: str) -> str:
    """UNC machine names, local-network host names and this machine's own
    names replaced with ``<host>``. Mirrors localm/bugreport/scrub.py."""
    text = _UNC_HOST_RE.sub(r"\1<host>", text)
    text = _scrub_lan_hosts(text)
    return _scrub_own_names(text, _own_host_names())


def stdin_is_interactive() -> bool:
    """True when stdin is a terminal a person can answer at: ``isatty()`` is
    True and, on Windows, stdin is also a console (``GetConsoleMode``
    succeeds), which the NUL device is not although it reports ``isatty()``.
    False when either check fails or cannot run. Never raises."""
    try:
        if not (sys.stdin and sys.stdin.isatty()):
            return False
        if sys.platform != "win32":
            return True
        import ctypes
        import msvcrt
        handle = msvcrt.get_osfhandle(sys.stdin.fileno())
        mode = ctypes.c_uint32()
        return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))
    except Exception:
        return False


_keys_warning_shown = False


def saved_and_env_keys() -> list:
    """The Anthropic, OpenAI and web search keys in the environment and in the data
    dir's model_source_credentials.json, longest first, those of 8 characters or
    more. Warns once on stderr when that file exists and cannot be read."""
    global _keys_warning_shown
    found = [os.environ.get(name) for name in (
        "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "TAVILY_API_KEY", "EXA_API_KEY",
        "KEENABLE_API_KEY", "BRAVE_API_KEY")]
    try:
        path = localm_home() / "model_source_credentials.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            found += [data.get(name) for name in (
                "anthropic_api_key", "openai_api_key", "tavily_api_key",
                "exa_api_key", "keenable_api_key", "brave_search_api_key")]
    except (OSError, ValueError, AttributeError, RecursionError):
        if not _keys_warning_shown:
            _keys_warning_shown = True
            print("The saved API keys could not be read, so they are not removed "
                  "from this report.", file=sys.stderr)
    values = {v.strip() for v in found if isinstance(v, str)}
    return sorted((v for v in values if len(v) >= 8), key=len, reverse=True)


def scrub(text: str) -> str:
    """Strip the saved and environment API keys, the account name from any path, any
    obvious credential and every email address other than MAINTAINER_EMAIL from
    free text before it is shown or sent. A privacy scrub must fail safe: if it
    cannot run it must NOT pass the text through as if scrubbed, so the
    home-root strip below ALWAYS runs (it never depends on Path.home
    succeeding)."""
    if not text:
        return text
    for key in saved_and_env_keys():
        text = text.replace(key, "<redacted>")
    # Replace the real home dir first (as given, forward-slash and
    # doubled-backslash forms), when resolvable.
    try:
        home = str(Path.home())
    except Exception:
        home = ""
    if home:
        variants = {home, home.replace("\\", "/"), home.replace("\\", "\\\\")}
        if sys.platform == "win32":
            for v in variants:
                text = re.sub(re.escape(v), "~", text, flags=re.IGNORECASE)
        else:
            for v in variants:
                text = text.replace(v, "~")
    # Strip the user segment under any common home root, not only Path.home().
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    text = re.sub(_USER_ROOT_PATTERN, r"\1<redacted>", text, flags=flags)
    # Strip user:pass@ credentials from any URL-ish value.
    text = re.sub(r"(://)[^/@\s]+@", r"\1<redacted>@", text)
    # Bearer tokens anywhere in the text.
    text = _BEARER_RE.sub(r"\1<redacted>", text)
    # Credential-named query params, header lines and JSON keys.
    text = _QUERY_SECRET_RE.sub(_query_secret_replacement, text)
    text = _AUTH_HEADER_RE.sub(r"\1<redacted>", text)
    text = _HEADER_SECRET_RE.sub(r"\1<redacted>", text)
    text = _LINE_SECRET_RE.sub(r"\1<redacted>", text)
    text = _COOKIE_SECRET_RE.sub(r"\1<redacted>", text)
    text = _JSON_SECRET_RE.sub(r"\1<redacted>", text)
    # API keys anywhere in the text.
    text = _APIKEY_RE.sub("<redacted>", text)
    # Email addresses, except the maintainer's.
    text = _EMAIL_RE.sub(_email_replacement, text)
    # Machine names.
    text = _scrub_hosts(text)
    return text


# --------------------------------------------------------------------------- #
#  The output of a setup step that failed                                      #
# --------------------------------------------------------------------------- #

#: Where setup.bat, setup.sh, the setup window and setup-llama keep the output
#: of a failed step.
SETUP_FAILURE_LOG = REPO_ROOT / ".localm-setup-failure.log"

_PUBLIC_HOSTS = ("pypi.org", "files.pythonhosted.org", "download.pytorch.org",
                 "download-r2.pytorch.org", "github.com", "objects.githubusercontent.com",
                 "release-assets.githubusercontent.com", "huggingface.co", "api.github.com",
                 "repo.amd.com", "snapshot.debian.org")
#: Standard system folders: a path under one of these is kept whole.
_SYSTEM_ROOTS = ("c:/windows", "c:/program files", "/usr/", "/bin/", "/sbin/", "/lib/",  # hygiene-ok
                 "/lib64/", "/etc/", "/opt/")
_URL_RE = re.compile(r"(?i)\b(?:git\+)?(?:https?|ssh|git|ftp|socks5h?)://[^\s\"'`<>)]+")
#: What every server outside the public list is called in a report.
_OTHER_SERVER = "<other server>"
_LOOPBACK = ("localhost", "127.0.0.1", "::1")
#: ``user@server:path``, the short form of a git or ssh address.
_SCP_RE = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+):(?!\d)[\w./~-]+")
#: A server named alone by the words before it.
_NAMED_SERVER_RE = re.compile(
    r"(?i)(lookup address information:\s*|tcp connect error:\s*|not valid for name [\\\"']*|DnsName\([\\\"']*)"
    r"((?:\*\.)?[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+)(?::\d+)?")
#: A one-word server name that ends the line of a lookup or connect error. The
#: system's own words there ("Name or service not known") are more than one.
_LONE_SERVER_RE = re.compile(
    r"(?im)((?:lookup address information|tcp connect error):[ \t]*)([A-Za-z0-9_-]+)(?::\d+)?(?=[ \t]*$)")
#: A word that can be a server's name, with its port when it has one.
_WORD_RE = re.compile(r"(?<![\w.-])(\w(?:[\w.-]*\w)?)(:\d+(?![\w-]|\.\w))?")
#: A run that can hold an IPv6 address written without brackets, with whatever
#: colon or port is stuck to it; only a known server inside it is replaced.
_IPV6_RUN_RE = re.compile(
    r"(?<![0-9A-Fa-f:])(?=[0-9A-Fa-f]{0,4}:[0-9A-Fa-f]{0,4}:)[0-9A-Fa-f:]+(?:%\w+)?")
#: Words that come right before or after a server's name; a one-word name is one
#: only there, or with a port.
_BEFORE_SERVER = ("cannot find ", "cannot reach ", "address information: ", 'for name "', 'DnsName("')
_AFTER_SERVER = (" did not answer", " has a problem", " refused access", " does not have", " has no version")
#: An IPv4 or bracketed IPv6 address. A version number after =, - or a letter is not one.
_ADDRESS_RE = re.compile(
    r"(?<![\w.=<>~!+-])(?!127\.|0\.0\.0\.0)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)"
    r"(?::\d+)?(?![\w-]|\.\d)"
    r"|\[(?!::1\])(?=[0-9A-Fa-f.%]*:[0-9A-Fa-f.%]*:)[0-9A-Fa-f:.%]+\](?::\d+)?")
_INDEX_OR_PROXY_RE = re.compile(r"(?i)^(?:(?:UV|PIP)_\w*(?:INDEX|LINKS)\w*|(?:https?|all)_proxy)$")
#: The ``\\?\`` and ``\\?\UNC\`` prefixes of a Windows path.
_VERBATIM_RE = re.compile(r"(?<![\\/])[\\/]{2,}\?[\\/]+(UNC[\\/]+)?", re.IGNORECASE)
#: A quoted absolute path of at most 1024 characters after its start. A quote
#: mark followed by a letter does not close it. The bound keeps the search linear.
_QUOTED_PATH_RE = re.compile(
    r"""([`"'])((?:[A-Za-z]:[\\/]|\\\\|//|/|~[\\/])(?:(?!\1(?![A-Za-z]))[^\n]){0,1024})\1""")
#: A folder name in a path, spaces allowed inside it but not at its end.
_SEGMENT = r"[^\\/\r\n\"`<>|:]*[^\\/\r\n\"`<>|:\s]"
_BARE_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]+"
    r"|(?<![A-Za-z0-9:/\\.>_-])(?:(?:\\\\+|//)(?=[^\\/\s\"'`<>|])|/(?=[^\s/\"'`<>|:]+/)|~[\\/]))"
    r"(?:" + _SEGMENT + r"[\\/]+)*[^\s\"`<>|]*")
_FILE_URL_RE = re.compile(r"file:/{2,}[^\s\"'`<>)]+")
_UV_HEADS = ("error: ", "  cause: ", "hint: ")


def _file_url_path(match) -> str:
    """The path a ``file:`` address names, decoded and in backticks; a network
    share stays ``//server/...``."""
    path = match.group(0)[len("file:"):]
    path = re.sub(r"^/+(?=[A-Za-z]:)", "", path)
    path = re.sub(r"^////+", "//", path)
    path = urllib.parse.unquote(re.sub(r"^///(?!/)", "/", path))
    # Backticks keep a path with spaces in one piece for the quoted-path rule.
    return "`" + path + "`" if " " in path else path


def _join_wrapped(text: str) -> str:
    """*text* with every line uv broke put back together: a line starting with
    "error: ", "  cause: " or "hint: " takes on the indented lines after it."""
    lines: list = []
    open_line = False
    for line in text.splitlines():
        if line.startswith(_UV_HEADS):
            lines.append(line.rstrip())
            open_line = True
        elif open_line and line.startswith("   ") and line.strip():
            lines[-1] += " " + line.strip()
        else:
            lines.append(line)
            open_line = False
    return "\n".join(lines)


def _short_url(url: str) -> str:
    """A public server's URL without its query or account; a loopback URL as
    scheme and host; any other URL as ``scheme://<other server>``."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return _OTHER_SERVER
    if host in _PUBLIC_HOSTS:
        return f"{parts.scheme}://{host}{parts.path}"
    return f"{parts.scheme}://{host if host in _LOOPBACK else _OTHER_SERVER}"


def _private_servers(text: str) -> list:
    """Every server *text*, or a package-index or proxy setting of this process,
    names in an address and that is neither public nor this machine itself."""
    addresses = [m.group(0) for m in _URL_RE.finditer(text)]
    for key, value in os.environ.items():
        if _INDEX_OR_PROXY_RE.match(key):
            values = (raw.strip("\"'<>") for raw in value.split())
            addresses += [a if "://" in a else "//" + a for a in values if a]
    found = set()
    for address in addresses:
        try:
            host = (urllib.parse.urlsplit(address).hostname or "").lower()
        except ValueError:
            continue
        # An address can end in the punctuation of its sentence, and a relative
        # folder setting parses as the server "." or "..".
        host = host.rstrip(".,;}")
        if host and host not in _PUBLIC_HOSTS and host not in _LOOPBACK:
            found.add(host)
    return sorted(found, key=len, reverse=True)


def _hide_servers(text: str, servers: list) -> str:
    """*text* with every server outside the public list replaced: in addresses,
    in ``user@server:path``, after the words that name one, *servers* wherever
    they stand, and IP addresses other than this machine's."""
    def named(match) -> str:
        if match.group(match.lastindex).lower() in _PUBLIC_HOSTS:
            return match.group(0)
        return (match.group(1) if match.re is _NAMED_SERVER_RE else "") + _OTHER_SERVER

    text = _URL_RE.sub(lambda m: _short_url(m.group(0)), text)
    text = _SCP_RE.sub(named, text)
    text = _NAMED_SERVER_RE.sub(named, text)
    text = _LONE_SERVER_RE.sub(
        lambda m: m.group(0) if m.group(2).lower() in _LOOPBACK else m.group(1) + _OTHER_SERVER, text)
    known = set(servers)
    whole = text

    def word(match) -> str:
        name, port = match.group(1), match.group(2)
        if name.lower() not in known:
            return match.group(0)
        if "." in name or port:
            return _OTHER_SERVER
        # A one-word name is an ordinary word unless words that come with a
        # server's name stand right before or after it.
        start, end = match.span()
        named_here = any(whole[max(start - len(words), 0):start].lower() == words.lower()
                         for words in _BEFORE_SERVER)
        named_here = named_here or any(whole[end:end + len(words)].lower() == words
                                       for words in _AFTER_SERVER)
        return _OTHER_SERVER if named_here else match.group(0)

    def bare_ipv6(match) -> str:
        token = match.group(0)
        lead = 1 if token.startswith(":") and not token.startswith("::") else 0
        body = token[lead:]
        forms = [body]
        if body.endswith(":"):
            forms.append(body[:-1])
        head, _colon, tail = forms[-1].rpartition(":")
        if tail.isdigit():
            forms.append(head)
        for form in forms:
            if form.lower() in known:
                return token[:lead] + _OTHER_SERVER + body[len(form):]
        return token

    if known:
        # One pass over the words, however many servers there are.
        text = _WORD_RE.sub(word, text)
    # A name the word pattern cannot hold whole (combining marks) is replaced by itself.
    for server in known:
        if ":" not in server and not _WORD_RE.fullmatch(server):
            text = re.sub(r"(?<![\w.-])" + re.escape(server) + r"(?![\w-]|\.\w)", _OTHER_SERVER, text,
                          flags=re.IGNORECASE)
    text = _ADDRESS_RE.sub(_OTHER_SERVER, text)
    return _IPV6_RUN_RE.sub(bare_ipv6, text) if any(":" in server for server in known) else text


def _short_path(path: str) -> str:
    """A system path as it is; any other absolute path as its last name, a
    network server alone as ``<host>``."""
    stripped = path.rstrip(":,.;)]'")
    path, tail = stripped, path[len(stripped):]
    if path.replace("\\", "/").lower().startswith(_SYSTEM_ROOTS):
        return path + tail
    names = [name for name in re.split(r"[\\/]+", path) if name]
    if not names:
        return path + tail
    if len(names) == 1 and path[:2] in ("\\\\", "//"):
        return "<host>" + tail
    return f"<folder>/{names[-1]}{tail}"


def clean_setup_output(text: str, context: str = "") -> str:
    """*text* a setup step printed, made safe to publish: the localm folder and
    the temporary folder become labels, other paths outside the system keep only
    their last name, every server outside the public list becomes
    ``<other server>``, and :func:`scrub` runs over the rest. *context* is more
    output of the same run; a server it names in an address is hidden in *text*
    too."""
    text = _join_wrapped(text)
    text = _VERBATIM_RE.sub(lambda m: "\\\\" if m.group(1) else "", text)
    servers = _private_servers(text + "\n" + _join_wrapped(context))
    flags = re.IGNORECASE if sys.platform == "win32" else 0
    text = _FILE_URL_RE.sub(_file_url_path, text)
    labels = [(str(REPO_ROOT), "<localm>"), (tempfile.gettempdir(), "<temp>")]
    try:
        labels.append((str(Path.home()), "~"))
    except (OSError, RuntimeError):
        pass  # scrub() still removes the account name from a path under a home root
    for folder, label in labels:
        for form in (folder, folder.replace("\\", "/"), folder.replace("\\", "\\\\")):
            if len(form) > 3:
                text = re.sub(re.escape(form), lambda _m, l=label: l, text, flags=flags)
    text = _hide_servers(text, servers)
    text = _QUOTED_PATH_RE.sub(lambda m: m.group(1) + _short_path(m.group(2)) + m.group(1), text)
    text = _BARE_PATH_RE.sub(lambda m: _short_path(m.group(0)), text)
    return scrub(text)


def setup_failure_text(room: int) -> str:
    """The recorded output of failed setup steps, cleaned, at most *room*
    characters with the end kept. "" when nothing was recorded; a one-line note
    when it cannot be read or cleaned."""
    try:
        raw = SETUP_FAILURE_LOG.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    except OSError:
        return "The recorded output of the failed step could not be read."
    try:
        cleaned = clean_setup_output(raw).strip()
    except Exception:
        return "The output of the failed step was left out because it could not be cleaned."
    if len(cleaned) > room:
        cleaned = "(The beginning was cut to fit.)\n" + cleaned[-max(room, 1000):]
    return cleaned


# --------------------------------------------------------------------------- #
#  Minimal, safe diagnostics                                                   #
# --------------------------------------------------------------------------- #

def _venv_python() -> Path | None:
    """The clone's venv interpreter, if it exists (both OS layouts)."""
    cands = (REPO_ROOT / ".venv" / "Scripts" / "python.exe",
             REPO_ROOT / ".venv" / "bin" / "python3",
             REPO_ROOT / ".venv" / "bin" / "python")
    for c in cands:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


#: Characters of report text the bug-report server keeps, and the room left under it.
_REPORT_MAX_CHARS = 60_000
_REPORT_MARGIN_CHARS = 500

_LOG_NOTE_NO_DIGEST = ("No log was attached: localm/_log_digest.py could not be loaded, "
                       "so chat content could not be filtered out of it.")
_LOG_NOTE_UNREADABLE = "No log was attached: the log file could not be read."


def _load_log_digest():
    """The clone's ``localm/_log_digest.py`` loaded by file path (it imports only
    the standard library), or None when it is missing or fails to load. Never
    raises."""
    try:
        import importlib.util
        path = REPO_ROOT / "localm" / "_log_digest.py"
        if not path.is_file():
            return None
        spec = importlib.util.spec_from_file_location(
            "_localm_report_issue_log_digest", path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not callable(getattr(mod, "build_digest", None)):
            return None
        return mod
    except Exception:
        return None


def _digest_log(path: Path, digest_mod, max_chars: int) -> str:
    """Scrubbed digest of the whole of *path* in at most *max_chars* characters,
    built by ``digest_mod.build_digest`` (chat-content records dropped, errors
    kept first). Raises OSError when the file cannot be read."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    digest = digest_mod.build_digest(raw, max_chars=max_chars)
    return scrub(digest.strip())[-max_chars:] if digest else ""


def _modified(path: Path) -> float:
    """When *path* was last written, or 0.0 when that cannot be read."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _newest_log(explicit: str | None = None,
                max_chars: int = _REPORT_MAX_CHARS, after: float = 0.0) -> tuple:
    """``(path, scrubbed digest, note)`` for a relevant log.

    Looks at an explicit path first, else the newest *.log under the clone's
    home/logs, then home, written after *after* (a file time). The digest comes from localm/_log_digest.py, the same
    filter the in-app reporter uses, so records that carry chat content are
    dropped. *note* is a one-line reason when no log is attached although one
    was found (the digest module did not load, or no candidate could be read);
    otherwise "". Returns (None, "", "") when there is no log or none held
    anything to report. Never raises."""
    candidates: list[Path] = []
    if explicit:
        p = Path(explicit)
        if p.is_file():
            candidates = [p]
    if not candidates:
        for base in (REPO_ROOT / "home" / "logs", REPO_ROOT / "home"):
            try:
                if base.is_dir():
                    candidates += sorted(base.glob("*.log"),
                                         key=lambda p: p.stat().st_mtime,
                                         reverse=True)
            except OSError:
                continue
        candidates = [p for p in candidates if _modified(p) >= after]
    if not candidates:
        return None, "", ""
    digest_mod = _load_log_digest()
    if digest_mod is None:
        return None, "", _LOG_NOTE_NO_DIGEST
    unreadable = False
    for p in candidates:
        try:
            digest = _digest_log(p, digest_mod, max_chars)
        except OSError:
            unreadable = True
            continue
        if digest:
            return p, digest, ""
    return None, "", (_LOG_NOTE_UNREADABLE if unreadable else "")


def collect_diagnostics() -> dict:
    """A small, safe environment snapshot. Never raises."""
    diag: dict = {}
    try:
        diag["platform"] = platform.platform()
        diag["machine"] = platform.machine()
        diag["python"] = platform.python_version()
    except Exception:
        pass
    try:
        vp = _venv_python()
        diag["venv_present"] = vp is not None
    except Exception:
        diag["venv_present"] = False
    try:
        vf = REPO_ROOT / "localm" / "_version.py"
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']',
                      vf.read_text(encoding="utf-8")) if vf.is_file() else None
        # _version.py may define read_version() instead of a literal; fall back to
        # the package __init__ constant, else "unknown".
        if not m:
            initf = REPO_ROOT / "localm" / "__init__.py"
            m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']',
                          initf.read_text(encoding="utf-8")) if initf.is_file() else None
        diag["localm_version"] = m.group(1) if m else "unknown"
    except Exception:
        diag["localm_version"] = "unknown"
    return diag


# --------------------------------------------------------------------------- #
#  Report building + sending                                                   #
# --------------------------------------------------------------------------- #

def build_body(summary: str, description: str, diag: dict,
               log_path, log_tail: str, log_note: str = "", failure: str = "") -> str:
    """Render the editable markdown report (already-scrubbed inputs)."""
    lines = [
        f"# localm bug report: {summary}",
        "",
        "## What happened",
        (description.strip() or "(no description given)"),
        "",
    ]
    if failure:
        fence = "````" if "```" in failure else "```"
        lines += ["## What the failed step printed", fence, failure, fence, ""]
    lines += [
        "## How it was filed",
        "- Filed via the standalone report-issue tool (localm could not start, so "
        "the normal in-app reporter was unavailable).",
        "",
        "## Environment",
    ]
    label = {"localm_version": "localm", "python": "Python", "platform": "OS",
             "machine": "Arch", "venv_present": "Venv present"}
    for key, name in label.items():
        if key in diag:
            val = diag[key]
            if isinstance(val, bool):
                val = "yes" if val else "no"
            lines.append(f"- {name}: {val}")
    if log_tail:
        where = scrub(str(log_path)) if log_path else "log"
        lines += ["", f"## Recent log digest ({where})", "```", log_tail, "```"]
    elif log_note:
        lines += ["", "## Log", log_note]
    lines += ["", "---",
              f"For the localm maintainer ({MAINTAINER_EMAIL}). "
              "You can edit anything above before sending."]
    return "\n".join(lines)


def post_report(url: str, token: str | None, title: str, body: str,
                *, timeout: float = 15.0, opener=None) -> dict:
    """POST the report to the proxy and return its JSON response (e.g.
    {"url": "<issue url>"}). Raises RuntimeError on any non-2xx / network error, or a
    reply saying the report was not filed, so a failed send is never mistaken for
    success. *opener* is injectable for tests."""
    # Reject a non-http(s) endpoint at the sink, before anything is built or opened.
    if not endpoint_is_allowed(url):
        raise RuntimeError(
            f"refusing to send to {scrub(str(url))!r}: only "
            f"{' and '.join(s + '://' for s in ALLOWED_ENDPOINT_SCHEMES)} "
            f"endpoints are allowed")
    payload = json.dumps({"title": (title or "localm bug report")[:200],
                          "body": body or ""}).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "localm-report-issue"}
    if token:
        headers["X-Localm-Token"] = token

    if opener is None:
        def opener(u, data, hdrs, to):  # noqa: E306
            req = urllib.request.Request(u, data=data, headers=hdrs, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=to) as resp:
                    return resp.status, resp.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as e:
                detail = ""
                try:
                    detail = e.read().decode("utf-8", "replace")[:300]
                except Exception:
                    pass
                raise RuntimeError(f"HTTP {e.code}: {detail}".strip()) from e
            except (urllib.error.URLError, OSError) as e:
                raise RuntimeError(f"could not reach the server: "
                                   f"{getattr(e, 'reason', e)}") from e

    status, raw = opener(url, payload, headers, timeout)
    if not (200 <= int(status) < 300):
        raise RuntimeError(f"HTTP {status}: {str(raw)[:300]}".strip())
    try:
        result = json.loads(raw) if raw and raw.strip() else {}
    except ValueError:
        return {"raw": str(raw)[:300]}
    if isinstance(result, dict) and result.get("filed") is False:
        raise RuntimeError("the server did not file the report")
    return result


def save_report(body: str, when: str) -> Path | None:
    """Write the report next to the clone so the user can always retrieve it.
    Returns the path, or None on failure. *when* is caller-supplied (test-injectable)."""
    base = REPO_ROOT / "home" / "bug-reports"
    try:
        base.mkdir(parents=True, exist_ok=True)
        path = base / f"bug-{when}.md"
        path.write_text(body, encoding="utf-8")
        try:
            path.chmod(0o600)  # no-op on Windows; harmless if unsupported
        except OSError:
            pass
        return path
    except OSError:
        return None


# --------------------------------------------------------------------------- #
#  CLI orchestration                                                           #
# --------------------------------------------------------------------------- #

def _timestamp() -> str:
    import time
    return time.strftime("%Y%m%d-%H%M%S")


#: Said with every question that can send a report. report_issue.ps1,
#: report-issue.sh and installer/gui.py say the same.
PUBLIC = "It will be public: anyone can read it on GitHub."

#: The start of the line ``--save-only`` ends with, followed by the saved path.
SAVED_REPORT_PREFIX = "SAVED_REPORT="


def send_saved(path: Path, summary: str, send_anyway: bool = False,
               confirmed: bool = False) -> int:
    """Send the report saved at *path* as it is, titled *summary*: the second
    step of a caller that first had the report saved (no terminal) and then
    asked whether to send it. Nothing new is built or saved. Network access off
    sends nothing and returns :data:`NET_OFF_EXIT` unless *send_anyway*; a
    setting that cannot be read sends nothing unless *send_anyway* or
    *confirmed* (the person saw this report and said yes to sending it). Returns
    0 when it was sent, else 1."""
    try:
        body = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        print(f"  The saved report could not be read ({e.__class__.__name__}), so "
              f"nothing was sent: {path}")
        return 1
    url, token = read_proxy()
    if not url:
        print(f"  No bug-report endpoint is configured. The report is saved at {path}; "
              f"email it to {MAINTAINER_EMAIL}.")
        return 1
    mode, why = network_mode()
    if mode == "off" and not send_anyway:
        print(f"  {NET_OFF_REFUSAL}")
        print(f"  The report is saved at {path}; email it to {MAINTAINER_EMAIL} if you "
              "prefer.")
        return NET_OFF_EXIT
    if mode is None and confirmed and not send_anyway and not why.endswith(" does not exist"):
        # A settings file that is there but unreadable: localm itself reads it as off.
        print(f"  localm's Network access setting could not be read: {why}. localm treats "
              f"that as off, so nothing was sent. The report is saved at {path}.")
        return NET_OFF_EXIT
    if mode is None and not (send_anyway or confirmed):
        print(f"  localm's Network access setting could not be read: {why}. No one can "
              f"confirm sending here, so nothing was sent. The report is saved at {path}; "
              f"email it to {MAINTAINER_EMAIL}.")
        return 1
    try:
        res = post_report(url, token, scrub(summary or "localm bug report"), body)
    except Exception as e:
        print(f"  Could not send it ({e}). The report is saved at {path} - email it "
              f"to {MAINTAINER_EMAIL} instead.")
        return 1
    link = res.get("url") if isinstance(res, dict) else None
    print("  Sent to the maintainer. Thank you!"
          + (f" Tracking issue: {link}" if link else ""))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(add_help=True, description=__doc__)
    ap.add_argument("--summary", default="")
    ap.add_argument("--detail", default="")
    ap.add_argument("--log", default="")
    ap.add_argument("--yes", action="store_true",
                    help="send the report without asking; it becomes public on GitHub")
    ap.add_argument("--save-only", action="store_true",
                    help="save the report and send nothing; the last line of the "
                         f"output is {SAVED_REPORT_PREFIX}<path>")
    ap.add_argument("--send-saved", default="",
                    help="send the report already saved at this path, without "
                         "building or saving another one; exits "
                         f"{NET_OFF_EXIT} when Network access is off")
    ap.add_argument("--confirmed", action="store_true",
                    help="with --send-saved: the person saw this report and said "
                         "yes to sending it")
    ap.add_argument("--send-anyway", action="store_true",
                    help="send the report now, also while Network access is off: "
                         "one connection to the bug-report server for this report "
                         "only; Network access stays off")
    args = ap.parse_args(argv)

    if args.send_saved:
        return send_saved(Path(args.send_saved), args.summary.strip(),
                          send_anyway=args.send_anyway, confirmed=args.confirmed)

    interactive = stdin_is_interactive()

    print()
    print("  localm - report a problem")
    print("  (localm could not start, so this standalone reporter files the issue.)")
    print()

    summary = args.summary.strip()
    description = args.detail.strip()
    if interactive and not summary:
        try:
            summary = input("  One line - what went wrong? ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled - nothing sent.")
            return 1
    if interactive and not description:
        try:
            description = input("  Any more detail (optional, Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            description = ""
    summary = summary or "localm would not start"

    diag = collect_diagnostics()
    # The log gets the room the rest of the report leaves.
    room = _REPORT_MAX_CHARS - _REPORT_MARGIN_CHARS - len(
        build_body(scrub(summary), scrub(description), diag, None, "", ""))
    failure = setup_failure_text(room - 200)
    if failure:
        # What setup passed as the detail can quote the same output.
        try:
            recorded = SETUP_FAILURE_LOG.read_text(encoding="utf-8", errors="replace")
            summary = clean_setup_output(summary, recorded)
            description = clean_setup_output(description, recorded)
        except Exception:
            description = "The description was left out because it could not be cleaned."
    log_path, log_tail, log_note = _newest_log(args.log or None,
                                               max(room - len(failure), 4000),
                                               after=_modified(SETUP_FAILURE_LOG) if failure else 0.0)
    body = build_body(scrub(summary), scrub(description), diag, log_path, log_tail,
                      log_note, failure)

    # Resolved before the preview so the destination is shown in it.
    url, token = read_proxy()

    # Preview exactly what will be sent.
    print()
    print("  ----- this is exactly what will be sent (edit later if you prefer) -----")
    for line in body.splitlines():
        print("  " + line)
    print("  -----------------------------------------------------------------------")
    if url:
        print(f"  Destination: {endpoint_host(url)} "
              f"(over {urllib.parse.urlsplit(url).scheme})")
    else:
        print("  Destination: none configured - the report will only be saved locally.")
    print()

    when = _timestamp()

    if args.save_only:
        path = save_report(body, when)
        if path is None:
            print("  The report could not be saved.")
            return 1
        print(f"  The report is saved at {path}.")
        print(f"{SAVED_REPORT_PREFIX}{path}")
        return 0

    mode, why = network_mode() if url else ("ask", "")
    anyway = args.send_anyway
    if mode is None and interactive and why.endswith(" does not exist"):
        # A new install has no settings yet: the usual question, also with --yes.
        mode, args.yes = "ask", False
    if mode == "off" and anyway:
        print(f"  Network access is off; sending this report anyway (--send-anyway). "
              f"{SEND_ANYWAY_EFFECT}")
    elif mode == "off" and interactive and not args.yes:
        print(f"  {NET_OFF_REFUSAL}")
        print(f"  {SEND_ANYWAY_EFFECT} {PUBLIC}")
        try:
            ans = input("  Send this one report anyway? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans not in ("y", "yes"):
            path = save_report(body, when)
            where = str(path) if path else "the text above"
            print(f"  Not sent. Saved at {where} - email it to {MAINTAINER_EMAIL} if "
                  "you change your mind.")
            return 0
        anyway = True
    elif mode == "off":
        path = save_report(body, when)
        where = str(path) if path else "the text above"
        print(f"  {NET_OFF_REFUSAL}")
        print(f"  {SEND_ANYWAY_OFFER}")
        print(f"  The report is saved at {where}; email it to {MAINTAINER_EMAIL} if you "
              "prefer.")
        return 1
    if mode is None and not anyway:
        print(f"  localm's Network access setting could not be read: {why}. Sending "
              "connects to the destination above.")
        if not interactive:
            path = save_report(body, when)
            where = str(path) if path else "the text above"
            print(f"  No one can confirm that here, so nothing was sent. The report is "
                  f"saved at {where}; email it to {MAINTAINER_EMAIL}.")
            return 1
        print(f"  {PUBLIC}")
        try:
            ans = input("  Send it anyway? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans not in ("y", "yes"):
            path = save_report(body, when)
            where = str(path) if path else "the text above"
            print(f"  Not sent. Saved at {where} - email it to {MAINTAINER_EMAIL} if "
                  "you change your mind.")
            return 0

    # Confirm. Not a tty and not --yes: save only. A send confirmed above is not
    # asked again.
    do_send = args.yes or anyway or mode is None
    if not do_send:
        if not interactive:
            path = save_report(body, when)
            where = str(path) if path else "the text above"
            print(f"  Not a terminal, so nothing was sent. The report is saved at "
                  f"{where}.")
            print(f"  Send it by running report-issue again, or email {MAINTAINER_EMAIL}.")
            return 0
        try:
            print(f"  Send this report so the problem can be fixed? {PUBLIC}")
            ans = input("  Type y to send, or press Enter to only save it. [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = ""
        do_send = ans in ("y", "yes")

    if not do_send:
        path = save_report(body, when)
        where = str(path) if path else "the text above"
        print(f"  Not sent. Saved at {where} - email it to {MAINTAINER_EMAIL} if you "
              "change your mind.")
        return 0

    if not url:
        path = save_report(body, when)
        where = str(path) if path else "the text above"
        print(f"  No bug-report endpoint is configured. Saved at {where}; email it to "
              f"{MAINTAINER_EMAIL}.")
        return 1

    try:
        # Scrub the title too; it becomes a public issue title.
        res = post_report(url, token, scrub(summary), body)
    except Exception as e:
        # A failed send is not reported as success.
        path = save_report(body, when)
        where = str(path) if path else "the text above"
        print(f"  Could not send it ({e}). The report is saved at {where} - email it "
              f"to {MAINTAINER_EMAIL} instead.")
        return 1

    link = res.get("url") if isinstance(res, dict) else None
    print("  Sent to the maintainer. Thank you!"
          + (f" Tracking issue: {link}" if link else ""))
    # Keep a local copy.
    save_report(body, when)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
